"""3D training that stops before the per-call time limit and continues on the next call."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from piginot.harness import FormaMechAgentHarness, HarnessBudget
from piginot.training.parametric_3d_engine import load_parametric_3d_bundle
from piginot.training.parametric_3d_progress import (
    TrainingControl,
    TrainingProgressStore,
    TrainingStoppedAtTimeLimit,
    array_digest,
)

_ARGS: dict[str, Any] = {
    "output_dir": "bundle",
    "train_count": 3,
    "epochs": 4,
    "mesh_size_mm": 10.0,
    "use_fem_supervision": True,
}
_PROGRESS = Path(".formamech-agent") / "training-progress"


def _harness(ws: Path) -> FormaMechAgentHarness:
    return FormaMechAgentHarness(
        ws, budget=HarnessBudget(max_fem_solves=32, max_training_epochs=64)
    )


@pytest.fixture(scope="module")
def uninterrupted(tmp_path_factory: pytest.TempPathFactory) -> str:
    ws = tmp_path_factory.mktemp("p3d-train-whole")
    h = _harness(ws)
    env = h.invoke("surrogate.train_parametric_3d", _ARGS)
    assert env.ok, (env.error_code, env.recovery_hint)
    assert h.fem_solves_used == 3
    assert h.training_epochs_used == 4
    return str(env.result["bundle_hash"])


def test_a_stopped_training_continues_to_the_same_bundle_and_pays_once(
    uninterrupted: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Each call has room for two anchor solves and two epochs.
    monkeypatch.setattr(
        TrainingControl, "room_for_a_solve", lambda self: len(self._solve_seconds) < 2
    )
    monkeypatch.setattr(
        TrainingControl,
        "room_for_an_epoch",
        lambda self: len(self._epoch_seconds) < 2,
    )
    h = _harness(tmp_path)

    first = h.invoke("surrogate.train_parametric_3d", _ARGS)
    assert not first.ok
    assert first.error_code == "TRAINING_STOPPED_AT_TIME_LIMIT"
    assert "2 of 3 FEM anchors" in first.recovery_hint
    assert "same arguments" in first.recovery_hint
    assert "surrogate.train_parametric_3d" in first.allowed_next_actions
    assert (h.fem_solves_used, h.training_epochs_used) == (2, 0)
    assert not (tmp_path / "bundle").exists()

    second = h.invoke("surrogate.train_parametric_3d", _ARGS)
    assert second.error_code == "TRAINING_STOPPED_AT_TIME_LIMIT"
    assert "2 of 4 epochs" in second.recovery_hint
    # The two kept anchors were not solved (or charged) again.
    assert (h.fem_solves_used, h.training_epochs_used) == (3, 2)

    third = h.invoke("surrogate.train_parametric_3d", _ARGS)
    assert third.ok, (third.error_code, third.recovery_hint)
    assert (h.fem_solves_used, h.training_epochs_used) == (3, 4)
    assert third.result["bundle_hash"] == uninterrupted
    assert load_parametric_3d_bundle(tmp_path / "bundle").bundle_hash == uninterrupted
    # Finished: nothing of the run is left behind.
    assert not any((tmp_path / _PROGRESS).glob("*/*"))


def test_kept_progress_serves_only_the_run_it_belongs_to(tmp_path: Path) -> None:
    import torch

    store = TrainingProgressStore(tmp_path, "a" * 64)
    store.save_checkpoint({"epoch": 1}, {"w": torch.ones(2)})
    other = TrainingProgressStore(tmp_path, "a" * 32 + "b" * 32)
    with pytest.raises(ValueError, match="another run"):
        other.checkpoint()
    kept = store.checkpoint()
    assert kept is not None and kept.meta["epoch"] == 1
    assert torch.equal(kept.tensors["w"], torch.ones(2))
    # Only safetensors and JSON are written.
    assert sorted(p.suffix for p in store.directory.iterdir()) == [
        ".json",
        ".safetensors",
    ]


def test_an_optimizer_state_round_trips_through_the_packed_form() -> None:
    import torch

    from piginot.training.parametric_3d_progress import pack_state, unpack_state

    w = torch.nn.Parameter(torch.randn(3, dtype=torch.float64))
    opt = torch.optim.Adam([w], lr=1e-2)
    w.sum().backward()
    opt.step()
    state = {"optimizer": opt.state_dict(), "best": float("inf"), "pair": (1, 2)}
    tensors: dict[str, torch.Tensor] = {}
    doc = pack_state("s", state, tensors)
    back = unpack_state(doc, tensors)
    assert back["best"] == float("inf") and back["pair"] == (1, 2)
    assert set(back["optimizer"]["state"]) == {0}
    for name, value in opt.state_dict()["state"][0].items():
        assert torch.equal(back["optimizer"]["state"][0][name], value)
    assert back["optimizer"]["param_groups"] == opt.state_dict()["param_groups"]


def test_an_anchor_is_kept_exactly(tmp_path: Path) -> None:
    import numpy as np

    store = TrainingProgressStore(tmp_path, "c" * 64)
    key = array_digest(np.arange(6.0).reshape(2, 3), np.array([[0, 1, 2, 3]]))
    values = np.linspace(-1.0, 1.0, 12).reshape(4, 3) / 3.0
    assert store.anchor(key) is None
    store.save_anchor(key, values)
    kept = store.anchor(key)
    assert kept is not None and np.array_equal(kept, values)
    store.clear()
    assert store.anchor(key) is None


def test_without_kept_progress_a_deadline_only_stops(tmp_path: Path) -> None:
    from piginot.cad.parametric_3d import (
        default_holed_block_3d_spec,
        sample_parametric_cad_3d_doe,
    )
    from piginot.training.parametric_3d_engine import (
        Parametric3DPhysicsConfig,
        Parametric3DTrainingConfig,
        train_parametric_3d_operator,
    )

    spec = default_holed_block_3d_spec(mesh_size_mm=10.0)
    doe = sample_parametric_cad_3d_doe(spec, count=2, seed_offset=1)
    with pytest.raises(TrainingStoppedAtTimeLimit) as info:
        train_parametric_3d_operator(
            spec,
            Parametric3DPhysicsConfig(),
            doe.instances,
            training_config=Parametric3DTrainingConfig(epochs=2),
            control=TrainingControl(deadline=0.0),
        )
    assert info.value.progress == {
        "anchors_done": 0,
        "anchors_total": 0,
        "epochs_done": 0,
        "epochs_total": 2,
    }
    assert "kept" not in str(info.value)
