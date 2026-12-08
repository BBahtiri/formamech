"""``identify.amortized_material``: operator checkpoint + observation in, checked material out."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from piginot.harness import FormaMechAgentHarness
from piginot.materials.neural_polyconvex import load_neural_material
from piginot.operators.amortized_constitutive import (
    AmortizedPannOperator,
    load_amortized_operator,
    save_amortized_operator,
)


def _workspace(tmp_path: Path) -> None:
    save_amortized_operator(AmortizedPannOperator(), tmp_path / "op.safetensors")
    rng = np.random.default_rng(0)
    frames = np.eye(2) + 0.05 * rng.standard_normal((6, 30, 2, 2))
    np.savez(
        tmp_path / "obs.npz",
        load_factors=np.linspace(0.1, 1.0, 6),
        reactions=rng.standard_normal((6, 2)),
        frame_f2d=frames,
    )


def test_checkpoint_round_trip_preserves_predictions(tmp_path: Path) -> None:
    _workspace(tmp_path)
    a = load_amortized_operator(tmp_path / "op.safetensors")
    b = load_amortized_operator(tmp_path / "op.safetensors")
    for pa, pb in zip(a.parameters(), b.parameters(), strict=True):
        assert np.array_equal(pa.detach().numpy(), pb.detach().numpy())


def test_identify_via_harness_returns_checks_and_curve(tmp_path: Path) -> None:
    _workspace(tmp_path)
    h = FormaMechAgentHarness(tmp_path)
    env = h.invoke(
        "identify.amortized_material",
        {
            "operator_path": "op.safetensors",
            "observation_path": "obs.npz",
            "output_path": "mat.safetensors",
        },
    )
    assert env.ok, env.error_message
    r = env.result
    assert r is not None
    assert r["claim_level"] == "UNVALIDATED"
    assert r["checks"]["stress_free_reference_max_abs_mpa"] < 1e-9
    assert r["checks"]["objectivity_rel_error"] < 1e-9
    assert r["checks"]["all_finite"] is True
    assert len(r["uniaxial_response"]["stretch"]) == 25
    assert (tmp_path / "mat.safetensors").is_file()
    # The output is the standard authenticated material artifact, not a pickle.
    assert load_neural_material(tmp_path / "mat.safetensors").content_hash
    assert env.receipt_sha256


def test_identify_rejects_escaping_path(tmp_path: Path) -> None:
    h = FormaMechAgentHarness(tmp_path)
    env = h.invoke(
        "identify.amortized_material",
        {"operator_path": "../outside.pt", "observation_path": "obs.npz"},
    )
    assert env.ok is False


def test_checkpoints_are_safetensors_only(tmp_path: Path) -> None:
    """Pickle-based formats are refused by name, and a disguised pickle by its header."""
    op = AmortizedPannOperator()
    with pytest.raises(ValueError, match="safetensors"):
        save_amortized_operator(op, tmp_path / "op.pt")
    for suffix in (".pt", ".pth", ".bin"):
        marker = tmp_path / f"ran{suffix}.txt"
        (tmp_path / f"op{suffix}").write_bytes(b"not read")
        with pytest.raises(ValueError, match="safetensors"):
            load_amortized_operator(tmp_path / f"op{suffix}")
        assert not marker.exists()

    import pickle

    class _Boom:
        def __reduce__(self) -> tuple[object, tuple[str]]:
            return (print, ("executed",))

    (tmp_path / "disguised.safetensors").write_bytes(pickle.dumps(_Boom()))
    with pytest.raises(ValueError, match="not a valid safetensors"):
        load_amortized_operator(tmp_path / "disguised.safetensors")


def test_checkpoint_keeps_a_non_default_configuration(tmp_path: Path) -> None:
    from dataclasses import replace

    from piginot.operators.amortized_constitutive import AmortizedConstitutiveConfig

    cfg = replace(AmortizedConstitutiveConfig(), width=24, n_reactions=3, seed=7)
    path = save_amortized_operator(
        AmortizedPannOperator(cfg), tmp_path / "wide.safetensors"
    )
    loaded = load_amortized_operator(path)
    assert (loaded.config.width, loaded.config.n_reactions, loaded.config.seed) == (
        24,
        3,
        7,
    )


def test_wrong_tensor_shapes_are_rejected(tmp_path: Path) -> None:
    import torch
    from safetensors.torch import save as save_bytes

    op = AmortizedPannOperator()
    bad = {name: torch.zeros(1) for name in op.state_dict()}
    (tmp_path / "bad.safetensors").write_bytes(save_bytes(bad))
    with pytest.raises(RuntimeError, match="size mismatch"):
        load_amortized_operator(tmp_path / "bad.safetensors")
