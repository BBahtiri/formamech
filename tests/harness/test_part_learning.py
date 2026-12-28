"""Teaching the solver the project's part, and the solves that start from it."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from piginot.harness import FormaMechAgentHarness, HarnessBudget
from piginot.harness.artifacts import KIND_INFO, ArtifactKind
from piginot.serving.part_model_3d import PartModel3D
from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace
from tests.rubber_bar_helpers import bar_mesh

TEACH = "surrogate.teach_solver_3d"
SOLVE = "fem.solve_3d_solid"


def _harness(root: Path, **budget: Any) -> FormaMechAgentHarness:
    return FormaMechAgentHarness(root, budget=HarnessBudget(**budget))


def _state(h: FormaMechAgentHarness, push_n: float, **faces: str) -> None:
    env = h.invoke(
        "cad.set_design_brief_3d",
        {
            "workspace_dir": "bar",
            "material": {
                "name": "Silicone rubber",
                "youngs_modulus_mpa": 3.0,
                "poisson_ratio": 0.4,
                "density_g_per_cm3": 1.1,
                "allowable_von_mises_mpa": 5.0,
            },
            "faces": [
                {"face_tag": faces.get("held", "x_min"), "role": "clamped"},
                {
                    "face_tag": faces.get("loaded", "x_max"),
                    "role": "loaded",
                    "force_n": [0, 0, -push_n],
                },
            ],
        },
    )
    assert env.ok, env.error_message


@pytest.fixture
def bar(tmp_path: Path) -> FormaMechAgentHarness:
    h = _harness(tmp_path, max_fem_solves=200)
    Workbench3DWorkspace(tmp_path / "bar").import_canonical_mesh(
        bar_mesh(), source="test"
    )
    _state(h, 4.0)
    return h


def _call(h: FormaMechAgentHarness, name: str, **args: Any) -> dict[str, Any]:
    env = h.invoke(name, {"workspace_dir": "bar", **args})
    assert env.ok and env.result is not None, env.error_message
    return dict(env.result)


def test_every_later_solve_of_the_part_starts_from_the_lesson(
    bar: FormaMechAgentHarness,
) -> None:
    before = _call(bar, SOLVE, snap_mode="off")
    assert "start" not in before
    env = bar.invoke(TEACH, {"workspace_dir": "bar"})
    assert env.ok and env.result is not None, env.error_message
    lesson = env.result
    assert (
        lesson["schema"] == "formamech.taught-solver-3d-v1" and lesson["kept"] is True
    )
    assert env.receipt_sha256 == lesson["model_sha256"]
    training = lesson["training"]
    assert training["solves"] == 16 and len(training["held_out"]) == 4
    cold, trained = (
        training["on_part_mesh"][f"{k}_iterations"] for k in ("cold", "trained")
    )
    assert cold >= 2 * trained
    assert f"about {trained:.0f} iterations instead of {cold:.0f}" in lesson["meaning"]
    assert training["pays_off_after_solves"] >= 1
    assert "never" not in lesson["meaning"] and lesson["limits"]
    # One solve of each member, two of each that is held out, and the first one here.
    assert bar.fem_solves_used == 1 + 16 + 2 * 4
    info = KIND_INFO[ArtifactKind.TAUGHT_SOLVER]
    kept = bar.workspace_root / "bar" / str(info.workspace_file)
    assert json.loads(kept.read_text("utf-8"))["model_sha256"] == env.receipt_sha256
    assert set(env.artifact_paths) == {
        "bar/part_model_3d/model.npz",
        "bar/part_model_3d/report.json",
    }

    after = _call(bar, SOLVE, snap_mode="off")
    assert after["start"]["from"] == "trained_model"
    assert after["start"]["model_sha256"] == env.receipt_sha256
    assert 2 * after["total_newton_iterations"] <= before["total_newton_iterations"]
    assert after["max_displacement_mm"] == pytest.approx(
        before["max_displacement_mm"], rel=1.0e-8
    )
    # The run says which model it used, and can be told not to.
    ledger = (bar.workspace_root / ".formamech-agent").rglob("*.jsonl")
    assert any("part_model_3d/report.json" in p.read_text("utf-8") for p in ledger)
    assert "start" not in _call(bar, SOLVE, snap_mode="off", trained_start="off")


def test_the_part_check_uses_it_for_each_load(bar: FormaMechAgentHarness) -> None:
    # On the mesh the solver was taught on. Finer ones start from the coarser solution.
    once = {"peak_check": "never"}
    plain = _call(bar, "certify.check_part_3d", **once)
    assert all("start" not in s for s in plain["scenarios"])
    _call(bar, TEACH)
    taught = _call(bar, "certify.check_part_3d", **once)
    assert [s["start"]["from"] != "undeformed_part" for s in taught["scenarios"]] == [
        True,
        True,
        True,
    ]
    assert taught["verdict"] == plain["verdict"]
    for a, b in zip(plain["scenarios"], taught["scenarios"], strict=True):
        assert a["peak_von_mises_mpa"] == pytest.approx(
            b["peak_von_mises_mpa"], rel=1.0e-6
        )


def test_another_setup_is_solved_without_it_and_says_so(
    bar: FormaMechAgentHarness,
) -> None:
    _call(bar, TEACH, solves=8, held_out=1)
    _state(bar, 4.0, loaded="z_max")
    start = _call(bar, SOLVE, snap_mode="off")["start"]
    assert start["from"] == "undeformed_part"
    assert "loads in other places" in start["model_does_not_fit"]


def test_a_dry_run_says_what_it_costs_and_when_it_pays_off(
    bar: FormaMechAgentHarness,
) -> None:
    def plan() -> dict[str, Any]:
        env = bar.invoke(TEACH, {"workspace_dir": "bar"}, dry_run=True)
        assert env.ok and env.result is not None, env.error_message
        return dict(env.result)

    first = plan()
    assert first["estimated_fem_solves"] == 16 + 2 * 4
    assert first["details"]["estimated_seconds"] is None
    assert "Run the static stress analysis" in first["details"]["estimate_basis"]
    _call(bar, SOLVE, snap_mode="off")
    second = plan()["details"]
    assert second["estimated_seconds"] > 0.0
    assert second["estimated_pays_off_after_solves"] >= 1
    assert second["part_mesh_solves"] == 0
    assert bar.fem_solves_used == 1


def test_a_changed_model_stops_the_solve_and_says_what_to_do(
    bar: FormaMechAgentHarness,
) -> None:
    _call(bar, TEACH, solves=8, held_out=1)
    weights = bar.workspace_root / "bar" / "part_model_3d" / "model.npz"
    with np.load(weights) as data:
        arrays = {k: np.asarray(data[k]) for k in data.files}
    np.savez(weights, **{**arrays, "nodes": arrays["nodes"] + 1.0})
    env = bar.invoke(SOLVE, {"workspace_dir": "bar"})
    assert not env.ok and env.error_message is not None
    assert "trained_start set to off" in env.error_message
    assert _call(bar, SOLVE, trained_start="off")["converged"] is True


def test_a_lesson_out_of_time_goes_on_and_charges_each_solve_once(
    bar: FormaMechAgentHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    from piginot.training import parametric_3d_progress as progress

    rooms = iter([True] * 9 + [False] + [True] * 100)
    monkeypatch.setattr(
        progress.TrainingControl, "room_for_a_solve", lambda _self: next(rooms)
    )
    first = bar.invoke(TEACH, {"workspace_dir": "bar"})
    assert not first.ok and first.error_code == "TRAINING_STOPPED_AT_TIME_LIMIT"
    assert "9 of 20 variations" in first.recovery_hint
    assert first.allowed_next_actions[0] == TEACH
    assert bar.fem_solves_used == 9
    left = bar.invoke(TEACH, {"workspace_dir": "bar"}, dry_run=True)
    assert left.result is not None
    assert left.result["estimated_fem_solves"] == 24 - 9
    assert _call(bar, TEACH)["kept"] is True
    assert bar.fem_solves_used == 24


def test_more_solves_than_are_left_are_refused_before_the_first(tmp_path: Path) -> None:
    h = _harness(tmp_path, max_fem_solves=20)
    Workbench3DWorkspace(tmp_path / "bar").import_canonical_mesh(
        bar_mesh(), source="test"
    )
    _state(h, 4.0)
    env = h.invoke(TEACH, {"workspace_dir": "bar"})
    assert not env.ok and env.error_code == "BUDGET_OR_RESOURCE_LIMIT"
    assert h.fem_solves_used == 0


def test_a_lesson_that_led_elsewhere_is_not_kept(
    bar: FormaMechAgentHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    from piginot.training import part_model_3d

    compared = part_model_3d._compare

    def another_shape(*args: Any) -> dict[str, Any]:
        return {**compared(*args), "difference": 0.4}

    monkeypatch.setattr(part_model_3d, "_compare", another_shape)
    lesson = _call(bar, TEACH, solves=8, held_out=1)
    assert lesson["kept"] is False
    assert "more than one equilibrium" in lesson["meaning"]
    assert "load_to" in lesson["warnings"][0]
    assert not (bar.workspace_root / "bar" / "part_model_3d").exists()


def test_a_fine_part_is_taught_on_a_coarser_mesh_of_its_cad_file(
    tmp_path: Path,
) -> None:
    h = _harness(tmp_path, max_fem_solves=40)
    made = h.invoke(
        "cad.generate_sample_3d",
        {"workspace_dir": "bar", "lx": 40, "ly": 10, "lz": 10, "mesh_size_mm": 2.8},
    )
    assert made.ok and made.result is not None, made.error_message
    listed = h.invoke("cad.list_faces_3d", {"workspace_dir": "bar"})
    assert listed.result is not None
    at = {tuple(f["bbox_sides"]): f["face_tag"] for f in listed.result["faces"]}
    _state(h, 1.0, held=at[("x_min",)], loaded=at[("x_max",)])
    lesson = _call(h, TEACH, solves=8, held_out=1, training_nodes=800)
    own = lesson["training"]["on_part_mesh"]
    assert lesson["training"]["nodes"] < 0.6 * own["nodes"]
    assert own["nodes"] == made.result["node_count"]
    assert own["measured"] is True and own["difference"] < 1.0e-8
    assert own["trained_iterations"] < own["cold_iterations"]
    assert h.fem_solves_used == 8 + 2 + 2
    assert PartModel3D.load(tmp_path / "bar" / "part_model_3d") is not None
