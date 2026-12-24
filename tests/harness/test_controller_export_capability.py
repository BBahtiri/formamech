"""From a stand that was tested to its controller as C code, through the harness."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from piginot.harness import FormaMechAgentHarness, HarnessBudget
from piginot.robotics.controller_code import find_compiler
from piginot.workbench_api.pages import page_for

EXPORT = "export.humanoid_controller_c99"
STAND = {"duration_s": 0.3, "compare_stiff_hold": False}
RECORD = "robots/formamech_demo_biped.controller.json"


def _ok(env: Any) -> dict[str, Any]:
    assert env.ok, env.document().get("error_message")
    assert env.result is not None
    return dict(env.result)


def _biped(tmp_path: Path) -> FormaMechAgentHarness:
    h = FormaMechAgentHarness(tmp_path)
    _ok(h.invoke("robotics.import_robot", {"builtin": "demo_biped_12dof"}))
    return h


def _step(h: FormaMechAgentHarness) -> dict[str, Any]:
    return next(s for s in h.robot_status()["steps"] if s["capability"] == EXPORT)


def test_a_tested_stand_becomes_c_code(tmp_path: Path) -> None:
    assert page_for(EXPORT) == "robotics"
    h = _biped(tmp_path)
    early = h.invoke(EXPORT, {})
    assert not early.ok
    assert "control.humanoid_walk" in str(early.document()["error_message"])
    assert _step(h)["missing"]

    push = {"force_n": [40.0, 0.0, 0.0], "start_s": 0.05}
    run = h.invoke("control.humanoid_stand", {**STAND, "push": push})
    assert _ok(run)["controller"] == {"file": RECORD, "next_step": EXPORT}
    assert RECORD in run.artifact_paths and EXPORT in run.allowed_next_actions
    kept = (tmp_path / RECORD).read_bytes()
    assert json.loads(kept)["arguments"] == {"duration_s": 0.3, "push": push}

    # A stand that falls leaves the one that got there.
    harder = {**STAND, "push": {**push, "force_n": [3000.0, 0.0, 0.0]}}
    fell = _ok(h.invoke("control.humanoid_stand", harder))
    assert not fell["balance"]["stood"] and "controller" not in fell
    assert (tmp_path / RECORD).read_bytes() == kept

    env = h.invoke(EXPORT, {})
    doc = _ok(env)
    root = tmp_path / "exports" / "controller" / "formamech_demo_biped_stand"
    assert (root / "controller" / "controller.c").is_file()
    assert len(env.artifact_paths) == len(doc["files"]) + 1
    assert doc["tested_in"]["text"] == "stood for 0.3 s"
    assert doc["checks"]["compiled"] is (find_compiler() is not None)
    assert "a push of 40 N" in (root / "README.md").read_text("utf-8")
    step = _step(h)
    assert step["state"] == "done" and "exports/controller" in step["detail"]


def test_a_changed_robot_or_sole_needs_the_run_again(tmp_path: Path) -> None:
    h = _biped(tmp_path)
    held = {"left_ankle_roll_joint": 0.0}
    _ok(h.invoke("control.humanoid_stand", {**STAND, "locked_joints": held}))
    record = json.loads((tmp_path / RECORD).read_text("utf-8"))
    doc = _ok(h.invoke(EXPORT, {"package_name": "one_ankle"}))
    assert [j["joint"] for j in doc["held_joints"]] == list(held)
    assert len(doc["joints"]) == 11

    record["arguments"]["soft_soles"] = True
    record["sole_receipt_sha256"] = "0" * 64
    (tmp_path / RECORD).write_text(json.dumps(record), encoding="utf-8")
    assert "robotics.sole_pad" in str(h.invoke(EXPORT, {}).document()["error_message"])
    sole = tmp_path / RECORD.replace(".controller.", ".sole.")
    sole.write_text(json.dumps({"receipt_sha256": "1" * 64}), encoding="utf-8")
    env = h.invoke(EXPORT, {})
    assert "sole pad was measured again" in str(env.document()["error_message"])

    record["model_sha256"] = "0" * 64
    (tmp_path / RECORD).write_text(json.dumps(record), encoding="utf-8")
    env = h.invoke(EXPORT, {})
    assert "the robot changed" in str(env.document()["error_message"])
    dry = h.invoke(EXPORT, {}, dry_run=True)
    assert "after this stand or walk was tested" in json.dumps(dry.result)
    assert _step(h)["state"] == "out_of_date"


def test_the_c_code_keeps_the_limit_of_the_carried_part(tmp_path: Path) -> None:
    from piginot.geometry.mesh3d import make_brick_tet4_mesh
    from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace

    Workbench3DWorkspace(tmp_path / "study_3d").import_canonical_mesh(
        make_brick_tet4_mesh(80.0, 10.0, 6.0, nx=16, ny=2, nz=2), source="bracket"
    )
    h = FormaMechAgentHarness(
        tmp_path, budget=HarnessBudget(max_fem_solves=8, max_call_wall_time_s=600.0)
    )
    _ok(h.invoke("robotics.import_robot", {"builtin": "demo_biped_12dof"}))
    _ok(
        h.invoke(
            "robotics.mount_part_on_robot",
            {"parent_link": "pelvis", "density_kg_m3": 2700.0},
        )
    )
    brief: dict[str, Any] = {
        "workspace_dir": "study_3d",
        "faces": [
            {"face_tag": "x_min", "role": "clamped"},
            {"face_tag": "x_max", "role": "loaded", "force_n": [0, 0, -1]},
        ],
        "material": {"preset": "aluminium-6061-t6"},
        "safety_factor_target": 1.5,
    }
    _ok(h.invoke("cad.set_design_brief_3d", brief))
    limits = {"allowable_von_mises_mpa": 12.6, "safety_factor": 1.5}
    stand = {
        **STAND,
        "push": {"force_n": [0.0, 40.0, 0.0], "start_s": 0.05},
        "payload": {"link": "formamech_part", "mass_kg": 0.5, "offset_mm": [80, 5, 3]},
        "part_health": True,
        "part_health_settings": {**limits, "service_runs": 2.0e4},
    }
    dry = h.invoke("control.humanoid_stand", stand, dry_run=True)
    assert dry.ok and dry.document()["result"]["estimated_fem_solves"] == 1
    run = _ok(h.invoke("control.humanoid_stand", stand))
    health = run["part_health"]
    assert health["limits"]["stress_limit_mpa"] == pytest.approx(8.4)
    assert health["fatigue"]["service_runs"] == 2.0e4
    assert health["gate"]["kind"] == "stand"
    kept = health["gate"]["controller"]
    assert kept["held_utilisation"] == pytest.approx(0.85, abs=0.01)
    stood = next(
        s
        for s in h.robot_status()["steps"]
        if s["capability"] == "control.humanoid_stand"
    )
    assert "part" in stood["detail"]

    doc = _ok(h.invoke(EXPORT, {}))
    assert doc["part"]["limit_mpa"] == pytest.approx(8.4)
    assert doc["part"]["carried_kg"] == 0.5
    if find_compiler() is not None:
        assert 0.0 < doc["checks"]["native"]["peak_part_share"] < 1.0
    config = (
        tmp_path / doc["output_dir"] / doc["package"] / "controller" / "robot_config.h"
    )
    assert "#define FMC_PART_NODES 0 " not in config.read_text("utf-8")

    # A walk that slows down for the part is exported at the pace that the part survives.
    walk = {
        **{k: stand[k] for k in ("payload", "part_health")},
        **{"steps": 2, "step_length_mm": 100, "single_support_s": 0.4},
        "part_health_settings": {**limits, "allowable_von_mises_mpa": 10.65},
    }
    run = _ok(h.invoke("control.humanoid_walk", walk))
    pace = run["part_health"]["gate"]["pace"]
    assert pace["tried"][0]["single_support_s"] == 0.4 and pace["times_longer"] > 1.0
    assert run["gait"]["single_support_s"] == pace["tried"][-1]["single_support_s"]
    record = json.loads((tmp_path / RECORD).read_text("utf-8"))
    for of_step in ("single_support_s", "double_support_s"):
        assert record["arguments"][of_step] == run["gait"][of_step]
    if find_compiler() is not None:
        checks = _ok(h.invoke(EXPORT, {}))["checks"]
        assert checks["native"]["steps_completed"] == 2
    asked = {**walk["part_health_settings"], "slow_down": False}
    run = _ok(
        h.invoke("control.humanoid_walk", {**walk, "part_health_settings": asked})
    )
    assert run["part_health"]["gate"]["pace"] is None and not run["walk"]["walked"]

    # The limit belongs to the brief it was computed from.
    _ok(h.invoke("cad.set_design_brief_3d", {**brief, "safety_factor_target": 3.0}))
    changed = h.invoke(EXPORT, {})
    assert "design brief" in str(changed.document()["error_message"])

    # The robot stood, but the push took the part over a lower limit.
    lower = {**limits, "allowable_von_mises_mpa": 9.0}
    run = _ok(
        h.invoke("control.humanoid_stand", {**stand, "part_health_settings": lower})
    )
    assert run["balance"]["stood"] and run["part_health"]["verdict"] == "FAIL"
    over = h.invoke(EXPORT, {})
    assert "of its stress limit in the run" in str(over.document()["error_message"])

    # Watched only: the exported controller does not know the part.
    watched = {**stand, "part_health_settings": {**limits, "hold_in_controller": False}}
    run = _ok(h.invoke("control.humanoid_stand", watched))
    assert run["part_health"]["gate"]["controller"] is None
    record = json.loads((tmp_path / RECORD).read_text("utf-8"))
    assert record.get("part") is None


def test_the_export_stays_in_the_project(tmp_path: Path) -> None:
    h = _biped(tmp_path)
    _ok(h.invoke("control.humanoid_stand", STAND))
    assert not h.invoke(EXPORT, {"output_dir": "../elsewhere"}).ok
    assert not (tmp_path.parent / "elsewhere").exists()
    with pytest.raises(AssertionError):
        _ok(h.invoke(EXPORT, {"package_name": "../up"}))


FIXTURE = (
    Path(__file__).resolve().parents[2]
    / "frontend/workbench/src/__tests__/controllerCode.fixture.json"
)


def _shape(doc: Any) -> Any:
    """The keys of a result, without its values."""
    if isinstance(doc, dict):
        return {k: _shape(v) for k, v in doc.items()}
    if isinstance(doc, list):
        return [_shape(doc[0])] if doc else []
    return None


@pytest.mark.skipif(find_compiler() is None, reason="needs gcc or clang")
def test_the_frontend_fixture_has_the_fields_the_export_returns(tmp_path: Path) -> None:
    """The Workbench view is tested on ``controllerCode.fixture.json``; keep it in step.

    If this fails after a change to the result, regenerate the fixture with the same calls and
    update ``ControllerCode`` in ``frontend/workbench/src/lib/robotExports.ts``.
    """
    pytest.importorskip("mujoco")
    h = _biped(tmp_path)
    walk = _ok(h.invoke("control.humanoid_walk", {"steps": 2}))
    assert walk["controller"]["file"] == RECORD
    doc = _ok(h.invoke(EXPORT, {"mujoco_check": True}))
    assert doc["checks"]["mujoco"]["steps_completed"] == 2
    times = doc["checks"]["step_time_ms"]
    assert 0.0 <= times["mean"] <= times["max"] and times["available"] == 2.0
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert _shape(json.loads(json.dumps(doc))) == _shape(fixture)
