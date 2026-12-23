"""From a stand that was tested to its controller as C code, through the harness."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from piginot.harness import FormaMechAgentHarness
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
