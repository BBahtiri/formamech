"""``robotics.contact_log_check`` in a project: with and without a robot, and in its status."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from piginot.harness import FormaMechAgentHarness
from piginot.workbench_api.pages import page_for
from piginot.workbench_api.validation_examples import example_document
from tests.robotics.test_fingertip import _hertz_law

FIXTURE = (
    Path(__file__).resolve().parents[2]
    / "frontend/workbench/src/__tests__/contactLog.fixture.json"
)
CHECK = "robotics.contact_log_check"


def _ok(h: FormaMechAgentHarness, name: str, args: dict[str, Any]) -> dict[str, Any]:
    env = h.invoke(name, args)
    assert env.ok, (env.error_code, env.error_message)
    return dict(env.result)


@pytest.fixture
def project(tmp_path: Path) -> FormaMechAgentHarness:
    (tmp_path / "log.json").write_text(json.dumps(example_document("wrench_trace")))
    return FormaMechAgentHarness(tmp_path)


def _step(h: FormaMechAgentHarness) -> dict[str, Any]:
    return next(s for s in h.robot_status()["steps"] if s["capability"] == CHECK)


def test_an_imported_log_leads_to_the_check(project: FormaMechAgentHarness) -> None:
    trace = _ok(project, "robotics.import_wrench_trace", {"input_path": "log.json"})
    assert trace["next_steps"] == [CHECK] and trace["has_commanded_position"]
    doc = _ok(project, CHECK, {"input_path": trace["input_path"]})
    assert page_for(CHECK) == "robotics"
    assert doc["verdict"] == "slip_and_jam" and doc["robot"] is None
    assert doc["slip"]["friction_from"] == "default"
    # The Workbench view is tested on this result; record it again when a field changes, and
    # update frontend/workbench/src/lib/contactLog.ts.
    recorded = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert recorded.keys() == doc.keys()
    for part in ("log", "contact", "slip", "jam", "settings", "series"):
        assert recorded[part].keys() == doc[part].keys(), part
    assert recorded["slip"]["events"][0].keys() == doc["slip"]["events"][0].keys()
    assert recorded["jam"]["events"][0].keys() == doc["jam"]["events"][0].keys()


def test_with_a_robot_the_log_is_a_step_of_its_status(
    project: FormaMechAgentHarness, tmp_path: Path
) -> None:
    _ok(project, "robotics.import_robot", {"builtin": "demo_arm_6dof"})
    open_step = _step(project)
    assert open_step["state"] == "to_do" and open_step["optional"]
    # It waits for a log, so it is not offered as the next thing to run.
    assert [m["kind"] for m in open_step["missing"]] == ["contact_wrench_log"]

    assert _ok(project, CHECK, {"input_path": "log.json"})["robot"] is not None
    step = _step(project)
    assert step["state"] == "check"
    assert step["detail"] == "slipped once and jammed once"

    # More sideways force than that friction carries: slip cannot be told, the jam still can.
    slippery = {"input_path": "log.json", "friction_mu": 0.2}
    assert _ok(project, CHECK, slippery)["verdict"] == "jam"
    assert _step(project)["detail"] == "jammed once"
    unclear = {**slippery, "jam_behind_mm": 50.0}
    assert _ok(project, CHECK, unclear)["verdict"] == "slip_unclear"
    assert _step(project)["state"] == "check"
    assert "more than friction 0.2 allows" in _step(project)["detail"]
    calm = {"input_path": "log.json", "friction_mu": 0.9, "jam_behind_mm": 50.0}
    _ok(project, CHECK, calm)
    done = _step(project)
    assert done["state"] == "done"
    assert done["detail"] == "no slip in 2 s of contact, no jam"

    log = tmp_path / "log.json"
    log.write_text(log.read_text() + "\n")
    assert _step(project)["state"] == "out_of_date"
    # A robot file that was deleted does not stop the check of a log.
    (tmp_path / "robots/formamech_demo_arm.robot.json").unlink()
    assert _ok(project, CHECK, {"input_path": "log.json"})["robot"] is None


def test_the_robots_own_fingertip_sets_the_limit(
    project: FormaMechAgentHarness, tmp_path: Path
) -> None:
    args = {"input_path": "log.json", "own_fingertip": True}
    assert not project.invoke(CHECK, args).ok
    _ok(project, "robotics.import_robot", {"builtin": "demo_arm_6dof"})
    missing = project.invoke(CHECK, args)
    assert not missing.ok and "robotics.fingertip_pad" in str(missing.error_message)
    law = tmp_path / "robots/formamech_demo_arm.fingertip.json"
    law.write_text(json.dumps(_hertz_law()))
    slip = _ok(project, CHECK, args)["slip"]
    assert slip["limit"] == "own_fingertip" and slip["friction_from"] == "own_fingertip"
    assert slip["fingertip_receipt_sha256"] == "0" * 64
    # The same press holds less on the pad than friction alone says.
    alone = _ok(project, CHECK, {"input_path": "log.json"})["slip"]
    assert slip["press_with_at_least_n"] > alone["press_with_at_least_n"]


def test_a_log_that_is_not_there_is_refused_and_blocks_a_plan(
    project: FormaMechAgentHarness,
) -> None:
    for path in ("nowhere.csv", "../../etc/passwd"):
        assert not project.invoke(CHECK, {"input_path": path}).ok
    ready = [{"capability": CHECK, "arguments": {"input_path": "log.json"}}]
    assert project.check_plan(ready)["verdict"] == "READY"
    blocked = [{"capability": CHECK, "arguments": {"input_path": "nowhere.csv"}}]
    assert project.check_plan(blocked)["verdict"] == "BLOCKED"
