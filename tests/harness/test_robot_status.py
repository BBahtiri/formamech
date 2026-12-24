"""The robot card: what was run on a robot, what no longer fits it, and what comes next."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from piginot.harness import FormaMechAgentHarness
from piginot.harness.artifacts import ROBOT_ARTIFACT_IO
from piginot.harness.catalog import build_default_registry
from piginot.harness.contracts import CapabilityDomain
from piginot.harness.robot_status import FLOW
from piginot.workbench_api.pages import page_for

ARM = "robots/formamech_demo_arm.robot.json"
POSE = {"joint_positions": [0, 45, -100, 0, -35, 0], "payload_kg": 2}
SWING = {
    "start_joint_positions": [0, 45, -100, 0, -35, 0],
    "target_joint_positions": [10, 45, -100, 0, -35, 0],
    "floor_z_mm": 0,
    "steps": 20,
}


def _ok(h: FormaMechAgentHarness, name: str, args: dict[str, Any] | None = None) -> Any:
    env = h.invoke(name, args or {})
    assert env.ok, env.error_message
    return env


def _steps(h: FormaMechAgentHarness, robot: str | None = None) -> dict[str, Any]:
    return {s["capability"]: s for s in h.robot_status(robot)["steps"]}


@pytest.fixture
def arm(tmp_path: Path) -> FormaMechAgentHarness:
    h = FormaMechAgentHarness(tmp_path)
    _ok(h, "robotics.import_robot", {"builtin": "demo_arm_6dof"})
    return h


def _rub(h: FormaMechAgentHarness, root: Path) -> None:
    """Change the saved robot the way a fitted drive does."""
    from piginot.contracts.canonical import canonical_json_bytes
    from piginot.robotics.robot_model import RobotModel

    doc = json.loads((root / ARM).read_text())
    doc.pop("model_sha256")
    doc["joints"][1]["friction"] = 1.5
    model = RobotModel.from_document(doc)
    (root / ARM).write_bytes(canonical_json_bytes(model.document()))


def test_an_empty_project_asks_for_a_robot(tmp_path: Path) -> None:
    h = FormaMechAgentHarness(tmp_path)
    doc = _ok(h, "robotics.robot_status").result
    assert doc["robot"] is None
    assert [n["capability"] for n in doc["next_steps"]] == ["robotics.import_robot"]


def test_a_fresh_arm_has_its_steps_open_and_no_humanoid_ones(
    arm: FormaMechAgentHarness,
) -> None:
    doc = arm.robot_status()
    assert doc["robot"]["file"] == ARM and doc["robot"]["joints"] == 6
    steps = _steps(arm)
    assert steps["robotics.import_robot"]["state"] == "done"
    assert steps["robotics.robot_pose"]["state"] == "to_do"
    assert not {"control.humanoid_stand", "robotics.sole_pad"} & set(steps)
    # The heat check repeats a run, so it waits for one and says which steps record it.
    (missing,) = steps["robotics.motor_heat"]["missing"]
    assert missing["kind"] == "robot_run"
    assert "control.robot_mpc_track" in missing["made_by"]
    offered = [n["capability"] for n in doc["next_steps"]]
    assert offered[:2] == ["robotics.robot_pose", "control.robot_mpc_track"]
    assert "robotics.motor_heat" not in offered


def test_a_biped_gets_the_steps_on_its_feet(tmp_path: Path) -> None:
    h = FormaMechAgentHarness(tmp_path)
    _ok(h, "robotics.import_robot", {"builtin": "demo_biped_12dof"})
    steps = _steps(h)
    assert h.robot_status()["robot"]["stands"]
    assert {"control.humanoid_stand", "control.humanoid_walk"} <= set(steps)
    assert "control.robot_mpc_track" not in steps


def test_a_run_without_the_safety_filter_does_not_count_as_a_filtered_one(
    arm: FormaMechAgentHarness,
) -> None:
    _ok(arm, "control.robot_mpc_track", {**SWING, "safety_filter": False})
    row = _steps(arm)["control.robot_mpc_track"]
    assert row["state"] == "check"
    assert row["detail"].startswith("run without the safety filter, ")


def test_a_run_whose_result_was_deleted_says_so(
    arm: FormaMechAgentHarness, tmp_path: Path
) -> None:
    _ok(arm, "robotics.robot_pose", POSE)
    for stored in arm.session_dir.glob("results/*"):
        stored.unlink()
    row = _steps(arm)["robotics.robot_pose"]
    assert (row["state"], row["detail"]) == (
        "done",
        "its result is no longer in the project",
    )


def test_a_result_of_another_version_asks_for_a_new_run(
    arm: FormaMechAgentHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ok(arm, "robotics.robot_pose", POSE)
    monkeypatch.setattr(arm, "_stored_result", lambda _sha: {"dynamics": {}, "old": 1})
    assert (
        _steps(arm)["robotics.robot_pose"]["state"] == "done"
    )  # no masses, no verdict
    monkeypatch.setattr(
        arm, "_stored_result", lambda _sha: {"dynamics": {"available": True}}
    )
    row = _steps(arm)["robotics.robot_pose"]
    assert row["state"] == "out_of_date"
    assert "another version" in row["detail"]


def test_a_broken_robot_file_does_not_fail_other_calls(
    arm: FormaMechAgentHarness, tmp_path: Path
) -> None:
    saved = next(tmp_path.glob("robots/*.robot.json"))
    saved.write_text("{", encoding="utf-8")
    with pytest.raises(ValueError, match="not a robot saved by"):
        arm.robot_status()
    env = _ok(arm, "robotics.import_robot", {"builtin": "demo_biped_12dof"})
    assert "robotics.robot_pose" in env.allowed_next_actions
    broken = arm.invoke("robotics.robot_status", {"robot": f"robots/{saved.name}"})
    assert not broken.ok
    assert broken.allowed_next_actions


def test_a_run_is_done_with_its_answer_until_the_robot_changes(
    arm: FormaMechAgentHarness, tmp_path: Path
) -> None:
    _ok(arm, "robotics.robot_pose", POSE)
    _ok(arm, "control.robot_mpc_track", SWING)
    steps = _steps(arm)
    assert steps["robotics.robot_pose"]["state"] == "done"
    assert steps["robotics.robot_pose"]["detail"].startswith("holds 2 kg, at most 23.1")
    assert steps["control.robot_mpc_track"]["state"] == "done"
    assert steps["robotics.motor_heat"]["missing"] == []

    _rub(arm, tmp_path)
    steps = _steps(arm)
    for name in ("robotics.robot_pose", "control.robot_mpc_track"):
        assert steps[name]["state"] == "out_of_date"
        assert steps[name]["detail"] == "the robot changed since"
    # The recorded run was of the robot before the change, so the heat check waits again.
    (missing,) = steps["robotics.motor_heat"]["missing"]
    assert missing["status"] == "stale"
    offered = arm.robot_status()["next_steps"]
    assert offered[0]["capability"] == "robotics.robot_pose"
    assert "out of date" in offered[0]["why"]


def test_a_mounted_part_is_done_until_it_is_meshed_again(
    arm: FormaMechAgentHarness,
) -> None:
    mount = "robotics.mount_part_on_robot"
    _ok(arm, "cad.generate_sample_3d", {"template": "box", "mesh_size_mm": 9.0})
    _ok(arm, mount, {"density_kg_m3": 2700.0})
    row = _steps(arm)[mount]
    assert row["state"] == "done"
    assert row["detail"].endswith("kg on tool_tip")
    assert mount not in [n["capability"] for n in arm.robot_status()["next_steps"]]

    _ok(arm, "cad.generate_sample_3d", {"template": "box", "mesh_size_mm": 7.0})
    row = _steps(arm)[mount]
    assert row["state"] == "out_of_date"
    assert row["detail"].endswith("the part was meshed again since")


def test_a_changed_part_is_named_once_with_its_mesh(
    arm: FormaMechAgentHarness, tmp_path: Path
) -> None:
    box = {"template": "box", "mesh_size_mm": 9.0}
    _ok(arm, "cad.generate_sample_3d", box)
    step = "export.robot_model"
    _ok(arm, "robotics.mount_part_on_robot", {"density_kg_m3": 2700.0})
    _ok(arm, step, {"output_dir": "out"})
    assert _steps(arm)[step]["state"] == "done"

    mesh = tmp_path / "study_3d/geometry_3d/mesh_3d.json"
    before = mesh.read_text(encoding="utf-8")
    mesh.write_text(before + "\n", encoding="utf-8")
    assert _steps(arm)[step]["detail"] == (
        "the study_3d/geometry_3d/mesh_3d.json changed since"
    )
    preview = tmp_path / "study_3d/geometry_3d/preview_3d.json"
    preview.write_text(preview.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert _steps(arm)[step]["detail"] == "the meshed part changed since"


def test_a_move_that_stops_short_is_a_check(arm: FormaMechAgentHarness) -> None:
    far = {**SWING, "target_joint_positions": [60, 45, -100, 0, -35, 0], "steps": 5}
    _ok(arm, "control.robot_mpc_track", far)
    row = _steps(arm)["control.robot_mpc_track"]
    assert row["state"] == "check"
    assert row["detail"].endswith("° short of the target")


def test_an_answer_of_no_is_a_check_not_done(arm: FormaMechAgentHarness) -> None:
    _ok(arm, "robotics.robot_pose", {**POSE, "payload_kg": 60})
    row = _steps(arm)["robotics.robot_pose"]
    assert row["state"] == "check"
    assert row["detail"].startswith("cannot hold 60 kg")


def test_a_failed_or_dry_run_does_not_count(arm: FormaMechAgentHarness) -> None:
    arm.invoke("robotics.robot_pose", POSE, dry_run=True)
    assert not arm.invoke("robotics.robot_pose", {"joint_positions": [0]}).ok
    assert _steps(arm)["robotics.robot_pose"]["state"] == "to_do"


def test_a_robotics_call_offers_the_steps_still_open(
    arm: FormaMechAgentHarness,
) -> None:
    after = _ok(arm, "robotics.robot_pose", POSE).allowed_next_actions
    assert after[0] == "control.robot_mpc_track"
    assert "robotics.robot_pose" not in after
    after = _ok(arm, "control.robot_mpc_track", SWING).allowed_next_actions
    assert after[0] == "robotics.motor_heat"


def test_two_robots_keep_their_own_state_and_either_can_be_current(
    arm: FormaMechAgentHarness,
) -> None:
    _ok(arm, "robotics.robot_pose", POSE)
    _ok(arm, "robotics.import_robot", {"builtin": "demo_arm_6dof", "name": "second"})
    doc = arm.robot_status()
    assert doc["robot"]["file"] == "robots/second.robot.json"
    assert doc["robots"] == [ARM, "robots/second.robot.json"]
    assert _steps(arm)["robotics.robot_pose"]["state"] == "to_do"
    assert _steps(arm, ARM)["robotics.robot_pose"]["state"] == "done"
    _ok(arm, "robotics.robot_status", {"robot": ARM, "make_current": True})
    assert arm.robot_status()["robot"]["file"] == ARM


def test_a_robot_that_is_not_there_is_refused(arm: FormaMechAgentHarness) -> None:
    env = arm.invoke("robotics.robot_status", {"robot": "robots/none.robot.json"})
    assert not env.ok and env.error_code == "RESOURCE_NOT_FOUND"


def test_robotics_is_a_category_and_every_step_declares_its_files() -> None:
    reg = build_default_registry()
    names = {
        n for n in reg.names() if reg.get(n)[0].domain is CapabilityDomain.ROBOTICS
    }
    assert {n for n in reg.names() if page_for(n) == "robotics"} == names
    for step in FLOW:
        assert step.capability in names, step.capability
        assert reg.get(step.capability)[0].needs is not None
    # What runs only on built-in plants has nothing to declare; all the others do.
    plants = names - set(ROBOT_ARTIFACT_IO)
    assert plants == {
        "control.filter_rollout_cbf",
        "control.mpc_track",
        "control.soft_finger_self_check",
        "control.steer_tendon_arm_clik",
        "control.tactile_slip_sweep",
    }


def test_a_plan_from_robot_file_to_motor_heat_is_checked(tmp_path: Path) -> None:
    h = FormaMechAgentHarness(tmp_path)
    plan = [
        {
            "capability": "robotics.import_robot",
            "arguments": {"builtin": "demo_arm_6dof"},
        },
        {"capability": "control.robot_mpc_track", "arguments": SWING},
        {"capability": "robotics.motor_heat", "arguments": {}},
    ]
    report = h.check_plan(plan)
    assert report["verdict"] == "READY", report["problems"]
    assert report["steps"][0]["produces"][0]["path"] == ARM
    run = report["steps"][1]["produces"][0]["path"]
    assert run == "robots/formamech_demo_arm.run.csv"
    # Without the run, the check names what is missing and what makes it.
    report = h.check_plan([plan[0], plan[2]])
    assert report["verdict"] == "BLOCKED"
    assert "control.robot_mpc_track" in report["problems"][0]


def test_a_plan_that_changes_the_robot_outdates_the_run_before_it(
    arm: FormaMechAgentHarness, tmp_path: Path
) -> None:
    _ok(arm, "control.robot_mpc_track", SWING)
    log = tmp_path / "measured.csv"
    log.write_text("time_s\n")
    fit = {
        "capability": "robotics.identify_joint_drives",
        "arguments": {"log_path": "measured.csv"},
    }
    heat: dict[str, Any] = {"capability": "robotics.motor_heat", "arguments": {}}
    report = arm.check_plan([fit, heat])
    assert report["verdict"] == "BLOCKED"
    assert "changes the robot" in report["problems"][0]
    fit["arguments"] = {"log_path": "measured.csv", "apply_to_robot": False}
    assert arm.check_plan([fit, heat])["verdict"] == "READY"


def test_the_ledger_records_which_robot_a_run_was_of(
    arm: FormaMechAgentHarness,
) -> None:
    _ok(arm, "control.robot_mpc_track", SWING)
    entry = arm.read_ledger()[-1]
    assert [(r["kind"], r["path"]) for r in entry["used_files"]] == [("robot", ARM)]
    kinds = {r["path"]: r.get("kind") for r in entry["generated_files"]}
    assert kinds["robots/formamech_demo_arm.run.csv"] == "robot_run"


@pytest.mark.parametrize(
    ("text", "saved"),
    [
        ('<robot version="1" name="My arm">', "robots/My_arm.robot.json"),
        ("<mujoco model='panda'>", "robots/panda.robot.json"),
        ("<mujoco>", "robots/robot.robot.json"),
    ],
)
def test_a_planned_import_knows_where_the_robot_goes(
    tmp_path: Path, text: str, saved: str
) -> None:
    (tmp_path / "r.xml").write_text(text)
    h = FormaMechAgentHarness(tmp_path)
    plan = [
        {"capability": "robotics.import_robot", "arguments": {"robot_path": "r.xml"}},
        {"capability": "robotics.robot_pose", "arguments": {}},
    ]
    report = h.check_plan(plan)
    assert report["steps"][0]["produces"][0]["path"] == saved
    assert report["verdict"] == "READY"
