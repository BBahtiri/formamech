"""Plan a run, simulate its log, fit the drives: the joint-drive capabilities end to end."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from piginot.harness import FormaMechAgentHarness, HarnessBudget
from piginot.workbench_api.pages import page_for

CAPABILITIES = (
    "robotics.design_joint_excitation",
    "robotics.simulate_joint_log",
    "robotics.identify_joint_drives",
)
FIXTURE = (
    Path(__file__).resolve().parents[2]
    / "frontend"
    / "workbench"
    / "src"
    / "__tests__"
    / "jointDrives.fixture.json"
)
# A short run keeps the test quick; the Workbench default is two periods of 8 s.
PLAN = {"unload_joints": ["shoulder_lift"], "period_s": 4, "periods": 1}


def _ok(env: Any) -> dict[str, Any]:
    assert env.ok, env.document().get("error_message")
    assert env.result is not None
    return dict(env.result)


@pytest.fixture(scope="module")
def flow(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    root = tmp_path_factory.mktemp("drives")
    h = FormaMechAgentHarness(root)
    _ok(h.invoke("robotics.import_robot", {"builtin": "demo_arm_6dof"}))
    before = json.loads((root / "robots/formamech_demo_arm.robot.json").read_text())
    out: dict[str, Any] = {"harness": h, "root": root, "before": before}
    out["excitation"] = _ok(h.invoke("robotics.design_joint_excitation", PLAN))
    out["simulated"] = _ok(
        h.invoke(
            "robotics.simulate_joint_log", {"harmonic_drive_joints": ["shoulder_lift"]}
        )
    )
    out["fit"] = _ok(h.invoke("robotics.identify_joint_drives", {}))
    return out


def test_registered_on_the_robotics_page(tmp_path: Path) -> None:
    h = FormaMechAgentHarness(tmp_path)
    for name in CAPABILITIES:
        spec, _ = h.registry.get(name)
        assert spec.cost_class.value == "ZERO_SOLVE"
        assert page_for(name) == "robotics"


def test_the_plan_is_a_csv_for_the_robot_and_says_what_to_log(
    flow: dict[str, Any],
) -> None:
    ex = flow["excitation"]
    root: Path = flow["root"]
    csv = (root / ex["excitation_file"]).read_text().splitlines()
    assert csv[0].split(",")[:2] == ["time_s", "q_ref_shoulder_pan_rad"]
    assert len(csv) == ex["samples"] + 1
    lift = next(j for j in ex["joints"] if j["joint"] == "shoulder_lift")
    assert lift["unloaded"] and lift["gravity_crosses_zero"]
    assert lift["centre"] == pytest.approx(88.0, abs=3.0) and lift["unit"] == "deg"
    for j in ex["joints"]:
        assert j["peak_speed"] <= 0.5 * j["speed_limit"] + 1e-9
    assert "motor_<joint>" in ex["how_to_record"]
    assert (root / ex["settings_file"]).is_file()
    assert len(ex["receipt_sha256"]) == 64


def test_simulated_log_is_marked_simulated_and_tracks(flow: dict[str, Any]) -> None:
    sim = flow["simulated"]
    assert sim["drives_source"] == "example"
    assert "says nothing about the real robot" in sim["epistemic_scope"]
    assert max(t["max_error"] for t in sim["tracking"]) < 3.0  # degrees
    header = (flow["root"] / sim["log_file"]).read_text().splitlines()[0]
    assert "motor_shoulder_lift_rad" in header and "motor_elbow" not in header


def test_fit_recovers_the_known_drives_and_updates_the_robot(
    flow: dict[str, Any],
) -> None:
    fit = flow["fit"]
    report = fit["report"]
    rows = {r["joint"]: r for r in report["joints"]}
    assert rows["wrist_1"]["verdict"] == "IDENTIFIED"
    known = {
        j["joint"]: {v["name"]: v for v in j["values"]}
        for j in fit["known_answer"]["joints"]
    }
    for joint in ("shoulder_pan", "wrist_1", "wrist_2"):
        assert abs(known[joint]["Coulomb friction"]["relative_error"]) < 0.05
        assert abs(known[joint]["viscous friction"]["relative_error"]) < 0.1
    # The harmonic drive's stiffness, from the motor encoder.
    lift = known["shoulder_lift"]
    assert abs(lift["stiffness 1"]["relative_error"]) < 0.03
    assert abs(lift["stiffness 2"]["relative_error"]) < 0.03
    # Only identified joints are written into the robot, and the hash moves with them.
    applied = fit["applied"]
    assert applied["joints"] == report["identified_joints"]
    assert applied["model_sha256"] != applied["previous_model_sha256"]
    robot = json.loads((flow["root"] / fit["robot_file"]).read_text())
    by = {j["name"]: j for j in robot["joints"]}
    fitted = rows["wrist_1"]["friction"]["estimate"]
    assert by["wrist_1"]["armature"] == pytest.approx(
        fitted["rotor_inertia_kgm2"]["value"]
    )
    assert by["wrist_1"]["friction"] == pytest.approx(fitted["coulomb_nm"]["value"])
    drives = json.loads((flow["root"] / fit["drives_file"]).read_text())
    assert drives["identification_receipt_sha256"] == report["receipt_sha256"]
    for r in report["joints"]:
        if r["verdict"] != "IDENTIFIED":
            assert r["reasons"] and r["joint"] not in applied["joints"]


def test_the_next_steps_use_the_fitted_robot(flow: dict[str, Any]) -> None:
    h = flow["harness"]
    _ok(h.invoke("robotics.robot_pose", {}))
    export = _ok(h.invoke("export.robot_model", {"formats": ["mjcf"]}))
    notes = " ".join(export["notes"]["mjcf"])
    if "shoulder_lift" in flow["fit"]["applied"]["joints"]:
        assert "joint shoulder_lift" in notes and "transmission compliance" in notes
    assert "drives.json" in notes


def test_fit_without_writing_into_the_robot(
    tmp_path: Path, flow: dict[str, Any]
) -> None:
    h = FormaMechAgentHarness(tmp_path)
    _ok(h.invoke("robotics.import_robot", {"builtin": "demo_arm_6dof"}))
    log = tmp_path / "logs" / "run.csv"
    log.parent.mkdir()
    log.write_text((flow["root"] / flow["simulated"]["log_file"]).read_text())
    robot = tmp_path / "robots" / "formamech_demo_arm.robot.json"
    before = robot.read_bytes()
    fit = _ok(
        h.invoke(
            "robotics.identify_joint_drives",
            {
                "log_path": "logs/run.csv",
                "apply_to_robot": False,
                "joints": ["wrist_1"],
            },
        )
    )
    assert fit["applied"] is None and fit["known_answer"] is None
    assert [r["joint"] for r in fit["report"]["joints"]] == ["wrist_1"]
    assert robot.read_bytes() == before


def test_some_joints_only_with_the_rest_held(tmp_path: Path) -> None:
    h = FormaMechAgentHarness(tmp_path)
    _ok(h.invoke("robotics.import_robot", {"builtin": "demo_arm_6dof"}))
    plan = _ok(
        h.invoke(
            "robotics.design_joint_excitation",
            {
                "period_s": 4,
                "periods": 1,
                "free_joints": ["wrist_1", "wrist_2"],
                "locked_joints": {"elbow": -90.0},
            },
        )
    )
    assert plan["joint_names"] == ["wrist_1", "wrist_2"]
    assert {r["joint"] for r in plan["locked_joints"]} == {
        "shoulder_pan",
        "shoulder_lift",
        "elbow",
        "wrist_3",
    }
    sim = _ok(h.invoke("robotics.simulate_joint_log", {}))
    assert sim["joint_names"] == ["wrist_1", "wrist_2"]
    # The log has the two joints only; the others are held as the plan held them.
    fit = _ok(
        h.invoke(
            "robotics.identify_joint_drives",
            {
                "free_joints": ["wrist_1", "wrist_2"],
                "locked_joints": {"elbow": -90.0},
                "validation_log_path": sim["log_file"],
            },
        )
    )
    rows = {r["joint"]: r for r in fit["report"]["joints"]}
    assert set(rows) == {"wrist_1", "wrist_2"}
    assert rows["wrist_1"]["verdict"] == "IDENTIFIED"
    assert rows["wrist_1"]["validation"]["rms_nm"] < 0.1


def test_refusals_say_what_to_do(tmp_path: Path) -> None:
    h = FormaMechAgentHarness(tmp_path)
    _ok(h.invoke("robotics.import_robot", {"builtin": "demo_arm_6dof"}))
    env = h.invoke("robotics.simulate_joint_log", {})
    assert env.error_code == "RESOURCE_NOT_FOUND"
    assert "design_joint_excitation" in (env.error_message or "")
    env = h.invoke("robotics.identify_joint_drives", {})
    assert env.error_code == "RESOURCE_NOT_FOUND"
    env = h.invoke("robotics.design_joint_excitation", {"unload_joints": ["knee"]})
    assert env.error_code == "INVALID_ARGUMENTS"


def test_a_run_that_cannot_finish_in_time_is_stopped(tmp_path: Path) -> None:
    h = FormaMechAgentHarness(tmp_path)
    _ok(h.invoke("robotics.import_robot", {"builtin": "demo_arm_6dof"}))
    plan = _ok(h.invoke("robotics.design_joint_excitation", PLAN))
    # The same project with a call ceiling of 3 s: the run needs about 13 s.
    short = FormaMechAgentHarness(
        tmp_path, budget=HarnessBudget(max_call_wall_time_s=3.0)
    )
    env = short.invoke(
        "robotics.simulate_joint_log", {"excitation_path": plan["settings_file"]}
    )
    assert env.error_code == "BUDGET_OR_RESOURCE_LIMIT"
    assert "shorter run" in (env.error_message or "")


_NAMED_KEYS = {"settings", "shift", "coefficients"}


def _keys(doc: Any, prefix: str = "") -> set[str]:
    out: set[str] = set()
    if isinstance(doc, dict):
        for k, v in doc.items():
            out.add(prefix + k)
            if k not in _NAMED_KEYS:
                out |= _keys(v, prefix + k + ".")
    elif isinstance(doc, list) and doc and isinstance(doc[0], dict):
        out |= _keys(doc[0], prefix + "[].")
    return out


def test_the_frontend_fixture_has_the_fields_the_runs_return(
    flow: dict[str, Any],
) -> None:
    """The Workbench views are tested on ``jointDrives.fixture.json``; keep it in step.

    If this fails after a change to a result, regenerate it with the calls of ``flow`` and
    update the types in ``frontend/workbench/src/lib/jointDrives.ts``.
    """
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    for name in ("excitation", "simulated", "fit"):
        assert _keys(fixture[name]) == _keys(flow[name]), name
        assert fixture[name]["schema"] == flow[name]["schema"]
