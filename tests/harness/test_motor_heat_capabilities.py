"""Repeat a run, watch the motors warm up, fit them to a warm-up log: end to end."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from piginot.harness import FormaMechAgentHarness
from piginot.harness.domains.robotics_humanoid import steady_stride
from piginot.identify.joint_drives import LOG_NOTE_PREFIX, read_joint_log
from piginot.workbench_api.pages import page_for

CAPABILITIES = (
    "robotics.motor_heat",
    "robotics.simulate_motor_temperature_log",
    "robotics.identify_motor_thermal",
)
FIXTURE = (
    Path(__file__).resolve().parents[2]
    / "frontend"
    / "workbench"
    / "src"
    / "__tests__"
    / "motorHeat.fixture.json"
)
SWING = {
    "start_joint_positions": [-60, 45, -100, 0, -35, 0],
    "target_joint_positions": [60, 45, -100, 0, -35, 0],
    "payload_range_kg": [0, 4],
    "true_payload_kg": 4,
    "assumed_payload_kg": 4,
    "safety_filter": False,
    "steps": 150,
}
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3"]
# A strong motor for the shoulder and elbow, and one too weak to hold the arm for long.
STRONG = {
    "winding_resistance_ohm": 0.4,
    "torque_constant_nm_per_a": 0.1,
    "gear_ratio": 100,
    "winding_housing_k_per_w": 0.4,
    "housing_ambient_k_per_w": 1.2,
    "winding_time_constant_s": 30,
    "housing_time_constant_s": 1200,
}
WEAK = {**STRONG, "winding_resistance_ohm": 4.0}
WARM_UP = {"work_min": 25, "cool_min": 12}
ROBOT = "robots/formamech_demo_arm"


def _ok(env: Any) -> dict[str, Any]:
    assert env.ok, env.document().get("error_message")
    assert env.result is not None
    return dict(env.result)


def _project(root: Path) -> FormaMechAgentHarness:
    h = FormaMechAgentHarness(root)
    _ok(h.invoke("robotics.import_robot", {"builtin": "demo_arm_6dof"}))
    return h


@pytest.fixture(scope="module")
def flow(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    root = tmp_path_factory.mktemp("heat")
    h = _project(root)
    out: dict[str, Any] = {"harness": h, "root": root}
    out["mpc"] = _ok(h.invoke("control.robot_mpc_track", SWING))
    out["example"] = _ok(h.invoke("robotics.motor_heat", {"example_motors": True}))
    out["simulated"] = _ok(
        h.invoke(
            "robotics.simulate_motor_temperature_log", {**WARM_UP, "ambient_c": 22}
        )
    )
    out["fit"] = _ok(h.invoke("robotics.identify_motor_thermal", {}))
    out["over"] = _ok(
        h.invoke(
            "robotics.motor_heat",
            {
                "motors": [
                    {"joints": ["shoulder_lift"], **WEAK},
                    STRONG,  # every other joint
                ]
            },
        )
    )
    return out


def test_registered_on_the_robotics_page(tmp_path: Path) -> None:
    h = FormaMechAgentHarness(tmp_path)
    for name in CAPABILITIES:
        spec, _ = h.registry.get(name)
        assert spec.cost_class.value == "ZERO_SOLVE"
        assert page_for(name) == "robotics"


def test_an_mpc_run_leaves_its_torques_for_the_heat_check(flow: dict[str, Any]) -> None:
    run = flow["mpc"]["joint_run"]
    assert run["file"] == f"{ROBOT}.run.csv"
    log = read_joint_log((flow["root"] / run["file"]).read_text())
    assert log.csv_sha256 == run["sha256"]
    assert list(log.joints) == JOINTS and log.time_s.size == SWING["steps"]
    assert log.note["source"] == "control.robot_mpc_track"
    assert log.note["friction_in_torque"] == "all"
    applied = flow["mpc"]["closed_loop"]["torque_applied"]
    assert log.tau[7].tolist() == pytest.approx(applied[7], rel=1e-6)


def test_the_receipt_covers_the_recorded_run(flow: dict[str, Any]) -> None:
    import hashlib

    from piginot.contracts.canonical import canonical_json_bytes

    for doc in (flow["mpc"], flow["over"], flow["fit"], flow["simulated"]):
        body = {k: v for k, v in doc.items() if k != "receipt_sha256"}
        assert (
            hashlib.sha256(canonical_json_bytes(body)).hexdigest()
            == (doc["receipt_sha256"])
        )


def test_example_motors_show_the_check_but_never_pass(flow: dict[str, Any]) -> None:
    doc = flow["example"]
    assert doc["verdict"] == "REFUSED"
    assert "made-up examples" in doc["reasons"][-1]
    assert doc["run"]["playback"] == "there_and_back"
    assert doc["motors_file"] is None, "examples are not kept as the robot's motors"
    assert {r["motor_source"] for r in doc["joints"]} == {"example"}
    assert len(doc["series"]["winding_c"]) == len(JOINTS)


def test_a_weak_motor_is_named_with_its_time_and_the_rest_it_needs(
    flow: dict[str, Any],
) -> None:
    doc = flow["over"]
    assert doc["verdict"] == "FAIL"
    assert doc["first_over"]["joint"] == doc["hottest_joint"] == "shoulder_lift"
    assert doc["first_over"]["time_s"] > 60.0
    rest = doc["rest_needed"]["rest_s"]
    h = flow["harness"]
    # The motors were kept: the next question does not repeat them.
    assert doc["motors_file"] == f"{ROBOT}.motors.json"
    rested = _ok(h.invoke("robotics.motor_heat", {"rest_s": rest * 1.05}))
    assert rested["verdict"] == "PASS", rested["reasons"]
    minutes = 0.8 * doc["first_over"]["time_s"] / 60.0
    short = _ok(h.invoke("robotics.motor_heat", {"duration_min": minutes}))
    assert short["verdict"] == "PASS"
    quantity = {"value": minutes / 60.0, "unit": "h"}
    same = _ok(h.invoke("robotics.motor_heat", {"duration_min": quantity}))
    assert same["asked"]["duration_s"] == pytest.approx(60.0 * minutes)


def test_no_run_and_no_motors_say_what_to_do(tmp_path: Path) -> None:
    h = _project(tmp_path)
    missing = h.invoke("robotics.motor_heat", {})
    assert not missing.ok
    assert "control.robot_mpc_track" in str(missing.document()["error_message"])
    _ok(h.invoke("control.robot_mpc_track", {**SWING, "steps": 20}))
    doc = _ok(h.invoke("robotics.motor_heat", {}))
    assert doc["verdict"] == "REFUSED" and doc["series"] is None
    assert "datasheet" in doc["reasons"][0]
    log = h.invoke("robotics.identify_motor_thermal", {})
    assert not log.ok
    assert "simulate_motor_temperature_log" in str(log.document()["error_message"])


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ({"motors": [{"joints": ["knee"], **STRONG}]}, "does not have"),
        (
            {"motors": [{"joints": ["elbow"], **STRONG}] * 2},
            "twice",
        ),
        (
            {"motors": [{"joints": ["elbow"], "gear_ratio": 100}]},
            "needs its copper loss",
        ),
        ({"motors": [STRONG, WEAK]}, "only one entry"),
        ({"from_s": 1.0, "to_s": 0.5}, "is not inside it"),
        (
            {"example_motors": True, "start_temperatures_c": {"knee": 50}},
            "not in the run",
        ),
    ],
)
def test_wrong_input_is_named(
    flow: dict[str, Any], args: dict[str, Any], message: str
) -> None:
    env = flow["harness"].invoke("robotics.motor_heat", args)
    assert not env.ok
    assert message in str(env.document()["error_message"])


def test_the_fit_of_a_simulated_log_is_checked_and_not_kept(
    flow: dict[str, Any],
) -> None:
    fit = flow["fit"]
    assert fit["simulated_log"] is True and fit["saved_joints"] == []
    assert fit["motors_file"] is None
    by = {r["joint"]: r for r in fit["report"]["joints"]}
    assert by["shoulder_lift"]["verdict"] == "IDENTIFIED"
    assert by["wrist_3"]["verdict"] == "REFUSED"
    known = {r["joint"]: r["values"] for r in fit["known_answer"]["joints"]}
    assert len(known["shoulder_lift"]) == 4
    assert all(abs(v["relative_error"]) < 0.05 for v in known["shoulder_lift"])


def test_a_measured_warm_up_replaces_the_datasheet_and_survives_it(
    flow: dict[str, Any], tmp_path: Path
) -> None:
    h = _project(tmp_path)
    text = (flow["root"] / flow["simulated"]["log_file"]).read_text()
    first, rest = text.split("\n", 1)
    assert first.startswith(LOG_NOTE_PREFIX)
    (tmp_path / "measured.csv").write_text(rest)
    motor = next(
        m for m in flow["simulated"]["motors"] if m["joint"] == "shoulder_lift"
    )
    sheet = [
        {
            "joints": ["shoulder_lift"],
            "copper_loss_w_per_nm2": motor["copper_loss_w_per_nm2"],
            "winding_housing_k_per_w": 0.2,
            "housing_ambient_k_per_w": 0.7,
            "winding_time_constant_s": 30,
            "housing_time_constant_s": 900,
        }
    ]
    fit = _ok(
        h.invoke(
            "robotics.identify_motor_thermal",
            {"log_path": "measured.csv", "motors": sheet, "joints": ["shoulder_lift"]},
        )
    )
    assert fit["simulated_log"] is False and fit["known_answer"] is None
    assert fit["saved_joints"] == ["shoulder_lift"]
    kept = json.loads((tmp_path / f"{ROBOT}.motors.json").read_text())["motors"]
    assert [m["source"] for m in kept] == ["fitted"]
    assert kept[0]["housing_j_per_k"] == pytest.approx(
        motor["housing_j_per_k"], rel=0.05
    )
    # The fitted values stay when the same datasheet comes again, and go when asked to.
    ask = {"log_path": "measured.csv", "motors": sheet, "example_motors": True}
    doc = _ok(h.invoke("robotics.motor_heat", ask))
    row = doc["joints"][1]
    assert row["motor_source"] == "fitted"
    low, high = row["peak_winding_band_c"]
    assert low < row["peak_winding_c"] < high
    assert any("are kept over the datasheet's" in w for w in doc["warnings"])
    assert doc["run"]["simulated"] is False
    assert doc["run"]["friction_in_torque"] == "all"
    back = _ok(h.invoke("robotics.motor_heat", {**ask, "keep_fitted": False}))
    assert back["joints"][1]["motor_source"] == "datasheet"


def test_a_changed_robot_and_joints_left_out_are_said(tmp_path: Path) -> None:
    h = _project(tmp_path)
    args = {
        "target_joint_positions": [30, -60],
        "free_joints": ["shoulder_pan", "shoulder_lift"],
        "safety_filter": False,
        "steps": 20,
    }
    _ok(h.invoke("control.robot_mpc_track", args))
    doc = _ok(h.invoke("robotics.motor_heat", {"example_motors": True}))
    assert doc["joint_names"] == ["shoulder_pan", "shoulder_lift"]
    assert doc["joints_not_in_run"] == JOINTS[2:]
    assert any("held fixed" in w for w in doc["warnings"])
    assert not any("changed since" in w for w in doc["warnings"])
    robot = tmp_path / f"{ROBOT}.robot.json"
    model = json.loads(robot.read_text())
    next(j for j in model["joints"] if j["name"] == "elbow")["damping"] = 9.0
    model.pop("model_sha256", None)
    robot.write_text(json.dumps(model))
    doc = _ok(h.invoke("robotics.motor_heat", {"example_motors": True}))
    assert any("changed since this run" in w for w in doc["warnings"])


def test_a_stand_leaves_its_torques_too(tmp_path: Path) -> None:
    h = FormaMechAgentHarness(tmp_path)
    _ok(h.invoke("robotics.import_robot", {"builtin": "demo_biped_12dof"}))
    stand = _ok(
        h.invoke(
            "control.humanoid_stand", {"duration_s": 0.3, "compare_stiff_hold": False}
        )
    )
    assert stand["joint_run"]["samples"] == 151  # the rest, and the end of 150 steps
    doc = _ok(h.invoke("robotics.motor_heat", {"example_motors": True}))
    assert doc["run"]["source"] == "control.humanoid_stand"
    assert doc["run"]["playback"] == "repeat"
    assert len(doc["joints"]) == 12


def test_a_walk_repeats_one_steady_stride() -> None:
    steps = [{"liftoff_s": 1.5 + 0.8 * k} for k in range(4)]
    stride = steady_stride(steps)
    assert stride is not None
    assert (stride["from_s"], stride["to_s"]) == pytest.approx((2.3, 3.9))
    assert steady_stride(steps[:3]) is None


def _keys(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _keys(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_keys(value[0])] if value and isinstance(value[0], dict) else []
    return None


def test_the_workbench_fixture_has_the_fields_the_capabilities_return(
    flow: dict[str, Any],
) -> None:
    """If this fails, write ``{k: flow[k]}`` for the four keys below to the fixture again."""
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    for key in ("example", "over", "simulated", "fit"):
        assert _keys(flow[key]) == _keys(fixture[key]), key


def test_drives_that_the_run_did_not_have_are_named(tmp_path: Path) -> None:
    from piginot.robotics.drivetrain import drives_document, example_drives
    from piginot.robotics.robot_model import RobotModel

    h = _project(tmp_path)
    _ok(h.invoke("control.robot_mpc_track", {**SWING, "steps": 40}))
    robot = RobotModel.from_document(
        json.loads((tmp_path / f"{ROBOT}.robot.json").read_text())
    )
    fitted = [d for d in example_drives(robot, []) if d.joint == "elbow"]
    assert fitted[0].friction.coulomb_nm > 0.0
    (tmp_path / f"{ROBOT}.drives.json").write_text(
        json.dumps(drives_document(robot, fitted))
    )
    doc = _ok(h.invoke("robotics.motor_heat", {"example_motors": True}))
    said = [w for w in doc["warnings"] if "apply_to_robot" in w]
    assert len(said) == 1 and said[0].startswith("elbow: ")
