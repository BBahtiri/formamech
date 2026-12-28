"""``robotics.run_band`` in a project: what it takes from it, says, and hands on."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from piginot.geometry.mesh3d import make_brick_tet4_mesh
from piginot.harness import FormaMechAgentHarness, HarnessBudget
from piginot.harness.artifacts import ROBOT_ARTIFACT_IO, K
from piginot.harness.robot_status import _band
from piginot.identify.joint_drives import joint_log_csv, read_joint_log
from piginot.robotics.drivetrain import design_excitation
from piginot.robotics.rigid_body import KinematicTree
from piginot.robotics.robot_model import RobotModel
from piginot.robotics.robot_runs import lock_joints_for_run
from piginot.robotics.run_band import as_modelled, drive, servo_tick
from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace
from piginot.workbench_api.pages import page_for

BAND = "robotics.run_band"
TRACK = "control.robot_mpc_track"
FEW = {"robots": 40, "level": 0.8}


def _ok(env: Any) -> dict[str, Any]:
    assert env.ok, (env.error_code, env.error_message)
    doc: dict[str, Any] = env.result
    return doc


def _step(h: FormaMechAgentHarness) -> Mapping[str, Any]:
    found: Mapping[str, Any] = next(
        s for s in h.robot_status()["steps"] if s["capability"] == BAND
    )
    return found


def _model(h: FormaMechAgentHarness, doc: Mapping[str, Any]) -> RobotModel:
    saved = (h.workspace_root / str(doc["robot_file"])).read_text(encoding="utf-8")
    return RobotModel.from_document(json.loads(saved))


@pytest.fixture(scope="module")
def arm(tmp_path_factory: pytest.TempPathFactory) -> FormaMechAgentHarness:
    """The demo arm with a bracket that carries the payload, before its first run."""
    budget = HarnessBudget(max_fem_solves=40, max_call_wall_time_s=600.0)
    h = FormaMechAgentHarness(tmp_path_factory.mktemp("band"), budget=budget)
    Workbench3DWorkspace(h.workspace_root / "arm").import_canonical_mesh(
        make_brick_tet4_mesh(120.0, 14.0, 8.0, nx=8, ny=2, nz=2), source="bracket"
    )
    _ok(h.invoke("robotics.import_robot", {"builtin": "demo_arm_6dof"}))
    mount = {"workspace_dir": "arm", "density_kg_m3": 2700.0}
    _ok(h.invoke("robotics.mount_part_on_robot", mount))
    brief = {
        "workspace_dir": "arm",
        "faces": [
            {"face_tag": "x_min", "role": "clamped"},
            {"face_tag": "x_max", "role": "loaded", "force_n": [0, 0, -1]},
        ],
        "material": {"preset": "aluminium-6061-t6"},
        "safety_factor_target": 1.5,
    }
    _ok(h.invoke("cad.set_design_brief_3d", brief))
    return h


@pytest.fixture(scope="module")
def band(arm: FormaMechAgentHarness) -> dict[str, Any]:
    """After one run with three of the six joints, without a word about it."""
    none = arm.invoke(BAND, {})
    assert not none.ok and TRACK in (none.error_message or "")
    run = {
        "free_joints": ["shoulder_pan", "shoulder_lift", "elbow"],
        "locked_joints": {"wrist_1": 20.0, "wrist_2": 30.0, "wrist_3": 0.0},
        "start_joint_positions": [-20, 45, -90],
        "target_joint_positions": [10, 35, -75],
        "filter_type": "fast",
        "payload_range_kg": [0, 3],
        "true_payload_kg": 3,
        "part_health": True,
    }
    _ok(arm.invoke(TRACK, run))
    return _ok(arm.invoke(BAND, FEW))


def test_it_takes_the_run_its_payload_and_the_part_from_the_project(
    arm: FormaMechAgentHarness, band: dict[str, Any]
) -> None:
    assert page_for(BAND) == "robotics"
    assert band["run_source"] == TRACK and band["run_file"].endswith(".run.csv")
    assert band["payload"]["link"] == "formamech_part"
    assert band["payload"]["expected_kg"] == 3.0
    assert band["payload"]["range_kg"] == pytest.approx([2.85, 3.15])
    # The wrist stays where the run held it.
    moving = [j["joint"] for j in band["series"]["joints"]]
    assert moving == ["shoulder_pan", "shoulder_lift", "elbow"]
    held = {j["joint"]: j["position"] for j in band["locked_joints"]}
    assert held == pytest.approx({"wrist_1": 20.0, "wrist_2": 30.0, "wrist_3": 0.0})
    assert set(band["limits"]) == {"joint_torque", "joint_speed", "part"}
    assert 0.0 < band["limits"]["part"]["expected"] < 1.0
    assert band["limits"]["part"]["by"] == "184 MPa"
    how = {u["what"]: u["how"] for u in band["unknowns"]}
    assert how["friction"].startswith("every joint: the robot file has no dry friction")
    assert "no rotor inertia" in band["warnings"][0]
    assert len(band["receipt_sha256"]) == 64 and band["log"] is None
    assert {r["what"] for r in band["makes_it_wide"]} == set(how)
    assert all(r["do"] for r in band["makes_it_wide"])


def test_the_robot_card_says_how_far_and_what_it_was_made_from(
    arm: FormaMechAgentHarness, band: dict[str, Any]
) -> None:
    step = _step(arm)
    assert step["state"] == "done"
    assert step["detail"].endswith("mm of its path in 80 of 100 cases")
    kinds = {n.kind for n in ROBOT_ARTIFACT_IO[BAND][0]}
    assert {K.ROBOT_RUN, K.JOINT_LOG, K.JOINT_DRIVES, K.PART_MESH} <= kinds


def _log(
    h: FormaMechAgentHarness, band: Mapping[str, Any], name: str, payload_kg: float
) -> str:
    """The log that a robot like the model, but with some friction and this payload, would give."""
    plan = read_joint_log(
        (h.workspace_root / band["run_file"]).read_text(encoding="utf-8"),
        needs_torque=False,
    )
    held = {j["joint"]: j["position"] for j in band["locked_joints"]}
    model, _ = lock_joints_for_run(
        _model(h, band), locked_joints=held, free_joints=list(plan.joints)
    )
    at = tuple(v / 1000.0 for v in band["payload"]["offset_mm"])
    tree = KinematicTree(
        model, payload_link=band["payload"]["link"], payload_point_m=at
    )
    limits = np.array([float(j.effort_limit or 0.0) for j in model.moving_joints])
    dt = servo_tick(10.0)
    t = np.arange(0.0, float(plan.time_s[-1]) + 0.3, dt)
    way = np.column_stack(
        [np.interp(t, plan.time_s, plan.q[:, k]) for k in range(len(plan.joints))]
    )
    real = as_modelled(model, payload_kg)
    real = replace(real, coulomb=0.04 * limits[None, :])
    did = drive(tree, real, way, dt, limits=limits, payload_kg=3.0)
    noise = np.random.default_rng(0).normal(0.0, 1.0e-5, did.q[0].shape)
    (h.workspace_root / name).write_text(
        joint_log_csv(plan.joints, t, did.q[0] + noise, did.tau[0]), encoding="utf-8"
    )
    return name


def test_a_log_is_held_against_the_band_and_the_card_says_what_is_wrong(
    arm: FormaMechAgentHarness, band: dict[str, Any]
) -> None:
    no_part = {**FEW, "check_part": False}
    good = _log(arm, band, "good.csv", 3.0)
    doc = _ok(arm.invoke(BAND, {**no_part, "log_path": good}))
    log = doc["log"]
    assert log["fits"] and log["file"] == good and log["simulated"] is False
    assert log["motion"]["follows_the_plan"]
    assert _step(arm)["detail"] == "the log of the real robot fits the band"
    assert "part" not in doc["limits"]
    assert "part" in {c["what"] for c in doc["not_checked"]}

    heavy = _log(arm, band, "heavy.csv", 6.0)
    log = _ok(arm.invoke(BAND, {**no_part, "log_path": heavy}))["log"]
    assert not log["fits"]
    assert log["explained_by"][0]["what"] == "payload"
    assert log["explained_by"][0]["more_kg"] == pytest.approx(3.0, abs=0.5)
    assert log["explained_by"][0]["do"].startswith("weigh the payload")
    step = _step(arm)
    assert step["state"] == "check" and "heavier than" in step["detail"]


def test_a_log_that_formamech_wrote_is_not_called_the_real_robot(
    arm: FormaMechAgentHarness, band: dict[str, Any]
) -> None:
    ours = _ok(
        arm.invoke(BAND, {**FEW, "check_part": False, "log_path": band["run_file"]})
    )
    assert ours["log"]["simulated"] is True
    assert "a simulated log" in _step(arm)["detail"]


def test_what_does_not_fit_is_refused_with_a_reason(
    arm: FormaMechAgentHarness, band: dict[str, Any]
) -> None:
    for args, said in (
        ({"payload_range_kg": [4, 5]}, "has to contain the payload"),
        ({"run_path": "nowhere.csv"}, "not found"),
        ({"log_path": "nowhere.csv"}, "not found"),
        ({"robots": 40, "level": 0.99}, "too few"),
        ({"tool_link": "nose"}, "nose"),
    ):
        env = arm.invoke(BAND, {"check_part": False, **args})
        assert not env.ok and said in (env.error_message or ""), env.error_message


def test_a_run_on_two_feet_is_refused(
    arm: FormaMechAgentHarness, band: dict[str, Any]
) -> None:
    text = (arm.workspace_root / band["run_file"]).read_text(encoding="utf-8")
    assert TRACK in text
    walked = text.replace(TRACK, "control.humanoid_walk")
    (arm.workspace_root / "walk.csv").write_text(walked, encoding="utf-8")
    env = arm.invoke(BAND, {"run_path": "walk.csv"})
    assert not env.ok and "on its feet" in (env.error_message or "")


def test_fitted_drives_make_the_band_narrower(tmp_path: Any) -> None:
    """A plan of the user's own, a drive test, its fit, and the band again."""
    h = FormaMechAgentHarness(
        tmp_path, budget=HarnessBudget(max_call_wall_time_s=600.0)
    )
    imported = _ok(h.invoke("robotics.import_robot", {"builtin": "demo_arm_6dof"}))
    model = _model(h, imported)
    names = [j.name for j in model.moving_joints]
    limits = np.array([float(j.effort_limit or 0.0) for j in model.moving_joints])
    t = np.linspace(0.0, 1.0, 51)
    s = t**3 * (10.0 - 15.0 * t + 6.0 * t**2)
    start = np.radians([-20.0, 45.0, -90.0, 0.0, 30.0, 0.0])
    plan = start + s[:, None] * np.radians([40.0, -10.0, 20.0, 20.0, 20.0, 40.0])
    (tmp_path / "plan.csv").write_text(
        joint_log_csv(names, t, plan, np.zeros_like(plan)), encoding="utf-8"
    )
    args = {**FEW, "run_path": "plan.csv", "payload_kg": 1.0}
    before = _ok(h.invoke(BAND, args))
    assert before["run_source"] is None and before["drives_file"] is None

    test = design_excitation(model, period_s=8.0, periods=1, sample_rate_hz=100.0)
    dt = float(test.time_s[1])
    real = replace(
        as_modelled(model, 0.0),
        coulomb=0.04 * limits[None, :],
        viscous=0.01 * limits[None, :],
        rotor=np.array([[0.5, 0.5, 0.3, 0.05, 0.05, 0.05]]),
    )
    did = drive(
        KinematicTree(model), real, test.q_ref, dt, limits=limits, payload_kg=0.0
    )
    rng = np.random.default_rng(0)
    (tmp_path / "test.csv").write_text(
        joint_log_csv(
            names,
            test.time_s,
            did.q[0] + rng.normal(0.0, 1.0e-5, did.q[0].shape),
            did.tau[0] + rng.normal(0.0, 0.1, did.tau[0].shape),
        ),
        encoding="utf-8",
    )
    fit = _ok(h.invoke("robotics.identify_joint_drives", {"log_path": "test.csv"}))
    fitted = fit["report"]["identified_joints"]
    assert len(fitted) >= 4
    after = _ok(h.invoke(BAND, args))
    assert after["drives_file"] is not None
    how = {u["what"]: u["how"] for u in after["unknowns"]}
    assert "as fitted from a log" in how["friction"]

    def width(doc: Mapping[str, Any]) -> float:
        return float(
            np.mean(
                [
                    np.subtract(j["torque"]["high"], j["torque"]["low"]).mean()
                    for j in doc["series"]["joints"]
                    if j["joint"] in fitted
                ]
            )
        )

    assert width(after) < 0.6 * width(before)


def test_a_joint_that_friction_holds_still_is_warned_of(tmp_path: Any) -> None:
    h = FormaMechAgentHarness(tmp_path)
    imported = _ok(h.invoke("robotics.import_robot", {"builtin": "demo_arm_6dof"}))
    names = [j.name for j in _model(h, imported).moving_joints]
    t = np.linspace(0.0, 2.0, 101)
    s = (t / 2.0) ** 3 * (10.0 - 7.5 * t + 1.5 * t**2)
    # A small move: with no friction in the file, up to 10% of the effort limit can hold the wrist.
    plan = s[:, None] * np.radians([20.0, 15.0, 15.0, 3.0, 3.0, 3.0])
    (tmp_path / "plan.csv").write_text(
        joint_log_csv(names, t, plan, np.zeros_like(plan)), encoding="utf-8"
    )

    out = _ok(h.invoke(BAND, {**FEW, "run_path": "plan.csv"}))

    held = {row["joint"] for row in out["held_still"]}
    assert held >= {"wrist_1", "wrist_2", "wrist_3"}
    said = next(w for w in out["warnings"] if w.startswith("Friction holds joints"))
    assert "wrist_3 in " in said and "Give the joints' friction" in said
    for joint in out["series"]["joints"]:
        wide = np.subtract(joint["off"]["high"], joint["off"]["low"])
        assert wide.max() < 90.0, joint["joint"]


def test_the_headline_names_the_limit_that_some_robots_reach() -> None:
    def row(over: int) -> dict[str, Any]:
        return {"over": over, "robots": 200}

    r: dict[str, Any] = {
        "log": None,
        "level": 0.9,
        "tool": {"most_off_mm": 1.3},
        "limits": {"joint_torque": row(0), "part": row(0)},
    }
    assert _band(r) == (None, "within 1.3 mm of its path in 90 of 100 cases")
    r["limits"] = {"joint_torque": row(3), "part": row(12)}
    said = _band(r)
    assert said[0] is False
    assert said[1].endswith("but 12 of 200 robots reach your part's stress limit")
    r["limits"]["part"] = row(0)
    assert _band(r)[1].endswith("3 of 200 robots reach a torque limit")
    r["log"] = {"simulated": False, "fits": False, "explained_by": []}
    assert _band(r) == (
        False,
        "the log of the real robot does not fit: cause unknown",
    )
    # A log that fits says which robots are meant, not that they stay within their limits.
    r["log"]["fits"] = True
    assert _band(r) == (
        False,
        "the log of the real robot fits the band, but 3 of 200 robots reach a torque limit",
    )
    r["limits"]["joint_torque"] = row(0)
    assert _band(r) == (True, "the log of the real robot fits the band")
