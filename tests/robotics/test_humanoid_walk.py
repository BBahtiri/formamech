"""A humanoid walking: footstep plan, ZMP preview, the step gate, the impulse floor and the walk run.

The built-in demo biped stands in for a humanoid so the tests need no download; the same code
walks an imported Unitree G1 (see docs/bring-your-own-robot.md).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pytest
import torch

from piginot.robotics.floating_base import GroundContact
from piginot.robotics.humanoid_balance import (
    FreeRobot,
    com_and_jacobian,
    drive_gains,
    free_robot,
)
from piginot.robotics.humanoid_walk import (
    PREVIEW_DT_S,
    WALK_SCHEMA,
    GaitSpec,
    Payload,
    WalkPlan,
    WalkTracker,
    _clamp_to_support,
    _preview_gains,
    _solve_dare,
    _swing_profile,
    bent_knee_start,
    plan_walk,
    walk_run,
)
from piginot.robotics.impulse_contact import ImpulseContactPlant
from piginot.robotics.rigid_body import DTYPE
from piginot.robotics.robot_import import load_builtin_robot
from piginot.robotics.robot_model import RobotModel
from piginot.robotics.state_estimation import SensorSpec

GRAVITY = 9.80665


@pytest.fixture(scope="module")
def biped() -> RobotModel:
    return load_builtin_robot("demo_biped_12dof")


@dataclass
class Ready:
    robot: FreeRobot
    q0: np.ndarray
    positions_m: np.ndarray
    com_m: np.ndarray
    hip_m: float
    plan: WalkPlan


TWO_STEPS = GaitSpec(steps=2)


def _ready(model: RobotModel, gait: GaitSpec = TWO_STEPS) -> Ready:
    robot = free_robot(model)
    plant = ImpulseContactPlant(robot.tree, robot.points, GroundContact())
    zero = torch.zeros(robot.tree.n, dtype=DTYPE)
    pos, _, _ = plant.contact_kinematics(torch.as_tensor(robot.q0, dtype=DTYPE), zero)
    hip = float(robot.q0[2] - pos[:, 2].min())
    q0 = bent_knee_start(robot.tree, robot.points, robot.q0, 0.08 * hip)
    qt = torch.as_tensor(q0, dtype=DTYPE)
    pos, _, _ = plant.contact_kinematics(qt, zero)
    com, _, _ = com_and_jacobian(robot.tree, qt)
    plan = plan_walk(
        gait,
        feet=(robot.feet[0], robot.feet[1]),
        points=robot.points,
        positions_m=pos.numpy(),
        com_m=com.numpy(),
        hip_height_m=0.92 * hip,
    )
    return Ready(robot, q0, pos.numpy(), com.numpy(), hip, plan)


@pytest.fixture(scope="module")
def ready(biped: RobotModel) -> Ready:
    return _ready(biped)


def test_the_riccati_solution_is_stabilising_and_meets_its_equation() -> None:
    dt, z_c = PREVIEW_DT_S, 0.6
    a = np.array([[1.0, dt, dt * dt / 2.0], [0.0, 1.0, dt], [0.0, 0.0, 1.0]])
    b = np.array([[dt**3 / 6.0], [dt * dt / 2.0], [dt]])
    c = np.array([[1.0, 0.0, -z_c / GRAVITY]])
    a_t = np.block([[np.ones((1, 1)), c @ a], [np.zeros((3, 1)), a]])
    b_t = np.vstack([c @ b, b])
    q = np.zeros((4, 4))
    q[0, 0] = 1.0
    r = 1.0e-6
    p = _solve_dare(a_t, b_t, q, r)
    s = r + float((b_t.T @ p @ b_t)[0, 0])
    residual = a_t.T @ p @ a_t - (a_t.T @ p @ b_t) @ (b_t.T @ p @ a_t) / s + q - p
    assert float(np.max(np.abs(residual))) <= 1.0e-9 * float(np.max(np.abs(p)))
    np.testing.assert_allclose(p, p.T, atol=0.0)
    k = (b_t.T @ p @ a_t) / s
    assert max(abs(np.linalg.eigvals(a_t - b_t @ k))) < 1.0
    # The preview gains fade: what the ZMP does 1.6 s ahead weighs under 1% of the next step.
    _, _, g_d, _, _ = _preview_gains(dt, z_c, 160)
    assert abs(g_d[-1]) < 1.0e-2 * abs(g_d[1])


def test_the_plan_lays_out_half_full_and_closing_steps_and_its_com_follows_the_zmp(
    ready: Ready,
) -> None:
    plan = ready.plan
    gait = plan.gait
    assert [s.displacement_m for s in plan.steps] == [(0.06, 0.0), (0.06, 0.0)]
    assert plan.steps[0].foot == ready.robot.feet[0]
    assert plan.steps[1].foot == ready.robot.feet[1]
    assert plan.steps[0].liftoff_s == pytest.approx(gait.settle_s)
    assert plan.steps[0].touchdown_s - plan.steps[0].liftoff_s == pytest.approx(
        gait.single_support_s
    )
    four = _ready(load_builtin_robot("demo_biped_12dof"), GaitSpec(steps=4)).plan
    assert [s.displacement_m[0] for s in four.steps] == [0.06, 0.12, 0.12, 0.06]
    # The cart-table ZMP of the planned CoM stays within a few mm of the reference.
    assert plan.zmp_tracking_max_m < 0.006
    # The plan starts at rest where the robot is and ends over the middle of the closed feet.
    np.testing.assert_allclose(plan.com_m[0], ready.com_m[:2], atol=1e-12)
    end = plan.com_m[-1]
    centre = ready.positions_m[:, :2].mean(0) + np.array([0.06, 0.0])
    np.testing.assert_allclose(end, centre, atol=0.003)
    # While one foot swings the ZMP reference sits under the other.
    swing = plan.steps[0]
    mid = (swing.liftoff_s + swing.touchdown_s) / 2.0
    stance = [
        i for i, c in enumerate(ready.robot.points) if c.link == swing.stance_foot
    ]
    np.testing.assert_allclose(
        plan.zmp_at(mid), ready.positions_m[stance, :2].mean(0), atol=1e-9
    )
    # com_at is continuous across the preview samples.
    x0, v0, _ = plan.com_at(mid - 1e-9)
    x1, v1, _ = plan.com_at(mid + 1e-9)
    np.testing.assert_allclose(x0, x1, atol=1e-8)
    np.testing.assert_allclose(v0, v1, atol=1e-6)


def test_the_bent_knee_start_lowers_the_base_and_keeps_the_soles_where_they_were(
    ready: Ready,
) -> None:
    robot = ready.robot
    plant = ImpulseContactPlant(robot.tree, robot.points, GroundContact())
    zero = torch.zeros(robot.tree.n, dtype=DTYPE)
    before, _, _ = plant.contact_kinematics(
        torch.as_tensor(robot.q0, dtype=DTYPE), zero
    )
    np.testing.assert_allclose(ready.positions_m, before.numpy(), atol=1e-4)
    assert robot.q0[2] - ready.q0[2] == pytest.approx(0.08 * ready.hip_m, abs=1e-6)
    np.testing.assert_allclose(
        ready.q0[[0, 1, 3, 4, 5]], robot.q0[[0, 1, 3, 4, 5]], atol=1e-6
    )
    knees = [i for i, n in enumerate(robot.tree.joint_names) if "knee" in n]
    assert knees and all(abs(ready.q0[i] - robot.q0[i]) > 0.05 for i in knees)


def test_gaits_and_steps_out_of_reach_are_refused(ready: Ready) -> None:
    with pytest.raises(ValueError, match="steps must be"):
        GaitSpec(steps=1).check()
    with pytest.raises(ValueError, match="settle_s"):
        GaitSpec(settle_s=0.5).check()
    with pytest.raises(ValueError, match="swing_height_m"):
        GaitSpec(swing_height_m=0.5).check()
    with pytest.raises(ValueError, match="longer than this robot can reach"):
        plan_walk(
            GaitSpec(step_length_m=0.3),
            feet=(ready.robot.feet[0], ready.robot.feet[1]),
            points=ready.robot.points,
            positions_m=ready.positions_m,
            com_m=ready.com_m,
            hip_height_m=0.4,
        )
    with pytest.raises(ValueError, match="first_foot must be one of"):
        plan_walk(
            GaitSpec(first_foot="pelvis"),
            feet=(ready.robot.feet[0], ready.robot.feet[1]),
            points=ready.robot.points,
            positions_m=ready.positions_m,
            com_m=ready.com_m,
            hip_height_m=0.4,
        )


def test_the_swing_rises_travels_and_comes_down_in_order() -> None:
    period = 0.6
    start = _swing_profile(0.0, period)
    end = _swing_profile(1.0, period)
    assert start[0] == 0.0 and start[3] == 0.0  # on the floor where it was
    assert end[0] == pytest.approx(1.0) and end[3] == pytest.approx(0.0)
    assert end[6] == pytest.approx(1.0)  # pressing into the floor at touch-down
    # It is clear of the floor before it moves forward much, and over the foothold before it
    # comes down.
    lifted = _swing_profile(0.15, period)
    assert lifted[0] < 0.05 and lifted[3] > 0.3
    over = _swing_profile(0.8, period)
    assert over[0] == pytest.approx(1.0) and over[3] > 0.3
    assert max(
        _swing_profile(t, period)[3] for t in np.linspace(0, 1, 101)
    ) == pytest.approx(1.0)


def test_a_point_outside_the_soles_is_pulled_onto_them_with_the_margin() -> None:
    square = np.array([[0.0, 0.0], [0.1, 0.0], [0.1, 0.1], [0.0, 0.1]])
    inside, out = _clamp_to_support(square, np.array([0.05, 0.05]), 0.005)
    np.testing.assert_allclose(inside, [0.05, 0.05])
    assert out == 0.0
    moved, out = _clamp_to_support(square, np.array([0.13, 0.05]), 0.005)
    np.testing.assert_allclose(moved, [0.095, 0.05], atol=1e-12)
    assert out == pytest.approx(0.035)


def test_the_step_gate_keeps_the_foot_down_when_the_capture_point_runs_away(
    ready: Ready,
) -> None:
    plan = ready.plan
    step = plan.steps[0]
    x, v, _ = plan.com_at(step.liftoff_s)
    com = np.array([x[0], x[1], plan.com_height_m])

    def tracker() -> WalkTracker:
        return WalkTracker(
            plan=plan,
            points=tuple(ready.robot.points),
            footholds_m=ready.positions_m.copy(),
            gate_m=0.02,
        )

    # On the plan the foot lifts: its points stop being support and follow the swing.
    on_plan = tracker()
    ref = on_plan.reference(
        step.liftoff_s + 0.01, com, np.array([*v, 0.0]), ready.positions_m
    )
    assert on_plan.stopped is None and on_plan.swing == step
    swing = [i for i, c in enumerate(ready.robot.points) if c.link == step.foot]
    assert not ref.support[swing].any()

    # Falling sideways away from the stance foot at 1 m/s: no ZMP on that sole can catch it.
    away = 1.0 if ready.positions_m[swing, 1].mean() > com[1] else -1.0
    gated = tracker()
    ref = gated.reference(
        step.liftoff_s + 0.01,
        com,
        np.array([v[0], v[1] + away, 0.0]),
        ready.positions_m,
    )
    assert gated.stopped is not None and gated.stopped["before_step"] == 1
    assert "beyond its edge" in gated.stopped["reason"]
    assert gated.swing is None and ref.support.all()
    np.testing.assert_allclose(ref.points_m.reshape(-1, 3), ready.positions_m)


def test_the_impulse_floor_carries_a_held_robot_and_never_pulls(ready: Ready) -> None:
    robot = ready.robot
    plant = ImpulseContactPlant(robot.tree, robot.points, GroundContact())
    kp, kd = drive_gains(robot.tree.n, "stiff_hold")
    q_ref = torch.as_tensor(robot.q0, dtype=DTYPE)
    q = q_ref.clone()
    q[2] += 0.003  # dropped from 3 mm, straight-legged
    qd = torch.zeros(robot.tree.n, dtype=DTYPE)
    tau = torch.zeros(robot.tree.n, dtype=DTYPE)
    for _ in range(200):
        q, qd, state = plant.step(q, qd, tau, 0.002, drive=(kp, kd, q_ref))
        assert np.all(state.forces_n[:, 2] >= 0.0)
        mu = GroundContact().friction_mu / math.sqrt(2.0)
        assert np.all(
            np.abs(state.forces_n[:, :2]) <= mu * state.forces_n[:, 2:3] + 1e-9
        )
    weight = robot.free.total_mass_kg * GRAVITY
    assert state.forces_n[:, 2].sum() == pytest.approx(weight, rel=0.02)
    # It rests at most the allowed depth into the floor, plus solver slack.
    assert float(state.positions_m[:, 2].min()) > -4.0e-4
    assert float(qd.abs().max()) < 0.05
    assert plant.not_converged_steps <= plant.steps // 50


@pytest.fixture(scope="module")
def walked(
    biped: RobotModel, tmp_path_factory: pytest.TempPathFactory
) -> dict[str, object]:
    bag = tmp_path_factory.mktemp("bag") / "demo.walk_bag"
    return walk_run(
        biped,
        gait=GaitSpec(steps=2, hold_s=0.3),
        sensors=SensorSpec(),
        ros2_bag_dir=bag,
    )


def test_the_walk_is_read_by_its_sensors_and_the_estimate_stays_close(
    walked: dict[str, object],
) -> None:
    est = walked["state_estimate"]
    assert isinstance(est, dict)
    assert est["sensors"]["rate_hz"] == pytest.approx(500.0)
    assert est["imu_link"] == "pelvis"
    assert est["contact"]["agreement"] > 0.9
    assert est["orientation"]["peak_tilt_error_deg"] < 1.0
    assert est["position"]["peak_error_mm"] < 15.0
    assert est["position"]["estimated_travel_mm"] == pytest.approx(
        est["position"]["true_travel_mm"], abs=10.0
    )
    assert est["velocity"]["rms_error_mm_s"] < 30.0
    run = walked["walk"]
    assert isinstance(run, dict)
    assert est["steps"] == run["steps_run"]
    bag = est["ros2_bag"]
    assert bag["messages"] == est["steps"] * len(bag["topics"])
    assert {t["name"] for t in bag["topics"]} >= {"/imu/data", "/joint_states"}


def test_the_demo_biped_walks_its_steps_on_the_native_floor(
    walked: dict[str, object],
) -> None:
    doc = walked
    assert doc["schema"] == WALK_SCHEMA
    run = doc["walk"]
    assert isinstance(run, dict)
    assert run["walked"] is True and run["fell"] is None and run["stopped"] is None
    assert run["steps_completed"] == run["steps_planned"] == 2
    assert run["distance_m"] == pytest.approx(0.06, abs=0.005)
    assert run["peak_slip_m"] < 0.003
    assert run["peak_com_error_m"] < 0.01
    assert run["peak_torque_utilisation"] <= 1.0 + 1e-9
    assert max(landing["landing_error_mm"] for landing in run["landings"]) < 5.0
    assert run["qp"]["not_converged_steps"] <= run["qp"]["steps"] // 50
    assert len(run["frames"]) == 2 + len(run["landings"])
    series = run["series"]
    assert len(series["time_s"]) == len(series["com_m"]) == len(series["foot_height_m"])
    # Each foot is in the air once, as high as the gait asks, then back on the floor.
    heights = np.array(series["foot_height_m"])
    assert heights.max(0) == pytest.approx([0.04, 0.04], abs=0.01)
    assert np.all(np.abs(heights[-1]) < 0.002)
    plan = doc["plan"]
    assert [s["step"] for s in plan["footsteps"]] == [1, 2]
    assert plan["distance_mm"] == pytest.approx(60.0)
    assert doc["safety"]["backup"] == "stand on both feet where they are"
    assert "not a validation" in str(doc["scope"])
    assert len(str(doc["receipt_sha256"])) == 64


def test_walk_runs_refuse_what_they_cannot_simulate(biped: RobotModel) -> None:
    with pytest.raises(ValueError, match="dt_s"):
        walk_run(biped, dt_s=0.01)
    with pytest.raises(ValueError, match="crouch_m"):
        walk_run(biped, crouch_m=1.0)
    with pytest.raises(ValueError, match="payload mass_kg"):
        walk_run(biped, payload=Payload("pelvis", 0.0, (0.0, 0.0, 0.0)))
    with pytest.raises(ValueError, match="which links are the feet"):
        walk_run(load_builtin_robot("demo_arm_6dof"))


def _keys(doc: object, prefix: str = "") -> set[str]:
    out: set[str] = set()
    if isinstance(doc, dict):
        for k, v in doc.items():
            out.add(prefix + k)
            if k not in {
                "links",
                "link_rotations",
                "native",
            }:  # keyed by name, not schema
                out |= _keys(v, prefix + k + ".")
    elif isinstance(doc, list) and doc and isinstance(doc[0], dict):
        out |= _keys(doc[0], prefix + "[].")
    return out


def test_the_workbench_fixture_has_the_fields_a_walk_run_returns(
    walked: dict[str, object],
) -> None:
    """If this fails, regenerate ``humanoidWalk.fixture.json`` (``walk_run`` on the demo biped,
    2 steps, ``mujoco_check=True``, ``sensors`` on, ``robot_file`` and the bag's ``path`` set as
    the harness sets them) and update
    ``HumanoidWalk`` in ``frontend/workbench/src/lib/robotics.ts``."""
    import json
    from pathlib import Path

    fixture_path = (
        Path(__file__).resolve().parents[2]
        / "frontend/workbench/src/__tests__/humanoidWalk.fixture.json"
    )
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    mujoco = fixture.pop("mujoco")
    doc = dict(walked)
    doc["robot_file"] = fixture["robot_file"]
    est = dict(doc["state_estimate"])  # type: ignore[call-overload]
    est["ros2_bag"] = {
        **est["ros2_bag"],
        "path": "robots/formamech_demo_biped.walk_bag",
    }
    doc["state_estimate"] = est
    assert _keys(doc) == _keys(fixture)
    # The MuJoCo walk has the native walk's fields, plus what MuJoCo was and the comparison.
    assert _keys(mujoco) == _keys(doc["walk"]) | {
        "plant_info",
        *(f"plant_info.{k}" for k in mujoco["plant_info"]),
        "comparison",
        *(f"comparison.{k}" for k in mujoco["comparison"]),
    }
