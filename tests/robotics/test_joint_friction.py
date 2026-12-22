"""Dry joint friction: the exact stick or slide solve, the plants it acts in and the controllers."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from piginot.robotics.floating_base import GroundContact
from piginot.robotics.humanoid_balance import drive_gains, free_robot, stand_run
from piginot.robotics.humanoid_walk import GaitSpec, walk_run
from piginot.robotics.impulse_contact import ImpulseContactPlant
from piginot.robotics.joint_friction import (
    FEED_FORWARD_SPEED,
    FrictionCompensator,
    friction_feed_forward,
    friction_summary,
    solve_with_dry_friction,
)
from piginot.robotics.rigid_body import DTYPE, KinematicTree, semi_implicit_euler_step
from piginot.robotics.robot_import import load_builtin_robot, parse_urdf
from piginot.robotics.robot_model import RobotModel
from piginot.robotics.robot_runs import pose_report, track_with_mpc

MASS_KG = 2.0
FRICTION_N = 5.0
SLIDER = b"""<robot name="slider"><link name="base"/>
  <link name="block"><inertial><mass value="2.0"/>
    <inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial></link>
  <joint name="slide" type="prismatic"><parent link="base"/><child link="block"/>
    <axis xyz="1 0 0"/><limit lower="-5" upper="5" effort="100" velocity="10"/>
    <dynamics damping="0" friction="5.0"/></joint></robot>"""


def _rubbing(model: RobotModel, share: float) -> RobotModel:
    """``model`` with a dry friction of ``share`` of each joint's effort limit."""
    return replace(
        model,
        joints=tuple(
            replace(j, friction=share * (j.effort_limit or 0.0)) for j in model.joints
        ),
    )


@pytest.fixture(scope="module")
def arm() -> RobotModel:
    return load_builtin_robot("demo_arm_6dof")


@pytest.fixture(scope="module")
def biped() -> RobotModel:
    return load_builtin_robot("demo_biped_12dof")


def _check_friction_law(
    a: torch.Tensor, r: torch.Tensor, limit: torch.Tensor
) -> torch.Tensor:
    """Solve and check every condition that makes the solution the only one; returns ``v``."""
    v, p = solve_with_dry_friction(a, r, limit)
    size = r.abs().amax(dim=1, keepdim=True)
    assert bool((((a @ v[:, :, None])[..., 0] + p - r).abs() <= 1e-9 * size).all())
    most = limit.expand_as(r)
    slides = v != 0.0
    # A sliding joint feels all of its friction, against its motion; a stuck one at most that.
    assert bool(
        ((p - most * torch.sign(v)).abs() <= 1e-9 * size)[slides & (most > 0)].all()
    )
    assert bool((p.abs() <= most + 1e-9 * size).all())
    return v


@pytest.mark.parametrize("n", [1, 6, 18])
def test_the_solve_meets_the_friction_law_on_badly_scaled_robots(n: int) -> None:
    rng = torch.Generator().manual_seed(n)
    basis = torch.randn((64, n, n), dtype=DTYPE, generator=rng)
    # Inertias from a light wrist to a heavy base: five decades.
    scale = 10.0 ** (5.0 * torch.rand((64, n), dtype=DTYPE, generator=rng) - 2.5)
    a = basis @ basis.mT + 1e-3 * torch.eye(n, dtype=DTYPE)
    a = a * scale[:, :, None].sqrt() * scale[:, None, :].sqrt()
    r = scale.sqrt() * torch.randn((64, n), dtype=DTYPE, generator=rng)
    limit = scale.sqrt() * torch.rand((64, n), dtype=DTYPE, generator=rng)
    limit[:, ::3] = 0.0  # some joints without friction
    v = _check_friction_law(a, r, limit)
    if n > 1:
        rubs = limit > 0.0
        assert bool((v[rubs] == 0.0).any()) and bool((v[rubs] != 0.0).any())


def test_a_block_sticks_below_its_friction_and_slides_off_at_the_right_rate() -> None:
    tree = KinematicTree(parse_urdf(SLIDER))
    dt = 0.01
    q = torch.tensor([[0.1]], dtype=DTYPE)
    qd = torch.zeros((1, 1), dtype=DTYPE)
    for _ in range(200):
        q, qd = semi_implicit_euler_step(tree, q, qd, np.array([4.99]), dt)
    assert float(qd) == 0.0 and float(q) == 0.1  # no creep, however long it is pushed
    _, moving = semi_implicit_euler_step(tree, q, qd, np.array([7.0]), dt)
    assert float(moving) == pytest.approx(dt * (7.0 - FRICTION_N) / MASS_KG, rel=1e-12)
    # Coasting: slows by F/m, then stops dead instead of being pushed back.
    speeds = [torch.tensor([[0.06]], dtype=DTYPE)]
    for _ in range(4):
        speeds.append(semi_implicit_euler_step(tree, q, speeds[-1], np.zeros(1), dt)[1])
    assert [float(s) for s in speeds] == pytest.approx([0.06, 0.035, 0.01, 0.0, 0.0])
    # Without its friction the same push moves it, and half of it needs half the force.
    _, free = semi_implicit_euler_step(
        tree, q, qd, np.array([4.0]), dt, friction_scale=0.0
    )
    assert float(free) == pytest.approx(dt * 4.0 / MASS_KG, rel=1e-12)
    each = semi_implicit_euler_step(
        tree,
        q.expand(2, 1),
        qd.expand(2, 1),
        np.array([4.0]),
        dt,
        friction_scale=torch.tensor([0.5, 1.0]),
    )[1]
    assert each[:, 0].tolist() == pytest.approx([dt * 1.5 / MASS_KG, 0.0])
    with pytest.raises(ValueError, match="friction_scale"):
        semi_implicit_euler_step(tree, q, qd, np.zeros(1), dt, friction_scale=-1.0)


def test_a_step_with_friction_is_differentiable_and_a_stuck_joint_has_no_slope(
    arm: RobotModel,
) -> None:
    tree = KinematicTree(_rubbing(arm, 0.05))
    q = torch.tensor([[0.1, 0.7, -1.6, 0.2, -0.6, 0.0]], dtype=DTYPE)
    qd = torch.tensor([[0.5, -0.4, 0.3, 0.0, 0.0, 0.0]], dtype=DTYPE)
    tau = tree.gravity_torques(q).detach()

    def speeds(t: torch.Tensor) -> torch.Tensor:
        return semi_implicit_euler_step(tree, q, qd, t, 0.002)[1]

    out = speeds(tau)
    stuck = out[0] == 0.0
    assert bool(stuck.any()) and bool((~stuck).any())
    slope = torch.autograd.functional.jacobian(speeds, tau)[0, :, 0, :]
    h = 1e-4
    for k in range(6):
        bump = torch.zeros_like(tau)
        bump[0, k] = h
        by_hand = (speeds(tau + bump) - speeds(tau - bump))[0] / (2.0 * h)
        torch.testing.assert_close(slope[:, k], by_hand, rtol=1e-6, atol=1e-9)
    assert float(slope[stuck].abs().max()) == 0.0


def test_floor_forces_and_joint_friction_are_solved_together(biped: RobotModel) -> None:
    robot = free_robot(_rubbing(biped, 0.03))
    tree = robot.tree
    assert tree.friction[:6].tolist() == [0.0] * 6  # none on the free base
    plant = ImpulseContactPlant(tree, robot.points, GroundContact())
    kp, kd = drive_gains(tree.n, "stiff_hold")
    dt = 0.002
    q_ref = torch.as_tensor(robot.q0, dtype=DTYPE)
    q, qd = q_ref.clone(), torch.zeros(tree.n, dtype=DTYPE)
    qd[0] = 0.2  # sliding forward, so joints move while the feet are down
    tau = torch.zeros(tree.n, dtype=DTYPE)
    sliding = stuck = 0
    for _ in range(40):
        jac = plant.contact_kinematics(q, qd)[2]
        m = tree.mass_matrix(q)[0]
        lhs = m + torch.diag(dt * tree.damping + dt * kd + dt * dt * kp)
        rhs = m @ qd + dt * (tau - tree.bias_forces(q, qd)[0] + kp * (q_ref - q))
        q, qd, state = plant.step(q, qd, tau, dt, drive=(kp, kd, q_ref))
        floor = torch.einsum(
            "pin,pi->n", jac, torch.as_tensor(state.forces_n * dt, dtype=DTYPE)
        )
        # Given the floor forces the step found, the joints' own friction law must hold.
        alone, _ = solve_with_dry_friction(
            lhs[None], (rhs + floor)[None], dt * tree.friction
        )
        torch.testing.assert_close(qd, alone[0], rtol=0.0, atol=2e-4)
        stuck += int((alone[0, 6:] == 0.0).sum())
        sliding += int((alone[0, 6:] != 0.0).sum())
    assert stuck > 0 and sliding > 0
    assert plant.not_converged_steps == 0


def test_the_compensator_pushes_where_the_plan_wants_to_go() -> None:
    f = np.array([10.0, 4.0])
    assert friction_feed_forward(
        f, np.array([1.0, -0.5 * FEED_FORWARD_SPEED])
    ) == pytest.approx([10.0, -2.0])
    comp = FrictionCompensator(f)
    still = np.zeros(2)
    assert comp.torque(still).tolist() == [0.0, 0.0]
    # The first joint sticks: one step's plan is too small to free it, a few are not.
    for _ in range(50):
        comp.plan(still, np.array([1.0e-3, 0.0]), 0.002)
    assert comp.torque(still) == pytest.approx([10.0, 0.0])
    for _ in range(200):
        comp.plan(still, still, 0.002)
    assert abs(comp.torque(still)[0]) < 0.1  # forgotten once the plan stops asking


def test_the_pose_check_adds_friction_only_to_what_starts_the_arm_moving(
    arm: RobotModel,
) -> None:
    pose = [0.0, 45.0, -100.0, 0.0, -35.0, 0.0]
    plain = pose_report(arm, joint_positions=pose, payload_kg=2.0)["dynamics"]
    rubs = pose_report(_rubbing(arm, 0.1), joint_positions=pose, payload_kg=2.0)[
        "dynamics"
    ]
    assert rubs["holding_torques"] == plain["holding_torques"]
    assert rubs["max_static_payload_kg"] == plain["max_static_payload_kg"]
    assert plain["starting_torques"] == plain["holding_torques"]
    assert plain["max_moving_payload_kg"] == plain["max_static_payload_kg"]
    extra = np.abs(rubs["starting_torques"]) - np.abs(rubs["holding_torques"])
    assert extra == pytest.approx(0.1 * np.array(rubs["effort_limits"]))
    assert rubs["max_moving_payload_kg"] < rubs["max_static_payload_kg"]
    over = 0.5 * (rubs["max_moving_payload_kg"] + rubs["max_static_payload_kg"])
    held = pose_report(_rubbing(arm, 0.1), joint_positions=pose, payload_kg=over)
    assert held["dynamics"]["within_effort_limits"] is True
    assert held["dynamics"]["can_start_moving"] is False


MOVE = {
    "start_joint_positions": [-20.0, 45.0, -100.0, 0.0, -35.0, 0.0],
    "target_joint_positions": [10.0, 50.0, -95.0, 5.0, -30.0, 5.0],
    "payload_range_kg": (2.0, 2.0),
    "safety_filter": False,
    "steps": 120,
}


def test_mpc_gets_closer_when_it_pushes_against_the_friction(arm: RobotModel) -> None:
    model = _rubbing(arm, 0.05)
    plain = track_with_mpc(arm, **MOVE)  # type: ignore[arg-type]
    known = track_with_mpc(model, **MOVE)  # type: ignore[arg-type]
    unknown = track_with_mpc(model, friction_compensation=False, **MOVE)  # type: ignore[arg-type]
    error = {
        k: d["closed_loop"]["max_joint_error_final"]
        for k, d in {"plain": plain, "known": known, "unknown": unknown}.items()
    }
    assert error["plain"] < error["known"] < 1.0 < error["unknown"]
    assert plain["joint_friction"]["applied"] is False
    assert "has none" in plain["scope"] and "has none" not in known["scope"]
    assert plain["closed_loop"]["friction_loss_j"] != [0.0] * 6  # viscous damping only
    assert known["joint_friction"]["compensated"] is True
    assert unknown["joint_friction"]["compensated"] is False
    assert known["joint_friction"]["coulomb"] == friction_summary(model)["coulomb"]
    assert sum(known["closed_loop"]["friction_loss_j"]) > sum(
        plain["closed_loop"]["friction_loss_j"]
    )
    # Joints really stick: without compensation some are at rest, still short of the target.
    path = np.array(unknown["closed_loop"]["joint_positions"][-10:])
    resting = np.all(path == path[0], axis=0)
    assert np.abs(unknown["closed_loop"]["final_joint_error"])[resting].max() > 1.0
    with pytest.raises(ValueError, match="friction_range"):
        track_with_mpc(model, friction_range=(1.1, 1.3), **MOVE)  # type: ignore[arg-type]


@pytest.mark.parametrize("share", [0.0, 0.01])
def test_the_filter_only_holds_where_a_rollout_showed_it_can(
    arm: RobotModel, share: float
) -> None:
    """A fast swing over a table with 4 kg the planner takes for 0.2 kg.

    The filter used to move its hold point to wherever the arm was, checked or not. Here that
    left it nothing safe to fall back on and the arm swung more than 10 mm into the table.
    """
    run = track_with_mpc(
        _rubbing(arm, share),
        start_joint_positions=[-60, 45, -100, 0, -35, 0],
        target_joint_positions=[60, 45, -100, 0, -35, 0],
        payload_range_kg=(0.0, 4.0),
        true_payload_kg=4.0,
        assumed_payload_kg=0.2,
        floor_z_mm=155.0,
        safety_margin_mm=5.0,
        steps=45,
    )
    assert run["unfiltered"]["violated"] is True
    loop = run["closed_loop"]
    assert loop["violated"] is False
    assert loop["min_clearance_mm"] > 4.9
    assert loop["filter_modified_fraction"] > 0.0
    assert loop["filter_covers_braking"] is True
    assert run["unfiltered"]["filter_covers_braking"] is None
    assert run["joint_friction"]["filter_range"] == ([0.7, 1.3] if share else None)


def test_mujoco_sticks_and_slides_the_same_way(arm: RobotModel) -> None:
    pytest.importorskip("mujoco")
    doc = track_with_mpc(
        _rubbing(arm, 0.03),
        friction_compensation=False,
        mujoco_check=True,
        **{**MOVE, "steps": 80},  # type: ignore[arg-type]
    )
    replay = doc["mujoco_replay"]
    assert replay["agrees"] is True
    # Some joints never break loose, others do: both simulators have to agree on which.
    assert replay["max_tool_difference_mm"] < 1.0e-4
    path = np.array(doc["closed_loop"]["joint_positions"])
    held = np.all(path == path[0], axis=0)
    assert held.any() and not held.all()


def test_the_biped_stands_with_friction_in_its_joints(biped: RobotModel) -> None:
    doc = stand_run(_rubbing(biped, 0.03), duration_s=0.6, compare_stiff_hold=False)
    assert doc["balance"]["stood"] is True
    assert doc["joint_friction"]["applied"] is True
    assert "exact values" in doc["scope"]


def test_the_biped_walks_with_friction_in_its_joints(biped: RobotModel) -> None:
    doc = walk_run(_rubbing(biped, 0.02), gait=GaitSpec(steps=2, hold_s=0.3))
    run = doc["walk"]
    assert run["walked"] is True and run["stopped"] is None
    assert run["distance_m"] == pytest.approx(0.06, abs=0.005)
    assert run["peak_com_error_m"] < 0.01
    assert doc["joint_friction"]["applied"] is True


def test_an_agent_can_set_the_friction_options(tmp_path: Path) -> None:
    from piginot.harness import FormaMechAgentHarness, HarnessBudget

    (tmp_path / "slider.urdf").write_bytes(SLIDER)
    h = FormaMechAgentHarness(tmp_path, budget=HarnessBudget(max_fem_solves=1))
    imported = h.invoke("robotics.import_robot", {"robot_path": "slider.urdf"})
    assert imported.ok, imported
    assert imported.result is not None
    assert imported.result["summary"]["warnings"] == []
    env = h.invoke(
        "control.robot_mpc_track",
        {
            "target_joint_positions": [50.0],
            "payload_range_kg": [0.0, 0.0],
            "safety_filter": False,
            "friction_compensation": False,
            "friction_range": [0.5, 1.5],
            "steps": 5,
        },
    )
    assert env.ok and env.result is not None, env
    assert env.result["joint_friction"]["compensated"] is False
    assert env.result["joint_friction"]["coulomb"] == [FRICTION_N]
