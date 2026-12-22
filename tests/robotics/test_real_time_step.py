"""The parts of a control step that make it fast enough: one-pass state, warm QP, friction, clock.

Each is held against the slower, general code it stands in for. No test asserts a wall time, which
depends on the machine; what makes a step cheap, few Newton steps per QP, is asserted instead.
"""

from __future__ import annotations

import gc

import numpy as np
import pytest
import torch

from piginot.robotics.compiled import COMPILED
from piginot.robotics.dense_qp import DenseQp, QpResult
from piginot.robotics.floating_base import GroundContact, NativeContactPlant
from piginot.robotics.humanoid_balance import (
    BalanceController,
    StepClock,
    com_and_jacobian,
    drive_gains,
    free_robot,
    stand_run,
    steady_steps,
)
from piginot.robotics.joint_friction import DryFrictionStep, solve_with_dry_friction
from piginot.robotics.rigid_body import DTYPE, KinematicTree
from piginot.robotics.robot_import import load_builtin_robot, parse_urdf
from piginot.robotics.tree_state import LinkMotion, TreeStateEvaluator

# Two arms off one turning base, one with a slide and a link behind a fixed joint.
BRANCHES = b"""<robot name="branches">
  <link name="base"/>
  <link name="turret"><inertial><origin xyz="0 0.01 0.1"/><mass value="3"/>
    <inertia ixx="0.02" iyy="0.03" izz="0.04" ixy="0.001" ixz="0" iyz="0.002"/></inertial></link>
  <link name="arm"><inertial><origin xyz="0.2 0 0.01"/><mass value="1.5"/>
    <inertia ixx="0.002" iyy="0.02" izz="0.02" ixy="0" ixz="0.001" iyz="0"/></inertial></link>
  <link name="slider"><inertial><origin xyz="0 0 0.05"/><mass value="0.7"/>
    <inertia ixx="0.003" iyy="0.003" izz="0.001" ixy="0" ixz="0" iyz="0"/></inertial></link>
  <link name="tool"><inertial><mass value="0.3"/>
    <inertia ixx="0.001" iyy="0.001" izz="0.001" ixy="0" ixz="0" iyz="0"/></inertial></link>
  <link name="flap"><inertial><origin xyz="0 0.1 0"/><mass value="0.9"/>
    <inertia ixx="0.004" iyy="0.001" izz="0.004" ixy="0" ixz="0" iyz="0"/></inertial></link>
  <joint name="turn" type="continuous"><parent link="base"/><child link="turret"/>
    <origin xyz="0 0 0.2" rpy="0.1 0 0"/><axis xyz="0 0 1"/></joint>
  <joint name="lift" type="revolute"><parent link="turret"/><child link="arm"/>
    <origin xyz="0.1 0 0.1" rpy="0 0.3 0"/><axis xyz="0 1 0"/>
    <limit lower="-2" upper="2" effort="50" velocity="3"/></joint>
  <joint name="slide" type="prismatic"><parent link="arm"/><child link="slider"/>
    <origin xyz="0.4 0 0" rpy="0 0 0.4"/><axis xyz="1 0 1"/>
    <limit lower="-0.2" upper="0.2" effort="50" velocity="1"/></joint>
  <joint name="weld" type="fixed"><parent link="slider"/><child link="tool"/>
    <origin xyz="0.05 0.02 0.1" rpy="0.5 0 0.2"/></joint>
  <joint name="swing" type="revolute"><parent link="turret"/><child link="flap"/>
    <origin xyz="0 -0.1 0.05"/><axis xyz="1 0 0"/>
    <limit lower="-2" upper="2" effort="50" velocity="3"/></joint>
</robot>"""


@pytest.mark.parametrize("which", ["biped", "branches"])
def test_the_one_pass_state_is_the_trees_own(which: str) -> None:
    if which == "biped":
        robot = free_robot(load_builtin_robot("demo_biped_12dof"))
        tree, link = robot.tree, robot.feet[0]
        points = tuple((c.link, c.point_m) for c in robot.points)
    else:
        tree = KinematicTree(parse_urdf(BRANCHES))
        points = (
            ("tool", (0.1, -0.02, 0.03)),
            ("flap", (0.0, 0.2, 0.0)),
        )
        link = "tool"
    evaluate = TreeStateEvaluator(tree, points)
    motion = LinkMotion(tree, link)
    rng = np.random.default_rng(3)
    n, h = tree.n, 1e-6
    for _ in range(5):
        q, qd = rng.uniform(-1.0, 1.0, n), rng.uniform(-2.0, 2.0, n)
        state = evaluate(q, qd)
        exact = {"rtol": 0.0, "atol": 1e-10}
        mass = tree.mass_matrix(q)[0].numpy()
        np.testing.assert_allclose(state.mass_matrix, mass, **exact)
        bias = tree.bias_forces(q, qd)[0].numpy()
        np.testing.assert_allclose(state.bias, bias, **exact)
        com, com_jac, total = com_and_jacobian(tree, torch.as_tensor(q, dtype=DTYPE))
        assert evaluate.mass_kg == pytest.approx(total, rel=1e-12)
        np.testing.assert_allclose(state.com_m, com.numpy(), **exact)
        np.testing.assert_allclose(state.com_jacobian, com_jac.numpy(), **exact)
        for i, (on, local) in enumerate(points):
            rot, pos = tree.link_poses(q, (on,))
            at = pos[0, 0].numpy() + rot[0, 0].numpy() @ np.array(local)
            np.testing.assert_allclose(state.points_m[i], at, **exact)
        # The Jacobians and the drifts against differences of the positions along the motion.
        ahead, back = evaluate(q + h * qd, qd), evaluate(q - h * qd, qd)
        near = {"rtol": 0.0, "atol": 1e-7}
        slope = (ahead.points_m - back.points_m) / (2.0 * h)
        np.testing.assert_allclose(state.points_velocity_m_s, slope, **near)
        slope = (ahead.points_jacobian - back.points_jacobian) @ qd / (2.0 * h)
        np.testing.assert_allclose(state.points_drift_m_s2, slope, **near)
        slope = (ahead.com_jacobian - back.com_jacobian) @ qd / (2.0 * h)
        np.testing.assert_allclose(state.com_drift_m_s2, slope, **near)
        # And how one link moves, for the part mounted on it.
        qdd = rng.uniform(-5.0, 5.0, n)
        for ours, trees in zip(
            motion(state, qdd), tree.link_motion(q, qd, qdd, link), strict=True
        ):
            np.testing.assert_allclose(ours, trees[0].numpy(), **exact)


def test_the_state_refuses_points_that_cannot_move() -> None:
    tree = KinematicTree(parse_urdf(BRANCHES))
    with pytest.raises(ValueError, match="does not move"):
        TreeStateEvaluator(tree, (("base", (0.0, 0.0, 0.0)),))
    with pytest.raises(ValueError, match="does not move"):
        LinkMotion(tree, "base")


def _assert_optimal(
    found: QpResult, p: np.ndarray, q: np.ndarray, a: np.ndarray, *bounds: np.ndarray
) -> None:
    lo, hi = bounds
    assert found.converged
    x, y, ax = found.x, found.y, a @ found.x
    assert float(np.abs(p @ x + q + a.T @ y).max()) < 1e-6
    assert float(np.maximum(lo - ax, ax - hi).max()) < 1e-6
    # A row only pushes from the bound it lies on.
    assert np.all(np.abs(ax - hi)[y > 1e-6] < 1e-6)
    assert np.all(np.abs(ax - lo)[y < -1e-6] < 1e-6)


def _random_qp(
    rng: np.random.Generator, n: int, rows: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A feasible problem with a semidefinite cost, two equalities and duplicated rows."""
    root = rng.normal(size=(n, n - 2))
    a = rng.normal(size=(rows, n))
    a[-3:] = a[2:5]  # degenerate: the same row twice
    inside = a @ rng.normal(size=n)
    room = rng.uniform(0.0, 1.0, (2, rows))
    room[:, :2] = 0.0
    room[:, -3:] = room[:, 2:5]
    box = np.vstack([a, np.eye(n)])
    lo = np.concatenate([inside - room[0], np.full(n, -10.0)])
    hi = np.concatenate([inside + room[1], np.full(n, 10.0)])
    return root @ root.T, 3.0 * rng.normal(size=n), box, lo, hi


def test_the_qp_is_solved_exactly_cold_warm_and_with_rows_that_only_touch() -> None:
    rng = np.random.default_rng(11)
    for _ in range(40):
        problem = _random_qp(rng, 12, 16)
        qp = DenseQp()
        cold = qp.solve(*problem)
        _assert_optimal(cold, *problem)
        again = qp.solve(*problem)
        assert again.converged and again.iterations <= 2
        np.testing.assert_allclose(again.x, cold.x, atol=1e-5)
        # Move a bound that did not push until it just touches the solution: whether its row
        # pushes is then a matter of rounding, and must not matter.
        p, q, a, lo, hi = problem
        touch = hi.copy()
        idle = np.flatnonzero((np.abs(cold.y) < 1e-9) & (hi > lo))
        touch[idle] = np.maximum(a @ again.x, lo)[idle]
        nudged = qp.solve(p, q, a, lo, touch)
        _assert_optimal(nudged, p, q, a, lo, touch)
        assert nudged.iterations <= 6


def test_the_qp_says_when_it_has_no_solution_and_refuses_crossed_bounds() -> None:
    p, q, a = np.eye(2), np.zeros(2), np.array([[1.0, 0.0], [1.0, 0.0]])
    apart = DenseQp().solve(p, q, a, np.array([1.0, -9.0]), np.array([9.0, -1.0]))
    assert not apart.converged
    with pytest.raises(ValueError, match="above its upper bound"):
        DenseQp().solve(p, q, a, np.ones(2), np.zeros(2))


def test_the_quick_friction_step_is_the_general_one() -> None:
    rng = np.random.default_rng(5)
    n, dt = 18, 0.002
    friction = np.where(np.arange(n) < 6, 0.0, rng.uniform(0.1, 6.0, n))
    quick = DryFrictionStep(friction)
    root = rng.normal(size=(n, n)) * 10.0 ** rng.uniform(-1.0, 0.5, n)
    a = root @ root.T + 1e-2 * np.eye(n)
    r = rng.normal(size=n)
    sliding = stuck = 0
    for _ in range(60):
        r = r + 0.05 * rng.normal(size=n)  # nearly the same problem, as in a run
        v = quick.velocities(a, 0.05 * r, dt)
        general, _ = solve_with_dry_friction(
            torch.as_tensor(a)[None],
            torch.as_tensor(0.05 * r)[None],
            torch.as_tensor(dt * friction),
        )
        np.testing.assert_allclose(v, general[0].numpy(), rtol=0.0, atol=1e-7)
        sliding += int((general[0, 6:] != 0.0).sum())
        stuck += int((general[0, 6:] == 0.0).sum())
    assert sliding > 0 and stuck > 0
    free = DryFrictionStep(np.zeros(n)).velocities(a, r, dt)
    np.testing.assert_allclose(a @ free, r, atol=1e-9)


def test_a_standing_robots_qp_mostly_needs_one_newton_step() -> None:
    robot = free_robot(load_builtin_robot("demo_biped_12dof"))
    tree = robot.tree
    plant = NativeContactPlant(tree, robot.points, GroundContact())
    state = plant.evaluate(robot.q0, np.zeros(tree.n))
    controller = BalanceController(
        tree,
        robot.points,
        friction_mu=GroundContact().friction_mu,
        effort_limits=robot.effort,
        q_posture=robot.q0,
        com_target_m=state.com_m,
    )
    kp, kd = drive_gains(tree.n, "balance")
    newton = []
    for _ in range(60):
        out = controller.step(state, dt_s=0.002)
        assert out.converged
        newton.append(out.iterations)
        ahead = state.qd + 0.002 * out.qdd
        q, qd, _ = plant.step(
            state, out.tau, 0.002, drive=(kp, kd, robot.q0), drive_velocity=ahead
        )
        state = plant.evaluate(q, qd)
    assert float(np.mean(newton)) < 1.5


def test_a_run_reports_its_speed_and_leaves_the_garbage_collector_as_it_was() -> None:
    assert gc.isenabled()
    doc = stand_run(load_builtin_robot("demo_biped_12dof"), duration_s=0.1, dt_s=0.002)
    assert gc.isenabled()
    for run in (doc["balance"], doc["stiff_hold"]):
        speed = run["real_time"]
        assert speed["step_budget_ms"] == 2.0
        assert 0.0 < speed["mean_step_ms"] <= speed["max_step_ms"]
        assert speed["p99_step_ms"] <= speed["max_step_ms"]
        assert speed["factor"] == pytest.approx(2.0 / speed["mean_step_ms"], rel=1e-2)
        assert 0 <= speed["late_steps"] <= run["steps_run"]
        assert speed["paused_steps"] is None or (
            0 <= speed["paused_steps"] <= speed["late_steps"]
        )
        assert speed["compiled"] is COMPILED and speed["warm_up_s"] >= 0.0
    with pytest.raises(RuntimeError), steady_steps():
        assert not gc.isenabled()
        raise RuntimeError
    assert gc.isenabled()


def test_the_clock_counts_the_steps_that_took_longer_than_they_simulate() -> None:
    clock = StepClock(0.002)
    clock._ms = [1.0, 1.0, 1.0, 1.0, 3.0, 5.0]
    # The computer paused the run during the last but one; the last was late by its own work.
    clock._own_ms = [1.0, 1.0, 1.0, 1.0, 1.2, 4.9]
    assert clock.summary() == {
        "factor": 1.0,
        "step_budget_ms": 2.0,
        "mean_step_ms": 2.0,
        "p99_step_ms": 4.9,
        "max_step_ms": 5.0,
        "late_steps": 2,
        "paused_steps": 1,
        "compiled": COMPILED,
        "warm_up_s": 0.0,
    }
    assert clock.wall_s == pytest.approx(0.012)
    clock._own_ms = None  # Windows cannot tell
    assert clock.summary()["paused_steps"] is None
