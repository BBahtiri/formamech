"""The command filter: right geometry, the smallest change, and never a target it cannot stop from."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.optimize import minimize

from piginot.robotics import command_guard as cg
from piginot.robotics.collision import SelfCollision
from piginot.robotics.guard_setup import accelerations_available, guard_document
from piginot.robotics.rigid_body import KinematicTree
from piginot.robotics.robot_import import load_builtin_robot

START = np.radians([-60.0, 45.0, -100.0, 0.0, -35.0, 0.0])
ROOM = {
    "floor_z_mm": 100.0,
    "keep_out_center_mm": [450.0, 0.0, 350.0],
    "keep_out_radius_mm": 120.0,
}


def _document(**given: Any) -> dict[str, Any]:
    model = load_builtin_robot("demo_arm_6dof")
    return guard_document(
        model, **{"rate_hz": 100.0, "payload_kg": 2.0, "start": START, **given}
    )


def _guard(**given: Any) -> cg.CommandGuard:
    return cg.CommandGuard(cg.GuardConfig.from_document(_document(**given)))


def _drive(
    guard: cg.CommandGuard, commands: Any, q: Any
) -> tuple[np.ndarray, list[str]]:
    """Feed commands to a robot that follows perfectly; the targets sent and their statuses."""
    c = guard.config
    path, seen = [np.array(q)], []
    for k, command in enumerate(commands):
        now = k / c.rate_hz
        guard.set_state(now, c.joint_names, path[-1])
        guard.set_command(now, command)
        out = guard.tick(now)
        path.append(np.array(out.target))
        seen.append(out.status)
    return np.array(path), seen


@pytest.mark.parametrize("robot", ["demo_arm_6dof", "demo_biped_12dof"])
def test_distances_and_gradients_are_those_of_the_robot_model(robot: str) -> None:
    model = load_builtin_robot(robot)
    doc = guard_document(model, rate_hz=100.0, **ROOM)
    geometry = cg.RobotGeometry(cg.GuardConfig.from_document(doc))
    tree = KinematicTree(model, payload_link=model.default_tool_link())
    q = np.random.default_rng(3).uniform(-1.0, 1.0, (20, model.dof))
    links = tuple(w["link"] for w in doc["watched_links"])
    at = tree.link_poses(q, links)[1].numpy()
    ours, n = geometry.clearances(q), len(links)
    np.testing.assert_allclose(ours[:, :n], at[..., 2] - 0.1, atol=1e-12)
    np.testing.assert_allclose(
        ours[:, n : 2 * n],
        np.linalg.norm(at - np.array([0.45, 0.0, 0.35]), axis=-1) - 0.12,
        atol=1e-12,
    )
    assert bool(doc["pairs"]) == (robot == "demo_biped_12dof")
    if doc["pairs"]:
        np.testing.assert_allclose(
            1000.0 * ours[:, 2 * n :].min(axis=1),
            SelfCollision(model, tree).clearance_mm(q),
            atol=1e-9,
        )
    rows, h = np.arange(ours.shape[1]), 1e-6
    for pose in q[:3]:
        ahead = geometry.clearances(pose + h * np.eye(model.dof))
        behind = geometry.clearances(pose - h * np.eye(model.dof))
        np.testing.assert_allclose(
            geometry.gradients(pose, rows), (ahead - behind).T / (2 * h), atol=1e-6
        )


def test_the_robots_own_links_stay_apart() -> None:
    model = load_builtin_robot("demo_biped_12dof")
    doc = guard_document(model, rate_hz=100.0)
    unguarded = cg.RobotGeometry(cg.GuardConfig.from_document(doc))
    low, high = model.joint_limits()
    hit = 0
    for seed in range(10):
        guard = cg.CommandGuard(cg.GuardConfig.from_document(doc))
        goal = np.random.default_rng(seed).uniform(low, high)
        path, _ = _drive(guard, [goal] * 150, model.home_configuration())
        room = guard.geometry.clearances(path) - guard.geometry.margins
        assert room.min() > -1e-4
        straight = np.linspace(model.home_configuration(), goal, 60)
        hit += int(unguarded.clearances(straight).min() < 0.0)
    assert hit >= 3, "the goals must be ones that a robot without the filter hits"


def test_the_change_is_the_smallest_one_that_meets_every_row() -> None:
    rng = np.random.default_rng(5)
    for _ in range(12):
        wanted = rng.normal(size=4)
        rows = rng.normal(size=(3, 4))
        inside = rng.uniform(-0.8, 0.8, 4)
        least = rows @ inside - 0.05
        x, met = cg.nearest_allowed(
            wanted, rows, least, -np.ones(4), np.ones(4), rounds=4000, tolerance=1e-13
        )
        assert met
        best = minimize(
            lambda v, w=wanted: float(((v - w) ** 2).sum()),
            inside,
            jac=lambda v, w=wanted: 2 * (v - w),
            bounds=[(-1.0, 1.0)] * 4,
            constraints=[{"type": "ineq", "fun": lambda v, a=rows, b=least: a @ v - b}],
            method="SLSQP",
            options={"ftol": 1e-14, "maxiter": 200},
        )
        np.testing.assert_allclose(x, best.x, atol=1e-5)
    # Without bounds, and when no point meets the rows.
    free = np.full(1, np.inf)
    x, met = cg.nearest_allowed([0.0], [[2.0]], [1.0], -free, free)
    assert met and x[0] == pytest.approx(0.5)
    assert not cg.nearest_allowed([0.0], [[1.0]], [2.0], -np.ones(1), np.ones(1))[1]
    assert not cg.nearest_allowed([0.0], [[0.0]], [1.0], -free, free)[1]


@pytest.mark.parametrize("surroundings", [{}, ROOM], ids=["limits only", "with a room"])
@pytest.mark.parametrize("rate_hz", [50.0, 250.0])
def test_no_command_breaks_a_limit_or_a_clearance(
    surroundings: dict[str, Any], rate_hz: float
) -> None:
    for seed in range(3):
        guard = _guard(
            rate_hz=rate_hz, self_collision=bool(surroundings), **surroundings
        )
        c = guard.config
        rng = np.random.default_rng(seed)
        low, high = c.lower + c.limit_margin, c.upper - c.limit_margin
        goals = [
            rng.uniform(low - 0.3, high + 0.3) for _ in range(4) for _ in range(50)
        ]
        goals = [goals[50 * (k // 50)] for k in range(200)]
        path, seen = _drive(guard, goals, START)
        speed = np.diff(path, axis=0) * rate_hz
        change = np.diff(np.vstack([np.zeros(6), speed]), axis=0) * rate_hz
        assert np.all(np.abs(speed) <= c.max_velocity * (1 + 1e-9))
        assert np.all(np.abs(change) <= c.max_acceleration * (1 + 1e-6))
        assert np.all(path >= low - 1e-9) and np.all(path <= high + 1e-9)
        if surroundings:
            room = guard.geometry.clearances(path) - guard.geometry.margins
            # The path between two checked poses may dip below the margin by a hair.
            assert room.min() > -1e-4
            assert {cg.STATUS_FILTERED, cg.STATUS_BRAKING} & set(seen)


def test_a_slow_clear_move_passes_unchanged() -> None:
    guard = _guard(**ROOM)
    goals = [START + np.array([0.002, 0, 0, 0, 0, 0]) * k for k in range(1, 40)]
    path, seen = _drive(guard, goals, START)
    assert set(seen[3:]) == {cg.STATUS_OK}
    np.testing.assert_allclose(path[10:], np.array(goals)[9:], atol=2e-3)


def test_it_brakes_along_a_checked_stop_when_the_inputs_fail() -> None:
    def moving() -> tuple[cg.CommandGuard, np.ndarray, float]:
        guard = _guard(**ROOM)
        goals = [START + np.array([1.0, 0, 0, 0, 0, 0])] * 15
        path, _ = _drive(guard, goals, START)
        return guard, path[-1], 15 / guard.config.rate_hz

    # The command stops coming.
    guard, q, now = moving()
    names, dt = guard.config.joint_names, 1.0 / guard.config.rate_hz
    for k in range(80):
        guard.set_state(now + k * dt, names, q)
        out = guard.tick(now + k * dt)
        before, q = q, np.array(out.target)
    assert out.status == cg.STATUS_TIMEOUT and out.status in cg.STOPPED
    np.testing.assert_allclose(q, before, atol=1e-12)

    # A target that is not a number, a late joint state, a robot that does not follow.
    guard, q, now = moving()
    guard.set_state(now, names, q)
    assert not guard.set_command(now, [math.nan] * 6)
    assert guard.tick(now).status == cg.STATUS_BAD_COMMAND
    guard, q, now = moving()
    guard.set_command(now + 1.0, q)
    assert guard.tick(now + 1.0).status == cg.STATUS_STALE_STATE
    # A clock that is set back makes what came before it stale.
    guard, q, now = moving()
    assert guard.tick(now - 5.0).status == cg.STATUS_STALE_STATE
    guard, q, now = moving()
    guard.set_state(now, names, q + 0.6)
    guard.set_command(now, q)
    assert guard.tick(now).status == cg.STATUS_NOT_FOLLOWING


def test_nothing_is_sent_before_the_robot_reports_where_it_is() -> None:
    guard = _guard()
    guard.set_command(0.0, START)
    out = guard.tick(0.0)
    assert out.status == cg.STATUS_WAITING and list(out.target) == []
    # Joint states of another device, or without all joints, are no state.
    guard.set_state(0.0, ["someone_else"], [0.0])
    assert guard.tick(0.0).status == cg.STATUS_WAITING


def test_a_robot_that_hangs_lower_than_its_target_gets_more_margin() -> None:
    """The gap between where the robot is and where it was sent comes on top of the margin."""
    goals = np.linspace(START, START + np.radians([0, 40.0, 0, 0, 0, 0]), 120)
    lowest = []
    for sag in (0.0, math.radians(1.0)):
        guard = _guard(floor_z_mm=100.0, self_collision=False)
        c, q = guard.config, START
        for k in range(300):
            now = k / c.rate_hz
            guard.set_state(now, c.joint_names, q + np.array([0, sag, 0, 0, 0, 0]))
            guard.set_command(now, goals[min(k, 119)])
            q = np.array(guard.tick(now).target)
        real = q + np.array([0, sag, 0, 0, 0, 0])
        lowest.append(float(guard.geometry.clearances(real[None])[0].min()))
    assert min(lowest) > 0.005 - 1e-4


def test_a_guard_file_is_read_as_written_and_refused_when_it_is_not_one(
    tmp_path: Path,
) -> None:
    doc = _document(**ROOM)
    path = tmp_path / "guard.json"
    path.write_text(json.dumps({**doc, "tested_in": {"clear": True}}), encoding="utf-8")
    config = cg.load_guard(str(path)).config
    assert list(config.joint_names) == [j["name"] for j in doc["joints"]]
    np.testing.assert_array_equal(
        config.max_acceleration, [j["max_acceleration"] for j in doc["joints"]]
    )
    for broken in ({**doc, "schema": "something-else"}, {**doc, "joints": []}):
        with pytest.raises(ValueError):
            cg.GuardConfig.from_document(broken)


def test_the_guard_file_says_where_its_limits_come_from() -> None:
    model = load_builtin_robot("demo_arm_6dof")
    light, heavy = (
        _document(payload_kg=0.0),
        _document(payload_kg=4.0),
    )
    assert light["acceleration_from"] == "effort_limits"
    assert all(
        a["max_acceleration"] >= b["max_acceleration"]
        for a, b in zip(light["joints"], heavy["joints"], strict=True)
    )
    given = _document(acceleration_limits=[1.0] * 6, velocity_limits=[0.5] * 6)
    assert given["acceleration_from"] == "given"
    assert {j["max_acceleration"] for j in given["joints"]} == {1.0}
    assert {j["max_velocity"] for j in given["joints"]} == {0.5}
    # At nearly every pose the joints can really speed up that fast, all at once.
    tree = KinematicTree(model, payload_link=model.default_tool_link())
    effort = np.array([float(j.effort_limit or 0) for j in model.moving_joints])
    low, high = model.joint_limits()
    accel = accelerations_available(tree, effort, 4.0, low, high)
    q = np.random.default_rng(9).uniform(low, high, (400, 6))
    torque = np.abs(tree.gravity_torques(q, payload_kg=4.0).numpy()) + np.einsum(
        "bij,j->bi", np.abs(tree.mass_matrix(q, payload_kg=4.0).numpy()), accel
    )
    assert np.mean(np.all(torque <= effort, axis=1)) > 0.85


@pytest.mark.parametrize(
    ("given", "words"),
    [
        ({"rate_hz": math.inf}, "control_rate_hz"),
        ({"limit_margin_share": 0.5}, "margin_fraction"),
        ({"velocity_limits": [1.0]}, "velocity_limits needs 6"),
        ({"acceleration_limits": [0.0] * 6}, "acceleration_limits needs 6"),
    ],
)
def test_guard_file_refusals(given: dict[str, Any], words: str) -> None:
    with pytest.raises(ValueError, match=words):
        _document(**given)
