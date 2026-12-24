"""The carried part's stress limit in the command filter, and in the arm runs that test it."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from piginot.fem.inertial_loads_3d import load_coefficients, von_mises
from piginot.geometry.mesh3d import make_brick_tet4_mesh
from piginot.robotics import command_guard as cg
from piginot.robotics.guard_setup import guard_document, with_part_limit
from piginot.robotics.mpc import _solve_box_qp
from piginot.robotics.newton_scenarios import part_arrays_from_mesh
from piginot.robotics.part_health import (
    FatigueSpec,
    PartHealthModel,
    PartHealthSpec,
    PartMaterial,
    build_part_health_model,
    build_part_health_models,
    felt_loads,
)
from piginot.robotics.part_paced_move import PartPacedMove
from piginot.robotics.rigid_body import KinematicTree
from piginot.robotics.robot_import import load_builtin_robot
from piginot.robotics.robot_model import RobotModel
from piginot.robotics.robot_runs import (
    PART_LINK_NAME,
    _steady_move,
    mount_part,
    track_with_mpc,
)
from piginot.robotics.ros2_package import generate_ros2_safety_package

BRACKET = make_brick_tet4_mesh(80.0, 10.0, 6.0, nx=16, ny=2, nz=2)
START = np.radians([-60.0, 45.0, -100.0, 0.0, -35.0, 0.0])
ROOM: dict[str, Any] = {
    "floor_z_mm": 100.0,
    "keep_out_center_mm": [450.0, 0.0, 350.0],
    "keep_out_radius_mm": 120.0,
}
PAYLOADS = (0.0, 2.0)
RUN_LIMIT = 27.5  # MPa: the swing below takes the bracket a little over it


def _bracket(limit_mpa: float) -> tuple[PartHealthModel, ...]:
    return build_part_health_models(
        BRACKET,
        material=PartMaterial("Aluminium 6061-T6", 68_900.0, 0.33, 2700.0),
        spec=PartHealthSpec(
            allowable_von_mises_mpa=1.5 * limit_mpa,
            safety_factor=1.5,
            fatigue=FatigueSpec.uniform_material_law(310.0, "aluminium"),
        ),
        mount_faces=("x_min",),
        tool_faces=("x_max",),
        payloads_kg=PAYLOADS,
    )


@pytest.fixture(scope="module")
def bracket() -> tuple[PartHealthModel, ...]:
    return _bracket(30.0)


def _limited(
    parts: tuple[PartHealthModel, ...], limit_mpa: float
) -> tuple[PartHealthModel, ...]:
    return tuple(
        replace(p, spec=replace(p.spec, allowable_von_mises_mpa=1.5 * limit_mpa))
        for p in parts
    )


def _arm(rpy_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> RobotModel:
    nodes, tets, _ = part_arrays_from_mesh(BRACKET)
    model, _ = mount_part(
        load_builtin_robot("demo_arm_6dof"),
        nodes_mm=nodes,
        tets=tets,
        density_kg_m3=2700.0,
        offset_mm=(5.0, -5.0, 12.0),
        rpy_deg=rpy_deg,
    )
    return model


def _on_a_rail(model: RobotModel) -> RobotModel:
    """The same arm on a carriage: its second joint slides instead of turning."""
    joints = list(model.joints)
    k = next(i for i, j in enumerate(joints) if j.name == model.moving_joints[1].name)
    joints[k] = replace(
        joints[k], kind="prismatic", lower=-0.5, upper=0.5, velocity_limit=1.0
    )
    return replace(model, joints=tuple(joints))


def _guard_file(
    model: RobotModel, parts: tuple[PartHealthModel, ...], **given: Any
) -> dict[str, Any]:
    margin = given.pop("margin_share", 0.0)
    doc = guard_document(
        model, **{"rate_hz": 100.0, "payload_kg": 2.0, "start": START, **given}
    )
    return with_part_limit(doc, model, parts, margin_share=margin)


def _stress(
    model: RobotModel, part: PartHealthModel, q: Any, qd: Any, qdd: Any
) -> np.ndarray:
    """Peak von Mises stress by the robot model and every node of the part."""
    motion = KinematicTree(model).link_motion(q, qd, qdd, PART_LINK_NAME)
    loads = load_coefficients(*(v.numpy() for v in motion))
    peak: np.ndarray = von_mises(part.basis.stress_at(loads)[:, part.evaluated]).max(1)
    return peak


def _drive(
    guard: cg.CommandGuard, goals: list[np.ndarray], start: np.ndarray, each: int
) -> tuple[np.ndarray, list[cg.GuardOutput]]:
    c = guard.config
    path, out = [start], []
    for k in range(each * len(goals)):
        now = k / c.rate_hz
        guard.set_state(now, c.joint_names, path[-1])
        guard.set_command(now, goals[k // each])
        out.append(guard.tick(now))
        path.append(np.array(out[-1].target))
    return np.array(path), out


def _along(
    model: RobotModel, part: PartHealthModel, path: np.ndarray, rate_hz: float
) -> np.ndarray:
    """The part's peak stress while the joints go through ``path`` exactly."""
    speed = np.diff(path, axis=0, prepend=path[:1]) * rate_hz
    return _stress(model, part, path[:-1], speed[:-1], np.diff(speed, axis=0) * rate_hz)


@pytest.mark.parametrize("slides", [False, True], ids=["hinges", "with a slider"])
def test_the_filters_stress_is_that_of_the_robot_and_the_part_model(
    bracket: tuple[PartHealthModel, ...], slides: bool
) -> None:
    model = _arm((20.0, -35.0, 70.0))
    if slides:
        model = _on_a_rail(model)
    doc = _guard_file(model, bracket, start=None)
    config = cg.GuardConfig.from_document(doc)
    assert config.part is not None
    geometry = cg.RobotGeometry(config)
    ours = cg.PartStress(config, config.part, geometry)
    rng = np.random.default_rng(8)
    q, qd, qdd = (s * rng.uniform(-1.0, 1.0, (200, 6)) for s in (0.4, 2.0, 15.0))
    motion = KinematicTree(model).link_motion(q, qd, qdd, PART_LINK_NAME)
    theirs = load_coefficients(*(v.numpy() for v in motion))
    loads = ours.loads(q, qd, qdd)
    np.testing.assert_allclose(loads, theirs, atol=1e-9)
    # The scaled deviator has the length of the von Mises stress, and few nodes hold the peak.
    peak = np.maximum(*(_stress(model, p, q, qd, qdd) for p in bracket))
    share = doc["part"]["peak_share"]
    assert 0.98 <= share <= 1.0
    assert np.all(ours.peak(loads) <= peak * (1.0 + 1e-6))
    assert np.all(ours.peak(loads) >= share * peak * (1.0 - 1e-6))
    # Accelerations act linearly, as the smallest change of them takes for granted.
    still = np.zeros((1, 6))
    for k in range(3):
        slopes = ours.slopes(geometry.poses(q[k : k + 1]))
        rest = ours.loads(q[k : k + 1], qd[k : k + 1], still)
        np.testing.assert_allclose(rest + qdd[k] @ slopes, loads[k : k + 1], atol=1e-9)


def test_the_guard_file_says_what_it_holds_and_is_read_back(
    bracket: tuple[PartHealthModel, ...],
) -> None:
    doc = _guard_file(_arm(), bracket, margin_share=0.1)
    part = doc["part"]
    assert part["name"] == PART_LINK_NAME and part["material"] == "Aluminium 6061-T6"
    assert part["carried_kg"] == [0.0, 2.0]
    assert part["limit_mpa"] == pytest.approx(30.0)
    assert part["held_mpa"] == pytest.approx(27.0 * part["peak_share"])
    assert len(part["nodes_mm"]) < 40 < bracket[0].evaluated.sum()
    again = cg.GuardConfig.from_document(json.loads(json.dumps(doc))).part
    assert again is not None and again.held == part["held_mpa"]

    for change, words in (
        ({"joint": 6}, "hang on one of the joints"),
        ({"held_mpa": 31.0}, "held_mpa"),
        ({"stress": [[]] * 12}, "one node or more"),
    ):
        with pytest.raises(ValueError, match=words):
            cg.GuardConfig.from_document({**doc, "part": {**part, **change}})
    with pytest.raises(ValueError, match="carries no part"):
        with_part_limit(doc, load_builtin_robot("demo_arm_6dof"), bracket)
    with pytest.raises(ValueError, match="stress model is missing"):
        with_part_limit(doc, _arm(), ())
    with pytest.raises(ValueError, match="margin"):
        with_part_limit(doc, _arm(), bracket, margin_share=0.95)


@pytest.mark.parametrize("limit_mpa", [26.0, 30.0])
def test_no_command_overstresses_the_part(
    bracket: tuple[PartHealthModel, ...], limit_mpa: float
) -> None:
    """Targets that jump about, among a floor, a sphere and the joint limits."""
    model, parts = _arm(), _limited(bracket, limit_mpa)
    doc = _guard_file(model, parts, **ROOM)
    held = doc["part"]["held_mpa"]
    low, high = model.joint_limits()
    unlimited = 0.0
    for seed in range(3):
        rng = np.random.default_rng(seed)
        goals = [
            np.clip(START + rng.uniform(-1.5, 1.5, 6), 0.9 * low, 0.9 * high)
            for _ in range(4)
        ]
        guard = cg.CommandGuard(cg.GuardConfig.from_document(doc))
        path, out = _drive(guard, goals, START, 60)
        stress = _along(model, parts[1], path, 100.0)
        assert stress.max() <= 1.01 * held / doc["part"]["peak_share"]
        shares = np.array([o.part_share for o in out]) * limit_mpa
        assert np.all(np.abs(shares - stress) <= 0.02 * limit_mpa)
        assert any(o.status == cg.STATUS_PART for o in out)
        room = guard.geometry.clearances(path) - guard.geometry.margins
        assert room.min() > -1e-4
        free = cg.CommandGuard(cg.GuardConfig.from_document({**doc, "part": None}))
        path, out = _drive(free, goals, START, 60)
        assert out[0].part_share is None
        unlimited = max(unlimited, _along(model, parts[1], path, 100.0).max())
    assert unlimited > 1.5 * limit_mpa


def test_the_robot_gets_there_without_passing_its_target(
    bracket: tuple[PartHealthModel, ...],
) -> None:
    model = _arm()
    goal = START * np.array([-1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    times = []
    for limit in (200.0, 30.0, 27.0):
        doc = _guard_file(model, _limited(bracket, limit))
        guard = cg.CommandGuard(cg.GuardConfig.from_document(doc))
        path, _ = _drive(guard, [goal], START, 200)
        assert np.abs(path[-1] - goal).max() < 1e-3
        assert np.degrees((path - goal)[:, 0].max()) < 0.1
        times.append(np.flatnonzero(np.abs(path - goal).max(axis=1) > 1e-3)[-1])
    assert times == sorted(times) and times[2] > 1.1 * times[0]


def test_a_lost_command_stops_the_robot_as_gently_as_the_part_needs(
    bracket: tuple[PartHealthModel, ...],
) -> None:
    model, parts = _arm(), _limited(bracket, 27.0)
    doc = _guard_file(model, parts)
    guard = cg.CommandGuard(cg.GuardConfig.from_document(doc))
    goal = START * np.array([-1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    path, _ = _drive(guard, [goal], START, 50)
    assert np.abs(path[-1] - path[-2]).max() > 0.01  # at speed
    c, stopped = guard.config, [*path]
    for k in range(50, 160):
        guard.set_state(k / 100.0, c.joint_names, stopped[-1])
        out = guard.tick(k / 100.0)
        stopped.append(np.array(out.target))
    assert out.status == cg.STATUS_TIMEOUT
    assert np.array_equal(stopped[-1], stopped[-2])
    stress = _along(model, parts[1], np.array(stopped), 100.0)
    assert stress.max() <= 1.01 * doc["part"]["held_mpa"] / doc["part"]["peak_share"]


def test_a_robot_that_starts_over_the_limit_never_makes_it_worse(
    bracket: tuple[PartHealthModel, ...],
) -> None:
    model, parts = _arm(), _limited(bracket, 20.0)
    still = np.zeros((1, 6))
    at_rest = _stress(model, parts[1], START[None], still, still)[0]
    assert at_rest > 20.0
    guard = cg.CommandGuard(cg.GuardConfig.from_document(_guard_file(model, parts)))
    # Turning the wrist brings the bracket upright, where the load bends it less.
    goal = START + np.radians([0.0, 0.0, 0.0, 0.0, 60.0, 0.0])
    path, _ = _drive(guard, [goal], START, 400)
    stress = _along(model, parts[1], path, 100.0)
    assert stress.max() <= 1.01 * at_rest


SWING: dict[str, Any] = {
    "start_joint_positions": [-60, 45, -100, 0, -35, 0],
    "target_joint_positions": [60, 45, -100, 0, -35, 0],
    "payload_range_kg": PAYLOADS,
    "true_payload_kg": 2.0,
    "assumed_payload_kg": 0.0,
    "payload_offset_mm": (80.0, 5.0, 3.0),
    "tool_link": PART_LINK_NAME,
    "floor_z_mm": 0.0,
}


def test_an_arm_run_keeps_its_part_within_the_limit(
    bracket: tuple[PartHealthModel, ...],
) -> None:
    parts = _limited(bracket, RUN_LIMIT)
    doc = track_with_mpc(_arm(), **SWING, filter_type="fast", part_health=parts)
    loop, health = doc["closed_loop"], doc["part_health"]
    assert doc["unfiltered"]["part_peak_utilisation"] > 1.0
    assert loop["part_peak_utilisation"] <= 1.0 and loop["arrived"]
    assert max(loop["part_utilisation"]) == pytest.approx(loop["part_peak_utilisation"])
    assert health["verdict"] == "PASS", health["reasons"]
    assert health["peak"]["utilisation"] == pytest.approx(
        loop["part_peak_utilisation"], abs=1e-5
    )
    gate = health["gate"]
    assert gate["kind"] == "filter"
    assert gate["unfiltered_peak_utilisation"] > 1.0
    assert health["other_runs"].keys() == {"with a payload of 0 kg"}
    assert 0.7 < health["standing"]["at the target"] < 0.9
    fatigue = health["fatigue"]
    assert fatigue["cycle"] == "the run there and back"
    assert fatigue["service_cycles"] == 1.0e7 and "service_steps" not in fatigue
    assert fatigue["damage"] == pytest.approx(1.0e7 * fatigue["damage_per_cycle"])
    assert "sets the pace" in health["warnings"][0]
    assert doc["guard"]["part"]["limit_mpa"] == pytest.approx(RUN_LIMIT)

    # Planned for the part, the robot lands on its target and the filter has little left to do.
    assert max(loop["overshoot"]) < 1.0 and gate["eased_share"] < 0.1
    assert gate["move_time_for_part_s"] > doc["move_time_s"]


def test_a_part_that_is_only_watched_fails_when_it_is_overstressed(
    bracket: tuple[PartHealthModel, ...],
) -> None:
    parts = _limited(bracket, RUN_LIMIT)
    watched = track_with_mpc(
        _arm(), **SWING, filter_type="fast", part_health=parts, hold_part=False
    )
    assert watched["guard"]["part"] is None
    health = watched["part_health"]
    assert health["verdict"] == "FAIL" and "above the limit" in health["reasons"][0]
    assert health["gate"]["kind"] == "none" and health["gate"]["held_mpa"] is None

    # Another payload of the range fails the part too.
    lighter = track_with_mpc(
        _arm(),
        **{**SWING, "true_payload_kg": 0.0},
        filter_type="fast",
        part_health=parts,
        hold_part=False,
    )["part_health"]
    assert lighter["peak"]["utilisation"] < 0.1 and lighter["verdict"] == "FAIL"
    assert "with a payload of 2 kg the part reaches" in lighter["reasons"][0]

    # Without any filter the part is judged on the one run there is.
    alone = track_with_mpc(
        _arm(), **{**SWING, "steps": 40}, safety_filter=False, part_health=parts
    )
    assert "unfiltered" not in alone
    assert alone["part_health"]["fatigue"]["skipped"] == "the target was not reached"


def test_an_arm_run_refuses_a_part_model_that_does_not_fit(
    bracket: tuple[PartHealthModel, ...],
) -> None:
    with pytest.raises(ValueError, match="mount the meshed part"):
        track_with_mpc(
            load_builtin_robot("demo_arm_6dof"),
            **{**SWING, "tool_link": None},
            part_health=bracket,
        )
    with pytest.raises(ValueError, match="missing for a carried mass of 1 kg"):
        track_with_mpc(_arm(), **{**SWING, "true_payload_kg": 1.0}, part_health=bracket)


def test_one_factorisation_gives_the_same_fields_as_one_per_payload(
    bracket: tuple[PartHealthModel, ...],
) -> None:
    alone = build_part_health_model(
        BRACKET,
        material=bracket[1].material,
        spec=bracket[1].spec,
        mount_faces=("x_min",),
        tool_faces=("x_max",),
        payload_kg=2.0,
    )
    np.testing.assert_allclose(bracket[1].basis.stress, alone.basis.stress, rtol=1e-9)
    assert bracket[1].basis.first_frequency_hz == pytest.approx(
        alone.basis.first_frequency_hz
    )
    empty, loaded = (p.basis for p in bracket)
    assert empty.payload_point_mm is None and loaded.payload_point_mm is not None
    assert (
        empty.first_frequency_hz is not None and loaded.first_frequency_hz is not None
    )
    assert empty.first_frequency_hz > loaded.first_frequency_hz


def test_the_ros2_package_ships_the_parts_limit_and_tests_that_pass(
    bracket: tuple[PartHealthModel, ...], tmp_path: Path
) -> None:
    guard = _guard_file(_arm(), bracket, margin_share=0.15, **ROOM)
    manifest = generate_ros2_safety_package(
        guard, tmp_path, package_name="arm_safety", node_name="arm_safety"
    )
    words = " / ".join(manifest["keeps"])
    assert "stress in the carried part (Aluminium 6061-T6) below 30 MPa" in words
    assert "with up to 2 kg on it" in words
    root = tmp_path / "arm_safety"
    node = (root / "arm_safety" / "safety_node.py").read_text(encoding="utf-8")
    assert "~/part_stress_share" in node
    assert "~/part_stress_share" in (root / "README.md").read_text(encoding="utf-8")
    # Run as a user would, with nothing of FormaMech on the path.
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "test"],
        cwd=root,
        env={**os.environ, "PYTHONPATH": str(root)},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 0, done.stdout[-2000:]


def _paced(
    bracket: tuple[PartHealthModel, ...],
    held: float,
    start: Any,
    end: Any,
    swing_s: float = 0.0,
) -> tuple[PartPacedMove, cg.GuardConfig, cg.PartStress]:
    config = cg.GuardConfig.from_document(_guard_file(_arm(), bracket))
    assert config.part is not None
    part = cg.PartStress(config, config.part, cg.RobotGeometry(config))
    move = PartPacedMove(
        start,
        end,
        config.max_velocity,
        config.max_acceleration,
        part,
        held,
        0.0,
        swing_s,
    )
    return move, config, part


def test_the_planned_move_does_not_make_the_part_swing(
    bracket: tuple[PartHealthModel, ...],
) -> None:
    """The part hangs still, the move starts, speeds up, brakes and ends: what swings after it?"""
    end = START + np.radians([120.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    dt, held, slowest = 0.002, 25.0, 30.0
    peaks, times = [], []
    for swing_s in (0.0, 1.0 / slowest):
        move, _, part = _paced(bracket, held, START, end, swing_s)
        assert move.duration_s is not None
        times.append(move.duration_s)
        sent, q = START, [START, START]
        for _ in range(int(1.2 * move.duration_s / dt)):
            sent = move.ahead(sent, 1, dt)[0, :6]
            q.append(sent)
        path = np.array(q)
        np.testing.assert_allclose(path[-1], end, atol=1e-3)
        speed = np.diff(path, axis=0) / dt
        push = np.diff(speed, axis=0, prepend=0.0 * speed[:1]) / dt
        loads = part.loads(path[:-1], speed, push)
        calm = float(part.peak(loads).max())
        felt, _ = felt_loads(loads, dt, np.full(12, slowest))
        peaks.append(float(part.peak(felt).max()) / calm)
        assert calm <= 1.01 * held
    assert peaks[0] > 1.05
    assert peaks[1] < 1.01
    assert times[1] == pytest.approx(times[0] + 1.0 / slowest)


def test_the_planned_move_is_the_fastest_the_part_takes(
    bracket: tuple[PartHealthModel, ...],
) -> None:
    end = START + np.radians([120.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    dt, held = 0.002, 25.0
    move, config, part = _paced(bracket, held, START, end)
    assert move.duration_s is not None
    sent, q = START, [START]
    for _ in range(int(1.2 * move.duration_s / dt)):
        sent = move.ahead(sent, 1, dt)[0, :6]
        q.append(sent)
    path = np.array(q)
    speed = np.diff(path, axis=0) / dt
    push = np.diff(np.vstack([0.0 * speed[:1], speed]), axis=0) / dt
    stress = part.peak(part.loads(path[:-1], speed, push))
    assert stress.max() <= 1.01 * held
    assert np.all(np.abs(speed) <= config.max_velocity * (1.0 + 1e-9))
    assert np.all(np.abs(push) <= config.max_acceleration * (1.0 + 1e-6))
    np.testing.assert_allclose(path[-1], end, atol=1e-3)
    moving = np.abs(speed[:, 0]) > 0.02 * config.max_velocity[0]
    assert dt * moving.sum() == pytest.approx(move.duration_s, rel=0.05)
    # Nothing is left unused: the part is at the held stress, or the joint at its speed limit.
    share = np.maximum(stress / held, np.abs(speed[:, 0]) / config.max_velocity[0])
    assert np.quantile(share[moving], 0.05) > 0.97

    # A part that takes anything leaves the move to the joints.
    free = _paced(bracket, 1.0e6, START, end)[0]
    plain = _steady_move(START, end, config.max_velocity, config.max_acceleration, 0.0)[
        1
    ]
    assert free.duration_s == pytest.approx(plain, rel=0.01)
    assert free.duration_s < move.duration_s

    # Held back by the filter, the plan waits for the robot; and it knows when it cannot be done.
    waiting = _paced(bracket, held, START, end)[0]
    for _ in range(int(1.0 / dt)):
        waiting.ahead(START, 1, dt)
    assert waiting.at < waiting.AHEAD + 0.02
    upright = START + np.radians([0.0, 0.0, 0.0, 0.0, -30.0, 0.0])
    down = START + np.radians([0.0, 0.0, 0.0, 0.0, 80.0, 0.0])
    over = _paced(bracket, 18.0, upright, down)[0]
    assert over.duration_s is None
    assert _paced(bracket, held, START, START)[0].duration_s == 0.0


def test_a_direct_solution_is_the_plan_the_iterations_come_close_to() -> None:
    rng = np.random.default_rng(1)
    root = rng.normal(size=(12, 12))
    h, g = root @ root.T + 1.0e-3 * np.eye(12), rng.normal(size=12)
    far, near, start = np.full(12, 1.0e6), np.full(12, 0.02), np.zeros(12)
    u, _, converged = _solve_box_qp(h, g, -far, far, start, direct=True)
    assert converged
    np.testing.assert_allclose(h @ u, -g, atol=1e-9)
    bound = _solve_box_qp(h, g, -near, near, start, max_iters=5000, direct=True)[0]
    # At a bound the push points out of the box, elsewhere there is none.
    push = h @ bound + g
    free = np.abs(bound) < near
    np.testing.assert_allclose(push[free], 0.0, atol=1e-4)
    assert not np.all(free) and np.all(push[~free] * bound[~free] <= 0.0)
