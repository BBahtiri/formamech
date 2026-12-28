"""The edge of a move or a walk: against closed forms, the dynamics itself, and driven runs."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from piginot.geometry.mesh3d import make_brick_tet4_mesh
from piginot.robotics.actuator_thermal import example_motors
from piginot.robotics.drivetrain import LuGreFriction
from piginot.robotics.newton_scenarios import part_arrays_from_mesh
from piginot.robotics.part_health import (
    FatigueSpec,
    PartHealthSpec,
    PartMaterial,
    build_part_health_model,
)
from piginot.robotics.part_life import PartWithPayload, payloads_to_solve
from piginot.robotics.rigid_body import KinematicTree
from piginot.robotics.robot_import import load_builtin_robot
from piginot.robotics.robot_model import Inertial, Joint, Link, RobotModel, Transform
from piginot.robotics.robot_runs import PART_LINK_NAME, mount_part
from piginot.robotics.walking_limits import Walker, edge_of_walking, walk_limits
from piginot.robotics.working_limits import (
    BALANCE,
    GRASP,
    JOINT_SPEED,
    JOINT_TORQUE,
    MOTOR_HEAT,
    PART,
    CarriedPart,
    Drives,
    Edge,
    Motors,
    Move,
    Use,
    fastest_move,
    fastest_moves,
    grasp_on,
    heaviest_payload,
    joint_speed_check,
    move_limits,
    try_move,
    with_friction,
)

G = 9.80665
TOP_SPEED = 1.875  # of a quintic move, over its mean speed
TOP_PUSH = 10.0 / math.sqrt(
    3.0
)  # its highest acceleration, for a way and a duration of one
NO_FRICTION = LuGreFriction(0.0, 0.0, 0.1, 0.0, 1.0e4)


def _pendulum(
    mass: float = 2.0, length: float = 0.5, axis: Any = (0.0, 0.0, 1.0)
) -> RobotModel:
    """One joint with a point mass; around the vertical it feels no weight."""
    tiny = 1.0e-9
    inertia = ((tiny, 0.0, 0.0), (0.0, tiny, 0.0), (0.0, 0.0, tiny))
    return RobotModel(
        name="pendulum",
        base_link="base",
        links=(
            Link("base", Inertial(1.0, (0.0, 0.0, 0.0), inertia)),
            Link("arm", Inertial(mass, (length, 0.0, 0.0), inertia)),
        ),
        joints=(
            Joint(
                "turn",
                "revolute",
                "base",
                "arm",
                Transform(),
                axis=axis,
                lower=-6.0,
                upper=6.0,
                velocity_limit=3.0,
                effort_limit=20.0,
            ),
        ),
    )


def _move(model: RobotModel, way: float = 1.5) -> Move:
    tree = KinematicTree(model, payload_link="arm", payload_point_m=(0.5, 0.0, 0.0))
    return Move(tree, np.zeros(1), np.array([way]), "arm", (0.5, 0.0, 0.0))


def _drives(move: Move, rubs: LuGreFriction = NO_FRICTION) -> Drives:
    return Drives(move, ("turn",), (rubs,))


@pytest.fixture(scope="module")
def arm() -> tuple[RobotModel, PartWithPayload]:
    """The demo arm with a bracket that carries up to 12 kg."""
    mesh = make_brick_tet4_mesh(100.0, 14.0, 8.0, nx=10, ny=2, nz=2)
    nodes, tets, _ = part_arrays_from_mesh(mesh)
    model, _ = mount_part(
        load_builtin_robot("demo_arm_6dof"),
        nodes_mm=nodes,
        tets=tets,
        density_kg_m3=2700.0,
    )
    solved = tuple(
        build_part_health_model(
            mesh,
            material=PartMaterial("Aluminium 6061-T6", 68_900.0, 0.33, 2700.0),
            spec=PartHealthSpec(
                allowable_von_mises_mpa=35.0,
                safety_factor=1.0,
                fatigue=FatigueSpec.uniform_material_law(310.0, "aluminium"),
            ),
            mount_faces=("x_min",),
            tool_faces=("x_max",),
            payload_kg=kg,
        )
        for kg in payloads_to_solve(12.0)
    )
    return model, PartWithPayload(solved)


def _arm_move(model: RobotModel, part: bool = True) -> Move:
    at = (0.1, 0.007, 0.004) if part else (0.0, 0.0, 0.0)
    tool = PART_LINK_NAME if part else model.default_tool_link()
    tree = KinematicTree(model, payload_link=tool, payload_point_m=at)
    start, end = np.radians([[-20, 45, -90, 0, 30, 0], [60, 30, -60, 0, 30, 0]])
    return Move(tree, start, end, tool, at)


def test_a_turn_without_weight_takes_what_the_closed_form_says() -> None:
    move = _move(_pendulum())
    way, inertia = 1.5, lambda kg: (2.0 + kg) * 0.25
    speed, without = joint_speed_check(move, ("turn",), (3.0,))
    assert speed is not None and without == []
    torque = _drives(move).torque_check(np.array([20.0]), 0.9)
    for kg in (0.0, 4.0, 50.0):
        by_speed = fastest_move(speed, kg, slowest_s=60.0, fastest_s=0.02)
        by_torque = fastest_move(torque, kg, slowest_s=60.0, fastest_s=0.02)
        assert by_speed.time_s == pytest.approx(TOP_SPEED * way / 3.0, rel=3e-3)
        assert by_torque.time_s == pytest.approx(
            math.sqrt(TOP_PUSH * way * inertia(kg) / 18.0), rel=3e-3
        )
        assert by_speed.time_s >= TOP_SPEED * way / 3.0 * (1.0 - 1e-3)
        assert by_speed.by == by_torque.by == "turn"
    light, heavy = fastest_moves(
        {JOINT_SPEED: speed, JOINT_TORQUE: torque},
        (0.0, 50.0),
        slowest_s=60.0,
        fastest_s=0.02,
    )
    assert light["stopped_by"]["what"] == JOINT_SPEED
    assert heavy["stopped_by"]["what"] == JOINT_TORQUE


def test_the_heaviest_payload_is_the_one_the_joint_can_hold() -> None:
    move = _move(_pendulum(axis=(0.0, 1.0, 0.0)), way=0.4)
    torque = _drives(move).torque_check(np.array([20.0]), 0.9)
    most = heaviest_payload(torque, slowest_s=1.0e3)
    assert most == pytest.approx(18.0 / (0.5 * G) - 2.0, rel=5e-3)
    assert heaviest_payload(torque, slowest_s=1.0e3, most_kg=0.5) is None
    weak = _drives(move).torque_check(np.array([5.0]), 0.9)
    assert heaviest_payload(weak, slowest_s=1.0e3) == 0.0


def test_the_torque_is_that_of_the_inverse_dynamics(
    arm: tuple[RobotModel, Any],
) -> None:
    move = _arm_move(arm[0])
    for kg, time_s in ((0.0, 0.7), (7.3, 1.9)):
        direct = move.tree.inverse_dynamics(
            move.q, move.rate / time_s, move.push / time_s**2, payload_kg=kg
        ).numpy()
        np.testing.assert_allclose(move.link_torque(kg, time_s), direct, atol=1e-9)


def test_friction_is_added_once_and_only_while_a_joint_turns() -> None:
    rubs = LuGreFriction(3.0, 3.0, 0.1, 0.5, 1.0e4)
    model = with_friction(_pendulum(), {"turn": rubs})
    assert model.joints[0].friction == 3.0 and model.joints[0].damping == 0.5
    assert with_friction(model, {"turn": rubs}) is model
    torque, friction, speed = _drives(_move(model), rubs).over(0.0, 1.0)
    assert friction[0, 0] == friction[-1, 0] == 0.0
    middle = len(speed) // 2
    assert friction[middle, 0] == pytest.approx(3.0 + 0.5 * speed[middle, 0])
    assert torque[middle, 0] == pytest.approx(friction[middle, 0], abs=1e-9)


def test_a_joint_without_a_speed_limit_is_named() -> None:
    move = _move(_pendulum())
    check, without = joint_speed_check(move, ("turn",), (None,))
    assert check is None and without == ["turn"]


def test_a_check_that_fails_in_between_ends_the_search_there() -> None:
    """A part can ring at one pace and be quiet at a faster one: nothing beyond the gap counts."""

    def check(_kg: float, time_s: float) -> Use:
        return Use(2.0 if 1.0 < time_s < 2.0 else 0.5, "here")

    edge = fastest_move(check, 0.0, slowest_s=10.0, fastest_s=0.1)
    assert edge.reached and edge.time_s == pytest.approx(2.0, rel=3e-3)
    assert fastest_move(
        lambda _k, _t: Use(0.1, "j"), 0.0, slowest_s=9.0, fastest_s=3.0
    ) == Edge(3.0, "j", False)
    assert fastest_move(
        lambda _k, _t: Use(9.0, "j"), 0.0, slowest_s=9.0, fastest_s=3.0
    ) == Edge(None, "j", True)


def test_the_motors_settle_at_their_limit_at_the_edge() -> None:
    model = _pendulum(mass=20.0)
    move = _move(model)
    weak = replace(example_motors(model)[0], copper_loss_w_per_nm2=3.0)
    drives = _drives(move)
    check = drives.heat_check(Motors((weak,)), rest_s=0.0)
    edge = fastest_move(check, 0.0, slowest_s=30.0, fastest_s=0.1)
    assert edge.reached and edge.time_s is not None
    assert check(0.0, edge.time_s).share == pytest.approx(1.0, abs=0.02)
    # The mean loss of the move, by hand: the winding settles where that much heat goes out.
    torque = move.link_torque(0.0, edge.time_s)[:, 0]
    square = float(np.trapezoid(torque**2, dx=1.0 / (len(torque) - 1)))
    resistance = (weak.winding_housing_k_per_w or 0.0) + (
        weak.housing_ambient_k_per_w or 0.0
    )
    limit = weak.max_winding_c - 10.0
    hot = 1.0 + 0.00393 * (limit - 25.0)
    assert 3.0 * square * hot * resistance == pytest.approx(limit - 25.0, rel=0.08)
    # A rest at the far end cools them, as no weight has to be held there.
    rested = drives.heat_check(Motors((weak,)), rest_s=10.0)
    assert rested(0.0, edge.time_s).share < 0.5
    assert math.isinf(check(1.0e6, 0.05).share)
    with pytest.raises(ValueError, match="ambient"):
        Motors((weak,), ambient_c=500.0)


def test_the_part_holds_back_a_heavy_payload(
    arm: tuple[RobotModel, PartWithPayload],
) -> None:
    model, solved = arm
    move = _arm_move(model)
    part = CarriedPart(move, solved, carries=True)
    # Standing still in the first pose: the stress of the FEM model for that pull.
    held = part.loads(1.0e6)
    peak, node, _ = part.peak(8.0, held, 1.0e6 / 160.0)
    there = solved.at(8.0)
    x, y, z, xy, yz, zx = np.moveaxis(
        np.tensordot(held[[0, 80, 160]], there.basis.stress[:, there.evaluated], 1),
        2,
        0,
    )
    square = 0.5 * ((x - y) ** 2 + (y - z) ** 2 + (z - x) ** 2)
    exact = float(np.sqrt(square + 3.0 * (xy**2 + yz**2 + zx**2)).max())
    assert peak == pytest.approx(exact, rel=0.005)
    assert solved.heavy.evaluated[node]
    edges = [
        fastest_move(part.check, kg, slowest_s=20.0, fastest_s=0.05).time_s
        for kg in (2.0, 6.0)
    ]
    assert edges[0] is not None and edges[1] is not None and edges[0] < edges[1]
    empty = CarriedPart(move, solved, carries=False)
    assert empty.check(8.0, 0.5) == empty.check(0.0, 0.5)


def test_the_grasp_slips_when_the_hand_pulls_harder_than_friction() -> None:
    """Two fingers on a payload that turns around the vertical, squeezed along its way."""
    move = _move(_pendulum(), way=1.5)
    contacts = [{"link": "arm", "point_mm": [500.0, y, 0.0]} for y in (-20.0, 20.0)]
    grasp = grasp_on(
        move, contacts, grasp_force_n=50.0, friction_mu=0.5, safety_factor=2.0
    )
    np.testing.assert_allclose(grasp.centre_m, (0.5, 0.0, 0.0), atol=1e-12)
    np.testing.assert_allclose(grasp.normals, ((0, 1, 0), (0, -1, 0)), atol=1e-12)
    check = grasp.check(move)
    # At rest each finger holds half the weight.
    assert check(1.0, 1.0e4).share == pytest.approx(
        2.0 * 0.5 * G / (0.5 * 50.0), rel=1e-6
    )
    assert check(2.0, 0.5).share > check(1.0, 0.5).share > check(1.0, 2.0).share
    with pytest.raises(ValueError, match="do not stay in place"):
        grasp_on(
            move,
            [contacts[0], {"link": "base", "point_mm": [500.0, 20.0, 0.0]}],
            grasp_force_n=50.0,
            friction_mu=0.5,
            safety_factor=2.0,
        )
    with pytest.raises(ValueError, match="two contacts"):
        grasp_on(
            move, contacts[:1], grasp_force_n=1.0, friction_mu=0.5, safety_factor=1.0
        )


def _arm_checks(move: Move, model: RobotModel) -> tuple[dict[str, Any], np.ndarray]:
    names = tuple(j.name for j in model.moving_joints)
    limits = np.array([float(j.effort_limit or 0.0) for j in model.moving_joints])
    rubs = tuple(
        LuGreFriction(j.friction, j.friction, 0.1, j.damping, 1e4)
        for j in model.moving_joints
    )
    speed, _ = joint_speed_check(
        move, names, [j.velocity_limit for j in model.moving_joints]
    )
    return {
        JOINT_SPEED: speed,
        JOINT_TORQUE: Drives(move, names, rubs).torque_check(limits),
    }, limits


def test_the_report_names_the_limit_and_its_edge_holds_when_driven(
    arm: tuple[RobotModel, PartWithPayload],
) -> None:
    model, solved = arm
    move = _arm_move(model)
    checks, limits = _arm_checks(move, model)
    doc = move_limits(
        model,
        move,
        checks,
        limits=limits,
        part_for=lambda _kg: CarriedPart(move, solved, True),
        most_kg=12.0,
        points=4,
    )
    assert doc["schema"] == "formamech.working-limits-v1" and doc["task"] == "move"
    first, last = doc["limits"][0], doc["limits"][-1]
    assert first["stopped_by"]["what"] == JOINT_SPEED
    assert last["stopped_by"]["what"] == PART
    assert "stress limit at (" in last["stopped_by"]["text"]
    times = [r["move_time_s"] for r in doc["limits"]]
    assert times == sorted(times) and times[-1] > times[0]
    assert last["uses"][PART]["share"] == pytest.approx(1.0, abs=0.01)
    assert doc["heaviest"]["payload_kg"] <= 12.0
    assert [t["holds"] for t in doc["trials"]] == [True] * 3
    assert doc["trials"][-1]["part_stress_share"] == pytest.approx(1.0, abs=0.02)
    # Clearly faster than the edge it does not hold.
    kg = last["payload_kg"]
    beyond = try_move(
        model,
        move,
        kg,
        0.8 * times[-1],
        limits=limits,
        part=CarriedPart(move, solved, True),
    )
    assert not beyond["holds"] and beyond["part_stress_share"] > 1.0


def test_a_move_the_robot_cannot_make_is_refused(arm: tuple[RobotModel, Any]) -> None:
    move = _arm_move(arm[0], part=False)
    checks, limits = _arm_checks(move, arm[0])
    weak = Drives(move, tuple("abcdef"), (NO_FRICTION,) * 6).torque_check(0.01 * limits)
    with pytest.raises(
        ValueError, match="not even slowly and without a payload: .* torque"
    ):
        move_limits(arm[0], move, {JOINT_TORQUE: weak}, limits=limits)
    with pytest.raises(ValueError, match="give payload_kg"):
        move_limits(arm[0], move, {JOINT_SPEED: checks[JOINT_SPEED]}, limits=limits)
    with pytest.raises(ValueError, match="nothing to check"):
        move_limits(arm[0], move, {}, limits=limits)
    with pytest.raises(ValueError, match="same start and target"):
        Move(move.tree, move.start, move.start, move.tool, move.point_m)


# ---- walks --------------------------------------------------------------------------------------


def _made_up(payload_kg: float, length: float) -> dict[str, Use]:
    """The torque goes up in a straight line with the step, and the robot falls beyond 0.35 m."""
    return {
        BALANCE: Use(math.inf if length > 0.35 else 0.0, "falls in step 3"),
        JOINT_TORQUE: Use((2.0 + payload_kg) * length, "knee"),
    }


def test_the_search_ends_between_the_last_walk_that_held_and_the_first_that_did_not() -> (
    None
):
    edge = edge_of_walking(_made_up, 1.0, (0.1, 0.5), closer=4)
    ok, bad = edge.ok, edge.bad
    assert edge.found and ok is not None and bad is not None
    assert ok.step_length_m <= 1.0 / 3.0 < bad.step_length_m
    assert bad.step_length_m - ok.step_length_m < 0.03
    assert len(edge.tried) == 4 + 4
    assert [t.holds for t in edge.tried[:4]] == [True, True, True, False]
    lengths = {t.step_length_m for t in edge.tried}
    assert ok.step_length_m in lengths, "only a simulated walk counts"


def test_the_edge_goes_back_to_where_both_simulations_hold() -> None:
    asked: list[float] = []

    def softer(_kg: float, length: float) -> Use:
        asked.append(length)
        return Use(math.inf if length > 0.22 else 0.0, "falls in step 2 elsewhere")

    edge = edge_of_walking(_made_up, 0.0, (0.1, 0.5), again=softer)
    assert edge.found and edge.ok is not None and edge.bad is not None
    assert edge.ok.step_length_m == asked[-1] <= 0.22 < edge.bad.step_length_m
    assert edge.bad.step_length_m - edge.ok.step_length_m <= 0.05 + 1e-12
    assert edge.bad.worst == (BALANCE, Use(math.inf, "falls in step 2 elsewhere"))
    assert not any(t.holds for t in edge.tried if t.step_length_m > 0.22 + 0.05)
    never = edge_of_walking(
        _made_up, 0.0, (0.1, 0.5), again=lambda _k, _l: Use(math.inf, "falls")
    )
    assert never.found and never.ok is None and never.bad is not None
    left = iter([True] * 6 + [False] * 9)
    late = edge_of_walking(
        _made_up, 0.0, (0.1, 0.5), again=softer, time_left=lambda: next(left)
    )
    assert not late.found and late.ok is None, "an edge that was not repeated is none"


def test_nothing_is_said_of_a_payload_that_time_did_not_allow() -> None:
    now = iter(range(10_000))
    robot = load_builtin_robot("demo_biped_12dof")

    class Quick(Walker):
        def __call__(self, payload_kg: float, step_length_m: float) -> dict[str, Use]:
            return _made_up(payload_kg, step_length_m)

    walker = Quick(robot, {}, robot.base_link)
    doc = walk_limits(
        walker, (0.0, 1.0, 2.0), (0.1, 0.5), clock=lambda: float(next(now))
    )
    assert [r["payload_kg"] for r in doc["limits"]] == [0.0, 1.0, 2.0]
    assert doc["limits"][0]["stopped_by"]["text"] == "the robot falls in step 3"
    assert doc["limits"][2]["stopped_by"]["what"] == JOINT_TORQUE
    speeds = [r["speed_mm_s"] for r in doc["limits"]]
    assert speeds == sorted(speeds, reverse=True)
    now = iter(range(10_000))
    short = walk_limits(
        walker,
        (0.0, 1.0, 2.0),
        (0.1, 0.5),
        stop_at=10.0,
        clock=lambda: float(next(now)),
    )
    assert len(short["limits"]) < 3 and "ended before the edge" in short["warnings"][0]
    now = iter(range(10_000))
    with pytest.raises(ValueError, match="before the first edge"):
        walk_limits(
            walker, (0.0,), (0.1, 0.5), stop_at=0.5, clock=lambda: float(next(now))
        )
    with pytest.raises(ValueError, match="short step"):
        walk_limits(walker, (0.0,), (0.5, 0.1))


def test_a_real_walk_reports_torque_speed_heat_and_reach() -> None:
    robot = load_builtin_robot("demo_biped_12dof")
    names = [j.name for j in robot.moving_joints]
    walker = Walker(
        robot,
        {"feet": None},
        robot.base_link,
        motors=Motors(tuple(example_motors(robot))),
        friction={n: NO_FRICTION for n in names},
    )
    uses = walker(1.0, 0.1)
    assert set(uses) == {BALANCE, JOINT_TORQUE, JOINT_SPEED, MOTOR_HEAT}
    assert uses[BALANCE] == Use(0.0, "gets there")
    assert 0.1 < uses[JOINT_TORQUE].share < 1.0 and uses[JOINT_TORQUE].by in names
    assert 0.0 < uses[MOTOR_HEAT].share < 1.0
    assert GRASP not in uses
    pytest.importorskip("mujoco")
    assert walker.in_mujoco(1.0, 0.1) == Use(0.0, "gets there")
    far = walker(0.0, 1.4)
    assert set(far) == {"reach"} and math.isinf(far["reach"].share)
