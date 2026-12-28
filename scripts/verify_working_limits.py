"""Whether a robot really holds at the edge that ``robotics.working_limits`` computes, and no further.

The arm: random moves with a random payload on a bracket, with friction in the drives, and with
speed limits, motors and a stress limit of the bracket that are weaker or stronger from case to case,
so that each of them is what stops the robot in some cases. The edge is planned from formulas. Then
MuJoCo is the robot: the arm's own position control drives the move in it at the edge, 10% slower and
10% faster, and what the motors, the joints and the bracket went through there is measured
against the limit that was said to come first.

The biped: walks with random paces and payloads. How often the edge of FormaMech's own simulation
alone also holds with MuJoCo and its softer floor, and whether an edge that holds in both still does
so with 10% shorter steps, as it should. Some ten minutes in all.

    python -m scripts.verify_working_limits --workers 4 \\
        --out docs/assets/validation/working_limits_check.json
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import cache
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from numpy.typing import NDArray

from piginot.fem.inertial_loads_3d import load_coefficients
from piginot.geometry.mesh3d import make_brick_tet4_mesh
from piginot.robotics.actuator_thermal import example_motors, heat_cycle
from piginot.robotics.drivetrain import LuGreFriction
from piginot.robotics.humanoid_walk import GaitSpec
from piginot.robotics.mujoco_replay import replay_mjcf
from piginot.robotics.newton_scenarios import part_arrays_from_mesh
from piginot.robotics.part_health import (
    FatigueSpec,
    PartHealthModel,
    PartHealthSpec,
    PartMaterial,
    build_part_health_model,
)
from piginot.robotics.part_life import PartWithPayload, payloads_to_solve
from piginot.robotics.rigid_body import KinematicTree
from piginot.robotics.robot_import import load_builtin_robot
from piginot.robotics.robot_model import RobotModel
from piginot.robotics.robot_runs import (
    MM_PER_M,
    PART_LINK_NAME,
    JointServo,
    mount_part,
)
from piginot.robotics.walking_limits import Walker, edge_of_walking
from piginot.robotics.working_limits import (
    JOINT_SPEED,
    JOINT_TORQUE,
    MOTOR_HEAT,
    PART,
    TORQUE_SHARE,
    CarriedPart,
    Drives,
    Motors,
    Move,
    fastest_moves,
    joint_speed_check,
    with_friction,
)
from scripts.verify_part_limit_filter import DRIVE_INERTIA, HOME_DEG, SPREAD_DEG

FloatArray = NDArray[np.float64]

POINT_M = (0.12, 0.007, 0.004)
MOST_KG = 12.0
REST_S = 0.5
SLOWEST_S = 30.0
STEPS_M = (0.05, 0.45)
PACES = {"10% slower": 1.1, "at the edge": 1.0, "10% faster": 1.0 / 1.1}


def _bracket(
    robot: RobotModel,
    link: str | None,
    size: tuple[float, float, float],
    kg: Sequence[float],
) -> tuple[RobotModel, tuple[PartHealthModel, ...]]:
    mesh = make_brick_tet4_mesh(*size, nx=16, ny=2, nz=2)
    nodes, tets, _ = part_arrays_from_mesh(mesh)
    model, _ = mount_part(
        robot, nodes_mm=nodes, tets=tets, density_kg_m3=2700.0, parent_link=link
    )
    solved = tuple(
        build_part_health_model(
            mesh,
            material=PartMaterial("Aluminium 6061-T6", 68_900.0, 0.33, 2700.0),
            spec=PartHealthSpec(
                allowable_von_mises_mpa=276.0,
                safety_factor=1.0,
                fatigue=FatigueSpec.uniform_material_law(310.0, "aluminium"),
                stop_when_overstressed=False,
            ),
            mount_faces=("x_min",),
            tool_faces=("x_max",),
            payload_kg=m,
        )
        for m in kg
    )
    return model, solved


@cache
def _arm() -> tuple[RobotModel, tuple[PartHealthModel, ...]]:
    drives = iter(DRIVE_INERTIA)
    arm = load_builtin_robot("demo_arm_6dof")
    geared = replace(
        arm,
        joints=tuple(
            j if j.kind == "fixed" else replace(j, armature=next(drives))
            for j in arm.joints
        ),
    )
    return _bracket(geared, None, (120.0, 14.0, 8.0), payloads_to_solve(MOST_KG))


@cache
def _biped() -> tuple[RobotModel, tuple[PartHealthModel, ...]]:
    return _bracket(
        load_builtin_robot("demo_biped_12dof"),
        "pelvis",
        (80.0, 10.0, 6.0),
        payloads_to_solve(4.0),
    )


def _limit(
    solved: tuple[PartHealthModel, ...], stress_limit_mpa: float
) -> PartWithPayload:
    return PartWithPayload(
        tuple(
            replace(m, spec=replace(m.spec, allowable_von_mises_mpa=stress_limit_mpa))
            for m in solved
        )
    )


def drive_in_mujoco(
    model: RobotModel, move: Move, payload_kg: float, time_s: float, limits: FloatArray
) -> dict[str, FloatArray]:
    """The arm there, a rest, and back, with MuJoCo as the robot and its position control."""
    tree = move.tree
    dt = min(time_s / 400.0, 0.004)
    xml = replay_mjcf(
        model,
        tool_link=move.tool,
        payload_kg=payload_kg,
        payload_offset_mm=[MM_PER_M * v for v in move.point_m],
        dt_s=dt,
    )
    mm = mujoco.MjModel.from_xml_string(xml.decode("utf-8"))
    names = [mujoco.mj_id2name(mm, mujoco.mjtObj.mjOBJ_JOINT, k) for k in range(mm.nv)]
    if names != [j.name for j in model.moving_joints]:
        raise ValueError(f"MuJoCo read the joints {names}")
    data = mujoco.MjData(mm)
    data.qpos[:] = move.start
    mujoco.mj_forward(mm, data)
    n = math.ceil(time_s / dt)
    s = np.arange(1, n + 1) / n
    way = s**3 * (10.0 - 15.0 * s + 6.0 * s**2)
    rest = np.ones(math.ceil(REST_S / dt))
    share = np.concatenate([way, rest, way[::-1]])
    servo = JointServo(
        tree,
        move.start,
        dt,
        limits=limits,
        lightest_kg=payload_kg,
        expected_kg=payload_kg,
    )
    q, v, tau = (np.zeros((share.size + 1, tree.n)) for _ in range(3))
    q[0] = move.start
    for k, there in enumerate(share):
        target = move.start + there * (move.end - move.start)
        tau[k] = servo.torque(target, q[k], v[k])
        data.qfrc_applied[:] = tau[k]
        mujoco.mj_step(mm, data)
        q[k + 1], v[k + 1] = data.qpos, data.qvel
    tau[-1] = tau[-2]
    push = np.diff(v, axis=0, append=v[-1:]) / dt
    return {"t": dt * np.arange(share.size + 1), "q": q, "v": v, "a": push, "tau": tau}


def one_move(seed: int) -> dict[str, Any] | None:
    """The edge of a random move, and what its first limit went through in MuJoCo around it."""
    bare, solved = _arm()
    rng = np.random.default_rng(seed)
    limits = np.array([float(j.effort_limit or 0.0) for j in bare.moving_joints])
    names = tuple(j.name for j in bare.moving_joints)
    friction = {
        n: LuGreFriction(c, c, 0.1, d, 1.0e4)
        for n, c, d in zip(
            names,
            limits * rng.uniform(0.0, 0.06, 6),
            limits * rng.uniform(0.0, 0.02, 6),
            strict=True,
        )
    }
    model = with_friction(bare, friction)
    start, end = np.radians(HOME_DEG + rng.uniform(-1.0, 1.0, (2, 6)) * SPREAD_DEG)
    tree = KinematicTree(model, payload_link=PART_LINK_NAME, payload_point_m=POINT_M)
    move = Move(tree, start, end, PART_LINK_NAME, POINT_M)
    part = CarriedPart(move, _limit(solved, float(rng.uniform(30.0, 276.0))), True)
    top = float(rng.uniform(1.0, 6.0)) * np.array(
        [float(j.velocity_limit or math.inf) for j in model.moving_joints]
    )
    drives = Drives(move, names, tuple(friction[n] for n in names))
    kg = float(rng.uniform(0.0, MOST_KG))
    # Motors that just manage to hold the payload slowly are the ones that heat stops first.
    slow_share = float(rng.uniform(0.05, 0.9))
    for loss in np.geomspace(10.0, 0.01, 40):
        motors = Motors(
            tuple(
                replace(m, copper_loss_w_per_nm2=loss * m.copper_loss_w_per_nm2)
                for m in example_motors(bare)
            )
        )
        heat = drives.heat_check(motors, rest_s=REST_S)
        if heat(kg, SLOWEST_S).share <= slow_share:
            break
    speed, _ = joint_speed_check(move, names, top.tolist())
    assert speed is not None
    checks = {
        JOINT_SPEED: speed,
        JOINT_TORQUE: drives.torque_check(limits),
        MOTOR_HEAT: heat,
        PART: part.check,
    }
    row = fastest_moves(checks, [kg], slowest_s=SLOWEST_S, fastest_s=0.2)[0]
    if row["move_time_s"] is None or row["stopped_by"] is None:
        return None  # The arm cannot hold this payload on this way at all.
    edge, first = float(row["move_time_s"]), str(row["stopped_by"]["what"])

    def used(run: Mapping[str, FloatArray]) -> dict[str, float]:
        w, a, f = tree.link_motion(run["q"], run["v"], run["a"], PART_LINK_NAME)
        loads = load_coefficients(w.numpy(), a.numpy(), f.numpy())
        peak, _, _ = part.peak(kg, loads, float(run["t"][1]))
        rubs = np.column_stack(
            [friction[n].steady(run["v"][:, k]) for k, n in enumerate(names)]
        )
        cycle = heat_cycle(names, run["t"], run["tau"], rubs, run["v"])
        return {
            JOINT_SPEED: float((np.abs(run["v"]) / top).max()),
            JOINT_TORQUE: float((np.abs(run["tau"]) / limits).max() / TORQUE_SHARE),
            MOTOR_HEAT: motors.use(cycle).share,
            PART: peak / part.part.heavy.spec.stress_limit_mpa,
        }

    driven = {
        name: used(drive_in_mujoco(model, move, kg, times * edge, limits))
        for name, times in PACES.items()
    }
    return {
        "seed": seed,
        "payload_kg": kg,
        "move_time_s": edge,
        "first_limit": first,
        "used_of_first_limit": {n: u[first] for n, u in driven.items()},
        "most_used_of_any_limit": {n: max(u.values()) for n, u in driven.items()},
    }


def one_walk(seed: int) -> dict[str, Any]:
    """The edge with a random pace and payload: with one simulation, with both, and short of it."""
    bare, solved = _biped()
    rng = np.random.default_rng(1000 + seed)
    gait = GaitSpec(
        steps=6,
        single_support_s=round(float(rng.uniform(0.45, 0.7)), 2),
        double_support_s=round(float(rng.uniform(0.1, 0.2)), 2),
    )
    kg = round(float(rng.uniform(0.0, 4.0)), 2)
    walker = Walker(
        bare,
        {"gait": gait},
        PART_LINK_NAME,
        payload_offset_m=(0.08, 0.005, 0.003),
        part=_limit(solved, float(rng.uniform(25.0, 120.0))),
    )
    walk, again = cache(walker), cache(walker.in_mujoco)
    alone = edge_of_walking(walk, kg, STEPS_M)
    both = edge_of_walking(walk, kg, STEPS_M, again=again)
    row: dict[str, Any] = {
        "seed": seed,
        "payload_kg": kg,
        "seconds_a_step": gait.single_support_s + gait.double_support_s,
    }
    for name, edge in (("FormaMech alone", alone), ("both", both)):
        row[name] = {
            "step_length_mm": None
            if edge.ok is None
            else 1000.0 * edge.ok.step_length_m,
            "stopped_by": None if edge.bad is None else edge.bad.worst[0],
        }
    if alone.ok is not None:
        there = again(kg, alone.ok.step_length_m)
        row["MuJoCo walks the edge of FormaMech alone"] = there.share <= 1.0
    if both.ok is not None:
        shorter = 0.9 * both.ok.step_length_m
        here = max(u.share for u in walk(kg, shorter).values())
        row["both hold with 10% shorter steps"] = (
            here <= 1.0 and again(kg, shorter).share <= 1.0
        )
    return row


def _spread(values: Sequence[float]) -> dict[str, float]:
    low, mid, high = np.percentile(values, (0, 50, 100))
    return {"least": float(low), "median": float(mid), "most": float(high)}


def summarise(
    moves: list[dict[str, Any]], walks: list[dict[str, Any]]
) -> dict[str, Any]:
    by_limit = {}
    for what in (JOINT_SPEED, JOINT_TORQUE, MOTOR_HEAT, PART):
        rows = [r for r in moves if r["first_limit"] == what]
        by_limit[what] = {
            "moves": len(rows),
            **{
                f"used of it {pace}": _spread(
                    [r["used_of_first_limit"][pace] for r in rows]
                )
                for pace in PACES
                if rows
            },
        }
    lone, both = (
        [r for r in walks if r[k]["step_length_mm"] is not None]
        for k in ("FormaMech alone", "both")
    )
    return {
        "arm": {
            "moves": len(moves),
            "within every limit 10% slower": sum(
                r["most_used_of_any_limit"]["10% slower"] <= 1.0 for r in moves
            ),
            "over the limit that was named 10% faster": sum(
                r["used_of_first_limit"]["10% faster"] > 1.0 for r in moves
            ),
            "most used of any limit at the edge": _spread(
                [r["most_used_of_any_limit"]["at the edge"] for r in moves]
            ),
            "by the limit that comes first": by_limit,
        },
        "walk": {
            "edges": len(walks),
            "with FormaMech alone, stopped by": dict(
                Counter(str(r["FormaMech alone"]["stopped_by"]) for r in lone)
            ),
            "of these, MuJoCo walks the edge too": sum(
                r["MuJoCo walks the edge of FormaMech alone"] for r in lone
            ),
            "with an edge that holds in both": len(both),
            "of these, both hold with 10% shorter steps": sum(
                r["both hold with 10% shorter steps"] for r in both
            ),
            "steps of the edge in both over FormaMech alone": _spread(
                [
                    r["both"]["step_length_mm"] / r["FormaMech alone"]["step_length_mm"]
                    for r in both
                ]
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--moves", type=int, default=120)
    parser.add_argument("--walks", type=int, default=12)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        moves = [r for r in pool.map(one_move, range(args.moves)) if r is not None]
        walks = list(pool.map(one_walk, range(args.walks)))
    doc = {
        "schema": "formamech.working-limits-check-v1",
        "mujoco": mujoco.__version__,
        "torque_share": TORQUE_SHARE,
        **summarise(moves, walks),
        "rows": {"arm": moves, "walk": walks},
    }
    print(json.dumps({k: v for k, v in doc.items() if k != "rows"}, indent=1))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
