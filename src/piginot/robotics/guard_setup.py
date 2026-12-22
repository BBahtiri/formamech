"""What the command filter needs to know of a robot, as the one file it runs from.

:mod:`piginot.robotics.command_guard` is the filter; it has no FormaMech imports, because the
generated ROS 2 node ships it. This module writes its guard file from a robot model: the joint
chain and limits, the watched links, the capsules around the links that can touch, the floor and
the keep-out sphere. ``control.robot_mpc_track`` tests a guard file in simulation and saves it
beside the robot, and ``export.ros2_robot_safety_package`` puts that same file in the package.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from piginot.robotics.collision import SelfCollision
from piginot.robotics.command_guard import GUARD_SCHEMA
from piginot.robotics.rigid_body import DynamicsUnavailableError, KinematicTree
from piginot.robotics.robot_model import RobotModel

FloatArray = NDArray[np.float64]
_MM_PER_M: Final = 1000.0

#: How early the filter slows an approach (1/s). Braking then starts at about 1/8 s of closing
#: speed: well before the joints' own acceleration limits are needed.
APPROACH_RATE: Final = 8.0
#: Kept clear of each joint limit, as a share of the joint's range.
LIMIT_MARGIN_SHARE: Final = 0.02
#: Kept between links that can touch. The capsules already hold the link shapes.
PAIR_CLEARANCE_MM: Final = 2.0
#: Used of the robot file's speed limits: a robot catching up with its target is a little faster
#: than the target, so targets at the full limit would take the joint past it.
SPEED_SHARE: Final = 0.95
#: Used when neither the robot file nor the dynamics say how fast a joint can speed up.
DEFAULT_ACCELERATION: Final = 5.0
MAX_ACCELERATION: Final = 50.0
_POSES: Final = 128


def watched_links(
    model: RobotModel, tree: KinematicTree, tool: str, poses: FloatArray
) -> tuple[str, ...]:
    """Links on the chain to the tool whose origin moves in at least one of ``poses``.

    A link origin on the first joint axis never moves, so a floor or a sphere could never be
    reached or avoided by it.
    """
    zero = (0.0, 0.0, 0.0)
    chain = tuple((name, zero) for name in model.chain_to(tool))
    _, jac = tree.points_jacobian(poses, chain)
    moves = jac.abs().amax(dim=(0, 2, 3)).numpy() > 1e-9
    return tuple(name for (name, _), mv in zip(chain, moves, strict=True) if mv)


def accelerations_available(
    tree: KinematicTree,
    effort: FloatArray,
    payload_kg: float,
    low: FloatArray,
    high: FloatArray,
) -> FloatArray:
    """What every joint can speed up and brake with at the same time, nearly anywhere (rad/s^2).

    At poses spread over the joint ranges, gravity and dry friction take their share of each
    joint's effort limit; what is left must move all joints together through the mass matrix with
    the payload. The value given is met at nine in ten poses (a stretched-out arm has less).
    """
    rng = np.random.default_rng(0)
    q = low + rng.random((_POSES, tree.n)) * (high - low)
    mass = np.abs(tree.mass_matrix(q, payload_kg=payload_kg).numpy())
    gravity = np.abs(tree.gravity_torques(q, payload_kg=payload_kg).numpy())
    spare = np.maximum(effort - gravity - tree.friction.numpy(), 0.1 * effort)
    alone = spare / np.einsum("bii->bi", mass)
    together = np.min(spare / np.einsum("bij,bj->bi", mass, alone), axis=1)
    values = np.quantile(alone * together[:, None], 0.1, axis=0)
    return np.asarray(np.clip(values, 0.1, MAX_ACCELERATION), dtype=np.float64)


def _per_joint(name: str, values: Sequence[float] | FloatArray, n: int) -> FloatArray:
    out = np.asarray(values, dtype=np.float64).reshape(-1)
    if out.size != n or not bool(np.all(np.isfinite(out) & (out > 0.0))):
        raise ValueError(f"{name} needs {n} positive values, one per moving joint")
    return out


def guard_document(
    model: RobotModel,
    *,
    rate_hz: float,
    tool_link: str | None = None,
    start: FloatArray | None = None,
    floor_z_mm: float | None = None,
    keep_out_center_mm: Sequence[float] | None = None,
    keep_out_radius_mm: float = 100.0,
    clearance_mm: float = 5.0,
    self_collision: bool = True,
    payload_kg: float = 0.0,
    effort_limits: Sequence[float] | None = None,
    velocity_limits: Sequence[float] | FloatArray | None = None,
    acceleration_limits: Sequence[float] | FloatArray | None = None,
    limit_margin_share: float = LIMIT_MARGIN_SHARE,
    command_timeout_s: float | None = None,
    state_timeout_s: float | None = None,
) -> dict[str, Any]:
    """The guard file of ``model``, in SI units.

    ``velocity_limits`` and ``acceleration_limits`` are in rad/s and rad/s^2 (m/s, m/s^2 for
    sliders) and default to 95% of the robot file's and to what the joints' effort limits allow
    with ``payload_kg`` at the tool. ``start`` is a pose the robot is really in: links whose capsules
    overlap there are left out of the self-collision check, like those that touch at home.
    """
    n = model.dof
    if n == 0:
        raise ValueError("the robot has no moving joints to guard")
    if not (math.isfinite(rate_hz) and 1.0 <= rate_hz <= 10_000.0):
        raise ValueError("control_rate_hz must be between 1 and 10000")
    if not 0.0 <= limit_margin_share < 0.5:
        raise ValueError("margin_fraction must be in [0, 0.5)")
    joints = model.moving_joints
    tool = tool_link or model.default_tool_link()
    tree = KinematicTree(model, payload_link=tool)
    if velocity_limits is not None:
        speed = _per_joint("velocity_limits", velocity_limits, n)
    else:
        missing = [j.name for j in joints if j.velocity_limit is None]
        if missing:
            raise ValueError(
                "the guard needs a velocity limit for every joint; the robot file has none for "
                + ", ".join(missing)
                + "; pass velocity_limits"
            )
        speed = SPEED_SHARE * np.array([float(j.velocity_limit or 0.0) for j in joints])
    lower, upper = model.joint_limits()
    low = np.where(np.isfinite(lower), lower, -math.pi)
    high = np.where(np.isfinite(upper), upper, math.pi)
    source = "given"
    if acceleration_limits is not None:
        accel = _per_joint("acceleration_limits", acceleration_limits, n)
    else:
        effort = (
            np.array(
                [math.nan if j.effort_limit is None else j.effort_limit for j in joints]
            )
            if effort_limits is None
            else _per_joint("effort_limits", effort_limits, n)
        )
        try:
            tree.check_dynamics_ready()
            known = bool(np.all(np.isfinite(effort)))
        except DynamicsUnavailableError:
            known = False
        source = "effort_limits" if known else "default"
        accel = (
            accelerations_available(tree, effort, payload_kg, low, high)
            if known
            else np.full(n, DEFAULT_ACCELERATION)
        )
    home = model.home_configuration() if start is None else start
    spread = np.random.default_rng(1).random((4, n)) * (high - low) + low
    watched = (
        watched_links(model, tree, tool, np.vstack([home, spread]))
        if floor_z_mm is not None or keep_out_center_mm is not None
        else ()
    )
    checker = SelfCollision(model, tree, start=start) if self_collision else None
    used = sorted({int(k) for k in checker.pair_index.reshape(-1)}) if checker else []
    place = {k: i for i, k in enumerate(used)}
    shapes = checker.shapes if checker else ()
    turns = [j.kind != "prismatic" for j in joints]
    dt = 1.0 / rate_hz
    # A robot this far from its target does not follow it: 20 degrees or 50 mm, or three ticks
    # at full speed for a slow controller.
    lost = np.maximum(np.where(turns, math.radians(20.0), 0.05), 3.0 * dt * speed)
    return {
        "schema": GUARD_SCHEMA,
        "robot": model.name,
        "model_sha256": model.model_sha256,
        "tool_link": tool,
        "rate_hz": float(rate_hz),
        "joints": [
            {
                "name": j.name,
                "kind": "hinge" if turns[k] else "slide",
                "parent": int(tree.parent[k]),
                "rotation": [float(v) for v in tree.joint_frames[0][k].reshape(-1)],
                "position": [float(v) for v in tree.joint_frames[1][k]],
                "axis": [float(v) for v in j.axis],
                "lower": float(lower[k]) if math.isfinite(lower[k]) else None,
                "upper": float(upper[k]) if math.isfinite(upper[k]) else None,
                "limit_margin": limit_margin_share * float(upper[k] - lower[k])
                if math.isfinite(upper[k]) and math.isfinite(lower[k])
                else 0.0,
                "max_velocity": float(speed[k]),
                "max_acceleration": float(accel[k]),
                "max_following_error": float(lost[k]),
            }
            for k, j in enumerate(joints)
        ],
        "acceleration_from": source,
        "watched_links": [
            {
                "link": name,
                "joint": int(tree.frames[name].body),
                "at": [float(v) for v in tree.frames[name].offset.p],
            }
            for name in watched
        ],
        "floor_z": None if floor_z_mm is None else float(floor_z_mm) / _MM_PER_M,
        "keep_out": None
        if keep_out_center_mm is None
        else {
            "center": [float(v) / _MM_PER_M for v in keep_out_center_mm],
            "radius": float(keep_out_radius_mm) / _MM_PER_M,
        },
        "clearance": float(clearance_mm) / _MM_PER_M,
        "capsules": [
            {
                "link": shapes[k].link,
                "joint": int(shapes[k].body),
                "a": [float(v) for v in shapes[k].a],
                "b": [float(v) for v in shapes[k].b],
                "radius": float(shapes[k].radius_m),
            }
            for k in used
        ],
        "pairs": [
            [place[int(i)], place[int(j)]]
            for i, j in (checker.pair_index if checker else ())
        ],
        "pairs_left_out": []
        if checker is None
        else sorted(
            {*checker.pairs_touching_at_home, *checker.pairs_touching_at_start}
        ),
        "pair_clearance": PAIR_CLEARANCE_MM / _MM_PER_M,
        "alpha_1": APPROACH_RATE,
        "alpha_2": APPROACH_RATE,
        "command_timeout_s": 5.0 * dt
        if command_timeout_s is None
        else command_timeout_s,
        "state_timeout_s": 5.0 * dt if state_timeout_s is None else state_timeout_s,
    }


__all__ = (
    "APPROACH_RATE",
    "accelerations_available",
    "guard_document",
    "watched_links",
)
