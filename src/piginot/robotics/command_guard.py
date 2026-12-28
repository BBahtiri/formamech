"""The safety filter between a controller and a robot, fast enough to run on the robot.

This file is the filter, not a model of it: ``control.robot_mpc_track`` runs it in simulation and
``export.ros2_robot_safety_package`` copies it, byte for byte, into the generated ROS 2 node. So
it imports nothing but the standard library and NumPy, and must stay that way.

Each control tick takes the controller's joint position target and the measured joint positions,
and gives the target the robot may move to:

1. It follows the wanted target within every joint's position, speed and acceleration limit.
2. A second-order (high-order) control barrier condition bends that motion where a watched link
   gets close to the floor or a keep-out sphere, or two links to each other. For every clearance
   ``h`` it keeps ``h'' + (a1 + a2) h' + a1 a2 h >= 0``, which slows an approach early and
   smoothly, with the smallest change of the joint accelerations that does so.
3. Whatever comes out is let through only if the robot can still stop from there: all joints
   brake together along a straight line in joint space, and every clearance along it is checked.
   If not, the robot brakes along the stop checked in the tick before.

If the guard file holds the part the robot carries, its stress is kept below its limit in the same
two steps. That stress follows from the motion alone: the weight and the inertia of the part, and of
a mass it carries, load it through twelve numbers in which the joint accelerations are linear, and
the stress for a unit of each comes from one finite-element solve. So the smallest change also
meets the stress limit, and a stop counts as safe only if the part survives it: the filter plans
the shortest stop that does, which may be gentler than the joints' own limits.

Step 3 is what keeps the robot clear; step 2 only makes it rare. It holds for the targets this
filter sends. The robot itself lags behind and sags under a load, so the filter compares measured
and sent positions each tick: a clearance that is smaller in reality widens its margin by the
difference, and a robot that does not follow at all is stopped.

Without fresh joint states, or without a valid and fresh command, the robot brakes the same way
and stays there. The filter knows the clearances of the robot model only: it is not a certified
safety function.

Units: radians or metres for joints, metres in space, seconds.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

GUARD_SCHEMA = "formamech.command-guard-v1"

STATUS_OK = "ok"
STATUS_LIMITED = "limited"  # held to a joint's position, speed or acceleration limit
STATUS_FILTERED = "filtered"  # bent away from the floor, the sphere or another link
STATUS_PART = (
    "eased_for_part"  # slowed or eased so that the carried part stays within its limit
)
STATUS_BRAKING = "braking"  # no motion with a safe stop was found: stopping
STATUS_WAITING = "waiting_for_state"
STATUS_STALE_STATE = "stale_joint_state"
STATUS_BAD_COMMAND = "rejected_command"
STATUS_TIMEOUT = "command_timeout"
STATUS_NOT_FOLLOWING = "robot_not_following"

#: Statuses in which the command is not being followed: a supervisor should act on them.
STOPPED = (
    STATUS_BRAKING,
    STATUS_STALE_STATE,
    STATUS_BAD_COMMAND,
    STATUS_TIMEOUT,
    STATUS_NOT_FOLLOWING,
)

_TINY = 1.0e-12
_GRAVITY = 9.80665
# A small turn of one joint, to see how the part's stress changes with it.
_TURN = 1.0e-4
# Largest push for an approach to poses that load the part too much, as a share of what the joints
# can do.
_SPARE_PUSH = 0.25
_FINE = 40  # poses along a stop that is gentler, and so longer, than the joints need
# How much gentler than the joints can brake a stop for the carried part may be, gentlest last.
_EASES = np.array(
    [1.0, 1.15, 1.35, 1.6, 2.0, 2.5, 3.2, 4.0, 5.5, 8.0, 12.0, 20.0, 35.0, 60.0, 100.0]
)


# ------------------------------------------------------------------------------------------------
# Geometry
# ------------------------------------------------------------------------------------------------


def closest_points(p1: Any, q1: Any, p2: Any, q2: Any) -> tuple[Any, Any]:
    """The closest points of segments ``p1 q1`` and ``p2 q2``, broadcast over leading axes.

    As in Ericson, *Real-Time Collision Detection*, section 5.1.9, written without branches so a
    whole batch of pairs and configurations goes at once.
    """
    eps = 1.0e-18
    d1 = q1 - p1
    d2 = q2 - p2
    r = p1 - p2
    a = np.einsum("...i,...i->...", d1, d1)
    e = np.einsum("...i,...i->...", d2, d2)
    f = np.einsum("...i,...i->...", d2, r)
    c = np.einsum("...i,...i->...", d1, r)
    b = np.einsum("...i,...i->...", d1, d2)
    a_ok = a > eps
    e_ok = e > eps
    safe_a = np.where(a_ok, a, 1.0)
    safe_e = np.where(e_ok, e, 1.0)
    denom = a * e - b * b
    s = np.where(
        denom > eps * np.maximum(a * e, eps),
        np.clip((b * f - c * e) / np.where(denom > 0, denom, 1.0), 0.0, 1.0),
        0.0,
    )
    t = (b * s + f) / safe_e
    s = np.where(t < 0.0, np.clip(-c / safe_a, 0.0, 1.0), s)
    s = np.where(t > 1.0, np.clip((b - c) / safe_a, 0.0, 1.0), s)
    t = np.clip(t, 0.0, 1.0)
    # Degenerate segments (points).
    s = np.where(a_ok, s, 0.0)
    t = np.where(a_ok, t, np.clip(f / safe_e, 0.0, 1.0))
    s = np.where(a_ok & ~e_ok, np.clip(-c / safe_a, 0.0, 1.0), s)
    t = np.where(e_ok, t, 0.0)
    return p1 + s[..., None] * d1, p2 + t[..., None] * d2


def _projected(wanted: Any, rows: Any, least: Any, low: Any, high: Any) -> Any | None:
    """The point nearest to ``wanted`` within the rows and the box, or None if there is none.

    Goldfarb and Idnani's dual active-set method (Mathematical Programming 27, 1983) for a plain
    distance: from ``wanted`` it takes in the most violated bound at a time and lets go of those
    that no longer push. For a robot's few joints that is a handful of small solves.
    """
    n = wanted.size
    floor, ceiling = np.flatnonzero(np.isfinite(low)), np.flatnonzero(np.isfinite(high))
    size = np.linalg.norm(rows, axis=1)
    eye = np.eye(n)
    a = np.vstack([rows / size[:, None], eye[floor], -eye[ceiling]])
    b = np.concatenate([least / size, low[floor], -high[ceiling]])
    slackness = 1.0e-10 * np.maximum(1.0, np.abs(b))
    x: Any = wanted.copy()
    active: list[int] = []
    push: Any = np.zeros(0)
    for _ in range(4 * (n + len(b))):
        short = a @ x - b
        p = int(np.argmin(short + slackness))
        if short[p] >= -slackness[p]:
            return x
        gained = 0.0
        while True:
            held = a[active]
            along = (
                np.linalg.solve(held @ held.T, held @ a[p]) if active else np.zeros(0)
            )
            step = a[p] - along @ held
            free = float(step @ step)
            give = np.flatnonzero(along > _TINY)
            ratios = push[give] / along[give]
            most = float(np.min(ratios)) if give.size else math.inf
            full = float(b[p] - a[p] @ x) / free if free > 1.0e-10 else math.inf
            t = min(most, full)
            if not math.isfinite(t):
                return None
            if math.isfinite(full):
                x = x + t * step
            push, gained = push - t * along, gained + t
            if full <= most:
                active.append(p)
                push = np.append(push, gained)
                break
            drop = int(give[int(np.argmin(ratios))])
            del active[drop]
            push = np.delete(push, drop)
    return None


def nearest_allowed(
    wanted: Any,
    rows: Any,
    least: Any,
    low: Any,
    high: Any,
    *,
    rounds: int = 60,
    tolerance: float = 1.0e-9,
) -> tuple[Any, bool]:
    """The point nearest to ``wanted`` with ``rows @ x >= least`` and ``low <= x <= high``.

    Also says whether the result meets every row. If no point does, or rounding stops the exact
    method, Dykstra's alternating projection gives a point in the box that is close to them: unlike
    plain alternating projection it ends at the nearest point, not just at an allowed one.
    """
    x: Any = np.clip(np.asarray(wanted, dtype=np.float64), low, high)
    a: Any = np.asarray(rows, dtype=np.float64).reshape(-1, x.size)
    b: Any = np.asarray(least, dtype=np.float64).reshape(-1)
    size: Any = np.einsum("ij,ij->i", a, a)
    scale: Any = np.maximum(1.0, np.abs(b))
    # A row that every allowed x meets, or that asks for nothing x can change, takes no part.
    with np.errstate(invalid="ignore"):  # 0 * inf where a joint has no bound
        worst = np.where(a == 0.0, 0.0, np.minimum(a * low, a * high))
    matters = np.flatnonzero((worst.sum(axis=1) < b) & (size > _TINY**2))
    hopeless = bool(np.any((size <= _TINY**2) & (b > tolerance * scale)))
    if matters.size == 0:
        return x, not hopeless
    a, b, size, scale = a[matters], b[matters], size[matters], scale[matters]
    x = np.array(wanted, dtype=np.float64)
    low, high = np.broadcast_to(low, x.shape), np.broadcast_to(high, x.shape)
    try:
        exact = _projected(x, a, b, low, high)
    except np.linalg.LinAlgError:
        exact = None
    if exact is not None:
        x = np.clip(exact, low, high)
        if bool(np.all(a @ x >= b - 1.0e-6 * scale)):
            return x, not hopeless
        x = np.array(wanted, dtype=np.float64)
    # Dykstra's memory: what each row (a multiple of itself) and the box last moved the point by.
    pushed = np.zeros(b.size)
    boxed = np.zeros(x.size)
    for _ in range(rounds):
        before = x
        y = x + boxed
        x = np.clip(y, low, high)
        boxed = y - x
        for i in range(b.size):
            y = x - pushed[i] * a[i]
            pushed[i] = max(0.0, (b[i] - float(a[i] @ y)) / size[i])
            x = y + pushed[i] * a[i]
        if float(np.max(np.abs(x - before))) <= tolerance:
            break
    x = np.clip(x, low, high)
    return x, not hopeless and bool(np.all(a @ x >= b - 1.0e-6 * scale))


@dataclass(frozen=True)
class PartLimit:
    """The part the robot carries and the stress it may take, from the guard file's ``part``."""

    name: str
    joint: int  # the joint that moves the part
    rotation: Any  # (3, 3) the part's frame in that joint's
    position: Any  # (3,)
    #: (12, P, 5) deviatoric stress (MPa) at P nodes per unit of each load, scaled so that its
    #: length is the von Mises stress.
    stress: Any
    limit: float  # MPa
    held: (
        float  # MPa the filter keeps, with its margin for a robot that lags its target
    )

    @staticmethod
    def from_document(doc: Mapping[str, Any], joints: int) -> PartLimit:
        part = PartLimit(
            name=str(doc["name"]),
            joint=int(doc["joint"]),
            rotation=np.array(doc["rotation"], dtype=np.float64).reshape(3, 3),
            position=np.array(doc["position"], dtype=np.float64).reshape(3),
            stress=np.array(doc["stress"], dtype=np.float64).reshape(12, -1, 5),
            limit=float(doc["limit_mpa"]),
            held=float(doc["held_mpa"]),
        )
        if not 0 <= part.joint < joints:
            raise ValueError("the part must hang on one of the joints")
        if part.stress.size == 0 or not bool(np.all(np.isfinite(part.stress))):
            raise ValueError("the part needs finite stresses at one node or more")
        if not 0.0 < part.held <= part.limit < math.inf:
            raise ValueError("the part needs 0 < held_mpa <= limit_mpa")
        return part


@dataclass(frozen=True)
class GuardConfig:
    """What the filter knows of the robot and its surroundings; see :meth:`from_document`."""

    joint_names: list[str]
    slides: Any  # (n,) True for a slider
    parent: list[int]  # index of the joint a joint hangs on, -1 for the base
    rotation: Any  # (n, 3, 3) the joint frame in its parent's
    position: Any  # (n, 3)
    axis: Any  # (n, 3) in the joint frame
    lower: Any  # (n,) -inf for a joint that turns without end
    upper: Any
    limit_margin: Any  # kept clear of each position limit
    max_velocity: Any
    max_acceleration: Any
    rate_hz: float
    # The joint that moves each watched link, (P,), and the link's place on it, (P, 3).
    point_joint: Any
    point_at: Any
    capsule_joint: Any  # (C,)
    capsule_a: Any  # (C, 3)
    capsule_b: Any
    capsule_radius: Any
    pairs: Any  # (K, 2) capsules kept apart
    floor_z: float | None
    keep_out_center: Any | None
    keep_out_radius: float
    clearance: float  # kept between the watched links and the floor or the sphere
    pair_clearance: float
    alpha_1: float
    alpha_2: float
    command_timeout_s: float
    state_timeout_s: float
    max_following_error: Any  # (n,) between sent and measured position
    part: PartLimit | None = None  # the carried part, if its stress is to be kept

    @staticmethod
    def from_document(doc: Mapping[str, Any]) -> GuardConfig:
        """Read a guard file. Refuses one that is incomplete or not finite where it must be."""
        if doc.get("schema") != GUARD_SCHEMA:
            raise ValueError(f"not a {GUARD_SCHEMA} file")
        joints = doc["joints"]
        n = len(joints)
        if n == 0:
            raise ValueError("the guard needs at least one joint")

        def column(name: str, shape: tuple[int, ...] = ()) -> Any:
            return np.array([j[name] for j in joints], dtype=np.float64).reshape(
                n, *shape
            )

        def limit(name: str, default: float) -> Any:
            return np.array(
                [default if j[name] is None else float(j[name]) for j in joints]
            )

        points = doc["watched_links"]
        capsules = doc["capsules"]
        sphere = doc["keep_out"]
        config = GuardConfig(
            joint_names=[str(j["name"]) for j in joints],
            slides=np.array([j["kind"] == "slide" for j in joints], dtype=bool),
            parent=[int(j["parent"]) for j in joints],
            rotation=column("rotation", (3, 3)),
            position=column("position", (3,)),
            axis=column("axis", (3,)),
            lower=limit("lower", -math.inf),
            upper=limit("upper", math.inf),
            limit_margin=column("limit_margin"),
            max_velocity=column("max_velocity"),
            max_acceleration=column("max_acceleration"),
            rate_hz=float(doc["rate_hz"]),
            point_joint=np.array([p["joint"] for p in points], dtype=np.int64),
            point_at=np.array([p["at"] for p in points], dtype=np.float64).reshape(
                -1, 3
            ),
            capsule_joint=np.array([c["joint"] for c in capsules], dtype=np.int64),
            capsule_a=np.array([c["a"] for c in capsules], dtype=np.float64).reshape(
                -1, 3
            ),
            capsule_b=np.array([c["b"] for c in capsules], dtype=np.float64).reshape(
                -1, 3
            ),
            capsule_radius=np.array([c["radius"] for c in capsules], dtype=np.float64),
            pairs=np.array(doc["pairs"], dtype=np.int64).reshape(-1, 2),
            floor_z=None if doc["floor_z"] is None else float(doc["floor_z"]),
            keep_out_center=None
            if sphere is None
            else np.array(sphere["center"], dtype=np.float64).reshape(3),
            keep_out_radius=0.0 if sphere is None else float(sphere["radius"]),
            clearance=float(doc["clearance"]),
            pair_clearance=float(doc["pair_clearance"]),
            alpha_1=float(doc["alpha_1"]),
            alpha_2=float(doc["alpha_2"]),
            command_timeout_s=float(doc["command_timeout_s"]),
            state_timeout_s=float(doc["state_timeout_s"]),
            max_following_error=column("max_following_error"),
            part=PartLimit.from_document(doc["part"], n) if doc.get("part") else None,
        )
        if not (config.rate_hz > 0.0 and math.isfinite(config.rate_hz)):
            raise ValueError("rate_hz must be positive")
        for name in ("max_velocity", "max_acceleration", "max_following_error"):
            values = getattr(config, name)
            if not bool(np.all(np.isfinite(values) & (values > 0.0))):
                raise ValueError(f"every {name} must be positive and finite")
        for k, up in enumerate(config.parent):
            if not -1 <= up < k:
                raise ValueError("a joint must come after the joint it hangs on")
        for name in ("alpha_1", "alpha_2", "command_timeout_s", "state_timeout_s"):
            if not getattr(config, name) > 0.0:
                raise ValueError(f"{name} must be positive")
        return config


class RobotGeometry:
    """Poses of the robot's joints and every clearance the filter keeps, for many poses at once."""

    def __init__(self, config: GuardConfig) -> None:
        self.config = config
        n = len(config.joint_names)
        k = config.axis
        zero = np.zeros(n)
        cross = np.array(
            [
                [zero, -k[:, 2], k[:, 1]],
                [k[:, 2], zero, -k[:, 0]],
                [-k[:, 1], k[:, 0], zero],
            ]
        ).transpose(2, 0, 1)
        self._cross = cross
        self._cross2 = cross @ cross
        self._slide_dir = np.einsum("kij,kj->ki", config.rotation, k)
        # carries[k, i]: joint i moves joint k's frame.
        self._carries = np.zeros((n + 1, n), dtype=bool)
        for j, up in enumerate(config.parent):
            self._carries[j] = self._carries[up] if up >= 0 else False
            self._carries[j, j] = True
        p = len(config.point_joint)
        self.rows = (
            (p if config.floor_z is not None else 0)
            + (p if config.keep_out_center is not None else 0)
            + len(config.pairs)
        )
        self.margins = np.concatenate(
            [
                np.full(self.rows - len(config.pairs), config.clearance),
                np.full(len(config.pairs), config.pair_clearance),
            ]
        )

    def poses(self, q: Any) -> tuple[Any, Any]:
        """Rotation ``(B, n + 1, 3, 3)`` and place ``(B, n + 1, 3)`` of each joint's frame.

        The last entry is the fixed base, so index -1 finds it.
        """
        c = self.config
        batch, n = q.shape
        angle = np.where(c.slides, 0.0, q)[..., None, None]
        turn = (
            np.eye(3)
            + np.sin(angle) * self._cross
            + (1.0 - np.cos(angle)) * self._cross2
        )
        local_r = c.rotation @ turn
        local_p = c.position + self._slide_dir * np.where(c.slides, q, 0.0)[..., None]
        rot = np.empty((batch, n + 1, 3, 3))
        pos = np.empty((batch, n + 1, 3))
        rot[:, n], pos[:, n] = np.eye(3), 0.0
        for k, up in enumerate(c.parent):
            rot[:, k] = rot[:, up] @ local_r[:, k]
            pos[:, k] = pos[:, up] + np.einsum("bij,bj->bi", rot[:, up], local_p[:, k])
        return rot, pos

    @staticmethod
    def _placed(rot: Any, pos: Any, joint: Any, at: Any) -> Any:
        return pos[:, joint] + np.einsum("bkij,kj->bki", rot[:, joint], at)

    def _witnesses(self, rot: Any, pos: Any) -> tuple[Any, Any]:
        """Closest points ``(B, K, 3)`` on the two capsules' axes of every pair."""
        c = self.config
        a = self._placed(rot, pos, c.capsule_joint, c.capsule_a)
        b = self._placed(rot, pos, c.capsule_joint, c.capsule_b)
        i, j = c.pairs[:, 0], c.pairs[:, 1]
        return closest_points(a[:, i], b[:, i], a[:, j], b[:, j])

    def clearances(self, q: Any, frames: tuple[Any, Any] | None = None) -> Any:
        """Every clearance in metres, ``(B, rows)``: floor, sphere, then the pairs of links.

        ``frames`` are the :meth:`poses` of ``q``, if they are known already.
        """
        c = self.config
        if self.rows == 0:
            return np.zeros((len(q), 0))
        rot, pos = self.poses(q) if frames is None else frames
        out = []
        if c.floor_z is not None or c.keep_out_center is not None:
            points = self._placed(rot, pos, c.point_joint, c.point_at)
            if c.floor_z is not None:
                out.append(points[..., 2] - c.floor_z)
            if c.keep_out_center is not None:
                away = np.linalg.norm(points - c.keep_out_center, axis=-1)
                out.append(away - c.keep_out_radius)
        if len(c.pairs):
            one, two = self._witnesses(rot, pos)
            radii = c.capsule_radius[c.pairs].sum(axis=1)
            out.append(np.linalg.norm(one - two, axis=-1) - radii)
        return np.concatenate(out, axis=1)

    def gradients(self, q: Any, rows: Any) -> Any:
        """How the chosen clearances change with each joint at one pose: ``(len(rows), n)``."""
        c = self.config
        n = len(c.joint_names)
        rot, pos = self.poses(q[None, :])
        axes = np.einsum("kij,kj->ki", rot[0, :n], c.axis)
        places = pos[0, :n]
        points = self._placed(rot, pos, c.point_joint, c.point_at)[0]
        p = len(points)
        one, two = self._witnesses(rot, pos)
        out = np.zeros((len(rows), n))

        def speeds(at: Any, joint: int) -> Any:
            """Velocity of a point per unit speed of each joint: ``(n, 3)``."""
            turning = np.cross(axes, at - places)
            moved = np.where(c.slides[:, None], axes, turning)
            return moved * self._carries[joint][:, None]

        for out_row, row in zip(out, rows, strict=True):
            k = int(row)
            if c.floor_z is not None:
                if k < p:
                    out_row[:] = speeds(points[k], int(c.point_joint[k]))[:, 2]
                    continue
                k -= p
            if c.keep_out_center is not None:
                if k < p:
                    away = points[k] - c.keep_out_center
                    away = away / max(float(np.linalg.norm(away)), _TINY)
                    out_row[:] = speeds(points[k], int(c.point_joint[k])) @ away
                    continue
                k -= p
            i, j = (int(v) for v in c.pairs[k])
            away = one[0, k] - two[0, k]
            away = away / max(float(np.linalg.norm(away)), _TINY)
            closing = speeds(one[0, k], int(c.capsule_joint[i])) - speeds(
                two[0, k], int(c.capsule_joint[j])
            )
            out_row[:] = closing @ away
        return out


def _cross(a: Any, b: Any) -> Any:
    """Cross products over the last axis; ``np.cross`` without its overhead for small arrays."""
    a, b = np.broadcast_arrays(a, b)
    out = np.empty(a.shape)
    out[..., 0] = a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1]
    out[..., 1] = a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2]
    out[..., 2] = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    return out


class PartStress:
    """The stress in the carried part for any motion of the joints, for many motions at once."""

    def __init__(self, config: GuardConfig, part: PartLimit, geometry: RobotGeometry):
        self.part = part
        self.geometry = geometry
        self._stress = part.stress.reshape(12, -1)
        chain: list[int] = []
        k = part.joint
        while k >= 0:
            chain.insert(0, k)
            k = config.parent[k]
        self._chain = chain
        self._axis = config.axis[chain]
        self._slides = config.slides[chain][:, None]

    def _frames(self, frames: tuple[Any, Any]) -> tuple[Any, Any, Any, Any]:
        """Turn of the part ``(B, 3, 3)``, joint axes and places ``(B, K, 3)``, part's origin."""
        rot, pos = frames
        last = rot[:, self.part.joint]
        axes = np.einsum("bkij,kj->bki", rot[:, self._chain], self._axis)
        origin = pos[:, self.part.joint] + last @ self.part.position
        return last @ self.part.rotation, axes, pos[:, self._chain], origin

    @staticmethod
    def _coefficients(turn: Any, omega: Any, alpha: Any, force: Any) -> Any:
        """The twelve loads ``(B, 12)`` from the part's motion in the robot's base frame.

        Three for the acceleration of the part's origin less gravity, nine for the matrix that
        gives how the acceleration changes over the part: ``S(alpha) + S(omega) S(omega)``.
        """
        w = np.einsum("bi,bij->bj", omega, turn)
        a = np.einsum("bi,bij->bj", alpha, turn)
        out = np.empty((len(w), 12))
        out[:, :3] = np.einsum("bi,bij->bj", force, turn)
        out[:, 3:] = (w[:, :, None] * w[:, None, :]).reshape(-1, 9)
        out[:, 3::4] -= np.einsum("bi,bi->b", w, w)[:, None]
        for place, axis, sign in (
            (4, 2, -1.0),
            (5, 1, 1.0),
            (6, 2, 1.0),
            (8, 0, -1.0),
            (9, 1, -1.0),
            (10, 0, 1.0),
        ):
            out[:, place] += sign * a[:, axis]
        return out

    def loads(
        self,
        q: Any,
        speed: Any,
        acceleration: Any,
        frames: tuple[Any, Any] | None = None,
    ) -> Any:
        """The twelve loads ``(B, 12)`` on the part for each row of joint motions ``(B, n)``.

        ``frames`` are the :meth:`RobotGeometry.poses` of ``q``, if they are known already.
        """
        turn, axes, places, origin = self._frames(
            self.geometry.poses(q) if frames is None else frames
        )
        rate = axes * speed[:, self._chain, None]
        push = axes * acceleration[:, self._chain, None]
        omega = np.cumsum(np.where(self._slides, 0.0, rate), axis=1)
        before = np.zeros_like(omega)
        before[:, 1:] = omega[:, :-1]
        swept = _cross(before, rate)
        alpha = np.cumsum(np.where(self._slides, 0.0, push + swept), axis=1)
        # From each joint to the next one, and from the last to the part.
        arm = np.empty_like(places)
        arm[:, :-1] = places[:, 1:] - places[:, :-1]
        arm[:, -1] = origin - places[:, -1]
        force = _cross(alpha, arm) + _cross(omega, _cross(omega, arm))
        force = force + np.where(self._slides, push + 2.0 * swept, 0.0)
        total = force.sum(axis=1)
        total[:, 2] += _GRAVITY
        return self._coefficients(turn, omega[:, -1], alpha[:, -1], total)

    def slopes(self, frames: tuple[Any, Any]) -> Any:
        """How the loads change with each joint's acceleration at one pose: ``(n, 12)``."""
        turn, axes, places, origin = self._frames(frames)
        swing = np.where(self._slides, axes[0], _cross(axes[0], origin - places[0]))
        spin = np.where(self._slides, 0.0, axes[0])
        out = np.zeros((len(self.geometry.config.parent), 12))
        out[self._chain] = self._coefficients(
            np.broadcast_to(turn, (len(spin), 3, 3)), np.zeros_like(spin), spin, swing
        )
        return out

    def nodes(self, loads: Any) -> Any:
        """Scaled deviatoric stress ``(B, P, 5)``; its length is the von Mises stress."""
        return (loads @ self._stress).reshape(len(loads), -1, 5)

    def sizes(self, loads: Any) -> Any:
        """The von Mises stress (MPa) in each node kept, for each row of loads: ``(B, P)``."""
        x = self.nodes(loads)
        return np.sqrt(np.einsum("bpk,bpk->bp", x, x))

    def peak(self, loads: Any) -> Any:
        """The largest von Mises stress (MPa) in the part for each row of loads: ``(B,)``."""
        return self.sizes(loads).max(axis=1)


@dataclass(frozen=True)
class GuardOutput:
    """The target to send (empty before the first joint state) and why it is what it is."""

    target: list[float]
    status: str
    #: Smallest distance to a joint limit, as a share of half that joint's range.
    margin_fraction: float
    #: Smallest clearance of the measured robot (m); None when nothing is watched.
    clearance: float | None = None
    #: Stress in the carried part for the motion sent, as a share of its limit; None without one.
    part_share: float | None = None


@dataclass
class CommandGuard:
    """One robot's filter. Feed it states and commands, call :meth:`tick` at ``rate_hz``."""

    config: GuardConfig
    #: Poses checked along each stop, and constraints the smallest-change step looks at.
    stop_samples: int = 12
    max_rows: int = 12
    geometry: RobotGeometry = field(init=False)
    #: The carried part's stress, or None when the guard file holds no part.
    part: PartStress | None = field(init=False)
    _sent: Any = field(default=None, init=False)
    _speed: Any = field(default=None, init=False)
    _command: Any = field(default=None, init=False)
    _command_speed: Any = field(default=None, init=False)
    _command_time: float = field(default=-math.inf, init=False)
    _state: Any = field(default=None, init=False)
    _state_time: float = field(default=-math.inf, init=False)
    # The stop that was checked last: how much gentler than the joints can brake, and the largest
    # stress in the part along it.
    _ease: float = field(default=1.0, init=False)
    _stop_stress: float = field(default=0.0, init=False)

    def __post_init__(self) -> None:
        c = self.config
        self.geometry = RobotGeometry(c)
        self.part = None if c.part is None else PartStress(c, c.part, self.geometry)
        # Something to check along a stop: then all joints stop together, as it was checked.
        self._checked = self.geometry.rows > 0 or self.part is not None
        self._dt = 1.0 / c.rate_hz
        self._low = c.lower + c.limit_margin
        self._high = c.upper - c.limit_margin

    # -- inputs ----------------------------------------------------------------------------------
    def set_state(self, now_s: float, names: Sequence[str], positions: Any) -> None:
        """Record measured positions (any joint order; other joints are ignored)."""
        index = {n: i for i, n in enumerate(names)}
        try:
            values = np.array(
                [float(positions[index[n]]) for n in self.config.joint_names]
            )
        except (KeyError, IndexError):
            return
        if bool(np.all(np.isfinite(values))):
            self._state, self._state_time = values, now_s

    def set_command(self, now_s: float, values: Any) -> bool:
        """Record a target in the configured joint order; malformed targets are refused."""
        new = np.array([float(v) for v in values])
        if new.size != len(self.config.joint_names) or not bool(
            np.all(np.isfinite(new))
        ):
            self._command, self._command_time = None, now_s
            return False
        # A controller that streams targets moves them: follow that motion instead of stopping
        # at each one. A target that stands still, or jumps to a new place, has no speed.
        old, since = self._command, now_s - self._command_time
        fresh = old is not None and _TINY < since <= self.config.command_timeout_s
        speed = (new - old) / since if fresh else np.zeros(new.size)
        jumped = bool(np.any(np.abs(speed) > 1.5 * self.config.max_velocity))
        self._command_speed = np.zeros(new.size) if jumped else speed
        self._command, self._command_time = new, now_s
        return True

    # -- one control tick ------------------------------------------------------------------------
    def tick(self, now_s: float) -> GuardOutput:
        c = self.config
        if self._state is None:
            return GuardOutput([], STATUS_WAITING, 0.0)
        if self._sent is None:
            self._sent = np.array(self._state)
            self._speed = np.zeros(self._sent.size)
            if self.part is not None:
                still = self.part.loads(
                    self._sent[None, :], self._speed[None, :], self._speed[None, :]
                )
                self._stop_stress = float(self.part.peak(still)[0])
        off = np.abs(self._state - self._sent)
        # A clock that was set back makes everything before it stale.
        if not 0.0 <= now_s - self._state_time <= c.state_timeout_s:
            return self._brake(STATUS_STALE_STATE)
        if bool(np.any(off > c.max_following_error)):
            return self._brake(STATUS_NOT_FOLLOWING)
        if self._command is None:
            refused = self._command_time > -math.inf
            return self._brake(STATUS_BAD_COMMAND if refused else STATUS_TIMEOUT)
        if not 0.0 <= now_s - self._command_time <= c.command_timeout_s:
            return self._brake(STATUS_TIMEOUT)
        return self._follow()

    # -- the filter ------------------------------------------------------------------------------
    def _stop_time(self) -> float:
        """Seconds the slowest-braking joint needs to stop, at least one tick."""
        needed = np.abs(self._speed) / self._braking_rate()
        return max(float(np.max(needed)), self._dt)

    def _braking_rate(self) -> Any:
        """How hard the joints may brake: their own limit, or less for the part they carry."""
        return self.config.max_acceleration / self._ease

    def _braking(self) -> Any:
        """The stop that was checked last: all joints together, straight in joint space.

        With nothing to keep clear of, each joint brakes as hard as it can on its own.
        """
        if not self._checked:
            amax = self.config.max_acceleration
            return np.clip(-self._speed / self._dt, -amax, amax)
        return -self._speed / self._stop_time()

    def _brake(self, status: str) -> GuardOutput:
        return self._send(self._braking(), status)

    def _send(self, acceleration: Any, status: str) -> GuardOutput:
        share = None
        if self.part is not None:
            motion = self.part.loads(
                self._sent[None, :], self._speed[None, :], acceleration[None, :]
            )
            share = float(self.part.peak(motion)[0]) / self.part.part.limit
        self._speed = self._speed + self._dt * acceleration
        self._sent = self._sent + self._dt * self._speed
        measured = self.geometry.clearances(self._state[None, :])[0]
        return GuardOutput(
            [float(v) for v in self._sent],
            status,
            self._limit_margin(self._sent),
            float(np.min(measured)) if measured.size else None,
            share,
        )

    def _limit_margin(self, q: Any) -> float:
        c = self.config
        half = 0.5 * (c.upper - c.lower)
        limited = np.isfinite(half) & (half > 0.0)
        if not bool(np.any(limited)):
            return 1.0
        left = np.minimum(q - c.lower, c.upper - q)[limited] / half[limited]
        return float(np.clip(np.min(left), 0.0, 1.0))

    def _wanted(self) -> Any:
        """Joint accelerations that take the sent target to the command and stay with it."""
        c = self.config
        # Keeping up with a moving target is one part, catching up with it the other: no faster
        # than the joint can slow down again to the target's own speed.
        behind = self._command - self._sent - self._dt * self._command_speed
        catching_up = np.minimum(
            np.abs(behind) / self._dt,
            np.sqrt(1.6 * self._braking_rate() * np.abs(behind)),
        )
        speed = np.clip(
            self._command_speed + np.sign(behind) * catching_up,
            -c.max_velocity,
            c.max_velocity,
        )
        return (speed - self._speed) / self._dt

    def _box(self) -> tuple[Any, Any]:
        """Accelerations that keep each joint inside its speed and position limits."""
        c = self.config
        amax, dt = c.max_acceleration, self._dt
        low = np.maximum(-amax, (-c.max_velocity - self._speed) / dt)
        high = np.minimum(amax, (c.max_velocity - self._speed) / dt)

        # The fastest a joint may move towards a limit and still stop before it in whole ticks:
        # ``n`` of them, each slower by ``rate * dt``. A stop along a straight line takes as
        # long as the slowest-braking joint needs.
        together = self._stop_time() + 3.0 * dt if self._checked else 0.0
        rate = self._braking_rate()

        def approach(room: Any) -> Any:
            room = np.where(np.isfinite(room), np.maximum(room, 0.0), 1.0e6)
            left = room / (rate * dt**2)
            n = np.maximum(np.ceil(0.5 * (np.sqrt(1.0 + 8.0 * left) - 1.0)), 1.0)
            alone = (left / n + 0.5 * (n - 1.0)) * rate * dt
            return np.minimum(alone, 2.0 * room / together) if together else alone

        high = np.minimum(high, (approach(self._high - self._sent) - self._speed) / dt)
        low = np.maximum(low, (-approach(self._sent - self._low) - self._speed) / dt)
        # Beyond a limit (the robot started there, or stands there): come back, never go on.
        low, high = np.clip(low, -amax, amax), np.clip(high, -amax, amax)
        return np.minimum(low, high), np.maximum(low, high)

    def _stops(
        self, acceleration: Any, eases: Any, samples: int
    ) -> tuple[Any, Any, Any]:
        """The stops that follow one tick of ``acceleration``, one for each ease.

        Poses ``(E, samples, n)`` along each, the share of the speed left at each ``(E, samples)``,
        and the acceleration while braking ``(E, n)``.
        """
        dt = self._dt
        speed = self._speed + dt * acceleration
        start = self._sent + dt * speed
        hardest = float(np.max(np.abs(speed) / self.config.max_acceleration)) / dt
        ticks = np.asarray(eases, dtype=np.float64)[:, None] * hardest
        # Way left after k ticks of braking, for the longest-braking joint and so for all.
        share = np.linspace(0.0, 1.0, samples)[None, :] * np.ceil(ticks)
        done = share - share * (share + 1.0) / (2.0 * np.maximum(ticks, _TINY))
        done = np.maximum.accumulate(np.maximum(done, 0.0), axis=1)
        left = np.clip(1.0 - share / np.maximum(ticks, _TINY), 0.0, 1.0)
        braking = -speed / (dt * np.maximum(ticks, 1.0))
        return start + dt * done[..., None] * speed, left, braking

    def _part_allows(self) -> float:
        """The stress the part may reach: what the filter keeps.

        From a stop that already goes over it (the robot started that way), anything that is not
        worse is allowed.
        """
        assert self.part is not None
        return max(self.part.part.held, self._stop_stress)

    def _part_stop(self, acceleration: Any) -> tuple[float, float] | None:
        """The shortest stop after one tick of ``acceleration`` that the part survives.

        How much gentler it is than the joints can brake, and the largest stress along it; None
        when no stop keeps the part within its limit.
        """
        assert self.part is not None
        allowed = self._part_allows() * (1.0 + 1.0e-6)
        # A few poses along every stop find the candidates, many along one decide.
        for ease in _EASES[self._stop_stresses(acceleration, _EASES, 6) <= allowed][:3]:
            stress = float(self._stop_stresses(acceleration, [ease], _FINE)[0])
            if stress <= allowed:
                return float(ease), stress
        return None

    def _stop_stresses(self, acceleration: Any, eases: Any, samples: int) -> Any:
        """The largest stress in the part along each stop: now, while braking, and at rest."""
        assert self.part is not None
        poses, left, braking = self._stops(acceleration, eases, samples)
        many, _, n = poses.shape
        speed = self._speed + self._dt * acceleration
        still = np.zeros((many, n))
        stress = self.part.peak(
            self.part.loads(
                np.concatenate([self._sent[None], poses.reshape(-1, n), poses[:, -1]]),
                np.concatenate(
                    [self._speed[None], (left[..., None] * speed).reshape(-1, n), still]
                ),
                np.concatenate(
                    [acceleration[None], np.repeat(braking, samples, axis=0), still]
                ),
            )
        )
        along = stress[1 : 1 + many * samples].reshape(many, samples).max(axis=1)
        return np.maximum(np.maximum(along, stress[1 + many * samples :]), stress[0])

    def _standing_rows(self, still: Any, eps: float) -> tuple[Any, Any]:
        """The barrier rows that slow an approach to poses the part cannot even stand still in.

        ``still`` is the stress at rest in each node at the sent target, ``eps`` back and ahead
        along its motion, and a small turn of each joint away from it. The room, as for a
        clearance, is what is left of it below the limit. Node by node, because the largest of
        them has a kink where another node takes over.
        """
        room = self._part_allows() - still
        now, back, ahead = room[:3]
        a1, a2 = self.config.alpha_1, self.config.alpha_2
        closing = (ahead - back) / (2.0 * eps)
        curve = (ahead - 2.0 * now + back) / eps**2
        need = -(curve + (a1 + a2) * closing + a1 * a2 * now)
        first = np.argsort(-need, kind="stable")[:4]
        slope: Any = ((room[3:, first] - now[first]) / _TURN).T
        # Where the stress at rest is near its largest it hardly changes with the pose, and the
        # row would ask for a jerk. It may ask for a push the joints have to spare; whether the
        # robot can still stop is checked for every motion anyway.
        spare = np.linalg.norm(slope * self.config.max_acceleration, axis=1)
        return slope, np.minimum(need[first], _SPARE_PUSH * spare)

    def _part_bend(
        self, frames: tuple[Any, Any], bent: Any, bend: Any, rows: Any, least: Any
    ) -> Any:
        """The smallest change that also keeps the part's stress now within its limit.

        The von Mises stress is the length of a vector that is linear in the accelerations, so
        a plane that touches the limit at each overloaded node, turned to the stress there,
        cuts off nothing that is allowed. ``bend`` finds the smallest change for a set of rows.
        """
        assert self.part is not None
        part, n = self.part, bent.size
        allowed = self._part_allows()
        rest = part.loads(self._sent[None], self._speed[None], np.zeros((1, n)), frames)
        base = part.nodes(rest)[0]
        slope = part.nodes(part.slopes(frames))  # (n, P, 5)
        met = True
        for _ in range(8):
            x = base + np.tensordot(bent, slope, axes=1)
            size = np.sqrt(np.einsum("pk,pk->p", x, x))
            worst = np.argsort(-size, kind="stable")[:4]
            worst = worst[size[worst] > allowed * (1.0 + 1.0e-6)]
            if worst.size == 0 or not met:
                break
            toward = x[worst] / size[worst][:, None]
            rows = np.vstack([rows, -np.einsum("npk,pk->pn", slope[:, worst], toward)])
            pushed = np.einsum("pk,pk->p", base[worst], toward)
            least = np.concatenate([least, pushed - allowed])
            bent, met = bend(rows, least)
        return bent

    def _follow(self) -> GuardOutput:
        c = self.config
        geometry = self.geometry
        low, high = self._box()
        wanted = self._wanted()
        limited = np.clip(wanted, low, high)
        status = (
            STATUS_OK
            if bool(
                np.all(np.abs(limited - wanted) * self._dt <= 1.0e-3 * c.max_velocity)
            )
            else STATUS_LIMITED
        )
        if not self._checked:
            return self._send(limited, status)

        # Measure the change of each joint in shares of what it can do.
        scale = c.max_acceleration

        def bend(rows: Any, least: Any) -> tuple[Any, bool]:
            nearest, met = nearest_allowed(
                limited / scale, rows * scale, least, low / scale, high / scale
            )
            return nearest * scale, met

        # Clearances now, a little back and ahead along the present motion, and as measured.
        reach = float(np.max(np.abs(self._speed)))
        eps = 1.0e-3 / max(reach, 1.0e-3)
        here = np.stack(
            [
                self._sent,
                self._sent - eps * self._speed,
                self._sent + eps * self._speed,
                self._state,
            ]
        )
        if self.part is not None:
            here = np.vstack([here, self._sent + _TURN * np.eye(self._sent.size)])
        rot, pos = geometry.poses(here)
        now, back, ahead, real = geometry.clearances(here[:4], (rot[:4], pos[:4]))
        # What the real robot has less than the target it was sent widens the margin.
        margins = geometry.margins + np.maximum(now - real, 0.0)
        slack = now - margins
        rows: Any = np.zeros((0, limited.size))
        least: Any = np.zeros(0)
        bent = limited
        if geometry.rows:
            closing = (ahead - back) / (2.0 * eps)
            curve = (ahead - 2.0 * now + back) / eps**2
            a1, a2 = c.alpha_1, c.alpha_2
            need = -(curve + (a1 + a2) * closing + a1 * a2 * slack)
            first = np.argsort(-need, kind="stable")[: self.max_rows]
            rows, least = geometry.gradients(self._sent, first), need[first]
            bent, _ = bend(rows, least)
            if bool(np.any(np.abs(bent - limited) > 1.0e-6 * scale)):
                status = STATUS_FILTERED
        if self.part is not None:
            still = np.zeros_like(here)
            at_rest = self.part.sizes(self.part.loads(here, still, still, (rot, pos)))
            row, wants = self._standing_rows(np.delete(at_rest, 3, axis=0), eps)
            rows, least = np.vstack([rows, row]), np.concatenate([least, wants])
            eased, _ = bend(rows, least)
            eased = self._part_bend((rot[:1], pos[:1]), eased, bend, rows, least)
            if bool(np.any(np.abs(eased - bent) > 1.0e-6 * scale)):
                status = STATUS_PART
            bent = eased

        # Sent only if the robot can still stop from there; else halfway to braking, else braking.
        # From a pose that is already too close or beyond a joint limit, anything that does not
        # make it worse is allowed.
        closest = min(0.0, float(np.min(slack, initial=0.0))) - 1.0e-9
        brake = self._braking()
        for share in (0.0, 0.5) if self.part is None else (0.0, 0.25, 0.5, 0.75):
            motion = bent + share * (brake - bent)
            ease, stress = 1.0, 0.0
            if self.part is not None:
                stop = self._part_stop(motion)
                if stop is None:
                    status = STATUS_PART
                    continue
                ease, stress = stop
            samples = self.stop_samples if ease == 1.0 else _FINE
            poses = self._stops(motion, [ease], samples)[0][0]
            left = geometry.clearances(poses) - margins
            end = poses[-1]
            if (
                float(np.min(left, initial=0.0)) >= closest
                and bool(np.all(end <= np.maximum(self._high, self._sent) + 1.0e-9))
                and bool(np.all(end >= np.minimum(self._low, self._sent) - 1.0e-9))
            ):
                self._ease, self._stop_stress = ease, stress
                return self._send(motion, status)
            status = STATUS_FILTERED
        return self._send(brake, STATUS_BRAKING)


def load_guard(path: str) -> CommandGuard:
    """The filter for a guard file, as the ROS 2 node starts it."""
    with open(path, encoding="utf-8") as file:
        return CommandGuard(GuardConfig.from_document(json.load(file)))


__all__ = (
    "GUARD_SCHEMA",
    "STATUS_BAD_COMMAND",
    "STATUS_BRAKING",
    "STATUS_FILTERED",
    "STATUS_LIMITED",
    "STATUS_NOT_FOLLOWING",
    "STATUS_OK",
    "STATUS_PART",
    "STATUS_STALE_STATE",
    "STATUS_TIMEOUT",
    "STATUS_WAITING",
    "STOPPED",
    "CommandGuard",
    "GuardConfig",
    "GuardOutput",
    "PartLimit",
    "PartStress",
    "RobotGeometry",
    "closest_points",
    "load_guard",
    "nearest_allowed",
)
