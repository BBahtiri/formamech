"""Walking for a humanoid: footsteps, a centre-of-mass path from the ZMP, swing feet, a step gate.

A walk is planned before it starts and tracked by the same whole-body balance QP that keeps the
robot standing (:class:`~piginot.robotics.humanoid_balance.BalanceController`):

* **Footsteps.** The feet take turns: the first step puts the swing foot one step length ahead
  of the other, each middle step two, and the last step closes the feet side by side again.
  A step longer than about half the hip height above the floor is refused, since a leg cannot
  reach it from a standing posture.
* **Centre of mass.** The zero-moment point (ZMP) has to stay inside the foot the robot stands
  on, so its reference sits at the middle of the stance sole and moves in a straight line from
  one sole to the next while both feet are down. The CoM path that keeps the ZMP on that
  reference comes from the linear inverted pendulum (CoM at a constant height ``z_c``, ZMP
  ``p = x - z_c / g * x''``) with Kajita's preview control: an LQR on the jerk that looks 1.6 s
  ahead at the ZMP reference (Kajita et al., ICRA 2003).
* **Swing feet.** The swing sole moves along a smooth arc (zero velocity and acceleration at
  lift-off and touch-down) to its foothold, and carries no floor force while it swings.
* **Step gate.** Before each lift-off the measured capture point (``x + x' / omega``, where the
  CoM would come to rest) is compared with the planned one. If it is off by more than the gate,
  the robot does not lift the foot: the walk stops and the controller falls back to standing on
  both feet where they are. The report says when and why.

These are numerical results of a rigid-body model on a compliant floor model, not a validation
of the real robot's gait.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, NamedTuple

import numpy as np
import torch
from numpy.typing import NDArray

from piginot.robotics.floating_base import (
    ContactPoint,
    FallLimits,
    GroundContact,
    tilt_deg,
)
from piginot.robotics.humanoid_balance import (
    CONTACT_GAP_M,
    MM_PER_M,
    BalanceController,
    BalanceGains,
    FeetWatch,
    FreeRobot,
    JointTrace,
    MotionReference,
    PartPlan,
    Payload,
    Push,
    StandPlant,
    StepClock,
    _convex_hull,
    _drawing,
    _report,
    _sha,
    broke_down,
    drive_gains,
    finite,
    footprint_margin_m,
    free_robot,
    part_limit_summary,
    push_doc,
    rounded,
    static_sink_m,
    steady_steps,
    support_margin_m,
)
from piginot.robotics.joint_friction import friction_scope, friction_summary
from piginot.robotics.part_bound import PartBound
from piginot.robotics.rigid_body import DTYPE, STANDARD_GRAVITY_M_S2, KinematicTree
from piginot.robotics.robot_model import RobotModel
from piginot.robotics.soft_sole import SoleLaw
from piginot.robotics.state_estimation import SensorSpec, sense_and_estimate
from piginot.robotics.tree_state import TreeStateEvaluator

if TYPE_CHECKING:
    from piginot.robotics.humanoid_mujoco import MujocoContactPlant
    from piginot.robotics.humanoid_part import PartOnRobot
    from piginot.robotics.impulse_contact import ImpulseContactPlant
    from piginot.robotics.part_health import PartHealthModel, PartStressGate

FloatArray = NDArray[np.float64]

WALK_SCHEMA: Final = "formamech.humanoid-walk-v1"
GRAVITY_M_S2: Final = abs(float(STANDARD_GRAVITY_M_S2[2]))
PREVIEW_DT_S: Final = 0.01
SETTLE_HOLD_FRACTION: Final = 0.45
"""Fraction of the settle before the first shift during which the ZMP stays under the CoM."""
PREVIEW_HORIZON_S: Final = 1.6
LANDING_PRESS_M: Final = 0.0005
TOUCH_M: Final = 5.0e-4
"""A sole point at most this high above the floor counts as touching it."""
DCM_GAIN: Final = 2.0
"""ZMP feedback gain on the capture-point error (dimensionless, > 1 for the error to shrink)."""
SUPPORT_MARGIN_M: Final = 0.005
"""How far inside the soles' outline the commanded ZMP stays."""
_DEFAULT_FALL: Final = FallLimits()
_DEFAULT_GROUND: Final = GroundContact()
SLOWER: Final = (1.25, 1.5, 2.0)
"""How many times as long the steps may take, one after the other, until the mounted part survives."""
WALK_GAINS: Final = BalanceGains(
    velocity_terms=True,
    posture_weight=1.0e-3,
    internal_force_weight=0.0,
)


@dataclass(frozen=True, slots=True)
class GaitSpec:
    """The gait the planner lays out (m, s)."""

    steps: int = 4
    step_length_m: float = 0.06
    single_support_s: float = 0.6
    double_support_s: float = 0.2
    swing_height_m: float = 0.04
    settle_s: float = 1.5
    hold_s: float = 1.0
    first_foot: str | None = None

    def slower(self, times_longer: float) -> GaitSpec:
        """The same steps, each ``times_longer`` as long in time."""
        return replace(
            self,
            single_support_s=round(times_longer * self.single_support_s, 4),
            double_support_s=round(times_longer * self.double_support_s, 4),
        )

    def check(self) -> None:
        if not (2 <= self.steps <= 20):
            raise ValueError("steps must be 2 to 20 (the last step closes the feet)")
        if not (0.2 <= self.single_support_s <= 2.0):
            raise ValueError("single_support_s must be in [0.2, 2] s")
        if not (0.04 <= self.double_support_s <= 1.0):
            raise ValueError("double_support_s must be in [0.04, 1] s")
        if not (0.005 <= self.swing_height_m <= 0.15):
            raise ValueError("swing_height_m must be in [5, 150] mm")
        if not (1.0 <= self.settle_s <= 5.0):
            # The CoM plan looks 1.6 s ahead: starting the first shift sooner than about 1 s
            # from rest asks the ZMP to swing far outside the feet first.
            raise ValueError("settle_s must be in [1, 5] s")
        if not (0.2 <= self.hold_s <= 5.0):
            raise ValueError("hold_s must be in [0.2, 5] s")


@dataclass(frozen=True, slots=True)
class Footstep:
    """One step: ``foot`` lifts at ``liftoff_s`` and lands ``displacement_m`` further on."""

    index: int
    foot: str
    stance_foot: str
    liftoff_s: float
    touchdown_s: float
    displacement_m: tuple[float, float]  # world x y


@dataclass(frozen=True, slots=True)
class WalkPlan:
    """The footsteps, the ZMP reference and the CoM path that follows it."""

    gait: GaitSpec
    feet: tuple[str, str]
    steps: tuple[Footstep, ...]
    com_height_m: float
    omega_1_s: float  # sqrt(g / z_c)
    duration_s: float
    # Preview grid (PREVIEW_DT_S): ZMP reference and CoM state (x y, with jerk) at each sample.
    zmp_ref_m: FloatArray  # (K, 2)
    com_m: FloatArray  # (K, 2)
    com_velocity_m_s: FloatArray  # (K, 2)
    com_acceleration_m_s2: FloatArray  # (K, 2)
    com_jerk_m_s3: FloatArray  # (K, 2)
    zmp_tracking_max_m: float  # how far the planned CoM's ZMP strays from the reference

    def com_at(self, t: float) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Planned CoM ``(x, y)`` position, velocity and acceleration at ``t`` (exact cubic)."""
        k = int(min(max(t, 0.0) // PREVIEW_DT_S, self.com_m.shape[0] - 1))
        tau = min(max(t - k * PREVIEW_DT_S, 0.0), PREVIEW_DT_S)
        x, v, a, j = (
            self.com_m[k],
            self.com_velocity_m_s[k],
            self.com_acceleration_m_s2[k],
            self.com_jerk_m_s3[k],
        )
        return (
            x + v * tau + a * tau**2 / 2.0 + j * tau**3 / 6.0,
            v + a * tau + j * tau**2 / 2.0,
            a + j * tau,
        )

    def zmp_at(self, t: float) -> FloatArray:
        k = int(min(max(t, 0.0) // PREVIEW_DT_S, self.zmp_ref_m.shape[0] - 1))
        return np.asarray(self.zmp_ref_m[k], dtype=np.float64)

    def swing_at(self, t: float) -> Footstep | None:
        for step in self.steps:
            if step.liftoff_s <= t < step.touchdown_s:
                return step
        return None


def _solve_dare(
    a: FloatArray, b: FloatArray, q: FloatArray, r: float, iterations: int = 60
) -> FloatArray:
    """Stabilising solution of the discrete algebraic Riccati equation (scalar input).

    Structure-preserving doubling (Chu et al., 2004): converges quadratically, a few dozen
    4 x 4 products here, so the plan needs no solver dependency.
    """
    n = a.shape[0]
    eye = np.eye(n)
    a_k = a.copy()
    g_k = (b @ b.T) / r
    h_k = q.copy()
    for _ in range(iterations):
        w = np.linalg.solve(eye + g_k @ h_k, eye)
        a_next = a_k @ w @ a_k
        g_next = g_k + a_k @ w @ g_k @ a_k.T
        h_next = h_k + a_k.T @ h_k @ w @ a_k
        done = float(np.max(np.abs(h_next - h_k))) <= 1e-12 * max(
            1.0, float(np.max(np.abs(h_next)))
        )
        a_k, g_k, h_k = a_next, g_next, h_next
        if done:
            break
    return np.asarray((h_k + h_k.T) / 2.0, dtype=np.float64)


def _preview_gains(
    dt: float, z_c: float, horizon: int, q_e: float = 1.0, r: float = 1.0e-6
) -> tuple[float, FloatArray, FloatArray, FloatArray, FloatArray]:
    """Kajita/Katayama preview gains for the cart-table model (integral, state, preview)."""
    a = np.array([[1.0, dt, dt * dt / 2.0], [0.0, 1.0, dt], [0.0, 0.0, 1.0]])
    b = np.array([[dt**3 / 6.0], [dt * dt / 2.0], [dt]])
    c = np.array([[1.0, 0.0, -z_c / GRAVITY_M_S2]])
    a_t = np.block([[np.ones((1, 1)), c @ a], [np.zeros((3, 1)), a]])
    b_t = np.vstack([c @ b, b])
    i_t = np.array([[1.0], [0.0], [0.0], [0.0]])
    q_t = np.zeros((4, 4))
    q_t[0, 0] = q_e
    p = _solve_dare(a_t, b_t, q_t, r)
    s = float(r + (b_t.T @ p @ b_t)[0, 0])
    k = (b_t.T @ p @ a_t) / s
    g_i = float(k[0, 0])
    g_x = k[0, 1:]
    ac = a_t - b_t @ k
    x = -ac.T @ p @ i_t
    g_d = np.zeros(horizon)
    g_d[0] = -g_i
    for j in range(1, horizon):
        g_d[j] = float((b_t.T @ x)[0, 0] / s)
        x = ac.T @ x
    return g_i, g_x, g_d, a, b[:, 0]


def _preview_com(
    zmp_ref: FloatArray, start_m: FloatArray, z_c: float
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, float]:
    """CoM path (x y) whose cart-table ZMP follows ``zmp_ref`` (K, 2), sampled every PREVIEW_DT_S."""
    horizon = int(round(PREVIEW_HORIZON_S / PREVIEW_DT_S))
    g_i, g_x, g_d, a, b = _preview_gains(PREVIEW_DT_S, z_c, horizon)
    k_total = zmp_ref.shape[0]
    # Planned about the start: the finite horizon leaves the state and preview gains a little
    # out of balance, which in world coordinates would kick the CoM by its distance from the
    # origin in the first sample.
    origin = np.asarray(start_m, dtype=np.float64)
    zmp_ref = zmp_ref - origin
    padded = np.vstack([zmp_ref, np.repeat(zmp_ref[-1:], horizon, axis=0)])
    c = np.array([1.0, 0.0, -z_c / GRAVITY_M_S2])
    state = np.zeros((3, 2))
    err = np.zeros(2)
    pos = np.zeros((k_total, 2))
    vel = np.zeros((k_total, 2))
    acc = np.zeros((k_total, 2))
    jerk = np.zeros((k_total, 2))
    worst = 0.0
    for k in range(k_total):
        zmp = c @ state
        worst = max(worst, float(np.max(np.abs(zmp - zmp_ref[k]))))
        err += zmp - zmp_ref[k]
        future = padded[k + 1 : k + 1 + horizon]
        u = -g_i * err - g_x @ state - g_d @ future
        pos[k], vel[k], acc[k], jerk[k] = state[0], state[1], state[2], u
        state = a @ state + np.outer(b, u)
    return pos + origin, vel, acc, jerk, worst


def bent_knee_start(
    tree: KinematicTree,
    points: Sequence[ContactPoint],
    q0: FloatArray,
    drop_m: float,
    *,
    iterations: int = 60,
) -> FloatArray:
    """The start pose with the base ``drop_m`` lower, the soles flat where they were, knees bent.

    A walk on straight knees is singular: the stance leg cannot shorten to keep the CoM level
    while it moves over the foot. Damped least squares from a seed with each knee bent the way
    its range allows keeps the knees bending forward. Refuses when no joint is named like a knee
    or the soles cannot stay flat.
    """
    q = np.asarray(q0, dtype=np.float64).copy()
    if drop_m <= 0.0:
        return q
    joints = {j.name: j for j in tree.model.moving_joints}
    knees = [i for i, name in enumerate(tree.joint_names) if "knee" in name.lower()]
    if not knees:
        raise ValueError(
            "no joint is named like a knee, so the walk cannot bend the legs on its own; give "
            "start_joint_positions with the knees bent, or crouch_mm 0"
        )
    for i in knees:
        j = joints[tree.joint_names[i]]
        up = (j.upper if j.upper is not None else 1.0) - q[i]
        down = q[i] - (j.lower if j.lower is not None else -1.0)
        q[i] += 0.4 if up >= down else -0.4
    spec = tuple((c.link, c.point_m) for c in points)
    pos0, _ = tree.points_jacobian(torch.as_tensor(q0, dtype=DTYPE)[None, :], spec)
    target = pos0[0].numpy().reshape(-1)
    z_goal = float(q0[2]) - drop_m
    n = tree.n
    for _ in range(iterations):
        pos, jac = tree.points_jacobian(torch.as_tensor(q, dtype=DTYPE)[None, :], spec)
        r = np.concatenate(
            [
                pos[0].numpy().reshape(-1) - target,
                q[0:2] - q0[0:2],
                [q[2] - z_goal],
                q[3:6] - q0[3:6],
            ]
        )
        rows = np.zeros((6, n))
        rows[:, :6] = np.eye(6)
        jm = np.vstack([jac[0].numpy().reshape(-1, n), rows])
        step = np.linalg.solve(jm.T @ jm + 1.0e-6 * np.eye(n), jm.T @ r)
        q -= step
        if float(np.max(np.abs(r))) < 1.0e-7:
            break
    pos, _ = tree.points_jacobian(torch.as_tensor(q, dtype=DTYPE)[None, :], spec)
    miss = float(np.max(np.abs(pos[0].numpy().reshape(-1) - target)))
    if miss > 1.0e-4:
        raise ValueError(
            f"the legs cannot lower the base by {MM_PER_M * drop_m:.0f} mm with the soles flat "
            f"(off by {MM_PER_M * miss:.1f} mm); give a smaller crouch_mm"
        )
    return q


def _clamp_to_support(
    support_xy: FloatArray, point: FloatArray, margin_m: float
) -> tuple[FloatArray, float]:
    """``point`` moved onto the support polygon shrunk by ``margin_m``, and how far it was out."""
    inside = support_margin_m(support_xy, point)
    if inside >= margin_m:
        return point.copy(), 0.0
    hull = _convex_hull(support_xy)
    centre = hull.mean(0) if hull.shape[0] else point.copy()
    best = centre.copy()
    best_d = math.inf
    k = hull.shape[0]
    for i in range(max(k, 1)):
        a = hull[i % k] if k else centre
        b = hull[(i + 1) % k] if k > 1 else a
        ab = b - a
        denom = float(ab @ ab)
        u = 0.0 if denom == 0.0 else min(1.0, max(0.0, float((point - a) @ ab) / denom))
        c = a + u * ab
        d = float(np.linalg.norm(point - c))
        if d < best_d:
            best, best_d = c, d
    to_centre = centre - best
    length = float(np.linalg.norm(to_centre))
    if length > 0.0:
        best = best + min(margin_m, length) * to_centre / length
    return best, margin_m - inside


def _foot_centres(
    points: Sequence[ContactPoint], positions_m: FloatArray, feet: Sequence[str]
) -> dict[str, FloatArray]:
    return {
        f: positions_m[[i for i, c in enumerate(points) if c.link == f], :2].mean(0)
        for f in feet
    }


def plan_walk(
    gait: GaitSpec,
    *,
    feet: tuple[str, str],
    points: Sequence[ContactPoint],
    positions_m: FloatArray,
    com_m: FloatArray,
    hip_height_m: float,
) -> WalkPlan:
    """Lay out the footsteps for ``gait`` from the feet at ``positions_m`` and plan the CoM path."""
    gait.check()
    reach = 0.5 * hip_height_m
    if abs(gait.step_length_m) > reach:
        raise ValueError(
            f"step_length_m {gait.step_length_m:g} m is longer than this robot can reach from "
            f"standing (about half its hip height, {reach:.3f} m)"
        )
    first = gait.first_foot or feet[0]
    if first not in feet:
        raise ValueError(f"first_foot must be one of the feet: {', '.join(feet)}")
    order = (first, feet[1] if first == feet[0] else feet[0])
    centres = _foot_centres(points, positions_m, feet)
    t = gait.settle_s - gait.double_support_s
    phases: list[
        tuple[float, float, FloatArray, FloatArray]
    ] = []  # (t0, t1, zmp0, zmp1)
    zmp = (centres[feet[0]] + centres[feet[1]]) / 2.0
    # While it settles the ZMP stays under the CoM, then eases over to the middle of the feet,
    # so the plan starts from rest where the robot is. Moving it at once would have the
    # preview controller, which wants a head start, jerk the CoM in its first sample.
    start = np.asarray(com_m[:2], dtype=np.float64)
    hold = SETTLE_HOLD_FRACTION * t
    phases.append((0.0, hold, start, start))
    phases.append((hold, t, start, zmp))
    steps: list[Footstep] = []
    length = gait.step_length_m
    for i in range(gait.steps):
        swing = order[i % 2]
        stance = order[(i + 1) % 2]
        target = centres[stance]
        phases.append((t, t + gait.double_support_s, zmp, target))
        t += gait.double_support_s
        phases.append((t, t + gait.single_support_s, target, target))
        stride = length if i in (0, gait.steps - 1) else 2.0 * length
        steps.append(
            Footstep(
                index=i,
                foot=swing,
                stance_foot=stance,
                liftoff_s=round(t, 9),
                touchdown_s=round(t + gait.single_support_s, 9),
                displacement_m=(stride, 0.0),
            )
        )
        centres[swing] = centres[swing] + np.array([stride, 0.0])
        t += gait.single_support_s
        zmp = target
    end = (centres[feet[0]] + centres[feet[1]]) / 2.0
    phases.append((t, t + gait.double_support_s, zmp, end))
    t += gait.double_support_s
    phases.append((t, t + gait.hold_s, end, end))
    duration = t + gait.hold_s
    k_total = int(math.ceil(duration / PREVIEW_DT_S)) + 1
    ref = np.zeros((k_total, 2))
    for k in range(k_total):
        tk = k * PREVIEW_DT_S
        for t0, t1, z0, z1 in phases:
            if tk < t1 or (t0, t1) == phases[-1][:2]:
                s = 0.0 if t1 <= t0 else min(max((tk - t0) / (t1 - t0), 0.0), 1.0)
                if t0 == hold:
                    s = _smooth(s)[0]
                ref[k] = z0 + s * (z1 - z0)
                break
    z_c = float(com_m[2])
    pos, vel, acc, jerk, worst = _preview_com(ref, np.asarray(com_m[:2]), z_c)
    return WalkPlan(
        gait=gait,
        feet=feet,
        steps=tuple(steps),
        com_height_m=z_c,
        omega_1_s=math.sqrt(GRAVITY_M_S2 / z_c),
        duration_s=duration,
        zmp_ref_m=ref,
        com_m=pos,
        com_velocity_m_s=vel,
        com_acceleration_m_s2=acc,
        com_jerk_m_s3=jerk,
        zmp_tracking_max_m=worst,
    )


SWING_LIFT: Final = (0.0, 0.35)
"""Fractions of the swing over which the sole rises to the swing height."""
SWING_TRAVEL: Final = (0.1, 0.8)
"""Fractions of the swing over which the sole travels to its foothold: it moves forward only
once it is clear of the floor, and is over the foothold before it comes down."""
SWING_DROP: Final = (0.6, 1.0)
"""Fractions of the swing over which the sole comes down onto the foothold."""
SWING_PRESS: Final = (0.9, 1.0)
"""Fractions of the swing over which the sole aims :data:`LANDING_PRESS_M` into the floor."""


def _smooth(x: float) -> tuple[float, float, float]:
    """Quintic smooth step on [0, 1] with its first two derivatives (zero at both ends)."""
    x = min(max(x, 0.0), 1.0)
    return (
        10 * x**3 - 15 * x**4 + 6 * x**5,
        30 * x**2 - 60 * x**3 + 30 * x**4,
        60 * x - 180 * x**2 + 120 * x**3,
    )


def _window(
    tau: float, period: float, span: tuple[float, float]
) -> tuple[float, float, float]:
    """The smooth step over the fraction ``span`` of a swing of ``period`` s, with time rates."""
    a, b = span
    length = (b - a) * period
    v, dv, ddv = _smooth((tau - a) / (b - a))
    return v, dv / length, ddv / length**2


def _swing_profile(
    tau: float, period: float
) -> tuple[float, float, float, float, float, float, float, float, float]:
    """Along-step fraction ``s``, lift ``z`` (fraction of the swing height) and press, with rates.

    The sole rises, travels to its foothold and comes down in overlapping windows
    (:data:`SWING_LIFT`, :data:`SWING_TRAVEL`, :data:`SWING_DROP`), so it neither scrapes the
    floor at lift-off nor touches it while still moving forward.
    """
    tau = min(max(tau, 0.0), 1.0)
    s, ds, dds = _window(tau, period, SWING_TRAVEL)
    up, dup, ddup = _window(tau, period, SWING_LIFT)
    down, ddown, dddown = _window(tau, period, SWING_DROP)
    z, dz, ddz = up - down, dup - ddown, ddup - dddown
    w, dw, ddw = _window(tau, period, SWING_PRESS)
    return s, ds, dds, z, dz, ddz, w, dw, ddw


@dataclass(slots=True)
class WalkTracker:
    """Turns the plan into a :class:`MotionReference` each step, with the step gate."""

    plan: WalkPlan
    points: tuple[ContactPoint, ...]
    footholds_m: FloatArray  # (P, 3) where each point is planted now
    gate_m: float
    stopped: dict[str, Any] | None = None
    stand_com_m: FloatArray | None = None
    passed: set[int] = field(default_factory=set)
    zmp_command_m: FloatArray | None = None
    landed_at: dict[int, float] = field(default_factory=dict)
    landings: list[dict[str, Any]] = field(default_factory=list)
    swing: Footstep | None = None  # the step swinging at the last reference, if any
    part_gate: PartStressGate | None = (
        None  # stops the walk when a mounted part is overstressed
    )

    def _touch_down(self, t: float, positions_m: FloatArray) -> None:
        """Land a swinging foot once its sole meets the floor, or at its planned touch-down.

        A sole that comes down a little early is planted where it touched, so the controller
        takes the floor's push on it instead of fighting it as a swing foot.
        """
        for step in self.plan.steps:
            if step.index not in self.passed or step.index in self.landed_at:
                continue
            if t < step.liftoff_s:
                continue
            period = step.touchdown_s - step.liftoff_s
            tau = (t - step.liftoff_s) / period
            idx = [i for i, c in enumerate(self.points) if c.link == step.foot]
            touching = int(np.sum(positions_m[idx, 2] <= TOUCH_M))
            if t >= step.touchdown_s - 1e-9 or (tau >= SWING_DROP[0] and touching >= 2):
                miss = self.land(step, positions_m)
                self.landed_at[step.index] = t
                self.landings.append(
                    {
                        "step": step.index + 1,
                        "foot": step.foot,
                        "time_s": round(t, 4),
                        "early_by_s": round(max(step.touchdown_s - t, 0.0), 4),
                        "landing_error_mm": round(miss * MM_PER_M, 3),
                        "sole_height_mm": round(
                            float(np.max(positions_m[idx, 2])) * MM_PER_M, 3
                        ),
                    }
                )

    def swing_at(self, t: float) -> Footstep | None:
        """The step whose foot is in the air at ``t``: lifted through the gate, not landed."""
        if self.stopped is not None:
            return None
        step = self.plan.swing_at(t)
        if (
            step is None
            or step.index not in self.passed
            or step.index in self.landed_at
        ):
            return None
        return step

    def _support_xy(
        self, positions_m: FloatArray, swing: Footstep | None
    ) -> FloatArray:
        """Where the floor can push: sole points on the floor, not of the swinging foot.

        Before the swing the plan's support is used, so the gate judges the stance sole alone.
        """
        keep = [
            i
            for i, c in enumerate(self.points)
            if (swing is None or c.link != swing.foot) and positions_m[i, 2] <= TOUCH_M
        ]
        if not keep:
            keep = [
                i
                for i, c in enumerate(self.points)
                if swing is None or c.link != swing.foot
            ]
        return positions_m[keep, :2]

    def _zmp_command(
        self,
        com: FloatArray,
        com_velocity: FloatArray,
        x_ref: FloatArray,
        v_ref: FloatArray,
        a_ref: FloatArray,
        support_xy: FloatArray,
    ) -> tuple[FloatArray, float]:
        """The ZMP that steers the measured capture point back onto the plan, kept on the soles.

        Returns the commanded ZMP (x y) and how far the uncommanded one lay outside the soles
        shrunk by :data:`SUPPORT_MARGIN_M` (0 when inside).
        """
        omega = self.plan.omega_1_s
        dcm_ref = x_ref + v_ref / omega
        zmp_ref = x_ref - a_ref / omega**2
        dcm = com[:2] + com_velocity[:2] / omega
        wanted = zmp_ref + DCM_GAIN * (dcm - dcm_ref)
        return _clamp_to_support(support_xy, wanted, SUPPORT_MARGIN_M)

    def reference(
        self,
        t: float,
        com: FloatArray,
        com_velocity: FloatArray,
        positions_m: FloatArray,
        base_yaw_rad: float | None = None,
    ) -> MotionReference:
        """The QP's targets at ``t`` from the measured CoM, its velocity and the sole points.

        The CoM's horizontal acceleration comes from capture-point (DCM) feedback through the
        linear inverted pendulum, ``x'' = omega^2 (x - p)``, with the ZMP ``p`` kept on the
        soles: the CoM is asked only for what the feet can push it to.
        """
        plan = self.plan
        p = len(self.points)
        z_c = plan.com_height_m
        omega = plan.omega_1_s
        zeros = np.zeros(3 * p)
        if self.stopped is None:
            step = plan.swing_at(t)
            if step is not None and step.index not in self.passed:
                # The gate: only lift the foot if the stance sole alone can still steer the
                # capture point back onto the plan, and that sole is flat on the floor.
                x_ref, v_ref, a_ref = plan.com_at(t)
                _, outside = self._zmp_command(
                    com,
                    com_velocity,
                    x_ref,
                    v_ref,
                    a_ref,
                    self._support_xy(positions_m, step),
                )
                stance = [
                    i for i, c in enumerate(self.points) if c.link == step.stance_foot
                ]
                down = int(np.sum(positions_m[stance, 2] <= CONTACT_GAP_M))
                part_reason = (
                    None if self.part_gate is None else self.part_gate.refusal()
                )
                reason = None
                if outside > self.gate_m:
                    reason = (
                        f"the stance sole would have to push {MM_PER_M * outside:.0f} mm beyond "
                        f"its edge to keep the capture point on the plan (gate "
                        f"{MM_PER_M * self.gate_m:.0f} mm)"
                    )
                elif down < 3:
                    reason = "the stance foot was not flat on the floor"
                elif part_reason is not None and self.part_gate is not None:
                    reason = part_reason
                    self.part_gate.tripped = self.part_gate.last_refusal
                if reason is not None:
                    self.stopped = {
                        "time_s": round(t, 4),
                        "before_step": step.index + 1,
                        "reason": reason,
                    }
                    self.footholds_m = positions_m.copy()
                    self.stand_com_m = np.array(
                        [*positions_m[:, :2].mean(0), z_c], dtype=np.float64
                    )
                else:
                    self.passed.add(step.index)
            self._touch_down(t, positions_m)
        self.swing = self.swing_at(t)
        if self.stopped is not None:
            assert self.stand_com_m is not None
            target = self.stand_com_m[:2]
            zmp, _ = self._zmp_command(
                com, com_velocity, target, np.zeros(2), np.zeros(2), positions_m[:, :2]
            )
            self.zmp_command_m = zmp
            acc = omega**2 * (com[:2] - zmp)
            return MotionReference(
                com_m=np.array([com[0], com[1], z_c]),
                com_velocity_m_s=np.array([com_velocity[0], com_velocity[1], 0.0]),
                com_acceleration_m_s2=np.array([acc[0], acc[1], 0.0]),
                points_m=self.footholds_m.reshape(-1),
                points_velocity_m_s=zeros,
                points_acceleration_m_s2=zeros.copy(),
                support=np.ones(p, dtype=bool),
                base_yaw_rad=base_yaw_rad,
            )
        x_ref, v_ref, a_ref = plan.com_at(t)
        step = self.swing
        zmp, _ = self._zmp_command(
            com, com_velocity, x_ref, v_ref, a_ref, self._support_xy(positions_m, step)
        )
        self.zmp_command_m = zmp
        acc = omega**2 * (com[:2] - zmp)
        pts = self.footholds_m.copy()
        vel = np.zeros((p, 3))
        accel = np.zeros((p, 3))
        support = np.ones(p, dtype=bool)
        cap = np.ones(p)
        ds = plan.gait.double_support_s
        for other in plan.steps:
            # Unload the foot over the double support before it lifts, load it over the one
            # after it lands, the way the ZMP reference moves between the soles.
            landed = self.landed_at.get(other.index)
            if other.liftoff_s - ds <= t < other.liftoff_s:
                ramp = (other.liftoff_s - t) / ds
            elif landed is not None and landed <= t < landed + ds:
                ramp = (t - landed) / ds
            else:
                continue
            for i, c in enumerate(self.points):
                if c.link == other.foot:
                    cap[i] = min(cap[i], max(ramp, 0.02))
                    if landed is not None and positions_m[i, 2] > TOUCH_M:
                        # A sole point that has not reached the floor yet cannot push on it.
                        support[i] = False
        if step is not None:
            period = step.touchdown_s - step.liftoff_s
            s, d_s, dds, z, dz, ddz, w, dw, ddw = _swing_profile(
                (t - step.liftoff_s) / period, period
            )
            d = np.array([*step.displacement_m, 0.0])
            h = plan.gait.swing_height_m
            for i, c in enumerate(self.points):
                if c.link != step.foot:
                    continue
                support[i] = False
                # The sole aims LANDING_PRESS_M into the floor, so it touches by touch-down
                # even if it lags its path a little.
                lift = np.array([0.0, 0.0, h * z - LANDING_PRESS_M * w])
                pts[i] = self.footholds_m[i] + s * d + lift
                vel[i] = d_s * d + np.array([0.0, 0.0, h * dz - LANDING_PRESS_M * dw])
                accel[i] = dds * d + np.array(
                    [0.0, 0.0, h * ddz - LANDING_PRESS_M * ddw]
                )
        return MotionReference(
            com_m=np.array([com[0], com[1], z_c]),
            com_velocity_m_s=np.array([com_velocity[0], com_velocity[1], 0.0]),
            com_acceleration_m_s2=np.array([acc[0], acc[1], 0.0]),
            points_m=pts.reshape(-1),
            points_velocity_m_s=vel.reshape(-1),
            points_acceleration_m_s2=accel.reshape(-1),
            support=support,
            force_cap=cap,
            base_yaw_rad=base_yaw_rad,
        )

    def land(self, step: Footstep, positions_m: FloatArray) -> float:
        """Plant the foot of ``step`` where it came down; returns how far that is from the plan (m).

        The sole stays where it actually landed (in x and y): holding it to the planned spot
        instead would have the stance foot push against the floor's friction for the rest of
        the walk.
        """
        d = np.array([*step.displacement_m, 0.0])
        miss = 0.0
        for i, c in enumerate(self.points):
            if c.link == step.foot:
                planned = self.footholds_m[i] + d
                miss = max(
                    miss, float(np.linalg.norm(positions_m[i, :2] - planned[:2]))
                )
                self.footholds_m[i] = np.array([*positions_m[i, :2], planned[2]])
        return miss


class _WalkStep(NamedTuple):
    """What a walk keeps of a step, for the charts and peaks worked out after it."""

    time_s: float
    q: FloatArray
    com_m: FloatArray
    com_velocity_m_s: FloatArray
    stand_com_m: FloatArray | None  # where the CoM goes once the walk has stopped
    zmp_command_m: FloatArray | None
    positions_m: FloatArray
    forces_n: FloatArray
    applied: FloatArray
    swing_foot: str | None
    tilt_deg: float
    foot_tilt_deg: float
    slip_m: float


@steady_steps()
def simulate_walk(
    plant: StandPlant,
    q0: FloatArray,
    plan: WalkPlan,
    *,
    effort_limits: FloatArray,
    dt_s: float,
    gate_m: float = 0.02,
    fall: FallLimits = _DEFAULT_FALL,
    record_every: int = 5,
    gains: BalanceGains = WALK_GAINS,
    trace: list[tuple[float, FloatArray, FloatArray, FloatArray, FloatArray]]
    | None = None,
    part_gate: PartStressGate | None = None,
    part_bound: PartBound | None = None,
    push: Push | None = None,
) -> dict[str, Any]:
    """Walk ``plan`` on ``plant`` from ``q0`` and return the time series and the verdict.

    With ``push``, a force acts on one link for its time; the controller does not know of it.
    With ``trace`` (a list), every step appends ``(t, q, qd, applied torque, contact forces)``
    for the robot's sensors to read afterwards (:mod:`piginot.robotics.state_estimation`).
    With ``part_gate``, every step's motion loads the mounted part, and the step gate also keeps
    the foot down when the part went over its stress limit during the step before. With
    ``part_bound`` the balance controller keeps the part's stress below its limit.
    """
    began = time.perf_counter()
    tree, points, ground = plant.tree, plant.points, plant.ground
    n = tree.n
    q = np.array(q0, dtype=np.float64)
    state = plant.evaluate(q, np.zeros(n))
    pos0 = state.points_m
    effort_np = np.asarray(effort_limits, dtype=np.float64)
    ctrl = BalanceController(
        tree,
        points,
        friction_mu=ground.friction_mu,
        effort_limits=effort_np,
        q_posture=np.asarray(q0, dtype=np.float64),
        com_target_m=state.com_m,
        gains=gains,
        part=part_bound,
    )
    tracker = WalkTracker(
        plan=plan,
        points=tuple(points),
        footholds_m=pos0.copy(),
        gate_m=gate_m,
        part_gate=part_gate,
    )
    kp, kd = drive_gains(n, "balance")
    drive = (kp, kd, q.copy())
    pushed = (
        None if push is None else TreeStateEvaluator(tree, ((push.link, push.point_m),))
    )
    effort_act = effort_np[6:]
    base_height0 = float(q[2])
    steps = max(1, int(round(plan.duration_s / dt_s)))
    feet = plan.feet
    watch = FeetWatch(tree, points, feet, state)
    log: list[_WalkStep] = []
    part_plans: list[PartPlan] = []
    solve_ms: list[float] = []
    not_converged = 0
    fell: dict[str, Any] | None = None
    frames: list[tuple[float, FloatArray]] = [(0.0, q.copy())]
    ctrl.warm_up(state)
    plant.warm_up(state, dt_s)
    clock = StepClock(dt_s, began=began)
    k = 0
    for k in range(steps):
        t = k * dt_s
        ref = tracker.reference(
            t,
            state.com_m,
            state.com_velocity_m_s,
            state.points_m,
            base_yaw_rad=float(q0[3]) + watch.heading_rad(state),
        )
        out = ctrl.step(state, reference=ref, dt_s=dt_s)
        # The drives damp toward the velocity the QP planned for the end of the step, but only
        # with the effort the QP's torque leaves free: a motor cannot exceed its limit.
        spare = np.maximum(effort_np - np.abs(out.tau), 0.0)
        reach = np.divide(spare, kd, out=np.zeros(n), where=kd > 0.0)
        drive_velocity = state.qd + np.minimum(
            np.maximum(dt_s * out.qdd, -reach), reach
        )
        solve_ms.append(out.solve_ms)
        not_converged += 0 if out.converged else 1
        if out.part is not None:
            part_plans.append(out.part)
        before = state
        external = None
        if push is not None and pushed is not None and push.active(t):
            at_push = pushed(before.q, before.qd).points_jacobian
            external = at_push.T @ np.array(push.force_n, dtype=np.float64)
        q, qd, contact = plant.step(
            before,
            out.tau,
            dt_s,
            external=external,
            drive=drive,
            drive_velocity=drive_velocity,
        )
        t_next = t + dt_s
        fell = broke_down(qd, t_next, first=k == 0)
        if fell is not None:
            clock.tick()
            break
        applied = out.tau + kp * (drive[2] - q) - kd * qd + kd * drive_velocity
        if part_gate is not None:
            if not part_gate.times_s:
                part_gate.observe(t, before, np.zeros_like(qd))
            # The acceleration over the step, as the plant integrated it (impulses included).
            part_gate.observe(t_next, before, (qd - before.qd) / dt_s)
        if trace is not None:
            trace.append(
                (t_next, q.copy(), qd.copy(), applied.copy(), contact.forces_n.copy())
            )
        state = plant.evaluate(q, qd)
        positions = contact.positions_m
        swing = tracker.swing
        moved = positions[:, :2] - tracker.footholds_m[:, :2]
        slid = (moved * moved).sum(axis=1)
        if swing is not None:
            slid = slid[~watch.on_foot[feet.index(swing.foot)]]
        slip = math.sqrt(float(slid.max()))
        tilt = tilt_deg(q)
        log.append(
            _WalkStep(
                time_s=t_next,
                q=q,
                com_m=state.com_m,
                com_velocity_m_s=state.com_velocity_m_s,
                stand_com_m=None if tracker.stopped is None else tracker.stand_com_m,
                zmp_command_m=tracker.zmp_command_m,
                positions_m=positions,
                forces_n=contact.forces_n,
                applied=applied,
                swing_foot=None if swing is None else swing.foot,
                tilt_deg=tilt,
                foot_tilt_deg=watch.tilt_deg(state),
                slip_m=slip,
            )
        )
        reason = None
        if q[2] < fall.min_height_fraction * base_height0:
            reason = (
                "the base dropped below "
                f"{fall.min_height_fraction:.0%} of its standing height"
            )
        elif tilt > fall.max_tilt_deg:
            reason = f"the base tilted past {fall.max_tilt_deg:g} degrees"
        elif slip > fall.max_slip_m:
            reason = f"a stance foot slid more than {MM_PER_M * fall.max_slip_m:g} mm"
        if len(tracker.landings) + 1 > len(frames):
            frames.append((t_next, q.copy()))
        clock.tick()
        if reason is not None:
            fell = {"time_s": round(t_next, 4), "reason": reason}
            break
    final_q = log[-1].q.copy()
    # What the charts show, worked out from the record once the run is over.
    com_refs = [
        plan.com_at(s.time_s)[0] if s.stand_com_m is None else s.stand_com_m[:2]
        for s in log
    ]
    utils = [float(np.max(np.abs(s.applied[6:]) / effort_act)) for s in log]
    shown = [i for i in range(len(log)) if i % record_every == 0 or i == len(log) - 1]
    kept = [log[i] for i in shown]
    series: dict[str, list[Any]] = {
        "time_s": [round(s.time_s, 4) for s in kept],
        "base_position_m": [rounded(s.q[:3], 6) for s in kept],
        "tilt_deg": [round(s.tilt_deg, 4) for s in kept],
        "com_m": [rounded(s.com_m, 6) for s in kept],
        "com_ref_m": [rounded(com_refs[i], 6) for i in shown],
        "zmp_ref_m": [rounded(plan.zmp_at(s.time_s), 6) for s in kept],
        "zmp_command_m": [
            None if s.zmp_command_m is None else rounded(s.zmp_command_m, 6)
            for s in kept
        ],
        "capture_point_m": [
            rounded(s.com_m[:2] + s.com_velocity_m_s[:2] / plan.omega_1_s, 6)
            for s in kept
        ],
        "support_margin_m": [
            finite(footprint_margin_m(watch, s.positions_m, s.com_m), 6) for s in kept
        ],
        "foot_normal_force_n": [
            rounded(watch.on_foot @ s.forces_n[:, 2], 3) for s in kept
        ],
        "foot_height_m": [
            [round(float(s.positions_m[on, 2].min()), 6) for on in watch.on_foot]
            for s in kept
        ],
        "swing_foot": [s.swing_foot for s in kept],
        "slip_m": [round(s.slip_m, 6) for s in kept],
        "torque_utilisation": [round(utils[i], 4) for i in shown],
    }
    peak_com_err = max(
        math.hypot(s.com_m[0] - ref[0], s.com_m[1] - ref[1])
        for s, ref in zip(log, com_refs, strict=True)
    )
    frames.append((round((k + 1) * dt_s, 4), final_q.copy()))
    centres0 = _foot_centres(points, pos0, feet)
    centres1 = _foot_centres(points, log[-1].positions_m, feet)
    advance = float(np.mean([centres1[f][0] - centres0[f][0] for f in feet]))
    landings = tracker.landings
    completed = len(landings)
    walking_s = (
        plan.steps[completed - 1].touchdown_s - plan.steps[0].liftoff_s
        if completed
        else 0.0
    )
    return {
        "controller": "walk",
        "plant": plant.name,
        "walked": fell is None
        and tracker.stopped is None
        and completed == len(plan.steps),
        "fell": fell,
        "stopped": tracker.stopped,
        "steps_planned": len(plan.steps),
        "steps_completed": completed,
        "landings": landings,
        "distance_m": round(advance, 6),
        "mean_speed_m_s": round(advance / walking_s, 6) if walking_s > 0 else 0.0,
        "duration_s": round(min(plan.duration_s, (k + 1) * dt_s), 4),
        "steps_run": k + 1,
        "dt_s": dt_s,
        "mass_kg": round(ctrl.mass_kg, 4),
        "base_height_start_m": round(base_height0, 6),
        "final_base_position_m": [round(float(v), 6) for v in final_q[:3]],
        "final_tilt_deg": round(tilt_deg(final_q), 4),
        "peak_com_error_m": round(peak_com_err, 6),
        "peak_slip_m": round(max(s.slip_m for s in log), 6),
        "peak_foot_tilt_deg": round(max(s.foot_tilt_deg for s in log), 4),
        "peak_torque_utilisation": round(max(utils), 4),
        "qp": {
            "mean_solve_ms": round(float(np.mean(solve_ms)), 3),
            "max_solve_ms": round(float(np.max(solve_ms)), 3),
            "not_converged_steps": not_converged,
            "steps": len(solve_ms),
        },
        **(
            {}
            if part_bound is None
            else {"part_limit": part_limit_summary(part_bound, part_plans)}
        ),
        "real_time": clock.summary(),
        "wall_time_s": round(clock.wall_s, 3),
        "final_q": final_q,
        "frames_q": frames,
        "series": series,
    }


def _sole_summary(doc: Mapping[str, Any], law: SoleLaw | None) -> dict[str, Any]:
    """The sole pad a run stood on: the pad, its law and the report it came from."""
    assert law is not None
    return {
        "pad": dict(doc["pad"]),
        "patch_mm": list(doc["patch_mm"]),
        "law": dict(doc["law"]),
        "damping_n_s_per_m": round(law.damping_n_s_per_m, 6),
        "one_foot_sink_mm": doc["one_foot_sink_mm"],
        "receipt_sha256": doc["receipt_sha256"],
    }


def _walk_report(
    run: dict[str, Any], free: RobotModel, tree: KinematicTree
) -> dict[str, Any]:
    """A walk run's JSON: the final pose and the pose at each landing drawn, ``q`` left out."""
    frames = run.pop("frames_q")
    out = _report(run, free, tree)
    out["frames"] = [
        {"time_s": round(float(t), 4), "drawing": _drawing(free, tree, q)}
        for t, q in frames
    ]
    return out


@dataclass(frozen=True, slots=True)
class WalkSetup:
    """What a walk starts from: the robot with its knees bent, its floor and the plan."""

    model: RobotModel  # its base pinned, with the payload
    robot: FreeRobot
    ground: GroundContact
    sole_law: SoleLaw | None
    crouch_m: float
    q0: FloatArray
    plan: WalkPlan

    def plant(self) -> ImpulseContactPlant:
        """A new native floor with the robot on it."""
        from piginot.robotics.impulse_contact import ImpulseContactPlant

        return ImpulseContactPlant(
            self.robot.tree, self.robot.points, self.ground, sole=self.sole_law
        )

    def mujoco_plant(self, dt_s: float) -> MujocoContactPlant:
        """The same robot on MuJoCo's floor, whose contact gives way a little."""
        from piginot.robotics.humanoid_mujoco import MujocoContactPlant

        tree = self.robot.tree
        kp, kd = drive_gains(tree.n, "balance")
        return MujocoContactPlant(
            self.model,
            tree,
            self.robot.points,
            self.ground,
            dt_s=dt_s,
            drive_kp=kp,
            drive_kd=kd,
        )


def set_up_walk(
    model: RobotModel,
    *,
    feet: Sequence[str] | None = None,
    start_joint_positions: FloatArray | None = None,
    gait: GaitSpec = GaitSpec(),
    crouch_m: float | None = None,
    dt_s: float = 0.002,
    ground: GroundContact = _DEFAULT_GROUND,
    effort_limits: Sequence[float] | None = None,
    payload: Payload | None = None,
    sole: Mapping[str, Any] | None = None,
) -> WalkSetup:
    """Check the inputs of :func:`walk_run`, bend the knees and plan the walk."""
    if not (0.0 < dt_s <= 0.005):
        raise ValueError("dt_s must be in (0, 0.005] s: a walk needs a small step")
    gait.check()
    if payload is not None:
        model = payload.on(model)
    robot = free_robot(
        model,
        feet=feet,
        start_joint_positions=start_joint_positions,
        effort_limits=effort_limits,
        ground=ground,
    )
    if len(robot.feet) != 2:
        raise ValueError("a walk needs exactly two feet")
    feet2 = (robot.feet[0], robot.feet[1])
    tree, points = robot.tree, robot.points
    law = None
    if sole is not None:
        from piginot.robotics.soft_sole import sole_law

        law = sole_law(
            sole, points=points, feet=feet2, mass_kg=robot.free.total_mass_kg
        )
        # Start with the pads pressed in by the weight. Any other depth throws the robot up or
        # lets it drop, and that jolt would be the hardest one the part sees.
        weight = robot.free.total_mass_kg * GRAVITY_M_S2 / len(points)
        q_on_pads = robot.q0.copy()
        q_on_pads[2] += static_sink_m(tree, len(points), ground) - law.depth_at(weight)
        robot = replace(robot, q0=q_on_pads)
    evaluate = TreeStateEvaluator(tree, tuple((c.link, c.point_m) for c in points))
    still = np.zeros(tree.n)
    pos0 = evaluate(robot.q0, still).points_m
    hip = float(robot.q0[2] - pos0[:, 2].min())
    drop = 0.08 * hip if crouch_m is None else float(crouch_m)
    if not (0.0 <= drop <= 0.3 * hip):
        raise ValueError(
            f"crouch_m must be in [0, {0.3 * hip:.3f}] m (30% of the hip height)"
        )
    q0 = bent_knee_start(tree, points, robot.q0, drop)
    start = evaluate(q0, still)
    plan = plan_walk(
        gait,
        feet=feet2,
        points=points,
        positions_m=start.points_m,
        com_m=start.com_m,
        hip_height_m=hip - drop,
    )
    return WalkSetup(model, robot, ground, law, drop, q0, plan)


_Samples = list[tuple[float, FloatArray, FloatArray, FloatArray, FloatArray]]


class _NativeWalk(NamedTuple):
    """One walk on the native floor and what it was made with."""

    gait: GaitSpec
    setup: WalkSetup
    plant: ImpulseContactPlant
    part: PartOnRobot | None
    gate: PartStressGate | None
    samples: _Samples | None
    run: dict[str, Any]

    def survived(self) -> bool:
        return (
            self.gate is not None
            and self.run["walked"]
            and self.gate.peak_utilisation <= 1.0
        )

    def pace(self, times_longer: float) -> dict[str, Any]:
        first, last = self.setup.plan.steps[0], self.setup.plan.steps[-1]
        way = abs(self.gait.step_length_m) * (self.gait.steps - 1)
        return {
            "times_longer": times_longer,
            "single_support_s": self.gait.single_support_s,
            "double_support_s": self.gait.double_support_s,
            "speed_mm_s": round(
                MM_PER_M * way / (last.touchdown_s - first.liftoff_s), 3
            ),
            "peak_utilisation": None
            if self.gate is None
            else round(self.gate.peak_utilisation, 6),
            "completed": self.run["walked"],
        }


def _slower_for_part(
    asked: _NativeWalk, walked_with: Callable[[GaitSpec], _NativeWalk]
) -> tuple[_NativeWalk, dict[str, Any] | None]:
    """The first walk, with steps that take longer and longer, that the mounted part survives.

    ``asked`` itself when the part survives it, when the part is over its limit from the weight
    alone, or when no slower walk helps. The second value says what was tried.
    """
    if (
        asked.part is None
        or asked.gate is None
        or asked.gate.peak_utilisation <= 1.0
        or asked.run["fell"] is not None
        or asked.part.at_rest(asked.setup.q0) > 1.0
    ):
        return asked, None
    tried = [asked.pace(1.0)]
    for times in SLOWER:
        gait = asked.gait.slower(times)
        try:
            gait.check()
        except ValueError:
            break  # as slow as a gait may be
        walk = walked_with(gait)
        tried.append(walk.pace(times))
        if walk.survived():
            return walk, {"times_longer": times, "tried": tried}
    return asked, {"times_longer": None, "tried": tried}


def walk_run(
    model: RobotModel,
    *,
    feet: Sequence[str] | None = None,
    start_joint_positions: FloatArray | None = None,
    gait: GaitSpec = GaitSpec(),
    crouch_m: float | None = None,
    dt_s: float = 0.002,
    ground: GroundContact = _DEFAULT_GROUND,
    effort_limits: Sequence[float] | None = None,
    payload: Payload | None = None,
    mujoco_check: bool = False,
    gate_m: float = 0.02,
    fall: FallLimits = _DEFAULT_FALL,
    sole: Mapping[str, Any] | None = None,
    sensors: SensorSpec | None = None,
    ros2_bag_dir: Path | None = None,
    part_health: PartHealthModel | None = None,
    part_bound: PartBound | None = None,
    slow_down: bool = False,
    joint_trace: JointTrace | None = None,
    push: Push | None = None,
) -> dict[str, Any]:
    """Walk ``model`` (its base pinned, as imported) ``gait.steps`` steps on a flat floor.

    The legs first bend so the base sits ``crouch_m`` lower (default: 8% of the hip height
    above the floor; 0 keeps the start pose) with the soles flat where they stood. ``payload``
    is carried the whole walk. With ``mujoco_check`` the same walk also runs with MuJoCo as the
    plant (optional extra sim-mujoco) and the report says how far the two land apart. With
    ``part_health`` (the part mounted with ``robotics.mount_part_on_robot``), the step gate also
    watches the part's stress, and the report gains the part's peak stress, fatigue and verdict.
    With ``part_bound`` (:func:`~piginot.robotics.part_bound.build_part_bound`) the balance
    controller keeps the part's stress below its limit as well. Landings load a part more than the
    motion does and no controller plans them away, so with ``slow_down`` a walk that takes the part
    over its limit is planned again with steps that take longer (:data:`SLOWER`), and the report is
    that of the first one that the part survives.
    ``joint_trace`` (a list) receives the native walk's joint positions and torques at every step.
    ``push`` shoves a link on the way.
    """
    from piginot.robotics.humanoid_part import (
        humanoid_part_report,
        limit_acted,
        part_on_robot,
    )
    from piginot.robotics.impulse_contact import impulse_plant_info
    from piginot.robotics.robot_runs import to_display

    pinned = model
    if part_bound is not None and part_health is None:
        raise ValueError("part_bound needs part_health, the model of the same part")
    if push is not None:
        model.link(push.link)
    senses = sensors is not None or ros2_bag_dir is not None

    def walked_with(gait: GaitSpec) -> _NativeWalk:
        setup = set_up_walk(
            pinned,
            feet=feet,
            start_joint_positions=start_joint_positions,
            gait=gait,
            crouch_m=crouch_m,
            dt_s=dt_s,
            ground=ground,
            effort_limits=effort_limits,
            payload=payload,
            sole=sole,
        )
        part = (
            None
            if part_health is None
            else part_on_robot(
                pinned, setup.robot.tree, part_health, payload, bound=part_bound
            )
        )
        plant, gate = setup.plant(), None if part is None else part.gate()
        samples: _Samples | None = None if not senses and joint_trace is None else []
        run = simulate_walk(
            plant,
            setup.q0,
            setup.plan,
            effort_limits=setup.robot.effort,
            dt_s=dt_s,
            gate_m=gate_m,
            fall=fall,
            trace=samples,
            part_gate=gate,
            part_bound=part_bound,
            push=push,
        )
        return _NativeWalk(gait, setup, plant, part, gate, samples, run)

    t0 = time.perf_counter()
    native, pace = walked_with(gait), None
    if slow_down:
        native, pace = _slower_for_part(native, walked_with)
    gait, setup, plant, part, part_gate, samples, run = native
    model, robot, plan, q0 = setup.model, setup.robot, setup.plan, setup.q0
    drop, sole_law_ = setup.crouch_m, setup.sole_law
    feet2, tree, points = plan.feet, robot.tree, robot.points
    start = plant.evaluate(q0, np.zeros(tree.n))
    native_info = impulse_plant_info(plant)
    free = robot.free
    joints = model.moving_joints
    centres = _foot_centres(points, start.points_m, feet2)
    footsteps = []
    for step in plan.steps:
        lifted = centres[step.foot].copy()
        centres[step.foot] = lifted + np.array(step.displacement_m)
        footsteps.append(
            {
                "step": step.index + 1,
                "foot": step.foot,
                "liftoff_s": round(step.liftoff_s, 4),
                "touchdown_s": round(step.touchdown_s, 4),
                "from_mm": [round(MM_PER_M * float(v), 3) for v in lifted],
                "to_mm": [round(MM_PER_M * float(v), 3) for v in centres[step.foot]],
            }
        )
    doc: dict[str, Any] = {
        "schema": WALK_SCHEMA,
        "robot": model.name,
        "model_sha256": model.model_sha256,
        "feet": list(feet2),
        "contact_points": [
            {"link": c.link, "point_mm": [round(MM_PER_M * v, 4) for v in c.point_m]}
            for c in points
        ],
        "joint_names": [j.name for j in joints],
        "joint_units": ["mm" if j.kind == "prismatic" else "deg" for j in joints],
        "effort_limits": list(robot.effort_limits),
        "joint_friction": friction_summary(model),
        "crouch_mm": round(MM_PER_M * drop, 3),
        "start_joint_positions": [
            round(float(v), 6) for v in to_display(model, q0[6:])
        ],
        "gait": {
            "steps": gait.steps,
            "step_length_mm": MM_PER_M * gait.step_length_m,
            "single_support_s": gait.single_support_s,
            "double_support_s": gait.double_support_s,
            "swing_height_mm": MM_PER_M * gait.swing_height_m,
            "settle_s": gait.settle_s,
            "hold_s": gait.hold_s,
            "first_foot": plan.steps[0].foot,
        },
        "plan": {
            "footsteps": footsteps,
            "com_height_m": round(plan.com_height_m, 6),
            "duration_s": round(plan.duration_s, 4),
            "distance_mm": round(MM_PER_M * gait.step_length_m * (gait.steps - 1), 3),
            "preview_horizon_s": PREVIEW_HORIZON_S,
            "zmp_plan_max_error_mm": round(MM_PER_M * plan.zmp_tracking_max_m, 3),
        },
        "payload": None if payload is None else payload.document(),
        "push": push_doc(push),
        "dt_s": dt_s,
        "floor": {"friction_mu": ground.friction_mu, "native": native_info},
        "sole": None if sole is None else _sole_summary(sole, sole_law_),
        "safety": {
            "gate_mm": MM_PER_M * gate_m,
            "dcm_gain": DCM_GAIN,
            "support_margin_mm": MM_PER_M * SUPPORT_MARGIN_M,
            "backup": "stand on both feet where they are",
        },
        "fall_limits": {
            "min_height_fraction": fall.min_height_fraction,
            "max_tilt_deg": fall.max_tilt_deg,
            "max_slip_mm": MM_PER_M * fall.max_slip_m,
            "max_foot_tilt_deg": fall.max_foot_tilt_deg,
        },
        "initial_drawing": _drawing(free, tree, q0),
        "walk": _walk_report(run, free, tree),
    }
    if joint_trace is not None and samples is not None:
        joint_trace.extend((t, q, qd, tau) for t, q, qd, tau, _ in samples)
    if senses and samples is not None:
        doc["state_estimate"] = sense_and_estimate(
            tree,
            points,
            feet2,
            samples,
            q_start=q0,
            mass_kg=robot.free.total_mass_kg,
            imu_link=model.base_link,
            joint_names=[j.name for j in joints],
            spec=sensors or SensorSpec(),
            bag_dir=ros2_bag_dir,
            robot_name=model.name,
        )
    mujoco_gate = None if part is None else part.gate()
    if mujoco_check:
        doc["mujoco"] = _mujoco_walk(
            setup,
            doc,
            dt_s,
            gate_m,
            fall,
            mujoco_gate,
            part_bound,
            push,
        )
    if part is not None and part_gate is not None and mujoco_gate is not None:
        without = None
        if limit_acted(run):
            bare_gate = part.gate()
            bare = simulate_walk(
                setup.plant(),
                q0,
                plan,
                effort_limits=robot.effort,
                dt_s=dt_s,
                gate_m=gate_m,
                fall=fall,
                part_gate=bare_gate,
                push=push,
            )
            without = {
                "peak_utilisation": round(bare_gate.peak_utilisation, 6),
                "completed": bare["walked"],
                "steps_completed": bare["steps_completed"],
            }
        doc["part_health"] = humanoid_part_report(
            part,
            part_gate,
            run,
            q0=q0,
            dt_s=dt_s,
            what="walk",
            events=[
                (
                    f"the landing of step {n['step']}",
                    n["time_s"] - 0.02,
                    n["time_s"] + 0.05,
                )
                for n in run["landings"]
            ],
            pace=pace,
            without=without,
            other_runs={"on MuJoCo's floor": round(mujoco_gate.peak_utilisation, 6)}
            if mujoco_check
            else None,
        )
    doc["wall_time_s"] = round(time.perf_counter() - t0, 3)
    doc["scope"] = (
        "Rigid-body simulation of the robot with a free-floating base walking on a flat floor. "
        "The footsteps and the CoM path are planned before the walk (linear inverted pendulum, "
        "ZMP preview control) and tracked by a whole-body QP with capture-point feedback. The "
        "native floor solves contact impulses with a friction pyramid each step; only the "
        "listed sole points touch it, and the robot's other links do not collide with it or "
        "with each other. Joints not on a leg are held where the run says. "
        + friction_scope(model)
        + "The native plant does "
        "not enforce joint ranges; MuJoCo, when it runs, does. Numerical results of a model, not "
        "a validation of the real robot's gait."
    )
    doc["receipt_sha256"] = _sha(doc)
    return doc


def _mujoco_walk(
    setup: WalkSetup,
    doc: dict[str, Any],
    dt_s: float,
    gate_m: float,
    fall: FallLimits,
    part_gate: PartStressGate | None,
    part_bound: PartBound | None,
    push: Push | None,
) -> dict[str, Any]:
    """The same walk with MuJoCo as the plant, and how far it lands from the native one."""
    from piginot.robotics.humanoid_mujoco import plant_info

    tree = setup.robot.tree
    plant = setup.mujoco_plant(dt_s)
    run = simulate_walk(
        plant,
        setup.q0,
        setup.plan,
        effort_limits=setup.robot.effort,
        dt_s=dt_s,
        gate_m=gate_m,
        fall=fall,
        part_gate=part_gate,
        part_bound=part_bound,
        push=push,
    )
    native = doc["walk"]
    a = np.asarray(native["series"]["base_position_m"], dtype=np.float64)
    b = np.asarray(run["series"]["base_position_m"], dtype=np.float64)
    k = min(a.shape[0], b.shape[0])
    gap = np.linalg.norm(a[:k] - b[:k], axis=1) * MM_PER_M if k else np.zeros(1)
    out = _walk_report(run, tree.model, tree)
    out["plant_info"] = plant_info(plant)
    if doc.get("sole") is not None:
        out["plant_info"]["sole"] = "not modelled: MuJoCo's own soft contact"
    out["comparison"] = {
        "same_verdict": bool(native["walked"] == run["walked"]),
        "same_steps": bool(native["steps_completed"] == run["steps_completed"]),
        "distance_gap_mm": round(
            abs(float(native["distance_m"]) - float(run["distance_m"])) * MM_PER_M, 3
        ),
        "max_base_gap_mm": round(float(gap.max()), 4),
        "final_base_gap_mm": round(float(gap[-1]), 4),
        "compared_samples": int(k),
    }
    return out


__all__ = (
    "WALK_SCHEMA",
    "Footstep",
    "GaitSpec",
    "Payload",
    "WalkPlan",
    "WalkSetup",
    "WalkTracker",
    "bent_knee_start",
    "plan_walk",
    "set_up_walk",
    "simulate_walk",
    "walk_run",
)
