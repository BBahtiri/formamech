"""Standing balance for a humanoid: a whole-body QP that keeps the centre of mass over the feet.

Each control step solves one small convex QP (:mod:`piginot.robotics.dense_qp`) for the joint
accelerations ``qdd`` and the floor forces ``f`` at the foot contact points:

* the base rows of the equations of motion hold exactly, ``M_b qdd + h_b = J_b^T f`` (the base has
  no motor, so only the floor can move it);
* the motor torques ``tau = M_a qdd + h_a - J_a^T f`` stay inside each joint's effort limit;
* each contact force stays inside a friction pyramid ``|f_x|, |f_y| <= mu / sqrt(2) f_z`` (the
  inner pyramid, so the true cone holds) with ``f_z >= 0``; points off the floor carry nothing;
* the stress in a part mounted on the robot stays below its limit, if the controller is given one
  (:mod:`piginot.robotics.part_bound`). Only this may give way, at a high price.

The objective is a weighted sum of tasks: the centre of mass follows a PD toward a point over the
middle of the feet, the base keeps upright, the feet stay still, the joints keep a posture, and
the forces stay near an even share of the weight. The ``dJ qd`` terms of the tasks are left out:
at standing speeds they are small next to the PD terms, and the run reports what actually happened
in the plant, not what the QP planned. The torques ``tau`` go to the plant; the contact forces the
plant puts on the feet come from its own floor model, so the QP is checked against the plant every
step rather than trusted.

A "stiff hold" (every joint held at its start angle by a stiff PD, the way a robot without a
balance controller stands) runs beside it as the baseline, so the user sees what the controller
buys. A run reports a fall the moment the base drops, tilts or a foot slides past
:class:`~piginot.robotics.floating_base.FallLimits`.

These are numerical results of a rigid-body model on a compliant floor model. They are not a
validation of the real robot's balance.
"""

from __future__ import annotations

import gc
import math
import sys
import time
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Literal, NamedTuple, Protocol

import numpy as np
import torch
from numpy.typing import NDArray

from piginot.robotics.compiled import COMPILED, compiled
from piginot.robotics.dense_qp import solve_qp
from piginot.robotics.floating_base import (
    FREE_BASE_JOINTS,
    GROUND_LINK,
    ContactPoint,
    ContactState,
    Drive,
    FallLimits,
    GroundContact,
    NativeContactPlant,
    foot_contact_points,
    free_base_model,
    guess_feet,
    settle_height,
    tilt_deg,
)
from piginot.robotics.joint_friction import (
    FrictionCompensator,
    friction_scope,
    friction_summary,
)
from piginot.robotics.part_bound import (
    PLANES,
    ROWS,
    SECOND_SOLVE,
    SLACK_CURVATURE,
    SLACK_PRICE,
    PartBound,
    PartRows,
)
from piginot.robotics.rigid_body import (
    DTYPE,
    STANDARD_GRAVITY_M_S2,
    KinematicTree,
    Tensor,
)
from piginot.robotics.robot_model import RobotModel
from piginot.robotics.tree_state import TreeState, TreeStateEvaluator

if TYPE_CHECKING:
    from piginot.robotics.part_health import PartHealthModel, PartStressGate

FloatArray = NDArray[np.float64]
JointTrace = list[tuple[float, FloatArray, FloatArray, FloatArray]]
"""Time (s), coordinates, rates and drive torques (SI) of every step of a run, the free base's six
first in each."""

CONTACT_GAP_M: Final = 2.0e-3
"""A point higher than this above the floor is off the floor: no planned force, not in the polygon."""

Controller = Literal["balance", "stiff_hold"]
_DEFAULT_FALL: Final = FallLimits()
_DEFAULT_GROUND: Final = GroundContact()


@dataclass(frozen=True, slots=True)
class BalanceGains:
    """Task gains (PD stiffness in 1/s^2, damping in 1/s) and weights of the balance QP."""

    com_kp: float = 100.0
    com_kd: float = 20.0
    com_weight: float = 10.0
    base_kp: float = 200.0
    base_kd: float = 28.0
    base_weight: float = 10.0
    yaw_weight: float = 1.0
    feet_kp: float = 200.0
    feet_kd: float = 28.0
    feet_weight: float = 1.0e4
    posture_kp: float = 50.0
    posture_kd: float = 14.0
    posture_weight: float = 0.1
    force_weight: float = 1.0e-3
    # Weight on the internal forces: the part of the floor forces that cancels out in their sum
    # and moment, so no other task sees it. Left open, a push makes the load swing from foot to
    # foot until one lifts. A walk carries its load on one foot at a time and leaves this at zero.
    internal_force_weight: float = 3.0
    accel_weight: float = 1.0e-6
    # Hold each loaded contact point to its PD acceleration as a constraint (within this band,
    # m/s^2) instead of only as a weighted task; None keeps it a task. Walking uses it so the
    # forces the QP plans are ones the floor can give without the stance foot sliding.
    contact_band_m_s2: float | None = None
    # Include the dJ/dt qd terms of the CoM and contact-point tasks. Standing leaves them out;
    # walking, with the swing leg moving fast, needs them.
    velocity_terms: bool = False
    # The most Newton steps of one QP, so that a step's work has an end. Nearly all need 1; a push,
    # a slip or a sudden stop has needed up to 25. A step that stops here uses the last iterate and
    # is counted; walks stopped after 2 land in the same places.
    qp_max_iter: int = 30


@dataclass(frozen=True, slots=True)
class BalanceStep:
    """What the controller asked for in one step."""

    tau: FloatArray  # (n,) generalized forces, zero on the base coordinates
    qdd: FloatArray  # (n,) planned accelerations
    planned_forces_n: FloatArray  # (P, 3)
    converged: bool
    iterations: int
    solve_ms: float
    part: PartPlan | None = (
        None  # what it means for the part the controller looks after
    )


@dataclass(frozen=True, slots=True)
class PartPlan:
    """The stress that a step's motion puts in the mounted part, as shares of its limit."""

    share: float  # in the most loaded node
    allowed: float  # what the controller keeps it below
    over: float  # by how much that had to give way
    held_back: bool  # whether the limit changed the motion


def part_limit_summary(bound: PartBound, plans: Sequence[PartPlan]) -> dict[str, Any]:
    """What the part's limit did in a run whose steps planned ``plans``, shares of steps last."""
    steps = max(len(plans), 1)
    return {
        "limit_mpa": round(bound.limit_mpa, 6),
        "held_mpa": round(bound.held_mpa, 6),
        "held_utilisation": round(bound.held_mpa / bound.limit_mpa, 6),
        "margin_share": bound.margin_share,
        "nodes_in_controller": len(bound.nodes_mm),
        "planned_peak_utilisation": round(
            max((p.share for p in plans), default=0.0), 6
        ),
        "largest_allowed_utilisation": round(
            max((p.allowed for p in plans), default=0.0), 6
        ),
        "held_back_share": round(sum(p.held_back for p in plans) / steps, 6),
        "gave_way_share": round(sum(p.over > SECOND_SOLVE for p in plans) / steps, 6),
        "largest_excess": round(max((p.over for p in plans), default=0.0), 6),
    }


@dataclass(frozen=True, slots=True)
class MotionReference:
    """Where the balance QP should take the robot this step (world frame, m, m/s, m/s^2).

    Standing holds the CoM over the feet and the contact points still; walking moves both. Each
    task is a PD toward the reference plus its acceleration as a feed-forward term. ``support``
    says which contact points may carry floor force this step: a swing foot carries none even
    while it still touches the floor at lift-off.
    """

    com_m: FloatArray  # (3,)
    com_velocity_m_s: FloatArray  # (3,)
    com_acceleration_m_s2: FloatArray  # (3,)
    points_m: FloatArray  # (3P,) contact point positions, point after point
    points_velocity_m_s: FloatArray  # (3P,)
    points_acceleration_m_s2: FloatArray  # (3P,)
    support: NDArray[np.bool_]  # (P,)
    # Fraction (0 to 1) of the usual normal-force bound each point may take: a foot that has
    # just landed is loaded gradually, and one about to lift is unloaded first.
    force_cap: FloatArray | None = None
    # Heading the base turns to (rad, world yaw); None keeps the start heading. Walking points
    # it where the feet point, so the base does not twist against the soles' friction.
    base_yaw_rad: float | None = None


def com_and_jacobian(tree: KinematicTree, q: Tensor) -> tuple[Tensor, Tensor, float]:
    """World centre of mass ``(3,)``, its Jacobian ``(3, n)`` and the total moving mass (kg)."""
    spec: list[tuple[str, tuple[float, float, float]]] = []
    masses: list[float] = []
    for k, inertial in enumerate(tree.body_inertia):
        if inertial.mass_kg > 0.0:
            c = inertial.com_m
            spec.append((tree.body_names[k], (float(c[0]), float(c[1]), float(c[2]))))
            masses.append(float(inertial.mass_kg))
    pos, jac = tree.points_jacobian(q[None, :], tuple(spec))
    w = torch.tensor(masses, dtype=DTYPE)
    total = float(w.sum())
    com = (w[:, None] * pos[0]).sum(0) / total
    jcom = (w[:, None, None] * jac[0]).sum(0) / total
    return com, jcom, total


def support_margin_m(points_xy: FloatArray, com_xy: FloatArray) -> float:
    """Signed distance (m) of the CoM's ground projection inside the support polygon (negative = outside).

    ``-inf`` when no point touches the floor.
    """
    # Plain floats: a run asks this a few times per step for a handful of points.
    hull = _hull(points_xy.tolist())
    if not hull:
        return -math.inf
    x, y = float(com_xy[0]), float(com_xy[1])
    if len(hull) < 3:
        # The feet touch along a line (both on their toes) or at a point: the CoM cannot be
        # inside, so the margin is minus its distance to that line segment or point.
        (ax, ay), (bx, by) = hull[0], hull[-1]
        ex, ey = bx - ax, by - ay
        denom = ex * ex + ey * ey
        t = 0.0
        if denom > 0.0:
            t = min(1.0, max(0.0, ((x - ax) * ex + (y - ay) * ey) / denom))
        return -math.hypot(x - (ax + t * ex), y - (ay + t * ey))
    best = math.inf
    (ax, ay) = hull[-1]
    for bx, by in hull:
        ex, ey = bx - ax, by - ay
        # Counter-clockwise hull: the inside is to the left of each edge.
        best = min(best, (ex * (y - ay) - ey * (x - ax)) / math.hypot(ex, ey))
        ax, ay = bx, by
    return best


def _convex_hull(points: FloatArray) -> FloatArray:
    """Counter-clockwise convex hull (monotone chain) of 2-D points."""
    return np.asarray(_hull(points.tolist()), dtype=np.float64).reshape(-1, 2)


def _hull(points: Sequence[Sequence[float]]) -> list[tuple[float, float]]:
    pts = sorted({(round(p[0], 9), round(p[1], 9)) for p in points})
    if len(pts) < 3:
        return pts

    def chain(ordered: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
        out: list[tuple[float, float]] = []
        for x, y in ordered:
            while len(out) >= 2:
                (ox, oy), (ax, ay) = out[-2], out[-1]
                if (ax - ox) * (y - oy) - (ay - oy) * (x - ox) > 0.0:
                    break
                out.pop()
            out.append((x, y))
        return out[:-1]

    return chain(pts) + chain(reversed(pts))


@compiled
def _internal_forces(
    points_m: FloatArray, com_m: FloatArray, on_floor: NDArray[np.bool_]
) -> FloatArray:
    """Projector ``(3P, 3P)`` onto the forces on the loaded points that cancel out."""
    p = on_floor.size
    # Moments about the CoM, over a length that makes them comparable with the forces. A point
    # that carries nothing keeps its column at zero, and its row and column of the result too.
    held = on_floor.astype(np.float64)
    arm = (points_m - com_m) / 0.1 * held.reshape(-1, 1)
    x, y, z = arm[:, 0], arm[:, 1], arm[:, 2]
    # Sum and moment of the forces, a column per point and axis.
    wrench = np.zeros((6, p, 3))
    wrench[0, :, 0] = held
    wrench[1, :, 1] = held
    wrench[2, :, 2] = held
    wrench[3, :, 1] = -z
    wrench[3, :, 2] = y
    wrench[4, :, 0] = z
    wrench[4, :, 2] = -x
    wrench[5, :, 0] = -y
    wrench[5, :, 1] = x
    flat = wrench.reshape(6, 3 * p)
    # Points on one line cannot make a moment about it: the small term keeps the solve regular.
    gram = flat @ flat.T + 1.0e-6 * np.eye(6)
    return np.diag(np.repeat(held, 3)) - flat.T @ np.linalg.solve(gram, flat)


@compiled
def _problem(
    mass: FloatArray,
    h: FloatArray,
    jc: FloatArray,
    jcom: FloatArray,
    a_com: FloatArray,
    a_feet: FloatArray,
    a_joints: FloatArray,
    com_weight: float,
    feet_weight: float,
    internal: FloatArray,
    diagonal: FloatArray,
    force_pull: FloatArray,
    rows: FloatArray,
    lo: FloatArray,
    hi: FloatArray,
    effort: FloatArray,
    scale: float,
) -> tuple[FloatArray, FloatArray]:
    """One step's QP over the accelerations and the floor forces over ``scale``: ``(hess, lin)``.

    ``a_com``, ``a_feet`` and ``a_joints`` (times its weights) are what the tasks ask for,
    ``internal`` the extra Hessian of the floor forces. The first ``n`` rows and bounds are filled
    in place.
    """
    n = h.size
    jcom_t, jc_t = jcom.T.copy(), jc.T.copy()
    hess = diagonal.copy()
    hess[:n, :n] += 2.0 * (com_weight * (jcom_t @ jcom) + feet_weight * (jc_t @ jc))
    hess[n:, n:] += internal
    pull = com_weight * (jcom_t @ a_com) + feet_weight * (jc_t @ a_feet) + a_joints
    # The equations of motion, M qdd - J^T f = tau - h: no motor on the base, and each motor
    # inside its effort limit.
    rows[:n, :n] = mass
    rows[:n, n:] = -scale * jc_t
    lo[:n] = -effort - h
    hi[:n] = effort - h
    lo[:6] = -h[:6]
    hi[:6] = -h[:6]
    return hess, np.concatenate((-2.0 * pull, force_pull))


class BalanceController:
    """The whole-body balance QP for a free-base robot standing on contact points."""

    def __init__(
        self,
        tree: KinematicTree,
        points: Sequence[ContactPoint],
        *,
        friction_mu: float,
        effort_limits: FloatArray,
        q_posture: FloatArray,
        com_target_m: FloatArray,
        gains: BalanceGains = BalanceGains(),
        part: PartBound | None = None,
    ) -> None:
        self.tree = tree
        self.points = tuple(points)
        self.mu = float(friction_mu)
        self.gains = gains
        self.n = tree.n
        self.p = len(self.points)
        self.effort = np.array(effort_limits, dtype=np.float64)
        self.q_posture = np.array(q_posture, dtype=np.float64)
        self.com_target = np.array(com_target_m, dtype=np.float64)
        self.mass_kg = sum(float(b.mass_kg) for b in tree.body_inertia)
        self.weight_n = self.mass_kg * abs(STANDARD_GRAVITY_M_S2[2])
        self.anchor: FloatArray | None = (
            None  # where the contact points should stay (world, m)
        )
        # Overcomes the joints' dry friction, on a robot that has any.
        self.friction = (
            FrictionCompensator(tree.friction.numpy()) if tree.has_friction else None
        )
        self._damping = tree.damping.numpy()
        self._force_scale = self.weight_n / self.p
        self._set_up()
        # The mounted part's rows, on a robot that is to keep it below its stress limit.
        self.part = None if part is None else PartRows(part, tree)
        extra = (0, 0) if part is None else (1, ROWS)
        # The last step's solution, which the next one starts from.
        self._last: tuple[FloatArray, FloatArray] = (
            np.zeros(self.n + 3 * self.p + extra[0]),
            np.zeros(self._lo.size + extra[1]),
        )

    def _set_up(self) -> None:
        """The parts of the QP that stay the same from step to step."""
        g, n, p = self.gains, self.n, self.p
        # Diagonal task weights: the base's yaw, pitch and roll, the joints' posture, a little on
        # every acceleration and on every floor force.
        weight = np.zeros(n + 3 * p)
        weight[3:6] = (g.yaw_weight, g.base_weight, g.base_weight)
        weight[6:n] = g.posture_weight
        self._task_weight = weight[:n].copy()
        weight[:n] += g.accel_weight
        weight[n:] = g.force_weight
        self._diagonal = np.diag(2.0 * weight)
        self._force_pull = np.tile([0.0, 0.0, -2.0 * g.force_weight], p)
        # Rows: the equations of motion (base, then motors), five per point for the friction
        # pyramid and the normal bound, and the optional band on the loaded points.
        band = 0 if g.contact_band_m_s2 is None else 3 * p
        self._rows = np.zeros((n + 5 * p + band, n + 3 * p))
        mu = self.mu / math.sqrt(2.0)
        pyramid = np.array(
            [[1, 0, -mu], [1, 0, mu], [0, 1, -mu], [0, 1, mu], [0, 0, 1]],
            dtype=np.float64,
        )
        self._rows[n : n + 5 * p, n:] = np.kron(np.eye(p), pyramid)
        self._lo = np.concatenate(
            [np.zeros(n), np.tile([-np.inf, 0.0, -np.inf, 0.0, 0.0], p), np.zeros(band)]
        )
        self._hi = np.concatenate(
            [np.zeros(n), np.tile([0.0, np.inf, 0.0, np.inf, 0.0], p), np.zeros(band)]
        )
        self._no_internal = np.zeros((3 * p, 3 * p))

    def _tasks(
        self, state: TreeState, ref: MotionReference
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """The accelerations the tasks ask for: CoM, contact points and weighted joints."""
        g, q, qd = self.gains, state.q, state.qd
        a_com = (
            ref.com_acceleration_m_s2
            + g.com_kp * (ref.com_m - state.com_m)
            + g.com_kd * (ref.com_velocity_m_s - state.com_velocity_m_s)
        )
        a_feet = (
            ref.points_acceleration_m_s2
            + g.feet_kp * (ref.points_m - state.points_m.ravel())
            + g.feet_kd * (ref.points_velocity_m_s - state.points_velocity_m_s.ravel())
        )
        if g.velocity_terms:
            a_com = a_com - state.com_drift_m_s2
            a_feet = a_feet - state.points_drift_m_s2
        wanted = g.posture_kp * (self.q_posture - q) - g.posture_kd * qd
        wanted[:3] = 0.0
        wanted[3:6] = g.base_kp * (self.q_posture[3:6] - q[3:6]) - g.base_kd * qd[3:6]
        if ref.base_yaw_rad is not None:
            wanted[3] += g.base_kp * (ref.base_yaw_rad - self.q_posture[3])
        return a_com, a_feet, self._task_weight * wanted

    def _bound_points(
        self,
        state: TreeState,
        on_floor: NDArray[np.bool_],
        force_cap: FloatArray | None,
    ) -> None:
        """Fill the rows of the contact points: how hard each may push, and the band."""
        n, p, g = self.n, self.p, self.gains
        # In scaled units; nothing while a point is off the floor.
        cap = (
            np.ones(p)
            if force_cap is None
            else np.minimum(np.maximum(force_cap, 0.0), 1.0)
        )
        most = 3.0 * self.weight_n / self._force_scale
        self._hi[n + 4 : n + 5 * p : 5] = np.where(on_floor, most * cap, 0.0)
        if g.contact_band_m_s2 is None:
            return
        # A row for every point, free for those not loaded, so the problem keeps its shape
        # from step to step and the solver's warm start carries over.
        # The constraint is the velocity part only, -dJ qd - kd v: a rigid sole's points
        # agree on it, so the rows stay consistent; the position part stays in the task.
        loaded = np.repeat(on_floor & (cap >= 0.999), 3)
        hold = -g.feet_kd * state.points_velocity_m_s.ravel()
        if g.velocity_terms:
            hold = hold - state.points_drift_m_s2
        band = g.contact_band_m_s2
        self._rows[n + 5 * p :, :n] = state.points_jacobian
        self._lo[n + 5 * p :] = np.where(loaded, hold - band, -np.inf)
        self._hi[n + 5 * p :] = np.where(loaded, hold + band, np.inf)

    def step(
        self,
        state: TreeState,
        *,
        reference: MotionReference | None = None,
        dt_s: float | None = None,
    ) -> BalanceStep:
        """The torques for this step, from the plant's own evaluation of the robot's state.

        Without a ``reference`` the controller stands: the CoM goes to ``com_target_m`` and the
        contact points stay where they were at the first step. On a robot with joint friction the
        torques also overcome it, within the effort limits, in the direction the controller means
        to move each joint: its planned accelerations summed over the last steps of ``dt_s`` (the
        measured velocity without ``dt_s``). A joint that sticks has no measured velocity to go by.
        """
        t0 = time.perf_counter()
        n, pc = self.n, self.p
        h = state.bias + self._damping * state.qd
        if self.friction is not None:
            h = h + self.friction.torque(state.qd)
        ref = self._stand(state) if reference is None else reference
        on_floor = (state.points_m[:, 2] <= CONTACT_GAP_M) & ref.support
        self._bound_points(state, on_floor, ref.force_cap)
        a_com, a_feet, a_joints = self._tasks(state, ref)
        g = self.gains
        internal: FloatArray = self._no_internal
        if g.internal_force_weight > 0.0 and on_floor.any():
            internal = (2.0 * g.internal_force_weight) * _internal_forces(
                state.points_m, state.com_m, on_floor
            )
        hess, lin = _problem(
            state.mass_matrix,
            h,
            state.points_jacobian,
            state.com_jacobian,
            a_com,
            a_feet,
            a_joints,
            g.com_weight,
            g.feet_weight,
            internal,
            self._diagonal,
            self._force_pull,
            self._rows,
            self._lo,
            self._hi,
            self.effort,
            self._force_scale,
        )
        part = None
        if self.part is None:
            converged, iterations = self._solve(
                hess, lin, self._rows, self._lo, self._hi
            )
        else:
            converged, iterations, part = self._solve_with_part(
                self.part, state, hess, lin
            )
        x = self._last[0]
        qdd, forces = x[:n].copy(), self._force_scale * x[n : n + 3 * pc]
        tau = state.mass_matrix @ qdd + h - state.points_jacobian.T @ forces
        tau[:6] = 0.0
        tau[6:] = np.minimum(np.maximum(tau[6:], -self.effort[6:]), self.effort[6:])
        if self.friction is not None and dt_s is not None:
            self.friction.plan(state.qd, dt_s * qdd, dt_s)
        return BalanceStep(
            tau=tau,
            qdd=qdd,
            planned_forces_n=forces.reshape(pc, 3),
            converged=converged,
            iterations=iterations,
            solve_ms=1000.0 * (time.perf_counter() - t0),
            part=part,
        )

    def _solve(
        self,
        hess: FloatArray,
        lin: FloatArray,
        rows: FloatArray,
        lo: FloatArray,
        hi: FloatArray,
        spent: int = 0,
    ) -> tuple[bool, int]:
        """Solve the QP from the last solution, into it; ``spent`` Newton steps are gone already."""
        x, y, converged, iterations, _, _ = solve_qp(
            hess,
            lin,
            rows,
            lo,
            hi,
            *self._last,
            1.0e-6,
            1.0e-9,
            self.gains.qp_max_iter - spent,
        )
        self._last = (x, y)
        return converged, iterations

    def _solve_with_part(
        self, part: PartRows, state: TreeState, hess: FloatArray, lin: FloatArray
    ) -> tuple[bool, int, PartPlan]:
        """The same QP with the mounted part's stress below what it may take.

        One more unknown, the slack, is how far over that it goes, as a share of the part's limit.
        """
        n, size, first = self.n, lin.size, self._lo.size
        full = np.zeros((size + 1, size + 1))
        full[:size, :size] = hess
        full[size, size] = SLACK_CURVATURE
        rows = np.zeros((first + ROWS, size + 1))
        rows[:first, :size] = self._rows
        rows[first + ROWS - 1, size] = 1.0
        lo = np.concatenate((self._lo, np.full(ROWS - 1, -np.inf), np.zeros(1)))
        hi = np.concatenate((self._hi, np.full(ROWS, np.inf)))
        pull = np.concatenate((lin, np.array([SLACK_PRICE])))
        now = part.now(state)
        converged, spent = False, 0
        stress = part.stress(now, self._last[0][:n])
        for planes in (first, first + PLANES):
            # Where the last solution would load the part most, and in which direction.
            rows[planes : planes + PLANES, :n], hi[planes : planes + PLANES] = (
                part.planes(now, stress)
            )
            rows[planes : planes + PLANES, size] = -1.0
            converged, iterations = self._solve(full, pull, rows, lo, hi, spent)
            spent += iterations
            x, y = self._last
            stress = part.stress(now, x[:n])
            share, over = part.largest(stress), max(float(x[size]), 0.0)
            if share <= now.allowed + over + SECOND_SOLVE or not converged:
                break
        pushed = float(y[first : first + ROWS - 1].max())
        return (
            converged,
            spent,
            PartPlan(
                share=share,
                allowed=now.allowed,
                over=over,
                held_back=pushed > 1.0e-6 * SLACK_PRICE,
            ),
        )

    def warm_up(self, state: TreeState) -> None:
        """Run a step and forget it, so that the first one of a run is as quick as the others.

        It loads what a step needs, compiled code above all, which takes seconds the first time.
        """
        anchor, last, friction = self.anchor, self._last, self.friction
        self.friction = None
        self.step(state)
        _internal_forces(state.points_m, state.com_m, np.ones(self.p, dtype=bool))
        self.anchor, self._last, self.friction = anchor, last, friction

    def _stand(self, state: TreeState) -> MotionReference:
        """Stand: the CoM over its target and the contact points where they were at first."""
        if self.anchor is None:
            self.anchor = state.points_m.ravel().copy()
        still, still_points = np.zeros(3), np.zeros(3 * self.p)
        return MotionReference(
            com_m=self.com_target,
            com_velocity_m_s=still,
            com_acceleration_m_s2=still,
            points_m=self.anchor,
            points_velocity_m_s=still_points,
            points_acceleration_m_s2=still_points,
            support=np.ones(self.p, dtype=bool),
        )


@dataclass(frozen=True, slots=True)
class Push:
    """A horizontal push on a link: force (N, world) at a point of the link, for a time window."""

    link: str
    force_n: tuple[float, float, float]
    start_s: float
    duration_s: float
    point_m: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def active(self, t: float) -> bool:
        return self.start_s <= t < self.start_s + self.duration_s


SETTLE_S: Final = 0.2
"""Until the simulated robot stands still on the springs of its floor."""


def push_doc(push: Push | None) -> dict[str, Any] | None:
    """A push as the reports of a stand and a walk say it."""
    if push is None:
        return None
    return {
        "link": push.link,
        "force_n": list(push.force_n),
        "point_mm": [MM_PER_M * v for v in push.point_m],
        "start_s": push.start_s,
        "duration_s": push.duration_s,
        "impulse_n_s": round(float(np.linalg.norm(push.force_n)) * push.duration_s, 6),
    }


HOLD_KP: Final = 300.0
HOLD_KD: Final = 10.0
DRIVE_KD: Final = 5.0


def drive_gains(
    n: int,
    controller: Controller,
    *,
    hold_kp: float = HOLD_KP,
    hold_kd: float = HOLD_KD,
    drive_kd: float = DRIVE_KD,
) -> tuple[FloatArray, FloatArray]:
    """Drive gains ``(kp, kd)`` per coordinate (zero on the six base coordinates).

    The stiff hold is a position PD at every joint (N m/rad, N m s/rad). Under the balance
    controller the drives only damp toward the velocity the QP planned for the end of the step.
    """
    kp = np.zeros(n)
    kd = np.zeros(n)
    if controller == "stiff_hold":
        kp[6:] = hold_kp
        kd[6:] = hold_kd
    else:
        kd[6:] = drive_kd
    return kp, kd


class StandPlant(Protocol):
    """What a stand run needs from a plant: the native floor or MuJoCo's."""

    @property
    def name(self) -> str: ...

    tree: KinematicTree
    points: tuple[ContactPoint, ...]
    ground: GroundContact

    @property
    def evaluate(self) -> TreeStateEvaluator: ...

    def warm_up(self, state: TreeState, dt_s: float) -> None: ...

    def step(
        self,
        state: TreeState,
        tau: FloatArray,
        dt_s: float,
        *,
        external: FloatArray | None = None,
        drive: Drive | None = None,
        drive_velocity: FloatArray | None = None,
    ) -> tuple[FloatArray, FloatArray, ContactState]: ...


class FeetWatch:
    """How the feet lie and what they carry, read from a :class:`TreeState`."""

    def __init__(
        self,
        tree: KinematicTree,
        points: Sequence[ContactPoint],
        feet: Sequence[str],
        start: TreeState,
    ) -> None:
        self.feet = tuple(feet)
        frames = [tree.frames[f] for f in self.feet]
        self._body = np.array([f.body for f in frames], dtype=np.intp)
        self._offset = np.array([f.offset.r for f in frames], dtype=np.float64)
        # Which contact points sit on which foot, (feet, points).
        self.on_foot = np.array([[c.link == f for c in points] for f in self.feet])
        first = self.rotations(start)
        self._up = first[:, 2, :].copy()
        self._yaw = np.arctan2(first[:, 1, 0], first[:, 0, 0])

    def rotations(self, state: TreeState) -> FloatArray:
        """World rotation of each foot link, ``(feet, 3, 3)``."""
        return np.asarray(state.body_rotation[self._body] @ self._offset)

    def tilt_deg(self, state: TreeState) -> float:
        """Largest angle between a sole's "up" direction at the start and the world's up."""
        cos = (self.rotations(state)[:, 2, :] * self._up).sum(1)
        return math.degrees(math.acos(min(1.0, max(-1.0, float(cos.min())))))

    def heading_rad(self, state: TreeState) -> float:
        """How far the feet have turned from the start, on average."""
        r = self.rotations(state)
        return float((np.arctan2(r[:, 1, 0], r[:, 0, 0]) - self._yaw).mean())

    def footprint(self, positions_m: FloatArray) -> NDArray[np.bool_]:
        """The points of every sole that touches the floor with at least one of them.

        So a sole rocking a millimetre or two onto its toes does not shrink its polygon to a line.
        """
        touching = positions_m[:, 2] <= CONTACT_GAP_M
        down = np.asarray((self.on_foot & touching).any(axis=1))
        return np.asarray((self.on_foot & down[:, None]).any(axis=0))


@contextmanager
def steady_steps() -> Iterator[None]:
    """Keep Python's garbage collector out of a run's steps.

    A full collection walks every object of every loaded module, about 100 ms or 50 steps' worth.
    A run's steps leave no reference cycles behind, so nothing piles up while it is off.
    """
    was_on = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if was_on:
            gc.enable()


class StepClock:
    """How long the steps of a run took to compute, against the time they simulate."""

    def __init__(self, dt_s: float, *, began: float | None = None) -> None:
        """``began`` is the ``time.perf_counter()`` at which the run started to get ready."""
        self.dt_s = dt_s
        self._ms: list[float] = []
        # The time this thread computed for: less than the time that passed when the computer
        # paused it for something else. Windows counts it in steps far longer than one of ours.
        self._own_ms: list[float] | None = None if sys.platform == "win32" else []
        self._last, self._own_last = time.perf_counter(), time.thread_time()
        self.warm_up_s = 0.0 if began is None else self._last - began

    def tick(self) -> None:
        """One step is done, its record included."""
        now, own = time.perf_counter(), time.thread_time()
        self._ms.append(1000.0 * (now - self._last))
        if self._own_ms is not None:
            self._own_ms.append(1000.0 * (own - self._own_last))
        self._last, self._own_last = now, own

    @property
    def wall_s(self) -> float:
        return sum(self._ms) / 1000.0

    def summary(self) -> dict[str, Any]:
        """The run's speed: ``factor`` is simulated time over computing time (1 = real time).

        ``late_steps`` took longer than they simulate. ``paused_steps`` are those of them whose own
        computing would have fitted: the computer paused the run (None where it cannot tell).
        ``warm_up_s`` passed before the first step, most of it the first time on a computer, when
        the step is compiled.
        """
        ms = np.array(self._ms)
        budget = 1000.0 * self.dt_s
        late = ms > budget
        return {
            "factor": round(budget * ms.size / float(ms.sum()), 3),
            "step_budget_ms": round(budget, 6),
            "mean_step_ms": round(float(ms.mean()), 3),
            "p99_step_ms": round(float(np.percentile(ms, 99.0)), 3),
            "max_step_ms": round(float(ms.max()), 3),
            "late_steps": int(late.sum()),
            "paused_steps": (
                None
                if self._own_ms is None
                else int((late & (np.array(self._own_ms) <= budget)).sum())
            ),
            "compiled": COMPILED,
            "warm_up_s": round(self.warm_up_s, 2),
        }


RUNAWAY_SPEED: Final = 1.0e6
"""A joint faster than this (rad/s or m/s) means that the simulation broke down, not the robot."""


def broke_down(qd: FloatArray, time_s: float, *, first: bool) -> dict[str, Any] | None:
    """What ended a run whose numbers ran away in this step, or None while they are sound.

    The step is not kept: a run ends at the last one that means something. If there is none,
    the inputs are at fault and a ``ValueError`` says so.
    """
    if bool(np.all(np.abs(qd) < RUNAWAY_SPEED)):  # false for NaN too
        return None
    if first:
        raise ValueError(
            "the simulation broke down in its first step: check the robot's masses, its effort "
            "limits and the push"
        )
    reason = "the simulation became unstable; try a shorter time step"
    return {"time_s": round(time_s, 4), "reason": reason}


class _StandStep(NamedTuple):
    """What a stand run keeps of a step, for the charts and peaks worked out after it."""

    time_s: float
    q: FloatArray
    com_m: FloatArray
    positions_m: FloatArray
    forces_n: FloatArray
    applied: FloatArray
    tilt_deg: float
    foot_tilt_deg: float
    slip_m: float
    pushing: bool


def rounded(values: FloatArray, digits: int) -> list[float]:
    return [round(float(v), digits) for v in values]


def finite(value: float, digits: int) -> float | None:
    return round(value, digits) if math.isfinite(value) else None


def footprint_margin_m(
    watch: FeetWatch, positions_m: FloatArray, com_m: FloatArray
) -> float:
    """How far the CoM is inside the footprint of the soles that touch the floor (m)."""
    return support_margin_m(positions_m[watch.footprint(positions_m), :2], com_m[:2])


@steady_steps()
def simulate_stand(
    plant: StandPlant,
    q0: FloatArray,
    *,
    controller: Controller,
    effort_limits: FloatArray,
    duration_s: float,
    dt_s: float,
    push: Push | None = None,
    fall: FallLimits = _DEFAULT_FALL,
    feet: Sequence[str] = (),
    record_every: int = 5,
    hold_kp: float = HOLD_KP,
    hold_kd: float = HOLD_KD,
    drive_kd: float = DRIVE_KD,
    gains: BalanceGains = BalanceGains(),
    joint_trace: JointTrace | None = None,
    part_gate: PartStressGate | None = None,
    part_bound: PartBound | None = None,
) -> dict[str, Any]:
    """Run one controller on ``plant`` from ``q0`` and return its time series and verdict.

    With ``joint_trace`` (a list), every step appends the time, the joints' positions and the
    torques their drives applied. ``part_gate`` measures the mounted part's stress at every step,
    and with ``part_bound`` the balance controller keeps it below its limit.
    """
    began = time.perf_counter()
    tree, points, ground = plant.tree, plant.points, plant.ground
    n = tree.n
    q = np.array(q0, dtype=np.float64)
    state = plant.evaluate(q, np.zeros(n))
    pos0 = state.points_m
    centre = pos0[:, :2].mean(0)
    target = np.array([centre[0], centre[1], float(state.com_m[2])])
    ctrl = BalanceController(
        tree,
        points,
        friction_mu=ground.friction_mu,
        effort_limits=effort_limits,
        q_posture=np.asarray(q0, dtype=np.float64),
        com_target_m=target,
        gains=gains,
        part=part_bound,
    )
    kp, kd = drive_gains(
        n, controller, hold_kp=hold_kp, hold_kd=hold_kd, drive_kd=drive_kd
    )
    drive = (kp, kd, q.copy())
    base_height0 = float(q[2])
    steps = max(1, int(round(duration_s / dt_s)))
    # The simulated robot rocks a little until the springs of its floor carry it. No robot that
    # stands does, so the part is watched from there on, or from the push if that comes first.
    part_from = min(SETTLE_S, duration_s / 2.0)
    if push is not None:
        part_from = min(part_from, push.start_s)
    pushed = (
        TreeStateEvaluator(tree, ((push.link, push.point_m),))
        if push is not None
        else None
    )
    watch = FeetWatch(
        tree, points, tuple(dict.fromkeys(feet or [c.link for c in points])), state
    )
    log: list[_StandStep] = []
    part_plans: list[PartPlan] = []
    solve_ms: list[float] = []
    not_converged = 0
    fell: dict[str, Any] | None = None
    start_xy = pos0[:, :2].copy()
    effort_act = np.asarray(effort_limits, dtype=np.float64)[6:]
    if controller == "balance":
        ctrl.warm_up(state)
    plant.warm_up(state, dt_s)
    clock = StepClock(dt_s, began=began)
    for k in range(steps):
        t = k * dt_s
        drive_velocity = None
        if controller == "balance":
            out = ctrl.step(state, dt_s=dt_s)
            tau = out.tau
            drive_velocity = state.qd + dt_s * out.qdd
            solve_ms.append(out.solve_ms)
            not_converged += 0 if out.converged else 1
            if out.part is not None:
                part_plans.append(out.part)
        else:
            tau = np.zeros(n)
        external = None
        pushing = push is not None and push.active(t)
        if pushing and push is not None and pushed is not None:
            at_push = pushed(state.q, state.qd).points_jacobian
            external = at_push.T @ np.array(push.force_n, dtype=np.float64)
        q, qd, contact = plant.step(
            state,
            tau,
            dt_s,
            external=external,
            drive=drive,
            drive_velocity=drive_velocity,
        )
        fell = broke_down(qd, t + dt_s, first=k == 0)
        if fell is not None:
            clock.tick()
            break
        applied = tau + kp * (drive[2] - q) - kd * qd
        if drive_velocity is not None:
            applied = applied + kd * drive_velocity
        if joint_trace is not None:
            joint_trace.append((t + dt_s, q.copy(), qd.copy(), applied.copy()))
        if part_gate is not None and t >= part_from:
            if not part_gate.times_s:
                part_gate.observe(t, state, np.zeros_like(qd))
            # The acceleration over the step, as the plant integrated it.
            part_gate.observe(t + dt_s, state, (qd - state.qd) / dt_s)
        state = plant.evaluate(q, qd)
        moved = contact.positions_m[:, :2] - start_xy
        slip = math.sqrt(float((moved * moved).sum(axis=1).max()))
        tilt = tilt_deg(q)
        foot_tilt = watch.tilt_deg(state)
        log.append(
            _StandStep(
                time_s=t + dt_s,
                q=q,
                com_m=state.com_m,
                positions_m=contact.positions_m,
                forces_n=contact.forces_n,
                applied=applied,
                tilt_deg=tilt,
                foot_tilt_deg=foot_tilt,
                slip_m=slip,
                pushing=pushing,
            )
        )
        reason = None
        if q[2] < fall.min_height_fraction * base_height0:
            reason = "the base dropped below "
            reason += f"{fall.min_height_fraction:.0%} of its standing height"
        elif tilt > fall.max_tilt_deg:
            reason = f"the base tilted past {fall.max_tilt_deg:g} degrees"
        elif foot_tilt > fall.max_foot_tilt_deg:
            reason = (
                f"a foot rolled past {fall.max_foot_tilt_deg:g} degrees onto its edge"
            )
        elif slip > fall.max_slip_m:
            reason = f"a foot slid more than {1000 * fall.max_slip_m:g} mm"
        clock.tick()
        if reason is not None:
            fell = {"time_s": round(t + dt_s, 4), "reason": reason}
            break
    final_q = log[-1].q.copy()
    # What the charts show, worked out from the record once the run is over.
    margins = [footprint_margin_m(watch, s.positions_m, s.com_m) for s in log]
    utils = [float(np.max(np.abs(s.applied[6:]) / effort_act)) for s in log]
    min_margin = min(margins)
    shown = [i for i in range(len(log)) if i % record_every == 0 or i == len(log) - 1]
    series: dict[str, list[Any]] = {
        "time_s": [round(log[i].time_s, 4) for i in shown],
        "base_position_m": [rounded(log[i].q[:3], 6) for i in shown],
        "tilt_deg": [round(log[i].tilt_deg, 4) for i in shown],
        "com_m": [rounded(log[i].com_m, 6) for i in shown],
        "support_margin_m": [finite(margins[i], 6) for i in shown],
        "foot_normal_force_n": [
            rounded(watch.on_foot @ log[i].forces_n[:, 2], 3) for i in shown
        ],
        "slip_m": [round(log[i].slip_m, 6) for i in shown],
        "foot_tilt_deg": [round(log[i].foot_tilt_deg, 4) for i in shown],
        "torque_utilisation": [finite(utils[i], 4) for i in shown],
        "pushing": [log[i].pushing for i in shown],
    }
    return {
        "controller": controller,
        "plant": plant.name,
        "stood": fell is None,
        "fell": fell,
        "duration_s": round(min(duration_s, steps * dt_s), 4),
        "steps_run": k + 1,
        "dt_s": dt_s,
        "mass_kg": round(ctrl.mass_kg, 4),
        "base_height_start_m": round(base_height0, 6),
        "final_base_position_m": [round(float(v), 6) for v in final_q[:3]],
        "final_tilt_deg": round(tilt_deg(final_q), 4),
        "min_support_margin_m": finite(min_margin, 6),
        "peak_slip_m": round(max(s.slip_m for s in log), 6),
        "peak_foot_tilt_deg": round(max(s.foot_tilt_deg for s in log), 4),
        "peak_torque_utilisation": round(
            max((u for u in utils if math.isfinite(u)), default=0.0), 4
        ),
        "qp": (
            {
                "mean_solve_ms": round(float(np.mean(solve_ms)), 3),
                "max_solve_ms": round(float(np.max(solve_ms)), 3),
                "not_converged_steps": not_converged,
                "steps": len(solve_ms),
            }
            if solve_ms
            else None
        ),
        **(
            {}
            if part_bound is None
            else {"part_limit": part_limit_summary(part_bound, part_plans)}
        ),
        "real_time": clock.summary(),
        "wall_time_s": round(clock.wall_s, 3),
        "final_q": final_q,
        "series": series,
    }


STAND_SCHEMA: Final = "formamech.humanoid-stand-v1"
MM_PER_M: Final = 1000.0


def _sha(doc: object) -> str:
    import hashlib

    from piginot.contracts.canonical import canonical_json_bytes

    return hashlib.sha256(canonical_json_bytes(doc)).hexdigest()


def leg_joints(model: RobotModel, feet: Sequence[str]) -> tuple[str, ...]:
    """Moving joints on the chains from the base to each foot, in joint order."""
    on_chain: set[str] = set()
    for foot in feet:
        on_chain.update(model.chain_to(foot))
    return tuple(
        j.name
        for j in model.moving_joints
        if j.child in on_chain and j.child != model.base_link
    )


def _drawing(
    free_model: RobotModel, tree: KinematicTree, q: FloatArray
) -> dict[str, Any]:
    """The robot's drawing without the virtual base links, which are not part of the robot."""
    from piginot.robotics.robot_runs import robot_drawing

    virtual = {GROUND_LINK, *(f"{n}_frame" for n in FREE_BASE_JOINTS[:-1])}
    doc = robot_drawing(free_model, tree, q)
    doc["links"] = {k: v for k, v in doc["links"].items() if k not in virtual}
    doc["link_rotations"] = {
        k: v for k, v in doc["link_rotations"].items() if k not in virtual
    }
    doc["segments"] = [
        seg
        for seg in doc["segments"]
        if seg["from"] not in virtual and seg["to"] not in virtual
    ]
    return doc


def _report(
    run: dict[str, Any], free_model: RobotModel, tree: KinematicTree
) -> dict[str, Any]:
    """A run's JSON report: the final pose drawn and in display units instead of raw ``q``."""
    from piginot.robotics.robot_runs import to_display

    out = dict(run)
    q = np.asarray(out.pop("final_q"), dtype=np.float64)
    out["final_drawing"] = _drawing(free_model, tree, q)
    joints = to_display(free_model, q)
    out["final_joint_positions"] = [round(float(v), 6) for v in joints[6:]]
    return out


def static_sink_m(tree: KinematicTree, n_points: int, ground: GroundContact) -> float:
    """How far the floor springs give under the robot's weight shared evenly by ``n_points``."""
    mass = sum(float(b.mass_kg) for b in tree.body_inertia)
    weight = mass * abs(float(STANDARD_GRAVITY_M_S2[2]))
    return weight / (max(n_points, 1) * ground.stiffness_n_per_m)


@dataclass(frozen=True, slots=True)
class FreeRobot:
    """A pinned robot taken off its stand: free base, feet, contact points and the start state."""

    free: RobotModel
    tree: KinematicTree
    feet: tuple[str, ...]
    points: tuple[ContactPoint, ...]
    effort: FloatArray  # (n,) N m or N, zero on the base coordinates
    effort_limits: tuple[float, ...]  # one per moving joint of the pinned model
    q_joints: FloatArray  # start, internal units, one per moving joint
    q0: FloatArray  # (n,) base upright with the lowest contact point on the floor


def free_robot(
    model: RobotModel,
    *,
    feet: Sequence[str] | None = None,
    start_joint_positions: FloatArray | None = None,
    effort_limits: Sequence[float] | None = None,
    ground: GroundContact = _DEFAULT_GROUND,
) -> FreeRobot:
    """Free ``model``'s base and stand it on its feet, refusing what the floor run cannot use.

    The soles start pressed into the floor by the static sink of an even share of the weight,
    so the first step does not start on the knife edge between touching and not touching.
    """
    feet = tuple(feet) if feet else guess_feet(model)
    for foot in feet:
        model.link(foot)
    free = free_base_model(model)
    tree = KinematicTree(free)
    missing = tree.massless_bodies()
    if missing:
        raise ValueError(
            "links without mass or inertia move: "
            + ", ".join(missing[:5])
            + "; the robot "
            "file needs inertials for every moving link"
        )
    points = foot_contact_points(free, feet)
    joints = model.moving_joints
    if effort_limits is None:
        absent = [j.name for j in joints if j.effort_limit is None]
        if absent:
            raise ValueError(
                "the robot file gives no effort limit for "
                + ", ".join(absent[:5])
                + "; give "
                "effort_limits (N m, one per moving joint)"
            )
        limits = [float(j.effort_limit or 0.0) for j in joints]
    else:
        limits = [float(v) for v in effort_limits]
        if len(limits) != len(joints):
            raise ValueError(
                f"effort_limits needs {len(joints)} values, one per moving joint"
            )
    effort = np.array([0.0] * 6 + limits, dtype=np.float64)
    q_joints = (
        model.home_configuration()
        if start_joint_positions is None
        else np.asarray(start_joint_positions, dtype=np.float64)
    )
    if q_joints.shape != (len(joints),):
        raise ValueError(f"start_joint_positions needs {len(joints)} values")
    q0 = np.concatenate([np.zeros(6), q_joints])
    q0[2] = settle_height(tree, points, q0) - static_sink_m(tree, len(points), ground)
    return FreeRobot(
        free=free,
        tree=tree,
        feet=feet,
        points=tuple(points),
        effort=effort,
        effort_limits=tuple(limits),
        q_joints=q_joints,
        q0=q0,
    )


def _sole_ground(
    sole: Mapping[str, Any], robot: FreeRobot, ground: GroundContact
) -> tuple[GroundContact, dict[str, Any]]:
    """The floor with each point's spring and damper the sole pad's, at the standing load."""
    from dataclasses import replace

    from piginot.robotics.soft_sole import sole_law

    law = sole_law(
        sole, points=robot.points, feet=robot.feet, mass_kg=robot.free.total_mass_kg
    )
    load = (
        robot.free.total_mass_kg
        * abs(float(STANDARD_GRAVITY_M_S2[2]))
        / len(robot.points)
    )
    depth = law.depth_at(load)
    secant = float(law.force(np.array(depth))) / depth
    floor = replace(
        ground, stiffness_n_per_m=secant, damping_n_s_per_m=law.damping_n_s_per_m
    )
    summary = {
        "pad": dict(sole["pad"]),
        "patch_mm": list(sole["patch_mm"]),
        "law": dict(sole["law"]),
        "standing_load_n": round(load, 6),
        "standing_sink_mm": round(MM_PER_M * depth, 6),
        "linearised": "secant stiffness at the standing load per point",
        "receipt_sha256": sole["receipt_sha256"],
    }
    return floor, summary


@dataclass(frozen=True, slots=True)
class Payload:
    """A point mass the robot carries, fixed to ``link`` at ``offset_m`` in the link's frame."""

    link: str
    mass_kg: float
    offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def on(self, model: RobotModel) -> RobotModel:
        """``model`` with the payload on it."""
        from piginot.robotics.mujoco_replay import with_payload

        model.link(self.link)
        if not (0.0 < self.mass_kg <= 100.0):
            raise ValueError("payload mass_kg must be in (0, 100] kg")
        return with_payload(
            model, self.link, self.mass_kg, [MM_PER_M * v for v in self.offset_m]
        )

    def document(self) -> dict[str, Any]:
        return {
            "link": self.link,
            "mass_kg": self.mass_kg,
            "offset_mm": [MM_PER_M * v for v in self.offset_m],
        }


@dataclass(frozen=True, slots=True)
class StandSetup:
    """What a stand starts from: the robot on its feet and the floor under them."""

    model: RobotModel  # its base pinned, with the payload
    robot: FreeRobot
    ground: GroundContact
    sole: dict[str, Any] | None  # what the report says about the sole pad, if any


def set_up_stand(
    model: RobotModel,
    *,
    feet: Sequence[str] | None = None,
    start_joint_positions: FloatArray | None = None,
    duration_s: float = 2.0,
    dt_s: float = 0.002,
    ground: GroundContact = _DEFAULT_GROUND,
    effort_limits: Sequence[float] | None = None,
    payload: Payload | None = None,
    sole: Mapping[str, Any] | None = None,
) -> StandSetup:
    """Check the inputs of :func:`stand_run` and stand the robot on its floor."""
    if not (0.0 < dt_s <= 0.01):
        raise ValueError(
            "dt_s must be in (0, 0.01] s: the floor contact needs a small step"
        )
    if not (0.0 < duration_s <= 10.0):
        raise ValueError("duration_s must be in (0, 10] s")
    if payload is not None:
        model = payload.on(model)

    def standing(floor: GroundContact) -> FreeRobot:
        return free_robot(
            model,
            feet=feet,
            start_joint_positions=start_joint_positions,
            effort_limits=effort_limits,
            ground=floor,
        )

    robot = standing(ground)
    if sole is None:
        return StandSetup(model, robot, ground, None)
    ground, summary = _sole_ground(sole, robot, ground)
    return StandSetup(model, standing(ground), ground, summary)


def stand_run(
    model: RobotModel,
    *,
    feet: Sequence[str] | None = None,
    start_joint_positions: FloatArray | None = None,
    duration_s: float = 2.0,
    dt_s: float = 0.002,
    push: Push | None = None,
    ground: GroundContact = _DEFAULT_GROUND,
    effort_limits: Sequence[float] | None = None,
    payload: Payload | None = None,
    compare_stiff_hold: bool = True,
    mujoco_check: bool = False,
    fall: FallLimits = _DEFAULT_FALL,
    sole: Mapping[str, Any] | None = None,
    part_health: PartHealthModel | None = None,
    part_bound: PartBound | None = None,
    joint_trace: JointTrace | None = None,
) -> dict[str, Any]:
    """Stand ``model`` (its base pinned, as imported) on the floor with the balance controller.

    ``start_joint_positions`` are internal units (rad, m) for ``model``'s moving joints; the base
    starts upright with the lowest contact point on the floor. ``payload`` is carried the whole
    time. ``push`` is optional. With
    ``compare_stiff_hold`` the stiff-hold baseline runs from the same start; with
    ``mujoco_check`` the balance controller also runs with MuJoCo as the plant. ``sole`` (a
    :func:`~piginot.robotics.soft_sole.sole_pad_law` report) makes each point's floor spring the
    sole pad's, linearised at the standing load. With ``part_health`` (the part mounted with
    ``robotics.mount_part_on_robot``) the report gains the part's peak stress, fatigue and verdict,
    and with ``part_bound`` (:func:`~piginot.robotics.part_bound.build_part_bound`) the balance
    controller keeps the part's stress below its limit. ``joint_trace`` (a list) receives the
    balance run's joint positions and torques at every step.
    """
    from piginot.robotics.humanoid_part import (
        PartOnRobot,
        humanoid_part_report,
        limit_acted,
        part_on_robot,
    )
    from piginot.robotics.robot_runs import to_display

    pinned = model
    setup = set_up_stand(
        model,
        feet=feet,
        start_joint_positions=start_joint_positions,
        duration_s=duration_s,
        dt_s=dt_s,
        ground=ground,
        effort_limits=effort_limits,
        payload=payload,
        sole=sole,
    )
    model = setup.model
    robot, ground, sole_floor = setup.robot, setup.ground, setup.sole
    free, tree, points, q0 = robot.free, robot.tree, robot.points, robot.q0
    feet, effort, limits, q_joints = (
        robot.feet,
        robot.effort,
        list(robot.effort_limits),
        robot.q_joints,
    )
    joints = model.moving_joints
    if push is not None:
        free.link(push.link)
    common: dict[str, Any] = {
        "effort_limits": effort,
        "duration_s": duration_s,
        "dt_s": dt_s,
        "push": push,
        "fall": fall,
        "feet": feet,
    }
    part: PartOnRobot | None = None
    if part_health is not None:
        part = part_on_robot(pinned, tree, part_health, payload, bound=part_bound)
    elif part_bound is not None:
        raise ValueError("part_bound needs part_health, the model of the same part")
    t0 = time.perf_counter()
    native = NativeContactPlant(tree, points, ground)
    part_gate = None if part is None else part.gate()
    balance = simulate_stand(
        native,
        q0,
        controller="balance",
        joint_trace=joint_trace,
        part_gate=part_gate,
        part_bound=part_bound,
        **common,
    )
    doc: dict[str, Any] = {
        "schema": STAND_SCHEMA,
        "robot": model.name,
        "model_sha256": model.model_sha256,
        "feet": list(feet),
        "contact_points": [
            {"link": c.link, "point_mm": [round(MM_PER_M * v, 4) for v in c.point_m]}
            for c in points
        ],
        "joint_names": [j.name for j in joints],
        "joint_units": ["mm" if j.kind == "prismatic" else "deg" for j in joints],
        "effort_limits": limits,
        "joint_friction": friction_summary(model),
        "start_joint_positions": [
            round(float(v), 6) for v in to_display(model, q_joints)
        ],
        "payload": None if payload is None else payload.document(),
        "duration_s": duration_s,
        "dt_s": dt_s,
        "push": push_doc(push),
        "floor": {
            "stiffness_n_per_m": ground.stiffness_n_per_m,
            "damping_n_s_per_m": ground.damping_n_s_per_m,
            "friction_mu": ground.friction_mu,
            "smoothing_m_per_s": ground.smoothing_m_per_s,
            "sole": sole_floor,
        },
        "fall_limits": {
            "min_height_fraction": fall.min_height_fraction,
            "max_tilt_deg": fall.max_tilt_deg,
            "max_slip_mm": MM_PER_M * fall.max_slip_m,
            "max_foot_tilt_deg": fall.max_foot_tilt_deg,
        },
        "initial_drawing": _drawing(free, tree, q0),
        "balance": _report(balance, free, tree),
    }
    if compare_stiff_hold:
        stiff = simulate_stand(native, q0, controller="stiff_hold", **common)
        doc["stiff_hold"] = _report(stiff, free, tree)
        doc["stiff_hold_gains"] = {
            "kp_n_m_per_rad": HOLD_KP,
            "kd_n_m_s_per_rad": HOLD_KD,
        }
    mujoco_gate = None if part is None else part.gate()
    if mujoco_check:
        doc["mujoco"] = _mujoco_check(
            model,
            tree,
            points,
            ground,
            q0,
            balance,
            {**common, "part_gate": mujoco_gate, "part_bound": part_bound},
        )
        if sole_floor is not None:
            doc["mujoco"]["plant_info"]["sole"] = (
                "not modelled: MuJoCo's own soft contact"
            )
    if part is not None and part_gate is not None and mujoco_gate is not None:
        without = None
        if limit_acted(balance):
            bare_gate = part.gate()
            bare = simulate_stand(
                native, q0, controller="balance", part_gate=bare_gate, **common
            )
            without = {
                "peak_utilisation": round(bare_gate.peak_utilisation, 6),
                "completed": bare["stood"],
            }
        doc["part_health"] = humanoid_part_report(
            part,
            part_gate,
            balance,
            q0=q0,
            dt_s=dt_s,
            what="stand",
            events=()
            if push is None
            else (("the push", push.start_s, push.start_s + push.duration_s + 0.1),),
            without=without,
            other_runs={"on MuJoCo's floor": round(mujoco_gate.peak_utilisation, 6)}
            if mujoco_check
            else None,
        )
    doc["wall_time_s"] = round(time.perf_counter() - t0, 3)
    doc["scope"] = (
        "Rigid-body simulation of the robot with a free-floating base on a flat floor. The "
        "native floor is a penalty spring and damper per contact point with smoothed Coulomb "
        "friction, integrated linearly implicitly; only the listed contact points touch the "
        "floor and the robot's other links do not collide with it or with each other. Joints "
        "not on a leg are held where the run says. "
        + friction_scope(model)
        + "The native plant does not enforce joint "
        "ranges; MuJoCo, when it runs, does. The balance QP leaves out the dJ qd terms "
        "and is checked against the plant every step, not trusted. Numerical results of a "
        "model, not a validation of the real robot's balance."
    )
    doc["receipt_sha256"] = _sha(doc)
    return doc


def _mujoco_check(
    model: RobotModel,
    tree: KinematicTree,
    points: Sequence[ContactPoint],
    ground: GroundContact,
    q0: FloatArray,
    native: dict[str, Any],
    common: dict[str, Any],
) -> dict[str, Any]:
    """The balance controller with MuJoCo as the plant, and how far it lands from the native run."""
    from piginot.robotics.humanoid_mujoco import MujocoContactPlant, plant_info

    kp, kd = drive_gains(tree.n, "balance")
    plant = MujocoContactPlant(
        model,
        tree,
        points,
        ground,
        dt_s=float(common["dt_s"]),
        drive_kp=kp,
        drive_kd=kd,
    )
    run = simulate_stand(plant, q0, controller="balance", **common)
    free = tree.model
    a = np.asarray(native["series"]["base_position_m"], dtype=np.float64)
    b = np.asarray(run["series"]["base_position_m"], dtype=np.float64)
    k = min(a.shape[0], b.shape[0])
    gap = np.linalg.norm(a[:k] - b[:k], axis=1) * MM_PER_M if k else np.zeros(1)
    tilt_a = np.asarray(native["series"]["tilt_deg"][:k], dtype=np.float64)
    tilt_b = np.asarray(run["series"]["tilt_deg"][:k], dtype=np.float64)
    out = _report(run, free, tree)
    out["plant_info"] = plant_info(plant)
    out["comparison"] = {
        "same_verdict": bool(native["stood"] == run["stood"]),
        "max_base_gap_mm": round(float(gap.max()), 4),
        "final_base_gap_mm": round(float(gap[-1]), 4),
        "max_tilt_gap_deg": round(
            float(np.max(np.abs(tilt_a - tilt_b))) if k else 0.0, 4
        ),
        "compared_samples": int(k),
    }
    return out


__all__ = (
    "CONTACT_GAP_M",
    "STAND_SCHEMA",
    "leg_joints",
    "StandSetup",
    "set_up_stand",
    "stand_run",
    "BalanceController",
    "BalanceGains",
    "BalanceStep",
    "FreeRobot",
    "JointTrace",
    "free_robot",
    "MotionReference",
    "PartPlan",
    "Payload",
    "Push",
    "com_and_jacobian",
    "part_limit_summary",
    "simulate_stand",
    "support_margin_m",
)
