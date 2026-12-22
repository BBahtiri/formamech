"""Standing balance for a humanoid: a whole-body QP that keeps the centre of mass over the feet.

Each control step solves one small convex QP (:mod:`piginot.robotics.dense_qp`) for the joint
accelerations ``qdd`` and the floor forces ``f`` at the foot contact points:

* the base rows of the equations of motion hold exactly, ``M_b qdd + h_b = J_b^T f`` (the base has
  no motor, so only the floor can move it);
* the motor torques ``tau = M_a qdd + h_a - J_a^T f`` stay inside each joint's effort limit;
* each contact force stays inside a friction pyramid ``|f_x|, |f_y| <= mu / sqrt(2) f_z`` (the
  inner pyramid, so the true cone holds) with ``f_z >= 0``; points off the floor carry nothing.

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

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal, Protocol

import numpy as np
import torch
from numpy.typing import NDArray

from piginot.robotics.dense_qp import DenseQp
from piginot.robotics.floating_base import (
    FREE_BASE_JOINTS,
    GROUND_LINK,
    ContactPoint,
    ContactState,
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
from piginot.robotics.rigid_body import (
    DTYPE,
    STANDARD_GRAVITY_M_S2,
    KinematicTree,
    Tensor,
)
from piginot.robotics.robot_model import RobotModel

FloatArray = NDArray[np.float64]
JointTrace = list[tuple[float, FloatArray, FloatArray]]
"""Time (s), joint positions and drive torques (SI) of every step of a run, joints only."""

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
    accel_weight: float = 1.0e-6
    # Hold each loaded contact point to its PD acceleration as a constraint (within this band,
    # m/s^2) instead of only as a weighted task; None keeps it a task. Walking uses it so the
    # forces the QP plans are ones the floor can give without the stance foot sliding.
    contact_band_m_s2: float | None = None
    # Include the dJ/dt qd terms of the CoM and contact-point tasks (one more Jacobian per
    # step). Standing leaves them out; walking, with the swing leg moving fast, needs them.
    velocity_terms: bool = False
    qp_max_iter: int = 400


@dataclass(frozen=True, slots=True)
class BalanceStep:
    """What the controller asked for in one step."""

    tau: FloatArray  # (n,) generalized forces, zero on the base coordinates
    qdd: FloatArray  # (n,) planned accelerations
    planned_forces_n: FloatArray  # (P, 3)
    converged: bool
    iterations: int
    solve_ms: float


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
    hull = _convex_hull(points_xy)
    if hull.shape[0] == 0:
        return -math.inf
    if hull.shape[0] < 3:
        # The feet touch along a line (both on their toes) or at a point: the CoM cannot be
        # inside, so the margin is minus its distance to that line segment or point.
        a, b = hull[0], hull[-1]
        ab = b - a
        denom = float(ab @ ab)
        t = (
            0.0
            if denom == 0.0
            else min(1.0, max(0.0, float((com_xy - a) @ ab) / denom))
        )
        return -float(np.linalg.norm(com_xy - (a + t * ab)))
    best = math.inf
    for i in range(hull.shape[0]):
        a, b = hull[i], hull[(i + 1) % hull.shape[0]]
        edge = b - a
        length = float(np.hypot(edge[0], edge[1]))
        if length == 0.0:
            continue
        # Counter-clockwise hull: the inside is to the left of each edge.
        cross = edge[0] * (com_xy[1] - a[1]) - edge[1] * (com_xy[0] - a[0])
        best = min(best, float(cross) / length)
    return best


def _convex_hull(points: FloatArray) -> FloatArray:
    """Counter-clockwise convex hull (monotone chain) of 2-D points."""
    pts = sorted({(round(float(p[0]), 9), round(float(p[1]), 9)) for p in points})
    if len(pts) < 3:
        return np.asarray(pts, dtype=np.float64).reshape(-1, 2)

    def cross(
        o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]
    ) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0.0:
            lower.pop()
        lower.append(p)
    upper: list[tuple[float, float]] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0.0:
            upper.pop()
        upper.append(p)
    return np.asarray(lower[:-1] + upper[:-1], dtype=np.float64)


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
    ) -> None:
        self.tree = tree
        self.points = tuple(points)
        self.mu = float(friction_mu)
        self.gains = gains
        self.n = tree.n
        self.p = len(self.points)
        self.effort = np.asarray(effort_limits, dtype=np.float64)
        self.q_posture = np.asarray(q_posture, dtype=np.float64)
        self.com_target = np.asarray(com_target_m, dtype=np.float64)
        self._spec = tuple((c.link, c.point_m) for c in self.points)
        _, _, self.mass_kg = com_and_jacobian(
            tree, torch.as_tensor(self.q_posture, dtype=DTYPE)
        )
        self.weight_n = self.mass_kg * abs(STANDARD_GRAVITY_M_S2[2])
        self._force_scale = self.weight_n / self.p
        self.anchor: FloatArray | None = (
            None  # where the contact points should stay (world, m)
        )
        # Overcomes the joints' dry friction, on a robot that has any.
        self.friction = (
            FrictionCompensator(tree.friction.numpy()) if tree.has_friction else None
        )
        self.qp = DenseQp(eps_abs=1e-4, eps_rel=1e-4, max_iter=gains.qp_max_iter)

    def _cost(
        self,
        q: FloatArray,
        qd: FloatArray,
        com: FloatArray,
        jcom: FloatArray,
        jc: FloatArray,
        vc: FloatArray,
        pc: FloatArray,
        ref: MotionReference,
        drift_com: FloatArray | None = None,
        drift_feet: FloatArray | None = None,
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        g = self.gains
        n, p3 = self.n, 3 * self.p
        nx = n + p3
        rows: list[tuple[FloatArray, FloatArray, float]] = []
        vcom = jcom @ qd
        a_com = (
            ref.com_acceleration_m_s2
            + g.com_kp * (ref.com_m - com)
            + g.com_kd * (ref.com_velocity_m_s - vcom)
        )
        if drift_com is not None:
            a_com = a_com - drift_com
        rows.append((np.hstack([jcom, np.zeros((3, p3))]), a_com, g.com_weight))
        sel = np.zeros((3, nx))
        sel[:, 3:6] = np.eye(3)
        base_ref = self.q_posture[3:6].copy()
        if ref.base_yaw_rad is not None:
            base_ref[0] = ref.base_yaw_rad
        a_base = g.base_kp * (base_ref - q[3:6]) - g.base_kd * qd[3:6]
        w_base = np.array([g.yaw_weight, g.base_weight, g.base_weight])
        rows.append((sel * np.sqrt(w_base)[:, None], a_base * np.sqrt(w_base), 1.0))
        a_feet = (
            ref.points_acceleration_m_s2
            + g.feet_kp * (ref.points_m - pc)
            + g.feet_kd * (ref.points_velocity_m_s - vc)
        )
        if drift_feet is not None:
            a_feet = a_feet - drift_feet
        rows.append(
            (np.hstack([jc, np.zeros((jc.shape[0], p3))]), a_feet, g.feet_weight)
        )
        joints = np.zeros((n - 6, nx))
        joints[:, 6:n] = np.eye(n - 6)
        a_post = g.posture_kp * (self.q_posture[6:] - q[6:]) - g.posture_kd * qd[6:]
        rows.append((joints, a_post, g.posture_weight))
        forces = np.zeros((p3, nx))
        forces[:, n:] = np.eye(p3)
        f_nom = np.tile([0.0, 0.0, 1.0], self.p)
        rows.append((forces, f_nom, g.force_weight))
        acc = np.zeros((n, nx))
        acc[:, :n] = np.eye(n)
        rows.append((acc, np.zeros(n), g.accel_weight))
        hess = np.zeros((nx, nx))
        lin = np.zeros(nx)
        for a, b, w in rows:
            hess += 2.0 * w * a.T @ a
            lin -= 2.0 * w * a.T @ b
        return hess, lin, a_feet

    def step(
        self,
        q: Tensor,
        qd: Tensor,
        *,
        mass_matrix: Tensor,
        bias: Tensor,
        positions_m: Tensor,
        jacobian: Tensor,
        com: tuple[Tensor, Tensor] | None = None,
        reference: MotionReference | None = None,
        dt_s: float | None = None,
    ) -> BalanceStep:
        """The torques for this step, from the state and the plant's own dynamics terms.

        Without a ``reference`` the controller stands: the CoM goes to ``com_target_m`` and the
        contact points stay where they were at the first step. On a robot with joint friction the
        torques also overcome it, within the effort limits, in the direction the controller means
        to move each joint: its planned accelerations summed over the last steps of ``dt_s`` (the
        measured velocity without ``dt_s``). A joint that sticks has no measured velocity to go by.
        """
        t0 = time.perf_counter()
        n, pc = self.n, self.p
        qn = q.detach().numpy()
        qdn = qd.detach().numpy()
        m = mass_matrix.detach().numpy()
        h = bias.detach().numpy() + self.tree.damping.numpy() * qdn
        if self.friction is not None:
            h = h + self.friction.torque(qdn)
        jc = jacobian.detach().numpy().reshape(3 * pc, n)
        vc = jc @ qdn
        if com is None:
            com_p, jcom, _ = com_and_jacobian(self.tree, q)
        else:
            com_p, jcom = com
        pc_now = positions_m.detach().numpy().reshape(-1)
        if reference is None:
            if self.anchor is None:
                self.anchor = pc_now.copy()
            zeros3 = np.zeros(3)
            zeros_p = np.zeros(3 * pc)
            reference = MotionReference(
                com_m=self.com_target,
                com_velocity_m_s=zeros3,
                com_acceleration_m_s2=zeros3,
                points_m=self.anchor,
                points_velocity_m_s=zeros_p,
                points_acceleration_m_s2=zeros_p,
                support=np.ones(pc, dtype=bool),
            )
        drift_com = drift_feet = None
        if self.gains.velocity_terms:
            # dJ/dt qd by a finite difference of the Jacobians along qd.
            eps = 1.0e-6
            q_ahead = q + eps * qd
            _, jac_ahead = self.tree.points_jacobian(q_ahead[None, :], self._spec)
            jc_ahead = jac_ahead[0].detach().numpy().reshape(3 * pc, n)
            drift_feet = (jc_ahead - jc) @ qdn / eps
            _, jcom_ahead, _ = com_and_jacobian(self.tree, q_ahead)
            drift_com = (jcom_ahead.numpy() - jcom.numpy()) @ qdn / eps
        hess, lin, a_feet = self._cost(
            qn,
            qdn,
            com_p.numpy(),
            jcom.numpy(),
            jc,
            vc,
            pc_now,
            reference,
            drift_com,
            drift_feet,
        )
        s = self._force_scale
        jt_scaled = jc.T * s  # (n, 3P): J^T applied to the scaled forces
        cons: list[FloatArray] = []
        lo: list[FloatArray] = []
        hi: list[FloatArray] = []
        # Base rows: M_b qdd - J_b^T f = -h_b
        cons.append(np.hstack([m[:6], -jt_scaled[:6]]))
        lo.append(-h[:6])
        hi.append(-h[:6])
        # Torque limits on the motors.
        cons.append(np.hstack([m[6:], -jt_scaled[6:]]))
        lo.append(-self.effort[6:] - h[6:])
        hi.append(self.effort[6:] - h[6:])
        # Friction pyramid and normal bounds per point (in scaled units).
        mu = self.mu / math.sqrt(2.0)
        on_floor = (positions_m[:, 2].detach().numpy() <= CONTACT_GAP_M) & np.asarray(
            reference.support, dtype=bool
        )
        fz_max = 3.0 * self.weight_n / s
        cap = (
            np.ones(pc)
            if reference.force_cap is None
            else np.clip(np.asarray(reference.force_cap, dtype=np.float64), 0.0, 1.0)
        )
        for i in range(pc):
            base = n + 3 * i
            row = np.zeros((5, n + 3 * pc))
            row[0, base] = 1.0
            row[0, base + 2] = -mu
            row[1, base] = 1.0
            row[1, base + 2] = mu
            row[2, base + 1] = 1.0
            row[2, base + 2] = -mu
            row[3, base + 1] = 1.0
            row[3, base + 2] = mu
            row[4, base + 2] = 1.0
            cons.append(row)
            if on_floor[i]:
                lo.append(np.array([-np.inf, 0.0, -np.inf, 0.0, 0.0]))
                hi.append(np.array([0.0, np.inf, 0.0, np.inf, fz_max * cap[i]]))
            else:
                lo.append(np.array([-np.inf, 0.0, -np.inf, 0.0, 0.0]))
                hi.append(np.array([0.0, np.inf, 0.0, np.inf, 0.0]))
        band = self.gains.contact_band_m_s2
        if band is not None:
            # A row for every point, free for those not loaded, so the problem keeps its shape
            # from step to step and the solver's warm start carries over.
            # The constraint is the velocity part only, -dJ qd - kd v: a rigid sole's points
            # agree on it, so the rows stay consistent; the position part stays in the task.
            loaded = np.repeat(on_floor & (cap >= 0.999), 3)
            hold = -self.gains.feet_kd * vc
            if drift_feet is not None:
                hold = hold - drift_feet
            cons.append(np.hstack([jc, np.zeros((3 * pc, 3 * pc))]))
            lo.append(np.where(loaded, hold - band, -np.inf))
            hi.append(np.where(loaded, hold + band, np.inf))
        a = np.vstack(cons)
        lo_v = np.concatenate(lo)
        hi_v = np.concatenate(hi)
        big = 1.0e20
        result = self.qp.solve(
            hess, lin, a, np.maximum(lo_v, -big), np.minimum(hi_v, big)
        )
        qdd = result.x[:n]
        if self.friction is not None and dt_s is not None:
            self.friction.plan(qdn, dt_s * qdd, dt_s)
        f = result.x[n:] * s
        tau = m @ qdd + h - jc.T @ f
        tau[:6] = 0.0
        tau[6:] = np.clip(tau[6:], -self.effort[6:], self.effort[6:])
        return BalanceStep(
            tau=tau,
            qdd=qdd,
            planned_forces_n=f.reshape(pc, 3),
            converged=result.converged,
            iterations=result.iterations,
            solve_ms=1000.0 * (time.perf_counter() - t0),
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
) -> tuple[Tensor, Tensor]:
    """Drive gains ``(kp, kd)`` per coordinate (zero on the six base coordinates).

    The stiff hold is a position PD at every joint (N m/rad, N m s/rad). Under the balance
    controller the drives only damp toward the velocity the QP planned for the end of the step.
    """
    kp = torch.zeros(n, dtype=DTYPE)
    kd = torch.zeros(n, dtype=DTYPE)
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

    def contact_kinematics(
        self, q: Tensor, qd: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]: ...

    def step(
        self,
        q: Tensor,
        qd: Tensor,
        tau: Tensor,
        dt_s: float,
        *,
        external: Tensor | None = None,
        drive: tuple[Tensor, Tensor, Tensor] | None = None,
        drive_velocity: Tensor | None = None,
        dynamics: tuple[Tensor, Tensor, Tensor, Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, Tensor, ContactState]: ...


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
) -> dict[str, Any]:
    """Run one controller on ``plant`` from ``q0`` and return its time series and verdict.

    With ``joint_trace`` (a list), every step appends the time, the joints' positions and the
    torques their drives applied.
    """
    tree, points, ground = plant.tree, plant.points, plant.ground
    n = tree.n
    q = torch.as_tensor(np.asarray(q0, dtype=np.float64), dtype=DTYPE).clone()
    qd = torch.zeros(n, dtype=DTYPE)
    com0, jcom0, mass = com_and_jacobian(tree, q)
    com_now: tuple[Tensor, Tensor] = (com0, jcom0)
    pos0, _, _ = plant.contact_kinematics(q, qd)
    centre = pos0[:, :2].mean(0).numpy()
    target = np.array([centre[0], centre[1], float(com0[2])])
    ctrl = BalanceController(
        tree,
        points,
        friction_mu=ground.friction_mu,
        effort_limits=effort_limits,
        q_posture=np.asarray(q0, dtype=np.float64),
        com_target_m=target,
        gains=gains,
    )
    kp, kd = drive_gains(
        n, controller, hold_kp=hold_kp, hold_kd=hold_kd, drive_kd=drive_kd
    )
    drive = (kp, kd, q.clone())
    base_height0 = float(q[2])
    steps = max(1, int(round(duration_s / dt_s)))
    push_spec = ((push.link, push.point_m),) if push is not None else ()
    feet_set = tuple(dict.fromkeys(feet or [c.link for c in points]))
    series: dict[str, list[Any]] = {
        k: []
        for k in (
            "time_s",
            "base_position_m",
            "tilt_deg",
            "com_m",
            "support_margin_m",
            "foot_normal_force_n",
            "slip_m",
            "foot_tilt_deg",
            "torque_utilisation",
            "pushing",
        )
    }
    solve_ms: list[float] = []
    not_converged = 0
    peak_util = 0.0
    peak_slip = 0.0
    peak_foot_tilt = 0.0
    foot_r0, _ = tree.link_poses(q[None, :], feet_set)
    foot_up = foot_r0[
        0, :, 2, :
    ].clone()  # world up in each foot's own frame at the start
    min_margin = math.inf
    fell: dict[str, Any] | None = None
    start_xy = pos0[:, :2].numpy().copy()
    state: ContactState | None = None
    started = time.perf_counter()
    effort_act = np.asarray(effort_limits, dtype=np.float64)[6:]
    for k in range(steps):
        t = k * dt_s
        m = tree.mass_matrix(q[None, :])[0]
        bias = tree.bias_forces(q[None, :], qd[None, :])[0]
        pos, vel, jac = plant.contact_kinematics(q, qd)
        drive_velocity = None
        if controller == "balance":
            out = ctrl.step(
                q,
                qd,
                mass_matrix=m,
                bias=bias,
                positions_m=pos,
                jacobian=jac,
                com=com_now,
                dt_s=dt_s,
            )
            tau = torch.as_tensor(out.tau, dtype=DTYPE)
            drive_velocity = qd + dt_s * torch.as_tensor(out.qdd, dtype=DTYPE)
            solve_ms.append(out.solve_ms)
            not_converged += 0 if out.converged else 1
            util = float(np.max(np.abs(out.tau[6:]) / effort_act))
        else:
            tau = torch.zeros(n, dtype=DTYPE)
            util = math.nan
        external = None
        pushing = push is not None and push.active(t)
        if pushing and push is not None:
            _, jp = tree.points_jacobian(q[None, :], push_spec)
            external = jp[0, 0].T @ torch.tensor(push.force_n, dtype=DTYPE)
        q, qd, state = plant.step(
            q,
            qd,
            tau,
            dt_s,
            external=external,
            drive=drive,
            drive_velocity=drive_velocity,
            dynamics=(m, bias, pos, vel, jac),
        )
        applied = tau + kp * (drive[2] - q) - kd * qd
        if drive_velocity is not None:
            applied = applied + kd * drive_velocity
        util = float(np.max(np.abs(applied.numpy()[6:]) / effort_act))

        qn = q.numpy()
        if joint_trace is not None:
            joint_trace.append((t + dt_s, qn[6:].copy(), applied.numpy()[6:].copy()))
        com, jcom_next, _ = com_and_jacobian(tree, q)
        com_now = (com, jcom_next)
        com_n = com.numpy()
        # The support polygon is the footprint of every sole that touches the floor, so a sole
        # rocking a millimetre or two onto its toes does not shrink it to a line.
        down = {
            c.link
            for c, z in zip(points, state.positions_m[:, 2], strict=True)
            if z <= CONTACT_GAP_M
        }
        contact = np.array([c.link in down for c in points], dtype=bool)
        if bool(contact.any()):
            margin = support_margin_m(state.positions_m[contact, :2], com_n[:2])
        else:
            margin = -math.inf
        slip = float(
            np.max(np.linalg.norm(state.positions_m[:, :2] - start_xy, axis=1))
        )
        peak_util = max(peak_util, util) if math.isfinite(util) else peak_util
        peak_slip = max(peak_slip, slip)
        min_margin = min(min_margin, margin)
        tilt = tilt_deg(qn)
        foot_r, _ = tree.link_poses(q[None, :], feet_set)
        # Angle between each sole's start "up" direction and the world's up.
        cos_feet = torch.clamp(
            torch.einsum("fj,fj->f", foot_r[0, :, 2, :], foot_up), -1.0, 1.0
        )
        foot_tilt = float(torch.rad2deg(torch.arccos(cos_feet)).max())
        peak_foot_tilt = max(peak_foot_tilt, foot_tilt)
        if fell is None:
            reason = None
            if qn[2] < fall.min_height_fraction * base_height0:
                reason = "the base dropped below "
                reason += f"{fall.min_height_fraction:.0%} of its standing height"
            elif tilt > fall.max_tilt_deg:
                reason = f"the base tilted past {fall.max_tilt_deg:g} degrees"
            elif foot_tilt > fall.max_foot_tilt_deg:
                reason = f"a foot rolled past {fall.max_foot_tilt_deg:g} degrees onto its edge"
            elif slip > fall.max_slip_m:
                reason = f"a foot slid more than {1000 * fall.max_slip_m:g} mm"
            elif not np.all(np.isfinite(qn)):
                reason = "the state became non-finite"
            if reason is not None:
                fell = {"time_s": round(t + dt_s, 4), "reason": reason}
        if k % record_every == 0 or k == steps - 1 or fell is not None:
            per_foot = []
            for foot in feet_set:
                idx = [i for i, c in enumerate(points) if c.link == foot]
                per_foot.append(round(float(state.forces_n[idx, 2].sum()), 3))
            series["time_s"].append(round(t + dt_s, 4))
            series["base_position_m"].append([round(float(v), 6) for v in qn[:3]])
            series["tilt_deg"].append(round(tilt, 4))
            series["com_m"].append([round(float(v), 6) for v in com_n])
            series["support_margin_m"].append(
                round(margin, 6) if math.isfinite(margin) else None
            )
            series["foot_normal_force_n"].append(per_foot)
            series["slip_m"].append(round(slip, 6))
            series["foot_tilt_deg"].append(round(foot_tilt, 4))
            series["torque_utilisation"].append(
                round(util, 4) if math.isfinite(util) else None
            )
            series["pushing"].append(bool(pushing))
        if fell is not None:
            break
    wall_s = time.perf_counter() - started
    final_q = q.numpy().copy()
    return {
        "controller": controller,
        "plant": plant.name,
        "stood": fell is None,
        "fell": fell,
        "duration_s": round(min(duration_s, steps * dt_s), 4),
        "steps_run": k + 1,
        "dt_s": dt_s,
        "mass_kg": round(mass, 4),
        "base_height_start_m": round(base_height0, 6),
        "final_base_position_m": [round(float(v), 6) for v in final_q[:3]],
        "final_tilt_deg": round(tilt_deg(final_q), 4),
        "min_support_margin_m": round(min_margin, 6)
        if math.isfinite(min_margin)
        else None,
        "peak_slip_m": round(peak_slip, 6),
        "peak_foot_tilt_deg": round(peak_foot_tilt, 4),
        "peak_torque_utilisation": round(peak_util, 4),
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
        "wall_time_s": round(wall_s, 3),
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
    compare_stiff_hold: bool = True,
    mujoco_check: bool = False,
    fall: FallLimits = _DEFAULT_FALL,
    sole: Mapping[str, Any] | None = None,
    joint_trace: JointTrace | None = None,
) -> dict[str, Any]:
    """Stand ``model`` (its base pinned, as imported) on the floor with the balance controller.

    ``start_joint_positions`` are internal units (rad, m) for ``model``'s moving joints; the base
    starts upright with the lowest contact point on the floor. ``push`` is optional. With
    ``compare_stiff_hold`` the stiff-hold baseline runs from the same start; with
    ``mujoco_check`` the balance controller also runs with MuJoCo as the plant. ``sole`` (a
    :func:`~piginot.robotics.soft_sole.sole_pad_law` report) makes each point's floor spring the
    sole pad's, linearised at the standing load. ``joint_trace`` (a list) receives the balance
    run's joint positions and torques at every step.
    """
    from piginot.robotics.robot_runs import to_display

    if not (0.0 < dt_s <= 0.01):
        raise ValueError(
            "dt_s must be in (0, 0.01] s: the floor contact needs a small step"
        )
    if not (0.0 < duration_s <= 10.0):
        raise ValueError("duration_s must be in (0, 10] s")
    robot = free_robot(
        model,
        feet=feet,
        start_joint_positions=start_joint_positions,
        effort_limits=effort_limits,
        ground=ground,
    )
    sole_floor: dict[str, Any] | None = None
    if sole is not None:
        ground, sole_floor = _sole_ground(sole, robot, ground)
        robot = free_robot(
            model,
            feet=feet,
            start_joint_positions=start_joint_positions,
            effort_limits=effort_limits,
            ground=ground,
        )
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
    t0 = time.perf_counter()
    native = NativeContactPlant(tree, points, ground)
    balance = simulate_stand(
        native, q0, controller="balance", joint_trace=joint_trace, **common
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
        "duration_s": duration_s,
        "dt_s": dt_s,
        "push": None
        if push is None
        else {
            "link": push.link,
            "force_n": list(push.force_n),
            "point_mm": [MM_PER_M * v for v in push.point_m],
            "start_s": push.start_s,
            "duration_s": push.duration_s,
            "impulse_n_s": round(
                float(np.linalg.norm(push.force_n)) * push.duration_s, 6
            ),
        },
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
    if mujoco_check:
        doc["mujoco"] = _mujoco_check(model, tree, points, ground, q0, balance, common)
        if sole_floor is not None:
            doc["mujoco"]["plant_info"]["sole"] = (
                "not modelled: MuJoCo's own soft contact"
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
    "stand_run",
    "BalanceController",
    "BalanceGains",
    "BalanceStep",
    "FreeRobot",
    "JointTrace",
    "free_robot",
    "MotionReference",
    "Push",
    "com_and_jacobian",
    "simulate_stand",
    "support_margin_m",
)
