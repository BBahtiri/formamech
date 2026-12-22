"""A humanoid off its stand: a free-floating base, feet on the ground, contact forces from the floor.

The importer pins a humanoid's floating base (``fix_floating_base``) so the fixed-base dynamics of
:mod:`piginot.robotics.rigid_body` apply. :func:`free_base_model` takes that model and gives its
base back its six degrees of freedom as a chain of virtual joints from a ``ground`` link: three
slides along the world axes, then yaw, pitch and roll (intrinsic z-y-x). The rigid-body algorithms
then run unchanged on the free robot, with the six base coordinates first in ``q``. The virtual
bodies carry no mass, so the robot's inertia is exactly that of the file.

Euler angles are singular at a pitch of 90 degrees. A standing or walking robot never gets close;
runs stop and report a fall well before (see :class:`FallLimits`), so the singularity stays outside
the region a run can reach. This is the documented scope, not a quaternion base.

The ground is the plane ``z = 0``. :class:`NativeContactPlant` puts compliant point contacts on the
feet: a spring and damper normal to the floor and smoothed Coulomb friction along it,
``Ft = -mu Fn vt / sqrt(|vt|^2 + v_s^2)``. Contact damping, friction and stiffness are integrated
linearly implicitly with the joint damping, so a stiff floor stays stable at a millisecond step.
The joints' own dry friction acts in the same solve (:mod:`piginot.robotics.joint_friction`).
The smoothing velocity ``v_s`` lets a loaded foot creep at about ``v_s * |Ft| / (mu Fn)``; runs
report the foot slip so that creep is visible, not hidden.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
import torch
from numpy.typing import NDArray

from piginot.robotics.joint_friction import solve_with_dry_friction
from piginot.robotics.rigid_body import DTYPE, KinematicTree, Tensor
from piginot.robotics.robot_model import (
    IDENTITY,
    Joint,
    Link,
    RobotModel,
    Transform,
    axis_angle_matrix,
)

FloatArray = NDArray[np.float64]

GROUND_LINK: Final = "ground"
FREE_BASE_JOINTS: Final = (
    "base_x",
    "base_y",
    "base_z",
    "base_yaw",
    "base_pitch",
    "base_roll",
)
_AXES: Final = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


def free_base_model(model: RobotModel) -> RobotModel:
    """The robot with a free-floating base: six virtual joints from ``ground`` to its base link."""
    taken = {lk.name for lk in model.links} | {j.name for j in model.joints}
    virtual_links = [GROUND_LINK] + [f"{n}_frame" for n in FREE_BASE_JOINTS[:-1]]
    clash = [n for n in (*virtual_links, *FREE_BASE_JOINTS) if n in taken]
    if clash:
        raise ValueError(
            "the robot already has links or joints named like the free base: "
            + ", ".join(clash)
        )
    links = [Link(n) for n in virtual_links]
    joints: list[Joint] = []
    chain = [*virtual_links[1:], model.base_link]
    parent = GROUND_LINK
    for k, name in enumerate(FREE_BASE_JOINTS):
        axis = _AXES[k] if k < 3 else _AXES[(2, 1, 0)[k - 3]]
        joints.append(
            Joint(
                name=name,
                kind="prismatic" if k < 3 else "continuous",
                parent=parent,
                child=chain[k],
                origin=IDENTITY,
                axis=axis,
            )
        )
        parent = chain[k]
    return RobotModel(
        name=model.name,
        base_link=GROUND_LINK,
        links=(*links, *model.links),
        joints=(*joints, *model.joints),
        source=model.source,
        warnings=model.warnings,
        mounted_parts=model.mounted_parts,
    )


@dataclass(frozen=True, slots=True)
class ContactPoint:
    """A point on a link (link frame, metres) that can touch the floor."""

    link: str
    point_m: tuple[float, float, float]


def foot_contact_points(
    model: RobotModel, feet: Sequence[str]
) -> tuple[ContactPoint, ...]:
    """Contact points on each foot: the bottom of its collision spheres, or of its boxes.

    Sphere centres are moved down by their radius along the link's z axis, which points up when
    the robot stands. Boxes give their four lower corners. A foot with neither is refused, so a run
    never stands on points nobody chose.
    """
    out: list[ContactPoint] = []
    for foot in feet:
        link = model.link(foot)
        found: list[ContactPoint] = []
        for g in link.collision or link.geometry:
            if g.kind == "sphere":
                c = g.origin.p
                found.append(
                    ContactPoint(
                        foot, (float(c[0]), float(c[1]), float(c[2] - g.size_m[0]))
                    )
                )
            elif g.kind == "box":
                hx, hy, hz = (0.5 * float(v) for v in g.size_m[:3])
                for sx in (-1.0, 1.0):
                    for sy in (-1.0, 1.0):
                        p = g.origin.apply(np.array([sx * hx, sy * hy, -hz]))
                        found.append(
                            ContactPoint(foot, (float(p[0]), float(p[1]), float(p[2])))
                        )
        if len(found) < 3:
            raise ValueError(
                f"foot {foot!r} has no collision spheres or box to stand on (it needs at least "
                "three contact points); give the contact points explicitly"
            )
        out.extend(found)
    return tuple(out)


def guess_feet(model: RobotModel) -> tuple[str, ...]:
    """The two feet of a humanoid: links named like an ankle-roll or foot link, else the leaves lowest down."""
    names = [lk.name for lk in model.links]
    for key in ("ankle_roll", "foot", "ankle"):
        hits = [n for n in names if key in n.lower()]
        if len(hits) == 2:
            return (min(hits), max(hits))
    raise ValueError(
        "could not tell which links are the feet; give them with feet (for example "
        "['left_ankle_roll_link', 'right_ankle_roll_link']), or import a humanoid first (the "
        "built-in demo_biped_12dof, or a G1 or H1 with fix_floating_base)"
    )


@dataclass(frozen=True, slots=True)
class GroundContact:
    """The floor: penalty stiffness and damping per contact point, friction and its smoothing."""

    stiffness_n_per_m: float = 2.0e5
    damping_n_s_per_m: float = 2.0e3
    friction_mu: float = 0.8
    smoothing_m_per_s: float = 2.0e-3

    def __post_init__(self) -> None:
        for name in (
            "stiffness_n_per_m",
            "damping_n_s_per_m",
            "friction_mu",
            "smoothing_m_per_s",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be positive")


@dataclass(frozen=True, slots=True)
class ContactState:
    """Contact forces the floor puts on each point (N, world), and where the points are."""

    forces_n: FloatArray  # (P, 3)
    positions_m: FloatArray  # (P, 3)
    velocities_m_per_s: FloatArray  # (P, 3)

    @property
    def in_contact(self) -> NDArray[np.bool_]:
        return np.asarray(self.forces_n[:, 2] > 0.0)


def _ground_forces(
    pos: Tensor, vel: Tensor, ground: GroundContact
) -> tuple[Tensor, Tensor, Tensor]:
    """Forces ``(P, 3)``, their velocity derivative ``(P, 3, 3)`` and position derivative."""
    p_count = pos.shape[0]
    pen = -pos[:, 2]
    active = pen > 0.0
    fn = torch.clamp(
        ground.stiffness_n_per_m * pen - ground.damping_n_s_per_m * vel[:, 2], min=0.0
    )
    fn = torch.where(active, fn, torch.zeros_like(fn))
    vt = vel[:, :2]
    s = torch.sqrt((vt * vt).sum(-1) + ground.smoothing_m_per_s**2)
    ft = -ground.friction_mu * fn[:, None] * vt / s[:, None]
    forces = torch.cat([ft, fn[:, None]], dim=1)
    dv = torch.zeros(p_count, 3, 3, dtype=DTYPE)
    dp = torch.zeros(p_count, 3, 3, dtype=DTYPE)
    pushing = fn > 0.0
    eye2 = torch.eye(2, dtype=DTYPE)
    jt = (
        -ground.friction_mu
        * fn[:, None, None]
        * (
            eye2 / s[:, None, None]
            - vt[:, :, None] * vt[:, None, :] / (s**3)[:, None, None]
        )
    )
    dv[:, :2, :2] = jt
    dv[:, 2, 2] = torch.where(
        pushing, torch.full_like(fn, -ground.damping_n_s_per_m), 0.0
    )
    dp[:, 2, 2] = torch.where(
        pushing, torch.full_like(fn, -ground.stiffness_n_per_m), 0.0
    )
    return forces, dv, dp


class NativeContactPlant:
    """The free robot on the floor, stepped with linearly implicit contact and joint damping."""

    name: Final = "native"

    def __init__(
        self, tree: KinematicTree, points: Sequence[ContactPoint], ground: GroundContact
    ) -> None:
        self.tree = tree
        self.points = tuple(points)
        self.ground = ground
        self._spec = tuple((c.link, c.point_m) for c in self.points)

    @staticmethod
    def _max_resolves(active: Tensor) -> int:
        return int(active.sum()) + 1

    def contact_kinematics(
        self, q: Tensor, qd: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Positions ``(P, 3)``, velocities ``(P, 3)`` and Jacobians ``(P, 3, n)`` of the points."""
        pos, jac = self.tree.points_jacobian(q[None, :], self._spec)
        jac = jac[0]
        return pos[0], torch.einsum("pin,n->pi", jac, qd), jac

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
    ) -> tuple[Tensor, Tensor, ContactState]:
        """One step of ``dt_s``: ``tau`` are generalized forces (zero on the base coordinates).

        ``external`` is an extra generalized force (a push) added to ``tau``. ``drive`` is a joint
        PD in the motor drivers, ``(kp, kd, q_ref)`` per coordinate (zero on the base): it acts as
        ``kp (q_ref - q') - kd qd'`` at the end of the step, integrated implicitly, because a drive
        runs much faster than the controller and an explicit PD on a light ankle diverges.
        ``drive_velocity`` is the drive's velocity target (zero when not given), so the damping
        term is ``kd (drive_velocity - qd')``: a torque controller uses it to have the drives track
        the velocity it planned for the end of the step. ``dynamics`` passes ``(M, bias, contact
        positions, velocities, Jacobians)`` at this state when the caller already computed them.
        """
        tree = self.tree
        if dynamics is None:
            m = tree.mass_matrix(q[None, :])[0]
            bias = tree.bias_forces(q[None, :], qd[None, :])[0]
            pos, vel, jac = self.contact_kinematics(q, qd)
        else:
            m, bias, pos, vel, jac = dynamics
        forces, dv, dp = _ground_forces(pos, vel, self.ground)
        lhs0 = m + dt_s * torch.diag(tree.damping)
        gen0 = tau - bias
        if drive is not None:
            kp, kd, q_ref = drive
            lhs0 = lhs0 + dt_s * torch.diag(kd + dt_s * kp)
            gen0 = gen0 + kp * (q_ref - q)
            if drive_velocity is not None:
                gen0 = gen0 + kd * drive_velocity
        if external is not None:
            gen0 = gen0 + external
        # The floor force at the end of the step, linearised:
        # F' = F0 + dF/dv (J qd' - v) + dF/dp dt J qd'. The floor only pushes, so the points
        # that push are found as an active set: a point whose linearised normal force at the end
        # of the step turns negative is leaving the floor and is dropped; a point in the floor
        # that was dropped but would push given the new solution comes back. If the set has not
        # settled after a few rounds, points are only dropped from then on, so the floor never
        # pulls on a foot and a loaded point does not sink through it unopposed.
        candidate = -pos[:, 2] > 0.0
        active = forces[:, 2] > 0.0
        k_floor = self.ground.stiffness_n_per_m
        c_floor = self.ground.damping_n_s_per_m

        def solve(act: Tensor) -> tuple[Tensor, Tensor, Tensor]:
            w = act.to(DTYPE)
            gain = (dv + dt_s * dp) * w[:, None, None]
            lhs = lhs0 - dt_s * torch.einsum("pin,pij,pjm->nm", jac, gain, jac)
            f_lin = (forces - torch.einsum("pij,pj->pi", dv, vel)) * w[:, None]
            gen = gen0 + torch.einsum("pin,pi->n", jac, f_lin)
            rhs = m @ qd + dt_s * gen
            if tree.has_friction:
                qd_new = solve_with_dry_friction(
                    lhs[None], rhs[None], dt_s * tree.friction
                )[0][0]
            else:
                qd_new = torch.linalg.solve(lhs, rhs)
            v_new = torch.einsum("pin,n->pi", jac, qd_new)
            pushed = (
                forces
                + torch.einsum("pij,pj->pi", dv, v_new - vel)
                + dt_s * torch.einsum("pij,pj->pi", dp, v_new)
            ) * w[:, None]
            return qd_new, v_new, pushed

        qd_next, v_next, applied = solve(active)
        settled = False
        for _ in range(4):
            # What a point in the floor would push with given this solution: its spring and
            # damper at the end of the step.
            would_push = (
                k_floor * (-pos[:, 2] - dt_s * v_next[:, 2]) - c_floor * v_next[:, 2]
            )
            new_active = (active & (applied[:, 2] >= 0.0)) | (
                candidate & ~active & (would_push > 0.0)
            )
            if bool(torch.equal(new_active, active)):
                settled = True
                break
            active = new_active
            qd_next, v_next, applied = solve(active)
        if not settled:
            for _ in range(self._max_resolves(active)):
                pulling = active & (applied[:, 2] < 0.0)
                if not bool(pulling.any()):
                    break
                active = active & ~pulling
                qd_next, v_next, applied = solve(active)
        q_next = q + dt_s * qd_next
        state = ContactState(
            forces_n=applied.detach().numpy().copy(),
            positions_m=pos.detach().numpy().copy(),
            velocities_m_per_s=vel.detach().numpy().copy(),
        )
        return q_next, qd_next, state


def settle_height(
    tree: KinematicTree, points: Sequence[ContactPoint], q: FloatArray
) -> float:
    """Base height ``base_z`` that puts the lowest contact point on the floor at ``q``."""
    spec = tuple((c.link, c.point_m) for c in points)
    pos, _ = tree.points_jacobian(torch.as_tensor(q, dtype=DTYPE)[None, :], spec)
    return float(q[2] - pos[0, :, 2].min())


@dataclass(frozen=True, slots=True)
class FallLimits:
    """When a run counts as a fall: base too low or tilted too far, a foot sliding or rolled over.

    A foot rolled more than ``max_foot_tilt_deg`` stands on an edge of its sole, not on the sole,
    so a standing controller has lost its support there even if the base has not dropped yet.
    """

    min_height_fraction: float = 0.6
    max_tilt_deg: float = 45.0
    max_slip_m: float = 0.05
    max_foot_tilt_deg: float = 20.0


def tilt_deg(q: FloatArray) -> float:
    """Angle between the base's z axis and the world's, from the base's yaw-pitch-roll."""
    pitch, roll = float(q[4]), float(q[5])
    return math.degrees(
        math.acos(max(-1.0, min(1.0, math.cos(pitch) * math.cos(roll))))
    )


def transform_of(q: FloatArray) -> Transform:
    """World pose of the base link from the six base coordinates."""
    r = (
        axis_angle_matrix((0.0, 0.0, 1.0), float(q[3]))
        @ axis_angle_matrix((0.0, 1.0, 0.0), float(q[4]))
        @ axis_angle_matrix((1.0, 0.0, 0.0), float(q[5]))
    )
    return Transform.from_arrays(r, np.asarray(q[:3], dtype=np.float64))


__all__ = (
    "FREE_BASE_JOINTS",
    "GROUND_LINK",
    "ContactPoint",
    "ContactState",
    "FallLimits",
    "GroundContact",
    "NativeContactPlant",
    "foot_contact_points",
    "free_base_model",
    "guess_feet",
    "settle_height",
    "tilt_deg",
    "transform_of",
)
