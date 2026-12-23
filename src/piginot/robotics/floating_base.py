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

from piginot.robotics.joint_friction import DryFrictionStep
from piginot.robotics.rigid_body import DTYPE, KinematicTree
from piginot.robotics.robot_model import (
    IDENTITY,
    Joint,
    Link,
    RobotModel,
    Transform,
    axis_angle_matrix,
    feet_named,
)
from piginot.robotics.tree_state import TreeState, TreeStateEvaluator

FloatArray = NDArray[np.float64]
Drive = tuple[FloatArray, FloatArray, FloatArray]
"""A joint PD in the motor drivers: ``(kp, kd, q_ref)`` per coordinate, zero on the base."""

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
    """The two feet of a humanoid, from the names of its links."""
    feet = feet_named([lk.name for lk in model.links])
    if feet is not None:
        return feet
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
    pos: FloatArray, vel: FloatArray, ground: GroundContact
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Forces ``(P, 3)``, their velocity derivative ``(P, 3, 3)`` and position derivative."""
    p_count = pos.shape[0]
    pen = -pos[:, 2]
    fn = np.maximum(
        ground.stiffness_n_per_m * pen - ground.damping_n_s_per_m * vel[:, 2], 0.0
    )
    fn = np.where(pen > 0.0, fn, 0.0)
    vt = vel[:, :2]
    s = np.sqrt((vt * vt).sum(-1) + ground.smoothing_m_per_s**2)
    forces = np.empty((p_count, 3))
    forces[:, :2] = -ground.friction_mu * fn[:, None] * vt / s[:, None]
    forces[:, 2] = fn
    dv = np.zeros((p_count, 3, 3))
    dp = np.zeros((p_count, 3, 3))
    pushing = fn > 0.0
    dv[:, :2, :2] = (
        -ground.friction_mu
        * fn[:, None, None]
        * (
            np.eye(2) / s[:, None, None]
            - vt[:, :, None] * vt[:, None, :] / (s**3)[:, None, None]
        )
    )
    dv[:, 2, 2] = np.where(pushing, -ground.damping_n_s_per_m, 0.0)
    dp[:, 2, 2] = np.where(pushing, -ground.stiffness_n_per_m, 0.0)
    return forces, dv, dp


class ContactPlant:
    """What the plants share: the robot, its contact points and one evaluation of its state."""

    def __init__(
        self, tree: KinematicTree, points: Sequence[ContactPoint], ground: GroundContact
    ) -> None:
        self.tree = tree
        self.points = tuple(points)
        self.ground = ground
        self.evaluate = TreeStateEvaluator(
            tree, tuple((c.link, c.point_m) for c in self.points)
        )
        """``evaluate(q, qd)`` gives the :class:`~piginot.robotics.tree_state.TreeState`."""
        self.joint_friction = DryFrictionStep(tree.friction.numpy())

    def warm_up(self, state: TreeState, dt_s: float) -> None:
        """Load what a step needs, compiled code above all, so a run's first step is not late."""
        self.joint_friction.warm_up()


class NativeContactPlant(ContactPlant):
    """The free robot on the floor, stepped with linearly implicit contact and joint damping."""

    name: Final = "native"

    def step(
        self,
        state: TreeState,
        tau: FloatArray,
        dt_s: float,
        *,
        external: FloatArray | None = None,
        drive: Drive | None = None,
        drive_velocity: FloatArray | None = None,
    ) -> tuple[FloatArray, FloatArray, ContactState]:
        """One step of ``dt_s`` from ``state`` (this plant's :attr:`evaluate` of ``q`` and ``qd``).

        ``tau`` are generalized forces (zero on the base coordinates).
        ``external`` is an extra generalized force (a push) added to ``tau``. ``drive`` is a joint
        PD in the motor drivers, ``(kp, kd, q_ref)`` per coordinate (zero on the base): it acts as
        ``kp (q_ref - q') - kd qd'`` at the end of the step, integrated implicitly, because a drive
        runs much faster than the controller and an explicit PD on a light ankle diverges.
        ``drive_velocity`` is the drive's velocity target (zero when not given), so the damping
        term is ``kd (drive_velocity - qd')``: a torque controller uses it to have the drives track
        the velocity it planned for the end of the step.
        """
        tree = self.tree
        n = tree.n
        pos, vel = state.points_m, state.points_velocity_m_s
        jac = state.points_jacobian.reshape(-1, 3, n)
        forces, dv, dp = _ground_forces(pos, vel, self.ground)
        lhs0, rhs0 = implicit_joint_system(
            tree, state, tau, dt_s, external, drive, drive_velocity
        )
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
        dv_vel = (dv @ vel[:, :, None])[:, :, 0]

        def solve(
            act: NDArray[np.bool_],
        ) -> tuple[FloatArray, FloatArray, FloatArray]:
            w = act.astype(np.float64)
            gain_jac = ((dv + dt_s * dp) * w[:, None, None]) @ jac
            flat = state.points_jacobian
            lhs = lhs0 - dt_s * (flat.T @ gain_jac.reshape(-1, n))
            f_lin = (forces - dv_vel) * w[:, None]
            rhs = rhs0 + dt_s * (flat.T @ f_lin.reshape(-1))
            qd_new = self.joint_friction.velocities(lhs, rhs, dt_s)
            v_new = (flat @ qd_new).reshape(-1, 3)
            pushed = (
                forces
                + (dv @ (v_new - vel)[:, :, None])[:, :, 0]
                + dt_s * (dp @ v_new[:, :, None])[:, :, 0]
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
            if bool((new_active == active).all()):
                settled = True
                break
            active = new_active
            qd_next, v_next, applied = solve(active)
        if not settled:
            for _ in range(int(active.sum()) + 1):
                pulling = active & (applied[:, 2] < 0.0)
                if not bool(pulling.any()):
                    break
                active = active & ~pulling
                qd_next, v_next, applied = solve(active)
        q_next = state.q + dt_s * qd_next
        return q_next, qd_next, ContactState(applied, pos, vel)


def implicit_joint_system(
    tree: KinematicTree,
    state: TreeState,
    tau: FloatArray,
    dt_s: float,
    external: FloatArray | None,
    drive: Drive | None,
    drive_velocity: FloatArray | None,
) -> tuple[FloatArray, FloatArray]:
    """``A`` and ``r`` of the step's velocity equation ``A qd' = r`` before any floor force.

    ``A`` is the mass matrix with the joint damping and the drives' PD folded in implicitly.
    """
    soft = dt_s * tree.damping.numpy()
    gen = tau - state.bias
    if drive is not None:
        kp, kd, q_ref = drive
        soft = soft + dt_s * (kd + dt_s * kp)
        gen = gen + kp * (q_ref - state.q)
        if drive_velocity is not None:
            gen = gen + kd * drive_velocity
    if external is not None:
        gen = gen + external
    return (
        state.mass_matrix + np.diag(soft),
        state.mass_matrix @ state.qd + dt_s * gen,
    )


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
    "ContactPlant",
    "ContactPoint",
    "ContactState",
    "Drive",
    "FallLimits",
    "GroundContact",
    "NativeContactPlant",
    "foot_contact_points",
    "free_base_model",
    "guess_feet",
    "implicit_joint_system",
    "settle_height",
    "tilt_deg",
    "transform_of",
)
