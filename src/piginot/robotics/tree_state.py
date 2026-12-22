"""One robot state, evaluated once: everything a whole-body control step needs, in one pass.

A humanoid's control step asks for the mass matrix, the bias forces, the contact points with their
Jacobian and drift, and the centre of mass with its own. :class:`~piginot.robotics.rigid_body.\
KinematicTree` gives each of them for a batch of configurations and with gradients; for a single
configuration most of its time goes into starting many tiny tensor operations. This module
computes the same numbers for one ``(q, qd)`` in NumPy, sharing what they have in common, fast
enough for a 2 ms control loop:

* **Poses** come from pointer doubling: every joint transform is multiplied with that of its
  parent, then of its grandparent, then four up, so a chain of 16 joints takes 4 stacked products.
* **Everything else** is written in world axes about one common point (the origin of the heaviest
  body, so the numbers stay well scaled wherever the robot has walked to). There, a sum over a
  body's ancestors or over its subtree is one product with the tree's ancestor matrix, and the
  recursions of the RNEA and the CRBA (Featherstone, *Rigid Body Dynamics Algorithms*, 2008)
  become a few matrix products.

The spatial vectors are ordered ``[angular; linear]`` as in the rest of the package. The results
are those of the tree to rounding; the tests hold the two together.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

from piginot.robotics.rigid_body import (
    _CRM_MAP,
    _SKEW_MAP,
    STANDARD_GRAVITY_M_S2,
    KinematicTree,
)

FloatArray = NDArray[np.float64]
PointSpec = Sequence[tuple[str, tuple[float, float, float]]]

_SKEW_T: Final[FloatArray] = _SKEW_MAP.numpy().T.copy()
_CRM_T: Final[FloatArray] = _CRM_MAP.numpy().T.copy()
_GRAVITY: Final[FloatArray] = np.array(STANDARD_GRAVITY_M_S2, dtype=np.float64)


@dataclass(frozen=True, slots=True)
class TreeState:
    """The robot at one ``(q, qd)``: SI units, world axes, joint coordinates in tree order.

    The arrays are shared between the readers of a step; do not change them in place.
    """

    q: FloatArray  # (n,)
    qd: FloatArray  # (n,)
    mass_matrix: FloatArray  # (n, n), rotor armature included
    bias: FloatArray  # (n,) gravity, Coriolis and centrifugal forces (no joint damping)
    points_m: FloatArray  # (P, 3)
    points_velocity_m_s: FloatArray  # (P, 3)
    points_jacobian: FloatArray  # (3P, n), point after point
    points_drift_m_s2: FloatArray  # (3P,) acceleration of the points at qdd = 0
    com_m: FloatArray  # (3,)
    com_velocity_m_s: FloatArray  # (3,)
    com_jacobian: FloatArray  # (3, n)
    com_drift_m_s2: FloatArray  # (3,) acceleration of the CoM at qdd = 0
    body_rotation: FloatArray  # (n, 3, 3) world rotation of each moving body
    body_position_m: FloatArray  # (n, 3)
    # Spatial vectors [angular; linear] about ``origin_m``, for :class:`LinkMotion`:
    origin_m: FloatArray  # (3,)
    joint_motion: FloatArray  # (n, 6) what one unit of each joint's rate moves
    body_velocity: FloatArray  # (n, 6)
    body_drift: FloatArray  # (n, 6) acceleration of each body at qdd = 0


class TreeStateEvaluator:
    """``tree`` and a set of link points compiled for :class:`TreeState` evaluations."""

    def __init__(self, tree: KinematicTree, points: PointSpec = ()) -> None:
        n = tree.n
        if n == 0:
            raise ValueError("the robot has no moving joint")
        self.n = n
        self.mass_kg = float(sum(b.mass_kg for b in tree.body_inertia))
        if self.mass_kg <= 0.0:
            raise ValueError("the robot's moving bodies carry no mass")
        rot, pos = tree.joint_frames
        axis = np.array([j.axis for j in tree.model.moving_joints], dtype=np.float64)
        slides = np.array([j.kind == "prismatic" for j in tree.model.moving_joints])
        k = (axis @ _SKEW_T).reshape(n, 3, 3)
        # Joint transform = constant + sin * A + (1 - cos) * B + travel * C, as 4 x 4 matrices.
        # Row n is the fixed base: the identity, which every root's parent index points to.
        basis = np.zeros((n + 1, 4, 4, 4))
        basis[:, 0] = np.eye(4)
        basis[:n, 0, :3, :3] = rot
        basis[:n, 0, :3, 3] = pos
        hinge = ~slides
        basis[:n, 1, :3, :3] = np.where(hinge[:, None, None], rot @ k, 0.0)
        basis[:n, 2, :3, :3] = np.where(hinge[:, None, None], rot @ k @ k, 0.0)
        basis[:n, 3, :3, 3] = np.where(
            slides[:, None], (rot @ axis[:, :, None])[..., 0], 0
        )
        self._basis = basis.reshape(n + 1, 4, 16)
        up = np.array([n if p < 0 else p for p in tree.parent] + [n])
        self._ups: list[NDArray[np.intp]] = []
        while bool((up != n).any()):
            self._ups.append(up)
            up = up[up]
        # above[k, i] = 1 when body i is body k or carries it.
        above = tree._ancestors.numpy().astype(np.float64)
        self._above = above
        self._below = above.T.copy()
        self._motion = np.zeros((n, 6, 1))
        self._motion[hinge, :3, 0] = axis[hinge]
        self._motion[slides, 3:, 0] = axis[slides]
        self._inertia = tree._inertia6.numpy()
        self._centre = int(np.argmax([b.mass_kg for b in tree.body_inertia]))
        self._armature = np.diag(tree.armature.numpy())
        self._gravity = np.array([0.0, 0.0, 0.0, *STANDARD_GRAVITY_M_S2])
        bodies: list[int] = []
        offsets: list[FloatArray] = []
        for link, local in points:
            frame = tree.frames[link]
            if frame.body < 0:
                raise ValueError(f"the point on {link!r} does not move with the robot")
            bodies.append(frame.body)
            offsets.append(frame.offset.apply(np.asarray(local, dtype=np.float64)))
        self._point_body = np.array(bodies, dtype=np.intp)
        self._point_offset = np.array(offsets, dtype=np.float64).reshape(-1, 3, 1)
        self._point_mask = above[self._point_body][:, None, :]

    def __call__(self, q: FloatArray, qd: FloatArray) -> TreeState:
        """Evaluate the state at ``q`` and ``qd`` (one ``(n,)`` each)."""
        n = self.n
        coef = np.empty((n + 1, 1, 4))
        coef[:, 0, 0] = 1.0
        coef[n, 0, 1:] = 0.0
        coef[:n, 0, 1] = np.sin(q)
        coef[:n, 0, 2] = 1.0 - np.cos(q)
        coef[:n, 0, 3] = q
        pose: FloatArray = (coef @ self._basis).reshape(n + 1, 4, 4)
        for up in self._ups:
            pose = pose[up] @ pose
        rot = pose[:n, :3, :3]
        pos = pose[:n, :3, 3]
        origin = pos[self._centre]
        arm = pos - origin
        # x takes a motion vector from world axes about ``origin`` to the body's own frame and
        # y the other way; forces go the way of the transposes.
        lever = (arm @ _SKEW_T).reshape(n, 3, 3)
        rot_t = rot.transpose(0, 2, 1)
        x = np.zeros((n, 6, 6))
        x[:, :3, :3] = x[:, 3:, 3:] = rot_t
        x[:, 3:, :3] = -rot_t @ lever
        y = np.zeros((n, 6, 6))
        y[:, :3, :3] = y[:, 3:, 3:] = rot
        y[:, 3:, :3] = lever @ rot
        s_col = y @ self._motion
        s = s_col[:, :, 0]
        inertia = x.transpose(0, 2, 1) @ self._inertia @ x

        # Mass matrix: the force of each subtree's inertia moved along its joint, on every joint
        # above it.
        composite = (self._below @ inertia.reshape(n, 36)).reshape(n, 6, 6)
        momentum = (composite @ s_col)[:, :, 0]
        half = (momentum @ s.T) * self._above
        mass = half + half.T
        mass.flat[:: n + 1] *= 0.5
        mass += self._armature

        # Bias: velocities and the accelerations the motion makes on its own, then the forces.
        sq = s * qd[:, None]
        vel = self._above @ sq
        cross = (vel @ _CRM_T).reshape(n, 6, 6)  # v x
        drift = self._above @ (cross @ sq[:, :, None])[:, :, 0]
        force = (
            inertia @ drift[:, :, None]
            - cross.transpose(0, 2, 1) @ (inertia @ vel[:, :, None])
        )[:, :, 0]
        weight = inertia @ self._gravity
        bias = ((self._below @ (force - weight)) * s).sum(1)

        # The CoM: its Jacobian is the linear momentum each joint makes, over the mass, and its
        # drift the force that sustains the motion, over the mass.
        total = self.mass_kg
        first = inertia[:, 3:, :3].sum(0)  # -m c x, summed over the bodies
        com = np.array([first[1, 2], first[2, 0], first[0, 1]]) / total
        com_jac = momentum[:, 3:].T / total
        com_drift = force[:, 3:].sum(0) / total

        # Points on the links.
        body = self._point_body
        local = arm[body] + (rot[body] @ self._point_offset)[:, :, 0]
        s_ang, s_lin = s[:, :3].T, s[:, 3:].T
        turn = (local @ _SKEW_T).reshape(-1, 3, 3)
        jac = (s_lin - turn @ s_ang) * self._point_mask
        jac_flat = jac.reshape(-1, n)
        speed = jac_flat @ qd
        v_b, a_b = vel[body], drift[body]
        spin = (speed.reshape(-1, 3) @ _SKEW_T).reshape(-1, 3, 3)
        point_drift = (
            a_b[:, 3:, None] - turn @ a_b[:, :3, None] - spin @ v_b[:, :3, None]
        ).reshape(-1)
        return TreeState(
            q=q,
            qd=qd,
            mass_matrix=mass,
            bias=bias,
            points_m=local + origin,
            points_velocity_m_s=speed.reshape(-1, 3),
            points_jacobian=jac_flat,
            points_drift_m_s2=point_drift,
            com_m=com + origin,
            com_velocity_m_s=com_jac @ qd,
            com_jacobian=com_jac,
            com_drift_m_s2=com_drift,
            body_rotation=rot,
            body_position_m=pos,
            origin_m=origin,
            joint_motion=s,
            body_velocity=vel,
            body_drift=drift,
        )


class LinkMotion:
    """How one link moves, read from a :class:`TreeState` and the joints' accelerations.

    The same three vectors as :meth:`~piginot.robotics.rigid_body.KinematicTree.link_motion`, in
    the link's own frame: its angular velocity, its angular acceleration, and the acceleration of
    its origin minus gravity.
    """

    def __init__(self, tree: KinematicTree, link: str) -> None:
        frame = tree.frames[link]
        if frame.body < 0:
            raise ValueError(f"link {link!r} does not move with the robot")
        self._body = frame.body
        self._rot = np.asarray(frame.offset.r, dtype=np.float64)
        self._pos = np.asarray(frame.offset.p, dtype=np.float64)
        self._above = tree._ancestors.numpy()[frame.body].astype(np.float64)

    def __call__(
        self, state: TreeState, qdd: FloatArray
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        body = self._body
        turn = state.body_rotation[body]
        p = state.body_position_m[body] + turn @ self._pos - state.origin_m
        vel = state.body_velocity[body]
        acc = state.body_drift[body] + (self._above * qdd) @ state.joint_motion
        omega, alpha = vel[:3], acc[:3]
        v_p = vel[3:] + _cross(omega, p)
        a_p = acc[3:] + _cross(alpha, p) + _cross(omega, v_p)
        to_link = turn @ self._rot
        return omega @ to_link, alpha @ to_link, (a_p - _GRAVITY) @ to_link


def _cross(a: FloatArray, b: FloatArray) -> FloatArray:
    (x, y, z), (u, v, w) = a.tolist(), b.tolist()
    return np.array([y * w - z * v, z * u - x * w, x * v - y * u])


__all__ = ("LinkMotion", "PointSpec", "TreeState", "TreeStateEvaluator")
