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
from typing import TYPE_CHECKING, Final, NamedTuple

import numpy as np
from numpy.typing import NDArray

from piginot.robotics.compiled import COMPILED, compiled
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


class TreeState(NamedTuple):
    """The robot at one ``(q, qd)``: SI units, world axes, joint coordinates in tree order.

    The arrays are shared between the readers of a step; do not change them in place. A tuple,
    because one is made every step.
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
        ups: list[NDArray[np.intp]] = []
        while bool((up != n).any()):
            ups.append(up)
            up = up[up]
        self._ups = np.array(ups, dtype=np.intp).reshape(-1, n + 1)
        # above[k, i] = 1 when body i is body k or carries it.
        above = tree._ancestors.numpy().astype(np.float64)
        self._above = above
        self._below = above.T.copy()
        self._motion = np.zeros((n, 6, 1))
        self._motion[hinge, :3, 0] = axis[hinge]
        self._motion[slides, 3:, 0] = axis[slides]
        self._inertia = np.ascontiguousarray(tree._inertia6.numpy())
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
        self._point_mask = above[self._point_body][:, None, :].copy()

    def __call__(self, q: FloatArray, qd: FloatArray) -> TreeState:
        """Evaluate the state at ``q`` and ``qd`` (one ``(n,)`` each)."""
        q, qd = np.ascontiguousarray(q), np.ascontiguousarray(qd)
        rot, pos = _poses(q, self._basis, self._ups)
        origin = pos[self._centre]
        arm = pos - origin
        s, inertia = _about_origin(rot, arm, self._motion, self._inertia)
        mass, momentum = _masses(s, inertia, self._above, self._below, self._armature)
        vel, drift, force, bias = _forces(
            s, qd, inertia, self._above, self._below, self._gravity
        )
        body = self._point_body
        local, jac, speed, point_drift = _points(
            s,
            qd,
            vel[body],
            drift[body],
            rot[body],
            arm[body],
            self._point_offset,
            self._point_mask,
        )
        # The CoM: its Jacobian is the linear momentum each joint makes, over the mass, and its
        # drift the force that sustains the motion, over the mass.
        first = inertia.sum(axis=0)  # its lower left is -m c x, summed over the bodies
        com = np.array([first[4, 2], first[5, 0], first[3, 1]]) / self.mass_kg
        com_jac = momentum[:, 3:].T.copy() / self.mass_kg
        return TreeState(
            q=q,
            qd=qd,
            mass_matrix=mass,
            bias=bias,
            points_m=local + origin,
            points_velocity_m_s=speed.reshape(-1, 3),
            points_jacobian=jac,
            points_drift_m_s2=point_drift,
            com_m=com + origin,
            com_velocity_m_s=com_jac @ qd,
            com_jacobian=com_jac,
            com_drift_m_s2=force.sum(axis=0)[3:] / self.mass_kg,
            body_rotation=rot,
            body_position_m=pos,
            origin_m=origin,
            joint_motion=s,
            body_velocity=vel,
            body_drift=drift,
        )


def _stacked_product(a: FloatArray, b: FloatArray) -> FloatArray:
    """``a[i] @ b[i]`` for every ``i``, as loops for the compiler."""
    count, rows, inner = a.shape
    cols = b.shape[2]
    out = np.zeros((count, rows, cols))
    for i in range(count):
        for r in range(rows):
            for k in range(inner):
                left = a[i, r, k]
                for c in range(cols):
                    out[i, r, c] += left * b[i, k, c]
    return out


if TYPE_CHECKING:

    def _stacked(a: FloatArray, b: FloatArray) -> FloatArray:
        """Matrix products ``a[i] @ b[i]`` of two stacks of small matrices."""
        ...

else:
    _stacked = compiled(_stacked_product) if COMPILED else np.matmul


@compiled
def _poses(
    q: FloatArray, basis: FloatArray, ups: NDArray[np.intp]
) -> tuple[FloatArray, FloatArray]:
    """World rotation ``(n, 3, 3)`` and position ``(n, 3)`` of each moving body."""
    n = q.size
    coef = np.zeros((n + 1, 1, 4))
    coef[:, 0, 0] = 1.0
    coef[:n, 0, 1] = np.sin(q)
    coef[:n, 0, 2] = 1.0 - np.cos(q)
    coef[:n, 0, 3] = q
    pose: FloatArray = _stacked(coef, basis).reshape(n + 1, 4, 4)
    for k in range(ups.shape[0]):
        pose = _stacked(pose[ups[k]], pose)
    return pose[:n, :3, :3].copy(), pose[:n, :3, 3].copy()


@compiled
def _about_origin(
    rot: FloatArray, arm: FloatArray, motion: FloatArray, body_inertia: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Joint motions ``(n, 6)`` and body inertias ``(n, 6, 6)`` in world axes, for the bodies at
    ``arm`` from the common point."""
    n = arm.shape[0]
    # x takes a motion vector from there to the body's own frame and y the other way; forces go
    # the way of the transposes.
    lever = (arm @ _SKEW_T).reshape(n, 3, 3)
    rot_t = rot.transpose(0, 2, 1).copy()
    x = np.zeros((n, 6, 6))
    x[:, :3, :3] = rot_t
    x[:, 3:, 3:] = rot_t
    x[:, 3:, :3] = -_stacked(rot_t, lever)
    y = np.zeros((n, 6, 6))
    y[:, :3, :3] = rot
    y[:, 3:, 3:] = rot
    y[:, 3:, :3] = _stacked(lever, rot)
    inertia = _stacked(_stacked(x.transpose(0, 2, 1).copy(), body_inertia), x)
    return _stacked(y, motion).reshape(n, 6), inertia


@compiled
def _masses(
    s: FloatArray,
    inertia: FloatArray,
    above: FloatArray,
    below: FloatArray,
    armature: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """The mass matrix and the momentum ``(n, 6)`` one unit of each joint's rate makes."""
    n = s.shape[0]
    # The force of each subtree's inertia moved along its joint, on every joint above it.
    composite = (below @ inertia.reshape(n, 36)).reshape(n, 6, 6)
    momentum = _stacked(composite, s.reshape(n, 6, 1)).reshape(n, 6)
    half = (momentum @ s.T) * above
    return half + half.T - np.diag(np.diag(half)) + armature, momentum


@compiled
def _forces(
    s: FloatArray,
    qd: FloatArray,
    inertia: FloatArray,
    above: FloatArray,
    below: FloatArray,
    gravity: FloatArray,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Each body's velocity, the acceleration the motion makes on its own, the force that takes
    (a row per body), and the bias forces ``(n,)`` with gravity."""
    n = qd.size
    sq = s * qd.reshape(-1, 1)
    vel = above @ sq
    cross = (vel @ _CRM_T).reshape(n, 6, 6)  # v x
    drift = above @ _stacked(cross, sq.reshape(n, 6, 1)).reshape(n, 6)
    pull = _stacked(inertia, drift.reshape(n, 6, 1))
    spun = _stacked(inertia, vel.reshape(n, 6, 1))
    force = (pull - _stacked(cross.transpose(0, 2, 1).copy(), spun)).reshape(n, 6)
    weight = (inertia.reshape(6 * n, 6) @ gravity).reshape(n, 6)
    return vel, drift, force, ((below @ (force - weight)) * s).sum(axis=1)


@compiled
def _points(
    s: FloatArray,
    qd: FloatArray,
    vel: FloatArray,
    drift: FloatArray,
    rot: FloatArray,
    arm: FloatArray,
    offset: FloatArray,
    mask: FloatArray,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """The points' positions from the common point, Jacobian ``(3P, n)``, velocity and drift.

    ``vel``, ``drift``, ``rot`` and ``arm`` are those of each point's body, a row per point.
    """
    n, count = qd.size, arm.shape[0]
    local = arm + _stacked(rot, offset).reshape(count, 3)
    turn = local @ _SKEW_T
    turned = (turn.reshape(3 * count, 3) @ s[:, :3].T.copy()).reshape(count, 3, n)
    jac = ((s[:, 3:].T.copy() - turned) * mask).reshape(3 * count, n)
    speed = jac @ qd
    spin = (speed.reshape(count, 3) @ _SKEW_T).reshape(count, 3, 3)
    bent = _stacked(
        turn.reshape(count, 3, 3), drift[:, :3].copy().reshape(count, 3, 1)
    ) + _stacked(spin, vel[:, :3].copy().reshape(count, 3, 1))
    ahead = drift[:, 3:].copy().reshape(3 * count) - bent.reshape(3 * count)
    return local, jac, speed, ahead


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
