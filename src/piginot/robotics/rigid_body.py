"""Kinematics and rigid-body dynamics of a fixed-base robot, batched in PyTorch (float64).

A :class:`~piginot.robotics.robot_model.RobotModel` is compiled once into a
:class:`KinematicTree`: one rigid body per moving joint, with every link that hangs on fixed
joints lumped into the body that carries it (masses and inertias by the parallel-axis theorem).
On that tree:

* :meth:`KinematicTree.link_poses` and :meth:`KinematicTree.point_jacobian` give forward
  kinematics and the geometric Jacobian of any point on any link;
* :meth:`KinematicTree.inverse_dynamics` is the recursive Newton-Euler algorithm (RNEA);
* :meth:`KinematicTree.mass_matrix` is the composite rigid-body algorithm (CRBA);
* :meth:`KinematicTree.forward_dynamics` solves ``M(q) qdd = tau - b(q, qd) - D qd`` with a
  Cholesky factorisation, which also tells a robot with a massless moving body apart: its mass
  matrix is singular and the call is refused, naming the body, instead of returning a number.

The algorithms are those of Featherstone, *Rigid Body Dynamics Algorithms* (2008), written with
spatial (6D) vectors ordered ``[angular; linear]``. Every function takes a batch of configurations
``(B, n)`` (or one ``(n,)``) so a controller or a safety filter can evaluate many candidates at once,
and every operation is differentiable by autograd.

Scope: a fixed base, revolute, continuous and prismatic joints, viscous joint damping and rotor
armature, and in :func:`semi_implicit_euler_step` dry (Coulomb) joint friction. Joint flexibility
and contact are not modelled here.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

import numpy as np
import torch
from numpy.typing import NDArray

from piginot.robotics.joint_friction import solve_with_dry_friction
from piginot.robotics.robot_model import (
    IDENTITY,
    Inertial,
    RobotModel,
    Transform,
)

FloatArray = NDArray[np.float64]
Tensor = torch.Tensor
DTYPE: Final = torch.float64
STANDARD_GRAVITY_M_S2: Final = (0.0, 0.0, -9.80665)


class DynamicsUnavailableError(ValueError):
    """The robot's mass properties cannot support a dynamics result."""


# _SKEW_MAP @ v lists the nine entries of the cross-product matrix of v, row by row.
_SKEW_MAP: Final = torch.tensor(
    [
        [0.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
    ],
    dtype=DTYPE,
)


def _skew(v: Tensor) -> Tensor:
    """Batched cross-product matrix: ``(..., 3) -> (..., 3, 3)``."""
    lift = _SKEW_MAP.to(dtype=v.dtype, device=v.device)
    return (v @ lift.T).reshape(*v.shape[:-1], 3, 3)


def _cross(a: Tensor, b: Tensor) -> Tensor:
    """Batched 3D cross product ``a x b`` over the last axis."""
    return torch.cross(a, b, dim=-1)


def _plucker(rot: Tensor, pos: Tensor) -> Tensor:
    """Motion transform from a parent frame to a child frame at ``(rot, pos)`` in the parent.

    ``rot (..., 3, 3)`` maps child coordinates to parent coordinates and ``pos (..., 3)`` is the
    child origin in the parent. Returns ``X (..., 6, 6)`` with ``v_child = X @ v_parent``.
    """
    rt = rot.transpose(-1, -2)
    zero = torch.zeros_like(rt)
    top = torch.cat((rt, zero), -1)
    bottom = torch.cat((-rt @ _skew(pos), rt), -1)
    return torch.cat((top, bottom), -2)


def _crm_map() -> Tensor:
    """``(36, 6)`` map from a motion vector to the entries of its cross-product matrix."""
    out = torch.zeros(6, 6, 6, dtype=DTYPE)
    skew = _SKEW_MAP.reshape(3, 3, 3)
    out[:3, :3, :3] = skew
    out[3:, :3, 3:] = skew
    out[3:, 3:, :3] = skew
    return out.reshape(36, 6)


_CRM_MAP: Final = _crm_map()


def _crm(v: Tensor) -> Tensor:
    """Spatial motion cross-product matrix ``v x`` for ``v (..., 6)``: ``[[w x, 0], [u x, w x]]``."""
    lift = _CRM_MAP.to(dtype=v.dtype, device=v.device)
    return (v @ lift.T).reshape(*v.shape[:-1], 6, 6)


def spatial_inertia(inertial: Inertial) -> FloatArray:
    """6x6 spatial inertia about the link origin, in the link frame."""
    m = inertial.mass_kg
    c = np.asarray(inertial.com_m, dtype=np.float64)
    cx = np.array([[0.0, -c[2], c[1]], [c[2], 0.0, -c[0]], [-c[1], c[0], 0.0]])
    out = np.zeros((6, 6), dtype=np.float64)
    out[:3, :3] = np.asarray(inertial.inertia_kg_m2) + m * (cx @ cx.T)
    out[:3, 3:] = m * cx
    out[3:, :3] = m * cx.T
    out[3:, 3:] = m * np.eye(3)
    return out


@dataclass(frozen=True, slots=True)
class LinkFrame:
    """Where a link sits: on moving body ``body`` (-1 = the fixed base) at a fixed offset."""

    body: int
    offset: Transform


class KinematicTree:
    """A robot model compiled for batched kinematics and dynamics."""

    def __init__(
        self,
        model: RobotModel,
        *,
        payload_link: str | None = None,
        payload_point_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
        device: str | torch.device = "cpu",
    ) -> None:
        """Compile ``model``. A payload point fixed on ``payload_link`` (its mass is given per call,
        so a batch can try several payload masses at once) is optional."""
        self.model = model
        self.device = torch.device(device)
        moving = model.moving_joints
        self.n = len(moving)
        self.joint_names = tuple(j.name for j in moving)
        index = {j.name: k for k, j in enumerate(moving)}
        frames: dict[str, LinkFrame] = {model.base_link: LinkFrame(-1, IDENTITY)}
        body_inertia: list[Inertial] = [Inertial() for _ in moving]
        parent: list[int] = [-1] * self.n
        tree_r = np.zeros((self.n, 3, 3), dtype=np.float64)
        tree_p = np.zeros((self.n, 3), dtype=np.float64)
        for j in model.joint_order:
            up = frames[j.parent]
            if j.moving:
                k = index[j.name]
                parent[k] = up.body
                tf = up.offset.compose(j.origin)
                tree_r[k], tree_p[k] = tf.r, tf.p
                frames[j.child] = LinkFrame(k, IDENTITY)
            else:
                frames[j.child] = LinkFrame(up.body, up.offset.compose(j.origin))
            where = frames[j.child]
            inertial = model.link(j.child).inertial
            if where.body >= 0 and inertial.mass_kg > 0.0:
                body_inertia[where.body] = body_inertia[where.body].combined(
                    inertial.transformed(where.offset)
                )
        self.frames: Mapping[str, LinkFrame] = frames
        self.parent = tuple(parent)
        self.body_inertia = tuple(body_inertia)
        self.body_names = tuple(j.child for j in moving)
        #: Each joint's frame in the frame of the joint it hangs on: ``(n, 3, 3)``, ``(n, 3)``.
        self.joint_frames = (tree_r, tree_p)
        self._tree_r = torch.tensor(tree_r, dtype=DTYPE, device=self.device)
        self._tree_p = torch.tensor(tree_p, dtype=DTYPE, device=self.device)
        self._axis = torch.tensor(
            np.array([j.axis for j in moving], dtype=np.float64).reshape(self.n, 3),
            dtype=DTYPE,
            device=self.device,
        )
        self._prismatic = tuple(j.kind == "prismatic" for j in moving)
        s = np.zeros((self.n, 6), dtype=np.float64)
        for k, j in enumerate(moving):
            if j.kind == "prismatic":
                s[k, 3:] = j.axis
            else:
                s[k, :3] = j.axis
        self._s = torch.tensor(s, dtype=DTYPE, device=self.device)
        # Joint motion precomputed for all joints at once: a hinge turns by Rodrigues' formula
        # about its axis (k, k^2 the axis cross-product matrix and its square), a slider moves
        # along its axis in the parent body frame.
        hinge = np.array([not p for p in self._prismatic], dtype=np.float64)
        self._hinge = torch.tensor(hinge, dtype=DTYPE, device=self.device)
        self._slide = 1.0 - self._hinge
        k_axis = _skew(self._axis)
        self._k_axis = k_axis
        self._k_axis2 = k_axis @ k_axis
        self._slide_dir = (self._tree_r @ self._axis[:, :, None])[..., 0]
        self._eye3 = torch.eye(3, dtype=DTYPE, device=self.device)
        self._prismatic_mask = torch.tensor(
            self._prismatic, dtype=torch.bool, device=self.device
        )
        # Where the CRBA's entries go in the flattened mass matrix, in the order it makes them:
        # bodies from the last to the first, each with its own subtree (itself first, then its
        # children's subtrees in the order they were carried up). Off-diagonal entries also go
        # to their mirror image.
        subtree: list[list[int]] = [[k] for k in range(self.n)]
        flat: list[int] = []
        mirror: list[int] = []
        pick: list[int] = []
        for k in range(self.n - 1, -1, -1):
            for d in subtree[k]:
                if d != k:
                    pick.append(len(flat))
                    mirror.append(k * self.n + d)
                flat.append(d * self.n + k)
            if parent[k] >= 0:
                subtree[parent[k]] = subtree[parent[k]] + subtree[k]
        self._mass_index = torch.tensor(flat, dtype=torch.long, device=self.device)
        self._mass_mirror_index = torch.tensor(
            mirror, dtype=torch.long, device=self.device
        )
        self._mass_mirror_pick = torch.tensor(
            pick, dtype=torch.long, device=self.device
        )
        self._poses_memo: tuple[Tensor, Tensor, Tensor] | None = None
        # Body index, offset in the body, ancestor mask and "on the fixed base" flag per point
        # set, so repeated Jacobians of the same points (feet, CoMs) skip the set-up.
        self._points_cache: dict[
            tuple[tuple[str, tuple[float, float, float]], ...],
            tuple[Tensor, Tensor, Tensor, Tensor],
        ] = {}
        self._inertia6 = torch.tensor(
            np.array([spatial_inertia(b) for b in body_inertia]).reshape(self.n, 6, 6),
            dtype=DTYPE,
            device=self.device,
        )
        self.damping = torch.tensor(
            [j.damping for j in moving], dtype=DTYPE, device=self.device
        )
        self.friction = torch.tensor(
            [j.friction for j in moving], dtype=DTYPE, device=self.device
        )
        self.has_friction = any(j.friction > 0.0 for j in moving)
        self.armature = torch.tensor(
            [j.armature for j in moving], dtype=DTYPE, device=self.device
        )
        # Ancestor mask: ancestors[k, i] is True when body i is body k or above it.
        anc = np.zeros((self.n, self.n), dtype=bool)
        for k in range(self.n):
            i = k
            while i >= 0:
                anc[k, i] = True
                i = parent[i]
        self._ancestors = torch.tensor(anc, device=self.device)
        self.payload_link = payload_link
        self._payload_body = -1
        self._payload_unit6: Tensor | None = None
        self._payload_point_body = torch.zeros(3, dtype=DTYPE, device=self.device)
        if payload_link is not None:
            frame = frames[payload_link]
            point = frame.offset.apply(np.asarray(payload_point_m, dtype=np.float64))
            self._payload_point_body = torch.tensor(
                point, dtype=DTYPE, device=self.device
            )
            if frame.body >= 0:
                self._payload_body = frame.body
                unit = Inertial(
                    1.0, (float(point[0]), float(point[1]), float(point[2]))
                )
                self._payload_unit6 = torch.tensor(
                    spatial_inertia(unit), dtype=DTYPE, device=self.device
                )

    # ------------------------------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------------------------------

    def _inertias(
        self, batch: int, payload_kg: Tensor | FloatArray | float | None
    ) -> list[Tensor]:
        """Spatial inertia per body, ``(6, 6)``, or ``(B, 6, 6)`` for the body carrying a payload."""
        out: list[Tensor] = [self._inertia6[k] for k in range(self.n)]
        if payload_kg is None or self._payload_unit6 is None:
            return out
        m = torch.as_tensor(payload_kg, dtype=DTYPE, device=self.device).reshape(-1)
        if m.numel() == 1:
            m = m.expand(batch)
        if m.shape[0] != batch:
            raise ValueError("payload_kg must be one value or one per batch entry")
        if bool((m < 0).any()):
            raise ValueError("payload_kg must be non-negative")
        k = self._payload_body
        out[k] = self._inertia6[k] + m[:, None, None] * self._payload_unit6
        return out

    def _batch(self, q: Tensor | FloatArray) -> Tensor:
        t = torch.as_tensor(q, dtype=DTYPE, device=self.device)
        if t.ndim == 1:
            t = t[None, :]
        if t.ndim != 2 or t.shape[1] != self.n:
            raise ValueError(
                f"expected a configuration of {self.n} joints, got {tuple(t.shape)}"
            )
        return t

    def many(
        self,
        body_inertia6: FloatArray,
        *,
        armature: FloatArray,
        damping: FloatArray,
        friction: FloatArray,
    ) -> KinematicTree:
        """The same robot ``B`` times, each with its own masses and drives.

        ``body_inertia6`` is :func:`spatial_inertia` of every moving body, ``(B, n, 6, 6)``, and
        the others are ``(B, n)``. Batch entry ``b`` of a call is then robot ``b``. Without the
        leading axis it is one robot, for any batch.
        """

        def tensor(value: FloatArray) -> Tensor:
            return torch.tensor(value, dtype=DTYPE, device=self.device)

        out = copy.copy(self)
        out._poses_memo, out._points_cache = None, {}
        # By body first, as the recursions take them.
        out._inertia6 = tensor(np.moveaxis(np.asarray(body_inertia6), -3, 0))
        out.armature, out.damping = tensor(armature), tensor(damping)
        out.friction = tensor(friction)
        out.has_friction = bool(np.any(np.asarray(friction) > 0.0))
        return out

    def massless_bodies(self) -> tuple[str, ...]:
        """Moving bodies whose whole subtree carries neither mass nor inertia.

        A massless body is fine when the bodies it carries have mass (MJCF gives every extra
        joint of one body its own massless frame); a joint that moves nothing massive is not.
        """
        carried = [
            b.mass_kg > 0.0 or float(np.abs(np.asarray(b.inertia_kg_m2)).max()) > 0.0
            for b in self.body_inertia
        ]
        for k in range(self.n - 1, -1, -1):
            par = self.parent[k]
            if par >= 0 and carried[k]:
                carried[par] = True
        return tuple(
            name for name, c in zip(self.body_names, carried, strict=True) if not c
        )

    def joint_transforms(self, q: Tensor | FloatArray) -> tuple[Tensor, Tensor]:
        """Pose of each body frame in its parent body frame: ``R (B, n, 3, 3)``, ``p (B, n, 3)``."""
        qb = self._batch(q)
        # All joints at once: a slider's angle is taken as zero (no turn) and a hinge's travel
        # as zero (no slide).
        angle = (qb * self._hinge)[..., None, None]
        travel = (qb * self._slide)[..., None]
        turn = (
            self._eye3
            + torch.sin(angle) * self._k_axis
            + (1.0 - torch.cos(angle)) * self._k_axis2
        )
        return self._tree_r @ turn, self._tree_p + self._slide_dir * travel

    # ------------------------------------------------------------------------------------------
    # kinematics
    # ------------------------------------------------------------------------------------------

    def body_poses(self, q: Tensor | FloatArray) -> tuple[Tensor, Tensor]:
        """World pose of each moving body frame: ``R (B, n, 3, 3)``, ``p (B, n, 3)``.

        The last result is remembered for its configuration: a controller asks for the poses
        of the same state several times a step (contact points, CoM, feet), and only the first
        call walks the tree. A configuration that needs gradients is always computed afresh.
        The returned tensors may be shared with later calls, so do not change them in place.
        """
        qb = self._batch(q)
        memo = self._poses_memo
        if (
            memo is not None
            and not qb.requires_grad
            and memo[0].shape == qb.shape
            and bool(torch.equal(memo[0], qb))
        ):
            return memo[1], memo[2]
        rel_r, rel_p = self.joint_transforms(qb)
        b = rel_r.shape[0]
        if self.n == 0:
            return rel_r, rel_p
        base = self.frames[self.model.base_link].offset
        r0 = torch.tensor(base.r, dtype=DTYPE, device=self.device).expand(b, 3, 3)
        p0 = torch.tensor(base.p, dtype=DTYPE, device=self.device).expand(b, 3)
        rel_rs = rel_r.unbind(1)
        rel_ps = rel_p[..., None].unbind(1)
        world_r: list[Tensor] = []
        world_p: list[Tensor] = []
        for k in range(self.n):
            par = self.parent[k]
            pr, pp = (r0, p0) if par < 0 else (world_r[par], world_p[par])
            world_r.append(pr @ rel_rs[k])
            world_p.append(pp + (pr @ rel_ps[k])[..., 0])
        out_r, out_p = torch.stack(world_r, 1), torch.stack(world_p, 1)
        if not qb.requires_grad:
            self._poses_memo = (qb.clone(), out_r, out_p)
        return out_r, out_p

    def link_poses(
        self, q: Tensor | FloatArray, links: tuple[str, ...] | None = None
    ) -> tuple[Tensor, Tensor]:
        """World pose of the named links (default: all, in model order)."""
        names = tuple(lk.name for lk in self.model.links) if links is None else links
        body_r, body_p = self.body_poses(q)
        b = body_r.shape[0]
        frames = [self.frames[name] for name in names]
        off_r = torch.tensor(
            np.array([f.offset.r for f in frames], dtype=np.float64).reshape(-1, 3, 3),
            dtype=DTYPE,
            device=self.device,
        )
        off_p = torch.tensor(
            np.array([f.offset.p for f in frames], dtype=np.float64).reshape(-1, 3),
            dtype=DTYPE,
            device=self.device,
        )
        on_base = [f.body < 0 for f in frames]
        if all(on_base):
            return off_r.expand(b, -1, 3, 3), off_p.expand(b, -1, 3)
        idx = torch.tensor([max(f.body, 0) for f in frames], device=self.device)
        br, bp = body_r[:, idx], body_p[:, idx]
        rs = br @ off_r
        ps = bp + (br @ off_p[:, :, None])[..., 0]
        if any(on_base):
            base = torch.tensor(on_base, dtype=torch.bool, device=self.device)
            rs = torch.where(base[None, :, None, None], off_r, rs)
            ps = torch.where(base[None, :, None], off_p, ps)
        return rs, ps

    def point_jacobian(
        self,
        q: Tensor | FloatArray,
        link: str,
        point_in_link: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> tuple[Tensor, Tensor, Tensor]:
        """World position ``(B, 3)``, linear ``(B, 3, n)`` and angular ``(B, 3, n)`` Jacobians.

        The point is fixed in ``link`` at ``point_in_link`` (link frame, metres).
        """
        frame = self.frames[link]
        body_r, body_p = self.body_poses(q)
        b = body_r.shape[0]
        off = frame.offset.compose(Transform(point_in_link))
        off_p = torch.tensor(off.p, dtype=DTYPE, device=self.device)
        if frame.body < 0:
            base_tf = off
            point = torch.tensor(base_tf.p, dtype=DTYPE, device=self.device).expand(
                b, 3
            )
            zeros = torch.zeros(b, 3, self.n, dtype=DTYPE, device=self.device)
            return point, zeros, zeros.clone()
        point = body_p[:, frame.body] + (body_r[:, frame.body] @ off_p[:, None])[..., 0]
        z = torch.einsum(
            "bkij,kj->bki", body_r, self._axis
        )  # world joint axes (B, n, 3)
        mask = self._ancestors[frame.body].to(DTYPE)  # (n,)
        lin_cols = []
        ang_cols = []
        for k in range(self.n):
            if self._prismatic[k]:
                lin_cols.append(z[:, k])
                ang_cols.append(torch.zeros_like(z[:, k]))
            else:
                lin_cols.append(torch.cross(z[:, k], point - body_p[:, k], dim=-1))
                ang_cols.append(z[:, k])
        lin = torch.stack(lin_cols, -1) * mask
        ang = torch.stack(ang_cols, -1) * mask
        return point, lin, ang

    def _points_setup(
        self, points: tuple[tuple[str, tuple[float, float, float]], ...]
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Body index, offset in the body, ancestor mask and on-the-base flag per point."""
        cached = self._points_cache.get(points)
        if cached is not None:
            return cached
        bodies: list[int] = []
        offsets: list[FloatArray] = []
        for link, local in points:
            frame = self.frames[link]
            bodies.append(frame.body)
            offsets.append(
                frame.offset.r @ np.asarray(local, dtype=np.float64) + frame.offset.p
            )
        on_base = torch.tensor(
            [k < 0 for k in bodies], dtype=torch.bool, device=self.device
        )
        idx = torch.tensor(
            [max(k, 0) for k in bodies], dtype=torch.long, device=self.device
        )
        off = torch.tensor(
            np.array(offsets, dtype=np.float64).reshape(-1, 3),
            dtype=DTYPE,
            device=self.device,
        )
        if self.n:
            mask = self._ancestors[idx].to(DTYPE) * (~on_base).to(DTYPE)[:, None]
        else:
            mask = torch.zeros(len(bodies), 0, dtype=DTYPE, device=self.device)
        setup = (idx, off, mask, on_base)
        if len(self._points_cache) < 64:
            self._points_cache[points] = setup
        return setup

    def points_jacobian(
        self,
        q: Tensor | FloatArray,
        points: tuple[tuple[str, tuple[float, float, float]], ...],
    ) -> tuple[Tensor, Tensor]:
        """Positions ``(B, P, 3)`` and linear Jacobians ``(B, P, 3, n)`` of several link points.

        Same as calling :meth:`point_jacobian` per point, with one forward-kinematics pass and
        all points at once.
        """
        idx, off, mask, on_base = self._points_setup(points)
        body_r, body_p = self.body_poses(q)
        b = body_r.shape[0]
        if self.n == 0:
            return off.expand(b, -1, 3), torch.zeros(
                b, off.shape[0], 3, 0, dtype=DTYPE, device=self.device
            )
        point = body_p[:, idx] + (body_r[:, idx] @ off[:, :, None])[..., 0]
        point = torch.where(on_base[None, :, None], off, point)
        z = torch.einsum(
            "bkij,kj->bki", body_r, self._axis
        )  # world joint axes (B, n, 3)
        # Column k: the joint axis for a slider, axis x (point - joint origin) for a hinge.
        cross = _cross(z[:, None], point[:, :, None, :] - body_p[:, None])
        cols = torch.where(self._prismatic_mask[None, None, :, None], z[:, None], cross)
        return point, cols.transpose(-1, -2) * mask[None, :, None, :]

    # ------------------------------------------------------------------------------------------
    # dynamics
    # ------------------------------------------------------------------------------------------

    def _gravity(self, gravity: tuple[float, float, float] | None) -> Tensor:
        g = STANDARD_GRAVITY_M_S2 if gravity is None else gravity
        return torch.tensor(g, dtype=DTYPE, device=self.device)

    def _motion_pass(
        self,
        qb: Tensor,
        qdb: Tensor,
        qddb: Tensor,
        gravity: tuple[float, float, float] | None,
    ) -> tuple[tuple[Tensor, ...], list[Tensor], list[Tensor], list[Tensor]]:
        """The outward pass of the RNEA: each body's spatial velocity and acceleration.

        Returns the transposed joint transforms and, per body, ``v``, ``a`` (with gravity as an
        upward acceleration of the base) and the motion cross product ``v x``, as ``(B, 6, 1)``
        and ``(B, 6, 6)`` tensors in the body's own frame.
        """
        b = qb.shape[0]
        rel_r, rel_p = self.joint_transforms(qb)
        x_all = _plucker(rel_r, rel_p)
        xs = x_all.unbind(1)
        xts = x_all.transpose(-1, -2).unbind(1)
        # Spatial vectors are kept as (B, 6, 1) columns through the recursion.
        a0 = torch.zeros(b, 6, 1, dtype=DTYPE, device=self.device)
        a0[:, 3:, 0] = -self._gravity(gravity)
        v0 = torch.zeros(b, 6, 1, dtype=DTYPE, device=self.device)
        s_col = self._s[:, :, None]
        vjs = (s_col * qdb[:, :, None, None]).unbind(1)
        ajs = (s_col * qddb[:, :, None, None]).unbind(1)
        lift = _CRM_MAP.to(dtype=DTYPE, device=self.device)
        vs: list[Tensor] = []
        accs: list[Tensor] = []
        crosses: list[Tensor] = []
        for k in range(self.n):
            x = xs[k]
            par = self.parent[k]
            vp, ap = (v0, a0) if par < 0 else (vs[par], accs[par])
            vj = vjs[k]
            v = x @ vp + vj
            cross = (lift @ v).reshape(b, 6, 6)  # v x
            a = x @ ap + ajs[k] + cross @ vj
            vs.append(v)
            accs.append(a)
            crosses.append(cross)
        return xts, vs, accs, crosses

    def link_motion(
        self,
        q: Tensor | FloatArray,
        qd: Tensor | FloatArray,
        qdd: Tensor | FloatArray,
        link: str,
        *,
        gravity: tuple[float, float, float] | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """How ``link`` moves, in its own frame: ``omega``, ``alpha`` and ``a - g``, each ``(B, 3)``.

        ``omega`` and ``alpha`` are the link's angular velocity (rad/s) and acceleration
        (rad/s^2); ``a - g`` is the acceleration of the link frame's origin minus gravity (m/s^2),
        the specific force an accelerometer at the origin would read. A material point at ``r``
        in the link frame then has ``a(r) - g = (a - g) + (alpha x r) + omega x (omega x r)``,
        which is what a part fixed to the link feels as its inertial load.
        """
        qb = self._batch(q)
        qdb, qddb = self._batch(qd), self._batch(qdd)
        b = qb.shape[0]
        frame = self.frames[link]
        off_r = torch.tensor(frame.offset.r, dtype=DTYPE, device=self.device)
        off_p = torch.tensor(frame.offset.p, dtype=DTYPE, device=self.device)
        if frame.body < 0 or self.n == 0:
            zero = torch.zeros(b, 3, dtype=DTYPE, device=self.device)
            spec = -(self._gravity(gravity) @ off_r).expand(b, 3)
            return zero, zero.clone(), spec.clone()
        _, vs, accs, _ = self._motion_pass(qb, qdb, qddb, gravity)
        v, a = vs[frame.body][..., 0], accs[frame.body][..., 0]
        omega, v_o = v[:, :3], v[:, 3:]
        alpha, a_o = a[:, :3], a[:, 3:]
        # Spatial vectors at the body origin, moved to the link origin p: v_p = v_o + w x p and
        # the spatial acceleration likewise; the classical acceleration adds w x v_p.
        p = off_p.expand(b, 3)
        v_p = v_o + torch.cross(omega, p, dim=-1)
        a_p = a_o + torch.cross(alpha, p, dim=-1) + torch.cross(omega, v_p, dim=-1)
        # Into the link frame: a row vector v in the body frame is v @ R in the link frame.
        return omega @ off_r, alpha @ off_r, a_p @ off_r

    def inverse_dynamics(
        self,
        q: Tensor | FloatArray,
        qd: Tensor | FloatArray,
        qdd: Tensor | FloatArray,
        *,
        gravity: tuple[float, float, float] | None = None,
        payload_kg: Tensor | FloatArray | float | None = None,
    ) -> Tensor:
        """Joint torques (forces for prismatic joints) for the given motion: RNEA, ``(B, n)``.

        Includes gravity, Coriolis and centrifugal terms and rotor armature. Joint damping is
        not included: it is a property of the drive, added in :meth:`forward_dynamics`.
        """
        qb = self._batch(q)
        qdb, qddb = self._batch(qd), self._batch(qdd)
        b = qb.shape[0]
        if self.n == 0:
            return torch.zeros(b, 0, dtype=DTYPE, device=self.device)
        xts, vs, accs, crosses = self._motion_pass(qb, qdb, qddb, gravity)
        inertias = self._inertias(b, payload_kg)
        fs: list[Tensor] = []
        for k in range(self.n):
            inertia = inertias[k]
            # v x* (I v), with the force cross product v x* = -(v x)^T.
            f = inertia @ accs[k] - crosses[k].transpose(-1, -2) @ (inertia @ vs[k])
            fs.append(f)
        for k in range(self.n - 1, -1, -1):
            par = self.parent[k]
            if par >= 0:
                fs[par] = fs[par] + xts[k] @ fs[k]
        tau = (torch.stack(fs, 1)[..., 0] * self._s).sum(-1)
        return tau + self.armature * qddb

    def mass_matrix(
        self,
        q: Tensor | FloatArray,
        *,
        payload_kg: Tensor | FloatArray | float | None = None,
    ) -> Tensor:
        """Joint-space inertia matrix ``M(q) (B, n, n)`` by the composite rigid-body algorithm."""
        qb = self._batch(q)
        b = qb.shape[0]
        if self.n == 0:
            return torch.zeros(b, 0, 0, dtype=DTYPE, device=self.device)
        rel_r, rel_p = self.joint_transforms(qb)
        x_all = _plucker(rel_r, rel_p)
        xs = x_all.unbind(1)
        xts = x_all.transpose(-1, -2).unbind(1)
        ic = [i.expand(b, 6, 6) for i in self._inertias(b, payload_kg)]
        for k in range(self.n - 1, -1, -1):
            par = self.parent[k]
            if par >= 0:
                ic[par] = ic[par] + xts[k] @ ic[k] @ xs[k]
        # Each body's composite-inertia force along its own axis, carried up to every ancestor:
        # entry (d, j) of M is the force of descendant d at body j along joint j's axis. The
        # forces of a whole subtree travel up together, one transform per body.
        forces = (torch.stack(ic, 1) @ self._s[:, :, None])[..., 0]  # (B, n, 6)
        carried: list[Tensor] = list(
            forces[:, :, None, :].unbind(1)
        )  # (B, m, 6) per body
        entries: list[Tensor] = []
        for k in range(self.n - 1, -1, -1):
            group = carried[k]
            entries.append(group @ self._s[k])
            par = self.parent[k]
            if par >= 0:
                moved = (xts[k] @ group.transpose(-1, -2)).transpose(-1, -2)
                carried[par] = torch.cat((carried[par], moved), 1)
        values = torch.cat(entries, -1)
        h = (
            torch.zeros(b, self.n * self.n, dtype=DTYPE, device=self.device)
            .index_add(1, self._mass_index, values)
            .index_add(1, self._mass_mirror_index, values[:, self._mass_mirror_pick])
            .reshape(b, self.n, self.n)
        )
        return h + torch.diag_embed(self.armature)

    def bias_forces(
        self,
        q: Tensor | FloatArray,
        qd: Tensor | FloatArray,
        *,
        gravity: tuple[float, float, float] | None = None,
        payload_kg: Tensor | FloatArray | float | None = None,
    ) -> Tensor:
        """Gravity plus Coriolis and centrifugal torques ``b(q, qd)``."""
        qb = self._batch(q)
        return self.inverse_dynamics(
            qb, qd, torch.zeros_like(qb), gravity=gravity, payload_kg=payload_kg
        )

    def gravity_torques(
        self,
        q: Tensor | FloatArray,
        *,
        gravity: tuple[float, float, float] | None = None,
        payload_kg: Tensor | FloatArray | float | None = None,
    ) -> Tensor:
        """Torques that hold the robot still at ``q`` against gravity."""
        qb = self._batch(q)
        zero = torch.zeros_like(qb)
        return self.inverse_dynamics(
            qb, zero, zero, gravity=gravity, payload_kg=payload_kg
        )

    def check_dynamics_ready(self) -> None:
        """Refuse dynamics on a robot whose moving bodies carry no mass."""
        massless = self.massless_bodies()
        if massless:
            raise DynamicsUnavailableError(
                "these moving links carry no mass or inertia, so the mass matrix is singular: "
                + ", ".join(massless)
                + ". Add <inertial> elements to the robot file (or mount a part on them) and "
                "import it again"
            )

    def forward_dynamics(
        self,
        q: Tensor | FloatArray,
        qd: Tensor | FloatArray,
        tau: Tensor | FloatArray,
        *,
        gravity: tuple[float, float, float] | None = None,
        payload_kg: Tensor | FloatArray | float | None = None,
    ) -> Tensor:
        """Joint accelerations from applied torques, with viscous joint damping: ``(B, n)``.

        Dry joint friction is not in here: what it does to a joint at rest depends on the step,
        not only on the state. :func:`semi_implicit_euler_step` applies it.
        """
        self.check_dynamics_ready()
        qb, qdb, taub = self._batch(q), self._batch(qd), self._batch(tau)
        m = self.mass_matrix(qb, payload_kg=payload_kg)
        rhs = (
            taub
            - self.bias_forces(qb, qdb, gravity=gravity, payload_kg=payload_kg)
            - self.damping * qdb
        )
        chol, info = torch.linalg.cholesky_ex(m)
        if bool((info != 0).any()):
            raise DynamicsUnavailableError(
                "the mass matrix is not positive definite at this configuration; check the "
                "masses and inertias in the robot file"
            )
        return torch.cholesky_solve(rhs[:, :, None], chol)[..., 0]

    def kinetic_energy(
        self,
        q: Tensor | FloatArray,
        qd: Tensor | FloatArray,
        *,
        payload_kg: Tensor | FloatArray | float | None = None,
    ) -> Tensor:
        """``0.5 qd^T M qd`` per batch entry."""
        qdb = self._batch(qd)
        m = self.mass_matrix(q, payload_kg=payload_kg)
        return 0.5 * torch.einsum("bi,bij,bj->b", qdb, m, qdb)

    def potential_energy(
        self,
        q: Tensor | FloatArray,
        *,
        gravity: tuple[float, float, float] | None = None,
        payload_kg: Tensor | FloatArray | float | None = None,
    ) -> Tensor:
        """Gravitational potential energy of the moving bodies (zero at the base origin)."""
        body_r, body_p = self.body_poses(q)
        g = self._gravity(gravity)
        total = torch.zeros(body_p.shape[0], dtype=DTYPE, device=self.device)
        for k, inertial in enumerate(self.body_inertia):
            if inertial.mass_kg <= 0.0:
                continue
            com = torch.tensor(inertial.com_m, dtype=DTYPE, device=self.device)
            world = body_p[:, k] + (body_r[:, k] @ com[:, None])[..., 0]
            total = total - inertial.mass_kg * (world @ g)
        if payload_kg is not None and self._payload_body >= 0:
            k = self._payload_body
            m = torch.as_tensor(payload_kg, dtype=DTYPE, device=self.device).reshape(-1)
            world = (
                body_p[:, k]
                + (body_r[:, k] @ self._payload_point_body[:, None])[..., 0]
            )
            total = total - m * (world @ g)
        return total


def semi_implicit_euler_step(
    tree: KinematicTree,
    q: Tensor | FloatArray,
    qd: Tensor | FloatArray,
    tau: Tensor | FloatArray,
    dt_s: float,
    *,
    gravity: tuple[float, float, float] | None = None,
    payload_kg: Tensor | FloatArray | float | None = None,
    friction_scale: Tensor | FloatArray | float = 1.0,
) -> tuple[Tensor, Tensor]:
    """One symplectic Euler step: velocity first, then position with the new velocity.

    Joint damping is integrated implicitly, ``(M + dt D) qd' = M qd + dt (tau - b(q, qd))``,
    so a light wrist link with ordinary damping stays stable at control-rate time steps
    (explicit damping diverges once ``dt d / m_jj > 2``). The joints' dry friction acts in the
    same solve (:mod:`piginot.robotics.joint_friction`), so a joint the torque cannot break loose
    stays where it is; ``friction_scale`` (one value or one per batch entry) multiplies it, zero
    leaving it out.
    """
    if not math.isfinite(dt_s) or dt_s <= 0.0:
        raise ValueError("dt_s must be positive")
    tree.check_dynamics_ready()
    qb, qdb, taub = tree._batch(q), tree._batch(qd), tree._batch(tau)
    m = tree.mass_matrix(qb, payload_kg=payload_kg)
    rhs = (m @ qdb[:, :, None])[..., 0] + dt_s * (
        taub - tree.bias_forces(qb, qdb, gravity=gravity, payload_kg=payload_kg)
    )
    lhs = m + dt_s * torch.diag_embed(tree.damping)
    chol, info = torch.linalg.cholesky_ex(lhs)
    if bool((info != 0).any()):
        raise DynamicsUnavailableError(
            "the mass matrix is not positive definite at this configuration; check the "
            "masses and inertias in the robot file"
        )
    scale = torch.as_tensor(friction_scale, dtype=DTYPE, device=tree.device).reshape(-1)
    if tree.has_friction and bool((scale != 0.0).any()):
        if bool((scale < 0.0).any()):
            raise ValueError("friction_scale must be non-negative")
        qd_next, _ = solve_with_dry_friction(
            lhs, rhs, dt_s * scale[:, None] * tree.friction
        )
    else:
        qd_next = torch.cholesky_solve(rhs[:, :, None], chol)[..., 0]
    return qb + dt_s * qd_next, qd_next


__all__ = (
    "STANDARD_GRAVITY_M_S2",
    "DynamicsUnavailableError",
    "KinematicTree",
    "LinkFrame",
    "semi_implicit_euler_step",
    "spatial_inertia",
)
