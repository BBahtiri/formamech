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
armature. Coulomb joint friction, joint flexibility and contact are not modelled here.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

import numpy as np
import torch
from numpy.typing import NDArray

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


def _skew(v: Tensor) -> Tensor:
    """Batched cross-product matrix: ``(..., 3) -> (..., 3, 3)``."""
    x, y, z = v.unbind(-1)
    zero = torch.zeros_like(x)
    return torch.stack(
        (
            torch.stack((zero, -z, y), -1),
            torch.stack((z, zero, -x), -1),
            torch.stack((-y, x, zero), -1),
        ),
        -2,
    )


def _rodrigues(axis: Tensor, angle: Tensor) -> Tensor:
    """Rotation about a fixed unit ``axis (3,)`` by ``angle (B,)`` -> ``(B, 3, 3)``."""
    k = _skew(axis).expand(angle.shape[0], 3, 3)
    s = torch.sin(angle)[:, None, None]
    c = torch.cos(angle)[:, None, None]
    eye = torch.eye(3, dtype=angle.dtype, device=angle.device).expand_as(k)
    return eye + s * k + (1.0 - c) * (k @ k)


def _plucker(rot: Tensor, pos: Tensor) -> Tensor:
    """Motion transform from a parent frame to a child frame at ``(rot, pos)`` in the parent.

    ``rot (B, 3, 3)`` maps child coordinates to parent coordinates and ``pos (B, 3)`` is the child
    origin in the parent. Returns ``X (B, 6, 6)`` with ``v_child = X @ v_parent``.
    """
    rt = rot.transpose(-1, -2)
    out = torch.zeros(rot.shape[0], 6, 6, dtype=rot.dtype, device=rot.device)
    out[:, :3, :3] = rt
    out[:, 3:, 3:] = rt
    out[:, 3:, :3] = -rt @ _skew(pos)
    return out


def _crm(v: Tensor) -> Tensor:
    """Spatial motion cross-product matrix ``v x`` for ``v (B, 6)``."""
    w = _skew(v[:, :3])
    u = _skew(v[:, 3:])
    out = torch.zeros(v.shape[0], 6, 6, dtype=v.dtype, device=v.device)
    out[:, :3, :3] = w
    out[:, 3:, :3] = u
    out[:, 3:, 3:] = w
    return out


def _crf(v: Tensor) -> Tensor:
    """Spatial force cross-product matrix ``v x*`` (= ``-crm(v)^T``)."""
    return -_crm(v).transpose(-1, -2)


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
        self._inertia6 = torch.tensor(
            np.array([spatial_inertia(b) for b in body_inertia]).reshape(self.n, 6, 6),
            dtype=DTYPE,
            device=self.device,
        )
        self.damping = torch.tensor(
            [j.damping for j in moving], dtype=DTYPE, device=self.device
        )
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
        rots, poss = [], []
        for k in range(self.n):
            rt, pt = self._tree_r[k], self._tree_p[k]
            if self._prismatic[k]:
                rot = rt.expand(qb.shape[0], 3, 3)
                pos = pt + (rt @ self._axis[k])[None, :] * qb[:, k : k + 1]
            else:
                rot = rt @ _rodrigues(self._axis[k], qb[:, k])
                pos = pt.expand(qb.shape[0], 3)
            rots.append(rot)
            poss.append(pos)
        return torch.stack(rots, 1), torch.stack(poss, 1)

    # ------------------------------------------------------------------------------------------
    # kinematics
    # ------------------------------------------------------------------------------------------

    def body_poses(self, q: Tensor | FloatArray) -> tuple[Tensor, Tensor]:
        """World pose of each moving body frame: ``R (B, n, 3, 3)``, ``p (B, n, 3)``."""
        rel_r, rel_p = self.joint_transforms(q)
        base = self.frames[self.model.base_link].offset
        b = rel_r.shape[0]
        r0 = torch.tensor(base.r, dtype=DTYPE, device=self.device).expand(b, 3, 3)
        p0 = torch.tensor(base.p, dtype=DTYPE, device=self.device).expand(b, 3)
        world_r: list[Tensor] = []
        world_p: list[Tensor] = []
        for k in range(self.n):
            par = self.parent[k]
            pr, pp = (r0, p0) if par < 0 else (world_r[par], world_p[par])
            world_r.append(pr @ rel_r[:, k])
            world_p.append(pp + (pr @ rel_p[:, k, :, None])[..., 0])
        if self.n == 0:
            empty_r = torch.zeros(b, 0, 3, 3, dtype=DTYPE, device=self.device)
            return empty_r, torch.zeros(b, 0, 3, dtype=DTYPE, device=self.device)
        return torch.stack(world_r, 1), torch.stack(world_p, 1)

    def link_poses(
        self, q: Tensor | FloatArray, links: tuple[str, ...] | None = None
    ) -> tuple[Tensor, Tensor]:
        """World pose of the named links (default: all, in model order)."""
        names = tuple(lk.name for lk in self.model.links) if links is None else links
        body_r, body_p = self.body_poses(q)
        b = body_r.shape[0]
        rs, ps = [], []
        for name in names:
            frame = self.frames[name]
            off_r = torch.tensor(frame.offset.r, dtype=DTYPE, device=self.device)
            off_p = torch.tensor(frame.offset.p, dtype=DTYPE, device=self.device)
            if frame.body < 0:
                rs.append(off_r.expand(b, 3, 3))
                ps.append(off_p.expand(b, 3))
            else:
                br, bp = body_r[:, frame.body], body_p[:, frame.body]
                rs.append(br @ off_r)
                ps.append(bp + (br @ off_p[:, None])[..., 0])
        return torch.stack(rs, 1), torch.stack(ps, 1)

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

    def points_jacobian(
        self,
        q: Tensor | FloatArray,
        points: tuple[tuple[str, tuple[float, float, float]], ...],
    ) -> tuple[Tensor, Tensor]:
        """Positions ``(B, P, 3)`` and linear Jacobians ``(B, P, 3, n)`` of several link points.

        Same as calling :meth:`point_jacobian` per point, with one forward-kinematics pass.
        """
        body_r, body_p = self.body_poses(q)
        b = body_r.shape[0] if self.n else self._batch(q).shape[0]
        z = torch.einsum("bkij,kj->bki", body_r, self._axis) if self.n else body_r
        pos_out, jac_out = [], []
        prismatic = torch.tensor(self._prismatic, dtype=torch.bool, device=self.device)
        for link, local in points:
            frame = self.frames[link]
            off_np = (
                frame.offset.r @ np.asarray(local, dtype=np.float64) + frame.offset.p
            )
            off_p = torch.tensor(off_np, dtype=DTYPE, device=self.device)
            if frame.body < 0:
                pos_out.append(off_p.expand(b, 3))
                jac_out.append(
                    torch.zeros(b, 3, self.n, dtype=DTYPE, device=self.device)
                )
                continue
            point = (
                body_p[:, frame.body] + (body_r[:, frame.body] @ off_p[:, None])[..., 0]
            )
            mask = self._ancestors[frame.body].to(DTYPE)
            # Column k: the joint axis for a slider, axis x (point - joint origin) for a hinge.
            cross = torch.cross(z, point[:, None, :] - body_p, dim=-1)
            cols = torch.where(prismatic[None, :, None], z, cross)
            pos_out.append(point)
            jac_out.append(cols.transpose(1, 2) * mask)
        return torch.stack(pos_out, 1), torch.stack(jac_out, 1)

    # ------------------------------------------------------------------------------------------
    # dynamics
    # ------------------------------------------------------------------------------------------

    def _gravity(self, gravity: tuple[float, float, float] | None) -> Tensor:
        g = STANDARD_GRAVITY_M_S2 if gravity is None else gravity
        return torch.tensor(g, dtype=DTYPE, device=self.device)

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
        rel_r, rel_p = self.joint_transforms(qb)
        inertias = self._inertias(b, payload_kg)
        a0 = torch.zeros(b, 6, dtype=DTYPE, device=self.device)
        a0[:, 3:] = -self._gravity(gravity)
        v0 = torch.zeros(b, 6, dtype=DTYPE, device=self.device)
        xs: list[Tensor] = []
        vs: list[Tensor] = []
        accs: list[Tensor] = []
        fs: list[Tensor] = []
        for k in range(self.n):
            x = _plucker(rel_r[:, k], rel_p[:, k])
            par = self.parent[k]
            vp, ap = (v0, a0) if par < 0 else (vs[par], accs[par])
            sk = self._s[k]
            vj = sk[None, :] * qdb[:, k : k + 1]
            v = (x @ vp[:, :, None])[..., 0] + vj
            a = (
                (x @ ap[:, :, None])[..., 0]
                + sk[None, :] * qddb[:, k : k + 1]
                + (_crm(v) @ vj[:, :, None])[..., 0]
            )
            inertia = inertias[k]
            f = (inertia @ a[:, :, None])[..., 0] + (
                _crf(v) @ (inertia @ v[:, :, None])
            )[..., 0]
            xs.append(x)
            vs.append(v)
            accs.append(a)
            fs.append(f)
        tau = [torch.zeros(b, dtype=DTYPE, device=self.device) for _ in range(self.n)]
        for k in range(self.n - 1, -1, -1):
            tau[k] = fs[k] @ self._s[k]
            par = self.parent[k]
            if par >= 0:
                fs[par] = (
                    fs[par] + (xs[k].transpose(-1, -2) @ fs[k][:, :, None])[..., 0]
                )
        if self.n == 0:
            return torch.zeros(b, 0, dtype=DTYPE, device=self.device)
        return torch.stack(tau, -1) + self.armature * qddb

    def mass_matrix(
        self,
        q: Tensor | FloatArray,
        *,
        payload_kg: Tensor | FloatArray | float | None = None,
    ) -> Tensor:
        """Joint-space inertia matrix ``M(q) (B, n, n)`` by the composite rigid-body algorithm."""
        qb = self._batch(q)
        b = qb.shape[0]
        rel_r, rel_p = self.joint_transforms(qb)
        xs = [_plucker(rel_r[:, k], rel_p[:, k]) for k in range(self.n)]
        ic = [i.expand(b, 6, 6).clone() for i in self._inertias(b, payload_kg)]
        for k in range(self.n - 1, -1, -1):
            par = self.parent[k]
            if par >= 0:
                ic[par] = ic[par] + xs[k].transpose(-1, -2) @ ic[k] @ xs[k]
        h = torch.zeros(b, self.n, self.n, dtype=DTYPE, device=self.device)
        for k in range(self.n):
            f = ic[k] @ self._s[k]  # (B, 6)
            h[:, k, k] = f @ self._s[k]
            j = k
            while self.parent[j] >= 0:
                f = (xs[j].transpose(-1, -2) @ f[:, :, None])[..., 0]
                j = self.parent[j]
                h[:, k, j] = f @ self._s[j]
                h[:, j, k] = h[:, k, j]
        return h + torch.diag(self.armature)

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
        """Joint accelerations from applied torques, with viscous joint damping: ``(B, n)``."""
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
) -> tuple[Tensor, Tensor]:
    """One symplectic Euler step: velocity first, then position with the new velocity.

    Joint damping is integrated implicitly, ``(M + dt D) qd' = M qd + dt (tau - b(q, qd))``,
    so a light wrist link with ordinary damping stays stable at control-rate time steps
    (explicit damping diverges once ``dt d / m_jj > 2``).
    """
    if not math.isfinite(dt_s) or dt_s <= 0.0:
        raise ValueError("dt_s must be positive")
    tree.check_dynamics_ready()
    qb, qdb, taub = tree._batch(q), tree._batch(qd), tree._batch(tau)
    m = tree.mass_matrix(qb, payload_kg=payload_kg)
    rhs = (m @ qdb[:, :, None])[..., 0] + dt_s * (
        taub - tree.bias_forces(qb, qdb, gravity=gravity, payload_kg=payload_kg)
    )
    lhs = m + dt_s * torch.diag(tree.damping)
    chol, info = torch.linalg.cholesky_ex(lhs)
    if bool((info != 0).any()):
        raise DynamicsUnavailableError(
            "the mass matrix is not positive definite at this configuration; check the "
            "masses and inertias in the robot file"
        )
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
