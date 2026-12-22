"""A floor solved for contact impulses each step: no spring to bounce on, no pull, real stiction.

The penalty floor of :class:`~piginot.robotics.floating_base.NativeContactPlant` pushes back
through a stiff spring and damper per point. That suits standing, where the soles stay loaded,
but a sole landing at a few centimetres per second rebounds off the spring, and a smoothed
Coulomb law lets a loaded sole creep under any side load. Walking does both every step.

This plant instead solves, every step, a small convex QP for the impulses ``lambda`` at the
contact points (the formulation MuJoCo and many game engines use, here in its plain dense form
with :class:`~piginot.robotics.dense_qp.DenseQp`):

    min 1/2 lambda^T (G + R) lambda + lambda^T (v_free - v_ref)
    s.t. lambda_z >= 0,  |lambda_x|, |lambda_y| <= mu / sqrt(2) lambda_z

where ``G = J M~^-1 J^T`` maps impulses to contact-point velocity changes, ``v_free`` is the
points' velocity at the end of the step without contact, ``v_ref`` asks a penetrating point to
come back out at ``beta * depth / dt`` (and a point at rest to stay at rest), and the small
diagonal ``R`` makes the contact slightly soft so the problem is strictly convex. The point
velocities at the end of the step are ``v_free + G lambda``: a loaded point sticks unless the
pyramid bound is reached, an unloaded one may leave, and the floor never pulls. ``M~`` is the
mass matrix with the drives' PD and the joint damping folded in implicitly, as in the penalty
plant. A joint's dry friction ``F`` is one more impulse in the same QP, on the joint itself,
asking it to stand still and bounded by ``dt F``, so contact and friction are solved together.

The floor's ``stiffness_n_per_m`` and ``damping_n_s_per_m`` do not apply here; only
``friction_mu`` does. With a ``sole`` (a :class:`~piginot.robotics.soft_sole.SoleLaw` measured by
FEM), each point's normal row becomes the pad's spring and damper as a soft constraint instead of
the near-rigid push-out. Numerical model, not a validation of any real floor.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Final

import numpy as np
import torch

from piginot.robotics.dense_qp import DenseQp, FloatArray
from piginot.robotics.floating_base import ContactPoint, ContactState, GroundContact
from piginot.robotics.joint_friction import solve_with_dry_friction
from piginot.robotics.rigid_body import DTYPE, KinematicTree, Tensor
from piginot.robotics.soft_sole import SoleLaw

BAUMGARTE: Final = 0.2
"""Fraction of a point's depth in the floor removed per step."""
ALLOWED_DEPTH_M: Final = 2.0e-4
"""Depth a loaded point may rest at without being pushed out (keeps contacts from chattering)."""
CONTACT_MARGIN_M: Final = 2.0e-3
"""A point higher than this above the floor is not considered for contact this step."""
SOFTNESS: Final = 1.0e-3
"""Regularisation of the impulse QP relative to the diagonal of ``G``."""


class ImpulseContactPlant:
    """The free robot on a flat floor, stepped with contact impulses from a small QP."""

    name: Final = "native"

    def __init__(
        self,
        tree: KinematicTree,
        points: Sequence[ContactPoint],
        ground: GroundContact,
        *,
        sole: SoleLaw | None = None,
    ) -> None:
        self.tree = tree
        self.points = tuple(points)
        self.ground = ground
        self.sole = sole
        self._spec = tuple((c.link, c.point_m) for c in self.points)
        self._rubbing = np.flatnonzero(tree.friction.numpy() > 0.0)
        self._qp = DenseQp(eps_abs=1.0e-7, eps_rel=1.0e-6, max_iter=2000)
        self.not_converged_steps = 0
        self.steps = 0
        self.peak_depth_m = 0.0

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
        """One step of ``dt_s``; the arguments mean what they do for the penalty plant."""
        tree = self.tree
        if dynamics is None:
            m = tree.mass_matrix(q[None, :])[0]
            bias = tree.bias_forces(q[None, :], qd[None, :])[0]
            pos, vel, jac = self.contact_kinematics(q, qd)
        else:
            m, bias, pos, vel, jac = dynamics
        lhs = m + dt_s * torch.diag(tree.damping)
        gen = tau - bias
        if drive is not None:
            kp, kd, q_ref = drive
            lhs = lhs + dt_s * torch.diag(kd + dt_s * kp)
            gen = gen + kp * (q_ref - q)
            if drive_velocity is not None:
                gen = gen + kd * drive_velocity
        if external is not None:
            gen = gen + external
        rhs = m @ qd + dt_s * gen
        chol = torch.linalg.cholesky(lhs)
        qd_free = torch.cholesky_solve(rhs[:, None], chol)[:, 0]
        p_count = len(self.points)
        z = pos[:, 2].detach().numpy()
        near = z <= CONTACT_MARGIN_M
        impulses = np.zeros((p_count, 3))
        qd_next = qd_free
        if tree.has_friction and not bool(near.any()):
            qd_next = solve_with_dry_friction(
                lhs[None], rhs[None], dt_s * tree.friction
            )[0][0]
        if bool(near.any()):
            idx = np.flatnonzero(near)
            j_near = jac[idx].reshape(3 * idx.size, -1)
            rubbing = self._rubbing
            most: FloatArray = np.zeros(rubbing.size)
            if rubbing.size:
                # Friction rows after the contact rows: a joint impulse against its velocity,
                # scaled so its share of G is of the size of a contact's.
                units = torch.zeros((rubbing.size, tree.n), dtype=DTYPE)
                units[torch.arange(rubbing.size), torch.as_tensor(rubbing)] = 1.0
                give = torch.diagonal(units @ torch.cholesky_solve(units.T, chol))
                floor_give = torch.diagonal(
                    j_near @ torch.cholesky_solve(j_near.T.contiguous(), chol)
                ).mean()
                size = torch.sqrt(floor_give / give)
                j_near = torch.cat([j_near, units * size[:, None]])
                most = (dt_s * tree.friction[rubbing] / size).numpy()
            minv_jt = torch.cholesky_solve(j_near.T.contiguous(), chol)
            g = (j_near @ minv_jt).detach().numpy()
            v_free = (j_near @ qd_free).detach().numpy()
            nc = 3 * idx.size
            v_ref = np.zeros(j_near.shape[0])
            depth = -z[idx]
            self.peak_depth_m = max(self.peak_depth_m, float(depth.max()))
            soft = SOFTNESS * np.maximum(np.diag(g), 1.0e-12)
            if self.sole is None:
                # A point in the floor comes back out at BAUMGARTE of its depth per step (past
                # the allowed rest depth); a point above it may approach no faster than closes
                # the gap.
                v_ref[2:nc:3] = np.where(
                    depth > ALLOWED_DEPTH_M,
                    BAUMGARTE * (depth - ALLOWED_DEPTH_M) / dt_s,
                    np.minimum(0.0, depth / dt_s),
                )
            else:
                # A sole pad: the floor's push at the end of the step is the pad's force at its
                # depth, linearised, less its damping, F - (k dt + c) v. As a soft constraint
                # that is v = F / (k dt + c) - lambda / (dt (k dt + c)) while it pushes; a point
                # above the floor may approach no faster than closes the gap.
                law = self.sole
                denom = law.stiffness(depth) * dt_s + law.damping_n_s_per_m
                v_ref[2:nc:3] = np.where(
                    depth > 0.0, law.force(depth) / denom, np.minimum(0.0, depth / dt_s)
                )
                soft[2:nc:3] += 1.0 / (dt_s * denom)
            hess = g + np.diag(soft)
            lin = v_free - v_ref
            mu = self.ground.friction_mu / math.sqrt(2.0)
            k = idx.size
            rows = np.zeros((5 * k + rubbing.size, nc + rubbing.size))
            lo = np.zeros(5 * k + rubbing.size)
            hi = np.zeros(5 * k + rubbing.size)
            if rubbing.size:
                rows[5 * k :, nc:] = np.eye(rubbing.size)
                lo[5 * k :], hi[5 * k :] = -most, most
            for i in range(k):
                b = 3 * i
                r = 5 * i
                rows[r, [b, b + 2]] = (1.0, -mu)
                rows[r + 1, [b, b + 2]] = (1.0, mu)
                rows[r + 2, [b + 1, b + 2]] = (1.0, -mu)
                rows[r + 3, [b + 1, b + 2]] = (1.0, mu)
                rows[r + 4, b + 2] = 1.0
                lo[r : r + 5] = (-np.inf, 0.0, -np.inf, 0.0, 0.0)
                hi[r : r + 5] = (0.0, np.inf, 0.0, np.inf, np.inf)
            big = 1.0e20
            result = self._qp.solve(
                hess, lin, rows, np.maximum(lo, -big), np.minimum(hi, big)
            )
            self.steps += 1
            if not result.converged:
                self.not_converged_steps += 1
            lam = result.x[:nc].reshape(k, 3)
            # Keep the impulses inside the cone exactly (the solver meets it to its tolerance).
            lam[:, 2] = np.maximum(lam[:, 2], 0.0)
            lam[:, :2] = np.clip(lam[:, :2], -mu * lam[:, 2:3], mu * lam[:, 2:3])
            impulses[idx] = lam
            push: FloatArray = lam.reshape(-1)
            if rubbing.size:
                push = np.concatenate([push, np.clip(result.x[nc:], -most, most)])
            qd_next = qd_free + minv_jt @ torch.as_tensor(push, dtype=DTYPE)
        q_next = q + dt_s * qd_next
        state = ContactState(
            forces_n=impulses / dt_s,
            positions_m=pos.detach().numpy().copy(),
            velocities_m_per_s=vel.detach().numpy().copy(),
        )
        return q_next, qd_next, state


def impulse_plant_info(plant: ImpulseContactPlant) -> dict[str, Any]:
    """What the run's native floor was, for the report."""
    info: dict[str, Any] = {
        "contact": "impulses from a convex QP per step (soft, friction pyramid, no pull)",
        "friction_mu": plant.ground.friction_mu,
        "normal": "rigid, pushed out past the allowed depth"
        if plant.sole is None
        else "sole pad law from FEM, as a soft constraint",
        "baumgarte": BAUMGARTE,
        "allowed_depth_mm": 1000.0 * ALLOWED_DEPTH_M,
        "softness": SOFTNESS,
        "peak_depth_mm": round(1000.0 * plant.peak_depth_m, 4),
        "contact_qp_steps": plant.steps,
        "contact_qp_not_converged_steps": plant.not_converged_steps,
    }
    return info


__all__ = ("ImpulseContactPlant", "impulse_plant_info")
