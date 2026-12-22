"""A floor solved for contact impulses each step: no spring to bounce on, no pull, real stiction.

The penalty floor of :class:`~piginot.robotics.floating_base.NativeContactPlant` pushes back
through a stiff spring and damper per point. That suits standing, where the soles stay loaded,
but a sole landing at a few centimetres per second rebounds off the spring, and a smoothed
Coulomb law lets a loaded sole creep under any side load. Walking does both every step.

This plant instead solves, every step, a small convex QP for the impulses ``lambda`` at the
contact points (the formulation MuJoCo and many game engines use, here in its plain dense form
with :mod:`piginot.robotics.dense_qp`):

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
from numpy.typing import NDArray

from piginot.robotics.compiled import compiled
from piginot.robotics.dense_qp import FloatArray, solve_qp
from piginot.robotics.floating_base import (
    ContactPlant,
    ContactPoint,
    ContactState,
    Drive,
    GroundContact,
    implicit_joint_system,
)
from piginot.robotics.rigid_body import KinematicTree
from piginot.robotics.soft_sole import SoleLaw
from piginot.robotics.tree_state import TreeState

BAUMGARTE: Final = 0.2
"""Fraction of a point's depth in the floor removed per step."""
ALLOWED_DEPTH_M: Final = 2.0e-4
"""Depth a loaded point may rest at without being pushed out (keeps contacts from chattering)."""
CONTACT_MARGIN_M: Final = 2.0e-3
"""A point higher than this above the floor is not considered for contact this step."""
SOFTNESS: Final = 1.0e-3
"""Regularisation of the impulse QP relative to the diagonal of ``G``."""
MAX_NEWTON_STEPS: Final = 24
"""The most Newton steps of one contact QP, which bounds a step's time (20 is the most seen)."""
_PYRAMID_LO: Final = np.array([-np.inf, 0.0, -np.inf, 0.0, 0.0])
_PYRAMID_HI: Final = np.array([0.0, np.inf, 0.0, np.inf, np.inf])


def _pyramid_rows(points: int, rubbing: int, mu: float) -> FloatArray:
    """Constraint rows of the impulse QP: five per point (friction pyramid), one per joint."""
    # |x| <= mu z and |y| <= mu z as two one-sided rows each, then z itself.
    one = np.array(
        [
            [1.0, 0.0, -mu],
            [1.0, 0.0, mu],
            [0.0, 1.0, -mu],
            [0.0, 1.0, mu],
            [0.0, 0.0, 1.0],
        ]
    )
    rows = np.zeros((5 * points + rubbing, 3 * points + rubbing))
    rows[: 5 * points, : 3 * points] = np.kron(np.eye(points), one)
    rows[5 * points :, 3 * points :] = np.eye(rubbing)
    return rows


@compiled
def _problem(
    lhs: FloatArray,
    rhs: FloatArray,
    jac: FloatArray,
    v_ref: FloatArray,
    give_extra: FloatArray,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
    """One step's QP: ``(g_soft, v_free - v_ref, size, qd_free, minv_jt)``.

    ``lhs`` and ``rhs`` are the step's velocity equation without the floor, and ``jac`` the rows
    of the contact coordinates and then of the rubbing joints. ``v_ref`` and ``give_extra``
    (softness beyond :data:`SOFTNESS`) are per contact coordinate. ``size`` scales the unknowns:
    an impulse is ``size`` times the QP's.
    """
    nc = v_ref.size
    sides = np.concatenate((rhs.reshape(-1, 1), jac.T), axis=1)
    sol = np.linalg.solve(lhs, sides)
    qd_free: FloatArray = sol[:, 0].astype(np.float64)
    minv_jt: FloatArray = sol[:, 1:].astype(np.float64)
    g = jac @ minv_jt
    lin = jac @ qd_free
    give = np.diag(g).copy()
    size = np.ones(lin.size)
    if lin.size > nc:
        # Joint impulses are scaled so their share of G is of the size of a contact's.
        size[nc:] = np.sqrt(give[:nc].mean() / give[nc:])
        g = size.reshape(-1, 1) * g * size
        lin = size * lin
        give = give * size * size
    soft = SOFTNESS * np.maximum(give, 1.0e-12)
    soft[:nc] += give_extra
    lin[:nc] -= v_ref
    return g + np.diag(soft), lin, size, qd_free, minv_jt


@compiled
def _in_cone(x: FloatArray, bound: FloatArray, mu: float) -> FloatArray:
    """``x`` inside its limits exactly (the solver meets them to its tolerance)."""
    nc = x.size - bound.size
    out = x.copy()
    out[2:nc:3] = np.maximum(out[2:nc:3], 0.0)
    side = mu * out[2:nc:3]
    out[0:nc:3] = np.minimum(np.maximum(out[0:nc:3], -side), side)
    out[1:nc:3] = np.minimum(np.maximum(out[1:nc:3], -side), side)
    out[nc:] = np.minimum(np.maximum(out[nc:], -bound), bound)
    return out


class ImpulseContactPlant(ContactPlant):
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
        super().__init__(tree, points, ground)
        self.sole = sole
        self._rubbing = np.flatnonzero(tree.friction.numpy() > 0.0)
        self._friction = tree.friction.numpy()[self._rubbing]
        self._units = np.eye(tree.n)[self._rubbing]
        self._mu = ground.friction_mu / math.sqrt(2.0)
        # The last step's impulses and multipliers, kept per point and joint, so a step starts
        # from them even when another set of points is near the floor.
        p_count, rubbing = len(self.points), self._rubbing.size
        self._last_x = np.zeros(3 * p_count + rubbing)
        self._last_y = np.zeros(5 * p_count + rubbing)
        self._rows = {
            k: (
                _pyramid_rows(k, rubbing, self._mu),
                np.concatenate([np.tile(_PYRAMID_LO, k), np.zeros(rubbing)]),
                np.concatenate([np.tile(_PYRAMID_HI, k), np.zeros(rubbing)]),
            )
            for k in range(1, p_count + 1)
        }
        self.not_converged_steps = 0
        self.steps = 0
        self.peak_depth_m = 0.0

    def warm_up(self, state: TreeState, dt_s: float) -> None:
        super().warm_up(state, dt_s)
        n, every = self.tree.n, np.arange(len(self.points))
        kept = self.steps, self.not_converged_steps, self.peak_depth_m
        self._land(
            state, np.eye(n), np.zeros(n), dt_s, every, np.zeros((every.size, 3))
        )
        self.steps, self.not_converged_steps, self.peak_depth_m = kept
        self._last_x[:] = 0.0
        self._last_y[:] = 0.0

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
        """One step of ``dt_s``; the arguments mean what they do for the penalty plant."""
        tree = self.tree
        lhs, rhs = implicit_joint_system(
            tree, state, tau, dt_s, external, drive, drive_velocity
        )
        pos = state.points_m
        p_count = len(self.points)
        impulses = np.zeros((p_count, 3))
        idx = np.flatnonzero(pos[:, 2] <= CONTACT_MARGIN_M)
        if idx.size == 0:
            qd_next = self.joint_friction.velocities(lhs, rhs, dt_s)
        else:
            qd_next = self._land(state, lhs, rhs, dt_s, idx, impulses)
        return (
            state.q + dt_s * qd_next,
            qd_next,
            ContactState(impulses / dt_s, pos, state.points_velocity_m_s),
        )

    def _land(
        self,
        state: TreeState,
        lhs: FloatArray,
        rhs: FloatArray,
        dt_s: float,
        idx: NDArray[np.intp],
        impulses: FloatArray,
    ) -> FloatArray:
        """The step's end velocities with the points ``idx`` near the floor; fills ``impulses``."""
        k = idx.size
        nc = 3 * k
        rubbing = self._rubbing.size
        coords = (3 * idx[:, None] + np.arange(3)).ravel()
        v_ref, give_extra = np.zeros(nc), np.zeros(nc)
        depth = -state.points_m[idx, 2]
        self.peak_depth_m = max(self.peak_depth_m, float(depth.max()))
        if self.sole is None:
            # A point in the floor comes back out at BAUMGARTE of its depth per step (past
            # the allowed rest depth); a point above it may approach no faster than closes
            # the gap.
            v_ref[2::3] = np.where(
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
            v_ref[2::3] = np.where(
                depth > 0.0, law.force(depth) / denom, np.minimum(0.0, depth / dt_s)
            )
            give_extra[2::3] = 1.0 / (dt_s * denom)
        p_count = len(self.points)
        x_at = np.concatenate([coords, 3 * p_count + np.arange(rubbing)])
        y_at = np.concatenate(
            [
                (5 * idx[:, None] + np.arange(5)).ravel(),
                5 * p_count + np.arange(rubbing),
            ]
        )
        # Friction rows after the contact rows: a joint impulse against its velocity.
        jac = np.concatenate([state.points_jacobian[coords], self._units])
        g, lin, size, qd_free, minv_jt = _problem(lhs, rhs, jac, v_ref, give_extra)
        rows, lo, hi = self._rows[k]
        bound = dt_s * self._friction / size[nc:]
        lo[5 * k :], hi[5 * k :] = -bound, bound
        x, y, converged, _, _, _ = solve_qp(
            g,
            lin,
            rows,
            lo,
            hi,
            self._last_x[x_at],
            self._last_y[y_at],
            1.0e-9,
            1.0e-9,
            MAX_NEWTON_STEPS,
        )
        push = size * _in_cone(x, bound, self._mu)
        impulses[idx] = push[:nc].reshape(k, 3)
        self._last_x[:] = 0.0
        self._last_y[:] = 0.0
        self._last_x[x_at] = x
        self._last_y[y_at] = y
        self.steps += 1
        if not converged:
            self.not_converged_steps += 1
        return np.asarray(qd_free + minv_jt @ push, dtype=np.float64)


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
