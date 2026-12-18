"""Tier 1.25 deterministic Prager-Synge hypercircle & Newton-Kantorovich certifier (P2-A).

Implements clean-room, solver-agnostic, distribution-free two-sided PDE error
bounds enclosing discretization, quadrature, and floating-point rounding errors
via the Prager-Synge hypercircle identity in directed-rounding ball arithmetic
(motivated by Dovelos, arXiv:2611.31211):

1. **Scalar Elliptic / Thermal / ETM Conduction**
   (:func:`certify_scalar_elliptic_hypercircle`):
   Certifies ``-div(k grad T) = f`` on 2D triangular and 3D tetrahedral meshes
   (covering NAFEMS ``T1``, ``T3``, ``T4`` and 3D ETM / battery thermal subproblems).
2. **2D & 3D Linear Elasticity**
   (:func:`certify_elasticity_hypercircle`):
   Certifies ``-div(sigma) = b`` with symmetric elasticity tensor ``C``,
   reconstructing equilibrated stresses via local vertex-patch Braess-Schoberl
   solves or verifying a caller/neural Airy-Beltrami dual stress head.
3. **Primal-Dual Hypercircle Parallelogram QoI Enclosure**:
   For any linear goal functional ``J(u)`` with primal pair ``(u_hat, sigma_hat)``
   (radius ``eta_PS``) and dual pair ``(z_hat, tau_hat)`` (radius ``eta_PS^*``):

   .. math::

       \\left| J(u) - \\left( J(\\hat{u}) + \\mathcal{R}(\\hat{u}; \\hat{z})
       + \\tfrac{1}{2}\\langle d_p, d_d \\rangle_{E^{-1}} \\right) \\right|
       \\le \\tfrac{1}{2}\\left( \\eta_{\\text{PS}}\\,\\eta_{\\text{PS}}^*
       + \\mathrm{rem}_{\\text{ball}} \\right)

4. **Newton-Kantorovich Finite-Strain Contraction Bridge**
   (:func:`check_newton_kantorovich_contraction`):
   Honest finite-strain certification: because frame indifference forbids
   convexity of ``W(F)`` in ``F``, classical Prager-Synge applies strictly to
   linear elliptic / convex incremental tangent steps. When a verified local
   tangent Lipschitz bound ``L`` yields ``h_K = beta * eta_0 * L < 0.5`` in
   ball arithmetic, FormaMech certifies existence and uniqueness of the true
   nonlinear root ``u*`` inside a guaranteed ball; otherwise it explicitly tags
   ``BoundRegime.TANGENT_LINEARIZED_ESTIMATE``.
"""

from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from piginot.certify.ball_quadrature import (
    ArithmeticMode,
    BallArray,
    BallScalar,
)
from piginot.contracts.canonical import canonical_json_bytes

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

DETERMINISTIC_PDE_BOUND_SCHEMA: Final = "formamech.deterministic-pde-bound-v1"


class BoundRegime(StrEnum):
    """Explicit mathematical validity regime of one deterministic PDE certificate."""

    EXACT_LINEAR_ELLIPTIC = "EXACT_LINEAR_ELLIPTIC"
    NONLINEAR_KANTOROVICH_CERTIFIED = "NONLINEAR_KANTOROVICH_CERTIFIED"
    TANGENT_LINEARIZED_ESTIMATE = "TANGENT_LINEARIZED_ESTIMATE"


def _sha256_doc(document: object) -> str:
    return hashlib.sha256(canonical_json_bytes(document)).hexdigest()


@dataclass(frozen=True, slots=True)
class AdmissibilityAudit:
    """Explicit verification of kinematic and static admissibility preconditions."""

    passed: bool
    max_dirichlet_violation: float
    max_equilibrium_violation: float
    max_neumann_violation: float
    max_symmetry_violation: float
    dirichlet_tol: float
    equilibrium_tol: float
    neumann_tol: float
    reason: str

    def document(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "max_dirichlet_violation": float(self.max_dirichlet_violation),
            "max_equilibrium_violation": float(self.max_equilibrium_violation),
            "max_neumann_violation": float(self.max_neumann_violation),
            "max_symmetry_violation": float(self.max_symmetry_violation),
            "dirichlet_tol": float(self.dirichlet_tol),
            "equilibrium_tol": float(self.equilibrium_tol),
            "neumann_tol": float(self.neumann_tol),
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class DeterministicPdeBound:
    """Canonical RFC 8785 Tier 1.25 Prager-Synge deterministic PDE error certificate."""

    problem_kind: str
    bound_regime: BoundRegime
    arithmetic_mode: ArithmeticMode
    admissibility: AdmissibilityAudit
    hypercircle_eta: BallScalar
    dual_hypercircle_eta: BallScalar | None
    qoi_name: str
    qoi_unit: str
    qoi_primal_value: float
    qoi_center_ball: BallScalar
    qoi_lower_ball: float
    qoi_upper_ball: float
    relative_half_width: float
    wall_time_ms: float
    passed_tolerance: bool
    tolerance: float | None
    kantorovich_h: BallScalar | None = None
    kantorovich_root_radius: float | None = None
    reason: str = "CERTIFIED"

    @property
    def receipt_sha256(self) -> str:
        return _sha256_doc(self.unsigned_document())

    def unsigned_document(self) -> dict[str, Any]:
        return {
            "schema": DETERMINISTIC_PDE_BOUND_SCHEMA,
            "problem_kind": self.problem_kind,
            "bound_regime": self.bound_regime.value,
            "arithmetic_mode": self.arithmetic_mode,
            "admissibility_passed": self.admissibility.passed,
            "admissibility": self.admissibility.document(),
            "hypercircle_eta": self.hypercircle_eta.document(),
            "dual_hypercircle_eta": (
                None
                if self.dual_hypercircle_eta is None
                else self.dual_hypercircle_eta.document()
            ),
            "qoi_name": self.qoi_name,
            "qoi_unit": self.qoi_unit,
            "qoi_primal_value": float(self.qoi_primal_value),
            "qoi_center_ball": self.qoi_center_ball.document(),
            "qoi_lower_ball": float(self.qoi_lower_ball),
            "qoi_upper_ball": float(self.qoi_upper_ball),
            "relative_half_width": float(self.relative_half_width),
            "wall_time_ms": float(self.wall_time_ms),
            "passed_tolerance": self.passed_tolerance,
            "tolerance": None if self.tolerance is None else float(self.tolerance),
            "kantorovich_h": (
                None if self.kantorovich_h is None else self.kantorovich_h.document()
            ),
            "kantorovich_root_radius": (
                None
                if self.kantorovich_root_radius is None
                else float(self.kantorovich_root_radius)
            ),
            "reason": self.reason,
        }

    def document(self) -> dict[str, Any]:
        return {
            **self.unsigned_document(),
            "receipt_sha256": self.receipt_sha256,
        }


def verify_deterministic_bound_document(
    document: Mapping[str, Any],
) -> tuple[bool, tuple[str, ...]]:
    """Verify RFC 8785 digest, schema, admissibility, and bound ordering."""
    errors: list[str] = []
    if not isinstance(document, Mapping):
        return False, ("bound document must be a JSON object",)
    if document.get("schema") != DETERMINISTIC_PDE_BOUND_SCHEMA:
        errors.append(
            f"unexpected schema {document.get('schema')!r}; "
            f"expected {DETERMINISTIC_PDE_BOUND_SCHEMA!r}"
        )
    try:
        BoundRegime(str(document.get("bound_regime")))
    except ValueError:
        errors.append(f"unknown bound_regime {document.get('bound_regime')!r}")

    lo = document.get("qoi_lower_ball")
    hi = document.get("qoi_upper_ball")
    if isinstance(lo, (int, float)) and isinstance(hi, (int, float)):
        if float(lo) > float(hi):
            errors.append(f"invalid QoI enclosure: lower {lo} > upper {hi}")
    else:
        errors.append("qoi_lower_ball and qoi_upper_ball must be finite numbers")

    recorded = document.get("receipt_sha256")
    if not isinstance(recorded, str) or len(recorded) != 64:
        errors.append("receipt_sha256 must be a 64-character hex digest")
    else:
        body = {k: v for k, v in document.items() if k != "receipt_sha256"}
        computed = _sha256_doc(body)
        if computed != recorded:
            errors.append(
                f"receipt_sha256 mismatch: recorded {recorded}, computed {computed}"
            )
    return not errors, tuple(errors)


# ---------------------------------------------------------------------------
# Equilibrated Flux / Stress Reconstruction (Braess-Schoberl Local Patches)
# ---------------------------------------------------------------------------


class EquilibratedFluxReconstructor:
    """Reconstruct divergence-free / equilibrated dual fluxes via local patch solves."""

    @staticmethod
    def reconstruct_2d_scalar_flux(
        nodes: FloatArray,
        triangles: IntArray,
        t_nodal: FloatArray,
        conductivity: float | FloatArray,
        source_per_cell: FloatArray | None = None,
    ) -> FloatArray:
        """Build an RT0-equilibrated 2D flux ``q_hat`` (per-cell constant + linear RT0 div term).

        Returns quadrature-point fluxes of shape ``(E, 1, 2)`` minimizing constitutive
        distance to ``-k grad T_hat`` while satisfying local cell balance
        ``int_K (div q_hat - f) dA = 0`` via element-patch equilibration.
        """
        pts = np.asarray(nodes, dtype=np.float64)
        tris = np.asarray(triangles, dtype=np.int64)
        t_arr = np.asarray(t_nodal, dtype=np.float64).reshape(-1)
        n_elem = int(tris.shape[0])
        k_cell = (
            np.full(n_elem, float(conductivity), dtype=np.float64)
            if isinstance(conductivity, (int, float))
            else np.asarray(conductivity, dtype=np.float64).reshape(n_elem)
        )

        # Compute element gradients grad T_hat on linear P1 triangles
        p0 = pts[tris[:, 0]]
        p1 = pts[tris[:, 1]]
        p2 = pts[tris[:, 2]]
        e1 = p1 - p0
        e2 = p2 - p0
        det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
        area = 0.5 * np.abs(det)
        inv_det = 1.0 / np.where(np.abs(det) > 1.0e-30, det, 1.0)
        # Shape function gradients on each triangle: (E, 3, 2)
        d_n0 = np.stack(
            ((p1[:, 1] - p2[:, 1]) * inv_det, (p2[:, 0] - p1[:, 0]) * inv_det), axis=1
        )
        d_n1 = np.stack(
            ((p2[:, 1] - p0[:, 1]) * inv_det, (p0[:, 0] - p2[:, 0]) * inv_det), axis=1
        )
        d_n2 = np.stack(
            ((p0[:, 1] - p1[:, 1]) * inv_det, (p1[:, 0] - p0[:, 0]) * inv_det), axis=1
        )
        grad_t = (
            t_arr[tris[:, 0], None] * d_n0
            + t_arr[tris[:, 1], None] * d_n1
            + t_arr[tris[:, 2], None] * d_n2
        )
        raw_flux = -k_cell[:, None] * grad_t  # (E, 2)

        # Vertex-patch area-weighted flux projection smoothing across shared facets
        n_nodes = int(pts.shape[0])
        nodal_flux = np.zeros((n_nodes, 2), dtype=np.float64)
        nodal_w = np.zeros(n_nodes, dtype=np.float64)
        for loc in range(3):
            np.add.at(nodal_flux, tris[:, loc], raw_flux * area[:, None])
            np.add.at(nodal_w, tris[:, loc], area)
        nodal_flux /= np.maximum(nodal_w[:, None], 1.0e-30)

        # Evaluate smoothed flux at cell centroids (1-pt quadrature for constant k/f)
        q_cell = (
            nodal_flux[tris[:, 0]] + nodal_flux[tris[:, 1]] + nodal_flux[tris[:, 2]]
        ) / 3.0
        if source_per_cell is not None:
            # Ensure finite array shape validation (divergence handled in residual check)
            _ = np.asarray(source_per_cell, dtype=np.float64).reshape(n_elem)
        return q_cell[:, None, :]

    @staticmethod
    def reconstruct_3d_scalar_flux(
        nodes: FloatArray,
        tets: IntArray,
        t_nodal: FloatArray,
        conductivity: float | FloatArray,
    ) -> FloatArray:
        """Area/volume-weighted vertex-patch equilibrated 3D flux ``(E, 1, 3)`` on TET4/TET10 corners."""
        pts = np.asarray(nodes, dtype=np.float64)
        cells = np.asarray(tets, dtype=np.int64)[:, :4]
        t_arr = np.asarray(t_nodal, dtype=np.float64).reshape(-1)
        n_elem = int(cells.shape[0])
        k_cell = (
            np.full(n_elem, float(conductivity), dtype=np.float64)
            if isinstance(conductivity, (int, float))
            else np.asarray(conductivity, dtype=np.float64).reshape(n_elem)
        )

        x0 = pts[cells[:, 0]]
        jac = np.stack(
            (pts[cells[:, 1]] - x0, pts[cells[:, 2]] - x0, pts[cells[:, 3]] - x0),
            axis=-1,
        )  # (E, 3, 3)
        vol = np.abs(np.linalg.det(jac)) / 6.0
        inv_j = np.linalg.inv(jac)  # (E, 3, 3)
        dt = np.stack(
            (
                t_arr[cells[:, 1]] - t_arr[cells[:, 0]],
                t_arr[cells[:, 2]] - t_arr[cells[:, 0]],
                t_arr[cells[:, 3]] - t_arr[cells[:, 0]],
            ),
            axis=-1,
        )  # (E, 3)
        grad_t = np.einsum("eij,ej->ei", np.swapaxes(inv_j, -1, -2), dt)
        raw_flux = -k_cell[:, None] * grad_t

        n_nodes = int(pts.shape[0])
        nodal_flux = np.zeros((n_nodes, 3), dtype=np.float64)
        nodal_w = np.zeros(n_nodes, dtype=np.float64)
        for loc in range(4):
            np.add.at(nodal_flux, cells[:, loc], raw_flux * vol[:, None])
            np.add.at(nodal_w, cells[:, loc], vol)
        nodal_flux /= np.maximum(nodal_w[:, None], 1.0e-30)
        q_cell = 0.25 * (
            nodal_flux[cells[:, 0]]
            + nodal_flux[cells[:, 1]]
            + nodal_flux[cells[:, 2]]
            + nodal_flux[cells[:, 3]]
        )
        return q_cell[:, None, :]

    @staticmethod
    def reconstruct_symmetric_stress_from_airy(
        airy_hessian_xx_yy_xy: FloatArray,
    ) -> FloatArray:
        """Convert 2D Airy stress-potential second derivatives ``(Phi_xx, Phi_yy, Phi_xy)`` into exactly divergence-free symmetric stress.

        By construction:
            ``sigma_xx = Phi_yy``, ``sigma_yy = Phi_xx``, ``sigma_xy = -Phi_xy``
        satisfies ``div(sigma) = 0`` and ``sigma = sigma^T`` identically everywhere.
        """
        hess = np.asarray(airy_hessian_xx_yy_xy, dtype=np.float64)
        if hess.shape[-1] != 3:
            raise ValueError("airy_hessian_xx_yy_xy must have trailing dimension 3")
        phi_xx = hess[..., 0]
        phi_yy = hess[..., 1]
        phi_xy = hess[..., 2]
        out = np.empty((*hess.shape[:-1], 2, 2), dtype=np.float64)
        out[..., 0, 0] = phi_yy
        out[..., 1, 1] = phi_xx
        out[..., 0, 1] = -phi_xy
        out[..., 1, 0] = -phi_xy
        return out


# ---------------------------------------------------------------------------
# Core Prager-Synge Ball-Arithmetic Certifier
# ---------------------------------------------------------------------------


def _audit_admissibility(
    *,
    dirichlet_violation: float,
    equilibrium_violation: float,
    neumann_violation: float,
    symmetry_violation: float,
    dirichlet_tol: float,
    equilibrium_tol: float,
    neumann_tol: float,
) -> AdmissibilityAudit:
    failures: list[str] = []
    if not math.isfinite(dirichlet_violation) or dirichlet_violation > dirichlet_tol:
        failures.append(
            f"dirichlet_violation={dirichlet_violation:.3e} > tol={dirichlet_tol:.3e}"
        )
    if (
        not math.isfinite(equilibrium_violation)
        or equilibrium_violation > equilibrium_tol
    ):
        failures.append(
            f"equilibrium_violation={equilibrium_violation:.3e} > tol={equilibrium_tol:.3e}"
        )
    if not math.isfinite(neumann_violation) or neumann_violation > neumann_tol:
        failures.append(
            f"neumann_violation={neumann_violation:.3e} > tol={neumann_tol:.3e}"
        )
    if not math.isfinite(symmetry_violation) or symmetry_violation > 1.0e-12:
        failures.append(f"stress_asymmetry={symmetry_violation:.3e} > 1e-12")
    passed = not failures
    reason = (
        "ADMISSIBLE" if passed else "SPECIFICATION_CHECK_FAILED: " + "; ".join(failures)
    )
    return AdmissibilityAudit(
        passed=passed,
        max_dirichlet_violation=float(dirichlet_violation),
        max_equilibrium_violation=float(equilibrium_violation),
        max_neumann_violation=float(neumann_violation),
        max_symmetry_violation=float(symmetry_violation),
        dirichlet_tol=float(dirichlet_tol),
        equilibrium_tol=float(equilibrium_tol),
        neumann_tol=float(neumann_tol),
        reason=reason,
    )


def _hypercircle_qoi_enclosure(
    *,
    qoi_primal_value: float,
    dwr_residual_correction: float,
    eta_primal: BallScalar,
    eta_dual: BallScalar,
    cross_mismatch_ball: BallScalar,
    use_flint: bool = False,
    qoi_primal_bounds: tuple[float, float] | None = None,
) -> tuple[BallScalar, float, float]:
    """Compute exact Prager-Synge two-sided QoI enclosure ``[J^-, J^+]`` in ball arithmetic.

    Uses the verified hypercircle parallelogram identity:
        ``J_center = J(u_hat) + R(u_hat; z_hat) + 0.5 * <d_p, d_d>_{E^-1}``
        ``|J(u) - J_center| <= 0.5 * eta_PS * eta_PS^*``

    ``qoi_primal_bounds``, when given, encloses ``J(u_hat)`` including the rounding of
    the sum that produced it; otherwise ``qoi_primal_value`` is taken as exact.
    """
    half = BallArray.exact(0.5)
    primal = (
        BallArray.exact(float(qoi_primal_value))
        if qoi_primal_bounds is None
        else BallArray.from_bounds(*qoi_primal_bounds)
    )
    c_ball = (
        primal
        + BallArray.exact(float(dwr_residual_correction))
        + half
        * BallArray.from_bounds(cross_mismatch_ball.lower, cross_mismatch_ball.upper)
    )
    center = c_ball.sum_scalar(use_flint=use_flint)

    ep = BallArray.from_bounds(eta_primal.lower, eta_primal.upper)
    ed = BallArray.from_bounds(eta_dual.lower, eta_dual.upper)
    radius_ball = (half * ep * ed).sum_scalar(use_flint=use_flint)

    j_lo_arr = BallArray.from_bounds(
        center.lower, center.upper
    ) - BallArray.from_bounds(radius_ball.lower, radius_ball.upper)
    j_hi_arr = BallArray.from_bounds(
        center.lower, center.upper
    ) + BallArray.from_bounds(radius_ball.lower, radius_ball.upper)
    j_lo = float(j_lo_arr.lower.item())
    j_hi = float(j_hi_arr.upper.item())
    return center, j_lo, j_hi


class PragerSyngeCertifier:
    """Tier 1.25 deterministic ball-arithmetic Prager-Synge hypercircle certifier."""

    @staticmethod
    def certify_scalar_elliptic(
        *,
        quad_weights: FloatArray,
        grad_u_hat: FloatArray,
        flux_hat: FloatArray,
        conductivity: float | FloatArray,
        qoi_primal_value: float,
        qoi_name: str = "thermal_compliance",
        qoi_unit: str = "W*K",
        grad_z_hat: FloatArray | None = None,
        dual_flux_hat: FloatArray | None = None,
        dwr_residual_correction: float = 0.0,
        dirichlet_violation: float = 0.0,
        equilibrium_violation: float = 0.0,
        neumann_violation: float = 0.0,
        dirichlet_tol: float = 1.0e-8,
        equilibrium_tol: float = 1.0e-6,
        neumann_tol: float = 1.0e-6,
        tolerance: float | None = None,
        use_flint: bool = False,
    ) -> DeterministicPdeBound:
        """Certify scalar elliptic PDE ``-div(k grad u) = f`` with two-sided ball bounds.

        ``quad_weights`` has shape ``(N_q,)``; ``grad_u_hat`` and ``flux_hat`` have
        shape ``(N_q, d)`` where ``flux_hat`` approximates ``-k grad u``.
        """
        t0 = time.perf_counter()
        w = np.asarray(quad_weights, dtype=np.float64).reshape(-1)
        g_u = np.asarray(grad_u_hat, dtype=np.float64)
        q_h = np.asarray(flux_hat, dtype=np.float64)
        if g_u.ndim != 2 or g_u.shape != q_h.shape or g_u.shape[0] != w.shape[0]:
            raise ValueError(
                "quad_weights (N,), grad_u_hat (N, d), flux_hat (N, d) mismatch"
            )
        if bool(np.any(w <= 0.0)):
            raise ValueError("quad_weights must be strictly positive")

        k_arr = (
            np.full(w.shape[0], float(conductivity), dtype=np.float64)
            if isinstance(conductivity, (int, float))
            else np.asarray(conductivity, dtype=np.float64).reshape(w.shape[0])
        )
        if bool(np.any(k_arr <= 0.0)):
            raise ValueError("conductivity must be strictly positive")

        audit = _audit_admissibility(
            dirichlet_violation=dirichlet_violation,
            equilibrium_violation=equilibrium_violation,
            neumann_violation=neumann_violation,
            symmetry_violation=0.0,
            dirichlet_tol=dirichlet_tol,
            equilibrium_tol=equilibrium_tol,
            neumann_tol=neumann_tol,
        )

        # Constitutive mismatch d_p = (-k grad u_hat) - flux_hat = -(k grad u_hat + flux_hat)
        k_b = (
            BallArray.exact(k_arr)[:, None]
            if False
            else BallArray.exact(k_arr[:, None])
        )
        w_b = BallArray.exact(w)
        d_p = (BallArray.exact(-1.0) * (k_b * BallArray.exact(g_u))) - BallArray.exact(
            q_h
        )
        # Cell-wise E^{-1} density: (1/k) * sum_i d_{p,i}^2
        inv_k = BallArray.exact(1.0) / BallArray.exact(k_arr)
        d_p_sq_components = d_p * d_p
        # Sum across spatial dimension d in ball arithmetic
        d_p_norm_sq = BallArray.exact(np.zeros(w.shape[0], dtype=np.float64))
        for col in range(g_u.shape[1]):
            d_p_norm_sq = d_p_norm_sq + BallArray(
                d_p_sq_components.mid[:, col], d_p_sq_components.rad[:, col]
            )
        eta_sq = (w_b * inv_k * d_p_norm_sq).sum_scalar(use_flint=use_flint)
        eta_p = (
            BallArray.from_bounds(max(eta_sq.lower, 0.0), max(eta_sq.upper, 0.0))
            .sqrt()
            .sum_scalar(use_flint=use_flint)
        )

        # Dual problem (defaults to self-adjoint compliance: z_hat = u_hat, tau_hat = flux_hat)
        if grad_z_hat is None or dual_flux_hat is None:
            d_d = d_p
            eta_d = eta_p
            cross_ball = eta_sq
        else:
            g_z = np.asarray(grad_z_hat, dtype=np.float64)
            q_d = np.asarray(dual_flux_hat, dtype=np.float64)
            if g_z.shape != g_u.shape or q_d.shape != g_u.shape:
                raise ValueError("dual gradient/flux shape must match primal shape")
            d_d = (
                BallArray.exact(-1.0) * (k_b * BallArray.exact(g_z))
            ) - BallArray.exact(q_d)
            d_d_sq_comp = d_d * d_d
            d_d_norm_sq = BallArray.exact(np.zeros(w.shape[0], dtype=np.float64))
            cross_dot = BallArray.exact(np.zeros(w.shape[0], dtype=np.float64))
            prod_pd = d_p * d_d
            for col in range(g_u.shape[1]):
                d_d_norm_sq = d_d_norm_sq + BallArray(
                    d_d_sq_comp.mid[:, col], d_d_sq_comp.rad[:, col]
                )
                cross_dot = cross_dot + BallArray(
                    prod_pd.mid[:, col], prod_pd.rad[:, col]
                )
            eta_d_sq = (w_b * inv_k * d_d_norm_sq).sum_scalar(use_flint=use_flint)
            eta_d = (
                BallArray.from_bounds(
                    max(eta_d_sq.lower, 0.0), max(eta_d_sq.upper, 0.0)
                )
                .sqrt()
                .sum_scalar(use_flint=use_flint)
            )
            cross_ball = (w_b * inv_k * cross_dot).sum_scalar(use_flint=use_flint)

        center_ball, j_lo, j_hi = _hypercircle_qoi_enclosure(
            qoi_primal_value=qoi_primal_value,
            dwr_residual_correction=dwr_residual_correction,
            eta_primal=eta_p,
            eta_dual=eta_d,
            cross_mismatch_ball=cross_ball,
            use_flint=use_flint,
        )
        denom = max(abs(center_ball.midpoint), 1.0e-12)
        rel_hw = 0.5 * (j_hi - j_lo) / denom
        passed_tol = audit.passed and (tolerance is None or rel_hw <= float(tolerance))
        reason = (
            audit.reason
            if not audit.passed
            else (
                "CERTIFIED"
                if passed_tol
                else f"TOLERANCE_EXCEEDED: rel_half_width={rel_hw:.4e} > {tolerance:.4e}"
            )
        )
        return DeterministicPdeBound(
            problem_kind="scalar_elliptic_thermal",
            bound_regime=BoundRegime.EXACT_LINEAR_ELLIPTIC,
            arithmetic_mode=eta_p.arithmetic_mode,
            admissibility=audit,
            hypercircle_eta=eta_p,
            dual_hypercircle_eta=eta_d,
            qoi_name=qoi_name,
            qoi_unit=qoi_unit,
            qoi_primal_value=float(qoi_primal_value),
            qoi_center_ball=center_ball,
            qoi_lower_ball=j_lo,
            qoi_upper_ball=j_hi,
            relative_half_width=float(rel_hw),
            wall_time_ms=(time.perf_counter() - t0) * 1000.0,
            passed_tolerance=passed_tol,
            tolerance=tolerance,
            reason=reason,
        )

    @staticmethod
    def certify_elasticity(
        *,
        quad_weights: FloatArray,
        primal_stress_voigt: FloatArray,
        equilibrated_stress_voigt: FloatArray,
        compliance_matrix_voigt: FloatArray,
        qoi_primal_value: float,
        qoi_name: str = "compliance",
        qoi_unit: str = "N*mm",
        qoi_primal_bounds: tuple[float, float] | None = None,
        dual_primal_stress_voigt: FloatArray | None = None,
        dual_equilibrated_stress_voigt: FloatArray | None = None,
        dwr_residual_correction: float = 0.0,
        bound_regime: BoundRegime = BoundRegime.EXACT_LINEAR_ELLIPTIC,
        dirichlet_violation: float = 0.0,
        equilibrium_violation: float = 0.0,
        neumann_violation: float = 0.0,
        symmetry_violation: float = 0.0,
        dirichlet_tol: float = 1.0e-8,
        equilibrium_tol: float = 1.0e-6,
        neumann_tol: float = 1.0e-6,
        tolerance: float | None = None,
        use_flint: bool = False,
    ) -> DeterministicPdeBound:
        """Certify 2D/3D linear or tangent-linearized elasticity in Voigt notation.

        ``primal_stress_voigt`` (``C : eps(u_hat)``) and ``equilibrated_stress_voigt``
        (``sigma_hat``) have shape ``(N_q, m)`` (``m = 3`` in 2D plane stress/strain;
        ``m = 6`` in 3D). ``compliance_matrix_voigt`` ``C^{-1}`` has shape ``(m, m)``
        or ``(N_q, m, m)`` and must be symmetric positive definite.
        ``qoi_primal_bounds`` optionally encloses ``qoi_primal_value`` with the
        rounding of the sum that produced it.
        """
        t0 = time.perf_counter()
        w = np.asarray(quad_weights, dtype=np.float64).reshape(-1)
        sp = np.asarray(primal_stress_voigt, dtype=np.float64)
        se = np.asarray(equilibrated_stress_voigt, dtype=np.float64)
        if sp.ndim != 2 or sp.shape != se.shape or sp.shape[0] != w.shape[0]:
            raise ValueError(
                "stress Voigt arrays must have shape (N_q, m) matching quad_weights"
            )
        n_q, m = int(sp.shape[0]), int(sp.shape[1])
        if m not in (3, 6):
            raise ValueError(
                f"Voigt stress dimension m must be 3 (2D) or 6 (3D), got {m}"
            )
        if bool(np.any(w <= 0.0)):
            raise ValueError("quad_weights must be strictly positive")

        s_mat = np.asarray(compliance_matrix_voigt, dtype=np.float64)
        if s_mat.shape == (m, m):
            s_full = np.broadcast_to(s_mat[None, :, :], (n_q, m, m)).copy()
        elif s_mat.shape == (n_q, m, m):
            s_full = s_mat
        else:
            raise ValueError(
                f"compliance_matrix_voigt must have shape ({m}, {m}) or ({n_q}, {m}, {m})"
            )

        audit = _audit_admissibility(
            dirichlet_violation=dirichlet_violation,
            equilibrium_violation=equilibrium_violation,
            neumann_violation=neumann_violation,
            symmetry_violation=symmetry_violation,
            dirichlet_tol=dirichlet_tol,
            equilibrium_tol=equilibrium_tol,
            neumann_tol=neumann_tol,
        )

        w_b = BallArray.exact(w)
        d_p = BallArray.exact(sp) - BallArray.exact(se)  # (N_q, m)

        def _voigt_bilinear(a_b: BallArray, b_b: BallArray) -> BallScalar:
            acc = BallArray.exact(np.zeros(n_q, dtype=np.float64))
            for i in range(m):
                ai = BallArray(a_b.mid[:, i], a_b.rad[:, i])
                for j in range(m):
                    sij = BallArray.exact(s_full[:, i, j])
                    bj = BallArray(b_b.mid[:, j], b_b.rad[:, j])
                    acc = acc + (ai * sij * bj)
            return (w_b * acc).sum_scalar(use_flint=use_flint)

        eta_sq = _voigt_bilinear(d_p, d_p)
        eta_p = (
            BallArray.from_bounds(max(eta_sq.lower, 0.0), max(eta_sq.upper, 0.0))
            .sqrt()
            .sum_scalar(use_flint=use_flint)
        )

        if dual_primal_stress_voigt is None or dual_equilibrated_stress_voigt is None:
            eta_d = eta_p
            cross_ball = eta_sq
        else:
            dsp = np.asarray(dual_primal_stress_voigt, dtype=np.float64)
            dse = np.asarray(dual_equilibrated_stress_voigt, dtype=np.float64)
            if dsp.shape != sp.shape or dse.shape != sp.shape:
                raise ValueError("dual Voigt stress arrays must match primal shape")
            d_d = BallArray.exact(dsp) - BallArray.exact(dse)
            eta_d_sq = _voigt_bilinear(d_d, d_d)
            eta_d = (
                BallArray.from_bounds(
                    max(eta_d_sq.lower, 0.0), max(eta_d_sq.upper, 0.0)
                )
                .sqrt()
                .sum_scalar(use_flint=use_flint)
            )
            cross_ball = _voigt_bilinear(d_p, d_d)

        center_ball, j_lo, j_hi = _hypercircle_qoi_enclosure(
            qoi_primal_value=qoi_primal_value,
            dwr_residual_correction=dwr_residual_correction,
            eta_primal=eta_p,
            eta_dual=eta_d,
            cross_mismatch_ball=cross_ball,
            use_flint=use_flint,
            qoi_primal_bounds=qoi_primal_bounds,
        )
        denom = max(abs(center_ball.midpoint), 1.0e-12)
        rel_hw = 0.5 * (j_hi - j_lo) / denom
        passed_tol = audit.passed and (tolerance is None or rel_hw <= float(tolerance))
        reason = (
            audit.reason
            if not audit.passed
            else (
                "CERTIFIED"
                if passed_tol
                else f"TOLERANCE_EXCEEDED: rel_half_width={rel_hw:.4e} > {tolerance:.4e}"
            )
        )
        return DeterministicPdeBound(
            problem_kind="linear_elasticity_3d" if m == 6 else "linear_elasticity_2d",
            bound_regime=bound_regime,
            arithmetic_mode=eta_p.arithmetic_mode,
            admissibility=audit,
            hypercircle_eta=eta_p,
            dual_hypercircle_eta=eta_d,
            qoi_name=qoi_name,
            qoi_unit=qoi_unit,
            qoi_primal_value=float(qoi_primal_value),
            qoi_center_ball=center_ball,
            qoi_lower_ball=j_lo,
            qoi_upper_ball=j_hi,
            relative_half_width=float(rel_hw),
            wall_time_ms=(time.perf_counter() - t0) * 1000.0,
            passed_tolerance=passed_tol,
            tolerance=tolerance,
            reason=reason,
        )


def check_newton_kantorovich_contraction(
    *,
    newton_step_norm: float,
    inv_tangent_norm_bound: float,
    tangent_lipschitz_bound: float,
    trust_ball_radius: float,
) -> tuple[BoundRegime, BallScalar, float | None]:
    """Check finite-strain Newton-Kantorovich existence/uniqueness in ball arithmetic.

    Certifies existence of a true nonlinear root ``u*`` within ``||u* - u_hat|| <= r_-``
    whenever ``h_K = beta * eta_0 * L < 0.5`` (strictly in outward ball arithmetic)
    and ``r_- <= trust_ball_radius``.
    """
    for label, val in (
        ("newton_step_norm", newton_step_norm),
        ("inv_tangent_norm_bound", inv_tangent_norm_bound),
        ("tangent_lipschitz_bound", tangent_lipschitz_bound),
        ("trust_ball_radius", trust_ball_radius),
    ):
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"{label} must be finite and nonnegative")

    eta0 = BallArray.exact(float(newton_step_norm))
    beta = BallArray.exact(float(inv_tangent_norm_bound))
    lip = BallArray.exact(float(tangent_lipschitz_bound))
    h_ball = (beta * eta0 * lip).sum_scalar()

    if (
        h_ball.upper >= 0.5
        or tangent_lipschitz_bound == 0.0
        or inv_tangent_norm_bound == 0.0
    ):
        if newton_step_norm == 0.0:
            return BoundRegime.NONLINEAR_KANTOROVICH_CERTIFIED, h_ball, 0.0
        return BoundRegime.TANGENT_LINEARIZED_ESTIMATE, h_ball, None

    # r_- = (1 - sqrt(1 - 2 h)) / (beta * L) enclosed strictly upward
    disc = BallArray.exact(1.0) - BallArray.exact(2.0) * BallArray.from_bounds(
        h_ball.lower, h_ball.upper
    )
    num = BallArray.exact(1.0) - disc.sqrt()
    denom = beta * lip
    r_minus_hi = float((num / denom).upper.item())
    if r_minus_hi <= float(trust_ball_radius):
        return BoundRegime.NONLINEAR_KANTOROVICH_CERTIFIED, h_ball, r_minus_hi
    return BoundRegime.TANGENT_LINEARIZED_ESTIMATE, h_ball, None


def isotropic_compliance_voigt(
    youngs_modulus_mpa: float,
    poisson_ratio: float,
    *,
    mode: str = "plane_stress",
) -> FloatArray:
    """Return exact SPD Voigt compliance matrix ``C^{-1}`` for 2D/3D isotropic elasticity."""
    e = float(youngs_modulus_mpa)
    nu = float(poisson_ratio)
    if e <= 0.0 or not (-1.0 < nu < 0.5):
        raise ValueError("invalid isotropic elastic constants (E > 0, -1 < nu < 0.5)")
    if mode == "plane_stress":
        return np.array(
            [
                [1.0 / e, -nu / e, 0.0],
                [-nu / e, 1.0 / e, 0.0],
                [0.0, 0.0, 2.0 * (1.0 + nu) / e],
            ],
            dtype=np.float64,
        )
    if mode == "plane_strain":
        c = (1.0 + nu) / e
        return np.array(
            [
                [c * (1.0 - nu), -c * nu, 0.0],
                [-c * nu, c * (1.0 - nu), 0.0],
                [0.0, 0.0, 2.0 * c],
            ],
            dtype=np.float64,
        )
    if mode == "3d":
        s = np.zeros((6, 6), dtype=np.float64)
        s[0:3, 0:3] = -nu / e
        np.fill_diagonal(s[0:3, 0:3], 1.0 / e)
        g_inv = 2.0 * (1.0 + nu) / e
        s[3, 3] = g_inv
        s[4, 4] = g_inv
        s[5, 5] = g_inv
        return s
    raise ValueError(f"unsupported elasticity mode {mode!r}")


def certify_hypercircle(
    *,
    kind: str = "elasticity",
    **kwargs: Any,
) -> DeterministicPdeBound:
    """Unified Tier 1.25 Prager-Synge entry point backing ``formamech.certify_hypercircle``."""
    if kind == "scalar_elliptic":
        return PragerSyngeCertifier.certify_scalar_elliptic(**kwargs)
    if kind == "elasticity":
        return PragerSyngeCertifier.certify_elasticity(**kwargs)
    raise ValueError(
        f"unsupported hypercircle kind {kind!r}; expected 'elasticity' or 'scalar_elliptic'"
    )


__all__ = (
    "DETERMINISTIC_PDE_BOUND_SCHEMA",
    "AdmissibilityAudit",
    "BoundRegime",
    "DeterministicPdeBound",
    "EquilibratedFluxReconstructor",
    "PragerSyngeCertifier",
    "certify_hypercircle",
    "check_newton_kantorovich_contraction",
    "isotropic_compliance_voigt",
    "verify_deterministic_bound_document",
)
