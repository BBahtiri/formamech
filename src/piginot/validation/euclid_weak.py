"""Zero-forward-solve EUCLID weak-form constitutive discovery from DIC + forces (W2.4).

Identifies sparse, strictly polyconvex hyperelastic strain-energy laws directly
from measured full-field Digital Image Correlation (DIC) nodal displacements and
boundary reaction forces **without running a single forward FEM solve**, by
assembling the linear-in-parameters weak-form internal momentum balance over
interior free DOFs and boundary reaction sums:

.. math::

    W(F; \\theta) = \\theta_1 (\\bar{I}_1 - 3) + \\theta_2 (\\bar{I}_2 - 3)
                   + \\theta_3 (\\bar{I}_1 - 3)^2 + \\theta_4 (\\bar{I}_1 - 3)^3
                   + \\frac{\\theta_5}{2} (J - 1)^2, \\qquad \\theta_k \\ge 0

Maintains strict ASME V&V 10 epistemic discipline: synthetic DIC runs remain
capped at ``ExperimentalValidationTier.UNVALIDATED``.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import nnls  # type: ignore[import-untyped]

from piginot.contracts.canonical import canonical_json_bytes
from piginot.validation.contracts import ExperimentalValidationTier

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

EUCLID_WEAK_SCHEMA: Final = "formamech.euclid-weak-discovery-v1"
EUCLID_FEATURE_NAMES: Final[tuple[str, ...]] = (
    "c10_I1bar",
    "c01_I2bar",
    "c20_I1bar2",
    "c30_I1bar3",
    "bulk_half_Jm1_sq",
)


def _sha256_doc(doc: object) -> str:
    return hashlib.sha256(canonical_json_bytes(doc)).hexdigest()


@dataclass(frozen=True, slots=True)
class EuclidDicFrame:
    """One full-field 2D plane-strain DIC snapshot + measured boundary reaction."""

    frame_id: str
    nodal_displacement_mm: FloatArray  # (N, 2)
    reaction_node_indices: IntArray  # nodes on loaded boundary
    reaction_axis: int  # 0 for Fx, 1 for Fy
    measured_reaction_n: float
    thickness_mm: float = 1.0


@dataclass(frozen=True, slots=True)
class EuclidDiscoveryResult:
    """Sparse polyconvex constitutive law discovered via zero-FEM EUCLID weak form."""

    coefficients: dict[str, float]
    active_terms: tuple[str, ...]
    interior_equilibrium_residual: float
    reaction_relative_error: float
    forward_fem_solves_used: int
    is_physical_experiment: bool
    experimental_validation_tier: ExperimentalValidationTier
    formula_expression: str
    receipt_sha256: str

    def document(self) -> dict[str, Any]:
        return {
            "schema": EUCLID_WEAK_SCHEMA,
            "coefficients": {k: float(v) for k, v in self.coefficients.items()},
            "active_terms": list(self.active_terms),
            "interior_equilibrium_residual": float(self.interior_equilibrium_residual),
            "reaction_relative_error": float(self.reaction_relative_error),
            "forward_fem_solves_used": self.forward_fem_solves_used,
            "is_physical_experiment": self.is_physical_experiment,
            "experimental_validation_tier": self.experimental_validation_tier.value,
            "formula_expression": self.formula_expression,
            "receipt_sha256": self.receipt_sha256,
        }


def _tri_shape_gradients(
    nodes: FloatArray,
    triangles: IntArray,
) -> tuple[FloatArray, FloatArray]:
    """Compute constant P1 triangle areas ``(E,)`` and reference shape gradients ``(E, 3, 2)``."""
    v0 = nodes[triangles[:, 0]]
    v1 = nodes[triangles[:, 1]]
    v2 = nodes[triangles[:, 2]]
    x0, y0 = v0[:, 0], v0[:, 1]
    x1, y1 = v1[:, 0], v1[:, 1]
    x2, y2 = v2[:, 0], v2[:, 1]
    det2 = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
    areas = 0.5 * np.abs(det2)
    inv_det = 1.0 / np.where(np.abs(det2) > 1.0e-15, det2, 1.0)

    grads = np.zeros((triangles.shape[0], 3, 2), dtype=np.float64)
    grads[:, 0, 0] = (y1 - y2) * inv_det
    grads[:, 0, 1] = (x2 - x1) * inv_det
    grads[:, 1, 0] = (y2 - y0) * inv_det
    grads[:, 1, 1] = (x0 - x2) * inv_det
    grads[:, 2, 0] = (y0 - y1) * inv_det
    grads[:, 2, 1] = (x1 - x0) * inv_det
    return areas, grads


def _feature_first_piola_2d_plane_strain(f2d: FloatArray) -> FloatArray:
    """Exact 2x2 plane-strain First Piola stress basis ``(E, K=5, 2, 2)`` for each term."""
    n_elem = f2d.shape[0]
    # Embed 2D plane strain into 3x3 with F33 = 1
    f3 = np.zeros((n_elem, 3, 3), dtype=np.float64)
    f3[:, :2, :2] = f2d
    f3[:, 2, 2] = 1.0

    # Invariants of C = F^T F
    c = np.einsum("eji,ejk->eik", f3, f3)
    i1 = c[:, 0, 0] + c[:, 1, 1] + c[:, 2, 2]
    tr_c2 = np.einsum("eij,eij->e", c, c)
    i2 = 0.5 * (i1 * i1 - tr_c2)
    j = f2d[:, 0, 0] * f2d[:, 1, 1] - f2d[:, 0, 1] * f2d[:, 1, 0]
    j_safe = np.maximum(j, 1.0e-9)

    # Inverse transpose of 3x3 F
    finv_t = np.zeros_like(f3)
    finv_t[:, 0, 0] = f2d[:, 1, 1] / j_safe
    finv_t[:, 0, 1] = -f2d[:, 1, 0] / j_safe
    finv_t[:, 1, 0] = -f2d[:, 0, 1] / j_safe
    finv_t[:, 1, 1] = f2d[:, 0, 0] / j_safe
    finv_t[:, 2, 2] = 1.0

    # Exact derivatives of I1bar = J^(-2/3) I1 and I2bar = J^(-4/3) I2 wrt F
    jm23 = j_safe ** (-2.0 / 3.0)
    jm43 = j_safe ** (-4.0 / 3.0)
    i1bar = jm23 * i1

    # dI1/dF = 2 F ; dJ/dF = J F^{-T}
    di1bar_df = jm23[:, None, None] * (
        2.0 * f3 - (2.0 / 3.0) * i1[:, None, None] * finv_t
    )
    # dI2/dF = 2 (I1 F - F C)
    fc = np.einsum("eik,ekj->eij", f3, c)
    di2_df = 2.0 * (i1[:, None, None] * f3 - fc)
    di2bar_df = jm43[:, None, None] * (
        di2_df - (4.0 / 3.0) * i2[:, None, None] * finv_t
    )
    # d/dF [0.5 * (J - 1)^2] = (J - 1) J F^{-T}
    dvol_df = ((j_safe - 1.0) * j_safe)[:, None, None] * finv_t

    d1 = i1bar - 3.0
    basis = np.zeros((n_elem, 5, 2, 2), dtype=np.float64)
    basis[:, 0] = di1bar_df[:, :2, :2]
    basis[:, 1] = di2bar_df[:, :2, :2]
    basis[:, 2] = (2.0 * d1)[:, None, None] * di1bar_df[:, :2, :2]
    basis[:, 3] = (3.0 * (d1**2))[:, None, None] * di1bar_df[:, :2, :2]
    basis[:, 4] = dvol_df[:, :2, :2]
    return basis


def evaluate_euclid_basis_forces(
    nodes: FloatArray,
    triangles: IntArray,
    nodal_disp: FloatArray,
    *,
    thickness_mm: float = 1.0,
) -> FloatArray:
    """Assemble weak-form internal nodal force matrix ``(2*N, 5)`` with zero FEM solves."""
    n_nodes = nodes.shape[0]
    areas, grads = _tri_shape_gradients(nodes, triangles)
    # Element displacement gradient grad_u[e, i, j] = sum_a u[tri[e,a], i] * dN_a/dX_j
    u_el = nodal_disp[triangles]  # (E, 3, 2)
    grad_u = np.einsum("eai,eaj->eij", u_el, grads)
    f2d = grad_u + np.eye(2, dtype=np.float64)[None, :, :]

    p_basis = _feature_first_piola_2d_plane_strain(f2d)  # (E, 5, 2, 2)
    # f_el[e, a, i, k] = area[e] * t * sum_j P_basis[e, k, i, j] * grad_N[e, a, j]
    f_el = np.einsum(
        "e,ekij,eaj->eaik",
        areas * float(thickness_mm),
        p_basis,
        grads,
    )

    f_global = np.zeros((n_nodes, 2, 5), dtype=np.float64)
    for local_a in range(3):
        np.add.at(f_global, triangles[:, local_a], f_el[:, local_a])
    return f_global.reshape(2 * n_nodes, 5)


def discover_constitutive_euclid_weak(
    nodes_mm: FloatArray,
    triangles: IntArray,
    frames: Sequence[EuclidDicFrame],
    *,
    free_dof_indices: IntArray,
    reaction_weight: float = 10.0,
    l1_sparsity_threshold: float = 1.0e-3,
    is_physical_experiment: bool = False,
) -> EuclidDiscoveryResult:
    """Discover a sparse polyconvex hyperelastic law via EUCLID weak-form NNLS.

    Uses zero forward FEM solves: assembles the linear system over free interior
    DOFs (internal forces = 0) and boundary reaction sums (sum internal force =
    measured reaction force), solves via iterative reweighted nonnegative least
    squares for sparsity, and enforces strict ASME V&V 10 epistemic caps.
    """
    if not frames:
        raise ValueError("at least one DIC frame is required")
    nodes = np.asarray(nodes_mm, dtype=np.float64)
    tris = np.asarray(triangles, dtype=np.int64)
    free_dofs = np.asarray(free_dof_indices, dtype=np.int64).reshape(-1)

    rows_a: list[FloatArray] = []
    rows_b: list[FloatArray] = []
    reac_a_list: list[FloatArray] = []
    reac_b_list: list[float] = []

    for fr in frames:
        f_mat = evaluate_euclid_basis_forces(
            nodes, tris, fr.nodal_displacement_mm, thickness_mm=fr.thickness_mm
        )
        if free_dofs.size > 0:
            a_free = f_mat[free_dofs]
            # Normalize free-DOF row scale so reaction balance and interior balance are balanced
            scale_free = max(math.sqrt(float(free_dofs.size)), 1.0)
            rows_a.append(a_free / scale_free)
            rows_b.append(np.zeros(free_dofs.size, dtype=np.float64))

        # Reaction balance row: sum_{I in Gamma} f_int[I, axis] = R_measured
        reac_dofs = 2 * np.asarray(fr.reaction_node_indices, dtype=np.int64) + int(
            fr.reaction_axis
        )
        a_reac = np.sum(f_mat[reac_dofs], axis=0, keepdims=True)  # (1, 5)
        reac_a_list.append(a_reac[0])
        reac_b_list.append(float(fr.measured_reaction_n))
        rows_a.append(float(reaction_weight) * a_reac)
        rows_b.append(
            np.array([float(reaction_weight) * float(fr.measured_reaction_n)])
        )

    a_sys = np.vstack(rows_a)
    b_sys = np.concatenate(rows_b)

    # Nonnegative least squares + hard-threshold sparse pruning & refit (guarantees polyconvexity!)
    col_norms = np.maximum(np.linalg.norm(a_sys, axis=0), 1.0e-12)
    a_scaled = a_sys / col_norms[None, :]
    theta_scaled, _ = nnls(a_scaled, b_sys)
    theta = theta_scaled / col_norms

    # Prune tiny spurious terms relative to dominant scale and refit on active support
    max_coeff = max(float(np.max(theta)), 1.0e-12)
    active_mask = theta >= float(l1_sparsity_threshold) * max_coeff
    if not bool(np.any(active_mask)):
        active_mask[0] = True
    a_act = a_scaled[:, active_mask]
    th_act, _ = nnls(a_act, b_sys)
    theta_sparse = np.zeros(5, dtype=np.float64)
    theta_sparse[active_mask] = th_act / col_norms[active_mask]

    # Compute exact interior equilibrium residual and reaction force error
    free_res_sq = 0.0
    free_cnt = 0
    for fr in frames:
        f_mat = evaluate_euclid_basis_forces(
            nodes, tris, fr.nodal_displacement_mm, thickness_mm=fr.thickness_mm
        )
        if free_dofs.size > 0:
            f_free = f_mat[free_dofs] @ theta_sparse
            free_res_sq += float(np.sum(f_free**2))
            free_cnt += int(free_dofs.size)
    interior_rmse = math.sqrt(free_res_sq / max(free_cnt, 1))

    reac_preds = np.array(
        [float(a @ theta_sparse) for a in reac_a_list], dtype=np.float64
    )
    reac_meas = np.array(reac_b_list, dtype=np.float64)
    reac_rel_err = float(
        np.linalg.norm(reac_preds - reac_meas)
        / max(float(np.linalg.norm(reac_meas)), 1.0e-12)
    )

    coeffs = {
        name: float(val)
        for name, val in zip(EUCLID_FEATURE_NAMES, theta_sparse, strict=True)
    }
    active_names = tuple(name for name, val in coeffs.items() if val > 0.0)

    # Human-readable S25 formula expression
    expr_parts: list[str] = []
    if coeffs["c10_I1bar"] > 0.0:
        expr_parts.append(f"{coeffs['c10_I1bar']:.4g} * (I1bar - 3)")
    if coeffs["c01_I2bar"] > 0.0:
        expr_parts.append(f"{coeffs['c01_I2bar']:.4g} * (I2bar - 3)")
    if coeffs["c20_I1bar2"] > 0.0:
        expr_parts.append(f"{coeffs['c20_I1bar2']:.4g} * (I1bar - 3) ** 2")
    if coeffs["c30_I1bar3"] > 0.0:
        expr_parts.append(f"{coeffs['c30_I1bar3']:.4g} * (I1bar - 3) ** 3")
    if coeffs["bulk_half_Jm1_sq"] > 0.0:
        expr_parts.append(f"{coeffs['bulk_half_Jm1_sq']:.4g} / 2 * (J - 1) ** 2")
    formula_str = " + ".join(expr_parts) if expr_parts else "0"

    exp_tier = (
        ExperimentalValidationTier.COUPON_CALIBRATED
        if is_physical_experiment
        else ExperimentalValidationTier.UNVALIDATED
    )
    body = {
        "schema": EUCLID_WEAK_SCHEMA,
        "coefficients": coeffs,
        "active_terms": list(active_names),
        "interior_equilibrium_residual": interior_rmse,
        "reaction_relative_error": reac_rel_err,
        "forward_fem_solves_used": 0,
        "is_physical_experiment": is_physical_experiment,
        "experimental_validation_tier": exp_tier.value,
        "formula_expression": formula_str,
    }
    return EuclidDiscoveryResult(
        coefficients=coeffs,
        active_terms=active_names,
        interior_equilibrium_residual=interior_rmse,
        reaction_relative_error=reac_rel_err,
        forward_fem_solves_used=0,
        is_physical_experiment=is_physical_experiment,
        experimental_validation_tier=exp_tier,
        formula_expression=formula_str,
        receipt_sha256=_sha256_doc(body),
    )


__all__ = (
    "EUCLID_FEATURE_NAMES",
    "EUCLID_WEAK_SCHEMA",
    "EuclidDicFrame",
    "EuclidDiscoveryResult",
    "discover_constitutive_euclid_weak",
    "evaluate_euclid_basis_forces",
)
