"""3D Tetrahedral Tier 1.25 Prager-Synge CRE Serving Bridge (W1.1).

Connects 3D tetrahedral meshes (:class:`~piginot.geometry.mesh3d.CanonicalMesh3D`),
nodal displacement fields ``u (N, 3)``, and either reconstructed or dual-head
equilibrated stresses directly to
:class:`~piginot.certify.hypercircle.PragerSyngeCertifier` in IEEE-754
outward-rounded ball arithmetic, emitting Passport-ready
:class:`~piginot.certify.passport.DeterministicCreEvidence`.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Final

import numpy as np
from numpy.typing import NDArray

from piginot.certify.hypercircle import (
    BoundRegime,
    DeterministicPdeBound,
    PragerSyngeCertifier,
    check_newton_kantorovich_contraction,
    isotropic_compliance_voigt,
)
from piginot.certify.passport import DeterministicCreEvidence
from piginot.geometry.mesh3d import CanonicalMesh3D

FloatArray = NDArray[np.float64]
CRE_3D_BRIDGE_SCHEMA: Final = "formamech.cre-3d-bridge-v1"


def _tet_corner_kinematics(
    nodes: FloatArray, cells_corner: NDArray[np.int64]
) -> tuple[FloatArray, FloatArray]:
    """Compute positive element volumes ``(E,)`` and P1 shape gradients ``(E, 4, 3)``."""
    p0 = nodes[cells_corner[:, 0]]
    p1 = nodes[cells_corner[:, 1]]
    p2 = nodes[cells_corner[:, 2]]
    p3 = nodes[cells_corner[:, 3]]

    # Edge matrix J = [p1 - p0, p2 - p0, p3 - p0] with columns as edge vectors
    j_mat = np.stack((p1 - p0, p2 - p0, p3 - p0), axis=-1)  # (E, 3, 3)
    det_j = np.linalg.det(j_mat)
    if np.any(det_j <= 0.0):
        raise ValueError("3D CRE bridge requires strictly positive tetrahedral volumes")
    vols = det_j / 6.0

    # Reference P1 gradients: grad_ref N0=[-1,-1,-1], N1=[1,0,0], N2=[0,1,0], N3=[0,0,1]
    grad_ref = np.array(
        [[-1.0, -1.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    j_inv_t = np.linalg.inv(j_mat).transpose(0, 2, 1)  # (E, 3, 3)
    # grad_phys[e, a, :] = J^{-T}[e] @ grad_ref[a]
    grad_phys = np.einsum("eij,aj->eai", j_inv_t, grad_ref)
    return vols, grad_phys


def compute_3d_element_linear_stress_voigt(
    mesh: CanonicalMesh3D,
    displacements_mm: FloatArray,
    *,
    youngs_modulus_mpa: float,
    poisson_ratio: float,
) -> tuple[FloatArray, FloatArray, float]:
    """Evaluate 3D element volumes, Voigt stresses ``(E, 6)``, and compliance ``(mJ)``.

    Voigt ordering matches :func:`isotropic_compliance_voigt`:
    ``[s_xx, s_yy, s_zz, s_yz, s_xz, s_xy]`` with engineering shear strains.
    Works for both ``TET4`` and ``TET10`` meshes via corner simplex quadrature.
    """
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    cells_all = np.asarray(mesh.cells, dtype=np.int64)
    cells_corner = cells_all[:, :4]
    u = np.asarray(displacements_mm, dtype=np.float64)
    if u.shape != nodes.shape or not np.all(np.isfinite(u)):
        raise ValueError(f"displacements_mm must have finite shape {nodes.shape}")

    vols, grad_n = _tet_corner_kinematics(nodes, cells_corner)
    u_elem = u[cells_corner]  # (E, 4, 3)
    # grad_u[e, i, j] = sum_a u_elem[e, a, i] * grad_n[e, a, j]
    grad_u = np.einsum("eai,eaj->eij", u_elem, grad_n)
    eps = 0.5 * (grad_u + grad_u.transpose(0, 2, 1))

    # Engineering Voigt strain [exx, eyy, ezz, 2*eyz, 2*exz, 2*exy]
    strain_voigt = np.stack(
        (
            eps[:, 0, 0],
            eps[:, 1, 1],
            eps[:, 2, 2],
            2.0 * eps[:, 1, 2],
            2.0 * eps[:, 0, 2],
            2.0 * eps[:, 0, 1],
        ),
        axis=-1,
    )
    s_mat = isotropic_compliance_voigt(youngs_modulus_mpa, poisson_ratio, mode="3d")
    c_mat = np.linalg.inv(s_mat)
    stress_voigt = strain_voigt @ c_mat.T
    # Total elastic strain energy = 0.5 * sum_e V_e * (sigma_e : eps_e) [N*mm = mJ]
    strain_energy_mj = float(
        0.5 * np.sum(vols * np.sum(stress_voigt * strain_voigt, axis=1))
    )
    return vols, stress_voigt, strain_energy_mj


def reconstruct_patch_smoothed_stress_3d(
    mesh: CanonicalMesh3D,
    vols: FloatArray,
    primal_stress_voigt: FloatArray,
) -> FloatArray:
    """Volume-weighted nodal patch recovery projecting primal stresses into smoother space."""
    n_nodes = len(mesh.nodes)
    cells_corner = np.asarray(mesh.cells, dtype=np.int64)[:, :4]
    nodal_num = np.zeros((n_nodes, 6), dtype=np.float64)
    nodal_den = np.zeros(n_nodes, dtype=np.float64)
    for local_v in range(4):
        idx = cells_corner[:, local_v]
        np.add.at(nodal_num, idx, primal_stress_voigt * vols[:, None])
        np.add.at(nodal_den, idx, vols)
    nodal_stress = nodal_num / np.maximum(nodal_den[:, None], 1.0e-15)
    return np.asarray(np.mean(nodal_stress[cells_corner], axis=1), dtype=np.float64)


@dataclass(frozen=True, slots=True)
class Cre3DCertificationResult:
    """Bundle- and Passport-ready result of 3D Tier 1.25 Prager-Synge certification."""

    bound: DeterministicPdeBound
    strain_energy_mj: float
    used_external_dual_stress: bool

    def to_cre_evidence(self) -> DeterministicCreEvidence:
        """Convert into a :class:`DeterministicCreEvidence` block for Credibility Passports."""
        return DeterministicCreEvidence(
            bound_regime=self.bound.bound_regime.value,
            arithmetic_mode=self.bound.arithmetic_mode,
            qoi_name=self.bound.qoi_name,
            unit=self.bound.qoi_unit,
            hypercircle_eta_upper=self.bound.hypercircle_eta.upper,
            qoi_lower=self.bound.qoi_lower_ball,
            qoi_upper=self.bound.qoi_upper_ball,
            passed_tolerance=self.bound.passed_tolerance,
            kantorovich_h_upper=(
                None
                if self.bound.kantorovich_h is None
                else self.bound.kantorovich_h.upper
            ),
        )


def certify_3d_elasticity_cre(
    mesh: CanonicalMesh3D,
    displacements_mm: FloatArray,
    *,
    youngs_modulus_mpa: float,
    poisson_ratio: float,
    equilibrated_stress_voigt: FloatArray | None = None,
    qoi_name: str = "total_strain_energy",
    qoi_unit: str = "mJ",
    tolerance: float | None = None,
    max_dirichlet_violation: float = 0.0,
    max_equilibrium_violation: float = 0.0,
    max_neumann_violation: float = 0.0,
    use_flint: bool = False,
    finite_strain_kantorovich: tuple[float, float, float, float] | None = None,
) -> Cre3DCertificationResult:
    """Certify a 3D tetrahedral displacement field via Tier 1.25 Prager-Synge CRE.

    Parameters
    ----------
    equilibrated_stress_voigt:
        Optional caller- or dual-head-supplied equilibrated stress tensor ``(E, 6)``.
        When omitted, uses volume-weighted nodal patch recovery so engineers can
        evaluate CRE mismatch immediately on any 3D operator prediction.
    finite_strain_kantorovich:
        Optional ``(newton_step_norm, inv_tangent_norm_bound, tangent_lipschitz_bound,
        trust_ball_radius)`` tuple activating honest finite-strain Newton-Kantorovich
        contraction checking (tagging ``NONLINEAR_KANTOROVICH_CERTIFIED`` vs.
        ``TANGENT_LINEARIZED_ESTIMATE``).
    """
    vols, primal_sigma, strain_energy_mj = compute_3d_element_linear_stress_voigt(
        mesh,
        displacements_mm,
        youngs_modulus_mpa=youngs_modulus_mpa,
        poisson_ratio=poisson_ratio,
    )
    used_ext = equilibrated_stress_voigt is not None
    if equilibrated_stress_voigt is None:
        sigma_eq = reconstruct_patch_smoothed_stress_3d(mesh, vols, primal_sigma)
    else:
        sigma_eq = np.asarray(equilibrated_stress_voigt, dtype=np.float64)
        if sigma_eq.shape != primal_sigma.shape:
            raise ValueError(
                f"equilibrated_stress_voigt shape {sigma_eq.shape} != {primal_sigma.shape}"
            )

    s_mat = isotropic_compliance_voigt(youngs_modulus_mpa, poisson_ratio, mode="3d")
    bound_regime = BoundRegime.EXACT_LINEAR_ELLIPTIC
    k_h = None
    k_r = None
    if finite_strain_kantorovich is not None:
        eta0, beta, lip, radius = finite_strain_kantorovich
        bound_regime, k_h, k_r = check_newton_kantorovich_contraction(
            newton_step_norm=eta0,
            inv_tangent_norm_bound=beta,
            tangent_lipschitz_bound=lip,
            trust_ball_radius=radius,
        )

    bound = PragerSyngeCertifier.certify_elasticity(
        quad_weights=vols,
        primal_stress_voigt=primal_sigma,
        equilibrated_stress_voigt=sigma_eq,
        compliance_matrix_voigt=s_mat,
        qoi_primal_value=strain_energy_mj,
        qoi_name=qoi_name,
        qoi_unit=qoi_unit,
        dirichlet_violation=max_dirichlet_violation,
        equilibrium_violation=max_equilibrium_violation,
        neumann_violation=max_neumann_violation,
        tolerance=tolerance,
        bound_regime=bound_regime,
        use_flint=use_flint,
    )
    if k_h is not None or k_r is not None:
        bound = replace(bound, kantorovich_h=k_h, kantorovich_root_radius=k_r)
    return Cre3DCertificationResult(
        bound=bound,
        strain_energy_mj=strain_energy_mj,
        used_external_dual_stress=used_ext,
    )


__all__ = (
    "CRE_3D_BRIDGE_SCHEMA",
    "Cre3DCertificationResult",
    "certify_3d_elasticity_cre",
    "compute_3d_element_linear_stress_voigt",
    "reconstruct_patch_smoothed_stress_3d",
)
