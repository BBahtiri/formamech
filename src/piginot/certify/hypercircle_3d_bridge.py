"""3D Tetrahedral Tier 1.25 Prager-Synge CRE Serving Bridge (W1.1).

Connects 3D tetrahedral meshes (:class:`~piginot.geometry.mesh3d.CanonicalMesh3D`),
nodal displacement fields ``u (N, 3)``, and either reconstructed or dual-head
equilibrated stresses directly to
:class:`~piginot.certify.hypercircle.PragerSyngeCertifier` in IEEE-754
outward-rounded ball arithmetic, emitting Passport-ready
:class:`~piginot.certify.passport.DeterministicCreEvidence`.

Two facts decide whether the interval is a proof:

* The primal stress is read from the whole element. ``TET10`` cells use their
  quadratic shape functions at a degree-2 rule, so the primal energy equals the
  energy of the field the solver returned. (Reading only the four corner nodes
  treats a quadratic field as linear and can put the interval nowhere near the
  solve.)
* The Prager-Synge bound holds only for a statically admissible stress: one in
  exact equilibrium inside every element, with no traction jump between elements,
  and equal to the applied traction on loaded and free faces. The bridge measures
  all three for the stress it uses, against the loads it is given, and passes the
  measured values to the certifier's admissibility audit. A recovered (averaged)
  stress is not in equilibrium, so its interval is reported as an estimate and does
  not pass. A caller-supplied equilibrated stress passes only when the measurement
  agrees.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Final

import numpy as np
from numpy.typing import NDArray

from piginot.certify.ball_quadrature import BallArray, BallScalar
from piginot.certify.equilibrated_stress_3d import (
    PiecewiseStress3D,
    equilibrate_stress_3d,
    equilibration_ineligibility,
    measure_piecewise_residuals,
    simplex_quadrature,
)
from piginot.certify.hypercircle import (
    BoundRegime,
    DeterministicPdeBound,
    PragerSyngeCertifier,
    check_newton_kantorovich_contraction,
    isotropic_compliance_voigt,
)
from piginot.certify.passport import DeterministicCreEvidence
from piginot.geometry.mesh3d import CanonicalMesh3D, CellType3D

if TYPE_CHECKING:
    from piginot.fem.backend_3d import DirichletBC3D, TractionBC3D

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
CRE_3D_BRIDGE_SCHEMA: Final = "formamech.cre-3d-bridge-v2"

# Relative tolerances for the static-admissibility audit. The measured residuals are
# divided by the largest primal stress (and the divergence is multiplied by the cell
# size), so these are dimensionless and independent of units and load level.
STATIC_ADMISSIBILITY_REL_TOL: Final = 1.0e-6

_CORNER_XI: Final = np.array(
    [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    dtype=np.float64,
)
_COMPONENT_INDEX: Final = {"x": 0, "y": 1, "z": 2}


def _physical_shape_gradients(
    nodes: FloatArray, cells: IntArray, cell_type: CellType3D, xi: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Isoparametric ``det J (E, P)`` and physical shape gradients ``(E, P, n_loc, 3)``.

    The Jacobian is built from every node of the cell, so curved ``TET10`` edges are
    honoured, and ``TET10`` gradients are the quadratic ones.
    """
    from piginot.fem.backend_3d import _tet_shape_grads_ref

    grad_ref = _tet_shape_grads_ref(cell_type, xi)  # (P, n_loc, 3)
    x_elem = nodes[cells]  # (E, n_loc, 3)
    jac = np.einsum("eai,paj->epij", x_elem, grad_ref)
    det_j = np.linalg.det(jac)
    if not bool(np.all(np.isfinite(det_j))) or bool(np.any(det_j <= 0.0)):
        raise ValueError(
            "3D CRE bridge requires a strictly positive Jacobian at every point"
        )
    j_inv_t = np.swapaxes(np.linalg.inv(jac), -1, -2)
    grad_phys = np.einsum("epij,paj->epai", j_inv_t, grad_ref)
    return np.asarray(det_j, dtype=np.float64), np.asarray(grad_phys, dtype=np.float64)


def _voigt_strain(grad_n: FloatArray, u_elem: FloatArray) -> FloatArray:
    """Engineering Voigt strain ``(E, P, 6)``: ``[exx, eyy, ezz, 2eyz, 2exz, 2exy]``."""
    grad_u = np.einsum("eai,epaj->epij", u_elem, grad_n)
    eps = 0.5 * (grad_u + np.swapaxes(grad_u, -1, -2))
    return np.stack(
        (
            eps[..., 0, 0],
            eps[..., 1, 1],
            eps[..., 2, 2],
            2.0 * eps[..., 1, 2],
            2.0 * eps[..., 0, 2],
            2.0 * eps[..., 0, 1],
        ),
        axis=-1,
    )


@dataclass(frozen=True, slots=True)
class LinearStressField3D:
    """Linear-elastic stress of one nodal field on a ``TET4``/``TET10`` mesh.

    ``quad_weights`` and ``stress_voigt`` sit on a degree-2 rule (4 points per
    cell), which integrates the energy of a straight-sided ``TET10`` field exactly
    and the hypercircle distance to a linear recovered stress exactly.
    ``corner_stress_voigt`` is each cell's own stress evaluated at its 4 corners.
    """

    quad_weights: FloatArray  # (E, Q) mm^3
    stress_voigt: FloatArray  # (E, Q, 6) MPa
    corner_stress_voigt: FloatArray  # (E, 4, 6) MPa
    quad_barycentric: FloatArray  # (Q, 4)
    strain_energy_mj: float

    @property
    def element_volumes(self) -> FloatArray:
        return np.asarray(np.sum(self.quad_weights, axis=1), dtype=np.float64)


def compute_3d_linear_stress_field(
    mesh: CanonicalMesh3D,
    displacements_mm: FloatArray,
    *,
    youngs_modulus_mpa: float,
    poisson_ratio: float,
) -> LinearStressField3D:
    """Primal stress of ``u`` with the cell's own shape functions (quadratic for TET10)."""
    if mesh.cell_type not in (CellType3D.TET4, CellType3D.TET10):
        raise ValueError(
            f"3D CRE bridge supports TET4 and TET10 meshes, got {mesh.cell_type.value}"
        )
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    cells = np.asarray(mesh.cells, dtype=np.int64)
    u = np.asarray(displacements_mm, dtype=np.float64)
    if u.shape != nodes.shape or not np.all(np.isfinite(u)):
        raise ValueError(f"displacements_mm must have finite shape {nodes.shape}")

    from piginot.fem.backend_3d import _tet_quadrature

    xi_q, w_q = _tet_quadrature(CellType3D.TET10)  # degree-2, 4 points, weights > 0
    det_q, grad_q = _physical_shape_gradients(nodes, cells, mesh.cell_type, xi_q)
    _, grad_c = _physical_shape_gradients(nodes, cells, mesh.cell_type, _CORNER_XI)
    u_elem = u[cells]
    c_mat = np.linalg.inv(
        isotropic_compliance_voigt(youngs_modulus_mpa, poisson_ratio, mode="3d")
    )
    strain_q = _voigt_strain(grad_q, u_elem)
    stress_q = strain_q @ c_mat.T
    stress_c = _voigt_strain(grad_c, u_elem) @ c_mat.T
    weights = det_q * w_q[None, :]
    # Total elastic strain energy = 0.5 * int sigma : eps  [N*mm = mJ]
    energy = float(0.5 * np.sum(weights * np.sum(stress_q * strain_q, axis=-1)))
    bary = np.column_stack((1.0 - np.sum(xi_q, axis=1), xi_q))
    return LinearStressField3D(
        quad_weights=np.asarray(weights, dtype=np.float64),
        stress_voigt=np.asarray(stress_q, dtype=np.float64),
        corner_stress_voigt=np.asarray(stress_c, dtype=np.float64),
        quad_barycentric=np.asarray(bary, dtype=np.float64),
        strain_energy_mj=energy,
    )


def compute_3d_element_linear_stress_voigt(
    mesh: CanonicalMesh3D,
    displacements_mm: FloatArray,
    *,
    youngs_modulus_mpa: float,
    poisson_ratio: float,
) -> tuple[FloatArray, FloatArray, float]:
    """Element volumes ``(E,)``, volume-mean Voigt stresses ``(E, 6)`` and energy (mJ).

    Voigt ordering matches :func:`isotropic_compliance_voigt`:
    ``[s_xx, s_yy, s_zz, s_yz, s_xz, s_xy]`` with engineering shear strains.
    ``TET10`` cells use their quadratic shape functions, so the energy is the energy
    of the field the solver returned, not of its corner-node interpolant.
    """
    field = compute_3d_linear_stress_field(
        mesh,
        displacements_mm,
        youngs_modulus_mpa=youngs_modulus_mpa,
        poisson_ratio=poisson_ratio,
    )
    vols = field.element_volumes
    mean_stress = (
        np.einsum("eq,eqk->ek", field.quad_weights, field.stress_voigt) / vols[:, None]
    )
    return vols, np.asarray(mean_stress, dtype=np.float64), field.strain_energy_mj


def recover_corner_stress_3d(
    mesh: CanonicalMesh3D, field: LinearStressField3D
) -> FloatArray:
    """Volume-weighted nodal average of the cells' corner stresses, as ``(E, 4, 6)``.

    The result is one value per corner node shared by every cell that touches it, so
    the recovered stress is continuous and linear in each cell. It is a smoothing,
    not an equilibration: it is generally not in equilibrium, and the admissibility
    audit says so.
    """
    n_nodes = len(mesh.nodes)
    corners = np.asarray(mesh.cells, dtype=np.int64)[:, :4]
    vols = field.element_volumes
    num = np.zeros((n_nodes, 6), dtype=np.float64)
    den = np.zeros(n_nodes, dtype=np.float64)
    for a in range(4):
        np.add.at(
            num, corners[:, a], field.corner_stress_voigt[:, a, :] * vols[:, None]
        )
        np.add.at(den, corners[:, a], vols)
    nodal = num / np.maximum(den[:, None], np.finfo(np.float64).tiny)
    return np.asarray(nodal[corners], dtype=np.float64)


@dataclass(frozen=True, slots=True)
class StaticAdmissibility3D:
    """Measured equilibrium of the stress used by the certificate (MPa, mm)."""

    stress_scale_mpa: float
    max_divergence_mpa_per_mm: float
    max_interelement_jump_mpa: float
    max_traction_mismatch_mpa: float
    relative_equilibrium_violation: float
    relative_neumann_violation: float

    def document(self) -> dict[str, Any]:
        return {
            "stress_scale_mpa": float(self.stress_scale_mpa),
            "max_divergence_mpa_per_mm": float(self.max_divergence_mpa_per_mm),
            "max_interelement_jump_mpa": float(self.max_interelement_jump_mpa),
            "max_traction_mismatch_mpa": float(self.max_traction_mismatch_mpa),
            "relative_equilibrium_violation": float(
                self.relative_equilibrium_violation
            ),
            "relative_neumann_violation": float(self.relative_neumann_violation),
            "relative_tolerance": STATIC_ADMISSIBILITY_REL_TOL,
            "admissible": bool(
                self.relative_equilibrium_violation <= STATIC_ADMISSIBILITY_REL_TOL
                and self.relative_neumann_violation <= STATIC_ADMISSIBILITY_REL_TOL
            ),
        }


def measure_static_admissibility_3d(
    mesh: CanonicalMesh3D,
    stress: FloatArray | PiecewiseStress3D,
    *,
    traction_bcs: Sequence[TractionBC3D],
    dirichlet_bcs: Sequence[DirichletBC3D] = (),
    stress_scale_mpa: float,
) -> StaticAdmissibility3D:
    """Measure how far a stress is from static admissibility.

    ``stress`` is either a cell-wise linear stress given at each cell's corners
    ``(E, 4, 6)`` (linear on the straight corner simplex) or a
    :class:`~piginot.certify.equilibrated_stress_3d.PiecewiseStress3D`. Three
    residuals are bounded over every cell and face, not sampled:

    * ``div sigma`` in every cell (no body force is assumed),
    * the traction jump ``[sigma n]`` across every interior face,
    * ``sigma n - t`` on every boundary face, where ``t`` is the applied traction on
      loaded faces and zero on free faces; components held by a support are skipped.

    Relative values divide by ``stress_scale_mpa``; the divergence is first
    multiplied by the longest edge of its cell.
    """
    if isinstance(stress, PiecewiseStress3D):
        field = stress
    else:
        corners = np.asarray(mesh.cells, dtype=np.int64)[:, :4]
        sig = np.asarray(stress, dtype=np.float64)
        if sig.shape != (corners.shape[0], 4, 6) or not bool(np.all(np.isfinite(sig))):
            raise ValueError(
                f"corner_stress_voigt must have finite shape ({corners.shape[0]}, 4, 6)"
            )
        field = PiecewiseStress3D.from_corner_values(mesh, sig)
    scale = float(stress_scale_mpa)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("stress_scale_mpa must be finite and > 0")
    res = measure_piecewise_residuals(
        mesh, field, traction_bcs=traction_bcs, dirichlet_bcs=dirichlet_bcs
    )
    return StaticAdmissibility3D(
        stress_scale_mpa=scale,
        max_divergence_mpa_per_mm=res.max_divergence_mpa_per_mm,
        max_interelement_jump_mpa=res.max_interelement_jump_mpa,
        max_traction_mismatch_mpa=res.max_traction_mismatch_mpa,
        relative_equilibrium_violation=max(
            res.max_divergence_times_h_mpa / scale,
            res.max_interelement_jump_mpa / scale,
        ),
        relative_neumann_violation=res.max_traction_mismatch_mpa / scale,
    )


def _ball_strain_energy(
    weights: FloatArray, stress_voigt: FloatArray, compliance: FloatArray
) -> BallScalar:
    """Outward-rounded ``0.5 * sum_q w_q * sigma_q . S . sigma_q`` of the given arrays.

    The certifier takes the primal stress as exact data; this encloses the energy of
    that data, so the rounding of the energy sum cannot move the interval inwards.
    """
    w = BallArray.exact(weights.reshape(-1))
    sig = stress_voigt.reshape(-1, 6)
    acc = BallArray.exact(np.zeros(sig.shape[0], dtype=np.float64))
    for i in range(6):
        s_i = BallArray.exact(sig[:, i])
        for j in range(6):
            if compliance[i, j] != 0.0:
                acc = acc + s_i * BallArray.exact(float(compliance[i, j])) * (
                    BallArray.exact(sig[:, j])
                )
    return (BallArray.exact(0.5) * w * acc).sum_scalar()


@dataclass(frozen=True, slots=True)
class Cre3DCertificationResult:
    """Bundle- and Passport-ready result of 3D Tier 1.25 Prager-Synge certification."""

    bound: DeterministicPdeBound
    strain_energy_mj: float
    used_external_dual_stress: bool
    static_admissibility: StaticAdmissibility3D
    # "equilibrated" (built here, exactly balanced), "recovered" (a nodal average,
    # not balanced) or "external" (supplied by the caller).
    dual_stress_method: str = "recovered"
    # Why a balanced stress was not built, when it was not.
    dual_stress_note: str | None = None
    equilibration: dict[str, Any] | None = None
    held_components_shift_mm: float = 0.0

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

    def dual_stress_document(self) -> dict[str, Any]:
        """How the stress behind the upper side was obtained (for reports)."""
        return {
            "method": self.dual_stress_method,
            "note": self.dual_stress_note,
            "equilibration": self.equilibration,
            "held_components_shift_mm": float(self.held_components_shift_mm),
        }


def _admissible_primal(
    mesh: CanonicalMesh3D,
    displacements_mm: FloatArray,
    dirichlet_bcs: Sequence[DirichletBC3D],
) -> tuple[FloatArray, float]:
    """The field with every held component set to its prescribed value.

    The lower side of the interval needs a kinematically admissible field. Setting the
    held components exactly makes it one, and the largest change is reported.
    """
    from piginot.fem.backend_3d import face_node_indices_3d

    u = np.array(displacements_mm, dtype=np.float64, copy=True)
    moved = 0.0
    for bc in dirichlet_bcs:
        nids = np.asarray(face_node_indices_3d(mesh, bc.face_tags), dtype=np.int64)
        for comp, value in zip(bc.components, bc.values_mm, strict=True):
            c = _COMPONENT_INDEX[comp]
            if nids.size:
                moved = max(moved, float(np.max(np.abs(u[nids, c] - float(value)))))
            u[nids, c] = float(value)
    return u, moved


def _external_work_ball(
    mesh: CanonicalMesh3D,
    displacements_mm: FloatArray,
    traction_bcs: Sequence[TractionBC3D],
) -> BallScalar:
    """Outward-rounded ``l(u) = f_ext . u`` with the consistent load vector."""
    from piginot.fem.backend_3d import assemble_surface_tractions_3d

    f_ext = assemble_surface_tractions_3d(mesh, traction_bcs).reshape(-1)
    u = np.asarray(displacements_mm, dtype=np.float64).reshape(-1)
    return (BallArray.exact(f_ext) * BallArray.exact(u)).sum_scalar()


def _dual_quadrature(
    mesh: CanonicalMesh3D,
    field_stress: PiecewiseStress3D,
    displacements_mm: FloatArray,
    *,
    youngs_modulus_mpa: float,
    poisson_ratio: float,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Weights, primal and dual stress on a rule exact for their energy distance.

    The rule sits on the dual stress's sub-cells (positive weights). It integrates
    ``|sigma_h - sigma*|^2`` exactly on straight cells, because both are polynomials
    there.
    """
    n_cells = len(mesh.cells)
    sub_xi = np.asarray(field_stress.reference_sub_xi, dtype=np.float64)  # (m, 4, 3)
    n_sub = sub_xi.shape[0]
    p_primal = 1 if mesh.cell_type is CellType3D.TET10 else 0
    degree = 2 * max(int(field_stress.degree), p_primal)
    bary, w_frac = simplex_quadrature(degree, 3)
    xi = np.einsum("qj,mjk->mqk", bary, sub_xi).reshape(-1, 3)  # (m Q, 3)
    ref_vol = (
        np.abs(
            np.linalg.det(
                np.stack([sub_xi[:, j] - sub_xi[:, 0] for j in (1, 2, 3)], -1)
            )
        )
        / 6.0
    )  # (m,)
    w_ref = (ref_vol[:, None] * w_frac[None, :]).reshape(-1)
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    cells = np.asarray(mesh.cells, dtype=np.int64)
    det_j, grad = _physical_shape_gradients(nodes, cells, mesh.cell_type, xi)
    c_mat = np.linalg.inv(
        isotropic_compliance_voigt(youngs_modulus_mpa, poisson_ratio, mode="3d")
    )
    primal = _voigt_strain(grad, np.asarray(displacements_mm)[cells]) @ c_mat.T
    dual = field_stress.values_at(bary).reshape(n_cells, n_sub * bary.shape[0], 6)
    weights = det_j * w_ref[None, :]
    return weights, primal, dual


def certify_3d_elasticity_cre(
    mesh: CanonicalMesh3D,
    displacements_mm: FloatArray,
    *,
    youngs_modulus_mpa: float,
    poisson_ratio: float,
    traction_bcs: Sequence[TractionBC3D],
    dirichlet_bcs: Sequence[DirichletBC3D] = (),
    equilibrated_stress_voigt: FloatArray | None = None,
    qoi_name: str = "total_strain_energy",
    qoi_unit: str = "mJ",
    tolerance: float | None = None,
    max_dirichlet_violation: float = 0.0,
    use_flint: bool = False,
    finite_strain_kantorovich: tuple[float, float, float, float] | None = None,
    equilibrate: bool = True,
) -> Cre3DCertificationResult:
    """Certify the linear-elastic strain energy of a 3D tetrahedral part (Tier 1.25).

    The interval is ``[l(v) - a(v, v)/2, 1/2 |sigma*|^2]``: the potential-energy bound
    of the given field ``v`` (with its held components set exactly) and the
    complementary-energy bound of a statically admissible stress ``sigma*``. Both hold
    for any such pair, Galerkin solution or not; the certifier receives them as the
    Prager-Synge enclosure with the dual weight 1/2 of the strain energy.

    Parameters
    ----------
    traction_bcs, dirichlet_bcs:
        The loads and supports the field was solved for. Faces without a load are
        free (zero traction). They are needed to build and to check the stress used
        for the upper side of the interval; pass ``()`` for a field with no applied
        load.
    equilibrated_stress_voigt:
        Optional caller- or dual-head-supplied equilibrated stress, constant per cell
        ``(E, 6)`` or linear per cell given at its corners ``(E, 4, 6)``. Its
        equilibrium is measured, and the certificate passes only if it is admissible.
    equilibrate:
        Build an exactly balanced stress
        (:func:`~piginot.certify.equilibrated_stress_3d.equilibrate_stress_3d`) when
        no stress is supplied. When the mesh or supports are outside its scope, or
        when ``False``, a volume-weighted nodal recovery is used and the interval is
        reported as an estimate, with the reason.
    max_dirichlet_violation:
        Passed to the admissibility audit. The held components of the field are set
        to their prescribed values before anything is computed, so the lower side
        uses an admissible field; the largest change is reported as
        ``held_components_shift_mm``.
    finite_strain_kantorovich:
        Optional ``(newton_step_norm, inv_tangent_norm_bound, tangent_lipschitz_bound,
        trust_ball_radius)`` tuple activating honest finite-strain Newton-Kantorovich
        contraction checking (tagging ``NONLINEAR_KANTOROVICH_CERTIFIED`` vs.
        ``TANGENT_LINEARIZED_ESTIMATE``).
    """
    known_tags = set(mesh.semantic_face_tags)
    named: list[tuple[str, tuple[str, ...]]] = [
        (bc.name, tuple(bc.face_tags)) for bc in traction_bcs
    ] + [(bc.name, tuple(bc.face_tags)) for bc in dirichlet_bcs]
    for bc_name, tags in named:
        missing = set(tags) - known_tags
        if missing:
            raise ValueError(f"unknown face tag(s) {sorted(missing)} in {bc_name!r}")
    raw = np.asarray(displacements_mm, dtype=np.float64)
    if raw.shape != np.asarray(mesh.nodes).shape or not np.all(np.isfinite(raw)):
        raise ValueError(
            f"displacements_mm must have finite shape {np.shape(mesh.nodes)}"
        )
    primal_u, moved = _admissible_primal(mesh, raw, dirichlet_bcs)
    field = compute_3d_linear_stress_field(
        mesh,
        primal_u,
        youngs_modulus_mpa=youngs_modulus_mpa,
        poisson_ratio=poisson_ratio,
    )
    n_cells = field.stress_voigt.shape[0]
    used_ext = equilibrated_stress_voigt is not None
    note: str | None = None
    eq_doc: dict[str, Any] | None = None
    dual: PiecewiseStress3D
    if equilibrated_stress_voigt is not None:
        method = "external"
        given = np.asarray(equilibrated_stress_voigt, dtype=np.float64)
        if given.shape == (n_cells, 6):
            corner = np.repeat(given[:, None, :], 4, axis=1)
        elif given.shape == (n_cells, 4, 6):
            corner = given
        else:
            raise ValueError(
                f"equilibrated_stress_voigt shape {given.shape} must be "
                f"({n_cells}, 6) or ({n_cells}, 4, 6)"
            )
        dual = PiecewiseStress3D.from_corner_values(mesh, corner)
    else:
        method = "recovered"
        note = (
            None
            if equilibrate
            else "a balanced stress was not requested (equilibrate=False)"
        )
        if equilibrate:
            note = equilibration_ineligibility(mesh, dirichlet_bcs)
        if equilibrate and note is None:
            try:
                eq = equilibrate_stress_3d(
                    mesh,
                    youngs_modulus_mpa=youngs_modulus_mpa,
                    poisson_ratio=poisson_ratio,
                    traction_bcs=traction_bcs,
                    dirichlet_bcs=dirichlet_bcs,
                )
            except ValueError as exc:
                note = str(exc)
            else:
                method = "equilibrated"
                dual = eq.stress
                eq_doc = {
                    "construction": "element-equilibrated tractions, then the "
                    "complementary energy lowered over balanced traction patterns; "
                    "composite (Alfeld-split) equilibrium tetrahedra",
                    "stress_degree": int(eq.stress.degree),
                    "complementary_energy_mj": float(eq.complementary_energy_mj),
                    "linear_galerkin_energy_mj": float(eq.galerkin_energy_mj),
                    "linear_galerkin_relative_residual": float(
                        eq.galerkin_relative_residual
                    ),
                    "start_energy_mj": float(eq.descent.start_energy_mj),
                    "iterations": int(eq.descent.iterations),
                    "patterns": int(eq.descent.patterns),
                    "converged": bool(eq.descent.converged),
                }
        if method == "recovered":
            dual = PiecewiseStress3D.from_corner_values(
                mesh, recover_corner_stress_3d(mesh, field)
            )

    primal_scale = float(np.max(np.linalg.norm(field.stress_voigt, axis=-1)))
    dual_scale = float(np.max(np.linalg.norm(dual.coefficients, axis=-1)))
    scale = max(primal_scale, dual_scale, float(np.finfo(np.float64).tiny))
    admissibility = measure_static_admissibility_3d(
        mesh,
        dual,
        traction_bcs=traction_bcs,
        dirichlet_bcs=dirichlet_bcs,
        stress_scale_mpa=scale,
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

    # Lower side: l(v) - a(v, v)/2 for the admissible field v, enclosed.
    energy_ball = _ball_strain_energy(field.quad_weights, field.stress_voigt, s_mat)
    work_ball = _external_work_ball(mesh, primal_u, traction_bcs)
    lower_ball = (
        BallArray.from_bounds(work_ball.lower, work_ball.upper)
        - BallArray.from_bounds(energy_ball.lower, energy_ball.upper)
    ).sum_scalar(use_flint=use_flint)
    weights, sig_h, sig_star = _dual_quadrature(
        mesh,
        dual,
        primal_u,
        youngs_modulus_mpa=youngs_modulus_mpa,
        poisson_ratio=poisson_ratio,
    )
    # With the dual weight 1/2 (the strain energy is half the compliance), the
    # enclosure is [J, J + eta^2 / 2] around J = l(v) - a(v, v)/2.
    bound = PragerSyngeCertifier.certify_elasticity(
        quad_weights=weights.reshape(-1),
        primal_stress_voigt=sig_h.reshape(-1, 6),
        equilibrated_stress_voigt=sig_star.reshape(-1, 6),
        compliance_matrix_voigt=s_mat,
        qoi_primal_value=0.5 * (lower_ball.lower + lower_ball.upper),
        qoi_primal_bounds=(lower_ball.lower, lower_ball.upper),
        dual_primal_stress_voigt=0.5 * sig_h.reshape(-1, 6),
        dual_equilibrated_stress_voigt=0.5 * sig_star.reshape(-1, 6),
        qoi_name=qoi_name,
        qoi_unit=qoi_unit,
        dirichlet_violation=max_dirichlet_violation,
        equilibrium_violation=admissibility.relative_equilibrium_violation,
        neumann_violation=admissibility.relative_neumann_violation,
        equilibrium_tol=STATIC_ADMISSIBILITY_REL_TOL,
        neumann_tol=STATIC_ADMISSIBILITY_REL_TOL,
        tolerance=tolerance,
        bound_regime=bound_regime,
        use_flint=use_flint,
    )
    if k_h is not None or k_r is not None:
        bound = replace(bound, kantorovich_h=k_h, kantorovich_root_radius=k_r)
    return Cre3DCertificationResult(
        bound=bound,
        strain_energy_mj=field.strain_energy_mj,
        used_external_dual_stress=used_ext,
        static_admissibility=admissibility,
        dual_stress_method=method,
        dual_stress_note=note,
        equilibration=eq_doc,
        held_components_shift_mm=moved,
    )


__all__ = (
    "CRE_3D_BRIDGE_SCHEMA",
    "STATIC_ADMISSIBILITY_REL_TOL",
    "Cre3DCertificationResult",
    "LinearStressField3D",
    "StaticAdmissibility3D",
    "certify_3d_elasticity_cre",
    "compute_3d_element_linear_stress_voigt",
    "compute_3d_linear_stress_field",
    "measure_static_admissibility_3d",
    "recover_corner_stress_3d",
)
