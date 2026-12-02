"""Adaptive POD + ESCW hyperreduced FEMU for discovering finite-strain neural materials.

Implements clean-room intrusive reduced-order Finite Element Model Updating
(FEMU) combining Proper Orthogonal Decomposition (POD), Energy-Conserving
Sampling and Weighting (ESCW via active-set NNLS), exact reduced adjoint
sensitivities, adaptive basis/element enrichment, and ASME V&V 10 validation
discipline (motivated by Holthusen, Knipper & Linka, arXiv:2610.31322):

* Supports both **2D plane-stress** (:class:`~piginot.geometry.CanonicalMesh`)
  and **3D volumetric** ``TET4``/``TET10`` (:class:`~piginot.geometry.mesh3d.CanonicalMesh3D`)
  inhomogeneous structural specimens.
* **Exact 2D plane-stress thickness adjoint:** avoids differentiating through
  the iterative ``P33 = 0`` Newton solver by augmenting the element adjoint
  contraction with the exact implicit multiplier
  ``eta = -(dP33/dF2 : delta_F2) / (dP33/dF33)`` so ``d(P2:delta_F2)/dtheta =
  d(P2:delta_F2 + eta * P33)/dtheta |_{F33 fixed}`` holds to machine precision.
* **ESCW energy conservation:** strictly positive element weights ``xi_e > 0``
  found via ``scipy.optimize.nnls`` preserve variational energy consistency,
  symmetry, and positive definiteness of the hyperreduced tangent ``K_r``.
* **ASME V&V 10 epistemic guard:** strictly partitions ``CALIBRATION`` vs.
  ``VALIDATION_HOLDOUT`` specimens (refusing overlap), caps synthetic runs at
  ``ExperimentalValidationTier.UNVALIDATED``, verifies full-order FEM parity,
  and routes every discovered PANN through :func:`~piginot.materials.admission.admit`.
"""

from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Final, Literal

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.optimize import nnls  # type: ignore[import-untyped]
from scipy.sparse import coo_matrix  # type: ignore[import-untyped]
from scipy.sparse.linalg import spsolve  # type: ignore[import-untyped]

from piginot.contracts import CanonicalMesh, MaterialSpec, canonical_json_bytes
from piginot.contracts.state_machine import (
    StateMachineSpec,
    TransitionSpec,
    register_state_machine,
)
from piginot.fem.backend_3d import (
    DirichletBC3D,
    TorchFemBackend3D,
    TractionBC3D,
    assemble_surface_tractions_3d,
    face_node_indices_3d,
)
from piginot.geometry.mesh3d import CanonicalMesh3D
from piginot.materials.admission import AdmissionReport, admit, condensed_tangent
from piginot.materials.hyperelastic import embed
from piginot.materials.neural_polyconvex import (
    PolyconvexNeuralConfig,
    PolyconvexNeuralMaterial,
)
from piginot.materials.registry import register_neural_material
from piginot.validation.contracts import CouponRole, ExperimentalValidationTier

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

FEMU_HYPERREDUCED_SCHEMA: Final = "formamech.femu-hyperreduced-v1"


class FemuLifecycleState(StrEnum):
    """Explicit lifecycle states of adaptive hyperreduced FEMU discovery."""

    INITIALIZED = "INITIALIZED"
    SNAPSHOT_COLLECTING = "SNAPSHOT_COLLECTING"
    ESCW_TRAINING = "ESCW_TRAINING"
    ADAPTIVE_ENRICHING = "ADAPTIVE_ENRICHING"
    FOM_VERIFYING = "FOM_VERIFYING"
    ADMISSION_CHECKING = "ADMISSION_CHECKING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


FEMU_LIFECYCLE_MACHINE: Final[StateMachineSpec[FemuLifecycleState]] = (
    register_state_machine(
        StateMachineSpec(
            machine_id="formamech.validation.femu_hyperreduced",
            description=(
                "Adaptive POD + ESCW hyperreduced FEMU lifecycle from snapshot "
                "collection through reduced-adjoint training, FOM enrichment, "
                "full-order verification, and 8-check material admission."
            ),
            states=tuple(FemuLifecycleState),
            initial_states=(FemuLifecycleState.INITIALIZED,),
            terminal_states=(
                FemuLifecycleState.COMPLETED,
                FemuLifecycleState.FAILED,
            ),
            transitions=(
                TransitionSpec(
                    FemuLifecycleState.INITIALIZED,
                    FemuLifecycleState.SNAPSHOT_COLLECTING,
                    "start_snapshots",
                    "Validated observations without leakage; collecting FOM snapshots.",
                ),
                TransitionSpec(
                    FemuLifecycleState.INITIALIZED,
                    FemuLifecycleState.FAILED,
                    "reject_leakage_or_invalid",
                    "Refused calibration/holdout specimen overlap or invalid inputs.",
                ),
                TransitionSpec(
                    FemuLifecycleState.SNAPSHOT_COLLECTING,
                    FemuLifecycleState.ESCW_TRAINING,
                    "build_pod_escw",
                    "Built initial POD basis and positive-weight ESCW mesh reduction.",
                ),
                TransitionSpec(
                    FemuLifecycleState.SNAPSHOT_COLLECTING,
                    FemuLifecycleState.FAILED,
                    "snapshot_failed",
                    "Initial FOM snapshot or ESCW construction failed.",
                ),
                TransitionSpec(
                    FemuLifecycleState.ESCW_TRAINING,
                    FemuLifecycleState.ADAPTIVE_ENRICHING,
                    "check_enrichment",
                    "Periodic FOM residual/drift audit triggered adaptive enrichment.",
                ),
                TransitionSpec(
                    FemuLifecycleState.ADAPTIVE_ENRICHING,
                    FemuLifecycleState.ESCW_TRAINING,
                    "resume_training",
                    "Resumed ESCW training after basis/element update check.",
                ),
                TransitionSpec(
                    FemuLifecycleState.ESCW_TRAINING,
                    FemuLifecycleState.FOM_VERIFYING,
                    "finish_training",
                    "Optimization finished; running full-order FEM verification.",
                ),
                TransitionSpec(
                    FemuLifecycleState.ESCW_TRAINING,
                    FemuLifecycleState.FAILED,
                    "training_failed",
                    "Hyperreduced solve or optimization failed.",
                ),
                TransitionSpec(
                    FemuLifecycleState.FOM_VERIFYING,
                    FemuLifecycleState.ADMISSION_CHECKING,
                    "verify_admission",
                    "Full-order verification complete; running material admission gate.",
                ),
                TransitionSpec(
                    FemuLifecycleState.FOM_VERIFYING,
                    FemuLifecycleState.FAILED,
                    "fom_verification_failed",
                    "Full-order FEM solve failed for discovered neural material.",
                ),
                TransitionSpec(
                    FemuLifecycleState.ADMISSION_CHECKING,
                    FemuLifecycleState.COMPLETED,
                    "complete_femu",
                    "Material admission checks and V&V 10 tier evaluation completed.",
                ),
                TransitionSpec(
                    FemuLifecycleState.ADMISSION_CHECKING,
                    FemuLifecycleState.FAILED,
                    "admission_failed",
                    "Discovered material failed admission checks.",
                ),
            ),
        )
    )
)


def _sha256_doc(document: object) -> str:
    return hashlib.sha256(canonical_json_bytes(document)).hexdigest()


@dataclass(frozen=True, slots=True)
class StructuralBoundary2D:
    """2D Dirichlet boundary specification on a named mesh boundary tag."""

    name: str
    boundary_tag: str
    components: tuple[str, ...]  # subset of ("x", "y")
    values_mm: tuple[float, ...]

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("name must be non-empty")
        if not self.components or any(c not in ("x", "y") for c in self.components):
            raise ValueError("components must be a non-empty subset of ('x', 'y')")
        if len(self.values_mm) != len(self.components):
            raise ValueError("values_mm must match components")


@dataclass(frozen=True, slots=True)
class StructuralDiscretization:
    """Unified 2D plane-stress or 3D volumetric finite-strain element discretization."""

    dim: int  # 2 or 3
    mesh_id: str
    nodes: FloatArray  # (N, dim)
    cells: IntArray  # (E, n_loc)
    d_phys: FloatArray  # (E, Q, n_loc, dim)
    w_vol: FloatArray  # (E, Q)
    cell_vols: FloatArray  # (E,)
    rows: IntArray
    cols: IntArray
    free_dofs: IntArray
    target_dirichlet: Mapping[int, float]
    bc_dofs: Mapping[str, tuple[IntArray, ...]]  # bc_name -> per-component DOF indices
    reaction_element_indices: IntArray  # unique elements touching any Dirichlet node
    f_ext_full: FloatArray  # (N * dim,)
    kinematics_2d: Literal["plane_stress", "plane_strain"] = "plane_stress"

    @property
    def n_nodes(self) -> int:
        return int(self.nodes.shape[0])

    @property
    def n_dofs(self) -> int:
        return int(self.nodes.shape[0] * self.dim)

    @property
    def n_elements(self) -> int:
        return int(self.cells.shape[0])


def build_discretization_2d(
    mesh: CanonicalMesh,
    dirichlet_bcs: Sequence[StructuralBoundary2D],
    *,
    kinematics_2d: Literal["plane_stress", "plane_strain"] = "plane_stress",
) -> StructuralDiscretization:
    """Precompute linear-triangle P1 plane-stress or plane-strain FEM operators for 2D FEMU."""
    if kinematics_2d not in ("plane_stress", "plane_strain"):
        raise ValueError(
            f"kinematics_2d must be 'plane_stress' or 'plane_strain', got {kinematics_2d!r}"
        )
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    cells = np.asarray(mesh.cells, dtype=np.int64)
    n_nodes = nodes.shape[0]
    n_elem = cells.shape[0]
    n_dofs = 2 * n_nodes

    x0 = nodes[cells[:, 0]]
    x1 = nodes[cells[:, 1]]
    x2 = nodes[cells[:, 2]]
    e1 = x1 - x0  # (E, 2)
    e2 = x2 - x0  # (E, 2)
    det_j = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    if np.any(det_j <= 0.0):
        raise ValueError("2D mesh has degenerate or inverted triangle(s)")
    areas = 0.5 * det_j  # (E,)

    # Reference P1 triangle gradients: dN0=(-1,-1), dN1=(1,0), dN2=(0,1)
    # J = [e1^T, e2^T], J^{-T} maps ref grads to physical grads
    inv_det = 1.0 / det_j
    j_inv_t = np.empty((n_elem, 2, 2), dtype=np.float64)
    j_inv_t[:, 0, 0] = e2[:, 1] * inv_det
    j_inv_t[:, 0, 1] = -e1[:, 1] * inv_det
    j_inv_t[:, 1, 0] = -e2[:, 0] * inv_det
    j_inv_t[:, 1, 1] = e1[:, 0] * inv_det

    d_ref = np.array([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    d_phys_no_q = np.einsum("eij,nj->eni", j_inv_t, d_ref)  # (E, 3, 2)
    d_phys = d_phys_no_q[:, None, :, :]  # (E, 1, 3, 2)
    w_vol = areas[:, None]  # (E, 1), reference thickness 1.0 mm

    elem_dofs = np.empty((n_elem, 6), dtype=np.int64)
    for loc in range(3):
        elem_dofs[:, 2 * loc] = 2 * cells[:, loc]
        elem_dofs[:, 2 * loc + 1] = 2 * cells[:, loc] + 1
    rows = np.repeat(elem_dofs, 6, axis=1).reshape(-1)
    cols = np.tile(elem_dofs, (1, 6)).reshape(-1)

    comp_map = {"x": 0, "y": 1}
    target_dirichlet: dict[int, float] = {}
    bc_dofs: dict[str, tuple[IntArray, ...]] = {}
    dirichlet_nodes: set[int] = set()
    for bc in dirichlet_bcs:
        if bc.boundary_tag not in mesh.semantic_tags:
            raise ValueError(f"missing boundary tag {bc.boundary_tag!r}")
        facet_ids = mesh.semantic_tags[bc.boundary_tag]
        node_set = sorted(
            {int(nid) for fid in facet_ids for nid in mesh.boundary_facets[int(fid)]}
        )
        dirichlet_nodes.update(node_set)
        lists: tuple[list[int], list[int]] = ([], [])
        for comp, val in zip(bc.components, bc.values_mm, strict=True):
            c = comp_map[comp]
            for nid in node_set:
                dof = 2 * nid + c
                target_dirichlet[dof] = float(val)
                lists[c].append(dof)
        bc_dofs[bc.name] = (
            np.asarray(lists[0], dtype=np.int64),
            np.asarray(lists[1], dtype=np.int64),
        )

    constrained_mask = np.zeros(n_dofs, dtype=bool)
    for dof in target_dirichlet:
        constrained_mask[dof] = True
    free_dofs = np.nonzero(~constrained_mask)[0].astype(np.int64)

    # Identify all elements touching any constrained node for exact reaction evaluation
    touch_mask = np.isin(
        cells, np.asarray(sorted(dirichlet_nodes), dtype=np.int64)
    ).any(axis=1)
    react_elems = np.nonzero(touch_mask)[0].astype(np.int64)

    return StructuralDiscretization(
        dim=2,
        mesh_id=mesh.mesh_id,
        nodes=nodes,
        cells=cells,
        d_phys=d_phys,
        w_vol=w_vol,
        cell_vols=areas,
        rows=rows,
        cols=cols,
        free_dofs=free_dofs,
        target_dirichlet=target_dirichlet,
        bc_dofs=bc_dofs,
        reaction_element_indices=react_elems,
        f_ext_full=np.zeros(n_dofs, dtype=np.float64),
        kinematics_2d=kinematics_2d,
    )


def build_discretization_3d(
    mesh: CanonicalMesh3D,
    dirichlet_bcs: Sequence[DirichletBC3D],
    traction_bcs: Sequence[TractionBC3D] = (),
) -> StructuralDiscretization:
    """Precompute 3D volumetric ``TET4``/``TET10`` FEM operators for 3D FEMU."""
    backend = TorchFemBackend3D()
    cells, d_phys, w_vol, cell_vols, rows, cols = backend._precompute_geometry(mesh)
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    n_dofs = 3 * len(mesh.nodes)
    f_ext_full = assemble_surface_tractions_3d(mesh, traction_bcs).reshape(-1)

    comp_map = {"x": 0, "y": 1, "z": 2}
    target_dirichlet: dict[int, float] = {}
    bc_dofs: dict[str, tuple[IntArray, ...]] = {}
    dirichlet_nodes: set[int] = set()
    for bc in dirichlet_bcs:
        nids = sorted(face_node_indices_3d(mesh, bc.face_tags))
        dirichlet_nodes.update(nids)
        lists: tuple[list[int], list[int], list[int]] = ([], [], [])
        for comp, val in zip(bc.components, bc.values_mm, strict=True):
            c = comp_map[comp]
            for nid in nids:
                dof = 3 * nid + c
                target_dirichlet[dof] = float(val)
                lists[c].append(dof)
        bc_dofs[bc.name] = (
            np.asarray(lists[0], dtype=np.int64),
            np.asarray(lists[1], dtype=np.int64),
            np.asarray(lists[2], dtype=np.int64),
        )

    constrained_mask = np.zeros(n_dofs, dtype=bool)
    for dof in target_dirichlet:
        constrained_mask[dof] = True
    free_dofs = np.nonzero(~constrained_mask)[0].astype(np.int64)

    touch_mask = np.isin(
        cells, np.asarray(sorted(dirichlet_nodes), dtype=np.int64)
    ).any(axis=1)
    react_elems = np.nonzero(touch_mask)[0].astype(np.int64)

    return StructuralDiscretization(
        dim=3,
        mesh_id=mesh.mesh_id,
        nodes=nodes,
        cells=cells,
        d_phys=d_phys,
        w_vol=w_vol,
        cell_vols=cell_vols,
        rows=rows,
        cols=cols,
        free_dofs=free_dofs,
        target_dirichlet=target_dirichlet,
        bc_dofs=bc_dofs,
        reaction_element_indices=react_elems,
        f_ext_full=f_ext_full,
    )


# ---------------------------------------------------------------------------
# Element-level constitutive & assembly helpers (works for any MaterialSpec or PANN)
# ---------------------------------------------------------------------------


def _eval_element_forces_and_tangents(
    disc: StructuralDiscretization,
    u_flat: FloatArray,
    material: PolyconvexNeuralMaterial | MaterialSpec,
    elem_indices: IntArray | None = None,
    *,
    need_tangent: bool = True,
    elem_weights: FloatArray | None = None,
) -> tuple[FloatArray, FloatArray | None, float, float]:
    """Evaluate per-element internal forces ``(m, n_loc, dim)`` and tangents ``(m, edof, edof)``."""
    from piginot.physics import (
        consistent_tangent as phys_tangent,
    )
    from piginot.physics import (
        energy_density as phys_energy,
    )
    from piginot.physics import (
        first_piola as phys_piola,
    )
    from piginot.physics import (
        plane_stress_closure as phys_closure,
    )

    dim = disc.dim
    cells_sub = disc.cells if elem_indices is None else disc.cells[elem_indices]
    d_sub = disc.d_phys if elem_indices is None else disc.d_phys[elem_indices]
    w_sub = disc.w_vol if elem_indices is None else disc.w_vol[elem_indices]

    u_nodal = u_flat.reshape(-1, dim)
    u_elem = u_nodal[cells_sub]  # (m, n_loc, dim)
    grad_u = np.einsum("eni,eqnj->eqij", u_elem, d_sub)  # (m, Q, dim, dim)
    f_sub = grad_u + np.eye(dim, dtype=np.float64)[None, None, :, :]
    det_f = np.linalg.det(f_sub)
    min_det = float(np.min(det_f))
    if min_det <= 1.0e-8 or not bool(np.all(np.isfinite(f_sub))):
        return (
            np.zeros_like(u_elem),
            None,
            float("inf"),
            min_det,
        )

    f_t = torch.from_numpy(np.ascontiguousarray(f_sub))
    with torch.no_grad():
        if dim == 2:
            if disc.kinematics_2d == "plane_strain":
                f33 = torch.ones(f_t.shape[:-2], dtype=f_t.dtype, device=f_t.device)
                f3d = embed(f_t, f33)
                if isinstance(material, PolyconvexNeuralMaterial):
                    w_t = material.energy_density(f3d)
                    p3d = material.first_piola(f3d)
                    p_sub = p3d[..., :2, :2].numpy()
                    c_sub = (
                        material.consistent_tangent(f3d)[..., :2, :2, :2, :2].numpy()
                        if need_tangent
                        else None
                    )
                else:
                    w_t = phys_energy(f3d, material)
                    p3d = phys_piola(f3d, material)
                    p_sub = p3d[..., :2, :2].numpy()
                    c_sub = (
                        phys_tangent(f3d, material)[..., :2, :2, :2, :2].numpy()
                        if need_tangent
                        else None
                    )
            elif isinstance(material, PolyconvexNeuralMaterial):
                f33 = material.plane_stress_closure(f_t)
                f3d = embed(f_t, f33)
                w_t = material.energy_density(f3d)
                p3d = material.first_piola(f3d)
                p_sub = p3d[..., :2, :2].numpy()
                c_sub = (
                    condensed_tangent(material.consistent_tangent(f3d)).numpy()
                    if need_tangent
                    else None
                )
            else:
                f33 = phys_closure(f_t, material)
                f3d = embed(f_t, f33)
                w_t = phys_energy(f3d, material)
                p3d = phys_piola(f3d, material)
                p_sub = p3d[..., :2, :2].numpy()
                c_sub = (
                    condensed_tangent(phys_tangent(f3d, material)).numpy()
                    if need_tangent
                    else None
                )
        else:
            if isinstance(material, PolyconvexNeuralMaterial):
                w_t = material.energy_density(f_t)
                p_sub = material.first_piola(f_t).numpy()
                c_sub = (
                    material.consistent_tangent(f_t).numpy() if need_tangent else None
                )
            else:
                w_t = phys_energy(f_t, material)
                p_sub = phys_piola(f_t, material).numpy()
                c_sub = phys_tangent(f_t, material).numpy() if need_tangent else None
        w_np = w_t.numpy()

    if elem_weights is not None:
        energy = float(np.sum(w_np * w_sub * elem_weights[:, None]))
    else:
        energy = float(np.sum(w_np * w_sub))
    f_elem = np.einsum("eq,eqij,eqnj->eni", w_sub, p_sub, d_sub)  # (m, n_loc, dim)

    k_elem: FloatArray | None = None
    if need_tangent and c_sub is not None:
        tmp = np.einsum("eq,eqijkl,eqnj->eqnikl", w_sub, c_sub, d_sub)
        k_raw = np.einsum("eqnikl,eqml->enimk", tmp, d_sub)
        m_e, n_loc = cells_sub.shape
        n_edof = dim * n_loc
        k_elem = k_raw.reshape(m_e, n_edof, n_edof)

    return f_elem, k_elem, energy, min_det


def _eval_weighted_element_forces_torch(
    disc: StructuralDiscretization,
    u_flat: FloatArray,
    material: PolyconvexNeuralMaterial,
    elem_indices: IntArray,
    elem_weights: FloatArray,
    test_vectors_nodal: FloatArray,
) -> torch.Tensor:
    """Compute differentiable scalar ``sum_e w_e <v_e, f_int,e(u; theta)>`` w.r.t. ``theta``.

    In 2D plane stress, adds the exact implicit-function thickness adjoint
    correction ``eta * P33`` so the returned scalar's gradient w.r.t. ``theta``
    matches the exact total derivative ``d/dtheta <v, f_int(u, F33(u, theta); theta)>``
    without unrolling the ``P33 = 0`` Newton solver.
    """
    dim = disc.dim
    cells_sub = disc.cells[elem_indices]
    d_sub = disc.d_phys[elem_indices]
    w_sub = disc.w_vol[elem_indices] * elem_weights[:, None]  # (m, Q)

    u_nodal = u_flat.reshape(-1, dim)
    u_elem = u_nodal[cells_sub]  # (m, n_loc, dim)
    grad_u = np.einsum("eni,eqnj->eqij", u_elem, d_sub)
    f_sub_np = grad_u + np.eye(dim, dtype=np.float64)[None, None, :, :]

    v_elem = test_vectors_nodal[cells_sub]  # (m, n_loc, dim)
    delta_f_np = np.einsum("eni,eqnj->eqij", v_elem, d_sub)  # (m, Q, dim, dim)

    w_t = torch.from_numpy(np.ascontiguousarray(w_sub))
    df_t = torch.from_numpy(np.ascontiguousarray(delta_f_np))

    if dim == 3:
        f_t = torch.from_numpy(np.ascontiguousarray(f_sub_np)).requires_grad_(True)
        p_t = material.first_piola(f_t)
        return torch.sum(w_t * torch.sum(p_t * df_t, dim=(-2, -1)))

    # 2D plane strain: F33 == 1 fixed, no thickness-multiplier adjoint correction needed
    f2_np = np.ascontiguousarray(f_sub_np)
    f2_t = torch.from_numpy(f2_np)
    if disc.kinematics_2d == "plane_strain":
        f33_ones = torch.ones(f2_t.shape[:-2], dtype=f2_t.dtype, device=f2_t.device)
        f3d_ps = embed(f2_t, f33_ones).detach().requires_grad_(True)
        p2_ps = material.first_piola(f3d_ps)[..., :2, :2]
        return torch.sum(w_t * torch.sum(p2_ps * df_t, dim=(-2, -1)))

    # 2D plane stress with exact implicit-function thickness multiplier eta
    with torch.no_grad():
        f33_fixed = material.plane_stress_closure(f2_t)
    _, dp33_df33, dp33_df2 = material.thickness_terms(f2_t, f33_fixed)
    # eta = -(dP33/dF2 : delta_F2) / (dP33/dF33), detached constant for fixed u
    eta = -(torch.sum(dp33_df2 * df_t, dim=(-2, -1)) / dp33_df33).detach()

    f3d = embed(f2_t, f33_fixed).detach().requires_grad_(True)
    p3d = material.first_piola(f3d)
    p2 = p3d[..., :2, :2]
    p33 = p3d[..., 2, 2]
    integrand = torch.sum(p2 * df_t, dim=(-2, -1)) + eta * p33
    return torch.sum(w_t * integrand)


def _solve_fom_single_load_factor(
    disc: StructuralDiscretization,
    material: PolyconvexNeuralMaterial | MaterialSpec,
    u_start: FloatArray,
    lf: float,
    *,
    tolerance: float,
    max_newton_iters: int,
) -> FloatArray | None:
    """Attempt one Newton-Raphson step to ``lf`` from ``u_start``; return ``None`` on failure."""
    n_dofs = disc.n_dofs
    dim = disc.dim
    free = disc.free_dofs
    u = u_start.copy()
    f_ext = lf * disc.f_ext_full

    # Tangent Dirichlet continuation predictor: move free DOFs smoothly with boundary jump
    # so fine boundary triangles never invert before Newton iteration 1.
    du_bc = np.zeros(n_dofs, dtype=np.float64)
    for dof, val in disc.target_dirichlet.items():
        du_bc[dof] = lf * val - u[dof]
    if float(np.linalg.norm(du_bc)) > 1.0e-12:
        _, k_pred_el, _, det_pred = _eval_element_forces_and_tangents(
            disc, u, material, None, need_tangent=True
        )
        if k_pred_el is not None and det_pred > 1.0e-8:
            k_pred = coo_matrix(
                (k_pred_el.reshape(-1), (disc.rows, disc.cols)),
                shape=(n_dofs, n_dofs),
            ).tocsr()
            rhs_pred = -(k_pred @ du_bc)[free]
            du_f_pred = np.asarray(
                spsolve(k_pred[free][:, free].tocsc(), rhs_pred), dtype=np.float64
            )
            if bool(np.all(np.isfinite(du_f_pred))):
                u_trial = u + du_bc
                u_trial[free] += du_f_pred
                _, _, _, det_trial = _eval_element_forces_and_tangents(
                    disc, u_trial, material, None, need_tangent=False
                )
                if det_trial > 1.0e-6:
                    u = u_trial
                else:
                    u = u + du_bc
            else:
                u = u + du_bc
        else:
            u = u + du_bc
    else:
        for dof, val in disc.target_dirichlet.items():
            u[dof] = lf * val

    for it in range(1, max_newton_iters + 1):
        f_elem, k_elem, energy, min_det = _eval_element_forces_and_tangents(
            disc, u, material, None, need_tangent=True
        )
        if k_elem is None or min_det <= 1.0e-8:
            return None
        f_int = np.zeros((disc.n_nodes, dim), dtype=np.float64)
        np.add.at(f_int, disc.cells, f_elem)
        f_int_flat = f_int.reshape(-1)
        res = f_int_flat - f_ext
        res_free = res[free]
        res_norm = float(np.linalg.norm(res_free))
        if res_norm <= tolerance:
            return u

        k_mat = coo_matrix(
            (k_elem.reshape(-1), (disc.rows, disc.cols)),
            shape=(n_dofs, n_dofs),
        ).tocsr()
        k_ff = k_mat[free][:, free].tocsc()
        du_free = np.asarray(spsolve(k_ff, -res_free), dtype=np.float64)
        if not bool(np.all(np.isfinite(du_free))):
            return None

        pi_curr = energy - float(np.dot(f_ext, u))
        alpha = 1.0
        accepted = False
        for ls in range(12):
            u_cand = u.copy()
            u_cand[free] += alpha * du_free
            _, _, e_cand, det_cand = _eval_element_forces_and_tangents(
                disc, u_cand, material, None, need_tangent=False
            )
            if det_cand > 1.0e-6 and math.isfinite(e_cand):
                pi_cand = e_cand - float(np.dot(f_ext, u_cand))
                if (
                    it == 1
                    or ls >= 4
                    or pi_cand <= pi_curr + 1.0e-8 * max(abs(pi_curr), 1.0)
                ):
                    u = u_cand
                    accepted = True
                    break
            alpha *= 0.5
        if not accepted:
            return None
    return None


def solve_fom_structural(
    disc: StructuralDiscretization,
    material: PolyconvexNeuralMaterial | MaterialSpec,
    load_factors: Sequence[float],
    *,
    tolerance: float = 1.0e-9,
    max_newton_iters: int = 25,
) -> tuple[list[FloatArray], list[dict[str, FloatArray]]]:
    """Solve full-order nonlinear FEM across ``load_factors`` with adaptive sub-stepping."""
    n_dofs = disc.n_dofs
    dim = disc.dim
    u: FloatArray = np.zeros(n_dofs, dtype=np.float64)
    prev_lf = 0.0
    u_solutions: list[FloatArray] = []
    reaction_list: list[dict[str, FloatArray]] = []

    for factor in load_factors:
        target_lf = float(factor)
        curr_lf = prev_lf
        step_size = target_lf - curr_lf
        min_step = max(abs(target_lf - prev_lf) / 64.0, 1.0e-4)
        sub_count = 0
        while abs(target_lf - curr_lf) > 1.0e-12:
            if sub_count > 128:
                raise RuntimeError(
                    f"FOM adaptive continuation exceeded max substeps at load factor {target_lf:.3f}"
                )
            sub_count += 1
            if step_size >= 0.0:
                next_lf = min(target_lf, curr_lf + step_size)
            else:
                next_lf = max(target_lf, curr_lf + step_size)
            u_next = _solve_fom_single_load_factor(
                disc,
                material,
                u,
                next_lf,
                tolerance=tolerance,
                max_newton_iters=max_newton_iters,
            )
            if u_next is not None:
                u = u_next
                curr_lf = next_lf
                if abs(step_size) < abs(target_lf - curr_lf):
                    step_size = min(abs(target_lf - curr_lf), abs(step_size) * 1.5) * (
                        1.0 if target_lf >= curr_lf else -1.0
                    )
            else:
                step_size *= 0.5
                if abs(step_size) < min_step:
                    raise RuntimeError(
                        f"FOM Newton/continuation failed at load factor {target_lf:.3f}"
                    )
        prev_lf = target_lf

        # Compute exact boundary reactions
        f_ext = target_lf * disc.f_ext_full
        f_elem_f, _, _, _ = _eval_element_forces_and_tangents(
            disc, u, material, disc.reaction_element_indices, need_tangent=False
        )
        f_int_r = np.zeros((disc.n_nodes, dim), dtype=np.float64)
        np.add.at(f_int_r, disc.cells[disc.reaction_element_indices], f_elem_f)
        r_vec = f_int_r.reshape(-1) - f_ext
        reac: dict[str, FloatArray] = {}
        for bc_name, comp_dofs in disc.bc_dofs.items():
            reac[bc_name] = np.array(
                [
                    float(np.sum(r_vec[c_idx])) if c_idx.size > 0 else 0.0
                    for c_idx in comp_dofs
                ],
                dtype=np.float64,
            )
        u_solutions.append(u.copy())
        reaction_list.append(reac)

    return u_solutions, reaction_list


# ---------------------------------------------------------------------------
# Adaptive POD Reduced Basis & ESCW Energy-Conserving Hyperreduction
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PodReducedBasis:
    """Orthonormal free-DOF POD basis ``Phi`` and smooth unit-load Dirichlet lift."""

    phi_free: FloatArray  # (n_free, r)
    u_lift: FloatArray  # (n_dofs,) satisfies exact unit Dirichlet target
    singular_values: FloatArray
    retained_energy: float
    snapshot_count: int

    @property
    def n_modes(self) -> int:
        return int(self.phi_free.shape[1])

    def expand(
        self,
        disc: StructuralDiscretization,
        q: FloatArray,
        load_factor: float,
    ) -> FloatArray:
        """Reconstruct full DOF displacement ``u(q) = lf * u_lift + Phi q``."""
        u = float(load_factor) * self.u_lift.copy()
        u[disc.free_dofs] += self.phi_free @ q
        for dof, val in disc.target_dirichlet.items():
            u[dof] = float(load_factor) * val
        return u

    def full_basis_matrix(self, disc: StructuralDiscretization) -> FloatArray:
        """Return ``Phi_full`` of shape ``(n_dofs, r)`` (zero on constrained DOFs)."""
        out = np.zeros((disc.n_dofs, self.n_modes), dtype=np.float64)
        out[disc.free_dofs, :] = self.phi_free
        return out

    @classmethod
    def from_snapshots(
        cls,
        disc: StructuralDiscretization,
        snapshots: Sequence[tuple[float, FloatArray]],
        *,
        u_lift: FloatArray | None = None,
        max_modes: int = 12,
        energy_threshold: float = 1.0 - 1.0e-8,
    ) -> PodReducedBasis:
        if not snapshots:
            raise ValueError("at least one (load_factor, u) snapshot is required")
        # Construct smooth unit Dirichlet lift from max-load snapshot if omitted
        if u_lift is None:
            lf_max, u_max = max(snapshots, key=lambda pair: abs(pair[0]))
            scale = lf_max if abs(lf_max) > 1.0e-12 else 1.0
            lift = np.asarray(u_max, dtype=np.float64).reshape(disc.n_dofs) / scale
            for dof, val in disc.target_dirichlet.items():
                lift[dof] = val
        else:
            lift = np.asarray(u_lift, dtype=np.float64).reshape(disc.n_dofs).copy()
            for dof, val in disc.target_dirichlet.items():
                lift[dof] = val

        free = disc.free_dofs
        cols: list[FloatArray] = []
        lift_free = lift[free]
        if float(np.linalg.norm(lift_free)) > 1.0e-14:
            cols.append(lift_free)
        for lf, u_s in snapshots:
            u_arr = np.asarray(u_s, dtype=np.float64).reshape(disc.n_dofs)
            diff_free = u_arr[free] - float(lf) * lift_free
            if float(np.linalg.norm(diff_free)) > 1.0e-14:
                cols.append(diff_free)
            raw_free = u_arr[free]
            if float(np.linalg.norm(raw_free)) > 1.0e-14:
                cols.append(raw_free)
        if not cols:
            # Degenerate zero-free-DOF case: unit vector fallback
            basis = np.zeros((free.size, 1), dtype=np.float64)
            basis[0, 0] = 1.0
            return cls(
                phi_free=basis,
                u_lift=lift,
                singular_values=np.array([1.0], dtype=np.float64),
                retained_energy=1.0,
                snapshot_count=len(snapshots),
            )
        mat = np.column_stack(cols)
        u_svd, s_vals, _ = np.linalg.svd(mat, full_matrices=False)
        s_sq = s_vals * s_vals
        total = float(np.sum(s_sq))
        cum = np.cumsum(s_sq) / max(total, 1.0e-30)
        keep = int(np.searchsorted(cum, energy_threshold)) + 1
        keep = max(1, min(keep, max_modes, u_svd.shape[1]))
        # Drop numerically tiny singular modes that would ill-condition K_r
        nonzero = int(np.sum(s_vals[:keep] > 1.0e-5 * s_vals[0]))
        keep = max(1, nonzero)
        return cls(
            phi_free=np.ascontiguousarray(u_svd[:, :keep], dtype=np.float64),
            u_lift=lift,
            singular_values=s_vals[:keep],
            retained_energy=float(cum[keep - 1]),
            snapshot_count=len(snapshots),
        )


@dataclass(frozen=True, slots=True)
class EscwMeshReduction:
    """Energy-Conserving Sampling & Weighting (ESCW) positive-weight element subset."""

    element_indices: IntArray  # (m,) sorted selected element indices
    weights: FloatArray  # (m,) strictly positive weights xi_e > 0
    total_elements: int
    snapshot_force_rel_error: float
    volume_rel_error: float

    @property
    def sampled_elements(self) -> int:
        return int(self.element_indices.size)

    @property
    def compression_ratio(self) -> float:
        return float(self.sampled_elements) / float(max(self.total_elements, 1))

    def document(self) -> dict[str, Any]:
        return {
            "sampled_elements": self.sampled_elements,
            "total_elements": self.total_elements,
            "compression_ratio": self.compression_ratio,
            "min_weight": float(np.min(self.weights)) if self.weights.size else 0.0,
            "max_weight": float(np.max(self.weights)) if self.weights.size else 0.0,
            "snapshot_force_rel_error": float(self.snapshot_force_rel_error),
            "volume_rel_error": float(self.volume_rel_error),
        }


def build_escw_reduction(
    disc: StructuralDiscretization,
    basis: PodReducedBasis,
    material: PolyconvexNeuralMaterial | MaterialSpec,
    snapshots: Sequence[FloatArray],
    *,
    weight_tol: float = 1.0e-10,
    volume_weight: float = 0.0,
) -> EscwMeshReduction:
    """Select sparse elements ``E_sel`` and positive weights ``xi > 0`` via NNLS.

    Matches three variational invariants across every snapshot so Dirichlet-driven
    (``f_ext = 0``, zero-residual) snapshots can never collapse to ``xi = 0``:

    1. Reduced equilibrium force vector ``Phi^T f_int(u^(s))``,
    2. Total strain energy ``sum_e W_e(u^(s)) > 0``,
    3. Symmetric reduced tangent stiffness ``Phi^T K(u^(s)) Phi`` (diagonal +
       upper triangle on the dominant snapshot, preserving exact SPD ``K_r``).
    """
    if not snapshots:
        raise ValueError("at least one displacement snapshot is required for ESCW")
    n_elem = disc.n_elements
    r = basis.n_modes
    dim = disc.dim
    phi_full = basis.full_basis_matrix(disc).reshape(disc.n_nodes, dim, r)
    phi_e = phi_full[disc.cells]  # (E, n_loc, dim, r)
    phi_e_flat = phi_e.reshape(n_elem, -1, r)  # (E, edof, r)

    blocks: list[FloatArray] = []
    targets: list[FloatArray] = []
    raw_force_blocks: list[FloatArray] = []
    raw_force_targets: list[FloatArray] = []
    raw_force_scales: list[float] = []

    tri_i, tri_j = np.triu_indices(r)

    for s_idx, u_s in enumerate(snapshots):
        need_k = s_idx == len(snapshots) - 1
        f_elem, k_elem, _, min_det = _eval_element_forces_and_tangents(
            disc, u_s, material, None, need_tangent=need_k
        )
        if min_det <= 1.0e-8:
            raise ValueError("ESCW snapshot is inadmissible (det F <= 0)")

        # 1) Reduced internal force rows g_e = Phi_e^T f_elem (r, E)
        g_e = np.einsum("enia,eni->ae", phi_e, f_elem)  # (r, E)
        b_s = np.sum(g_e, axis=1)  # (r,)
        # Scale by max(||b_s||, sum_e ||g_e||) so zero-residual Dirichlet equilibrium
        # snapshots stay properly conditioned instead of dividing 1e-12 by 1e-12.
        elem_force_scale = float(np.sum(np.linalg.norm(g_e, axis=0)))
        f_scale = max(float(np.linalg.norm(b_s)), elem_force_scale, 1.0e-12)
        raw_force_blocks.append(g_e)
        raw_force_targets.append(b_s)
        raw_force_scales.append(f_scale)
        blocks.append(g_e / f_scale)
        targets.append(b_s / f_scale)

        # 2) Strictly positive per-element strain energy row W_e (1, E)
        u_nodal = u_s.reshape(-1, dim)
        grad_u = np.einsum("eni,eqnj->eqij", u_nodal[disc.cells], disc.d_phys)
        f_sub = grad_u + np.eye(dim, dtype=np.float64)[None, None, :, :]
        f_t = torch.from_numpy(np.ascontiguousarray(f_sub))
        with torch.no_grad():
            if dim == 2:
                if isinstance(material, PolyconvexNeuralMaterial):
                    f33 = material.plane_stress_closure(f_t)
                    w_q = material.energy_density(embed(f_t, f33)).numpy()
                else:
                    from piginot.physics import (
                        energy_density as phys_energy,
                    )
                    from piginot.physics import (
                        plane_stress_closure as phys_closure,
                    )

                    f33 = phys_closure(f_t, material)
                    w_q = phys_energy(embed(f_t, f33), material).numpy()
            else:
                if isinstance(material, PolyconvexNeuralMaterial):
                    w_q = material.energy_density(f_t).numpy()
                else:
                    from piginot.physics import energy_density as phys_energy

                    w_q = phys_energy(f_t, material).numpy()
        w_e = np.sum(w_q * disc.w_vol, axis=1)  # (E,)
        w_tot = max(float(np.sum(w_e)), 1.0e-12)
        blocks.append((w_e / w_tot)[None, :])
        targets.append(np.array([1.0], dtype=np.float64))

        # 3) Symmetric reduced tangent rows on the peak/last snapshot -> guarantees SPD K_r
        if need_k and k_elem is not None:
            k_r_elem = np.einsum(
                "eia,eij,ejb->eab", phi_e_flat, k_elem, phi_e_flat
            )  # (E, r, r)
            k_tri = k_r_elem[:, tri_i, tri_j].T  # (n_tri, E)
            k_tot = np.sum(k_tri, axis=1)  # (n_tri,)
            k_scale = max(float(np.linalg.norm(k_tot)), 1.0e-12)
            blocks.append(k_tri / k_scale)
            targets.append(k_tot / k_scale)

    tot_vol = max(float(np.sum(disc.cell_vols)), 1.0e-12)
    if volume_weight > 0.0:
        vol_row = (volume_weight * disc.cell_vols / tot_vol)[None, :]  # (1, E)
        blocks.append(vol_row)
        targets.append(np.array([volume_weight], dtype=np.float64))

    g_mat = np.vstack(blocks)
    b_vec = np.concatenate(targets)

    xi_all, _ = nnls(g_mat, b_vec, maxiter=max(10 * n_elem, 1000))
    keep_mask = xi_all > weight_tol
    elem_idx: IntArray
    weights: FloatArray
    if not bool(np.any(keep_mask)):
        # Fallback to uniform unit weights on all elements
        elem_idx = np.arange(n_elem, dtype=np.int64)
        weights = np.ones(n_elem, dtype=np.float64)
    else:
        elem_idx = np.nonzero(keep_mask)[0].astype(np.int64)
        weights = np.asarray(xi_all[elem_idx], dtype=np.float64)

    max_rel_err = 0.0
    for g_e, b_s, f_scale in zip(
        raw_force_blocks, raw_force_targets, raw_force_scales, strict=True
    ):
        approx = g_e[:, elem_idx] @ weights
        max_rel_err = max(max_rel_err, float(np.linalg.norm(approx - b_s)) / f_scale)

    vol_approx = float(np.dot(disc.cell_vols[elem_idx], weights))
    vol_err = abs(vol_approx - tot_vol) / tot_vol

    return EscwMeshReduction(
        element_indices=elem_idx,
        weights=weights,
        total_elements=n_elem,
        snapshot_force_rel_error=max_rel_err,
        volume_rel_error=vol_err,
    )


# ---------------------------------------------------------------------------
# Hyperreduced forward solver & exact reduced adjoint sensitivities
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class StructuralObservation:
    """Inhomogeneous structural DIC + reaction observation for FEMU / ASME V&V 10."""

    specimen_id: str
    role: CouponRole
    load_factors: tuple[float, ...]
    observed_node_indices: tuple[int, ...]
    observed_displacements_mm: FloatArray  # (S, N_obs, dim)
    displacement_std_mm: float
    reaction_bc_names: tuple[str, ...] = ()
    observed_reactions_n: FloatArray | None = None  # (S, N_bc, dim)
    reaction_std_n: float = 1.0
    is_physical_experiment: bool = False

    def __post_init__(self) -> None:
        if not self.specimen_id.strip():
            raise ValueError("specimen_id must be non-empty")
        object.__setattr__(self, "role", CouponRole(self.role))
        if not self.load_factors or any(
            not math.isfinite(lf) or lf <= 0.0 for lf in self.load_factors
        ):
            raise ValueError("load_factors must be non-empty finite positive floats")
        u_obs = np.asarray(self.observed_displacements_mm, dtype=np.float64)
        if (
            u_obs.ndim != 3
            or u_obs.shape[0] != len(self.load_factors)
            or u_obs.shape[1] != len(self.observed_node_indices)
        ):
            raise ValueError(
                "observed_displacements_mm must have shape (len(load_factors), len(observed_node_indices), dim)"
            )
        if (
            not math.isfinite(self.displacement_std_mm)
            or self.displacement_std_mm <= 0.0
        ):
            raise ValueError("displacement_std_mm must be finite and positive")
        if self.reaction_bc_names:
            if self.observed_reactions_n is None:
                raise ValueError(
                    "observed_reactions_n is required when reaction_bc_names is non-empty"
                )
            r_obs = np.asarray(self.observed_reactions_n, dtype=np.float64)
            if (
                r_obs.ndim != 3
                or r_obs.shape[0] != len(self.load_factors)
                or r_obs.shape[1] != len(self.reaction_bc_names)
            ):
                raise ValueError(
                    "observed_reactions_n must have shape (len(load_factors), len(reaction_bc_names), dim)"
                )
        if not math.isfinite(self.reaction_std_n) or self.reaction_std_n <= 0.0:
            raise ValueError("reaction_std_n must be finite and positive")


def _solve_hyperreduced_step(
    disc: StructuralDiscretization,
    basis: PodReducedBasis,
    escw: EscwMeshReduction,
    material: PolyconvexNeuralMaterial,
    load_factor: float,
    q_init: FloatArray,
    *,
    tolerance: float = 1.0e-10,
    max_iters: int = 25,
) -> tuple[FloatArray, FloatArray, FloatArray, float]:
    """Solve reduced equilibrium ``r_tilde(q) = 0`` via dense ``r x r`` Newton.

    Returns ``(q_star, u_star, k_r_star, min_eig_k_r)``.
    """
    r = basis.n_modes
    dim = disc.dim
    elem_idx = escw.element_indices
    weights = escw.weights
    cells_sel = disc.cells[elem_idx]  # (m, n_loc)
    phi_full = basis.full_basis_matrix(disc).reshape(disc.n_nodes, dim, r)
    phi_e = phi_full[cells_sel]  # (m, n_loc, dim, r)
    phi_e_flat = phi_e.reshape(elem_idx.size, -1, r)  # (m, edof, r)
    f_ext_r = basis.phi_free.T @ (float(load_factor) * disc.f_ext_full[disc.free_dofs])

    q = np.array(q_init, dtype=np.float64, copy=True)
    k_r = np.eye(r, dtype=np.float64)
    converged = False
    for it in range(1, max_iters + 1):
        u = basis.expand(disc, q, load_factor)
        f_elem, k_elem, w_energy, min_det = _eval_element_forces_and_tangents(
            disc, u, material, elem_idx, need_tangent=True, elem_weights=weights
        )
        if k_elem is None or min_det <= 1.0e-8:
            raise RuntimeError(
                f"hyperreduced state inadmissible (min_det={min_det:.3e})"
            )
        # r_tilde = sum_e xi_e Phi_e^T f_elem - f_ext_r
        f_r = np.einsum("e,enia,eni->a", weights, phi_e, f_elem)
        res_r = f_r - f_ext_r
        res_r_norm = float(np.linalg.norm(res_r))
        # K_r = sum_e xi_e Phi_e^T K_e Phi_e (strictly symmetric when xi_e > 0)
        k_r = np.einsum("e,eia,eij,ejb->ab", weights, phi_e_flat, k_elem, phi_e_flat)
        k_r = 0.5 * (k_r + k_r.T)
        if res_r_norm <= tolerance:
            converged = True
            break

        try:
            dq = np.linalg.solve(k_r, -res_r)
        except np.linalg.LinAlgError:
            dq = np.linalg.solve(k_r + 1.0e-6 * np.eye(r, dtype=np.float64), -res_r)

        pi_curr = w_energy - float(np.dot(f_ext_r, q))
        alpha = 1.0
        accepted = False
        for ls in range(12):
            q_cand = q + alpha * dq
            u_cand = basis.expand(disc, q_cand, load_factor)
            f_c, _, w_c, det_c = _eval_element_forces_and_tangents(
                disc,
                u_cand,
                material,
                elem_idx,
                need_tangent=False,
                elem_weights=weights,
            )
            if det_c > 1.0e-6 and math.isfinite(w_c):
                f_r_c = np.einsum("e,enia,eni->a", weights, phi_e, f_c)
                res_c = float(np.linalg.norm(f_r_c - f_ext_r))
                if (
                    it == 1
                    or ls >= 4
                    or res_c < res_r_norm
                    or w_c - float(np.dot(f_ext_r, q_cand))
                    <= pi_curr + 1.0e-8 * max(abs(pi_curr), 1.0)
                ):
                    q = q_cand
                    accepted = True
                    break
            alpha *= 0.5
        if not accepted:
            raise RuntimeError("hyperreduced Newton line search failed")

    if not converged:
        raise RuntimeError(
            f"hyperreduced Newton failed to converge in {max_iters} iterations"
        )
    u_star = basis.expand(disc, q, load_factor)
    min_eig = float(np.min(np.linalg.eigvalsh(k_r)))
    return q, u_star, k_r, min_eig


def evaluate_hyperreduced_loss_and_adjoint_grad(
    disc: StructuralDiscretization,
    basis: PodReducedBasis,
    escw: EscwMeshReduction,
    material: PolyconvexNeuralMaterial,
    observations: Sequence[StructuralObservation],
    *,
    displacement_weight: float = 1.0,
    reaction_weight: float = 1.0,
    compute_grad: bool = True,
    zero_adjoint_defect: bool = False,
) -> tuple[float, list[torch.Tensor], dict[str, Any]]:
    """Compute hyperreduced FEMU loss and exact reduced-adjoint parameter gradients.

    ``zero_adjoint_defect=True`` deliberately zeroes ``lambda_k`` for seeded-defect
    gate verification (``G-FEMU-1``).
    """
    dim = disc.dim
    r = basis.n_modes
    phi_full = basis.full_basis_matrix(disc)  # (n_dofs, r)
    phi_nodal = phi_full.reshape(disc.n_nodes, dim, r)

    params = [p for p in material.parameters() if p.requires_grad]
    total_grads = [torch.zeros_like(p) for p in params]
    total_loss = 0.0
    min_eig_seen = float("inf")
    step_count = 0

    for obs in observations:
        q_prev: FloatArray = np.zeros(r, dtype=np.float64)
        obs_nodes = np.asarray(obs.observed_node_indices, dtype=np.int64)
        u_scale = max(float(obs.displacement_std_mm), 1.0e-12)
        r_scale = max(float(obs.reaction_std_n), 1.0e-12)
        w_u_eff = float(displacement_weight) / (
            u_scale * u_scale * max(obs_nodes.size, 1)
        )
        w_r_eff = (
            float(reaction_weight)
            / (r_scale * r_scale * max(len(obs.reaction_bc_names), 1))
            if obs.reaction_bc_names
            else 0.0
        )

        for step_idx, lf in enumerate(obs.load_factors):
            q_star, u_star, k_r, min_eig = _solve_hyperreduced_step(
                disc, basis, escw, material, lf, q_prev
            )
            q_prev = q_star
            min_eig_seen = min(min_eig_seen, min_eig)
            step_count += 1

            # 1) Displacement misfit & partial dL/dq
            u_pred_obs = u_star.reshape(disc.n_nodes, dim)[obs_nodes]  # (N_obs, dim)
            u_diff = u_pred_obs - obs.observed_displacements_mm[step_idx]
            loss_u = 0.5 * w_u_eff * float(np.sum(u_diff * u_diff))
            dl_dq = w_u_eff * np.einsum(
                "nia,ni->a", phi_nodal[obs_nodes], u_diff
            )  # (r,)

            # 2) Reaction misfit, partial dL/dq via boundary tangents & explicit dL/dtheta
            loss_r = 0.0
            react_test_nodal = np.zeros((disc.n_nodes, dim), dtype=np.float64)
            if obs.reaction_bc_names and obs.observed_reactions_n is not None:
                react_elems = disc.reaction_element_indices
                f_el_r, k_el_r, _, _ = _eval_element_forces_and_tangents(
                    disc, u_star, material, react_elems, need_tangent=compute_grad
                )
                f_int_r = np.zeros((disc.n_nodes, dim), dtype=np.float64)
                np.add.at(f_int_r, disc.cells[react_elems], f_el_r)
                f_ext_step = float(lf) * disc.f_ext_full
                r_full = f_int_r.reshape(-1) - f_ext_step

                d_l_d_rfull = np.zeros(disc.n_dofs, dtype=np.float64)
                for bc_i, bc_name in enumerate(obs.reaction_bc_names):
                    comp_dofs = disc.bc_dofs[bc_name]
                    r_pred_bc = np.array(
                        [
                            float(np.sum(r_full[c_idx])) if c_idx.size > 0 else 0.0
                            for c_idx in comp_dofs
                        ],
                        dtype=np.float64,
                    )
                    r_diff = r_pred_bc - obs.observed_reactions_n[step_idx, bc_i]
                    loss_r += 0.5 * w_r_eff * float(np.sum(r_diff * r_diff))
                    for c_i, c_idx in enumerate(comp_dofs):
                        if c_idx.size > 0:
                            d_l_d_rfull[c_idx] += w_r_eff * r_diff[c_i]

                if compute_grad:
                    assert k_el_r is not None
                    # Build sparse reaction Jacobian dR_full/du_free from boundary elements
                    cells_r = disc.cells[react_elems]  # (m_r, n_loc)
                    n_loc_r = cells_r.shape[1]
                    edof_r = dim * n_loc_r
                    el_dofs_r = np.empty((react_elems.size, edof_r), dtype=np.int64)
                    for loc in range(n_loc_r):
                        for c_i in range(dim):
                            el_dofs_r[:, dim * loc + c_i] = dim * cells_r[:, loc] + c_i
                    rows_r = np.repeat(el_dofs_r, edof_r, axis=1).reshape(-1)
                    cols_r = np.tile(el_dofs_r, (1, edof_r)).reshape(-1)
                    k_react_mat = coo_matrix(
                        (k_el_r.reshape(-1), (rows_r, cols_r)),
                        shape=(disc.n_dofs, disc.n_dofs),
                    ).tocsr()
                    # Chain rule through u_free = Phi q: (dL/dR_full)^T * K_react * Phi_full
                    dl_dq = dl_dq + (d_l_d_rfull @ (k_react_mat @ phi_full))
                    react_test_nodal = d_l_d_rfull.reshape(disc.n_nodes, dim)

            total_loss += loss_u + loss_r
            if not compute_grad:
                continue

            # 3) Solve tiny r x r adjoint system: K_r^T lambda = -dL/dq
            if zero_adjoint_defect:
                lam = np.zeros(r, dtype=np.float64)
            else:
                lam = np.linalg.solve(k_r.T, -dl_dq)

            # 4) Exact parameter gradients via single PyTorch autograd pass over sampled elements
            lam_nodal = (phi_full @ lam).reshape(disc.n_nodes, dim)
            scalar_obj = _eval_weighted_element_forces_torch(
                disc,
                u_star,
                material,
                escw.element_indices,
                escw.weights,
                lam_nodal,
            )
            if obs.reaction_bc_names and obs.observed_reactions_n is not None:
                unit_w = np.ones(disc.reaction_element_indices.size, dtype=np.float64)
                scalar_obj = scalar_obj + _eval_weighted_element_forces_torch(
                    disc,
                    u_star,
                    material,
                    disc.reaction_element_indices,
                    unit_w,
                    react_test_nodal,
                )

            if not params:
                continue

            step_grads = torch.autograd.grad(
                scalar_obj, params, retain_graph=False, allow_unused=False
            )
            for idx_p, g_p in enumerate(step_grads):
                total_grads[idx_p] = total_grads[idx_p] + g_p.detach()

    norm_factor = float(max(step_count, 1))
    avg_loss = total_loss / norm_factor
    avg_grads = [g / norm_factor for g in total_grads]
    return (
        avg_loss,
        avg_grads,
        {"min_eig_k_r": min_eig_seen, "steps_evaluated": step_count},
    )


# ---------------------------------------------------------------------------
# Adaptive Outer FEMU Loop + Full-Order Verification + Admission + ASME V&V 10
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FemuHyperreducedConfig:
    """Configuration for adaptive POD + ESCW hyperreduced neural FEMU."""

    pann_config: PolyconvexNeuralConfig = PolyconvexNeuralConfig()
    max_pod_modes: int = 10
    pod_energy_threshold: float = 1.0 - 1.0e-8
    escw_weight_tol: float = 1.0e-10
    adam_steps: int = 45
    adam_lr: float = 8.0e-2
    lbfgs_steps: int = 12
    enrichment_interval: int = 15
    rom_error_tolerance: float = 2.0e-2
    displacement_weight: float = 1.0
    reaction_weight: float = 1.0
    run_admission_check: bool = True
    admission_stretch_range: tuple[float, float] = (0.7, 1.45)
    coverage_factor_k: float = 2.0
    u_num_rel: float = 0.01

    def __post_init__(self) -> None:
        if type(self.max_pod_modes) is not int or self.max_pod_modes < 1:
            raise ValueError("max_pod_modes must be >= 1")
        if type(self.adam_steps) is not int or self.adam_steps < 1:
            raise ValueError("adam_steps must be >= 1")
        if not math.isfinite(self.adam_lr) or self.adam_lr <= 0.0:
            raise ValueError("adam_lr must be finite and positive")
        if type(self.lbfgs_steps) is not int or self.lbfgs_steps < 0:
            raise ValueError("lbfgs_steps must be >= 0")
        if type(self.enrichment_interval) is not int or self.enrichment_interval < 1:
            raise ValueError("enrichment_interval must be >= 1")
        if (
            not math.isfinite(self.rom_error_tolerance)
            or self.rom_error_tolerance <= 0.0
        ):
            raise ValueError("rom_error_tolerance must be finite and positive")


@dataclass(frozen=True, slots=True)
class HyperreducedFemuResult:
    """Complete auditable output of adaptive POD+ESCW neural material discovery."""

    state: FemuLifecycleState
    material: PolyconvexNeuralMaterial
    material_spec: MaterialSpec
    pod_modes: int
    escw: EscwMeshReduction
    enrichment_count: int
    enrichment_history: tuple[dict[str, Any], ...]
    loss_history: tuple[float, ...]
    calibration_fom_disp_rel_error: float
    calibration_fom_reaction_rel_error: float | None
    holdout_fom_disp_rel_error: float | None
    holdout_fom_reaction_rel_error: float | None
    hrom_vs_fom_disp_rel_diff: float
    admission_report: AdmissionReport | None
    validation_tier: ExperimentalValidationTier
    vv10_holdout_passed: bool | None
    vv10_budget: Mapping[str, Any]
    wall_seconds: float
    reason: str

    def document(self) -> dict[str, Any]:
        return {
            "schema": FEMU_HYPERREDUCED_SCHEMA,
            "state": self.state.value,
            "model_name": self.material.model_name,
            "content_hash": self.material.content_hash,
            "small_strain_moduli_mpa": list(self.material.moduli),
            "pod_modes": self.pod_modes,
            "escw": self.escw.document(),
            "enrichment_count": self.enrichment_count,
            "enrichment_history": list(self.enrichment_history),
            "initial_loss": float(self.loss_history[0]) if self.loss_history else None,
            "final_loss": float(self.loss_history[-1]) if self.loss_history else None,
            "calibration_fom_disp_rel_error": float(
                self.calibration_fom_disp_rel_error
            ),
            "calibration_fom_reaction_rel_error": (
                None
                if self.calibration_fom_reaction_rel_error is None
                else float(self.calibration_fom_reaction_rel_error)
            ),
            "holdout_fom_disp_rel_error": (
                None
                if self.holdout_fom_disp_rel_error is None
                else float(self.holdout_fom_disp_rel_error)
            ),
            "holdout_fom_reaction_rel_error": (
                None
                if self.holdout_fom_reaction_rel_error is None
                else float(self.holdout_fom_reaction_rel_error)
            ),
            "hrom_vs_fom_disp_rel_diff": float(self.hrom_vs_fom_disp_rel_diff),
            "admission_passed": (
                None if self.admission_report is None else self.admission_report.passed
            ),
            "validation_tier": self.validation_tier.value,
            "vv10_holdout_passed": self.vv10_holdout_passed,
            "vv10_budget": dict(self.vv10_budget),
            "wall_seconds": float(self.wall_seconds),
            "reason": self.reason,
        }

    @property
    def result_sha256(self) -> str:
        return _sha256_doc(self.document())


def _measure_fom_observation_errors(
    disc: StructuralDiscretization,
    material: PolyconvexNeuralMaterial,
    observations: Sequence[StructuralObservation],
) -> tuple[float, float | None, list[tuple[float, FloatArray]]]:
    """Run full-order FEM on ``observations`` and compute relative displacement & reaction errors."""
    dim = disc.dim
    disp_num = 0.0
    disp_den = 0.0
    reac_num = 0.0
    reac_den = 0.0
    has_reac = False
    fom_snaps: list[tuple[float, FloatArray]] = []

    for obs in observations:
        u_sols, r_sols = solve_fom_structural(disc, material, obs.load_factors)
        obs_nodes = np.asarray(obs.observed_node_indices, dtype=np.int64)
        for s_idx, (lf, u_s, r_s) in enumerate(
            zip(obs.load_factors, u_sols, r_sols, strict=True)
        ):
            fom_snaps.append((float(lf), u_s))
            u_pred = u_s.reshape(disc.n_nodes, dim)[obs_nodes]
            u_true = obs.observed_displacements_mm[s_idx]
            disp_num += float(np.sum((u_pred - u_true) ** 2))
            disp_den += float(np.sum(u_true**2))
            if obs.reaction_bc_names and obs.observed_reactions_n is not None:
                has_reac = True
                for bc_i, bc_name in enumerate(obs.reaction_bc_names):
                    r_pred = r_s[bc_name]
                    r_true = obs.observed_reactions_n[s_idx, bc_i]
                    reac_num += float(np.sum((r_pred - r_true) ** 2))
                    reac_den += float(np.sum(r_true**2))

    disp_rel = math.sqrt(disp_num) / max(math.sqrt(disp_den), 1.0e-12)
    reac_rel = (
        math.sqrt(reac_num) / max(math.sqrt(reac_den), 1.0e-12) if has_reac else None
    )
    return disp_rel, reac_rel, fom_snaps


def discover_neural_material_femu(
    disc: StructuralDiscretization,
    observations: Sequence[StructuralObservation],
    *,
    config: FemuHyperreducedConfig | None = None,
    initial_material: PolyconvexNeuralMaterial | None = None,
    initial_snapshots: Sequence[tuple[float, FloatArray]] | None = None,
) -> HyperreducedFemuResult:
    """Discover a finite-strain :class:`PolyconvexNeuralMaterial` via adaptive POD+ESCW FEMU."""
    t0 = time.perf_counter()
    cfg = FemuHyperreducedConfig() if config is None else config
    fsm = FemuLifecycleState.INITIALIZED

    # 1) Strict ASME V&V 10 partition & anti-leakage check
    cal_obs = [o for o in observations if o.role is CouponRole.CALIBRATION]
    hold_obs = [o for o in observations if o.role is CouponRole.VALIDATION_HOLDOUT]
    cal_ids = {o.specimen_id for o in cal_obs}
    hold_ids = {o.specimen_id for o in hold_obs}
    overlap = sorted(cal_ids & hold_ids)
    if overlap or not cal_obs:
        FEMU_LIFECYCLE_MACHINE.require_transition(
            fsm, FemuLifecycleState.FAILED, trigger="reject_leakage_or_invalid"
        )
        if overlap:
            raise ValueError(
                f"ASME V&V 10 leakage refused: specimen(s) {overlap} appear in both "
                "CALIBRATION and VALIDATION_HOLDOUT"
            )
        raise ValueError("at least one CALIBRATION StructuralObservation is required")

    fsm = FEMU_LIFECYCLE_MACHINE.require_transition(
        fsm, FemuLifecycleState.SNAPSHOT_COLLECTING, trigger="start_snapshots"
    ).to_state

    material = (
        PolyconvexNeuralMaterial(cfg.pann_config)
        if initial_material is None
        else initial_material
    )

    # 2) Initial FOM snapshot collection -> POD basis -> ESCW positive-weight subset
    all_cal_factors = sorted({float(lf) for o in cal_obs for lf in o.load_factors})
    if initial_snapshots is not None:
        snapshot_pool: list[tuple[float, FloatArray]] = [
            (float(lf), np.asarray(u, dtype=np.float64).copy())
            for lf, u in initial_snapshots
        ]
    else:
        u_init_sols, _ = solve_fom_structural(disc, material, all_cal_factors)
        snapshot_pool = [
            (lf, u_s) for lf, u_s in zip(all_cal_factors, u_init_sols, strict=True)
        ]

    basis = PodReducedBasis.from_snapshots(
        disc,
        snapshot_pool,
        max_modes=cfg.max_pod_modes,
        energy_threshold=cfg.pod_energy_threshold,
    )
    escw = build_escw_reduction(
        disc,
        basis,
        material,
        [u_s for _, u_s in snapshot_pool],
        weight_tol=cfg.escw_weight_tol,
    )

    fsm = FEMU_LIFECYCLE_MACHINE.require_transition(
        fsm, FemuLifecycleState.ESCW_TRAINING, trigger="build_pod_escw"
    ).to_state

    # 3) Reduced-adjoint optimization with periodic FOM drift check & adaptive enrichment
    trainable_params = [p for p in material.parameters() if p.requires_grad]
    if not trainable_params:
        raise ValueError("material has no trainable parameters (requires_grad=True)")
    optimizer = torch.optim.Adam(trainable_params, lr=cfg.adam_lr)
    loss_history: list[float] = []
    enrichment_history: list[dict[str, Any]] = []
    enrichment_count = 0
    best_loss = float("inf")
    best_state = {k: v.detach().clone() for k, v in material.state_dict().items()}

    def _check_and_enrich(step_label: int) -> None:
        nonlocal basis, escw, enrichment_count, fsm
        fsm = FEMU_LIFECYCLE_MACHINE.require_transition(
            fsm, FemuLifecycleState.ADAPTIVE_ENRICHING, trigger="check_enrichment"
        ).to_state
        probe_factors = [all_cal_factors[-1]]
        if len(all_cal_factors) > 1:
            probe_factors = [
                all_cal_factors[len(all_cal_factors) // 2],
                all_cal_factors[-1],
            ]
        fom_u_list, _ = solve_fom_structural(disc, material, probe_factors)
        max_drift = 0.0
        q_p: FloatArray = np.zeros(basis.n_modes, dtype=np.float64)
        for lf_p, u_fom in zip(probe_factors, fom_u_list, strict=True):
            q_p, u_hrom, _, _ = _solve_hyperreduced_step(
                disc, basis, escw, material, lf_p, q_p
            )
            drift = float(np.linalg.norm(u_fom - u_hrom)) / max(
                float(np.linalg.norm(u_fom)), 1.0e-12
            )
            max_drift = max(max_drift, drift)
        triggered = max_drift > cfg.rom_error_tolerance
        if triggered:
            enrichment_count += 1
            for lf_p, u_fom in zip(probe_factors, fom_u_list, strict=True):
                snapshot_pool.append((float(lf_p), u_fom))
            basis = PodReducedBasis.from_snapshots(
                disc,
                snapshot_pool,
                u_lift=basis.u_lift,
                max_modes=cfg.max_pod_modes,
                energy_threshold=cfg.pod_energy_threshold,
            )
            escw = build_escw_reduction(
                disc,
                basis,
                material,
                [u_s for _, u_s in snapshot_pool],
                weight_tol=cfg.escw_weight_tol,
            )
        enrichment_history.append(
            {
                "step": step_label,
                "max_hrom_vs_fom_drift": max_drift,
                "triggered": triggered,
                "pod_modes": basis.n_modes,
                "sampled_elements": escw.sampled_elements,
            }
        )
        fsm = FEMU_LIFECYCLE_MACHINE.require_transition(
            fsm, FemuLifecycleState.ESCW_TRAINING, trigger="resume_training"
        ).to_state

    for step in range(1, cfg.adam_steps + 1):
        optimizer.zero_grad()
        loss_val, grads, _ = evaluate_hyperreduced_loss_and_adjoint_grad(
            disc,
            basis,
            escw,
            material,
            cal_obs,
            displacement_weight=cfg.displacement_weight,
            reaction_weight=cfg.reaction_weight,
        )
        loss_history.append(loss_val)
        if loss_val < best_loss:
            best_loss = loss_val
            best_state = {
                k: v.detach().clone() for k, v in material.state_dict().items()
            }
        for p, g in zip(trainable_params, grads, strict=True):
            p.grad = g
        optimizer.step()

        if step % cfg.enrichment_interval == 0 and step < cfg.adam_steps:
            _check_and_enrich(step)

    # Restore best Adam weights before optional L-BFGS polish
    material.load_state_dict(best_state)
    _check_and_enrich(cfg.adam_steps)

    if cfg.lbfgs_steps > 0:
        lbfgs = torch.optim.LBFGS(
            trainable_params,
            lr=0.5,
            max_iter=cfg.lbfgs_steps,
            history_size=10,
            line_search_fn="strong_wolfe",
        )

        def _closure() -> torch.Tensor:
            lbfgs.zero_grad()
            l_val, g_list, _ = evaluate_hyperreduced_loss_and_adjoint_grad(
                disc,
                basis,
                escw,
                material,
                cal_obs,
                displacement_weight=cfg.displacement_weight,
                reaction_weight=cfg.reaction_weight,
            )
            loss_history.append(l_val)
            for p, g in zip(trainable_params, g_list, strict=True):
                p.grad = g
            return torch.tensor(l_val, dtype=torch.float64)

        try:
            lbfgs.step(_closure)  # type: ignore[no-untyped-call]
            final_l, _, _ = evaluate_hyperreduced_loss_and_adjoint_grad(
                disc,
                basis,
                escw,
                material,
                cal_obs,
                displacement_weight=cfg.displacement_weight,
                reaction_weight=cfg.reaction_weight,
            )
            if final_l < best_loss and math.isfinite(final_l):
                best_loss = final_l
                best_state = {
                    k: v.detach().clone() for k, v in material.state_dict().items()
                }
            else:
                material.load_state_dict(best_state)
        except RuntimeError:
            material.load_state_dict(best_state)

    # 4) Full-order FEM verification on calibration & holdout paths + HROM parity
    fsm = FEMU_LIFECYCLE_MACHINE.require_transition(
        fsm, FemuLifecycleState.FOM_VERIFYING, trigger="finish_training"
    ).to_state

    cal_u_err, cal_r_err, cal_fom_snaps = _measure_fom_observation_errors(
        disc, material, cal_obs
    )
    max_hrom_fom_diff = 0.0
    q_chk: FloatArray = np.zeros(basis.n_modes, dtype=np.float64)
    for lf_c, u_fom_c in cal_fom_snaps:
        q_chk, u_hrom_c, _, _ = _solve_hyperreduced_step(
            disc, basis, escw, material, lf_c, q_chk
        )
        rel_d = float(np.linalg.norm(u_fom_c - u_hrom_c)) / max(
            float(np.linalg.norm(u_fom_c)), 1.0e-12
        )
        max_hrom_fom_diff = max(max_hrom_fom_diff, rel_d)

    hold_u_err: float | None = None
    hold_r_err: float | None = None
    if hold_obs:
        hold_u_err, hold_r_err, _ = _measure_fom_observation_errors(
            disc, material, hold_obs
        )

    # 5) Register discovered material and run Material Admission Gate (Checks 1-7)
    fsm = FEMU_LIFECYCLE_MACHINE.require_transition(
        fsm, FemuLifecycleState.ADMISSION_CHECKING, trigger="verify_admission"
    ).to_state

    register_neural_material(material)
    mat_spec = material.to_material_spec(name=f"discovered-{material.model_name}")
    adm_report: AdmissionReport | None = None
    if cfg.run_admission_check:
        adm_report = admit(
            mat_spec,
            stretch_range=cfg.admission_stretch_range,
            samples=200,
            grid=8,
            seed=0,
        )

    # 6) Strict ASME V&V 10 validation tier & uncertainty budget
    all_cal_physical = all(o.is_physical_experiment for o in cal_obs)
    all_hold_physical = bool(hold_obs) and all(
        o.is_physical_experiment for o in hold_obs
    )
    u_input_rel = max(cal_u_err, 1.0e-6)
    u_exp_rel = 0.0
    vv10_passed: bool | None = None
    if all_hold_physical and hold_u_err is not None:
        exp_stds = [o.displacement_std_mm for o in hold_obs]
        obs_rms = max(
            math.sqrt(
                float(
                    np.mean(
                        [
                            float(np.mean(o.observed_displacements_mm**2))
                            for o in hold_obs
                        ]
                    )
                )
            ),
            1.0e-12,
        )
        u_exp_rel = float(np.mean(exp_stds)) / obs_rms
        u_val_rel = math.sqrt(cfg.u_num_rel**2 + u_input_rel**2 + u_exp_rel**2)
        threshold = cfg.coverage_factor_k * u_val_rel
        vv10_passed = hold_u_err <= threshold
        tier = (
            ExperimentalValidationTier.HOLDOUT_EXPERIMENTALLY_VALIDATED
            if vv10_passed
            else ExperimentalValidationTier.COUPON_CALIBRATED
        )
        vv10_budget: dict[str, Any] = {
            "is_physical_experiment": True,
            "u_num_rel": cfg.u_num_rel,
            "u_input_rel": u_input_rel,
            "u_exp_rel": u_exp_rel,
            "u_val_rel": u_val_rel,
            "expanded_threshold_rel": threshold,
            "holdout_comparison_error_rel": hold_u_err,
        }
    elif all_cal_physical:
        tier = ExperimentalValidationTier.COUPON_CALIBRATED
        vv10_budget = {
            "is_physical_experiment": True,
            "reason": "no physical VALIDATION_HOLDOUT specimens provided",
        }
    else:
        # Synthetic / non-physical data is strictly capped at UNVALIDATED
        tier = ExperimentalValidationTier.UNVALIDATED
        vv10_budget = {
            "is_physical_experiment": False,
            "epistemic_note": (
                "Synthetic FEMU recovery verifies numerical identifiability only; "
                "experimental validation requires blind physical holdouts."
            ),
        }

    fsm = FEMU_LIFECYCLE_MACHINE.require_transition(
        fsm, FemuLifecycleState.COMPLETED, trigger="complete_femu"
    ).to_state

    return HyperreducedFemuResult(
        state=fsm,
        material=material,
        material_spec=mat_spec,
        pod_modes=basis.n_modes,
        escw=escw,
        enrichment_count=enrichment_count,
        enrichment_history=tuple(enrichment_history),
        loss_history=tuple(loss_history),
        calibration_fom_disp_rel_error=cal_u_err,
        calibration_fom_reaction_rel_error=cal_r_err,
        holdout_fom_disp_rel_error=hold_u_err,
        holdout_fom_reaction_rel_error=hold_r_err,
        hrom_vs_fom_disp_rel_diff=max_hrom_fom_diff,
        admission_report=adm_report,
        validation_tier=tier,
        vv10_holdout_passed=vv10_passed,
        vv10_budget=vv10_budget,
        wall_seconds=time.perf_counter() - t0,
        reason="completed",
    )


__all__ = (
    "FEMU_HYPERREDUCED_SCHEMA",
    "FEMU_LIFECYCLE_MACHINE",
    "EscwMeshReduction",
    "FemuHyperreducedConfig",
    "FemuLifecycleState",
    "HyperreducedFemuResult",
    "PodReducedBasis",
    "StructuralBoundary2D",
    "StructuralDiscretization",
    "StructuralObservation",
    "build_discretization_2d",
    "build_discretization_3d",
    "build_escw_reduction",
    "discover_neural_material_femu",
    "evaluate_hyperreduced_loss_and_adjoint_grad",
    "solve_fom_structural",
)
