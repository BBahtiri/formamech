"""General 3D SDF rigid-indenter contact & DiffMJX-style differentiable gradients (V6-R2).

Extends :mod:`piginot.fem.contact_3d` beyond spherical indenters to arbitrary
Signed Distance Field (SDF) rigid tool tips (sphere, flat punch, cylinder pin,
wedge/edge, box, and triangle-mesh SDF) with Augmented-Lagrangian normal contact,
regularized Coulomb stick-slip tangential friction, exact consistent tangents,
per-node surface traction extraction, and **DiffMJX-style straight-through
"Contacts From Distance" (CFD)** PyTorch backward gradients.
"""

from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Any, Final

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.sparse import coo_matrix, csr_matrix, diags  # type: ignore[import-untyped]

from piginot.contracts import MaterialSpec, Quantity, Unit, canonical_json_bytes
from piginot.contracts.convergence import (
    ConvergenceRecorder,
    ConvergenceReport,
    StopCause,
)
from piginot.fem._similitude import resolve_similitude_material
from piginot.fem.backend_3d import (
    DirichletBC3D,
    TorchFemBackend3D,
    TractionBC3D,
    _cauchy_von_mises_3d,
    _project_cell_scalar_to_nodes_3d,
    assemble_surface_tractions_3d,
    compute_3d_element_hotspots,
    face_node_indices_3d,
)
from piginot.fem.linear_solvers import (
    DisplacementUnknowns,
    LinearSolverConfig,
    solve_linear_system,
)
from piginot.geometry.mesh3d import CanonicalMesh3D, CellType3D
from piginot.physics import consistent_tangent, energy_density, first_piola

FloatArray = NDArray[np.float64]
SDF_CONTACT_3D_SCHEMA: Final = "formamech.sdf-contact-3d-v1"


def _sha256_doc(document: object) -> str:
    return hashlib.sha256(canonical_json_bytes(document)).hexdigest()


class SdfPrimitiveKind(StrEnum):
    """Supported rigid 3D indenter SDF geometries for robotic & tactile contact."""

    SPHERE = "sphere"
    FLAT_PUNCH = "flat_punch"
    CYLINDER_PIN = "cylinder_pin"
    BOX = "box"
    WEDGE_EDGE = "wedge_edge"


@dataclass(frozen=True, slots=True)
class RigidSdfIndenter3D:
    """General 3D rigid SDF indenter pressing into named deformable surface faces.

    Convention: ``phi(x) < 0`` means penetration inside the rigid indenter;
    ``n(x) = grad phi(x) / ||grad phi(x)||`` points outward from the indenter
    into the deformable body.
    """

    name: str
    kind: SdfPrimitiveKind
    contact_face_tags: tuple[str, ...]
    center_mm: tuple[float, float, float]
    radius_mm: float = 3.0
    half_extents_mm: tuple[float, float, float] = (3.0, 3.0, 3.0)
    corner_rounding_mm: float = 0.25
    initial_center_mm: tuple[float, float, float] | None = None
    tangential_shift_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    penalty_mpa_per_mm: float = 2.0e2
    friction_mu: float = 0.0
    friction_reg_mm: float = 1.0e-3

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("RigidSdfIndenter3D name must be non-empty")
        if not self.contact_face_tags:
            raise ValueError("contact_face_tags must be non-empty")
        if not math.isfinite(self.radius_mm) or self.radius_mm <= 0.0:
            raise ValueError("radius_mm must be finite and positive")
        if any(not math.isfinite(v) or v <= 0.0 for v in self.half_extents_mm):
            raise ValueError("half_extents_mm must be finite and positive")
        if not math.isfinite(self.corner_rounding_mm) or self.corner_rounding_mm < 0.0:
            raise ValueError("corner_rounding_mm must be nonnegative")
        if not math.isfinite(self.penalty_mpa_per_mm) or self.penalty_mpa_per_mm <= 0.0:
            raise ValueError("penalty_mpa_per_mm must be positive")
        if not math.isfinite(self.friction_mu) or self.friction_mu < 0.0:
            raise ValueError("friction_mu must be nonnegative")

    def at_factor(self, factor: float) -> RigidSdfIndenter3D:
        """Interpolate indenter center & tangential shift linearly along continuation."""
        f = float(factor)
        if self.initial_center_mm is None:
            c_step = self.center_mm
        else:
            c0, c1 = self.initial_center_mm, self.center_mm
            c_step = (
                c0[0] + f * (c1[0] - c0[0]),
                c0[1] + f * (c1[1] - c0[1]),
                c0[2] + f * (c1[2] - c0[2]),
            )
        t_step = (
            f * self.tangential_shift_mm[0],
            f * self.tangential_shift_mm[1],
            f * self.tangential_shift_mm[2],
        )
        return RigidSdfIndenter3D(
            name=self.name,
            kind=self.kind,
            contact_face_tags=self.contact_face_tags,
            center_mm=c_step,
            radius_mm=self.radius_mm,
            half_extents_mm=self.half_extents_mm,
            corner_rounding_mm=self.corner_rounding_mm,
            initial_center_mm=None,
            tangential_shift_mm=t_step,
            penalty_mpa_per_mm=self.penalty_mpa_per_mm,
            friction_mu=self.friction_mu,
            friction_reg_mm=self.friction_reg_mm,
        )

    def sdf_torch(self, pts: torch.Tensor) -> torch.Tensor:
        """Smooth C^1-regularized signed distance ``phi(x)`` in mm."""
        c = torch.tensor(self.center_mm, dtype=pts.dtype, device=pts.device)
        rel = pts - c
        r_round = max(float(self.corner_rounding_mm), 1.0e-4)

        if self.kind is SdfPrimitiveKind.SPHERE:
            return torch.sqrt((rel * rel).sum(dim=-1) + 1.0e-18) - self.radius_mm

        if self.kind is SdfPrimitiveKind.BOX:
            b = (
                torch.tensor(self.half_extents_mm, dtype=pts.dtype, device=pts.device)
                - r_round
            ).clamp_min(1.0e-4)
            s_sm = max(0.12 * r_round, 1.0e-3)
            delta = max(0.05 * r_round, 1.0e-3)
            abs_rel = torch.sqrt(rel * rel + delta * delta)
            q = abs_rel - b
            q_pos = 0.5 * (q + torch.sqrt(q * q + s_sm * s_sm))
            out_d = torch.sqrt((q_pos * q_pos).sum(dim=-1) + delta * delta)
            beta = 1.0 / s_sm
            m = q.max(dim=-1, keepdim=True).values
            q_max = (
                m.squeeze(-1) + torch.log(torch.exp(beta * (q - m)).sum(dim=-1)) / beta
            )
            in_d = 0.5 * (q_max - torch.sqrt(q_max * q_max + s_sm * s_sm))
            return out_d + in_d - r_round

        if self.kind in (SdfPrimitiveKind.FLAT_PUNCH, SdfPrimitiveKind.CYLINDER_PIN):
            # Axis along z: circular cross-section radius R, height half-extent hz
            s_sm = max(0.12 * r_round, 1.0e-3)
            delta = max(0.05 * r_round, 1.0e-3)
            r_xy = torch.sqrt(
                rel[..., 0].square() + rel[..., 1].square() + delta * delta
            )
            abs_z = torch.sqrt(rel[..., 2].square() + delta * delta)
            r_eff = max(self.radius_mm - r_round, 1.0e-4)
            hz_eff = max(self.half_extents_mm[2] - r_round, 1.0e-4)
            q2 = torch.stack((r_xy - r_eff, abs_z - hz_eff), dim=-1)
            q_pos = 0.5 * (q2 + torch.sqrt(q2 * q2 + s_sm * s_sm))
            out_d = torch.sqrt((q_pos * q_pos).sum(dim=-1) + delta * delta)
            beta = 1.0 / s_sm
            m = q2.max(dim=-1, keepdim=True).values
            q_max = (
                m.squeeze(-1) + torch.log(torch.exp(beta * (q2 - m)).sum(dim=-1)) / beta
            )
            in_d = 0.5 * (q_max - torch.sqrt(q_max * q_max + s_sm * s_sm))
            return out_d + in_d - r_round

        # WEDGE_EDGE: rounded ridge parallel to y-axis (tip pointing -z)
        hx = max(self.half_extents_mm[0] - r_round, 1.0e-4)
        hy = max(self.half_extents_mm[1] - r_round, 1.0e-4)
        hz = max(self.half_extents_mm[2] - r_round, 1.0e-4)
        # Tapered prism in x-z plane: |x| - slope * (z + hz)
        slope = hx / (2.0 * hz)
        d_wedge = (torch.abs(rel[..., 0]) - slope * (rel[..., 2] + hz)) / math.sqrt(
            1.0 + slope * slope
        )
        d_top = rel[..., 2] - hz
        d_bot = -(rel[..., 2] + hz)
        d_y = torch.abs(rel[..., 1]) - hy
        # Smooth max over half-spaces
        beta = 1.0 / max(r_round, 0.05)
        stacked = torch.stack((d_wedge, d_top, d_bot, d_y), dim=-1)
        m = stacked.max(dim=-1, keepdim=True).values
        smax = (
            m.squeeze(-1)
            + torch.log(torch.exp(beta * (stacked - m)).sum(dim=-1)) / beta
        )
        return smax - 0.5 * r_round

    def evaluate_sdf_and_derivatives(
        self, x_pt: FloatArray
    ) -> tuple[float, FloatArray, FloatArray]:
        """Return ``(phi, grad_phi (3,), hess_phi (3, 3))`` at one 3D point via autograd."""
        phis, grads, hesses = self.evaluate_sdf_and_derivatives_batch(x_pt[None, :])
        return float(phis[0]), grads[0], hesses[0]

    def evaluate_sdf_and_derivatives_batch(
        self, x_pts: FloatArray
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Vectorized ``(phi (K,), grad_phi (K, 3), hess_phi (K, 3, 3))`` evaluation."""
        x_t = torch.tensor(x_pts, dtype=torch.float64, requires_grad=True)
        phi_t = self.sdf_torch(x_t)  # (K,)
        g_t = torch.autograd.grad(phi_t.sum(), x_t, create_graph=True)[0]  # (K, 3)
        h_cols: list[torch.Tensor] = []
        for ci in range(3):
            grad_ci = torch.autograd.grad(g_t[:, ci].sum(), x_t, retain_graph=ci < 2)[0]
            h_cols.append(grad_ci)
        h_phi = torch.stack(h_cols, dim=1).detach().numpy()  # (K, 3, 3)
        return (
            phi_t.detach().numpy().astype(np.float64),
            g_t.detach().numpy().astype(np.float64),
            h_phi.astype(np.float64),
        )


@dataclass(frozen=True, slots=True)
class ContactStep:
    """The last converged load step, for a caller that places the next one from it.

    ``converged`` is off when the step just tried did not converge and the body went back to
    this one, so that the caller can try a smaller step.
    """

    contact_node_indices: tuple[int, ...]
    contact_node_forces_n: FloatArray  # (N_contact, 3) force on body per contact node
    contact_node_displacement_mm: FloatArray  # (N_contact, 3)
    total_contact_force_n: FloatArray  # (3,)
    converged: bool = True


@dataclass(frozen=True, slots=True)
class SdfContact3DResult:
    """Converged (or failed) 3D SDF rigid-indenter contact FEM solution."""

    converged: bool
    mesh_id: str
    indenter_name: str
    indenter_kind: str
    nodal_displacement: FloatArray  # (N, 3) mm
    nodal_von_mises_mpa: FloatArray  # (N,) MPa
    quadrature_peak_von_mises_mpa: float
    contact_node_indices: tuple[int, ...]
    contact_node_forces_n: FloatArray  # (N_contact, 3) force on body per contact node
    contact_node_gaps_mm: FloatArray  # (N_contact,)
    total_contact_force_n: tuple[float, float, float]
    total_contact_moment_n_mm: tuple[float, float, float]
    max_penetration_mm: float
    active_contact_nodes: int
    slip_fraction: float
    min_det_f: float
    total_strain_energy_n_mm: float
    final_residual_norm: float
    total_newton_iterations: int
    al_iterations: int
    wall_time_s: float
    reason: str = "converged"
    convergence: ConvergenceReport | None = None

    def summary_document(self) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "schema": SDF_CONTACT_3D_SCHEMA,
            "converged": self.converged,
            "mesh_id": self.mesh_id,
            "indenter_name": self.indenter_name,
            "indenter_kind": self.indenter_kind,
            "total_contact_force_n": [float(v) for v in self.total_contact_force_n],
            "total_contact_moment_n_mm": [
                float(v) for v in self.total_contact_moment_n_mm
            ],
            "max_penetration_mm": float(self.max_penetration_mm),
            "active_contact_nodes": self.active_contact_nodes,
            "slip_fraction": float(self.slip_fraction),
            "min_det_f": float(self.min_det_f),
            "peak_von_mises_mpa": float(np.max(self.nodal_von_mises_mpa)),
            "quadrature_peak_von_mises_mpa": float(self.quadrature_peak_von_mises_mpa),
            "total_strain_energy_n_mm": float(self.total_strain_energy_n_mm),
            "final_residual_norm": (
                float(self.final_residual_norm)
                if math.isfinite(self.final_residual_norm)
                else None
            ),
            "total_newton_iterations": self.total_newton_iterations,
            "al_iterations": self.al_iterations,
            "wall_time_s": float(self.wall_time_s),
            "reason": self.reason,
        }
        doc["result_hash"] = _sha256_doc(doc)
        if self.convergence is not None:
            doc["convergence"] = self.convergence.document()
        return doc


def assemble_sdf_contact_3d(
    nodes_ref: FloatArray,
    u_vec: FloatArray,
    contact_nodes: Sequence[int],
    indenter: RigidSdfIndenter3D,
    lambda_n: FloatArray,
    *,
    psd_projection: bool = False,
    landed_mm: FloatArray | None = None,
) -> tuple[
    FloatArray,
    csr_matrix,
    float,
    tuple[float, float, float],
    tuple[float, float, float],
    int,
    FloatArray,
    FloatArray,
    float,
]:
    """Assemble exact 3D Augmented-Lagrangian SDF contact force, wrench & tangent.

    ``landed_mm`` holds, per contact node, its displacement relative to the indenter where it
    landed on it; friction then resists the slip since that point, not since the undeformed
    body.
    """
    n_dofs = int(u_vec.shape[0])
    f_c = np.zeros(n_dofs, dtype=np.float64)
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    eps = float(indenter.penalty_mpa_per_mm)
    shift = np.asarray(indenter.tangential_shift_mm, dtype=np.float64)
    center = np.asarray(indenter.center_mm, dtype=np.float64)

    max_pen = 0.0
    total_force = np.zeros(3, dtype=np.float64)
    total_moment = np.zeros(3, dtype=np.float64)
    active_count = 0
    slip_count = 0
    gaps = np.zeros(len(contact_nodes), dtype=np.float64)
    node_forces = np.zeros((len(contact_nodes), 3), dtype=np.float64)
    eye3 = np.eye(3, dtype=np.float64)

    if len(contact_nodes) > 0:
        u_nodal = u_vec.reshape(-1, 3)
        idx_arr = np.asarray(contact_nodes, dtype=np.int64)
        x_all = nodes_ref[idx_arr] + u_nodal[idx_arr]
        gaps_all, g_all, h_all = indenter.evaluate_sdf_and_derivatives_batch(x_all)
    else:
        gaps_all = np.zeros(0, dtype=np.float64)
        g_all = np.zeros((0, 3), dtype=np.float64)
        h_all = np.zeros((0, 3, 3), dtype=np.float64)

    for k, nid in enumerate(contact_nodes):
        dofs = (3 * nid, 3 * nid + 1, 3 * nid + 2)
        u_i = u_vec[list(dofs)]
        x_i = nodes_ref[nid] + u_i
        gap = float(gaps_all[k])
        g_vec = g_all[k]
        h_phi = h_all[k]
        gaps[k] = gap
        if gap < 0.0:
            max_pen = max(max_pen, -gap)

        trial_tn = float(lambda_n[k]) - eps * gap
        if trial_tn > 0.0:
            active_count += 1
            # Exact variational contact potential Pi_c = (1/(2*eps)) * trial_tn^2:
            # Force on body along +grad(phi): f_on_body = trial_tn * g_vec
            # Residual convention: f_int + f_c = f_ext -> f_c = -f_on_body
            # Exact symmetric Hessian: d(-t_n * g)/dx = eps * (g outer g) - t_n * H_phi
            f_on_body = trial_tn * g_vec
            f_node = -f_on_body
            k_node = eps * np.outer(g_vec, g_vec) - trial_tn * h_phi
            if psd_projection and indenter.friction_mu == 0.0:
                eigvals, eigvecs = np.linalg.eigh(0.5 * (k_node + k_node.T))
                k_node = (eigvecs * np.maximum(eigvals, 0.0)) @ eigvecs.T

            if indenter.friction_mu > 0.0:
                g_norm = max(float(np.linalg.norm(g_vec)), 1.0e-12)
                n_vec = g_vec / g_norm
                dn_dx = ((eye3 - np.outer(n_vec, n_vec)) @ h_phi) / g_norm
                # Relative slip displacement of body w.r.t. indenter shift
                u_rel = u_i - shift
                if landed_mm is not None:
                    u_rel = u_rel - landed_mm[k]
                u_dot_n = float(np.dot(u_rel, n_vec))
                u_t = u_rel - u_dot_n * n_vec
                ut_norm = float(np.linalg.norm(u_t))
                reg = float(indenter.friction_reg_mm)
                denom = math.sqrt(ut_norm * ut_norm + reg * reg)
                if ut_norm > reg:
                    slip_count += 1
                t_lim = indenter.friction_mu * trial_tn
                t_hat = u_t / denom
                # Friction opposes relative slip u_t of body => f_on_body -= t_lim * t_hat
                # => f_c += +t_lim * t_hat
                f_t = t_lim * t_hat
                f_node = f_node + f_t
                f_on_body = f_on_body - f_t

                proj_t = eye3 - np.outer(n_vec, n_vec)
                du_t_dx = proj_t - (np.outer(n_vec, u_rel) + u_dot_n * eye3) @ dn_dx
                dt_hat_du_t = (eye3 - np.outer(t_hat, t_hat)) / denom
                k_t = -indenter.friction_mu * eps * np.outer(t_hat, g_vec) + t_lim * (
                    dt_hat_du_t @ du_t_dx
                )
                k_node = k_node + k_t

            f_c[list(dofs)] += f_node
            node_forces[k] = f_on_body
            total_force += f_on_body
            total_moment += np.cross(x_i - center, f_on_body)

            for a in range(3):
                for b in range(3):
                    rows.append(dofs[a])
                    cols.append(dofs[b])
                    vals.append(float(k_node[a, b]))

    slip_frac = float(slip_count) / float(max(active_count, 1))
    k_c = coo_matrix((vals, (rows, cols)), shape=(n_dofs, n_dofs)).tocsr()
    return (
        f_c,
        k_c,
        max_pen,
        (float(total_force[0]), float(total_force[1]), float(total_force[2])),
        (float(total_moment[0]), float(total_moment[1]), float(total_moment[2])),
        active_count,
        gaps,
        node_forces,
        slip_frac,
    )


def _modulus(material: MaterialSpec) -> float:
    e_prop = material.properties.get("elastic_modulus")
    if e_prop is None or material.properties.get("poisson_ratio") is None:
        raise ValueError(
            f"material {material.name!r} needs elastic_modulus and poisson_ratio"
        )
    return float(e_prop.value)


def _common_scale(materials: Sequence[MaterialSpec]) -> float:
    """One similitude factor that maps every modulus into the kernel's ``[1, 10000]`` MPa."""
    moduli = [_modulus(m) for m in materials]
    lo, hi = min(moduli), max(moduli)
    if hi / lo > 10_000.0:
        raise ValueError(
            "the materials of the body differ too much in stiffness for one solve (their "
            "moduli may differ by at most a factor of 10000)"
        )
    if lo >= 1.0 and hi <= 10_000.0:
        return 1.0
    # Put the geometric middle of the range at the middle of the kernel's range, in decades.
    return float(100.0 / math.sqrt(lo * hi))


def _scaled(material: MaterialSpec, s_fac: float) -> MaterialSpec:
    if s_fac == 1.0:
        return material
    return MaterialSpec(
        name=f"{material.name}-similitude",
        model=material.model,
        properties={
            "elastic_modulus": Quantity(
                _modulus(material) * s_fac, Unit.MPA
            ).to_canonical(),
            "poisson_ratio": material.properties["poisson_ratio"],
        },
    )


def _material_groups(
    mesh: CanonicalMesh3D,
    mat_eff: MaterialSpec,
    s_fac: float,
    extra_materials: Sequence[MaterialSpec],
    cell_material_ids: Sequence[int] | None,
) -> tuple[list[MaterialSpec], list[NDArray[np.int64]] | None]:
    """The scaled material and the cells of each group, or ``None`` for one material."""
    if cell_material_ids is None:
        if extra_materials:
            raise ValueError("extra_materials need cell_material_ids")
        return [mat_eff], None
    ids = np.asarray(cell_material_ids, dtype=np.int64)
    if ids.shape != (len(mesh.cells),):
        raise ValueError("cell_material_ids needs one id per cell")
    if ids.size and (ids.min() < 0 or ids.max() > len(extra_materials)):
        raise ValueError("cell_material_ids must index material (0) or extra_materials")
    mats = [mat_eff]
    for extra in extra_materials:
        if extra.model != mat_eff.model:
            raise ValueError("all materials of the body must use the same model")
        nu_prop = extra.properties.get("poisson_ratio")
        if nu_prop is None:
            raise ValueError(f"material {extra.name!r} needs a poisson_ratio")
        mesh.validate_incompressibility_locking(float(nu_prop.value))
        scaled = _scaled(extra, s_fac)
        if not 1.0 <= _modulus(scaled) <= 10_000.0:
            raise ValueError(
                f"material {extra.name!r} is too far from {mat_eff.name!r} in stiffness for "
                "one solve (their moduli may differ by at most a factor of 10000)"
            )
        mats.append(scaled)
    groups = [np.flatnonzero(ids == k) for k in range(len(mats))]
    keep = [(m, g) for m, g in zip(mats, groups, strict=True) if g.size]
    return [m for m, _ in keep], [g for _, g in keep]


def solve_3d_sdf_contact(
    mesh: CanonicalMesh3D,
    material: MaterialSpec,
    *,
    dirichlet_bcs: Sequence[DirichletBC3D],
    indenter: RigidSdfIndenter3D,
    traction_bcs: Sequence[TractionBC3D] = (),
    load_steps: int = 3,
    max_al_iterations: int = 20,
    penetration_tol_mm: float = 1.0e-4,
    solver_tolerance: float = 1.0e-7,
    max_newton_iterations: int = 40,
    linear_solver: LinearSolverConfig | None = None,
    on_load_step: Callable[
        [float, tuple[float, float, float], FloatArray, FloatArray], None
    ]
    | None = None,
    extra_materials: Sequence[MaterialSpec] = (),
    cell_material_ids: Sequence[int] | None = None,
    next_indenter: Callable[[ContactStep | None], RigidSdfIndenter3D | None]
    | None = None,
) -> SdfContact3DResult:
    """Solve 3D nonlinear ``TET4``/``TET10`` FEM under general SDF indenter contact.

    A body of several materials: ``cell_material_ids`` gives each cell 0 for ``material`` or
    ``k`` for ``extra_materials[k - 1]``. All are scaled by the similitude factor of
    ``material``, so the ratio of their moduli must keep each within the kernel's range.

    ``on_load_step``, if given, is called after each converged load step with the load factor,
    the total contact force on the body (N), the force on each contact node (N, in the order
    of ``contact_node_indices``) and the internal force at every node from the cells of
    ``material`` alone (N, ``(n_nodes, 3)``: at an interface with another material, the force
    that material puts on this one), so a caller can read force-depth curves from one solve.

    ``next_indenter``, if given, places the indenter instead of the straight path from
    ``initial_center_mm``: it is called before each load step with the converged step before it
    (``None`` before the first) and returns the indenter where it stands in this step, or
    ``None`` to finish there. After a step that did not converge it is asked again, with the
    body back at the last converged step, and may try a smaller one; ``None`` then ends the
    solve as not converged. ``load_steps`` is then the most steps it may take, prescribed
    displacements and tractions act in full from the first step, and ``indenter`` still names
    the contact faces. Each placement may have its own friction, and friction resists the slip
    of a node since it landed on the indenter or since friction was switched on (its position in
    the last step without either), so a surface that spreads before it is held does not count
    as slipping.
    """
    t0 = time.perf_counter()
    if mesh.cell_type not in (CellType3D.TET4, CellType3D.TET10):
        raise ValueError(f"requires tet4 or tet10, got {mesh.cell_type.value!r}")
    if not dirichlet_bcs:
        raise ValueError("at least one DirichletBC3D is required")
    nu_prop = material.properties.get("poisson_ratio")
    if nu_prop is not None:
        mesh.validate_incompressibility_locking(float(nu_prop.value))

    sim = resolve_similitude_material(material)
    mat_eff = sim.model_material
    s_fac = sim.scale_factor
    if cell_material_ids is not None:
        s_fac = _common_scale((material, *extra_materials))
        mat_eff = _scaled(material, s_fac)
    group_mats, group_cells = _material_groups(
        mesh, mat_eff, s_fac, extra_materials, cell_material_ids
    )
    indenter_eff = RigidSdfIndenter3D(
        name=indenter.name,
        kind=indenter.kind,
        contact_face_tags=indenter.contact_face_tags,
        center_mm=indenter.center_mm,
        radius_mm=indenter.radius_mm,
        half_extents_mm=indenter.half_extents_mm,
        corner_rounding_mm=indenter.corner_rounding_mm,
        initial_center_mm=indenter.initial_center_mm,
        tangential_shift_mm=indenter.tangential_shift_mm,
        penalty_mpa_per_mm=indenter.penalty_mpa_per_mm * s_fac,
        friction_mu=indenter.friction_mu,
        friction_reg_mm=indenter.friction_reg_mm,
    )

    n_nodes = len(mesh.nodes)
    n_dofs = 3 * n_nodes
    nodes_np = np.asarray(mesh.nodes, dtype=np.float64)
    helper = TorchFemBackend3D()
    cells, d_phys, w_vol, cell_vols, rows, cols = helper._precompute_geometry(mesh)
    n_elem, n_loc = cells.shape
    n_edof = 3 * n_loc
    lin_cfg = LinearSolverConfig() if linear_solver is None else linear_solver

    f_ext_full = (assemble_surface_tractions_3d(mesh, traction_bcs).reshape(-1)) * s_fac
    comp_idx = {"x": 0, "y": 1, "z": 2}
    target_dirichlet: dict[int, float] = {}
    for bc in dirichlet_bcs:
        nids = face_node_indices_3d(mesh, bc.face_tags)
        for comp, val in zip(bc.components, bc.values_mm, strict=True):
            c = comp_idx[comp]
            for nid in nids:
                target_dirichlet[3 * nid + c] = float(val)
    constrained = np.zeros(n_dofs, dtype=bool)
    for dof in target_dirichlet:
        constrained[dof] = True
    free_dofs = np.nonzero(~constrained)[0]
    unknowns = DisplacementUnknowns(np.asarray(mesh.nodes, dtype=np.float64), free_dofs)

    contact_nids = face_node_indices_3d(mesh, indenter_eff.contact_face_tags)
    lambda_n: FloatArray = np.zeros(len(contact_nids), dtype=np.float64)

    def _assemble_internal(
        u_vec: FloatArray,
        with_tangent: bool = True,
    ) -> tuple[FloatArray, csr_matrix, FloatArray, FloatArray, float, float]:
        """Internal force, tangent (empty when ``with_tangent`` is off, for a line search that
        only needs force and energy), stress, deformation gradient, energy and min det F."""
        u_e = u_vec.reshape(n_nodes, 3)[cells]
        # F_ij = delta_ij + sum_n u_ni dN_n/dX_j, as one batched product per quadrature point.
        f_np = (
            np.matmul(np.swapaxes(u_e, 1, 2)[:, None, :, :], d_phys)
            + np.eye(3, dtype=np.float64)[None, None, :, :]
        )
        min_det = float(np.min(np.linalg.det(f_np)))
        if min_det <= 1.0e-8 or not np.all(np.isfinite(f_np)):
            return (
                np.zeros(n_dofs, dtype=np.float64),
                csr_matrix((n_dofs, n_dofs), dtype=np.float64),
                np.zeros_like(f_np),
                f_np,
                float("inf"),
                min_det,
            )
        with torch.no_grad():
            if group_cells is None:
                f_t = torch.from_numpy(np.ascontiguousarray(f_np))
                p_np = first_piola(f_t, mat_eff).numpy()
                c_np = (
                    consistent_tangent(f_t, mat_eff).numpy() if with_tangent else None
                )
                w_np = energy_density(f_t, mat_eff).numpy()
            else:
                p_np = np.empty_like(f_np)
                c_np = (
                    np.empty(f_np.shape + (3, 3), dtype=np.float64)
                    if with_tangent
                    else None
                )
                w_np = np.empty(f_np.shape[:2], dtype=np.float64)
                for mat_g, idx in zip(group_mats, group_cells, strict=True):
                    f_t = torch.from_numpy(np.ascontiguousarray(f_np[idx]))
                    p_np[idx] = first_piola(f_t, mat_g).numpy()
                    if c_np is not None:
                        c_np[idx] = consistent_tangent(f_t, mat_g).numpy()
                    w_np[idx] = energy_density(f_t, mat_g).numpy()
        total_e = float(np.sum(w_np * w_vol))
        # f_e[n, i] = sum_q w_q sum_j P_ij dN_n/dX_j
        wp = p_np * w_vol[:, :, None, None]
        f_elem = np.matmul(d_phys, np.swapaxes(wp, 2, 3)).sum(axis=1)
        f_int = np.zeros((n_nodes, 3), dtype=np.float64)
        np.add.at(f_int, cells, f_elem)
        if c_np is None:
            return (
                f_int.reshape(-1),
                csr_matrix((n_dofs, n_dofs), dtype=np.float64),
                p_np,
                f_np,
                total_e,
                min_det,
            )
        # K[(n,i),(m,k)] = sum_q w_q sum_jl dN_n/dX_j C_ijkl dN_m/dX_l, as batched products.
        e_n, q_n = c_np.shape[:2]
        c_w = c_np * w_vol[:, :, None, None, None, None]
        # (e,q,j,i,k,l) -> rows j, columns (i,k,l)
        c_j = np.transpose(c_w, (0, 1, 3, 2, 4, 5)).reshape(e_n, q_n, 3, 27)
        x = np.matmul(d_phys, c_j).reshape(e_n, q_n, n_loc * 9, 3)  # (n,i,k) x l
        k_q = np.matmul(x, np.swapaxes(d_phys, 2, 3))  # (e,q,(n,i,k),m)
        k_elem = (
            k_q.sum(axis=1).reshape(e_n, n_loc, 3, 3, n_loc).transpose(0, 1, 2, 4, 3)
        )  # (e, n, i, m, k)
        k_mat = coo_matrix(
            (k_elem.reshape(n_elem, n_edof, n_edof).reshape(-1), (rows, cols)),
            shape=(n_dofs, n_dofs),
        ).tocsr()
        return f_int.reshape(-1), k_mat, p_np, f_np, total_e, min_det

    u: FloatArray = np.zeros(n_dofs, dtype=np.float64)
    total_newton = 0
    al_done = 0
    last_res = float("inf")
    last_energy = 0.0
    last_min_det = 1.0
    last_p: FloatArray = np.zeros((n_elem, d_phys.shape[1], 3, 3), dtype=np.float64)
    last_f: FloatArray = np.zeros_like(last_p)
    last_cforce = (0.0, 0.0, 0.0)
    last_cmoment = (0.0, 0.0, 0.0)
    last_max_pen = 0.0
    last_active = 0
    last_gaps: FloatArray = np.zeros(len(contact_nids), dtype=np.float64)
    last_nforces: FloatArray = np.zeros((len(contact_nids), 3), dtype=np.float64)
    last_slip = 0.0
    tol_eff = solver_tolerance * s_fac

    def _residual_norm(
        u_c: FloatArray, ind: RigidSdfIndenter3D, lam: FloatArray, f_e: FloatArray
    ) -> float:
        f_i, _, _, _, _, det_c = _assemble_internal(u_c, with_tangent=False)
        if det_c <= 1.0e-5:
            return float("inf")
        f_cc = assemble_sdf_contact_3d(
            nodes_np, u_c, contact_nids, ind, lam, landed_mm=landed
        )[0]
        return float(np.linalg.norm((f_i + f_cc - f_e)[free_dofs]))

    trace = ConvergenceRecorder("sdf-contact-3d")

    def _failed(cause: StopCause, reason: str) -> SdfContact3DResult:
        """What is known where the solve stopped, marked as not converged."""
        trace.stop(cause, reason)
        folded = last_min_det <= 1.0e-8
        return SdfContact3DResult(
            converged=False,
            mesh_id=mesh.mesh_id,
            indenter_name=indenter.name,
            indenter_kind=indenter.kind.value,
            nodal_displacement=np.zeros((n_nodes, 3), dtype=np.float64),
            nodal_von_mises_mpa=np.zeros(n_nodes, dtype=np.float64),
            quadrature_peak_von_mises_mpa=0.0,
            contact_node_indices=contact_nids,
            contact_node_forces_n=last_nforces / s_fac,
            contact_node_gaps_mm=last_gaps,
            total_contact_force_n=(
                last_cforce[0] / s_fac,
                last_cforce[1] / s_fac,
                last_cforce[2] / s_fac,
            ),
            total_contact_moment_n_mm=(
                last_cmoment[0] / s_fac,
                last_cmoment[1] / s_fac,
                last_cmoment[2] / s_fac,
            ),
            max_penetration_mm=last_max_pen,
            active_contact_nodes=last_active,
            slip_fraction=last_slip,
            min_det_f=last_min_det,
            total_strain_energy_n_mm=0.0,
            final_residual_norm=float("inf") if folded else last_res / s_fac,
            total_newton_iterations=total_newton,
            al_iterations=al_done,
            wall_time_s=time.perf_counter() - t0,
            reason=reason,
            convergence=trace.report(),
        )

    u_prev: FloatArray = u.copy()  # the converged state one load step back
    placed_from: ContactStep | None = None
    # Why the last load step was not solved: what stopped it, and in words.
    stopped: tuple[StopCause, str] | None = None
    retrying = False
    landed: FloatArray | None = (
        None if next_indenter is None else np.zeros((len(contact_nids), 3))
    )
    for step_idx in range(1, load_steps + 1):
        factor = float(step_idx) / float(load_steps)
        if next_indenter is None:
            step_ind = indenter_eff.at_factor(factor)
        else:
            placed = next_indenter(placed_from)
            if placed is None:
                if placed_from is None:
                    raise ValueError("next_indenter must place the first load step")
                if stopped is None:
                    trace.complete()
                break
            step_ind = replace(
                placed, penalty_mpa_per_mm=placed.penalty_mpa_per_mm * s_fac
            )
            factor = 1.0
        if not retrying:
            trace.start(float(step_idx) / float(load_steps))
        has_friction = step_ind.friction_mu > 0.0
        f_ext = factor * f_ext_full
        u_conv = u.copy()
        for dof, val in target_dirichlet.items():
            u[dof] = factor * val
        if step_idx > 1:
            # Start Newton from the last two steps' trend when that is nearer equilibrium
            # than the last step itself: the indenter moves by the same amount each step,
            # so the body mostly does too, and Newton then settles the contact in fewer
            # iterations. Only the starting point changes, not what Newton converges to.
            u_pred = u + (u_conv - u_prev)
            for dof, val in target_dirichlet.items():
                u_pred[dof] = factor * val
            if _residual_norm(u_pred, step_ind, lambda_n, f_ext) < _residual_norm(
                u, step_ind, lambda_n, f_ext
            ):
                u = u_pred
        u_before, u_prev = u_prev, u_conv
        lambda_conv, step_conv, stopped = lambda_n, False, None

        for al_it in range(1, max_al_iterations + 1):
            al_done = al_it
            step_conv = False
            for _ in range(max_newton_iterations):
                total_newton += 1
                f_int, k_mat, p_np, f_np, energy, min_det = _assemble_internal(u)
                last_min_det = min_det
                if min_det <= 1.0e-8:
                    stopped = (
                        StopCause.DIVERGED,
                        "non-positive det(F) during 3D SDF contact solve",
                    )
                    break
                (
                    f_c,
                    k_c,
                    max_pen,
                    c_force,
                    c_mom,
                    active_n,
                    gaps,
                    nforces,
                    slip_frac,
                ) = assemble_sdf_contact_3d(
                    nodes_np, u, contact_nids, step_ind, lambda_n, landed_mm=landed
                )
                f_tot = f_int + f_c
                k_tot = (k_mat + k_c).tocsr()

                res_free = (f_tot - f_ext)[free_dofs]
                res_norm = float(np.linalg.norm(res_free))
                last_res = res_norm
                last_energy = energy
                last_min_det = min_det
                last_p = p_np
                last_f = f_np
                last_cforce = c_force
                last_cmoment = c_mom
                last_max_pen = max_pen
                last_active = active_n
                last_gaps = gaps
                last_nforces = nforces
                last_slip = slip_frac
                trace.residual(res_norm, tol_eff)
                if res_norm <= tol_eff:
                    step_conv = True
                    break

                du_free, lin_rep = solve_linear_system(
                    k_tot[free_dofs][:, free_dofs],
                    -res_free,
                    config=lin_cfg,
                    is_symmetric=not has_friction,
                    unknowns=unknowns,
                )
                if not lin_rep.converged:
                    stopped = (
                        StopCause.DIVERGED,
                        f"linear solve failed: {lin_rep.reason}",
                    )
                    break

                def _eval_merit(
                    u_cand: FloatArray,
                    _step_ind: RigidSdfIndenter3D = step_ind,
                    _lam: FloatArray = lambda_n,
                    _f_ext: FloatArray = f_ext,
                    _landed: FloatArray | None = landed,
                ) -> tuple[float, float, float]:
                    f_ic, _, _, _, e_ic, det_ic = _assemble_internal(
                        u_cand, with_tangent=False
                    )
                    if det_ic <= 1.0e-5:
                        return float("inf"), float("inf"), det_ic
                    f_cc, _, _, _, _, _, g_cc, _, _ = assemble_sdf_contact_3d(
                        nodes_np,
                        u_cand,
                        contact_nids,
                        _step_ind,
                        _lam,
                        landed_mm=_landed,
                    )
                    r_cc = float(np.linalg.norm((f_ic + f_cc - _f_ext)[free_dofs]))
                    eps_c = float(_step_ind.penalty_mpa_per_mm)
                    pi_c = float(
                        np.sum(np.maximum(0.0, _lam - eps_c * g_cc) ** 2)
                        / (2.0 * eps_c)
                    )
                    pi_tot = e_ic + pi_c - float(np.dot(_f_ext, u_cand))
                    return r_cc, pi_tot, det_ic

                eps_cur = float(step_ind.penalty_mpa_per_mm)
                pi_cur = (
                    energy
                    + float(
                        np.sum(np.maximum(0.0, lambda_n - eps_cur * gaps) ** 2)
                        / (2.0 * eps_cur)
                    )
                    - float(np.dot(f_ext, u))
                )

                # For frictionless contact, try exact Newton first; if the rounded-corner
                # curvature term -t_n * H_phi produces an uphill/stalled direction,
                # switch smoothly to the PSD-projected variational Hessian (guaranteed
                # descent on total potential energy Pi(u)).
                # The projected system is solved only when the exact Newton direction is not
                # accepted within four halvings: the same steps as solving both up front,
                # without the second factorisation on the iterations where Newton is enough.
                exact = (
                    du_free
                    if has_friction or float(np.dot(res_free, du_free)) < 0.0
                    else None
                )
                queue: list[tuple[FloatArray, float, int]] = []
                if exact is not None:
                    queue.append((exact, 1.0, 12 if has_friction else 4))
                need_psd = not has_friction
                accepted = False
                best_u: FloatArray | None = None
                best_metric = float("inf")
                while not accepted:
                    if not queue:
                        if not need_psd:
                            break
                        need_psd = False
                        _, k_c_psd, _, _, _, _, _, _, _ = assemble_sdf_contact_3d(
                            nodes_np,
                            u,
                            contact_nids,
                            step_ind,
                            lambda_n,
                            psd_projection=True,
                        )
                        k_psd_ff = (k_mat + k_c_psd).tocsr()[free_dofs][:, free_dofs]
                        du_psd, rep_psd = solve_linear_system(
                            k_psd_ff,
                            -res_free,
                            config=lin_cfg,
                            is_symmetric=True,
                            unknowns=unknowns,
                        )
                        if rep_psd.converged and float(np.dot(res_free, du_psd)) < 0.0:
                            queue.append((du_psd, 1.0, 12))
                        elif exact is not None:
                            # No projected direction: Newton's own search goes on to twelve
                            # halvings in all.
                            queue.append((exact, 1.0 / 16.0, 8))
                        else:
                            diag_shift = max(eps_cur, 1.0)
                            du_lm, rep_lm = solve_linear_system(
                                (
                                    k_psd_ff
                                    + diags(np.full(free_dofs.size, diag_shift))
                                ).tocsr(),
                                -res_free,
                                config=lin_cfg,
                                is_symmetric=True,
                                unknowns=unknowns,
                            )
                            if rep_lm.converged:
                                queue.append((du_lm, 1.0, 12))
                        continue
                    d_try, alpha, max_ls = queue.pop(0)
                    slope = float(np.dot(res_free, d_try))
                    for _ls in range(max_ls):
                        u_cand = u.copy()
                        u_cand[free_dofs] += alpha * d_try
                        cand_res, cand_pi, det_c = _eval_merit(u_cand)
                        if det_c > 1.0e-5 and np.isfinite(cand_res):
                            metric = cand_res if has_friction else cand_pi
                            if metric < best_metric:
                                best_metric = metric
                                best_u = u_cand
                            if has_friction:
                                ok_step = (
                                    cand_res < (1.0 - 1.0e-4 * alpha) * res_norm
                                    or cand_res <= tol_eff
                                )
                            else:
                                ok_step = (
                                    cand_pi <= pi_cur + 1.0e-4 * alpha * slope
                                    or cand_res <= tol_eff
                                )
                            if ok_step:
                                u = u_cand
                                accepted = True
                                break
                        alpha *= 0.5
                if not accepted:
                    if best_u is not None:
                        u = best_u
                    else:
                        stopped = (
                            StopCause.DIVERGED,
                            "line search found no step with det(F) > 0",
                        )
                        break

            if not step_conv:
                if stopped is None:
                    stopped = (
                        StopCause.MAX_ITER,
                        f"Newton did not converge (res={last_res / s_fac:.3e})",
                    )
                break
            if last_max_pen <= penetration_tol_mm:
                break
            trace.residual(last_max_pen, penetration_tol_mm)
            lambda_n = np.asarray(
                np.maximum(0.0, lambda_n - step_ind.penalty_mpa_per_mm * last_gaps),
                dtype=np.float64,
            )
        else:
            stopped = (
                StopCause.MAX_ITER,
                f"contact still penetrates {last_max_pen:.3g} mm after "
                f"{max_al_iterations} contact iterations "
                f"(tolerance {penetration_tol_mm:.3g} mm)",
            )
        if stopped is not None and next_indenter is None:
            return _failed(*stopped)
        if stopped is not None:
            # Back to the last converged step, for the caller to try a smaller one from it.
            u, u_prev, lambda_n = u_conv, u_before, lambda_conv
            trace.cutback()
            retrying = True
            placed_from = (
                replace(placed_from, converged=False)
                if placed_from is not None
                else ContactStep(
                    contact_node_indices=contact_nids,
                    contact_node_forces_n=np.zeros((len(contact_nids), 3)),
                    contact_node_displacement_mm=np.zeros((len(contact_nids), 3)),
                    total_contact_force_n=np.zeros(3),
                    converged=False,
                )
            )
            continue
        trace.accept()
        retrying = False
        if landed is not None:
            free = np.linalg.norm(last_nforces, axis=1) <= 0.0
            if not has_friction:
                free[:] = True
            relative = u.reshape(n_nodes, 3)[list(contact_nids)] - np.asarray(
                step_ind.tangential_shift_mm, dtype=np.float64
            )
            landed = np.where(free[:, None], relative, landed)
            placed_from = ContactStep(
                contact_node_indices=contact_nids,
                contact_node_forces_n=np.asarray(last_nforces, dtype=np.float64)
                / s_fac,
                contact_node_displacement_mm=u.reshape(n_nodes, 3)[list(contact_nids)],
                total_contact_force_n=np.asarray(last_cforce, dtype=np.float64) / s_fac,
            )
        if on_load_step is not None:
            base_cells = np.arange(n_elem) if group_cells is None else group_cells[0]
            if group_cells is not None and group_mats[0] is not mat_eff:
                base_cells = np.zeros(0, dtype=np.int64)  # no cell of ``material``
            wp0 = last_p[base_cells] * w_vol[base_cells][:, :, None, None]
            f0_elem = np.matmul(d_phys[base_cells], np.swapaxes(wp0, 2, 3)).sum(axis=1)
            f0 = np.zeros((n_nodes, 3), dtype=np.float64)
            np.add.at(f0, cells[base_cells], f0_elem)
            on_load_step(
                factor,
                (
                    last_cforce[0] / s_fac,
                    last_cforce[1] / s_fac,
                    last_cforce[2] / s_fac,
                ),
                np.asarray(last_nforces, dtype=np.float64) / s_fac,
                f0 / s_fac,
            )

    if stopped is not None:
        return _failed(*stopped)  # out of steps right after one that failed

    u_nodal = u.reshape(n_nodes, 3)
    p_phys = last_p / s_fac
    vm_q = _cauchy_von_mises_3d(p_phys, last_f)
    vm_cell = np.sum(vm_q * w_vol, axis=1) / np.maximum(cell_vols, 1.0e-12)
    vm_nodes = _project_cell_scalar_to_nodes_3d(mesh, vm_cell, cell_vols)
    _, quad_peak_vm, _ = compute_3d_element_hotspots(p_phys, last_f)

    return SdfContact3DResult(
        converged=True,
        mesh_id=mesh.mesh_id,
        indenter_name=indenter.name,
        indenter_kind=indenter.kind.value,
        nodal_displacement=u_nodal,
        nodal_von_mises_mpa=vm_nodes,
        quadrature_peak_von_mises_mpa=quad_peak_vm,
        contact_node_indices=contact_nids,
        contact_node_forces_n=last_nforces / s_fac,
        contact_node_gaps_mm=last_gaps,
        total_contact_force_n=(
            last_cforce[0] / s_fac,
            last_cforce[1] / s_fac,
            last_cforce[2] / s_fac,
        ),
        total_contact_moment_n_mm=(
            last_cmoment[0] / s_fac,
            last_cmoment[1] / s_fac,
            last_cmoment[2] / s_fac,
        ),
        max_penetration_mm=last_max_pen,
        active_contact_nodes=last_active,
        slip_fraction=last_slip,
        min_det_f=last_min_det,
        total_strain_energy_n_mm=last_energy / s_fac,
        final_residual_norm=last_res / s_fac,
        total_newton_iterations=total_newton,
        al_iterations=al_done,
        wall_time_s=time.perf_counter() - t0,
        reason="converged",
        convergence=trace.report(),
    )


# ---------------------------------------------------------------------------
# DiffMJX-Style Straight-Through "Contacts From Distance" (CFD) Backward Pass
# ---------------------------------------------------------------------------


def diffmjx_straight_through_contact_force(
    gap_mm: torch.Tensor,
    normal_vec: torch.Tensor,
    *,
    penalty_mpa_per_mm: float = 200.0,
    lambda_n: torch.Tensor | None = None,
    cfd_temperature_mm: float = 0.5,
) -> torch.Tensor:
    """Straight-through hard forward contact with smooth CFD backward gradients.

    Forward value is strictly unmodified hard contact:
        ``t_hard = relu(lambda_n - eps * gap)`` (zero whenever separated).
    Backward gradient uses smooth softplus distance contact:
        ``t_soft = eps * tau * softplus((lambda_n / eps - gap) / tau)``
    via straight-through estimation ``t = t_soft + (t_hard - t_soft).detach()``,
    providing non-vanishing contact gradients even when bodies are separated
    (``gap > 0``) without softening the forward physical contact law.
    """
    if cfd_temperature_mm <= 0.0 or not math.isfinite(cfd_temperature_mm):
        raise ValueError("cfd_temperature_mm must be finite and positive")
    eps = float(penalty_mpa_per_mm)
    lam = torch.zeros_like(gap_mm) if lambda_n is None else lambda_n
    tau = float(cfd_temperature_mm)

    t_hard = torch.relu(lam - eps * gap_mm)
    t_soft = eps * tau * torch.nn.functional.softplus((lam / eps - gap_mm) / tau)
    t_ste = t_soft + (t_hard - t_soft).detach()
    return t_ste.unsqueeze(-1) * normal_vec


__all__ = (
    "SDF_CONTACT_3D_SCHEMA",
    "ContactStep",
    "RigidSdfIndenter3D",
    "SdfContact3DResult",
    "SdfPrimitiveKind",
    "assemble_sdf_contact_3d",
    "diffmjx_straight_through_contact_force",
    "solve_3d_sdf_contact",
)
