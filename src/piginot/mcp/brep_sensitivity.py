"""Face-anchored 3D B-Rep structural sensitivity engine for Agentic CAD (W1.2).

Computes quantitative face-level normal shape sensitivities
(``d(peak_von_mises)/dn_face``, ``d(compliance)/dn_face``, ``d(mass)/dn_face``)
anchored to semantic B-Rep face tags so autonomous CAD agents
(``build123d-mcp``, ``freecad-mcp``, Claude Code, Cursor) replace blind
trial-and-error edits with ranked engineering directives.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from piginot.contracts import MaterialSpec, canonical_json_bytes
from piginot.fem.backend_3d import (
    DirichletBC3D,
    FemRequest3D,
    FemResult3D,
    TorchFemBackend3D,
    TractionBC3D,
)
from piginot.geometry.mesh3d import CanonicalMesh3D

FloatArray = NDArray[np.float64]
BREP_SENSITIVITY_SCHEMA: Final = "formamech.brep-sensitivity-3d-v1"


def _sha256_doc(doc: object) -> str:
    return hashlib.sha256(canonical_json_bytes(doc)).hexdigest()


def _mesh_volume_mm3(mesh: CanonicalMesh3D) -> float:
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    cells = np.asarray(mesh.cells, dtype=np.int64)[:, :4]
    p0, p1, p2, p3 = (
        nodes[cells[:, 0]],
        nodes[cells[:, 1]],
        nodes[cells[:, 2]],
        nodes[cells[:, 3]],
    )
    vols = np.einsum("ij,ij->i", np.cross(p1 - p0, p2 - p0), p3 - p0) / 6.0
    return float(np.sum(np.abs(vols)))


def _face_normals_and_nodes(
    mesh: CanonicalMesh3D,
) -> dict[str, tuple[FloatArray, NDArray[np.int64], float]]:
    """Return ``face_tag -> (unit_outward_normal, unique_node_indices, area_mm2)``."""
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    tris = np.asarray(mesh.surface_triangles, dtype=np.int64)
    centroid_body = np.mean(nodes, axis=0)
    out: dict[str, tuple[FloatArray, NDArray[np.int64], float]] = {}

    for tag, tri_ids in mesh.semantic_face_tags.items():
        if not tri_ids:
            continue
        f_tris = tris[np.asarray(tri_ids, dtype=np.int64)]
        v0, v1, v2 = nodes[f_tris[:, 0]], nodes[f_tris[:, 1]], nodes[f_tris[:, 2]]
        cross = np.cross(v1 - v0, v2 - v0)
        areas = 0.5 * np.linalg.norm(cross, axis=1)
        total_area = float(np.sum(areas))
        if total_area <= 1.0e-15:
            continue
        mean_n = np.sum(cross, axis=0)
        norm_len = float(np.linalg.norm(mean_n))
        unit_n = mean_n / max(norm_len, 1.0e-15)
        face_center = np.mean(v0, axis=0)
        if float(np.dot(unit_n, face_center - centroid_body)) < 0.0:
            unit_n = -unit_n
        uniq_nodes = np.unique(f_tris.reshape(-1))
        out[tag] = (unit_n.astype(np.float64), uniq_nodes, total_area)
    return out


def _locate_hotspot_face(
    mesh: CanonicalMesh3D,
    nodal_von_mises: FloatArray,
    face_map: dict[str, tuple[FloatArray, NDArray[np.int64], float]],
) -> tuple[str, int, tuple[float, float, float]]:
    peak_node = int(np.argmax(nodal_von_mises))
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    pt = (
        float(nodes[peak_node, 0]),
        float(nodes[peak_node, 1]),
        float(nodes[peak_node, 2]),
    )
    best_tag = "interior"
    best_dist = float("inf")
    for tag, (_, f_nodes, _) in sorted(face_map.items()):
        if peak_node in f_nodes:
            return tag, peak_node, pt
        d_min = float(np.min(np.linalg.norm(nodes[f_nodes] - nodes[peak_node], axis=1)))
        if d_min < best_dist:
            best_dist = d_min
            best_tag = tag
    return best_tag, peak_node, pt


def _deform_mesh_along_face_normal(
    mesh: CanonicalMesh3D,
    face_nodes: NDArray[np.int64],
    unit_normal: FloatArray,
    delta_mm: float,
    *,
    decay_radius_mm: float,
) -> CanonicalMesh3D:
    """Apply a smooth, element-inversion-safe normal perturbation to one B-Rep face."""
    nodes = np.asarray(mesh.nodes, dtype=np.float64).copy()
    f_pts = nodes[face_nodes]
    # Distance from each mesh node to nearest node on perturbed face
    diff = nodes[:, None, :] - f_pts[None, :, :]
    dist = np.min(np.linalg.norm(diff, axis=2), axis=1)
    weights = np.exp(-((dist / max(decay_radius_mm, 1.0e-3)) ** 2))
    weights[face_nodes] = 1.0
    shifted = nodes + (delta_mm * weights[:, None]) * unit_normal[None, :]
    return CanonicalMesh3D(
        nodes=tuple((float(p[0]), float(p[1]), float(p[2])) for p in shifted),
        cells=mesh.cells,
        cell_type=mesh.cell_type,
        surface_triangles=mesh.surface_triangles,
        semantic_face_tags=mesh.semantic_face_tags,
        unit=mesh.unit,
        metadata=dict(mesh.metadata),
    )


@dataclass(frozen=True, slots=True)
class FaceSensitivityRecord:
    """Quantitative normal-offset sensitivities anchored to one semantic B-Rep face."""

    face_tag: str
    area_mm2: float
    outward_normal: tuple[float, float, float]
    d_peak_vm_mpa_per_mm: float
    d_compliance_mj_per_mm: float
    d_volume_mm3_per_mm: float
    d_mass_g_per_mm: float
    recommended_action: str
    priority_rank: int

    def document(self) -> dict[str, Any]:
        return {
            "face_tag": self.face_tag,
            "area_mm2": float(self.area_mm2),
            "outward_normal": [float(v) for v in self.outward_normal],
            "d_peak_vm_mpa_per_mm": float(self.d_peak_vm_mpa_per_mm),
            "d_compliance_mj_per_mm": float(self.d_compliance_mj_per_mm),
            "d_volume_mm3_per_mm": float(self.d_volume_mm3_per_mm),
            "d_mass_g_per_mm": float(self.d_mass_g_per_mm),
            "recommended_action": self.recommended_action,
            "priority_rank": self.priority_rank,
        }


@dataclass(frozen=True, slots=True)
class BRepSensitivityReport:
    """Auditable face-anchored 3D sensitivity critique for AI CAD agents."""

    mesh_id: str
    objective: str
    baseline_peak_vm_mpa: float
    baseline_compliance_mj: float
    baseline_volume_mm3: float
    baseline_mass_g: float
    hotspot_face_tag: str
    hotspot_node_index: int
    hotspot_xyz_mm: tuple[float, float, float]
    face_sensitivities: tuple[FaceSensitivityRecord, ...]
    fem_solves_executed: int

    @property
    def receipt_sha256(self) -> str:
        return _sha256_doc(self.document())

    def document(self) -> dict[str, Any]:
        return {
            "schema": BREP_SENSITIVITY_SCHEMA,
            "mesh_id": self.mesh_id,
            "objective": self.objective,
            "baseline_peak_vm_mpa": float(self.baseline_peak_vm_mpa),
            "baseline_compliance_mj": float(self.baseline_compliance_mj),
            "baseline_volume_mm3": float(self.baseline_volume_mm3),
            "baseline_mass_g": float(self.baseline_mass_g),
            "hotspot_face_tag": self.hotspot_face_tag,
            "hotspot_node_index": self.hotspot_node_index,
            "hotspot_xyz_mm": [float(v) for v in self.hotspot_xyz_mm],
            "face_sensitivities": [f.document() for f in self.face_sensitivities],
            "fem_solves_executed": self.fem_solves_executed,
        }


def compute_3d_face_sensitivities(
    mesh: CanonicalMesh3D,
    *,
    material: MaterialSpec,
    dirichlet_bcs: Sequence[DirichletBC3D],
    traction_bcs: Sequence[TractionBC3D] = (),
    objective: str = "peak_von_mises",
    density_g_per_cm3: float = 4.43,
    candidate_face_tags: Sequence[str] | None = None,
    perturbation_fraction: float = 0.015,
    load_steps: int = 2,
    baseline_result: FemResult3D | None = None,
    counted_nodes: NDArray[np.bool_] | None = None,
) -> BRepSensitivityReport:
    """Compute ranked B-Rep face normal sensitivities via warm-started 3D FEM.

    ``counted_nodes`` leaves the other nodes of the mesh out of the peak stress, for
    example those at the edge of a rigid support.
    """
    if objective not in ("peak_von_mises", "compliance"):
        raise ValueError(
            f"unsupported objective {objective!r}; expected 'peak_von_mises' or 'compliance'"
        )
    from piginot.physics import reference_modulus

    ref_e = max(float(reference_modulus(material)), 1.0)
    solver_tol = max(1.0e-9, 1.0e-12 * ref_e)
    backend = TorchFemBackend3D()
    solves = 0
    if baseline_result is None:
        req0 = FemRequest3D(
            request_id="brep-sens-baseline",
            mesh=mesh,
            material=material,
            dirichlet_bcs=tuple(dirichlet_bcs),
            traction_bcs=tuple(traction_bcs),
            load_steps=load_steps,
            solver_tolerance=solver_tol,
        )
        res0 = backend.solve(req0)
        solves += 1
    else:
        res0 = baseline_result

    if not res0.converged:
        raise RuntimeError(f"baseline 3D FEM did not converge: {res0.reason}")

    def nodal_stress(res: FemResult3D) -> FloatArray:
        stress = np.asarray(res.nodal_von_mises_mpa, dtype=np.float64)
        return stress if counted_nodes is None else np.where(counted_nodes, stress, 0.0)

    def peak(res: FemResult3D) -> float:
        if counted_nodes is None:
            return float(res.peak_von_mises_mpa)
        return float(np.max(nodal_stress(res)))

    face_map = _face_normals_and_nodes(mesh)
    hotspot_tag, hotspot_node, hotspot_xyz = _locate_hotspot_face(
        mesh, nodal_stress(res0), face_map
    )
    base_vol = _mesh_volume_mm3(mesh)
    base_mass_g = base_vol * (density_g_per_cm3 * 1.0e-3)
    base_vm = peak(res0)
    base_comp = float(res0.total_strain_energy_n_mm)

    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    char_len = float(np.max(np.ptp(nodes, axis=0)))
    delta_mm = max(1.0e-3, float(perturbation_fraction) * char_len)
    decay_r = max(2.0 * delta_mm, 0.25 * char_len)

    # Default candidate faces: all faces not constrained by fixed Dirichlet BCs (or all if needed)
    fixed_tags = {t for bc in dirichlet_bcs for t in bc.face_tags}
    if candidate_face_tags is not None:
        target_tags = [t for t in candidate_face_tags if t in face_map]
    else:
        free_tags = [t for t in sorted(face_map) if t not in fixed_tags]
        target_tags = free_tags if free_tags else sorted(face_map)

    raw_records: list[tuple[float, FaceSensitivityRecord]] = []
    for tag in target_tags:
        unit_n, f_nodes, f_area = face_map[tag]
        try:
            perturbed = _deform_mesh_along_face_normal(
                mesh, f_nodes, unit_n, delta_mm, decay_radius_mm=decay_r
            )
            req_p = FemRequest3D(
                request_id=f"brep-sens-{tag}",
                mesh=perturbed,
                material=material,
                dirichlet_bcs=tuple(dirichlet_bcs),
                traction_bcs=tuple(traction_bcs),
                load_steps=load_steps,
                solver_tolerance=solver_tol,
            )
            res_p = backend.solve(req_p, initial_displacement=res0.nodal_displacement)
            solves += 1
        except Exception:  # noqa: BLE001
            continue
        if not res_p.converged:
            continue
        p_vol = _mesh_volume_mm3(perturbed)
        p_mass_g = p_vol * (density_g_per_cm3 * 1.0e-3)
        d_vm = (peak(res_p) - base_vm) / delta_mm
        d_comp = (float(res_p.total_strain_energy_n_mm) - base_comp) / delta_mm
        d_vol = (p_vol - base_vol) / delta_mm
        d_mass = (p_mass_g - base_mass_g) / delta_mm

        primary_grad = d_vm if objective == "peak_von_mises" else d_comp
        if primary_grad < -1.0e-6:
            action = (
                f"Offset face '{tag}' OUTWARD (+normal, add material): "
                f"d({objective})/dn = {primary_grad:+.3g}/mm, d(mass)/dn = {d_mass:+.3g} g/mm"
            )
        elif primary_grad > 1.0e-6:
            action = (
                f"Offset face '{tag}' INWARD (-normal, trim material): "
                f"d({objective})/dn = {primary_grad:+.3g}/mm, d(mass)/dn = {d_mass:+.3g} g/mm"
            )
        else:
            action = f"Face '{tag}' is low-sensitivity for {objective} (safe lightweighting candidate)."

        rec = FaceSensitivityRecord(
            face_tag=tag,
            area_mm2=f_area,
            outward_normal=(float(unit_n[0]), float(unit_n[1]), float(unit_n[2])),
            d_peak_vm_mpa_per_mm=d_vm,
            d_compliance_mj_per_mm=d_comp,
            d_volume_mm3_per_mm=d_vol,
            d_mass_g_per_mm=d_mass,
            recommended_action=action,
            priority_rank=0,
        )
        raw_records.append((abs(primary_grad), rec))

    raw_records.sort(key=lambda item: -item[0])
    ranked = tuple(
        FaceSensitivityRecord(
            face_tag=r.face_tag,
            area_mm2=r.area_mm2,
            outward_normal=r.outward_normal,
            d_peak_vm_mpa_per_mm=r.d_peak_vm_mpa_per_mm,
            d_compliance_mj_per_mm=r.d_compliance_mj_per_mm,
            d_volume_mm3_per_mm=r.d_volume_mm3_per_mm,
            d_mass_g_per_mm=r.d_mass_g_per_mm,
            recommended_action=r.recommended_action,
            priority_rank=rank,
        )
        for rank, (_, r) in enumerate(raw_records, start=1)
    )
    return BRepSensitivityReport(
        mesh_id=mesh.mesh_id,
        objective=objective,
        baseline_peak_vm_mpa=base_vm,
        baseline_compliance_mj=base_comp,
        baseline_volume_mm3=base_vol,
        baseline_mass_g=base_mass_g,
        hotspot_face_tag=hotspot_tag,
        hotspot_node_index=hotspot_node,
        hotspot_xyz_mm=hotspot_xyz,
        face_sensitivities=ranked,
        fem_solves_executed=solves,
    )


__all__ = (
    "BREP_SENSITIVITY_SCHEMA",
    "BRepSensitivityReport",
    "FaceSensitivityRecord",
    "compute_3d_face_sensitivities",
)
