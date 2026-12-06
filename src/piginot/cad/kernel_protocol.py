"""Backend-agnostic CAD B-Rep kernel and external mesher protocols.

Establishes a clean legal and architectural seam separating FormaMech's
pure-MIT core from optional CAD/meshing engines:

* **Stage 1 (v0.3.0):** Pure-MIT external CLI subprocess meshing
  (:class:`~piginot.cad.subprocess_gmsh.SubprocessGmshMesher`) preserves a strict
  separate-program boundary for user-installed GPLv2+ Gmsh binaries, while
  in-process ``gmsh.model.occ`` B-Rep workflows are isolated behind the opt-in
  ``formamech[cad-gpl]`` extra.
* **Stage 2 (Phase 3):** Dynamically linked LGPL-2.1 ``cadquery-ocp`` /
  Apache-2.0 ``build123d`` and ``netgen-mesher`` backends implement these exact
  protocols without altering downstream :class:`CanonicalMesh3D`,
  :class:`FemRequest3D`, or :class:`BRepSynthesisResult` contracts.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal, Protocol, runtime_checkable

from piginot.contracts.canonical import canonical_json_bytes

SUBPROCESS_MESH_RECEIPT_SCHEMA: Final = "formamech.subprocess-mesh-receipt-v1"
MESHER_ENVIRONMENT_SCHEMA: Final = "formamech.mesher-environment-v1"
BREP_INSPECTION_SCHEMA: Final = "formamech.brep-inspection-v1"

IsolationMode = Literal[
    "in_process_mit",
    "in_process_lgpl_dynamic",
    "in_process_gpl_opt_in",
    "subprocess_cli",
]


def _sha256_doc(document: object) -> str:
    return hashlib.sha256(canonical_json_bytes(document)).hexdigest()


@dataclass(frozen=True, slots=True)
class SubprocessMeshReceipt:
    """RFC 8785 auditable receipt emitted for one sandboxed external CLI mesh run."""

    backend_id: str
    license_spdx: str
    isolation_mode: IsolationMode
    tool_version: str
    step_path: str
    msh_path: str
    step_sha256: str
    msh_sha256: str
    dim: int
    element_order: int
    mesh_size_mm: float
    seed: int
    node_count: int
    cell_count: int
    wall_time_s: float

    @property
    def receipt_sha256(self) -> str:
        return _sha256_doc(self.document())

    def document(self) -> dict[str, Any]:
        return {
            "schema": SUBPROCESS_MESH_RECEIPT_SCHEMA,
            "backend_id": self.backend_id,
            "license_spdx": self.license_spdx,
            "isolation_mode": self.isolation_mode,
            "tool_version": self.tool_version,
            "step_path": self.step_path,
            "msh_path": self.msh_path,
            "step_sha256": self.step_sha256,
            "msh_sha256": self.msh_sha256,
            "dim": self.dim,
            "element_order": self.element_order,
            "mesh_size_mm": float(self.mesh_size_mm),
            "seed": self.seed,
            "node_count": self.node_count,
            "cell_count": self.cell_count,
            "wall_time_s": float(self.wall_time_s),
        }


@dataclass(frozen=True, slots=True)
class MesherEnvironmentReport:
    """Diagnostic report returned by ``formamech doctor --check-mesher``."""

    external_gmsh_path: str | None
    external_gmsh_version: str | None
    in_process_gmsh_installed: bool
    meshio_installed: bool
    ezdxf_installed: bool
    netgen_installed: bool
    build123d_installed: bool
    ocp_installed: bool
    recommended_mit_safe_backend: str
    license_posture: str
    notes: tuple[str, ...]

    def document(self) -> dict[str, Any]:
        return {
            "schema": MESHER_ENVIRONMENT_SCHEMA,
            "external_gmsh_path": self.external_gmsh_path,
            "external_gmsh_version": self.external_gmsh_version,
            "in_process_gmsh_installed": self.in_process_gmsh_installed,
            "meshio_installed": self.meshio_installed,
            "ezdxf_installed": self.ezdxf_installed,
            "netgen_installed": self.netgen_installed,
            "build123d_installed": self.build123d_installed,
            "ocp_installed": self.ocp_installed,
            "recommended_mit_safe_backend": self.recommended_mit_safe_backend,
            "license_posture": self.license_posture,
            "notes": list(self.notes),
        }


@runtime_checkable
class ExternalMesherProtocol(Protocol):
    """Contract for commercial-safe STEP/BREP-to-mesh backends."""

    @property
    def backend_id(self) -> str: ...

    @property
    def license_spdx(self) -> str: ...

    @property
    def isolation_mode(self) -> IsolationMode: ...

    def mesh_step_to_msh(
        self,
        step_path: Path,
        output_msh: Path,
        *,
        dim: Literal[2, 3],
        mesh_size_mm: float,
        order: Literal[1, 2] = 2,
        workspace_root: Path,
        seed: int = 0,
        timeout_s: float = 120.0,
    ) -> SubprocessMeshReceipt: ...


@dataclass(frozen=True, slots=True)
class BRepFaceDescriptor:
    """Backend-agnostic analytic B-Rep face metadata extracted from a STEP solid."""

    face_index: int
    surface_kind: str
    area_mm2: float
    centroid_mm: tuple[float, float, float]
    normal_mm: tuple[float, float, float]
    bbox_min_mm: tuple[float, float, float]
    bbox_max_mm: tuple[float, float, float]
    label: str = ""

    def document(self) -> dict[str, Any]:
        return {
            "face_index": self.face_index,
            "surface_kind": self.surface_kind,
            "area_mm2": float(self.area_mm2),
            "centroid_mm": [float(v) for v in self.centroid_mm],
            "normal_mm": [float(v) for v in self.normal_mm],
            "bbox_min_mm": [float(v) for v in self.bbox_min_mm],
            "bbox_max_mm": [float(v) for v in self.bbox_max_mm],
            "label": self.label,
        }


@dataclass(frozen=True, slots=True)
class BRepSolidInspection:
    """Auditable RFC 8785 B-Rep inspection record independent of CAD kernel."""

    kernel_id: str
    license_spdx: str
    isolation_mode: IsolationMode
    step_path: str
    step_sha256: str
    solid_count: int
    face_count: int
    edge_count: int
    vertex_count: int
    volume_mm3: float
    surface_area_mm2: float
    center_of_mass_mm: tuple[float, float, float]
    bbox_min_mm: tuple[float, float, float]
    bbox_max_mm: tuple[float, float, float]
    is_valid_manifold: bool
    faces: tuple[BRepFaceDescriptor, ...]

    @property
    def receipt_sha256(self) -> str:
        return _sha256_doc(self.document())

    def document(self) -> dict[str, Any]:
        return {
            "schema": BREP_INSPECTION_SCHEMA,
            "kernel_id": self.kernel_id,
            "license_spdx": self.license_spdx,
            "isolation_mode": self.isolation_mode,
            "step_path": self.step_path,
            "step_sha256": self.step_sha256,
            "solid_count": self.solid_count,
            "face_count": self.face_count,
            "edge_count": self.edge_count,
            "vertex_count": self.vertex_count,
            "volume_mm3": float(self.volume_mm3),
            "surface_area_mm2": float(self.surface_area_mm2),
            "center_of_mass_mm": [float(v) for v in self.center_of_mass_mm],
            "bbox_min_mm": [float(v) for v in self.bbox_min_mm],
            "bbox_max_mm": [float(v) for v in self.bbox_max_mm],
            "is_valid_manifold": self.is_valid_manifold,
            "faces": [f.document() for f in self.faces],
        }


@runtime_checkable
class CadKernelProtocol(Protocol):
    """Contract for B-Rep CAD construction/inspection backends (ADR-201)."""

    @property
    def kernel_id(self) -> str: ...

    @property
    def license_spdx(self) -> str: ...

    @property
    def isolation_mode(self) -> IsolationMode: ...

    def export_primitive_step(
        self,
        template: str,
        output_step: Path,
        *,
        parameters: dict[str, float] | None = None,
    ) -> Path: ...

    def inspect_step_solid(self, step_path: Path) -> BRepSolidInspection: ...


__all__ = (
    "BREP_INSPECTION_SCHEMA",
    "MESHER_ENVIRONMENT_SCHEMA",
    "SUBPROCESS_MESH_RECEIPT_SCHEMA",
    "BRepFaceDescriptor",
    "BRepSolidInspection",
    "CadKernelProtocol",
    "ExternalMesherProtocol",
    "IsolationMode",
    "MesherEnvironmentReport",
    "SubprocessMeshReceipt",
)
