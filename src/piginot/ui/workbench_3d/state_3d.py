"""CLI-reproducible 3D CAD workspace, face-BC persistence, and viewer payload contract (V3-5)."""

from __future__ import annotations

import hashlib
import json
import math
import re
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import numpy as np
from numpy.typing import NDArray

from piginot.cad.importing_3d import (
    CAD_3D_SUFFIXES,
    classify_faces_by_bbox,
    generate_3d_box_step,
    import_cad_3d,
)
from piginot.contracts import MaterialSpec, Quantity, Unit, canonical_json_bytes
from piginot.fem.backend_3d import (
    DirichletBC3D,
    FemRequest3D,
    FemResult3D,
    TorchFemBackend3D,
    TractionBC3D,
)
from piginot.fem.linear_solvers import LinearSolverConfig
from piginot.geometry.mesh3d import CanonicalMesh3D, CellType3D

if TYPE_CHECKING:
    from piginot.serving.part_model_3d import PartModel3D

VIEWER_3D_PREVIEW_SCHEMA: Final = "formamech.cad-preview-3d-v1"
VALID_FACE_BC_KINDS: Final = frozenset(
    {"fixed", "dirichlet", "traction", "contact", "traction_free"}
)
VALID_DIRICHLET_COMPONENTS: Final = frozenset({"x", "y", "z"})
_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_\-]{0,63}$")


@dataclass(frozen=True, slots=True)
class FaceAssignment3D:
    """One semantic boundary condition assigned to a 3D B-Rep face tag."""

    face_tag: str
    name: str
    kind: str = "traction_free"
    components: tuple[str, ...] = ()
    values_mm: tuple[float, ...] = ()
    traction_mpa: tuple[float, float, float] = (0.0, 0.0, 0.0)
    #: The load comes from a pin or bolt in a hole (see ``TractionBC3D.pin``).
    pin: bool = False

    def document(self) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "face_tag": self.face_tag,
            "name": self.name,
            "kind": self.kind,
            "components": list(self.components),
            "values_mm": [float(v) for v in self.values_mm],
            "traction_mpa": [float(v) for v in self.traction_mpa],
        }
        if self.pin:  # absent otherwise, so saved states keep their bytes
            doc["pin"] = True
        return doc

    @classmethod
    def from_document(cls, doc: Mapping[str, Any]) -> FaceAssignment3D:
        tr = doc.get("traction_mpa", [0.0, 0.0, 0.0])
        if not isinstance(tr, Sequence) or isinstance(tr, (str, bytes)) or len(tr) != 3:
            raise ValueError("traction_mpa must be a 3-element numeric vector")
        tr_t = (float(tr[0]), float(tr[1]), float(tr[2]))
        return cls(
            face_tag=str(doc["face_tag"]),
            name=str(doc["name"]),
            kind=str(doc["kind"]),
            components=tuple(str(c) for c in doc.get("components", ())),
            values_mm=tuple(float(v) for v in doc.get("values_mm", ())),
            traction_mpa=tr_t,
            pin=bool(doc.get("pin", False)),
        )


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def surface_face_groups(
    mesh: CanonicalMesh3D, kinds: Mapping[str, str] | None = None
) -> list[dict[str, Any]]:
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    tris = np.asarray(mesh.surface_triangles, dtype=np.int64)
    groups: list[dict[str, Any]] = []
    for tag in sorted(mesh.semantic_face_tags.keys()):
        tri_indices = list(mesh.semantic_face_tags[tag])
        area = 0.0
        centroid = np.zeros(3, dtype=np.float64)
        normal = np.zeros(3, dtype=np.float64)
        if tri_indices:
            sub = tris[tri_indices]
            p0 = nodes[sub[:, 0]]
            p1 = nodes[sub[:, 1]]
            p2 = nodes[sub[:, 2]]
            cross = np.cross(p1 - p0, p2 - p0)
            areas = 0.5 * np.linalg.norm(cross, axis=1)
            area = float(np.sum(areas))
            n_vec = np.sum(cross, axis=0)
            n_len = float(np.linalg.norm(n_vec))
            if n_len > 1.0e-15:
                normal = n_vec / n_len
            ctrs = (p0 + p1 + p2) / 3.0
            if area > 1.0e-12:
                centroid = np.sum(ctrs * areas[:, None], axis=0) / area
            else:
                centroid = np.mean(ctrs, axis=0)
        groups.append(
            {
                "face_tag": tag,
                "triangle_indices": [int(i) for i in tri_indices],
                "area_mm2": float(area),
                "centroid_mm": [
                    float(centroid[0]),
                    float(centroid[1]),
                    float(centroid[2]),
                ],
                "normal_mm": [float(normal[0]), float(normal[1]), float(normal[2])],
                "kind": str(kinds.get(tag, "unknown")) if kinds else "unknown",
            }
        )
    return groups


def validate_face_assignments_3d(
    face_tags: Sequence[str],
    assignments: Sequence[FaceAssignment3D],
) -> tuple[bool, tuple[str, ...]]:
    """Validate 3D B-Rep face BC assignments for FEM readiness."""
    errors: list[str] = []
    tag_set = set(face_tags)
    seen_tags: set[str] = set()
    has_essential = False
    has_load = False

    for a in assignments:
        if a.face_tag not in tag_set:
            errors.append(f"unknown 3D face_tag {a.face_tag!r}")
        if a.face_tag in seen_tags:
            errors.append(f"duplicate assignment for {a.face_tag!r}")
        seen_tags.add(a.face_tag)
        if not _NAME_RE.match(a.name):
            errors.append(f"invalid BC name {a.name!r}")
        if a.kind not in VALID_FACE_BC_KINDS:
            errors.append(f"unsupported BC kind {a.kind!r}")
        if a.kind == "fixed":
            has_essential = True
        elif a.kind == "dirichlet":
            has_essential = True
            if len(a.components) != len(a.values_mm) or not a.components:
                errors.append(
                    f"dirichlet BC {a.name!r} requires matching components/values"
                )
            elif any(c not in VALID_DIRICHLET_COMPONENTS for c in a.components):
                errors.append(
                    f"dirichlet BC {a.name!r} has unsupported components {a.components!r}; use 'x', 'y', 'z'"
                )
            elif len(set(a.components)) != len(a.components):
                errors.append(
                    f"dirichlet BC {a.name!r} has duplicate components {a.components!r}"
                )
            if any(not math.isfinite(v) for v in a.values_mm):
                errors.append(f"dirichlet BC {a.name!r} has non-finite values")
            if any(abs(v) > 0.0 for v in a.values_mm):
                has_load = True
        elif a.kind == "traction":
            if any(not math.isfinite(v) for v in a.traction_mpa):
                errors.append(f"traction BC {a.name!r} has non-finite traction")
            if any(abs(v) > 0.0 for v in a.traction_mpa):
                has_load = True

    missing = sorted(tag_set - seen_tags)
    if missing:
        errors.append(f"unassigned 3D faces: {', '.join(missing)}")
    if not has_essential:
        errors.append("assign at least one fixed or dirichlet support face")
    if not has_load:
        errors.append("assign at least one non-zero displacement or traction load face")
    return len(errors) == 0, tuple(errors)


class Workbench3DWorkspace:
    """Canonical file-backed workspace for 3D solid & assembly interactive studies."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.geometry_dir = self.root / "geometry_3d"
        self.results_dir = self.root / "results_3d"
        self.materials_dir = self.root / "materials"
        #: What the solver has been taught about this part.
        self.part_model_dir = self.root / "part_model_3d"
        self.part_answers_dir = self.root / "part_answers_3d"
        self.heating_map_dir = self.root / "heating_map_3d"
        self.design_judge_dir = self.root / "design_judge_3d"
        self.state_path = self.root / "state_3d.json"
        self.active_material_path = self.root / "active_material.json"
        self.preview_path = self.geometry_dir / "preview_3d.json"
        self.mesh_path = self.geometry_dir / "mesh_3d.json"

    @property
    def workspace_id(self) -> str:
        return _sha256_hex(str(self.root).encode("utf-8"))[:16]

    def _ensure_dirs(self) -> None:
        self.geometry_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.materials_dir.mkdir(parents=True, exist_ok=True)

    def save_active_material(
        self,
        material: Any,
        *,
        material_name: str | None = None,
        weights_filename: str = "active_pann.safetensors",
        admission_passed: bool | None = None,
        admission_sha256: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Persist and register a neural PANN as this workspace's active material."""
        from piginot.materials import export_material_artifact

        self._ensure_dirs()
        w_path = self.materials_dir / weights_filename
        ref = export_material_artifact(
            material,
            w_path,
            manifest_path=self.active_material_path,
            base_dir=self.root,
            material_name=material_name,
            admission_passed=admission_passed,
            admission_sha256=admission_sha256,
            metadata=metadata,
        )
        return ref.to_manifest_document()

    def load_active_material(self) -> tuple[MaterialSpec, dict[str, Any]] | None:
        """Load, verify, and register the workspace's active material artifact, if present."""
        if not self.active_material_path.is_file():
            return None
        from piginot.materials import load_material_artifact

        spec, ref = load_material_artifact(self.active_material_path)
        return spec, ref.to_manifest_document()

    def active_material_summary(self) -> dict[str, Any] | None:
        """Return the manifest summary of the workspace's active material without loading tensors."""
        if not self.active_material_path.is_file():
            return None
        from piginot.materials import MaterialArtifactRef

        doc = json.loads(self.active_material_path.read_text(encoding="utf-8"))
        ref = MaterialArtifactRef.from_document(doc)
        return ref.to_manifest_document()

    def resolve_material(
        self,
        *,
        material: MaterialSpec | None = None,
        material_artifact: Path | str | None = None,
        use_active_material: bool = True,
        youngs_modulus_mpa: float = 100.0,
        poisson_ratio: float = 0.30,
    ) -> tuple[MaterialSpec, dict[str, Any] | None]:
        """Resolve an explicit, artifact-backed, workspace-active, or Neo-Hookean material."""
        if material is not None:
            return material, None
        if material_artifact is not None:
            from piginot.materials import load_material_artifact

            spec, ref = load_material_artifact(material_artifact)
            return spec, ref.to_manifest_document()
        if use_active_material:
            active = self.load_active_material()
            if active is not None:
                return active
        nh = MaterialSpec(
            name="workbench-3d-nh",
            model="compressible_neo_hookean",
            properties={
                "elastic_modulus": Quantity(
                    float(youngs_modulus_mpa), Unit.MPA
                ).to_canonical(),
                "poisson_ratio": Quantity(
                    float(poisson_ratio), Unit.ONE
                ).to_canonical(),
            },
        )
        return nh, None

    def import_step_path(
        self,
        step_path: Path,
        *,
        mesh_size_mm: float = 4.0,
        element_type: CellType3D = CellType3D.TET10,
        unit: Unit = Unit.MM,
    ) -> dict[str, Any]:
        """Import a STEP or STL part, persist canonical mesh & preview, and initialize BCs.

        ``unit``: of an STL file, which does not say it.
        """
        src = Path(step_path)
        if not src.is_file():
            raise FileNotFoundError(f"3D CAD file not found: {src}")
        if src.suffix.lower() not in CAD_3D_SUFFIXES:
            raise ValueError(
                f"unsupported 3D CAD extension {src.suffix!r}; use .step, .stp or .stl"
            )
        self._ensure_dirs()
        target_step = self.geometry_dir / src.name
        if src.resolve() != target_step.resolve():
            target_step.write_bytes(src.read_bytes())

        imp = import_cad_3d(
            target_step,
            unit=unit,
            mesh_size_mm=mesh_size_mm,
            element_type=element_type,
        )
        mesh = imp.mesh
        face_groups = surface_face_groups(mesh, {f.name: f.kind for f in imp.faces})
        if imp.notes:  # filled from a skin: its faces were found, with what they are
            labels = {f.name: f.source_label for f in imp.faces if f.source_label}
            for group in face_groups:
                if label := labels.get(str(group["face_tag"])):
                    group["label"] = label
        bbox_faces = classify_faces_by_bbox(imp)

        # Persist mesh + preview
        mesh_doc = {
            "nodes": [[float(x), float(y), float(z)] for x, y, z in mesh.nodes],
            "cells": [[int(i) for i in c] for c in mesh.cells],
            "cell_type": mesh.cell_type.value,
            "surface_triangles": [
                [int(a), int(b), int(c)] for a, b, c in mesh.surface_triangles
            ],
            "semantic_face_tags": {
                k: [int(i) for i in v] for k, v in mesh.semantic_face_tags.items()
            },
            "unit": mesh.unit.value,
        }
        self.mesh_path.write_bytes(canonical_json_bytes(mesh_doc))
        preview = {
            "schema": VIEWER_3D_PREVIEW_SCHEMA,
            "geometry_id": mesh.mesh_id,
            "step_file": target_step.name,
            # A check meshes the part again from the file, with smaller elements in places.
            "mesh_size_mm": float(mesh_size_mm),
            "cell_type": mesh.cell_type.value,
            "node_count": len(mesh.nodes),
            "cell_count": len(mesh.cells),
            "nodes_mm": [[float(x), float(y), float(z)] for x, y, z in mesh.nodes],
            "triangles": [
                [int(a), int(b), int(c)] for a, b, c in mesh.surface_triangles
            ],
            "face_groups": face_groups,
            "bbox_classification": {k: list(v) for k, v in bbox_faces.items()},
            **({"notes": list(imp.notes)} if imp.notes else {}),
        }
        self.preview_path.write_bytes(canonical_json_bytes(preview))

        # Auto-seed sensible default face BCs (x_min fixed, x_max pulled +0.2 mm)
        x_min_set = set(bbox_faces.get("x_min", ()))
        x_max_set = set(bbox_faces.get("x_max", ()))
        defaults: list[FaceAssignment3D] = []
        for fg in face_groups:
            tag = str(fg["face_tag"])
            if tag in x_min_set:
                defaults.append(
                    FaceAssignment3D(
                        face_tag=tag,
                        name=f"fix_{tag}",
                        kind="fixed",
                        components=("x", "y", "z"),
                        values_mm=(0.0, 0.0, 0.0),
                    )
                )
            elif tag in x_max_set:
                defaults.append(
                    FaceAssignment3D(
                        face_tag=tag,
                        name=f"pull_{tag}",
                        kind="dirichlet",
                        components=("x",),
                        values_mm=(0.2,),
                    )
                )
            else:
                defaults.append(FaceAssignment3D(face_tag=tag, name=f"free_{tag}"))

        self._save_state(
            geometry_id=mesh.mesh_id,
            assignments=defaults,
            last_event_id=None,
            last_result=None,
        )
        return preview

    def import_canonical_mesh(
        self,
        mesh: CanonicalMesh3D,
        *,
        source: str,
        fixed_tags: tuple[str, ...] = (),
        driven: Mapping[str, tuple[str, float]] | None = None,
        kinds: Mapping[str, str] | None = None,
        extra_preview: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Persist a mesh built in FormaMech (not read from STEP) like an imported one.

        ``fixed_tags`` are clamped and ``driven`` maps a face tag to (component, displacement in
        mm); every other tagged face starts free. The 3D analyses then run on it unchanged.
        """
        self._ensure_dirs()
        face_groups = surface_face_groups(mesh, kinds)
        mesh_doc = {
            "nodes": [[float(x), float(y), float(z)] for x, y, z in mesh.nodes],
            "cells": [[int(i) for i in c] for c in mesh.cells],
            "cell_type": mesh.cell_type.value,
            "surface_triangles": [
                [int(a), int(b), int(c)] for a, b, c in mesh.surface_triangles
            ],
            "semantic_face_tags": {
                k: [int(i) for i in v] for k, v in mesh.semantic_face_tags.items()
            },
            "unit": mesh.unit.value,
        }
        self.mesh_path.write_bytes(canonical_json_bytes(mesh_doc))
        preview: dict[str, Any] = {
            "schema": VIEWER_3D_PREVIEW_SCHEMA,
            "geometry_id": mesh.mesh_id,
            "step_file": source,
            "cell_type": mesh.cell_type.value,
            "node_count": len(mesh.nodes),
            "cell_count": len(mesh.cells),
            "nodes_mm": [[float(x), float(y), float(z)] for x, y, z in mesh.nodes],
            "triangles": [
                [int(a), int(b), int(c)] for a, b, c in mesh.surface_triangles
            ],
            "face_groups": face_groups,
            "bbox_classification": {},
        }
        if extra_preview:
            preview.update(dict(extra_preview))
        self.preview_path.write_bytes(canonical_json_bytes(preview))
        driven = dict(driven or {})
        assignments: list[FaceAssignment3D] = []
        for fg in face_groups:
            tag = str(fg["face_tag"])
            if tag in fixed_tags:
                assignments.append(
                    FaceAssignment3D(
                        face_tag=tag,
                        name=f"fix_{tag}",
                        kind="fixed",
                        components=("x", "y", "z"),
                        values_mm=(0.0, 0.0, 0.0),
                    )
                )
            elif tag in driven:
                comp, value = driven[tag]
                assignments.append(
                    FaceAssignment3D(
                        face_tag=tag,
                        name=f"drive_{tag}",
                        kind="dirichlet",
                        components=(comp,),
                        values_mm=(float(value),),
                    )
                )
            else:
                assignments.append(FaceAssignment3D(face_tag=tag, name=f"free_{tag}"))
        self._save_state(
            geometry_id=mesh.mesh_id,
            assignments=assignments,
            last_event_id=None,
            last_result=None,
        )
        return preview

    def import_sample_box(
        self,
        *,
        lx: float = 20.0,
        ly: float = 8.0,
        lz: float = 8.0,
        mesh_size_mm: float = 5.0,
        element_type: CellType3D = CellType3D.TET10,
    ) -> dict[str, Any]:
        """Generate a built-in OpenCASCADE 3D box STEP and import it."""
        self._ensure_dirs()
        step_path = generate_3d_box_step(
            self.geometry_dir / "sample_box_3d.step",
            lx=lx,
            ly=ly,
            lz=lz,
        )
        return self.import_step_path(
            step_path, mesh_size_mm=mesh_size_mm, element_type=element_type
        )

    def step_file(self) -> Path | None:
        """The CAD file with the solid that the mesh was made from, if there is one."""
        preview = self.load_preview() or {}
        if preview.get("notes"):  # filled from a skin, which has no solid to change
            return None
        name = preview.get("step_file")
        # Only the name: a part built here states where it came from instead of a file.
        path = self.geometry_dir / Path(str(name or "")).name
        return (
            path
            if path.suffix.lower() in {".step", ".stp"} and path.is_file()
            else None
        )

    def load_preview(self) -> dict[str, Any] | None:
        if not self.preview_path.is_file():
            return None
        return dict(json.loads(self.preview_path.read_text(encoding="utf-8")))

    def workspace_summary(self) -> dict[str, Any]:
        """Return a unified workspace status including active material and SNAP cache."""
        preview = self.load_preview()
        return {
            "workspace_id": self.workspace_id,
            "root": str(self.root),
            "has_mesh": self.mesh_path.is_file(),
            "geometry_id": None if preview is None else preview.get("geometry_id"),
            "active_material": self.active_material_summary(),
            "has_snap_warm_cache": (self.results_dir / "latest_fem_3d.npz").is_file(),
        }

    def load_mesh(self) -> CanonicalMesh3D | None:
        if not self.mesh_path.is_file():
            return None
        doc = json.loads(self.mesh_path.read_text(encoding="utf-8"))
        return CanonicalMesh3D(
            nodes=tuple((float(p[0]), float(p[1]), float(p[2])) for p in doc["nodes"]),
            cells=tuple(tuple(int(i) for i in c) for c in doc["cells"]),
            cell_type=CellType3D(str(doc["cell_type"])),
            surface_triangles=tuple(
                (int(t[0]), int(t[1]), int(t[2])) for t in doc["surface_triangles"]
            ),
            semantic_face_tags={
                str(k): tuple(int(i) for i in v)
                for k, v in doc["semantic_face_tags"].items()
            },
            unit=Unit(str(doc.get("unit", "mm"))),
        )

    def load_state(self) -> dict[str, Any] | None:
        if not self.state_path.is_file():
            return None
        return dict(json.loads(self.state_path.read_text(encoding="utf-8")))

    def _save_state(
        self,
        *,
        geometry_id: str,
        assignments: Sequence[FaceAssignment3D],
        last_event_id: str | None,
        last_result: Mapping[str, Any] | None,
    ) -> str:
        assign_docs = [a.document() for a in assignments]
        rev = _sha256_hex(
            canonical_json_bytes(
                {"geometry_id": geometry_id, "assignments": assign_docs}
            )
        )[:16]
        state = {
            "geometry_id": geometry_id,
            "draft_revision": rev,
            "assignments": assign_docs,
            "last_event_id": last_event_id,
            "last_result": dict(last_result) if last_result is not None else None,
        }
        self.state_path.write_bytes(canonical_json_bytes(state))
        return rev

    def viewer_payload(
        self,
        *,
        result: Mapping[str, Any] | None = None,
        displacements_mm: Sequence[Sequence[float]] | None = None,
        fields: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Build the JSON payload consumed by ``frontend/viewer-3d``."""
        preview = self.load_preview()
        state = self.load_state()
        if preview is None or state is None:
            raise ValueError("3D workspace has no imported STEP geometry yet")
        assignments = [FaceAssignment3D.from_document(d) for d in state["assignments"]]
        face_tags = [str(fg["face_tag"]) for fg in preview["face_groups"]]
        _, readiness_errors = validate_face_assignments_3d(face_tags, assignments)
        payload: dict[str, Any] = {
            "workspace_id": self.workspace_id,
            "geometry_id": str(preview["geometry_id"]),
            "draft_revision": str(state["draft_revision"]),
            "nodes_mm": preview["nodes_mm"],
            "triangles": preview["triangles"],
            "face_groups": preview["face_groups"],
            "assignments": state["assignments"],
            "readiness_errors": list(readiness_errors),
            "last_apply": dict(result)
            if result is not None
            else state.get("last_result"),
        }
        if displacements_mm is not None:
            payload["displacements_mm"] = [
                [float(v[0]), float(v[1]), float(v[2])] for v in displacements_mm
            ]
        if fields is not None:
            payload["fields"] = {k: dict(v) for k, v in fields.items()}
        return payload

    def apply_face_event(self, event: Mapping[str, Any]) -> dict[str, Any]:
        """Apply a 3D face BC edit with optimistic-concurrency and deduplication guards."""
        preview = self.load_preview()
        state = self.load_state()
        if preview is None or state is None:
            return {
                "event_id": str(event.get("event_id", "")),
                "face_tag": str(event.get("face_tag", "")),
                "status": "invalid",
                "errors": {"form": "No 3D CAD geometry is imported."},
            }

        event_id = str(event.get("event_id", ""))
        face_tag = str(event.get("face_tag", ""))
        if (
            state.get("last_event_id") == event_id
            and state.get("last_result") is not None
        ):
            return dict(state["last_result"])

        if str(event.get("geometry_id", "")) != str(state["geometry_id"]) or str(
            event.get("draft_revision", "")
        ) != str(state["draft_revision"]):
            return {
                "event_id": event_id,
                "face_tag": face_tag,
                "status": "stale",
                "reload": True,
            }

        valid_tags = {str(fg["face_tag"]) for fg in preview["face_groups"]}
        raw_assign = event.get("assignment")
        if not isinstance(raw_assign, Mapping):
            return {
                "event_id": event_id,
                "face_tag": face_tag,
                "status": "invalid",
                "errors": {"assignment": "assignment object is required"},
            }
        errors: dict[str, str] = {}
        try:
            proposed = FaceAssignment3D.from_document(raw_assign)
        except (KeyError, TypeError, ValueError) as exc:
            return {
                "event_id": event_id,
                "face_tag": face_tag,
                "status": "invalid",
                "errors": {"assignment": str(exc)},
            }

        if proposed.face_tag not in valid_tags or proposed.face_tag != face_tag:
            errors["face_tag"] = f"unknown or mismatched face_tag {proposed.face_tag!r}"
        if not _NAME_RE.match(proposed.name):
            errors["name"] = f"invalid BC name {proposed.name!r}"
        if proposed.kind not in VALID_FACE_BC_KINDS:
            errors["kind"] = f"unsupported BC kind {proposed.kind!r}"
        if proposed.kind == "dirichlet":
            if (
                len(proposed.components) != len(proposed.values_mm)
                or not proposed.components
            ):
                errors["values_mm"] = (
                    "dirichlet requires matching components and values"
                )
            elif any(c not in VALID_DIRICHLET_COMPONENTS for c in proposed.components):
                errors["components"] = (
                    "dirichlet components must be chosen from 'x', 'y', 'z'"
                )
            elif len(set(proposed.components)) != len(proposed.components):
                errors["components"] = (
                    "dirichlet components must not contain duplicates"
                )
            elif any(not math.isfinite(v) for v in proposed.values_mm):
                errors["values_mm"] = "dirichlet values must be finite"
        if proposed.kind == "traction" and any(
            not math.isfinite(v) for v in proposed.traction_mpa
        ):
            errors["traction_mpa"] = "traction values must be finite"

        if errors:
            return {
                "event_id": event_id,
                "face_tag": face_tag,
                "status": "invalid",
                "errors": errors,
            }

        updated: list[FaceAssignment3D] = []
        for item in state["assignments"]:
            cur = FaceAssignment3D.from_document(item)
            updated.append(proposed if cur.face_tag == proposed.face_tag else cur)

        geom_id = str(state["geometry_id"])
        new_rev = _sha256_hex(
            canonical_json_bytes(
                {
                    "geometry_id": geom_id,
                    "assignments": [a.document() for a in updated],
                }
            )
        )[:16]
        ack = {
            "event_id": event_id,
            "face_tag": face_tag,
            "status": "accepted",
            "draft_revision": new_rev,
        }
        self._save_state(
            geometry_id=geom_id,
            assignments=updated,
            last_event_id=event_id,
            last_result=ack,
        )
        return ack

    def boundary_conditions(
        self,
    ) -> tuple[tuple[DirichletBC3D, ...], tuple[TractionBC3D, ...]]:
        """The persisted face assignments as solver boundary conditions.

        Raises ``ValueError`` when the setup is incomplete (an unassigned face, no
        support, no load) or asks for contact, which the preview solver does not run.
        """
        mesh = self.load_mesh()
        state = self.load_state()
        if mesh is None or state is None:
            raise ValueError("3D workspace has no imported geometry/state to solve")
        assignments = [FaceAssignment3D.from_document(d) for d in state["assignments"]]
        ok, errs = validate_face_assignments_3d(
            list(mesh.semantic_face_tags.keys()), assignments
        )
        if not ok:
            raise ValueError("3D boundary setup incomplete: " + "; ".join(errs))

        contact_faces = [a.face_tag for a in assignments if a.kind == "contact"]
        if contact_faces:
            raise ValueError(
                "3D preview FEM does not solve contact constraints "
                f"(contact faces: {', '.join(contact_faces)}); use ContactSpec3D "
                "or change those faces to fixed, dirichlet, traction, or traction_free"
            )

        dirichlet_bcs: list[DirichletBC3D] = []
        traction_bcs: list[TractionBC3D] = []
        for a in assignments:
            if a.kind == "fixed":
                dirichlet_bcs.append(
                    DirichletBC3D(
                        name=a.name,
                        face_tags=(a.face_tag,),
                        components=("x", "y", "z"),
                        values_mm=(0.0, 0.0, 0.0),
                    )
                )
            elif a.kind == "dirichlet":
                dirichlet_bcs.append(
                    DirichletBC3D(
                        name=a.name,
                        face_tags=(a.face_tag,),
                        components=a.components,
                        values_mm=a.values_mm,
                    )
                )
            elif a.kind == "traction":
                traction_bcs.append(
                    TractionBC3D(
                        name=a.name,
                        face_tags=(a.face_tag,),
                        traction_mpa=a.traction_mpa,
                        pin=a.pin,
                    )
                )
        return tuple(dirichlet_bcs), tuple(traction_bcs)

    def solve_preview_fem(
        self,
        *,
        youngs_modulus_mpa: float = 100.0,
        poisson_ratio: float = 0.30,
        load_steps: int = 2,
        linear_solver: LinearSolverConfig | None = None,
        material: MaterialSpec | None = None,
        material_artifact: Path | str | None = None,
        use_active_material: bool = True,
        snap_mode: str = "auto",
        snap_proposer: Any | None = None,
        solver_tolerance: float | None = None,
        part_model: PartModel3D | None = None,
    ) -> FemResult3D:
        """Run an authoritative 3D ``TorchFemBackend3D`` solve from persisted face BCs.

        With ``part_model`` the solve starts from its prediction, or from the last solution
        if that is closer. SNAP is then left out, unless ``snap_mode`` is ``"on"``.
        """
        dirichlet_bcs, traction_bcs = self.boundary_conditions()
        mesh = self.load_mesh()
        if mesh is None:
            raise ValueError("3D workspace has no imported geometry/state to solve")

        mat, _ = self.resolve_material(
            material=material,
            material_artifact=material_artifact,
            use_active_material=use_active_material,
            youngs_modulus_mpa=youngs_modulus_mpa,
            poisson_ratio=poisson_ratio,
        )
        req = FemRequest3D(
            request_id=f"wb3d-{self.workspace_id}",
            mesh=mesh,
            material=mat,
            dirichlet_bcs=dirichlet_bcs,
            traction_bcs=traction_bcs,
            load_steps=load_steps,
            linear_solver=linear_solver,
            solver_tolerance=1.0e-9 if solver_tolerance is None else solver_tolerance,
        )
        if part_model is not None and snap_proposer is None and snap_mode != "on":
            from piginot.serving.trained_start_3d import TrainedStartSolver

            return TrainedStartSolver(TorchFemBackend3D(), part_model).solve(
                req,
                initial_displacement=(
                    self._last_solution(mesh) if snap_mode == "auto" else None
                ),
            )
        proposer = snap_proposer
        if proposer is None and snap_mode != "off":
            prev_u = self._last_solution(mesh)
            if prev_u is not None:
                from piginot.serving.snap import OperatorTargetProposer

                u_flat = prev_u.reshape(-1)

                def _warm_target(lf: float) -> Any:
                    return float(lf) * u_flat

                proposer = OperatorTargetProposer(
                    target=_warm_target,
                    proposer_id="workbench-3d-warm-cache",
                )

        snap_cfg = None
        if snap_mode != "off":
            from piginot.serving.snap import resolve_snap_config

            snap_cfg = resolve_snap_config(
                snap_mode,
                has_proposer=proposer is not None,
            )
        backend = TorchFemBackend3D()
        res = backend.solve(
            req,
            snap_proposer=proposer,
            snap_config=snap_cfg,
        )
        if not res.converged and snap_cfg is not None and snap_proposer is None:
            # The warm cache is whatever the previous solve left behind, possibly for
            # other loads or another material. It may only make a solve faster, never
            # decide whether the same inputs converge, so a failed warm-started solve
            # is repeated cold with plain Newton before it is reported.
            return backend.solve(req)
        return res

    def _last_solution(self, mesh: CanonicalMesh3D) -> NDArray[np.float64] | None:
        """Displacements of the last solve, when they are of this mesh."""
        path = self.results_dir / "latest_fem_3d.npz"
        if not path.is_file():
            return None
        try:
            with np.load(path) as data:
                moved = np.asarray(data["nodal_displacement"], dtype=np.float64)
        except (OSError, ValueError, KeyError, zipfile.BadZipFile):
            # An unreadable file only costs the head start.
            return None
        # An all-zero field is the placeholder of a solve that did not converge (written
        # before such solves stopped saving fields); there is nothing to start from in it.
        if (
            moved.shape != (len(mesh.nodes), 3)
            or not np.all(np.isfinite(moved))
            or not np.any(moved)
        ):
            return None
        return moved


__all__ = (
    "VALID_FACE_BC_KINDS",
    "VIEWER_3D_PREVIEW_SCHEMA",
    "FaceAssignment3D",
    "Workbench3DWorkspace",
    "validate_face_assignments_3d",
)
