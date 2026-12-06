"""Apache-2.0 ``build123d`` / dynamically linked LGPL-2.1 ``OCP`` CAD kernel (W0.3, ADR-201).

Implements :class:`~piginot.cad.kernel_protocol.CadKernelProtocol` as the
primary GPL-free B-Rep STEP inspection and primitive synthesis backend under
the optional ``formamech[cad-occ]`` extra, alongside an explicit opt-in
``GmshOccOptInKernel`` wrapper for ``[cad-gpl]`` environments.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
from pathlib import Path
from typing import Any, Literal

from piginot.cad._errors import CadImportError
from piginot.cad.kernel_protocol import (
    BRepFaceDescriptor,
    BRepSolidInspection,
    CadKernelProtocol,
    IsolationMode,
)


def is_build123d_available() -> bool:
    """Return True when optional Apache-2.0 ``build123d`` is importable."""
    return importlib.util.find_spec("build123d") is not None


def is_ocp_available() -> bool:
    """Return True when optional dynamically linked LGPL-2.1 ``OCP`` is importable."""
    return importlib.util.find_spec("OCP") is not None


def is_in_process_gmsh_available() -> bool:
    """Return True when opt-in GPLv2+ Python ``gmsh`` is importable."""
    return importlib.util.find_spec("gmsh") is not None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_surface_kind(raw_kind: str) -> str:
    key = raw_kind.strip().lower()
    if "plane" in key:
        return "planar"
    if "cylind" in key:
        return "cylindrical"
    if "cone" in key or "conic" in key:
        return "conical"
    if "sphere" in key or "spheric" in key:
        return "spherical"
    if "torus" in key or "toroid" in key:
        return "toroidal"
    if "bspline" in key or "nurbs" in key or "bezier" in key:
        return "bspline"
    return "other"


def _vec3(obj: Any) -> tuple[float, float, float]:
    if hasattr(obj, "X") and hasattr(obj, "Y") and hasattr(obj, "Z"):
        x_val = obj.X() if callable(obj.X) else obj.X
        y_val = obj.Y() if callable(obj.Y) else obj.Y
        z_val = obj.Z() if callable(obj.Z) else obj.Z
        return (float(x_val), float(y_val), float(z_val))
    seq = tuple(obj)
    return (float(seq[0]), float(seq[1]), float(seq[2]))


class Build123dOcpKernel:
    """Primary B-Rep CAD kernel powered by Apache-2.0 ``build123d`` + LGPL-2.1 ``OCP``."""

    @property
    def kernel_id(self) -> str:
        return "build123d-ocp"

    @property
    def license_spdx(self) -> str:
        return "Apache-2.0 AND LGPL-2.1-only"

    @property
    def isolation_mode(self) -> IsolationMode:
        return "in_process_lgpl_dynamic"

    @staticmethod
    def _import_build123d() -> Any:
        try:
            return importlib.import_module("build123d")
        except (ImportError, OSError) as exc:
            raise CadImportError(
                "dependency",
                "Build123dOcpKernel requires optional `pip install formamech[cad-occ]` "
                "(Apache-2.0 build123d + dynamically linked LGPL-2.1 cadquery-ocp).",
            ) from exc

    def export_primitive_step(
        self,
        template: str,
        output_step: Path,
        *,
        parameters: dict[str, float] | None = None,
    ) -> Path:
        """Synthesize a canonical 3D STEP solid (``box``, ``l-bracket``, ``mounting-lug``)."""
        b3d = self._import_build123d()
        dest = Path(output_step).resolve()
        dest.parent.mkdir(parents=True, exist_ok=True)
        p = {} if parameters is None else dict(parameters)
        align_min = (b3d.Align.MIN, b3d.Align.MIN, b3d.Align.MIN)

        if template == "box":
            lx = float(p.get("lx", 20.0))
            ly = float(p.get("ly", 10.0))
            lz = float(p.get("lz", 10.0))
            part = b3d.Box(lx, ly, lz, align=align_min)
        elif template == "l-bracket":
            arm_x = float(p.get("arm_x", 36.0))
            arm_y = float(p.get("arm_y", 28.0))
            thickness = float(p.get("thickness", 10.0))
            depth = float(p.get("depth", 12.0))
            hole_radius = float(p.get("hole_radius", 3.2))
            v_arm = b3d.Box(thickness, arm_y, depth, align=align_min)
            h_arm = b3d.Box(arm_x, thickness, depth, align=align_min)
            fused = v_arm + h_arm
            bore_x = thickness + 0.55 * (arm_x - thickness)
            bore_z = 0.5 * depth
            cyl = (
                b3d.Pos(bore_x, 0.5 * thickness, bore_z)
                * b3d.Rot(90.0, 0.0, 0.0)
                * b3d.Cylinder(hole_radius, thickness + 2.0)
            )
            part = fused - cyl
        elif template == "mounting-lug":
            base_lx = float(p.get("base_lx", 42.0))
            base_ly = float(p.get("base_ly", 22.0))
            base_lz = float(p.get("base_lz", 7.0))
            boss_height = float(p.get("boss_height", 16.0))
            boss_radius = float(p.get("boss_radius", 9.0))
            boss_thickness = float(p.get("boss_thickness", 10.0))
            bore_radius = float(p.get("bore_radius", 4.5))
            bolt_radius = float(p.get("bolt_radius", 2.4))
            cx = 0.5 * base_lx
            cy = 0.5 * base_ly
            base = b3d.Box(base_lx, base_ly, base_lz, align=align_min)
            neck = b3d.Pos(
                cx - boss_radius, cy - 0.5 * boss_thickness, base_lz
            ) * b3d.Box(
                2.0 * boss_radius,
                boss_thickness,
                boss_height - boss_radius,
                align=align_min,
            )
            crown_z = base_lz + boss_height - boss_radius
            crown = (
                b3d.Pos(cx, cy, crown_z)
                * b3d.Rot(90.0, 0.0, 0.0)
                * b3d.Cylinder(boss_radius, boss_thickness)
            )
            fused = base + neck + crown
            bore = (
                b3d.Pos(cx, cy, crown_z)
                * b3d.Rot(90.0, 0.0, 0.0)
                * b3d.Cylinder(bore_radius, 2.0 * boss_thickness)
            )
            bolt_offset = 0.5 * base_lx - 5.5
            bolt_l = b3d.Pos(cx - bolt_offset, cy, 0.5 * base_lz) * b3d.Cylinder(
                bolt_radius, base_lz + 2.0
            )
            bolt_r = b3d.Pos(cx + bolt_offset, cy, 0.5 * base_lz) * b3d.Cylinder(
                bolt_radius, base_lz + 2.0
            )
            part = fused - bore - bolt_l - bolt_r
        else:
            raise CadImportError(
                "template",
                f"unsupported 3D STEP template {template!r}; expected box, l-bracket, or mounting-lug",
            )

        b3d.export_step(part, str(dest))
        return dest

    def inspect_step_solid(self, step_path: Path) -> BRepSolidInspection:
        """Inspect an ISO 10303-21 STEP solid via ``build123d`` / ``OCP`` without meshing."""
        path = Path(step_path)
        if path.is_symlink() or not path.is_file():
            raise CadImportError("source", f"STEP file not found: {path}")
        if path.suffix.lower() not in (".step", ".stp"):
            raise CadImportError("format", "STEP inspection supports .step/.stp only")

        b3d = self._import_build123d()
        shape = b3d.import_step(str(path))
        solids = list(shape.solids()) if hasattr(shape, "solids") else [shape]
        faces_raw = list(shape.faces()) if hasattr(shape, "faces") else []
        edges_raw = list(shape.edges()) if hasattr(shape, "edges") else []
        verts_raw = list(shape.vertices()) if hasattr(shape, "vertices") else []

        bb = shape.bounding_box()
        bbox_min = _vec3(bb.min)
        bbox_max = _vec3(bb.max)
        com = (
            _vec3(shape.center())
            if hasattr(shape, "center")
            else (
                0.5 * (bbox_min[0] + bbox_max[0]),
                0.5 * (bbox_min[1] + bbox_max[1]),
                0.5 * (bbox_min[2] + bbox_max[2]),
            )
        )
        is_valid = bool(shape.is_valid()) if hasattr(shape, "is_valid") else True

        face_descs: list[BRepFaceDescriptor] = []
        for idx, face in enumerate(faces_raw, start=1):
            raw_geom = (
                str(face.geom_type())
                if hasattr(face, "geom_type") and callable(face.geom_type)
                else str(getattr(face, "geom_type", "other"))
            )
            f_bb = face.bounding_box()
            f_center = _vec3(face.center())
            if hasattr(face, "normal_at"):
                f_norm = _vec3(face.normal_at())
            else:
                f_norm = (0.0, 0.0, 1.0)
            f_area = float(face.area) if hasattr(face, "area") else 0.0
            f_label = str(getattr(face, "label", "") or f"face-{idx:04d}")
            face_descs.append(
                BRepFaceDescriptor(
                    face_index=idx,
                    surface_kind=_normalize_surface_kind(raw_geom),
                    area_mm2=f_area,
                    centroid_mm=f_center,
                    normal_mm=f_norm,
                    bbox_min_mm=_vec3(f_bb.min),
                    bbox_max_mm=_vec3(f_bb.max),
                    label=f_label,
                )
            )

        return BRepSolidInspection(
            kernel_id=self.kernel_id,
            license_spdx=self.license_spdx,
            isolation_mode=self.isolation_mode,
            step_path=str(path),
            step_sha256=_sha256_file(path),
            solid_count=len(solids),
            face_count=len(face_descs),
            edge_count=len(edges_raw),
            vertex_count=len(verts_raw),
            volume_mm3=float(shape.volume),
            surface_area_mm2=float(shape.area),
            center_of_mass_mm=com,
            bbox_min_mm=bbox_min,
            bbox_max_mm=bbox_max,
            is_valid_manifold=is_valid,
            faces=tuple(face_descs),
        )


class GmshOccOptInKernel:
    """Explicit opt-in GPLv2+ ``gmsh.model.occ`` fallback kernel (``[cad-gpl]``)."""

    @property
    def kernel_id(self) -> str:
        return "gmsh-occ-opt-in"

    @property
    def license_spdx(self) -> str:
        return "GPL-2.0-or-later"

    @property
    def isolation_mode(self) -> IsolationMode:
        return "in_process_gpl_opt_in"

    @staticmethod
    def _gmsh() -> Any:
        try:
            return importlib.import_module("gmsh")
        except (ImportError, OSError) as exc:
            raise CadImportError(
                "dependency",
                "GmshOccOptInKernel requires explicit opt-in `pip install formamech[cad-gpl]`.",
            ) from exc

    def export_primitive_step(
        self,
        template: str,
        output_step: Path,
        *,
        parameters: dict[str, float] | None = None,
    ) -> Path:
        from piginot.cad.importing_3d import (
            _generate_3d_box_step_gmsh,
            _generate_3d_l_bracket_step_gmsh,
            _generate_3d_mounting_lug_step_gmsh,
        )

        p = {} if parameters is None else dict(parameters)
        if template == "box":
            return _generate_3d_box_step_gmsh(output_step, **p)
        if template == "l-bracket":
            return _generate_3d_l_bracket_step_gmsh(output_step, **p)
        if template == "mounting-lug":
            return _generate_3d_mounting_lug_step_gmsh(output_step, **p)
        raise CadImportError(
            "template",
            f"unsupported 3D STEP template {template!r}; expected box, l-bracket, or mounting-lug",
        )

    def inspect_step_solid(self, step_path: Path) -> BRepSolidInspection:
        """Inspect a STEP solid via ``gmsh.model.occ`` without volumetric meshing."""
        path = Path(step_path)
        if path.is_symlink() or not path.is_file():
            raise CadImportError("source", f"STEP file not found: {path}")
        if path.suffix.lower() not in (".step", ".stp"):
            raise CadImportError("format", "STEP inspection supports .step/.stp only")

        gmsh = self._gmsh()
        gmsh.initialize([], readConfigFiles=False, interruptible=False)
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.option.setString("Geometry.OCCTargetUnit", "MM")
            gmsh.model.add("formamech-step-inspect")
            gmsh.model.occ.importShapes(str(path), highestDimOnly=False, format="step")
            gmsh.model.occ.synchronize()

            solids = gmsh.model.getEntities(3)
            faces = gmsh.model.getEntities(2)
            edges = gmsh.model.getEntities(1)
            verts = gmsh.model.getEntities(0)

            vol_total = 0.0
            com_acc = [0.0, 0.0, 0.0]
            for dim, tag in solids:
                mass = float(gmsh.model.occ.getMass(dim, tag))
                cx, cy, cz = gmsh.model.occ.getCenterOfMass(dim, tag)
                vol_total += mass
                com_acc[0] += mass * float(cx)
                com_acc[1] += mass * float(cy)
                com_acc[2] += mass * float(cz)
            if vol_total > 0.0:
                com = (
                    com_acc[0] / vol_total,
                    com_acc[1] / vol_total,
                    com_acc[2] / vol_total,
                )
            else:
                com = (0.0, 0.0, 0.0)

            xmin, ymin, zmin, xmax, ymax, zmax = gmsh.model.getBoundingBox(-1, -1)
            area_total = 0.0
            face_descs: list[BRepFaceDescriptor] = []
            for idx, (_, tag) in enumerate(sorted(faces), start=1):
                area = float(gmsh.model.occ.getMass(2, tag))
                area_total += area
                fcx, fcy, fcz = gmsh.model.occ.getCenterOfMass(2, tag)
                fx0, fy0, fz0, fx1, fy1, fz1 = gmsh.model.getBoundingBox(2, tag)
                raw_kind = str(gmsh.model.getType(2, tag))
                raw_name = str(gmsh.model.getEntityName(2, tag) or f"face-{idx:04d}")
                try:
                    u0, v0 = gmsh.model.getParametrization(2, tag, [fcx, fcy, fcz])
                    nx, ny, nz = gmsh.model.getNormal(tag, [u0, v0])
                    normal = (float(nx), float(ny), float(nz))
                except Exception:  # noqa: BLE001
                    normal = (0.0, 0.0, 1.0)
                face_descs.append(
                    BRepFaceDescriptor(
                        face_index=idx,
                        surface_kind=_normalize_surface_kind(raw_kind),
                        area_mm2=area,
                        centroid_mm=(float(fcx), float(fcy), float(fcz)),
                        normal_mm=normal,
                        bbox_min_mm=(float(fx0), float(fy0), float(fz0)),
                        bbox_max_mm=(float(fx1), float(fy1), float(fz1)),
                        label=raw_name,
                    )
                )

            return BRepSolidInspection(
                kernel_id=self.kernel_id,
                license_spdx=self.license_spdx,
                isolation_mode=self.isolation_mode,
                step_path=str(path),
                step_sha256=_sha256_file(path),
                solid_count=len(solids),
                face_count=len(face_descs),
                edge_count=len(edges),
                vertex_count=len(verts),
                volume_mm3=vol_total,
                surface_area_mm2=area_total,
                center_of_mass_mm=com,
                bbox_min_mm=(float(xmin), float(ymin), float(zmin)),
                bbox_max_mm=(float(xmax), float(ymax), float(zmax)),
                is_valid_manifold=len(solids) >= 1 and len(face_descs) >= 4,
                faces=tuple(face_descs),
            )
        finally:
            gmsh.finalize()


def resolve_cad_kernel(
    *,
    prefer: Literal["auto", "build123d-ocp", "gmsh-occ-opt-in"] = "auto",
    allow_gpl_fallback: bool = True,
) -> CadKernelProtocol:
    """Resolve the active B-Rep CAD kernel preferring GPL-free ``[cad-occ]``."""
    if prefer == "build123d-ocp":
        if not is_build123d_available():
            raise CadImportError(
                "dependency",
                "Requested 'build123d-ocp' kernel is not installed; run `pip install formamech[cad-occ]`.",
            )
        return Build123dOcpKernel()
    if prefer == "gmsh-occ-opt-in":
        if not is_in_process_gmsh_available():
            raise CadImportError(
                "dependency",
                "Requested 'gmsh-occ-opt-in' kernel is not installed; run `pip install formamech[cad-gpl]`.",
            )
        return GmshOccOptInKernel()

    if is_build123d_available():
        return Build123dOcpKernel()
    if allow_gpl_fallback and is_in_process_gmsh_available():
        return GmshOccOptInKernel()
    raise CadImportError(
        "dependency",
        "No B-Rep CAD kernel available. Install `pip install formamech[cad-occ]` "
        "(Apache-2.0 build123d + LGPL-2.1 OCP) or opt-in `pip install formamech[cad-gpl]`.",
    )


__all__ = (
    "Build123dOcpKernel",
    "GmshOccOptInKernel",
    "is_build123d_available",
    "is_in_process_gmsh_available",
    "is_ocp_available",
    "resolve_cad_kernel",
)
