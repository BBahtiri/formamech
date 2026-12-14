"""OpenUSD (``.usda``) export of a solved 3D result (hand-off to Omniverse, Isaac Sim, Blender, usdview).

The writer emits the ASCII flavour of USD directly, so it needs no ``pxr`` runtime and no extra
dependency. The layer carries the part surface as one ``Mesh`` prim:

* ``points`` are time samples when a displacement field is given (frame 0 is the undeformed
  shape, frame 1 the deformed shape, scaled by ``displacement_scale``);
* the scalar field (for example von Mises stress) is a per-vertex primvar and also drives
  ``displayColor``, so the result is coloured in any USD viewer;
* the displacement is a per-vertex ``vector3f`` primvar;
* the layer records the unit (``metersPerUnit``), the up axis, and a provenance block
  (``customLayerData``) with the hashes and the scope of the numbers.

The exporter does not read a USD file back and does not write physics schemas (rigid bodies,
joints, deformable bodies): it is a visualisation and hand-off format for results, in the same
role as the glTF and VTU exporters.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from piginot.export.vtu_export import _scalar_to_viridis_rgb
from piginot.geometry.mesh3d import CanonicalMesh3D

FloatArray = NDArray[np.float64]
USD_EXPORT_SCHEMA: Final = "formamech.usd-export-v1"
_IDENT = re.compile(r"[^A-Za-z0-9_]")
_MAX_DOC_CHARS = 400


def _ident(name: str, fallback: str) -> str:
    """Return a valid USD identifier (``[A-Za-z_][A-Za-z0-9_]*``)."""
    cleaned = _IDENT.sub("_", str(name).strip())
    if not cleaned:
        return fallback
    return cleaned if not cleaned[0].isdigit() else f"_{cleaned}"


def _text(value: object) -> str:
    """Quote ``value`` as a USD string: printable ASCII only, backslash and quote escaped."""
    raw = "".join(ch if 32 <= ord(ch) < 127 else "?" for ch in str(value))
    raw = raw[:_MAX_DOC_CHARS]
    return '"' + raw.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _num(value: float) -> str:
    return f"{float(value):.9g}"


def _vec3_list(values: NDArray[Any]) -> str:
    rows = np.asarray(values, dtype=np.float64).reshape(-1, 3)
    return (
        "[" + ", ".join(f"({_num(a)}, {_num(b)}, {_num(c)})" for a, b, c in rows) + "]"
    )


def _float_list(values: NDArray[Any]) -> str:
    return "[" + ", ".join(_num(v) for v in np.asarray(values).reshape(-1)) + "]"


def _int_list(values: NDArray[Any]) -> str:
    return "[" + ", ".join(str(int(v)) for v in np.asarray(values).reshape(-1)) + "]"


def _layer_data(provenance: Mapping[str, object]) -> list[str]:
    lines: list[str] = []
    for key in sorted(provenance):
        value = provenance[key]
        name = _ident(key, "field")
        if isinstance(value, bool):
            lines.append(
                f"        string {name} = {_text('true' if value else 'false')}"
            )
        elif isinstance(value, int):
            lines.append(f"        int {name} = {int(value)}")
        elif isinstance(value, float):
            lines.append(f"        double {name} = {_num(value)}")
        else:
            lines.append(f"        string {name} = {_text(value)}")
    return lines


def export_deformed_usd(
    mesh: CanonicalMesh3D,
    output_path: Path | str,
    *,
    displacement: FloatArray | None = None,
    scalar_field: FloatArray | None = None,
    scalar_name: str = "von_mises_mpa",
    displacement_name: str = "displacement_mm",
    displacement_scale: float = 1.0,
    length_unit_m: float = 1.0e-3,
    part_name: str = "part",
    provenance: Mapping[str, object] | None = None,
) -> dict[str, Any]:
    """Write the surface of ``mesh`` (and optional solved fields) as an OpenUSD ``.usda`` layer.

    ``length_unit_m`` is the size of one mesh length unit in metres (FormaMech meshes are in
    millimetres, hence the default ``0.001``). Returns an auditable record with the file hash.
    """
    if not (length_unit_m > 0.0) or not np.isfinite(length_unit_m):
        raise ValueError("length_unit_m must be positive and finite")
    if not (displacement_scale > 0.0) or not np.isfinite(displacement_scale):
        raise ValueError("displacement_scale must be positive and finite")
    dest = Path(output_path).resolve()
    if dest.suffix.lower() != ".usda":
        raise ValueError("only the ASCII .usda flavour is written; use a .usda path")
    dest.parent.mkdir(parents=True, exist_ok=True)

    rest = np.asarray(mesh.nodes, dtype=np.float64)
    n_vertices = int(rest.shape[0])
    tris = np.asarray(mesh.surface_triangles, dtype=np.int64).reshape(-1, 3)
    if tris.size == 0:
        raise ValueError("the mesh has no surface triangles to export")
    if int(tris.max()) >= n_vertices or int(tris.min()) < 0:
        raise ValueError("surface triangles reference vertices outside the mesh")

    disp: FloatArray | None = None
    if displacement is not None:
        disp = np.asarray(displacement, dtype=np.float64)
        if disp.shape != rest.shape:
            raise ValueError(
                f"displacement has shape {disp.shape}, expected {rest.shape}"
            )
    field: FloatArray | None = None
    if scalar_field is not None:
        field = np.asarray(scalar_field, dtype=np.float64).reshape(-1)
        if field.shape[0] != n_vertices:
            raise ValueError(
                f"scalar field has {field.shape[0]} values, expected {n_vertices}"
            )
    for label, arr in (
        ("nodes", rest),
        ("displacement", disp),
        ("scalar field", field),
    ):
        if arr is not None and not np.all(np.isfinite(arr)):
            raise ValueError(f"{label} contains non-finite values")

    deformed = rest if disp is None else rest + float(displacement_scale) * disp
    frames = [rest] if disp is None else [rest, deformed]
    extent_pts = np.concatenate(frames, axis=0)
    lo = extent_pts.min(axis=0)
    hi = extent_pts.max(axis=0)

    prim = _ident(part_name, "part")
    sname = _ident(scalar_name, "scalar")
    dname = _ident(displacement_name, "displacement")

    meta: dict[str, object] = {
        "producer": "FormaMech",
        "schema": USD_EXPORT_SCHEMA,
        "meshLengthUnitMetres": float(length_unit_m),
        "displacementScale": float(displacement_scale),
        "frame0": "undeformed" if disp is not None else "as_meshed",
        "frame1": "deformed" if disp is not None else "none",
    }
    if provenance:
        meta.update({str(k): v for k, v in provenance.items()})

    out: list[str] = ["#usda 1.0", "("]
    out.append("    customLayerData = {")
    out.extend(_layer_data(meta))
    out.append("    }")
    out.append('    defaultPrim = "FormaMech"')
    out.append(
        f"    doc = {_text('FormaMech result surface. Values are the numerical output of the discrete model, not a validation.')}"
    )
    out.append(f"    endTimeCode = {1 if disp is not None else 0}")
    out.append(f"    metersPerUnit = {_num(length_unit_m)}")
    out.append("    startTimeCode = 0")
    out.append("    timeCodesPerSecond = 24")
    out.append('    upAxis = "Z"')
    out.append(")")
    out.append("")
    out.append('def Xform "FormaMech" (')
    out.append('    kind = "component"')
    out.append(")")
    out.append("{")
    out.append(f'    def Mesh "{prim}"')
    out.append("    {")
    out.append("        uniform bool doubleSided = 1")
    out.append(
        f"        float3[] extent = [{_vec3_list(lo)[1:-1]}, {_vec3_list(hi)[1:-1]}]"
    )
    out.append(f"        int[] faceVertexCounts = {_int_list(np.full(len(tris), 3))}")
    out.append(f"        int[] faceVertexIndices = {_int_list(tris)}")
    if disp is None:
        out.append(f"        point3f[] points = {_vec3_list(rest)}")
    else:
        out.append("        point3f[] points.timeSamples = {")
        out.append(f"            0: {_vec3_list(rest)},")
        out.append(f"            1: {_vec3_list(deformed)},")
        out.append("        }")
    colors = (
        _scalar_to_viridis_rgb(field)
        if field is not None
        else np.full((n_vertices, 3), 0.65, dtype=np.float32)
    )
    out.append(f"        color3f[] primvars:displayColor = {_vec3_list(colors)} (")
    out.append('            interpolation = "vertex"')
    out.append("        )")
    if field is not None:
        out.append(f"        float[] primvars:{sname} = {_float_list(field)} (")
        out.append('            interpolation = "vertex"')
        out.append("        )")
    if disp is not None:
        out.append(f"        vector3f[] primvars:{dname} = {_vec3_list(disp)} (")
        out.append('            interpolation = "vertex"')
        out.append("        )")
    out.append('        uniform token subdivisionScheme = "none"')
    out.append("    }")
    out.append("}")
    out.append("")

    data = "\n".join(out).encode("ascii")
    dest.write_bytes(data)
    return {
        "schema": USD_EXPORT_SCHEMA,
        "output_path": str(dest),
        "file_sha256": hashlib.sha256(data).hexdigest(),
        "vertex_count": n_vertices,
        "triangle_count": int(len(tris)),
        "frame_count": 1 if disp is None else 2,
        "scalar_field": sname if field is not None else None,
        "has_displacement": disp is not None,
        "meters_per_unit": float(length_unit_m),
        "byte_length": len(data),
    }


__all__ = ("USD_EXPORT_SCHEMA", "export_deformed_usd")
