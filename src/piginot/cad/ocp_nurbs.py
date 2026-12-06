"""Optional ``[cad-occ]`` OCP / build123d untrimmed NURBS patch extractor (W2.1).

Extracts exact rational tensor-product B-spline patches directly from STEP B-Rep
faces via ``OCP`` (OpenCASCADE ``GeomConvert.SurfaceToBSplineSurface``) when
installed, and falls back transparently to :func:`inspect_step_solid` + analytic
CRG patch lifting when running in pure-MIT or headless environments without OCP.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from piginot.cad.crg import (
    CanonicalRegionGraph,
    NurbsPatchSurface,
    build_crg_from_brep_inspection,
)
from piginot.cad.ocp_kernel import is_ocp_available, resolve_cad_kernel


def _extract_ocp_patches_and_adjacency(
    step_path: Path,
) -> tuple[dict[str, NurbsPatchSurface], list[tuple[str, str]], dict[str, float]]:
    """Extract exact NURBS control nets & face adjacency from STEP via LGPL ``OCP``."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface  # type: ignore[import-not-found]
    from OCP.GeomAbs import GeomAbs_Cylinder  # type: ignore[import-not-found]
    from OCP.GeomConvert import GeomConvert  # type: ignore[import-not-found]
    from OCP.STEPControl import STEPControl_Reader  # type: ignore[import-not-found]
    from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE  # type: ignore[import-not-found]
    from OCP.TopExp import TopExp, TopExp_Explorer  # type: ignore[import-not-found]
    from OCP.TopoDS import TopoDS  # type: ignore[import-not-found]
    from OCP.TopTools import (  # type: ignore[import-not-found]
        TopTools_IndexedDataMapOfShapeListOfShape,
        TopTools_IndexedMapOfShape,
    )

    reader = STEPControl_Reader()
    status = reader.ReadFile(str(step_path))
    if int(status) != 1:
        raise ValueError(f"OCP STEPControl_Reader failed on {step_path}")
    reader.TransferRoots()
    shape = reader.OneShape()

    face_map = TopTools_IndexedMapOfShape()
    TopExp.MapShapes_s(shape, TopAbs_FACE, face_map)
    edge_faces = TopTools_IndexedDataMapOfShapeListOfShape()
    TopExp.MapShapesAndAncestors_s(shape, TopAbs_EDGE, TopAbs_FACE, edge_faces)

    patches: dict[str, NurbsPatchSurface] = {}
    radii: dict[str, float] = {}
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    idx = 0
    while exp.More():
        face = TopoDS.Face_s(exp.Current())
        fid = f"face_{idx}"
        idx += 1
        adaptor = BRepAdaptor_Surface(face, True)
        if adaptor.GetType() == GeomAbs_Cylinder:
            radii[fid] = float(adaptor.Cylinder().Radius())
        try:
            bsurf = GeomConvert.SurfaceToBSplineSurface_s(adaptor.Surface().Surface())
            deg_u = int(bsurf.UDegree())
            deg_v = int(bsurf.VDegree())
            nu = int(bsurf.NbUPoles())
            nv = int(bsurf.NbVPoles())
            ku = tuple(
                float(bsurf.UKnot(i))
                for i in range(1, bsurf.NbUKnots() + 1)
                for _ in range(int(bsurf.UMultiplicity(i)))
            )
            kv = tuple(
                float(bsurf.VKnot(j))
                for j in range(1, bsurf.NbVKnots() + 1)
                for _ in range(int(bsurf.VMultiplicity(j)))
            )
            ctrl: list[tuple[tuple[float, float, float], ...]] = []
            wts: list[tuple[float, ...]] = []
            for i in range(1, nu + 1):
                r_pts: list[tuple[float, float, float]] = []
                r_w: list[float] = []
                for j in range(1, nv + 1):
                    p = bsurf.Pole(i, j)
                    r_pts.append((float(p.X()), float(p.Y()), float(p.Z())))
                    r_w.append(float(bsurf.Weight(i, j)))
                ctrl.append(tuple(r_pts))
                wts.append(tuple(r_w))
            patches[fid] = NurbsPatchSurface(
                degree_u=deg_u,
                degree_v=deg_v,
                knots_u=ku,
                knots_v=kv,
                control_points=tuple(ctrl),
                weights=tuple(wts),
            )
        except Exception:  # noqa: BLE001
            pass
        exp.Next()

    adj: list[tuple[str, str]] = []
    for e_idx in range(1, edge_faces.Extent() + 1):
        flist: Any = edge_faces.FindFromIndex(e_idx)
        ids: list[str] = []
        it = flist.begin() if hasattr(flist, "begin") else None
        if it is not None:
            for f_obj in flist:
                f_num = int(face_map.FindIndex(f_obj)) - 1
                if f_num >= 0:
                    ids.append(f"face_{f_num}")
        if len(ids) >= 2:
            for a_i in range(len(ids)):
                for b_i in range(a_i + 1, len(ids)):
                    if ids[a_i] != ids[b_i]:
                        adj.append((ids[a_i], ids[b_i]))

    return patches, adj, radii


def build_crg_from_step_file(
    step_path: Path | str,
    *,
    allow_gpl_fallback: bool = True,
    merge_coanalytic: bool = True,
) -> CanonicalRegionGraph:
    """Inspect a STEP file and lift it into an SE(3)-invariant Canonical Region Graph."""
    target = Path(step_path)
    if not target.is_file():
        raise FileNotFoundError(f"STEP file not found: {target}")
    kernel = resolve_cad_kernel(allow_gpl_fallback=allow_gpl_fallback)
    inspection = kernel.inspect_step_solid(target)

    patches: dict[str, NurbsPatchSurface] | None = None
    adj: list[tuple[str, str]] = []
    radii: dict[str, float] | None = None
    if is_ocp_available():
        try:
            patches, adj, radii = _extract_ocp_patches_and_adjacency(target)
        except Exception:  # noqa: BLE001
            patches, adj, radii = None, [], None

    return build_crg_from_brep_inspection(
        inspection,
        merge_coanalytic=merge_coanalytic,
        face_radii_mm=radii,
        face_adjacency_ids=adj,
        custom_patches_world=patches,
    )


__all__ = ("build_crg_from_step_file",)
