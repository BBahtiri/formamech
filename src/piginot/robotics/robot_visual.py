"""What the robot looks like: its visual shapes and meshes, ready for the Workbench 3D view.

The import keeps every shape of the robot file as a :class:`LinkGeometry` (sizes in metres, mesh
shapes by file name). This writes them once into a compact document that the 3D view draws: the
primitives (box, sphere, cylinder, capsule, ellipsoid) with their placement on the link, and each
mesh read from beside the robot file, inside the project, thinned by vertex clustering to a
triangle budget and put into the link's frame in mm. The view then only moves each link to its
pose from a run's ``drawing``.

Links without drawing shapes, or whose drawing meshes are missing, are drawn with their collision
shapes, so a robot file that only has collision geometry still shows its outline. The thinned meshes are for looking at the robot; the
clearance checks use the capsules of :mod:`piginot.robotics.collision`.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from piginot.contracts.canonical import canonical_json_bytes
from piginot.robotics.collision import MeshReadError, find_mesh, read_mesh_triangles
from piginot.robotics.robot_model import LinkGeometry, RobotModel

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

VISUAL_SCHEMA: Final = "formamech.robot-visual-v1"
MM_PER_M: Final = 1000.0
# Triangles of all meshes together after thinning: the G1's 383k source triangles become a
# view that loads in well under a second.
MAX_VISUAL_TRIANGLES: Final = 60000
# A mesh never drops below this many triangles, however small its share of the budget.
_MIN_MESH_TRIANGLES: Final = 150


def index_triangles(tris: FloatArray, cell: float) -> tuple[FloatArray, IntArray]:
    """Merge vertices that fall in the same ``cell`` (same units) and drop collapsed triangles.

    Returns the merged vertices (the mean of each cell's vertices) and the triangles as vertex
    indices, without repeats.
    """
    pts = tris.reshape(-1, 3)
    keys = np.floor(pts / cell).astype(np.int64)
    _, inverse, counts = np.unique(
        keys, axis=0, return_inverse=True, return_counts=True
    )
    inverse = inverse.reshape(-1)
    verts = np.zeros((counts.size, 3), dtype=np.float64)
    np.add.at(verts, inverse, pts)
    verts /= counts[:, None]
    faces = inverse.reshape(-1, 3)
    keep = (
        (faces[:, 0] != faces[:, 1])
        & (faces[:, 1] != faces[:, 2])
        & (faces[:, 0] != faces[:, 2])
    )
    faces = faces[keep]
    if faces.size:
        # The same triangle twice (in either winding) after merging is drawn once.
        canon = np.sort(faces, axis=1)
        _, first = np.unique(canon, axis=0, return_index=True)
        faces = faces[np.sort(first)]
    # Renumber so that only vertices a triangle uses are kept.
    used, remap = np.unique(faces.reshape(-1), return_inverse=True)
    return verts[used], remap.reshape(-1, 3).astype(np.int64)


def thin_mesh(tris: FloatArray, target: int) -> tuple[FloatArray, IntArray]:
    """The mesh with at most about ``target`` triangles, by vertex clustering on a grid."""
    span = float(np.ptp(tris.reshape(-1, 3), axis=0).max()) if tris.size else 0.0
    if span <= 0.0:
        return index_triangles(tris, 1.0)
    # Start from a cell far below any feature (exact duplicates merge) and coarsen.
    cell = span * 1e-6
    verts, faces = index_triangles(tris, cell)
    if faces.shape[0] <= target:
        return verts, faces
    cell = span / math.sqrt(max(target, 1) / 2.0)
    for _ in range(12):
        verts, faces = index_triangles(tris, cell)
        if faces.shape[0] <= target:
            break
        cell *= 1.35
    return verts, faces


def _placement(geom: LinkGeometry) -> dict[str, Any]:
    return {
        "rotation": [float(v) for v in np.asarray(geom.origin.r).reshape(-1)],
        "position_mm": [float(v) * MM_PER_M for v in np.asarray(geom.origin.p)],
    }


def _primitive(geom: LinkGeometry, source: str) -> dict[str, Any]:
    return {
        "kind": geom.kind,
        "source": source,
        **_placement(geom),
        # sphere: radius; cylinder and capsule: radius, length; box: full sizes; ellipsoid: semi-axes
        "size_mm": [float(v) * MM_PER_M for v in geom.size_m],
    }


def visual_document(
    model: RobotModel,
    robot_dir: Path | None,
    root: Path | None,
    *,
    max_triangles: int = MAX_VISUAL_TRIANGLES,
) -> dict[str, Any]:
    """The robot's shapes per link for the 3D view, meshes thinned to ``max_triangles`` in all."""
    shapes: dict[str, list[tuple[LinkGeometry, str]]] = {}
    for link in model.links:
        own = [(g, "visual") for g in link.geometry]
        if not own:
            own = [(g, "collision") for g in link.collision]
        shapes[link.name] = own

    cache: dict[str, FloatArray] = {}
    missing: list[str] = []
    unreadable: list[str] = []
    resolved: dict[tuple[str, int], FloatArray] = {}
    for name, items in shapes.items():
        for k, (g, _) in enumerate(items):
            if g.kind != "mesh":
                continue
            path = (
                None
                if robot_dir is None or root is None
                else find_mesh(g.mesh_file, robot_dir, root)
            )
            if path is None:
                missing.append(f"{name} ({g.mesh_file})")
                continue
            key = str(path)
            if key not in cache:
                try:
                    cache[key] = read_mesh_triangles(path)
                except (MeshReadError, ValueError, OSError) as err:
                    unreadable.append(f"{name} ({g.mesh_file}): {err}")
                    continue
            resolved[(name, k)] = cache[key]

    total = sum(int(t.shape[0]) for t in resolved.values())
    links: dict[str, list[dict[str, Any]]] = {}
    drawn = 0
    for name, items in shapes.items():
        out: list[dict[str, Any]] = []
        for k, (g, source) in enumerate(items):
            if g.kind != "mesh":
                out.append(_primitive(g, source))
                continue
            tris = resolved.get((name, k))
            if tris is None:
                continue
            scale = np.asarray(
                g.size_m[:3] if g.size_m else (1.0, 1.0, 1.0), dtype=np.float64
            )
            pts = tris.reshape(-1, 3) * scale[None, :]
            pts = (np.asarray(g.origin.r) @ pts.T).T + np.asarray(g.origin.p)[None, :]
            share = max(
                _MIN_MESH_TRIANGLES,
                int(max_triangles * tris.shape[0] / max(total, 1)),
            )
            verts, faces = thin_mesh(pts.reshape(-1, 3, 3) * MM_PER_M, share)
            drawn += int(faces.shape[0])
            out.append(
                {
                    "kind": "mesh",
                    "source": source,
                    "mesh_file": g.mesh_file,
                    "source_triangles": int(tris.shape[0]),
                    # vertices in the link frame, mm, to 0.01 mm
                    "vertices_mm": [round(float(v), 2) for v in verts.reshape(-1)],
                    "triangles": [int(v) for v in faces.reshape(-1)],
                }
            )
        if not out and items and items[0][1] == "visual":
            # Every drawing mesh of this link is missing: show its collision shapes instead.
            out = [
                _primitive(g, "collision")
                for g in model.link(name).collision
                if g.kind != "mesh"
            ]
        if out:
            links[name] = out

    doc: dict[str, Any] = {
        "schema": VISUAL_SCHEMA,
        "robot": model.name,
        "links": links,
        "source_triangles": total,
        "triangles": drawn,
        "missing_meshes": missing,
        "unreadable_meshes": unreadable,
    }
    doc["sha256"] = hashlib.sha256(canonical_json_bytes(doc)).hexdigest()
    return doc


def with_part_mesh(
    doc: dict[str, Any], link: str, triangles_m: FloatArray, *, label: str
) -> dict[str, Any]:
    """The view document with ``link`` drawn as the given surface (metres, in the link frame).

    Used for a part mounted from the Geometry page: its surface replaces the box the robot model
    keeps for it, and a part mounted earlier on that link is replaced.
    """
    verts, faces = thin_mesh(np.asarray(triangles_m, dtype=np.float64) * MM_PER_M, 8000)
    out = {k: v for k, v in doc.items() if k != "sha256"}
    links = dict(out["links"])
    links[link] = [
        {
            "kind": "mesh",
            "source": "mounted part",
            "mesh_file": label,
            "source_triangles": int(np.asarray(triangles_m).shape[0]),
            "vertices_mm": [round(float(v), 2) for v in verts.reshape(-1)],
            "triangles": [int(v) for v in faces.reshape(-1)],
        }
    ]
    out["links"] = links
    out["sha256"] = hashlib.sha256(canonical_json_bytes(out)).hexdigest()
    return out


def visual_summary(doc: dict[str, Any], path: str) -> dict[str, Any]:
    """What an import result says about the robot's look, without the shapes themselves."""
    return {
        "visual_file": path,
        "links_drawn": len(doc["links"]),
        "triangles": int(doc["triangles"]),
        "source_triangles": int(doc["source_triangles"]),
        "missing_meshes": list(doc["missing_meshes"]),
        "unreadable_meshes": list(doc["unreadable_meshes"]),
        "sha256": str(doc["sha256"]),
    }


__all__ = (
    "MAX_VISUAL_TRIANGLES",
    "VISUAL_SCHEMA",
    "index_triangles",
    "thin_mesh",
    "visual_document",
    "visual_summary",
    "with_part_mesh",
)
