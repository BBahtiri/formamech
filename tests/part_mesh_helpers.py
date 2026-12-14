"""A small tetrahedral part for tests that need a project mesh without a CAD kernel."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from piginot.contracts.units import Unit
from piginot.geometry.mesh3d import CanonicalMesh3D, CellType3D
from piginot.robotics.newton_scenarios import _lattice
from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace


def box_part_mesh(
    nx: int = 5,
    ny: int = 4,
    nz: int = 4,
    spacing_mm: float = 3.0,
    *,
    unit: str = "mm",
    tet10: bool = False,
) -> CanonicalMesh3D:
    """A box of ``nx x ny x nz`` nodes with outward-oriented boundary triangles.

    Its bottom face is at z = 0 and its top face at ``(nz - 1) * spacing_mm`` (before the
    unit conversion: the numbers are written in ``unit``). With ``tet10`` every tetrahedron
    gets mid-edge nodes appended, the way the quadratic meshes of the Geometry page do.
    """
    scale = {"mm": 1.0, "cm": 0.1, "m": 0.001}[unit]
    nodes, tets = _lattice((nx, ny, nz), spacing_mm)
    faces: dict[tuple[int, ...], tuple[int, int, int]] = {}
    counts: dict[tuple[int, ...], int] = {}
    for tet in tets:
        centre = nodes[tet].mean(axis=0)
        for drop in range(4):
            tri = [int(v) for k, v in enumerate(tet) if k != drop]
            a, b, c = nodes[tri]
            if float(np.dot(np.cross(b - a, c - a), a - centre)) < 0.0:
                tri = [tri[0], tri[2], tri[1]]
            key = tuple(sorted(tri))
            counts[key] = counts.get(key, 0) + 1
            faces[key] = (tri[0], tri[1], tri[2])
    surface = tuple(faces[k] for k, n in counts.items() if n == 1)
    cells: list[tuple[int, ...]] = [tuple(int(v) for v in t) for t in tets]
    all_nodes = [tuple(float(c) * scale for c in p) for p in nodes]
    if tet10:
        mid: dict[tuple[int, int], int] = {}
        extended: list[tuple[int, ...]] = []
        for cell in cells:
            extra: list[int] = []
            for a, b in ((0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3)):
                key = (min(cell[a], cell[b]), max(cell[a], cell[b]))
                if key not in mid:
                    mid[key] = len(all_nodes)
                    p = 0.5 * (nodes[key[0]] + nodes[key[1]])
                    all_nodes.append(tuple(float(c) * scale for c in p))
                extra.append(mid[key])
            extended.append(cell + tuple(extra))
        cells = extended
    return CanonicalMesh3D(
        nodes=tuple(all_nodes),  # type: ignore[arg-type]
        cells=tuple(cells),
        cell_type=CellType3D.TET10 if tet10 else CellType3D.TET4,
        surface_triangles=surface,
        semantic_face_tags={},
        unit=Unit(unit),
    )


def write_part_study(root: Path, mesh: CanonicalMesh3D) -> Workbench3DWorkspace:
    """Store ``mesh`` the way the Geometry page does, under ``root / "study_3d"``."""
    ws = Workbench3DWorkspace(root / "study_3d")
    ws.mesh_path.parent.mkdir(parents=True, exist_ok=True)
    ws.mesh_path.write_text(
        json.dumps(
            {
                "nodes": [list(p) for p in mesh.nodes],
                "cells": [list(c) for c in mesh.cells],
                "cell_type": mesh.cell_type.value,
                "surface_triangles": [list(t) for t in mesh.surface_triangles],
                "semantic_face_tags": {},
                "unit": mesh.unit.value,
            }
        ),
        encoding="utf-8",
    )
    return ws
