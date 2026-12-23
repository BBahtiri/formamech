"""Crack growth beside published numbers: a notched plate, an L-shaped panel, a beam.

Breaks shapes from the literature the way ``multiphysics.solve_phase_field_fracture_3d``
does it on a part, solves the plate once more with the load given step by step, and writes
the highest loads beside the published ones. Takes about an hour on four CPU cores;
``--only`` runs one of them.

    python scripts/verify_crack_growth.py --out docs/assets/validation/crack_growth_check.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from piginot.fem.backend_3d import DirichletBC3D, TractionBC3D
from piginot.geometry.level_surface_3d import level_surface
from piginot.geometry.mesh3d import CanonicalMesh3D, CellType3D, make_brick_tet4_mesh
from piginot.stateful.crack_growth_3d import (
    CrackGrowthConfig,
    CrackingBody3D,
    CrackPath3D,
)
from piginot.stateful.crack_loading_3d import LoadMethod, settle
from piginot.stateful.crack_mesh_3d import FlatCrack
from piginot.stateful.crack_models import (
    BrittleMaterial,
    CrackLaw,
    CrackModel,
    Softening,
)
from piginot.stateful.part_fracture_3d import DAMAGE_FIELD, break_part

FloatArray = NDArray[np.float64]
Faces = Callable[[FloatArray, FloatArray], NDArray[np.bool_]]

#: Highest load (N) of the notched plate, 1 mm thick, with AT2 and a length of 0.0075 mm.
PLATE_PUBLISHED_N = 720.0
#: Highest load (kN) of the panel: least and most of the tests of Winkler, read off figure
#: 7 of arXiv:2212.07036. The solves there lie between.
PANEL_MEASURED_KN = (6.8, 7.6)
#: How far (mm) the crack has risen 165 mm from the corner, in figure 8d there.
PANEL_PUBLISHED_RISE_MM = 20.0
#: Highest load (N) of six mortar beams, doi:10.5281/zenodo.3233491: mean and scatter.
BEAM_MEASURED_N = (1605.0, 142.0)


# -- meshes ----------------------------------------------------------------------------


def spaced(
    ends: tuple[float, float], fine: tuple[float, float], size: float, coarse: float
) -> FloatArray:
    """Points between ``ends``, ``size`` apart inside ``fine`` and wider outside of it."""

    def outwards(start: float, end: float) -> list[float]:
        gaps: list[float] = []
        while sum(gaps) < abs(end - start) - 1.0e-12:
            gaps.append(min(1.25 * (gaps[-1] if gaps else size), coarse))
        if not gaps:
            return []
        steps = np.cumsum(gaps) * (end - start) / sum(gaps)
        return [float(start + s) for s in steps]

    count = max(1, round((fine[1] - fine[0]) / size))
    middle = np.linspace(*fine, count + 1).tolist()
    return np.unique(outwards(fine[0], ends[0]) + middle + outwards(fine[1], ends[1]))


def through(points: FloatArray, *places: float) -> FloatArray:
    """The same points with the nearest one moved to each place."""
    for place in places:
        points[np.argmin(np.abs(points - place))] = place
    return points


def slab(
    x: FloatArray,
    y: FloatArray,
    z: FloatArray,
    solid: Callable[[FloatArray, FloatArray], NDArray[np.bool_]] | None = None,
) -> tuple[FloatArray, NDArray[np.int64]]:
    """Nodes and tetrahedra of a flat grid, where its cells are ``solid``.

    Each cell is cut as the mirror image of its neighbours. Were all cut the same way, a
    crack would turn towards the common diagonal.
    """
    nodes = np.stack(np.meshgrid(x, y, z, indexing="ij"), axis=-1).reshape(-1, 3)
    i, j, k = (
        a.reshape(-1)
        for a in np.meshgrid(*(np.arange(len(a) - 1) for a in (x, y, z)), indexing="ij")
    )
    if solid is not None:
        kept = solid((x[i] + x[i + 1]) / 2.0, (y[j] + y[j + 1]) / 2.0)
        i, j, k = i[kept], j[kept], k[kept]

    def corner(a: int, b: int, c: int) -> NDArray[np.int64]:
        row, column, layer = i + (a ^ (i & 1)), j + (b ^ (j & 1)), k + (c ^ (k & 1))
        return np.asarray((row * len(y) + column) * len(z) + layer)

    start, end = corner(0, 0, 0), corner(1, 1, 1)
    around = [(1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1), (1, 0, 1)]
    ring = [corner(*c) for c in around]
    cells = np.concatenate(
        [np.stack((start, ring[m], ring[(m + 1) % 6], end), axis=1) for m in range(6)]
    )
    used, places = np.unique(cells, return_inverse=True)
    return nodes[used], np.asarray(places.reshape(-1, 4), dtype=np.int64)


def mesh_of(
    nodes: FloatArray, cells: NDArray[np.int64], faces: Mapping[str, Faces]
) -> CanonicalMesh3D:
    """``faces``: names with a test on the middles and normals of the outer triangles."""
    edges = nodes[cells[:, 1:]] - nodes[cells[:, :1]]
    turned = np.linalg.det(edges) < 0.0
    cells = np.where(turned[:, None], cells[:, [0, 2, 1, 3]], cells)
    every = cells[:, [[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]]].reshape(-1, 3)
    _, first, count = np.unique(
        np.sort(every, axis=1), axis=0, return_index=True, return_counts=True
    )
    outer = every[first[count == 1]]
    a, b, c = (nodes[outer[:, m]] for m in range(3))
    normal = np.cross(b - a, c - a)
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    left = np.ones(len(outer), dtype=bool)
    tags: dict[str, tuple[int, ...]] = {}
    for name, test in {**faces, "rest": lambda at, _: at[:, 0] == at[:, 0]}.items():
        mine = left & test((a + b + c) / 3.0, normal)
        left &= ~mine
        if np.any(mine):
            tags[name] = tuple(np.nonzero(mine)[0].tolist())
    return CanonicalMesh3D(
        nodes=tuple(map(tuple, nodes.tolist())),
        cells=tuple(map(tuple, cells.tolist())),
        cell_type=CellType3D.TET4,
        surface_triangles=tuple(map(tuple, outer.tolist())),
        semantic_face_tags=tags,
    )


def held(name: str, axes: str = "xyz") -> DirichletBC3D:
    return DirichletBC3D(name, (name,), tuple(axes), (0.0,) * len(axes))


# -- notched plate, pulled -------------------------------------------------------------


def _plate(length: float, size: float) -> CrackingBody3D:
    """1 mm square with a slit from the left to its middle, one element thick."""
    x = spaced((0.0, 1.0), (0.5 - 3.0 * length, 1.0), size, 0.06)
    y = spaced((0.0, 1.0), (0.5 - 3.0 * length, 0.5 + 3.0 * length), size, 0.06)
    y = through(y, 0.5)
    nodes, cells = slab(x, y, np.asarray((0.0, size)))
    # Two nodes at each place of the slit, one for each side of it.
    slit = np.nonzero((nodes[:, 1] == 0.5) & (nodes[:, 0] < 0.5 - 1.0e-9))[0]
    twin = np.arange(len(nodes))
    twin[slit] = len(nodes) + np.arange(len(slit))
    above = nodes[cells].mean(axis=1)[:, 1] > 0.5
    cells[above] = twin[cells[above]]
    mesh = mesh_of(
        np.vstack((nodes, nodes[slit])),
        cells,
        {
            "bottom": lambda at, _: at[:, 1] < 1.0e-9,
            "top": lambda at, _: at[:, 1] > 1.0 - 1.0e-9,
            "flat": lambda _, n: np.abs(n[:, 2]) > 0.9,
        },
    )
    pulled = DirichletBC3D("top", ("top",), ("x", "y", "z"), (0.0, 1.0, 0.0))
    return CrackingBody3D(
        mesh,
        CrackLaw(210_000.0, 0.3, 2.7, length, CrackModel.AT2),
        dirichlet_bcs=[held("bottom"), pulled, held("flat", "z")],
        direct_up_to=400_000,
    )


def _follow(body: CrackingBody3D, until: float) -> tuple[CrackPath3D, float]:
    """The path of the crack, and how far its energies are from the work put in."""
    path = CrackPath3D(body, CrackGrowthConfig(follow_until=until))
    while not path.finished and path.advance():
        pass
    report = path.report()
    if not report.converged:
        raise RuntimeError(report.reason)
    return path, float(report.energy_balance_error_rel or 0.0)


def plate(quick: bool) -> dict[str, Any]:
    rows = []
    for size in (0.0015,) if quick else (0.0015, 0.001):
        path, wrong = _follow(_plate(0.0075, size), 0.9)
        load = path.peak.load_n / size
        rows.append(
            {
                "element_size_mm": size,
                "nodes": len(path.body.nodes),
                "highest_load_n": load,
                "of_published": load / PLATE_PUBLISHED_N,
                "energy_balance_error_rel": wrong,
                "steps": len(path.points),
            }
        )
        print(f"  elements of {size} mm: {load:.1f} N, {rows[-1]['of_published']:.3f}")
    return {"published_n": PLATE_PUBLISHED_N, "length_scale_mm": 0.0075, "runs": rows}


def plate_by_steps(_quick: bool) -> dict[str, Any]:
    """The plate pulled in given steps, solved in turn and all at once by BFGS."""
    size, length = 0.006, 0.03
    peaks: dict[str, float] = {}
    turns: dict[str, int] = {}
    for method in LoadMethod:
        body = _plate(length, size)
        u, d, loads = body.moved.copy(), np.zeros(len(body.nodes)), []
        turns[method.value] = 0
        # The crack jumps in the last step. A smaller one, to 0.0057, takes more than 2000
        # turns between displacement and damage, and 321 steps of BFGS.
        for moved in np.linspace(0.0, 0.006, 11)[1:]:
            now = settle(body, u, d, d, float(moved), method=method, max_turns=2000)
            if not now.converged:
                raise RuntimeError(f"{method.value}: {now.failure or 'too many turns'}")
            u, d = now.displacement, now.damage
            loads.append(2.0 * moved * body.elastic_energy(u, d)[0] / size)
            turns[method.value] += now.turns
        peaks[method.value] = float(max(loads))
        print(f"  {method.value}: {peaks[method.value]:.2f} N, {turns[method.value]}")
    path, _ = _follow(_plate(length, size), 0.9)
    print(f"  followed by the energy of the crack: {path.peak.load_n / size:.2f} N")
    return {
        "length_scale_mm": length,
        "element_size_mm": size,
        "highest_load_n": peaks,
        "turns": turns,
        "followed_highest_load_n": path.peak.load_n / size,
    }


# -- L-shaped panel --------------------------------------------------------------------


def _corner(x: FloatArray, y: FloatArray) -> NDArray[np.bool_]:
    """500 mm square without its lower right quarter."""
    return np.asarray((x < 250.0) | (y > 250.0))


PANEL_FACES: dict[str, Faces] = {
    "foot": lambda at, _: at[:, 1] < 1.0e-6,
    "pushed": lambda at, n: (n[:, 1] < -0.9) & (at[:, 0] > 440.0),
    "back": lambda _, n: n[:, 2] < -0.9,
}
PANEL_MATERIAL = BrittleMaterial(
    20_000.0, 0.18, 0.13, 2.5, softening=Softening.CONCRETE
)


#: 1 kN on the full 100 mm, up on 60 mm at the free end.
PUSH = TractionBC3D("push", ("pushed",), (0.0, 1000.0 / (60.0 * 100.0), 0.0))


def _way(mesh: CanonicalMesh3D, damage: FloatArray, level: float) -> list[list[float]]:
    """Height of the middle of the open crack along the panel."""
    crack = level_surface(np.asarray(mesh.cells, dtype=np.int64), damage, level)
    at = crack.at(np.asarray(mesh.nodes, dtype=np.float64))
    way = []
    for x in range(245, 0, -10):
        near = np.abs(at[:, 0] - x) < 5.0
        if np.any(near):
            low, high = np.min(at[near, 1]), np.max(at[near, 1])
            way.append([float(x), float(low + high) / 2.0])
    return way


def _panel_slab(length: float, size: float) -> dict[str, Any]:
    """The panel in a slice, on a mesh that is fine from the start where it cracks."""
    x = spaced((0.0, 500.0), (0.0, 250.0 + 2.0 * length), size, 40.0)
    y = spaced((0.0, 500.0), (250.0 - 2.5 * length, 330.0), size, 40.0)
    nodes, cells = slab(
        through(x, 250.0, 440.0),
        through(y, 250.0),
        np.asarray((0.0, size)),
        solid=_corner,
    )
    mesh = mesh_of(nodes, cells, PANEL_FACES)
    law = PANEL_MATERIAL.law(length)
    body = CrackingBody3D(
        mesh,
        law,
        dirichlet_bcs=[held("foot"), held("back", "z")],
        traction_bcs=[PUSH],
        direct_up_to=400_000,
    )
    path, wrong = _follow(body, 0.3)
    row = {
        "thickness_mm": size,
        "length_scale_mm": length,
        "nodes": len(body.nodes),
        "highest_load_kn": path.peak.load_factor,
        "energy_balance_error_rel": wrong,
        "way_mm": _way(mesh, path.damage, law.open_damage),
        "movement_mm": [p.displacement_mm for p in path.points],
        "load_kn": [p.load_factor for p in path.points],
    }
    print(
        f"  slice, length {length} mm, {row['nodes']} nodes: "
        f"{row['highest_load_kn']:.2f} kN, crack to {row['way_mm'][-1:]}"
    )
    return row


def _panel_as_part(max_nodes: int) -> dict[str, Any]:
    """The panel 100 mm thick on a coarse mesh, as a part comes from a project."""
    x = np.concatenate((np.linspace(0.0, 400.0, 9), (440.0, 470.0, 500.0)))
    nodes, cells = slab(
        x, np.linspace(0.0, 500.0, 11), np.asarray((0.0, 50.0, 100.0)), solid=_corner
    )
    began = time.perf_counter()
    broken = break_part(
        mesh_of(nodes, cells, {k: v for k, v in PANEL_FACES.items() if k != "back"}),
        PANEL_MATERIAL,
        dirichlet_bcs=[held("foot")],
        traction_bcs=[PUSH],
        max_nodes=max_nodes,
    )
    found = broken.findings
    if not found["highest_load_known"]:
        raise RuntimeError(broken.result.convergence.reason)
    points = broken.result.points
    row = {
        "thickness_mm": 100.0,
        "length_scale_mm": found["length_scale_mm"],
        "nodes": found["nodes"],
        "highest_load_kn": found["highest_load_factor"],
        "energy_balance_error_rel": broken.result.energy_balance_error_rel,
        "way_mm": _way(
            broken.mesh,
            broken.states[-1].fields.extra[DAMAGE_FIELD],
            found["open_damage"],
        ),
        "movement_mm": [p.load_displacement_mm for p in points],
        "load_kn": [p.load_factor for p in points],
        "warnings": list(broken.warnings),
        "seconds": time.perf_counter() - began,
    }
    print(
        f"  as a part, length {row['length_scale_mm']:.1f} mm, {row['nodes']} nodes: "
        f"{row['highest_load_kn']:.2f} kN, crack to {row['way_mm'][-1:]}, "
        f"{row['seconds']:.0f} s"
    )
    return row


def panel(quick: bool) -> dict[str, Any]:
    row = _panel_slab(15.0, 3.0) if quick else _panel_slab(10.0, 2.0)
    return {
        "measured_kn": list(PANEL_MEASURED_KN),
        "published_rise_at_x_85_mm": PANEL_PUBLISHED_RISE_MM,
        "runs": [row],
    }


def panel_as_part(quick: bool) -> dict[str, Any]:
    rows = [_panel_as_part(n) for n in ((12_000,) if quick else (12_000, 25_000))]
    return {"measured_kn": list(PANEL_MEASURED_KN), "runs": rows}


# -- notched mortar beam ---------------------------------------------------------------


def _beam(length: float, size: float) -> tuple[CrackingBody3D, float]:
    """280 x 70 mm with a notch to half its height, on two lines, pressed in the middle.

    Returns the body, one element thick, and what makes its load that of 70 mm.
    """
    half = max(3.0 * length, 8.0)
    x = spaced((-140.0, 140.0), (-half, half), size, 14.0)
    x = through(x, -125.0, 125.0, -2.0, 2.0, 0.0, -3.0, 3.0)
    y = spaced((0.0, 70.0), (35.0 - 2.0 * size, 70.0), size, 8.0)
    y = through(y, 35.0)
    nodes, cells = slab(
        x,
        y,
        np.asarray((0.0, size)),
        solid=lambda x, y: (np.abs(x) > 2.0) | (y > 35.0),
    )
    mesh = mesh_of(
        nodes,
        cells,
        {
            "pressed": lambda at, _: (at[:, 1] > 70.0 - 1.0e-9) & (abs(at[:, 0]) < 3.0),
            "back": lambda _, n: n[:, 2] < -0.9,
        },
    )
    at = np.asarray(mesh.nodes, dtype=np.float64)
    below = at[:, 1] < 1.0e-9
    lines = np.nonzero(below & (np.abs(np.abs(at[:, 0]) - 125.0) < 1.0e-6))[0]
    left = np.nonzero(below & (np.abs(at[:, 0] + 125.0) < 1.0e-6))[0]
    law = CrackLaw(
        20_030.0,
        0.2,
        0.1146,
        length,
        CrackModel.COHESIVE,
        tensile_strength_mpa=4.1,
        softening=Softening.CONCRETE,
    )
    body = CrackingBody3D(
        mesh,
        law,
        dirichlet_bcs=[held("back", "z")],
        traction_bcs=[
            TractionBC3D("press", ("pressed",), (0.0, -1.0 / (6.0 * size), 0.0))
        ],
        held_nodes=[(int(i), "y") for i in lines] + [(int(i), "x") for i in left],
    )
    return body, 70.0 / size


def beam(quick: bool) -> dict[str, Any]:
    rows = []
    for length, size in ((10.0, 2.0),) if quick else ((10.0, 2.0), (5.0, 1.0)):
        body, whole = _beam(length, size)
        path, wrong = _follow(body, 0.5)
        load = path.peak.load_n * whole
        rows.append(
            {
                "length_scale_mm": length,
                "element_size_mm": size,
                "nodes": len(body.nodes),
                "highest_load_n": load,
                "of_measured": load / BEAM_MEASURED_N[0],
                "energy_balance_error_rel": wrong,
            }
        )
        print(f"  length {length} mm: {load:.0f} N, {rows[-1]['of_measured']:.3f}")
    return {
        "measured_mean_n": BEAM_MEASURED_N[0],
        "measured_scatter_n": BEAM_MEASURED_N[1],
        "runs": rows,
    }


# -- strip with an edge crack ------------------------------------------------------------


def cracked_strip(quick: bool) -> dict[str, Any]:
    """A pulled glass strip with a crack in its edge, beside the formula of handbooks.

    That is for ends that are free to turn, so the strip is pulled at both and held at a
    small place.
    """
    depth, height, thickness = 5.0, 20.0, 2.0
    glass = BrittleMaterial(70_000.0, 0.22, 0.01, model=CrackModel.AT1)
    a = depth / height
    # Tada, Paris and Irwin, The Stress Analysis of Cracks Handbook, plane strain.
    shape = 1.12 - 0.231 * a + 10.55 * a**2 - 21.72 * a**3 + 30.39 * a**4
    toughness = math.sqrt(
        glass.youngs_modulus_mpa
        * glass.toughness_n_per_mm
        / (1 - glass.poisson_ratio**2)
    )
    by_hand = toughness / (shape * math.sqrt(math.pi * depth))
    strip = make_brick_tet4_mesh(60.0, thickness, height, 30, 1, 10)
    middles = np.asarray(strip.nodes)[np.asarray(strip.surface_triangles)].mean(axis=1)
    tags = dict(strip.semantic_face_tags)
    tags["anchor"] = tuple(i for i in tags["z_min"] if middles[i, 0] < 2.1)
    strip = replace(strip, semantic_face_tags=tags)
    rows = []
    for max_nodes in (6_000,) if quick else (6_000, 12_000, 24_000):
        broken = break_part(
            strip,
            glass,
            dirichlet_bcs=[
                DirichletBC3D("sides", ("y_min", "y_max"), ("y",), (0.0,)),
                held("anchor", "xz"),
            ],
            traction_bcs=[
                TractionBC3D("right", ("x_max",), (1.0, 0.0, 0.0)),
                TractionBC3D("left", ("x_min",), (-1.0, 0.0, 0.0)),
            ],
            crack=FlatCrack((30.0, 0.5 * thickness, height), (1.0, 0.0, 0.0), depth),
            max_nodes=max_nodes,
            config=CrackGrowthConfig(follow_until=0.9),
        )
        found = broken.findings
        if not found["highest_load_known"]:
            raise RuntimeError(broken.result.convergence.reason)
        rows.append(
            {
                "length_scale_mm": found["length_scale_mm"],
                "nodes": found["nodes"],
                "highest_stress_mpa": found["highest_load_factor"],
                "of_formula": found["highest_load_factor"] / by_hand,
                "energy_balance_error_rel": broken.result.energy_balance_error_rel,
            }
        )
        print(
            f"  {found['nodes']} nodes: {found['highest_load_factor']:.3f} MPa, "
            f"{rows[-1]['of_formula']:.3f}"
        )
    return {"formula_mpa": by_hand, "runs": rows}


CASES: dict[str, Callable[[bool], dict[str, Any]]] = {
    "plate": plate,
    "plate_by_steps": plate_by_steps,
    "panel": panel,
    "panel_as_part": panel_as_part,
    "beam": beam,
    "cracked_strip": cracked_strip,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="JSON file; others in it are kept")
    parser.add_argument("--only", choices=list(CASES), action="append")
    parser.add_argument("--quick", action="store_true", help="coarser, fewer runs")
    args = parser.parse_args()
    found: dict[str, Any] = {}
    if args.out is not None and args.out.exists():
        found = json.loads(args.out.read_text(encoding="utf-8"))
    for name in args.only or CASES:
        print(name)
        found[name] = CASES[name](args.quick)
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(found, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
