"""Cracks under load cycles beside published laws and handbooks.

Four comparisons for ``multiphysics.solve_fatigue_life_3d`` and what it rests on:

* the growth of a long crack by the wear of an S-N curve, for the slope of Paris,
* many cycles in a step beside every single one,
* a strip with an edge crack and a block with a small round flaw, with the growth law
  given, for the cycles that a handbook gives.

Takes about a quarter of an hour on four CPU cores; ``--only`` runs one of them.

    python scripts/verify_fatigue_crack.py --out docs/assets/validation/fatigue_crack_check.json
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from piginot.fem.backend_3d import DirichletBC3D, TractionBC3D
from piginot.geometry.mesh3d import CanonicalMesh3D, CellType3D, make_brick_tet4_mesh
from piginot.stateful.crack_fatigue import FatigueLaw, GrowthLaw
from piginot.stateful.crack_fatigue_path_3d import FatiguePath3D, cycle_by_cycle
from piginot.stateful.crack_growth_3d import CrackGrowthConfig, CrackingBody3D
from piginot.stateful.crack_mesh_3d import FlatCrack
from piginot.stateful.crack_models import BrittleMaterial, CrackLaw, CrackModel
from piginot.stateful.part_fatigue_3d import LoadCycles, fatigue_part
from piginot.stateful.part_histories_3d import PartHistory

FloatArray = NDArray[np.float64]

ALUMINIUM = BrittleMaterial(70_000.0, 0.33, 10.0)
#: MPa sqrt(m).
K_IC = math.sqrt(70_000.0 * 10.0 / (1.0 - 0.33**2) / 1000.0)
PARIS = GrowthLaw(1.0e-7, 3.0)


# -- a long crack, worn on by an S-N curve ----------------------------------------------------

#: Length scale and size of the elements (mm), and half the height of the strip.
LENGTH, SIZE = 0.05, 0.01


def _points(fine: tuple[float, float], end: float, coarse: float) -> FloatArray:
    """From 0 to ``end``, ``SIZE`` apart inside ``fine`` and wider outside of it."""
    middle = np.arange(round((fine[1] - fine[0]) / SIZE) + 1) * SIZE + fine[0]

    def outwards(far: float) -> list[float]:
        gaps: list[float] = []
        while sum(gaps) < far - 1.0e-12:
            gaps.append(min(1.25 * (gaps[-1] if gaps else SIZE), coarse))
        return [float(g) for g in np.cumsum(gaps) * far / sum(gaps)] if gaps else []

    before = [fine[0] - g for g in outwards(fine[0])]
    after = [fine[1] + g for g in outwards(end - fine[1])]
    return np.unique(np.round([*before, *middle, *after], 12))


def _strip(
    share_of_k: float, grows: float, half_height: float = 1.0
) -> tuple[CrackingBody3D, FloatArray]:
    """Half of a long strip whose sides are pulled apart, with a crack along its middle.

    Its stress intensity is the same however long the crack is. ``share_of_k``: of the
    toughness, at a load factor of 1. ``grows``: length scales to follow the crack for.
    """
    tip = 2.0 * half_height
    x = _points(
        (tip - 3.0 * LENGTH, tip + (grows + 3.0) * LENGTH), 5.0 * half_height, 0.2
    )
    y = _points((0.0, 3.0 * LENGTH), half_height, 0.2)
    grid = make_brick_tet4_mesh(1.0, 1.0, SIZE, len(x) - 1, len(y) - 1, 1)
    at = np.asarray(grid.nodes)
    column, row = (
        np.rint(at[:, k] * (len(points) - 1)).astype(int)
        for k, points in enumerate((x, y))
    )
    nodes = np.stack((x[column], y[row], at[:, 2]), axis=1)
    mesh = CanonicalMesh3D(
        nodes=tuple(map(tuple, nodes.tolist())),
        cells=grid.cells,
        cell_type=CellType3D.TET4,
        surface_triangles=grid.surface_triangles,
        semantic_face_tags=grid.semantic_face_tags,
    )
    modulus, nu, toughness = 1000.0, 0.3, 1.0
    law = CrackLaw(modulus, nu, toughness, LENGTH, CrackModel.AT1)
    # What the strip has stored far ahead of the crack is what the crack sets free.
    across = modulus * (1.0 - nu) / ((1.0 + nu) * (1.0 - 2.0 * nu))
    pulled = share_of_k * math.sqrt(toughness * half_height / across)
    body = CrackingBody3D(
        mesh,
        law,
        dirichlet_bcs=[
            DirichletBC3D("middle", ("y_min",), ("y",), (0.0,)),
            DirichletBC3D("flat", ("z_min", "z_max"), ("z",), (0.0,)),
            DirichletBC3D("side", ("y_max",), ("x", "y"), (0.0, pulled)),
        ],
        direct_up_to=400_000,
    )
    crack = (nodes[:, 1] < 1.01 * SIZE) & (nodes[:, 0] <= tip + 1.0e-9)
    return body, np.where(crack, 1.0, 0.0)


def _steady_growth(exponent: float, share_of_k: float) -> dict[str, float]:
    """Growth of the crack in a cycle, in length scales, once it is the same all the time."""
    grows = 6.0
    body, crack = _strip(share_of_k, grows)
    path = FatiguePath3D(
        body,
        FatigueLaw(exponent, 1.0, -1.0),
        CrackGrowthConfig(max_steps=400),
        cracked=crack,
    )
    cycles, way = [0.0], [0.0]
    while way[-1] < grows and path.advance():
        cycles.append(path.points[-1].cycles)
        # Half of the crack is in the body, the other half is its mirror image.
        way.append(2.0 * path.points[-1].crack_area_mm2 / SIZE / LENGTH)
    if way[-1] < grows:
        raise RuntimeError(path.report().reason)
    last = np.asarray(way) > grows - 3.0
    growth = float(np.polyfit(np.asarray(cycles)[last], np.asarray(way)[last], 1)[0])
    return {"share_of_k_ic": share_of_k, "growth_in_length_scales": growth}


def paris_slope(quick: bool) -> dict[str, Any]:
    """``da/dN ~ K^(2n+1)`` for the wear of an S-N curve with the slope ``-1/(2n+1)``."""
    rows = []
    for exponent, shares in ((1.0, (0.1, 0.2)), (2.0, (0.2, 0.3)), (3.0, (0.3, 0.4))):
        if quick and exponent > 1.0:
            break
        runs = [_steady_growth(exponent, k) for k in shares]
        low, high = (r["growth_in_length_scales"] for r in runs)
        slope = math.log(high / low) / math.log(shares[1] / shares[0])
        by_law = 2.0 * exponent + 1.0
        rows.append(
            {
                "wear_exponent": exponent,
                "slope": slope,
                "slope_by_the_curve": by_law,
                "of_published": slope / by_law,
                "runs": runs,
            }
        )
        print(f"  n = {exponent:g}: slope {slope:.2f}, by the curve {by_law:g}")
    return {"length_scale_mm": LENGTH, "element_size_mm": SIZE, "runs": rows}


def every_cycle(quick: bool) -> dict[str, Any]:
    """Every single cycle solved, beside steps of many cycles."""
    rows = []
    for exponent, share, capacity, count in ((1.0, 0.3, 1.0, 60), (2.0, 0.4, 0.4, 60)):
        law = FatigueLaw(exponent, capacity, -1.0)
        body, crack = _strip(share, 2.0, half_height=0.5)
        path = FatiguePath3D(body, law, CrackGrowthConfig(max_steps=200), cracked=crack)
        while path.cycles < count and path.advance():
            pass
        cycles = np.asarray([p.cycles for p in path.points])
        areas = np.asarray([p.crack_area_mm2 for p in path.points])
        body, crack = _strip(share, 2.0, half_height=0.5)
        single = cycle_by_cycle(body, law, count, cracked=crack)
        by_steps = float(np.interp(count, cycles, areas))
        rows.append(
            {
                "wear_exponent": exponent,
                "share_of_k_ic": share,
                "cycles": count,
                "growth_in_length_scales": 2.0 * float(single[-1]) / SIZE / LENGTH,
                "in_steps_of_many": 2.0 * by_steps / SIZE / LENGTH,
                "of_every_cycle": by_steps / float(single[-1]),
                "steps": len(cycles),
            }
        )
        print(
            f"  n = {exponent:g}: {rows[-1]['growth_in_length_scales']:.3f} length scales "
            f"in {count} cycles, in steps of many {rows[-1]['in_steps_of_many']:.3f}"
        )
        if quick:
            break
    return {"runs": rows}


# -- parts with a growth law -----------------------------------------------------------------


def _by_hand(
    intensity: Callable[[FloatArray], FloatArray], first: float, last: float
) -> tuple[float, float]:
    """Cycles from one depth of a crack until it breaks the part, and its depth then."""
    way = np.linspace(first, last, 20_001)
    k = intensity(way)
    way, k = way[k <= K_IC], k[k <= K_IC]
    slow = 1.0 / PARIS.growth_mm(k, 0.0)
    return float(np.sum(0.5 * (slow[1:] + slow[:-1]) * np.diff(way))), float(way[-1])


def _row(history: PartHistory, cycles: float, area_mm2: float) -> dict[str, Any]:
    found = history.findings
    if found["cycles_to_break"] is None:
        raise RuntimeError(history.result.convergence.reason)
    row = {
        "length_scale_mm": found["length_scale_mm"],
        "nodes": found["nodes"],
        "cycles": found["cycles_to_break"],
        "cycles_by_handbook": cycles,
        "of_handbook": found["cycles_to_break"] / cycles,
        "crack_area_before_breaking_mm2": found["crack_area_before_breaking_mm2"],
        "crack_area_by_handbook_mm2": area_mm2,
    }
    print(
        f"  {row['nodes']} nodes: {row['cycles']:.0f} cycles, "
        f"{row['of_handbook']:.2f} of the handbook"
    )
    return row


def edge_crack(quick: bool) -> dict[str, Any]:
    """A strip with a crack across its edge, pulled to 0.35 of its toughness."""
    depth, height, thickness = 5.0, 20.0, 1.0
    strip = make_brick_tet4_mesh(60.0, thickness, height, 30, 1, 10)
    middles = np.asarray(strip.nodes)[np.asarray(strip.surface_triangles)].mean(axis=1)
    tags = dict(strip.semantic_face_tags)
    tags["anchor"] = tuple(i for i in tags["z_min"] if middles[i, 0] < 2.1)
    strip = replace(strip, semantic_face_tags=tags)

    # Tada, Paris and Irwin, The Stress Analysis of Cracks Handbook.
    def for_1_mpa(a: FloatArray) -> FloatArray:
        x = a / height
        shape = 1.12 - 0.231 * x + 10.55 * x**2 - 21.72 * x**3 + 30.39 * x**4
        return np.asarray(shape * np.sqrt(math.pi * a / 1000.0))

    stress = 0.35 * K_IC / float(for_1_mpa(np.asarray(depth)))
    cycles, last = _by_hand(lambda a: stress * for_1_mpa(a), depth, 0.6 * height)
    rows = []
    for length in (1.4,) if quick else (1.4, 1.0):
        history = fatigue_part(
            strip,
            ALUMINIUM,
            LoadCycles(stress),
            dirichlet_bcs=[
                DirichletBC3D("sides", ("y_min", "y_max"), ("y",), (0.0,)),
                DirichletBC3D("anchor", ("anchor",), ("x", "z"), (0.0, 0.0)),
            ],
            traction_bcs=[
                TractionBC3D("right", ("x_max",), (1.0, 0.0, 0.0)),
                TractionBC3D("left", ("x_min",), (-1.0, 0.0, 0.0)),
            ],
            growth=PARIS,
            crack=FlatCrack((30.0, 0.5 * thickness, height), (1.0, 0.0, 0.0), depth),
            max_nodes=12_000,
            length_scale_mm=length,
        )
        rows.append(_row(history, cycles, last * thickness))
    return {"stress_mpa": stress, "runs": rows}


def round_flaw(quick: bool) -> dict[str, Any]:
    """A round flaw of 1.5 mm in the middle of a bar, a quarter of which is solved."""
    first, side = 1.5, 20.0
    block = make_brick_tet4_mesh(side, side, 2.0 * side, 8, 8, 16)
    # Of a round bar with the same section (Tada, Paris and Irwin).
    across = 2.0 * side / math.sqrt(math.pi)

    def for_1_mpa(a: FloatArray) -> FloatArray:
        x = a / across
        shape = (1.0 - 0.5 * x + 0.148 * x**3) / np.sqrt(1.0 - x)
        return np.asarray(2.0 * np.sqrt(a / math.pi / 1000.0) * shape)

    stress = 0.25 * K_IC / float(for_1_mpa(np.asarray(first)))
    cycles, last = _by_hand(lambda a: stress * for_1_mpa(a), first, 0.9 * side)
    rows = []
    for max_nodes in (6_000,) if quick else (6_000, 12_000):
        history = fatigue_part(
            block,
            ALUMINIUM,
            LoadCycles(stress),
            dirichlet_bcs=[
                DirichletBC3D(axis, (f"{axis}_min",), (axis,), (0.0,)) for axis in "xyz"
            ],
            traction_bcs=[TractionBC3D("pull", ("z_max",), (0.0, 0.0, 1.0))],
            growth=PARIS,
            crack=FlatCrack((0.0, 0.0, side), (0.0, 0.0, 1.0), first),
            max_nodes=max_nodes,
        )
        rows.append(_row(history, cycles, 0.25 * math.pi * last**2))
    return {"stress_mpa": stress, "runs": rows}


CASES: dict[str, Callable[[bool], dict[str, Any]]] = {
    "paris_slope": paris_slope,
    "every_cycle": every_cycle,
    "edge_crack": edge_crack,
    "round_flaw": round_flaw,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="JSON file; others in it are kept")
    parser.add_argument("--only", choices=list(CASES), action="append")
    parser.add_argument("--quick", action="store_true", help="fewer runs")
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
