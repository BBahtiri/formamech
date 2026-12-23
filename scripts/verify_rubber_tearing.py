"""A cut in rubber that tears on, beside the energy that a sharp one gives off.

Two comparisons for what ``multiphysics.solve_phase_field_fracture_3d`` does with a rubber
part:

* a wide strip, cut along its middle, whose tear energy is the energy of the strip far from
  the cut (Rivlin and Thomas, J. Polym. Sci. 10, 1953),
* a sheet with a cut in its edge, pulled at its ends. The load at which a sharp cut tears on
  follows from two solves of the sheet with cuts of slightly different lengths.

Takes about twenty minutes; ``--only`` runs one of them.

    python -m scripts.verify_rubber_tearing --out docs/assets/validation/rubber_tearing_check.json
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, Final

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.optimize import minimize_scalar

from piginot.contracts import CanonicalQuantity, MaterialSpec, Unit
from piginot.fem.backend_3d import DirichletBC3D, TractionBC3D
from piginot.geometry.mesh3d import make_brick_tet4_mesh, make_brick_tet10_mesh
from piginot.physics import energy_density
from piginot.stateful.crack_mesh_3d import FlatCrack
from piginot.stateful.crack_models import CrackLaw, CrackModel
from piginot.stateful.crack_rubber import CrackedRubber
from piginot.stateful.crack_tearing_3d import TearingBody3D, TearPath3D
from piginot.stateful.part_tearing_3d import TEAR_CONFIG, tear_part
from scripts.verify_crack_growth import held, mesh_of, slab, spaced, through

FloatArray = NDArray[np.float64]

#: Shear modulus 1 MPa, Poisson's ratio 0.49, neo-Hookean.
RUBBER: Final = MaterialSpec(
    name="rubber",
    model="yeoh",
    properties={
        "c10": CanonicalQuantity(0.5, Unit.MPA),
        "c20": CanonicalQuantity(0.0, Unit.MPA),
        "c30": CanonicalQuantity(0.0, Unit.MPA),
        "bulk_modulus": CanonicalQuantity(149.0 / 3.0, Unit.MPA),
    },
)


def _energy_of_even_strip(stretch: float) -> float:
    """Energy density (MPa) of a wide strip, free to get thinner."""

    def energy(thin: float) -> float:
        f = torch.diag(torch.tensor([1.0, stretch, thin], dtype=torch.float64))
        return float(energy_density(f[None], RUBBER)[0])

    return float(minimize_scalar(energy, bounds=(0.3, 1.1), method="bounded").fun)


def strip(quick: bool) -> dict[str, Any]:
    """Half of a strip 2 mm high whose cut runs along the middle."""
    cut, thickness, stretch = 1.0, 0.1, 1.5
    tear_energy = 2.0 * _energy_of_even_strip(stretch)
    rows = []
    for length in (0.3,) if quick else (0.3, 0.2):
        size = length / 3.0
        mesh = make_brick_tet4_mesh(
            4.0, 1.0, thickness, round(4.0 / size), round(1.0 / size), 1
        )
        body = TearingBody3D(
            mesh,
            CrackedRubber(RUBBER),
            CrackLaw(3.0, 0.3, tear_energy, length, CrackModel.AT1),
            dirichlet_bcs=[
                held("y_min", "y"),
                held("z_min", "z"),
                DirichletBC3D("grip", ("y_max",), ("x", "y"), (0.0, stretch - 1.0)),
            ],
        )
        at = np.asarray(mesh.nodes)
        broken = (at[:, 1] < 1.1 * size) & (at[:, 0] <= cut + 1.0e-9)
        path = TearPath3D(body, TEAR_CONFIG, cracked=broken.astype(float))
        paid = []
        while path.advance():
            point = path.points[-1]
            grown = point.crack_energy_n_mm / (0.5 * thickness * tear_energy)
            now = 1.0 + (stretch - 1.0) * point.load_factor
            if grown > 1.5 * length:
                paid.append(2.0 * _energy_of_even_strip(now) / tear_energy)
            if grown > 1.0:
                break
        last = path.points[-1]
        lost = last.work_n_mm - last.elastic_energy_n_mm - last.crack_energy_n_mm
        rows.append(
            {
                "length_scale_mm": length,
                "nodes": len(at),
                "tear_energy_n_per_mm": tear_energy,
                "energy_of_strip_over_tear_energy": [min(paid), max(paid)],
                "energy_balance_error_rel": abs(lost) / last.work_n_mm,
            }
        )
        print(f"  {length} mm: {min(paid):.3f} to {max(paid):.3f}")
    return {"runs": rows}


# -- a sheet with a cut in its edge ----------------------------------------------------

#: Length, width and thickness (mm) of the sheet, and its tear energy (N/mm).
LONG, WIDE, THICK, TEAR_ENERGY = 60.0, 30.0, 4.0, 5.0


def _energy_with_sharp_cut(
    depth: float, size: float, stresses: FloatArray
) -> FloatArray:
    """Energy (N mm) of the pulled sheet and its load, for each stress (MPa)."""
    x = spaced((0.0, 0.5 * LONG), (0.0, 1.2), size, 5.0)
    y = through(spaced((0.0, WIDE), (depth - 1.2, depth + 1.2), size, 3.0), depth)
    # Half of the sheet, held where it is not cut.
    mesh = mesh_of(
        *slab(x, y, np.asarray((0.0, THICK))),
        {
            "ahead": lambda at, _: (at[:, 0] < 1.0e-9) & (at[:, 1] > depth - 1.0e-6),
            "grip": lambda at, _: at[:, 0] > 0.5 * LONG - 1.0e-9,
        },
    )
    body = TearingBody3D(
        mesh,
        CrackedRubber(RUBBER),
        CrackLaw(3.0, 0.3, TEAR_ENERGY, 1.0, CrackModel.AT1),
        dirichlet_bcs=[held("ahead", "x"), held("grip", "yz")],
        traction_bcs=[TractionBC3D("pull", ("grip",), (1.0, 0.0, 0.0))],
    )
    whole = np.zeros(len(body.nodes))
    u, out = np.zeros(3 * len(body.curved_nodes)), []
    for stress in stresses:
        u, off = body.equilibrium(
            u, whole, float(stress), tolerance=1.0e-6, corrections=30
        )
        if off > 1.0e-6:
            raise RuntimeError(f"no equilibrium at {stress} MPa: {off:.1e}")
        out.append(body.elastic_energy(u, whole)[0] - stress * float(body.load @ u))
    return 2.0 * np.asarray(out)


def _load_of_sharp_cut(depth: float) -> float:
    """Load (N) at which a sharp cut gives off the tear energy."""
    stresses, apart = np.linspace(0.05, 0.95, 19), 0.5
    shorter, longer = (
        _energy_with_sharp_cut(depth + side * apart / 2.0, 0.35, stresses)
        for side in (-1.0, 1.0)
    )
    given_off = (shorter - longer) / (apart * THICK)
    if not given_off[0] < TEAR_ENERGY < given_off[-1]:
        raise RuntimeError(f"the sheet tears outside of the stresses: {given_off}")
    return float(np.interp(TEAR_ENERGY, given_off, stresses)) * WIDE * THICK


def _torn_sheet(depth: float, max_nodes: int) -> dict[str, Any]:
    """The sheet as a part of a project has it, beside one with a sharp cut."""
    sharp = _load_of_sharp_cut(depth)
    torn = tear_part(
        make_brick_tet10_mesh(LONG, WIDE, THICK, 12, 6, 1),
        RUBBER,
        TEAR_ENERGY,
        dirichlet_bcs=[held("x_min")],
        traction_bcs=[TractionBC3D("pull", ("x_max",), (1.0, 0.0, 0.0))],
        # The edge of a large disc is straight.
        cut=FlatCrack((0.5 * LONG, depth - 200.0, 0.5 * THICK), (1.0, 0.0, 0.0), 200.0),
        max_nodes=max_nodes,
    )
    found = torn.findings
    if not found["highest_load_known"]:
        raise RuntimeError(torn.result.convergence.reason)
    row = {
        "cut_mm": depth,
        "length_scale_mm": found["length_scale_mm"],
        "nodes": found["nodes"],
        "tears_at_n": found["highest_load_n"],
        "sharp_cut_n": sharp,
        "of_sharp_cut": found["highest_load_n"] / sharp,
        "longer_by_mm": found["movement_at_highest_load_mm"],
        "energy_balance_error_rel": torn.result.energy_balance_error_rel,
    }
    print(
        f"  {depth} mm, {row['nodes']} nodes: {row['tears_at_n']:.1f} N, "
        f"{row['of_sharp_cut']:.3f}"
    )
    return row


def sheet(quick: bool) -> dict[str, Any]:
    """A shallow cut on two meshes, and a deeper one."""
    runs = [(5.0, 1_000), (5.0, 1_500), (9.0, 1_500)]
    return {
        "tear_energy_n_per_mm": TEAR_ENERGY,
        "runs": [_torn_sheet(*run) for run in (runs[:1] if quick else runs)],
    }


CASES: dict[str, Callable[[bool], dict[str, Any]]] = {"strip": strip, "sheet": sheet}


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
