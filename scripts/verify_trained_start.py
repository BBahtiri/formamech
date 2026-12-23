"""What a trained start saves, on parts and loads the solver was not taught.

Teaches the solver a bracket as ``surrogate.teach_solver_3d`` does, then solves members of
its family that were held out, from the undeformed part and from the prediction, and writes
how the two compare. Takes a few minutes for each case; ``--only`` runs one of them.

    python scripts/verify_trained_start.py --out docs/assets/validation/trained_start_check.json
"""

from __future__ import annotations

import argparse
import json
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from piginot.cad.importing_3d import generate_3d_l_bracket_step, import_cad_3d
from piginot.contracts import MaterialSpec, Quantity, Unit
from piginot.fem.backend_3d import (
    DirichletBC3D,
    FemRequest3D,
    TorchFemBackend3D,
    TractionBC3D,
)
from piginot.fem.part_family_3d import PartFamily, PartMembers
from piginot.geometry.mesh3d import CanonicalMesh3D, CellType3D
from piginot.serving.trained_start_3d import TrainedStartSolver
from piginot.training.part_model_3d import (
    summary_of,
    train_part_model,
)

#: End faces of the bracket: held and pushed.
HELD, PUSHED, PUSHED_AREA_MM2 = "face-0004", "face-0006", 120.0


def _bracket(size_mm: float) -> CanonicalMesh3D:
    with tempfile.TemporaryDirectory() as folder:
        step = Path(folder) / "bracket.step"
        generate_3d_l_bracket_step(step)
        return import_cad_3d(
            step, mesh_size_mm=size_mm, element_type=CellType3D.TET10
        ).mesh


def bracket_request(
    modulus_mpa: float, poisson: float, push_n: float, size_mm: float = 8.0
) -> FemRequest3D:
    material = MaterialSpec(
        name="bracket",
        model="compressible_neo_hookean",
        properties={
            "elastic_modulus": Quantity(modulus_mpa, Unit.MPA).to_canonical(),
            "poisson_ratio": Quantity(poisson, Unit.ONE).to_canonical(),
        },
    )
    return FemRequest3D(
        request_id="bracket",
        mesh=_bracket(size_mm),
        material=material,
        dirichlet_bcs=(DirichletBC3D("held", (HELD,), ("x", "y", "z"), (0.0,) * 3),),
        traction_bcs=(
            TractionBC3D("push", (PUSHED,), (0.0, -push_n / PUSHED_AREA_MM2, 0.0)),
        ),
        load_steps=2,
    )


def _report(name: str, training: dict[str, Any]) -> dict[str, Any]:
    tried = training["held_out"]
    ratios = [t["cold_iterations"] / t["trained_iterations"] for t in tried]
    found = {
        "nodes": training["nodes"],
        "family": training["family"],
        "training_solves": training["solves"],
        "training_seconds": round(training["seconds"], 1),
        "held_out": len(tried),
        **{
            k: training[k]
            for k in (
                "median_cold_iterations",
                "median_trained_iterations",
                "median_prediction_error",
                "largest_difference",
                "convergence_lost",
            )
        },
        "median_times_fewer": float(np.median(ratios)),
        "least_times_fewer": min(ratios),
        "median_cold_seconds": float(np.median([t["cold_seconds"] for t in tried])),
        "median_trained_seconds": float(
            np.median([t["trained_seconds"] for t in tried])
        ),
        "largest_displacement_mm": max(t["max_displacement_mm"] or 0.0 for t in tried),
        "not_started_from_model": sum(
            t["started_from"] != "trained_model" for t in tried
        ),
    }
    print(name, json.dumps(found, indent=2), flush=True)
    return found


def _taught(base: FemRequest3D, family: PartFamily, held_out: int) -> dict[str, Any]:
    return dict(train_part_model(base, family=family, held_out=held_out).training)


def rubber_loads(held_out: int) -> dict[str, Any]:
    """A rubber bracket that bends far, under loads of changing size and direction."""
    return _report(
        "rubber_loads", _taught(bracket_request(3.0, 0.4, 2.5), PartFamily(), held_out)
    )


def rubber_shapes(held_out: int) -> dict[str, Any]:
    """The same with its length, width and height changing as well."""
    family = PartFamily(proportions=0.1)
    return _report(
        "rubber_shapes", _taught(bracket_request(3.0, 0.4, 2.5), family, held_out)
    )


def stiff_plastic(held_out: int) -> dict[str, Any]:
    """A bracket of a stiff plastic that hardly moves: there is less to save."""
    return _report(
        "stiff_plastic",
        _taught(bracket_request(2400.0, 0.38, 100.0), PartFamily(), held_out),
    )


def finer_mesh(held_out: int) -> dict[str, Any]:
    """Taught on a coarse mesh, used on one with about three times the nodes."""
    model = train_part_model(bracket_request(3.0, 0.4, 2.5), held_out=1)
    fine = bracket_request(3.0, 0.4, 2.5, size_mm=3.0)
    members = PartMembers(fine, PartFamily(), seed=1)
    count = max(held_out // 5, 2)
    tried = []
    plain = TorchFemBackend3D()
    for i, place in enumerate(members.places(count)):
        member = members.member(place, f"fine-{i}")
        cold = plain.solve(member)
        warm = TrainedStartSolver(plain, model).solve(member)
        there = np.asarray(cold.nodal_displacement)
        size = float(np.linalg.norm(there))
        off = model.predict(member).displacement_mm - there
        assert warm.start is not None
        tried.append(
            {
                "cold_converged": cold.converged,
                "trained_converged": warm.converged,
                "cold_iterations": cold.total_newton_iterations,
                "trained_iterations": warm.total_newton_iterations,
                "cold_seconds": cold.wall_time_s,
                "trained_seconds": warm.wall_time_s,
                "started_from": warm.start["from"],
                "prediction_error": float(np.linalg.norm(off)) / size,
                "difference": float(np.linalg.norm(warm.nodal_displacement - there))
                / size,
                "max_displacement_mm": cold.max_displacement_mm,
            }
        )
    return {
        **_report(
            "finer_mesh",
            {**model.training, **summary_of(tried), "nodes": len(fine.mesh.nodes)},
        ),
        "taught_on_nodes": model.training["nodes"],
    }


CASES: dict[str, Callable[[int], dict[str, Any]]] = {
    "rubber_loads": rubber_loads,
    "rubber_shapes": rubber_shapes,
    "stiff_plastic": stiff_plastic,
    "finer_mesh": finer_mesh,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="JSON file; others in it are kept")
    parser.add_argument("--only", choices=list(CASES), action="append")
    parser.add_argument("--held-out", type=int, default=30)
    args = parser.parse_args()
    for name in args.only or CASES:
        found = CASES[name](args.held_out)
        if args.out is None:
            continue
        kept = (
            json.loads(args.out.read_text(encoding="utf-8"))
            if args.out.exists()
            else {}
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps({**kept, name: found}, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
