"""Time and memory of one large 3D solve, against a declared budget.

A clamped cube with a shear load on the far side, solved by the same
``TorchFemBackend3D`` that ``fem.solve_3d_solid`` uses. With the default ``--n 69`` it
has 1.03 million unknowns::

    python scripts/benchmark_million_dof_3d.py --json million.json

The script fails when the solve does not converge or goes over ``--budget-s`` or
``--budget-gb``. The result is checked against the same cube on a mesh of an eighth of
the elements.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path
from typing import Any

from piginot.certify.part_check import neo_hookean_material_spec
from piginot.fem.backend_3d import (
    DirichletBC3D,
    FemRequest3D,
    TorchFemBackend3D,
    TractionBC3D,
)
from piginot.geometry.mesh3d import make_brick_tet4_mesh

EDGE_MM = 100.0
MODULUS_MPA = 210_000.0
SHEAR_MPA = 100.0


def _peak_memory_gb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(peak) / (1024.0**3 if sys.platform == "darwin" else 1024.0**2)


def solve_cube(n: int) -> dict[str, Any]:
    """Solve the cube with ``n`` elements along each edge."""
    t0 = time.perf_counter()
    mesh = make_brick_tet4_mesh(EDGE_MM, EDGE_MM, EDGE_MM, n, n, n)
    meshed = time.perf_counter() - t0
    result = TorchFemBackend3D().solve(
        FemRequest3D(
            request_id=f"cube-{n}",
            mesh=mesh,
            material=neo_hookean_material_spec(MODULUS_MPA, 0.3),
            dirichlet_bcs=(
                DirichletBC3D("wall", ("x_min",), ("x", "y", "z"), (0.0, 0.0, 0.0)),
            ),
            traction_bcs=(TractionBC3D("shear", ("x_max",), (0.0, 0.0, SHEAR_MPA)),),
            load_steps=1,
            # Rounding alone leaves a residual that grows with the stiffness and the mesh.
            solver_tolerance=1.0e-6 * SHEAR_MPA * EDGE_MM**2,
        )
    )
    return {
        "elements_per_edge": n,
        "unknowns": 3 * len(mesh.nodes),
        "tetrahedra": len(mesh.cells),
        "converged": result.converged,
        "reason": result.reason,
        "newton_iterations": result.total_newton_iterations,
        "linear_solver": dict(result.linear_solver_stats or {}),
        "max_displacement_mm": result.max_displacement_mm,
        "mesh_s": meshed,
        "solve_s": result.wall_time_s,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=69, help="elements along an edge")
    parser.add_argument("--budget-s", type=float, default=600.0)
    parser.add_argument("--budget-gb", type=float, default=12.0)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    coarse = solve_cube(max(args.n // 2, 1))
    large = solve_cube(args.n)
    memory = _peak_memory_gb()
    change = abs(large["max_displacement_mm"] / coarse["max_displacement_mm"] - 1.0)
    ok = bool(
        large["converged"]
        and large["solve_s"] <= args.budget_s
        and memory <= args.budget_gb
        and change <= 0.05
    )
    document = {
        "schema": "formamech.benchmark-million-dof-3d-v1",
        "machine": {
            "cpu_count": os.cpu_count(),
            "threads": os.environ.get("OMP_NUM_THREADS"),
            "platform": platform.platform(),
        },
        "budget": {"solve_s": args.budget_s, "memory_gb": args.budget_gb},
        "coarse": coarse,
        "large": large,
        "peak_memory_gb": memory,
        "displacement_change_from_coarse": change,
        "within_budget": ok,
    }
    text = json.dumps(document, indent=2)
    print(text)
    if args.json is not None:
        args.json.write_text(text + "\n", encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
