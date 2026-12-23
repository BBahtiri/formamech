"""Where Newton starts: at the undeformed part, an earlier solution, or a prediction.

A start changes how many iterations a static solve takes, never what it converges to: the
same equations are solved to the same tolerance. A start that would make things worse is
left out, and a solve that fails from one is repeated from the undeformed part.

Starts are compared by the potential energy of the part under its loads, which is lowest at
the solution. The size of the residual would be the wrong measure. A prediction that is one
percent off leaves ten times the residual of the undeformed part, because a small error in a
stiff direction makes large forces, and still is five iterations away instead of sixteen.
For the same reason a slender part can hold more energy in a prediction that is five percent
off than at rest. A start that knows how far off it is likely to be is tried on its word.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import torch
from numpy.typing import NDArray

from piginot.fem.backend_3d import (
    FemRequest3D,
    FemResult3D,
    Solver3D,
    TorchFemBackend3D,
    assemble_surface_tractions_3d,
    face_node_indices_3d,
)
from piginot.fem.tangent_assembly_3d import MIN_DET_F, deformation_gradient_3d
from piginot.physics import energy_density

FloatArray = NDArray[np.float64]

UNDEFORMED_PART: Final = "undeformed_part"

#: A start this close to the solution, relative to its size, saves iterations.
_CLOSE: Final = 0.1
#: From a start that serves, Newton takes 4 to 11. What it does not reach by then it
#: hardly ever reaches.
_MOST_ITERATIONS: Final = 12


@dataclass(frozen=True, slots=True, eq=False)
class Start:
    """A displacement field to start from, and where it comes from."""

    origin: str
    displacement_mm: FloatArray  # (N, 3)
    #: How far off it is likely to be, relative to its size, where its maker can tell.
    expected_error: float | None = None


class LoadedPart3D:
    """Potential energy of a part under its loads, at any displacement."""

    def __init__(self, request: FemRequest3D) -> None:
        self._material = request.material
        self._cells, self._d_phys, self._w_vol, _ = (
            TorchFemBackend3D()._element_geometry(request.mesh)
        )
        self._load = assemble_surface_tractions_3d(request.mesh, request.traction_bcs)
        self._held = np.zeros(self._load.shape, dtype=bool)
        self._places = np.zeros(self._load.shape, dtype=np.float64)
        for bc in request.dirichlet_bcs:
            nodes = list(face_node_indices_3d(request.mesh, bc.face_tags))
            for axis, value in zip(bc.components, bc.values_mm, strict=True):
                self._held[nodes, "xyz".index(axis)] = True
                self._places[nodes, "xyz".index(axis)] = value

    def on_supports(self, displacement_mm: FloatArray) -> FloatArray:
        """The same field with every held node where its support puts it."""
        return np.where(self._held, self._places, displacement_mm)

    def energy(self, displacement_mm: FloatArray) -> float:
        """Strain energy less the work of the loads. Infinite where it is no state."""
        if not np.all(np.isfinite(displacement_mm)):
            return math.inf
        gradient = deformation_gradient_3d(displacement_mm, self._cells, self._d_phys)
        if not float(np.min(np.linalg.det(gradient))) > MIN_DET_F:
            return math.inf
        with torch.no_grad():
            density = energy_density(torch.from_numpy(gradient), self._material).numpy()
        return float(np.sum(density * self._w_vol)) - float(
            np.sum(self._load * displacement_mm)
        )


def solve_from_best_start(
    solver: Solver3D,
    request: FemRequest3D,
    starts: Sequence[Start],
    *,
    notes: Mapping[str, Any] | None = None,
) -> FemResult3D:
    """Solve from the best of ``starts``, or from the undeformed part.

    The best has the lowest energy. It is used when that is lower than at rest, or when it
    expects to be close to the solution. The result says in ``start`` which one it was and
    what became of the others. ``notes`` are added there.
    """
    part = LoadedPart3D(request)
    at_rest = part.energy(part.on_supports(np.zeros((len(request.mesh.nodes), 3))))
    offered: list[tuple[float, Start]] = []
    for start in starts:
        placed = part.on_supports(
            np.asarray(start.displacement_mm, dtype=np.float64).reshape(-1, 3)
        )
        energy = part.energy(placed)
        close = start.expected_error is not None and start.expected_error <= _CLOSE
        if energy < at_rest or (close and math.isfinite(energy)):
            offered.append((energy, dataclasses.replace(start, displacement_mm=placed)))
    lowest, best = min(offered, key=lambda o: o[0], default=(math.inf, None))
    chosen = None if best is None else best.origin
    left_out = [s.origin for s in starts if s.origin != chosen]
    report: dict[str, Any] = {
        "from": UNDEFORMED_PART,
        "not_used": left_out,
        "repeated_from_undeformed_part": False,
        **(notes or {}),
    }
    if best is None:
        return dataclasses.replace(solver.solve(request), start=report)
    result = solver.solve(
        dataclasses.replace(
            request,
            max_newton_iterations=min(request.max_newton_iterations, _MOST_ITERATIONS),
        ),
        initial_displacement=best.displacement_mm,
    )
    if result.converged:
        report["from"] = best.origin
        solution = part.energy(np.asarray(result.nodal_displacement))
        if solution < 0.0 and at_rest == 0.0:
            # 1 is the solution itself, 0 the undeformed part.
            report["energy_share"] = lowest / solution
        return dataclasses.replace(result, start=report)
    return solve_again_from_rest(
        solver, request, result, {**report, "not_used": [*left_out, best.origin]}
    )


def solve_again_from_rest(
    solver: Solver3D,
    request: FemRequest3D,
    failed: FemResult3D,
    report: Mapping[str, Any],
) -> FemResult3D:
    """Solve from the undeformed part after ``failed``, which started somewhere else.

    A start may only make a solve faster, never decide whether it converges.
    """
    again = solver.solve(request)
    return dataclasses.replace(
        again,
        start={
            **report,
            "from": UNDEFORMED_PART,
            "repeated_from_undeformed_part": True,
            "iterations_lost": failed.total_newton_iterations,
        },
        total_newton_iterations=again.total_newton_iterations
        + failed.total_newton_iterations,
        wall_time_s=again.wall_time_s + failed.wall_time_s,
    )


__all__ = (
    "UNDEFORMED_PART",
    "LoadedPart3D",
    "Start",
    "solve_again_from_rest",
    "solve_from_best_start",
)
