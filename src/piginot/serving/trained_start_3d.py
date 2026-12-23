"""A solver that starts from what it has been taught about the part.

It takes the place of the solver it wraps, so everything that solves the part statically can
use it: the stress analysis, the part check with its held-out loads, the ranking of design
candidates. The answer is that of the wrapped solver, to its tolerance.
"""

from __future__ import annotations

from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from piginot.fem.backend_3d import FemRequest3D, FemResult3D, Solver3D
from piginot.fem.starting_guess_3d import Start, solve_from_best_start
from piginot.serving.part_model_3d import OtherPartError, PartModel3D

FloatArray = NDArray[np.float64]

TRAINED_MODEL: Final = "trained_model"
EARLIER_SOLUTION: Final = "earlier_solution"


class TrainedStartSolver:
    """A :class:`~piginot.fem.backend_3d.Solver3D` with a part model in front."""

    def __init__(self, solver: Solver3D, model: PartModel3D) -> None:
        self._solver = solver
        self._model = model
        self._sha256 = model.sha256
        self.backend_name = solver.backend_name

    def solve(
        self,
        request: FemRequest3D,
        *,
        initial_displacement: FloatArray | None = None,
        snap_proposer: Any = None,
        snap_config: Any = None,
    ) -> FemResult3D:
        """Solve from the best start there is.

        ``initial_displacement`` is one more start to choose from. A call that asks for
        SNAP is passed on as it is.
        """
        if snap_proposer is not None or snap_config is not None:
            return self._solver.solve(
                request,
                initial_displacement=initial_displacement,
                snap_proposer=snap_proposer,
                snap_config=snap_config,
            )
        starts: list[Start] = []
        training = self._model.training
        notes: dict[str, Any] = {
            "model_sha256": self._sha256,
            "median_cold_iterations": training.get("median_cold_iterations"),
            "median_trained_iterations": training.get("median_trained_iterations"),
        }
        try:
            predicted = self._model.predict(request)
        except OtherPartError as exc:
            notes["model_does_not_fit"] = str(exc)
        else:
            starts.append(
                Start(
                    TRAINED_MODEL, predicted.displacement_mm, predicted.expected_error
                )
            )
            notes["outside_training"] = list(predicted.outside)
            notes["expected_error"] = predicted.expected_error
        if initial_displacement is not None:
            starts.append(Start(EARLIER_SOLUTION, initial_displacement))
        return solve_from_best_start(self._solver, request, starts, notes=notes)


__all__ = ("EARLIER_SOLUTION", "TRAINED_MODEL", "TrainedStartSolver")
