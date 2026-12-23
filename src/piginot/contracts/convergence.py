"""How an iterative solve ended, in one vocabulary for every nonlinear solver.

A solver records each load increment with a :class:`ConvergenceRecorder` and
attaches the resulting :class:`ConvergenceReport` to its result. The report says
whether the equations were solved, how far along the load path, and what stopped
the solve when it did not get to the end. It says nothing about whether the model
is right: claim levels stay with :class:`~piginot.contracts.ClaimLevel`.

Pure Python, like the other contracts: no numerical libraries.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Any, Final

CONVERGENCE_REPORT_SCHEMA: Final = "piginot.convergence-report-v1"
#: A result that should carry a report and does not.
UNREPORTED_ERROR_CODE: Final = "CONVERGENCE_NOT_REPORTED"

# A document stays small enough to travel with a result: the residuals of the last
# increments (the ones that tell why a solve stopped), and one row per increment.
_MAX_RESIDUALS_IN_DOCUMENT: Final = 400
_MAX_INCREMENTS_IN_DOCUMENT: Final = 1000


class SolveStatus(StrEnum):
    """How a nonlinear solve ended."""

    CONVERGED = "converged"
    CONVERGED_WITH_CUTBACKS = "converged_with_cutbacks"
    STALLED_MAX_ITER = "stalled_max_iter"
    DIVERGED = "diverged"
    PARTIAL_LOAD_PATH = "partial_load_path"
    REFUSED = "refused"


class StopCause(StrEnum):
    """What ended a solve before the end of its load path."""

    MAX_ITER = "max_iter"
    DIVERGED = "diverged"
    LOAD_LIMITED = "load_limited"
    REFUSED = "refused"
    TIME_LIMIT = "time_limit"


_SOLVED: Final = frozenset({SolveStatus.CONVERGED, SolveStatus.CONVERGED_WITH_CUTBACKS})
_STATUS_OF_CAUSE: Final = {
    StopCause.MAX_ITER: SolveStatus.STALLED_MAX_ITER,
    StopCause.DIVERGED: SolveStatus.DIVERGED,
    StopCause.LOAD_LIMITED: SolveStatus.PARTIAL_LOAD_PATH,
    StopCause.REFUSED: SolveStatus.REFUSED,
    StopCause.TIME_LIMIT: SolveStatus.PARTIAL_LOAD_PATH,
}
_ERROR_CODES: Final = {
    SolveStatus.CONVERGED: None,
    SolveStatus.CONVERGED_WITH_CUTBACKS: None,
    SolveStatus.STALLED_MAX_ITER: "NONLINEAR_MAX_ITER",
    SolveStatus.DIVERGED: "NONLINEAR_DIVERGED",
    SolveStatus.PARTIAL_LOAD_PATH: "LOAD_PATH_INCOMPLETE",
    SolveStatus.REFUSED: "SOLVE_REFUSED",
}


def _number(value: float) -> float | None:
    """Six significant digits, and null for what JSON has no number for."""
    return float(f"{value:.6g}") if math.isfinite(value) else None


@dataclass(frozen=True, slots=True)
class IncrementRecord:
    """One load (or time) increment.

    ``residuals`` are divided by the tolerance of their own check, so 1 or less is
    solved whatever unit the solver works in. ``changes`` are the norms of the
    solution updates, in the solver's unit.
    """

    load_factor: float
    converged: bool
    residuals: tuple[float, ...] = ()
    changes: tuple[float, ...] = ()
    cutbacks: int = 0


@dataclass(frozen=True, slots=True)
class ConvergenceReport:
    """Outcome of a nonlinear solve over its whole load path.

    ``last_converged_load_factor`` is the fraction of the load (or of the simulated
    time) up to which every increment was solved. With ``partial_load_path`` the
    returned fields are that last solved state; with ``stalled_max_iter`` and
    ``diverged`` they are not a solution at all.
    """

    solver: str
    status: SolveStatus
    reason: str
    last_converged_load_factor: float
    increments: tuple[IncrementRecord, ...] = ()
    stopped_by: StopCause | None = None
    irreversibility_violations: int | None = None
    energy_balance_error_rel: float | None = None

    def __post_init__(self) -> None:
        if not self.solver:
            raise ValueError("solver must name the solver that ran")
        if not math.isfinite(self.last_converged_load_factor):
            raise ValueError("last_converged_load_factor must be finite")
        if (self.status in _SOLVED) != (self.stopped_by is None):
            raise ValueError(
                "stopped_by must be set exactly when the solve did not converge"
            )

    @property
    def converged(self) -> bool:
        return self.status in _SOLVED

    @property
    def error_code(self) -> str | None:
        return _ERROR_CODES[self.status]

    @property
    def cutbacks(self) -> int:
        return sum(i.cutbacks for i in self.increments)

    @property
    def total_iterations(self) -> int:
        return sum(len(i.residuals) for i in self.increments)

    @classmethod
    def from_flag(
        cls,
        solver: str,
        *,
        converged: bool,
        reason: str,
        cause: StopCause = StopCause.DIVERGED,
    ) -> ConvergenceReport:
        """Report of a solver that only says whether it converged (an external one)."""
        return cls(
            solver=solver,
            status=SolveStatus.CONVERGED if converged else _STATUS_OF_CAUSE[cause],
            reason=reason,
            last_converged_load_factor=1.0 if converged else 0.0,
            stopped_by=None if converged else cause,
        )

    def document(self) -> dict[str, Any]:
        shown = self.increments[-_MAX_INCREMENTS_IN_DOCUMENT:]
        first_shown = len(self.increments) - len(shown)
        history: list[dict[str, Any]] = []
        room = _MAX_RESIDUALS_IN_DOCUMENT
        for index in range(len(self.increments) - 1, -1, -1):
            inc = self.increments[index]
            if history and len(inc.residuals) > room:
                break
            residuals = inc.residuals[-_MAX_RESIDUALS_IN_DOCUMENT:]
            room -= len(residuals)
            history.append(
                {
                    "increment": index + 1,
                    "load_factor": _number(inc.load_factor),
                    "converged": inc.converged,
                    "residuals": [_number(r) for r in residuals],
                    "changes": [
                        _number(c) for c in inc.changes[-_MAX_RESIDUALS_IN_DOCUMENT:]
                    ],
                }
            )
        history.reverse()
        return {
            "schema": CONVERGENCE_REPORT_SCHEMA,
            "solver": self.solver,
            "status": self.status.value,
            "converged": self.converged,
            "error_code": self.error_code,
            "stopped_by": None if self.stopped_by is None else self.stopped_by.value,
            "reason": self.reason,
            "last_converged_load_factor": _number(self.last_converged_load_factor),
            "total_iterations": self.total_iterations,
            "cutbacks": self.cutbacks,
            "irreversibility_violations": self.irreversibility_violations,
            "energy_balance_error_rel": (
                None
                if self.energy_balance_error_rel is None
                else _number(self.energy_balance_error_rel)
            ),
            "increments": {
                "first": first_shown + 1,
                "load_factor": [_number(i.load_factor) for i in shown],
                "converged": [i.converged for i in shown],
                "iterations": [len(i.residuals) for i in shown],
                "final_residual": [
                    _number(i.residuals[-1]) if i.residuals else None for i in shown
                ],
                "cutbacks": [i.cutbacks for i in shown],
            },
            "residual_history": history,
        }


class ConvergenceRecorder:
    """Collects the increments of a solve while it runs.

    A solver calls :meth:`start` for each load increment, :meth:`residual` for each
    check of its equations, and then either :meth:`accept` or :meth:`stop`. An
    increment left without either counts as not solved, so a loop that simply runs
    out of iterations can not end up as converged.
    """

    __slots__ = (
        "_cause",
        "_changes",
        "_cutbacks",
        "_load_factor",
        "_open",
        "_reason",
        "_records",
        "_residuals",
        "solver",
    )

    def __init__(
        self, solver: str, *, resume_from: ConvergenceReport | None = None
    ) -> None:
        """``resume_from`` keeps the solved increments of the run that is continued."""
        self.solver = solver
        self._records: list[IncrementRecord] = []
        if resume_from is not None:
            for record in resume_from.increments:
                if not record.converged:
                    break
                self._records.append(record)
        self._cause: StopCause | None = None
        self._reason = ""
        self._open = False
        self._load_factor = 0.0
        self._residuals: list[float] = []
        self._changes: list[float] = []
        self._cutbacks = 0

    @property
    def last_converged_load_factor(self) -> float:
        """End of the unbroken run of solved increments from the start."""
        reached = 0.0
        for record in self._records:
            if not record.converged:
                break
            reached = record.load_factor
        return reached

    def start(self, load_factor: float) -> None:
        if self._open:
            self._close(converged=False)
        self._open = True
        self._load_factor = float(load_factor)
        self._residuals = []
        self._changes = []
        self._cutbacks = 0

    def residual(self, value: float, tolerance: float) -> None:
        """One check of the equations: ``value`` is solved at or below ``tolerance``."""
        self._residuals.append(
            float(value) / float(tolerance) if tolerance > 0.0 else math.inf
        )

    def change(self, value: float) -> None:
        self._changes.append(float(value))

    def cutback(self, load_factor: float | None = None) -> None:
        """The increment is tried again with less load (up to ``load_factor``)."""
        self._cutbacks += 1
        if load_factor is not None:
            self._load_factor = float(load_factor)

    def accept(self, load_factor: float | None = None) -> None:
        """The increment is solved, up to ``load_factor`` where that is only known now."""
        if load_factor is not None:
            self._load_factor = float(load_factor)
        self._close(converged=True)

    def stop(self, cause: StopCause, reason: str) -> None:
        """End the solve here. The first call decides: later ones do not hide it."""
        if self._open:
            self._close(converged=False)
        if self._cause is None:
            self._cause = cause
            self._reason = reason

    def mark(self) -> int:
        """The present place in the record, for :meth:`rewind`."""
        return len(self._records)

    def rewind(self, mark: int) -> None:
        """Forget the increments since ``mark``: the caller took them back."""
        if self._open:
            self._close(converged=False)
        del self._records[mark:]

    def complete(self) -> None:
        """The caller ended the load path here, where its length was not known before.

        The load factors then count from the start to the last solved increment.
        """
        end = self.last_converged_load_factor
        if end > 0.0:
            self._records = [
                replace(r, load_factor=r.load_factor / end) for r in self._records
            ]

    def _close(self, *, converged: bool) -> None:
        self._records.append(
            IncrementRecord(
                load_factor=self._load_factor,
                converged=converged,
                residuals=tuple(self._residuals),
                changes=tuple(self._changes),
                cutbacks=self._cutbacks,
            )
        )
        self._open = False

    def report(
        self,
        *,
        returns_last_solved_state: bool = False,
        irreversibility_violations: int | None = None,
        energy_balance_error_rel: float | None = None,
    ) -> ConvergenceReport:
        """The report of everything recorded so far.

        ``returns_last_solved_state`` says that the solver hands back the last state
        it solved instead of the iterate it stopped at. Such a result is usable up to
        that load, so it reports ``partial_load_path``.
        """
        if self._open:
            self._close(converged=False)
        cause, reason = self._cause, self._reason
        if cause is None and not self._records:
            cause, reason = StopCause.REFUSED, "no load increment was solved"
        if cause is None and not all(r.converged for r in self._records):
            cause = StopCause.MAX_ITER
            reason = "an increment ended without meeting its tolerance"
        reached = self.last_converged_load_factor
        if cause is None:
            cut = any(r.cutbacks for r in self._records)
            status = (
                SolveStatus.CONVERGED_WITH_CUTBACKS if cut else SolveStatus.CONVERGED
            )
            reason = "converged"
        elif returns_last_solved_state and reached > 0.0:
            status = SolveStatus.PARTIAL_LOAD_PATH
        else:
            status = _STATUS_OF_CAUSE[cause]
        return ConvergenceReport(
            solver=self.solver,
            status=status,
            reason=reason,
            last_converged_load_factor=reached,
            increments=tuple(self._records),
            stopped_by=cause,
            irreversibility_violations=irreversibility_violations,
            energy_balance_error_rel=energy_balance_error_rel,
        )


class SolveNotConvergedError(RuntimeError):
    """A solve that a caller can not go on without did not converge."""

    def __init__(self, message: str, report: ConvergenceReport | None) -> None:
        super().__init__(message)
        self.report = report

    @property
    def error_code(self) -> str:
        code = None if self.report is None else self.report.error_code
        return UNREPORTED_ERROR_CODE if code is None else code


def worst_report(
    reports: Mapping[str, ConvergenceReport],
) -> tuple[str, ConvergenceReport]:
    """The solve that decides a result made of several: the first that failed.

    ``reports`` maps a name for each solve (a depth, a load case) to its report.
    """
    if not reports:
        raise ValueError("reports must not be empty")
    for name, report in reports.items():
        if not report.converged:
            return name, report
    return next(
        (
            (name, report)
            for name, report in reports.items()
            if report.status is SolveStatus.CONVERGED_WITH_CUTBACKS
        ),
        list(reports.items())[-1],
    )


__all__ = (
    "CONVERGENCE_REPORT_SCHEMA",
    "UNREPORTED_ERROR_CODE",
    "ConvergenceRecorder",
    "ConvergenceReport",
    "IncrementRecord",
    "SolveNotConvergedError",
    "SolveStatus",
    "StopCause",
    "worst_report",
)
