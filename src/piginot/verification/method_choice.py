"""Which way of answering many loads is the cheapest that is still accurate enough.

The candidates are the solver itself, the solver started from a prediction, and models that
answer without a solve. Each has a time per load, and a model has an error band that was
measured against the solver. A model counts when that band is within the tolerance. Among
those that count, the one with the least time for all the loads wins. Times that are about
the same are a tie, which the solver wins, and then the narrower band.
:func:`~piginot.verification.amortization.reuse_decision` asks the same question for a
surrogate after a design was revised.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

#: Times within this factor of the least are the same: a timer is not steadier than that.
_ABOUT_THE_SAME: Final = 1.1


@dataclass(frozen=True, slots=True)
class MethodCandidate:
    name: str
    seconds_per_load: float = 0.0
    #: Widest error band relative to the answer. ``None`` for the solver, which is what the
    #: bands are measured against.
    band: float | None = None
    #: Share of the loads that the solver still has to take.
    fallback_rate: float = 0.0
    #: Why it cannot be used at all, if so.
    unavailable: str = ""


@dataclass(frozen=True, slots=True)
class MethodChoice:
    chosen: str
    tolerance: float
    expected_loads: int
    #: Each candidate, in the order given: whether it counts and what all the loads take.
    rows: tuple[dict[str, Any], ...]
    #: Loads after which the solves spent on measuring have paid off, for a model.
    break_even_loads: float | None


def error_within(errors: Sequence[float], coverage: float) -> float:
    """The error that the ``coverage`` share of the loads stays within."""
    ordered = sorted(errors)
    return ordered[max(math.ceil(coverage * len(ordered) - 1.0e-9) - 1, 0)]


def pick_model(
    errors: Mapping[str, float], seconds: Mapping[str, float], *, tolerance: float
) -> str:
    """Which model to test on new loads, from what is known before they are solved.

    The cheapest of those that ``errors`` puts within ``tolerance``, or the closest one
    when none is. Its bands then come from loads that played no part in picking it, so
    they need no allowance for the choice.
    """
    within = [name for name, error in errors.items() if error <= tolerance]
    if not within:
        return min(errors, key=errors.__getitem__)
    least = min(seconds[name] for name in within)
    tied = [name for name in within if seconds[name] <= _ABOUT_THE_SAME * least]
    return min(tied, key=errors.__getitem__)


def worth_measuring(
    expected_loads: int, *, solves_to_measure: int, solve_share: float = 1.0
) -> bool:
    """Whether measuring a model can cost less than solving every load.

    ``solve_share`` is what one load costs the solver, as a share of a plain solve.
    """
    return expected_loads * solve_share > solves_to_measure


def choose_method(
    candidates: Sequence[MethodCandidate],
    *,
    tolerance: float,
    expected_loads: int,
    fallback_seconds: float = 0.0,
    measurement_seconds: float = 0.0,
    baseline_seconds: float | None = None,
) -> MethodChoice:
    """The candidate with the least time for ``expected_loads``, within ``tolerance``.

    ``fallback_seconds`` is what a load takes that a model leaves to the solver.
    ``baseline_seconds`` is what a load takes without measuring anything, which is what the
    ``measurement_seconds`` are won back from. By default a plain solve.
    """
    if not (math.isfinite(tolerance) and tolerance > 0.0):
        raise ValueError("tolerance must be finite and above 0")
    if expected_loads < 1:
        raise ValueError("expected_loads must be at least 1")

    rows: list[dict[str, Any]] = []
    counted: list[tuple[float, bool, float, int]] = []
    for i, c in enumerate(candidates):
        why_not = c.unavailable
        if not why_not and c.band is not None and c.band > tolerance:
            why_not = (
                f"its error band of ±{_percent(c.band)} is wider than the "
                f"±{_percent(tolerance)} asked for"
            )
        per_load = c.seconds_per_load + c.fallback_rate * fallback_seconds
        total = None if c.unavailable else expected_loads * per_load
        rows.append(
            {
                "method": c.name,
                "admissible": not why_not,
                "why_not": why_not,
                "band": c.band,
                "seconds_per_load": None if c.unavailable else per_load,
                "total_seconds": total,
            }
        )
        if not why_not and total is not None:
            counted.append((total, c.band is not None, c.band or 0.0, i))
    if not counted:
        raise ValueError("no method is accurate enough, not even the solver")
    least = min(total for total, *_ in counted)
    tied = [c for c in counted if c[0] <= _ABOUT_THE_SAME * least]
    best = rows[min(tied, key=lambda c: (c[1], c[2], c[0], c[3]))[3]]

    break_even = None
    if baseline_seconds is None:
        solver = next((r for r in rows if r["method"] == "fem"), None)
        baseline_seconds = None if solver is None else solver["seconds_per_load"]
    if (
        best["band"] is not None
        and baseline_seconds is not None
        and measurement_seconds > 0.0
    ):
        saved = baseline_seconds - best["seconds_per_load"]
        if saved > 0.0:
            break_even = measurement_seconds / saved
    return MethodChoice(
        chosen=best["method"],
        tolerance=float(tolerance),
        expected_loads=int(expected_loads),
        rows=tuple(rows),
        break_even_loads=break_even,
    )


def _percent(share: float) -> str:
    return f"{float(f'{share * 100:.2g}'):g} %"


__all__ = (
    "MethodCandidate",
    "MethodChoice",
    "choose_method",
    "error_within",
    "pick_model",
    "worth_measuring",
)
