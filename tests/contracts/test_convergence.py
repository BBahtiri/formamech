"""The convergence report: a solve that did not finish can not look like one that did."""

from __future__ import annotations

import json
import math

import pytest

from piginot.contracts.convergence import (
    UNREPORTED_ERROR_CODE,
    ConvergenceRecorder,
    ConvergenceReport,
    SolveNotConvergedError,
    SolveStatus,
    StopCause,
    worst_report,
)


def _solved(*load_factors: float) -> ConvergenceRecorder:
    trace = ConvergenceRecorder("s")
    for factor in load_factors:
        trace.start(factor)
        trace.residual(2.0, 1.0)
        trace.change(0.1)
        trace.residual(0.5, 1.0)
        trace.accept()
    return trace


def test_a_solved_path_is_converged() -> None:
    report = _solved(0.5, 1.0).report()
    assert report.converged and report.status is SolveStatus.CONVERGED
    assert report.error_code is None and report.stopped_by is None
    assert report.last_converged_load_factor == 1.0
    assert report.total_iterations == 4 and report.cutbacks == 0


def test_a_cutback_is_named_but_is_still_a_solution() -> None:
    trace = ConvergenceRecorder("s")
    trace.start(1.0)
    trace.cutback(0.5)
    trace.accept()
    trace.start(1.0)
    trace.cutback()
    trace.accept()
    report = trace.report()
    assert report.status is SolveStatus.CONVERGED_WITH_CUTBACKS and report.converged
    assert [i.load_factor for i in report.increments] == [0.5, 1.0]
    assert report.cutbacks == 2 and report.error_code is None


def test_an_increment_left_open_is_not_solved() -> None:
    """A loop that runs out and forgets to say so must not end up as converged."""
    trace = _solved(0.5)
    trace.start(1.0)
    trace.residual(3.0, 1.0)
    report = trace.report()
    assert not report.converged
    assert report.error_code == "NONLINEAR_MAX_ITER"
    assert report.last_converged_load_factor == 0.5

    skipped = ConvergenceRecorder("s")
    skipped.start(0.5)
    skipped.start(1.0)
    skipped.accept()
    assert not skipped.report().converged
    assert skipped.last_converged_load_factor == 0.0


def test_nothing_recorded_is_a_refusal() -> None:
    report = ConvergenceRecorder("s").report()
    assert report.status is SolveStatus.REFUSED
    assert report.error_code == "SOLVE_REFUSED"


@pytest.mark.parametrize(
    ("cause", "code"),
    [
        (StopCause.MAX_ITER, "NONLINEAR_MAX_ITER"),
        (StopCause.DIVERGED, "NONLINEAR_DIVERGED"),
        (StopCause.LOAD_LIMITED, "LOAD_PATH_INCOMPLETE"),
        (StopCause.REFUSED, "SOLVE_REFUSED"),
    ],
)
def test_each_cause_has_its_code(cause: StopCause, code: str) -> None:
    trace = ConvergenceRecorder("s")
    trace.start(1.0)
    trace.stop(cause, "first reason")
    trace.stop(StopCause.MAX_ITER, "a later stop does not hide the first")
    report = trace.report()
    assert report.error_code == code and report.stopped_by is cause
    assert report.reason == "first reason"
    flagged = ConvergenceReport.from_flag("s", converged=False, reason="r", cause=cause)
    assert flagged.error_code == code and flagged.last_converged_load_factor == 0.0


def test_the_last_solved_state_is_a_partial_load_path() -> None:
    trace = _solved(0.25, 0.5)
    trace.start(0.75)
    trace.stop(StopCause.DIVERGED, "folded")
    partial = trace.report(returns_last_solved_state=True)
    assert partial.status is SolveStatus.PARTIAL_LOAD_PATH
    assert partial.error_code == "LOAD_PATH_INCOMPLETE"
    assert partial.stopped_by is StopCause.DIVERGED
    assert partial.last_converged_load_factor == 0.5
    # Without a solved increment there is no partial result to use.
    first = ConvergenceRecorder("s")
    first.start(0.25)
    first.stop(StopCause.DIVERGED, "folded")
    assert first.report(returns_last_solved_state=True).status is SolveStatus.DIVERGED


def test_resuming_keeps_the_solved_increments_only() -> None:
    trace = _solved(0.25, 0.5)
    trace.start(0.75)
    trace.stop(StopCause.MAX_ITER, "ran out")
    again = ConvergenceRecorder("s", resume_from=trace.report())
    again.start(1.0)
    again.accept()
    report = again.report()
    assert report.converged
    assert [i.load_factor for i in report.increments] == [0.25, 0.5, 1.0]


def test_a_path_of_unknown_length_is_rescaled_when_it_ends() -> None:
    trace = _solved(0.1, 0.2)
    trace.complete()
    assert [i.load_factor for i in trace.report().increments] == [0.5, 1.0]
    empty = ConvergenceRecorder("s")
    empty.complete()
    assert empty.report().status is SolveStatus.REFUSED


def test_the_document_is_strict_json_and_stays_small() -> None:
    trace = ConvergenceRecorder("s")
    for k in range(1500):
        trace.start((k + 1) / 2000)
        for value in (9.0, math.inf, 0.123456789):
            trace.residual(value, 1.0)
        trace.accept()
    trace.start(1.0)
    trace.residual(1.0, 0.0)
    trace.stop(StopCause.MAX_ITER, "ran out")
    doc = json.loads(
        json.dumps(
            trace.report(
                irreversibility_violations=0, energy_balance_error_rel=0.0123456789
            ).document(),
            allow_nan=False,
        )
    )
    assert doc["schema"] == "piginot.convergence-report-v1"
    assert doc["increments"]["first"] == 502
    assert len(doc["increments"]["load_factor"]) == 1000
    assert doc["increments"]["converged"][-1] is False
    assert doc["increments"]["final_residual"][-2:] == [0.123457, None]
    assert sum(len(h["residuals"]) for h in doc["residual_history"]) <= 400
    # The increment that failed is always among those whose residuals are shown.
    assert doc["residual_history"][-1]["increment"] == 1501
    assert doc["energy_balance_error_rel"] == 0.0123457


def test_reports_that_contradict_themselves_are_refused() -> None:
    with pytest.raises(ValueError, match="stopped_by"):
        ConvergenceReport(
            "s", SolveStatus.CONVERGED, "", 1.0, stopped_by=StopCause.DIVERGED
        )
    with pytest.raises(ValueError, match="stopped_by"):
        ConvergenceReport("s", SolveStatus.DIVERGED, "", 0.0)
    with pytest.raises(ValueError, match="solver"):
        ConvergenceReport("", SolveStatus.CONVERGED, "", 1.0)
    with pytest.raises(ValueError, match="finite"):
        ConvergenceReport("s", SolveStatus.CONVERGED, "", math.nan)


def test_the_worst_solve_decides_a_result_made_of_several() -> None:
    good = _solved(1.0).report()
    cut = ConvergenceRecorder("s")
    cut.start(1.0)
    cut.cutback()
    cut.accept()
    bad = ConvergenceReport.from_flag("s", converged=False, reason="r")
    assert worst_report({"a": good, "b": cut.report(), "c": bad}) == ("c", bad)
    assert worst_report({"a": good, "b": cut.report()})[0] == "b"
    assert worst_report({"a": good, "b": good})[0] == "b"
    with pytest.raises(ValueError, match="empty"):
        worst_report({})


def test_the_error_carries_the_code_of_its_report() -> None:
    bad = ConvergenceReport.from_flag("s", converged=False, reason="r")
    assert SolveNotConvergedError("x", bad).error_code == "NONLINEAR_DIVERGED"
    assert SolveNotConvergedError("x", None).error_code == UNREPORTED_ERROR_CODE
