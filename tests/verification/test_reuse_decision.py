"""Break-even reuse decision (Run #2 Feature 1)."""

from __future__ import annotations

import itertools

import pytest

from piginot.verification.amortization import (
    ReuseCosts,
    ReuseOption,
    RevisionKind,
    reuse_decision,
)


def _costs(**kw: float) -> ReuseCosts:
    base: dict[str, float] = {
        "fem_seconds": 10.0,
        "inference_seconds": 0.01,
        "lora_adapt_seconds": 2.0,
        "retrain_seconds": 3600.0,
    }
    base.update(kw)
    return ReuseCosts(**base)  # type: ignore[arg-type]


def test_few_queries_after_revision_pick_fem() -> None:
    d = reuse_decision(
        _costs(recalibration_cases=20),
        revision=RevisionKind.BOUNDARY_OPERATOR_CHANGE,
        expected_queries=5,
    )
    assert d.option is ReuseOption.FEM_ONLY
    assert not d.adapt_allowed


def test_moderate_queries_pick_lora_and_many_pick_retrain() -> None:
    costs = _costs(recalibration_cases=4)
    mid = reuse_decision(
        costs, revision=RevisionKind.PARAMETER_SHIFT, expected_queries=50
    )
    assert mid.option is ReuseOption.TEST_TIME_LORA
    many = reuse_decision(
        costs, revision=RevisionKind.PARAMETER_SHIFT, expected_queries=10_000
    )
    assert many.option is ReuseOption.RETRAIN
    assert many.adapt_allowed


def test_no_revision_serves() -> None:
    d = reuse_decision(_costs(), revision=RevisionKind.NONE, expected_queries=3)
    assert d.option is ReuseOption.SERVE


def test_zero_queries_is_fail_closed() -> None:
    d = reuse_decision(
        _costs(), revision=RevisionKind.GEOMETRY_CHANGE, expected_queries=0
    )
    assert d.option is ReuseOption.FEM_ONLY


def test_closed_form_break_even() -> None:
    d = reuse_decision(
        _costs(recalibration_cases=2),
        revision=RevisionKind.PARAMETER_SHIFT,
        expected_queries=1,
    )
    # Retrain: (3600 + 2*10) / (10 - 0.01)
    assert d.break_even_queries["retrain"] == pytest.approx(3620.0 / 9.99)
    # LoRA: (2*10) / (10 - 2.01)
    assert d.break_even_queries["test_time_lora"] == pytest.approx(20.0 / 7.99)


def test_lora_slower_than_fem_never_breaks_even() -> None:
    d = reuse_decision(
        _costs(lora_adapt_seconds=20.0),
        revision=RevisionKind.PARAMETER_SHIFT,
        expected_queries=1e6,
    )
    assert d.break_even_queries["test_time_lora"] is None
    assert d.option is not ReuseOption.TEST_TIME_LORA


def test_rollback_probability_penalises_lora() -> None:
    low = reuse_decision(
        _costs(), revision=RevisionKind.PARAMETER_SHIFT, expected_queries=100
    )
    high = reuse_decision(
        _costs(lora_rollback_probability=0.95),
        revision=RevisionKind.PARAMETER_SHIFT,
        expected_queries=100,
    )
    assert high.option_seconds["test_time_lora"] > low.option_seconds["test_time_lora"]


@pytest.mark.parametrize(
    ("q", "rev"),
    list(itertools.product([0, 1, 7, 80, 900, 1e5], list(RevisionKind))),
)
def test_chosen_option_is_never_more_expensive(q: float, rev: RevisionKind) -> None:
    d = reuse_decision(_costs(recalibration_cases=3), revision=rev, expected_queries=q)
    chosen = d.option_seconds[d.option.value]
    assert all(chosen <= v for v in d.option_seconds.values())
    doc = d.document()
    assert doc["schema"] == "formamech.reuse-decision-v1"


@pytest.mark.parametrize(
    "kw",
    [
        {"fem_seconds": 0.0},
        {"inference_seconds": -1.0},
        {"retrain_seconds": float("nan")},
        {"lora_rollback_probability": 1.5},
        {"recalibration_cases": -1},
    ],
)
def test_invalid_costs_refused(kw: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        _costs(**kw)


def test_invalid_queries_refused() -> None:
    with pytest.raises(ValueError):
        reuse_decision(_costs(), revision=RevisionKind.NONE, expected_queries=-1)
    with pytest.raises(TypeError):
        reuse_decision(_costs(), revision="none", expected_queries=1)  # type: ignore[arg-type]
