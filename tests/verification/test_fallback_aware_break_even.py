"""Break-even N* counts the queries the checked surrogate sends back to FEM."""

from __future__ import annotations

import math

import pytest

from piginot.training.archive_trainer import estimate_archive_breakeven
from piginot.verification.amortization import (
    ReuseCosts,
    ReuseOption,
    RevisionKind,
    amortized_break_even_queries,
    reuse_decision,
)


def test_fallback_rate_raises_n_star_by_the_lost_saving() -> None:
    base = amortized_break_even_queries(
        training_wall_seconds=600.0,
        calibration_cases=20,
        fem_seconds=10.0,
        inference_seconds=0.5,
    )
    with_fb = amortized_break_even_queries(
        training_wall_seconds=600.0,
        calibration_cases=20,
        fem_seconds=10.0,
        inference_seconds=0.5,
        fem_fallback_rate=0.25,
    )
    upfront = 600.0 + 20 * 10.0
    assert base.break_even_queries == pytest.approx(upfront / 9.5, rel=1e-12)
    # A quarter of queries pay the prediction and a solve: saving 0.75*10 - 0.5 = 7 s.
    assert with_fb.seconds_saved_per_query == pytest.approx(7.0, rel=1e-12)
    assert with_fb.break_even_queries == pytest.approx(upfront / 7.0, rel=1e-12)
    assert with_fb.calibration_only_break_even_queries == pytest.approx(
        200.0 / 7.0, rel=1e-12
    )
    assert with_fb.breaks_even is True
    doc = with_fb.document()
    assert doc["fem_fallback_rate"] == 0.25
    assert doc["breaks_even"] is True


def test_fallback_rate_that_eats_the_saving_never_breaks_even() -> None:
    s = amortized_break_even_queries(
        training_wall_seconds=600.0,
        calibration_cases=20,
        fem_seconds=10.0,
        inference_seconds=1.0,
        fem_fallback_rate=0.9,  # saving 0.1*10 - 1 = 0 s
    )
    assert s.breaks_even is False
    assert s.break_even_queries is None
    assert s.calibration_only_break_even_queries is None
    assert s.seconds_saved_per_query <= 0.0
    assert s.document()["break_even_queries"] is None


@pytest.mark.parametrize("bad", [-0.1, 1.1, math.nan])
def test_fallback_rate_outside_unit_interval_is_refused(bad: float) -> None:
    with pytest.raises(ValueError, match="fem_fallback_rate"):
        amortized_break_even_queries(
            training_wall_seconds=1.0,
            calibration_cases=1,
            fem_seconds=10.0,
            inference_seconds=0.5,
            fem_fallback_rate=bad,
        )


def test_reuse_decision_charges_a_solve_for_each_fallback() -> None:
    costs = ReuseCosts(
        fem_seconds=10.0,
        inference_seconds=1.0,
        lora_adapt_seconds=2.0,
        retrain_seconds=100.0,
        fem_fallback_rate=0.5,
    )
    d = reuse_decision(costs, revision=RevisionKind.NONE, expected_queries=100.0)
    # Serve: 100 * (1 + 0.5 * 10) = 600 s against 1000 s of FEM.
    assert d.option_seconds[ReuseOption.SERVE.value] == pytest.approx(600.0, rel=1e-12)
    assert d.option_seconds[ReuseOption.RETRAIN.value] == pytest.approx(
        700.0, rel=1e-12
    )
    # LoRA: 2 + 1 + 0.5 * 10 = 8 s per query.
    assert d.option_seconds[ReuseOption.TEST_TIME_LORA.value] == pytest.approx(
        800.0, rel=1e-12
    )
    assert d.break_even_queries[ReuseOption.RETRAIN.value] == pytest.approx(
        100.0 / 4.0, rel=1e-12
    )
    assert d.costs.document()["fem_fallback_rate"] == 0.5

    # At a fallback rate that leaves no saving, every reuse path loses to FEM.
    lost = ReuseCosts(
        fem_seconds=10.0,
        inference_seconds=1.0,
        lora_adapt_seconds=2.0,
        retrain_seconds=100.0,
        fem_fallback_rate=0.95,
    )
    d2 = reuse_decision(lost, revision=RevisionKind.NONE, expected_queries=1e6)
    assert d2.option is ReuseOption.FEM_ONLY
    assert d2.break_even_queries[ReuseOption.SERVE.value] is None


def test_archive_breakeven_capability_input_counts_fallbacks() -> None:
    clean = estimate_archive_breakeven(
        expected_queries=1000,
        fem_seconds_per_solve=10.0,
        inference_seconds=0.01,
        from_scratch_solves=300,
        from_scratch_train_s=600.0,
        lora_target_solves=30,
        lora_adapt_s=60.0,
    )
    lossy = estimate_archive_breakeven(
        expected_queries=1000,
        fem_seconds_per_solve=10.0,
        inference_seconds=0.01,
        from_scratch_solves=300,
        from_scratch_train_s=600.0,
        lora_target_solves=30,
        lora_adapt_s=60.0,
        fem_fallback_rate=0.5,
    )
    assert lossy.estimated_time_saved_s < clean.estimated_time_saved_s
    assert lossy.archive_lora.fem_fallback_rate == 0.5
    lossy_n = lossy.archive_lora.break_even_queries
    clean_n = clean.archive_lora.break_even_queries
    assert lossy_n is not None and clean_n is not None and lossy_n > clean_n


def test_harness_reuse_capability_accepts_the_fallback_rate(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from piginot.harness import FormaMechAgentHarness

    h = FormaMechAgentHarness(tmp_path)
    env = h.invoke(
        "governance.decide_reuse",
        {
            "costs": {
                "fem_seconds": 10.0,
                "inference_seconds": 1.0,
                "lora_adapt_seconds": 2.0,
                "retrain_seconds": 100.0,
                "fem_fallback_rate": 0.95,
            },
            "expected_queries": 1000.0,
            "revision": "none",
        },
    )
    assert env.ok, env.error_code
    assert env.result["option"] == "fem_only"
    env2 = h.invoke(
        "surrogate.estimate_archive_breakeven",
        {
            "expected_queries": 100,
            "fem_seconds_per_solve": 10.0,
            "fem_fallback_rate": 0.2,
        },
    )
    assert env2.ok, env2.error_code
    assert env2.result["archive_lora"]["fem_fallback_rate"] == 0.2
