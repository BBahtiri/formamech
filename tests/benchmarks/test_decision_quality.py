"""Tests for Study 5 exact replay and matched-wall-time decision benchmark."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from typing import Any

import pytest

from piginot.active.decision_engine import SelectionPolicy
from piginot.benchmarks.decision_quality import (
    DECISION_BENCHMARK_SCHEMA,
    DEFAULT_BENCHMARK_POLICIES,
    DEFAULT_STUDY5_SUMMARY_PATH,
    STUDY5_REPLAY_SCHEMA,
    STUDY5_VERTICAL_LOAD_N,
    DecisionQualityBenchmarkReport,
    format_decision_benchmark_markdown,
    generate_calibrated_mf_pools,
    replay_study5_deepjeb,
    run_decision_quality_benchmark,
    verify_decision_benchmark_report,
)
from piginot.certify.decision_contract import (
    DecisionContractError,
    DecisionObjective,
    FidelityTier,
    check_candidate_feasibility,
)


def test_study5_exact_combinatorial_counts_and_85kn_replay() -> None:
    report = replay_study5_deepjeb()
    assert DEFAULT_STUDY5_SUMMARY_PATH.is_file()
    assert report.bracket_count == 45
    assert report.within_band_count == 44
    assert report.solver_winner_name == "14_107"
    assert report.solver_winner_model_rank == 6
    assert report.model_leader_name == "12_525"
    assert math.isclose(
        report.solver_winner_load_n,
        2.415335374647916 * STUDY5_VERTICAL_LOAD_N,
        rel_tol=1e-9,
    )
    assert report.elastic_predictions_available is False
    assert "elastic" in report.note.lower()

    cells = {(c.pool_size, c.shortlist): c for c in report.subset_table}
    assert cells[(10, 3)].hits == 3_136_222_007
    assert cells[(10, 3)].total == 3_190_187_286
    assert math.isclose(
        cells[(10, 3)].capture_rate,
        3_136_222_007 / 3_190_187_286,
        rel_tol=1e-12,
    )
    assert math.isclose(cells[(20, 3)].capture_rate, 0.830, abs_tol=0.005)
    assert math.isclose(cells[(30, 3)].capture_rate, 0.472, abs_tol=0.005)
    for k in (1, 2, 3, 5):
        assert cells[(45, k)].hits == 0
        assert cells[(45, k)].total == 1
    assert cells[(45, 6)].hits == 1
    assert cells[(45, 6)].total == 1

    # 85 kN threshold replay via real run_decision_engine
    assert set(report.threshold_outcomes) == {3, 6}
    out3 = report.threshold_outcomes[3]
    assert out3.status == "UNRESOLVED"
    assert out3.best_verified_id == "12_525"
    assert out3.best_verified_load_n is not None
    assert out3.best_verified_load_n < 85_000.0
    assert math.isclose(out3.best_verified_load_n, 82_391.7, abs_tol=20.0)
    assert out3.initial_straddler_count == 9
    assert "14_107" in out3.remaining_straddler_ids
    assert out3.shortfall_fraction > 0.0

    out6 = report.threshold_outcomes[6]
    assert out6.status == "RESOLVED"
    assert out6.best_verified_id == "14_107"
    assert out6.best_verified_load_n is not None
    assert out6.best_verified_load_n >= 85_000.0
    assert "14_107" in out6.verified_ids
    assert out6.shortfall_fraction == 0.0

    doc = report.document()
    assert doc["schema"] == STUDY5_REPLAY_SCHEMA
    assert doc["replay_sha256"] == report.replay_sha256
    assert len(report.replay_sha256) == 64
    # Canonical JSON must reject NaN/Inf.
    json.dumps(doc, allow_nan=False)


def test_find_best_benchmark_verification_zero_false_pass_and_rank_inversion_win() -> (
    None
):
    pools = generate_calibrated_mf_pools(
        n_pools=40,
        pool_size=30,
        objective=DecisionObjective.FIND_BEST,
        error_correlation=0.0,
        outlier_rate=0.15,
        seed=7,
    )
    assert len(pools) == 40
    assert all(len(p.candidates) == 30 for p in pools)

    # Determinism check.
    pools_repeat = generate_calibrated_mf_pools(
        n_pools=40,
        pool_size=30,
        objective=DecisionObjective.FIND_BEST,
        error_correlation=0.0,
        outlier_rate=0.15,
        seed=7,
    )
    assert pools_repeat[0].ground_truth == pools[0].ground_truth
    assert pools_repeat[0].model_estimates == pools[0].model_estimates

    budget_s = 520.0
    report = run_decision_quality_benchmark(
        pools,
        wall_time_budgets_s=(budget_s,),
        policies=DEFAULT_BENCHMARK_POLICIES,
        seed=3,
    )
    assert isinstance(report, DecisionQualityBenchmarkReport)
    doc = report.document()
    assert doc["schema"] == DECISION_BENCHMARK_SCHEMA
    assert doc["claim"]["numerical_only"] is True
    assert doc["claim"]["experimental_validation_tier"] == "UNVALIDATED"
    assert doc["benchmark_sha256"] == report.benchmark_sha256
    json.dumps(doc, allow_nan=False)

    ok, reasons = verify_decision_benchmark_report(doc)
    assert ok is True, reasons

    # Tamper detection on multiple fields.
    tampered: dict[str, Any] = dict(doc)
    tampered["pool_count"] = 999
    ok_t, reasons_t = verify_decision_benchmark_report(tampered)
    assert ok_t is False
    assert reasons_t

    tampered_claim = {**doc, "claim": {**doc["claim"], "numerical_only": False}}
    ok_c, _ = verify_decision_benchmark_report(tampered_claim)
    assert ok_c is False

    assert len(report.sweeps) == 1
    by_policy = {m.policy: m for m in report.sweeps[0].metrics}
    assert set(by_policy) == set(DEFAULT_BENCHMARK_POLICIES)

    for policy, metrics in by_policy.items():
        assert metrics.mean_wall_seconds <= budget_s + 1e-6, policy
        if policy is not SelectionPolicy.UNVERIFIED_SURROGATE:
            assert metrics.false_pass_rate == 0.0, policy

    top_k = by_policy[SelectionPolicy.TOP_K_MODEL]
    challenger = by_policy[SelectionPolicy.CHALLENGER_DISAGREEMENT]
    assert challenger.penalized_mean_shortfall < top_k.penalized_mean_shortfall
    assert challenger.shortfall_reduction_vs_top_k_model is not None
    assert challenger.shortfall_reduction_vs_top_k_model > 0.0


def test_find_any_above_threshold_exposes_unverified_false_passes_and_markdown() -> (
    None
):
    pools = generate_calibrated_mf_pools(
        n_pools=40,
        pool_size=30,
        objective=DecisionObjective.FIND_ANY_ABOVE_THRESHOLD,
        error_correlation=0.25,
        outlier_rate=0.08,
        threshold_quantile=0.97,
        seed=11,
    )
    report = run_decision_quality_benchmark(
        pools,
        wall_time_budgets_s=(520.0, 840.0),
        policies=DEFAULT_BENCHMARK_POLICIES,
        seed=5,
    )
    ok, reasons = verify_decision_benchmark_report(report.document())
    assert ok is True, reasons

    by_policy = {m.policy: m for m in report.sweeps[0].metrics}
    unverified = by_policy[SelectionPolicy.UNVERIFIED_SURROGATE]
    assert unverified.false_pass_rate > 0.0
    for policy, metrics in by_policy.items():
        if policy is not SelectionPolicy.UNVERIFIED_SURROGATE:
            assert metrics.false_pass_rate == 0.0, policy

    study5 = replay_study5_deepjeb()
    md = format_decision_benchmark_markdown(report, study5=study5)
    assert "UNVALIDATED" in md
    assert "14_107" in md
    assert "elastic" in md.lower()
    assert "challenger_disagreement" in md
    assert "unverified_surrogate" in md
    assert report.benchmark_sha256 in md


def test_lightest_feasible_benchmark_valid_pools_and_zero_false_pass() -> None:
    pools = generate_calibrated_mf_pools(
        n_pools=25,
        pool_size=24,
        objective=DecisionObjective.LIGHTEST_FEASIBLE,
        error_correlation=0.25,
        outlier_rate=0.08,
        seed=19,
    )
    for pool in pools:
        assert pool.objective is DecisionObjective.LIGHTEST_FEASIBLE
        assert pool.objective_qoi == "mass_g"
        assert pool.screened_qoi == "breaking_load_n"
        assert all(c.mass_g is not None and c.mass_g > 0.0 for c in pool.candidates)
        assert FidelityTier.HIGH_FIDELITY_FEM in pool.unit_costs_seconds
        # Ensure pool has at least one genuinely feasible candidate and infeasible ones.
        feasible_count = sum(
            1
            for c in pool.candidates
            if check_candidate_feasibility(
                _pool_dummy_contract(pool), c, pool.ground_truth[c.candidate_id]
            )[0]
        )
        assert 1 <= feasible_count < len(pool.candidates)

    report = run_decision_quality_benchmark(
        pools,
        wall_time_budgets_s=(520.0,),
        policies=DEFAULT_BENCHMARK_POLICIES,
        seed=2,
    )
    ok, reasons = verify_decision_benchmark_report(report.document())
    assert ok is True, reasons

    by_policy = {m.policy: m for m in report.sweeps[0].metrics}
    for policy, metrics in by_policy.items():
        assert math.isfinite(metrics.penalized_mean_shortfall)
        assert 0.0 <= metrics.missed_qualifier_rate <= 1.0
        assert metrics.mean_wall_seconds <= 520.0 + 1e-6
        if policy is not SelectionPolicy.UNVERIFIED_SURROGATE:
            assert metrics.false_pass_rate == 0.0, policy


def _pool_dummy_contract(pool: Any) -> Any:
    from piginot.certify.decision_contract import DecisionBudget, DecisionContract

    return DecisionContract(
        candidates=pool.candidates,
        objective=pool.objective,
        objective_qoi=pool.objective_qoi,
        screened_qoi=pool.screened_qoi,
        requirements=pool.requirements,
        budget=DecisionBudget(max_high_fidelity_solves=1),
    )


def test_input_validation_guards() -> None:
    with pytest.raises(DecisionContractError):
        generate_calibrated_mf_pools(error_correlation=1.0)
    with pytest.raises(DecisionContractError):
        generate_calibrated_mf_pools(n_pools=0)
    with pytest.raises(DecisionContractError):
        run_decision_quality_benchmark(())
    with pytest.raises(DecisionContractError):
        replay_study5_deepjeb(pool_sizes=(99,))
    assert verify_decision_benchmark_report({})[0] is False


def test_decision_quality_import_isolation() -> None:
    code = (
        "import sys; "
        "import piginot.benchmarks.decision_quality; "
        "forbidden = ('piginot.fem', 'skfem', 'torch'); "
        "loaded = [m for m in sys.modules if any(m == f or m.startswith(f + '.') for f in forbidden)]; "
        "assert not loaded, f'forbidden modules loaded: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
