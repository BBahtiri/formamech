"""Tests for the sequential multi-fidelity decision engine."""

from __future__ import annotations

import copy
import subprocess
import sys
from typing import Any

import pytest

from piginot.active.decision_engine import (
    BudgetUsage,
    ChallengerConfig,
    DecisionReport,
    DecisionStep,
    RecommendedVerification,
    SelectionAudit,
    SelectionPolicy,
    TableScreeningOracle,
    TableVerificationOracle,
    run_decision_engine,
)
from piginot.certify.decision_contract import (
    DECISION_REPORT_SCHEMA,
    DECISION_SCOPE,
    CandidateSpec,
    DecisionBudget,
    DecisionContract,
    DecisionContractError,
    DecisionObjective,
    DecisionRequirement,
    DecisionStatus,
    EvidenceSource,
    FidelityEstimate,
    FidelityTier,
    HighFidelityResult,
    verify_decision_report,
)


def _cand(
    cid: str,
    *,
    mass_g: float | None = None,
    volume_cm3: float | None = None,
) -> CandidateSpec:
    return CandidateSpec(candidate_id=cid, mass_g=mass_g, volume_cm3=volume_cm3)


def _est(
    cid: str,
    tier: FidelityTier,
    qoi: str,
    value: float,
    *,
    low: float | None = None,
    high: float | None = None,
    trusted: bool = True,
    marginal_coverage: float | None = 0.9,
    elapsed_seconds: float = 0.0,
    extra: dict[str, Any] | None = None,
) -> FidelityEstimate:
    return FidelityEstimate.scalar(
        cid,
        tier,
        qoi,
        value,
        low=low,
        high=high,
        trusted=trusted,
        marginal_coverage=marginal_coverage,
        elapsed_seconds=elapsed_seconds,
        extra=extra,
    )


def _hf(
    cid: str,
    qoi_values: dict[str, float],
    *,
    converged: bool = True,
    elapsed_seconds: float = 0.0,
    evidence_source: EvidenceSource = EvidenceSource.EXTERNAL_TABLE,
    failure_reason: str = "",
) -> HighFidelityResult:
    return HighFidelityResult(
        candidate_id=cid,
        qoi_values=qoi_values,
        converged=converged,
        elapsed_seconds=elapsed_seconds,
        evidence_source=evidence_source,
        failure_reason=failure_reason,
    )


def _study5_fixture(
    *,
    max_hf: int = 3,
    mid_leader_is_model_leader: bool = True,
    max_wall_seconds: float | None = 100.0,
    max_mid: int | None = None,
    hf_cost: float = 15.0,
    mid_cost: float = 2.0,
    model_cost: float = 0.01,
) -> tuple[
    DecisionContract,
    TableScreeningOracle,
    TableScreeningOracle,
    TableVerificationOracle,
]:
    """Pool modeled on Study 5 where rank-6 ``14_107`` jumps up at mid-fidelity."""
    ids = ["12_525", "125_58", "c03", "c04", "c05", "14_107", "c07", "c08"]
    model_vals = {
        "12_525": 100.0,
        "125_58": 95.0,
        "c03": 90.0,
        "c04": 86.0,
        "c05": 82.0,
        "14_107": 78.0,  # rank 6 on model
        "c07": 70.0,
        "c08": 65.0,
    }
    mid_vals = {
        "12_525": 98.0 if mid_leader_is_model_leader else 91.0,
        "125_58": 92.0,
        "c03": 85.0,
        "c04": 84.0,
        "c05": 80.0,
        "14_107": 94.0 if mid_leader_is_model_leader else 99.0,  # rank 2 or rank 1!
        "c07": 69.0,
        "c08": 64.0,
    }
    hf_vals = {
        "12_525": 93.0,
        "125_58": 91.0,
        "c03": 84.0,
        "c04": 82.0,
        "c05": 79.0,
        "14_107": 110.0,  # true winner!
        "c07": 68.0,
        "c08": 60.0,
    }
    contract = DecisionContract(
        candidates=tuple(_cand(cid) for cid in ids),
        objective=DecisionObjective.FIND_BEST,
        objective_qoi="stiffness_n_per_mm",
        budget=DecisionBudget(
            max_high_fidelity_solves=max_hf,
            max_mid_fidelity_solves=max_mid,
            max_wall_seconds=max_wall_seconds,
            unit_costs_seconds={
                FidelityTier.MODEL_SURROGATE: model_cost,
                FidelityTier.MID_FIDELITY_FEM: mid_cost,
                FidelityTier.HIGH_FIDELITY_FEM: hf_cost,
            },
        ),
    )
    model_oracle = TableScreeningOracle(
        tier=FidelityTier.MODEL_SURROGATE,
        estimates={
            cid: _est(
                cid,
                FidelityTier.MODEL_SURROGATE,
                "stiffness_n_per_mm",
                v,
                low=v * 0.85,
                high=v * 1.15,
            )
            for cid, v in model_vals.items()
        },
        default_elapsed_seconds=model_cost,
    )
    mid_oracle = TableScreeningOracle(
        tier=FidelityTier.MID_FIDELITY_FEM,
        estimates={
            cid: _est(
                cid,
                FidelityTier.MID_FIDELITY_FEM,
                "stiffness_n_per_mm",
                v,
                marginal_coverage=None,
            )
            for cid, v in mid_vals.items()
        },
        default_elapsed_seconds=mid_cost,
    )
    verify_oracle = TableVerificationOracle(
        results={
            cid: _hf(cid, {"stiffness_n_per_mm": v}) for cid, v in hf_vals.items()
        },
        default_elapsed_seconds=hf_cost,
    )
    return contract, model_oracle, mid_oracle, verify_oracle


def test_challenger_disagreement_finds_rank6_winner_and_receipt_verifies() -> None:
    contract, model_oracle, mid_oracle, verify_oracle = _study5_fixture(
        max_hf=3, mid_leader_is_model_leader=True
    )
    report = run_decision_engine(
        contract,
        policy=SelectionPolicy.CHALLENGER_DISAGREEMENT,
        model_oracle=model_oracle,
        mid_oracle=mid_oracle,
        verify_oracle=verify_oracle,
    )
    assert isinstance(report, DecisionReport)
    assert report.best_verified_id == "14_107"
    assert report.best_verified_value == pytest.approx(110.0)
    assert (
        report.status is DecisionStatus.UNRESOLVED
    )  # marginal bands cannot resolve FIND_BEST
    assert report.evidence_source is EvidenceSource.EXTERNAL_TABLE

    hf_steps = [s for s in report.steps if s.tier is FidelityTier.HIGH_FIDELITY_FEM]
    assert [s.candidate_id for s in hf_steps] == ["12_525", "14_107", "125_58"]
    assert [s.reason for s in hf_steps] == [
        "model_leader",
        "rank_jump_challenger",
        "mid_fidelity_rank_fill",
    ]
    assert report.budget_usage.high_fidelity_solves == 3
    assert report.budget_usage.model_evals == 8
    assert report.budget_usage.mid_fidelity_solves == 8

    doc = report.document()
    assert doc["schema"] == DECISION_REPORT_SCHEMA
    assert doc["receipt_sha256"] == report.receipt_sha256
    assert doc["claim"] == {
        "numerical_only": True,
        "experimental_validation_tier": "UNVALIDATED",
        "scope": DECISION_SCOPE,
        "evidence_source": EvidenceSource.EXTERNAL_TABLE.value,
    }
    ok, errs = verify_decision_report(doc)
    assert ok, errs

    tampered = copy.deepcopy(doc)
    tampered["best_verified_value"] = 999.0
    ok_t, errs_t = verify_decision_report(tampered)
    assert not ok_t
    assert errs_t

    # TOP_K_MODEL misses rank-6 winner with the same budget of 3.
    top_k_report = run_decision_engine(
        contract,
        policy=SelectionPolicy.TOP_K_MODEL,
        model_oracle=model_oracle,
        verify_oracle=verify_oracle,
    )
    assert top_k_report.best_verified_id == "12_525"
    assert "14_107" not in top_k_report.verified_results
    assert top_k_report.budget_usage.mid_fidelity_solves == 0


def test_challenger_budgets_b1_b2_distinct_tied_and_b6_interleaving() -> None:
    # B=1 picks mid-fidelity leader directly.
    c1, m1, mid1, v1 = _study5_fixture(max_hf=1, mid_leader_is_model_leader=False)
    r1 = run_decision_engine(
        c1,
        policy=SelectionPolicy.CHALLENGER_DISAGREEMENT,
        model_oracle=m1,
        mid_oracle=mid1,
        verify_oracle=v1,
    )
    hf1 = [s for s in r1.steps if s.tier is FidelityTier.HIGH_FIDELITY_FEM]
    assert [(s.candidate_id, s.reason) for s in hf1] == [
        ("14_107", "mid_fidelity_leader")
    ]

    # B=2 with distinct leaders picks model_leader then mid_fidelity_leader.
    c2d, m2d, mid2d, v2d = _study5_fixture(max_hf=2, mid_leader_is_model_leader=False)
    r2d = run_decision_engine(
        c2d,
        policy=SelectionPolicy.CHALLENGER_DISAGREEMENT,
        model_oracle=m2d,
        mid_oracle=mid2d,
        verify_oracle=v2d,
    )
    hf2d = [s for s in r2d.steps if s.tier is FidelityTier.HIGH_FIDELITY_FEM]
    assert [(s.candidate_id, s.reason) for s in hf2d] == [
        ("12_525", "model_leader"),
        ("14_107", "mid_fidelity_leader"),
    ]

    # B=2 with tied leader picks model_leader then rank_jump_challenger.
    c2t, m2t, mid2t, v2t = _study5_fixture(max_hf=2, mid_leader_is_model_leader=True)
    r2t = run_decision_engine(
        c2t,
        policy=SelectionPolicy.CHALLENGER_DISAGREEMENT,
        model_oracle=m2t,
        mid_oracle=mid2t,
        verify_oracle=v2t,
    )
    hf2t = [s for s in r2t.steps if s.tier is FidelityTier.HIGH_FIDELITY_FEM]
    assert [(s.candidate_id, s.reason) for s in hf2t] == [
        ("12_525", "model_leader"),
        ("14_107", "rank_jump_challenger"),
    ]

    # B=6 interleaves 2 challenger slots (1 per 3 solves) with mid-fidelity rank fill.
    ids = [f"c{i:02d}" for i in range(1, 13)]
    model_vals = {cid: 120.0 - 5.0 * i for i, cid in enumerate(ids)}
    mid_vals = dict(model_vals)
    mid_vals["c10"] = 112.0  # big jump from rank 10 to rank 2
    mid_vals["c11"] = 109.0  # big jump from rank 11 to rank 3
    contract6 = DecisionContract(
        candidates=tuple(_cand(cid) for cid in ids),
        objective=DecisionObjective.FIND_BEST,
        objective_qoi="stiffness_n_per_mm",
        budget=DecisionBudget(max_high_fidelity_solves=6),
    )
    m6 = TableScreeningOracle(
        tier=FidelityTier.MODEL_SURROGATE,
        estimates={
            cid: _est(cid, FidelityTier.MODEL_SURROGATE, "stiffness_n_per_mm", v)
            for cid, v in model_vals.items()
        },
    )
    mid6 = TableScreeningOracle(
        tier=FidelityTier.MID_FIDELITY_FEM,
        estimates={
            cid: _est(cid, FidelityTier.MID_FIDELITY_FEM, "stiffness_n_per_mm", v)
            for cid, v in mid_vals.items()
        },
    )
    v6 = TableVerificationOracle(
        results={
            cid: _hf(cid, {"stiffness_n_per_mm": v}) for cid, v in mid_vals.items()
        }
    )
    r6 = run_decision_engine(
        contract6,
        policy=SelectionPolicy.CHALLENGER_DISAGREEMENT,
        model_oracle=m6,
        mid_oracle=mid6,
        verify_oracle=v6,
    )
    hf6 = [s for s in r6.steps if s.tier is FidelityTier.HIGH_FIDELITY_FEM]
    assert len(hf6) == 6
    assert hf6[0].reason == "model_leader"
    reasons = [s.reason for s in hf6]
    assert reasons.count("rank_jump_challenger") == 2
    # Interleaved: second challenger appears after mid-fidelity fills, not back-to-back.
    chall_positions = [i for i, r in enumerate(reasons) if r == "rank_jump_challenger"]
    assert chall_positions[1] - chall_positions[0] == 3


def test_single_fidelity_uniform_band_vs_heteroscedastic_uncertainty_challenger() -> (
    None
):
    ids = ["a", "b", "c", "d", "e"]
    contract = DecisionContract(
        candidates=tuple(_cand(cid) for cid in ids),
        objective=DecisionObjective.FIND_BEST,
        objective_qoi="stiffness_n_per_mm",
        budget=DecisionBudget(max_high_fidelity_solves=3),
    )
    # Identical relative width (+/- 15%) across all candidates -> no disagreement signal.
    uniform_oracle = TableScreeningOracle(
        tier=FidelityTier.MODEL_SURROGATE,
        estimates={
            cid: _est(
                cid,
                FidelityTier.MODEL_SURROGATE,
                "stiffness_n_per_mm",
                100.0 - 5.0 * i,
                low=(100.0 - 5.0 * i) * 0.85,
                high=(100.0 - 5.0 * i) * 1.15,
            )
            for i, cid in enumerate(ids)
        },
    )
    verify_oracle = TableVerificationOracle(
        results={
            cid: _hf(cid, {"stiffness_n_per_mm": 100.0 - 5.0 * i})
            for i, cid in enumerate(ids)
        }
    )
    r_uniform = run_decision_engine(
        contract,
        policy=SelectionPolicy.CHALLENGER_DISAGREEMENT,
        model_oracle=uniform_oracle,
        verify_oracle=verify_oracle,
    )
    assert "uniform_band_no_disagreement_signal" in r_uniform.notes
    hf_u = [s for s in r_uniform.steps if s.tier is FidelityTier.HIGH_FIDELITY_FEM]
    assert [s.candidate_id for s in hf_u] == ["a", "b", "c"]
    assert all(s.reason == "model_rank_fill" for s in hf_u)

    # Candidate "d" has a much wider interval overlapping leader "a" -> uncertainty challenger!
    hetero_oracle = TableScreeningOracle(
        tier=FidelityTier.MODEL_SURROGATE,
        estimates={
            "a": _est(
                "a",
                FidelityTier.MODEL_SURROGATE,
                "stiffness_n_per_mm",
                100.0,
                low=98.0,
                high=102.0,
            ),
            "b": _est(
                "b",
                FidelityTier.MODEL_SURROGATE,
                "stiffness_n_per_mm",
                96.0,
                low=94.0,
                high=98.0,
            ),
            "c": _est(
                "c",
                FidelityTier.MODEL_SURROGATE,
                "stiffness_n_per_mm",
                92.0,
                low=90.0,
                high=94.0,
            ),
            "d": _est(
                "d",
                FidelityTier.MODEL_SURROGATE,
                "stiffness_n_per_mm",
                88.0,
                low=60.0,
                high=130.0,
            ),
            "e": _est(
                "e",
                FidelityTier.MODEL_SURROGATE,
                "stiffness_n_per_mm",
                80.0,
                low=78.0,
                high=82.0,
            ),
        },
    )
    r_hetero = run_decision_engine(
        contract,
        policy=SelectionPolicy.CHALLENGER_DISAGREEMENT,
        model_oracle=hetero_oracle,
        verify_oracle=verify_oracle,
    )
    assert "uniform_band_no_disagreement_signal" not in r_hetero.notes
    hf_h = [s for s in r_hetero.steps if s.tier is FidelityTier.HIGH_FIDELITY_FEM]
    assert hf_h[0].candidate_id == "a"
    assert ("d", "uncertainty_challenger") in [(s.candidate_id, s.reason) for s in hf_h]

    # Also triggers via distinct numeric extra["uncertainty_score"].
    extra_oracle = TableScreeningOracle(
        tier=FidelityTier.MODEL_SURROGATE,
        estimates={
            "a": _est(
                "a",
                FidelityTier.MODEL_SURROGATE,
                "stiffness_n_per_mm",
                100.0,
                extra={"uncertainty_score": 0.1},
            ),
            "b": _est(
                "b",
                FidelityTier.MODEL_SURROGATE,
                "stiffness_n_per_mm",
                96.0,
                extra={"uncertainty_score": 0.1},
            ),
            "c": _est(
                "c",
                FidelityTier.MODEL_SURROGATE,
                "stiffness_n_per_mm",
                92.0,
                extra={"uncertainty_score": 0.2},
            ),
            "d": _est(
                "d",
                FidelityTier.MODEL_SURROGATE,
                "stiffness_n_per_mm",
                88.0,
                extra={"uncertainty_score": 0.95},
            ),
            "e": _est(
                "e",
                FidelityTier.MODEL_SURROGATE,
                "stiffness_n_per_mm",
                80.0,
                extra={"uncertainty_score": 0.05},
            ),
        },
    )
    r_extra = run_decision_engine(
        contract,
        policy=SelectionPolicy.CHALLENGER_DISAGREEMENT,
        model_oracle=extra_oracle,
        verify_oracle=verify_oracle,
    )
    hf_e = [s for s in r_extra.steps if s.tier is FidelityTier.HIGH_FIDELITY_FEM]
    assert ("d", "uncertainty_challenger") in [(s.candidate_id, s.reason) for s in hf_e]


def test_advisory_mode_and_incremental_prior_report_and_out_of_order_ingestion() -> (
    None
):
    contract, model_oracle, mid_oracle, verify_oracle = _study5_fixture(max_hf=3)

    # Turn 1: advisory mode (verify_oracle=None).
    r1 = run_decision_engine(
        contract,
        policy=SelectionPolicy.CHALLENGER_DISAGREEMENT,
        model_oracle=model_oracle,
        mid_oracle=mid_oracle,
        verify_oracle=None,
    )
    assert r1.status is DecisionStatus.UNRESOLVED
    assert r1.evidence_source is EvidenceSource.NONE
    assert r1.budget_usage.high_fidelity_solves == 0
    assert r1.budget_usage.stopped_reason == "advisory_no_verification_oracle"
    assert [rec.candidate_id for rec in r1.recommended_next_verifications] == [
        "12_525",
        "14_107",
        "125_58",
    ]
    assert all(
        isinstance(rec, RecommendedVerification)
        for rec in r1.recommended_next_verifications
    )
    assert r1.recommended_next_verifications[1].model_rank == 6
    assert r1.recommended_next_verifications[1].mid_fidelity_rank == 2

    # Turn 2: caller verifies only candidate #2 ("14_107") out-of-order!
    partial_v2 = TableVerificationOracle(
        results={"14_107": verify_oracle.results["14_107"]},
        default_elapsed_seconds=15.0,
    )

    # Fail-if-called counters prove screening is NOT re-run.
    class _NoCallScreening:
        tier = FidelityTier.MODEL_SURROGATE

        def evaluate(self, candidate: CandidateSpec) -> FidelityEstimate | None:
            raise AssertionError("screening oracle should not be re-called")

    class _NoCallMid:
        tier = FidelityTier.MID_FIDELITY_FEM

        def evaluate(self, candidate: CandidateSpec) -> FidelityEstimate | None:
            raise AssertionError("mid oracle should not be re-called")

    r2 = run_decision_engine(
        contract,
        policy=SelectionPolicy.CHALLENGER_DISAGREEMENT,
        model_oracle=_NoCallScreening(),
        mid_oracle=_NoCallMid(),
        verify_oracle=partial_v2,
        prior_report=r1.document(),
    )
    assert r2.budget_usage.model_evals == 8  # no double-charge
    assert r2.budget_usage.mid_fidelity_solves == 8
    assert r2.budget_usage.high_fidelity_solves == 1
    assert r2.best_verified_id == "14_107"
    assert [rec.candidate_id for rec in r2.recommended_next_verifications] == [
        "12_525",
        "125_58",
    ]

    # Turn 3: caller verifies the remaining two candidates (workspace receipts -> MIXED!).
    partial_v3 = TableVerificationOracle(
        results={
            "12_525": _hf(
                "12_525",
                {"stiffness_n_per_mm": 93.0},
                evidence_source=EvidenceSource.WORKSPACE_RECEIPTS,
            ),
            "125_58": _hf(
                "125_58",
                {"stiffness_n_per_mm": 91.0},
                evidence_source=EvidenceSource.WORKSPACE_RECEIPTS,
            ),
        },
        default_elapsed_seconds=15.0,
    )
    r3 = run_decision_engine(
        contract,
        policy=SelectionPolicy.CHALLENGER_DISAGREEMENT,
        model_oracle=_NoCallScreening(),
        mid_oracle=_NoCallMid(),
        verify_oracle=partial_v3,
        prior_report=r2.document(),
    )
    assert r3.budget_usage.high_fidelity_solves == 3
    assert r3.budget_usage.model_evals == 8
    assert r3.budget_usage.mid_fidelity_solves == 8
    assert r3.evidence_source is EvidenceSource.MIXED
    assert r3.recommended_next_verifications == ()
    ok, errs = verify_decision_report(r3.document())
    assert ok, errs


def test_stale_or_tampered_prior_report_ignored_cleanly() -> None:
    contract1, m1, mid1, v1 = _study5_fixture(max_hf=2)
    prior_r1 = run_decision_engine(
        contract1,
        policy=SelectionPolicy.CHALLENGER_DISAGREEMENT,
        model_oracle=m1,
        mid_oracle=mid1,
        verify_oracle=v1,
    )
    prior_doc = prior_r1.document()

    # Different contract_sha256 (changed budget).
    contract2, m2, mid2, v2 = _study5_fixture(max_hf=3)
    assert contract2.contract_sha256 != contract1.contract_sha256
    fresh = run_decision_engine(
        contract2,
        policy=SelectionPolicy.CHALLENGER_DISAGREEMENT,
        model_oracle=m2,
        mid_oracle=mid2,
        verify_oracle=v2,
        prior_report=prior_doc,
    )
    assert "ignored_incompatible_prior_report" in fresh.notes
    assert fresh.budget_usage.high_fidelity_solves == 3

    # Same contract, tampered receipt_sha256.
    tampered = copy.deepcopy(prior_doc)
    tampered["budget_usage"]["high_fidelity_solves"] = 0
    fresh_t = run_decision_engine(
        contract1,
        policy=SelectionPolicy.CHALLENGER_DISAGREEMENT,
        model_oracle=m1,
        mid_oracle=mid1,
        verify_oracle=v1,
        prior_report=tampered,
    )
    assert "ignored_incompatible_prior_report" in fresh_t.notes
    assert fresh_t.budget_usage.high_fidelity_solves == 2


def test_lightest_feasible_challenger_priority_pruning_and_early_stop() -> None:
    # c_light (40g): model says infeasible, mid says feasible -> lightweight_mid_challenger!
    # c_mid (60g): consensus predicted feasible, actually fails HF.
    # c_heavy (90g): consensus predicted feasible, passes HF (should be skipped once c_light passes!).
    contract = DecisionContract(
        candidates=(
            _cand("c_heavy", mass_g=90.0),
            _cand("c_mid", mass_g=60.0),
            _cand("c_light", mass_g=40.0),
            _cand("c_tiny", mass_g=20.0),
        ),
        objective=DecisionObjective.LIGHTEST_FEASIBLE,
        objective_qoi="mass_g",
        requirements=(DecisionRequirement(id="sf", qoi="safety_factor", min=2.0),),
        budget=DecisionBudget(max_high_fidelity_solves=4),
    )
    model_oracle = TableScreeningOracle(
        tier=FidelityTier.MODEL_SURROGATE,
        estimates={
            "c_tiny": _est(
                "c_tiny",
                FidelityTier.MODEL_SURROGATE,
                "safety_factor",
                1.1,
                low=0.9,
                high=1.3,
            ),
            "c_light": _est(
                "c_light",
                FidelityTier.MODEL_SURROGATE,
                "safety_factor",
                1.5,
                low=1.3,
                high=1.8,
            ),
            "c_mid": _est(
                "c_mid",
                FidelityTier.MODEL_SURROGATE,
                "safety_factor",
                2.4,
                low=2.1,
                high=2.7,
            ),
            "c_heavy": _est(
                "c_heavy",
                FidelityTier.MODEL_SURROGATE,
                "safety_factor",
                3.0,
                low=2.8,
                high=3.2,
            ),
        },
    )
    mid_oracle = TableScreeningOracle(
        tier=FidelityTier.MID_FIDELITY_FEM,
        estimates={
            "c_tiny": _est(
                "c_tiny",
                FidelityTier.MID_FIDELITY_FEM,
                "safety_factor",
                1.0,
                low=0.9,
                high=1.1,
            ),
            "c_light": _est(
                "c_light",
                FidelityTier.MID_FIDELITY_FEM,
                "safety_factor",
                2.2,
                low=2.0,
                high=2.5,
            ),
            "c_mid": _est(
                "c_mid",
                FidelityTier.MID_FIDELITY_FEM,
                "safety_factor",
                2.3,
                low=2.1,
                high=2.5,
            ),
            "c_heavy": _est(
                "c_heavy",
                FidelityTier.MID_FIDELITY_FEM,
                "safety_factor",
                3.1,
                low=2.9,
                high=3.3,
            ),
        },
    )
    verify_oracle = TableVerificationOracle(
        results={
            "c_tiny": _hf("c_tiny", {"safety_factor": 1.2}),
            "c_light": _hf("c_light", {"safety_factor": 2.1}),
            "c_mid": _hf("c_mid", {"safety_factor": 1.9}),
            "c_heavy": _hf("c_heavy", {"safety_factor": 3.0}),
        }
    )
    report = run_decision_engine(
        contract,
        policy=SelectionPolicy.CHALLENGER_DISAGREEMENT,
        model_oracle=model_oracle,
        mid_oracle=mid_oracle,
        verify_oracle=verify_oracle,
    )
    hf_steps = [s for s in report.steps if s.tier is FidelityTier.HIGH_FIDELITY_FEM]
    # c_light (40g) comes ahead of c_mid (60g) and c_heavy (90g); c_tiny (20g) is fallback after c_light passes
    assert hf_steps[0].candidate_id == "c_light"
    assert hf_steps[0].reason == "lightweight_mid_challenger"
    # c_mid and c_heavy (>= 40g) are pruned immediately once c_light passes!
    assert "c_mid" not in report.verified_results
    assert "c_heavy" not in report.verified_results
    # c_tiny is strictly lighter and still needs HF verification to resolve!
    assert "c_tiny" in report.verified_results
    assert report.status is DecisionStatus.RESOLVED
    assert report.best_verified_id == "c_light"
    assert report.best_verified_value == pytest.approx(40.0)
    assert report.budget_usage.high_fidelity_solves == 2
    assert report.budget_usage.stopped_reason == "resolved"


def test_find_any_above_threshold_early_stop_and_two_sided_window_ranking() -> None:
    contract = DecisionContract(
        candidates=(_cand("under"), _cand("over"), _cand("interior"), _cand("edge")),
        objective=DecisionObjective.FIND_ANY_ABOVE_THRESHOLD,
        objective_qoi="peak_von_mises_mpa",
        requirements=(
            DecisionRequirement(
                id="stress_window", qoi="peak_von_mises_mpa", min=100.0, max=200.0
            ),
        ),
        budget=DecisionBudget(max_high_fidelity_solves=4),
    )
    model_oracle = TableScreeningOracle(
        tier=FidelityTier.MODEL_SURROGATE,
        estimates={
            "under": _est(
                "under",
                FidelityTier.MODEL_SURROGATE,
                "peak_von_mises_mpa",
                80.0,
                low=70.0,
                high=90.0,
            ),
            "over": _est(
                "over",
                FidelityTier.MODEL_SURROGATE,
                "peak_von_mises_mpa",
                260.0,
                low=250.0,
                high=270.0,
            ),
            "edge": _est(
                "edge",
                FidelityTier.MODEL_SURROGATE,
                "peak_von_mises_mpa",
                102.0,
                low=95.0,
                high=110.0,
            ),
            "interior": _est(
                "interior",
                FidelityTier.MODEL_SURROGATE,
                "peak_von_mises_mpa",
                150.0,
                low=140.0,
                high=160.0,
            ),
        },
    )
    verify_oracle = TableVerificationOracle(
        results={
            "under": _hf("under", {"peak_von_mises_mpa": 80.0}),
            "over": _hf("over", {"peak_von_mises_mpa": 260.0}),
            "edge": _hf("edge", {"peak_von_mises_mpa": 102.0}),
            "interior": _hf("interior", {"peak_von_mises_mpa": 150.0}),
        }
    )
    report = run_decision_engine(
        contract,
        policy=SelectionPolicy.TOP_K_MODEL,
        model_oracle=model_oracle,
        verify_oracle=verify_oracle,
    )
    assert report.status is DecisionStatus.RESOLVED
    assert report.best_verified_id == "interior"
    assert report.budget_usage.high_fidelity_solves == 1
    assert report.budget_usage.stopped_reason == "resolved"

    # Also verify UCB_CONFORMAL ranks an interval overlapping the window midpoint ahead of overshoot.
    ucb_model = TableScreeningOracle(
        tier=FidelityTier.MODEL_SURROGATE,
        estimates={
            "under": _est(
                "under",
                FidelityTier.MODEL_SURROGATE,
                "peak_von_mises_mpa",
                80.0,
                low=70.0,
                high=90.0,
            ),
            "over": _est(
                "over",
                FidelityTier.MODEL_SURROGATE,
                "peak_von_mises_mpa",
                260.0,
                low=250.0,
                high=270.0,
            ),
            "edge": _est(
                "edge",
                FidelityTier.MODEL_SURROGATE,
                "peak_von_mises_mpa",
                102.0,
                low=95.0,
                high=108.0,
            ),
            "interior": _est(
                "interior",
                FidelityTier.MODEL_SURROGATE,
                "peak_von_mises_mpa",
                205.0,
                low=145.0,
                high=220.0,
            ),
        },
    )
    r_ucb = run_decision_engine(
        contract,
        policy=SelectionPolicy.UCB_CONFORMAL,
        model_oracle=ucb_model,
        verify_oracle=verify_oracle,
    )
    assert r_ucb.best_verified_id == "interior"
    assert r_ucb.budget_usage.high_fidelity_solves == 1


def test_tight_wall_time_smaller_than_one_hf_solve_and_mid_reservation() -> None:
    contract, model_oracle, mid_oracle, verify_oracle = _study5_fixture(
        max_hf=3,
        max_wall_seconds=10.0,
        hf_cost=15.0,
        mid_cost=2.0,
        model_cost=0.01,
    )
    report = run_decision_engine(
        contract,
        policy=SelectionPolicy.CHALLENGER_DISAGREEMENT,
        model_oracle=model_oracle,
        mid_oracle=mid_oracle,
        verify_oracle=verify_oracle,
    )
    assert report.status is DecisionStatus.UNRESOLVED
    assert report.budget_usage.high_fidelity_solves == 0
    assert report.budget_usage.stopped_reason == "wall_time_budget_exhausted"
    assert report.budget_usage.total_wall_seconds <= 10.0 + 1e-9
    assert report.recommended_next_verifications == ()

    # Remaining wall time caps recommended_next_verifications even in advisory mode.
    c_cap, m_cap, mid_cap, _ = _study5_fixture(
        max_hf=3,
        max_wall_seconds=25.0,
        hf_cost=15.0,
        mid_cost=0.0,
        model_cost=0.01,
    )
    r_cap = run_decision_engine(
        c_cap,
        policy=SelectionPolicy.TOP_K_MODEL,
        model_oracle=m_cap,
        mid_oracle=mid_cap,
        verify_oracle=None,
    )
    assert len(r_cap.recommended_next_verifications) == 1

    # Fair mid-fidelity wall-time reservation shared by TOP_K_MID_FIDELITY.
    # Pool=20, max_hf=3, max_mid=None, max_wall=60, c_hf=15, c_mid=2:
    # b_reserve = min(3, max(1, floor(60/15)-1)) = 3 -> 15s left -> affordable_mid = 7!
    ids = [f"c{i:02d}" for i in range(20)]
    c_res = DecisionContract(
        candidates=tuple(_cand(cid) for cid in ids),
        objective=DecisionObjective.FIND_BEST,
        objective_qoi="stiffness_n_per_mm",
        budget=DecisionBudget(
            max_high_fidelity_solves=3,
            max_mid_fidelity_solves=None,
            max_wall_seconds=60.0,
            unit_costs_seconds={
                FidelityTier.MID_FIDELITY_FEM: 2.0,
                FidelityTier.HIGH_FIDELITY_FEM: 15.0,
            },
        ),
    )
    mid_res = TableScreeningOracle(
        tier=FidelityTier.MID_FIDELITY_FEM,
        estimates={
            cid: _est(
                cid, FidelityTier.MID_FIDELITY_FEM, "stiffness_n_per_mm", float(100 - i)
            )
            for i, cid in enumerate(ids)
        },
        default_elapsed_seconds=2.0,
    )
    v_res = TableVerificationOracle(
        results={
            cid: _hf(cid, {"stiffness_n_per_mm": float(100 - i)})
            for i, cid in enumerate(ids)
        },
        default_elapsed_seconds=15.0,
    )
    r_mid = run_decision_engine(
        c_res,
        policy=SelectionPolicy.TOP_K_MID_FIDELITY,
        mid_oracle=mid_res,
        verify_oracle=v_res,
    )
    assert r_mid.budget_usage.mid_fidelity_solves == 7
    assert r_mid.budget_usage.high_fidelity_solves == 3
    assert r_mid.budget_usage.total_wall_seconds <= 60.0 + 1e-9


def test_all_untrusted_screening_falls_back_cleanly() -> None:
    contract = DecisionContract(
        candidates=(_cand("c3"), _cand("c1"), _cand("c2")),
        objective=DecisionObjective.FIND_BEST,
        objective_qoi="stiffness_n_per_mm",
        budget=DecisionBudget(max_high_fidelity_solves=2),
    )
    untrusted_model = TableScreeningOracle(
        tier=FidelityTier.MODEL_SURROGATE,
        estimates={
            "c3": _est(
                "c3",
                FidelityTier.MODEL_SURROGATE,
                "stiffness_n_per_mm",
                999.0,
                trusted=False,
            ),
            "c1": _est(
                "c1",
                FidelityTier.MODEL_SURROGATE,
                "stiffness_n_per_mm",
                10.0,
                trusted=False,
            ),
            "c2": _est(
                "c2",
                FidelityTier.MODEL_SURROGATE,
                "stiffness_n_per_mm",
                50.0,
                trusted=False,
            ),
        },
    )
    verify_oracle = TableVerificationOracle(
        results={
            "c1": _hf("c1", {"stiffness_n_per_mm": 10.0}),
            "c2": _hf("c2", {"stiffness_n_per_mm": 50.0}),
            "c3": _hf("c3", {"stiffness_n_per_mm": 30.0}),
        }
    )
    report = run_decision_engine(
        contract,
        policy=SelectionPolicy.CHALLENGER_DISAGREEMENT,
        model_oracle=untrusted_model,
        verify_oracle=verify_oracle,
    )
    hf_steps = [s for s in report.steps if s.tier is FidelityTier.HIGH_FIDELITY_FEM]
    assert [(s.candidate_id, s.reason) for s in hf_steps] == [
        ("c1", "untrusted_fallback"),
        ("c2", "untrusted_fallback"),
    ]


def test_random_and_unverified_surrogate_guard_and_opt_in() -> None:
    contract, model_oracle, _mid_oracle, verify_oracle = _study5_fixture(max_hf=3)

    # RANDOM: zero screening cost, deterministic by seed.
    r_a = run_decision_engine(
        contract,
        policy=SelectionPolicy.RANDOM,
        model_oracle=model_oracle,
        verify_oracle=verify_oracle,
        seed=42,
    )
    r_b = run_decision_engine(
        contract,
        policy=SelectionPolicy.RANDOM,
        model_oracle=model_oracle,
        verify_oracle=verify_oracle,
        seed=42,
    )
    assert r_a.budget_usage.model_evals == 0
    assert r_a.budget_usage.mid_fidelity_solves == 0
    assert r_a.budget_usage.high_fidelity_solves == 3
    hf_a = [s for s in r_a.steps if s.tier is FidelityTier.HIGH_FIDELITY_FEM]
    hf_b = [s for s in r_b.steps if s.tier is FidelityTier.HIGH_FIDELITY_FEM]
    assert [s.candidate_id for s in hf_a] == [s.candidate_id for s in hf_b]
    assert all(s.reason == "random_sample" for s in hf_a)

    # Default UNVERIFIED_SURROGATE MUST be refused.
    with pytest.raises(DecisionContractError, match="unverified_surrogate"):
        run_decision_engine(
            contract,
            policy=SelectionPolicy.UNVERIFIED_SURROGATE,
            model_oracle=model_oracle,
        )

    # Opt-in UNVERIFIED_SURROGATE stays epistemically honest (zero HF solves, best_verified_id=None)
    # while exposing unverified_surrogate_pick_id for benchmark scoring.
    r_unv = run_decision_engine(
        contract,
        policy=SelectionPolicy.UNVERIFIED_SURROGATE,
        model_oracle=model_oracle,
        verify_oracle=verify_oracle,
        config=ChallengerConfig(allow_unverified_policy=True),
    )
    assert r_unv.status is DecisionStatus.UNRESOLVED
    assert r_unv.best_verified_id is None
    assert r_unv.budget_usage.high_fidelity_solves == 0
    assert r_unv.evidence_source is EvidenceSource.NONE
    assert r_unv.unverified_surrogate_pick_id == "12_525"
    assert len(r_unv.recommended_next_verifications) == 3


def test_selection_audit_bonferroni_lower_bound_and_disclosure() -> None:
    contract, model_oracle, mid_oracle, verify_oracle = _study5_fixture(max_hf=3)
    report = run_decision_engine(
        contract,
        policy=SelectionPolicy.CHALLENGER_DISAGREEMENT,
        model_oracle=model_oracle,
        mid_oracle=mid_oracle,
        verify_oracle=verify_oracle,
    )
    audit = report.selection_audit
    assert isinstance(audit, SelectionAudit)
    assert audit.pool_size == 8
    assert audit.screened_model_count == 8
    assert audit.screened_mid_fidelity_count == 8
    assert audit.verified_high_fidelity_count == 3
    assert audit.unverified_count == 5
    assert audit.marginal_band_coverage == pytest.approx(0.9)
    # max(0.0, 1.0 - 5 * (1.0 - 0.9)) = 0.5
    assert audit.bonferroni_simultaneous_lower_bound == pytest.approx(0.5)
    assert "Jin" in audit.disclosure and "Ren" in audit.disclosure


def test_step_and_budget_usage_roundtrip_and_config_validation() -> None:
    step = DecisionStep(
        step_index=0,
        tier=FidelityTier.HIGH_FIDELITY_FEM,
        candidate_id="c1",
        reason="model_leader",
        elapsed_seconds=12.5,
        value=95.0,
        passed=True,
        converged=True,
    )
    assert DecisionStep.from_document(step.document()) == step

    usage = BudgetUsage(
        model_evals=8,
        mid_fidelity_solves=4,
        high_fidelity_solves=2,
        physical_tests=0,
        model_seconds=0.08,
        mid_fidelity_seconds=8.0,
        high_fidelity_seconds=30.0,
        total_wall_seconds=38.08,
        stopped_reason="resolved",
    )
    assert BudgetUsage.from_document(usage.document()) == usage

    with pytest.raises(DecisionContractError):
        ChallengerConfig(mid_fidelity_top_k=0)
    with pytest.raises(DecisionContractError):
        ChallengerConfig(challenger_fraction=1.5)
    with pytest.raises(DecisionContractError):
        TableScreeningOracle(tier=FidelityTier.HIGH_FIDELITY_FEM, estimates={})


def test_find_best_minimize_feasibility_nonconverged_and_screening_cap() -> None:
    contract = DecisionContract(
        candidates=(_cand("bad_low"), _cand("ok_mid"), _cand("ok_high")),
        objective=DecisionObjective.FIND_BEST,
        objective_qoi="peak_von_mises_mpa",
        requirements=(DecisionRequirement(id="sf", qoi="safety_factor", min=2.0),),
        budget=DecisionBudget(max_high_fidelity_solves=2, max_screening_evals=2),
    )
    model_oracle = TableScreeningOracle(
        tier=FidelityTier.MODEL_SURROGATE,
        estimates={
            "bad_low": FidelityEstimate(
                candidate_id="bad_low",
                tier=FidelityTier.MODEL_SURROGATE,
                qoi_estimates={
                    "peak_von_mises_mpa": _est(
                        "bad_low",
                        FidelityTier.MODEL_SURROGATE,
                        "peak_von_mises_mpa",
                        50.0,
                    ).qoi_estimates["peak_von_mises_mpa"],
                    "safety_factor": _est(
                        "bad_low",
                        FidelityTier.MODEL_SURROGATE,
                        "safety_factor",
                        1.1,
                    ).qoi_estimates["safety_factor"],
                },
            ),
            "ok_mid": FidelityEstimate(
                candidate_id="ok_mid",
                tier=FidelityTier.MODEL_SURROGATE,
                qoi_estimates={
                    "peak_von_mises_mpa": _est(
                        "ok_mid",
                        FidelityTier.MODEL_SURROGATE,
                        "peak_von_mises_mpa",
                        120.0,
                    ).qoi_estimates["peak_von_mises_mpa"],
                    "safety_factor": _est(
                        "ok_mid",
                        FidelityTier.MODEL_SURROGATE,
                        "safety_factor",
                        2.5,
                    ).qoi_estimates["safety_factor"],
                },
            ),
            "ok_high": FidelityEstimate(
                candidate_id="ok_high",
                tier=FidelityTier.MODEL_SURROGATE,
                qoi_estimates={
                    "peak_von_mises_mpa": _est(
                        "ok_high",
                        FidelityTier.MODEL_SURROGATE,
                        "peak_von_mises_mpa",
                        160.0,
                    ).qoi_estimates["peak_von_mises_mpa"],
                    "safety_factor": _est(
                        "ok_high",
                        FidelityTier.MODEL_SURROGATE,
                        "safety_factor",
                        3.0,
                    ).qoi_estimates["safety_factor"],
                },
            ),
        },
    )
    verify_oracle = TableVerificationOracle(
        results={
            "ok_mid": _hf(
                "ok_mid",
                {"peak_von_mises_mpa": 120.0, "safety_factor": 2.4},
                converged=False,
                failure_reason="newton_diverged",
            ),
            "bad_low": _hf(
                "bad_low",
                {"peak_von_mises_mpa": 50.0, "safety_factor": 1.1},
            ),
        }
    )
    report = run_decision_engine(
        contract,
        policy=SelectionPolicy.TOP_K_MODEL,
        model_oracle=model_oracle,
        verify_oracle=verify_oracle,
    )
    assert report.budget_usage.model_evals == 2
    assert "ok_high" not in report.model_estimates
    hf_steps = [s for s in report.steps if s.tier is FidelityTier.HIGH_FIDELITY_FEM]
    assert hf_steps[0].candidate_id == "ok_mid"
    assert hf_steps[0].converged is False
    assert hf_steps[0].passed is False
    assert report.status is DecisionStatus.UNRESOLVED
    assert report.best_verified_id is None


def test_b3_distinct_leaders_and_oracle_default_elapsed() -> None:
    contract, model_oracle, mid_oracle, verify_oracle = _study5_fixture(
        max_hf=3, mid_leader_is_model_leader=False
    )
    report = run_decision_engine(
        contract,
        policy=SelectionPolicy.CHALLENGER_DISAGREEMENT,
        model_oracle=model_oracle,
        mid_oracle=mid_oracle,
        verify_oracle=verify_oracle,
    )
    hf_steps = [s for s in report.steps if s.tier is FidelityTier.HIGH_FIDELITY_FEM]
    assert [(s.candidate_id, s.reason) for s in hf_steps] == [
        ("12_525", "model_leader"),
        ("14_107", "mid_fidelity_leader"),
        ("125_58", "mid_fidelity_rank_fill"),
    ]
    assert hf_steps[0].elapsed_seconds == pytest.approx(15.0)

    # Explicit non-zero elapsed_seconds on an entry is preserved over default.
    custom = TableVerificationOracle(
        results={
            "12_525": _hf("12_525", {"stiffness_n_per_mm": 93.0}, elapsed_seconds=4.5)
        },
        default_elapsed_seconds=15.0,
    )
    res = custom.verify(contract.candidates[0])
    assert res is not None and res.elapsed_seconds == pytest.approx(4.5)


def test_selection_audit_excludes_non_converged_from_verified_count() -> None:
    ids = ["c1", "c2", "c3", "c4"]
    contract = DecisionContract(
        candidates=tuple(_cand(cid) for cid in ids),
        objective=DecisionObjective.FIND_BEST,
        objective_qoi="stiffness_n_per_mm",
        budget=DecisionBudget(max_high_fidelity_solves=2),
    )
    model_oracle = TableScreeningOracle(
        tier=FidelityTier.MODEL_SURROGATE,
        estimates={
            cid: _est(
                cid,
                FidelityTier.MODEL_SURROGATE,
                "stiffness_n_per_mm",
                100.0 - 5.0 * i,
                low=80.0,
                high=120.0,
                marginal_coverage=0.9,
            )
            for i, cid in enumerate(ids)
        },
    )
    verify_oracle = TableVerificationOracle(
        results={
            "c1": _hf("c1", {"stiffness_n_per_mm": 100.0}, converged=True),
            "c2": _hf(
                "c2",
                {"stiffness_n_per_mm": 95.0},
                converged=False,
                failure_reason="newton_diverged",
            ),
        }
    )
    report = run_decision_engine(
        contract,
        policy=SelectionPolicy.TOP_K_MODEL,
        model_oracle=model_oracle,
        verify_oracle=verify_oracle,
    )
    assert len(report.verified_results) == 2
    audit = report.selection_audit
    assert audit.verified_high_fidelity_count == 1
    assert audit.unverified_count == 3
    # max(0.0, 1.0 - 3 * (1.0 - 0.9)) = 0.7 (not 0.8 from counting non-converged c2)
    assert audit.bonferroni_simultaneous_lower_bound == pytest.approx(0.7)


def test_lightest_feasible_model_feasible_mid_straddle_classification() -> None:
    contract = DecisionContract(
        candidates=(
            _cand("c_z_straddle", mass_g=50.0),
            _cand("c_a_untrusted", mass_g=50.0),
        ),
        objective=DecisionObjective.LIGHTEST_FEASIBLE,
        objective_qoi="mass_g",
        requirements=(DecisionRequirement(id="sf", qoi="safety_factor", min=2.0),),
        budget=DecisionBudget(max_high_fidelity_solves=2),
    )
    model_oracle = TableScreeningOracle(
        tier=FidelityTier.MODEL_SURROGATE,
        estimates={
            "c_z_straddle": _est(
                "c_z_straddle", FidelityTier.MODEL_SURROGATE, "safety_factor", 2.3
            ),
            "c_a_untrusted": _est(
                "c_a_untrusted",
                FidelityTier.MODEL_SURROGATE,
                "safety_factor",
                2.5,
                trusted=False,
            ),
        },
    )
    mid_oracle = TableScreeningOracle(
        tier=FidelityTier.MID_FIDELITY_FEM,
        estimates={
            "c_z_straddle": _est(
                "c_z_straddle",
                FidelityTier.MID_FIDELITY_FEM,
                "safety_factor",
                1.9,
                low=1.7,
                high=2.2,
            ),
            "c_a_untrusted": _est(
                "c_a_untrusted",
                FidelityTier.MID_FIDELITY_FEM,
                "safety_factor",
                2.4,
                trusted=False,
            ),
        },
    )
    verify_oracle = TableVerificationOracle(
        results={
            "c_z_straddle": _hf("c_z_straddle", {"safety_factor": 1.8}),
            "c_a_untrusted": _hf("c_a_untrusted", {"safety_factor": 1.8}),
        }
    )
    report = run_decision_engine(
        contract,
        policy=SelectionPolicy.CHALLENGER_DISAGREEMENT,
        model_oracle=model_oracle,
        mid_oracle=mid_oracle,
        verify_oracle=verify_oracle,
    )
    hf_steps = [s for s in report.steps if s.tier is FidelityTier.HIGH_FIDELITY_FEM]
    assert [(s.candidate_id, s.reason) for s in hf_steps] == [
        ("c_z_straddle", "lightweight_straddler"),
        ("c_a_untrusted", "untrusted_fallback"),
    ]


def test_stage1_wall_time_exhausted_does_not_leak_stale_stopped_reason() -> None:
    # Stage 1 stops on wall time (1.0s with 0.6s per model eval), while c_hf=0.0
    # lets Stage 3 verify all candidates and reach RESOLVED / INFEASIBLE / budget cap.
    c_resolved = DecisionContract(
        candidates=(_cand("c1"), _cand("c2")),
        objective=DecisionObjective.FIND_ANY_ABOVE_THRESHOLD,
        objective_qoi="safety_factor",
        requirements=(DecisionRequirement(id="sf", qoi="safety_factor", min=2.0),),
        budget=DecisionBudget(
            max_high_fidelity_solves=2,
            max_wall_seconds=1.0,
            unit_costs_seconds={
                FidelityTier.MODEL_SURROGATE: 0.6,
                FidelityTier.HIGH_FIDELITY_FEM: 0.0,
            },
        ),
    )
    model_oracle = TableScreeningOracle(
        tier=FidelityTier.MODEL_SURROGATE,
        estimates={
            "c1": _est("c1", FidelityTier.MODEL_SURROGATE, "safety_factor", 2.5),
            "c2": _est("c2", FidelityTier.MODEL_SURROGATE, "safety_factor", 2.6),
        },
        default_elapsed_seconds=0.6,
    )
    r_res = run_decision_engine(
        c_resolved,
        policy=SelectionPolicy.TOP_K_MODEL,
        model_oracle=model_oracle,
        verify_oracle=TableVerificationOracle(
            results={
                "c1": _hf("c1", {"safety_factor": 1.0}),
                "c2": _hf("c2", {"safety_factor": 2.5}),
            }
        ),
    )
    assert r_res.budget_usage.model_evals == 1
    assert r_res.status is DecisionStatus.RESOLVED
    assert r_res.budget_usage.stopped_reason == "resolved"

    r_inf = run_decision_engine(
        c_resolved,
        policy=SelectionPolicy.TOP_K_MODEL,
        model_oracle=model_oracle,
        verify_oracle=TableVerificationOracle(
            results={
                "c1": _hf("c1", {"safety_factor": 1.0}),
                "c2": _hf("c2", {"safety_factor": 1.2}),
            }
        ),
    )
    assert r_inf.budget_usage.model_evals == 1
    assert r_inf.status is DecisionStatus.INFEASIBLE
    assert r_inf.budget_usage.stopped_reason == "infeasible"

    c_cap = DecisionContract(
        candidates=(_cand("c1"), _cand("c2"), _cand("c3")),
        objective=DecisionObjective.FIND_BEST,
        objective_qoi="stiffness_n_per_mm",
        budget=DecisionBudget(
            max_high_fidelity_solves=2,
            max_wall_seconds=1.0,
            unit_costs_seconds={
                FidelityTier.MODEL_SURROGATE: 0.6,
                FidelityTier.HIGH_FIDELITY_FEM: 0.0,
            },
        ),
    )
    m_cap = TableScreeningOracle(
        tier=FidelityTier.MODEL_SURROGATE,
        estimates={
            cid: _est(cid, FidelityTier.MODEL_SURROGATE, "stiffness_n_per_mm", 10.0)
            for cid in ("c1", "c2", "c3")
        },
        default_elapsed_seconds=0.6,
    )
    r_cap = run_decision_engine(
        c_cap,
        policy=SelectionPolicy.TOP_K_MODEL,
        model_oracle=m_cap,
        verify_oracle=TableVerificationOracle(
            results={
                cid: _hf(cid, {"stiffness_n_per_mm": 10.0})
                for cid in ("c1", "c2", "c3")
            }
        ),
    )
    assert r_cap.budget_usage.model_evals == 1
    assert r_cap.budget_usage.high_fidelity_solves == 2
    assert r_cap.budget_usage.stopped_reason == "high_fidelity_budget_exhausted"


def test_prior_external_or_non_converged_upgraded_to_workspace_receipt() -> None:
    contract = DecisionContract(
        candidates=(_cand("c1"), _cand("c2")),
        objective=DecisionObjective.FIND_BEST,
        objective_qoi="breaking_load_n",
        budget=DecisionBudget(max_high_fidelity_solves=2),
    )
    prior = run_decision_engine(
        contract,
        policy=SelectionPolicy.RANDOM,
        verify_oracle=TableVerificationOracle(
            results={
                "c1": HighFidelityResult(
                    candidate_id="c1",
                    qoi_values={"breaking_load_n": 85.0},
                    converged=True,
                    evidence_source=EvidenceSource.EXTERNAL_TABLE,
                ),
                "c2": HighFidelityResult(
                    candidate_id="c2",
                    qoi_values={"breaking_load_n": 80.0},
                    converged=False,
                    evidence_source=EvidenceSource.WORKSPACE_RECEIPTS,
                    failure_reason="stopped early",
                ),
            }
        ),
    )
    assert prior.status is DecisionStatus.UNRESOLVED
    assert prior.budget_usage.high_fidelity_solves == 2
    assert prior.evidence_source is EvidenceSource.MIXED

    upgraded = run_decision_engine(
        contract,
        policy=SelectionPolicy.RANDOM,
        prior_report=prior.document(),
        verify_oracle=TableVerificationOracle(
            results={
                "c1": HighFidelityResult(
                    candidate_id="c1",
                    qoi_values={"breaking_load_n": 88.0},
                    converged=True,
                    evidence_source=EvidenceSource.WORKSPACE_RECEIPTS,
                ),
                "c2": HighFidelityResult(
                    candidate_id="c2",
                    qoi_values={"breaking_load_n": 95.0},
                    converged=True,
                    evidence_source=EvidenceSource.WORKSPACE_RECEIPTS,
                ),
            }
        ),
    )
    assert upgraded.status is DecisionStatus.RESOLVED
    assert upgraded.evidence_source is EvidenceSource.WORKSPACE_RECEIPTS
    assert upgraded.best_verified_id == "c2"
    assert upgraded.best_verified_value == pytest.approx(95.0)
    assert upgraded.budget_usage.high_fidelity_solves == 2
    upgrade_steps = [
        s for s in upgraded.steps if s.reason == "upgraded_to_workspace_receipt"
    ]
    assert [s.candidate_id for s in upgrade_steps] == ["c1", "c2"]


def test_import_isolation_no_fem_skfem_or_torch() -> None:
    script = (
        "import sys; "
        "import piginot.active.decision_engine; "
        "bad = [m for m in ('piginot.fem', 'skfem', 'torch') if m in sys.modules]; "
        "assert not bad, f'unexpected imports: {bad}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_out_of_order_partial_oracle_budget_exhaustion_stopped_reason() -> None:
    contract, model_oracle, mid_oracle, verify_oracle = _study5_fixture(max_hf=2)
    # Only supply candidates NOT at the front of the queue (rank 1 is 12_525).
    out_of_order = TableVerificationOracle(
        results={
            "14_107": verify_oracle.results["14_107"],
            "125_58": verify_oracle.results["125_58"],
        },
        default_elapsed_seconds=15.0,
    )
    report = run_decision_engine(
        contract,
        policy=SelectionPolicy.TOP_K_MODEL,
        model_oracle=model_oracle,
        mid_oracle=mid_oracle,
        verify_oracle=out_of_order,
    )
    assert report.status is DecisionStatus.UNRESOLVED
    assert report.budget_usage.high_fidelity_solves == 2
    assert report.budget_usage.stopped_reason == "high_fidelity_budget_exhausted"
    assert report.recommended_next_verifications == ()


def test_lightest_feasible_top_k_model_vs_ucb_conformal_order() -> None:
    contract = DecisionContract(
        candidates=(
            _cand("light_straddler", mass_g=40.0),
            _cand("heavy_feasible", mass_g=60.0),
        ),
        objective=DecisionObjective.LIGHTEST_FEASIBLE,
        objective_qoi="mass_g",
        requirements=(DecisionRequirement(id="sf", qoi="safety_factor", min=2.0),),
        budget=DecisionBudget(max_high_fidelity_solves=1),
    )
    model_oracle = TableScreeningOracle(
        tier=FidelityTier.MODEL_SURROGATE,
        estimates={
            "light_straddler": _est(
                "light_straddler",
                FidelityTier.MODEL_SURROGATE,
                "safety_factor",
                1.9,
                low=1.6,
                high=2.3,
            ),
            "heavy_feasible": _est(
                "heavy_feasible",
                FidelityTier.MODEL_SURROGATE,
                "safety_factor",
                2.5,
                low=2.2,
                high=2.8,
            ),
        },
    )
    mid_oracle = TableScreeningOracle(
        tier=FidelityTier.MID_FIDELITY_FEM,
        estimates={
            cid: _est(
                cid,
                FidelityTier.MID_FIDELITY_FEM,
                "safety_factor",
                est.interval_for("safety_factor").value,  # type: ignore[union-attr]
                low=est.interval_for("safety_factor").low,  # type: ignore[union-attr]
                high=est.interval_for("safety_factor").high,  # type: ignore[union-attr]
            )
            for cid, est in model_oracle.estimates.items()
        },
    )
    r_model = run_decision_engine(
        contract,
        policy=SelectionPolicy.TOP_K_MODEL,
        model_oracle=model_oracle,
        verify_oracle=None,
    )
    r_ucb = run_decision_engine(
        contract,
        policy=SelectionPolicy.UCB_CONFORMAL,
        model_oracle=model_oracle,
        verify_oracle=None,
    )
    r_mid = run_decision_engine(
        contract,
        policy=SelectionPolicy.TOP_K_MID_FIDELITY,
        mid_oracle=mid_oracle,
        verify_oracle=None,
    )
    assert [r.candidate_id for r in r_model.recommended_next_verifications] == [
        "heavy_feasible"
    ]
    assert [r.candidate_id for r in r_ucb.recommended_next_verifications] == [
        "light_straddler"
    ]
    assert [r.candidate_id for r in r_mid.recommended_next_verifications] == [
        "heavy_feasible"
    ]
