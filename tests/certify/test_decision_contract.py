"""Tests for pool-level DecisionContract schema and status judgment."""

from __future__ import annotations

import hashlib
import math
from typing import Any

import pytest

from piginot.certify.decision_contract import (
    DECISION_BENCHMARK_RELPATH,
    DECISION_CONTRACT_FILENAME,
    DECISION_CONTRACT_SCHEMA,
    DECISION_QOIS,
    DECISION_REPORT_RELPATH,
    DECISION_REPORT_SCHEMA,
    DECISION_SCOPE,
    MAX_DECISION_CANDIDATES,
    MAX_DECISION_REQUIREMENTS,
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
    ObjectiveSense,
    QoiInterval,
    StatusJudgment,
    UnresolvedAlternative,
    check_candidate_feasibility,
    judge_decision_status,
    number_decision_requirement_ids,
    verify_decision_report,
)
from piginot.certify.requirement_contract import QOIS
from piginot.contracts.canonical import canonical_json_bytes


def _make_candidates(
    *ids: str, masses: dict[str, float] | None = None
) -> tuple[CandidateSpec, ...]:
    masses = masses or {}
    return tuple(
        CandidateSpec(
            candidate_id=cid,
            mass_g=masses.get(cid),
            artifact_path=f"candidates/{cid}.step",
            metadata={"family": "bracket"},
        )
        for cid in ids
    )


def _make_budget(**overrides: Any) -> DecisionBudget:
    kwargs: dict[str, Any] = {
        "max_high_fidelity_solves": 3,
        "max_mid_fidelity_solves": 10,
        "max_screening_evals": 100,
        "max_wall_seconds": 60.0,
        "max_physical_tests": 1,
        "unit_costs_seconds": {
            FidelityTier.MODEL_SURROGATE: 0.01,
            FidelityTier.MID_FIDELITY_FEM: 2.0,
            FidelityTier.HIGH_FIDELITY_FEM: 15.0,
            FidelityTier.PHYSICAL_TEST: 3600.0,
        },
    }
    kwargs.update(overrides)
    return DecisionBudget(**kwargs)


def test_constants_and_qoi_catalog() -> None:
    assert DECISION_CONTRACT_SCHEMA == "formamech.decision-contract-v1"
    assert DECISION_REPORT_SCHEMA == "formamech.decision-report-v1"
    assert DECISION_CONTRACT_FILENAME == "decision_contract_3d.json"
    assert DECISION_REPORT_RELPATH == "results_3d/decision_report_3d.json"
    assert DECISION_BENCHMARK_RELPATH == "results_3d/decision_benchmark_3d.json"
    assert MAX_DECISION_CANDIDATES == 10_000
    assert MAX_DECISION_REQUIREMENTS == 24
    assert "numerical" in DECISION_SCOPE.lower()
    assert "experimental validation" in DECISION_SCOPE.lower()
    assert "marginal" in DECISION_SCOPE.lower()

    assert set(QOIS.keys()).issubset(DECISION_QOIS.keys())
    assert DECISION_QOIS["breaking_load_n"].unit == "N"
    assert DECISION_QOIS["breaking_load_n"].default_sense is ObjectiveSense.MAXIMIZE
    assert DECISION_QOIS["volume_cm3"].unit == "cm^3"
    assert DECISION_QOIS["volume_cm3"].default_sense is ObjectiveSense.MINIMIZE
    for max_qoi in (
        "safety_factor",
        "stiffness_n_per_mm",
        "cycles_until_crack",
        "cycles_to_break",
        "breaking_load_factor",
        "breaking_load_n",
    ):
        assert DECISION_QOIS[max_qoi].default_sense is ObjectiveSense.MAXIMIZE
    for min_qoi in (
        "peak_von_mises_mpa",
        "max_displacement_mm",
        "mass_g",
        "volume_cm3",
    ):
        assert DECISION_QOIS[min_qoi].default_sense is ObjectiveSense.MINIMIZE


def test_contract_round_trip_and_tamper_detection() -> None:
    contract = DecisionContract(
        candidates=_make_candidates(
            "c1", "c2", "c3", masses={"c1": 100.0, "c2": 80.0, "c3": 120.0}
        ),
        objective=DecisionObjective.FIND_BEST,
        objective_qoi="stiffness_n_per_mm",
        budget=_make_budget(),
        requirements=(
            DecisionRequirement(
                id="sf-min", qoi="safety_factor", min=1.5, note="margin"
            ),
        ),
        title="Bracket pool selection",
        statement="Pick the stiffest safe bracket.",
        load_case_sha256="a" * 64,
    )
    assert contract.objective_sense is ObjectiveSense.MAXIMIZE
    assert contract.screened_qoi == "stiffness_n_per_mm"

    signed = contract.signed_document()
    assert signed["schema"] == DECISION_CONTRACT_SCHEMA
    assert signed["numerical_only"] is True
    assert signed["experimental_validation_tier"] == "UNVALIDATED"
    assert signed["contract_sha256"] == contract.contract_sha256

    restored = DecisionContract.from_document(signed)
    assert restored == contract
    assert restored.contract_sha256 == contract.contract_sha256
    assert set(restored.candidate_map()) == {"c1", "c2", "c3"}

    tampered = dict(signed)
    tampered["title"] = "Tampered title"
    with pytest.raises(DecisionContractError, match="contract_sha256"):
        DecisionContract.from_document(tampered)

    wrong_schema = dict(signed)
    wrong_schema["schema"] = "formamech.other-v0"
    with pytest.raises(DecisionContractError, match="schema"):
        DecisionContract.from_document(wrong_schema)

    tampered_tier = dict(signed)
    tampered_tier["experimental_validation_tier"] = "VALIDATED"
    with pytest.raises(DecisionContractError):
        DecisionContract.from_document(tampered_tier)


def test_revision_and_supersedes_validation() -> None:
    prev_hash = "b" * 64
    with pytest.raises(DecisionContractError, match="supersedes"):
        DecisionContract(
            candidates=_make_candidates("c1"),
            objective=DecisionObjective.FIND_BEST,
            objective_qoi="stiffness_n_per_mm",
            budget=_make_budget(),
            revision=2,
            change_reason="tightened budget",
        )
    with pytest.raises(DecisionContractError, match="change_reason"):
        DecisionContract(
            candidates=_make_candidates("c1"),
            objective=DecisionObjective.FIND_BEST,
            objective_qoi="stiffness_n_per_mm",
            budget=_make_budget(),
            revision=2,
            supersedes=prev_hash,
            change_reason="   ",
        )
    with pytest.raises(DecisionContractError, match="supersedes"):
        DecisionContract(
            candidates=_make_candidates("c1"),
            objective=DecisionObjective.FIND_BEST,
            objective_qoi="stiffness_n_per_mm",
            budget=_make_budget(),
            revision=2,
            supersedes="not-a-sha",
            change_reason="updated load case",
        )
    revised = DecisionContract(
        candidates=_make_candidates("c1"),
        objective=DecisionObjective.FIND_BEST,
        objective_qoi="stiffness_n_per_mm",
        budget=_make_budget(),
        revision=2,
        supersedes=prev_hash,
        change_reason="tightened safety factor",
    )
    assert revised.revision == 2
    assert revised.supersedes == prev_hash


def test_candidate_and_budget_validation() -> None:
    for bad_id in ("", "../escape", "a/../b", "a/..", ".hidden", "has space"):
        with pytest.raises(DecisionContractError):
            CandidateSpec(candidate_id=bad_id)

    for bad_path in (
        "/abs/path.step",
        "../escape.step",
        "a/../b.step",
        "C:/win/a.step",
    ):
        with pytest.raises(DecisionContractError):
            CandidateSpec(candidate_id="ok", artifact_path=bad_path)

    with pytest.raises(DecisionContractError):
        CandidateSpec(candidate_id="ok", mass_g=0.0)
    with pytest.raises(DecisionContractError):
        CandidateSpec(candidate_id="ok", volume_cm3=-1.0)
    with pytest.raises(DecisionContractError):
        CandidateSpec(candidate_id="ok", mass_g=math.nan)

    with pytest.raises(DecisionContractError, match="duplicate"):
        DecisionContract(
            candidates=_make_candidates("dup", "dup"),
            objective=DecisionObjective.FIND_BEST,
            objective_qoi="stiffness_n_per_mm",
            budget=_make_budget(),
        )

    with pytest.raises(DecisionContractError):
        DecisionContract(
            candidates=(),
            objective=DecisionObjective.FIND_BEST,
            objective_qoi="stiffness_n_per_mm",
            budget=_make_budget(),
        )

    # LIGHTEST_FEASIBLE validation: missing mass/volume, wrong objective_qoi, wrong sense, missing reqs
    req = DecisionRequirement(id="sf", qoi="safety_factor", min=1.5)
    with pytest.raises(DecisionContractError, match="mass_g"):
        DecisionContract(
            candidates=_make_candidates("c1", "c2", masses={"c1": 50.0}),
            objective=DecisionObjective.LIGHTEST_FEASIBLE,
            objective_qoi="mass_g",
            budget=_make_budget(),
            requirements=(req,),
        )
    with pytest.raises(DecisionContractError):
        DecisionContract(
            candidates=_make_candidates("c1", masses={"c1": 50.0}),
            objective=DecisionObjective.LIGHTEST_FEASIBLE,
            objective_qoi="stiffness_n_per_mm",
            budget=_make_budget(),
            requirements=(req,),
        )
    with pytest.raises(DecisionContractError):
        DecisionContract(
            candidates=_make_candidates("c1", masses={"c1": 50.0}),
            objective=DecisionObjective.LIGHTEST_FEASIBLE,
            objective_qoi="mass_g",
            objective_sense=ObjectiveSense.MAXIMIZE,
            budget=_make_budget(),
            requirements=(req,),
        )
    with pytest.raises(DecisionContractError):
        DecisionContract(
            candidates=_make_candidates("c1", masses={"c1": 50.0}),
            objective=DecisionObjective.LIGHTEST_FEASIBLE,
            objective_qoi="mass_g",
            budget=_make_budget(),
            requirements=(),
        )
    with pytest.raises(DecisionContractError):
        DecisionContract(
            candidates=_make_candidates("c1"),
            objective=DecisionObjective.FIND_ANY_ABOVE_THRESHOLD,
            objective_qoi="safety_factor",
            budget=_make_budget(),
            requirements=(),
        )

    # PHYSICAL_TEST budget field & validation
    budget = _make_budget(max_physical_tests=2)
    assert budget.max_physical_tests == 2
    assert budget.cost_for(FidelityTier.PHYSICAL_TEST) == 3600.0
    assert DecisionBudget.from_document(budget.document()) == budget

    with pytest.raises(DecisionContractError):
        _make_budget(max_high_fidelity_solves=0)
    with pytest.raises(DecisionContractError):
        _make_budget(max_high_fidelity_solves=True)
    with pytest.raises(DecisionContractError):
        _make_budget(max_physical_tests=-1)
    with pytest.raises(DecisionContractError):
        _make_budget(max_wall_seconds=0.0)


def test_number_decision_requirement_ids() -> None:
    rows = [
        {"qoi": "safety_factor", "min": 1.5},
        {"id": "req-2", "qoi": "mass_g", "max": 100.0},
        {"qoi": "stiffness_n_per_mm", "min": 200.0},
    ]
    numbered = number_decision_requirement_ids(rows)
    ids = [r["id"] for r in numbered]
    assert len(set(ids)) == 3
    assert ids[1] == "req-2"
    assert ids[0].startswith("req-")
    assert ids[2].startswith("req-")
    assert "id" not in rows[0]


def test_requirement_windows_and_margins() -> None:
    # Two-sided window [180, 220], center 200, half-width 20
    two_sided = DecisionRequirement(
        id="stiff", qoi="stiffness_n_per_mm", min=180.0, max=220.0
    )
    assert two_sided.is_satisfied(180.0)
    assert two_sided.is_satisfied(200.0)
    assert two_sided.is_satisfied(220.0)
    assert not two_sided.is_satisfied(179.9)
    assert not two_sided.is_satisfied(220.1)

    assert two_sided.interval_can_satisfy(170.0, 185.0)
    assert not two_sided.interval_can_satisfy(150.0, 179.0)
    assert not two_sided.interval_can_satisfy(221.0, 250.0)
    assert two_sided.interval_guarantees(180.0, 220.0)
    assert two_sided.interval_guarantees(190.0, 210.0)
    assert not two_sided.interval_guarantees(175.0, 210.0)
    assert not two_sided.interval_guarantees(190.0, 225.0)

    assert two_sided.signed_margin(200.0) == pytest.approx(1.0)
    assert two_sided.signed_margin(180.0) == pytest.approx(0.0)
    assert two_sided.signed_margin(220.0) == pytest.approx(0.0)
    assert two_sided.signed_margin(170.0) == pytest.approx(-0.5)
    assert two_sided.signed_margin(230.0) == pytest.approx(-0.5)

    assert two_sided.optimistic_margin(150.0, 250.0) == pytest.approx(1.0)
    assert two_sided.optimistic_margin(150.0, 170.0) == pytest.approx(-0.5)
    assert two_sided.optimistic_margin(230.0, 250.0) == pytest.approx(-0.5)

    # Min-only window >= 2.0
    min_only = DecisionRequirement(id="sf", qoi="safety_factor", min=2.0)
    assert min_only.signed_margin(3.0) == pytest.approx(0.5)
    assert min_only.signed_margin(1.0) == pytest.approx(-0.5)
    assert min_only.optimistic_margin(1.0, 3.0) == pytest.approx(0.5)

    # Max-only window <= 0.5 (denominator max(abs(0.5), 1.0) == 1.0)
    max_only = DecisionRequirement(id="disp", qoi="max_displacement_mm", max=0.5)
    assert max_only.signed_margin(0.25) == pytest.approx(0.25)
    assert max_only.signed_margin(1.0) == pytest.approx(-0.5)
    assert max_only.optimistic_margin(0.25, 1.0) == pytest.approx(0.25)

    with pytest.raises(DecisionContractError):
        DecisionRequirement(id="bad", qoi="safety_factor")
    with pytest.raises(DecisionContractError):
        DecisionRequirement(id="bad", qoi="safety_factor", min=2.0, max=2.0)


def test_qoi_interval_and_fidelity_estimate_round_trip() -> None:
    iv = QoiInterval(
        value=10.0, low=9.0, high=11.0, is_certified_bound=True, marginal_coverage=0.95
    )
    est = FidelityEstimate.scalar(
        "c1",
        FidelityTier.MID_FIDELITY_FEM,
        "stiffness_n_per_mm",
        210.0,
        low=205.0,
        high=215.0,
        is_certified_bound=True,
        elapsed_seconds=1.2,
    )
    assert iv.is_certified_bound is True
    assert est.interval_for("stiffness_n_per_mm") is not None
    assert est.interval_for("mass_g") is None
    restored = FidelityEstimate.from_document(est.document())
    assert restored == est

    with pytest.raises(DecisionContractError):
        QoiInterval(value=10.0, low=12.0, high=15.0)
    with pytest.raises(DecisionContractError):
        QoiInterval(value=10.0, marginal_coverage=0.0)
    with pytest.raises(DecisionContractError):
        QoiInterval(value=10.0, marginal_coverage=1.5)


def test_find_best_marginal_never_resolves_but_certified_resolves() -> None:
    contract = DecisionContract(
        candidates=_make_candidates("c1", "c2"),
        objective=DecisionObjective.FIND_BEST,
        objective_qoi="stiffness_n_per_mm",
        budget=_make_budget(),
    )
    verified = {
        "c1": HighFidelityResult(
            candidate_id="c1",
            qoi_values={"stiffness_n_per_mm": 250.0},
            converged=True,
            evidence_source=EvidenceSource.WORKSPACE_RECEIPTS,
        )
    }

    # Marginal band says c2 < 250 -> must stay UNRESOLVED with unverified_outside_band_count == 1
    marginal_est = {
        "c2": FidelityEstimate.scalar(
            "c2",
            FidelityTier.MODEL_SURROGATE,
            "stiffness_n_per_mm",
            180.0,
            low=160.0,
            high=200.0,
            is_certified_bound=False,
            marginal_coverage=0.95,
        )
    }
    j_marginal = judge_decision_status(contract, verified, model_estimates=marginal_est)
    assert isinstance(j_marginal, StatusJudgment)
    assert j_marginal.status is DecisionStatus.UNRESOLVED
    assert j_marginal.best_verified_id == "c1"
    assert j_marginal.best_verified_value == pytest.approx(250.0)
    assert j_marginal.unverified_outside_band_count == 1

    # Certified bound says c2 < 250 -> RESOLVED
    certified_est = {
        "c2": FidelityEstimate.scalar(
            "c2",
            FidelityTier.MID_FIDELITY_FEM,
            "stiffness_n_per_mm",
            180.0,
            low=160.0,
            high=200.0,
            is_certified_bound=True,
        )
    }
    j_certified = judge_decision_status(contract, verified, mid_estimates=certified_est)
    assert j_certified.status is DecisionStatus.RESOLVED
    assert j_certified.best_verified_id == "c1"
    assert j_certified.unverified_outside_band_count == 0
    assert j_certified.unresolved_alternatives == ()

    # Untrusted certified bound must NOT resolve
    untrusted_est = {
        "c2": FidelityEstimate.scalar(
            "c2",
            FidelityTier.MID_FIDELITY_FEM,
            "stiffness_n_per_mm",
            180.0,
            low=160.0,
            high=200.0,
            trusted=False,
            is_certified_bound=True,
        )
    }
    j_untrusted = judge_decision_status(contract, verified, mid_estimates=untrusted_est)
    assert j_untrusted.status is DecisionStatus.UNRESOLVED
    assert len(j_untrusted.unresolved_alternatives) == 1
    assert isinstance(j_untrusted.unresolved_alternatives[0], UnresolvedAlternative)


def test_find_any_above_threshold_statuses() -> None:
    contract = DecisionContract(
        candidates=_make_candidates("c1", "c2"),
        objective=DecisionObjective.FIND_ANY_ABOVE_THRESHOLD,
        objective_qoi="safety_factor",
        budget=_make_budget(),
        requirements=(DecisionRequirement(id="sf", qoi="safety_factor", min=2.0),),
    )

    # Early RESOLVED as soon as one converged candidate meets requirement
    j_resolved = judge_decision_status(
        contract,
        {
            "c1": HighFidelityResult(
                candidate_id="c1",
                qoi_values={"safety_factor": 2.4},
                converged=True,
            )
        },
    )
    assert j_resolved.status is DecisionStatus.RESOLVED
    assert j_resolved.best_verified_id == "c1"

    # UNRESOLVED with straddler when c1 failed and c2 unverified
    j_unresolved = judge_decision_status(
        contract,
        {
            "c1": HighFidelityResult(
                candidate_id="c1",
                qoi_values={"safety_factor": 1.2},
                converged=True,
            )
        },
        model_estimates={
            "c2": FidelityEstimate.scalar(
                "c2",
                FidelityTier.MODEL_SURROGATE,
                "safety_factor",
                2.1,
                low=1.8,
                high=2.4,
            )
        },
    )
    assert j_unresolved.status is DecisionStatus.UNRESOLVED
    assert j_unresolved.best_verified_id is None
    assert len(j_unresolved.unresolved_alternatives) == 1
    assert j_unresolved.unresolved_alternatives[0].candidate_id == "c2"

    # Exact INFEASIBLE when all candidates converged-verified failing
    j_infeasible = judge_decision_status(
        contract,
        {
            "c1": HighFidelityResult("c1", {"safety_factor": 1.2}, converged=True),
            "c2": HighFidelityResult("c2", {"safety_factor": 1.9}, converged=True),
        },
    )
    assert j_infeasible.status is DecisionStatus.INFEASIBLE
    assert j_infeasible.verified_infeasible_ids == ("c1", "c2")
    assert j_infeasible.verified_feasible_ids == ()


def test_lightest_feasible_ignores_heavier_unverified() -> None:
    contract = DecisionContract(
        candidates=_make_candidates(
            "heavy",
            "medium",
            "light",
            masses={"heavy": 200.0, "medium": 100.0, "light": 60.0},
        ),
        objective=DecisionObjective.LIGHTEST_FEASIBLE,
        objective_qoi="mass_g",
        budget=_make_budget(),
        requirements=(
            DecisionRequirement(id="sf", qoi="safety_factor", min=1.5),
            DecisionRequirement(id="mass-cap", qoi="mass_g", max=250.0),
        ),
    )
    # Check candidate mass fallback in check_candidate_feasibility
    ok, reasons = check_candidate_feasibility(
        contract,
        contract.candidate_map()["medium"],
        HighFidelityResult("medium", {"safety_factor": 1.8}, converged=True),
    )
    assert ok is True
    assert reasons == ()

    # Medium is feasible, light is unverified, heavy is unverified -> UNRESOLVED, only light listed
    j_open = judge_decision_status(
        contract,
        {
            "medium": HighFidelityResult(
                "medium", {"safety_factor": 1.8}, converged=True
            )
        },
    )
    assert j_open.status is DecisionStatus.UNRESOLVED
    assert j_open.best_verified_id == "medium"
    assert [a.candidate_id for a in j_open.unresolved_alternatives] == ["light"]

    # Light verified infeasible, heavy still unverified -> RESOLVED!
    j_done = judge_decision_status(
        contract,
        {
            "medium": HighFidelityResult(
                "medium", {"safety_factor": 1.8}, converged=True
            ),
            "light": HighFidelityResult(
                "light", {"safety_factor": 1.1}, converged=True
            ),
        },
    )
    assert j_done.status is DecisionStatus.RESOLVED
    assert j_done.best_verified_id == "medium"
    assert j_done.best_verified_value == pytest.approx(100.0)
    assert j_done.unresolved_alternatives == ()


def test_non_converged_never_resolves_or_proves_infeasible() -> None:
    contract = DecisionContract(
        candidates=_make_candidates("c1", "c2"),
        objective=DecisionObjective.FIND_ANY_ABOVE_THRESHOLD,
        objective_qoi="safety_factor",
        budget=_make_budget(),
        requirements=(DecisionRequirement(id="sf", qoi="safety_factor", min=1.5),),
    )
    verified = {
        "c1": HighFidelityResult(
            "c1",
            {"safety_factor": 9.9},
            converged=False,
            failure_reason="Newton stalled at load factor 0.4",
        ),
        "c2": HighFidelityResult("c2", {"safety_factor": 1.0}, converged=True),
    }
    ok, reasons = check_candidate_feasibility(
        contract, contract.candidate_map()["c1"], verified["c1"]
    )
    assert ok is False
    assert "Newton" in reasons[0]

    judgment = judge_decision_status(contract, verified)
    assert judgment.status is DecisionStatus.UNRESOLVED
    assert judgment.best_verified_id is None
    assert judgment.non_converged_ids == ("c1",)
    assert judgment.verified_feasible_ids == ()
    assert judgment.verified_infeasible_ids == ("c2",)
    assert [a.candidate_id for a in judgment.unresolved_alternatives] == ["c1"]


def test_verify_decision_report() -> None:
    contract = DecisionContract(
        candidates=_make_candidates("c1"),
        objective=DecisionObjective.FIND_BEST,
        objective_qoi="stiffness_n_per_mm",
        budget=_make_budget(),
    )
    signed_contract = contract.signed_document()
    unsigned: dict[str, Any] = {
        "schema": DECISION_REPORT_SCHEMA,
        "contract_sha256": contract.contract_sha256,
        "status": DecisionStatus.RESOLVED.value,
        "contract": signed_contract,
        "claim": {
            "numerical_only": True,
            "experimental_validation_tier": "UNVALIDATED",
            "scope": DECISION_SCOPE,
        },
    }
    receipt = hashlib.sha256(canonical_json_bytes(unsigned)).hexdigest()
    valid_report = {**unsigned, "receipt_sha256": receipt}

    ok, errors = verify_decision_report(valid_report)
    assert ok is True
    assert errors == ()

    # Tampered top-level field
    bad_field = dict(valid_report)
    bad_field["status"] = DecisionStatus.INFEASIBLE.value
    ok_field, errs_field = verify_decision_report(bad_field)
    assert ok_field is False
    assert any("receipt_sha256" in e for e in errs_field)

    # Tampered embedded contract (even if outer receipt is recomputed)
    bad_contract = dict(signed_contract)
    bad_contract["title"] = "forged"
    unsigned_forged = {**unsigned, "contract": bad_contract}
    forged_report = {
        **unsigned_forged,
        "receipt_sha256": hashlib.sha256(
            canonical_json_bytes(unsigned_forged)
        ).hexdigest(),
    }
    ok_contract, errs_contract = verify_decision_report(forged_report)
    assert ok_contract is False
    assert any("contract_sha256" in e for e in errs_contract)

    # Split-brain top-level contract_sha256 vs embedded contract
    split_brain = {**unsigned, "contract_sha256": "0" * 64}
    split_brain_signed = {
        **split_brain,
        "receipt_sha256": hashlib.sha256(canonical_json_bytes(split_brain)).hexdigest(),
    }
    ok_split, errs_split = verify_decision_report(split_brain_signed)
    assert ok_split is False
    assert any("contract_sha256" in e for e in errs_split)

    # Missing embedded contract.contract_sha256
    no_sha_contract = {
        k: v for k, v in signed_contract.items() if k != "contract_sha256"
    }
    no_sha_unsigned = {**unsigned, "contract": no_sha_contract}
    no_sha_signed = {
        **no_sha_unsigned,
        "receipt_sha256": hashlib.sha256(
            canonical_json_bytes(no_sha_unsigned)
        ).hexdigest(),
    }
    ok_nosha, errs_nosha = verify_decision_report(no_sha_signed)
    assert ok_nosha is False
    assert any("contract.contract_sha256" in e for e in errs_nosha)

    # Forged epistemic claim fields
    for bad_claim, expected_substr in (
        (
            {
                "numerical_only": False,
                "experimental_validation_tier": "UNVALIDATED",
                "scope": DECISION_SCOPE,
            },
            "numerical_only",
        ),
        (
            {
                "numerical_only": True,
                "experimental_validation_tier": "VALIDATED",
                "scope": DECISION_SCOPE,
            },
            "experimental_validation_tier",
        ),
        (
            {
                "numerical_only": True,
                "experimental_validation_tier": "UNVALIDATED",
                "scope": "   ",
            },
            "scope",
        ),
    ):
        bad_claim_unsigned = {**unsigned, "claim": bad_claim}
        bad_claim_signed = {
            **bad_claim_unsigned,
            "receipt_sha256": hashlib.sha256(
                canonical_json_bytes(bad_claim_unsigned)
            ).hexdigest(),
        }
        ok_claim, errs_claim = verify_decision_report(bad_claim_signed)
        assert ok_claim is False
        assert any(expected_substr in e for e in errs_claim)

    # Wrong schema
    wrong_schema = {**unsigned, "schema": "wrong"}
    wrong_schema_signed = {
        **wrong_schema,
        "receipt_sha256": hashlib.sha256(
            canonical_json_bytes(wrong_schema)
        ).hexdigest(),
    }
    ok_schema, errs_schema = verify_decision_report(wrong_schema_signed)
    assert ok_schema is False
    assert any("schema" in e for e in errs_schema)

    # Trailing newline in receipt_sha256 rejected
    nl_report = {**valid_report, "receipt_sha256": receipt + "\n"}
    ok_nl, errs_nl = verify_decision_report(nl_report)
    assert ok_nl is False
    assert any("receipt_sha256" in e for e in errs_nl)


def test_fidelity_estimate_doubts_and_extra_validation() -> None:
    base_doc: dict[str, Any] = {
        "candidate_id": "c1",
        "tier": FidelityTier.MODEL_SURROGATE.value,
        "qoi_estimates": {"stiffness_n_per_mm": {"value": 100.0}},
    }

    for bad_doubts in ("bad", b"bad", None, 42, {"a": "b"}):
        doc = {**base_doc, "doubts": bad_doubts}
        with pytest.raises(DecisionContractError, match="doubts"):
            FidelityEstimate.from_document(doc)

    for bad_extra in ({1: "a"}, {1: "a", "b": 2}, {1: "a", "1": "b"}):
        with pytest.raises(DecisionContractError, match="extra keys"):
            FidelityEstimate(
                candidate_id="c1",
                tier=FidelityTier.MODEL_SURROGATE,
                qoi_estimates={"stiffness_n_per_mm": QoiInterval(value=100.0)},
                extra=bad_extra,
            )


def test_qoi_interval_tolerance_does_not_exclude_boundary_tie() -> None:
    # Tolerance-inverted high = value - 5e-10 must not falsely exclude tie at min=10.0 or best=10.0
    req_contract = DecisionContract(
        candidates=_make_candidates("c1", "c2"),
        objective=DecisionObjective.FIND_BEST,
        objective_qoi="stiffness_n_per_mm",
        budget=_make_budget(),
        requirements=(DecisionRequirement(id="sf", qoi="safety_factor", min=10.0),),
    )
    verified = {
        "c1": HighFidelityResult(
            candidate_id="c1",
            qoi_values={"stiffness_n_per_mm": 10.0, "safety_factor": 12.0},
            converged=True,
        )
    }
    tie_req_est = {
        "c2": FidelityEstimate(
            candidate_id="c2",
            tier=FidelityTier.MID_FIDELITY_FEM,
            qoi_estimates={
                "stiffness_n_per_mm": QoiInterval(
                    value=15.0, low=14.0, high=16.0, is_certified_bound=True
                ),
                "safety_factor": QoiInterval(
                    value=10.0,
                    low=10.0,
                    high=10.0 - 5e-10,
                    is_certified_bound=True,
                ),
            },
        )
    }
    j_req = judge_decision_status(req_contract, verified, mid_estimates=tie_req_est)
    assert j_req.status is DecisionStatus.UNRESOLVED
    assert [a.candidate_id for a in j_req.unresolved_alternatives] == ["c2"]

    # Same for objective tie in FIND_BEST (MAXIMIZE) at best_value=10.0
    obj_contract = DecisionContract(
        candidates=_make_candidates("c1", "c2"),
        objective=DecisionObjective.FIND_BEST,
        objective_qoi="stiffness_n_per_mm",
        budget=_make_budget(),
    )
    tie_obj_est = {
        "c2": FidelityEstimate.scalar(
            "c2",
            FidelityTier.MID_FIDELITY_FEM,
            "stiffness_n_per_mm",
            10.0,
            low=10.0,
            high=10.0 - 5e-10,
            is_certified_bound=True,
        )
    }
    j_obj = judge_decision_status(
        obj_contract,
        {"c1": HighFidelityResult("c1", {"stiffness_n_per_mm": 10.0}, converged=True)},
        mid_estimates=tie_obj_est,
    )
    assert j_obj.status is DecisionStatus.UNRESOLVED
    assert [a.candidate_id for a in j_obj.unresolved_alternatives] == ["c2"]

    # Same for MINIMIZE tie where low = value + 5e-10 against best_value=10.0 and max=10.0
    min_contract = DecisionContract(
        candidates=_make_candidates("c1", "c2"),
        objective=DecisionObjective.FIND_BEST,
        objective_qoi="max_displacement_mm",
        budget=_make_budget(),
        requirements=(
            DecisionRequirement(id="disp", qoi="max_displacement_mm", max=10.0),
        ),
    )
    tie_min_est = {
        "c2": FidelityEstimate.scalar(
            "c2",
            FidelityTier.MID_FIDELITY_FEM,
            "max_displacement_mm",
            10.0,
            low=10.0 + 5e-10,
            high=10.0,
            is_certified_bound=True,
        )
    }
    j_min = judge_decision_status(
        min_contract,
        {"c1": HighFidelityResult("c1", {"max_displacement_mm": 10.0}, converged=True)},
        mid_estimates=tie_min_est,
    )
    assert j_min.status is DecisionStatus.UNRESOLVED
    assert [a.candidate_id for a in j_min.unresolved_alternatives] == ["c2"]


def test_missing_required_qoi_is_unresolved_not_infeasible() -> None:
    # 1. FIND_ANY_ABOVE_THRESHOLD must NOT emit INFEASIBLE when a converged result
    #    is missing a required QoI (and violates none).
    c_any = DecisionContract(
        candidates=_make_candidates("c1", "c2"),
        objective=DecisionObjective.FIND_ANY_ABOVE_THRESHOLD,
        objective_qoi="safety_factor",
        budget=_make_budget(),
        requirements=(
            DecisionRequirement(id="sf", qoi="safety_factor", min=2.0),
            DecisionRequirement(id="bl", qoi="breaking_load_n", min=50000.0),
        ),
    )
    verified_any = {
        # Missing breaking_load_n, satisfies safety_factor -> unresolved, NOT infeasible.
        "c1": HighFidelityResult("c1", {"safety_factor": 3.0}, converged=True),
        # Violates safety_factor AND missing breaking_load_n -> genuinely infeasible.
        "c2": HighFidelityResult("c2", {"safety_factor": 1.0}, converged=True),
    }
    ok_c1, reasons_c1 = check_candidate_feasibility(
        c_any, c_any.candidate_map()["c1"], verified_any["c1"]
    )
    assert ok_c1 is False
    assert any("missing required quantity 'breaking_load_n'" in r for r in reasons_c1)

    j_any = judge_decision_status(c_any, verified_any)
    assert j_any.status is DecisionStatus.UNRESOLVED
    assert j_any.verified_infeasible_ids == ("c2",)
    assert [a.candidate_id for a in j_any.unresolved_alternatives] == ["c1"]
    assert "breaking_load_n" in j_any.unresolved_alternatives[0].reason

    # 2. LIGHTEST_FEASIBLE must NOT falsely resolve heavier c2 when strictly lighter
    #    c1 is merely missing a required QoI.
    c_light = DecisionContract(
        candidates=_make_candidates("c1", "c2", masses={"c1": 50.0, "c2": 100.0}),
        objective=DecisionObjective.LIGHTEST_FEASIBLE,
        objective_qoi="mass_g",
        budget=_make_budget(),
        requirements=(
            DecisionRequirement(id="sf", qoi="safety_factor", min=2.0),
            DecisionRequirement(id="disp", qoi="max_displacement_mm", max=1.0),
        ),
    )
    verified_light = {
        "c1": HighFidelityResult("c1", {"safety_factor": 3.0}, converged=True),
        "c2": HighFidelityResult(
            "c2",
            {"safety_factor": 2.5, "max_displacement_mm": 0.5},
            converged=True,
        ),
    }
    j_light = judge_decision_status(c_light, verified_light)
    assert j_light.status is DecisionStatus.UNRESOLVED
    assert j_light.best_verified_id == "c2"
    assert j_light.verified_feasible_ids == ("c2",)
    assert j_light.verified_infeasible_ids == ()
    assert [a.candidate_id for a in j_light.unresolved_alternatives] == ["c1"]
    assert "max_displacement_mm" in j_light.unresolved_alternatives[0].reason

    # 3. FIND_BEST must keep missing-req candidate unresolved as well.
    c_best = DecisionContract(
        candidates=_make_candidates("c1", "c2"),
        objective=DecisionObjective.FIND_BEST,
        objective_qoi="stiffness_n_per_mm",
        budget=_make_budget(),
        requirements=(DecisionRequirement(id="sf", qoi="safety_factor", min=2.0),),
    )
    j_best = judge_decision_status(
        c_best,
        {
            "c1": HighFidelityResult(
                "c1", {"stiffness_n_per_mm": 99.0}, converged=True
            ),
            "c2": HighFidelityResult(
                "c2", {"stiffness_n_per_mm": 50.0, "safety_factor": 2.5}, converged=True
            ),
        },
    )
    assert j_best.status is DecisionStatus.UNRESOLVED
    assert j_best.best_verified_id == "c2"
    assert j_best.verified_infeasible_ids == ()
    assert [a.candidate_id for a in j_best.unresolved_alternatives] == ["c1"]
    assert "safety_factor" in j_best.unresolved_alternatives[0].reason


def test_trailing_newline_rejected_by_ids_and_sha256() -> None:
    with pytest.raises(DecisionContractError, match="requirement id"):
        DecisionRequirement(id="req-1\n", qoi="safety_factor", min=1.5)
    with pytest.raises(DecisionContractError, match="candidate_id"):
        CandidateSpec(candidate_id="c1\n")
    with pytest.raises(DecisionContractError, match="load_case_sha256"):
        DecisionContract(
            candidates=_make_candidates("c1"),
            objective=DecisionObjective.FIND_BEST,
            objective_qoi="stiffness_n_per_mm",
            budget=_make_budget(),
            load_case_sha256="a" * 64 + "\n",
        )
    with pytest.raises(DecisionContractError, match="supersedes"):
        DecisionContract(
            candidates=_make_candidates("c1"),
            objective=DecisionObjective.FIND_BEST,
            objective_qoi="stiffness_n_per_mm",
            budget=_make_budget(),
            revision=2,
            supersedes="a" * 64 + "\n",
            change_reason="revision test",
        )


def test_judge_decision_status_rejects_mismatched_candidate_keys() -> None:
    contract = DecisionContract(
        candidates=_make_candidates("c1", "c2"),
        objective=DecisionObjective.FIND_BEST,
        objective_qoi="stiffness_n_per_mm",
        budget=_make_budget(),
    )
    with pytest.raises(DecisionContractError, match="verified\\['c1'\\]"):
        judge_decision_status(
            contract,
            {"c1": HighFidelityResult("c2", {"stiffness_n_per_mm": 10.0})},
        )
    with pytest.raises(DecisionContractError, match="model_estimates\\['c1'\\]"):
        judge_decision_status(
            contract,
            {},
            model_estimates={
                "c1": FidelityEstimate.scalar(
                    "c2", FidelityTier.MODEL_SURROGATE, "stiffness_n_per_mm", 10.0
                )
            },
        )
    with pytest.raises(DecisionContractError, match="mid_estimates\\['c1'\\]"):
        judge_decision_status(
            contract,
            {},
            mid_estimates={
                "c1": FidelityEstimate.scalar(
                    "c2", FidelityTier.MID_FIDELITY_FEM, "stiffness_n_per_mm", 10.0
                )
            },
        )
