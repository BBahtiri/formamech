"""Tests for FormaBench 6-axis Physics AI Trust Benchmark suite & CLI (P2-D)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from piginot.benchmarks import (
    FORMABENCH_SCHEMA,
    DiscretizationEvidence,
    FormaBenchCandidate,
    FormaBenchRunner,
    run_builtin_formabench_suite,
    verify_formabench_leaderboard,
)
from piginot.cli import main as cli_main
from piginot.qualify.external import ExternalSurrogateMetadata
from piginot.validation.contracts import ExperimentalValidationTier


def test_builtin_formabench_leaderboard_ranks_and_tamper_verifies() -> None:
    board = run_builtin_formabench_suite(seed=0)
    doc = board.document()
    assert doc["schema"] == FORMABENCH_SCHEMA
    ok, msg = verify_formabench_leaderboard(doc)
    assert ok is True, msg
    assert len(board.results) == 3

    # Rank 1: FormaMech Energy-Form PI-GINOT passes all 6 trust axes including Tier 1.25 hypercircle
    top = board.results[0]
    assert top.model_name == "FormaMech-EnergyForm-PIGNOT"
    assert top.axes_passed == 6
    assert top.hypercircle_certified is True
    assert top.hypercircle_enclosure_verified is True
    assert top.picp_beta_binomial_passed is True
    assert top.ood_refusal_rate == 1.0
    assert (
        top.experimental_validation_tier == ExperimentalValidationTier.UNVALIDATED.value
    )

    # Rank 3: Uncalibrated black-box fails coverage, OOD, and admissibility
    worst = board.results[-1]
    assert worst.model_name == "External-Uncalibrated-BlackBox"
    assert worst.picp_beta_binomial_passed is False
    assert worst.admissibility_passed is False
    assert worst.ood_refusal_rate == 0.0
    assert worst.axes_passed < top.axes_passed

    # Tamper detection on leaderboard JSON
    tampered = dict(doc)
    tampered["suite_name"] = "TAMPERED"
    ok_t, msg_t = verify_formabench_leaderboard(tampered)
    assert ok_t is False
    assert "mismatch" in msg_t

    md = board.to_markdown()
    assert "FormaMech-EnergyForm-PIGNOT" in md
    assert (
        "NON-CERTIFICATION" in md.upper()
        or "not constitute regulatory certification" in md.lower()
    )


def test_formabench_epistemic_cap_prevents_synthetic_physical_validation_claim() -> (
    None
):
    rng = np.random.default_rng(1)
    y_cal = rng.uniform(1.0, 5.0, size=30)
    y_hold = rng.uniform(1.0, 5.0, size=30)
    r_cal = np.full(30, 0.05)
    r_hold = np.full(30, 0.05)
    cand = FormaBenchCandidate(
        metadata=ExternalSurrogateMetadata(
            model_name="Synthetic-Claimant",
            is_physical_experiment=False,
        ),
        y_cal_true=y_cal,
        y_cal_pred=y_cal + rng.normal(0.0, 0.02, size=30),
        r_cal=r_cal,
        y_holdout_true=y_hold,
        y_holdout_pred=y_hold + rng.normal(0.0, 0.02, size=30),
        r_holdout=r_hold,
        # Even if caller passes HOLDOUT_EXPERIMENTALLY_VALIDATED, is_physical_experiment=False MUST cap it!
        experimental_tier=ExperimentalValidationTier.HOLDOUT_EXPERIMENTALLY_VALIDATED,
    )
    res = FormaBenchRunner().evaluate_candidate(cand)
    assert (
        res.experimental_validation_tier == ExperimentalValidationTier.UNVALIDATED.value
    )


def test_formamech_bench_trust_cli(tmp_path: Path) -> None:
    out_json = tmp_path / "formabench.json"
    out_md = tmp_path / "formabench.md"
    code = cli_main(
        [
            "bench",
            "trust",
            "--seed",
            "0",
            "--output",
            str(out_json),
            "--markdown",
            str(out_md),
        ]
    )
    assert code == 0
    assert out_json.is_file()
    assert out_md.is_file()
    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    ok, msg = verify_formabench_leaderboard(parsed)
    assert ok is True, msg


def test_elastomer_hypercircle_showcase_synthetic_smoke(tmp_path: Path) -> None:
    from scripts.validate_elastomer_hypercircle_showcase import run_showcase

    summary = run_showcase(
        synthetic_smoke=True,
        cache_dir=tmp_path / "cache",
        output_dir=tmp_path / "out",
        seed=0,
    )
    assert summary["mode"] == "synthetic_smoke"
    assert (
        summary["experimental_validation_tier"]
        == ExperimentalValidationTier.UNVALIDATED.value
    )
    assert summary["pann_admission"]["admitted"] is True
    assert summary["blind_holdout_uniaxial"]["r2"] > 0.90
    assert summary["tier125_hypercircle"]["energy_form_enclosed"] is True
    assert summary["tier125_hypercircle"]["bound_tightening_ratio"] > 2.0
    ok, msg = verify_formabench_leaderboard(summary["formabench_leaderboard"])
    assert ok is True, msg
    assert (tmp_path / "out" / "elastomer_hypercircle_showcase.json").is_file()
    assert (tmp_path / "out" / "elastomer_hypercircle_showcase.md").is_file()


def _synthetic_candidate(
    name: str, discretization: DiscretizationEvidence | None = None
) -> FormaBenchCandidate:
    rng = np.random.default_rng(1)
    y_cal = rng.uniform(1.0, 5.0, size=30)
    y_hold = rng.uniform(1.0, 5.0, size=30)
    return FormaBenchCandidate(
        metadata=ExternalSurrogateMetadata(
            model_name=name, is_physical_experiment=False
        ),
        y_cal_true=y_cal,
        y_cal_pred=y_cal + rng.normal(0.0, 0.02, size=30),
        r_cal=np.full(30, 0.05),
        y_holdout_true=y_hold,
        y_holdout_pred=y_hold + rng.normal(0.0, 0.02, size=30),
        r_holdout=np.full(30, 0.05),
        discretization=discretization,
    )


def _field_evidence(noise: float) -> DiscretizationEvidence:
    rng = np.random.default_rng(7)
    reference = [rng.normal(size=60) for _ in range(3)]
    predictions = [
        [ref + rng.normal(0.0, noise, size=60) for ref in reference] for _ in range(3)
    ]
    return DiscretizationEvidence.from_arrays(predictions, reference)


def test_discretization_axis_is_informational_and_keeps_existing_hashes() -> None:
    plain = FormaBenchRunner().run(
        "s", [_synthetic_candidate("A")], created_utc="2026-01-01T00:00:00Z"
    )
    with_axis = FormaBenchRunner().run(
        "s",
        [_synthetic_candidate("A", _field_evidence(0.001))],
        created_utc="2026-01-01T00:00:00Z",
    )
    # Without evidence nothing about the document changes.
    assert "axis7_discretization" not in plain.document()["results"][0]
    # With evidence the six counted axes and the ranking fields are untouched.
    a, b = plain.results[0], with_axis.results[0]
    assert (a.axes_passed, a.axes_total) == (b.axes_passed, b.axes_total)
    assert a.axes_total == 6
    axis7 = with_axis.document()["results"][0]["axis7_discretization"]
    assert axis7["passed"] is True
    assert axis7["mesh_count"] == 3 and axis7["case_count"] == 3
    ok, msg = verify_formabench_leaderboard(with_axis.document())
    assert ok is True, msg
    assert "Optional axis 7" in with_axis.to_markdown()
    assert "Optional axis 7" not in plain.to_markdown()


def test_discretization_axis_fails_on_large_error_or_refusals_without_changing_rank() -> (
    None
):
    noisy = _field_evidence(0.5)
    refused = DiscretizationEvidence(
        mesh_count=3,
        case_count=2,
        worst_error_vs_reference=0.01,
        worst_spread_between_meshes=0.01,
        refused_count=1,
    )
    board = FormaBenchRunner().run(
        "s",
        [
            _synthetic_candidate("Noisy", noisy),
            _synthetic_candidate("Refused", refused),
            _synthetic_candidate("Clean", _field_evidence(0.001)),
        ],
        created_utc="2026-01-01T00:00:00Z",
    )
    by_name = {r.model_name: r for r in board.results}
    assert by_name["Noisy"].discretization is not None
    assert by_name["Noisy"].discretization["passed"] is False
    assert by_name["Refused"].discretization is not None
    assert by_name["Refused"].discretization["passed"] is False
    assert by_name["Clean"].discretization is not None
    assert by_name["Clean"].discretization["passed"] is True
    # The three candidates are identical on the six counted axes, so the extra axis
    # must not separate them.
    assert len({(r.axes_passed, r.axes_total) for r in board.results}) == 1


def test_discretization_evidence_validation_and_report_adapter() -> None:
    with np.errstate(all="raise"):
        for kwargs in (
            {"mesh_count": 1, "case_count": 1},
            {"mesh_count": 2, "case_count": 0},
        ):
            try:
                DiscretizationEvidence(
                    worst_error_vs_reference=0.1,
                    worst_spread_between_meshes=0.1,
                    **kwargs,
                )
            except ValueError:
                pass
            else:  # pragma: no cover
                raise AssertionError("expected ValueError")

    report = {
        "verdict": "MESH_STABLE",
        "summary": {
            "design_count": 2,
            "tested_mesh_sizes_mm": [15.0, 10.0, 7.0],
            "worst_surrogate_error": 0.058,
            "worst_surrogate_spread": 0.0026,
            "worst_reference_drift_at_spec_mesh": 0.0068,
        },
        "designs": [
            {"meshes": [{"surrogate": {"accepted": True}}] * 3},
            {
                "meshes": [{"surrogate": {"accepted": False}}]
                + [{"surrogate": {"accepted": True}}] * 2
            },
        ],
    }
    ev = DiscretizationEvidence.from_discretization_report(report)
    assert (ev.mesh_count, ev.case_count, ev.refused_count) == (3, 2, 1)
    assert ev.reference_drift == 0.0068
    assert ev.source == "formamech-discretization-check"

    incomplete = dict(report, verdict="INCOMPLETE")
    try:
        DiscretizationEvidence.from_discretization_report(incomplete)
    except ValueError as exc:
        assert "incomplete" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("an incomplete report must not be scored")
