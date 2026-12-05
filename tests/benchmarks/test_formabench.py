"""Tests for FormaBench 6-axis Physics AI Trust Benchmark suite & CLI (P2-D)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from piginot.benchmarks import (
    FORMABENCH_SCHEMA,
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
