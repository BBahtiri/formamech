"""Tests for Physics-Informed Conformal Prediction (PI-CP) and external dossiers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from piginot.bounds import (
    NoFiniteBound,
    PhysicsInformedConformalCalibrator,
    PicpCalibrationRecord,
    PicpMode,
    spearman_rank_correlation,
    split_conformal_bound,
)
from piginot.cli import EXIT_OK, EXIT_REFUSED, EXIT_SCIENTIFIC_REFUSED
from piginot.cli import main as cli_main
from piginot.mcp_server import FormaMechMcpServer
from piginot.qualify import (
    ExternalQualificationPolicy,
    ExternalSurrogateMetadata,
    PhysicalAdmissibilityEvidence,
    QualificationIntegrityError,
    QualificationVerdict,
    load_external_dossier,
    qualify_external_surrogate,
)
from piginot.qualify.external import (
    qualify_external_from_document,
    verify_external_dossier_document,
)
from piginot.verification.status import ClaimLevel


def _make_heteroscedastic_pde_problem(
    rng: np.random.Generator,
    n: int,
    *,
    n_points: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate synthetic PDE surrogate predictions with residual-correlated heteroscedastic noise."""
    shape = (n,) if n_points is None else (n, n_points)
    residuals = rng.exponential(scale=1.5, size=shape)
    y_true = rng.normal(loc=50.0, scale=10.0, size=shape)
    noise_scale = 0.25 * (1.0 + 1.8 * residuals)
    y_pred = y_true + rng.normal(loc=0.0, scale=noise_scale, size=shape)
    return y_true, y_pred, residuals


def test_picp_lambda_zero_matches_standard_split_conformal_exactly() -> None:
    rng = np.random.default_rng(7)
    y_true, y_pred, res = _make_heteroscedastic_pde_problem(rng, 60)

    cal = PhysicsInformedConformalCalibrator(alpha=0.10, lam=0.0)
    rec = cal.fit_calibration(y_true, y_pred, res, qoi_name="stress", unit="MPa")
    std = split_conformal_bound(np.abs(y_true - y_pred).tolist(), alpha=0.10)

    assert rec.two_sided_quantile == pytest.approx(std.bound, abs=0.0)
    assert rec.baseline_split_cp_quantile == pytest.approx(std.bound, abs=0.0)
    assert rec.rank_k == std.k
    assert rec.calibration_n == std.n

    pred = cal.predict_intervals(rec, y_pred, res)
    assert np.allclose(pred.half_width, std.bound, atol=1.0e-15)
    assert pred.interval_width_cv == pytest.approx(0.0, abs=1.0e-15)

    # Functional 2D mode at lam=0 matches supremum split-CP identically
    yt2, yp2, rr2 = _make_heteroscedastic_pde_problem(rng, 40, n_points=12)
    cal_fn = PhysicsInformedConformalCalibrator(
        alpha=0.10, lam=0.0, mode=PicpMode.FUNCTIONAL
    )
    rec_fn = cal_fn.fit_calibration(yt2, yp2, rr2, qoi_name="disp", unit="mm")
    sup_std = split_conformal_bound(
        np.max(np.abs(yt2 - yp2), axis=1).tolist(), alpha=0.10
    )
    assert rec_fn.two_sided_quantile == pytest.approx(sup_std.bound, abs=0.0)


def test_picp_marginal_coverage_and_spatial_adaptivity_across_100_splits() -> None:
    rng = np.random.default_rng(2026)
    y_all, p_all, r_all = _make_heteroscedastic_pde_problem(rng, 400)

    cal = PhysicsInformedConformalCalibrator(alpha=0.10, lam=1.5)
    coverages: list[float] = []
    as6983_covs: list[float] = []
    cvs: list[float] = []
    width_ratios: list[float] = []

    for _ in range(100):
        perm = rng.permutation(400)
        cal_idx, ho_idx = perm[:200], perm[200:]
        rec = cal.fit_calibration(
            y_all[cal_idx], p_all[cal_idx], r_all[cal_idx], qoi_name="vm", unit="MPa"
        )
        rep = cal.evaluate_holdout(rec, y_all[ho_idx], p_all[ho_idx], r_all[ho_idx])
        coverages.append(rep.empirical_coverage)
        as6983_covs.append(rep.as6983_upper_coverage)
        cvs.append(rep.interval_width_cv)
        width_ratios.append(rep.mean_width_ratio_vs_split_cp)

    mean_cov = float(np.mean(coverages))
    assert 0.885 <= mean_cov <= 0.925
    assert float(np.mean(as6983_covs)) >= 0.89
    # Strong spatial adaptivity (CV >= 0.20) AND tighter average width than uniform split-CP!
    assert float(np.mean(cvs)) >= 0.20
    assert float(np.mean(width_ratios)) < 1.0


def test_picp_tune_lambda_and_fail_closed_fem_guard_and_ood_warning() -> None:
    rng = np.random.default_rng(123)
    y_cal, p_cal, r_cal = _make_heteroscedastic_pde_problem(rng, 180)
    y_val, p_val, r_val = _make_heteroscedastic_pde_problem(rng, 120)
    y_ho, p_ho, r_ho = _make_heteroscedastic_pde_problem(rng, 100)

    cal = PhysicsInformedConformalCalibrator(alpha=0.10)
    tuned, trials = cal.tune_lambda(
        y_cal,
        p_cal,
        r_cal,
        y_val,
        p_val,
        r_val,
        qoi_name="von_mises",
        unit="MPa",
        candidate_lambdas=(0.0, 0.5, 1.0, 2.0, 4.0),
    )
    assert tuned.lam > 0.0
    assert len(trials) == 5

    # Round-trip serialization + tamper detection on PicpCalibrationRecord
    doc = tuned.document()
    reloaded = PicpCalibrationRecord.from_document(doc)
    assert reloaded == tuned
    tampered = dict(doc)
    tampered["two_sided_quantile"] = float(doc["two_sided_quantile"]) + 0.01
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        PicpCalibrationRecord.from_document(tampered)

    # Fail-closed tolerance escalation + OOD exchangeability warning
    ood = [False] * 95 + [True] * 5
    pred = cal.predict_intervals(tuned, p_ho, r_ho, tolerance=2.0, ood_flags=ood)
    assert pred.exchangeability_warning is True
    assert bool(np.all(pred.escalate_to_fem[95:])) is True
    assert pred.fallback_rate >= 0.05

    rep = cal.evaluate_holdout(tuned, y_ho, p_ho, r_ho, tolerance=2.0, ood_flags=ood)
    assert rep.ood_count == 5
    assert rep.exchangeability_warning is True
    assert rep.spearman_residual_error > 0.3
    assert rep.in_distribution_empirical_coverage is not None


def test_picp_rejects_invalid_inputs_and_small_calibration_sets() -> None:
    cal = PhysicsInformedConformalCalibrator(alpha=0.10, lam=1.0)
    with pytest.raises(ValueError, match="non-negative"):
        cal.fit_calibration([1.0, 2.0], [1.0, 2.0], [-0.1, 0.2])
    with pytest.raises(ValueError, match="finite"):
        cal.fit_calibration([1.0, float("nan")], [1.0, 2.0], [0.1, 0.2])
    with pytest.raises(NoFiniteBound):
        cal.fit_calibration([1.0, 2.0], [1.0, 2.0], [0.1, 0.2])
    assert spearman_rank_correlation(np.array([1.0, 1.0]), np.array([2.0, 3.0])) == 0.0


def test_external_qualification_dossier_cli_harness_mcp_and_tamper_detection(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(42)
    y_cal, p_cal, r_cal = _make_heteroscedastic_pde_problem(rng, 160)
    y_val, p_val, r_val = _make_heteroscedastic_pde_problem(rng, 80)
    y_ho, p_ho, r_ho = _make_heteroscedastic_pde_problem(rng, 100)

    # 1) Direct Python 5-line qualification API
    meta = ExternalSurrogateMetadata(
        model_name="physicsnemo-elastomer-v1",
        framework="physicsnemo",
        qoi_name="von_mises_stress",
        unit="MPa",
        model_sha256="a" * 64,
        reference_solver="fenicsx-0.11",
    )
    policy = ExternalQualificationPolicy(
        alpha=0.10,
        lam=None,
        tolerance=6.0,
        max_fallback_rate=0.50,
        min_width_cv=0.20,
        max_width_inflation=1.08,
        require_positive_residual_correlation=True,
        require_physical_admissibility=True,
    )
    dossier = qualify_external_surrogate(
        metadata=meta,
        y_cal_true=y_cal,
        y_cal_pred=p_cal,
        r_cal=r_cal,
        y_val_true=y_val,
        y_val_pred=p_val,
        r_val=r_val,
        y_holdout_true=y_ho,
        y_holdout_pred=p_ho,
        r_holdout=r_ho,
        policy=policy,
        admissibility=PhysicalAdmissibilityEvidence(
            min_det_f=0.72,
            max_dirichlet_error=0.0,
            nonnegative_dissipation=True,
            zero_interpenetration=True,
        ),
        training_wall_seconds=120.0,
        fem_seconds=12.0,
        inference_seconds=0.01,
        dof_count=45000,
    )
    assert dossier.verdict is QualificationVerdict.QUALIFIED
    assert dossier.granted_claim_level is ClaimLevel.HOLDOUT_VERIFIED
    assert dossier.amortization is not None
    assert dossier.amortization.break_even_queries is not None
    # N* counts the holdout queries the check sends back to FEM.
    fb = dossier.picp_holdout.fallback_rate
    assert dossier.amortization.fem_fallback_rate == fb
    assert dossier.amortization.break_even_queries == pytest.approx(
        (120.0 + dossier.amortization.calibration_cases * 12.0)
        / ((1.0 - fb) * 12.0 - 0.01),
        rel=1e-12,
    )
    assert (
        dossier.epistemic_assurance["6_regulatory_certification"]["certified"] is False
    )
    assert (
        dossier.epistemic_assurance["2_experimental_validation"][
            "experimental_validation_tier"
        ]
        == "UNVALIDATED"
    )
    assert (
        dossier.epistemic_assurance["3_statistical_coverage"][
            "requires_exchangeability"
        ]
        is True
    )
    assert (
        dossier.epistemic_assurance["3_statistical_coverage"][
            "not_worst_case_deterministic_bound"
        ]
        is True
    )

    json_p, md_p = dossier.save(tmp_path / "py_out")
    assert json_p.is_file() and md_p.is_file()
    loaded = load_external_dossier(json_p)
    assert loaded["dossier_sha256"] == dossier.dossier_sha256

    # 1-byte tamper rejected fail-closed
    bad_doc = dict(loaded)
    bad_doc["verdict"] = "NOT_QUALIFIED"
    with pytest.raises(QualificationIntegrityError, match="SHA-256 mismatch"):
        verify_external_dossier_document(bad_doc)

    # 2) Folded element (min_det_f <= 0) fails admissibility gate fail-closed
    bad_adm = qualify_external_surrogate(
        metadata=meta,
        y_cal_true=y_cal,
        y_cal_pred=p_cal,
        r_cal=r_cal,
        y_holdout_true=y_ho,
        y_holdout_pred=p_ho,
        r_holdout=r_ho,
        policy=ExternalQualificationPolicy(alpha=0.10, lam=1.0),
        admissibility=PhysicalAdmissibilityEvidence(min_det_f=-0.05),
    )
    assert bad_adm.verdict is QualificationVerdict.NOT_QUALIFIED
    assert bad_adm.granted_claim_level is ClaimLevel.NOT_VERIFIED

    # 3) CLI `formamech qualify external` & `formamech qualify verify-external`
    req_payload = {
        "metadata": {
            "model_name": "transolver-bracket-v1",
            "framework": "pytorch",
            "qoi_name": "peak_stress",
            "unit": "MPa",
        },
        "calibration": {
            "y_true": y_cal.tolist(),
            "y_pred": p_cal.tolist(),
            "residuals": r_cal.tolist(),
        },
        "validation": {
            "y_true": y_val.tolist(),
            "y_pred": p_val.tolist(),
            "residuals": r_val.tolist(),
        },
        "holdout": {
            "y_true": y_ho.tolist(),
            "y_pred": p_ho.tolist(),
            "residuals": r_ho.tolist(),
        },
        "policy": {
            "alpha": 0.10,
            "min_width_cv": 0.20,
            "max_width_inflation": 1.08,
            "require_positive_residual_correlation": True,
        },
        "economics": {
            "training_wall_seconds": 60.0,
            "fem_seconds": 10.0,
            "inference_seconds": 0.02,
        },
    }
    req_file = tmp_path / "ext_req.json"
    req_file.write_text(json.dumps(req_payload), encoding="utf-8")

    cli_out = tmp_path / "cli_dossier"
    assert (
        cli_main(["qualify", "external", str(req_file), "--output", str(cli_out)])
        == EXIT_OK
    )
    saved_json = cli_out / "external-qualification-dossier.json"
    assert saved_json.is_file()
    assert cli_main(["qualify", "verify-external", str(saved_json)]) == EXIT_OK

    # Tampered CLI dossier returns EXIT_REFUSED
    raw_txt = saved_json.read_text(encoding="utf-8")
    saved_json.write_text(
        raw_txt.replace("transolver-bracket-v1", "tampered"), encoding="utf-8"
    )
    assert cli_main(["qualify", "verify-external", str(saved_json)]) == EXIT_REFUSED

    # Failing admissibility via CLI returns EXIT_SCIENTIFIC_REFUSED
    req_fail = dict(req_payload)
    req_fail["admissibility"] = {"min_det_f": -0.2}
    fail_file = tmp_path / "ext_fail.json"
    fail_file.write_text(json.dumps(req_fail), encoding="utf-8")
    assert cli_main(["qualify", "external", str(fail_file)]) == EXIT_SCIENTIFIC_REFUSED

    # 4) Agent Harness + MCP JSON-RPC invocation for validate.qualify_external_picp
    ws = tmp_path / "agent_ws"
    ws.mkdir()
    (ws / "input.json").write_text(json.dumps(req_payload), encoding="utf-8")
    mcp = FormaMechMcpServer(ws)
    mcp.handle_message(
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}
    )
    mcp.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"})
    harness = mcp.harness
    env = harness.invoke(
        "validate.qualify_external_picp",
        {"input_path": "input.json", "output_dir": "picp_out"},
    )
    assert env.ok is True
    assert env.result is not None
    assert env.result["verdict"] == "QUALIFIED"
    assert env.receipt_sha256 == env.result["dossier_sha256"]
    assert (ws / "picp_out" / "external-qualification-dossier.json").is_file()

    # Sandbox escape refused
    esc = harness.invoke(
        "validate.qualify_external_picp", {"input_path": "../../outside.json"}
    )
    assert esc.ok is False
    assert esc.error_code == "SANDBOX_VIOLATION"

    # MCP JSON-RPC invoke_capability round-trip
    resp = mcp.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "invoke_capability",
                "arguments": {
                    "capability": "validate.qualify_external_picp",
                    "arguments": {
                        "input_path": "input.json",
                        "output_dir": "mcp_picp_out",
                    },
                },
            },
        }
    )
    assert resp is not None
    assert resp["result"]["isError"] is False
    sc = resp["result"]["structuredContent"]
    assert sc["ok"] is True
    assert sc["result"]["verdict"] == "QUALIFIED"
    ok_led, errs_led = harness.verify_ledger()
    assert ok_led is True and errs_led == ()


def test_a_bound_on_wrong_answers_is_checked_and_written_only_when_set() -> None:
    # The band is narrow after calibration, so both held-out loads that are far off
    # are answered all the same: coverage of 18 in 20 passes, the bound does not.
    near = [1.0 + 0.001 * (i % 5) for i in range(20)]
    held = [*near[:18], 1.3, 1.3]
    study = {
        "metadata": {"model_name": "m", "qoi_name": "ratio", "unit": "ratio"},
        "policy": {"alpha": 0.1, "lam": 0.0, "tolerance": 0.05},
        "calibration": {"y_true": near, "y_pred": [1.0] * 20, "residuals": [0.0] * 20},
        "holdout": {"y_true": held, "y_pred": [1.0] * 20, "residuals": [0.0] * 20},
    }
    plain = qualify_external_from_document(study).document()
    assert plain["verdict"] == "QUALIFIED"
    assert "max_wrong_answer_rate" not in plain["policy"]

    study["policy"] = {**study["policy"], "max_wrong_answer_rate": 0.05}
    bounded = qualify_external_from_document(study).document()
    assert bounded["verdict"] == "NOT_QUALIFIED"
    check = next(
        c for c in bounded["checks"] if c["check_id"] == "picp.wrong_answer_rate"
    )
    assert check["measured"]["answered_count"] == 20
    assert check["measured"]["wrong_count"] == 2
    with pytest.raises(ValueError, match="needs a tolerance"):
        ExternalQualificationPolicy(max_wrong_answer_rate=0.1)
