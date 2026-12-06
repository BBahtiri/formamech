"""Tests for Normalized Functional Conformal Prediction (W1.1)."""

from __future__ import annotations

import numpy as np
import pytest

from piginot.bounds.nfcp import (
    NFCP_CALIBRATION_SCHEMA,
    NFCP_EVALUATION_SCHEMA,
    NormalizedFunctionalConformalCalibrator,
)


def test_nfcp_simultaneous_whole_field_and_peak_coverage_beats_uncalibrated() -> None:
    rng = np.random.default_rng(42)
    n_cal, n_test, n_nodes = 120, 80, 64
    x = np.linspace(0.0, 1.0, n_nodes)
    # Spatially heterogeneous error amplitude (peaks near fillet x=0.75)
    hotspot = 0.2 + 2.5 * np.exp(-((x - 0.75) ** 2) / 0.015)

    def _sample(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        amp = rng.uniform(50.0, 150.0, size=(n, 1))
        y_pred = amp * (0.4 + 0.6 * np.sin(np.pi * x)[None, :])
        noise = rng.normal(0.0, 1.0, size=(n, n_nodes)) * hotspot[None, :] * 2.0
        y_true = y_pred + noise
        local_scale = np.broadcast_to(hotspot[None, :], (n, n_nodes)).copy()
        return y_true, y_pred, local_scale

    yt_cal, yp_cal, sc_cal = _sample(n_cal)
    yt_test, yp_test, sc_test = _sample(n_test)

    cal = NormalizedFunctionalConformalCalibrator(
        qoi_name="von_mises_stress",
        unit="MPa",
        alpha=0.10,
        lam=1.0,
    )
    rec = cal.fit(yt_cal, yp_cal, sc_cal)
    assert rec.document()["schema"] == NFCP_CALIBRATION_SCHEMA
    assert len(rec.calibration_sha256) == 64

    report = cal.evaluate_holdout(yt_test, yp_test, sc_test)
    assert report.document()["schema"] == NFCP_EVALUATION_SCHEMA
    # Simultaneous field coverage tracks nominal 90% and passes beta-binomial acceptance
    assert report.simultaneous_field_coverage >= 0.80
    assert report.peak_upper_coverage >= 0.85
    assert report.beta_binomial_passed is True
    assert report.pointwise_node_coverage >= report.simultaneous_field_coverage

    # Compare against unmodulated constant-width functional band: adaptive local_scale must be sharper on average!
    cal_unnorm = NormalizedFunctionalConformalCalibrator(alpha=0.10, lam=0.0)
    cal_unnorm.fit(yt_cal, yp_cal)
    rep_unnorm = cal_unnorm.evaluate_holdout(yt_test, yp_test)
    assert report.mean_band_half_width < rep_unnorm.mean_band_half_width

    # CredibilityPassport evidence conversion
    ev = report.to_conformal_evidence()
    assert ev.method == "nfcp"
    assert ev.simultaneous_field_coverage is True


def test_nfcp_fail_closed_ood_refusal_and_tolerance_escalation() -> None:
    rng = np.random.default_rng(7)
    yt = rng.normal(10.0, 1.0, size=(30, 16))
    yp = yt + rng.normal(0.0, 0.25, size=(30, 16))
    cal = NormalizedFunctionalConformalCalibrator(
        alpha=0.10, lam=0.5, max_half_width_tolerance=0.20
    )
    cal.fit(yt, yp, np.ones_like(yt))

    pred_ood = cal.predict(yp[0], np.ones(16), ood_flagged=True)
    assert pred_ood.verdict == "OOD_REFUSED"
    assert pred_ood.escalate_to_fem is True

    pred_tol = cal.predict(yp[0], np.ones(16), ood_flagged=False)
    assert pred_tol.verdict == "TOLERANCE_ESCALATE_FEM"
    assert pred_tol.escalate_to_fem is True

    with pytest.raises(ValueError):
        NormalizedFunctionalConformalCalibrator(alpha=1.5)
