"""Tests for multi-granularity case-wise OOF conformal UQ (P1-C / G23 fix)."""

from __future__ import annotations

import numpy as np

from piginot.bounds.multigranular import (
    MULTIGRANULAR_CONFORMAL_SCHEMA,
    CaseWiseConformalCalibrator,
    EpistemicVarianceDecomposition,
    MultiGranularConformalRecord,
)


def _synthetic_heteroscedastic_fields(
    rng: np.random.Generator,
    n_cases: int,
    n_nodes: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate spatially localized stress-concentration residual fields."""
    x = np.linspace(0.0, 1.0, n_nodes)
    # Sharp notch / fillet error hotspot near x = 0.25 with quiet interior elsewhere
    true_scale = 0.05 + 1.2 * np.exp(-0.5 * ((x - 0.25) / 0.06) ** 2)
    # Add high-frequency noisy variation in raw empirical residuals
    y_true = np.zeros((n_cases, n_nodes), dtype=np.float64)
    y_pred = np.zeros((n_cases, n_nodes), dtype=np.float64)
    for c in range(n_cases):
        amp = 0.8 + 0.4 * rng.random()
        base = amp * np.sin(np.pi * x) + 0.3 * np.cos(2.0 * np.pi * x)
        case_mult = rng.lognormal(mean=0.0, sigma=0.25)
        err = rng.normal(0.0, true_scale * case_mult, size=n_nodes)
        y_true[c] = base
        y_pred[c] = base - err
    edges = np.stack((np.arange(n_nodes - 1), np.arange(1, n_nodes)), axis=1)
    return y_true, y_pred, edges


def test_multigranular_oof_casewise_coverage_and_width_across_10_seeds() -> None:
    alpha = 0.10
    coverages: list[float] = []
    width_ratios: list[float] = []
    jump_cuts: list[float] = []

    for seed in range(10):
        rng = np.random.default_rng(1000 + seed)
        yt_cal, yp_cal, edges = _synthetic_heteroscedastic_fields(rng, 64, 80)
        yt_ho, yp_ho, _ = _synthetic_heteroscedastic_fields(rng, 63, 80)

        ep = EpistemicVarianceDecomposition.from_samples(
            seed_predictions=[yp_ho, yp_ho + 0.01],
            mesh_level_predictions=[yp_ho, yp_ho + 0.005],
        )
        rec = CaseWiseConformalCalibrator.fit(
            yt_cal,
            yp_cal,
            qoi_name="dogbone_disp_mm",
            unit="mm",
            mesh_edges=edges,
            alpha=alpha,
            beta=0.05,
            smoothness_weight=4.0,
            protocol="oof_casewise_v1",
            n_oof_folds=8,
            epistemic_decomposition=ep,
        )
        rep = rec.evaluate_holdout(yt_ho, yp_ho)
        coverages.append(rep.empirical_case_coverage)
        width_ratios.append(rep.width_reduction_ratio)
        jump_cuts.append(rep.scale_jump_reduction_pct)

        # JSON round-trip integrity
        doc = rec.document()
        assert doc["schema"] == MULTIGRANULAR_CONFORMAL_SCHEMA
        assert doc["calibration_protocol"] == "oof_casewise_v1"
        reloaded = MultiGranularConformalRecord.from_document(doc)
        assert reloaded.calibration_sha256 == rec.calibration_sha256

    mean_cov = float(np.mean(coverages))
    mean_width_ratio = float(np.mean(width_ratios))
    mean_jump_cut = float(np.mean(jump_cuts))

    # Empirical coverage within [1 - alpha - 0.03, 1.0]
    assert mean_cov >= (1.0 - alpha - 0.03), f"mean coverage too low: {mean_cov:.3f}"
    # >= 30% narrower average interval width than global uniform CP
    assert mean_width_ratio <= 0.70, f"width ratio {mean_width_ratio:.3f} > 0.70"
    # Laplacian smoothness cuts local scale variation >= 50%
    assert mean_jump_cut >= 50.0, f"scale jump cut {mean_jump_cut:.1f}% < 50%"


def test_multigranular_split_protocol_1d_predict_and_validation_guards() -> None:
    import pytest

    rng = np.random.default_rng(123)
    yt, yp, _ = _synthetic_heteroscedastic_fields(rng, 10, 12)

    ep_full = EpistemicVarianceDecomposition.from_samples(
        seed_predictions=[yp, yp + 0.02],
        mesh_level_predictions=[yp, yp + 0.01],
        fold_predictions=[yp, yp - 0.015],
    )
    assert ep_full.total_epistemic_variance > 0.0
    assert (
        ep_full.document()["total_epistemic_variance"]
        == ep_full.total_epistemic_variance
    )
    with pytest.raises(ValueError):
        EpistemicVarianceDecomposition(-1.0, 0.0, 0.0)

    # Split protocol with default chain edges (mesh_edges=None) and constant field
    rec = CaseWiseConformalCalibrator.fit(
        yt,
        yp,
        alpha=0.1,
        beta=0.0,
        smoothness_weight=0.0,
        protocol="split_casewise_v1",
        epistemic_decomposition=ep_full,
    )
    lo1, hi1, hw1 = rec.predict_intervals(yp[0])
    assert lo1.shape == (12,) and hi1.shape == (12,) and np.all(hw1 > 0.0)
    rep = rec.evaluate_holdout(yt, yp)
    assert rep.document()["calibration_protocol"] == "split_casewise_v1"

    # Zero-variation scale_jump_reduction_pct branch (+ single-node chain edge path)
    const_y = np.ones((10, 5), dtype=np.float64)
    rec_const = CaseWiseConformalCalibrator.fit(
        const_y, const_y, protocol="split_casewise_v1"
    )
    assert rec_const.scale_jump_reduction_pct == 0.0
    single_y = np.ones((10, 1), dtype=np.float64)
    rec_single = CaseWiseConformalCalibrator.fit(
        single_y, single_y, protocol="split_casewise_v1"
    )
    assert rec_single.scale_jump_reduction_pct == 0.0

    # Validation error branches
    with pytest.raises(ValueError):
        rec.predict_intervals(np.zeros(3))
    with pytest.raises(ValueError):
        rec.predict_intervals(np.zeros((2, 3)))
    with pytest.raises(ValueError):
        rec.predict_intervals(np.zeros((2, 2, 2)))
    with pytest.raises(ValueError):
        rec.evaluate_holdout(yp[0], yp[0])
    with pytest.raises(ValueError):
        MultiGranularConformalRecord.from_document({"schema": "bad"})
    bad_proto = rec.document()
    bad_proto["calibration_protocol"] = "bad_proto"
    with pytest.raises(ValueError):
        MultiGranularConformalRecord.from_document(bad_proto)
    with pytest.raises(ValueError):
        CaseWiseConformalCalibrator.fit(yp[0], yp[0])
    with pytest.raises(ValueError):
        CaseWiseConformalCalibrator.fit(yt[:1], yp[:1])
    with pytest.raises(ValueError):
        CaseWiseConformalCalibrator.fit(yt, yp, alpha=1.5)
    with pytest.raises(ValueError):
        CaseWiseConformalCalibrator.fit(yt, yp, beta=1.0)
    with pytest.raises(ValueError):
        CaseWiseConformalCalibrator.fit(yt, yp, smoothness_weight=-1.0)
    with pytest.raises(ValueError):
        CaseWiseConformalCalibrator.fit(yt, yp, epsilon=0.0)
