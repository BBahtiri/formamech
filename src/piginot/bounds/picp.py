"""Physics-Informed Conformal Prediction (PI-CP) with PDE-residual weighting.

Implements spatially adaptive, finite-sample distribution-free conformal
intervals weighted by local PDE / equilibrium / DWR residual norms ``R(x) >= 0``:

.. math::

    s_i(x) = \\frac{|y_i(x) - f_\\theta(x)|}{1 + \\lambda \\, R_i(x) / r_{\\text{scale}}}

yielding locally adaptive two-sided prediction bands

.. math::

    C(x) = \\left[
        f_\\theta(x) - q_{1-\\alpha}(1 + \\lambda R(x)/r_{\\text{scale}}),\\;
        f_\\theta(x) + q_{1-\\alpha}(1 + \\lambda R(x)/r_{\\text{scale}})
    \\right]

and conservative one-sided upper shifts (aligned with draft SAE ARP6983 /
EUROCAE ED-324; non-certified alignment) protecting against peak
underprediction, plus automatic fail-closed FEM fallback triggers when the
calibrated half-width exceeds a declared tolerance or when an out-of-distribution
(OOD) detector flags violation of the exchangeability assumption.

When ``lam == 0.0``, PI-CP reduces exactly to standard split conformal
prediction (:func:`piginot.bounds.conformal.split_conformal_bound`).

NumPy only: zero FEM / PyTorch / SciPy dependencies so ``formamech[runtime]``
and external-surrogate qualification remain lightweight.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from piginot.bounds.conformal import acceptance_count, split_conformal_bound
from piginot.bounds.conformal_3d import (
    PhysicalUnitErrorSummary,
    summarize_physical_errors,
)
from piginot.contracts.canonical import canonical_json_bytes

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]

PICP_CALIBRATION_SCHEMA: Final = "formamech.picp-calibration-v1"
PICP_EVALUATION_SCHEMA: Final = "formamech.picp-evaluation-v1"


def _sha256_doc(doc: object) -> str:
    return hashlib.sha256(canonical_json_bytes(doc)).hexdigest()


def _finite_float(
    val: float,
    label: str,
    *,
    positive: bool = False,
    nonnegative: bool = False,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise TypeError(f"{label} must be a real number")
    num = float(val)
    if not math.isfinite(num):
        raise ValueError(f"{label} must be finite, got {val!r}")
    if positive and num <= 0.0:
        raise ValueError(f"{label} must be strictly positive, got {num}")
    if nonnegative and num < 0.0:
        raise ValueError(f"{label} must be non-negative, got {num}")
    return num


def _average_ranks(values: FloatArray) -> FloatArray:
    """Compute 1-based average ranks in pure NumPy with deterministic tie handling."""
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    n = int(arr.size)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    sorted_vals = arr[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (float(i + 1) + float(j))
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def spearman_rank_correlation(x: FloatArray, y: FloatArray) -> float:
    """Pure-NumPy Spearman rank correlation (returns 0.0 for constant or length<2 inputs)."""
    xa = np.asarray(x, dtype=np.float64).reshape(-1)
    ya = np.asarray(y, dtype=np.float64).reshape(-1)
    if xa.size != ya.size:
        raise ValueError("x and y must have identical size for Spearman correlation")
    if xa.size < 2:
        return 0.0
    rx = _average_ranks(xa)
    ry = _average_ranks(ya)
    rx = rx - float(np.mean(rx))
    ry = ry - float(np.mean(ry))
    denom = float(np.sqrt(np.sum(rx * rx) * np.sum(ry * ry)))
    if denom <= 1.0e-15 or not math.isfinite(denom):
        return 0.0
    corr = float(np.sum(rx * ry) / denom)
    return float(max(-1.0, min(1.0, corr)))


class PicpMode(StrEnum):
    """Exchangeability structure of the PI-CP calibration & evaluation samples."""

    POINTWISE = "pointwise"
    FUNCTIONAL = "functional"


def _coerce_triplet(
    y_true: Sequence[Any] | FloatArray,
    y_pred: Sequence[Any] | FloatArray,
    residuals: Sequence[Any] | FloatArray,
    mode: PicpMode,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    rr = np.asarray(residuals, dtype=np.float64)
    expected_ndim = 1 if mode is PicpMode.POINTWISE else 2
    if yt.ndim != expected_ndim or yp.ndim != expected_ndim or rr.ndim != expected_ndim:
        raise ValueError(
            f"PI-CP mode {mode.value!r} requires {expected_ndim}D arrays; "
            f"got shapes y_true={yt.shape}, y_pred={yp.shape}, residuals={rr.shape}"
        )
    if yt.shape != yp.shape or yt.shape != rr.shape:
        raise ValueError(
            f"shape mismatch: y_true={yt.shape}, y_pred={yp.shape}, residuals={rr.shape}"
        )
    if yt.size == 0:
        raise ValueError("calibration/evaluation arrays must be non-empty")
    if not (
        bool(np.all(np.isfinite(yt)))
        and bool(np.all(np.isfinite(yp)))
        and bool(np.all(np.isfinite(rr)))
    ):
        raise ValueError(
            "y_true, y_pred, and residuals must contain only finite values"
        )
    if bool(np.any(rr < 0.0)):
        raise ValueError("PDE/DWR residuals R(x) must be non-negative (>= 0)")
    return yt, yp, rr


def _coerce_pred_pair(
    y_pred: Sequence[Any] | FloatArray,
    residuals: Sequence[Any] | FloatArray,
    mode: PicpMode,
) -> tuple[FloatArray, FloatArray]:
    yp = np.asarray(y_pred, dtype=np.float64)
    rr = np.asarray(residuals, dtype=np.float64)
    expected_ndim = 1 if mode is PicpMode.POINTWISE else 2
    if yp.ndim != expected_ndim or rr.ndim != expected_ndim:
        raise ValueError(
            f"PI-CP mode {mode.value!r} requires {expected_ndim}D arrays; "
            f"got shapes y_pred={yp.shape}, residuals={rr.shape}"
        )
    if yp.shape != rr.shape or yp.size == 0:
        raise ValueError(
            f"y_pred and residuals must be non-empty with identical shapes; "
            f"got {yp.shape} and {rr.shape}"
        )
    if not (bool(np.all(np.isfinite(yp))) and bool(np.all(np.isfinite(rr)))):
        raise ValueError("y_pred and residuals must contain only finite values")
    if bool(np.any(rr < 0.0)):
        raise ValueError("PDE/DWR residuals R(x) must be non-negative (>= 0)")
    return yp, rr


def _coerce_ood_flags(
    ood_flags: Sequence[bool] | BoolArray | None,
    n_cases: int,
) -> BoolArray:
    if ood_flags is None:
        return np.zeros(n_cases, dtype=np.bool_)
    arr = np.asarray(ood_flags, dtype=np.bool_)
    if arr.ndim != 1 or arr.shape[0] != n_cases:
        raise ValueError(
            f"ood_flags must be 1D of length {n_cases}, got shape {arr.shape}"
        )
    return arr


@dataclass(frozen=True, slots=True)
class PicpCalibrationRecord:
    """Serialized, SHA-256 hash-pinned PI-CP calibration record."""

    qoi_name: str
    unit: str
    mode: PicpMode
    alpha: float
    lam: float
    residual_scale: float
    calibration_n: int
    rank_k: int
    two_sided_quantile: float
    as6983_upper_quantile: float
    baseline_split_cp_quantile: float
    calibration_spearman_residual_error: float
    calibration_error_summary: PhysicalUnitErrorSummary
    calibration_sha256: str

    @property
    def nominal_coverage(self) -> float:
        return 1.0 - self.alpha

    def document(self) -> dict[str, Any]:
        return {
            "schema": PICP_CALIBRATION_SCHEMA,
            "qoi_name": self.qoi_name,
            "unit": self.unit,
            "mode": self.mode.value,
            "alpha": float(self.alpha),
            "nominal_coverage": float(self.nominal_coverage),
            "lam": float(self.lam),
            "residual_scale": float(self.residual_scale),
            "calibration_n": self.calibration_n,
            "rank_k": self.rank_k,
            "two_sided_quantile": float(self.two_sided_quantile),
            "as6983_upper_quantile": float(self.as6983_upper_quantile),
            "baseline_split_cp_quantile": float(self.baseline_split_cp_quantile),
            "calibration_spearman_residual_error": float(
                self.calibration_spearman_residual_error
            ),
            "calibration_error_summary": self.calibration_error_summary.document(),
            "calibration_sha256": self.calibration_sha256,
        }

    @classmethod
    def from_document(cls, doc: Mapping[str, Any]) -> PicpCalibrationRecord:
        if doc.get("schema") != PICP_CALIBRATION_SCHEMA:
            raise ValueError(
                f"unexpected PI-CP schema {doc.get('schema')!r}; "
                f"expected {PICP_CALIBRATION_SCHEMA!r}"
            )
        err_doc = doc["calibration_error_summary"]
        err_summary = PhysicalUnitErrorSummary(
            qoi_name=str(err_doc["qoi_name"]),
            unit=str(err_doc["unit"]),
            sample_count=int(err_doc["sample_count"]),
            mean_abs_error=float(err_doc["mean_abs_error"]),
            p90_abs_error=float(err_doc["p90_abs_error"]),
            max_abs_error=float(err_doc["max_abs_error"]),
            mean_rel_error=float(err_doc["mean_rel_error"]),
            max_rel_error=float(err_doc["max_rel_error"]),
        )
        unsigned = {
            "schema": PICP_CALIBRATION_SCHEMA,
            "qoi_name": str(doc["qoi_name"]),
            "unit": str(doc["unit"]),
            "mode": PicpMode(str(doc["mode"])).value,
            "alpha": float(doc["alpha"]),
            "lam": float(doc["lam"]),
            "residual_scale": float(doc["residual_scale"]),
            "calibration_n": int(doc["calibration_n"]),
            "rank_k": int(doc["rank_k"]),
            "two_sided_quantile": float(doc["two_sided_quantile"]),
            "as6983_upper_quantile": float(doc["as6983_upper_quantile"]),
            "baseline_split_cp_quantile": float(doc["baseline_split_cp_quantile"]),
            "calibration_spearman_residual_error": float(
                doc["calibration_spearman_residual_error"]
            ),
            "calibration_error_summary": err_summary.document(),
        }
        expected_sha = _sha256_doc(unsigned)
        recorded_sha = str(doc["calibration_sha256"])
        if recorded_sha != expected_sha:
            raise ValueError(
                "PI-CP calibration record SHA-256 mismatch (tampered or corrupted)"
            )
        return cls(
            qoi_name=str(doc["qoi_name"]),
            unit=str(doc["unit"]),
            mode=PicpMode(str(doc["mode"])),
            alpha=float(doc["alpha"]),
            lam=float(doc["lam"]),
            residual_scale=float(doc["residual_scale"]),
            calibration_n=int(doc["calibration_n"]),
            rank_k=int(doc["rank_k"]),
            two_sided_quantile=float(doc["two_sided_quantile"]),
            as6983_upper_quantile=float(doc["as6983_upper_quantile"]),
            baseline_split_cp_quantile=float(doc["baseline_split_cp_quantile"]),
            calibration_spearman_residual_error=float(
                doc["calibration_spearman_residual_error"]
            ),
            calibration_error_summary=err_summary,
            calibration_sha256=recorded_sha,
        )


@dataclass(frozen=True, slots=True)
class PicpPrediction:
    """Spatially adaptive PI-CP prediction intervals & fail-closed FEM guard decisions."""

    y_pred: FloatArray
    residuals: FloatArray
    half_width: FloatArray
    lower: FloatArray
    upper: FloatArray
    as6983_upper: FloatArray
    exceeds_tolerance: BoolArray
    ood_flagged: BoolArray
    escalate_to_fem: BoolArray
    exchangeability_warning: bool
    fallback_rate: float
    tolerance: float | None

    @property
    def mean_half_width(self) -> float:
        return float(np.mean(self.half_width))

    @property
    def interval_width_cv(self) -> float:
        mean_w = float(np.mean(self.half_width))
        if mean_w <= 1.0e-15:
            return 0.0
        return float(np.std(self.half_width) / mean_w)


@dataclass(frozen=True, slots=True)
class PicpLambdaTrial:
    """One validation-split candidate evaluated during PI-CP lambda grid search."""

    lam: float
    validation_coverage: float
    mean_half_width: float
    baseline_split_cp_half_width: float
    width_ratio_vs_split_cp: float
    interval_width_cv: float
    eligible: bool

    def document(self) -> dict[str, Any]:
        return {
            "lam": float(self.lam),
            "validation_coverage": float(self.validation_coverage),
            "mean_half_width": float(self.mean_half_width),
            "baseline_split_cp_half_width": float(self.baseline_split_cp_half_width),
            "width_ratio_vs_split_cp": float(self.width_ratio_vs_split_cp),
            "interval_width_cv": float(self.interval_width_cv),
            "eligible": self.eligible,
        }


@dataclass(frozen=True, slots=True)
class PicpEvaluationReport:
    """Blind holdout verification report for a calibrated PI-CP band."""

    qoi_name: str
    unit: str
    mode: PicpMode
    alpha: float
    lam: float
    nominal_coverage: float
    total_count: int
    covered_count: int
    empirical_coverage: float
    pointwise_empirical_coverage: float
    as6983_upper_coverage: float
    beta_binomial_level: float
    beta_binomial_min_count: int
    beta_binomial_passed: bool
    mean_half_width: float
    baseline_split_cp_half_width: float
    mean_width_ratio_vs_split_cp: float
    interval_width_cv: float
    spearman_residual_error: float
    tolerance: float | None
    fallback_count: int
    fallback_rate: float
    ood_count: int
    in_distribution_empirical_coverage: float | None
    exchangeability_warning: bool
    physical_error_summary: PhysicalUnitErrorSummary
    calibration_sha256: str
    report_sha256: str

    def document(self) -> dict[str, Any]:
        return {
            "schema": PICP_EVALUATION_SCHEMA,
            "qoi_name": self.qoi_name,
            "unit": self.unit,
            "mode": self.mode.value,
            "alpha": float(self.alpha),
            "lam": float(self.lam),
            "nominal_coverage": float(self.nominal_coverage),
            "total_count": self.total_count,
            "covered_count": self.covered_count,
            "empirical_coverage": float(self.empirical_coverage),
            "pointwise_empirical_coverage": float(self.pointwise_empirical_coverage),
            "as6983_upper_coverage": float(self.as6983_upper_coverage),
            "beta_binomial_level": float(self.beta_binomial_level),
            "beta_binomial_min_count": self.beta_binomial_min_count,
            "beta_binomial_passed": self.beta_binomial_passed,
            "mean_half_width": float(self.mean_half_width),
            "baseline_split_cp_half_width": float(self.baseline_split_cp_half_width),
            "mean_width_ratio_vs_split_cp": float(self.mean_width_ratio_vs_split_cp),
            "interval_width_cv": float(self.interval_width_cv),
            "spearman_residual_error": float(self.spearman_residual_error),
            "tolerance": None if self.tolerance is None else float(self.tolerance),
            "fallback_count": self.fallback_count,
            "fallback_rate": float(self.fallback_rate),
            "ood_count": self.ood_count,
            "in_distribution_empirical_coverage": (
                None
                if self.in_distribution_empirical_coverage is None
                else float(self.in_distribution_empirical_coverage)
            ),
            "exchangeability_warning": self.exchangeability_warning,
            "physical_error_summary": self.physical_error_summary.document(),
            "calibration_sha256": self.calibration_sha256,
            "report_sha256": self.report_sha256,
        }


class PhysicsInformedConformalCalibrator:
    """Residual-weighted conformal calibrator with fail-closed FEM escalation.

    Nonconformity score: ``s_i(x) = |y_i(x) - f(x)| / (1 + lam * R_i(x) / r_scale)``.
    Setting ``lam = 0.0`` recovers standard split conformal prediction exactly.
    """

    def __init__(
        self,
        *,
        alpha: float = 0.10,
        lam: float = 1.0,
        mode: PicpMode | str = PicpMode.POINTWISE,
        normalize_residual: bool = False,
    ) -> None:
        self.alpha = _finite_float(alpha, "alpha", positive=True)
        if self.alpha >= 1.0:
            raise ValueError(f"alpha must lie strictly in (0, 1), got {self.alpha}")
        self.lam = _finite_float(lam, "lam", nonnegative=True)
        self.mode = PicpMode(mode)
        if type(normalize_residual) is not bool:
            raise TypeError("normalize_residual must be a boolean")
        self.normalize_residual = normalize_residual

    def fit_calibration(
        self,
        y_true: Sequence[Any] | FloatArray,
        y_pred: Sequence[Any] | FloatArray,
        residuals: Sequence[Any] | FloatArray,
        *,
        qoi_name: str = "field",
        unit: str = "unitless",
        alpha: float | None = None,
        lam: float | None = None,
        mode: PicpMode | str | None = None,
        normalize_residual: bool | None = None,
    ) -> PicpCalibrationRecord:
        """Fit exact finite-sample PI-CP two-sided & AS6983 one-sided quantiles."""
        if not isinstance(qoi_name, str) or not qoi_name.strip():
            raise ValueError("qoi_name must be non-empty text")
        if not isinstance(unit, str) or not unit.strip():
            raise ValueError("unit must be non-empty text")

        eff_alpha = (
            self.alpha
            if alpha is None
            else _finite_float(alpha, "alpha", positive=True)
        )
        if eff_alpha >= 1.0:
            raise ValueError(f"alpha must lie strictly in (0, 1), got {eff_alpha}")
        eff_lam = (
            self.lam if lam is None else _finite_float(lam, "lam", nonnegative=True)
        )
        eff_mode = self.mode if mode is None else PicpMode(mode)
        eff_norm = (
            self.normalize_residual
            if normalize_residual is None
            else bool(normalize_residual)
        )

        yt, yp, rr = _coerce_triplet(y_true, y_pred, residuals, eff_mode)
        if eff_norm:
            med = float(np.median(rr))
            mean_r = float(np.mean(rr))
            r_scale = med if med > 1.0e-12 else (mean_r if mean_r > 1.0e-12 else 1.0)
        else:
            r_scale = 1.0

        weight = 1.0 + eff_lam * (rr / r_scale)
        abs_err = np.abs(yt - yp)
        signed_err = yt - yp

        if eff_mode is PicpMode.POINTWISE:
            scores_two = abs_err / weight
            scores_up = signed_err / weight
            scores_base = abs_err
        else:
            scores_two = np.max(abs_err / weight, axis=1)
            scores_up = np.max(signed_err / weight, axis=1)
            scores_base = np.max(abs_err, axis=1)

        two_bound = split_conformal_bound(scores_two.tolist(), eff_alpha)
        up_bound = split_conformal_bound(scores_up.tolist(), eff_alpha)
        base_bound = split_conformal_bound(scores_base.tolist(), eff_alpha)

        spearman = spearman_rank_correlation(rr.reshape(-1), abs_err.reshape(-1))
        err_summary = summarize_physical_errors(
            qoi_name,
            unit,
            yt.reshape(-1).tolist(),
            yp.reshape(-1).tolist(),
        )
        unsigned = {
            "schema": PICP_CALIBRATION_SCHEMA,
            "qoi_name": qoi_name,
            "unit": unit,
            "mode": eff_mode.value,
            "alpha": float(eff_alpha),
            "lam": float(eff_lam),
            "residual_scale": float(r_scale),
            "calibration_n": two_bound.n,
            "rank_k": two_bound.k,
            "two_sided_quantile": float(two_bound.bound),
            "as6983_upper_quantile": float(up_bound.bound),
            "baseline_split_cp_quantile": float(base_bound.bound),
            "calibration_spearman_residual_error": float(spearman),
            "calibration_error_summary": err_summary.document(),
        }
        return PicpCalibrationRecord(
            qoi_name=qoi_name,
            unit=unit,
            mode=eff_mode,
            alpha=float(eff_alpha),
            lam=float(eff_lam),
            residual_scale=float(r_scale),
            calibration_n=two_bound.n,
            rank_k=two_bound.k,
            two_sided_quantile=float(two_bound.bound),
            as6983_upper_quantile=float(up_bound.bound),
            baseline_split_cp_quantile=float(base_bound.bound),
            calibration_spearman_residual_error=float(spearman),
            calibration_error_summary=err_summary,
            calibration_sha256=_sha256_doc(unsigned),
        )

    def tune_lambda(
        self,
        y_cal_true: Sequence[Any] | FloatArray,
        y_cal_pred: Sequence[Any] | FloatArray,
        r_cal: Sequence[Any] | FloatArray,
        y_val_true: Sequence[Any] | FloatArray,
        y_val_pred: Sequence[Any] | FloatArray,
        r_val: Sequence[Any] | FloatArray,
        *,
        qoi_name: str = "field",
        unit: str = "unitless",
        alpha: float | None = None,
        mode: PicpMode | str | None = None,
        candidate_lambdas: Sequence[float] = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0),
        max_width_inflation: float = 1.08,
        normalize_residual: bool | None = None,
    ) -> tuple[PicpCalibrationRecord, tuple[PicpLambdaTrial, ...]]:
        """Grid-search ``lam >= 0`` strictly on a validation split (never peeking at holdout).

        Selects the candidate achieving the smallest mean validation interval
        width while maintaining validation coverage ``>= 1 - alpha - 1e-12`` and
        respecting ``width_ratio_vs_split_cp <= max_width_inflation``. Falls back
        to ``lam = 0.0`` (or the tightest eligible candidate) if no weighted
        candidate satisfies both constraints.
        """
        if not candidate_lambdas:
            raise ValueError("candidate_lambdas must be non-empty")
        _finite_float(max_width_inflation, "max_width_inflation", positive=True)
        eff_alpha = (
            self.alpha
            if alpha is None
            else _finite_float(alpha, "alpha", positive=True)
        )
        eff_mode = self.mode if mode is None else PicpMode(mode)
        eff_norm = (
            self.normalize_residual
            if normalize_residual is None
            else bool(normalize_residual)
        )

        # Ensure standard split-CP baseline (lam=0.0) is always evaluated
        unique_lams = sorted(
            {
                0.0,
                *(
                    _finite_float(float(v), "candidate_lambda", nonnegative=True)
                    for v in candidate_lambdas
                ),
            }
        )
        target_cov = 1.0 - eff_alpha

        records: dict[float, PicpCalibrationRecord] = {}
        trials: list[PicpLambdaTrial] = []
        for lam_val in unique_lams:
            rec = self.fit_calibration(
                y_cal_true,
                y_cal_pred,
                r_cal,
                qoi_name=qoi_name,
                unit=unit,
                alpha=eff_alpha,
                lam=lam_val,
                mode=eff_mode,
                normalize_residual=eff_norm,
            )
            rep = self.evaluate_holdout(rec, y_val_true, y_val_pred, r_val)
            eligible = (
                rep.empirical_coverage >= target_cov - 1.0e-12
                and rep.mean_width_ratio_vs_split_cp <= max_width_inflation + 1.0e-12
            )
            records[lam_val] = rec
            trials.append(
                PicpLambdaTrial(
                    lam=lam_val,
                    validation_coverage=rep.empirical_coverage,
                    mean_half_width=rep.mean_half_width,
                    baseline_split_cp_half_width=rep.baseline_split_cp_half_width,
                    width_ratio_vs_split_cp=rep.mean_width_ratio_vs_split_cp,
                    interval_width_cv=rep.interval_width_cv,
                    eligible=eligible,
                )
            )

        eligible_trials = [t for t in trials if t.eligible]
        if eligible_trials:
            best = min(
                eligible_trials,
                key=lambda t: (
                    round(t.mean_half_width, 12),
                    -t.interval_width_cv,
                    t.lam,
                ),
            )
        else:
            # Fail-safe: pick highest validation coverage within inflation cap, else lam=0.0
            within_cap = [
                t
                for t in trials
                if t.width_ratio_vs_split_cp <= max_width_inflation + 1.0e-12
            ]
            pool = within_cap if within_cap else trials
            best = max(
                pool,
                key=lambda t: (round(t.validation_coverage, 12), -t.mean_half_width),
            )
        return records[best.lam], tuple(trials)

    @staticmethod
    def predict_intervals(
        record: PicpCalibrationRecord,
        y_pred: Sequence[Any] | FloatArray,
        residuals: Sequence[Any] | FloatArray,
        *,
        tolerance: float | None = None,
        ood_flags: Sequence[bool] | BoolArray | None = None,
    ) -> PicpPrediction:
        """Emit spatially adaptive intervals and fail-closed FEM-guard decisions."""
        yp, rr = _coerce_pred_pair(y_pred, residuals, record.mode)
        n_cases = int(yp.shape[0])
        ood = _coerce_ood_flags(ood_flags, n_cases)
        if tolerance is not None:
            tol_val: float | None = _finite_float(tolerance, "tolerance", positive=True)
        else:
            tol_val = None

        weight = 1.0 + record.lam * (rr / record.residual_scale)
        half_width = record.two_sided_quantile * weight
        lower = yp - half_width
        upper = yp + half_width
        upper_shift = max(0.0, record.as6983_upper_quantile) * weight
        as6983_upper = yp + upper_shift

        exceeds: BoolArray
        if tol_val is None:
            exceeds = np.zeros(n_cases, dtype=np.bool_)
        elif record.mode is PicpMode.POINTWISE:
            exceeds = np.asarray(half_width > tol_val, dtype=np.bool_)
        else:
            exceeds = np.asarray(np.max(half_width, axis=1) > tol_val, dtype=np.bool_)

        escalate = np.logical_or(exceeds, ood)
        fallback_rate = float(np.mean(escalate.astype(np.float64)))
        return PicpPrediction(
            y_pred=yp,
            residuals=rr,
            half_width=half_width,
            lower=lower,
            upper=upper,
            as6983_upper=as6983_upper,
            exceeds_tolerance=exceeds,
            ood_flagged=ood,
            escalate_to_fem=escalate,
            exchangeability_warning=bool(np.any(ood)),
            fallback_rate=fallback_rate,
            tolerance=tol_val,
        )

    @classmethod
    def evaluate_holdout(
        cls,
        record: PicpCalibrationRecord,
        y_true: Sequence[Any] | FloatArray,
        y_pred: Sequence[Any] | FloatArray,
        residuals: Sequence[Any] | FloatArray,
        *,
        tolerance: float | None = None,
        ood_flags: Sequence[bool] | BoolArray | None = None,
        acceptance_level: float = 0.05,
    ) -> PicpEvaluationReport:
        """Audit calibrated PI-CP intervals on a blind holdout set."""
        level = _finite_float(acceptance_level, "acceptance_level", positive=True)
        if level >= 1.0:
            raise ValueError("acceptance_level must lie strictly in (0, 1)")
        yt, yp, rr = _coerce_triplet(y_true, y_pred, residuals, record.mode)
        pred = cls.predict_intervals(
            record, yp, rr, tolerance=tolerance, ood_flags=ood_flags
        )
        n_cases = int(yt.shape[0])

        inside_pointwise = np.logical_and(
            yt >= pred.lower - 1.0e-12, yt <= pred.upper + 1.0e-12
        )
        as6983_pointwise = yt <= pred.as6983_upper + 1.0e-12

        if record.mode is PicpMode.POINTWISE:
            covered_case = inside_pointwise
            as6983_case = as6983_pointwise
        else:
            covered_case = np.all(inside_pointwise, axis=1)
            as6983_case = np.all(as6983_pointwise, axis=1)

        covered_count = int(np.sum(covered_case))
        empirical_cov = float(covered_count / n_cases)
        pointwise_cov = float(np.mean(inside_pointwise.astype(np.float64)))
        as6983_cov = float(np.mean(as6983_case.astype(np.float64)))

        min_acc = acceptance_count(record.calibration_n, record.alpha, n_cases, level)
        bb_passed = covered_count >= min_acc

        mean_hw = pred.mean_half_width
        base_hw = float(record.baseline_split_cp_quantile)
        if base_hw > 1.0e-15:
            width_ratio = float(mean_hw / base_hw)
        else:
            width_ratio = 1.0 if mean_hw <= 1.0e-15 else float("inf")

        abs_err = np.abs(yt - yp)
        spearman = spearman_rank_correlation(rr.reshape(-1), abs_err.reshape(-1))
        err_summary = summarize_physical_errors(
            record.qoi_name,
            record.unit,
            yt.reshape(-1).tolist(),
            yp.reshape(-1).tolist(),
        )

        ood_count = int(np.sum(pred.ood_flagged))
        id_mask = np.logical_not(pred.ood_flagged)
        id_cov = (
            float(np.mean(covered_case[id_mask].astype(np.float64)))
            if bool(np.any(id_mask))
            else None
        )
        fb_count = int(np.sum(pred.escalate_to_fem))

        unsigned = {
            "schema": PICP_EVALUATION_SCHEMA,
            "qoi_name": record.qoi_name,
            "unit": record.unit,
            "mode": record.mode.value,
            "alpha": float(record.alpha),
            "lam": float(record.lam),
            "nominal_coverage": float(record.nominal_coverage),
            "total_count": n_cases,
            "covered_count": covered_count,
            "empirical_coverage": empirical_cov,
            "pointwise_empirical_coverage": pointwise_cov,
            "as6983_upper_coverage": as6983_cov,
            "beta_binomial_level": level,
            "beta_binomial_min_count": min_acc,
            "beta_binomial_passed": bb_passed,
            "mean_half_width": mean_hw,
            "baseline_split_cp_half_width": base_hw,
            "mean_width_ratio_vs_split_cp": width_ratio,
            "interval_width_cv": pred.interval_width_cv,
            "spearman_residual_error": spearman,
            "tolerance": pred.tolerance,
            "fallback_count": fb_count,
            "fallback_rate": pred.fallback_rate,
            "ood_count": ood_count,
            "in_distribution_empirical_coverage": id_cov,
            "exchangeability_warning": pred.exchangeability_warning,
            "physical_error_summary": err_summary.document(),
            "calibration_sha256": record.calibration_sha256,
        }
        return PicpEvaluationReport(
            qoi_name=record.qoi_name,
            unit=record.unit,
            mode=record.mode,
            alpha=float(record.alpha),
            lam=float(record.lam),
            nominal_coverage=float(record.nominal_coverage),
            total_count=n_cases,
            covered_count=covered_count,
            empirical_coverage=empirical_cov,
            pointwise_empirical_coverage=pointwise_cov,
            as6983_upper_coverage=as6983_cov,
            beta_binomial_level=level,
            beta_binomial_min_count=min_acc,
            beta_binomial_passed=bb_passed,
            mean_half_width=mean_hw,
            baseline_split_cp_half_width=base_hw,
            mean_width_ratio_vs_split_cp=width_ratio,
            interval_width_cv=pred.interval_width_cv,
            spearman_residual_error=spearman,
            tolerance=pred.tolerance,
            fallback_count=fb_count,
            fallback_rate=pred.fallback_rate,
            ood_count=ood_count,
            in_distribution_empirical_coverage=id_cov,
            exchangeability_warning=pred.exchangeability_warning,
            physical_error_summary=err_summary,
            calibration_sha256=record.calibration_sha256,
            report_sha256=_sha256_doc(unsigned),
        )


__all__ = (
    "PICP_CALIBRATION_SCHEMA",
    "PICP_EVALUATION_SCHEMA",
    "PhysicsInformedConformalCalibrator",
    "PicpCalibrationRecord",
    "PicpEvaluationReport",
    "PicpLambdaTrial",
    "PicpMode",
    "PicpPrediction",
    "spearman_rank_correlation",
)
