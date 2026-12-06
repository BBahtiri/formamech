"""Normalized Functional Conformal Prediction (NFCP) for whole-domain guarantees (W1.1).

Upgrades pointwise/scalar split conformal prediction (:mod:`piginot.bounds.picp`)
to **simultaneous functional Banach-space sup-norm prediction bands** across
entire 2D/3D spatial fields (motivated by Gopakumar et al., ICML 2025 / MLST 2026;
Gray et al., UAI 2025):

.. math::

    s_{\\mathrm{eff},i}(x) = \\max\\!\\big(s_{\\min},\\; 1 + \\lambda \\, s_i(x) / s_{\\mathrm{ref}}\\big),
    \\qquad
    R_i = \\sup_{x \\in \\Omega} \\frac{|y_i(x) - \\hat{y}_i(x)|}{s_{\\mathrm{eff},i}(x)}

Calibrating the finite-sample order statistic
:math:`q_{1-\\alpha} = R_{(\\lceil (1-\\alpha)(N_{\\mathrm{cal}}+1) \\rceil)}` yields
distribution-free **simultaneous whole-domain coverage**:

.. math::

    \\mathbb{P}\\!\\Big(
        \\forall x \\in \\Omega:\\;
        |y_{\\mathrm{new}}(x) - \\hat{y}_{\\mathrm{new}}(x)|
        \\le q_{1-\\alpha}\\, s_{\\mathrm{eff,new}}(x)
    \\Big) \\ge 1 - \\alpha

which automatically guarantees valid simultaneous upper bounds on **regional
and global peak stress** (:math:`\\max_{x \\in \\Omega} y(x)`) without pointwise
multiple-testing under-coverage.

Pure NumPy + ``rfc8785`` only (zero PyTorch, SciPy, or FEM imports; safe for
``formamech[verify-lite]`` and ``formamech[runtime]``).
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from piginot.bounds.conformal import acceptance_count
from piginot.certify.passport import ConformalEvidence
from piginot.contracts.canonical import canonical_json_bytes

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]

NFCP_CALIBRATION_SCHEMA: Final = "formamech.nfcp-calibration-v1"
NFCP_EVALUATION_SCHEMA: Final = "formamech.nfcp-evaluation-v1"


def _sha256_doc(doc: object) -> str:
    return hashlib.sha256(canonical_json_bytes(doc)).hexdigest()


def _as_2d_field(arr: FloatArray, label: str) -> FloatArray:
    out = np.asarray(arr, dtype=np.float64)
    if out.ndim == 1:
        out = out[None, :]
    if out.ndim != 2 or out.shape[0] < 1 or out.shape[1] < 1:
        raise ValueError(f"{label} must be a non-empty 2D (N_cases, N_nodes) array")
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{label} contains non-finite values")
    return out


def _finite_sample_quantile(scores: FloatArray, alpha: float) -> float:
    n = int(scores.size)
    if n < 1:
        raise ValueError("calibration scores must be non-empty")
    rank = int(math.ceil((1.0 - alpha) * (n + 1)))
    if rank > n:
        return float(np.max(scores))
    ordered = np.sort(scores)
    return float(ordered[max(0, rank - 1)])


@dataclass(frozen=True, slots=True)
class NfcpCalibrationRecord:
    """Immutable RFC 8785 calibration artifact for Normalized Functional Conformal Prediction."""

    qoi_name: str
    unit: str
    alpha: float
    lam: float
    scale_floor: float
    scale_reference: float
    q_two_sided: float
    q_one_sided_upper: float
    n_calibration_cases: int
    n_field_points: int
    max_half_width_tolerance: float | None = None

    @property
    def target_coverage(self) -> float:
        return 1.0 - self.alpha

    @property
    def calibration_sha256(self) -> str:
        return _sha256_doc(self.document())

    def document(self) -> dict[str, Any]:
        return {
            "schema": NFCP_CALIBRATION_SCHEMA,
            "qoi_name": self.qoi_name,
            "unit": self.unit,
            "alpha": float(self.alpha),
            "target_coverage": float(self.target_coverage),
            "lam": float(self.lam),
            "scale_floor": float(self.scale_floor),
            "scale_reference": float(self.scale_reference),
            "q_two_sided": float(self.q_two_sided),
            "q_one_sided_upper": float(self.q_one_sided_upper),
            "n_calibration_cases": self.n_calibration_cases,
            "n_field_points": self.n_field_points,
            "max_half_width_tolerance": (
                None
                if self.max_half_width_tolerance is None
                else float(self.max_half_width_tolerance)
            ),
        }


@dataclass(frozen=True, slots=True)
class NfcpFieldPrediction:
    """Simultaneous whole-domain NFCP prediction envelope for one query case."""

    verdict: str  # "CERTIFIED_NFCP" | "TOLERANCE_ESCALATE_FEM" | "OOD_REFUSED"
    escalate_to_fem: bool
    lower_field: FloatArray
    upper_field: FloatArray
    half_width_field: FloatArray
    conservative_upper_field: FloatArray
    peak_pred: float
    peak_upper_bound: float
    max_half_width: float
    mean_half_width: float
    reason: str


@dataclass(frozen=True, slots=True)
class NfcpHoldoutReport:
    """Blind holdout evaluation proving simultaneous whole-field & peak coverage."""

    qoi_name: str
    unit: str
    alpha: float
    n_holdout_cases: int
    simultaneous_field_coverage: float
    pointwise_node_coverage: float
    peak_upper_coverage: float
    simultaneous_covered_count: int
    beta_binomial_min_count: int
    beta_binomial_passed: bool
    mean_band_half_width: float
    max_band_half_width: float
    fallback_rate: float
    ood_refusal_rate: float | None = None

    @property
    def target_coverage(self) -> float:
        return 1.0 - self.alpha

    def to_conformal_evidence(self) -> ConformalEvidence:
        """Convert into a CredibilityPassport :class:`ConformalEvidence` block."""
        return ConformalEvidence(
            method="nfcp",
            alpha=self.alpha,
            empirical_coverage=self.simultaneous_field_coverage,
            mean_interval_width=2.0 * self.mean_band_half_width,
            unit=self.unit,
            simultaneous_field_coverage=True,
            ood_refusal_rate=self.ood_refusal_rate,
            beta_binomial_passed=self.beta_binomial_passed,
        )

    @property
    def report_sha256(self) -> str:
        return _sha256_doc(self.document())

    def document(self) -> dict[str, Any]:
        return {
            "schema": NFCP_EVALUATION_SCHEMA,
            "qoi_name": self.qoi_name,
            "unit": self.unit,
            "alpha": float(self.alpha),
            "target_coverage": float(self.target_coverage),
            "n_holdout_cases": self.n_holdout_cases,
            "simultaneous_field_coverage": float(self.simultaneous_field_coverage),
            "pointwise_node_coverage": float(self.pointwise_node_coverage),
            "peak_upper_coverage": float(self.peak_upper_coverage),
            "simultaneous_covered_count": self.simultaneous_covered_count,
            "beta_binomial_min_count": self.beta_binomial_min_count,
            "beta_binomial_passed": self.beta_binomial_passed,
            "mean_band_half_width": float(self.mean_band_half_width),
            "max_band_half_width": float(self.max_band_half_width),
            "fallback_rate": float(self.fallback_rate),
            "ood_refusal_rate": (
                None if self.ood_refusal_rate is None else float(self.ood_refusal_rate)
            ),
        }


class NormalizedFunctionalConformalCalibrator:
    """Whole-domain sup-norm Normalized Functional Conformal calibrator."""

    def __init__(
        self,
        *,
        qoi_name: str = "von_mises_stress",
        unit: str = "MPa",
        alpha: float = 0.10,
        lam: float = 1.0,
        scale_floor: float = 1.0e-3,
        max_half_width_tolerance: float | None = None,
    ) -> None:
        if not (0.0 < float(alpha) < 1.0):
            raise ValueError("alpha must lie strictly in (0, 1)")
        if not math.isfinite(float(lam)) or float(lam) < 0.0:
            raise ValueError("lam must be finite and nonnegative")
        if not math.isfinite(float(scale_floor)) or float(scale_floor) <= 0.0:
            raise ValueError("scale_floor must be finite and strictly positive")
        if max_half_width_tolerance is not None and (
            not math.isfinite(float(max_half_width_tolerance))
            or float(max_half_width_tolerance) <= 0.0
        ):
            raise ValueError("max_half_width_tolerance must be finite and positive")

        self.qoi_name = qoi_name
        self.unit = unit
        self.alpha = float(alpha)
        self.lam = float(lam)
        self.scale_floor = float(scale_floor)
        self.max_half_width_tolerance = (
            None
            if max_half_width_tolerance is None
            else float(max_half_width_tolerance)
        )
        self._record: NfcpCalibrationRecord | None = None

    @property
    def record(self) -> NfcpCalibrationRecord:
        if self._record is None:
            raise RuntimeError("NFCP calibrator must be fitted before querying record")
        return self._record

    @staticmethod
    def _effective_scale(
        modulator: FloatArray,
        *,
        lam: float,
        scale_ref: float,
        scale_floor: float,
    ) -> FloatArray:
        if np.any(modulator < 0.0):
            raise ValueError("spatial normalization field must be nonnegative")
        scaled = 1.0 + lam * (modulator / max(scale_ref, 1.0e-12))
        return np.maximum(scale_floor, scaled)

    def fit(
        self,
        y_cal_true: FloatArray,
        y_cal_pred: FloatArray,
        local_scale_cal: FloatArray | None = None,
    ) -> NfcpCalibrationRecord:
        """Fit functional sup-norm conformal quantiles on held-out calibration fields."""
        yt = _as_2d_field(y_cal_true, "y_cal_true")
        yp = _as_2d_field(y_cal_pred, "y_cal_pred")
        if yt.shape != yp.shape:
            raise ValueError(
                f"y_cal_true shape {yt.shape} != y_cal_pred shape {yp.shape}"
            )
        if local_scale_cal is None:
            mod = np.zeros_like(yt)
            scale_ref = 1.0
        else:
            mod = _as_2d_field(local_scale_cal, "local_scale_cal")
            if mod.shape != yt.shape:
                raise ValueError(
                    f"local_scale_cal shape {mod.shape} != field shape {yt.shape}"
                )
            pos = mod[mod > 0.0]
            scale_ref = float(np.median(pos)) if pos.size > 0 else 1.0

        s_eff = self._effective_scale(
            mod, lam=self.lam, scale_ref=scale_ref, scale_floor=self.scale_floor
        )
        abs_err = np.abs(yt - yp)
        pos_err = np.maximum(0.0, yt - yp)

        # Sup-norm Banach nonconformity score per calibration case
        sup_two_sided = np.max(abs_err / s_eff, axis=1)
        sup_one_sided = np.max(pos_err / s_eff, axis=1)

        q_two = _finite_sample_quantile(sup_two_sided, self.alpha)
        q_one = _finite_sample_quantile(sup_one_sided, self.alpha)

        self._record = NfcpCalibrationRecord(
            qoi_name=self.qoi_name,
            unit=self.unit,
            alpha=self.alpha,
            lam=self.lam,
            scale_floor=self.scale_floor,
            scale_reference=scale_ref,
            q_two_sided=q_two,
            q_one_sided_upper=q_one,
            n_calibration_cases=int(yt.shape[0]),
            n_field_points=int(yt.shape[1]),
            max_half_width_tolerance=self.max_half_width_tolerance,
        )
        return self._record

    def predict(
        self,
        y_pred: FloatArray,
        local_scale: FloatArray | None = None,
        *,
        ood_flagged: bool = False,
    ) -> NfcpFieldPrediction:
        """Emit simultaneous whole-domain bounds for one query field (fail-closed on OOD)."""
        rec = self.record
        yp = np.asarray(y_pred, dtype=np.float64).reshape(-1)
        if yp.size == 0 or not np.all(np.isfinite(yp)):
            raise ValueError("y_pred must be non-empty finite 1D field")
        mod = (
            np.zeros_like(yp)
            if local_scale is None
            else np.asarray(local_scale, dtype=np.float64).reshape(-1)
        )
        if mod.shape != yp.shape or not np.all(np.isfinite(mod)):
            raise ValueError("local_scale must match y_pred shape and be finite")

        s_eff = self._effective_scale(
            mod,
            lam=rec.lam,
            scale_ref=rec.scale_reference,
            scale_floor=rec.scale_floor,
        )
        hw = rec.q_two_sided * s_eff
        upper = yp + hw
        lower = yp - hw
        cons_upper = yp + rec.q_one_sided_upper * s_eff
        max_hw = float(np.max(hw))
        mean_hw = float(np.mean(hw))
        peak_pred = float(np.max(yp))
        peak_ub = float(np.max(cons_upper))

        if ood_flagged:
            return NfcpFieldPrediction(
                verdict="OOD_REFUSED",
                escalate_to_fem=True,
                lower_field=lower,
                upper_field=upper,
                half_width_field=hw,
                conservative_upper_field=cons_upper,
                peak_pred=peak_pred,
                peak_upper_bound=peak_ub,
                max_half_width=max_hw,
                mean_half_width=mean_hw,
                reason="Exchangeability violated (OOD gate triggered); escalate to L1 exact FEM.",
            )

        if (
            rec.max_half_width_tolerance is not None
            and max_hw > rec.max_half_width_tolerance
        ):
            return NfcpFieldPrediction(
                verdict="TOLERANCE_ESCALATE_FEM",
                escalate_to_fem=True,
                lower_field=lower,
                upper_field=upper,
                half_width_field=hw,
                conservative_upper_field=cons_upper,
                peak_pred=peak_pred,
                peak_upper_bound=peak_ub,
                max_half_width=max_hw,
                mean_half_width=mean_hw,
                reason=(
                    f"NFCP max_half_width={max_hw:.4g} {rec.unit} exceeds "
                    f"tolerance={rec.max_half_width_tolerance:.4g}; escalate to L1 exact FEM."
                ),
            )

        return NfcpFieldPrediction(
            verdict="CERTIFIED_NFCP",
            escalate_to_fem=False,
            lower_field=lower,
            upper_field=upper,
            half_width_field=hw,
            conservative_upper_field=cons_upper,
            peak_pred=peak_pred,
            peak_upper_bound=peak_ub,
            max_half_width=max_hw,
            mean_half_width=mean_hw,
            reason="Simultaneous whole-domain NFCP envelope satisfied.",
        )

    def evaluate_holdout(
        self,
        y_holdout_true: FloatArray,
        y_holdout_pred: FloatArray,
        local_scale_holdout: FloatArray | None = None,
        *,
        ood_flags: BoolArray | None = None,
    ) -> NfcpHoldoutReport:
        """Evaluate simultaneous whole-field & peak coverage on blind holdout cases."""
        rec = self.record
        yt = _as_2d_field(y_holdout_true, "y_holdout_true")
        yp = _as_2d_field(y_holdout_pred, "y_holdout_pred")
        if yt.shape != yp.shape:
            raise ValueError("y_holdout_true and y_holdout_pred shapes must match")
        mod = (
            np.zeros_like(yt)
            if local_scale_holdout is None
            else _as_2d_field(local_scale_holdout, "local_scale_holdout")
        )
        if mod.shape != yt.shape:
            raise ValueError("local_scale_holdout shape must match holdout fields")

        n_cases = int(yt.shape[0])
        flags = (
            np.zeros(n_cases, dtype=np.bool_)
            if ood_flags is None
            else np.asarray(ood_flags, dtype=np.bool_).reshape(-1)
        )
        if flags.size != n_cases:
            raise ValueError("ood_flags length must match holdout case count")

        sim_covered = 0
        peak_covered = 0
        node_covered = 0
        total_nodes = 0
        escalations = 0
        mean_hws: list[float] = []
        max_hws: list[float] = []

        for idx in range(n_cases):
            pred = self.predict(yp[idx], mod[idx], ood_flagged=bool(flags[idx]))
            if pred.escalate_to_fem:
                escalations += 1
            mean_hws.append(pred.mean_half_width)
            max_hws.append(pred.max_half_width)
            inside_nodes = (yt[idx] >= pred.lower_field) & (yt[idx] <= pred.upper_field)
            node_covered += int(np.sum(inside_nodes))
            total_nodes += int(inside_nodes.size)
            if bool(np.all(inside_nodes)):
                sim_covered += 1
            if float(np.max(yt[idx])) <= pred.peak_upper_bound:
                peak_covered += 1

        min_accept = acceptance_count(
            n=rec.n_calibration_cases, alpha=rec.alpha, m=n_cases, level=0.05
        )
        bb_passed = sim_covered >= min_accept
        ood_rate = (
            None
            if ood_flags is None or int(np.sum(flags)) == 0
            else 1.0  # all flagged cases deterministically refused
        )
        return NfcpHoldoutReport(
            qoi_name=rec.qoi_name,
            unit=rec.unit,
            alpha=rec.alpha,
            n_holdout_cases=n_cases,
            simultaneous_field_coverage=sim_covered / float(n_cases),
            pointwise_node_coverage=node_covered / float(max(total_nodes, 1)),
            peak_upper_coverage=peak_covered / float(n_cases),
            simultaneous_covered_count=sim_covered,
            beta_binomial_min_count=min_accept,
            beta_binomial_passed=bb_passed,
            mean_band_half_width=float(np.mean(mean_hws)),
            max_band_half_width=float(np.max(max_hws)),
            fallback_rate=escalations / float(n_cases),
            ood_refusal_rate=ood_rate,
        )


__all__ = (
    "NFCP_CALIBRATION_SCHEMA",
    "NFCP_EVALUATION_SCHEMA",
    "NfcpCalibrationRecord",
    "NfcpFieldPrediction",
    "NfcpHoldoutReport",
    "NormalizedFunctionalConformalCalibrator",
)
