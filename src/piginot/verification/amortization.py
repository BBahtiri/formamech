"""Amortized break-even query analysis for surrogate-vs-FEM cost disclosure."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum

from piginot.verification.latency import speedup


@dataclass(frozen=True, slots=True)
class AmortizationSummary:
    """Amortized break-even cost accounting for a surrogate campaign.

    Computes ``N* = (T_train + N_cal * T_FEM) / ((1 - r_f) * T_FEM - T_infer)``,
    where ``r_f`` is the fraction of queries whose checked answer is refused and
    re-solved with FEM (each such query pays the prediction and the solve). When
    legacy artifacts did not record ``training_wall_seconds``,
    ``break_even_queries`` stays ``None`` and
    ``calibration_only_break_even_queries`` reports the exact lower bound from
    calibration FEM solves alone. When the fallback rate eats the whole saving,
    ``breaks_even`` is ``False`` and both counts are ``None``: the surrogate never
    pays off at that rate.
    """

    calibration_cases: int
    fem_seconds: float
    inference_seconds: float
    training_wall_seconds: float | None
    calibration_only_break_even_queries: float | None
    break_even_queries: float | None
    online_speedup: float
    threads: int = 1
    precision: str = "float64"
    device: str = "cpu"
    dof_count: int | None = None
    fem_fallback_rate: float = 0.0
    breaks_even: bool = True

    @property
    def seconds_saved_per_query(self) -> float:
        """Expected wall time one served query saves against a FEM solve."""
        return (
            1.0 - self.fem_fallback_rate
        ) * self.fem_seconds - self.inference_seconds

    def document(self) -> dict[str, object]:
        return {
            "calibration_cases": self.calibration_cases,
            "fem_seconds": self.fem_seconds,
            "inference_seconds": self.inference_seconds,
            "training_wall_seconds": self.training_wall_seconds,
            "calibration_only_break_even_queries": (
                self.calibration_only_break_even_queries
            ),
            "break_even_queries": self.break_even_queries,
            "online_speedup": self.online_speedup,
            "threads": self.threads,
            "precision": self.precision,
            "device": self.device,
            "dof_count": self.dof_count,
            "fem_fallback_rate": self.fem_fallback_rate,
            "seconds_saved_per_query": self.seconds_saved_per_query,
            "breaks_even": self.breaks_even,
        }


def amortized_break_even_queries(
    *,
    training_wall_seconds: float | None,
    calibration_cases: int,
    fem_seconds: float,
    inference_seconds: float,
    threads: int = 1,
    precision: str = "float64",
    device: str = "cpu",
    dof_count: int | None = None,
    fem_fallback_rate: float = 0.0,
) -> AmortizationSummary:
    """Compute amortized break-even query count ``N*`` with explicit hardware context.

    ``fem_fallback_rate`` is the measured fraction of queries the checked
    surrogate sends back to FEM (for example the PI-CP holdout escalation rate).
    Leaving it at ``0`` assumes every prediction is served, which overstates the
    saving whenever the verification funnel refuses some.
    """

    if isinstance(calibration_cases, bool) or not isinstance(calibration_cases, int):
        raise TypeError("calibration_cases must be an integer")
    if calibration_cases < 0:
        raise ValueError("calibration_cases must be non-negative")
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise ValueError("threads must be a positive integer")
    if dof_count is not None and (
        isinstance(dof_count, bool) or not isinstance(dof_count, int) or dof_count < 1
    ):
        raise ValueError("dof_count must be a positive integer when provided")
    for label, value in (
        ("fem_seconds", fem_seconds),
        ("inference_seconds", inference_seconds),
    ):
        if isinstance(value, bool) or not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{label} must be finite and positive")
    if fem_seconds - inference_seconds <= 0.0:
        raise ValueError(
            "fem_seconds must strictly exceed inference_seconds to achieve break-even"
        )
    rate = _check_prob("fem_fallback_rate", fem_fallback_rate)
    delta = (1.0 - rate) * fem_seconds - inference_seconds
    if training_wall_seconds is not None and (
        isinstance(training_wall_seconds, bool)
        or not math.isfinite(training_wall_seconds)
        or training_wall_seconds < 0.0
    ):
        raise ValueError("training_wall_seconds must be finite and non-negative")

    breaks_even = delta > 0.0
    cal_only = (calibration_cases * fem_seconds) / delta if breaks_even else None
    full_n_star = (
        None
        if training_wall_seconds is None or not breaks_even
        else (training_wall_seconds + calibration_cases * fem_seconds) / delta
    )
    return AmortizationSummary(
        calibration_cases=calibration_cases,
        fem_seconds=float(fem_seconds),
        inference_seconds=float(inference_seconds),
        training_wall_seconds=(
            None if training_wall_seconds is None else float(training_wall_seconds)
        ),
        calibration_only_break_even_queries=None
        if cal_only is None
        else float(cal_only),
        break_even_queries=None if full_n_star is None else float(full_n_star),
        online_speedup=speedup(fem_seconds, inference_seconds),
        threads=threads,
        precision=precision,
        device=device,
        dof_count=dof_count,
        fem_fallback_rate=rate,
        breaks_even=breaks_even,
    )


class RevisionKind(StrEnum):
    """What changed since the surrogate was last trained or calibrated."""

    NONE = "none"
    PARAMETER_SHIFT = "parameter_shift"
    BOUNDARY_OPERATOR_CHANGE = "boundary_operator_change"
    GEOMETRY_CHANGE = "geometry_change"


class ReuseOption(StrEnum):
    """Ways to answer the remaining queries after a revision."""

    SERVE = "serve"
    TEST_TIME_LORA = "test_time_lora"
    RETRAIN = "retrain"
    FEM_ONLY = "fem_only"


# Fail-closed tie-break order: exact FEM wins any tie, then the cheapest reuse path.
_TIE_ORDER: tuple[ReuseOption, ...] = (
    ReuseOption.FEM_ONLY,
    ReuseOption.SERVE,
    ReuseOption.TEST_TIME_LORA,
    ReuseOption.RETRAIN,
)


def _check_nonneg(label: str, value: float) -> float:
    if isinstance(value, bool) or not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{label} must be finite and non-negative")
    return float(value)


def _check_prob(label: str, value: float) -> float:
    if isinstance(value, bool) or not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{label} must lie in [0, 1]")
    return float(value)


@dataclass(frozen=True, slots=True)
class ReuseCosts:
    """Measured wall-clock costs (seconds) of each reuse path for one surrogate.

    ``recalibration_cases`` is the number of fresh FEM solves needed to
    recalibrate conformal bounds after an adapt or a retrain. A revision of
    kind ``NONE`` needs no recalibration and serving stays admissible.
    ``lora_rollback_probability`` is the observed fraction of Tier 1.5 LoRA runs
    that rolled back; a rollback costs the LoRA time and then one FEM solve.
    ``fem_fallback_rate`` is the observed fraction of served predictions whose
    check refuses them, so they are re-solved with FEM; each costs the prediction
    and one FEM solve.
    """

    fem_seconds: float
    inference_seconds: float
    lora_adapt_seconds: float
    retrain_seconds: float
    recalibration_cases: int = 0
    lora_rollback_probability: float = 0.0
    fem_fallback_rate: float = 0.0

    def __post_init__(self) -> None:
        for label in ("fem_seconds", "inference_seconds"):
            value = getattr(self, label)
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{label} must be finite and positive")
        _check_nonneg("lora_adapt_seconds", self.lora_adapt_seconds)
        _check_nonneg("retrain_seconds", self.retrain_seconds)
        _check_prob("lora_rollback_probability", self.lora_rollback_probability)
        _check_prob("fem_fallback_rate", self.fem_fallback_rate)
        if (
            isinstance(self.recalibration_cases, bool)
            or not isinstance(self.recalibration_cases, int)
            or self.recalibration_cases < 0
        ):
            raise ValueError("recalibration_cases must be a non-negative integer")

    def document(self) -> dict[str, object]:
        return {
            "fem_seconds": self.fem_seconds,
            "inference_seconds": self.inference_seconds,
            "lora_adapt_seconds": self.lora_adapt_seconds,
            "retrain_seconds": self.retrain_seconds,
            "recalibration_cases": self.recalibration_cases,
            "lora_rollback_probability": self.lora_rollback_probability,
            "fem_fallback_rate": self.fem_fallback_rate,
        }


@dataclass(frozen=True, slots=True)
class ReuseDecision:
    """Cheapest admissible way to answer ``expected_queries`` after a revision."""

    option: ReuseOption
    revision: RevisionKind
    expected_queries: float
    option_seconds: dict[str, float]
    break_even_queries: dict[str, float | None]
    costs: ReuseCosts
    reason: str = field(default="")

    @property
    def adapt_allowed(self) -> bool:
        return self.option in (ReuseOption.TEST_TIME_LORA, ReuseOption.RETRAIN)

    def document(self) -> dict[str, object]:
        return {
            "schema": "formamech.reuse-decision-v1",
            "option": self.option.value,
            "revision": self.revision.value,
            "expected_queries": self.expected_queries,
            "option_seconds": dict(self.option_seconds),
            "break_even_queries": dict(self.break_even_queries),
            "costs": self.costs.document(),
            "reason": self.reason,
        }


def _break_even(upfront: float, saving_per_query: float) -> float | None:
    if saving_per_query <= 0.0:
        return None
    return upfront / saving_per_query


def reuse_decision(
    costs: ReuseCosts,
    *,
    revision: RevisionKind,
    expected_queries: float,
) -> ReuseDecision:
    """Pick the cheapest of serve, test-time LoRA, retrain, or FEM for a revision.

    Total cost per option for ``Q`` expected queries:

    * ``SERVE`` (only when ``revision`` is ``NONE``): ``Q * (T_infer + r_f * T_FEM)``.
    * ``TEST_TIME_LORA``: per query ``T_lora + T_infer + p_rb * T_FEM
      + (1 - p_rb) * r_f * T_FEM`` (a rollback falls back to FEM, and an adapted
      answer its check refuses does too) plus ``N_cal * T_FEM`` once.
    * ``RETRAIN``: ``T_retrain + N_cal * T_FEM + Q * (T_infer + r_f * T_FEM)``.
    * ``FEM_ONLY``: ``Q * T_FEM``.

    ``r_f`` is ``costs.fem_fallback_rate``.

    Ties resolve to ``FEM_ONLY`` first (fail-closed). ``break_even_queries`` holds
    the query count above which each reuse path beats FEM, or ``None`` if never.
    """

    if not isinstance(revision, RevisionKind):
        raise TypeError("revision must be a RevisionKind")
    q = _check_nonneg("expected_queries", expected_queries)
    t_fem = costs.fem_seconds
    t_inf = costs.inference_seconds
    recal = costs.recalibration_cases * t_fem
    p_rb = costs.lora_rollback_probability
    fallback = costs.fem_fallback_rate * t_fem
    served_per_query = t_inf + fallback
    lora_per_query = (
        costs.lora_adapt_seconds + t_inf + p_rb * t_fem + (1.0 - p_rb) * fallback
    )

    totals: dict[ReuseOption, float] = {
        ReuseOption.FEM_ONLY: q * t_fem,
        ReuseOption.TEST_TIME_LORA: recal + q * lora_per_query,
        ReuseOption.RETRAIN: costs.retrain_seconds + recal + q * served_per_query,
    }
    breakeven: dict[str, float | None] = {
        ReuseOption.TEST_TIME_LORA.value: _break_even(recal, t_fem - lora_per_query),
        ReuseOption.RETRAIN.value: _break_even(
            costs.retrain_seconds + recal, t_fem - served_per_query
        ),
    }
    if revision is RevisionKind.NONE:
        totals[ReuseOption.SERVE] = q * served_per_query
        breakeven[ReuseOption.SERVE.value] = _break_even(0.0, t_fem - served_per_query)

    best = min(
        totals,
        key=lambda opt: (totals[opt], _TIE_ORDER.index(opt)),
    )
    reason = (
        f"{best.value} is cheapest for {q:g} expected queries "
        f"({totals[best]:.6g} s vs FEM {totals[ReuseOption.FEM_ONLY]:.6g} s)"
    )
    return ReuseDecision(
        option=best,
        revision=revision,
        expected_queries=q,
        option_seconds={opt.value: float(v) for opt, v in sorted(totals.items())},
        break_even_queries=breakeven,
        costs=costs,
        reason=reason,
    )


__all__ = (
    "AmortizationSummary",
    "ReuseCosts",
    "ReuseDecision",
    "ReuseOption",
    "RevisionKind",
    "amortized_break_even_queries",
    "reuse_decision",
)
