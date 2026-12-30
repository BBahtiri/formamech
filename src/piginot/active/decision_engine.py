"""Sequential multi-fidelity challenger and incremental decision engine.

Evaluates a :class:`~piginot.certify.decision_contract.DecisionContract` pool
using pluggable screening and high-fidelity verification oracles under strict
per-tier and wall-clock budgets.

Design invariants:
- Pure stdlib + :mod:`piginot.certify.decision_contract` + RFC 8785 hashing;
  zero imports of ``piginot.fem``, ``skfem``, or ``torch``.
- Candidate pools, sets, and dicts are always keyed by ``candidate_id: str``
  because contract dataclasses wrap mappings in :class:`~types.MappingProxyType`.
- Every emitted :class:`DecisionReport` carries an explicit ASME V&V 10
  numerical-only claim (``experimental_validation_tier="UNVALIDATED"``) and an
  RFC 8785 ``receipt_sha256`` verified by :func:`verify_decision_report`.
- :attr:`SelectionPolicy.UNVERIFIED_SURROGATE` is benchmark-only and refused
  unless :attr:`ChallengerConfig.allow_unverified_policy` is explicitly ``True``.
"""

from __future__ import annotations

import hashlib
import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from types import MappingProxyType
from typing import Any, Final, Protocol

from piginot.certify.decision_contract import (
    DECISION_REPORT_SCHEMA,
    DECISION_SCOPE,
    CandidateSpec,
    DecisionBudget,
    DecisionContract,
    DecisionContractError,
    DecisionObjective,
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
    verify_decision_report,
)
from piginot.contracts.canonical import canonical_json_bytes

_WALL_TOL: Final = 1.0e-12
_SPREAD_TOL: Final = 1.0e-6
_MIN_DENOM: Final = 1.0e-12


class SelectionPolicy(StrEnum):
    """Multi-fidelity candidate selection policy."""

    CHALLENGER_DISAGREEMENT = "challenger_disagreement"
    TOP_K_MODEL = "top_k_model"
    TOP_K_MID_FIDELITY = "top_k_mid_fidelity"
    UCB_CONFORMAL = "ucb_conformal"
    RANDOM = "random"
    UNVERIFIED_SURROGATE = "unverified_surrogate"


def _validate_non_negative_finite(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DecisionContractError(f"{label} must be a number")
    num = float(value)
    if not math.isfinite(num) or num < 0.0:
        raise DecisionContractError(f"{label} must be finite and non-negative")
    return num


def _validate_optional_finite(value: object, label: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DecisionContractError(f"{label} must be a number or None")
    num = float(value)
    if not math.isfinite(num):
        raise DecisionContractError(f"{label} must be finite")
    return num


def _validate_strict_int(value: object, label: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise DecisionContractError(f"{label} must be an integer")
    if value < minimum:
        raise DecisionContractError(f"{label} must be >= {minimum}")
    return value


def _sha256_doc(doc: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json_bytes(doc)).hexdigest()


@dataclass(frozen=True, slots=True)
class ChallengerConfig:
    """Configuration for multi-fidelity challenger selection."""

    mid_fidelity_top_k: int = 10
    challenger_fraction: float = 1.0 / 3.0
    allow_unverified_policy: bool = False

    def __post_init__(self) -> None:
        top_k = _validate_strict_int(
            self.mid_fidelity_top_k, "mid_fidelity_top_k", minimum=1
        )
        frac = _validate_non_negative_finite(
            self.challenger_fraction, "challenger_fraction"
        )
        if frac > 1.0:
            raise DecisionContractError("challenger_fraction must satisfy 0 <= f <= 1")
        if not isinstance(self.allow_unverified_policy, bool):
            raise DecisionContractError("allow_unverified_policy must be a bool")
        object.__setattr__(self, "mid_fidelity_top_k", top_k)
        object.__setattr__(self, "challenger_fraction", frac)


class ScreeningOracle(Protocol):
    """Lower-fidelity screening oracle (model surrogate or mid-fidelity FEM)."""

    @property
    def tier(self) -> FidelityTier: ...

    def evaluate(self, candidate: CandidateSpec) -> FidelityEstimate | None: ...


class VerificationOracle(Protocol):
    """High-fidelity verification oracle."""

    @property
    def tier(self) -> FidelityTier: ...

    def verify(self, candidate: CandidateSpec) -> HighFidelityResult | None: ...


class TableScreeningOracle:
    """In-memory screening oracle backed by a ``candidate_id -> FidelityEstimate`` map."""

    __slots__ = ("default_elapsed_seconds", "estimates", "tier")

    def __init__(
        self,
        tier: FidelityTier,
        estimates: Mapping[str, FidelityEstimate],
        default_elapsed_seconds: float = 0.0,
    ) -> None:
        if tier not in (FidelityTier.MODEL_SURROGATE, FidelityTier.MID_FIDELITY_FEM):
            raise DecisionContractError(
                "TableScreeningOracle tier must be MODEL_SURROGATE or MID_FIDELITY_FEM"
            )
        default_elapsed = _validate_non_negative_finite(
            default_elapsed_seconds, "default_elapsed_seconds"
        )
        self.tier: FidelityTier = tier
        self.estimates: Mapping[str, FidelityEstimate] = MappingProxyType(
            dict(estimates)
        )
        self.default_elapsed_seconds: float = default_elapsed

    def evaluate(self, candidate: CandidateSpec) -> FidelityEstimate | None:
        """Return the stored estimate for ``candidate``, or ``None`` if absent."""
        est = self.estimates.get(candidate.candidate_id)
        if est is None:
            return None
        if est.tier is not self.tier:
            raise DecisionContractError(
                f"estimate for {candidate.candidate_id!r} has tier {est.tier.value!r}, "
                f"expected {self.tier.value!r}"
            )
        if est.elapsed_seconds == 0.0 and self.default_elapsed_seconds > 0.0:
            return replace(est, elapsed_seconds=self.default_elapsed_seconds)
        return est


class TableVerificationOracle:
    """In-memory verification oracle supporting partial incremental batches."""

    __slots__ = ("default_elapsed_seconds", "results", "tier")

    def __init__(
        self,
        results: Mapping[str, HighFidelityResult],
        default_elapsed_seconds: float = 0.0,
    ) -> None:
        default_elapsed = _validate_non_negative_finite(
            default_elapsed_seconds, "default_elapsed_seconds"
        )
        self.tier: FidelityTier = FidelityTier.HIGH_FIDELITY_FEM
        self.results: Mapping[str, HighFidelityResult] = MappingProxyType(dict(results))
        self.default_elapsed_seconds: float = default_elapsed

    def verify(self, candidate: CandidateSpec) -> HighFidelityResult | None:
        """Return the stored high-fidelity result for ``candidate``, or ``None``."""
        res = self.results.get(candidate.candidate_id)
        if res is None:
            return None
        if res.elapsed_seconds == 0.0 and self.default_elapsed_seconds > 0.0:
            return replace(res, elapsed_seconds=self.default_elapsed_seconds)
        return res


@dataclass(frozen=True, slots=True)
class DecisionStep:
    """Single logged evaluation across any fidelity tier."""

    step_index: int
    tier: FidelityTier
    candidate_id: str
    reason: str
    elapsed_seconds: float
    value: float | None = None
    low: float | None = None
    high: float | None = None
    passed: bool | None = None
    converged: bool | None = None

    def __post_init__(self) -> None:
        idx = _validate_strict_int(self.step_index, "step_index", minimum=0)
        if not isinstance(self.tier, FidelityTier):
            raise DecisionContractError("tier must be a FidelityTier")
        if not isinstance(self.candidate_id, str) or not self.candidate_id:
            raise DecisionContractError("candidate_id must be a non-empty string")
        if not isinstance(self.reason, str) or not self.reason:
            raise DecisionContractError("reason must be a non-empty string")
        elapsed = _validate_non_negative_finite(self.elapsed_seconds, "elapsed_seconds")
        val = _validate_optional_finite(self.value, "value")
        lo = _validate_optional_finite(self.low, "low")
        hi = _validate_optional_finite(self.high, "high")
        if self.passed is not None and not isinstance(self.passed, bool):
            raise DecisionContractError("passed must be a bool or None")
        if self.converged is not None and not isinstance(self.converged, bool):
            raise DecisionContractError("converged must be a bool or None")
        object.__setattr__(self, "step_index", idx)
        object.__setattr__(self, "elapsed_seconds", elapsed)
        object.__setattr__(self, "value", val)
        object.__setattr__(self, "low", lo)
        object.__setattr__(self, "high", hi)

    def document(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "step_index": self.step_index,
            "tier": self.tier.value,
            "candidate_id": self.candidate_id,
            "reason": self.reason,
            "elapsed_seconds": self.elapsed_seconds,
            "value": self.value,
            "low": self.low,
            "high": self.high,
            "passed": self.passed,
            "converged": self.converged,
        }

    @classmethod
    def from_document(cls, doc: Mapping[str, Any]) -> DecisionStep:
        """Parse and validate a :class:`DecisionStep` from a JSON mapping."""
        if not isinstance(doc, Mapping):
            raise DecisionContractError("decision step must be an object")
        raw_tier = doc.get("tier")
        if not isinstance(raw_tier, str):
            raise DecisionContractError("step tier must be a string")
        try:
            tier = FidelityTier(raw_tier)
        except ValueError as exc:
            raise DecisionContractError(f"unknown FidelityTier {raw_tier!r}") from exc
        return cls(
            step_index=doc.get("step_index"),  # type: ignore[arg-type]
            tier=tier,
            candidate_id=doc.get("candidate_id"),  # type: ignore[arg-type]
            reason=doc.get("reason"),  # type: ignore[arg-type]
            elapsed_seconds=doc.get("elapsed_seconds"),  # type: ignore[arg-type]
            value=doc.get("value"),
            low=doc.get("low"),
            high=doc.get("high"),
            passed=doc.get("passed"),
            converged=doc.get("converged"),
        )


@dataclass(frozen=True, slots=True)
class BudgetUsage:
    """Cumulative evaluation counts and wall-clock consumption."""

    model_evals: int
    mid_fidelity_solves: int
    high_fidelity_solves: int
    physical_tests: int
    model_seconds: float
    mid_fidelity_seconds: float
    high_fidelity_seconds: float
    total_wall_seconds: float
    stopped_reason: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "model_evals",
            _validate_strict_int(self.model_evals, "model_evals", minimum=0),
        )
        object.__setattr__(
            self,
            "mid_fidelity_solves",
            _validate_strict_int(
                self.mid_fidelity_solves, "mid_fidelity_solves", minimum=0
            ),
        )
        object.__setattr__(
            self,
            "high_fidelity_solves",
            _validate_strict_int(
                self.high_fidelity_solves, "high_fidelity_solves", minimum=0
            ),
        )
        object.__setattr__(
            self,
            "physical_tests",
            _validate_strict_int(self.physical_tests, "physical_tests", minimum=0),
        )
        object.__setattr__(
            self,
            "model_seconds",
            _validate_non_negative_finite(self.model_seconds, "model_seconds"),
        )
        object.__setattr__(
            self,
            "mid_fidelity_seconds",
            _validate_non_negative_finite(
                self.mid_fidelity_seconds, "mid_fidelity_seconds"
            ),
        )
        object.__setattr__(
            self,
            "high_fidelity_seconds",
            _validate_non_negative_finite(
                self.high_fidelity_seconds, "high_fidelity_seconds"
            ),
        )
        object.__setattr__(
            self,
            "total_wall_seconds",
            _validate_non_negative_finite(
                self.total_wall_seconds, "total_wall_seconds"
            ),
        )
        if not isinstance(self.stopped_reason, str) or not self.stopped_reason:
            raise DecisionContractError("stopped_reason must be a non-empty string")

    def document(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "model_evals": self.model_evals,
            "mid_fidelity_solves": self.mid_fidelity_solves,
            "high_fidelity_solves": self.high_fidelity_solves,
            "physical_tests": self.physical_tests,
            "model_seconds": self.model_seconds,
            "mid_fidelity_seconds": self.mid_fidelity_seconds,
            "high_fidelity_seconds": self.high_fidelity_seconds,
            "total_wall_seconds": self.total_wall_seconds,
            "stopped_reason": self.stopped_reason,
        }

    @classmethod
    def from_document(cls, doc: Mapping[str, Any]) -> BudgetUsage:
        """Parse and validate a :class:`BudgetUsage` from a JSON mapping."""
        if not isinstance(doc, Mapping):
            raise DecisionContractError("budget_usage must be an object")
        return cls(
            model_evals=doc.get("model_evals"),  # type: ignore[arg-type]
            mid_fidelity_solves=doc.get("mid_fidelity_solves"),  # type: ignore[arg-type]
            high_fidelity_solves=doc.get("high_fidelity_solves"),  # type: ignore[arg-type]
            physical_tests=doc.get("physical_tests", 0),
            model_seconds=doc.get("model_seconds"),  # type: ignore[arg-type]
            mid_fidelity_seconds=doc.get("mid_fidelity_seconds"),  # type: ignore[arg-type]
            high_fidelity_seconds=doc.get("high_fidelity_seconds"),  # type: ignore[arg-type]
            total_wall_seconds=doc.get("total_wall_seconds"),  # type: ignore[arg-type]
            stopped_reason=doc.get("stopped_reason"),  # type: ignore[arg-type]
        )


@dataclass(frozen=True, slots=True)
class RecommendedVerification:
    """Next candidate recommended for high-fidelity verification."""

    candidate_id: str
    rank: int
    reason: str
    model_rank: int | None = None
    mid_fidelity_rank: int | None = None
    predicted_value: float | None = None
    predicted_low: float | None = None
    predicted_high: float | None = None
    mass_g: float | None = None
    volume_cm3: float | None = None

    def document(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "candidate_id": self.candidate_id,
            "rank": self.rank,
            "reason": self.reason,
            "model_rank": self.model_rank,
            "mid_fidelity_rank": self.mid_fidelity_rank,
            "predicted_value": self.predicted_value,
            "predicted_low": self.predicted_low,
            "predicted_high": self.predicted_high,
            "mass_g": self.mass_g,
            "volume_cm3": self.volume_cm3,
        }


@dataclass(frozen=True, slots=True)
class SelectionAudit:
    """Selection-aware uncertainty accounting across the candidate pool."""

    pool_size: int
    screened_model_count: int
    screened_mid_fidelity_count: int
    verified_high_fidelity_count: int
    unverified_count: int
    band_straddler_count: int
    unverified_outside_band_count: int
    marginal_band_coverage: float | None
    bonferroni_simultaneous_lower_bound: float | None
    disclosure: str

    def document(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "pool_size": self.pool_size,
            "screened_model_count": self.screened_model_count,
            "screened_mid_fidelity_count": self.screened_mid_fidelity_count,
            "verified_high_fidelity_count": self.verified_high_fidelity_count,
            "unverified_count": self.unverified_count,
            "band_straddler_count": self.band_straddler_count,
            "unverified_outside_band_count": self.unverified_outside_band_count,
            "marginal_band_coverage": self.marginal_band_coverage,
            "bonferroni_simultaneous_lower_bound": (
                self.bonferroni_simultaneous_lower_bound
            ),
            "disclosure": self.disclosure,
        }


@dataclass(frozen=True, slots=True)
class DecisionReport:
    """Signed, epistemically scoped outcome of running the decision engine."""

    contract: DecisionContract
    policy: SelectionPolicy
    status: DecisionStatus
    evidence_source: EvidenceSource
    best_verified_id: str | None
    best_verified_value: float | None
    verified_results: Mapping[str, HighFidelityResult]
    model_estimates: Mapping[str, FidelityEstimate]
    mid_estimates: Mapping[str, FidelityEstimate]
    unresolved_alternatives: tuple[UnresolvedAlternative, ...]
    recommended_next_verifications: tuple[RecommendedVerification, ...]
    steps: tuple[DecisionStep, ...]
    budget_usage: BudgetUsage
    selection_audit: SelectionAudit
    notes: tuple[str, ...] = ()
    explanation: str = ""
    unverified_surrogate_pick_id: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "verified_results",
            MappingProxyType(
                {k: self.verified_results[k] for k in sorted(self.verified_results)}
            ),
        )
        object.__setattr__(
            self,
            "model_estimates",
            MappingProxyType(
                {k: self.model_estimates[k] for k in sorted(self.model_estimates)}
            ),
        )
        object.__setattr__(
            self,
            "mid_estimates",
            MappingProxyType(
                {k: self.mid_estimates[k] for k in sorted(self.mid_estimates)}
            ),
        )
        object.__setattr__(
            self, "unresolved_alternatives", tuple(self.unresolved_alternatives)
        )
        object.__setattr__(
            self,
            "recommended_next_verifications",
            tuple(self.recommended_next_verifications),
        )
        object.__setattr__(self, "steps", tuple(self.steps))
        object.__setattr__(self, "notes", tuple(self.notes))

    def _unsigned_document(self) -> dict[str, Any]:
        return {
            "schema": DECISION_REPORT_SCHEMA,
            "contract_sha256": self.contract.contract_sha256,
            "contract": self.contract.signed_document(),
            "policy": self.policy.value,
            "status": self.status.value,
            "evidence_source": self.evidence_source.value,
            "best_verified_id": self.best_verified_id,
            "best_verified_value": self.best_verified_value,
            "unverified_surrogate_pick_id": self.unverified_surrogate_pick_id,
            "verified_results": {
                k: v.document() for k, v in self.verified_results.items()
            },
            "model_estimates": {
                k: v.document() for k, v in self.model_estimates.items()
            },
            "mid_estimates": {k: v.document() for k, v in self.mid_estimates.items()},
            "unresolved_alternatives": [
                u.document() for u in self.unresolved_alternatives
            ],
            "recommended_next_verifications": [
                r.document() for r in self.recommended_next_verifications
            ],
            "steps": [s.document() for s in self.steps],
            "budget_usage": self.budget_usage.document(),
            "selection_audit": self.selection_audit.document(),
            "notes": list(self.notes),
            "explanation": self.explanation,
            "claim": {
                "numerical_only": True,
                "experimental_validation_tier": "UNVALIDATED",
                "scope": DECISION_SCOPE,
                "evidence_source": self.evidence_source.value,
            },
        }

    @property
    def receipt_sha256(self) -> str:
        """RFC 8785 SHA-256 receipt over the report body."""
        return _sha256_doc(self._unsigned_document())

    def document(self) -> dict[str, Any]:
        """Return the signed JSON-serializable report document."""
        unsigned = self._unsigned_document()
        return {**unsigned, "receipt_sha256": _sha256_doc(unsigned)}


class _BudgetTracker:
    __slots__ = (
        "budget",
        "high_fidelity_seconds",
        "high_fidelity_solves",
        "mid_fidelity_seconds",
        "mid_fidelity_solves",
        "model_evals",
        "model_seconds",
        "physical_tests",
        "total_wall_seconds",
    )

    def __init__(self, budget: DecisionBudget, prior: BudgetUsage | None = None):
        self.budget = budget
        self.model_evals = 0 if prior is None else prior.model_evals
        self.mid_fidelity_solves = 0 if prior is None else prior.mid_fidelity_solves
        self.high_fidelity_solves = 0 if prior is None else prior.high_fidelity_solves
        self.physical_tests = 0 if prior is None else prior.physical_tests
        self.model_seconds = 0.0 if prior is None else prior.model_seconds
        self.mid_fidelity_seconds = 0.0 if prior is None else prior.mid_fidelity_seconds
        self.high_fidelity_seconds = (
            0.0 if prior is None else prior.high_fidelity_seconds
        )
        self.total_wall_seconds = 0.0 if prior is None else prior.total_wall_seconds

    def can_afford_wall(self, cost: float, *, reserve_seconds: float = 0.0) -> bool:
        if self.budget.max_wall_seconds is None:
            return True
        return (
            self.total_wall_seconds + cost + reserve_seconds
            <= self.budget.max_wall_seconds + _WALL_TOL
        )

    def charge(self, tier: FidelityTier, elapsed: float) -> None:
        if tier is FidelityTier.MODEL_SURROGATE:
            self.model_evals += 1
            self.model_seconds += elapsed
        elif tier is FidelityTier.MID_FIDELITY_FEM:
            self.mid_fidelity_solves += 1
            self.mid_fidelity_seconds += elapsed
        elif tier is FidelityTier.HIGH_FIDELITY_FEM:
            self.high_fidelity_solves += 1
            self.high_fidelity_seconds += elapsed
        else:
            self.physical_tests += 1
        self.total_wall_seconds += elapsed

    def to_usage(self, stopped_reason: str) -> BudgetUsage:
        return BudgetUsage(
            model_evals=self.model_evals,
            mid_fidelity_solves=self.mid_fidelity_solves,
            high_fidelity_solves=self.high_fidelity_solves,
            physical_tests=self.physical_tests,
            model_seconds=self.model_seconds,
            mid_fidelity_seconds=self.mid_fidelity_seconds,
            high_fidelity_seconds=self.high_fidelity_seconds,
            total_wall_seconds=self.total_wall_seconds,
            stopped_reason=stopped_reason,
        )


def _oracle_default_elapsed(oracle: object | None) -> float:
    if oracle is None:
        return 0.0
    raw = getattr(oracle, "default_elapsed_seconds", 0.0)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return 0.0
    val = float(raw)
    if not math.isfinite(val) or val <= 0.0:
        return 0.0
    return val


def _nominal_cost(
    budget: DecisionBudget,
    tier: FidelityTier,
    oracle: object | None,
) -> float:
    oracle_default = _oracle_default_elapsed(oracle)
    if oracle_default > 0.0:
        return oracle_default
    configured = budget.cost_for(tier)
    return configured if configured is not None else 0.0


def _actual_cost(
    budget: DecisionBudget,
    tier: FidelityTier,
    reported_elapsed: float,
) -> float:
    if reported_elapsed > 0.0:
        return reported_elapsed
    configured = budget.cost_for(tier)
    return configured if configured is not None else 0.0


def _hydrate_prior_report(
    contract: DecisionContract,
    pool_by_id: Mapping[str, CandidateSpec],
    prior_report: Mapping[str, Any] | None,
) -> tuple[
    dict[str, FidelityEstimate],
    dict[str, FidelityEstimate],
    dict[str, HighFidelityResult],
    list[DecisionStep],
    _BudgetTracker,
    list[str],
]:
    if prior_report is None:
        return {}, {}, {}, [], _BudgetTracker(contract.budget), []

    if (
        not isinstance(prior_report, Mapping)
        or prior_report.get("schema") != DECISION_REPORT_SCHEMA
        or prior_report.get("contract_sha256") != contract.contract_sha256
    ):
        return (
            {},
            {},
            {},
            [],
            _BudgetTracker(contract.budget),
            ["ignored_incompatible_prior_report"],
        )

    ok, _ = verify_decision_report(prior_report)
    if not ok:
        return (
            {},
            {},
            {},
            [],
            _BudgetTracker(contract.budget),
            ["ignored_incompatible_prior_report"],
        )

    embedded = prior_report.get("contract")
    if (
        not isinstance(embedded, Mapping)
        or embedded.get("contract_sha256") != contract.contract_sha256
    ):
        return (
            {},
            {},
            {},
            [],
            _BudgetTracker(contract.budget),
            ["ignored_incompatible_prior_report"],
        )

    try:
        raw_model = prior_report.get("model_estimates", {})
        raw_mid = prior_report.get("mid_estimates", {})
        raw_hf = prior_report.get("verified_results", {})
        raw_steps = prior_report.get("steps", [])
        raw_budget = prior_report.get("budget_usage")
        if (
            not isinstance(raw_model, Mapping)
            or not isinstance(raw_mid, Mapping)
            or not isinstance(raw_hf, Mapping)
            or not isinstance(raw_steps, Sequence)
            or isinstance(raw_steps, (str, bytes))
            or not isinstance(raw_budget, Mapping)
        ):
            raise DecisionContractError("malformed prior report sections")

        model_estimates: dict[str, FidelityEstimate] = {}
        for cid, doc in raw_model.items():
            if cid not in pool_by_id:
                continue
            est = FidelityEstimate.from_document(doc)
            if est.candidate_id != cid or est.tier is not FidelityTier.MODEL_SURROGATE:
                raise DecisionContractError("inconsistent prior model estimate")
            model_estimates[cid] = est

        mid_estimates: dict[str, FidelityEstimate] = {}
        for cid, doc in raw_mid.items():
            if cid not in pool_by_id:
                continue
            est = FidelityEstimate.from_document(doc)
            if est.candidate_id != cid or est.tier is not FidelityTier.MID_FIDELITY_FEM:
                raise DecisionContractError("inconsistent prior mid estimate")
            mid_estimates[cid] = est

        verified_results: dict[str, HighFidelityResult] = {}
        for cid, doc in raw_hf.items():
            if cid not in pool_by_id:
                continue
            res = HighFidelityResult.from_document(doc)
            if res.candidate_id != cid:
                raise DecisionContractError("inconsistent prior high-fidelity result")
            verified_results[cid] = res

        steps = [DecisionStep.from_document(s) for s in raw_steps]
        prior_usage = BudgetUsage.from_document(raw_budget)
    except (DecisionContractError, KeyError, TypeError, ValueError):
        return (
            {},
            {},
            {},
            [],
            _BudgetTracker(contract.budget),
            ["ignored_incompatible_prior_report"],
        )

    return (
        model_estimates,
        mid_estimates,
        verified_results,
        steps,
        _BudgetTracker(contract.budget, prior_usage),
        ["hydrated_from_prior_report"],
    )


def _interval_bounds(iv: QoiInterval) -> tuple[float, float]:
    lo = iv.low if iv.low is not None else iv.value
    hi = iv.high if iv.high is not None else iv.value
    return lo, hi


def _screening_score_key(
    contract: DecisionContract,
    cand: CandidateSpec,
    est: FidelityEstimate | None,
    *,
    optimistic: bool = False,
) -> tuple[int, float] | None:
    """Return ``(penalty, neg_score)`` where smaller sorts better, or ``None``."""
    if est is None or not est.trusted:
        return None
    assert contract.objective_sense is not None
    sense = contract.objective_sense

    if contract.objective is DecisionObjective.FIND_BEST:
        iv = est.interval_for(contract.objective_qoi)
        if iv is None:
            return None
        lo, hi = _interval_bounds(iv)
        if optimistic:
            primary = hi if sense is ObjectiveSense.MAXIMIZE else -lo
        else:
            primary = iv.value if sense is ObjectiveSense.MAXIMIZE else -iv.value
        reqs_ok = True
        for req in contract.requirements:
            riv = est.interval_for(req.qoi)
            if riv is None:
                continue
            if optimistic:
                rlo, rhi = _interval_bounds(riv)
                if not req.interval_can_satisfy(rlo, rhi):
                    reqs_ok = False
            elif not req.is_satisfied(riv.value):
                reqs_ok = False
        return (0 if reqs_ok else 1, -primary)

    if contract.objective is DecisionObjective.FIND_ANY_ABOVE_THRESHOLD:
        margins: list[float] = []
        for req in contract.requirements:
            riv = est.interval_for(req.qoi)
            if riv is None:
                continue
            if optimistic:
                rlo, rhi = _interval_bounds(riv)
                margins.append(req.optimistic_margin(rlo, rhi))
            else:
                margins.append(req.signed_margin(riv.value))
        if not margins:
            return None
        return (0, -min(margins))

    size = cand.size_metric(contract.objective_qoi)
    assert size is not None
    return (0, size)


def _req_status(contract: DecisionContract, est: FidelityEstimate | None) -> str:
    """Classify an estimate against contract requirements for lightweight ordering."""
    if est is None:
        return "missing"
    if not est.trusted:
        return "untrusted"
    saw_req = False
    all_point_ok = True
    all_interval_ok = True
    has_bounds = False
    for req in contract.requirements:
        iv = est.interval_for(req.qoi)
        if iv is None:
            continue
        saw_req = True
        if iv.low is not None or iv.high is not None:
            has_bounds = True
        lo, hi = _interval_bounds(iv)
        if not req.is_satisfied(iv.value):
            all_point_ok = False
        if not req.interval_can_satisfy(lo, hi):
            all_interval_ok = False
    if not saw_req:
        return "missing"
    if all_point_ok:
        return "feasible"
    if all_interval_ok and has_bounds:
        return "straddle"
    return "infeasible"


def _ranked_candidates(
    contract: DecisionContract,
    pool_by_id: Mapping[str, CandidateSpec],
    estimates: Mapping[str, FidelityEstimate],
    *,
    optimistic: bool = False,
) -> tuple[list[str], dict[str, tuple[int, float]]]:
    scored: list[tuple[int, float, str]] = []
    score_map: dict[str, tuple[int, float]] = {}
    for cid in sorted(pool_by_id):
        key = _screening_score_key(
            contract, pool_by_id[cid], estimates.get(cid), optimistic=optimistic
        )
        if key is None:
            continue
        score_map[cid] = key
        scored.append((key[0], key[1], cid))
    scored.sort()
    return [cid for _, _, cid in scored], score_map


def _relative_width(contract: DecisionContract, est: FidelityEstimate) -> float | None:
    if contract.objective is DecisionObjective.FIND_BEST:
        iv = est.interval_for(contract.objective_qoi)
        if iv is None or iv.low is None or iv.high is None:
            return None
        return (iv.high - iv.low) / max(abs(iv.value), _MIN_DENOM)
    tightest_margin: float | None = None
    tightest_width: float | None = None
    for req in contract.requirements:
        iv = est.interval_for(req.qoi)
        if iv is None:
            continue
        margin = req.signed_margin(iv.value)
        if tightest_margin is None or margin < tightest_margin:
            tightest_margin = margin
            if iv.low is not None and iv.high is not None:
                tightest_width = (iv.high - iv.low) / max(abs(iv.value), _MIN_DENOM)
            else:
                tightest_width = None
    return tightest_width


def _uncertainty_extra(est: FidelityEstimate) -> float | None:
    raw = est.extra.get("uncertainty_score")
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    val = float(raw)
    if not math.isfinite(val):
        return None
    return val


def _is_straddler(
    contract: DecisionContract,
    est: FidelityEstimate | None,
    best_verified_value: float | None,
) -> bool:
    if est is None or not est.trusted:
        return False
    for req in contract.requirements:
        iv = est.interval_for(req.qoi)
        if iv is None or (iv.low is None and iv.high is None):
            continue
        lo, hi = _interval_bounds(iv)
        if req.interval_can_satisfy(lo, hi) and not req.interval_guarantees(lo, hi):
            return True
    if (
        contract.objective is DecisionObjective.FIND_BEST
        and best_verified_value is not None
    ):
        obj_iv = est.interval_for(contract.objective_qoi)
        if obj_iv is not None and (obj_iv.low is not None or obj_iv.high is not None):
            lo, hi = _interval_bounds(obj_iv)
            if lo <= best_verified_value <= hi and lo < hi:
                return True
    return False


def _lightest_screening_order(
    contract: DecisionContract,
    model_estimates: Mapping[str, FidelityEstimate],
    *,
    point_feasible_first: bool = False,
) -> list[str]:
    if point_feasible_first:
        point_feasible: list[tuple[float, str]] = []
        uncertain: list[tuple[float, str]] = []
        ruled_out: list[tuple[float, str]] = []
        for cand in contract.candidates:
            cid = cand.candidate_id
            size = cand.size_metric(contract.objective_qoi)
            assert size is not None
            status = _req_status(contract, model_estimates.get(cid))
            if status == "feasible":
                point_feasible.append((size, cid))
            elif status == "infeasible":
                ruled_out.append((size, cid))
            else:
                uncertain.append((size, cid))
        point_feasible.sort()
        uncertain.sort()
        ruled_out.sort()
        return (
            [cid for _, cid in point_feasible]
            + [cid for _, cid in uncertain]
            + [cid for _, cid in ruled_out]
        )

    eligible: list[tuple[float, str]] = []
    uncertain_or_missing: list[tuple[float, str]] = []
    ruled_out = []
    for cand in contract.candidates:
        cid = cand.candidate_id
        size = cand.size_metric(contract.objective_qoi)
        assert size is not None
        status = _req_status(contract, model_estimates.get(cid))
        if status in ("feasible", "straddle"):
            eligible.append((size, cid))
        elif status == "infeasible":
            ruled_out.append((size, cid))
        else:
            uncertain_or_missing.append((size, cid))
    eligible.sort()
    uncertain_or_missing.sort()
    ruled_out.sort()
    return (
        [cid for _, cid in eligible]
        + [cid for _, cid in uncertain_or_missing]
        + [cid for _, cid in ruled_out]
    )


def _mid_screening_cap(
    contract: DecisionContract,
    tracker: _BudgetTracker,
    config: ChallengerConfig,
    mid_oracle: ScreeningOracle,
    verify_oracle: VerificationOracle | None,
) -> tuple[int, float]:
    """Return ``(max_new_mid_solves, reserve_wall_seconds)``."""
    budget = contract.budget
    pool_size = len(contract.candidates)
    c_mid = _nominal_cost(budget, FidelityTier.MID_FIDELITY_FEM, mid_oracle)
    c_hf = _nominal_cost(budget, FidelityTier.HIGH_FIDELITY_FEM, verify_oracle)
    rem_hf = max(0, budget.max_high_fidelity_solves - tracker.high_fidelity_solves)

    if budget.max_mid_fidelity_solves is not None:
        cap_new = max(0, budget.max_mid_fidelity_solves - tracker.mid_fidelity_solves)
        reserve = 0.0
        if (
            budget.max_wall_seconds is not None
            and c_hf > 0.0
            and rem_hf > 0
            and tracker.high_fidelity_solves == 0
        ):
            t_rem = max(0.0, budget.max_wall_seconds - tracker.total_wall_seconds)
            if t_rem >= c_hf:
                reserve = c_hf
        return cap_new, reserve

    if budget.max_wall_seconds is not None and c_hf > 0.0:
        t_rem = max(0.0, budget.max_wall_seconds - tracker.total_wall_seconds)
        if t_rem >= 2.0 * c_hf and rem_hf > 0:
            b_reserve = min(rem_hf, max(1, int(math.floor(t_rem / c_hf)) - 1))
        elif t_rem >= c_hf and rem_hf > 0:
            b_reserve = 1
        else:
            b_reserve = 0
        reserve = b_reserve * c_hf
        affordable_mid = (
            int(math.floor(max(0.0, t_rem - reserve) / c_mid))
            if c_mid > 0.0
            else pool_size
        )
        base_cap = min(pool_size, max(config.mid_fidelity_top_k, 3 * max(1, b_reserve)))
        cap_new = max(0, min(base_cap - tracker.mid_fidelity_solves, affordable_mid))
        return cap_new, reserve

    cap_total = min(
        pool_size, max(config.mid_fidelity_top_k, 3 * budget.max_high_fidelity_solves)
    )
    return max(0, cap_total - tracker.mid_fidelity_solves), 0.0


def _build_challenger_queue(
    contract: DecisionContract,
    pool_by_id: Mapping[str, CandidateSpec],
    model_estimates: Mapping[str, FidelityEstimate],
    mid_estimates: Mapping[str, FidelityEstimate],
    config: ChallengerConfig,
    notes: list[str],
) -> list[tuple[str, str]]:
    if contract.objective is DecisionObjective.LIGHTEST_FEASIBLE:
        primary: list[tuple[float, int, str, str]] = []
        fallback: list[tuple[float, str]] = []
        for cand in contract.candidates:
            cid = cand.candidate_id
            size = cand.size_metric(contract.objective_qoi)
            assert size is not None
            model_est = model_estimates.get(cid)
            mid_est = mid_estimates.get(cid)
            model_status = _req_status(contract, model_est)
            mid_status = _req_status(contract, mid_est)
            has_mid = mid_est is not None and mid_status != "missing"
            if (has_mid and mid_status == "infeasible") or (
                not has_mid and model_status == "infeasible"
            ):
                fallback.append((size, cid))
                continue
            if (not has_mid and model_status == "feasible") or (
                mid_status == "feasible" and model_status == "feasible"
            ):
                primary.append((size, 0, cid, "lightest_consensus_feasible"))
            elif mid_status in ("feasible", "straddle") and model_status != "feasible":
                primary.append((size, 1, cid, "lightweight_mid_challenger"))
            elif mid_status == "straddle" or (
                not has_mid and model_status == "straddle"
            ):
                primary.append((size, 2, cid, "lightweight_straddler"))
            else:
                primary.append((size, 3, cid, "untrusted_fallback"))
        primary.sort(key=lambda item: (item[0], item[1], item[2]))
        fallback.sort()
        return [(cid, reason) for _, _, cid, reason in primary] + [
            (cid, "infeasible_fallback") for _, cid in fallback
        ]

    model_ranked, _ = _ranked_candidates(contract, pool_by_id, model_estimates)
    mid_ranked, mid_scores = _ranked_candidates(contract, pool_by_id, mid_estimates)
    b_total = contract.budget.max_high_fidelity_solves
    pool_size = len(contract.candidates)

    if not model_ranked and not mid_ranked:
        return [(cid, "untrusted_fallback") for cid in sorted(pool_by_id)]

    queue: list[tuple[str, str]] = []
    queued: set[str] = set()

    def _enqueue(cid: str, reason: str) -> None:
        if cid not in queued:
            queued.add(cid)
            queue.append((cid, reason))

    if model_ranked and mid_ranked:
        r_model = {cid: idx + 1 for idx, cid in enumerate(model_ranked)}
        r_mid = {cid: idx + 1 for idx, cid in enumerate(mid_ranked)}
        top_mid = mid_ranked[: config.mid_fidelity_top_k]

        def _pick_rank_jump() -> str | None:
            best_cid: str | None = None
            best_key: tuple[int, int, int, float, str] | None = None
            for cid in top_mid:
                if cid in queued:
                    continue
                delta_r = r_model.get(cid, pool_size + 1) - r_mid[cid]
                if delta_r <= 0:
                    continue
                ms = mid_scores[cid]
                key = (-delta_r, r_mid[cid], ms[0], ms[1], cid)
                if best_key is None or key < best_key:
                    best_key = key
                    best_cid = cid
            return best_cid

        mid_cursor = 0

        def _pick_next_mid() -> str | None:
            nonlocal mid_cursor
            while mid_cursor < len(mid_ranked):
                cid = mid_ranked[mid_cursor]
                mid_cursor += 1
                if cid not in queued:
                    return cid
            return None

        if b_total == 1:
            _enqueue(mid_ranked[0], "mid_fidelity_leader")
        elif b_total == 2:
            _enqueue(model_ranked[0], "model_leader")
            if mid_ranked[0] not in queued:
                _enqueue(mid_ranked[0], "mid_fidelity_leader")
            else:
                chall = _pick_rank_jump()
                if chall is not None:
                    _enqueue(chall, "rank_jump_challenger")
                else:
                    nxt = _pick_next_mid()
                    if nxt is not None:
                        _enqueue(nxt, "mid_fidelity_rank_fill")
        else:
            _enqueue(model_ranked[0], "model_leader")
            if mid_ranked[0] not in queued:
                _enqueue(mid_ranked[0], "mid_fidelity_leader")
            n_challengers = (
                0
                if config.challenger_fraction == 0.0
                else max(1, int(round(b_total * config.challenger_fraction)))
            )
            challengers_placed = 0
            tail_idx = 0
            while len(queue) < b_total:
                if tail_idx % 3 == 0 and challengers_placed < n_challengers:
                    chall = _pick_rank_jump()
                    if chall is not None:
                        _enqueue(chall, "rank_jump_challenger")
                        challengers_placed += 1
                        tail_idx += 1
                        continue
                nxt = _pick_next_mid()
                if nxt is None:
                    break
                _enqueue(nxt, "mid_fidelity_rank_fill")
                tail_idx += 1

        for cid in mid_ranked:
            _enqueue(cid, "mid_fidelity_rank_fill")
        for cid in model_ranked:
            _enqueue(cid, "model_rank_fill")
        for cid in sorted(pool_by_id):
            _enqueue(cid, "untrusted_fallback")
        return queue

    # Single screening fidelity fallback (Case 3b).
    if mid_ranked:
        ranked = mid_ranked
        single_est = mid_estimates
        fill_reason = "mid_fidelity_rank_fill"
    else:
        ranked = model_ranked
        single_est = model_estimates
        fill_reason = "model_rank_fill"

    widths = [
        w
        for cid in ranked
        if (w := _relative_width(contract, single_est[cid])) is not None
    ]
    uncertainties = [
        u for cid in ranked if (u := _uncertainty_extra(single_est[cid])) is not None
    ]
    has_width_spread = len(widths) >= 2 and (
        max(widths) - min(widths)
    ) > _SPREAD_TOL * max(abs(min(widths)), _MIN_DENOM)
    has_uncert_spread = len(set(uncertainties)) >= 2

    if (
        b_total >= 3
        and (has_width_spread or has_uncert_spread)
        and config.challenger_fraction > 0.0
    ):
        leader_id = ranked[0]
        leader_iv = single_est[leader_id].interval_for(contract.objective_qoi)
        leader_val = leader_iv.value if leader_iv is not None else None
        top_ranked = ranked[: config.mid_fidelity_top_k]
        _, opt_scores = _ranked_candidates(
            contract, pool_by_id, single_est, optimistic=True
        )
        n_challengers = max(1, int(round(b_total * config.challenger_fraction)))

        def _pick_uncertainty_challenger() -> str | None:
            best_cid: str | None = None
            best_key: tuple[int, float, int, float, str] | None = None
            for cid in top_ranked:
                if cid in queued:
                    continue
                est = single_est[cid]
                straddle = _is_straddler(contract, est, leader_val)
                uncert = _uncertainty_extra(est)
                width = _relative_width(contract, est)
                spread_score = uncert if uncert is not None else (width or 0.0)
                oscore = opt_scores.get(cid, (1, math.inf))
                key = (0 if straddle else 1, -spread_score, oscore[0], oscore[1], cid)
                if best_key is None or key < best_key:
                    best_key = key
                    best_cid = cid
            return best_cid

        _enqueue(ranked[0], fill_reason)
        cursor = 1
        challengers_placed = 0
        tail_idx = 0
        while len(queue) < b_total:
            if tail_idx % 3 == 0 and challengers_placed < n_challengers:
                chall = _pick_uncertainty_challenger()
                if chall is not None:
                    _enqueue(chall, "uncertainty_challenger")
                    challengers_placed += 1
                    tail_idx += 1
                    continue
            while cursor < len(ranked) and ranked[cursor] in queued:
                cursor += 1
            if cursor >= len(ranked):
                break
            _enqueue(ranked[cursor], fill_reason)
            cursor += 1
            tail_idx += 1
    else:
        if (
            b_total >= 3
            and len(ranked) >= 2
            and widths
            and not (has_width_spread or has_uncert_spread)
        ):
            notes.append("uniform_band_no_disagreement_signal")

    for cid in ranked:
        _enqueue(cid, fill_reason)
    for cid in sorted(pool_by_id):
        _enqueue(cid, "untrusted_fallback")
    return queue


def _build_queue_for_policy(
    contract: DecisionContract,
    pool_by_id: Mapping[str, CandidateSpec],
    policy: SelectionPolicy,
    model_estimates: Mapping[str, FidelityEstimate],
    mid_estimates: Mapping[str, FidelityEstimate],
    config: ChallengerConfig,
    seed: int,
    notes: list[str],
) -> list[tuple[str, str]]:
    if policy is SelectionPolicy.CHALLENGER_DISAGREEMENT:
        return _build_challenger_queue(
            contract, pool_by_id, model_estimates, mid_estimates, config, notes
        )

    if policy is SelectionPolicy.RANDOM:
        ids = [c.candidate_id for c in contract.candidates]
        random.Random(seed).shuffle(ids)
        return [(cid, "random_sample") for cid in ids]

    if policy is SelectionPolicy.TOP_K_MID_FIDELITY:
        if contract.objective is DecisionObjective.LIGHTEST_FEASIBLE:
            return [
                (cid, "mid_lightest_rank")
                for cid in _lightest_screening_order(
                    contract, mid_estimates, point_feasible_first=True
                )
            ]
        ranked, _ = _ranked_candidates(contract, pool_by_id, mid_estimates)
        queued = set(ranked)
        return [(cid, "mid_fidelity_rank_fill") for cid in ranked] + [
            (cid, "untrusted_fallback")
            for cid in sorted(pool_by_id)
            if cid not in queued
        ]

    if policy is SelectionPolicy.UCB_CONFORMAL:
        if contract.objective is DecisionObjective.LIGHTEST_FEASIBLE:
            return [
                (cid, "ucb_lightest_rank")
                for cid in _lightest_screening_order(contract, model_estimates)
            ]
        ranked, _ = _ranked_candidates(
            contract, pool_by_id, model_estimates, optimistic=True
        )
        queued = set(ranked)
        return [(cid, "ucb_conformal_rank") for cid in ranked] + [
            (cid, "untrusted_fallback")
            for cid in sorted(pool_by_id)
            if cid not in queued
        ]

    # TOP_K_MODEL and UNVERIFIED_SURROGATE share model ranking order.
    if contract.objective is DecisionObjective.LIGHTEST_FEASIBLE:
        return [
            (cid, "model_lightest_rank")
            for cid in _lightest_screening_order(
                contract, model_estimates, point_feasible_first=True
            )
        ]
    ranked, _ = _ranked_candidates(contract, pool_by_id, model_estimates)
    queued = set(ranked)
    return [(cid, "model_rank_fill") for cid in ranked] + [
        (cid, "untrusted_fallback") for cid in sorted(pool_by_id) if cid not in queued
    ]


def _aggregate_evidence_source(
    verified_results: Mapping[str, HighFidelityResult],
) -> EvidenceSource:
    if not verified_results:
        return EvidenceSource.NONE
    sources = {res.evidence_source for res in verified_results.values()}
    if sources == {EvidenceSource.WORKSPACE_RECEIPTS}:
        return EvidenceSource.WORKSPACE_RECEIPTS
    if sources == {EvidenceSource.EXTERNAL_TABLE}:
        return EvidenceSource.EXTERNAL_TABLE
    return EvidenceSource.MIXED


def _build_selection_audit(
    contract: DecisionContract,
    model_estimates: Mapping[str, FidelityEstimate],
    mid_estimates: Mapping[str, FidelityEstimate],
    verified_results: Mapping[str, HighFidelityResult],
    judgment: StatusJudgment,
) -> SelectionAudit:
    pool_size = len(contract.candidates)
    verified_count = len(judgment.verified_feasible_ids) + len(
        judgment.verified_infeasible_ids
    )
    unverified_count = pool_size - verified_count

    straddler_count = 0
    for cand in contract.candidates:
        cid = cand.candidate_id
        if cid in verified_results:
            continue
        est = model_estimates.get(cid) or mid_estimates.get(cid)
        if _is_straddler(contract, est, judgment.best_verified_value):
            straddler_count += 1

    relevant_qois: list[str] = [contract.objective_qoi]
    assert contract.screened_qoi is not None
    if contract.screened_qoi not in relevant_qois:
        relevant_qois.append(contract.screened_qoi)
    for req in contract.requirements:
        if req.qoi not in relevant_qois:
            relevant_qois.append(req.qoi)

    coverages: list[float] = []
    for est in model_estimates.values():
        if not est.trusted:
            continue
        for qoi in relevant_qois:
            iv = est.interval_for(qoi)
            if iv is not None and iv.marginal_coverage is not None:
                coverages.append(iv.marginal_coverage)

    marginal_cov = min(coverages) if coverages else None
    bonferroni = (
        None
        if marginal_cov is None
        else max(0.0, 1.0 - unverified_count * (1.0 - marginal_cov))
    )
    if marginal_cov is not None and bonferroni is not None:
        disclosure = (
            "Marginal prediction bands are pointwise, not simultaneous post-selection "
            "guarantees (see Jin & Ren, JRSS B, 2025). With marginal coverage "
            f"{marginal_cov:.4g} across {unverified_count} unverified candidate(s), "
            f"the naive Bonferroni simultaneous lower bound is {bonferroni:.4g}; "
            "marginal bands never resolve a decision on their own."
        )
    else:
        disclosure = (
            "Lower-fidelity estimates and marginal prediction bands do not provide "
            "simultaneous post-selection coverage over the unverified pool "
            "(see Jin & Ren, JRSS B, 2025); only converged verification or trusted "
            "certified bounds resolve a decision."
        )

    return SelectionAudit(
        pool_size=pool_size,
        screened_model_count=len(model_estimates),
        screened_mid_fidelity_count=len(mid_estimates),
        verified_high_fidelity_count=verified_count,
        unverified_count=unverified_count,
        band_straddler_count=straddler_count,
        unverified_outside_band_count=judgment.unverified_outside_band_count,
        marginal_band_coverage=marginal_cov,
        bonferroni_simultaneous_lower_bound=bonferroni,
        disclosure=disclosure,
    )


def _build_recommendations(
    contract: DecisionContract,
    pool_by_id: Mapping[str, CandidateSpec],
    queue: Sequence[tuple[str, str]],
    model_estimates: Mapping[str, FidelityEstimate],
    mid_estimates: Mapping[str, FidelityEstimate],
    verified_results: Mapping[str, HighFidelityResult],
    judgment: StatusJudgment,
    remaining_hf_budget: int,
) -> tuple[RecommendedVerification, ...]:
    if judgment.status is not DecisionStatus.UNRESOLVED or remaining_hf_budget <= 0:
        return ()

    assert contract.screened_qoi is not None
    model_ranked, _ = _ranked_candidates(contract, pool_by_id, model_estimates)
    mid_ranked, _ = _ranked_candidates(contract, pool_by_id, mid_estimates)
    r_model = {cid: idx + 1 for idx, cid in enumerate(model_ranked)}
    r_mid = {cid: idx + 1 for idx, cid in enumerate(mid_ranked)}

    recs: list[RecommendedVerification] = []
    for cid, reason in queue:
        if cid in verified_results:
            continue
        cand = pool_by_id[cid]
        if (
            contract.objective is DecisionObjective.LIGHTEST_FEASIBLE
            and judgment.best_verified_value is not None
        ):
            size = cand.size_metric(contract.objective_qoi)
            if size is not None and size >= judgment.best_verified_value:
                continue
        est = mid_estimates.get(cid) or model_estimates.get(cid)
        iv = est.interval_for(contract.screened_qoi) if est is not None else None
        recs.append(
            RecommendedVerification(
                candidate_id=cid,
                rank=len(recs) + 1,
                reason=reason,
                model_rank=r_model.get(cid),
                mid_fidelity_rank=r_mid.get(cid),
                predicted_value=iv.value if iv is not None else None,
                predicted_low=iv.low if iv is not None else None,
                predicted_high=iv.high if iv is not None else None,
                mass_g=cand.mass_g,
                volume_cm3=cand.volume_cm3,
            )
        )
        if len(recs) >= remaining_hf_budget:
            break
    return tuple(recs)


_DEFAULT_CHALLENGER_CONFIG: Final = ChallengerConfig()


def run_decision_engine(
    contract: DecisionContract,
    *,
    policy: SelectionPolicy = SelectionPolicy.CHALLENGER_DISAGREEMENT,
    model_oracle: ScreeningOracle | None = None,
    mid_oracle: ScreeningOracle | None = None,
    verify_oracle: VerificationOracle | None = None,
    prior_report: Mapping[str, Any] | None = None,
    config: ChallengerConfig = _DEFAULT_CHALLENGER_CONFIG,
    seed: int = 0,
) -> DecisionReport:
    """Run the sequential multi-fidelity decision engine on ``contract``."""
    if not isinstance(contract, DecisionContract):
        raise DecisionContractError("contract must be a DecisionContract")
    if not isinstance(policy, SelectionPolicy):
        raise DecisionContractError("policy must be a SelectionPolicy")
    if not isinstance(config, ChallengerConfig):
        raise DecisionContractError("config must be a ChallengerConfig")
    if (
        policy is SelectionPolicy.UNVERIFIED_SURROGATE
        and not config.allow_unverified_policy
    ):
        raise DecisionContractError(
            "unverified_surrogate is benchmark-only; set "
            "ChallengerConfig(allow_unverified_policy=True) to enable it explicitly"
        )
    if (
        model_oracle is not None
        and model_oracle.tier is not FidelityTier.MODEL_SURROGATE
    ):
        raise DecisionContractError(
            f"model_oracle.tier must be MODEL_SURROGATE, got {model_oracle.tier.value!r}"
        )
    if mid_oracle is not None and mid_oracle.tier is not FidelityTier.MID_FIDELITY_FEM:
        raise DecisionContractError(
            f"mid_oracle.tier must be MID_FIDELITY_FEM, got {mid_oracle.tier.value!r}"
        )
    if (
        verify_oracle is not None
        and verify_oracle.tier is not FidelityTier.HIGH_FIDELITY_FEM
    ):
        raise DecisionContractError(
            f"verify_oracle.tier must be HIGH_FIDELITY_FEM, got {verify_oracle.tier.value!r}"
        )

    assert contract.screened_qoi is not None
    pool_by_id = contract.candidate_map()
    budget = contract.budget
    (
        model_estimates,
        mid_estimates,
        verified_results,
        steps,
        tracker,
        notes,
    ) = _hydrate_prior_report(contract, pool_by_id, prior_report)

    c_model = _nominal_cost(budget, FidelityTier.MODEL_SURROGATE, model_oracle)
    c_mid = _nominal_cost(budget, FidelityTier.MID_FIDELITY_FEM, mid_oracle)
    c_hf = _nominal_cost(budget, FidelityTier.HIGH_FIDELITY_FEM, verify_oracle)
    stopped_reason = ""

    # Stage 1: Model surrogate screening.
    uses_model = policy in (
        SelectionPolicy.CHALLENGER_DISAGREEMENT,
        SelectionPolicy.TOP_K_MODEL,
        SelectionPolicy.UCB_CONFORMAL,
        SelectionPolicy.UNVERIFIED_SURROGATE,
    )
    if uses_model and model_oracle is not None:
        reserve_for_hf = 0.0
        if (
            policy is not SelectionPolicy.UNVERIFIED_SURROGATE
            and budget.max_wall_seconds is not None
            and c_hf > 0.0
            and tracker.high_fidelity_solves == 0
            and budget.max_wall_seconds >= c_hf + c_model
        ):
            reserve_for_hf = c_hf
        for cand in contract.candidates:
            cid = cand.candidate_id
            if cid in model_estimates:
                continue
            if (
                budget.max_screening_evals is not None
                and tracker.model_evals >= budget.max_screening_evals
            ):
                break
            if not tracker.can_afford_wall(c_model, reserve_seconds=reserve_for_hf):
                if reserve_for_hf == 0.0:
                    stopped_reason = "wall_time_budget_exhausted"
                break
            est = model_oracle.evaluate(cand)
            if est is None:
                continue
            if est.candidate_id != cid or est.tier is not FidelityTier.MODEL_SURROGATE:
                raise DecisionContractError(
                    f"model_oracle returned mismatched estimate for {cid!r}"
                )
            elapsed = _actual_cost(
                budget, FidelityTier.MODEL_SURROGATE, est.elapsed_seconds
            )
            model_estimates[cid] = est
            tracker.charge(FidelityTier.MODEL_SURROGATE, elapsed)
            iv = est.interval_for(contract.screened_qoi)
            steps.append(
                DecisionStep(
                    step_index=len(steps),
                    tier=FidelityTier.MODEL_SURROGATE,
                    candidate_id=cid,
                    reason="model_screen",
                    elapsed_seconds=elapsed,
                    value=iv.value if iv is not None else None,
                    low=iv.low if iv is not None else None,
                    high=iv.high if iv is not None else None,
                )
            )

    # Stage 2: Mid-fidelity screening.
    uses_mid = policy in (
        SelectionPolicy.CHALLENGER_DISAGREEMENT,
        SelectionPolicy.TOP_K_MID_FIDELITY,
    )
    if uses_mid and mid_oracle is not None:
        cap_new, reserve_wall = _mid_screening_cap(
            contract, tracker, config, mid_oracle, verify_oracle
        )
        if contract.objective is DecisionObjective.LIGHTEST_FEASIBLE:
            mid_order = _lightest_screening_order(contract, model_estimates)
        else:
            model_ranked, _ = _ranked_candidates(contract, pool_by_id, model_estimates)
            seen_mid_order = set(model_ranked)
            untrusted_screened = [
                cid for cid in sorted(model_estimates) if cid not in seen_mid_order
            ]
            seen_mid_order.update(untrusted_screened)
            unscreened = [
                c.candidate_id
                for c in contract.candidates
                if c.candidate_id not in seen_mid_order
            ]
            mid_order = model_ranked + untrusted_screened + unscreened

        mid_done = 0
        for cid in mid_order:
            if mid_done >= cap_new:
                break
            if cid in mid_estimates:
                continue
            if not tracker.can_afford_wall(c_mid, reserve_seconds=reserve_wall):
                if reserve_wall == 0.0 and not stopped_reason:
                    stopped_reason = "wall_time_budget_exhausted"
                break
            est = mid_oracle.evaluate(pool_by_id[cid])
            if est is None:
                continue
            if est.candidate_id != cid or est.tier is not FidelityTier.MID_FIDELITY_FEM:
                raise DecisionContractError(
                    f"mid_oracle returned mismatched estimate for {cid!r}"
                )
            elapsed = _actual_cost(
                budget, FidelityTier.MID_FIDELITY_FEM, est.elapsed_seconds
            )
            mid_estimates[cid] = est
            tracker.charge(FidelityTier.MID_FIDELITY_FEM, elapsed)
            mid_done += 1
            iv = est.interval_for(contract.screened_qoi)
            steps.append(
                DecisionStep(
                    step_index=len(steps),
                    tier=FidelityTier.MID_FIDELITY_FEM,
                    candidate_id=cid,
                    reason="mid_fidelity_screen",
                    elapsed_seconds=elapsed,
                    value=iv.value if iv is not None else None,
                    low=iv.low if iv is not None else None,
                    high=iv.high if iv is not None else None,
                )
            )

    queue = _build_queue_for_policy(
        contract,
        pool_by_id,
        policy,
        model_estimates,
        mid_estimates,
        config,
        seed,
        notes,
    )

    judgment = judge_decision_status(
        contract, verified_results, model_estimates, mid_estimates
    )
    unverified_pick_id: str | None = None

    # Stage 3: High-fidelity verification loop (skipped for UNVERIFIED_SURROGATE).
    if policy is SelectionPolicy.UNVERIFIED_SURROGATE:
        unverified_pick_id = queue[0][0] if queue else None
        if unverified_pick_id is not None:
            notes.append(f"unverified_surrogate_pick:{unverified_pick_id}")
        stopped_reason = "unverified_surrogate_benchmark_only"
    else:

        def _record_hf(cid: str, res: HighFidelityResult, reason: str) -> None:
            nonlocal judgment
            if res.candidate_id != cid:
                raise DecisionContractError(
                    f"verify_oracle returned result for {res.candidate_id!r}, "
                    f"expected {cid!r}"
                )
            elapsed = _actual_cost(
                budget, FidelityTier.HIGH_FIDELITY_FEM, res.elapsed_seconds
            )
            verified_results[cid] = res
            tracker.charge(FidelityTier.HIGH_FIDELITY_FEM, elapsed)
            cand = pool_by_id[cid]
            feasible, _ = check_candidate_feasibility(contract, cand, res)
            obj_val = res.qoi_values.get(contract.objective_qoi)
            if obj_val is None:
                obj_val = cand.size_metric(contract.objective_qoi)
            steps.append(
                DecisionStep(
                    step_index=len(steps),
                    tier=FidelityTier.HIGH_FIDELITY_FEM,
                    candidate_id=cid,
                    reason=reason,
                    elapsed_seconds=elapsed,
                    value=obj_val,
                    passed=feasible,
                    converged=res.converged,
                )
            )
            judgment = judge_decision_status(
                contract, verified_results, model_estimates, mid_estimates
            )

        # Upgrade hydrated non-workspace (or non-converged) entries when a verified
        # workspace receipt is supplied, without double-counting HF solve slots.
        if isinstance(verify_oracle, TableVerificationOracle):
            upgraded = False
            for cid in sorted(verify_oracle.results):
                if cid not in pool_by_id or cid not in verified_results:
                    continue
                existing = verified_results[cid]
                if (
                    existing.evidence_source is EvidenceSource.WORKSPACE_RECEIPTS
                    and existing.converged
                ):
                    continue
                fresh = verify_oracle.verify(pool_by_id[cid])
                if (
                    fresh is None
                    or fresh.evidence_source is not EvidenceSource.WORKSPACE_RECEIPTS
                ):
                    continue
                if fresh.candidate_id != cid:
                    raise DecisionContractError(
                        f"verify_oracle returned result for {fresh.candidate_id!r}, "
                        f"expected {cid!r}"
                    )
                cand = pool_by_id[cid]
                verified_results[cid] = fresh
                feasible, _ = check_candidate_feasibility(contract, cand, fresh)
                obj_val = fresh.qoi_values.get(contract.objective_qoi)
                if obj_val is None:
                    obj_val = cand.size_metric(contract.objective_qoi)
                steps.append(
                    DecisionStep(
                        step_index=len(steps),
                        tier=FidelityTier.HIGH_FIDELITY_FEM,
                        candidate_id=cid,
                        reason="upgraded_to_workspace_receipt",
                        elapsed_seconds=_actual_cost(
                            budget,
                            FidelityTier.HIGH_FIDELITY_FEM,
                            fresh.elapsed_seconds,
                        ),
                        value=obj_val,
                        passed=feasible,
                        converged=fresh.converged,
                    )
                )
                upgraded = True
            if upgraded:
                judgment = judge_decision_status(
                    contract, verified_results, model_estimates, mid_estimates
                )

        stage3_stop = ""
        for cid, reason in queue:
            if cid in verified_results:
                continue
            if (
                contract.objective is DecisionObjective.LIGHTEST_FEASIBLE
                and judgment.best_verified_value is not None
            ):
                cand_size = pool_by_id[cid].size_metric(contract.objective_qoi)
                if cand_size is not None and cand_size >= judgment.best_verified_value:
                    continue
            if judgment.status is DecisionStatus.RESOLVED:
                stage3_stop = "resolved"
                break
            if judgment.status is DecisionStatus.INFEASIBLE:
                stage3_stop = "infeasible"
                break
            if tracker.high_fidelity_solves >= budget.max_high_fidelity_solves:
                stage3_stop = "high_fidelity_budget_exhausted"
                break
            if not tracker.can_afford_wall(c_hf):
                stage3_stop = "wall_time_budget_exhausted"
                break
            if verify_oracle is None:
                stage3_stop = "advisory_no_verification_oracle"
                break
            res = verify_oracle.verify(pool_by_id[cid])
            if res is None:
                stage3_stop = "partial_verification_oracle_exhausted"
                break
            _record_hf(cid, res, reason)

        # Ingest out-of-order caller-provided results in TableVerificationOracle.
        if stage3_stop == "partial_verification_oracle_exhausted" and isinstance(
            verify_oracle, TableVerificationOracle
        ):
            ordered_extra = [
                cid
                for cid, _ in queue
                if cid in verify_oracle.results and cid not in verified_results
            ]
            seen_extra = set(ordered_extra)
            for cid in sorted(verify_oracle.results):
                if (
                    cid in pool_by_id
                    and cid not in verified_results
                    and cid not in seen_extra
                ):
                    ordered_extra.append(cid)
            for cid in ordered_extra:
                if (
                    contract.objective is DecisionObjective.LIGHTEST_FEASIBLE
                    and judgment.best_verified_value is not None
                ):
                    cand_size = pool_by_id[cid].size_metric(contract.objective_qoi)
                    if (
                        cand_size is not None
                        and cand_size >= judgment.best_verified_value
                    ):
                        continue
                if judgment.status is DecisionStatus.RESOLVED:
                    stage3_stop = "resolved"
                    break
                if judgment.status is DecisionStatus.INFEASIBLE:
                    stage3_stop = "infeasible"
                    break
                if tracker.high_fidelity_solves >= budget.max_high_fidelity_solves:
                    stage3_stop = "high_fidelity_budget_exhausted"
                    break
                if not tracker.can_afford_wall(c_hf):
                    stage3_stop = "wall_time_budget_exhausted"
                    break
                res = verify_oracle.verify(pool_by_id[cid])
                if res is not None:
                    _record_hf(cid, res, "caller_provided_verification")

        if judgment.status is DecisionStatus.RESOLVED:
            stopped_reason = "resolved"
        elif judgment.status is DecisionStatus.INFEASIBLE:
            stopped_reason = "infeasible"
        elif tracker.high_fidelity_solves >= budget.max_high_fidelity_solves:
            stopped_reason = "high_fidelity_budget_exhausted"
        elif stage3_stop:
            stopped_reason = stage3_stop
        else:
            stopped_reason = "pool_exhausted"

    if stopped_reason == "wall_time_budget_exhausted":
        remaining_hf = 0
    else:
        remaining_hf = max(
            0, budget.max_high_fidelity_solves - tracker.high_fidelity_solves
        )
        if (
            policy is not SelectionPolicy.UNVERIFIED_SURROGATE
            and budget.max_wall_seconds is not None
            and c_hf > 0.0
        ):
            affordable_hf = int(
                math.floor(
                    (
                        max(0.0, budget.max_wall_seconds - tracker.total_wall_seconds)
                        + _WALL_TOL
                    )
                    / c_hf
                )
            )
            remaining_hf = min(remaining_hf, affordable_hf)
    recommendations = _build_recommendations(
        contract,
        pool_by_id,
        queue,
        model_estimates,
        mid_estimates,
        verified_results,
        judgment,
        remaining_hf,
    )
    audit = _build_selection_audit(
        contract, model_estimates, mid_estimates, verified_results, judgment
    )
    usage = tracker.to_usage(stopped_reason)
    evidence_source = _aggregate_evidence_source(verified_results)

    return DecisionReport(
        contract=contract,
        policy=policy,
        status=judgment.status,
        evidence_source=evidence_source,
        best_verified_id=judgment.best_verified_id,
        best_verified_value=judgment.best_verified_value,
        verified_results=verified_results,
        model_estimates=model_estimates,
        mid_estimates=mid_estimates,
        unresolved_alternatives=judgment.unresolved_alternatives,
        recommended_next_verifications=recommendations,
        steps=tuple(steps),
        budget_usage=usage,
        selection_audit=audit,
        notes=tuple(notes),
        explanation=judgment.explanation,
        unverified_surrogate_pick_id=unverified_pick_id,
    )


__all__ = [
    "BudgetUsage",
    "ChallengerConfig",
    "DecisionReport",
    "DecisionStep",
    "RecommendedVerification",
    "ScreeningOracle",
    "SelectionAudit",
    "SelectionPolicy",
    "TableScreeningOracle",
    "TableVerificationOracle",
    "VerificationOracle",
    "run_decision_engine",
]
