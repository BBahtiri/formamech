"""Decision-driven active digital twin experiment planning.

Ranks candidate measurement actions (new sensor placements, support
inspections, or taking no further evidence) by expected value of sample
information (EVSI) under an asymmetric Bayes decision loss, alongside
expected hypothesis mutual information and parameter information gain.

All epistemic checks are fail-closed: when ``reconstruct()`` refuses the
current observation due to held-out misfit or an elastic-regime breach
(yield stress or small-strain limit), no action ranking is produced and
``"no_further_evidence"`` is blocked. When ``reconstruct()`` refuses only
because the observation is under-determined, planning proceeds so the next
separating measurement can be requested.
"""

from __future__ import annotations

import csv
import hashlib
import hmac
import io
import json
import math
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Final, Literal, TypeGuard

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree  # type: ignore[import-untyped]

from piginot.contracts.canonical import canonical_json_bytes
from piginot.contracts.errors import ContractValidationError
from piginot.fem.backend_3d import face_node_indices_3d
from piginot.identify.contracts import (
    ObservationError,
    SensorKind,
    SensorObservation,
    SensorReading,
)
from piginot.identify.response import (
    LinearPartModel,
    PointLocator,
    SensorOperator,
    build_sensor_operator,
    von_mises_from_voigt,
)
from piginot.identify.sensor_twin import (
    Hypothesis,
    TwinSettings,
    _Fit,
    _fit,
    _noise,
    _surface_candidates,
    combined_response,
    hypothesis_design,
    learned_rows,
    model_error_fractions,
    reading_scale,
    reconstruct,
)
from piginot.identify.sensors import (
    MAX_READINGS,
    MAX_SENSOR_FILE_BYTES,
    displacement_scale_to_mm,
    read_sensor_file,
    strain_scale_to_one,
)

FloatArray = NDArray[np.float64]
DecisionLabel = Literal["PASS", "FAIL", "UNRESOLVED"]
FullDecisionLabel = Literal["PASS", "FAIL", "UNRESOLVED", "REFUSED"]
ActionKind = Literal["sensor_placement", "support_inspection", "no_further_evidence"]
RecommendedActionKind = Literal[
    "sensor_placement", "support_inspection", "no_further_evidence", "refused"
]
PolicyMode = Literal["decision_voi", "information_gain"]

ACTIVE_TWIN_REQUEST_SCHEMA: Final[str] = "formamech.active-twin-request-v1"
ACTIVE_TWIN_REQUEST_FILENAME: Final[str] = "identification/active_twin_request.json"
MAX_CANDIDATE_ACTIONS: Final[int] = 64
ACTIVE_TWIN_SCOPE: Final[str] = (
    "Decision-driven experimental design over linear-elastic FEM sensor-twin "
    "hypotheses (small strain, elastic regime, stated supports and material). "
    "Expected decision-risk reduction and information gain are computed from "
    "the Gaussian posterior predictive distribution of the tested hypotheses "
    "only. A recommendation to take no further evidence holds only within the "
    "candidate hypothesis set and stated loss model; unmodelled supports, "
    "yielding, contact, or sensor placement errors remain outside scope. "
    "Numerical inference only; not an experimental validation."
)

_ACTION_ID_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}\Z")
_ACTIVE_WEIGHT_THRESHOLD: Final[float] = 1.0e-4
_POST_SKIP_WEIGHT_THRESHOLD: Final[float] = 1.0e-3
_MAX_FULL_NODES: Final[int] = 4000
_TOP_NODES_PER_COLUMN: Final[int] = 256
_ZERO_INFO_RATIO_TOL: Final[float] = 1.0e-18
_DEFAULT_STRAIN_SIGMA: Final[float] = 1.0e-5
_DEFAULT_DISP_SIGMA: Final[float] = 1.0e-2
_LENGTH_TO_MM: Final[dict[str, float]] = {
    "mm": 1.0,
    "cm": 10.0,
    "m": 1000.0,
    "in": 25.4,
}
_REQUIRED_REPORT_KEYS: Final[frozenset[str]] = frozenset(
    {
        "schema",
        "policy_sha256",
        "current_decision",
        "current_pass_probability",
        "current_bayes_risk",
        "twin_verdict",
        "refusal_reasons",
        "recommended_action_id",
        "recommended_action_kind",
        "recommendation_summary",
        "competing_explanations",
        "ranked_actions",
        "requirement",
        "policy",
        "warnings",
        "claim",
        "receipt_sha256",
    }
)
_VALID_DECISIONS: Final[frozenset[str]] = frozenset(
    {"PASS", "FAIL", "UNRESOLVED", "REFUSED"}
)
_VALID_RECOMMENDED_KINDS: Final[frozenset[str]] = frozenset(
    {"sensor_placement", "support_inspection", "no_further_evidence", "refused"}
)
_HEX64_CHARS: Final[frozenset[str]] = frozenset("0123456789abcdef")


def _is_hex64(value: object) -> TypeGuard[str]:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(ch in _HEX64_CHARS for ch in value)
    )


def _safe_digest_eq(expected_hex: str, candidate: str) -> bool:
    try:
        return hmac.compare_digest(
            expected_hex.encode("ascii"), candidate.encode("utf-8")
        )
    except UnicodeEncodeError:
        return False


def _require_finite_float(
    value: object, name: str, *, positive: bool = False, non_negative: bool = False
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ObservationError(f"{name} must be a finite number")
    out = float(value)
    if not math.isfinite(out):
        raise ObservationError(f"{name} must be a finite number")
    if positive and out <= 0.0:
        raise ObservationError(f"{name} must be strictly positive")
    if non_negative and out < 0.0:
        raise ObservationError(f"{name} must be non-negative")
    return out


def _require_int_in_range(
    value: object, name: str, *, minimum: int, maximum: int | None = None
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ObservationError(f"{name} must be an integer")
    if value < minimum:
        raise ObservationError(f"{name} must be >= {minimum}")
    if maximum is not None and value > maximum:
        raise ObservationError(f"{name} must be <= {maximum}")
    return value


def _sha256_canonical(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def _safe_cholesky(matrix: FloatArray) -> FloatArray:
    sym = 0.5 * (matrix + matrix.T)
    n = sym.shape[0]
    try:
        return np.asarray(np.linalg.cholesky(sym), dtype=np.float64)
    except np.linalg.LinAlgError:
        diag_scale = float(np.max(np.abs(np.diag(sym)))) if n > 0 else 1.0
        jitter = max(diag_scale, 1.0) * 1.0e-12
        for _ in range(12):
            try:
                return np.asarray(
                    np.linalg.cholesky(sym + jitter * np.eye(n)), dtype=np.float64
                )
            except np.linalg.LinAlgError:
                jitter *= 10.0
        eigvals, eigvecs = np.linalg.eigh(sym)
        eigvals = np.maximum(eigvals, 0.0)
        return np.asarray(eigvecs * np.sqrt(eigvals)[None, :], dtype=np.float64)


def _entropy(weights: FloatArray) -> float:
    pos = weights[weights > 0.0]
    if pos.size == 0:
        return 0.0
    return float(-np.sum(pos * np.log(pos)))


def _canonical_unit_direction(vec: FloatArray, fallback: FloatArray) -> FloatArray:
    norm = float(np.linalg.norm(vec))
    d = vec / norm if norm >= 1.0e-30 else fallback
    d_norm = float(np.linalg.norm(d))
    if d_norm < 1.0e-30:
        d = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        d = d / d_norm
    nz = d[np.abs(d) > 1.0e-9]
    return np.asarray(-d if nz.size and nz[0] < 0.0 else d, dtype=np.float64)


def _default_sensor_sigma(
    kind: SensorKind,
    cfg: TwinSettings,
    obs: SensorObservation,
    noise_sigma: FloatArray,
) -> float:
    if kind == "strain" and cfg.noise_sigma_strain is not None:
        return float(cfg.noise_sigma_strain)
    if kind == "displacement" and cfg.noise_sigma_mm is not None:
        return float(cfg.noise_sigma_mm)
    obs_sig = [
        float(noise_sigma[i])
        for i, r in enumerate(obs.readings)
        if r.kind == kind and math.isfinite(float(noise_sigma[i]))
    ]
    if obs_sig:
        return float(np.median(obs_sig))
    return _DEFAULT_STRAIN_SIGMA if kind == "strain" else _DEFAULT_DISP_SIGMA


def _largest_remainder_counts(weights: FloatArray, total: int) -> NDArray[np.intp]:
    exact = weights * total
    counts = np.floor(exact).astype(np.intp)
    remainder = total - int(np.sum(counts))
    if remainder > 0:
        frac = exact - counts
        order = sorted(
            range(int(weights.size)),
            key=lambda i: (-float(frac[i]), -float(weights[i]), i),
        )
        for idx in order[:remainder]:
            counts[idx] += 1
    return counts


@dataclass(frozen=True, slots=True)
class TwinDecisionRequirement:
    """Acceptance limits used to evaluate pass probability for decision planning."""

    allowable_von_mises_mpa: float
    safety_factor_target: float = 1.5
    max_displacement_mm_limit: float | None = None

    def __post_init__(self) -> None:
        allowable = _require_finite_float(
            self.allowable_von_mises_mpa, "allowable_von_mises_mpa", positive=True
        )
        sf_target = _require_finite_float(
            self.safety_factor_target, "safety_factor_target", positive=True
        )
        if sf_target < 1.0:
            raise ObservationError("safety_factor_target must be >= 1.0")
        disp_limit: float | None = None
        if self.max_displacement_mm_limit is not None:
            disp_limit = _require_finite_float(
                self.max_displacement_mm_limit,
                "max_displacement_mm_limit",
                positive=True,
            )
        object.__setattr__(self, "allowable_von_mises_mpa", allowable)
        object.__setattr__(self, "safety_factor_target", sf_target)
        object.__setattr__(self, "max_displacement_mm_limit", disp_limit)

    @property
    def stress_limit_mpa(self) -> float:
        return self.allowable_von_mises_mpa / self.safety_factor_target

    def document(self) -> dict[str, Any]:
        return {
            "allowable_von_mises_mpa": self.allowable_von_mises_mpa,
            "safety_factor_target": self.safety_factor_target,
            "stress_limit_mpa": self.stress_limit_mpa,
            "max_displacement_mm_limit": self.max_displacement_mm_limit,
        }


@dataclass(frozen=True, slots=True)
class ExperimentPolicy:
    """Loss matrix, selection mode, and Monte Carlo settings for experiment planning."""

    mode: PolicyMode = "decision_voi"
    false_pass_cost: float = 15.0
    false_fail_cost: float = 5.0
    unresolved_cost: float = 2.0
    min_net_benefit: float = 0.0
    min_info_gain_per_cost: float = 0.0
    mc_outer_samples: int = 96
    stress_draws_per_hypothesis: int = 128
    seed: int = 0

    def __post_init__(self) -> None:
        if self.mode not in ("decision_voi", "information_gain"):
            raise ObservationError("mode must be 'decision_voi' or 'information_gain'")
        c_fp = _require_finite_float(
            self.false_pass_cost, "false_pass_cost", positive=True
        )
        c_ff = _require_finite_float(
            self.false_fail_cost, "false_fail_cost", positive=True
        )
        c_u = _require_finite_float(
            self.unresolved_cost, "unresolved_cost", positive=True
        )
        crossing = (c_fp * c_ff) / (c_fp + c_ff)
        if not (c_u < crossing):
            raise ObservationError(
                "unresolved_cost must be strictly less than "
                "(false_pass_cost * false_fail_cost) / "
                f"(false_pass_cost + false_fail_cost) = {crossing:.6g} so the "
                "UNRESOLVED Bayes region is non-empty"
            )
        min_net = _require_finite_float(
            self.min_net_benefit, "min_net_benefit", non_negative=True
        )
        min_ig = _require_finite_float(
            self.min_info_gain_per_cost, "min_info_gain_per_cost", non_negative=True
        )
        mc_outer = _require_int_in_range(
            self.mc_outer_samples, "mc_outer_samples", minimum=16, maximum=1000
        )
        stress_draws = _require_int_in_range(
            self.stress_draws_per_hypothesis,
            "stress_draws_per_hypothesis",
            minimum=32,
            maximum=2000,
        )
        seed = _require_int_in_range(self.seed, "seed", minimum=0)
        object.__setattr__(self, "false_pass_cost", c_fp)
        object.__setattr__(self, "false_fail_cost", c_ff)
        object.__setattr__(self, "unresolved_cost", c_u)
        object.__setattr__(self, "min_net_benefit", min_net)
        object.__setattr__(self, "min_info_gain_per_cost", min_ig)
        object.__setattr__(self, "mc_outer_samples", mc_outer)
        object.__setattr__(self, "stress_draws_per_hypothesis", stress_draws)
        object.__setattr__(self, "seed", seed)

    def document(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "false_pass_cost": self.false_pass_cost,
            "false_fail_cost": self.false_fail_cost,
            "unresolved_cost": self.unresolved_cost,
            "min_net_benefit": self.min_net_benefit,
            "min_info_gain_per_cost": self.min_info_gain_per_cost,
            "mc_outer_samples": self.mc_outer_samples,
            "stress_draws_per_hypothesis": self.stress_draws_per_hypothesis,
            "seed": self.seed,
        }

    @property
    def policy_sha256(self) -> str:
        return _sha256_canonical(self.document())


@dataclass(frozen=True, slots=True)
class CandidateMeasurementAction:
    """One candidate evidence-gathering action or the zero-cost stop action."""

    action_id: str
    kind: ActionKind
    label: str
    cost: float
    sensor: SensorReading | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.action_id, str) or not _ACTION_ID_RE.match(
            self.action_id
        ):
            raise ObservationError(
                f"invalid action_id {self.action_id!r}; must match "
                r"^[a-z0-9][a-z0-9_-]{0,47}\Z"
            )
        if self.kind not in (
            "sensor_placement",
            "support_inspection",
            "no_further_evidence",
        ):
            raise ObservationError(f"invalid action kind {self.kind!r}")
        if not isinstance(self.label, str) or not self.label.strip():
            raise ObservationError(f"action {self.action_id!r} needs a non-empty label")
        cost = _require_finite_float(self.cost, f"action {self.action_id!r} cost")
        if self.kind == "no_further_evidence":
            if cost != 0.0:
                raise ObservationError(
                    "a 'no_further_evidence' action must have cost == 0.0"
                )
        elif cost <= 0.0:
            raise ObservationError(
                f"action {self.action_id!r} of kind {self.kind!r} must have cost > 0.0"
            )
        if self.kind == "sensor_placement":
            if not isinstance(self.sensor, SensorReading):
                raise ObservationError(
                    f"action {self.action_id!r} of kind 'sensor_placement' "
                    "requires a SensorReading"
                )
        elif self.sensor is not None:
            raise ObservationError(
                f"action {self.action_id!r} of kind {self.kind!r} must not carry a sensor"
            )
        object.__setattr__(self, "cost", cost)
        object.__setattr__(self, "metadata", dict(self.metadata))


@dataclass(frozen=True, slots=True)
class HypothesisDecisionSummary:
    """Decision-relevant posterior summary for one tested twin hypothesis."""

    hypothesis_id: str
    label: str
    support_index: int
    clamped_faces: tuple[str, ...]
    load_faces: tuple[str, ...]
    parametrization: str
    posterior_weight: float
    log_evidence: float
    peak_von_mises_mean_mpa: float
    peak_von_mises_p95_mpa: float
    safety_factor_mean: float
    safety_factor_p05: float
    max_displacement_mean_mm: float
    pass_probability: float
    implied_decision: DecisionLabel

    def document(self) -> dict[str, Any]:
        return {
            "hypothesis_id": self.hypothesis_id,
            "label": self.label,
            "support_index": self.support_index,
            "clamped_faces": list(self.clamped_faces),
            "load_faces": list(self.load_faces),
            "parametrization": self.parametrization,
            "posterior_weight": self.posterior_weight,
            "log_evidence": self.log_evidence,
            "peak_von_mises_mean_mpa": self.peak_von_mises_mean_mpa,
            "peak_von_mises_p95_mpa": self.peak_von_mises_p95_mpa,
            "safety_factor_mean": self.safety_factor_mean,
            "safety_factor_p05": self.safety_factor_p05,
            "max_displacement_mean_mm": self.max_displacement_mean_mm,
            "pass_probability": self.pass_probability,
            "implied_decision": self.implied_decision,
        }


@dataclass(frozen=True, slots=True)
class ActionEvaluation:
    """Value-of-information and information-gain metrics for one candidate action."""

    action_id: str
    kind: str
    label: str
    cost: float
    current_bayes_risk: float
    expected_posterior_risk: float
    evsi: float
    net_decision_value: float
    evsi_per_cost: float | None
    expected_hypothesis_mi_nats: float
    expected_parameter_ig_nats: float
    total_info_gain_nats: float
    info_gain_per_cost: float | None
    expected_resolved_probability: float
    sensor_spec: Mapping[str, Any] | None = None

    def document(self) -> dict[str, Any]:
        return {
            "action_id": self.action_id,
            "kind": self.kind,
            "label": self.label,
            "cost": self.cost,
            "current_bayes_risk": self.current_bayes_risk,
            "expected_posterior_risk": self.expected_posterior_risk,
            "evsi": self.evsi,
            "net_decision_value": self.net_decision_value,
            "evsi_per_cost": self.evsi_per_cost,
            "expected_hypothesis_mi_nats": self.expected_hypothesis_mi_nats,
            "expected_parameter_ig_nats": self.expected_parameter_ig_nats,
            "total_info_gain_nats": self.total_info_gain_nats,
            "info_gain_per_cost": self.info_gain_per_cost,
            "expected_resolved_probability": self.expected_resolved_probability,
            "sensor_spec": None if self.sensor_spec is None else dict(self.sensor_spec),
        }


@dataclass(frozen=True, slots=True)
class ActiveTwinRequestReport:
    """Signed report recommending the next measurement or stopping criterion."""

    schema: str
    policy_sha256: str
    current_decision: FullDecisionLabel
    current_pass_probability: float | None
    current_bayes_risk: float | None
    twin_verdict: str
    refusal_reasons: tuple[str, ...]
    recommended_action_id: str
    recommended_action_kind: RecommendedActionKind
    recommendation_summary: str
    competing_explanations: tuple[HypothesisDecisionSummary, ...]
    ranked_actions: tuple[ActionEvaluation, ...]
    requirement: Mapping[str, Any]
    policy: Mapping[str, Any]
    warnings: tuple[str, ...]
    claim: Mapping[str, Any]
    receipt_sha256: str

    def document(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "policy_sha256": self.policy_sha256,
            "current_decision": self.current_decision,
            "current_pass_probability": self.current_pass_probability,
            "current_bayes_risk": self.current_bayes_risk,
            "twin_verdict": self.twin_verdict,
            "refusal_reasons": list(self.refusal_reasons),
            "recommended_action_id": self.recommended_action_id,
            "recommended_action_kind": self.recommended_action_kind,
            "recommendation_summary": self.recommendation_summary,
            "competing_explanations": [
                h.document() for h in self.competing_explanations
            ],
            "ranked_actions": [a.document() for a in self.ranked_actions],
            "requirement": dict(self.requirement),
            "policy": dict(self.policy),
            "warnings": list(self.warnings),
            "claim": dict(self.claim),
            "receipt_sha256": self.receipt_sha256,
        }


def bayes_decision(
    pass_prob: float, policy: ExperimentPolicy
) -> tuple[DecisionLabel, float]:
    """Return ``(decision, bayes_risk)`` with conservative exact-tie breaking."""
    p = min(1.0, max(0.0, float(pass_prob)))
    r_pass = (1.0 - p) * policy.false_pass_cost
    r_fail = p * policy.false_fail_cost
    r_unres = policy.unresolved_cost
    min_risk = min(r_unres, r_fail, r_pass)
    tol = 1.0e-12 * max(1.0, min_risk)
    if r_unres <= min_risk + tol:
        return "UNRESOLVED", float(r_unres)
    if r_fail <= min_risk + tol:
        return "FAIL", float(r_fail)
    return "PASS", float(r_pass)


def _scale_for_unit(kind: SensorKind, unit: str) -> float:
    return (
        strain_scale_to_one(unit)
        if kind == "strain"
        else displacement_scale_to_mm(unit)
    )


def _parse_json_candidate_item(item: object, index: int) -> SensorReading:
    if not isinstance(item, Mapping):
        raise ObservationError(f"candidate sensor {index} must be a JSON object")
    raw_id = item.get("sensor_id")
    if raw_id is None:
        raw_id = item.get("id")
    sensor_id = str(raw_id or "")
    kind_raw = str(item.get("kind", "")).strip().lower()
    if kind_raw not in ("strain", "displacement"):
        raise ObservationError(
            f"candidate sensor {index}: kind must be 'strain' or 'displacement'"
        )
    kind: SensorKind = "strain" if kind_raw == "strain" else "displacement"
    unit = str(item.get("unit") or "").strip()
    scale = _scale_for_unit(kind, unit) if unit else 1.0

    pos: tuple[float, float, float]
    if "position_mm" in item and item["position_mm"] is not None:
        raw_pos = item["position_mm"]
        if not isinstance(raw_pos, Sequence) or isinstance(raw_pos, (str, bytes)):
            raise ObservationError(
                f"candidate sensor {index}: position_mm must be a 3-element list"
            )
        if len(raw_pos) != 3:
            raise ObservationError(
                f"candidate sensor {index}: position_mm must have 3 elements"
            )
        pos = (
            _require_finite_float(raw_pos[0], f"candidate {index} x"),
            _require_finite_float(raw_pos[1], f"candidate {index} y"),
            _require_finite_float(raw_pos[2], f"candidate {index} z"),
        )
    else:
        pos_unit = next(
            (
                u
                for u in _LENGTH_TO_MM
                if all(f"{a}_{u}" in item for a in ("x", "y", "z"))
            ),
            None,
        )
        if pos_unit is not None:
            ps = _LENGTH_TO_MM[pos_unit]
            pos = (
                _require_finite_float(item[f"x_{pos_unit}"], f"candidate {index} x")
                * ps,
                _require_finite_float(item[f"y_{pos_unit}"], f"candidate {index} y")
                * ps,
                _require_finite_float(item[f"z_{pos_unit}"], f"candidate {index} z")
                * ps,
            )
        elif all(a in item for a in ("x", "y", "z")):
            pos = (
                _require_finite_float(item["x"], f"candidate {index} x"),
                _require_finite_float(item["y"], f"candidate {index} y"),
                _require_finite_float(item["z"], f"candidate {index} z"),
            )
        else:
            raise ObservationError(
                f"candidate sensor {index}: provide position_mm or x_mm/y_mm/z_mm"
            )

    direction: tuple[float, float, float]
    if "direction" in item and item["direction"] is not None:
        raw_dir = item["direction"]
        if not isinstance(raw_dir, Sequence) or isinstance(raw_dir, (str, bytes)):
            raise ObservationError(
                f"candidate sensor {index}: direction must be a 3-element list"
            )
        if len(raw_dir) != 3:
            raise ObservationError(
                f"candidate sensor {index}: direction must have 3 elements"
            )
        direction = (
            _require_finite_float(raw_dir[0], f"candidate {index} dx"),
            _require_finite_float(raw_dir[1], f"candidate {index} dy"),
            _require_finite_float(raw_dir[2], f"candidate {index} dz"),
        )
    elif all(k in item for k in ("dx", "dy", "dz")):
        direction = (
            _require_finite_float(item["dx"], f"candidate {index} dx"),
            _require_finite_float(item["dy"], f"candidate {index} dy"),
            _require_finite_float(item["dz"], f"candidate {index} dz"),
        )
    else:
        raise ObservationError(
            f"candidate sensor {index}: provide direction or dx/dy/dz"
        )

    raw_val = item.get("value")
    val = (
        0.0
        if raw_val is None
        else _require_finite_float(raw_val, f"candidate {index} value") * scale
    )
    raw_sigma = item.get("sigma")
    sigma = (
        None
        if raw_sigma is None
        else abs(_require_finite_float(raw_sigma, f"candidate {index} sigma")) * scale
    )
    raw_gage = item.get("gage_length_mm")
    gage = (
        0.0
        if raw_gage is None or kind == "displacement"
        else _require_finite_float(
            raw_gage, f"candidate {index} gage_length_mm", non_negative=True
        )
    )
    group = str(item.get("group") or "")
    return SensorReading(
        sensor_id=sensor_id,
        kind=kind,
        position_mm=pos,
        direction=direction,
        value=val,
        sigma=sigma,
        gage_length_mm=gage,
        group=group,
    )


def _parse_value_free_csv(text: str) -> list[SensorReading]:
    lines = [
        ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")
    ]
    if not lines:
        raise ObservationError("the candidate sensor file has no rows")
    reader = csv.DictReader(io.StringIO("\n".join(lines)))
    header = [h.strip().lower() for h in (reader.fieldnames or [])]
    rows: list[dict[str, str]] = []
    for raw in reader:
        rows.append(
            {str(k).strip().lower(): (v or "").strip() for k, v in raw.items() if k}
        )
        if len(rows) > MAX_READINGS:
            raise ObservationError(
                f"more than {MAX_READINGS} rows in the candidate sensor file"
            )
    if not rows:
        raise ObservationError("the candidate sensor file has a header but no rows")

    pos_cols: tuple[str, str, str] | None = None
    pos_scale = 1.0
    for unit, scale in _LENGTH_TO_MM.items():
        cols = (f"x_{unit}", f"y_{unit}", f"z_{unit}")
        if all(c in header for c in cols):
            pos_cols, pos_scale = cols, scale
            break
    if pos_cols is None and all(c in header for c in ("x", "y", "z")):
        pos_cols, pos_scale = ("x", "y", "z"), 1.0
    if pos_cols is None:
        raise ObservationError(
            "the candidate sensor file needs position columns x_mm, y_mm, z_mm "
            "(or x_m, x_cm, x_in, or x, y, z)"
        )

    id_col = "sensor_id" if "sensor_id" in header else "id"
    missing = [c for c in (id_col, "kind", "dx", "dy", "dz") if c not in header]
    if missing:
        raise ObservationError(
            f"candidate sensor table is missing column(s): {', '.join(missing)}"
        )

    def _csv_float(row: Mapping[str, str], col: str, line: int) -> float:
        raw = row.get(col, "")
        try:
            val = float(raw)
        except ValueError:
            raise ObservationError(
                f"row {line}: column {col!r} is not a number ({raw!r})"
            ) from None
        if not math.isfinite(val):
            raise ObservationError(f"row {line}: column {col!r} is not finite")
        return val

    out: list[SensorReading] = []
    for line, row in enumerate(rows, start=2):
        kind_raw = row.get("kind", "").lower()
        if kind_raw not in ("strain", "displacement"):
            raise ObservationError(
                f"row {line}: kind must be 'strain' or 'displacement'"
            )
        kind: SensorKind = "strain" if kind_raw == "strain" else "displacement"
        unit = row.get("unit", "")
        scale = _scale_for_unit(kind, unit) if unit else 1.0
        raw_val = row.get("value", "")
        val = 0.0 if not raw_val else _csv_float(row, "value", line) * scale
        raw_sigma = row.get("sigma", "")
        sigma = None if not raw_sigma else abs(_csv_float(row, "sigma", line)) * scale
        raw_gage = row.get("gage_length_mm", "")
        gage = (
            0.0
            if not raw_gage or kind == "displacement"
            else _csv_float(row, "gage_length_mm", line)
        )
        out.append(
            SensorReading(
                sensor_id=row[id_col],
                kind=kind,
                position_mm=(
                    _csv_float(row, pos_cols[0], line) * pos_scale,
                    _csv_float(row, pos_cols[1], line) * pos_scale,
                    _csv_float(row, pos_cols[2], line) * pos_scale,
                ),
                direction=(
                    _csv_float(row, "dx", line),
                    _csv_float(row, "dy", line),
                    _csv_float(row, "dz", line),
                ),
                value=val,
                sigma=sigma,
                gage_length_mm=gage,
                group=row.get("group", ""),
            )
        )
    return out


def load_candidate_sensors(path: Path) -> list[SensorReading]:
    """Load standard observation sensor files or value-free candidate sensor files."""
    if not path.is_file():
        raise FileNotFoundError(f"candidate sensor file not found: {path}")
    if path.stat().st_size > MAX_SENSOR_FILE_BYTES:
        raise ObservationError(
            f"the candidate sensor file is larger than {MAX_SENSOR_FILE_BYTES} bytes"
        )
    try:
        return [replace(r, value=0.0) for r in read_sensor_file(path).readings]
    except ObservationError:
        pass

    data = path.read_bytes()
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ObservationError("the candidate sensor file is not UTF-8 text") from exc

    if path.suffix.lower() == ".json":
        try:
            doc = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ObservationError(
                f"the candidate sensor file is not valid JSON: {exc}"
            ) from exc
        raw_list: list[Any]
        if isinstance(doc, list):
            raw_list = doc
        elif isinstance(doc, dict) and isinstance(doc.get("sensors"), list):
            raw_list = doc["sensors"]
        elif isinstance(doc, dict) and isinstance(doc.get("readings"), list):
            raw_list = doc["readings"]
        else:
            raise ObservationError(
                "a candidate sensor JSON file must be a list or an object with "
                "'sensors' or 'readings'"
            )
        if not raw_list:
            raise ObservationError("the candidate sensor file contains no sensors")
        if len(raw_list) > MAX_READINGS:
            raise ObservationError(f"more than {MAX_READINGS} candidate sensors")
        sensors = [
            _parse_json_candidate_item(item, i) for i, item in enumerate(raw_list)
        ]
    else:
        sensors = _parse_value_free_csv(text)

    ids = [s.sensor_id for s in sensors]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise ObservationError(
            f"duplicate candidate sensor id(s): {', '.join(dupes[:5])}"
        )
    return sensors


def generate_candidate_sensor_actions(
    models: Sequence[LinearPartModel],
    hypotheses: Sequence[Hypothesis],
    *,
    top_hypotheses: Sequence[tuple[Hypothesis, FloatArray]] = (),
    count: int = 8,
    kind: SensorKind = "strain",
    exclude_faces: Sequence[str] = (),
    reserved_sensor_ids: Collection[str] = (),
    gage_length_mm: float = 5.0,
    expected_sigma: float | None = None,
    cost: float = 1.0,
    seed: int = 0,
) -> tuple[CandidateMeasurementAction, ...]:
    """Generate surface sensor actions oriented along competing-hypothesis difference."""
    if not models:
        raise ObservationError("at least one LinearPartModel is required")
    if not hypotheses:
        raise ObservationError("at least one Hypothesis is required")
    count_i = _require_int_in_range(count, "count", minimum=1)
    if kind not in ("strain", "displacement"):
        raise ObservationError("sensor kind must be 'strain' or 'displacement'")
    gl = _require_finite_float(gage_length_mm, "gage_length_mm", non_negative=True)
    cost_f = _require_finite_float(cost, "cost", positive=True)
    sigma_f: float | None = None
    if expected_sigma is not None:
        sigma_f = _require_finite_float(expected_sigma, "expected_sigma", positive=True)
    _require_int_in_range(seed, "seed", minimum=0)

    ref_model = models[0]
    idx, nrm, tags = _surface_candidates(ref_model, exclude_faces)
    pts = np.asarray(ref_model.mesh.nodes, dtype=np.float64)[idx]
    locator = PointLocator(ref_model.mesh)
    tol = 0.01 * locator.h

    # Keep clear of clamped faces across all candidate support models.
    clamp_ids: set[int] = set()
    for m in models:
        clamp_ids.update(int(nid) for nid in face_node_indices_3d(m.mesh, m.held_tags))
    if clamp_ids:
        clamp_pts = np.asarray(ref_model.mesh.nodes, dtype=np.float64)[
            sorted(clamp_ids)
        ]
        clear = max(2.0 * gl, 2.0 * locator.h)
        d_clamp, _ = cKDTree(clamp_pts).query(pts)
        while clear > 1.0e-9 and not np.any(d_clamp >= clear):
            clear *= 0.5
        keep = d_clamp >= clear
        idx, nrm, pts = idx[keep], nrm[keep], pts[keep]
        tags = [t for t, k in zip(tags, keep, strict=True) if k]

    if len(top_hypotheses) >= 2:
        (h1, theta1), (h2, theta2) = top_hypotheses[0], top_hypotheses[1]
        u1, s1 = combined_response(models[h1.support_index], h1.columns, theta1)
        u2, s2 = combined_response(models[h2.support_index], h2.columns, theta2)
        u_field = u1 - u2
        s_field = s1 - s2
        orientation_source = (
            f"difference between {h1.hypothesis_id} and {h2.hypothesis_id}"
        )
    elif len(top_hypotheses) == 1:
        h1, theta1 = top_hypotheses[0]
        u_field, s_field = combined_response(
            models[h1.support_index], h1.columns, theta1
        )
        orientation_source = f"field of {h1.hypothesis_id}"
    else:
        h0 = hypotheses[0]
        u_field, s_field = combined_response(
            models[h0.support_index],
            h0.columns,
            np.ones(h0.n_params, dtype=np.float64),
        )
        orientation_source = f"unit response of {h0.hypothesis_id}"

    eps = ref_model.strain_tensors(s_field[idx])
    u_nodes = u_field.reshape(-1, 3)[idx]
    dirs: list[FloatArray] = []
    signals = np.zeros(len(idx), dtype=np.float64)
    for c in range(len(idx)):
        n = nrm[c]
        if kind == "strain":
            proj = np.eye(3) - np.outer(n, n)
            eigvals, eigvecs = np.linalg.eigh(proj @ eps[c] @ proj)
            best = int(np.argmax(np.abs(eigvals)))
            signals[c] = float(abs(eigvals[best]))
            d = _canonical_unit_direction(eigvecs[:, best], np.array([1.0, 0.0, 0.0]))
        else:
            vec = u_nodes[c]
            signals[c] = float(np.linalg.norm(vec))
            d = _canonical_unit_direction(vec, n)
        dirs.append(d)

    def _fits(c: int, d: FloatArray) -> bool:
        if kind != "strain" or gl <= 0.0:
            return True
        half = 0.5 * gl * d
        return locator.inside(pts[c] + half, tol) and locator.inside(pts[c] - half, tol)

    fitting = [c for c in range(len(idx)) if _fits(c, dirs[c])]
    if not fitting:
        raise ObservationError(
            f"no gage of {gl:g} mm fits on the free faces; use a shorter gage"
        )

    rng = np.random.default_rng(seed)
    tie_break = rng.random(len(idx))
    start = max(fitting, key=lambda c: (float(signals[c]), float(tie_break[c])))
    chosen: list[int] = [start]
    dist = np.linalg.norm(pts - pts[start], axis=1)
    fit_mask = np.zeros(len(idx), dtype=bool)
    fit_mask[fitting] = True
    dist[~fit_mask] = -1.0
    dist[start] = -1.0

    while len(chosen) < count_i:
        nxt = int(np.argmax(dist))
        if dist[nxt] <= 0.0:
            break
        chosen.append(nxt)
        dist = np.minimum(dist, np.linalg.norm(pts - pts[nxt], axis=1))
        dist[~fit_mask] = -1.0
        dist[chosen] = -1.0

    prefix_id = "sg" if kind == "strain" else "d"
    prefix_sensor = "CSG" if kind == "strain" else "CD"
    reserved_sensors = set(reserved_sensor_ids)
    next_num = 1
    actions: list[CandidateMeasurementAction] = []
    for k, c in enumerate(chosen):
        sensor_id = f"{prefix_sensor}{next_num:02d}"
        while sensor_id in reserved_sensors:
            next_num += 1
            sensor_id = f"{prefix_sensor}{next_num:02d}"
        reserved_sensors.add(sensor_id)
        seq = next_num
        next_num += 1
        p = pts[c]
        d = dirs[c]
        sensor = SensorReading(
            sensor_id=sensor_id,
            kind=kind,
            position_mm=(float(p[0]), float(p[1]), float(p[2])),
            direction=(float(d[0]), float(d[1]), float(d[2])),
            value=0.0,
            sigma=sigma_f,
            gage_length_mm=gl if kind == "strain" else 0.0,
            group=f"cand:{tags[c]}:{k + 1}",
        )
        actions.append(
            CandidateMeasurementAction(
                action_id=f"cand_{prefix_id}_{seq:02d}",
                kind="sensor_placement",
                label=(
                    f"Add {kind} sensor on {tags[c]} "
                    f"({p[0]:.1f}, {p[1]:.1f}, {p[2]:.1f}) mm"
                ),
                cost=cost_f,
                sensor=sensor,
                metadata={
                    "face_tag": tags[c],
                    "orientation_source": orientation_source,
                    "signal_magnitude": float(signals[c]),
                },
            )
        )
    return tuple(actions)


def _node_subset_for_support(
    model: LinearPartModel,
    hyps: Sequence[Hypothesis],
) -> NDArray[np.intp] | None:
    if model.n_nodes <= _MAX_FULL_NODES:
        return None
    picked: set[int] = set()
    seen_cols: set[str] = set()
    for h in hyps:
        for c in h.columns:
            if c.key in seen_cols:
                continue
            seen_cols.add(c.key)
            du, ds = model.response(c)
            vm = von_mises_from_voigt(ds)
            disp = np.linalg.norm(du.reshape(-1, 3), axis=1)
            k = min(_TOP_NODES_PER_COLUMN, model.n_nodes)
            top_vm = np.argpartition(vm, -k)[-k:]
            top_u = np.argpartition(disp, -k)[-k:]
            picked.update(int(i) for i in top_vm)
            picked.update(int(i) for i in top_u)
    return np.asarray(sorted(picked), dtype=np.intp)


@dataclass
class _HypothesisCache:
    h: Hypothesis
    fit: _Fit
    chol_cov: FloatArray
    z_h: FloatArray
    one_plus_delta: FloatArray
    s_basis_sub: FloatArray
    u_basis_sub: FloatArray | None
    s_mean_full: FloatArray
    u_mean_full: FloatArray
    peak_vm_mean: float
    peak_vm_p95: float
    max_disp_mean: float
    pass_prob_pre: float
    s_basis_is_subset: bool


def _evaluate_safe_mask(
    s_draws: FloatArray,
    u_draws: FloatArray | None,
    requirement: TwinDecisionRequirement,
) -> tuple[NDArray[np.bool_], FloatArray]:
    peak_vm = np.max(von_mises_from_voigt(s_draws), axis=1)
    safe = peak_vm <= requirement.stress_limit_mpa
    if requirement.max_displacement_mm_limit is not None and u_draws is not None:
        max_disp = np.max(np.linalg.norm(u_draws, axis=2), axis=1)
        safe = safe & (max_disp <= requirement.max_displacement_mm_limit)
    return np.asarray(safe, dtype=bool), np.asarray(peak_vm, dtype=np.float64)


def _sign_report(body: dict[str, Any]) -> str:
    unsigned = {k: v for k, v in body.items() if k != "receipt_sha256"}
    return _sha256_canonical(unsigned)


def _validate_priors(
    hypotheses: Sequence[Hypothesis],
    hypothesis_priors: Mapping[str, float] | None,
) -> dict[str, float]:
    valid_ids = {h.hypothesis_id for h in hypotheses}
    if hypothesis_priors is None:
        return {h.hypothesis_id: 0.0 for h in hypotheses}
    if not isinstance(hypothesis_priors, Mapping):
        raise ObservationError("hypothesis_priors must be a mapping")
    unknown = sorted(set(hypothesis_priors.keys()) - valid_ids)
    if unknown:
        raise ObservationError(
            f"unknown hypothesis id(s) in hypothesis_priors: {', '.join(unknown)}"
        )
    weights: dict[str, float] = {}
    total = 0.0
    for h in hypotheses:
        raw = hypothesis_priors.get(h.hypothesis_id, 0.0)
        w = _require_finite_float(
            raw, f"hypothesis_priors[{h.hypothesis_id!r}]", non_negative=True
        )
        weights[h.hypothesis_id] = w
        total += w
    if total <= 0.0:
        raise ObservationError("hypothesis_priors must have positive total weight")
    return {hid: (math.log(w) if w > 0.0 else -math.inf) for hid, w in weights.items()}


def _sensor_spec_dict(sensor: SensorReading, sigma_eff: float) -> dict[str, Any]:
    doc = sensor.document()
    doc["sigma_used"] = float(sigma_eff)
    return doc


def plan_next_measurement(
    models: Sequence[LinearPartModel],
    operator: SensorOperator,
    obs: SensorObservation,
    hypotheses: Sequence[Hypothesis],
    *,
    requirement: TwinDecisionRequirement,
    policy: ExperimentPolicy | None = None,
    candidate_actions: Sequence[CandidateMeasurementAction] = (),
    settings: TwinSettings | None = None,
    auto_generate_surface_candidates: bool = False,
    max_surface_candidates: int = 8,
    candidate_sensor_kind: SensorKind = "strain",
    gage_length_mm: float = 5.0,
    sensor_cost: float = 1.0,
    hypothesis_priors: Mapping[str, float] | None = None,
) -> ActiveTwinRequestReport:
    """Evaluate competing twin explanations and rank next measurements by EVSI or IG."""
    if not models:
        raise ObservationError("at least one LinearPartModel is required")
    if not hypotheses:
        raise ObservationError("at least one Hypothesis is required")
    cfg = settings or TwinSettings()
    pol = policy or ExperimentPolicy()
    max_surface_i = _require_int_in_range(
        max_surface_candidates, "max_surface_candidates", minimum=0
    )
    m = obs.count
    if len({r.group or r.sensor_id for r in obs.readings}) < 2 or m < 3:
        raise ObservationError(
            f"{m} reading(s) cannot be checked against each other; at least three, from "
            "two or more sensors, are needed"
        )
    scale = _require_finite_float(cfg.response_scale, "response_scale", positive=True)
    tau = _require_finite_float(
        cfg.between_test_scale, "between_test_scale", non_negative=True
    )
    log_priors = _validate_priors(hypotheses, hypothesis_priors)

    # Validate caller-supplied candidate actions before running expensive solves.
    seen_ids: set[str] = set()
    explicit_actions: list[CandidateMeasurementAction] = []
    for action in candidate_actions:
        if action.action_id in seen_ids:
            raise ObservationError(
                f"duplicate candidate action_id {action.action_id!r}"
            )
        seen_ids.add(action.action_id)
        explicit_actions.append(action)
    if len(explicit_actions) > MAX_CANDIDATE_ACTIONS:
        raise ObservationError(
            f"{len(explicit_actions)} candidate actions exceeds "
            f"MAX_CANDIDATE_ACTIONS ({MAX_CANDIDATE_ACTIONS})"
        )

    twin_outcome = reconstruct(
        models,
        operator,
        obs,
        hypotheses,
        allowable_von_mises_mpa=requirement.allowable_von_mises_mpa,
        settings=cfg,
    )
    twin_report = twin_outcome.report
    twin_verdict = str(twin_report["verdict"])
    twin_reasons = tuple(str(r) for r in twin_report.get("reasons", ()))
    twin_warnings = tuple(str(w) for w in twin_report.get("warnings", ()))
    claim_doc: dict[str, Any] = {
        "numerical_only": True,
        "experimental_validation_tier": "UNVALIDATED",
        "scope": ACTIVE_TWIN_SCOPE,
    }

    # Fail-closed gate: block planning and "no_further_evidence" on falsified fit or regime breach.
    if twin_verdict == "REFUSED":
        heldout_misfit = float(twin_report["heldout"]["calibrated_misfit"])
        peak_mean_rep = float(twin_report["estimate"]["peak_von_mises_mpa"]["mean"])
        max_strain_rep = float(twin_report["estimate"]["max_principal_strain"])
        misfit_breach = heldout_misfit > cfg.max_heldout_misfit
        yield_breach = peak_mean_rep > requirement.allowable_von_mises_mpa
        strain_breach = max_strain_rep > cfg.max_principal_strain
        if misfit_breach or yield_breach or strain_breach:
            triggers: list[str] = []
            if misfit_breach:
                triggers.append(
                    f"held-out misfit {heldout_misfit:.2f} > {cfg.max_heldout_misfit:.2f}"
                )
            if yield_breach:
                triggers.append(
                    f"peak von Mises {peak_mean_rep:.1f} MPa > allowable "
                    f"{requirement.allowable_von_mises_mpa:.1f} MPa"
                )
            if strain_breach:
                triggers.append(
                    f"max principal strain {max_strain_rep:.4f} > "
                    f"{cfg.max_principal_strain:.4f}"
                )
            summary = (
                "Model refused ("
                + "; ".join(triggers)
                + "); the linear-elastic twin is falsified or outside its regime, "
                "so 'no_further_evidence' is blocked and no measurement ranking is "
                "issued."
            )
            doc: dict[str, Any] = {
                "schema": ACTIVE_TWIN_REQUEST_SCHEMA,
                "policy_sha256": pol.policy_sha256,
                "current_decision": "REFUSED",
                "current_pass_probability": None,
                "current_bayes_risk": None,
                "twin_verdict": twin_verdict,
                "refusal_reasons": list(twin_reasons),
                "recommended_action_id": "model_refused",
                "recommended_action_kind": "refused",
                "recommendation_summary": summary,
                "competing_explanations": [],
                "ranked_actions": [],
                "requirement": requirement.document(),
                "policy": pol.document(),
                "warnings": list(twin_warnings),
                "claim": claim_doc,
            }
            receipt = _sign_report(doc)
            return ActiveTwinRequestReport(
                schema=ACTIVE_TWIN_REQUEST_SCHEMA,
                policy_sha256=pol.policy_sha256,
                current_decision="REFUSED",
                current_pass_probability=None,
                current_bayes_risk=None,
                twin_verdict=twin_verdict,
                refusal_reasons=twin_reasons,
                recommended_action_id="model_refused",
                recommended_action_kind="refused",
                recommendation_summary=summary,
                competing_explanations=(),
                ranked_actions=(),
                requirement=requirement.document(),
                policy=pol.document(),
                warnings=twin_warnings,
                claim=claim_doc,
                receipt_sha256=receipt,
            )

    # Under-determined refusal (none of the 3 falsification triggers fired): continue and warn.
    warnings_list: list[str] = list(twin_warnings)
    if twin_verdict == "REFUSED":
        for reason in twin_reasons:
            if reason not in warnings_list:
                warnings_list.append(reason)

    # Exact whitened Gaussian fits matching sensor_twin.py.
    values = np.array([r.value for r in obs.readings], dtype=np.float64)
    kinds = np.array([r.kind for r in obs.readings])
    ids = [r.sensor_id for r in obs.readings]
    learned = {h.hypothesis_id: learned_rows(models, ids, h, cfg) for h in hypotheses}
    designs: dict[str, FloatArray] = {}
    coef_sd: dict[str, FloatArray] = {}
    for h in hypotheses:
        designs[h.hypothesis_id], coef_sd[h.hypothesis_id] = hypothesis_design(
            models, operator, ids, h, cfg, learned=learned[h.hypothesis_id]
        )

    sigma, _sources, need = _noise(obs, cfg)
    if np.any(need):
        widest = max(hypotheses, key=lambda h: h.n_params)
        g_w = designs[widest.hypothesis_id]
        theta_w, *_ = np.linalg.lstsq(g_w, values, rcond=None)
        resid_w = values - g_w @ theta_w
        for k_name in ("strain", "displacement"):
            mask = need & (kinds == k_name)
            if not np.any(mask):
                continue
            sel = kinds == k_name
            dof = max(int(sel.sum()) - widest.n_params, 1)
            est = math.sqrt(float(np.sum(resid_w[sel] ** 2)) / dof)
            floor = 1.0e-3 * float(np.sqrt(np.mean(values[sel] ** 2)) or 1.0)
            sigma[mask] = max(est, floor, 1.0e-12)

    noise_sigma = sigma.copy()
    scale_w = reading_scale(values, kinds)

    def _prior_for(h: Hypothesis) -> FloatArray:
        model = models[h.support_index]
        return np.array(
            [
                cfg.prior_force_n
                if c.kind == "force"
                else cfg.prior_force_n / model.face_area_mm2(c.face_tag)
                for c in h.columns
            ],
            dtype=np.float64,
        )

    fits: dict[str, _Fit] = {}
    for h in hypotheses:
        frac = model_error_fractions(ids, cfg, learned[h.hypothesis_id])
        sigma_h = np.asarray(
            np.sqrt(noise_sigma**2 + (frac * scale_w) ** 2), dtype=np.float64
        )
        prior = _prior_for(h)
        open_part = coef_sd[h.hypothesis_id]
        if np.any(open_part):
            first = _fit(
                designs[h.hypothesis_id] / sigma_h[:, None], values / sigma_h, prior
            )
            sigma_h = np.sqrt(sigma_h**2 + (open_part**2) @ (first.mean**2))
        fits[h.hypothesis_id] = _fit(
            designs[h.hypothesis_id] / sigma_h[:, None], values / sigma_h, prior
        )

    log_post = np.array(
        [
            fits[h.hypothesis_id].log_evidence + log_priors[h.hypothesis_id]
            for h in hypotheses
        ],
        dtype=np.float64,
    )
    finite_mask = np.isfinite(log_post)
    max_lp = float(np.max(log_post[finite_mask]))
    unnorm = np.where(finite_mask, np.exp(log_post - max_lp), 0.0)
    full_weights = unnorm / float(np.sum(unnorm))

    desc_order = sorted(
        range(len(hypotheses)), key=lambda i: (-float(full_weights[i]), i)
    )
    active_indices = [
        i for i in desc_order if float(full_weights[i]) >= _ACTIVE_WEIGHT_THRESHOLD
    ]
    min_keep = min(2, len(desc_order))
    if len(active_indices) < min_keep:
        active_indices = desc_order[:min_keep]
    active_hyps = [hypotheses[i] for i in active_indices]
    raw_active_w = full_weights[active_indices].copy()
    active_w = raw_active_w / float(np.sum(raw_active_w))
    active_w_log = np.where(
        active_w > 0.0, np.log(np.maximum(active_w, 1.0e-300)), -math.inf
    )

    # Precompute node subsets per support index across active hypotheses.
    hyps_by_support: dict[int, list[Hypothesis]] = {}
    for h in active_hyps:
        hyps_by_support.setdefault(h.support_index, []).append(h)
    subsets: dict[int, NDArray[np.intp] | None] = {
        s_idx: _node_subset_for_support(models[s_idx], h_list)
        for s_idx, h_list in hyps_by_support.items()
    }

    # Build CRN draws and posterior summaries for all hypotheses (active share exact CRN cache).
    need_disp = requirement.max_displacement_mm_limit is not None
    caches: dict[str, _HypothesisCache] = {}
    summaries: list[HypothesisDecisionSummary] = []

    for rank_idx, orig_idx in enumerate(desc_order):
        h = hypotheses[orig_idx]
        model = models[h.support_index]
        fit_h = fits[h.hypothesis_id]
        chol_cov = _safe_cholesky(fit_h.cov)
        rng_h = np.random.default_rng(pol.seed + orig_idx)
        z_h = rng_h.standard_normal((pol.stress_draws_per_hypothesis, h.n_params))
        if tau > 0.0:
            delta_h = rng_h.normal(0.0, tau, size=pol.stress_draws_per_hypothesis)
        else:
            delta_h = np.zeros(pol.stress_draws_per_hypothesis, dtype=np.float64)
        one_plus_delta = 1.0 + delta_h

        u_cols = scale * np.stack([model.response(c)[0] for c in h.columns], axis=0)
        s_cols = np.stack([model.response(c)[1] for c in h.columns], axis=0)
        u_mean_full = (fit_h.mean @ u_cols).reshape(-1, 3)
        s_mean_full = np.einsum("p,pnk->nk", fit_h.mean, s_cols)
        peak_vm_mean = float(np.max(von_mises_from_voigt(s_mean_full)))
        max_disp_mean = float(np.max(np.linalg.norm(u_mean_full, axis=1)))

        sub = subsets.get(h.support_index)
        u_basis_sub: FloatArray | None
        if sub is None:
            s_basis_sub = s_cols
            u_basis_sub = u_cols.reshape(h.n_params, -1, 3) if need_disp else None
        else:
            s_basis_sub = s_cols[:, sub, :]
            u_basis_sub = (
                u_cols.reshape(h.n_params, -1, 3)[:, sub, :] if need_disp else None
            )

        theta_pre = (fit_h.mean[None, :] + z_h @ chol_cov.T) * one_plus_delta[:, None]
        s_draws_pre = np.einsum("sp,pnk->snk", theta_pre, s_basis_sub)
        u_draws_pre = (
            np.einsum("sp,pnc->snc", theta_pre, u_basis_sub)
            if u_basis_sub is not None
            else None
        )
        safe_pre, peak_vm_draws = _evaluate_safe_mask(
            s_draws_pre, u_draws_pre, requirement
        )
        p_pass_h = float(np.mean(safe_pre))
        peak_vm_p95 = float(np.percentile(peak_vm_draws, 95.0))
        sf_mean = float(
            requirement.allowable_von_mises_mpa / max(peak_vm_mean, 1.0e-30)
        )
        sf_p05 = float(requirement.allowable_von_mises_mpa / max(peak_vm_p95, 1.0e-30))
        dec_h, _ = bayes_decision(p_pass_h, pol)

        if orig_idx in active_indices:
            caches[h.hypothesis_id] = _HypothesisCache(
                h=h,
                fit=fit_h,
                chol_cov=chol_cov,
                z_h=z_h,
                one_plus_delta=one_plus_delta,
                s_basis_sub=s_basis_sub,
                u_basis_sub=u_basis_sub,
                s_mean_full=s_mean_full,
                u_mean_full=u_mean_full,
                peak_vm_mean=peak_vm_mean,
                peak_vm_p95=peak_vm_p95,
                max_disp_mean=max_disp_mean,
                pass_prob_pre=p_pass_h,
                s_basis_is_subset=sub is not None,
            )

        _ = rank_idx
        summaries.append(
            HypothesisDecisionSummary(
                hypothesis_id=h.hypothesis_id,
                label=h.label(),
                support_index=h.support_index,
                clamped_faces=h.clamped_faces,
                load_faces=h.load_faces,
                parametrization=h.parametrization,
                posterior_weight=float(full_weights[orig_idx]),
                log_evidence=float(fit_h.log_evidence),
                peak_von_mises_mean_mpa=peak_vm_mean,
                peak_von_mises_p95_mpa=peak_vm_p95,
                safety_factor_mean=sf_mean,
                safety_factor_p05=sf_p05,
                max_displacement_mean_mm=max_disp_mean,
                pass_probability=p_pass_h,
                implied_decision=dec_h,
            )
        )

    active_caches = [caches[h.hypothesis_id] for h in active_hyps]
    p_pass_pre_vec = np.array(
        [c.pass_prob_pre for c in active_caches], dtype=np.float64
    )
    current_pass_prob = float(np.sum(active_w * p_pass_pre_vec))
    current_decision, current_risk = bayes_decision(current_pass_prob, pol)
    prior_entropy = _entropy(active_w)
    cur_resolved_prob = 1.0 if current_decision != "UNRESOLVED" else 0.0

    # Build final candidate action list (optionally auto-generating surface placements).
    actions: list[CandidateMeasurementAction] = list(explicit_actions)
    if auto_generate_surface_candidates and max_surface_i > 0:
        room = MAX_CANDIDATE_ACTIONS - len(actions)
        gen_count = min(max_surface_i, room)
        if gen_count > 0:
            exclude: set[str] = set()
            for model in models:
                exclude.update(model.held_tags)
            for h in active_hyps:
                exclude.update(h.load_faces)
            reserved_sensor_ids: set[str] = {r.sensor_id for r in obs.readings}
            for explicit_act in explicit_actions:
                if explicit_act.sensor is not None:
                    reserved_sensor_ids.add(explicit_act.sensor.sensor_id)
            reserved_sensor_ids.update(cfg.model_error_by_sensor.keys())
            reserved_sensor_ids.update(cfg.influence_error_by_sensor.keys())
            for inf_map in cfg.influence.values():
                reserved_sensor_ids.update(inf_map.keys())
            exp_sigma = _default_sensor_sigma(
                candidate_sensor_kind, cfg, obs, noise_sigma
            )
            top_pairs = [
                (c.h, c.fit.mean) for c in active_caches[: min(2, len(active_caches))]
            ]
            try:
                generated = generate_candidate_sensor_actions(
                    models,
                    hypotheses,
                    top_hypotheses=top_pairs,
                    count=gen_count,
                    kind=candidate_sensor_kind,
                    exclude_faces=sorted(exclude),
                    reserved_sensor_ids=reserved_sensor_ids,
                    gage_length_mm=gage_length_mm,
                    expected_sigma=exp_sigma,
                    cost=sensor_cost,
                    seed=pol.seed,
                )
            except ObservationError:
                clamp_only: set[str] = set()
                for model in models:
                    clamp_only.update(model.held_tags)
                generated = generate_candidate_sensor_actions(
                    models,
                    hypotheses,
                    top_hypotheses=top_pairs,
                    count=gen_count,
                    kind=candidate_sensor_kind,
                    exclude_faces=sorted(clamp_only),
                    reserved_sensor_ids=reserved_sensor_ids,
                    gage_length_mm=gage_length_mm,
                    expected_sigma=exp_sigma,
                    cost=sensor_cost,
                    seed=pol.seed,
                )
            for g_act in generated:
                aid = g_act.action_id
                suffix = 1
                while aid in seen_ids:
                    aid = f"{g_act.action_id[:42]}_{suffix}"
                    suffix += 1
                seen_ids.add(aid)
                if aid != g_act.action_id:
                    g_act = CandidateMeasurementAction(
                        action_id=aid,
                        kind=g_act.kind,
                        label=g_act.label,
                        cost=g_act.cost,
                        sensor=g_act.sensor,
                        metadata=g_act.metadata,
                    )
                actions.append(g_act)

    has_stop_action = any(a.kind == "no_further_evidence" for a in actions)
    if not has_stop_action:
        stop_id = "no_further_evidence"
        if stop_id in seen_ids:
            suffix = 1
            while f"stop_{suffix}" in seen_ids:
                suffix += 1
            stop_id = f"stop_{suffix}"
        actions.append(
            CandidateMeasurementAction(
                action_id=stop_id,
                kind="no_further_evidence",
                label="Take no further evidence and act on current posterior",
                cost=0.0,
            )
        )

    # Batch-build one SensorOperator for all sensor_placement actions.
    sensor_actions = [
        a for a in actions if a.kind == "sensor_placement" and a.sensor is not None
    ]
    cand_op: SensorOperator | None = None
    cand_designs: dict[str, FloatArray] = {}
    cand_open_sd: dict[str, FloatArray] = {}
    cand_learned: dict[str, NDArray[np.bool_]] = {}
    cand_sigmas: list[float] = []
    cand_index: dict[str, int] = {}
    if sensor_actions:
        cand_sensors: list[SensorReading] = []
        for idx_s, act in enumerate(sensor_actions):
            assert act.sensor is not None
            cand_index[act.action_id] = idx_s
            cand_sensors.append(act.sensor)
            sig_a = (
                float(act.sensor.sigma)
                if act.sensor.sigma is not None
                else _default_sensor_sigma(act.sensor.kind, cfg, obs, noise_sigma)
            )
            cand_sigmas.append(sig_a)
        cand_ids = [s.sensor_id for s in cand_sensors]
        cand_op = build_sensor_operator(models[0].mesh, cand_sensors)
        for h in active_hyps:
            l_row = learned_rows(models, cand_ids, h, cfg)
            cand_learned[h.hypothesis_id] = l_row
            g_h, open_h = hypothesis_design(
                models, cand_op, cand_ids, h, cfg, learned=l_row
            )
            cand_designs[h.hypothesis_id] = g_h
            cand_open_sd[h.hypothesis_id] = open_h

    # Precompute per-kind observation RMS floor matching sensor_twin.reading_scale.
    kind_floor: dict[str, float] = {}
    for k_name in ("strain", "displacement"):
        sel = kinds == k_name
        if np.any(sel):
            kind_floor[k_name] = 0.1 * float(np.sqrt(np.mean(values[sel] ** 2)))
        else:
            kind_floor[k_name] = 0.0

    # Stratified outer MC normals shared across all sensor actions.
    m_outer = pol.mc_outer_samples
    hyp_counts = _largest_remainder_counts(active_w, m_outer)
    src_hyp = np.concatenate(
        [np.full(int(hyp_counts[i]), i, dtype=np.intp) for i in range(len(active_hyps))]
    )
    outer_rng = np.random.default_rng(pol.seed + 10_000)
    outer_eps = outer_rng.standard_normal(m_outer)

    positive_evals: list[ActionEvaluation] = []
    stop_eval: ActionEvaluation | None = None

    for act in actions:
        if act.kind == "no_further_evidence":
            stop_eval = ActionEvaluation(
                action_id=act.action_id,
                kind=act.kind,
                label=act.label,
                cost=0.0,
                current_bayes_risk=current_risk,
                expected_posterior_risk=current_risk,
                evsi=0.0,
                net_decision_value=0.0,
                evsi_per_cost=None,
                expected_hypothesis_mi_nats=0.0,
                expected_parameter_ig_nats=0.0,
                total_info_gain_nats=0.0,
                info_gain_per_cost=None,
                expected_resolved_probability=cur_resolved_prob,
                sensor_spec=None,
            )
            continue

        if act.kind == "support_inspection":
            support_groups: dict[int, list[int]] = {}
            for i, h in enumerate(active_hyps):
                support_groups.setdefault(h.support_index, []).append(i)
            if len(support_groups) < 2:
                exp_risk = current_risk
                evsi = 0.0
                mi = 0.0
                exp_resolved = cur_resolved_prob
            else:
                exp_risk = 0.0
                mi = 0.0
                exp_resolved = 0.0
                for indices in support_groups.values():
                    p_s = float(np.sum(active_w[indices]))
                    if p_s <= 0.0:
                        continue
                    p_pass_s = float(
                        np.sum(active_w[indices] * p_pass_pre_vec[indices]) / p_s
                    )
                    dec_s, risk_s = bayes_decision(p_pass_s, pol)
                    exp_risk += p_s * risk_s
                    if dec_s != "UNRESOLVED":
                        exp_resolved += p_s
                    mi += -p_s * math.log(p_s)
                evsi = max(0.0, current_risk - exp_risk)
            net_val = evsi - act.cost
            total_ig = mi
            positive_evals.append(
                ActionEvaluation(
                    action_id=act.action_id,
                    kind=act.kind,
                    label=act.label,
                    cost=act.cost,
                    current_bayes_risk=current_risk,
                    expected_posterior_risk=float(exp_risk),
                    evsi=float(evsi),
                    net_decision_value=float(net_val),
                    evsi_per_cost=float(evsi / act.cost),
                    expected_hypothesis_mi_nats=float(mi),
                    expected_parameter_ig_nats=0.0,
                    total_info_gain_nats=float(total_ig),
                    info_gain_per_cost=float(total_ig / act.cost),
                    expected_resolved_probability=float(exp_resolved),
                    sensor_spec=None,
                )
            )
            continue

        # sensor_placement evaluation
        assert act.sensor is not None
        s_row_idx = cand_index[act.action_id]
        sigma_base = cand_sigmas[s_row_idx]
        floor_a = kind_floor[act.sensor.kind]
        n_act = len(active_caches)
        y_hat_vec = np.zeros(n_act, dtype=np.float64)
        var_noise_vec = np.zeros(n_act, dtype=np.float64)
        v_vec = np.zeros(n_act, dtype=np.float64)
        param_ig_vec = np.zeros(n_act, dtype=np.float64)
        k_list: list[FloatArray] = []
        l_post_list: list[FloatArray] = []
        zero_update: list[bool] = []

        for i, cache in enumerate(active_caches):
            hid = cache.h.hypothesis_id
            g_a = cand_designs[hid][s_row_idx]
            open_a = cand_open_sd[hid][s_row_idx]
            learned_row = bool(cand_learned[hid][s_row_idx])
            frac_a = float(
                model_error_fractions(
                    [act.sensor.sensor_id], cfg, np.array([learned_row], dtype=bool)
                )[0]
            )
            y_hat = float(g_a @ cache.fit.mean)
            scale_a = max(abs(y_hat), floor_a)
            # Match sensor_twin.py line 424 variance formula: (open_part**2) @ (mean**2).
            open_var = float(np.dot(open_a**2, cache.fit.mean**2))
            var_noise = max(
                sigma_base**2 + (frac_a * scale_a) ** 2 + open_var,
                1.0e-300,
            )
            cov_g = cache.fit.cov @ g_a
            var_signal = max(0.0, float(g_a @ cov_g))
            v = var_signal + var_noise
            y_hat_vec[i] = y_hat
            var_noise_vec[i] = var_noise
            v_vec[i] = v

            if var_signal <= _ZERO_INFO_RATIO_TOL * var_noise:
                k_list.append(np.zeros_like(cache.fit.mean))
                l_post_list.append(cache.chol_cov)
                param_ig_vec[i] = 0.0
                zero_update.append(True)
            else:
                k_gain = cov_g / v
                cov_post = cache.fit.cov - np.outer(k_gain, cov_g)
                cov_post = 0.5 * (cov_post + cov_post.T)
                k_list.append(k_gain)
                l_post_list.append(_safe_cholesky(cov_post))
                param_ig_vec[i] = 0.5 * math.log1p(var_signal / var_noise)
                zero_update.append(False)

        exp_param_ig = float(np.sum(active_w * param_ig_vec))
        min_var_noise = float(np.min(var_noise_vec))
        all_identical_zero = (
            all(zero_update)
            and float(np.max(np.abs(y_hat_vec - y_hat_vec[0])))
            <= 1.0e-9 * math.sqrt(min_var_noise)
            and float(np.max(np.abs(var_noise_vec - var_noise_vec[0])))
            <= 1.0e-12 * min_var_noise
        )
        if all_identical_zero:
            exp_risk = current_risk
            evsi = 0.0
            exp_mi = 0.0
            exp_resolved = cur_resolved_prob
        else:
            y_samples = y_hat_vec[src_hyp] + np.sqrt(v_vec[src_hyp]) * outer_eps
            # Exact log-sum-exp posterior hypothesis weights for all M outer samples.
            log_lik = -0.5 * (
                np.log(2.0 * math.pi * v_vec)[None, :]
                + ((y_samples[:, None] - y_hat_vec[None, :]) ** 2) / v_vec[None, :]
            )
            log_p_all = active_w_log[None, :] + log_lik
            log_p_all -= np.max(log_p_all, axis=1, keepdims=True)
            w_post_all = np.exp(log_p_all)
            w_post_all /= np.sum(w_post_all, axis=1, keepdims=True)

            # Reuse pre-measurement pass probabilities unless hypothesis is active and updated.
            p_pass_mat = np.broadcast_to(
                p_pass_pre_vec[None, :], (m_outer, n_act)
            ).copy()
            for i, cache in enumerate(active_caches):
                if zero_update[i]:
                    continue
                needed = np.nonzero(w_post_all[:, i] >= _POST_SKIP_WEIGHT_THRESHOLD)[0]
                if needed.size == 0:
                    continue
                z_l_post = cache.z_h @ l_post_list[i].T
                scaled_z = z_l_post * cache.one_plus_delta[:, None]
                s_z = np.einsum("sp,pnk->snk", scaled_z, cache.s_basis_sub)
                s_mu = np.einsum("p,pnk->nk", cache.fit.mean, cache.s_basis_sub)
                s_k = np.einsum("p,pnk->nk", k_list[i], cache.s_basis_sub)
                s_base = s_z + cache.one_plus_delta[:, None, None] * s_mu[None, :, :]
                s_step = cache.one_plus_delta[:, None, None] * s_k[None, :, :]

                u_base: FloatArray | None = None
                u_step: FloatArray | None = None
                if cache.u_basis_sub is not None:
                    u_z = np.einsum("sp,pnc->snc", scaled_z, cache.u_basis_sub)
                    u_mu = np.einsum("p,pnc->nc", cache.fit.mean, cache.u_basis_sub)
                    u_k = np.einsum("p,pnc->nc", k_list[i], cache.u_basis_sub)
                    u_base = (
                        u_z + cache.one_plus_delta[:, None, None] * u_mu[None, :, :]
                    )
                    u_step = cache.one_plus_delta[:, None, None] * u_k[None, :, :]

                for sample_idx in needed:
                    dy = float(y_samples[sample_idx] - y_hat_vec[i])
                    s_cur = s_base + dy * s_step
                    u_cur = (
                        None
                        if u_base is None or u_step is None
                        else u_base + dy * u_step
                    )
                    safe_mask, _ = _evaluate_safe_mask(s_cur, u_cur, requirement)
                    p_pass_mat[sample_idx, i] = float(np.mean(safe_mask))

            p_mix_all = np.sum(w_post_all * p_pass_mat, axis=1)
            risk_sum = 0.0
            resolved_sum = 0.0
            entropy_sum = 0.0
            for sample_idx in range(m_outer):
                dec_m, risk_m = bayes_decision(float(p_mix_all[sample_idx]), pol)
                risk_sum += risk_m
                if dec_m != "UNRESOLVED":
                    resolved_sum += 1.0
                entropy_sum += _entropy(w_post_all[sample_idx])
            exp_risk = risk_sum / m_outer
            evsi = max(0.0, current_risk - exp_risk)
            exp_mi = max(0.0, prior_entropy - entropy_sum / m_outer)
            exp_resolved = resolved_sum / m_outer

        net_val = evsi - act.cost
        total_ig = exp_mi + exp_param_ig
        positive_evals.append(
            ActionEvaluation(
                action_id=act.action_id,
                kind=act.kind,
                label=act.label,
                cost=act.cost,
                current_bayes_risk=current_risk,
                expected_posterior_risk=float(exp_risk),
                evsi=float(evsi),
                net_decision_value=float(net_val),
                evsi_per_cost=float(evsi / act.cost),
                expected_hypothesis_mi_nats=float(exp_mi),
                expected_parameter_ig_nats=float(exp_param_ig),
                total_info_gain_nats=float(total_ig),
                info_gain_per_cost=float(total_ig / act.cost),
                expected_resolved_probability=float(exp_resolved),
                sensor_spec=_sensor_spec_dict(act.sensor, sigma_base),
            )
        )

    assert stop_eval is not None
    if pol.mode == "decision_voi":
        positive_evals.sort(key=lambda e: (-e.net_decision_value, e.cost, e.action_id))
        if (
            positive_evals
            and positive_evals[0].net_decision_value > pol.min_net_benefit
        ):
            chosen = positive_evals[0]
            summary = (
                f"Recommend {chosen.kind!r} action {chosen.action_id!r} "
                f"(EVSI={chosen.evsi:.4g}, cost={chosen.cost:.4g}, "
                f"net={chosen.net_decision_value:.4g}) to reduce Bayes risk from "
                f"{current_risk:.4g} to {chosen.expected_posterior_risk:.4g}."
            )
        else:
            chosen = stop_eval
            summary = (
                f"Recommend '{stop_eval.action_id}' (current decision "
                f"{current_decision}, pass_prob={current_pass_prob:.3f}, "
                f"risk={current_risk:.4g}); no candidate action exceeds "
                f"min_net_benefit={pol.min_net_benefit:.4g}."
            )
    else:
        positive_evals.sort(
            key=lambda e: (-(e.info_gain_per_cost or 0.0), e.cost, e.action_id)
        )
        if (
            positive_evals
            and (positive_evals[0].info_gain_per_cost or 0.0)
            > pol.min_info_gain_per_cost
        ):
            chosen = positive_evals[0]
            summary = (
                f"Recommend {chosen.kind!r} action {chosen.action_id!r} "
                f"(info_gain={chosen.total_info_gain_nats:.4g} nats, "
                f"cost={chosen.cost:.4g}, "
                f"gain/cost={(chosen.info_gain_per_cost or 0.0):.4g})."
            )
        else:
            chosen = stop_eval
            summary = (
                f"Recommend '{stop_eval.action_id}'; no candidate action exceeds "
                f"min_info_gain_per_cost={pol.min_info_gain_per_cost:.4g}."
            )

    ranked = tuple(positive_evals) + (stop_eval,)
    warnings_tuple = tuple(warnings_list)
    req_doc = requirement.document()
    pol_doc = pol.document()
    rec_kind: RecommendedActionKind = (
        "sensor_placement"
        if chosen.kind == "sensor_placement"
        else "support_inspection"
        if chosen.kind == "support_inspection"
        else "no_further_evidence"
    )
    report_body: dict[str, Any] = {
        "schema": ACTIVE_TWIN_REQUEST_SCHEMA,
        "policy_sha256": pol.policy_sha256,
        "current_decision": current_decision,
        "current_pass_probability": current_pass_prob,
        "current_bayes_risk": current_risk,
        "twin_verdict": twin_verdict,
        "refusal_reasons": [],
        "recommended_action_id": chosen.action_id,
        "recommended_action_kind": rec_kind,
        "recommendation_summary": summary,
        "competing_explanations": [s.document() for s in summaries],
        "ranked_actions": [a.document() for a in ranked],
        "requirement": req_doc,
        "policy": pol_doc,
        "warnings": list(warnings_tuple),
        "claim": claim_doc,
    }
    receipt = _sign_report(report_body)
    return ActiveTwinRequestReport(
        schema=ACTIVE_TWIN_REQUEST_SCHEMA,
        policy_sha256=pol.policy_sha256,
        current_decision=current_decision,
        current_pass_probability=current_pass_prob,
        current_bayes_risk=current_risk,
        twin_verdict=twin_verdict,
        refusal_reasons=(),
        recommended_action_id=chosen.action_id,
        recommended_action_kind=rec_kind,
        recommendation_summary=summary,
        competing_explanations=tuple(summaries),
        ranked_actions=ranked,
        requirement=req_doc,
        policy=pol_doc,
        warnings=warnings_tuple,
        claim=claim_doc,
        receipt_sha256=receipt,
    )


def verify_active_twin_report(doc: Mapping[str, Any]) -> tuple[bool, tuple[str, ...]]:
    """Verify schema, keys, epistemic claim fields, and canonical receipt digest."""
    errors: list[str] = []
    if not isinstance(doc, Mapping):
        return False, ("report document must be a mapping",)

    actual_keys = set(doc.keys())
    missing = sorted(_REQUIRED_REPORT_KEYS - actual_keys, key=repr)
    extra = sorted(actual_keys - _REQUIRED_REPORT_KEYS, key=repr)
    if missing:
        errors.append(f"missing required key(s): {', '.join(repr(k) for k in missing)}")
    if extra:
        errors.append(f"unexpected key(s): {', '.join(repr(k) for k in extra)}")

    if doc.get("schema") != ACTIVE_TWIN_REQUEST_SCHEMA:
        errors.append(
            f"schema must be {ACTIVE_TWIN_REQUEST_SCHEMA!r}, got {doc.get('schema')!r}"
        )

    raw_pol_sha = doc.get("policy_sha256")
    if not _is_hex64(raw_pol_sha):
        errors.append("policy_sha256 must be a 64-character lowercase hex string")
    else:
        policy_doc = doc.get("policy")
        if not isinstance(policy_doc, Mapping):
            errors.append("policy must be a mapping")
        else:
            try:
                expected_pol_sha = _sha256_canonical(policy_doc)
            except (
                ContractValidationError,
                TypeError,
                ValueError,
                UnicodeEncodeError,
            ) as exc:
                errors.append(f"policy document is not canonical JSON: {exc}")
            else:
                if not _safe_digest_eq(expected_pol_sha, raw_pol_sha):
                    errors.append(
                        f"policy_sha256 mismatch (expected {expected_pol_sha}, "
                        f"got {raw_pol_sha!r})"
                    )

    if doc.get("current_decision") not in _VALID_DECISIONS:
        errors.append(f"invalid current_decision {doc.get('current_decision')!r}")
    if doc.get("recommended_action_kind") not in _VALID_RECOMMENDED_KINDS:
        errors.append(
            f"invalid recommended_action_kind {doc.get('recommended_action_kind')!r}"
        )

    claim = doc.get("claim")
    if not isinstance(claim, Mapping):
        errors.append("claim must be a mapping")
    else:
        if claim.get("numerical_only") is not True:
            errors.append("claim.numerical_only must be True")
        if claim.get("experimental_validation_tier") != "UNVALIDATED":
            errors.append("claim.experimental_validation_tier must be 'UNVALIDATED'")
        scope = claim.get("scope")
        if not isinstance(scope, str) or not scope.strip():
            errors.append("claim.scope must be a non-empty string")

    raw_receipt = doc.get("receipt_sha256")
    if not isinstance(raw_receipt, str) or not raw_receipt.strip():
        errors.append("receipt_sha256 must be a non-empty string")
    elif not missing and not extra:
        unsigned = {k: v for k, v in doc.items() if k != "receipt_sha256"}
        try:
            expected = _sha256_canonical(unsigned)
        except (
            ContractValidationError,
            TypeError,
            ValueError,
            UnicodeEncodeError,
        ) as exc:
            errors.append(f"active twin report is not canonical JSON: {exc}")
        else:
            if not _safe_digest_eq(expected, raw_receipt):
                errors.append(
                    f"receipt_sha256 mismatch (expected {expected}, got {raw_receipt!r})"
                )

    return len(errors) == 0, tuple(errors)


__all__ = (
    "ACTIVE_TWIN_REQUEST_FILENAME",
    "ACTIVE_TWIN_REQUEST_SCHEMA",
    "ACTIVE_TWIN_SCOPE",
    "MAX_CANDIDATE_ACTIONS",
    "ActionEvaluation",
    "ActiveTwinRequestReport",
    "CandidateMeasurementAction",
    "ExperimentPolicy",
    "HypothesisDecisionSummary",
    "TwinDecisionRequirement",
    "bayes_decision",
    "generate_candidate_sensor_actions",
    "load_candidate_sensors",
    "plan_next_measurement",
    "verify_active_twin_report",
)
