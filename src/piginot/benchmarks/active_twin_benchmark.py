"""Frozen-policy 3-channel active digital twin benchmark.

Evaluates decision-driven active measurement planning (``decision_voi``) against
equal-cost information gain (``information_gain_matched``), unconditional
fourth-channel acquisition (``always_fourth_channel``), and stopping immediately
(``never_ask``) across a set of 3-channel observations with a held-out 4th channel
and known physical support configuration.

All benchmark reports are numerical verification or retrospective evaluation
analyses only (ASME V&V 10 epistemic tier ``"UNVALIDATED"``). Never leak the
held-out 4th channel reading value into planning: candidate sensor actions
always pass ``value=0.0``.
"""

from __future__ import annotations

import copy
import hashlib
import hmac
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Final, TypeGuard

import numpy as np

from piginot.contracts.canonical import canonical_json_bytes
from piginot.contracts.errors import ContractValidationError
from piginot.geometry.mesh3d import make_brick_tet4_mesh
from piginot.identify.contracts import (
    ObservationError,
    SensorObservation,
    SensorReading,
)
from piginot.identify.experiment_planner import (
    CandidateMeasurementAction,
    ExperimentPolicy,
    TwinDecisionRequirement,
    plan_next_measurement,
)
from piginot.identify.response import (
    LinearPartModel,
    SensorOperator,
    build_sensor_operator,
    von_mises_from_voigt,
)
from piginot.identify.sensor_twin import (
    Hypothesis,
    TwinSettings,
    combined_response,
    simulate_readings,
)

ACTIVE_TWIN_BENCHMARK_SCHEMA: Final[str] = "formamech.active-twin-benchmark-v1"
ACTIVE_TWIN_BENCHMARK_FILENAME: Final[str] = "benchmarks/active_twin_benchmark.json"
ACTIVE_TWIN_BENCHMARK_SCOPE: Final[str] = (
    "Equal-cost frozen-policy benchmark of decision-driven 3-channel active "
    "digital twin measurement planning against matched-budget information gain, "
    "always-read-fourth-channel, and never-ask baselines. Synthetic LinearPartModel "
    "runs evaluate linear-elastic FEM surrogates under stated supports and noise; "
    "retrospective SUM4Re replays re-score recorded laboratory beam datasets using "
    "a split-calibrated model. All outputs are numerical verification or "
    "retrospective evaluation only and do not establish blind experimental "
    "validation (experimental_validation_tier remains UNVALIDATED)."
)

_ACTION_FOURTH: Final[str] = "fourth_channel"
_ACTION_SUPPORT: Final[str] = "support_inspection"
_ACTION_STOP: Final[str] = "no_further_evidence"
_POLICY_ORDER: Final[tuple[str, ...]] = (
    "decision_voi",
    "information_gain_matched",
    "always_fourth_channel",
    "never_ask",
)
_HEX64_CHARS: Final[frozenset[str]] = frozenset("0123456789abcdef")
_REQUIRED_BENCHMARK_KEYS: Final[frozenset[str]] = frozenset(
    {
        "schema",
        "dataset_label",
        "split_label",
        "retrospective",
        "moments",
        "policy_sha256",
        "requirement",
        "policy",
        "action_costs",
        "policies",
        "moment_summaries",
        "claim",
        "receipt_sha256",
    }
)
_BUDGET_TOL: Final[float] = 1.0e-12


def _sha256_canonical(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def _is_hex64(value: object) -> TypeGuard[str]:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(ch in _HEX64_CHARS for ch in value)
    )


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


def _sensor_layout_key(
    readings: Sequence[SensorReading],
) -> tuple[
    tuple[
        str,
        tuple[float, float, float],
        tuple[float, float, float],
        float,
    ],
    ...,
]:
    return tuple(
        (r.kind, r.position_mm, r.direction, float(r.gage_length_mm)) for r in readings
    )


def _safe_digest_eq(expected_hex: str, candidate: str) -> bool:
    try:
        return hmac.compare_digest(
            expected_hex.encode("ascii"), candidate.encode("utf-8")
        )
    except UnicodeEncodeError:
        return False


@dataclass(frozen=True, slots=True)
class ActiveTwinMoment:
    """Single 3-channel evaluation moment paired with a held-out 4th channel."""

    moment_id: str
    initial_obs: SensorObservation
    fourth_channel_reading: SensorReading
    true_support_index: int
    true_peak_von_mises_mpa: float
    true_max_displacement_mm: float | None = None
    holdout_channel_id: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.moment_id, str) or not self.moment_id.strip():
            raise ObservationError("moment_id must be a non-empty string")
        if isinstance(self.true_support_index, bool) or not isinstance(
            self.true_support_index, int
        ):
            raise ObservationError("true_support_index must be an integer")
        if self.true_support_index < 0:
            raise ObservationError("true_support_index must be >= 0")
        peak = _require_finite_float(
            self.true_peak_von_mises_mpa,
            f"moment {self.moment_id!r} true_peak_von_mises_mpa",
            non_negative=True,
        )
        max_disp: float | None = None
        if self.true_max_displacement_mm is not None:
            max_disp = _require_finite_float(
                self.true_max_displacement_mm,
                f"moment {self.moment_id!r} true_max_displacement_mm",
                non_negative=True,
            )
        existing_ids = {r.sensor_id for r in self.initial_obs.readings}
        if self.fourth_channel_reading.sensor_id in existing_ids:
            raise ObservationError(
                f"moment {self.moment_id!r} fourth_channel_reading sensor_id "
                f"{self.fourth_channel_reading.sensor_id!r} duplicates an initial channel"
            )
        object.__setattr__(self, "true_peak_von_mises_mpa", peak)
        object.__setattr__(self, "true_max_displacement_mm", max_disp)
        if not self.holdout_channel_id:
            object.__setattr__(
                self, "holdout_channel_id", self.fourth_channel_reading.sensor_id
            )


@dataclass(frozen=True, slots=True)
class PolicyMetrics:
    """Aggregate decision-loss and cost metrics for one benchmark policy."""

    policy_name: str
    moments: int
    wrong_decisions: int
    wrong_decision_rate: float
    false_passes: int
    false_pass_rate: float
    false_fails: int
    false_fail_rate: float
    unresolved: int
    unresolved_rate: float
    resolved_correct: int
    resolved_correct_rate: float
    mean_measurement_cost: float
    total_measurement_cost: float
    mean_bayes_risk: float
    action_counts: Mapping[str, int]

    def document(self) -> dict[str, Any]:
        return {
            "policy_name": self.policy_name,
            "moments": self.moments,
            "wrong_decisions": self.wrong_decisions,
            "wrong_decision_rate": self.wrong_decision_rate,
            "false_passes": self.false_passes,
            "false_pass_rate": self.false_pass_rate,
            "false_fails": self.false_fails,
            "false_fail_rate": self.false_fail_rate,
            "unresolved": self.unresolved,
            "unresolved_rate": self.unresolved_rate,
            "resolved_correct": self.resolved_correct,
            "resolved_correct_rate": self.resolved_correct_rate,
            "mean_measurement_cost": self.mean_measurement_cost,
            "total_measurement_cost": self.total_measurement_cost,
            "mean_bayes_risk": self.mean_bayes_risk,
            "action_counts": {k: int(v) for k, v in sorted(self.action_counts.items())},
        }


@dataclass(frozen=True, slots=True)
class ActiveTwinBenchmarkReport:
    """Signed report comparing frozen-policy active twin strategies."""

    schema: str
    dataset_label: str
    split_label: str
    retrospective: bool
    moments: int
    policy_sha256: str
    requirement: Mapping[str, Any]
    policy: Mapping[str, Any]
    action_costs: Mapping[str, float]
    policies: tuple[PolicyMetrics, ...]
    moment_summaries: tuple[Mapping[str, Any], ...]
    claim: Mapping[str, Any]
    receipt_sha256: str

    def document(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "dataset_label": self.dataset_label,
            "split_label": self.split_label,
            "retrospective": self.retrospective,
            "moments": self.moments,
            "policy_sha256": self.policy_sha256,
            "requirement": copy.deepcopy(dict(self.requirement)),
            "policy": copy.deepcopy(dict(self.policy)),
            "action_costs": copy.deepcopy(dict(self.action_costs)),
            "policies": [p.document() for p in self.policies],
            "moment_summaries": [copy.deepcopy(dict(s)) for s in self.moment_summaries],
            "claim": copy.deepcopy(dict(self.claim)),
            "receipt_sha256": self.receipt_sha256,
        }


def _realized_outcome(
    decision: str, true_pass: bool, policy: ExperimentPolicy
) -> tuple[str, float]:
    """Return ``(bucket, realized_loss)`` for a realized decision."""
    if decision == "PASS":
        if true_pass:
            return "correct", 0.0
        return "false_pass", policy.false_pass_cost
    if decision == "FAIL":
        if not true_pass:
            return "correct", 0.0
        return "false_fail", policy.false_fail_cost
    return "unresolved", policy.unresolved_cost


def evaluate_active_twin_policies(
    models: Sequence[LinearPartModel],
    hypotheses: Sequence[Hypothesis],
    moments: Sequence[ActiveTwinMoment],
    *,
    requirement: TwinDecisionRequirement,
    policy: ExperimentPolicy,
    fourth_channel_cost: float = 1.0,
    support_inspection_cost: float = 1.0,
    settings: TwinSettings | None = None,
    dataset_label: str = "synthetic-3d-beam",
    split_label: str = "builtin",
    retrospective: bool = False,
) -> ActiveTwinBenchmarkReport:
    """Evaluate four active-twin policies under matched measurement budget.

    Compares ``decision_voi``, ``information_gain_matched`` (at most one action
    per moment, spending at most ``decision_voi``'s total measurement cost),
    ``always_fourth_channel``, and ``never_ask``. ``mean_bayes_risk`` reports
    the mean realized ``decision_loss + action_cost`` across all moments;
    ``mean_measurement_cost`` isolates the action cost alone.
    """
    if not models:
        raise ObservationError("at least one LinearPartModel is required")
    if not hypotheses:
        raise ObservationError("at least one Hypothesis is required")
    if not moments:
        raise ObservationError("at least one ActiveTwinMoment is required")
    c_fourth = _require_finite_float(
        fourth_channel_cost, "fourth_channel_cost", positive=True
    )
    c_support = _require_finite_float(
        support_inspection_cost, "support_inspection_cost", positive=True
    )
    if policy.mode != "decision_voi":
        raise ObservationError(
            "evaluate_active_twin_policies requires policy.mode == 'decision_voi'"
        )
    if not isinstance(dataset_label, str) or not dataset_label.strip():
        raise ObservationError("dataset_label must be a non-empty string")
    if not isinstance(split_label, str) or not split_label.strip():
        raise ObservationError("split_label must be a non-empty string")

    seen_ids: set[str] = set()
    valid_supports = {h.support_index for h in hypotheses}
    for m in moments:
        if m.moment_id in seen_ids:
            raise ObservationError(f"duplicate moment_id {m.moment_id!r}")
        seen_ids.add(m.moment_id)
        if m.true_support_index >= len(models):
            raise ObservationError(
                f"moment {m.moment_id!r} true_support_index {m.true_support_index} "
                f"out of range for {len(models)} model(s)"
            )
        if m.true_support_index not in valid_supports:
            raise ObservationError(
                f"moment {m.moment_id!r} true_support_index {m.true_support_index} "
                "has no matching hypothesis"
            )
        if requirement.max_displacement_mm_limit is not None and (
            m.true_max_displacement_mm is None
            or not math.isfinite(m.true_max_displacement_mm)
        ):
            raise ObservationError(
                f"moment {m.moment_id!r} must provide finite "
                "true_max_displacement_mm when "
                "requirement.max_displacement_mm_limit is set"
            )

    cfg = settings or TwinSettings()
    ref_mesh = models[0].mesh
    op_cache: dict[
        tuple[
            tuple[str, tuple[float, float, float], tuple[float, float, float], float],
            ...,
        ],
        SensorOperator,
    ] = {}

    def _get_operator(readings: Sequence[SensorReading]) -> SensorOperator:
        key = _sensor_layout_key(readings)
        op = op_cache.get(key)
        if op is None:
            op = build_sensor_operator(ref_mesh, readings)
            op_cache[key] = op
        return op

    support_hyps_cache: dict[int, tuple[Hypothesis, ...]] = {
        s_idx: tuple(h for h in hypotheses if h.support_index == s_idx)
        for s_idx in valid_supports
    }

    action_costs: dict[str, float] = {
        _ACTION_FOURTH: c_fourth,
        _ACTION_SUPPORT: c_support,
        _ACTION_STOP: 0.0,
    }

    @dataclass
    class _MomentEval:
        moment: ActiveTwinMoment
        op3: SensorOperator
        true_pass: bool
        initial_decision: str
        initial_pass_probability: float | None
        initial_bayes_risk: float | None
        twin_verdict: str
        refused: bool
        voi_action: str
        ig_per_cost: dict[str, float]

    moment_evals: list[_MomentEval] = []
    for m in moments:
        op3 = _get_operator(m.initial_obs.readings)
        # Never leak m.fourth_channel_reading.value into planning.
        value_free_fourth = replace(m.fourth_channel_reading, value=0.0)
        menu = (
            CandidateMeasurementAction(
                action_id=_ACTION_FOURTH,
                kind="sensor_placement",
                label=f"Read held-out channel {m.fourth_channel_reading.sensor_id}",
                cost=c_fourth,
                sensor=value_free_fourth,
            ),
            CandidateMeasurementAction(
                action_id=_ACTION_SUPPORT,
                kind="support_inspection",
                label="Inspect physical support configuration",
                cost=c_support,
            ),
            CandidateMeasurementAction(
                action_id=_ACTION_STOP,
                kind="no_further_evidence",
                label="Take no further measurement",
                cost=0.0,
            ),
        )
        plan_report = plan_next_measurement(
            models,
            op3,
            m.initial_obs,
            hypotheses,
            requirement=requirement,
            policy=policy,
            candidate_actions=menu,
            settings=cfg,
            auto_generate_surface_candidates=False,
        )
        refused = plan_report.recommended_action_id == "model_refused"
        voi_action = _ACTION_STOP if refused else plan_report.recommended_action_id
        ig_map: dict[str, float] = {}
        for ev in plan_report.ranked_actions:
            if ev.action_id in (_ACTION_FOURTH, _ACTION_SUPPORT):
                ig_map[ev.action_id] = float(ev.info_gain_per_cost or 0.0)

        true_pass = m.true_peak_von_mises_mpa <= requirement.stress_limit_mpa and (
            requirement.max_displacement_mm_limit is None
            or (
                m.true_max_displacement_mm is not None
                and m.true_max_displacement_mm <= requirement.max_displacement_mm_limit
            )
        )
        moment_evals.append(
            _MomentEval(
                moment=m,
                op3=op3,
                true_pass=true_pass,
                initial_decision=plan_report.current_decision,
                initial_pass_probability=plan_report.current_pass_probability,
                initial_bayes_risk=plan_report.current_bayes_risk,
                twin_verdict=plan_report.twin_verdict,
                refused=refused,
                voi_action=voi_action,
                ig_per_cost=ig_map,
            )
        )

    post_cache: dict[tuple[str, str], tuple[str, float]] = {}

    def _post_action_decision(me: _MomentEval, action_id: str) -> tuple[str, float]:
        key = (me.moment.moment_id, action_id)
        cached = post_cache.get(key)
        if cached is not None:
            return cached
        if action_id == _ACTION_STOP or me.refused:
            res = (me.initial_decision, 0.0)
        elif action_id == _ACTION_FOURTH:
            readings4 = (
                *me.moment.initial_obs.readings,
                me.moment.fourth_channel_reading,
            )
            obs4 = SensorObservation(
                readings=readings4,
                source=me.moment.initial_obs.source,
                noise_estimate=me.moment.initial_obs.noise_estimate,
            )
            op4 = _get_operator(readings4)
            rep4 = plan_next_measurement(
                models,
                op4,
                obs4,
                hypotheses,
                requirement=requirement,
                policy=policy,
                candidate_actions=(),
                settings=cfg,
                auto_generate_surface_candidates=False,
            )
            res = (rep4.current_decision, c_fourth)
        elif action_id == _ACTION_SUPPORT:
            hyps_s = support_hyps_cache[me.moment.true_support_index]
            rep_s = plan_next_measurement(
                models,
                me.op3,
                me.moment.initial_obs,
                hyps_s,
                requirement=requirement,
                policy=policy,
                candidate_actions=(),
                settings=cfg,
                auto_generate_surface_candidates=False,
            )
            res = (rep_s.current_decision, c_support)
        else:
            raise ObservationError(f"unknown action_id {action_id!r}")
        post_cache[key] = res
        return res

    # Policy 1: decision_voi
    voi_actions = [me.voi_action for me in moment_evals]
    voi_budget = sum(action_costs[act] for act in voi_actions)

    # Policy 2: information_gain_matched (at most 1 action per moment, cost <= voi_budget)
    ig_candidates: list[tuple[float, float, str, str, int]] = []
    for idx, me in enumerate(moment_evals):
        if me.refused:
            continue
        for act_id in (_ACTION_FOURTH, _ACTION_SUPPORT):
            rate = me.ig_per_cost.get(act_id, 0.0)
            if rate > 0.0:
                ig_candidates.append(
                    (-rate, action_costs[act_id], me.moment.moment_id, act_id, idx)
                )
    ig_candidates.sort()
    ig_actions = [_ACTION_STOP] * len(moment_evals)
    spent = 0.0
    for _neg_rate, cost, _mid, act_id, idx in ig_candidates:
        if ig_actions[idx] != _ACTION_STOP:
            continue
        if spent + cost <= voi_budget + _BUDGET_TOL:
            ig_actions[idx] = act_id
            spent += cost

    # Policy 3 & 4: always_fourth_channel and never_ask
    always4_actions = [
        _ACTION_STOP if me.refused else _ACTION_FOURTH for me in moment_evals
    ]
    never_actions = [_ACTION_STOP] * len(moment_evals)

    policy_assignments: dict[str, list[str]] = {
        "decision_voi": voi_actions,
        "information_gain_matched": ig_actions,
        "always_fourth_channel": always4_actions,
        "never_ask": never_actions,
    }

    n_moments = len(moment_evals)
    policy_metrics_list: list[PolicyMetrics] = []
    per_moment_actions: list[dict[str, dict[str, Any]]] = [{} for _ in range(n_moments)]

    for policy_name in _POLICY_ORDER:
        assigned = policy_assignments[policy_name]
        false_passes = 0
        false_fails = 0
        unresolved = 0
        resolved_correct = 0
        total_cost = 0.0
        total_risk = 0.0
        counts: dict[str, int] = {
            _ACTION_FOURTH: 0,
            _ACTION_SUPPORT: 0,
            _ACTION_STOP: 0,
        }
        for idx, (me, act_id) in enumerate(zip(moment_evals, assigned, strict=True)):
            dec, cost = _post_action_decision(me, act_id)
            bucket, loss = _realized_outcome(dec, me.true_pass, policy)
            if bucket == "correct":
                resolved_correct += 1
            elif bucket == "false_pass":
                false_passes += 1
            elif bucket == "false_fail":
                false_fails += 1
            else:
                unresolved += 1
            counts[act_id] = counts.get(act_id, 0) + 1
            total_cost += cost
            moment_total_risk = loss + cost
            total_risk += moment_total_risk
            per_moment_actions[idx][policy_name] = {
                "action_id": act_id,
                "cost": float(cost),
                "decision": dec,
                "realized_loss": float(loss),
                "total_risk": float(moment_total_risk),
            }

        wrong = false_passes + false_fails
        policy_metrics_list.append(
            PolicyMetrics(
                policy_name=policy_name,
                moments=n_moments,
                wrong_decisions=wrong,
                wrong_decision_rate=wrong / n_moments,
                false_passes=false_passes,
                false_pass_rate=false_passes / n_moments,
                false_fails=false_fails,
                false_fail_rate=false_fails / n_moments,
                unresolved=unresolved,
                unresolved_rate=unresolved / n_moments,
                resolved_correct=resolved_correct,
                resolved_correct_rate=resolved_correct / n_moments,
                mean_measurement_cost=total_cost / n_moments,
                total_measurement_cost=total_cost,
                mean_bayes_risk=total_risk / n_moments,
                action_counts=counts,
            )
        )

    moment_summaries: list[dict[str, Any]] = []
    for idx, me in enumerate(moment_evals):
        moment_summaries.append(
            {
                "moment_id": me.moment.moment_id,
                "holdout_channel_id": me.moment.holdout_channel_id,
                "true_support_index": me.moment.true_support_index,
                "true_peak_von_mises_mpa": me.moment.true_peak_von_mises_mpa,
                "true_max_displacement_mm": me.moment.true_max_displacement_mm,
                "true_pass": me.true_pass,
                "initial_decision": me.initial_decision,
                "initial_pass_probability": me.initial_pass_probability,
                "initial_bayes_risk": me.initial_bayes_risk,
                "twin_verdict": me.twin_verdict,
                "info_gain_per_cost": {
                    k: float(v) for k, v in sorted(me.ig_per_cost.items())
                },
                "actions": per_moment_actions[idx],
            }
        )

    claim_doc: dict[str, Any] = {
        "numerical_only": True,
        "experimental_validation_tier": "UNVALIDATED",
        "scope": ACTIVE_TWIN_BENCHMARK_SCOPE,
    }
    req_doc = requirement.document()
    pol_doc = policy.document()
    pol_sha = policy.policy_sha256
    unsigned: dict[str, Any] = {
        "schema": ACTIVE_TWIN_BENCHMARK_SCHEMA,
        "dataset_label": dataset_label,
        "split_label": split_label,
        "retrospective": bool(retrospective),
        "moments": n_moments,
        "policy_sha256": pol_sha,
        "requirement": req_doc,
        "policy": pol_doc,
        "action_costs": action_costs,
        "policies": [p.document() for p in policy_metrics_list],
        "moment_summaries": moment_summaries,
        "claim": claim_doc,
    }
    receipt = _sha256_canonical(unsigned)
    return ActiveTwinBenchmarkReport(
        schema=ACTIVE_TWIN_BENCHMARK_SCHEMA,
        dataset_label=dataset_label,
        split_label=split_label,
        retrospective=bool(retrospective),
        moments=n_moments,
        policy_sha256=pol_sha,
        requirement=req_doc,
        policy=pol_doc,
        action_costs=action_costs,
        policies=tuple(policy_metrics_list),
        moment_summaries=tuple(moment_summaries),
        claim=claim_doc,
        receipt_sha256=receipt,
    )


def run_builtin_active_twin_benchmark(
    *,
    moments: int = 12,
    fourth_channel_cost: float = 1.0,
    support_inspection_cost: float = 1.0,
    policy: ExperimentPolicy | None = None,
    seed: int = 0,
) -> ActiveTwinBenchmarkReport:
    """Run the fast built-in 3D steel beam 3-channel active twin benchmark."""
    if isinstance(moments, bool) or not isinstance(moments, int):
        raise ObservationError("moments must be an integer")
    if not (6 <= moments <= 64):
        raise ObservationError("moments must satisfy 6 <= moments <= 64")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ObservationError("seed must be a non-negative integer")

    mesh = make_brick_tet4_mesh(120.0, 12.0, 12.0, nx=8, ny=2, nz=2)
    m_cant = LinearPartModel(mesh, 210_000.0, 0.3, ("x_min",))
    m_prop = LinearPartModel(mesh, 210_000.0, 0.3, ("x_min", "x_max:z"))
    models = (m_cant, m_prop)
    hypotheses = (
        Hypothesis("H0_cant", 0, m_cant.clamped_faces, ("z_max",), "pressure"),
        Hypothesis("H1_prop", 1, m_prop.clamped_faces, ("z_max",), "pressure"),
    )

    sigma = 1.2e-4
    # Three initial gages sit near the clamped root where both supports hog;
    # CH4 near the propped tip cleanly separates cantilever vs. propped tip.
    sensor_xs = (12.0, 18.0, 24.0, 90.0)
    template_sensors = [
        SensorReading(
            sensor_id=f"CH{i + 1}",
            kind="strain",
            position_mm=(x, 6.0, 0.0),
            direction=(1.0, 0.0, 0.0),
            value=0.0,
            sigma=sigma,
            gage_length_mm=6.0,
        )
        for i, x in enumerate(sensor_xs)
    ]
    op4 = build_sensor_operator(mesh, template_sensors)
    requirement = TwinDecisionRequirement(
        allowable_von_mises_mpa=275.0,
        safety_factor_target=1.5,
    )
    pol = policy or ExperimentPolicy(
        mode="decision_voi",
        false_pass_cost=30.0,
        false_fail_cost=10.0,
        unresolved_cost=4.0,
        mc_outer_samples=64,
        stress_draws_per_hypothesis=256,
        seed=0,
    )
    settings = TwinSettings(
        noise_sigma_strain=sigma,
        model_error_fraction=0.02,
        draws=128,
        seed=0,
    )

    # Split moments into 1/3 clear-PASS, 1/3 clear-FAIL, 1/3 safety-critical ambiguous.
    n_pass = moments // 3
    n_fail = moments // 3
    n_ambig = moments - n_pass - n_fail
    rng = np.random.default_rng(seed)

    built_moments: list[ActiveTwinMoment] = []
    idx = 0

    def _make_moment(
        tag: str,
        support_index: int,
        pressure_mpa: float,
        noise_scale: float,
    ) -> ActiveTwinMoment:
        nonlocal idx
        h = hypotheses[support_index]
        model = models[support_index]
        clean = simulate_readings(model, op4, h.columns, [pressure_mpa])
        noisy = clean + rng.normal(0.0, noise_scale * sigma, size=4)
        u_true, s_true = combined_response(model, h.columns, [pressure_mpa])
        peak_vm = float(np.max(von_mises_from_voigt(s_true)))
        max_disp = float(np.max(np.linalg.norm(u_true.reshape(-1, 3), axis=1)))
        readings3 = tuple(
            replace(template_sensors[j], value=float(noisy[j])) for j in range(3)
        )
        ch4 = replace(template_sensors[3], value=float(noisy[3]))
        mid = f"{tag}_{idx:02d}"
        idx += 1
        return ActiveTwinMoment(
            moment_id=mid,
            initial_obs=SensorObservation(
                readings=readings3,
                source={"benchmark": "builtin-3d-beam", "regime": tag},
            ),
            fourth_channel_reading=ch4,
            true_support_index=support_index,
            true_peak_von_mises_mpa=peak_vm,
            true_max_displacement_mm=max_disp,
            holdout_channel_id="CH4",
        )

    for k in range(n_pass):
        if k % 2 == 0:
            p_mpa = float(rng.uniform(0.30, 0.42))
            built_moments.append(_make_moment("clear_pass", 0, p_mpa, 0.08))
        else:
            p_mpa = float(rng.uniform(1.25, 1.65))
            built_moments.append(_make_moment("clear_pass", 1, p_mpa, 0.08))

    for k in range(n_fail):
        if k % 2 == 0:
            p_mpa = float(rng.uniform(2.25, 2.50))
            built_moments.append(_make_moment("clear_fail", 0, p_mpa, 0.05))
        else:
            p_mpa = float(rng.uniform(8.90, 9.50))
            built_moments.append(_make_moment("clear_fail", 1, p_mpa, 0.05))

    for k in range(n_ambig):
        if k % 2 == 0:
            # Cantilever at ~189-204 MPa (FAIL vs. SF=1.5 limit 183.3 MPa, yet
            # strictly elastic below 275.0 MPa yield so no REFUSED breach fires).
            p_mpa = float(rng.uniform(1.85, 2.00))
            built_moments.append(_make_moment("ambiguous", 0, p_mpa, 0.02))
        else:
            # Propped tip at ~161-172 MPa (PASS, < 183.3 MPa) where near-root
            # channels leave the safety decision unresolved until CH4 resolves it.
            p_mpa = float(rng.uniform(6.40, 6.85))
            built_moments.append(_make_moment("ambiguous", 1, p_mpa, 0.02))

    return evaluate_active_twin_policies(
        models,
        hypotheses,
        built_moments,
        requirement=requirement,
        policy=pol,
        fourth_channel_cost=fourth_channel_cost,
        support_inspection_cost=support_inspection_cost,
        settings=settings,
        dataset_label="synthetic-3d-beam",
        split_label="builtin",
        retrospective=False,
    )


def verify_active_twin_benchmark_report(
    doc: Mapping[str, Any],
) -> tuple[bool, tuple[str, ...]]:
    """Verify schema, keys, policy hash, epistemic claim, and canonical digest."""
    errors: list[str] = []
    if not isinstance(doc, Mapping):
        return False, ("benchmark report document must be a mapping",)

    actual_keys = set(doc.keys())
    missing = sorted(_REQUIRED_BENCHMARK_KEYS - actual_keys, key=repr)
    extra = sorted(actual_keys - _REQUIRED_BENCHMARK_KEYS, key=repr)
    if missing:
        errors.append(f"missing required key(s): {', '.join(repr(k) for k in missing)}")
    if extra:
        errors.append(f"unexpected key(s): {', '.join(repr(k) for k in extra)}")

    if doc.get("schema") != ACTIVE_TWIN_BENCHMARK_SCHEMA:
        errors.append(
            f"schema must be {ACTIVE_TWIN_BENCHMARK_SCHEMA!r}, got {doc.get('schema')!r}"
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
            expected_receipt = _sha256_canonical(unsigned)
        except (
            ContractValidationError,
            TypeError,
            ValueError,
            UnicodeEncodeError,
        ) as exc:
            errors.append(f"benchmark report is not canonical JSON: {exc}")
        else:
            if not _safe_digest_eq(expected_receipt, raw_receipt):
                errors.append(
                    f"receipt_sha256 mismatch (expected {expected_receipt}, "
                    f"got {raw_receipt!r})"
                )

    return len(errors) == 0, tuple(errors)


__all__ = (
    "ACTIVE_TWIN_BENCHMARK_FILENAME",
    "ACTIVE_TWIN_BENCHMARK_SCHEMA",
    "ACTIVE_TWIN_BENCHMARK_SCOPE",
    "ActiveTwinBenchmarkReport",
    "ActiveTwinMoment",
    "PolicyMetrics",
    "evaluate_active_twin_policies",
    "run_builtin_active_twin_benchmark",
    "verify_active_twin_benchmark_report",
)
