"""Decision-quality benchmark suite and exact Study 5 combinatorial replay.

Two complementary, epistemically bounded tracks:

- **Track 1 — Exact Study 5 replay** (:func:`replay_study5_deepjeb`): loads the
  committed 45-bracket DeepJEB summary, computes exact subset winner-capture
  rates via ``math.comb`` (zero Monte Carlo variance), and replays the 85 kN
  threshold decision through the real :func:`run_decision_engine`. The saved
  Study 5 summary lacks per-bracket elastic FEM predictions; that limitation is
  disclosed directly in the report.
- **Track 2 — Calibrated multi-fidelity pools** (:func:`generate_calibrated_mf_pools`,
  :func:`run_decision_quality_benchmark`): simulates correlated model/elastic
  errors with rare ``14_107``-style model under-prediction outliers and evaluates
  selection policies under matched wall-clock budgets.

All outputs are numerical verification analyses only (ASME V&V 10 epistemic
tier ``"UNVALIDATED"``); simulated pools are never physical experiments.
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final

import numpy as np

from piginot.active.decision_engine import (
    ChallengerConfig,
    DecisionReport,
    SelectionPolicy,
    TableScreeningOracle,
    TableVerificationOracle,
    run_decision_engine,
)
from piginot.certify.decision_contract import (
    CandidateSpec,
    DecisionBudget,
    DecisionContract,
    DecisionContractError,
    DecisionObjective,
    DecisionRequirement,
    DecisionStatus,
    EvidenceSource,
    FidelityEstimate,
    FidelityTier,
    HighFidelityResult,
    ObjectiveSense,
    check_candidate_feasibility,
)
from piginot.contracts.canonical import canonical_json_bytes

DECISION_BENCHMARK_SCHEMA: Final = "formamech.decision-quality-benchmark-v1"
STUDY5_REPLAY_SCHEMA: Final = "formamech.study5-decision-replay-v1"
STUDY5_VERTICAL_LOAD_N: Final = 35_585.77
DEFAULT_STUDY5_SUMMARY_PATH: Final[Path] = (
    Path(__file__).resolve().parents[3]
    / "docs"
    / "assets"
    / "studies_3d"
    / "study5_bracket_judge_3d_summary.json"
)
DEFAULT_BENCHMARK_POLICIES: Final[tuple[SelectionPolicy, ...]] = (
    SelectionPolicy.RANDOM,
    SelectionPolicy.TOP_K_MODEL,
    SelectionPolicy.UCB_CONFORMAL,
    SelectionPolicy.TOP_K_MID_FIDELITY,
    SelectionPolicy.CHALLENGER_DISAGREEMENT,
    SelectionPolicy.UNVERIFIED_SURROGATE,
)

_BENCHMARK_SCOPE: Final[str] = (
    "Decision-quality benchmark results are numerical verification analyses over "
    "committed Study 5 numerical replays and calibrated synthetic multi-fidelity "
    "pools. They do not establish physical experimental validation "
    "(experimental_validation_tier remains UNVALIDATED; physical validation is "
    "earned separately via validate.experimental_vv10)."
)
_STUDY5_NOTE: Final[str] = (
    "Committed Study 5 summary JSON contains per-bracket neural-operator estimates, "
    "conformal bands, and phase-field solver breaking loads, plus aggregate error "
    "metrics, but lacks per-bracket elastic FEM predictions. Multi-fidelity "
    "mid-tier comparisons therefore require Track 2 calibrated numerical pools "
    "(not physical experiments) or fresh per-bracket elastic solves."
)
_DEFAULT_BAND_LOG_WIDTH: Final = 0.2173574994023465
_DEFAULT_BAND_COVERAGE: Final = 0.90
_STUDY5_MODEL_MEDIAN_ERR: Final = 0.038087780490483
_STUDY5_ELASTIC_MEDIAN_ERR: Final = 0.0360112817114393
_NORMAL_QUARTILE: Final = 0.6744897501960817
_DEFAULT_CHALLENGER_CONFIG: Final = ChallengerConfig()
_MIN_DENOM: Final = 1.0e-12
_HEX64_CHARS: Final = frozenset("0123456789abcdef")

_MODEL_POLICIES: Final = frozenset(
    {
        SelectionPolicy.TOP_K_MODEL,
        SelectionPolicy.UCB_CONFORMAL,
        SelectionPolicy.CHALLENGER_DISAGREEMENT,
        SelectionPolicy.UNVERIFIED_SURROGATE,
    }
)
_MID_POLICIES: Final = frozenset(
    {
        SelectionPolicy.TOP_K_MID_FIDELITY,
        SelectionPolicy.CHALLENGER_DISAGREEMENT,
    }
)


def _sha256_doc(doc: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json_bytes(doc)).hexdigest()


def _strict_int(value: object, label: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise DecisionContractError(f"{label} must be an integer")
    if value < minimum:
        raise DecisionContractError(f"{label} must be >= {minimum}")
    return value


def _finite_float(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DecisionContractError(f"{label} must be a number")
    num = float(value)
    if not math.isfinite(num):
        raise DecisionContractError(f"{label} must be finite")
    return num


def _positive_float(value: object, label: str) -> float:
    num = _finite_float(value, label)
    if not num > 0.0:
        raise DecisionContractError(f"{label} must be strictly positive")
    return num


def _is_hex64(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(ch in _HEX64_CHARS for ch in value)
    )


@dataclass(frozen=True, slots=True)
class Study5SubsetCell:
    """Exact combinatorial winner-capture count for one ``(pool_size, shortlist)``."""

    pool_size: int
    shortlist: int
    hits: int
    total: int
    capture_rate: float

    def document(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "pool_size": self.pool_size,
            "shortlist": self.shortlist,
            "hits": self.hits,
            "total": self.total,
            "capture_rate": self.capture_rate,
        }


@dataclass(frozen=True, slots=True)
class Study5ThresholdOutcome:
    """Outcome of replaying the Study 5 threshold decision at one HF solve budget."""

    budget_solves: int
    threshold_n: float
    status: str
    best_verified_id: str | None
    best_verified_load_n: float | None
    initial_straddler_count: int
    remaining_straddler_ids: tuple[str, ...]
    shortfall_fraction: float
    verified_ids: tuple[str, ...]

    def document(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "budget_solves": self.budget_solves,
            "threshold_n": self.threshold_n,
            "status": self.status,
            "best_verified_id": self.best_verified_id,
            "best_verified_load_n": self.best_verified_load_n,
            "initial_straddler_count": self.initial_straddler_count,
            "remaining_straddler_ids": list(self.remaining_straddler_ids),
            "shortfall_fraction": self.shortfall_fraction,
            "verified_ids": list(self.verified_ids),
        }


@dataclass(frozen=True, slots=True)
class Study5ReplayReport:
    """Exact combinatorial and threshold replay over the committed Study 5 summary."""

    summary_path: str
    bracket_count: int
    within_band_count: int
    solver_winner_name: str
    solver_winner_load_n: float
    solver_winner_model_rank: int
    model_leader_name: str
    model_leader_solver_load_n: float
    subset_table: tuple[Study5SubsetCell, ...]
    threshold_n: float
    threshold_outcomes: Mapping[int, Study5ThresholdOutcome]
    elastic_predictions_available: bool
    note: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "subset_table", tuple(self.subset_table))
        ordered = {
            k: self.threshold_outcomes[k] for k in sorted(self.threshold_outcomes)
        }
        object.__setattr__(self, "threshold_outcomes", MappingProxyType(ordered))

    def _unsigned_document(self) -> dict[str, Any]:
        return {
            "schema": STUDY5_REPLAY_SCHEMA,
            "summary_path": self.summary_path,
            "bracket_count": self.bracket_count,
            "within_band_count": self.within_band_count,
            "solver_winner_name": self.solver_winner_name,
            "solver_winner_load_n": self.solver_winner_load_n,
            "solver_winner_model_rank": self.solver_winner_model_rank,
            "model_leader_name": self.model_leader_name,
            "model_leader_solver_load_n": self.model_leader_solver_load_n,
            "subset_table": [c.document() for c in self.subset_table],
            "threshold_n": self.threshold_n,
            "threshold_outcomes": {
                str(k): v.document() for k, v in self.threshold_outcomes.items()
            },
            "elastic_predictions_available": self.elastic_predictions_available,
            "note": self.note,
            "claim": {
                "numerical_only": True,
                "experimental_validation_tier": "UNVALIDATED",
                "scope": _BENCHMARK_SCOPE,
            },
        }

    @property
    def replay_sha256(self) -> str:
        """SHA-256 hex digest of the canonical unsigned Study 5 replay document."""
        return _sha256_doc(self._unsigned_document())

    def document(self) -> dict[str, Any]:
        """Return the signed JSON-serializable replay document."""
        unsigned = self._unsigned_document()
        return {**unsigned, "replay_sha256": _sha256_doc(unsigned)}


@dataclass(frozen=True, slots=True)
class BenchmarkPool:
    """Single candidate pool with multi-fidelity estimates and HF ground truth."""

    pool_id: str
    objective: DecisionObjective
    objective_qoi: str
    candidates: tuple[CandidateSpec, ...]
    requirements: tuple[DecisionRequirement, ...]
    model_estimates: Mapping[str, FidelityEstimate]
    mid_estimates: Mapping[str, FidelityEstimate]
    ground_truth: Mapping[str, HighFidelityResult]
    unit_costs_seconds: Mapping[FidelityTier, float]
    screened_qoi: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.pool_id, str) or not self.pool_id:
            raise DecisionContractError("pool_id must be a non-empty string")
        cands = tuple(self.candidates)
        if not cands:
            raise DecisionContractError("BenchmarkPool requires at least one candidate")
        object.__setattr__(self, "candidates", cands)
        object.__setattr__(self, "requirements", tuple(self.requirements))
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
            self,
            "ground_truth",
            MappingProxyType(
                {k: self.ground_truth[k] for k in sorted(self.ground_truth)}
            ),
        )
        ordered_costs = {
            tier: float(self.unit_costs_seconds[tier])
            for tier in sorted(self.unit_costs_seconds, key=lambda t: t.value)
        }
        object.__setattr__(self, "unit_costs_seconds", MappingProxyType(ordered_costs))


@dataclass(frozen=True, slots=True)
class PolicyBenchmarkMetrics:
    """Aggregated decision-quality metrics for one policy at one wall-time budget."""

    policy: SelectionPolicy
    pools_evaluated: int
    winner_capture_rate: float
    penalized_mean_shortfall: float
    conditional_mean_shortfall: float | None
    median_shortfall_fraction: float
    missed_qualifier_rate: float
    false_pass_rate: float
    abstention_rate: float
    resolved_rate: float
    mean_wall_seconds: float
    mean_high_fidelity_solves: float
    mean_mid_fidelity_solves: float
    mean_screening_seconds: float
    shortfall_reduction_vs_top_k_model: float | None
    meets_20pct_shortfall_target: bool | None

    def document(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "policy": self.policy.value,
            "pools_evaluated": self.pools_evaluated,
            "winner_capture_rate": self.winner_capture_rate,
            "penalized_mean_shortfall": self.penalized_mean_shortfall,
            "conditional_mean_shortfall": self.conditional_mean_shortfall,
            "median_shortfall_fraction": self.median_shortfall_fraction,
            "missed_qualifier_rate": self.missed_qualifier_rate,
            "false_pass_rate": self.false_pass_rate,
            "abstention_rate": self.abstention_rate,
            "resolved_rate": self.resolved_rate,
            "mean_wall_seconds": self.mean_wall_seconds,
            "mean_high_fidelity_solves": self.mean_high_fidelity_solves,
            "mean_mid_fidelity_solves": self.mean_mid_fidelity_solves,
            "mean_screening_seconds": self.mean_screening_seconds,
            "shortfall_reduction_vs_top_k_model": (
                self.shortfall_reduction_vs_top_k_model
            ),
            "meets_20pct_shortfall_target": self.meets_20pct_shortfall_target,
        }


@dataclass(frozen=True, slots=True)
class WallTimeSweepEntry:
    """Benchmark metrics across policies for a single matched wall-time budget."""

    wall_time_budget_s: float
    max_high_fidelity_solves: int
    metrics: tuple[PolicyBenchmarkMetrics, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "metrics", tuple(self.metrics))

    def document(self) -> dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "wall_time_budget_s": self.wall_time_budget_s,
            "max_high_fidelity_solves": self.max_high_fidelity_solves,
            "metrics": [m.document() for m in self.metrics],
        }


@dataclass(frozen=True, slots=True)
class DecisionQualityBenchmarkReport:
    """Signed decision-quality benchmark report across wall-time budgets."""

    objective: DecisionObjective
    pool_count: int
    pool_size: int
    sweeps: tuple[WallTimeSweepEntry, ...]
    metadata: Mapping[str, Any]
    claim: Mapping[str, Any]
    benchmark_sha256: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "sweeps", tuple(self.sweeps))
        clean_meta = MappingProxyType(
            {k: self.metadata[k] for k in sorted(self.metadata)}
        )
        clean_claim = MappingProxyType({k: self.claim[k] for k in sorted(self.claim)})
        object.__setattr__(self, "metadata", clean_meta)
        object.__setattr__(self, "claim", clean_claim)
        digest = _sha256_doc(self._unsigned_document())
        object.__setattr__(self, "benchmark_sha256", digest)

    def _unsigned_document(self) -> dict[str, Any]:
        return {
            "schema": DECISION_BENCHMARK_SCHEMA,
            "objective": self.objective.value,
            "pool_count": self.pool_count,
            "pool_size": self.pool_size,
            "sweeps": [s.document() for s in self.sweeps],
            "metadata": dict(self.metadata),
            "claim": dict(self.claim),
        }

    def document(self) -> dict[str, Any]:
        """Return the canonical JSON-serializable document with ``benchmark_sha256``."""
        unsigned = self._unsigned_document()
        return {**unsigned, "benchmark_sha256": self.benchmark_sha256}


def _exact_subset_capture_cell(
    brackets_sorted: Sequence[tuple[str, float, float, float, float]],
    pool_size: int,
    shortlist: int,
) -> Study5SubsetCell:
    count = len(brackets_sorted)
    if pool_size <= 0 or pool_size > count:
        raise DecisionContractError(
            f"pool_size {pool_size} must satisfy 1 <= pool_size <= {count}"
        )
    if shortlist <= 0:
        raise DecisionContractError(f"shortlist {shortlist} must be >= 1")

    total = math.comb(count, pool_size)
    hits = 0
    for i, (name_i, _, _, _, solver_i) in enumerate(brackets_sorted):
        key_i = (solver_i, name_i)
        a_i = 0
        b_i = 0
        for j, (name_j, _, _, _, solver_j) in enumerate(brackets_sorted):
            if j == i:
                continue
            if (solver_j, name_j) < key_i:
                if j < i:
                    a_i += 1
                else:
                    b_i += 1
        max_a = min(shortlist - 1, a_i, pool_size - 1)
        for a in range(max_a + 1):
            need_below = pool_size - 1 - a
            if 0 <= need_below <= b_i:
                hits += math.comb(a_i, a) * math.comb(b_i, need_below)

    return Study5SubsetCell(
        pool_size=pool_size,
        shortlist=shortlist,
        hits=hits,
        total=total,
        capture_rate=hits / total,
    )


def replay_study5_deepjeb(
    summary_path: Path | None = None,
    *,
    pool_sizes: Sequence[int] = (10, 20, 30, 45),
    shortlists: Sequence[int] = (1, 2, 3, 5, 6),
    threshold_n: float = 85_000.0,
    threshold_budgets: Sequence[int] = (3, 6),
) -> Study5ReplayReport:
    """Replay the committed Study 5 DeepJEB summary exactly with zero sampling."""
    path = DEFAULT_STUDY5_SUMMARY_PATH if summary_path is None else Path(summary_path)
    threshold = _positive_float(threshold_n, "threshold_n")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise DecisionContractError("Study 5 summary JSON must be an object")
    raw_brackets = raw.get("brackets")
    if not isinstance(raw_brackets, list) or not raw_brackets:
        raise DecisionContractError("Study 5 summary JSON lacks a brackets list")

    band_doc = raw.get("band")
    coverage = _DEFAULT_BAND_COVERAGE
    if isinstance(band_doc, Mapping) and isinstance(
        band_doc.get("coverage"), (int, float)
    ):
        cov_val = float(band_doc["coverage"])
        if 0.0 < cov_val <= 1.0:
            coverage = cov_val

    model_cost = float(raw.get("seconds_per_bracket", 0.9177330331333198))
    hf_cost = float(raw.get("solver_seconds_median", 156.8065466959997))

    # (name, judge_n, low_n, high_n, solver_n) sorted by (-judge_n, name).
    rows: list[tuple[str, float, float, float, float]] = []
    for entry in raw_brackets:
        if not isinstance(entry, Mapping):
            raise DecisionContractError("each bracket entry must be an object")
        name = str(entry["name"])
        judge_n = float(entry["judge"]) * STUDY5_VERTICAL_LOAD_N
        low_n = float(entry["low"]) * STUDY5_VERTICAL_LOAD_N
        high_n = float(entry["high"]) * STUDY5_VERTICAL_LOAD_N
        solver_n = float(entry["solver"]) * STUDY5_VERTICAL_LOAD_N
        rows.append((name, judge_n, low_n, high_n, solver_n))
    rows.sort(key=lambda r: (-r[1], r[0]))

    n_brackets = len(rows)
    within_band_count = sum(1 for _, _, lo, hi, s in rows if lo <= s <= hi)
    winner_idx = max(range(n_brackets), key=lambda idx: (rows[idx][4], rows[idx][0]))
    solver_winner_name, _, _, _, solver_winner_load_n = rows[winner_idx]
    solver_winner_model_rank = winner_idx + 1
    model_leader_name, _, _, _, model_leader_solver_load_n = rows[0]

    subset_cells: list[Study5SubsetCell] = []
    for p_size in pool_sizes:
        p_int = _strict_int(p_size, "pool_size", minimum=1)
        for k_val in shortlists:
            k_int = _strict_int(k_val, "shortlist", minimum=1)
            subset_cells.append(_exact_subset_capture_cell(rows, p_int, k_int))

    candidates = tuple(CandidateSpec(candidate_id=r[0]) for r in rows)
    model_estimates = {
        r[0]: FidelityEstimate.scalar(
            r[0],
            FidelityTier.MODEL_SURROGATE,
            "breaking_load_n",
            r[1],
            low=r[2],
            high=r[3],
            marginal_coverage=coverage,
            elapsed_seconds=model_cost,
        )
        for r in rows
    }
    hf_results = {
        r[0]: HighFidelityResult(
            candidate_id=r[0],
            qoi_values={"breaking_load_n": r[4]},
            converged=True,
            elapsed_seconds=hf_cost,
            evidence_source=EvidenceSource.EXTERNAL_TABLE,
        )
        for r in rows
    }
    model_oracle = TableScreeningOracle(
        FidelityTier.MODEL_SURROGATE,
        model_estimates,
        default_elapsed_seconds=model_cost,
    )
    verify_oracle = TableVerificationOracle(hf_results, default_elapsed_seconds=hf_cost)
    initial_straddler_count = sum(
        1 for _, _, lo, hi, _ in rows if lo <= threshold <= hi
    )

    outcomes: dict[int, Study5ThresholdOutcome] = {}
    for b_raw in threshold_budgets:
        b_int = _strict_int(b_raw, "threshold_budget", minimum=1)
        contract = DecisionContract(
            candidates=candidates,
            objective=DecisionObjective.FIND_ANY_ABOVE_THRESHOLD,
            objective_qoi="breaking_load_n",
            requirements=(
                DecisionRequirement(
                    id="min-load",
                    qoi="breaking_load_n",
                    min=threshold,
                    note="Study 5 replay threshold.",
                ),
            ),
            budget=DecisionBudget(
                max_high_fidelity_solves=b_int,
                unit_costs_seconds={
                    FidelityTier.MODEL_SURROGATE: model_cost,
                    FidelityTier.HIGH_FIDELITY_FEM: hf_cost,
                },
            ),
            title="Study 5 DeepJEB 85 kN threshold replay",
        )
        report = run_decision_engine(
            contract,
            policy=SelectionPolicy.TOP_K_MODEL,
            model_oracle=model_oracle,
            verify_oracle=verify_oracle,
        )
        verified_ids = tuple(
            s.candidate_id
            for s in report.steps
            if s.tier is FidelityTier.HIGH_FIDELITY_FEM
        )
        if report.best_verified_id is not None:
            best_id = report.best_verified_id
            best_load = report.best_verified_value
        elif report.verified_results:
            best_pair = max(
                (
                    (res.qoi_values["breaking_load_n"], cid)
                    for cid, res in report.verified_results.items()
                ),
                key=lambda item: (item[0], item[1]),
            )
            best_load, best_id = best_pair
        else:
            best_id = None
            best_load = None

        if report.status is DecisionStatus.RESOLVED and best_load is not None:
            shortfall = 0.0
        elif best_load is not None and solver_winner_load_n > 0.0:
            shortfall = max(
                0.0, (solver_winner_load_n - best_load) / solver_winner_load_n
            )
        else:
            shortfall = 1.0

        remaining_straddlers = tuple(
            u.candidate_id
            for u in report.unresolved_alternatives
            if u.model_low is not None
            and u.model_high is not None
            and u.model_low <= threshold <= u.model_high
        )
        outcomes[b_int] = Study5ThresholdOutcome(
            budget_solves=b_int,
            threshold_n=threshold,
            status=report.status.value,
            best_verified_id=best_id,
            best_verified_load_n=best_load,
            initial_straddler_count=initial_straddler_count,
            remaining_straddler_ids=remaining_straddlers,
            shortfall_fraction=shortfall,
            verified_ids=verified_ids,
        )

    return Study5ReplayReport(
        summary_path=path.name,
        bracket_count=n_brackets,
        within_band_count=within_band_count,
        solver_winner_name=solver_winner_name,
        solver_winner_load_n=solver_winner_load_n,
        solver_winner_model_rank=solver_winner_model_rank,
        model_leader_name=model_leader_name,
        model_leader_solver_load_n=model_leader_solver_load_n,
        subset_table=tuple(subset_cells),
        threshold_n=threshold,
        threshold_outcomes=outcomes,
        elastic_predictions_available=False,
        note=_STUDY5_NOTE,
    )


def generate_calibrated_mf_pools(
    *,
    n_pools: int = 80,
    pool_size: int = 30,
    objective: DecisionObjective = DecisionObjective.FIND_BEST,
    error_correlation: float = 0.25,
    seed: int = 0,
    outlier_rate: float = 0.08,
    threshold_quantile: float = 0.90,
    model_cost_s: float = 0.92,
    mid_cost_s: float = 12.0,
    hf_cost_s: float = 156.8,
) -> tuple[BenchmarkPool, ...]:
    """Generate deterministic calibrated multi-fidelity simulation pools."""
    n_pools_i = _strict_int(n_pools, "n_pools", minimum=1)
    pool_size_i = _strict_int(pool_size, "pool_size", minimum=2)
    if not isinstance(objective, DecisionObjective):
        raise DecisionContractError("objective must be a DecisionObjective")
    rho = _finite_float(error_correlation, "error_correlation")
    if not (-0.99 <= rho <= 0.99):
        raise DecisionContractError(
            "error_correlation must satisfy -0.99 <= rho <= 0.99"
        )
    out_rate = _finite_float(outlier_rate, "outlier_rate")
    if not (0.0 <= out_rate <= 1.0):
        raise DecisionContractError("outlier_rate must satisfy 0.0 <= rate <= 1.0")
    t_q = _finite_float(threshold_quantile, "threshold_quantile")
    if not (0.0 < t_q < 1.0):
        raise DecisionContractError(
            "threshold_quantile must satisfy 0.0 < quantile < 1.0"
        )
    c_model = _positive_float(model_cost_s, "model_cost_s")
    c_mid = _positive_float(mid_cost_s, "mid_cost_s")
    c_hf = _positive_float(hf_cost_s, "hf_cost_s")
    seed_i = _strict_int(seed, "seed", minimum=0)

    rng = np.random.default_rng(seed_i)
    sigma_model = _STUDY5_MODEL_MEDIAN_ERR / _NORMAL_QUARTILE
    sigma_mid = _STUDY5_ELASTIC_MEDIAN_ERR / _NORMAL_QUARTILE
    rho_comp = math.sqrt(1.0 - rho * rho)
    band_lo_fac = math.exp(-_DEFAULT_BAND_LOG_WIDTH)
    band_hi_fac = math.exp(_DEFAULT_BAND_LOG_WIDTH)

    unit_costs = {
        FidelityTier.MODEL_SURROGATE: c_model,
        FidelityTier.MID_FIDELITY_FEM: c_mid,
        FidelityTier.HIGH_FIDELITY_FEM: c_hf,
    }

    pools: list[BenchmarkPool] = []
    for p_idx in range(n_pools_i):
        true_loads = rng.lognormal(
            mean=math.log(52_000.0), sigma=0.35, size=pool_size_i
        )
        z1 = rng.standard_normal(size=pool_size_i)
        eps = rng.standard_normal(size=pool_size_i)
        z2 = rho * z1 + rho_comp * eps

        err_model = sigma_model * z1
        err_mid = sigma_mid * z2

        # Inject 14_107-style rare model under-predictions (-15% to -22%)
        # while mid-fidelity elastic FEM remains calibrated.
        outlier_mask = rng.random(size=pool_size_i) < out_rate
        if np.any(outlier_mask):
            shocks = rng.uniform(-0.25, -0.16, size=int(np.sum(outlier_mask)))
            err_model[outlier_mask] = err_model[outlier_mask] + shocks

        pred_model = true_loads * np.exp(err_model)
        pred_mid = true_loads * np.exp(err_mid)

        mass_values: np.ndarray[Any, np.dtype[np.float64]] | None = None
        if objective is DecisionObjective.FIND_BEST:
            objective_qoi = "breaking_load_n"
            screened_qoi: str | None = "breaking_load_n"
            requirements: tuple[DecisionRequirement, ...] = ()
        elif objective is DecisionObjective.FIND_ANY_ABOVE_THRESHOLD:
            objective_qoi = "breaking_load_n"
            screened_qoi = "breaking_load_n"
            req_min = float(np.quantile(true_loads, t_q))
            requirements = (
                DecisionRequirement(
                    id="min-load",
                    qoi="breaking_load_n",
                    min=req_min,
                    note="Calibrated threshold quantile.",
                ),
            )
        else:
            objective_qoi = "mass_g"
            screened_qoi = "breaking_load_n"
            med_load = float(np.median(true_loads))
            norm_load = true_loads / max(med_load, _MIN_DENOM)
            mass_noise = rng.normal(0.0, 0.14, size=pool_size_i)
            mass_values = np.maximum(
                50.0, 500.0 * np.power(norm_load, 0.75) * np.exp(mass_noise)
            )
            # Calibrate minimum load so ~35% of designs are genuinely feasible.
            req_min = float(np.quantile(true_loads, 0.65))
            requirements = (
                DecisionRequirement(
                    id="min-load",
                    qoi="breaking_load_n",
                    min=req_min,
                    note="Calibrated lightweight feasibility threshold.",
                ),
            )

        candidates: list[CandidateSpec] = []
        model_estimates: dict[str, FidelityEstimate] = {}
        mid_estimates: dict[str, FidelityEstimate] = {}
        ground_truth: dict[str, HighFidelityResult] = {}

        for i in range(pool_size_i):
            cid = f"p{p_idx:03d}_c{i:03d}"
            mass_g = None if mass_values is None else float(mass_values[i])
            candidates.append(CandidateSpec(candidate_id=cid, mass_g=mass_g))
            pm = float(pred_model[i])
            pmid = float(pred_mid[i])
            tl = float(true_loads[i])
            model_estimates[cid] = FidelityEstimate.scalar(
                cid,
                FidelityTier.MODEL_SURROGATE,
                "breaking_load_n",
                pm,
                low=pm * band_lo_fac,
                high=pm * band_hi_fac,
                marginal_coverage=_DEFAULT_BAND_COVERAGE,
                elapsed_seconds=c_model,
            )
            mid_estimates[cid] = FidelityEstimate.scalar(
                cid,
                FidelityTier.MID_FIDELITY_FEM,
                "breaking_load_n",
                pmid,
                elapsed_seconds=c_mid,
            )
            qoi_vals = {"breaking_load_n": tl}
            if mass_g is not None:
                qoi_vals["mass_g"] = mass_g
            ground_truth[cid] = HighFidelityResult(
                candidate_id=cid,
                qoi_values=qoi_vals,
                converged=True,
                elapsed_seconds=c_hf,
                evidence_source=EvidenceSource.EXTERNAL_TABLE,
            )

        pools.append(
            BenchmarkPool(
                pool_id=f"pool-{p_idx:03d}",
                objective=objective,
                objective_qoi=objective_qoi,
                screened_qoi=screened_qoi,
                candidates=tuple(candidates),
                requirements=requirements,
                model_estimates=model_estimates,
                mid_estimates=mid_estimates,
                ground_truth=ground_truth,
                unit_costs_seconds=unit_costs,
            )
        )

    return tuple(pools)


def _ground_truth_optimum(
    contract: DecisionContract,
    pool: BenchmarkPool,
) -> tuple[str | None, float | None, set[str], float | None]:
    assert contract.objective_sense is not None
    sense = contract.objective_sense
    qualifiers: set[str] = set()
    best_id: str | None = None
    best_val: float | None = None
    max_size: float | None = None

    for cand in pool.candidates:
        cid = cand.candidate_id
        if pool.objective is DecisionObjective.LIGHTEST_FEASIBLE:
            sz = cand.size_metric(pool.objective_qoi)
            if sz is not None:
                max_size = sz if max_size is None else max(max_size, sz)
        res = pool.ground_truth.get(cid)
        if res is None:
            continue
        ok, _ = check_candidate_feasibility(contract, cand, res)
        if not ok:
            continue
        qualifiers.add(cid)
        val = res.qoi_values.get(pool.objective_qoi)
        if val is None:
            val = cand.size_metric(pool.objective_qoi)
        if val is None:
            continue
        if best_id is None or best_val is None:
            best_id = cid
            best_val = val
        elif (sense is ObjectiveSense.MAXIMIZE and val > best_val) or (
            sense is ObjectiveSense.MINIMIZE and val < best_val
        ):
            best_id = cid
            best_val = val

    return best_id, best_val, qualifiers, max_size


def _score_single_run(
    contract: DecisionContract,
    pool: BenchmarkPool,
    policy: SelectionPolicy,
    report: DecisionReport,
) -> tuple[bool, bool, bool, bool, float, float | None]:
    """Return ``(captured, missed_qual, false_pass, has_qual, pen_sf, cond_sf)``."""
    assert contract.objective_sense is not None
    sense = contract.objective_sense
    cand_map = contract.candidate_map()
    true_winner_id, true_winner_val, qualifiers, max_size = _ground_truth_optimum(
        contract, pool
    )
    has_qual = bool(qualifiers)

    is_unverified = policy is SelectionPolicy.UNVERIFIED_SURROGATE
    chosen_id = (
        report.unverified_surrogate_pick_id
        if is_unverified
        else report.best_verified_id
    )

    chosen_feasible = False
    chosen_res: HighFidelityResult | None = None
    if chosen_id is not None and chosen_id in cand_map:
        chosen_res = pool.ground_truth.get(chosen_id)
        if chosen_res is not None:
            chosen_feasible, _ = check_candidate_feasibility(
                contract, cand_map[chosen_id], chosen_res
            )

    if pool.objective is DecisionObjective.FIND_ANY_ABOVE_THRESHOLD:
        captured = has_qual and chosen_id is not None and chosen_id in qualifiers
        missed_qual = has_qual and not captured
    else:
        captured = true_winner_id is not None and chosen_id == true_winner_id
        missed_qual = has_qual and not chosen_feasible

    if is_unverified:
        if chosen_id is None or chosen_res is None or not chosen_feasible:
            false_pass = True
        elif pool.objective is DecisionObjective.FIND_BEST:
            model_est = pool.model_estimates.get(chosen_id)
            iv = (
                model_est.interval_for(pool.objective_qoi)
                if model_est is not None
                else None
            )
            true_val = chosen_res.qoi_values.get(pool.objective_qoi)
            if iv is None or true_val is None:
                false_pass = True
            elif sense is ObjectiveSense.MAXIMIZE:
                false_pass = iv.low is not None and true_val < iv.low
            else:
                false_pass = iv.high is not None and true_val > iv.high
        else:
            false_pass = False
    else:
        false_pass = report.status is DecisionStatus.RESOLVED and (
            chosen_id is None or not chosen_feasible
        )

    cond_sf: float | None = None
    if pool.objective is DecisionObjective.FIND_BEST:
        if chosen_feasible and chosen_res is not None and true_winner_val is not None:
            y_c = chosen_res.qoi_values.get(pool.objective_qoi)
            if y_c is not None:
                denom = max(abs(true_winner_val), _MIN_DENOM)
                diff = (
                    (true_winner_val - y_c)
                    if sense is ObjectiveSense.MAXIMIZE
                    else (y_c - true_winner_val)
                )
                pen_sf = max(0.0, diff / denom)
                cond_sf = pen_sf
            else:
                pen_sf = 1.0
        else:
            pen_sf = 1.0
    elif pool.objective is DecisionObjective.LIGHTEST_FEASIBLE:
        if chosen_feasible and chosen_id is not None and true_winner_val is not None:
            m_c = cand_map[chosen_id].size_metric(pool.objective_qoi)
            if m_c is not None:
                pen_sf = max(
                    0.0, (m_c - true_winner_val) / max(true_winner_val, _MIN_DENOM)
                )
                cond_sf = pen_sf
            else:
                pen_sf = (
                    max(
                        0.0,
                        (max_size - true_winner_val) / max(true_winner_val, _MIN_DENOM),
                    )
                    if max_size is not None
                    else 1.0
                )
        elif true_winner_val is not None and max_size is not None:
            pen_sf = max(
                0.0, (max_size - true_winner_val) / max(true_winner_val, _MIN_DENOM)
            )
        else:
            pen_sf = 1.0
    else:
        if chosen_feasible:
            pen_sf = 0.0
            cond_sf = 0.0
        elif pool.requirements:
            req = pool.requirements[0]
            checked_vals: list[float] = []
            if is_unverified:
                if chosen_res is not None:
                    v = chosen_res.qoi_values.get(req.qoi)
                    if v is not None:
                        checked_vals.append(v)
            else:
                for cid, res in report.verified_results.items():
                    if not res.converged:
                        continue
                    gt = pool.ground_truth.get(cid, res)
                    v = gt.qoi_values.get(req.qoi)
                    if v is not None:
                        checked_vals.append(v)
            if checked_vals and req.min is not None:
                best_checked = max(checked_vals)
                pen_sf = max(
                    0.0, (req.min - best_checked) / max(abs(req.min), _MIN_DENOM)
                )
            elif checked_vals and req.max is not None:
                best_checked = min(checked_vals)
                pen_sf = max(
                    0.0, (best_checked - req.max) / max(abs(req.max), _MIN_DENOM)
                )
            else:
                pen_sf = 1.0
        else:
            pen_sf = 1.0

    return captured, missed_qual, false_pass, has_qual, pen_sf, cond_sf


def run_decision_quality_benchmark(
    pools: Sequence[BenchmarkPool],
    *,
    wall_time_budgets_s: Sequence[float] = (520.0, 840.0, 1320.0),
    max_high_fidelity_solves: int | None = None,
    policies: Sequence[SelectionPolicy] = DEFAULT_BENCHMARK_POLICIES,
    seed: int = 0,
    challenger_config: ChallengerConfig = _DEFAULT_CHALLENGER_CONFIG,
    metadata: Mapping[str, Any] | None = None,
) -> DecisionQualityBenchmarkReport:
    """Evaluate selection policies across calibrated pools under matched wall times."""
    pool_tuple = tuple(pools)
    if not pool_tuple:
        raise DecisionContractError("pools must be non-empty")
    budget_list = [
        _positive_float(b, "wall_time_budget_s") for b in wall_time_budgets_s
    ]
    if not budget_list:
        raise DecisionContractError("wall_time_budgets_s must be non-empty")
    policy_tuple = tuple(policies)
    if not policy_tuple:
        raise DecisionContractError("policies must be non-empty")
    if max_high_fidelity_solves is not None:
        _strict_int(max_high_fidelity_solves, "max_high_fidelity_solves", minimum=1)
    if not isinstance(challenger_config, ChallengerConfig):
        raise DecisionContractError("challenger_config must be a ChallengerConfig")
    seed_i = _strict_int(seed, "seed", minimum=0)

    objective = pool_tuple[0].objective
    pool_size = len(pool_tuple[0].candidates)
    for pool in pool_tuple[1:]:
        if pool.objective is not objective:
            raise DecisionContractError("all benchmark pools must share one objective")

    verified_cfg = replace(challenger_config, allow_unverified_policy=False)
    unverified_cfg = replace(challenger_config, allow_unverified_policy=True)

    sweeps: list[WallTimeSweepEntry] = []
    for budget_s in budget_list:
        hf_cost_ref = pool_tuple[0].unit_costs_seconds.get(
            FidelityTier.HIGH_FIDELITY_FEM, 156.8
        )
        derived_max_hf = (
            max_high_fidelity_solves
            if max_high_fidelity_solves is not None
            else max(1, int(budget_s // hf_cost_ref) if hf_cost_ref > 0.0 else 1)
        )
        raw_rows: list[PolicyBenchmarkMetrics] = []
        for policy in policy_tuple:
            captures = 0
            missed_quals = 0
            qual_pools = 0
            false_passes = 0
            abstentions = 0
            resolved_count = 0
            pen_shortfalls: list[float] = []
            cond_shortfalls: list[float] = []
            wall_secs: list[float] = []
            hf_solves: list[int] = []
            mid_solves: list[int] = []
            scr_secs: list[float] = []

            for p_idx, pool in enumerate(pool_tuple):
                pool_hf_cost = pool.unit_costs_seconds.get(
                    FidelityTier.HIGH_FIDELITY_FEM, hf_cost_ref
                )
                pool_max_hf = (
                    max_high_fidelity_solves
                    if max_high_fidelity_solves is not None
                    else max(
                        1, int(budget_s // pool_hf_cost) if pool_hf_cost > 0.0 else 1
                    )
                )
                contract = DecisionContract(
                    candidates=pool.candidates,
                    objective=pool.objective,
                    objective_qoi=pool.objective_qoi,
                    screened_qoi=pool.screened_qoi,
                    requirements=pool.requirements,
                    budget=DecisionBudget(
                        max_high_fidelity_solves=pool_max_hf,
                        max_wall_seconds=budget_s,
                        unit_costs_seconds=pool.unit_costs_seconds,
                    ),
                    title=f"Benchmark {pool.pool_id}",
                )
                model_oracle = (
                    TableScreeningOracle(
                        FidelityTier.MODEL_SURROGATE,
                        pool.model_estimates,
                        default_elapsed_seconds=pool.unit_costs_seconds.get(
                            FidelityTier.MODEL_SURROGATE, 0.0
                        ),
                    )
                    if policy in _MODEL_POLICIES
                    else None
                )
                mid_oracle = (
                    TableScreeningOracle(
                        FidelityTier.MID_FIDELITY_FEM,
                        pool.mid_estimates,
                        default_elapsed_seconds=pool.unit_costs_seconds.get(
                            FidelityTier.MID_FIDELITY_FEM, 0.0
                        ),
                    )
                    if policy in _MID_POLICIES
                    else None
                )
                is_unverified = policy is SelectionPolicy.UNVERIFIED_SURROGATE
                verify_oracle = (
                    None
                    if is_unverified
                    else TableVerificationOracle(
                        pool.ground_truth,
                        default_elapsed_seconds=pool_hf_cost,
                    )
                )
                report = run_decision_engine(
                    contract,
                    policy=policy,
                    model_oracle=model_oracle,
                    mid_oracle=mid_oracle,
                    verify_oracle=verify_oracle,
                    config=unverified_cfg if is_unverified else verified_cfg,
                    seed=seed_i * 10_000 + p_idx,
                )
                captured, missed_qual, false_pass, has_qual, pen_sf, cond_sf = (
                    _score_single_run(contract, pool, policy, report)
                )
                if captured:
                    captures += 1
                if has_qual:
                    qual_pools += 1
                    if missed_qual:
                        missed_quals += 1
                if false_pass:
                    false_passes += 1
                if report.status is DecisionStatus.UNRESOLVED:
                    abstentions += 1
                if report.status is DecisionStatus.RESOLVED:
                    resolved_count += 1
                pen_shortfalls.append(pen_sf)
                if cond_sf is not None:
                    cond_shortfalls.append(cond_sf)
                wall_secs.append(report.budget_usage.total_wall_seconds)
                hf_solves.append(report.budget_usage.high_fidelity_solves)
                mid_solves.append(report.budget_usage.mid_fidelity_solves)
                scr_secs.append(
                    report.budget_usage.model_seconds
                    + report.budget_usage.mid_fidelity_seconds
                )

            n_eval = len(pool_tuple)
            raw_rows.append(
                PolicyBenchmarkMetrics(
                    policy=policy,
                    pools_evaluated=n_eval,
                    winner_capture_rate=(
                        captures / qual_pools if qual_pools > 0 else 0.0
                    ),
                    penalized_mean_shortfall=statistics.fmean(pen_shortfalls),
                    conditional_mean_shortfall=(
                        statistics.fmean(cond_shortfalls) if cond_shortfalls else None
                    ),
                    median_shortfall_fraction=float(statistics.median(pen_shortfalls)),
                    missed_qualifier_rate=(
                        missed_quals / qual_pools if qual_pools > 0 else 0.0
                    ),
                    false_pass_rate=false_passes / n_eval,
                    abstention_rate=abstentions / n_eval,
                    resolved_rate=resolved_count / n_eval,
                    mean_wall_seconds=statistics.fmean(wall_secs),
                    mean_high_fidelity_solves=statistics.fmean(hf_solves),
                    mean_mid_fidelity_solves=statistics.fmean(mid_solves),
                    mean_screening_seconds=statistics.fmean(scr_secs),
                    shortfall_reduction_vs_top_k_model=None,
                    meets_20pct_shortfall_target=None,
                )
            )

        top_k_row = next(
            (r for r in raw_rows if r.policy is SelectionPolicy.TOP_K_MODEL), None
        )
        final_rows: list[PolicyBenchmarkMetrics] = []
        for row in raw_rows:
            reduction: float | None = None
            meets_target: bool | None = None
            if (
                top_k_row is not None
                and top_k_row.penalized_mean_shortfall > _MIN_DENOM
            ):
                reduction = (
                    top_k_row.penalized_mean_shortfall - row.penalized_mean_shortfall
                ) / top_k_row.penalized_mean_shortfall
                meets_target = bool(
                    reduction >= 0.20
                    and row.false_pass_rate <= top_k_row.false_pass_rate
                )
            final_rows.append(
                replace(
                    row,
                    shortfall_reduction_vs_top_k_model=reduction,
                    meets_20pct_shortfall_target=meets_target,
                )
            )

        sweeps.append(
            WallTimeSweepEntry(
                wall_time_budget_s=budget_s,
                max_high_fidelity_solves=derived_max_hf,
                metrics=tuple(final_rows),
            )
        )

    meta: dict[str, Any] = {
        "seed": seed_i,
        "pool_source": "calibrated_numerical_simulation",
        "elastic_predictions_in_study5_json": False,
    }
    if metadata is not None:
        meta.update(dict(metadata))

    claim: dict[str, Any] = {
        "numerical_only": True,
        "experimental_validation_tier": "UNVALIDATED",
        "scope": _BENCHMARK_SCOPE,
    }

    return DecisionQualityBenchmarkReport(
        objective=objective,
        pool_count=len(pool_tuple),
        pool_size=pool_size,
        sweeps=tuple(sweeps),
        metadata=meta,
        claim=claim,
    )


def format_decision_benchmark_markdown(
    report: DecisionQualityBenchmarkReport,
    study5: Study5ReplayReport | None = None,
) -> str:
    """Format a decision-quality benchmark report (and optional Study 5 replay) as Markdown."""
    lines: list[str] = [
        "# FormaMech Decision-Quality Benchmark Report",
        "",
        "> **Epistemic Status (ASME V&V 10):** Numerical verification only "
        "(`experimental_validation_tier = UNVALIDATED`). Track 2 pools are "
        "calibrated numerical simulations, never physical coupon experiments.",
        "",
    ]

    if study5 is not None:
        lines.extend(
            [
                "## Track 1 — Exact Study 5 Combinatorial Replay",
                "",
                f"- Summary file: `{study5.summary_path}` ({study5.bracket_count} brackets, "
                f"{study5.within_band_count}/{study5.bracket_count} inside marginal band)",
                f"- Solver winner: `{study5.solver_winner_name}` "
                f"({study5.solver_winner_load_n:,.1f} N, model rank #{study5.solver_winner_model_rank})",
                f"- Model leader: `{study5.model_leader_name}` "
                f"(solver load {study5.model_leader_solver_load_n:,.1f} N)",
                f"- Per-bracket elastic predictions available: `{study5.elastic_predictions_available}`",
                f"- Disclosure: {study5.note}",
                "",
                "| Pool size | Shortlist k | Exact hits / total | Capture rate |",
                "|---:|---:|---:|---:|",
            ]
        )
        for cell in study5.subset_table:
            lines.append(
                f"| {cell.pool_size} | {cell.shortlist} | "
                f"{cell.hits:,} / {cell.total:,} | {cell.capture_rate:.4%} |"
            )
        lines.extend(
            [
                "",
                f"### Threshold Replay ({study5.threshold_n:,.0f} N)",
                "",
                "| HF budget | Status | Best verified | Load (N) | Init straddlers | Remaining straddlers | Shortfall |",
                "|---:|---|---|---:|---:|---|---:|",
            ]
        )
        for budget in sorted(study5.threshold_outcomes):
            out = study5.threshold_outcomes[budget]
            load_str = (
                f"{out.best_verified_load_n:,.1f}"
                if out.best_verified_load_n is not None
                else "n/a"
            )
            rem_str = ", ".join(out.remaining_straddler_ids) or "none"
            lines.append(
                f"| {out.budget_solves} | `{out.status}` | `{out.best_verified_id or 'none'}` | "
                f"{load_str} | {out.initial_straddler_count} | {rem_str} | {out.shortfall_fraction:.4%} |"
            )
        lines.append("")

    lines.extend(
        [
            "## Track 2 — Matched-Wall-Time Calibrated Multi-Fidelity Benchmark",
            "",
            f"- Objective: `{report.objective.value}`",
            f"- Pools: `{report.pool_count}` (size `{report.pool_size}` each)",
            f"- Benchmark SHA-256: `{report.benchmark_sha256}`",
            "",
        ]
    )

    for sweep in report.sweeps:
        lines.extend(
            [
                f"### Wall-time budget: {sweep.wall_time_budget_s:.1f} s "
                f"(derived max HF solves: {sweep.max_high_fidelity_solves})",
                "",
                "| Policy | Capture | Pen. shortfall | Cond. shortfall | False pass | Missed qual. | Abstain | Wall (s) | HF | Mid | vs top_k_model | >=20% target |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
            ]
        )
        for m in sweep.metrics:
            cond_s = (
                f"{m.conditional_mean_shortfall:.4%}"
                if m.conditional_mean_shortfall is not None
                else "n/a"
            )
            red_s = (
                f"{m.shortfall_reduction_vs_top_k_model:+.1%}"
                if m.shortfall_reduction_vs_top_k_model is not None
                else "n/a"
            )
            tgt_s = (
                "yes"
                if m.meets_20pct_shortfall_target is True
                else ("no" if m.meets_20pct_shortfall_target is False else "n/a")
            )
            lines.append(
                f"| `{m.policy.value}` | {m.winner_capture_rate:.1%} | "
                f"{m.penalized_mean_shortfall:.4%} | {cond_s} | "
                f"{m.false_pass_rate:.1%} | {m.missed_qualifier_rate:.1%} | "
                f"{m.abstention_rate:.1%} | {m.mean_wall_seconds:.1f} | "
                f"{m.mean_high_fidelity_solves:.2f} | {m.mean_mid_fidelity_solves:.2f} | "
                f"{red_s} | {tgt_s} |"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def verify_decision_benchmark_report(
    doc: Mapping[str, Any],
) -> tuple[bool, tuple[str, ...]]:
    """Verify schema, epistemic claim flags, and RFC 8785 digest of a benchmark doc."""
    if not isinstance(doc, Mapping):
        return False, ("benchmark report must be a mapping",)
    reasons: list[str] = []
    if doc.get("schema") != DECISION_BENCHMARK_SCHEMA:
        reasons.append(
            f"unexpected schema {doc.get('schema')!r}; expected {DECISION_BENCHMARK_SCHEMA!r}"
        )
    obj = doc.get("objective")
    try:
        DecisionObjective(obj)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        reasons.append(f"invalid objective {obj!r}")
    pool_count = doc.get("pool_count")
    if (
        isinstance(pool_count, bool)
        or not isinstance(pool_count, int)
        or pool_count < 1
    ):
        reasons.append("pool_count must be an integer >= 1")
    pool_size = doc.get("pool_size")
    if isinstance(pool_size, bool) or not isinstance(pool_size, int) or pool_size < 1:
        reasons.append("pool_size must be an integer >= 1")
    sweeps = doc.get("sweeps")
    if not isinstance(sweeps, list) or not sweeps:
        reasons.append("sweeps must be a non-empty list")
    if not isinstance(doc.get("metadata"), Mapping):
        reasons.append("metadata must be a mapping")

    claim = doc.get("claim")
    if not isinstance(claim, Mapping):
        reasons.append("claim must be a mapping")
    else:
        if claim.get("numerical_only") is not True:
            reasons.append("claim.numerical_only must be True")
        if claim.get("experimental_validation_tier") != "UNVALIDATED":
            reasons.append("claim.experimental_validation_tier must be 'UNVALIDATED'")
        scope = claim.get("scope")
        if not isinstance(scope, str) or not scope.strip():
            reasons.append("claim.scope must be a non-empty string")

    recorded = doc.get("benchmark_sha256")
    if not _is_hex64(recorded):
        reasons.append("benchmark_sha256 must be a lowercase 64-hex SHA-256 digest")
    else:
        unsigned = {k: v for k, v in doc.items() if k != "benchmark_sha256"}
        try:
            computed = _sha256_doc(unsigned)
        except (TypeError, ValueError) as exc:
            reasons.append(f"failed to canonicalize benchmark document: {exc}")
        else:
            if computed != recorded:
                reasons.append(
                    "benchmark_sha256 mismatch: document content does not match recorded digest"
                )

    return (not reasons, tuple(reasons))


__all__ = [
    "DECISION_BENCHMARK_SCHEMA",
    "DEFAULT_BENCHMARK_POLICIES",
    "DEFAULT_STUDY5_SUMMARY_PATH",
    "STUDY5_REPLAY_SCHEMA",
    "STUDY5_VERTICAL_LOAD_N",
    "BenchmarkPool",
    "DecisionQualityBenchmarkReport",
    "PolicyBenchmarkMetrics",
    "Study5ReplayReport",
    "Study5SubsetCell",
    "Study5ThresholdOutcome",
    "WallTimeSweepEntry",
    "format_decision_benchmark_markdown",
    "generate_calibrated_mf_pools",
    "replay_study5_deepjeb",
    "run_decision_quality_benchmark",
    "verify_decision_benchmark_report",
]
