"""Whole-specimen stiffness & fatigue-ranking benchmarks for FormaMech v0.9.

Provides two ASME V&V 10-disciplined evaluation tracks plus a fast built-in
synthetic cantilever CT benchmark and offline canonical-digest verifier:

1. Whole-specimen stiffness validation (Hannover graded-lattice protocol):
   calibration-only series fixture-compliance separation, anti-leakage serial
   and measurement-hash checks, segmentation-threshold uncertainty propagation,
   and strict experimental validation tier promotion.
2. Matched-group relative fatigue-criticality ranking (Blankenhagen 316L
   protocol): excludes runouts from rank correlations, separates condition
   groups, compares Murakami proxy ranking against bulk porosity, and never
   claims absolute fatigue life or cycles-to-failure.
"""

from __future__ import annotations

import copy
import hashlib
import hmac
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final, Literal, cast

import numpy as np
from numpy.typing import NDArray
from scipy.stats import kendalltau, spearmanr  # type: ignore[import-untyped]

from piginot.as_built.ledger import validate_serial_number
from piginot.as_built.mechanics import (
    FATIGUE_RANKING_SCOPE_WARNING,
    FixtureComplianceSpec,
    HomogenizationConfig,
    HomogenizationLaw,
    calibrate_fixture_compliance_from_records,
    evaluate_as_built_stiffness,
    rank_fatigue_critical_locations,
    separate_fixture_compliance,
)
from piginot.as_built.metrology import (
    AsBuiltError,
    InspectionScan,
    extract_internal_pores,
    register_scan_to_nominal,
)
from piginot.contracts.canonical import canonical_json_bytes
from piginot.contracts.errors import ContractValidationError
from piginot.fem.backend_3d import DirichletBC3D, TractionBC3D
from piginot.geometry.mesh3d import make_brick_tet4_mesh
from piginot.validation.contracts import CouponRole, ExperimentalValidationTier

AS_BUILT_BENCHMARK_SCHEMA: Final[str] = "formamech.as-built-benchmark-v1"
AS_BUILT_BENCHMARK_FILENAME: Final[str] = "benchmarks/as_built_benchmark.json"
AS_BUILT_BENCHMARK_SCOPE: Final[str] = (
    "Whole-specimen as-built stiffness validation with calibration-only series "
    "fixture-compliance separation and segmentation-threshold uncertainty, plus "
    "matched-group relative Murakami fatigue-criticality ranking benchmarked "
    "against bulk porosity. Synthetic benchmarks remain strictly UNVALIDATED "
    "under ASME V&V 10, and fatigue-criticality ranking never claims absolute "
    "fatigue life or cycles-to-failure."
)
STIFFNESS_MANIFEST_SCHEMA: Final[str] = "formamech.as-built-stiffness-manifest-v1"
FATIGUE_MANIFEST_SCHEMA: Final[str] = "formamech.as-built-fatigue-manifest-v1"

_VALID_LAWS: Final[frozenset[str]] = frozenset(
    {"mori_tanaka", "gibson_ashby", "linear_void"}
)
_SHA256_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{64}\Z")
_REQUIRED_BENCHMARK_KEYS: Final[frozenset[str]] = frozenset(
    {
        "schema",
        "dataset_name",
        "homogenization_law",
        "n_specimens",
        "seed",
        "stiffness_validation",
        "fatigue_ranking_validation",
        "claim",
        "receipt_sha256",
    }
)
_REQUIRED_STIFFNESS_KEYS: Final[frozenset[str]] = frozenset(
    {
        "dataset_name",
        "is_synthetic_only",
        "experimental_validation_tier",
        "passed_vv10",
        "coverage_factor_k",
        "calibration_specimen_ids",
        "holdout_specimen_ids",
        "fixture_spec",
        "calibration_sha256",
        "nominal_median_rel_error_pct",
        "nominal_rmse_n_per_mm",
        "as_built_raw_median_rel_error_pct",
        "as_built_raw_rmse_n_per_mm",
        "as_built_fixture_corrected_median_rel_error_pct",
        "as_built_fixture_corrected_rmse_n_per_mm",
        "threshold_band_coverage_rate",
        "max_validation_ratio",
        "holdout_specimen_summaries",
        "reason",
    }
)
_REQUIRED_FATIGUE_KEYS: Final[frozenset[str]] = frozenset(
    {
        "dataset_name",
        "is_synthetic_only",
        "absolute_fatigue_life_claimed",
        "cycles_to_failure_predicted",
        "total_specimens",
        "excluded_runout_count",
        "group_metrics",
        "mean_spearman_alignment",
        "mean_kendall_alignment",
        "mean_c_index",
        "mean_top_k_worst_recall",
        "bulk_porosity_mean_spearman_alignment",
        "bulk_porosity_mean_kendall_alignment",
        "bulk_porosity_mean_c_index",
        "bulk_porosity_mean_top_k_worst_recall",
        "fatigue_scope_warning",
    }
)
_REQUIRED_CLAIM_KEYS: Final[frozenset[str]] = frozenset(
    {
        "numerical_only",
        "is_synthetic_only",
        "experimental_validation_tier",
        "absolute_fatigue_life_claimed",
        "scope",
    }
)

# Built-in coarse cantilever constants (AlSi10Mg-like linear-elastic baseline).
_BUILTIN_LENGTH_MM: Final[float] = 40.0
_BUILTIN_WIDTH_MM: Final[float] = 12.0
_BUILTIN_HEIGHT_MM: Final[float] = 12.0
_BUILTIN_E_MPA: Final[float] = 70_000.0
_BUILTIN_NU: Final[float] = 0.33
_BUILTIN_DENSITY_G_CM3: Final[float] = 2.67


# -- Validation and canonical helpers ---------------------------------------


def _sha256_canonical(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def _safe_digest_eq(expected_hex: str, recorded: object) -> bool:
    if not isinstance(recorded, str) or not _SHA256_RE.fullmatch(recorded):
        return False
    try:
        return hmac.compare_digest(
            expected_hex.encode("ascii"), recorded.encode("utf-8")
        )
    except UnicodeEncodeError:
        return False


def _require_nonempty_str(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise AsBuiltError(f"{name} must be a non-empty string")
    return value.strip()


def _require_finite_float(
    value: object,
    name: str,
    *,
    positive: bool = False,
    non_negative: bool = False,
) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise AsBuiltError(f"{name} must be a finite real number")
    out = float(value)
    if not math.isfinite(out):
        raise AsBuiltError(f"{name} must be finite")
    if positive and out <= 0.0:
        raise AsBuiltError(f"{name} must be strictly positive")
    if non_negative and out < 0.0:
        raise AsBuiltError(f"{name} must be non-negative")
    return out


def _coerce_role(role: CouponRole | str) -> CouponRole:
    if isinstance(role, CouponRole):
        return role
    if isinstance(role, str):
        try:
            return CouponRole(role)
        except ValueError as exc:
            raise AsBuiltError(
                f"role must be 'CALIBRATION' or 'VALIDATION_HOLDOUT', got {role!r}"
            ) from exc
    raise AsBuiltError(
        f"role must be a CouponRole or string, got {type(role).__name__}"
    )


def _measurement_hash(case: StiffnessSpecimenCase) -> str:
    return _sha256_canonical(
        {
            "measured_stiffness_n_per_mm": case.measured_stiffness_n_per_mm,
            "measurement_std_n_per_mm": case.measurement_std_n_per_mm,
            "nominal_stiffness_n_per_mm": case.nominal_stiffness_n_per_mm,
            "as_built_stiffness_n_per_mm": case.as_built_stiffness_n_per_mm,
        }
    )


def _error_stats(
    predictions: Sequence[float], references: Sequence[float]
) -> tuple[float, float]:
    pred = np.asarray(predictions, dtype=np.float64)
    ref = np.asarray(references, dtype=np.float64)
    diff = pred - ref
    rel_pct = np.abs(diff) / ref * 100.0
    return float(np.median(rel_pct)), float(np.sqrt(np.mean(diff * diff)))


def _clean_zero(value: float) -> float:
    return 0.0 if value == 0.0 else value


def _alignment_metrics(
    scores: Sequence[float],
    cycles: Sequence[float],
    serials: Sequence[str],
    top_k_worst: int,
) -> tuple[float, float, float, float]:
    s_arr = np.asarray(scores, dtype=np.float64)
    c_arr = np.asarray(cycles, dtype=np.float64)
    n = len(s_arr)
    if np.all(s_arr == s_arr[0]) or np.all(c_arr == c_arr[0]):
        spearman_align = 0.0
        kendall_align = 0.0
    else:
        raw_sp = float(spearmanr(s_arr, c_arr).statistic)
        raw_kt = float(kendalltau(s_arr, c_arr).statistic)
        spearman_align = 0.0 if math.isnan(raw_sp) else _clean_zero(-raw_sp)
        kendall_align = 0.0 if math.isnan(raw_kt) else _clean_zero(-raw_kt)

    concordant = 0.0
    comparable = 0
    for i in range(n):
        for j in range(i + 1, n):
            if c_arr[i] == c_arr[j]:
                continue
            comparable += 1
            if (s_arr[i] > s_arr[j] and c_arr[i] < c_arr[j]) or (
                s_arr[i] < s_arr[j] and c_arr[i] > c_arr[j]
            ):
                concordant += 1.0
            elif s_arr[i] == s_arr[j]:
                concordant += 0.5
    c_index = concordant / comparable if comparable > 0 else 0.0

    k = min(top_k_worst, n - 1)
    actual_order = sorted(range(n), key=lambda idx: (c_arr[idx], serials[idx]))
    pred_order = sorted(range(n), key=lambda idx: (-s_arr[idx], serials[idx]))
    actual_worst = {serials[idx] for idx in actual_order[:k]}
    pred_worst = {serials[idx] for idx in pred_order[:k]}
    recall = len(actual_worst & pred_worst) / k
    return spearman_align, kendall_align, c_index, recall


def _check_mapping_keys(
    mapping: Mapping[str, Any],
    required: frozenset[str],
    label: str,
) -> tuple[bool, list[str]]:
    errors: list[str] = []
    actual = set(mapping.keys())
    missing = sorted(required - actual, key=repr)
    extra = sorted(actual - required, key=repr)
    if missing:
        errors.append(
            f"{label} missing required key(s): {', '.join(repr(k) for k in missing)}"
        )
    if extra:
        errors.append(f"{label} unexpected key(s): {', '.join(repr(k) for k in extra)}")
    return (not missing and not extra), errors


# -- Data contracts ---------------------------------------------------------


@dataclass(frozen=True, slots=True)
class StiffnessSpecimenCase:
    """Single specimen record for Track 1 whole-specimen stiffness validation."""

    serial_number: str
    role: CouponRole | str
    nominal_stiffness_n_per_mm: float
    as_built_stiffness_n_per_mm: float
    threshold_stiffness_band_n_per_mm: tuple[float, float]
    measured_stiffness_n_per_mm: float
    measurement_std_n_per_mm: float
    u_num_n_per_mm: float = 0.0
    porosity_fraction: float = 0.0
    metadata: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        serial = validate_serial_number(self.serial_number)
        role = _coerce_role(self.role)
        k_nom = _require_finite_float(
            self.nominal_stiffness_n_per_mm,
            f"{serial}.nominal_stiffness_n_per_mm",
            positive=True,
        )
        k_ab = _require_finite_float(
            self.as_built_stiffness_n_per_mm,
            f"{serial}.as_built_stiffness_n_per_mm",
            positive=True,
        )
        if len(self.threshold_stiffness_band_n_per_mm) != 2:
            raise AsBuiltError(
                f"{serial}.threshold_stiffness_band_n_per_mm must be a 2-tuple"
            )
        b_lo = _require_finite_float(
            self.threshold_stiffness_band_n_per_mm[0],
            f"{serial}.threshold_stiffness_band_n_per_mm[0]",
            positive=True,
        )
        b_hi = _require_finite_float(
            self.threshold_stiffness_band_n_per_mm[1],
            f"{serial}.threshold_stiffness_band_n_per_mm[1]",
            positive=True,
        )
        if b_lo > b_hi:
            raise AsBuiltError(
                f"{serial}.threshold_stiffness_band_n_per_mm lower bound "
                f"{b_lo} exceeds upper bound {b_hi}"
            )
        k_meas = _require_finite_float(
            self.measured_stiffness_n_per_mm,
            f"{serial}.measured_stiffness_n_per_mm",
            positive=True,
        )
        u_meas = _require_finite_float(
            self.measurement_std_n_per_mm,
            f"{serial}.measurement_std_n_per_mm",
            positive=True,
        )
        u_num = _require_finite_float(
            self.u_num_n_per_mm,
            f"{serial}.u_num_n_per_mm",
            non_negative=True,
        )
        por = _require_finite_float(
            self.porosity_fraction,
            f"{serial}.porosity_fraction",
            non_negative=True,
        )
        if por > 1.0:
            raise AsBuiltError(f"{serial}.porosity_fraction must lie in [0.0, 1.0]")
        if not isinstance(self.metadata, Mapping):
            raise AsBuiltError(f"{serial}.metadata must be a mapping")
        meta_copy: dict[str, str] = {}
        for k, v in self.metadata.items():
            if not isinstance(k, str) or not isinstance(v, str):
                raise AsBuiltError(f"{serial}.metadata entries must map str to str")
            meta_copy[k] = v

        object.__setattr__(self, "serial_number", serial)
        object.__setattr__(self, "role", role)
        object.__setattr__(self, "nominal_stiffness_n_per_mm", k_nom)
        object.__setattr__(self, "as_built_stiffness_n_per_mm", k_ab)
        object.__setattr__(self, "threshold_stiffness_band_n_per_mm", (b_lo, b_hi))
        object.__setattr__(self, "measured_stiffness_n_per_mm", k_meas)
        object.__setattr__(self, "measurement_std_n_per_mm", u_meas)
        object.__setattr__(self, "u_num_n_per_mm", u_num)
        object.__setattr__(self, "porosity_fraction", por)
        object.__setattr__(self, "metadata", copy.deepcopy(meta_copy))

    def document(self) -> dict[str, Any]:
        role_val = self.role.value if isinstance(self.role, CouponRole) else self.role
        return {
            "serial_number": self.serial_number,
            "role": role_val,
            "nominal_stiffness_n_per_mm": self.nominal_stiffness_n_per_mm,
            "as_built_stiffness_n_per_mm": self.as_built_stiffness_n_per_mm,
            "threshold_stiffness_band_n_per_mm": [
                self.threshold_stiffness_band_n_per_mm[0],
                self.threshold_stiffness_band_n_per_mm[1],
            ],
            "measured_stiffness_n_per_mm": self.measured_stiffness_n_per_mm,
            "measurement_std_n_per_mm": self.measurement_std_n_per_mm,
            "u_num_n_per_mm": self.u_num_n_per_mm,
            "porosity_fraction": self.porosity_fraction,
            "metadata": copy.deepcopy(dict(self.metadata)),
        }


@dataclass(frozen=True, slots=True)
class StiffnessValidationResult:
    """Result of Track 1 whole-specimen stiffness validation under ASME V&V 10."""

    dataset_name: str
    is_synthetic_only: bool
    experimental_validation_tier: ExperimentalValidationTier
    passed_vv10: bool
    coverage_factor_k: float
    calibration_specimen_ids: tuple[str, ...]
    holdout_specimen_ids: tuple[str, ...]
    fixture_spec: FixtureComplianceSpec | None
    calibration_sha256: str
    nominal_median_rel_error_pct: float
    nominal_rmse_n_per_mm: float
    as_built_raw_median_rel_error_pct: float
    as_built_raw_rmse_n_per_mm: float
    as_built_fixture_corrected_median_rel_error_pct: float
    as_built_fixture_corrected_rmse_n_per_mm: float
    threshold_band_coverage_rate: float
    max_validation_ratio: float
    holdout_specimen_summaries: tuple[Mapping[str, Any], ...]
    reason: str

    def document(self) -> dict[str, Any]:
        return {
            "dataset_name": self.dataset_name,
            "is_synthetic_only": self.is_synthetic_only,
            "experimental_validation_tier": self.experimental_validation_tier.value,
            "passed_vv10": self.passed_vv10,
            "coverage_factor_k": self.coverage_factor_k,
            "calibration_specimen_ids": list(self.calibration_specimen_ids),
            "holdout_specimen_ids": list(self.holdout_specimen_ids),
            "fixture_spec": (
                None if self.fixture_spec is None else self.fixture_spec.document()
            ),
            "calibration_sha256": self.calibration_sha256,
            "nominal_median_rel_error_pct": self.nominal_median_rel_error_pct,
            "nominal_rmse_n_per_mm": self.nominal_rmse_n_per_mm,
            "as_built_raw_median_rel_error_pct": self.as_built_raw_median_rel_error_pct,
            "as_built_raw_rmse_n_per_mm": self.as_built_raw_rmse_n_per_mm,
            "as_built_fixture_corrected_median_rel_error_pct": (
                self.as_built_fixture_corrected_median_rel_error_pct
            ),
            "as_built_fixture_corrected_rmse_n_per_mm": (
                self.as_built_fixture_corrected_rmse_n_per_mm
            ),
            "threshold_band_coverage_rate": self.threshold_band_coverage_rate,
            "max_validation_ratio": self.max_validation_ratio,
            "holdout_specimen_summaries": [
                copy.deepcopy(dict(summary))
                for summary in self.holdout_specimen_summaries
            ],
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class FatigueRankingSpecimenCase:
    """Single specimen record for Track 2 matched-group fatigue-criticality ranking."""

    serial_number: str
    condition_group: str
    criticality_index_mpa_sqrt_m: float
    bulk_porosity_fraction: float
    observed_cycles_to_failure: float
    runout: bool = False

    def __post_init__(self) -> None:
        serial = validate_serial_number(self.serial_number)
        group = _require_nonempty_str(self.condition_group, f"{serial}.condition_group")
        crit = _require_finite_float(
            self.criticality_index_mpa_sqrt_m,
            f"{serial}.criticality_index_mpa_sqrt_m",
            non_negative=True,
        )
        por = _require_finite_float(
            self.bulk_porosity_fraction,
            f"{serial}.bulk_porosity_fraction",
            non_negative=True,
        )
        if por > 1.0:
            raise AsBuiltError(
                f"{serial}.bulk_porosity_fraction must lie in [0.0, 1.0]"
            )
        cycles = _require_finite_float(
            self.observed_cycles_to_failure,
            f"{serial}.observed_cycles_to_failure",
            positive=True,
        )
        if not isinstance(self.runout, bool):
            raise AsBuiltError(f"{serial}.runout must be a boolean")

        object.__setattr__(self, "serial_number", serial)
        object.__setattr__(self, "condition_group", group)
        object.__setattr__(self, "criticality_index_mpa_sqrt_m", crit)
        object.__setattr__(self, "bulk_porosity_fraction", por)
        object.__setattr__(self, "observed_cycles_to_failure", cycles)

    def document(self) -> dict[str, Any]:
        return {
            "serial_number": self.serial_number,
            "condition_group": self.condition_group,
            "criticality_index_mpa_sqrt_m": self.criticality_index_mpa_sqrt_m,
            "bulk_porosity_fraction": self.bulk_porosity_fraction,
            "observed_cycles_to_failure": self.observed_cycles_to_failure,
            "runout": self.runout,
        }


@dataclass(frozen=True, slots=True)
class FatigueGroupRankingMetrics:
    """Ranking alignment metrics inside one matched stress/condition group."""

    condition_group: str
    specimen_count: int
    excluded_runout_count: int
    spearman_alignment: float
    kendall_alignment: float
    c_index: float
    top_k_worst_recall: float
    bulk_porosity_spearman_alignment: float
    bulk_porosity_kendall_alignment: float
    bulk_porosity_c_index: float
    bulk_porosity_top_k_worst_recall: float

    def document(self) -> dict[str, Any]:
        return {
            "condition_group": self.condition_group,
            "specimen_count": self.specimen_count,
            "excluded_runout_count": self.excluded_runout_count,
            "spearman_alignment": self.spearman_alignment,
            "kendall_alignment": self.kendall_alignment,
            "c_index": self.c_index,
            "top_k_worst_recall": self.top_k_worst_recall,
            "bulk_porosity_spearman_alignment": self.bulk_porosity_spearman_alignment,
            "bulk_porosity_kendall_alignment": self.bulk_porosity_kendall_alignment,
            "bulk_porosity_c_index": self.bulk_porosity_c_index,
            "bulk_porosity_top_k_worst_recall": self.bulk_porosity_top_k_worst_recall,
        }


@dataclass(frozen=True, slots=True)
class FatigueRankingValidationResult:
    """Result of Track 2 relative fatigue-criticality ranking (never claims life)."""

    dataset_name: str
    is_synthetic_only: bool
    absolute_fatigue_life_claimed: Literal[False]
    cycles_to_failure_predicted: None
    total_specimens: int
    excluded_runout_count: int
    group_metrics: tuple[FatigueGroupRankingMetrics, ...]
    mean_spearman_alignment: float
    mean_kendall_alignment: float
    mean_c_index: float
    mean_top_k_worst_recall: float
    bulk_porosity_mean_spearman_alignment: float
    bulk_porosity_mean_kendall_alignment: float
    bulk_porosity_mean_c_index: float
    bulk_porosity_mean_top_k_worst_recall: float
    fatigue_scope_warning: str

    def document(self) -> dict[str, Any]:
        return {
            "dataset_name": self.dataset_name,
            "is_synthetic_only": self.is_synthetic_only,
            "absolute_fatigue_life_claimed": False,
            "cycles_to_failure_predicted": None,
            "total_specimens": self.total_specimens,
            "excluded_runout_count": self.excluded_runout_count,
            "group_metrics": [g.document() for g in self.group_metrics],
            "mean_spearman_alignment": self.mean_spearman_alignment,
            "mean_kendall_alignment": self.mean_kendall_alignment,
            "mean_c_index": self.mean_c_index,
            "mean_top_k_worst_recall": self.mean_top_k_worst_recall,
            "bulk_porosity_mean_spearman_alignment": (
                self.bulk_porosity_mean_spearman_alignment
            ),
            "bulk_porosity_mean_kendall_alignment": (
                self.bulk_porosity_mean_kendall_alignment
            ),
            "bulk_porosity_mean_c_index": self.bulk_porosity_mean_c_index,
            "bulk_porosity_mean_top_k_worst_recall": (
                self.bulk_porosity_mean_top_k_worst_recall
            ),
            "fatigue_scope_warning": self.fatigue_scope_warning,
        }


@dataclass(frozen=True, slots=True)
class AsBuiltBenchmarkReport:
    """Signed report combining Track 1 stiffness and Track 2 fatigue-ranking runs."""

    schema: str
    dataset_name: str
    homogenization_law: HomogenizationLaw
    n_specimens: int
    seed: int
    stiffness_validation: StiffnessValidationResult
    fatigue_ranking_validation: FatigueRankingValidationResult
    claim: Mapping[str, Any]
    receipt_sha256: str

    def document(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "dataset_name": self.dataset_name,
            "homogenization_law": self.homogenization_law,
            "n_specimens": self.n_specimens,
            "seed": self.seed,
            "stiffness_validation": self.stiffness_validation.document(),
            "fatigue_ranking_validation": self.fatigue_ranking_validation.document(),
            "claim": copy.deepcopy(dict(self.claim)),
            "receipt_sha256": self.receipt_sha256,
        }


# -- Track 1: Whole-specimen stiffness validation ---------------------------


def evaluate_stiffness_validation(
    cases: Sequence[StiffnessSpecimenCase],
    *,
    dataset_name: str,
    is_synthetic_only: bool,
    fixture_spec: FixtureComplianceSpec | None = None,
    coverage_factor_k: float = 2.0,
) -> StiffnessValidationResult:
    """Evaluate whole-specimen stiffness predictions with strict anti-leakage checks."""
    ds_name = _require_nonempty_str(dataset_name, "dataset_name")
    if not isinstance(is_synthetic_only, bool):
        raise AsBuiltError("is_synthetic_only must be a boolean")
    k_cov = _require_finite_float(coverage_factor_k, "coverage_factor_k", positive=True)
    if not cases:
        raise AsBuiltError("At least one StiffnessSpecimenCase is required")
    if fixture_spec is not None and not isinstance(fixture_spec, FixtureComplianceSpec):
        raise AsBuiltError("fixture_spec must be a FixtureComplianceSpec or None")

    seen_serials: dict[str, CouponRole] = {}
    cal_cases: list[StiffnessSpecimenCase] = []
    holdout_cases: list[StiffnessSpecimenCase] = []
    for case in cases:
        if not isinstance(case, StiffnessSpecimenCase):
            raise AsBuiltError(
                "cases must contain only StiffnessSpecimenCase instances"
            )
        role = _coerce_role(case.role)
        prev_role = seen_serials.get(case.serial_number)
        if prev_role is not None:
            if prev_role is role:
                raise AsBuiltError(
                    f"Duplicate serial_number {case.serial_number!r} within role "
                    f"{role.value}"
                )
            raise AsBuiltError(
                f"Calibration/holdout leakage: serial_number {case.serial_number!r} "
                f"appears in both {prev_role.value} and {role.value}"
            )
        seen_serials[case.serial_number] = role
        if role is CouponRole.CALIBRATION:
            cal_cases.append(case)
        else:
            holdout_cases.append(case)

    cal_hashes = {_measurement_hash(c): c.serial_number for c in cal_cases}
    for case in holdout_cases:
        h = _measurement_hash(case)
        if h in cal_hashes:
            raise AsBuiltError(
                f"Calibration/holdout leakage: holdout specimen {case.serial_number!r} "
                f"duplicates measurement hash of calibration specimen "
                f"{cal_hashes[h]!r}"
            )

    if not holdout_cases:
        raise AsBuiltError("At least one VALIDATION_HOLDOUT specimen is required")

    cal_cases.sort(key=lambda c: c.serial_number)
    holdout_cases.sort(key=lambda c: c.serial_number)
    cal_ids = tuple(c.serial_number for c in cal_cases)
    holdout_ids = tuple(c.serial_number for c in holdout_cases)

    active_fixture: FixtureComplianceSpec | None = fixture_spec
    if active_fixture is None and cal_cases:
        active_fixture = calibrate_fixture_compliance_from_records(
            [
                (c.measured_stiffness_n_per_mm, c.as_built_stiffness_n_per_mm)
                for c in cal_cases
            ]
        )

    cal_payload: dict[str, Any] = {
        "fixture_spec": None if active_fixture is None else active_fixture.document(),
        "calibration_specimen_ids": list(cal_ids),
    }
    calibration_sha256 = _sha256_canonical(cal_payload)

    nom_preds: list[float] = []
    ab_preds: list[float] = []
    k_meas_list: list[float] = []
    k_corr_list: list[float] = []
    ratios: list[float] = []
    in_band_count = 0
    summaries: list[Mapping[str, Any]] = []

    for case in holdout_cases:
        k_meas = case.measured_stiffness_n_per_mm
        u_exp = case.measurement_std_n_per_mm
        if active_fixture is not None:
            corr = separate_fixture_compliance(
                k_meas,
                active_fixture,
                measurement_std_n_per_mm=u_exp,
            )
            k_corr = corr.corrected_specimen_stiffness_n_per_mm
            u_corr = corr.corrected_std_n_per_mm
        else:
            k_corr = k_meas
            u_corr = u_exp

        b_lo, b_hi = case.threshold_stiffness_band_n_per_mm
        u_seg = 0.5 * (b_hi - b_lo)
        u_val = math.hypot(case.u_num_n_per_mm, u_seg, u_corr)
        if not (math.isfinite(u_val) and u_val > 0.0):
            raise AsBuiltError(
                f"Combined validation uncertainty u_val must be positive for "
                f"{case.serial_number!r}"
            )
        comp_err = abs(case.as_built_stiffness_n_per_mm - k_corr)
        ratio = comp_err / (k_cov * u_val)
        in_band = (b_lo - k_cov * u_corr) <= k_corr <= (b_hi + k_cov * u_corr)
        if in_band:
            in_band_count += 1

        nom_preds.append(case.nominal_stiffness_n_per_mm)
        ab_preds.append(case.as_built_stiffness_n_per_mm)
        k_meas_list.append(k_meas)
        k_corr_list.append(k_corr)
        ratios.append(ratio)
        summaries.append(
            {
                "serial_number": case.serial_number,
                "nominal_stiffness_n_per_mm": case.nominal_stiffness_n_per_mm,
                "as_built_stiffness_n_per_mm": case.as_built_stiffness_n_per_mm,
                "threshold_stiffness_band_n_per_mm": [b_lo, b_hi],
                "measured_stiffness_n_per_mm": k_meas,
                "corrected_stiffness_n_per_mm": k_corr,
                "u_num_n_per_mm": case.u_num_n_per_mm,
                "u_seg_n_per_mm": u_seg,
                "u_corr_n_per_mm": u_corr,
                "u_val_n_per_mm": u_val,
                "comparison_error_n_per_mm": comp_err,
                "validation_ratio": ratio,
                "in_threshold_band": in_band,
                "porosity_fraction": case.porosity_fraction,
            }
        )

    nom_med_err, nom_rmse = _error_stats(nom_preds, k_corr_list)
    raw_med_err, raw_rmse = _error_stats(ab_preds, k_meas_list)
    corr_med_err, corr_rmse = _error_stats(ab_preds, k_corr_list)
    band_cov_rate = in_band_count / len(holdout_cases)
    max_ratio = max(ratios)

    has_fixture_basis = bool(cal_cases) or (
        active_fixture is not None
        and active_fixture.source == "stated"
        and math.isfinite(active_fixture.fixture_stiffness_std_n_per_mm)
    )
    can_promote = (
        (not is_synthetic_only) and (len(holdout_cases) >= 2) and has_fixture_basis
    )
    passed_vv10 = can_promote and (max_ratio <= 1.0)

    if is_synthetic_only:
        tier = ExperimentalValidationTier.UNVALIDATED
        reason = (
            "Synthetic-only cohort remains unconditionally UNVALIDATED under "
            "ASME V&V 10 regardless of validation_ratio."
        )
    elif passed_vv10:
        tier = ExperimentalValidationTier.HOLDOUT_EXPERIMENTALLY_VALIDATED
        reason = (
            f"All {len(holdout_cases)} blind holdout specimens satisfied "
            f"validation_ratio <= 1.0 (max={max_ratio:.4f}, k={k_cov:.2f})."
        )
    elif cal_cases:
        tier = ExperimentalValidationTier.COUPON_CALIBRATED
        if len(holdout_cases) < 2:
            reason = (
                "Fewer than 2 blind holdout specimens provided; capped at "
                "COUPON_CALIBRATED."
            )
        else:
            reason = (
                f"Holdout validation budget exceeded (max validation_ratio="
                f"{max_ratio:.4f} > 1.0); capped at COUPON_CALIBRATED."
            )
    else:
        tier = ExperimentalValidationTier.UNVALIDATED
        if not has_fixture_basis:
            reason = (
                "No calibration specimens and no stated fixture compliance spec; "
                "remains UNVALIDATED."
            )
        elif len(holdout_cases) < 2:
            reason = (
                "Fewer than 2 blind holdout specimens provided without calibration "
                "specimens; remains UNVALIDATED."
            )
        else:
            reason = (
                f"Holdout validation budget exceeded (max validation_ratio="
                f"{max_ratio:.4f} > 1.0); remains UNVALIDATED."
            )

    return StiffnessValidationResult(
        dataset_name=ds_name,
        is_synthetic_only=is_synthetic_only,
        experimental_validation_tier=tier,
        passed_vv10=passed_vv10,
        coverage_factor_k=k_cov,
        calibration_specimen_ids=cal_ids,
        holdout_specimen_ids=holdout_ids,
        fixture_spec=active_fixture,
        calibration_sha256=calibration_sha256,
        nominal_median_rel_error_pct=nom_med_err,
        nominal_rmse_n_per_mm=nom_rmse,
        as_built_raw_median_rel_error_pct=raw_med_err,
        as_built_raw_rmse_n_per_mm=raw_rmse,
        as_built_fixture_corrected_median_rel_error_pct=corr_med_err,
        as_built_fixture_corrected_rmse_n_per_mm=corr_rmse,
        threshold_band_coverage_rate=band_cov_rate,
        max_validation_ratio=max_ratio,
        holdout_specimen_summaries=tuple(summaries),
        reason=reason,
    )


# -- Track 2: Matched-group fatigue-criticality ranking ---------------------


def evaluate_fatigue_ranking_validation(
    cases: Sequence[FatigueRankingSpecimenCase],
    *,
    dataset_name: str,
    is_synthetic_only: bool,
    top_k_worst: int = 2,
) -> FatigueRankingValidationResult:
    """Evaluate matched-group relative criticality ranking vs. bulk porosity."""
    ds_name = _require_nonempty_str(dataset_name, "dataset_name")
    if not isinstance(is_synthetic_only, bool):
        raise AsBuiltError("is_synthetic_only must be a boolean")
    if isinstance(top_k_worst, bool) or not isinstance(top_k_worst, int):
        raise AsBuiltError("top_k_worst must be a positive integer")
    if top_k_worst < 1:
        raise AsBuiltError("top_k_worst must be >= 1")
    if not cases:
        raise AsBuiltError("At least one FatigueRankingSpecimenCase is required")

    seen_serials: set[str] = set()
    by_group: dict[str, list[FatigueRankingSpecimenCase]] = {}
    for case in cases:
        if not isinstance(case, FatigueRankingSpecimenCase):
            raise AsBuiltError(
                "cases must contain only FatigueRankingSpecimenCase instances"
            )
        if case.serial_number in seen_serials:
            raise AsBuiltError(
                f"Duplicate serial_number {case.serial_number!r} in fatigue cohort"
            )
        seen_serials.add(case.serial_number)
        by_group.setdefault(case.condition_group, []).append(case)

    group_metrics_list: list[FatigueGroupRankingMetrics] = []
    for group_name in sorted(by_group):
        group_cases = sorted(by_group[group_name], key=lambda c: c.serial_number)
        excluded = sum(1 for c in group_cases if c.runout)
        active = [c for c in group_cases if not c.runout]
        if len(active) < 3:
            continue
        serials = [c.serial_number for c in active]
        crit = [c.criticality_index_mpa_sqrt_m for c in active]
        por = [c.bulk_porosity_fraction for c in active]
        cycles = [c.observed_cycles_to_failure for c in active]

        sp, kt, ci, rec = _alignment_metrics(crit, cycles, serials, top_k_worst)
        bsp, bkt, bci, brec = _alignment_metrics(por, cycles, serials, top_k_worst)
        group_metrics_list.append(
            FatigueGroupRankingMetrics(
                condition_group=group_name,
                specimen_count=len(active),
                excluded_runout_count=excluded,
                spearman_alignment=sp,
                kendall_alignment=kt,
                c_index=ci,
                top_k_worst_recall=rec,
                bulk_porosity_spearman_alignment=bsp,
                bulk_porosity_kendall_alignment=bkt,
                bulk_porosity_c_index=bci,
                bulk_porosity_top_k_worst_recall=brec,
            )
        )

    if not group_metrics_list:
        raise AsBuiltError(
            "At least one condition_group with >= 3 non-runout specimens is required"
        )

    n_groups = len(group_metrics_list)
    total_runouts = sum(1 for c in cases if c.runout)
    return FatigueRankingValidationResult(
        dataset_name=ds_name,
        is_synthetic_only=is_synthetic_only,
        absolute_fatigue_life_claimed=False,
        cycles_to_failure_predicted=None,
        total_specimens=len(cases),
        excluded_runout_count=total_runouts,
        group_metrics=tuple(group_metrics_list),
        mean_spearman_alignment=sum(g.spearman_alignment for g in group_metrics_list)
        / n_groups,
        mean_kendall_alignment=sum(g.kendall_alignment for g in group_metrics_list)
        / n_groups,
        mean_c_index=sum(g.c_index for g in group_metrics_list) / n_groups,
        mean_top_k_worst_recall=sum(g.top_k_worst_recall for g in group_metrics_list)
        / n_groups,
        bulk_porosity_mean_spearman_alignment=sum(
            g.bulk_porosity_spearman_alignment for g in group_metrics_list
        )
        / n_groups,
        bulk_porosity_mean_kendall_alignment=sum(
            g.bulk_porosity_kendall_alignment for g in group_metrics_list
        )
        / n_groups,
        bulk_porosity_mean_c_index=sum(
            g.bulk_porosity_c_index for g in group_metrics_list
        )
        / n_groups,
        bulk_porosity_mean_top_k_worst_recall=sum(
            g.bulk_porosity_top_k_worst_recall for g in group_metrics_list
        )
        / n_groups,
        fatigue_scope_warning=FATIGUE_RANKING_SCOPE_WARNING,
    )


# -- Built-in synthetic cantilever benchmark --------------------------------


def _make_synthetic_cantilever_ct(
    *,
    serial_number: str,
    wall_offset_mm: float,
    pore_center_mm: tuple[float, float, float],
    pore_radius_mm: float,
) -> InspectionScan:
    origin = (-2.0, -2.0, -2.0)
    voxel_size = (1.0, 1.0, 1.0)
    shape = (44, 16, 16)
    xs = origin[0] + (np.arange(shape[0], dtype=np.float64) + 0.5) * voxel_size[0]
    ys = origin[1] + (np.arange(shape[1], dtype=np.float64) + 0.5) * voxel_size[1]
    zs = origin[2] + (np.arange(shape[2], dtype=np.float64) + 0.5) * voxel_size[2]
    gx: NDArray[np.float64]
    gy: NDArray[np.float64]
    gz: NDArray[np.float64]
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")

    d_box = np.maximum.reduce(
        [
            -gx - wall_offset_mm,
            gx - (_BUILTIN_LENGTH_MM + wall_offset_mm),
            -gy - wall_offset_mm,
            gy - (_BUILTIN_WIDTH_MM + wall_offset_mm),
            -gz - wall_offset_mm,
            gz - (_BUILTIN_HEIGHT_MM + wall_offset_mm),
        ]
    )
    cx, cy, cz = pore_center_mm
    d_pore = pore_radius_mm - np.sqrt((gx - cx) ** 2 + (gy - cy) ** 2 + (gz - cz) ** 2)
    sdf = np.maximum(d_box, d_pore)
    volume = np.clip(0.5 - sdf * 0.7, 0.15, 0.85)
    vol_bytes = volume.tobytes()
    digest = hashlib.sha256(vol_bytes).hexdigest()
    return InspectionScan(
        modality="ct_volume",
        source_path=f"builtin://{serial_number}.npz",
        source_sha256=digest,
        volume=volume,
        voxel_size_mm=voxel_size,
        origin_mm=origin,
        default_threshold=0.5,
        is_binary=False,
        invert_intensity=False,
    )


def run_builtin_as_built_benchmark(
    *,
    n_specimens: int = 8,
    homogenization_law: HomogenizationLaw = "mori_tanaka",
    fixture_stiffness_n_per_mm: float = 2500.0,
    seed: int = 0,
) -> AsBuiltBenchmarkReport:
    """Run the fast built-in synthetic cantilever CT stiffness & fatigue benchmark."""
    if isinstance(n_specimens, bool) or not isinstance(n_specimens, int):
        raise AsBuiltError("n_specimens must be an integer")
    if not (6 <= n_specimens <= 24):
        raise AsBuiltError("n_specimens must satisfy 6 <= n_specimens <= 24")
    if homogenization_law not in _VALID_LAWS:
        raise AsBuiltError(
            f"homogenization_law must be one of {sorted(_VALID_LAWS)}, "
            f"got {homogenization_law!r}"
        )
    k_fix = _require_finite_float(
        fixture_stiffness_n_per_mm, "fixture_stiffness_n_per_mm", positive=True
    )
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise AsBuiltError("seed must be a non-negative integer")

    mesh = make_brick_tet4_mesh(
        _BUILTIN_LENGTH_MM, _BUILTIN_WIDTH_MM, _BUILTIN_HEIGHT_MM, nx=8, ny=3, nz=3
    )
    dirichlet_bcs = (
        DirichletBC3D(
            name="clamp_root",
            face_tags=("x_min",),
            components=("x", "y", "z"),
            values_mm=(0.0, 0.0, 0.0),
        ),
    )
    load_cases = (
        TractionBC3D(
            name="tip_bending",
            face_tags=("x_max",),
            traction_mpa=(0.0, 0.0, -10.0),
        ),
    )
    cfg = HomogenizationConfig(law=homogenization_law)
    rng = np.random.default_rng(seed)
    n_cal = max(2, n_specimens // 3)
    eye3 = np.eye(3, dtype=np.float64)
    zero3 = np.zeros(3, dtype=np.float64)

    stiff_cases: list[StiffnessSpecimenCase] = []
    fatigue_raw: list[tuple[str, float, float]] = []

    for idx in range(n_specimens):
        serial = f"SYN-SPEC-{idx + 1:02d}"
        role = CouponRole.CALIBRATION if idx < n_cal else CouponRole.VALIDATION_HOLDOUT
        is_root_critical = (idx % 2) == 0
        if is_root_critical:
            # Moderate pore near the high-stress root tensile face (smaller volume,
            # much higher Murakami proxy K).
            pore_center = (
                float(rng.uniform(6.5, 9.5)),
                float(rng.uniform(5.5, 6.5)),
                float(rng.uniform(9.1, 9.5)),
            )
            pore_radius = float(rng.uniform(1.55, 1.85))
            wall_offset = float(rng.uniform(-0.35, -0.05))
        else:
            # Larger pore near the low-stress neutral axis / free tip (larger bulk
            # porosity, much lower Murakami proxy K).
            pore_center = (
                float(rng.uniform(28.0, 32.0)),
                float(rng.uniform(5.5, 6.5)),
                float(rng.uniform(5.7, 6.3)),
            )
            pore_radius = float(rng.uniform(2.70, 3.10))
            wall_offset = float(rng.uniform(-0.15, 0.10))

        scan = _make_synthetic_cantilever_ct(
            serial_number=serial,
            wall_offset_mm=wall_offset,
            pore_center_mm=pore_center,
            pore_radius_mm=pore_radius,
        )
        reg = register_scan_to_nominal(
            mesh,
            scan,
            initial_rotation=eye3,
            initial_translation_mm=zero3,
            max_icp_points=512,
            max_icp_iters=10,
        )
        pores = extract_internal_pores(
            mesh,
            scan,
            reg,
            principal_load_axis=(1.0, 0.0, 0.0),
        )
        stiff_res, sigma_nom = evaluate_as_built_stiffness(
            mesh,
            scan,
            reg,
            pores,
            youngs_modulus_mpa=_BUILTIN_E_MPA,
            poisson_ratio=_BUILTIN_NU,
            density_g_per_cm3=_BUILTIN_DENSITY_G_CM3,
            dirichlet_bcs=dirichlet_bcs,
            load_cases=load_cases,
            config=cfg,
        )
        fat_res = rank_fatigue_critical_locations(mesh, reg, pores, sigma_nom)

        k_true = stiff_res.as_built_stiffness_n_per_mm
        k_series = 1.0 / (1.0 / k_true + 1.0 / k_fix)
        u_exp = max(1.0, 0.004 * k_series)
        k_meas = float(
            np.clip(
                k_series + float(rng.normal(0.0, u_exp)),
                0.01 * k_series,
                0.98 * k_fix,
            )
        )
        porosity = float(pores.internal_porosity_fraction or 0.0)
        stiff_cases.append(
            StiffnessSpecimenCase(
                serial_number=serial,
                role=role,
                nominal_stiffness_n_per_mm=stiff_res.nominal_stiffness_n_per_mm,
                as_built_stiffness_n_per_mm=k_true,
                threshold_stiffness_band_n_per_mm=(
                    stiff_res.threshold_stiffness_band_n_per_mm
                ),
                measured_stiffness_n_per_mm=k_meas,
                measurement_std_n_per_mm=u_exp,
                u_num_n_per_mm=0.005 * k_true,
                porosity_fraction=porosity,
                metadata={
                    "defect_class": "root_near_surface"
                    if is_root_critical
                    else "tip_interior"
                },
            )
        )
        fatigue_raw.append(
            (serial, float(fat_res.specimen_criticality_index_mpa_sqrt_m), porosity)
        )

    k_ref = max(float(np.median([item[1] for item in fatigue_raw])), 1.0e-6)
    fatigue_cases: list[FatigueRankingSpecimenCase] = []
    for serial, k_idx, porosity in fatigue_raw:
        eff_k = max(k_idx, 1.0e-6)
        cycles = float(2.0e5 * ((k_ref / eff_k) ** 3.0)) * math.exp(
            float(rng.normal(0.0, 0.04))
        )
        fatigue_cases.append(
            FatigueRankingSpecimenCase(
                serial_number=serial,
                condition_group="bending_R0.1",
                criticality_index_mpa_sqrt_m=k_idx,
                bulk_porosity_fraction=porosity,
                observed_cycles_to_failure=max(1.0, cycles),
                runout=False,
            )
        )

    dataset_name = "builtin-synthetic-cantilever-ct"
    stiff_val = evaluate_stiffness_validation(
        stiff_cases,
        dataset_name=dataset_name,
        is_synthetic_only=True,
        coverage_factor_k=2.0,
    )
    fat_val = evaluate_fatigue_ranking_validation(
        fatigue_cases,
        dataset_name=dataset_name,
        is_synthetic_only=True,
        top_k_worst=2,
    )
    claim_doc: dict[str, Any] = {
        "numerical_only": True,
        "is_synthetic_only": True,
        "experimental_validation_tier": ExperimentalValidationTier.UNVALIDATED.value,
        "absolute_fatigue_life_claimed": False,
        "scope": AS_BUILT_BENCHMARK_SCOPE,
    }
    unsigned: dict[str, Any] = {
        "schema": AS_BUILT_BENCHMARK_SCHEMA,
        "dataset_name": dataset_name,
        "homogenization_law": homogenization_law,
        "n_specimens": n_specimens,
        "seed": seed,
        "stiffness_validation": stiff_val.document(),
        "fatigue_ranking_validation": fat_val.document(),
        "claim": claim_doc,
    }
    receipt = _sha256_canonical(unsigned)
    return AsBuiltBenchmarkReport(
        schema=AS_BUILT_BENCHMARK_SCHEMA,
        dataset_name=dataset_name,
        homogenization_law=homogenization_law,
        n_specimens=n_specimens,
        seed=seed,
        stiffness_validation=stiff_val,
        fatigue_ranking_validation=fat_val,
        claim=claim_doc,
        receipt_sha256=receipt,
    )


# -- Offline verifier -------------------------------------------------------


def verify_as_built_benchmark_report(
    doc: Mapping[str, Any],
) -> tuple[bool, tuple[str, ...]]:
    """Verify schema, keys, nested calibration hash, epistemic caps, and receipt."""
    if not isinstance(doc, Mapping):
        return False, ("benchmark report document must be a mapping",)

    top_ok, errors = _check_mapping_keys(doc, _REQUIRED_BENCHMARK_KEYS, "report")
    if doc.get("schema") != AS_BUILT_BENCHMARK_SCHEMA:
        errors.append(
            f"schema must be {AS_BUILT_BENCHMARK_SCHEMA!r}, got {doc.get('schema')!r}"
        )

    stiff = doc.get("stiffness_validation")
    if not isinstance(stiff, Mapping):
        errors.append("stiffness_validation must be a mapping")
    else:
        stiff_map = cast(Mapping[str, Any], stiff)
        _, s_errs = _check_mapping_keys(
            stiff_map, _REQUIRED_STIFFNESS_KEYS, "stiffness_validation"
        )
        errors.extend(s_errs)
        raw_cal_sha = stiff_map.get("calibration_sha256")
        if not isinstance(raw_cal_sha, str) or not _SHA256_RE.fullmatch(raw_cal_sha):
            errors.append(
                "stiffness_validation.calibration_sha256 must be a 64-character "
                "lowercase hex string"
            )
        elif "fixture_spec" in stiff_map and "calibration_specimen_ids" in stiff_map:
            cal_payload = {
                "fixture_spec": stiff_map["fixture_spec"],
                "calibration_specimen_ids": stiff_map["calibration_specimen_ids"],
            }
            try:
                expected_cal_sha = _sha256_canonical(cal_payload)
            except (
                ContractValidationError,
                TypeError,
                ValueError,
                UnicodeEncodeError,
            ) as exc:
                errors.append(
                    f"stiffness_validation calibration payload is not canonical JSON: "
                    f"{exc}"
                )
            else:
                if not _safe_digest_eq(expected_cal_sha, raw_cal_sha):
                    errors.append(
                        f"stiffness_validation.calibration_sha256 mismatch "
                        f"(expected {expected_cal_sha}, got {raw_cal_sha!r})"
                    )

    fat = doc.get("fatigue_ranking_validation")
    if not isinstance(fat, Mapping):
        errors.append("fatigue_ranking_validation must be a mapping")
    else:
        fat_map = cast(Mapping[str, Any], fat)
        _, f_errs = _check_mapping_keys(
            fat_map, _REQUIRED_FATIGUE_KEYS, "fatigue_ranking_validation"
        )
        errors.extend(f_errs)
        if fat_map.get("absolute_fatigue_life_claimed") is not False:
            errors.append(
                "fatigue_ranking_validation.absolute_fatigue_life_claimed must be False"
            )
        if fat_map.get("cycles_to_failure_predicted") is not None:
            errors.append(
                "fatigue_ranking_validation.cycles_to_failure_predicted must be None"
            )

    syn_flags: dict[str, bool] = {}
    if isinstance(stiff, Mapping):
        raw_s_syn = stiff.get("is_synthetic_only")
        if not isinstance(raw_s_syn, bool):
            errors.append("stiffness_validation.is_synthetic_only must be a boolean")
        else:
            syn_flags["stiffness_validation"] = raw_s_syn
    if isinstance(fat, Mapping):
        raw_f_syn = fat.get("is_synthetic_only")
        if not isinstance(raw_f_syn, bool):
            errors.append(
                "fatigue_ranking_validation.is_synthetic_only must be a boolean"
            )
        else:
            syn_flags["fatigue_ranking_validation"] = raw_f_syn

    claim = doc.get("claim")
    if not isinstance(claim, Mapping):
        errors.append("claim must be a mapping")
    else:
        claim_map = cast(Mapping[str, Any], claim)
        _, c_errs = _check_mapping_keys(claim_map, _REQUIRED_CLAIM_KEYS, "claim")
        errors.extend(c_errs)
        if claim_map.get("absolute_fatigue_life_claimed") is not False:
            errors.append("claim.absolute_fatigue_life_claimed must be False")
        scope = claim_map.get("scope")
        if not isinstance(scope, str) or not scope.strip():
            errors.append("claim.scope must be a non-empty string")
        raw_c_syn = claim_map.get("is_synthetic_only")
        if not isinstance(raw_c_syn, bool):
            errors.append("claim.is_synthetic_only must be a boolean")
        else:
            syn_flags["claim"] = raw_c_syn

    if len(set(syn_flags.values())) > 1:
        detail = ", ".join(f"{k}={v}" for k, v in sorted(syn_flags.items()))
        errors.append(
            f"is_synthetic_only must agree across claim, stiffness_validation, and "
            f"fatigue_ranking_validation (got {detail})"
        )

    synthetic = any(val is True for val in syn_flags.values())
    all_nonsynthetic = len(syn_flags) == 3 and all(
        val is False for val in syn_flags.values()
    )
    valid_tiers = frozenset(t.value for t in ExperimentalValidationTier)
    if isinstance(claim, Mapping):
        claim_map = cast(Mapping[str, Any], claim)
        if synthetic and claim_map.get("numerical_only") is not True:
            errors.append("claim.numerical_only must be True for synthetic reports")
        claim_tier = claim_map.get("experimental_validation_tier")
        if not isinstance(claim_tier, str) or claim_tier not in valid_tiers:
            errors.append(
                f"claim.experimental_validation_tier {claim_tier!r} is not a valid "
                "ExperimentalValidationTier"
            )
        if isinstance(stiff, Mapping):
            stiff_map = cast(Mapping[str, Any], stiff)
            stiff_tier = stiff_map.get("experimental_validation_tier")
            if not isinstance(stiff_tier, str) or stiff_tier not in valid_tiers:
                errors.append(
                    f"stiffness_validation.experimental_validation_tier {stiff_tier!r} "
                    "is not a valid ExperimentalValidationTier"
                )
            passed_vv10 = stiff_map.get("passed_vv10")
            if not isinstance(passed_vv10, bool):
                errors.append("stiffness_validation.passed_vv10 must be a boolean")

            holdout_ids = stiff_map.get("holdout_specimen_ids")
            holdout_valid = isinstance(holdout_ids, list) and all(
                isinstance(item, str) for item in holdout_ids
            )
            if not holdout_valid:
                errors.append(
                    "stiffness_validation.holdout_specimen_ids must be a list of strings"
                )

            cal_ids = stiff_map.get("calibration_specimen_ids")
            cal_valid = isinstance(cal_ids, list) and all(
                isinstance(item, str) for item in cal_ids
            )
            if not cal_valid:
                errors.append(
                    "stiffness_validation.calibration_specimen_ids must be a list of strings"
                )

            raw_ratio = stiff_map.get("max_validation_ratio")
            ratio_f: float | None = None
            if isinstance(raw_ratio, (int, float)) and not isinstance(raw_ratio, bool):
                try:
                    cand_ratio = float(raw_ratio)
                except OverflowError:
                    cand_ratio = float("inf")
                if math.isfinite(cand_ratio) and cand_ratio >= 0.0:
                    ratio_f = cand_ratio
            if ratio_f is None:
                errors.append(
                    "stiffness_validation.max_validation_ratio must be a finite "
                    "non-negative number"
                )

            if synthetic:
                if stiff_tier != "UNVALIDATED":
                    errors.append(
                        "stiffness_validation.experimental_validation_tier must be "
                        "'UNVALIDATED' when is_synthetic_only is True"
                    )
                if claim_tier != "UNVALIDATED":
                    errors.append(
                        "claim.experimental_validation_tier must be 'UNVALIDATED' "
                        "when is_synthetic_only is True"
                    )
                if passed_vv10 is not False:
                    errors.append(
                        "stiffness_validation.passed_vv10 must be False when "
                        "is_synthetic_only is True"
                    )

            if claim_tier != stiff_tier:
                errors.append(
                    "claim.experimental_validation_tier must match "
                    "stiffness_validation.experimental_validation_tier"
                )

            if passed_vv10 is True:
                if not all_nonsynthetic:
                    errors.append(
                        "stiffness_validation.passed_vv10 cannot be True unless "
                        "is_synthetic_only is False across all sections"
                    )
                if stiff_tier != "HOLDOUT_EXPERIMENTALLY_VALIDATED":
                    errors.append(
                        "stiffness_validation.experimental_validation_tier must be "
                        "'HOLDOUT_EXPERIMENTALLY_VALIDATED' when passed_vv10 is True"
                    )
                if ratio_f is not None and ratio_f > 1.0:
                    errors.append(
                        "stiffness_validation.max_validation_ratio must be <= 1.0 "
                        "when passed_vv10 is True"
                    )
                if holdout_valid and len(cast(list[str], holdout_ids)) < 2:
                    errors.append(
                        "stiffness_validation.holdout_specimen_ids must contain at "
                        "least 2 specimens when passed_vv10 is True"
                    )
                fixture_spec = stiff_map.get("fixture_spec")
                has_stated_fixture = (
                    isinstance(fixture_spec, Mapping)
                    and fixture_spec.get("source") == "stated"
                )
                has_cal = cal_valid and len(cast(list[str], cal_ids)) >= 1
                if not (has_cal or has_stated_fixture):
                    errors.append(
                        "stiffness_validation must have calibration specimens or a "
                        "stated fixture_spec when passed_vv10 is True"
                    )
            elif passed_vv10 is False:
                if stiff_tier == "HOLDOUT_EXPERIMENTALLY_VALIDATED":
                    errors.append(
                        "stiffness_validation.experimental_validation_tier cannot be "
                        "'HOLDOUT_EXPERIMENTALLY_VALIDATED' when passed_vv10 is False"
                    )

    raw_receipt = doc.get("receipt_sha256")
    if not isinstance(raw_receipt, str) or not _SHA256_RE.fullmatch(raw_receipt):
        errors.append("receipt_sha256 must be a 64-character lowercase hex string")
    elif top_ok:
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
    "AS_BUILT_BENCHMARK_FILENAME",
    "AS_BUILT_BENCHMARK_SCHEMA",
    "AS_BUILT_BENCHMARK_SCOPE",
    "FATIGUE_MANIFEST_SCHEMA",
    "STIFFNESS_MANIFEST_SCHEMA",
    "AsBuiltBenchmarkReport",
    "FatigueGroupRankingMetrics",
    "FatigueRankingSpecimenCase",
    "FatigueRankingValidationResult",
    "StiffnessSpecimenCase",
    "StiffnessValidationResult",
    "evaluate_fatigue_ranking_validation",
    "evaluate_stiffness_validation",
    "run_builtin_as_built_benchmark",
    "verify_as_built_benchmark_report",
)
