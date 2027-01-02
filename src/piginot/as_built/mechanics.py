"""Immersed as-built stiffness FEM, fixture compliance, Murakami criticality, and receipts.

Maps volumetric CT occupancy, closed-surface fill fractions, or surface-deviation
underbuild onto tetrahedral elements with conservative overbuild capping (``rho_e <= 1``,
``s_e <= 1``), separates test-fixture compliance in series, ranks relative Murakami
defect criticality without claiming absolute fatigue life, and evaluates applicability
of saved nominal FormaMech receipts.
"""

from __future__ import annotations

import hashlib
import hmac
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final, Literal, TypeAlias, cast

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree  # type: ignore[import-untyped]

from piginot.as_built.metrology import (
    AsBuiltError,
    InspectionScan,
    PoreAnalysisResult,
    RegistrationResult,
    _NominalSurfaceQuery,
    ct_solid_mask_for_threshold,
    ct_sweep_solid_masks,
    extract_internal_pores,
    register_scan_to_nominal,
)
from piginot.certify.failure_regression import (
    FailureRegressionError,
    FailureRegressionSuite,
)
from piginot.certify.load_envelope import verify_load_envelope_report
from piginot.certify.requirement_contract import (
    ContractError,
    RequirementContract,
    load_case_digest,
    verify_part_check_receipt,
)
from piginot.contracts.canonical import canonical_json_bytes, strict_json_loads
from piginot.contracts.errors import ContractValidationError
from piginot.fem.backend_3d import DirichletBC3D, TractionBC3D
from piginot.geometry.filled_cells_3d import CellGrid, filled_share
from piginot.geometry.mesh3d import CanonicalMesh3D
from piginot.geometry.point_location_3d import TetMeshInterpolator

FloatArray: TypeAlias = NDArray[np.float64]
IntArray: TypeAlias = NDArray[np.int64]
BoolArray: TypeAlias = NDArray[np.bool_]
Vec3: TypeAlias = tuple[float, float, float]

HomogenizationLaw: TypeAlias = Literal["mori_tanaka", "gibson_ashby", "linear_void"]
ReceiptApplicabilityStatus: TypeAlias = Literal[
    "STILL_APPLICABLE",
    "RESCAN_RECOMMENDED",
    "RESOLVE_REQUIRED",
    "REFUSED",
]

AS_BUILT_REPORT_SCHEMA: Final[str] = "formamech.as-built-specimen-report-v1"
AS_BUILT_REPORT_FILENAME: Final[str] = "as_built_report.json"
AS_BUILT_SCOPE: Final[str] = (
    "Immersed linear-elastic stiffness redistribution and relative Murakami "
    "defect-criticality ranking on the registered nominal tetrahedral mesh only. "
    "Does not resolve pore-root nonlinear fracture or contact, does not claim "
    "absolute fatigue life or cycles-to-failure, and is numerical verification "
    "only — not physical experimental validation (ASME V&V 10)."
)
FATIGUE_RANKING_SCOPE_WARNING: Final[str] = (
    "Relative defect-criticality ranking only — no absolute fatigue life or "
    "cycles-to-failure is claimed. Simple fracture/life proxies carry large "
    "model error on real hardware (for example, aluminium lug test lives came "
    "out 8 to 14 times short of simple crack-growth lower bounds)."
)

_VALID_LAWS: Final[frozenset[str]] = frozenset(
    {"mori_tanaka", "gibson_ashby", "linear_void"}
)
_VALID_FIXTURE_SOURCES: Final[frozenset[str]] = frozenset(
    {"stated", "calibrated_from_training_specimens"}
)
_VALID_APPLICABILITY_STATUSES: Final[frozenset[str]] = frozenset(
    {"STILL_APPLICABLE", "RESCAN_RECOMMENDED", "RESOLVE_REQUIRED", "REFUSED"}
)
_SEVERITY: Final[dict[ReceiptApplicabilityStatus, int]] = {
    "STILL_APPLICABLE": 0,
    "RESCAN_RECOMMENDED": 1,
    "RESOLVE_REQUIRED": 2,
    "REFUSED": 3,
}
_MAX_EXACT_BIN_VOXELS: Final[int] = 500_000
_LOCATE_CHUNK_SIZE: Final[int] = 50_000
_MAX_CLOSED_STL_CELLS_PER_AXIS: Final[int] = 40
_SHA256_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{64}\Z")
_REPORT_KEYS: Final[frozenset[str]] = frozenset(
    {
        "schema",
        "serial_number",
        "nominal_geometry_id",
        "nominal_brief_sha256",
        "scan_source_path",
        "scan_source_sha256",
        "scan_modality",
        "registration",
        "pore_analysis",
        "stiffness",
        "fatigue_criticality",
        "receipt_applicability",
        "overall_status",
        "claim",
        "receipt_sha256",
    }
)
_SURFACE_NOT_OBSERVABLE_RANKING_WARNING: Final[str] = (
    "Internal pores are unobservable from a surface-only scan; ranking reflects "
    "surface underbuild only."
)
_CONTRACT_STIFFNESS_QOIS: Final[frozenset[str]] = frozenset(
    {
        "stiffness_n_per_mm",
        "max_displacement_mm",
        "peak_von_mises_mpa",
        "safety_factor",
        "mass_g",
    }
)
_CONTRACT_CYCLIC_QOIS: Final[frozenset[str]] = frozenset(
    {"cycles_until_crack", "cycles_to_break", "breaking_load_factor"}
)

# 15 strictly interior symmetric tetrahedral barycentric sample points (sum = 1).
_BARY15: Final[FloatArray] = np.asarray(
    (
        (0.25, 0.25, 0.25, 0.25),
        (0.70, 0.10, 0.10, 0.10),
        (0.10, 0.70, 0.10, 0.10),
        (0.10, 0.10, 0.70, 0.10),
        (0.10, 0.10, 0.10, 0.70),
        (0.04, 0.32, 0.32, 0.32),
        (0.32, 0.04, 0.32, 0.32),
        (0.32, 0.32, 0.04, 0.32),
        (0.32, 0.32, 0.32, 0.04),
        (0.45, 0.45, 0.05, 0.05),
        (0.45, 0.05, 0.45, 0.05),
        (0.45, 0.05, 0.05, 0.45),
        (0.05, 0.45, 0.45, 0.05),
        (0.05, 0.45, 0.05, 0.45),
        (0.05, 0.05, 0.45, 0.45),
    ),
    dtype=np.float64,
)
_BARY5: Final[FloatArray] = _BARY15[:5]


# -- Validation and canonical helpers ---------------------------------------


def _as_finite_float(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise AsBuiltError(f"{name} must be a real finite number")
    number = float(value)
    if not math.isfinite(number):
        raise AsBuiltError(f"{name} must be finite")
    return number


def _sha256_canonical(doc: object) -> str:
    return hashlib.sha256(canonical_json_bytes(doc)).hexdigest()


def _deep_copy_json_mapping(mapping: Mapping[str, Any]) -> dict[str, Any]:
    raw = canonical_json_bytes(dict(mapping))
    return cast(dict[str, Any], strict_json_loads(raw))


def _worst_status(
    a: ReceiptApplicabilityStatus, b: ReceiptApplicabilityStatus
) -> ReceiptApplicabilityStatus:
    return a if _SEVERITY[a] >= _SEVERITY[b] else b


def _nonempty_str_match(left: object, right: object) -> bool:
    return (
        isinstance(left, str)
        and isinstance(right, str)
        and bool(left.strip())
        and left == right
    )


def _safe_verify_part_check_receipt(doc: Mapping[str, Any]) -> bool:
    if not isinstance(doc, Mapping):
        return False
    try:
        return bool(verify_part_check_receipt(doc))
    except (ContractValidationError, TypeError, ValueError):
        return False


def _safe_positive_float(value: object) -> float | None:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        return None
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        return None
    return number


def _digest_matches(expected_hex: str, recorded: object) -> bool:
    if not isinstance(recorded, str) or not _SHA256_RE.fullmatch(recorded):
        return False
    try:
        return hmac.compare_digest(
            expected_hex.encode("ascii"), recorded.encode("utf-8")
        )
    except UnicodeEncodeError:
        return False


def _validate_poisson_ratio(poisson_ratio: float) -> float:
    nu = _as_finite_float(poisson_ratio, "poisson_ratio")
    if not (0.0 <= nu < 0.5):
        raise AsBuiltError("poisson_ratio must lie in [0.0, 0.5)")
    return nu


def _von_mises_tensors(sigma: FloatArray) -> FloatArray:
    from piginot.optimization.linear_part_3d import von_mises_from_tensors

    return np.asarray(von_mises_from_tensors(sigma), dtype=np.float64)


# -- Data contracts ---------------------------------------------------------


@dataclass(frozen=True, slots=True)
class HomogenizationConfig:
    """Configuration for mapping element solid fraction ``rho_e`` to stiffness scale."""

    law: HomogenizationLaw = "mori_tanaka"
    gibson_ashby_exponent: float = 2.0
    stiffness_floor: float = 1.0e-3

    def __post_init__(self) -> None:
        if self.law not in _VALID_LAWS:
            raise AsBuiltError(
                f"Homogenization law must be one of {sorted(_VALID_LAWS)}, got {self.law!r}"
            )
        p = _as_finite_float(self.gibson_ashby_exponent, "gibson_ashby_exponent")
        if not (1.0 <= p <= 4.0):
            raise AsBuiltError("gibson_ashby_exponent must lie in [1.0, 4.0]")
        eps = _as_finite_float(self.stiffness_floor, "stiffness_floor")
        if not (1.0e-6 <= eps <= 0.1):
            raise AsBuiltError("stiffness_floor must lie in [1e-6, 0.1]")
        object.__setattr__(self, "gibson_ashby_exponent", p)
        object.__setattr__(self, "stiffness_floor", eps)

    def document(self) -> dict[str, Any]:
        return {
            "law": self.law,
            "gibson_ashby_exponent": self.gibson_ashby_exponent,
            "stiffness_floor": self.stiffness_floor,
        }


@dataclass(frozen=True, slots=True)
class FixtureComplianceSpec:
    """Series load-frame / fixture stiffness in N/mm and its 1-sigma uncertainty."""

    fixture_stiffness_n_per_mm: float
    fixture_stiffness_std_n_per_mm: float = 0.0
    source: Literal["stated", "calibrated_from_training_specimens"] = "stated"

    def __post_init__(self) -> None:
        k_fix = _as_finite_float(
            self.fixture_stiffness_n_per_mm, "fixture_stiffness_n_per_mm"
        )
        if k_fix <= 0.0:
            raise AsBuiltError("fixture_stiffness_n_per_mm must be strictly positive")
        std = _as_finite_float(
            self.fixture_stiffness_std_n_per_mm, "fixture_stiffness_std_n_per_mm"
        )
        if std < 0.0:
            raise AsBuiltError("fixture_stiffness_std_n_per_mm must be non-negative")
        if self.source not in _VALID_FIXTURE_SOURCES:
            raise AsBuiltError(
                f"fixture source must be one of {sorted(_VALID_FIXTURE_SOURCES)}, "
                f"got {self.source!r}"
            )
        object.__setattr__(self, "fixture_stiffness_n_per_mm", k_fix)
        object.__setattr__(self, "fixture_stiffness_std_n_per_mm", std)

    def document(self) -> dict[str, Any]:
        return {
            "fixture_stiffness_n_per_mm": self.fixture_stiffness_n_per_mm,
            "fixture_stiffness_std_n_per_mm": self.fixture_stiffness_std_n_per_mm,
            "source": self.source,
        }


@dataclass(frozen=True, slots=True)
class FixtureCorrectionResult:
    """Measured stiffness after subtracting series fixture compliance."""

    measured_stiffness_n_per_mm: float
    corrected_specimen_stiffness_n_per_mm: float
    corrected_std_n_per_mm: float
    fixture_stiffness_n_per_mm: float
    fixture_stiffness_std_n_per_mm: float

    def document(self) -> dict[str, Any]:
        return {
            "measured_stiffness_n_per_mm": self.measured_stiffness_n_per_mm,
            "corrected_specimen_stiffness_n_per_mm": self.corrected_specimen_stiffness_n_per_mm,
            "corrected_std_n_per_mm": self.corrected_std_n_per_mm,
            "fixture_stiffness_n_per_mm": self.fixture_stiffness_n_per_mm,
            "fixture_stiffness_std_n_per_mm": self.fixture_stiffness_std_n_per_mm,
        }


@dataclass(frozen=True, slots=True)
class AsBuiltStiffnessResult:
    """Immersed linear-elastic stiffness redistribution summary for one specimen."""

    homogenization_law: HomogenizationLaw
    mapping_basis: str
    nominal_stiffness_n_per_mm: float
    as_built_stiffness_n_per_mm: float
    stiffness_ratio: float
    stiffness_change_pct: float
    threshold_stiffness_band_n_per_mm: tuple[float, float]
    threshold_sensitivity_pct: float
    nominal_peak_von_mises_mpa: float
    as_built_macro_peak_von_mises_mpa: float
    stress_amplification_ratio: float
    nominal_max_displacement_mm: float
    as_built_max_displacement_mm: float
    displacement_amplification_ratio: float
    effective_solid_fraction: float
    nominal_mass_g: float
    as_built_mass_g: float
    warnings: tuple[str, ...]

    def document(self) -> dict[str, Any]:
        return {
            "homogenization_law": self.homogenization_law,
            "mapping_basis": self.mapping_basis,
            "nominal_stiffness_n_per_mm": self.nominal_stiffness_n_per_mm,
            "as_built_stiffness_n_per_mm": self.as_built_stiffness_n_per_mm,
            "stiffness_ratio": self.stiffness_ratio,
            "stiffness_change_pct": self.stiffness_change_pct,
            "threshold_stiffness_band_n_per_mm": [
                self.threshold_stiffness_band_n_per_mm[0],
                self.threshold_stiffness_band_n_per_mm[1],
            ],
            "threshold_sensitivity_pct": self.threshold_sensitivity_pct,
            "nominal_peak_von_mises_mpa": self.nominal_peak_von_mises_mpa,
            "as_built_macro_peak_von_mises_mpa": self.as_built_macro_peak_von_mises_mpa,
            "stress_amplification_ratio": self.stress_amplification_ratio,
            "nominal_max_displacement_mm": self.nominal_max_displacement_mm,
            "as_built_max_displacement_mm": self.as_built_max_displacement_mm,
            "displacement_amplification_ratio": self.displacement_amplification_ratio,
            "effective_solid_fraction": self.effective_solid_fraction,
            "nominal_mass_g": self.nominal_mass_g,
            "as_built_mass_g": self.as_built_mass_g,
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True, slots=True)
class FatigueCriticalLocation:
    """One ranked defect or underbuild site scored by Murakami proxy stress intensity."""

    rank: int
    location_id: str
    source_kind: Literal[
        "internal_pore", "surface_connected_pore", "surface_underbuild"
    ]
    centroid_mm: Vec3
    sqrt_area_mm: float
    distance_to_surface_mm: float
    surface_connected: bool
    near_surface: bool
    geometry_factor_y: float
    nominal_max_principal_mpa: float
    nominal_von_mises_mpa: float
    k_proxy_mpa_sqrt_m: float
    k_vm_proxy_mpa_sqrt_m: float
    nearest_face_tag: str | None

    def document(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "location_id": self.location_id,
            "source_kind": self.source_kind,
            "centroid_mm": list(self.centroid_mm),
            "sqrt_area_mm": self.sqrt_area_mm,
            "distance_to_surface_mm": self.distance_to_surface_mm,
            "surface_connected": self.surface_connected,
            "near_surface": self.near_surface,
            "geometry_factor_y": self.geometry_factor_y,
            "nominal_max_principal_mpa": self.nominal_max_principal_mpa,
            "nominal_von_mises_mpa": self.nominal_von_mises_mpa,
            "k_proxy_mpa_sqrt_m": self.k_proxy_mpa_sqrt_m,
            "k_vm_proxy_mpa_sqrt_m": self.k_vm_proxy_mpa_sqrt_m,
            "nearest_face_tag": self.nearest_face_tag,
        }


@dataclass(frozen=True, slots=True)
class FatigueCriticalityReport:
    """Relative Murakami defect-criticality report (never claims fatigue life)."""

    internal_pores_evaluated: bool
    absolute_fatigue_life_claimed: Literal[False]
    cycles_to_failure_predicted: None
    specimen_criticality_index_mpa_sqrt_m: float
    specimen_vm_criticality_index_mpa_sqrt_m: float
    top_locations: tuple[FatigueCriticalLocation, ...]
    fatigue_scope_warning: str
    warnings: tuple[str, ...]
    # Internal full-pore stress records kept across top_k truncation so high-stress
    # compressive/shear pores (k_proxy == 0) still trigger receipt invalidation.
    _all_pore_stress_records: tuple[tuple[str, float, float], ...] = field(
        default=(), repr=False, compare=False
    )

    def document(self) -> dict[str, Any]:
        return {
            "internal_pores_evaluated": self.internal_pores_evaluated,
            "absolute_fatigue_life_claimed": self.absolute_fatigue_life_claimed,
            "cycles_to_failure_predicted": self.cycles_to_failure_predicted,
            "specimen_criticality_index_mpa_sqrt_m": self.specimen_criticality_index_mpa_sqrt_m,
            "specimen_vm_criticality_index_mpa_sqrt_m": self.specimen_vm_criticality_index_mpa_sqrt_m,
            "top_locations": [loc.document() for loc in self.top_locations],
            "fatigue_scope_warning": self.fatigue_scope_warning,
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True, slots=True)
class ApplicabilityThresholds:
    """Decision thresholds for nominal receipt applicability evaluation."""

    max_surface_deviation_mm: float = 0.5
    max_stiffness_drop_pct: float = 10.0
    max_margin_erosion_fraction: float = 0.50
    pore_resolve_sqrt_area_mm: float = 0.5
    warn_surface_coverage: float = 0.85

    def __post_init__(self) -> None:
        dev = _as_finite_float(
            self.max_surface_deviation_mm, "max_surface_deviation_mm"
        )
        if dev <= 0.0:
            raise AsBuiltError("max_surface_deviation_mm must be strictly positive")
        drop = _as_finite_float(self.max_stiffness_drop_pct, "max_stiffness_drop_pct")
        if not (0.0 < drop <= 100.0):
            raise AsBuiltError("max_stiffness_drop_pct must lie in (0, 100]")
        erosion = _as_finite_float(
            self.max_margin_erosion_fraction, "max_margin_erosion_fraction"
        )
        if not (0.0 < erosion <= 1.0):
            raise AsBuiltError("max_margin_erosion_fraction must lie in (0, 1]")
        pore_sz = _as_finite_float(
            self.pore_resolve_sqrt_area_mm, "pore_resolve_sqrt_area_mm"
        )
        if pore_sz <= 0.0:
            raise AsBuiltError("pore_resolve_sqrt_area_mm must be strictly positive")
        cov = _as_finite_float(self.warn_surface_coverage, "warn_surface_coverage")
        if not (0.0 <= cov <= 1.0):
            raise AsBuiltError("warn_surface_coverage must lie in [0, 1]")
        object.__setattr__(self, "max_surface_deviation_mm", dev)
        object.__setattr__(self, "max_stiffness_drop_pct", drop)
        object.__setattr__(self, "max_margin_erosion_fraction", erosion)
        object.__setattr__(self, "pore_resolve_sqrt_area_mm", pore_sz)
        object.__setattr__(self, "warn_surface_coverage", cov)

    def document(self) -> dict[str, Any]:
        return {
            "max_surface_deviation_mm": self.max_surface_deviation_mm,
            "max_stiffness_drop_pct": self.max_stiffness_drop_pct,
            "max_margin_erosion_fraction": self.max_margin_erosion_fraction,
            "pore_resolve_sqrt_area_mm": self.pore_resolve_sqrt_area_mm,
            "warn_surface_coverage": self.warn_surface_coverage,
        }


@dataclass(frozen=True, slots=True)
class ReceiptApplicabilityItem:
    """Applicability evaluation for one saved nominal FormaMech artifact."""

    artifact_kind: str
    artifact_path: str
    status: ReceiptApplicabilityStatus
    verified_hash: bool
    binding_matched: bool
    reasons: tuple[str, ...]
    recommended_actions: tuple[str, ...]

    def document(self) -> dict[str, Any]:
        return {
            "artifact_kind": self.artifact_kind,
            "artifact_path": self.artifact_path,
            "status": self.status,
            "verified_hash": self.verified_hash,
            "binding_matched": self.binding_matched,
            "reasons": list(self.reasons),
            "recommended_actions": list(self.recommended_actions),
        }


@dataclass(frozen=True, slots=True)
class ReceiptApplicabilityReport:
    """Aggregate applicability verdict across a specimen and its saved receipts."""

    overall_status: ReceiptApplicabilityStatus
    items: tuple[ReceiptApplicabilityItem, ...]
    reasons: tuple[str, ...]
    recommended_actions: tuple[str, ...]

    def document(self) -> dict[str, Any]:
        return {
            "overall_status": self.overall_status,
            "items": [item.document() for item in self.items],
            "reasons": list(self.reasons),
            "recommended_actions": list(self.recommended_actions),
        }


@dataclass(frozen=True, slots=True)
class AsBuiltInspectionReport:
    """Tamper-evident single-specimen as-built inspection report."""

    serial_number: str
    nominal_geometry_id: str
    nominal_brief_sha256: str
    scan_source_path: str
    scan_source_sha256: str
    scan_modality: str
    registration: RegistrationResult
    pore_analysis: PoreAnalysisResult
    stiffness: AsBuiltStiffnessResult | None
    fatigue_criticality: FatigueCriticalityReport | None
    receipt_applicability: ReceiptApplicabilityReport
    overall_status: ReceiptApplicabilityStatus
    claim: Mapping[str, Any]
    receipt_sha256: str

    def document(self) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "schema": AS_BUILT_REPORT_SCHEMA,
            "serial_number": self.serial_number,
            "nominal_geometry_id": self.nominal_geometry_id,
            "nominal_brief_sha256": self.nominal_brief_sha256,
            "scan_source_path": self.scan_source_path,
            "scan_source_sha256": self.scan_source_sha256,
            "scan_modality": self.scan_modality,
            "registration": self.registration.document(),
            "pore_analysis": self.pore_analysis.document(),
            "stiffness": (
                None if self.stiffness is None else self.stiffness.document()
            ),
            "fatigue_criticality": (
                None
                if self.fatigue_criticality is None
                else self.fatigue_criticality.document()
            ),
            "receipt_applicability": self.receipt_applicability.document(),
            "overall_status": self.overall_status,
            "claim": _deep_copy_json_mapping(self.claim),
            "receipt_sha256": self.receipt_sha256,
        }
        return _deep_copy_json_mapping(doc)


# -- Immersed element-stiffness mapping -------------------------------------


def _homogenize_scales(
    rho: FloatArray, poisson_ratio: float, config: HomogenizationConfig
) -> FloatArray:
    """Apply the configured homogenization law with strict upper cap at ``1.0``."""
    rho_c = np.clip(np.asarray(rho, dtype=np.float64), 0.0, 1.0)
    eps = config.stiffness_floor
    if config.law == "mori_tanaka":
        c = (
            3.0
            * (1.0 - poisson_ratio)
            * (9.0 + 5.0 * poisson_ratio)
            / (2.0 * (7.0 - 5.0 * poisson_ratio))
        )
        raw = rho_c / (1.0 + c * (1.0 - rho_c))
    elif config.law == "gibson_ashby":
        raw = np.power(rho_c, config.gibson_ashby_exponent)
    else:
        raw = rho_c
    return np.asarray(np.clip(np.maximum(eps, raw), eps, 1.0), dtype=np.float64)


def _tet_corner_coords(mesh: CanonicalMesh3D) -> FloatArray:
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    cells = np.asarray(mesh.cells, dtype=np.int64)
    if cells.shape[1] not in (4, 10):
        raise AsBuiltError(
            f"Immersed as-built mechanics requires TET4 or TET10 mesh, got {mesh.cell_type.value!r}"
        )
    return np.asarray(nodes[cells[:, :4]], dtype=np.float64)


def _map_ct_solid_fraction(
    mesh: CanonicalMesh3D,
    corners: FloatArray,
    scan: InspectionScan,
    rot: FloatArray,
    trans: FloatArray,
    *,
    threshold: float | None,
    solid_mask_override: BoolArray | None,
) -> FloatArray:
    if scan.volume is None or scan.voxel_size_mm is None or scan.origin_mm is None:
        raise AsBuiltError("CT scan is missing volume, voxel_size_mm, or origin_mm")
    if solid_mask_override is not None:
        solid = np.asarray(solid_mask_override, dtype=np.bool_)
        if solid.shape != scan.volume.shape:
            raise AsBuiltError(
                f"solid_mask_override shape {solid.shape} does not match scan volume "
                f"shape {scan.volume.shape}"
            )
    else:
        solid, _ = ct_solid_mask_for_threshold(scan, threshold=threshold)

    n_elem = len(corners)
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    origin = np.asarray(scan.origin_mm, dtype=np.float64)
    voxel_arr = np.asarray(scan.voxel_size_mm, dtype=np.float64)
    vol_shape = np.asarray(solid.shape, dtype=np.int64)

    nodes_scan = (nodes - trans) @ rot
    nodes_idx = (nodes_scan - origin) / voxel_arr
    lo = np.maximum(np.floor(nodes_idx.min(axis=0)).astype(np.int64) - 1, 0)
    hi = np.minimum(np.ceil(nodes_idx.max(axis=0)).astype(np.int64) + 1, vol_shape)
    if np.any(hi <= lo):
        return np.zeros(n_elem, dtype=np.float64)

    rho = np.zeros(n_elem, dtype=np.float64)
    counts = np.zeros(n_elem, dtype=np.int64)
    crop_dims = hi - lo
    n_cropped = int(crop_dims[0]) * int(crop_dims[1]) * int(crop_dims[2])

    if n_cropped <= _MAX_EXACT_BIN_VOXELS:
        interpolator = TetMeshInterpolator(mesh)
        ix = np.arange(int(lo[0]), int(hi[0]), dtype=np.int64)
        iy = np.arange(int(lo[1]), int(hi[1]), dtype=np.int64)
        iz = np.arange(int(lo[2]), int(hi[2]), dtype=np.int64)
        gx, gy, gz = np.meshgrid(ix, iy, iz, indexing="ij")
        ijk = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel()))
        sol_flat = solid[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]].ravel()
        solid_counts = np.zeros(n_elem, dtype=np.int64)

        for start in range(0, len(ijk), _LOCATE_CHUNK_SIZE):
            end = min(start + _LOCATE_CHUNK_SIZE, len(ijk))
            c_scan = origin + (ijk[start:end].astype(np.float64) + 0.5) * voxel_arr
            c_cad = (rot @ c_scan.T).T + trans
            elem_ids, _ = interpolator.locate(c_cad)
            inside = elem_ids >= 0
            if not np.any(inside):
                continue
            valid_e = elem_ids[inside]
            counts += np.bincount(valid_e, minlength=n_elem)
            solid_e = valid_e[sol_flat[start:end][inside]]
            if solid_e.size:
                solid_counts += np.bincount(solid_e, minlength=n_elem)

        has_vox = counts > 0
        rho[has_vox] = solid_counts[has_vox].astype(np.float64) / counts[
            has_vox
        ].astype(np.float64)
        fallback_idx = np.flatnonzero(~has_vox)
    else:
        fallback_idx = np.arange(n_elem, dtype=np.int64)

    if fallback_idx.size:
        pts_cad = np.einsum("pa,eai->epi", _BARY15, corners[fallback_idx])
        pts_scan = (pts_cad - trans) @ rot
        ijk_f = np.floor((pts_scan - origin) / voxel_arr).astype(np.int64)
        ijk_c = np.clip(ijk_f, 0, vol_shape - 1)
        sampled = solid[ijk_c[..., 0], ijk_c[..., 1], ijk_c[..., 2]]
        rho[fallback_idx] = np.mean(sampled.astype(np.float64), axis=1)

    return np.asarray(np.clip(rho, 0.0, 1.0), dtype=np.float64)


def _map_closed_stl_solid_fraction(
    mesh: CanonicalMesh3D,
    corners: FloatArray,
    scan: InspectionScan,
    rot: FloatArray,
    trans: FloatArray,
) -> FloatArray:
    assert scan.skin is not None
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    lo = nodes.min(axis=0)
    hi = nodes.max(axis=0)
    span = np.maximum(hi - lo, 1.0e-6)
    max_span = float(np.max(span))
    # Choose cell_mm so a 1-cell padded grid stays within <= 40 cells per axis.
    cell_mm = max(max_span / float(_MAX_CLOSED_STL_CELLS_PER_AXIS - 4), 1.0e-3)
    corner_mm = lo - cell_mm
    nx, ny, nz = (
        max(
            1,
            min(
                _MAX_CLOSED_STL_CELLS_PER_AXIS,
                int(math.ceil((float(span[d]) + 2.0 * cell_mm) / cell_mm)),
            ),
        )
        for d in range(3)
    )
    grid = CellGrid(
        corner_mm=(float(corner_mm[0]), float(corner_mm[1]), float(corner_mm[2])),
        cells=(nx, ny, nz),
        cell_mm=cell_mm,
    )
    reg_verts = (rot @ scan.skin.vertices.T).T + trans
    share, _ = filled_share(reg_verts, scan.skin.triangles, grid)

    pts_cad = np.einsum("pa,eai->epi", _BARY5, corners)
    ijk = np.floor((pts_cad - corner_mm) / cell_mm).astype(np.int64)
    ijk_c = np.clip(ijk, 0, np.asarray(grid.cells, dtype=np.int64) - 1)
    sampled = share[ijk_c[..., 0], ijk_c[..., 1], ijk_c[..., 2]]
    return np.asarray(np.clip(np.mean(sampled, axis=1), 0.0, 1.0), dtype=np.float64)


def _map_surface_deviation_solid_fraction(
    mesh: CanonicalMesh3D,
    corners: FloatArray,
    scan: InspectionScan,
    registration: RegistrationResult,
    rot: FloatArray,
    trans: FloatArray,
) -> FloatArray:
    n_elem = len(corners)
    rho = np.ones(n_elem, dtype=np.float64)
    surface_query = _NominalSurfaceQuery(mesh)

    cells = np.asarray(mesh.cells, dtype=np.int64)
    surf_nodes = np.unique(np.asarray(mesh.surface_triangles, dtype=np.int64))
    touches_surf = np.any(np.isin(cells, surf_nodes), axis=1)

    centroids = corners.mean(axis=1)
    vols = np.abs(np.linalg.det(corners[:, 1:] - corners[:, :1])) / 6.0
    h_e = np.cbrt(6.0 * np.maximum(vols, 1.0e-30))
    closest_c, _, dist_c, nearest_tri_c = surface_query.query(centroids)
    is_boundary = touches_surf | (dist_c <= 2.0 * h_e)
    boundary_idx = np.flatnonzero(is_boundary)
    if boundary_idx.size == 0:
        return rho

    pts_scan: FloatArray | None = None
    if scan.modality == "stl_surface" and scan.skin is not None:
        pts_scan = np.vstack((scan.skin.vertices, scan.skin.middles)).astype(np.float64)
    elif scan.modality == "point_cloud" and scan.points_mm is not None:
        pts_scan = np.asarray(scan.points_mm, dtype=np.float64)

    if pts_scan is not None and len(pts_scan) > 0:
        pts_cad = (rot @ pts_scan.T).T + trans
        _, scan_signed, _, scan_tris = surface_query.query(pts_cad)
        scan_tree = cKDTree(pts_cad)
        scan_dists, nearest_scan = scan_tree.query(closest_c[boundary_idx])
        scan_dists_arr = np.asarray(scan_dists, dtype=np.float64)
        nearest_scan_arr = np.asarray(nearest_scan, dtype=np.int64)
        tag_map = surface_query.tag_of_orig_tri

        for k, e_idx in enumerate(boundary_idx):
            s_i = int(nearest_scan_arr[k])
            e_tag = tag_map.get(int(nearest_tri_c[e_idx]))
            s_tag = tag_map.get(int(scan_tris[s_i]))
            near_enough = float(scan_dists_arr[k]) <= max(2.0 * float(h_e[e_idx]), 1.5)
            same_face = e_tag is not None and s_tag == e_tag
            if (
                same_face
                or (e_tag is None and near_enough)
                or (s_tag is None and near_enough)
            ):
                d_e = float(scan_signed[s_i])
            elif e_tag is not None:
                summary = registration.face_deviations.get(e_tag)
                if summary is not None and summary.sample_count > 0:
                    d_e = -float(summary.max_underbuild_mm)
                else:
                    d_e = 0.0
            else:
                d_e = 0.0
            rho[e_idx] = min(
                1.0, max(0.0, 1.0 + min(d_e, 0.0) / max(float(h_e[e_idx]), 1.0e-6))
            )
    else:
        for e_idx in boundary_idx:
            e_tag = surface_query.tag_of_orig_tri.get(int(nearest_tri_c[e_idx]))
            if e_tag is None:
                continue
            summary = registration.face_deviations.get(e_tag)
            if summary is None or summary.sample_count == 0:
                continue
            d_e = -float(summary.max_underbuild_mm)
            rho[e_idx] = min(
                1.0, max(0.0, 1.0 + min(d_e, 0.0) / max(float(h_e[e_idx]), 1.0e-6))
            )

    return np.asarray(np.clip(rho, 0.0, 1.0), dtype=np.float64)


def map_as_built_element_scales(
    mesh: CanonicalMesh3D,
    scan: InspectionScan,
    registration: RegistrationResult,
    *,
    threshold: float | None = None,
    solid_mask_override: BoolArray | None = None,
    poisson_ratio: float = 0.3,
    config: HomogenizationConfig | None = None,
) -> tuple[FloatArray, FloatArray, str]:
    """Map an inspection scan onto element solid fractions ``rho_e`` and scales ``s_e``.

    Overbuild is conservatively capped everywhere so ``rho_e <= 1.0`` and ``s_e <= 1.0``.
    """
    if registration.status == "REFUSED":
        raise AsBuiltError(
            "Cannot map element stiffness scales when registration status is REFUSED"
        )
    nu = _validate_poisson_ratio(poisson_ratio)
    cfg = HomogenizationConfig() if config is None else config
    corners = _tet_corner_coords(mesh)
    rot = np.asarray(registration.rotation_matrix, dtype=np.float64)
    trans = np.asarray(registration.translation_mm, dtype=np.float64)

    if scan.modality == "ct_volume":
        mapping_basis = "ct_voxel_occupancy"
        rho = _map_ct_solid_fraction(
            mesh,
            corners,
            scan,
            rot,
            trans,
            threshold=threshold,
            solid_mask_override=solid_mask_override,
        )
    elif (
        scan.modality == "stl_surface"
        and scan.skin is not None
        and scan.skin.open_edges == 0
    ):
        mapping_basis = "closed_surface_occupancy"
        rho = _map_closed_stl_solid_fraction(mesh, corners, scan, rot, trans)
    else:
        mapping_basis = "surface_deviation_only"
        rho = _map_surface_deviation_solid_fraction(
            mesh, corners, scan, registration, rot, trans
        )

    rho = np.asarray(np.clip(rho, 0.0, 1.0), dtype=np.float64)
    scales = _homogenize_scales(rho, nu, cfg)
    return rho, scales, mapping_basis


# -- Immersed as-built stiffness FEM ----------------------------------------


def evaluate_as_built_stiffness(
    mesh: CanonicalMesh3D,
    scan: InspectionScan,
    registration: RegistrationResult,
    pore_analysis: PoreAnalysisResult,
    *,
    youngs_modulus_mpa: float,
    poisson_ratio: float,
    density_g_per_cm3: float,
    dirichlet_bcs: Sequence[DirichletBC3D],
    load_cases: Sequence[TractionBC3D],
    has_pin_load: bool = False,
    config: HomogenizationConfig | None = None,
    threshold: float | None = None,
    threshold_delta: float | None = None,
    thresholds: tuple[float, float, float] | None = None,
    binary_morph_sensitivity: bool = True,
) -> tuple[AsBuiltStiffnessResult, FloatArray]:
    """Solve nominal and immersed as-built linear-elastic stiffness on one mesh."""
    if has_pin_load or any(bc.pin for bc in load_cases):
        raise AsBuiltError(
            "Unilateral pin loads are not supported by immersed linear stiffness mapping."
        )
    if registration.status == "REFUSED":
        raise AsBuiltError(
            "Cannot evaluate as-built stiffness when registration status is REFUSED."
        )
    e_mpa = _as_finite_float(youngs_modulus_mpa, "youngs_modulus_mpa")
    if e_mpa <= 0.0:
        raise AsBuiltError("youngs_modulus_mpa must be strictly positive")
    nu = _validate_poisson_ratio(poisson_ratio)
    density = _as_finite_float(density_g_per_cm3, "density_g_per_cm3")
    if density <= 0.0:
        raise AsBuiltError("density_g_per_cm3 must be strictly positive")
    if not dirichlet_bcs:
        raise AsBuiltError("At least one DirichletBC3D is required")
    if not load_cases:
        raise AsBuiltError("At least one TractionBC3D load is required")

    cfg = HomogenizationConfig() if config is None else config
    if thresholds is not None:
        if len(thresholds) != 3:
            raise AsBuiltError("thresholds must be a 3-tuple (low, nominal, high)")
        t_mid = _as_finite_float(thresholds[1], "thresholds[1]")
        if threshold is not None:
            t_single = _as_finite_float(threshold, "threshold")
            if not math.isclose(t_single, t_mid, rel_tol=0.0, abs_tol=1.0e-12):
                raise AsBuiltError(
                    f"Conflicting threshold ({t_single}) and thresholds[1] ({t_mid})"
                )
        eff_threshold: float | None = t_mid
    elif threshold is not None:
        eff_threshold = _as_finite_float(threshold, "threshold")
    else:
        eff_threshold = pore_analysis.threshold_used

    from piginot.optimization.linear_part_3d import LinearPart, von_mises_from_tensors

    lp = LinearPart(
        mesh,
        youngs_modulus_mpa=e_mpa,
        poisson_ratio=nu,
        dirichlet_bcs=dirichlet_bcs,
        load_cases=[load_cases],
    )
    f_load = lp.loads[0]
    f_net = float(np.linalg.norm(f_load.reshape(-1, 3).sum(axis=0)))
    if f_net <= 1.0e-12:
        raise AsBuiltError(
            "Brief loads cancel (|F_net| <= 1e-12 N); directional stiffness is undefined."
        )

    n_elem = len(mesh.cells)
    rho_nom, s_nom, mapping_basis = map_as_built_element_scales(
        mesh,
        scan,
        registration,
        threshold=eff_threshold,
        poisson_ratio=nu,
        config=cfg,
    )

    u_nom = lp.displacements(np.ones(n_elem, dtype=np.float64))[0]
    c_nom = float(f_load @ u_nom.reshape(-1))
    if not math.isfinite(c_nom) or c_nom <= 0.0:
        raise AsBuiltError("Nominal compliance is non-positive or non-finite")
    k_nom = f_net * f_net / c_nom

    u_ab = lp.displacements(s_nom)[0]
    c_ab = float(f_load @ u_ab.reshape(-1))
    if not math.isfinite(c_ab) or c_ab <= 0.0:
        raise AsBuiltError("As-built compliance is non-positive or non-finite")
    k_ab = f_net * f_net / c_ab

    k_sweep_vals = [k_ab]
    if scan.modality == "ct_volume":
        _, sweep_masks = ct_sweep_solid_masks(
            scan,
            threshold=eff_threshold,
            threshold_delta=threshold_delta,
            thresholds=thresholds,
            binary_morph_sensitivity=binary_morph_sensitivity,
        )
        nom_mask, _ = ct_solid_mask_for_threshold(scan, threshold=eff_threshold)
        seen_masks: list[BoolArray] = [nom_mask]
        for label_name, _, mask in sweep_masks:
            if label_name == "nominal" and np.array_equal(mask, nom_mask):
                continue
            if any(np.array_equal(mask, prev) for prev in seen_masks):
                continue
            seen_masks.append(mask)
            _, s_i, _ = map_as_built_element_scales(
                mesh,
                scan,
                registration,
                solid_mask_override=mask,
                poisson_ratio=nu,
                config=cfg,
            )
            u_i = lp.displacements(s_i)[0]
            c_i = float(f_load @ u_i.reshape(-1))
            if math.isfinite(c_i) and c_i > 0.0:
                k_sweep_vals.append(f_net * f_net / c_i)
        k_min = float(min(k_sweep_vals))
        k_max = float(max(k_sweep_vals))
        sens_pct = (k_max - k_min) / max(k_ab, 1.0e-12) * 100.0
    else:
        k_min = k_ab
        k_max = k_ab
        sens_pct = 0.0

    sigma_nom_elem = np.asarray(
        np.mean(lp.stress_tensors(u_nom), axis=1), dtype=np.float64
    )
    vm_nom = np.asarray(von_mises_from_tensors(sigma_nom_elem), dtype=np.float64)
    nom_peak_vm = float(np.max(vm_nom))

    sigma_ab_elem = np.asarray(
        np.mean(lp.stress_tensors(u_ab), axis=1), dtype=np.float64
    )
    vm_ab_eff = (
        np.asarray(von_mises_from_tensors(sigma_ab_elem), dtype=np.float64) * s_nom
    )
    solid_e = rho_nom >= 0.25
    ab_peak_vm = float(np.max(vm_ab_eff[solid_e] if np.any(solid_e) else vm_ab_eff))
    stress_amp = ab_peak_vm / max(nom_peak_vm, 1.0e-12)

    nom_disp = float(np.max(np.linalg.norm(u_nom, axis=1)))
    ab_disp = float(np.max(np.linalg.norm(u_ab, axis=1)))
    disp_amp = ab_disp / max(nom_disp, 1.0e-12)

    vol = np.asarray(lp.volume, dtype=np.float64)
    total_vol = float(np.sum(vol))
    eff_solid = float(np.sum(vol * rho_nom) / max(total_vol, 1.0e-12))
    nom_mass_g = total_vol * density / 1000.0
    ab_mass_g = float(np.sum(vol * rho_nom)) * density / 1000.0
    stiff_ratio = k_ab / max(k_nom, 1.0e-12)
    stiff_change_pct = (k_ab - k_nom) / max(k_nom, 1.0e-12) * 100.0

    warnings: list[str] = [
        "Immersed element stiffness redistribution does not resolve local pore-root "
        "nonlinear stress concentrations or contact."
    ]
    if not pore_analysis.internal_inspection_available:
        warnings.append(
            "Surface-only scan cannot detect internal pores; stiffness estimate "
            "reflects outer geometry only."
        )
    if np.any(rho_nom <= 1.0e-12):
        warnings.append(
            f"Some elements reached stiffness_floor={cfg.stiffness_floor:g} "
            "(fully voided regions)."
        )

    result = AsBuiltStiffnessResult(
        homogenization_law=cfg.law,
        mapping_basis=mapping_basis,
        nominal_stiffness_n_per_mm=k_nom,
        as_built_stiffness_n_per_mm=k_ab,
        stiffness_ratio=stiff_ratio,
        stiffness_change_pct=stiff_change_pct,
        threshold_stiffness_band_n_per_mm=(k_min, k_max),
        threshold_sensitivity_pct=sens_pct,
        nominal_peak_von_mises_mpa=nom_peak_vm,
        as_built_macro_peak_von_mises_mpa=ab_peak_vm,
        stress_amplification_ratio=stress_amp,
        nominal_max_displacement_mm=nom_disp,
        as_built_max_displacement_mm=ab_disp,
        displacement_amplification_ratio=disp_amp,
        effective_solid_fraction=eff_solid,
        nominal_mass_g=nom_mass_g,
        as_built_mass_g=ab_mass_g,
        warnings=tuple(warnings),
    )
    return result, sigma_nom_elem


# -- Fixture compliance separation ------------------------------------------


def separate_fixture_compliance(
    measured_stiffness_n_per_mm: float,
    fixture: FixtureComplianceSpec,
    *,
    measurement_std_n_per_mm: float = 0.0,
) -> FixtureCorrectionResult:
    """Subtract series fixture compliance from measured stiffness with error propagation."""
    k_meas = _as_finite_float(
        measured_stiffness_n_per_mm, "measured_stiffness_n_per_mm"
    )
    if k_meas <= 0.0:
        raise AsBuiltError("measured_stiffness_n_per_mm must be strictly positive")
    u_meas = _as_finite_float(measurement_std_n_per_mm, "measurement_std_n_per_mm")
    if u_meas < 0.0:
        raise AsBuiltError("measurement_std_n_per_mm must be non-negative")
    k_fix = fixture.fixture_stiffness_n_per_mm
    u_fix = fixture.fixture_stiffness_std_n_per_mm
    if k_meas >= k_fix:
        raise AsBuiltError(
            f"Unphysical stiffness separation: measured stiffness {k_meas:.4g} N/mm "
            f">= fixture stiffness {k_fix:.4g} N/mm (negative or zero specimen compliance)."
        )
    c_spec = (1.0 / k_meas) - (1.0 / k_fix)
    k_spec = 1.0 / c_spec
    u_spec = (k_spec * k_spec) * math.sqrt(
        (u_meas / (k_meas * k_meas)) ** 2 + (u_fix / (k_fix * k_fix)) ** 2
    )
    return FixtureCorrectionResult(
        measured_stiffness_n_per_mm=k_meas,
        corrected_specimen_stiffness_n_per_mm=k_spec,
        corrected_std_n_per_mm=u_spec,
        fixture_stiffness_n_per_mm=k_fix,
        fixture_stiffness_std_n_per_mm=u_fix,
    )


def calibrate_fixture_compliance_from_records(
    calibration_pairs: Sequence[tuple[float, float]],
) -> FixtureComplianceSpec | None:
    """Estimate series fixture stiffness robustly from ``(K_meas, K_fem)`` training pairs."""
    if not calibration_pairs:
        return None
    compliances: list[float] = []
    for idx, pair in enumerate(calibration_pairs):
        if len(pair) != 2:
            raise AsBuiltError(
                f"calibration_pairs[{idx}] must be a (K_meas, K_fem) 2-tuple"
            )
        k_meas = _as_finite_float(pair[0], f"calibration_pairs[{idx}][0]")
        k_fem = _as_finite_float(pair[1], f"calibration_pairs[{idx}][1]")
        if k_meas <= 0.0 or k_fem <= 0.0:
            raise AsBuiltError(
                f"calibration_pairs[{idx}] stiffness values must be strictly positive"
            )
        compliances.append((1.0 / k_meas) - (1.0 / k_fem))

    c_arr = np.asarray(compliances, dtype=np.float64)
    raw_med = float(np.median(c_arr))
    c_med = max(0.0, raw_med)
    if c_med <= 1.0e-12:
        return None
    k_fix = 1.0 / c_med
    if len(c_arr) >= 2:
        mad = float(np.median(np.abs(c_arr - raw_med)))
        std_c = 1.4826 * mad
    else:
        std_c = 0.0
    k_fix_std = k_fix * k_fix * std_c
    return FixtureComplianceSpec(
        fixture_stiffness_n_per_mm=k_fix,
        fixture_stiffness_std_n_per_mm=k_fix_std,
        source="calibrated_from_training_specimens",
    )


# -- Relative Murakami defect-criticality ranking ---------------------------


def rank_fatigue_critical_locations(
    mesh: CanonicalMesh3D,
    registration: RegistrationResult,
    pore_analysis: PoreAnalysisResult,
    nominal_element_stress_tensors: FloatArray,
    *,
    top_k: int = 16,
) -> FatigueCriticalityReport:
    """Rank defects by relative Murakami proxy ``K`` without claiming fatigue life."""
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise AsBuiltError("top_k must be a positive integer")
    stress_arr = np.asarray(nominal_element_stress_tensors, dtype=np.float64)
    if stress_arr.shape != (len(mesh.cells), 3, 3):
        raise AsBuiltError(
            f"nominal_element_stress_tensors must have shape ({len(mesh.cells)}, 3, 3), "
            f"got {stress_arr.shape}"
        )
    if not np.all(np.isfinite(stress_arr)):
        raise AsBuiltError(
            "nominal_element_stress_tensors must contain only finite values"
        )

    warnings: list[str] = []
    candidates: list[
        tuple[
            float,
            float,
            float,
            str,
            Literal["internal_pore", "surface_connected_pore", "surface_underbuild"],
            Vec3,
            float,
            bool,
            bool,
            float,
            float,
            float,
            str | None,
        ]
    ] = []

    if registration.status == "REFUSED":
        internal_evaluated = False
        warnings.append("Scan-to-CAD registration was refused; no defects were ranked.")
    elif (
        pore_analysis.internal_inspection_available
        and pore_analysis.status == "EVALUATED"
    ):
        internal_evaluated = True
        if pore_analysis.pores:
            interpolator = TetMeshInterpolator(mesh)
            centroids = np.asarray(
                [p.centroid_mm for p in pore_analysis.pores], dtype=np.float64
            )
            cell_ids, _ = interpolator.nearest(centroids)
            for pore, cid in zip(pore_analysis.pores, cell_ids, strict=True):
                s_raw = stress_arr[int(cid)]
                s_sym = 0.5 * (s_raw + s_raw.T)
                sigma_1 = float(np.linalg.eigvalsh(s_sym)[-1])
                sigma_vm = float(_von_mises_tensors(s_sym))
                y = 0.65 if (pore.surface_connected or pore.near_surface) else 0.50
                sqrt_term = math.sqrt(math.pi * max(pore.sqrt_area_mm, 0.0) * 1.0e-3)
                k_proxy = y * max(sigma_1, 0.0) * sqrt_term
                k_vm_proxy = y * sigma_vm * sqrt_term
                kind: Literal[
                    "internal_pore", "surface_connected_pore", "surface_underbuild"
                ] = (
                    "surface_connected_pore"
                    if pore.surface_connected
                    else "internal_pore"
                )
                candidates.append(
                    (
                        k_proxy,
                        k_vm_proxy,
                        float(pore.sqrt_area_mm),
                        pore.pore_id,
                        kind,
                        pore.centroid_mm,
                        float(pore.distance_to_surface_mm),
                        bool(pore.surface_connected),
                        bool(pore.near_surface),
                        y,
                        sigma_1,
                        sigma_vm,
                        pore.nearest_face_tag,
                    )
                )
    elif not pore_analysis.internal_inspection_available:
        internal_evaluated = False
        warnings.append(_SURFACE_NOT_OBSERVABLE_RANKING_WARNING)
        underbuilt_faces = [
            (tag, summary)
            for tag, summary in sorted(registration.face_deviations.items())
            if summary.max_underbuild_mm > 0.0
        ]
        if underbuilt_faces:
            interpolator = TetMeshInterpolator(mesh)
            nodes = np.asarray(mesh.nodes, dtype=np.float64)
            tris = np.asarray(mesh.surface_triangles, dtype=np.int64)
            for tag, summary in underbuilt_faces:
                tri_ids = mesh.semantic_face_tags.get(tag, ())
                if not tri_ids:
                    continue
                tri_centers = nodes[tris[np.asarray(tri_ids, dtype=np.int64)]].mean(
                    axis=1
                )
                cell_ids, _ = interpolator.nearest(tri_centers)
                best_key: tuple[float, float] = (-1.0, -1.0)
                best_s1 = 0.0
                best_svm = 0.0
                best_center: Vec3 = (
                    float(tri_centers[0, 0]),
                    float(tri_centers[0, 1]),
                    float(tri_centers[0, 2]),
                )
                for center, cid in zip(tri_centers, cell_ids, strict=True):
                    s_raw = stress_arr[int(cid)]
                    s_sym = 0.5 * (s_raw + s_raw.T)
                    s1 = float(np.linalg.eigvalsh(s_sym)[-1])
                    svm = float(_von_mises_tensors(s_sym))
                    cand_key = (max(s1, 0.0), svm)
                    if cand_key > best_key:
                        best_key = cand_key
                        best_s1 = s1
                        best_svm = svm
                        best_center = (
                            float(center[0]),
                            float(center[1]),
                            float(center[2]),
                        )
                y = 0.65
                sa = float(summary.max_underbuild_mm)
                sqrt_term = math.sqrt(math.pi * sa * 1.0e-3)
                k_proxy = y * max(best_s1, 0.0) * sqrt_term
                k_vm_proxy = y * best_svm * sqrt_term
                candidates.append(
                    (
                        k_proxy,
                        k_vm_proxy,
                        sa,
                        f"face:{tag}",
                        "surface_underbuild",
                        best_center,
                        0.0,
                        True,
                        True,
                        y,
                        best_s1,
                        best_svm,
                        tag,
                    )
                )
    else:
        internal_evaluated = False
        warnings.append("Internal pore analysis was refused; no pores were ranked.")

    candidates.sort(key=lambda c: (c[0], c[1], c[2], c[3]), reverse=True)
    all_pore_stress_records = (
        tuple((c[3], c[2], c[11]) for c in candidates) if internal_evaluated else ()
    )
    selected = candidates[:top_k]
    top_locations = tuple(
        FatigueCriticalLocation(
            rank=idx,
            location_id=item[3],
            source_kind=item[4],
            centroid_mm=item[5],
            sqrt_area_mm=item[2],
            distance_to_surface_mm=item[6],
            surface_connected=item[7],
            near_surface=item[8],
            geometry_factor_y=item[9],
            nominal_max_principal_mpa=item[10],
            nominal_von_mises_mpa=item[11],
            k_proxy_mpa_sqrt_m=item[0],
            k_vm_proxy_mpa_sqrt_m=item[1],
            nearest_face_tag=item[12],
        )
        for idx, item in enumerate(selected, start=1)
    )
    spec_k = max((c[0] for c in candidates), default=0.0)
    spec_k_vm = max((c[1] for c in candidates), default=0.0)

    return FatigueCriticalityReport(
        internal_pores_evaluated=internal_evaluated,
        absolute_fatigue_life_claimed=False,
        cycles_to_failure_predicted=None,
        specimen_criticality_index_mpa_sqrt_m=spec_k,
        specimen_vm_criticality_index_mpa_sqrt_m=spec_k_vm,
        top_locations=top_locations,
        fatigue_scope_warning=FATIGUE_RANKING_SCOPE_WARNING,
        warnings=tuple(warnings),
        _all_pore_stress_records=all_pore_stress_records,
    )


def rank_specimens_by_fatigue_criticality(
    entries: Sequence[tuple[str, float]],
) -> list[dict[str, Any]]:
    """Rank specimens descending by relative criticality index without claiming life."""
    cleaned: list[tuple[float, str]] = []
    for idx, entry in enumerate(entries):
        if len(entry) != 2:
            raise AsBuiltError(
                f"entries[{idx}] must be a (serial_number, criticality_index) 2-tuple"
            )
        serial, val = entry
        if not isinstance(serial, str) or not serial.strip():
            raise AsBuiltError(f"entries[{idx}] serial_number must be non-empty")
        score = _as_finite_float(val, f"entries[{idx}][1]")
        cleaned.append((score, serial))
    cleaned.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [
        {
            "rank": rank,
            "serial_number": serial,
            "specimen_criticality_index_mpa_sqrt_m": score,
            "absolute_fatigue_life_claimed": False,
            "cycles_to_failure_predicted": None,
        }
        for rank, (score, serial) in enumerate(cleaned, start=1)
    ]


# -- Nominal receipt invalidation -------------------------------------------


def _brief_face_tags(brief_doc: Mapping[str, Any]) -> set[str]:
    tags: set[str] = set()
    for face in brief_doc.get("faces", []) or ():
        if isinstance(face, Mapping) and isinstance(face.get("face_tag"), str):
            tags.add(face["face_tag"])
    return tags


def _has_high_stress_pore(
    pore_analysis: PoreAnalysisResult,
    stiffness: AsBuiltStiffnessResult | None,
    fatigue_criticality: FatigueCriticalityReport | None,
    thr: ApplicabilityThresholds,
) -> tuple[bool, str | None]:
    if (
        not pore_analysis.internal_inspection_available
        or pore_analysis.status != "EVALUATED"
        or stiffness is None
        or fatigue_criticality is None
    ):
        return False, None
    stress_cut = 0.50 * stiffness.nominal_peak_von_mises_mpa
    if fatigue_criticality._all_pore_stress_records:
        for (
            loc_id,
            sqrt_area_mm,
            nom_vm_mpa,
        ) in fatigue_criticality._all_pore_stress_records:
            if (
                sqrt_area_mm >= thr.pore_resolve_sqrt_area_mm
                and nom_vm_mpa >= stress_cut
            ):
                return (
                    True,
                    f"Defect {loc_id} (sqrt(area)={sqrt_area_mm:.3f} mm) sits in "
                    f"a high-stress region ({nom_vm_mpa:.3g} MPa >= 50% of nominal peak).",
                )
        return False, None
    for loc in fatigue_criticality.top_locations:
        if (
            loc.source_kind in ("internal_pore", "surface_connected_pore")
            and loc.sqrt_area_mm >= thr.pore_resolve_sqrt_area_mm
            and loc.nominal_von_mises_mpa >= stress_cut
        ):
            return (
                True,
                f"Defect {loc.location_id} (sqrt(area)={loc.sqrt_area_mm:.3f} mm) sits in "
                f"a high-stress region ({loc.nominal_von_mises_mpa:.3g} MPa >= 50% of nominal peak).",
            )
    return False, None


def _value_outside_window(val: float, lo: float | None, hi: float | None) -> bool:
    if lo is not None and val < lo:
        return True
    if hi is not None and val > hi:
        return True
    return False


def _evaluate_part_check_item(
    relpath: str,
    doc: Mapping[str, Any],
    brief_doc: Mapping[str, Any],
    registration: RegistrationResult,
    pore_analysis: PoreAnalysisResult,
    stiffness: AsBuiltStiffnessResult | None,
    fatigue_criticality: FatigueCriticalityReport | None,
    thr: ApplicabilityThresholds,
    common_status: ReceiptApplicabilityStatus,
    common_reasons: Sequence[str],
    common_actions: Sequence[str],
) -> ReceiptApplicabilityItem:
    verified_hash = _safe_verify_part_check_receipt(doc)
    part_doc = doc.get("part")
    prov_doc = doc.get("provenance")
    binding_matched = (
        isinstance(part_doc, Mapping)
        and isinstance(prov_doc, Mapping)
        and _nonempty_str_match(part_doc.get("mesh_id"), brief_doc.get("geometry_id"))
        and _nonempty_str_match(
            prov_doc.get("brief_sha256"), brief_doc.get("brief_sha256")
        )
    )
    if not verified_hash or not binding_matched:
        reasons: list[str] = []
        if not verified_hash:
            reasons.append("part_check receipt_sha256 verification failed.")
        if not binding_matched:
            reasons.append(
                "part_check geometry_id or brief_sha256 does not match the current brief."
            )
        return ReceiptApplicabilityItem(
            artifact_kind="part_check",
            artifact_path=relpath,
            status="REFUSED",
            verified_hash=verified_hash,
            binding_matched=binding_matched,
            reasons=tuple(reasons),
            recommended_actions=("certify.check_part_3d",),
        )

    status = common_status
    reasons = list(common_reasons)
    actions = list(common_actions)

    for tag in sorted(_brief_face_tags(brief_doc)):
        summary = registration.face_deviations.get(tag)
        if (
            summary is not None
            and summary.max_underbuild_mm > thr.max_surface_deviation_mm
        ):
            status = _worst_status(status, "RESOLVE_REQUIRED")
            reasons.append(
                f"Referenced brief face '{tag}' has underbuild {summary.max_underbuild_mm:.3f} mm "
                f"> {thr.max_surface_deviation_mm:.3f} mm."
            )
            actions.append("certify.check_part_3d")

    req_doc = doc.get("requirement")
    req_map = req_doc if isinstance(req_doc, Mapping) else {}
    raw_sf_target = req_map.get(
        "safety_factor_target", brief_doc.get("safety_factor_target", 1.5)
    )
    sf_target = _safe_positive_float(raw_sf_target)
    if sf_target is None:
        return ReceiptApplicabilityItem(
            artifact_kind="part_check",
            artifact_path=relpath,
            status="REFUSED",
            verified_hash=True,
            binding_matched=True,
            reasons=(
                f"part_check safety_factor_target {raw_sf_target!r} is missing or invalid.",
            ),
            recommended_actions=("certify.check_part_3d",),
        )
    nominal_scen = next(
        (
            s
            for s in (doc.get("scenarios") or ())
            if isinstance(s, Mapping) and s.get("name") == "nominal"
        ),
        None,
    )
    if isinstance(nominal_scen, Mapping) and stiffness is not None:
        raw_sf = nominal_scen.get("safety_factor")
        if (
            isinstance(raw_sf, (int, float))
            and not isinstance(raw_sf, bool)
            and math.isfinite(float(raw_sf))
        ):
            nom_sf = float(raw_sf)
            alpha_sigma = max(stiffness.stress_amplification_ratio, 1.0)
            proj_sf = nom_sf / alpha_sigma
            if proj_sf < sf_target:
                status = _worst_status(status, "RESOLVE_REQUIRED")
                reasons.append(
                    f"Projected safety factor {proj_sf:.2f} (nominal {nom_sf:.2f} / "
                    f"alpha_sigma {alpha_sigma:.2f}) falls below target {sf_target:.2f}."
                )
                actions.append("certify.check_part_3d")
            elif nom_sf > sf_target:
                eroded = (nom_sf - proj_sf) / (nom_sf - sf_target)
                if eroded > thr.max_margin_erosion_fraction:
                    status = _worst_status(status, "RESOLVE_REQUIRED")
                    reasons.append(
                        f"As-built stress amplification erodes {eroded:.0%} of safety-factor "
                        f"margin (> {thr.max_margin_erosion_fraction:.0%})."
                    )
                    actions.append("certify.check_part_3d")
            if (
                not pore_analysis.internal_inspection_available
                and nom_sf <= 1.25 * sf_target
            ):
                status = _worst_status(status, "RESCAN_RECOMMENDED")
                reasons.append(
                    "Tight nominal safety-factor margin on a surface-only scan requires CT inspection."
                )
                actions.append("ct_rescan")

    if not pore_analysis.internal_inspection_available and (
        brief_doc.get("load_cycles") is not None
        or req_map.get("load_cycles") is not None
    ):
        status = _worst_status(status, "RESCAN_RECOMMENDED")
        reasons.append("Cyclic load requirement cannot rely on a surface-only scan.")
        actions.append("ct_rescan")

    # Unused parameter guard kept explicit for readability:
    _ = fatigue_criticality
    return ReceiptApplicabilityItem(
        artifact_kind="part_check",
        artifact_path=relpath,
        status=status,
        verified_hash=True,
        binding_matched=True,
        reasons=tuple(dict.fromkeys(reasons)),
        recommended_actions=tuple(dict.fromkeys(actions)),
    )


def _evaluate_load_envelope_item(
    relpath: str,
    doc: Mapping[str, Any],
    brief_doc: Mapping[str, Any],
    registration: RegistrationResult,
    pore_analysis: PoreAnalysisResult,
    stiffness: AsBuiltStiffnessResult | None,
    thr: ApplicabilityThresholds,
    common_status: ReceiptApplicabilityStatus,
    common_reasons: Sequence[str],
    common_actions: Sequence[str],
) -> ReceiptApplicabilityItem:
    verified_hash, _ = verify_load_envelope_report(doc)
    binding_matched = _nonempty_str_match(
        doc.get("geometry_id"), brief_doc.get("geometry_id")
    ) and _nonempty_str_match(doc.get("brief_sha256"), brief_doc.get("brief_sha256"))
    if not verified_hash or not binding_matched:
        reasons: list[str] = []
        if not verified_hash:
            reasons.append("load_envelope verification failed.")
        if not binding_matched:
            reasons.append(
                "load_envelope geometry_id or brief_sha256 does not match the current brief."
            )
        return ReceiptApplicabilityItem(
            artifact_kind="load_envelope",
            artifact_path=relpath,
            status="REFUSED",
            verified_hash=verified_hash,
            binding_matched=binding_matched,
            reasons=tuple(reasons),
            recommended_actions=("certify.hunt_worst_load_3d",),
        )

    status = common_status
    reasons = list(common_reasons)
    actions = list(common_actions)

    referenced_faces = _brief_face_tags(brief_doc)
    for bcase in doc.get("basis_cases", []) or ():
        if not isinstance(bcase, Mapping):
            continue
        for entry in bcase.get("face_forces_n", []) or ():
            if isinstance(entry, Mapping) and isinstance(entry.get("face"), str):
                referenced_faces.add(entry["face"])
    for tag in sorted(referenced_faces):
        summary = registration.face_deviations.get(tag)
        if (
            summary is not None
            and summary.max_underbuild_mm > thr.max_surface_deviation_mm
        ):
            status = _worst_status(status, "RESOLVE_REQUIRED")
            reasons.append(
                f"Load-envelope referenced face '{tag}' has underbuild "
                f"{summary.max_underbuild_mm:.3f} mm > {thr.max_surface_deviation_mm:.3f} mm."
            )
            actions.append("certify.hunt_worst_load_3d")

    req_sum = doc.get("requirement_summary")
    req_map = req_sum if isinstance(req_sum, Mapping) else {}
    raw_sf_target = req_map.get(
        "safety_factor_target", brief_doc.get("safety_factor_target", 1.5)
    )
    sf_target = _safe_positive_float(raw_sf_target)
    if sf_target is None:
        return ReceiptApplicabilityItem(
            artifact_kind="load_envelope",
            artifact_path=relpath,
            status="REFUSED",
            verified_hash=True,
            binding_matched=True,
            reasons=(
                f"load_envelope safety_factor_target {raw_sf_target!r} is missing or invalid.",
            ),
            recommended_actions=("certify.hunt_worst_load_3d",),
        )
    disp_limit_raw = req_map.get("max_displacement_mm_limit")
    disp_limit = (
        float(disp_limit_raw)
        if isinstance(disp_limit_raw, (int, float))
        and not isinstance(disp_limit_raw, bool)
        and math.isfinite(float(disp_limit_raw))
        else None
    )
    if stiffness is not None:
        alpha_sigma = max(stiffness.stress_amplification_ratio, 1.0)
        alpha_u = max(stiffness.displacement_amplification_ratio, 1.0)
        for vtx in doc.get("verified_vertices", []) or ():
            if not isinstance(vtx, Mapping):
                continue
            v_sf = vtx.get("safety_factor")
            if (
                isinstance(v_sf, (int, float))
                and not isinstance(v_sf, bool)
                and math.isfinite(float(v_sf))
            ):
                nom_sf = float(v_sf)
                proj_sf = nom_sf / alpha_sigma
                if proj_sf < sf_target:
                    status = _worst_status(status, "RESOLVE_REQUIRED")
                    reasons.append(
                        f"Envelope vertex {vtx.get('vertex_index')} projected safety factor "
                        f"{proj_sf:.2f} falls below target {sf_target:.2f}."
                    )
                    actions.append("certify.hunt_worst_load_3d")
                elif (
                    nom_sf > sf_target
                    and (nom_sf - proj_sf) / (nom_sf - sf_target)
                    > thr.max_margin_erosion_fraction
                ):
                    status = _worst_status(status, "RESOLVE_REQUIRED")
                    reasons.append(
                        f"Envelope vertex {vtx.get('vertex_index')} safety-factor margin "
                        "erosion exceeds threshold."
                    )
                    actions.append("certify.hunt_worst_load_3d")
                if (
                    not pore_analysis.internal_inspection_available
                    and nom_sf <= 1.25 * sf_target
                ):
                    status = _worst_status(status, "RESCAN_RECOMMENDED")
                    reasons.append(
                        "Tight load-envelope margin on a surface-only scan requires CT inspection."
                    )
                    actions.append("ct_rescan")
            v_disp = vtx.get("max_displacement_mm")
            if (
                disp_limit is not None
                and isinstance(v_disp, (int, float))
                and not isinstance(v_disp, bool)
                and math.isfinite(float(v_disp))
                and float(v_disp) * alpha_u > disp_limit
            ):
                status = _worst_status(status, "RESOLVE_REQUIRED")
                reasons.append(
                    f"Envelope vertex {vtx.get('vertex_index')} projected displacement "
                    f"{float(v_disp) * alpha_u:.4g} mm exceeds limit {disp_limit:.4g} mm."
                )
                actions.append("certify.hunt_worst_load_3d")

    return ReceiptApplicabilityItem(
        artifact_kind="load_envelope",
        artifact_path=relpath,
        status=status,
        verified_hash=True,
        binding_matched=True,
        reasons=tuple(dict.fromkeys(reasons)),
        recommended_actions=tuple(dict.fromkeys(actions)),
    )


def _evaluate_failure_regression_item(
    relpath: str,
    doc: Mapping[str, Any],
    brief_doc: Mapping[str, Any],
    registration: RegistrationResult,
    thr: ApplicabilityThresholds,
    common_status: ReceiptApplicabilityStatus,
    common_reasons: Sequence[str],
    common_actions: Sequence[str],
) -> ReceiptApplicabilityItem:
    try:
        suite = FailureRegressionSuite.from_document(doc)
    except (FailureRegressionError, TypeError, ValueError) as exc:
        return ReceiptApplicabilityItem(
            artifact_kind="failure_regression",
            artifact_path=relpath,
            status="REFUSED",
            verified_hash=False,
            binding_matched=False,
            reasons=(f"failure_regression verification failed: {exc}",),
            recommended_actions=("certify.replay_regression_3d",),
        )

    binding_matched = _nonempty_str_match(
        suite.geometry_id, brief_doc.get("geometry_id")
    )
    if not binding_matched:
        return ReceiptApplicabilityItem(
            artifact_kind="failure_regression",
            artifact_path=relpath,
            status="REFUSED",
            verified_hash=True,
            binding_matched=False,
            reasons=(
                "failure_regression geometry_id does not match the current brief.",
            ),
            recommended_actions=("certify.replay_regression_3d",),
        )

    status = common_status
    reasons = list(common_reasons)
    actions = list(common_actions)

    if suite.last_brief_sha256 != brief_doc.get("brief_sha256"):
        reasons.append(
            "Note: failure_regression last_brief_sha256 differs from current brief_sha256."
        )

    referenced_faces = _brief_face_tags(brief_doc)
    for case in suite.cases:
        for entry in case.face_forces:
            referenced_faces.add(entry.face)
    for tag in sorted(referenced_faces):
        summary = registration.face_deviations.get(tag)
        if (
            summary is not None
            and summary.max_underbuild_mm > thr.max_surface_deviation_mm
        ):
            status = _worst_status(status, "RESOLVE_REQUIRED")
            reasons.append(
                f"Regression-suite referenced face '{tag}' has underbuild "
                f"{summary.max_underbuild_mm:.3f} mm > {thr.max_surface_deviation_mm:.3f} mm."
            )
            actions.append("certify.replay_regression_3d")

    return ReceiptApplicabilityItem(
        artifact_kind="failure_regression",
        artifact_path=relpath,
        status=status,
        verified_hash=True,
        binding_matched=True,
        reasons=tuple(dict.fromkeys(reasons)),
        recommended_actions=tuple(dict.fromkeys(actions)),
    )


def _evaluate_requirement_contract_item(
    relpath: str,
    doc: Mapping[str, Any],
    brief_doc: Mapping[str, Any],
    registration: RegistrationResult,
    pore_analysis: PoreAnalysisResult,
    stiffness: AsBuiltStiffnessResult | None,
    has_high_stress_pore: bool,
    thr: ApplicabilityThresholds,
    common_status: ReceiptApplicabilityStatus,
    common_reasons: Sequence[str],
    common_actions: Sequence[str],
) -> ReceiptApplicabilityItem:
    raw_sha = doc.get("contract_sha256")
    try:
        contract = RequirementContract.from_document(doc)
    except (ContractError, TypeError, ValueError) as exc:
        return ReceiptApplicabilityItem(
            artifact_kind="requirement_contract",
            artifact_path=relpath,
            status="REFUSED",
            verified_hash=False,
            binding_matched=False,
            reasons=(f"requirement_contract verification failed: {exc}",),
            recommended_actions=("certify.evaluate_contract_3d",),
        )
    if raw_sha is not None and not _digest_matches(contract.contract_sha256, raw_sha):
        return ReceiptApplicabilityItem(
            artifact_kind="requirement_contract",
            artifact_path=relpath,
            status="REFUSED",
            verified_hash=False,
            binding_matched=False,
            reasons=(
                "requirement_contract contract_sha256 format or digest is invalid.",
            ),
            recommended_actions=("certify.evaluate_contract_3d",),
        )
    verified_hash = raw_sha is not None

    try:
        expected_lc = load_case_digest(brief_doc)
    except (ContractValidationError, TypeError, ValueError):
        expected_lc = ""
    binding_matched = bool(expected_lc) and contract.load_case_sha256 == expected_lc
    if not verified_hash or not binding_matched:
        reasons: list[str] = []
        if not verified_hash:
            reasons.append("requirement_contract is missing contract_sha256.")
        if not binding_matched:
            reasons.append(
                "requirement_contract load_case_sha256 does not match the current brief."
            )
        return ReceiptApplicabilityItem(
            artifact_kind="requirement_contract",
            artifact_path=relpath,
            status="REFUSED",
            verified_hash=verified_hash,
            binding_matched=binding_matched,
            reasons=tuple(reasons),
            recommended_actions=("certify.evaluate_contract_3d",),
        )

    status = common_status
    reasons = list(common_reasons)
    actions = list(common_actions)
    mat = brief_doc.get("material")
    allowable: float | None = None
    if isinstance(mat, Mapping):
        raw_allowable = mat.get("allowable_von_mises_mpa")
        if isinstance(raw_allowable, (int, float)) and not isinstance(
            raw_allowable, bool
        ):
            try:
                allowable_f = float(raw_allowable)
            except OverflowError:
                allowable_f = float("inf")
            if math.isfinite(allowable_f) and allowable_f > 0.0:
                allowable = allowable_f

    face_dev_limit = 0.5 * thr.max_surface_deviation_mm
    max_face_dev = max(
        (
            max(summary.max_underbuild_mm, summary.max_overbuild_mm)
            for summary in registration.face_deviations.values()
        ),
        default=0.0,
    )
    cyclic_surface_triggered = (
        max_face_dev > face_dev_limit
        or registration.p95_abs_deviation_mm > face_dev_limit
    )
    cyclic_stiffness_triggered = (
        stiffness is not None and (-stiffness.stiffness_change_pct) > 2.0
    )

    for req in contract.requirements:
        if req.evidence.value == "CERTIFIED_BOUND":
            status = _worst_status(status, "RESOLVE_REQUIRED")
            reasons.append(
                f"Requirement '{req.id}' demands CERTIFIED_BOUND, which does not cover "
                "the as-built geometry."
            )
            actions.append("certify.evaluate_contract_3d")
        if req.qoi in _CONTRACT_CYCLIC_QOIS:
            if not pore_analysis.internal_inspection_available:
                status = _worst_status(status, "RESCAN_RECOMMENDED")
                reasons.append(
                    f"Cyclic/fracture requirement '{req.id}' cannot be assessed from a "
                    "surface-only scan."
                )
                actions.append("ct_rescan")
            else:
                cyclic_invalidated = False
                if has_high_stress_pore:
                    cyclic_invalidated = True
                    status = _worst_status(status, "RESOLVE_REQUIRED")
                    reasons.append(
                        f"Cyclic/fracture requirement '{req.id}' is affected by high-stress pore(s)."
                    )
                    actions.append("certify.evaluate_contract_3d")
                if cyclic_stiffness_triggered and stiffness is not None:
                    cyclic_invalidated = True
                    status = _worst_status(status, "RESOLVE_REQUIRED")
                    reasons.append(
                        f"Cyclic/fracture requirement '{req.id}' is invalidated by "
                        f"stiffness drop {-stiffness.stiffness_change_pct:.2f}% (> 2.0%)."
                    )
                    actions.append("certify.evaluate_contract_3d")
                if cyclic_surface_triggered:
                    cyclic_invalidated = True
                    status = _worst_status(status, "RESOLVE_REQUIRED")
                    reasons.append(
                        f"Cyclic/fracture requirement '{req.id}' is invalidated by "
                        f"surface deviation exceeding {face_dev_limit:.3f} mm "
                        "(0.5 * max_surface_deviation_mm)."
                    )
                    actions.append("certify.evaluate_contract_3d")
                if not cyclic_invalidated and req.qoi != "cycles_until_crack":
                    status = _worst_status(status, "RESOLVE_REQUIRED")
                    reasons.append(
                        f"Requirement '{req.id}' ({req.qoi}) is not computed by immersed inspection."
                    )
                    actions.append("certify.evaluate_contract_3d")
            continue

        if req.qoi in _CONTRACT_STIFFNESS_QOIS:
            if stiffness is None:
                status = _worst_status(status, "RESOLVE_REQUIRED")
                reasons.append(
                    f"Requirement '{req.id}' ({req.qoi}) has no computed as-built value."
                )
                actions.append("certify.evaluate_contract_3d")
                continue
            if req.qoi == "stiffness_n_per_mm":
                val = stiffness.as_built_stiffness_n_per_mm
                k_lo, k_hi = stiffness.threshold_stiffness_band_n_per_mm
                if _value_outside_window(val, req.min, req.max):
                    status = _worst_status(status, "RESOLVE_REQUIRED")
                    reasons.append(
                        f"As-built stiffness {val:.4g} N/mm violates requirement '{req.id}'."
                    )
                    actions.append("certify.evaluate_contract_3d")
                elif (req.min is not None and k_lo < req.min <= k_hi) or (
                    req.max is not None and k_lo <= req.max < k_hi
                ):
                    status = _worst_status(status, "RESCAN_RECOMMENDED")
                    reasons.append(
                        f"Stiffness threshold band [{k_lo:.4g}, {k_hi:.4g}] N/mm straddles "
                        f"requirement '{req.id}' limit."
                    )
                    actions.append("ct_rescan")
            elif req.qoi == "max_displacement_mm":
                val = stiffness.as_built_max_displacement_mm
                if _value_outside_window(val, req.min, req.max):
                    status = _worst_status(status, "RESOLVE_REQUIRED")
                    reasons.append(
                        f"As-built displacement {val:.4g} mm violates requirement '{req.id}'."
                    )
                    actions.append("certify.evaluate_contract_3d")
            elif req.qoi == "peak_von_mises_mpa":
                val = stiffness.as_built_macro_peak_von_mises_mpa
                if _value_outside_window(val, req.min, req.max):
                    status = _worst_status(status, "RESOLVE_REQUIRED")
                    reasons.append(
                        f"As-built macro peak stress {val:.4g} MPa violates requirement '{req.id}'."
                    )
                    actions.append("certify.evaluate_contract_3d")
            elif req.qoi == "safety_factor":
                if allowable is None:
                    status = _worst_status(status, "RESOLVE_REQUIRED")
                    reasons.append(
                        f"Requirement '{req.id}' (safety_factor) lacks allowable stress in brief."
                    )
                    actions.append("certify.evaluate_contract_3d")
                else:
                    sf_ab = allowable / max(
                        stiffness.as_built_macro_peak_von_mises_mpa, 1.0e-12
                    )
                    if _value_outside_window(sf_ab, req.min, req.max):
                        status = _worst_status(status, "RESOLVE_REQUIRED")
                        reasons.append(
                            f"As-built macro safety factor {sf_ab:.2f} violates requirement '{req.id}'."
                        )
                        actions.append("certify.evaluate_contract_3d")
            elif req.qoi == "mass_g":
                val = stiffness.as_built_mass_g
                if _value_outside_window(val, req.min, req.max):
                    status = _worst_status(status, "RESOLVE_REQUIRED")
                    reasons.append(
                        f"As-built mass {val:.4g} g violates requirement '{req.id}'."
                    )
                    actions.append("certify.evaluate_contract_3d")

    return ReceiptApplicabilityItem(
        artifact_kind="requirement_contract",
        artifact_path=relpath,
        status=status,
        verified_hash=True,
        binding_matched=True,
        reasons=tuple(dict.fromkeys(reasons)),
        recommended_actions=tuple(dict.fromkeys(actions)),
    )


def evaluate_receipt_applicability(
    brief_doc: Mapping[str, Any],
    registration: RegistrationResult,
    pore_analysis: PoreAnalysisResult,
    stiffness: AsBuiltStiffnessResult | None,
    fatigue_criticality: FatigueCriticalityReport | None,
    *,
    saved_receipts: Mapping[str, tuple[str, Mapping[str, Any]]],
    thresholds: ApplicabilityThresholds | None = None,
) -> ReceiptApplicabilityReport:
    """Evaluate applicability of saved nominal FormaMech receipts to an inspected part."""
    thr = ApplicabilityThresholds() if thresholds is None else thresholds

    if registration.status == "REFUSED":
        ref_reasons = list(registration.refusal_reasons) or [
            "Scan-to-CAD registration was refused."
        ]
        items: list[ReceiptApplicabilityItem] = []
        for kind in sorted(saved_receipts):
            relpath, doc = saved_receipts[kind]
            verified = False
            matched = False
            if kind == "part_check":
                verified = _safe_verify_part_check_receipt(doc)
                matched = (
                    isinstance(doc.get("part"), Mapping)
                    and isinstance(doc.get("provenance"), Mapping)
                    and _nonempty_str_match(
                        doc["part"].get("mesh_id"), brief_doc.get("geometry_id")
                    )
                    and _nonempty_str_match(
                        doc["provenance"].get("brief_sha256"),
                        brief_doc.get("brief_sha256"),
                    )
                )
            elif kind == "load_envelope":
                verified = verify_load_envelope_report(doc)[0]
                matched = _nonempty_str_match(
                    doc.get("geometry_id"), brief_doc.get("geometry_id")
                ) and _nonempty_str_match(
                    doc.get("brief_sha256"), brief_doc.get("brief_sha256")
                )
            elif kind == "failure_regression":
                try:
                    suite = FailureRegressionSuite.from_document(doc)
                    verified = True
                    matched = _nonempty_str_match(
                        suite.geometry_id, brief_doc.get("geometry_id")
                    )
                except (FailureRegressionError, TypeError, ValueError):
                    verified = False
                    matched = False
            elif kind == "requirement_contract":
                try:
                    raw_sha = doc.get("contract_sha256")
                    contract = RequirementContract.from_document(doc)
                    verified = raw_sha is not None and _digest_matches(
                        contract.contract_sha256, raw_sha
                    )
                    matched = contract.load_case_sha256 == load_case_digest(brief_doc)
                except (ContractError, ContractValidationError, TypeError, ValueError):
                    verified = False
                    matched = False
            items.append(
                ReceiptApplicabilityItem(
                    artifact_kind=kind,
                    artifact_path=relpath,
                    status="REFUSED",
                    verified_hash=verified,
                    binding_matched=matched,
                    reasons=tuple(ref_reasons),
                    recommended_actions=("rescan_and_register",),
                )
            )
        return ReceiptApplicabilityReport(
            overall_status="REFUSED",
            items=tuple(items),
            reasons=tuple(ref_reasons),
            recommended_actions=("rescan_and_register",),
        )

    common_status: ReceiptApplicabilityStatus = "STILL_APPLICABLE"
    common_reasons: list[str] = []
    common_actions: list[str] = []

    if (
        registration.max_underbuild_mm > thr.max_surface_deviation_mm
        or registration.max_overbuild_mm > thr.max_surface_deviation_mm
    ):
        common_status = _worst_status(common_status, "RESOLVE_REQUIRED")
        common_reasons.append(
            f"Surface deviation (underbuild={registration.max_underbuild_mm:.3f} mm, "
            f"overbuild={registration.max_overbuild_mm:.3f} mm) exceeds "
            f"{thr.max_surface_deviation_mm:.3f} mm."
        )
        common_actions.append("resolve_as_built")

    if stiffness is not None:
        drop_pct = -stiffness.stiffness_change_pct
        k_lo, k_hi = stiffness.threshold_stiffness_band_n_per_mm
        k_limit = stiffness.nominal_stiffness_n_per_mm * (
            1.0 - thr.max_stiffness_drop_pct / 100.0
        )
        if drop_pct > thr.max_stiffness_drop_pct:
            common_status = _worst_status(common_status, "RESOLVE_REQUIRED")
            common_reasons.append(
                f"As-built stiffness drop {drop_pct:.2f}% exceeds "
                f"{thr.max_stiffness_drop_pct:.2f}%."
            )
            common_actions.append("resolve_as_built")
        elif k_lo < k_limit <= k_hi:
            common_status = _worst_status(common_status, "RESCAN_RECOMMENDED")
            common_reasons.append(
                f"Stiffness threshold band [{k_lo:.4g}, {k_hi:.4g}] N/mm straddles "
                f"allowed stiffness floor {k_limit:.4g} N/mm."
            )
            common_actions.append("ct_rescan")
        if stiffness.threshold_sensitivity_pct > thr.max_stiffness_drop_pct:
            common_status = _worst_status(common_status, "RESCAN_RECOMMENDED")
            common_reasons.append(
                f"CT threshold sensitivity {stiffness.threshold_sensitivity_pct:.2f}% "
                f"exceeds {thr.max_stiffness_drop_pct:.2f}%."
            )
            common_actions.append("ct_rescan")

    has_high_pore, pore_reason = _has_high_stress_pore(
        pore_analysis, stiffness, fatigue_criticality, thr
    )
    if has_high_pore and pore_reason is not None:
        common_status = _worst_status(common_status, "RESOLVE_REQUIRED")
        common_reasons.append(pore_reason)
        common_actions.append("resolve_as_built")

    if registration.surface_coverage_fraction < thr.warn_surface_coverage:
        common_status = _worst_status(common_status, "RESCAN_RECOMMENDED")
        common_reasons.append(
            f"Surface coverage {registration.surface_coverage_fraction:.3f} is below "
            f"warning threshold {thr.warn_surface_coverage:.3f}."
        )
        common_actions.append("rescan_full_coverage")

    if (
        not pore_analysis.internal_inspection_available
        and brief_doc.get("load_cycles") is not None
    ):
        common_status = _worst_status(common_status, "RESCAN_RECOMMENDED")
        common_reasons.append(
            "Surface-only scan cannot detect internal defects for cyclic loading."
        )
        common_actions.append("ct_rescan")

    items = []
    overall: ReceiptApplicabilityStatus = common_status
    all_reasons = list(common_reasons)
    all_actions = list(common_actions)

    for kind in sorted(saved_receipts):
        relpath, doc = saved_receipts[kind]
        if kind == "part_check":
            item = _evaluate_part_check_item(
                relpath,
                doc,
                brief_doc,
                registration,
                pore_analysis,
                stiffness,
                fatigue_criticality,
                thr,
                common_status,
                common_reasons,
                common_actions,
            )
        elif kind == "load_envelope":
            item = _evaluate_load_envelope_item(
                relpath,
                doc,
                brief_doc,
                registration,
                pore_analysis,
                stiffness,
                thr,
                common_status,
                common_reasons,
                common_actions,
            )
        elif kind == "failure_regression":
            item = _evaluate_failure_regression_item(
                relpath,
                doc,
                brief_doc,
                registration,
                thr,
                common_status,
                common_reasons,
                common_actions,
            )
        elif kind == "requirement_contract":
            item = _evaluate_requirement_contract_item(
                relpath,
                doc,
                brief_doc,
                registration,
                pore_analysis,
                stiffness,
                has_high_pore,
                thr,
                common_status,
                common_reasons,
                common_actions,
            )
        else:
            item = ReceiptApplicabilityItem(
                artifact_kind=kind,
                artifact_path=relpath,
                status="REFUSED",
                verified_hash=False,
                binding_matched=False,
                reasons=(f"Unknown receipt artifact kind {kind!r}.",),
                recommended_actions=(),
            )
        items.append(item)
        overall = _worst_status(overall, item.status)
        all_reasons.extend(item.reasons)
        all_actions.extend(item.recommended_actions)

    return ReceiptApplicabilityReport(
        overall_status=overall,
        items=tuple(items),
        reasons=tuple(dict.fromkeys(all_reasons)),
        recommended_actions=tuple(dict.fromkeys(all_actions)),
    )


# -- End-to-end single-specimen inspection and verification -----------------


def inspect_as_built_specimen(
    mesh: CanonicalMesh3D,
    scan: InspectionScan,
    *,
    serial_number: str,
    brief_doc: Mapping[str, Any],
    youngs_modulus_mpa: float,
    poisson_ratio: float,
    density_g_per_cm3: float,
    dirichlet_bcs: Sequence[DirichletBC3D],
    load_cases: Sequence[TractionBC3D],
    has_pin_load: bool = False,
    saved_receipts: Mapping[str, tuple[str, Mapping[str, Any]]] | None = None,
    threshold: float | None = None,
    threshold_delta: float | None = None,
    thresholds: tuple[float, float, float] | None = None,
    binary_morph_sensitivity: bool = True,
    min_pore_voxels: int = 2,
    homogenization: HomogenizationConfig | None = None,
    applicability_thresholds: ApplicabilityThresholds | None = None,
    max_registration_rms_mm: float | None = None,
    min_surface_coverage: float = 0.50,
    initial_rotation: FloatArray | None = None,
    initial_translation_mm: FloatArray | None = None,
    trim_quantile: float = 0.90,
) -> AsBuiltInspectionReport:
    """Inspect one scanned specimen and return a signed ASME V&V 10 report."""
    if not isinstance(serial_number, str) or not serial_number.strip():
        raise AsBuiltError("serial_number must be a non-empty string")
    if has_pin_load or any(bc.pin for bc in load_cases):
        raise AsBuiltError(
            "Unilateral pin loads are not supported by immersed as-built inspection."
        )

    registration = register_scan_to_nominal(
        mesh,
        scan,
        threshold=threshold,
        initial_rotation=initial_rotation,
        initial_translation_mm=initial_translation_mm,
        max_registration_rms_mm=max_registration_rms_mm,
        min_surface_coverage=min_surface_coverage,
        trim_quantile=trim_quantile,
    )
    pore_analysis = extract_internal_pores(
        mesh,
        scan,
        registration,
        threshold=threshold,
        threshold_delta=threshold_delta,
        thresholds=thresholds,
        binary_morph_sensitivity=binary_morph_sensitivity,
        min_pore_voxels=min_pore_voxels,
    )
    receipts = {} if saved_receipts is None else saved_receipts

    if registration.status == "REFUSED":
        stiffness: AsBuiltStiffnessResult | None = None
        fatigue: FatigueCriticalityReport | None = None
        applicability = evaluate_receipt_applicability(
            brief_doc,
            registration,
            pore_analysis,
            None,
            None,
            saved_receipts=receipts,
            thresholds=applicability_thresholds,
        )
        overall_status: ReceiptApplicabilityStatus = "REFUSED"
    else:
        stiffness, sigma_nom_elem = evaluate_as_built_stiffness(
            mesh,
            scan,
            registration,
            pore_analysis,
            youngs_modulus_mpa=youngs_modulus_mpa,
            poisson_ratio=poisson_ratio,
            density_g_per_cm3=density_g_per_cm3,
            dirichlet_bcs=dirichlet_bcs,
            load_cases=load_cases,
            has_pin_load=has_pin_load,
            config=homogenization,
            threshold=threshold,
            threshold_delta=threshold_delta,
            thresholds=thresholds,
            binary_morph_sensitivity=binary_morph_sensitivity,
        )
        fatigue = rank_fatigue_critical_locations(
            mesh, registration, pore_analysis, sigma_nom_elem
        )
        applicability = evaluate_receipt_applicability(
            brief_doc,
            registration,
            pore_analysis,
            stiffness,
            fatigue,
            saved_receipts=receipts,
            thresholds=applicability_thresholds,
        )
        overall_status = applicability.overall_status

    claim: dict[str, Any] = {
        "numerical_only": True,
        "experimental_validation_tier": "UNVALIDATED",
        "absolute_fatigue_life_claimed": False,
        "scope": AS_BUILT_SCOPE,
    }
    unsigned_doc: dict[str, Any] = {
        "schema": AS_BUILT_REPORT_SCHEMA,
        "serial_number": serial_number,
        "nominal_geometry_id": str(brief_doc.get("geometry_id", mesh.mesh_id)),
        "nominal_brief_sha256": str(brief_doc.get("brief_sha256", "")),
        "scan_source_path": scan.source_path,
        "scan_source_sha256": scan.source_sha256,
        "scan_modality": scan.modality,
        "registration": registration.document(),
        "pore_analysis": pore_analysis.document(),
        "stiffness": None if stiffness is None else stiffness.document(),
        "fatigue_criticality": None if fatigue is None else fatigue.document(),
        "receipt_applicability": applicability.document(),
        "overall_status": overall_status,
        "claim": claim,
    }
    receipt_sha = _sha256_canonical(unsigned_doc)
    return AsBuiltInspectionReport(
        serial_number=serial_number,
        nominal_geometry_id=str(brief_doc.get("geometry_id", mesh.mesh_id)),
        nominal_brief_sha256=str(brief_doc.get("brief_sha256", "")),
        scan_source_path=scan.source_path,
        scan_source_sha256=scan.source_sha256,
        scan_modality=scan.modality,
        registration=registration,
        pore_analysis=pore_analysis,
        stiffness=stiffness,
        fatigue_criticality=fatigue,
        receipt_applicability=applicability,
        overall_status=overall_status,
        claim=_deep_copy_json_mapping(claim),
        receipt_sha256=receipt_sha,
    )


def verify_as_built_report(doc: Mapping[str, Any]) -> tuple[bool, tuple[str, ...]]:
    """Verify schema, keys, canonical SHA-256 receipt, and epistemic invariants."""
    if not isinstance(doc, Mapping):
        return False, ("as-built report must be a mapping",)
    errors: list[str] = []

    raw_keys = set(doc.keys())
    missing = _REPORT_KEYS - raw_keys
    extra = raw_keys - _REPORT_KEYS
    if missing:
        errors.append(
            "as-built report missing required keys: "
            + ", ".join(repr(k) for k in sorted(missing, key=repr))
        )
    if extra:
        errors.append(
            "as-built report has unexpected keys: "
            + ", ".join(repr(k) for k in sorted(extra, key=repr))
        )

    if doc.get("schema") != AS_BUILT_REPORT_SCHEMA:
        errors.append(
            f"invalid schema {doc.get('schema')!r}; expected {AS_BUILT_REPORT_SCHEMA!r}"
        )
    if doc.get("overall_status") not in _VALID_APPLICABILITY_STATUSES:
        errors.append(f"invalid overall_status {doc.get('overall_status')!r}")

    for str_key in (
        "serial_number",
        "nominal_geometry_id",
        "scan_source_path",
        "scan_source_sha256",
        "scan_modality",
    ):
        val = doc.get(str_key)
        if not isinstance(val, str) or not val.strip():
            errors.append(f"{str_key} must be a non-empty string")
    scan_sha = doc.get("scan_source_sha256")
    if isinstance(scan_sha, str) and not _SHA256_RE.fullmatch(scan_sha):
        errors.append("scan_source_sha256 must be a 64-character lowercase hex digest")
    if not isinstance(doc.get("nominal_brief_sha256"), str):
        errors.append("nominal_brief_sha256 must be a string")

    for map_key in ("registration", "pore_analysis", "receipt_applicability"):
        if not isinstance(doc.get(map_key), Mapping):
            errors.append(f"{map_key} must be a mapping")
    if doc.get("stiffness") is not None and not isinstance(
        doc.get("stiffness"), Mapping
    ):
        errors.append("stiffness must be a mapping or None")

    reg = doc.get("registration")
    pa = doc.get("pore_analysis")
    if isinstance(pa, Mapping):
        if (
            pa.get("internal_inspection_available") is False
            and pa.get("status") == "EVALUATED"
        ):
            errors.append(
                "pore_analysis.status cannot be 'EVALUATED' when "
                "internal_inspection_available is False"
            )

    fc = doc.get("fatigue_criticality")
    if fc is not None:
        if not isinstance(fc, Mapping):
            errors.append("fatigue_criticality must be a mapping or None")
        else:
            if fc.get("absolute_fatigue_life_claimed") is not False:
                errors.append(
                    "fatigue_criticality.absolute_fatigue_life_claimed must be False"
                )
            if fc.get("cycles_to_failure_predicted") is not None:
                errors.append(
                    "fatigue_criticality.cycles_to_failure_predicted must be None"
                )

    if isinstance(reg, Mapping) and reg.get("status") == "REFUSED":
        if doc.get("overall_status") != "REFUSED":
            errors.append(
                "overall_status must be 'REFUSED' when registration.status is 'REFUSED'"
            )
        if not isinstance(pa, Mapping) or pa.get("status") != "REFUSED":
            errors.append(
                "pore_analysis.status must be 'REFUSED' when registration.status is 'REFUSED'"
            )
        if doc.get("stiffness") is not None:
            errors.append(
                "stiffness must be None when registration.status is 'REFUSED'"
            )
        if fc is not None:
            errors.append(
                "fatigue_criticality must be None when registration.status is 'REFUSED'"
            )

    ra = doc.get("receipt_applicability")
    if isinstance(ra, Mapping):
        if ra.get("overall_status") not in _VALID_APPLICABILITY_STATUSES:
            errors.append(
                f"invalid receipt_applicability.overall_status {ra.get('overall_status')!r}"
            )
        elif doc.get("overall_status") != ra.get("overall_status"):
            errors.append(
                "overall_status must match receipt_applicability.overall_status"
            )

    claim = doc.get("claim")
    if not isinstance(claim, Mapping):
        errors.append("claim must be a mapping")
    else:
        if claim.get("numerical_only") is not True:
            errors.append("claim.numerical_only must be True")
        if claim.get("experimental_validation_tier") != "UNVALIDATED":
            errors.append("claim.experimental_validation_tier must be 'UNVALIDATED'")
        if claim.get("absolute_fatigue_life_claimed") is not False:
            errors.append("claim.absolute_fatigue_life_claimed must be False")
        scope = claim.get("scope")
        if not isinstance(scope, str) or not scope.strip():
            errors.append("claim.scope must be a non-empty string")

    raw_receipt = doc.get("receipt_sha256")
    if not isinstance(raw_receipt, str) or not _SHA256_RE.fullmatch(raw_receipt):
        errors.append("receipt_sha256 must be a 64-character lowercase hex digest")
    elif not missing and not extra:
        unsigned = {k: v for k, v in doc.items() if k != "receipt_sha256"}
        try:
            expected = _sha256_canonical(unsigned)
        except (ContractValidationError, TypeError, ValueError) as exc:
            errors.append(f"as-built report is not canonical JSON: {exc}")
        else:
            if not _digest_matches(expected, raw_receipt):
                errors.append(
                    f"receipt_sha256 mismatch (expected {expected}, got {raw_receipt!r})"
                )

    return len(errors) == 0, tuple(errors)


__all__ = (
    "AS_BUILT_REPORT_FILENAME",
    "AS_BUILT_REPORT_SCHEMA",
    "AS_BUILT_SCOPE",
    "FATIGUE_RANKING_SCOPE_WARNING",
    "ApplicabilityThresholds",
    "AsBuiltInspectionReport",
    "AsBuiltStiffnessResult",
    "FatigueCriticalLocation",
    "FatigueCriticalityReport",
    "FixtureComplianceSpec",
    "FixtureCorrectionResult",
    "HomogenizationConfig",
    "HomogenizationLaw",
    "ReceiptApplicabilityItem",
    "ReceiptApplicabilityReport",
    "ReceiptApplicabilityStatus",
    "calibrate_fixture_compliance_from_records",
    "evaluate_as_built_stiffness",
    "evaluate_receipt_applicability",
    "inspect_as_built_specimen",
    "map_as_built_element_scales",
    "rank_fatigue_critical_locations",
    "rank_specimens_by_fatigue_criticality",
    "separate_fixture_compliance",
    "verify_as_built_report",
)
