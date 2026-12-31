"""As-built inspection scan ingestion, rigid registration, deviations, and 3D pores.

Supports volumetric CT arrays (``.npz``, ``.npy``, ``.raw`` with JSON sidecar),
STL surface scans, and CSV/NPY point clouds. Surface-only scans fail closed on
internal pore observability rather than reporting zero internal pores.
"""

from __future__ import annotations

import csv
import hashlib
import io
import math
import re
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal, TypeAlias, cast

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import (  # type: ignore[import-untyped]
    binary_dilation,
    binary_erosion,
    distance_transform_edt,
    find_objects,
    generate_binary_structure,
    label,
)
from scipy.spatial import cKDTree  # type: ignore[import-untyped]

from piginot.cad._errors import CadImportError
from piginot.cad.skin_3d import Skin3D, read_stl
from piginot.contracts import Unit
from piginot.contracts.canonical import canonical_json_bytes, strict_json_loads
from piginot.contracts.errors import ContractValidationError
from piginot.geometry.filled_cells_3d import CellGrid, filled_share
from piginot.geometry.mesh3d import CanonicalMesh3D

FloatArray: TypeAlias = NDArray[np.float64]
IntArray: TypeAlias = NDArray[np.int64]
BoolArray: TypeAlias = NDArray[np.bool_]
Vec3: TypeAlias = tuple[float, float, float]
Mat3: TypeAlias = tuple[Vec3, Vec3, Vec3]

MAX_CT_VOXELS: Final[int] = 32_000_000
MAX_SCAN_BYTES: Final[int] = 128 * 1024 * 1024
MAX_REPORTED_PORES: Final[int] = 256

ScanModality: TypeAlias = Literal["ct_volume", "stl_surface", "point_cloud"]
RegistrationStatus: TypeAlias = Literal["REGISTERED", "REFUSED"]
InternalPoresStatus: TypeAlias = Literal[
    "EVALUATED", "NOT_OBSERVABLE_FROM_SURFACE_SCAN", "REFUSED"
]

_MIN_SCAN_POINTS: Final[int] = 12
_MAX_EVAL_SCAN_POINTS: Final[int] = 16_384
_LENGTH_TO_MM: Final[dict[Unit, float]] = {
    Unit.MM: 1.0,
    Unit.CM: 10.0,
    Unit.M: 1000.0,
}
_ALLOWED_RAW_DTYPE_RE: Final[re.Pattern[str]] = re.compile(
    r"^([<>]?)(uint8|uint16|int16|float32|float64)$"
)
_RAW_DTYPE_CODES: Final[dict[str, str]] = {
    "uint8": "u1",
    "uint16": "u2",
    "int16": "i2",
    "float32": "f4",
    "float64": "f8",
}
_MAX_NPZ_UNCOMPRESSED_BYTES: Final[int] = MAX_CT_VOXELS * 8 + 4 * 1024 * 1024
_SURFACE_NOT_OBSERVABLE_WARNING: Final[str] = (
    "Internal pores and voids are not observable from a surface-only scan; "
    "volumetric CT is required."
)
_PROPER_SIGN_FLIPS: Final[tuple[tuple[float, float, float], ...]] = (
    (1.0, 1.0, 1.0),
    (1.0, -1.0, -1.0),
    (-1.0, 1.0, -1.0),
    (-1.0, -1.0, 1.0),
)
_STRUCT6: Final[BoolArray] = np.asarray(generate_binary_structure(3, 1), dtype=np.bool_)


class AsBuiltError(ValueError):
    """Raised when an inspection scan or metrology argument is invalid."""


@dataclass(frozen=True, slots=True, eq=False)
class InspectionScan:
    """Validated inspection scan data loaded from CT, STL, or point-cloud input."""

    modality: ScanModality
    source_path: str
    source_sha256: str
    volume: FloatArray | None = None
    voxel_size_mm: Vec3 | None = None
    origin_mm: Vec3 | None = None
    default_threshold: float | None = None
    is_binary: bool = False
    invert_intensity: bool = False
    skin: Skin3D | None = None
    points_mm: FloatArray | None = None

    def document(self) -> dict[str, Any]:
        """Return a JSON-safe summary without embedding raw scan arrays."""
        doc: dict[str, Any] = {
            "modality": self.modality,
            "source_path": self.source_path,
            "source_sha256": self.source_sha256,
            "voxel_size_mm": (
                list(self.voxel_size_mm) if self.voxel_size_mm is not None else None
            ),
            "origin_mm": list(self.origin_mm) if self.origin_mm is not None else None,
            "default_threshold": self.default_threshold,
            "is_binary": self.is_binary,
            "invert_intensity": self.invert_intensity,
        }
        if self.volume is not None:
            doc["volume_shape"] = list(self.volume.shape)
        if self.skin is not None:
            doc["vertex_count"] = int(len(self.skin.vertices))
            doc["triangle_count"] = int(len(self.skin.triangles))
        if self.points_mm is not None:
            doc["point_count"] = int(len(self.points_mm))
        return doc


@dataclass(frozen=True, slots=True)
class FaceDeviationSummary:
    """Signed surface-deviation statistics aggregated over one nominal face tag."""

    face_tag: str
    sample_count: int
    mean_signed_mm: float
    p95_abs_mm: float
    max_underbuild_mm: float
    max_overbuild_mm: float
    coverage_fraction: float

    def document(self) -> dict[str, Any]:
        return {
            "face_tag": self.face_tag,
            "sample_count": self.sample_count,
            "mean_signed_mm": self.mean_signed_mm,
            "p95_abs_mm": self.p95_abs_mm,
            "max_underbuild_mm": self.max_underbuild_mm,
            "max_overbuild_mm": self.max_overbuild_mm,
            "coverage_fraction": self.coverage_fraction,
        }


@dataclass(frozen=True, slots=True)
class RegistrationResult:
    """Rigid scan-to-CAD alignment result (``x_cad = R @ x_scan + t``)."""

    status: RegistrationStatus
    modality: ScanModality
    rotation_matrix: Mat3
    translation_mm: Vec3
    rms_deviation_mm: float
    mean_signed_deviation_mm: float
    p95_abs_deviation_mm: float
    max_abs_deviation_mm: float
    max_underbuild_mm: float
    max_overbuild_mm: float
    surface_coverage_fraction: float
    face_deviations: Mapping[str, FaceDeviationSummary]
    refusal_reasons: tuple[str, ...]
    icp_iterations: int

    def document(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "modality": self.modality,
            "rotation_matrix": [list(row) for row in self.rotation_matrix],
            "translation_mm": list(self.translation_mm),
            "rms_deviation_mm": self.rms_deviation_mm,
            "mean_signed_deviation_mm": self.mean_signed_deviation_mm,
            "p95_abs_deviation_mm": self.p95_abs_deviation_mm,
            "max_abs_deviation_mm": self.max_abs_deviation_mm,
            "max_underbuild_mm": self.max_underbuild_mm,
            "max_overbuild_mm": self.max_overbuild_mm,
            "surface_coverage_fraction": self.surface_coverage_fraction,
            "face_deviations": {
                tag: summary.document()
                for tag, summary in sorted(self.face_deviations.items())
            },
            "refusal_reasons": list(self.refusal_reasons),
            "icp_iterations": self.icp_iterations,
        }


@dataclass(frozen=True, slots=True)
class DetectedPore:
    """Geometric metrics for one detected internal void or breaching pocket."""

    pore_id: str
    centroid_mm: Vec3
    voxel_count: int
    volume_mm3: float
    equivalent_diameter_mm: float
    bounding_box_mm: Vec3
    sphericity: float
    projected_area_mm2: float
    sqrt_area_mm: float
    distance_to_surface_mm: float
    surface_connected: bool
    near_surface: bool
    nearest_face_tag: str | None

    def document(self) -> dict[str, Any]:
        return {
            "pore_id": self.pore_id,
            "centroid_mm": list(self.centroid_mm),
            "voxel_count": self.voxel_count,
            "volume_mm3": self.volume_mm3,
            "equivalent_diameter_mm": self.equivalent_diameter_mm,
            "bounding_box_mm": list(self.bounding_box_mm),
            "sphericity": self.sphericity,
            "projected_area_mm2": self.projected_area_mm2,
            "sqrt_area_mm": self.sqrt_area_mm,
            "distance_to_surface_mm": self.distance_to_surface_mm,
            "surface_connected": self.surface_connected,
            "near_surface": self.near_surface,
            "nearest_face_tag": self.nearest_face_tag,
        }


@dataclass(frozen=True, slots=True)
class ThresholdSweepPoint:
    """Pore and solid-fraction sensitivity evaluated at one segmentation mask."""

    label: str
    threshold: float
    solid_volume_fraction: float
    internal_porosity_fraction: float
    pore_count: int
    max_pore_sqrt_area_mm: float

    def document(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "threshold": self.threshold,
            "solid_volume_fraction": self.solid_volume_fraction,
            "internal_porosity_fraction": self.internal_porosity_fraction,
            "pore_count": self.pore_count,
            "max_pore_sqrt_area_mm": self.max_pore_sqrt_area_mm,
        }


@dataclass(frozen=True, slots=True)
class PoreAnalysisResult:
    """Result of internal pore extraction with epistemic observability status."""

    internal_inspection_available: bool
    status: InternalPoresStatus
    threshold_used: float | None
    sensitivity_method: str
    nominal_solid_volume_mm3: float
    as_built_solid_volume_mm3: float | None
    internal_porosity_fraction: float | None
    total_pore_count: int | None
    pores: tuple[DetectedPore, ...]
    threshold_sweep: tuple[ThresholdSweepPoint, ...]
    warnings: tuple[str, ...]

    def document(self) -> dict[str, Any]:
        return {
            "internal_inspection_available": self.internal_inspection_available,
            "status": self.status,
            "threshold_used": self.threshold_used,
            "sensitivity_method": self.sensitivity_method,
            "nominal_solid_volume_mm3": self.nominal_solid_volume_mm3,
            "as_built_solid_volume_mm3": self.as_built_solid_volume_mm3,
            "internal_porosity_fraction": self.internal_porosity_fraction,
            "total_pore_count": self.total_pore_count,
            "pores": [pore.document() for pore in self.pores],
            "threshold_sweep": [pt.document() for pt in self.threshold_sweep],
            "warnings": list(self.warnings),
        }


# -- Validation and parsing helpers -----------------------------------------


def _as_finite_float(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise AsBuiltError(f"{name} must be a real finite number")
    number = float(value)
    if not math.isfinite(number):
        raise AsBuiltError(f"{name} must be finite")
    return number


def _parse_optional_float(value: object, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        if value.ndim != 0 and value.size != 1:
            raise AsBuiltError(f"{name} must be a scalar finite number")
        value = value.item()
    return _as_finite_float(value, name)


def _parse_optional_bool(value: object, name: str) -> bool | None:
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        if value.ndim != 0 and value.size != 1:
            raise AsBuiltError(f"{name} must be a scalar boolean")
        value = value.item()
    if not isinstance(value, (bool, np.bool_)):
        raise AsBuiltError(f"{name} must be a boolean")
    return bool(value)


def _parse_voxel_size_mm(value: object) -> Vec3:
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            s = _as_finite_float(value.item(), "voxel_size_mm")
            vals = (s, s, s)
        elif value.ndim == 1 and value.size == 1:
            s = _as_finite_float(value.reshape(-1)[0].item(), "voxel_size_mm")
            vals = (s, s, s)
        elif value.ndim == 1 and value.size == 3:
            vals = (
                _as_finite_float(value[0].item(), "voxel_size_mm[0]"),
                _as_finite_float(value[1].item(), "voxel_size_mm[1]"),
                _as_finite_float(value[2].item(), "voxel_size_mm[2]"),
            )
        else:
            raise AsBuiltError("voxel_size_mm must be a scalar or length-3 vector")
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        if len(value) == 1:
            s = _as_finite_float(value[0], "voxel_size_mm")
            vals = (s, s, s)
        elif len(value) == 3:
            vals = (
                _as_finite_float(value[0], "voxel_size_mm[0]"),
                _as_finite_float(value[1], "voxel_size_mm[1]"),
                _as_finite_float(value[2], "voxel_size_mm[2]"),
            )
        else:
            raise AsBuiltError("voxel_size_mm must be a scalar or length-3 vector")
    else:
        s = _as_finite_float(value, "voxel_size_mm")
        vals = (s, s, s)
    if min(vals) <= 0.0:
        raise AsBuiltError("voxel_size_mm entries must be strictly positive")
    return vals


def _parse_origin_mm(value: object) -> Vec3:
    if value is None:
        return (0.0, 0.0, 0.0)
    if isinstance(value, np.ndarray):
        if value.ndim != 1 or value.size != 3:
            raise AsBuiltError("origin_mm must be a length-3 vector")
        return (
            _as_finite_float(value[0].item(), "origin_mm[0]"),
            _as_finite_float(value[1].item(), "origin_mm[1]"),
            _as_finite_float(value[2].item(), "origin_mm[2]"),
        )
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        if len(value) != 3:
            raise AsBuiltError("origin_mm must be a length-3 vector")
        return (
            _as_finite_float(value[0], "origin_mm[0]"),
            _as_finite_float(value[1], "origin_mm[1]"),
            _as_finite_float(value[2], "origin_mm[2]"),
        )
    raise AsBuiltError("origin_mm must be a length-3 vector")


def _parse_shape3(value: object) -> tuple[int, int, int]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise AsBuiltError("shape must be a length-3 list of positive integers")
    if len(value) != 3:
        raise AsBuiltError("shape must have exactly 3 dimensions")
    dims: list[int] = []
    for idx, item in enumerate(value):
        if isinstance(item, bool) or not isinstance(item, int) or item < 1:
            raise AsBuiltError(f"shape[{idx}] must be a positive integer")
        dims.append(item)
    if math.prod(dims) > MAX_CT_VOXELS:
        raise AsBuiltError(
            f"CT volume voxel count {math.prod(dims)} exceeds MAX_CT_VOXELS={MAX_CT_VOXELS}"
        )
    return (dims[0], dims[1], dims[2])


def _otsu_threshold_256(volume: FloatArray) -> float:
    """Compute a deterministic 256-bin Otsu intensity threshold."""
    v_min = float(np.min(volume))
    v_max = float(np.max(volume))
    if not (v_max > v_min):
        return v_min
    hist, edges = np.histogram(volume, bins=256, range=(v_min, v_max))
    counts = hist.astype(np.float64)
    total = float(np.sum(counts))
    if total <= 0.0:
        return 0.5 * (v_min + v_max)
    centers = 0.5 * (edges[:-1] + edges[1:])
    w0 = np.cumsum(counts)
    w1 = total - w0
    m0 = np.cumsum(counts * centers)
    m_total = float(m0[-1])
    valid = (w0 > 0.0) & (w1 > 0.0)
    if not np.any(valid):
        return 0.5 * (v_min + v_max)
    score = np.full(256, -1.0, dtype=np.float64)
    mu0 = m0[valid] / w0[valid]
    mu1 = (m_total - m0[valid]) / w1[valid]
    score[valid] = w0[valid] * w1[valid] * (mu0 - mu1) ** 2
    best = int(np.argmax(score))
    return float(centers[best])


def _validate_numeric_volume(raw: NDArray[Any]) -> tuple[FloatArray, bool]:
    if raw.ndim != 3:
        raise AsBuiltError(f"CT volume must be 3D, got shape {raw.shape}")
    if min(raw.shape) < 1:
        raise AsBuiltError("CT volume must have non-empty dimensions")
    n_voxels = math.prod(int(s) for s in raw.shape)
    if n_voxels > MAX_CT_VOXELS:
        raise AsBuiltError(
            f"CT volume voxel count {n_voxels} exceeds MAX_CT_VOXELS={MAX_CT_VOXELS}"
        )
    if raw.dtype.kind not in ("b", "i", "u", "f"):
        raise AsBuiltError(
            f"CT volume dtype {raw.dtype} is unsupported; expected numeric or bool"
        )
    volume = np.asarray(raw, dtype=np.float64)
    if not np.all(np.isfinite(volume)):
        raise AsBuiltError("CT volume contains non-finite values")
    detected_binary = raw.dtype.kind == "b" or bool(
        np.all((volume == 0.0) | (volume == 1.0))
    )
    return volume, detected_binary


def _build_ct_scan(
    *,
    source_path: str,
    source_sha256: str,
    raw_volume: NDArray[Any],
    voxel_size_obj: object,
    origin_obj: object,
    threshold_obj: object,
    is_binary_obj: object,
    invert_obj: object,
) -> InspectionScan:
    volume, detected_binary = _validate_numeric_volume(raw_volume)
    voxel_size_mm = _parse_voxel_size_mm(voxel_size_obj)
    origin_mm = _parse_origin_mm(origin_obj)
    explicit_binary = _parse_optional_bool(is_binary_obj, "is_binary")
    is_binary = detected_binary if explicit_binary is None else explicit_binary
    invert_intensity = _parse_optional_bool(invert_obj, "invert_intensity") or False
    threshold = _parse_optional_float(threshold_obj, "threshold")
    if threshold is None:
        threshold = 0.5 if is_binary else _otsu_threshold_256(volume)
    return InspectionScan(
        modality="ct_volume",
        source_path=source_path,
        source_sha256=source_sha256,
        volume=volume,
        voxel_size_mm=voxel_size_mm,
        origin_mm=origin_mm,
        default_threshold=threshold,
        is_binary=is_binary,
        invert_intensity=invert_intensity,
    )


def _read_bounded_bytes(path: Path) -> bytes:
    if not path.exists() or not path.is_file():
        raise AsBuiltError(f"Scan file does not exist: {path}")
    size = path.stat().st_size
    if size > MAX_SCAN_BYTES:
        raise AsBuiltError(
            f"File size {size} bytes exceeds MAX_SCAN_BYTES={MAX_SCAN_BYTES}"
        )
    return path.read_bytes()


def _load_sidecar(
    scan_path: Path, metadata_path: Path | str | None, *, required: bool
) -> dict[str, Any] | None:
    sidecar_path: Path | None
    if metadata_path is not None:
        sidecar_path = Path(metadata_path)
        if not sidecar_path.exists() or not sidecar_path.is_file():
            raise AsBuiltError(f"Metadata sidecar does not exist: {sidecar_path}")
    else:
        candidate = scan_path.with_suffix(".json")
        sidecar_path = candidate if candidate.exists() and candidate.is_file() else None
    if sidecar_path is None:
        if required:
            raise AsBuiltError(
                f"CT scan {scan_path.name} requires a JSON metadata sidecar "
                f"({scan_path.with_suffix('.json').name} or metadata_path=...)"
            )
        return None
    raw = _read_bounded_bytes(sidecar_path)
    try:
        parsed = strict_json_loads(raw)
    except (ContractValidationError, ValueError) as exc:
        raise AsBuiltError(
            f"Invalid metadata sidecar {sidecar_path.name}: {exc}"
        ) from exc
    if not isinstance(parsed, dict):
        raise AsBuiltError(
            f"Metadata sidecar {sidecar_path.name} must be a JSON object"
        )
    return parsed


def _compute_source_sha256(
    raw_bytes: bytes, sidecar: dict[str, Any] | None = None
) -> str:
    hasher = hashlib.sha256()
    hasher.update(raw_bytes)
    if sidecar is not None:
        try:
            canon = canonical_json_bytes(sidecar)
        except (ContractValidationError, ValueError) as exc:
            raise AsBuiltError(f"Cannot canonicalize sidecar metadata: {exc}") from exc
        hasher.update(b"\x00")
        hasher.update(canon)
    return hasher.hexdigest()


def _validate_point_cloud(arr: NDArray[Any], scale: float) -> FloatArray:
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise AsBuiltError(f"Point cloud must have shape (N, 3), got {arr.shape}")
    if arr.dtype.kind not in ("i", "u", "f"):
        raise AsBuiltError(f"Point cloud dtype {arr.dtype} must be numeric")
    pts = np.asarray(arr, dtype=np.float64) * scale
    if not np.all(np.isfinite(pts)):
        raise AsBuiltError("Point cloud contains non-finite coordinates")
    if len(pts) < _MIN_SCAN_POINTS:
        raise AsBuiltError(
            f"Point cloud must contain at least {_MIN_SCAN_POINTS} points, got {len(pts)}"
        )
    return pts


def _load_npz(scan_path: Path, raw_bytes: bytes) -> InspectionScan:
    try:
        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
            uncompressed = sum(info.file_size for info in zf.infolist())
            if uncompressed > _MAX_NPZ_UNCOMPRESSED_BYTES:
                raise AsBuiltError(
                    f"Compressed NPZ expands to {uncompressed} bytes, exceeding safety limit"
                )
    except zipfile.BadZipFile as exc:
        raise AsBuiltError(f"{scan_path.name} is not a valid .npz archive") from exc
    try:
        with np.load(io.BytesIO(raw_bytes), allow_pickle=False) as data:
            if "volume" not in data.files:
                raise AsBuiltError(f"{scan_path.name} missing required key 'volume'")
            if "voxel_size_mm" not in data.files:
                raise AsBuiltError(
                    f"{scan_path.name} missing required key 'voxel_size_mm'"
                )
            raw_vol = data["volume"]
            voxel_size = data["voxel_size_mm"]
            origin = data["origin_mm"] if "origin_mm" in data.files else None
            threshold = data["threshold"] if "threshold" in data.files else None
            is_binary = data["is_binary"] if "is_binary" in data.files else None
            invert = (
                data["invert_intensity"] if "invert_intensity" in data.files else None
            )
    except (ValueError, OSError, EOFError) as exc:
        raise AsBuiltError(f"Failed to read {scan_path.name}: {exc}") from exc
    return _build_ct_scan(
        source_path=str(scan_path),
        source_sha256=_compute_source_sha256(raw_bytes),
        raw_volume=raw_vol,
        voxel_size_obj=voxel_size,
        origin_obj=origin,
        threshold_obj=threshold,
        is_binary_obj=is_binary,
        invert_obj=invert,
    )


def _load_npy(
    scan_path: Path,
    raw_bytes: bytes,
    *,
    modality: Literal["auto", "ct_volume", "stl_surface", "point_cloud"],
    metadata_path: Path | str | None,
    length_scale: float,
) -> InspectionScan:
    if modality == "stl_surface":
        raise AsBuiltError("STL modality is incompatible with .npy files")
    try:
        arr = np.load(io.BytesIO(raw_bytes), allow_pickle=False)
    except (ValueError, OSError, EOFError) as exc:
        raise AsBuiltError(f"Failed to read {scan_path.name}: {exc}") from exc
    if not isinstance(arr, np.ndarray):
        raise AsBuiltError(f"{scan_path.name} did not contain a numpy array")

    if modality == "point_cloud":
        pts = _validate_point_cloud(arr, length_scale)
        return InspectionScan(
            modality="point_cloud",
            source_path=str(scan_path),
            source_sha256=_compute_source_sha256(raw_bytes),
            points_mm=pts,
        )

    sidecar = _load_sidecar(
        scan_path, metadata_path, required=(modality == "ct_volume" or arr.ndim == 3)
    )
    if modality == "auto" and arr.ndim == 2 and arr.shape[1] == 3:
        if sidecar is not None and "voxel_size_mm" in sidecar:
            raise AsBuiltError(
                f"{scan_path.name} is 2D with shape {arr.shape}, cannot load as CT volume"
            )
        pts = _validate_point_cloud(arr, length_scale)
        return InspectionScan(
            modality="point_cloud",
            source_path=str(scan_path),
            source_sha256=_compute_source_sha256(raw_bytes, sidecar),
            points_mm=pts,
        )

    if arr.ndim != 3:
        raise AsBuiltError(
            f"Expected 3D CT volume or (N, 3) point cloud in {scan_path.name}, got shape {arr.shape}"
        )
    assert sidecar is not None
    if "voxel_size_mm" not in sidecar:
        raise AsBuiltError(
            f"CT sidecar for {scan_path.name} missing required 'voxel_size_mm'"
        )
    return _build_ct_scan(
        source_path=str(scan_path),
        source_sha256=_compute_source_sha256(raw_bytes, sidecar),
        raw_volume=arr,
        voxel_size_obj=sidecar["voxel_size_mm"],
        origin_obj=sidecar.get("origin_mm"),
        threshold_obj=sidecar.get("threshold"),
        is_binary_obj=sidecar.get("is_binary"),
        invert_obj=sidecar.get("invert_intensity"),
    )


def _load_raw_ct(
    scan_path: Path, raw_bytes: bytes, *, metadata_path: Path | str | None
) -> InspectionScan:
    sidecar = _load_sidecar(scan_path, metadata_path, required=True)
    assert sidecar is not None
    for key in ("shape", "dtype", "voxel_size_mm"):
        if key not in sidecar:
            raise AsBuiltError(f"RAW CT sidecar missing required key {key!r}")
    shape = _parse_shape3(sidecar["shape"])
    dtype_str = sidecar["dtype"]
    match = (
        _ALLOWED_RAW_DTYPE_RE.match(dtype_str) if isinstance(dtype_str, str) else None
    )
    if match is None:
        raise AsBuiltError(
            f"Unsupported RAW dtype {dtype_str!r}; allowed scalar dtypes are "
            "uint8, uint16, int16, float32, float64 (with optional '<' or '>')"
        )
    dtype = np.dtype(f"{match.group(1)}{_RAW_DTYPE_CODES[match.group(2)]}")
    expected_bytes = math.prod(shape) * dtype.itemsize
    if len(raw_bytes) != expected_bytes:
        raise AsBuiltError(
            f"RAW file byte size {len(raw_bytes)} does not match expected "
            f"{expected_bytes} bytes for shape={shape}, dtype={dtype_str}"
        )
    arr = np.frombuffer(raw_bytes, dtype=dtype).reshape(shape)
    return _build_ct_scan(
        source_path=str(scan_path),
        source_sha256=_compute_source_sha256(raw_bytes, sidecar),
        raw_volume=arr,
        voxel_size_obj=sidecar["voxel_size_mm"],
        origin_obj=sidecar.get("origin_mm"),
        threshold_obj=sidecar.get("threshold"),
        is_binary_obj=sidecar.get("is_binary"),
        invert_obj=sidecar.get("invert_intensity"),
    )


def _load_csv_points(
    scan_path: Path, raw_bytes: bytes, *, length_scale: float
) -> InspectionScan:
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise AsBuiltError(f"{scan_path.name} is not valid UTF-8") from exc
    reader = csv.DictReader(io.StringIO(text))
    if reader.fieldnames is None:
        raise AsBuiltError(f"{scan_path.name} is missing a CSV header row")
    cleaned_headers = [h.strip() for h in reader.fieldnames]
    if len(cleaned_headers) != len(set(cleaned_headers)):
        raise AsBuiltError(f"{scan_path.name} contains duplicate CSV headers")
    header_map = dict(zip(cleaned_headers, reader.fieldnames, strict=True))
    if {"x_mm", "y_mm", "z_mm"}.issubset(header_map):
        cols = (header_map["x_mm"], header_map["y_mm"], header_map["z_mm"])
        scale = 1.0
    elif {"x", "y", "z"}.issubset(header_map):
        cols = (header_map["x"], header_map["y"], header_map["z"])
        scale = length_scale
    else:
        raise AsBuiltError(
            f"{scan_path.name} must contain headers (x,y,z) or (x_mm,y_mm,z_mm)"
        )
    rows: list[tuple[float, float, float]] = []
    for row_idx, row in enumerate(reader, start=2):
        try:
            vals = (
                float(str(row[cols[0]]).strip()),
                float(str(row[cols[1]]).strip()),
                float(str(row[cols[2]]).strip()),
            )
        except (TypeError, ValueError, KeyError) as exc:
            raise AsBuiltError(
                f"Invalid numeric coordinate at line {row_idx} of {scan_path.name}"
            ) from exc
        if not all(math.isfinite(v) for v in vals):
            raise AsBuiltError(
                f"Non-finite coordinate at line {row_idx} of {scan_path.name}"
            )
        rows.append(vals)
    pts = _validate_point_cloud(np.asarray(rows, dtype=np.float64), scale)
    return InspectionScan(
        modality="point_cloud",
        source_path=str(scan_path),
        source_sha256=_compute_source_sha256(raw_bytes),
        points_mm=pts,
    )


def load_inspection_scan(
    path: Path | str,
    *,
    modality: Literal["auto", "ct_volume", "stl_surface", "point_cloud"] = "auto",
    metadata_path: Path | str | None = None,
    unit: Unit = Unit.MM,
) -> InspectionScan:
    """Load and validate an inspection scan (CT volume, STL skin, or point cloud)."""
    if modality not in ("auto", "ct_volume", "stl_surface", "point_cloud"):
        raise AsBuiltError(f"Unsupported modality: {modality!r}")
    if unit not in _LENGTH_TO_MM:
        raise AsBuiltError(f"unit must be a length unit (mm, cm, m), got {unit!r}")
    length_scale = _LENGTH_TO_MM[unit]
    scan_path = Path(path)
    raw_bytes = _read_bounded_bytes(scan_path)
    suffix = scan_path.suffix.lower()

    if suffix == ".npz":
        if modality not in ("auto", "ct_volume"):
            raise AsBuiltError(f"Modality {modality!r} is incompatible with .npz")
        return _load_npz(scan_path, raw_bytes)
    if suffix == ".npy":
        return _load_npy(
            scan_path,
            raw_bytes,
            modality=modality,
            metadata_path=metadata_path,
            length_scale=length_scale,
        )
    if suffix == ".raw":
        if modality not in ("auto", "ct_volume"):
            raise AsBuiltError(f"Modality {modality!r} is incompatible with .raw")
        return _load_raw_ct(scan_path, raw_bytes, metadata_path=metadata_path)
    if suffix == ".stl":
        if modality not in ("auto", "stl_surface"):
            raise AsBuiltError(f"Modality {modality!r} is incompatible with .stl")
        try:
            skin = read_stl(scan_path, unit=unit)
        except (CadImportError, ValueError, OSError) as exc:
            raise AsBuiltError(f"Failed to read STL {scan_path.name}: {exc}") from exc
        return InspectionScan(
            modality="stl_surface",
            source_path=str(scan_path),
            source_sha256=_compute_source_sha256(raw_bytes),
            skin=skin,
        )
    if suffix == ".csv":
        if modality not in ("auto", "point_cloud"):
            raise AsBuiltError(f"Modality {modality!r} is incompatible with .csv")
        return _load_csv_points(scan_path, raw_bytes, length_scale=length_scale)
    raise AsBuiltError(
        f"Unsupported scan file extension {suffix!r}; expected .npz, .npy, .raw, .stl, or .csv"
    )


# -- Thresholding and sweep masks -------------------------------------------


def ct_solid_mask_for_threshold(
    scan: InspectionScan, threshold: float | None = None
) -> tuple[BoolArray, float]:
    """Segment a CT scan into a boolean solid mask at ``threshold``."""
    if scan.modality != "ct_volume" or scan.volume is None:
        raise AsBuiltError("ct_solid_mask_for_threshold requires a CT volume scan")
    if threshold is None:
        if scan.default_threshold is not None:
            t_used = float(scan.default_threshold)
        elif scan.is_binary:
            t_used = 0.5
        else:
            t_used = _otsu_threshold_256(scan.volume)
    else:
        t_used = _as_finite_float(threshold, "threshold")
    mask = scan.volume <= t_used if scan.invert_intensity else scan.volume >= t_used
    return np.asarray(mask, dtype=np.bool_), t_used


def ct_sweep_solid_masks(
    scan: InspectionScan,
    *,
    threshold: float | None = None,
    threshold_delta: float | None = None,
    thresholds: tuple[float, float, float] | None = None,
    binary_morph_sensitivity: bool = True,
) -> tuple[str, list[tuple[str, float, BoolArray]]]:
    """Build deterministic threshold- or morphology-sweep solid masks for a CT scan."""
    if scan.modality != "ct_volume" or scan.volume is None:
        raise AsBuiltError("ct_sweep_solid_masks requires a CT volume scan")
    if threshold_delta is not None:
        delta_val = _as_finite_float(threshold_delta, "threshold_delta")
        if delta_val < 0.0:
            raise AsBuiltError("threshold_delta must be non-negative")
    else:
        delta_val = None

    if thresholds is not None:
        if len(thresholds) != 3:
            raise AsBuiltError("thresholds must be a 3-tuple (low, nominal, high)")
        t_low = _as_finite_float(thresholds[0], "thresholds[0]")
        t_nom = _as_finite_float(thresholds[1], "thresholds[1]")
        t_high = _as_finite_float(thresholds[2], "thresholds[2]")
        if not (t_low <= t_nom <= t_high):
            raise AsBuiltError("thresholds must satisfy low <= nominal <= high")
        return (
            "intensity_threshold_sweep",
            [
                ("low", t_low, ct_solid_mask_for_threshold(scan, t_low)[0]),
                ("nominal", t_nom, ct_solid_mask_for_threshold(scan, t_nom)[0]),
                ("high", t_high, ct_solid_mask_for_threshold(scan, t_high)[0]),
            ],
        )

    nominal_mask, t_nominal = ct_solid_mask_for_threshold(scan, threshold=threshold)
    if scan.is_binary:
        if binary_morph_sensitivity:
            dilated = np.asarray(
                binary_dilation(nominal_mask, structure=_STRUCT6), dtype=np.bool_
            )
            eroded = np.asarray(
                binary_erosion(nominal_mask, structure=_STRUCT6, border_value=0),
                dtype=np.bool_,
            )
            return (
                "morphological_1voxel",
                [
                    ("dilated_low_porosity", t_nominal, dilated),
                    ("nominal", t_nominal, nominal_mask),
                    ("eroded_high_porosity", t_nominal, eroded),
                ],
            )
        return ("none", [("nominal", t_nominal, nominal_mask)])

    if delta_val is None:
        p5, p95 = np.percentile(scan.volume, [5.0, 95.0])
        delta_val = 0.05 * float(p95 - p5)
    if delta_val > 0.0:
        t_low = t_nominal - delta_val
        t_high = t_nominal + delta_val
        return (
            "intensity_threshold_sweep",
            [
                ("low", t_low, ct_solid_mask_for_threshold(scan, t_low)[0]),
                ("nominal", t_nominal, nominal_mask),
                ("high", t_high, ct_solid_mask_for_threshold(scan, t_high)[0]),
            ],
        )
    return ("none", [("nominal", t_nominal, nominal_mask)])


# -- Exact point-to-triangle surface geometry -------------------------------


def _nearest_on_triangles(
    points: FloatArray, corners: FloatArray
) -> tuple[FloatArray, IntArray, FloatArray]:
    """Compute exact closest point, feature code, and distance on flat triangles.

    Feature codes: ``0`` face interior, ``3..5`` edge ``k -> (k+1)%3``, ``6..8`` vertex ``k``.
    """
    a = corners[:, 0]
    e1 = corners[:, 1] - a
    e2 = corners[:, 2] - a
    d = points - a
    m11 = np.einsum("ni,ni->n", e1, e1)
    m12 = np.einsum("ni,ni->n", e1, e2)
    m22 = np.einsum("ni,ni->n", e2, e2)
    r1 = np.einsum("ni,ni->n", d, e1)
    r2 = np.einsum("ni,ni->n", d, e2)
    det = m11 * m22 - m12 * m12
    safe_det = np.where(det > 1.0e-24, det, 1.0)
    s1 = np.where(det > 1.0e-24, (m22 * r1 - m12 * r2) / safe_det, -1.0)
    s2 = np.where(det > 1.0e-24, (m11 * r2 - m12 * r1) / safe_det, -1.0)
    shares = np.stack((1.0 - s1 - s2, s1, s2), axis=1)
    feature = np.zeros(len(points), dtype=np.int64)
    out = np.nonzero((det <= 1.0e-24) | np.any(shares < 0.0, axis=1))[0]
    if out.size:
        start = corners[out]
        side = np.roll(start, -1, axis=1) - start
        denom = np.einsum("nki,nki->nk", side, side)
        to = points[out, None] - start
        along = np.where(
            denom > 1.0e-24,
            np.einsum("nki,nki->nk", to, side) / np.maximum(denom, 1.0e-24),
            0.0,
        )
        along = np.clip(along, 0.0, 1.0)
        gone = np.linalg.norm(to - along[..., None] * side, axis=2)
        k = np.argmin(gone, axis=1)
        rows = np.arange(len(out))
        t = along[rows, k]
        there = np.zeros((len(out), 3), dtype=np.float64)
        there[rows, k] = 1.0 - t
        there[rows, (k + 1) % 3] = t
        shares[out] = there
        feature[out] = np.where(
            t <= 0.0, 6 + k, np.where(t >= 1.0, 6 + (k + 1) % 3, 3 + k)
        )
    closest = np.einsum("na,nai->ni", shares, corners)
    dist = np.linalg.norm(points - closest, axis=1)
    return closest, feature, np.asarray(dist, dtype=np.float64)


class _NominalSurfaceQuery:
    """Exact signed distance and nearest-triangle query on a nominal mesh skin."""

    def __init__(self, mesh: CanonicalMesh3D) -> None:
        skin = Skin3D.of_mesh(mesh)
        self.skin = skin
        all_corners = skin.vertices[skin.triangles]
        sides_all = np.roll(all_corners, -1, axis=1) - all_corners
        cross_all = np.cross(sides_all[:, 0], sides_all[:, 1])
        norms_all = np.linalg.norm(cross_all, axis=1)
        keep = norms_all > 1.0e-18
        if not np.any(keep):
            raise AsBuiltError("Nominal mesh has no non-degenerate surface triangles")
        self.orig_tri_indices = np.nonzero(keep)[0].astype(np.int64)
        self.triangles = skin.triangles[keep]
        self.corners = all_corners[keep]
        self.face_normals = cross_all[keep] / norms_all[keep, None]
        self.centroids = self.corners.mean(axis=1)
        self.radii = np.linalg.norm(
            self.corners - self.centroids[:, None, :], axis=2
        ).max(axis=1)
        self._centroid_tree = cKDTree(self.centroids)

        # Radius-bucketed trees guarantee exact nearest-triangle discovery.
        min_r = max(float(np.min(self.radii)), 1.0e-12)
        bucket_ids = np.floor(np.log2(np.maximum(self.radii, min_r) / min_r)).astype(
            np.int64
        )
        self._buckets: list[tuple[IntArray, float, Any]] = []
        for bid in np.unique(bucket_ids):
            members = np.nonzero(bucket_ids == bid)[0].astype(np.int64)
            self._buckets.append(
                (
                    members,
                    float(np.max(self.radii[members])),
                    cKDTree(self.centroids[members]),
                )
            )

        # Angle-weighted vertex and edge pseudo-normals for exact polyhedral signing.
        n_tris = len(self.triangles)
        ends = np.stack(
            (self.triangles, np.roll(self.triangles, -1, axis=1)), axis=2
        ).reshape(-1, 2)
        edge_of = np.asarray(
            np.unique(np.sort(ends, axis=1), axis=0, return_inverse=True)[1],
            dtype=np.int64,
        ).reshape(n_tris, 3)
        edge_sum = np.zeros((int(edge_of.max()) + 1, 3), dtype=np.float64)
        for slot in range(3):
            np.add.at(edge_sum, edge_of[:, slot], self.face_normals)
        edge_norm = np.linalg.norm(edge_sum, axis=1, keepdims=True)
        edge_unit = np.divide(
            edge_sum,
            np.maximum(edge_norm, 1.0e-18),
            out=np.zeros_like(edge_sum),
            where=edge_norm > 0.0,
        )
        self._edge_normals = edge_unit[edge_of]

        sides = np.roll(self.corners, -1, axis=1) - self.corners
        side_len = np.linalg.norm(sides, axis=2)
        prev_sides = np.roll(sides, 1, axis=1)
        denom = np.maximum(side_len * np.roll(side_len, 1, axis=1), 1.0e-18)
        cos_ang = -np.sum(sides * prev_sides, axis=2) / denom
        angles = np.arccos(np.clip(cos_ang, -1.0, 1.0))
        vert_sum = np.zeros((len(skin.vertices), 3), dtype=np.float64)
        for slot in range(3):
            np.add.at(
                vert_sum,
                self.triangles[:, slot],
                angles[:, slot, None] * self.face_normals,
            )
        vert_norm = np.linalg.norm(vert_sum, axis=1, keepdims=True)
        vert_unit = np.divide(
            vert_sum,
            np.maximum(vert_norm, 1.0e-18),
            out=np.zeros_like(vert_sum),
            where=vert_norm > 0.0,
        )
        self._vertex_normals = vert_unit[self.triangles]

        self.tag_of_orig_tri: dict[int, str] = {}
        for tag in sorted(mesh.semantic_face_tags):
            for tri_idx in mesh.semantic_face_tags[tag]:
                self.tag_of_orig_tri.setdefault(int(tri_idx), tag)

    def query(
        self, points: FloatArray
    ) -> tuple[FloatArray, FloatArray, FloatArray, IntArray]:
        """Return ``(closest, signed_dist, unsigned_dist, orig_tri_index)`` for points."""
        n_pts = len(points)
        if n_pts == 0:
            empty3 = np.zeros((0, 3), dtype=np.float64)
            empty1 = np.zeros(0, dtype=np.float64)
            return empty3, empty1, empty1, np.zeros(0, dtype=np.int64)

        out_closest = np.empty((n_pts, 3), dtype=np.float64)
        out_signed = np.empty(n_pts, dtype=np.float64)
        out_dist = np.empty(n_pts, dtype=np.float64)
        out_tri = np.empty(n_pts, dtype=np.int64)

        k_init = min(32, len(self.corners))
        chunk_size = 512
        for start in range(0, n_pts, chunk_size):
            end = min(start + chunk_size, n_pts)
            pts = points[start:end]
            m = len(pts)

            # Tight upper bound via k nearest triangle centroids.
            _, init_idx = self._centroid_tree.query(pts, k=k_init)
            init_idx_2d = np.asarray(init_idx, dtype=np.int64).reshape(m, k_init)
            init_closest, init_feat, init_dist = _nearest_on_triangles(
                np.repeat(pts, k_init, axis=0),
                self.corners[init_idx_2d.reshape(-1)],
            )
            init_dist_2d = init_dist.reshape(m, k_init)
            best_k = np.argmin(init_dist_2d, axis=1)
            rows = np.arange(m)
            flat_best = rows * k_init + best_k
            upper = init_dist_2d[rows, best_k]
            best_tri = init_idx_2d[rows, best_k]
            best_closest = init_closest[flat_best]
            best_feat = init_feat[flat_best]

            # Exact verification over every radius bucket.
            pair_pts: list[IntArray] = []
            pair_tris: list[IntArray] = []
            for members, max_r, tree in self._buckets:
                near = tree.query_ball_point(pts, upper + max_r + 1.0e-12)
                counts = np.fromiter(
                    (len(items) for items in near), dtype=np.int64, count=m
                )
                total = int(counts.sum())
                if total == 0:
                    continue
                pair_pts.append(np.repeat(rows, counts))
                pair_tris.append(
                    members[
                        np.fromiter(
                            (i for items in near for i in items),
                            dtype=np.int64,
                            count=total,
                        )
                    ]
                )
            if pair_pts:
                p_idx = np.concatenate(pair_pts)
                t_idx = np.concatenate(pair_tris)
                cand_closest, cand_feat, cand_dist = _nearest_on_triangles(
                    pts[p_idx], self.corners[t_idx]
                )
                order = np.lexsort((cand_dist, p_idx))
                first = np.ones(len(order), dtype=bool)
                first[1:] = p_idx[order][1:] != p_idx[order][:-1]
                winners = order[first]
                wp = p_idx[winners]
                better = cand_dist[winners] < upper[wp]
                wp_b = wp[better]
                w_b = winners[better]
                upper[wp_b] = cand_dist[w_b]
                best_tri[wp_b] = t_idx[w_b]
                best_closest[wp_b] = cand_closest[w_b]
                best_feat[wp_b] = cand_feat[w_b]

            normals = self.face_normals[best_tri].copy()
            on_edge = (best_feat >= 3) & (best_feat < 6)
            if np.any(on_edge):
                cand_edge = self._edge_normals[
                    best_tri[on_edge], best_feat[on_edge] - 3
                ]
                valid_edge = np.linalg.norm(cand_edge, axis=1) > 0.0
                edge_rows = np.nonzero(on_edge)[0][valid_edge]
                normals[edge_rows] = cand_edge[valid_edge]
            on_corner = best_feat >= 6
            if np.any(on_corner):
                cand_corner = self._vertex_normals[
                    best_tri[on_corner], best_feat[on_corner] - 6
                ]
                valid_corner = np.linalg.norm(cand_corner, axis=1) > 0.0
                corner_rows = np.nonzero(on_corner)[0][valid_corner]
                normals[corner_rows] = cand_corner[valid_corner]
            dots = np.einsum("ni,ni->n", pts - best_closest, normals)
            signed = np.where(upper > 0.0, np.where(dots < 0.0, -upper, upper), 0.0)

            out_closest[start:end] = best_closest
            out_signed[start:end] = signed
            out_dist[start:end] = upper
            out_tri[start:end] = self.orig_tri_indices[best_tri]

        return out_closest, out_signed, out_dist, out_tri


# -- Rigid registration and surface deviations ------------------------------


def _deterministic_subsample(points: FloatArray, limit: int) -> FloatArray:
    if len(points) <= limit:
        return points
    idx = np.linspace(0, len(points) - 1, limit, dtype=np.int64)
    return np.asarray(points[idx], dtype=np.float64)


def _exterior_air_mask(solid: BoolArray) -> BoolArray:
    """Return boolean mask of air voxels connected to the volume exterior (6-conn)."""
    padded_air = ~np.pad(solid, 1, mode="constant", constant_values=False)
    air_labels, n_air = label(padded_air, structure=_STRUCT6)
    border_labels = np.unique(
        np.concatenate(
            (
                air_labels[0, :, :].ravel(),
                air_labels[-1, :, :].ravel(),
                air_labels[:, 0, :].ravel(),
                air_labels[:, -1, :].ravel(),
                air_labels[:, :, 0].ravel(),
                air_labels[:, :, -1].ravel(),
            )
        )
    )
    is_exterior = np.zeros(n_air + 1, dtype=np.bool_)
    is_exterior[border_labels] = True
    is_exterior[0] = False
    return np.asarray(is_exterior[air_labels[1:-1, 1:-1, 1:-1]], dtype=np.bool_)


def _extract_scan_surface_points(
    scan: InspectionScan, *, threshold: float | None
) -> FloatArray:
    if scan.modality == "ct_volume":
        if scan.volume is None or scan.voxel_size_mm is None or scan.origin_mm is None:
            raise AsBuiltError("CT scan is missing volume, voxel_size_mm, or origin_mm")
        solid, _ = ct_solid_mask_for_threshold(scan, threshold=threshold)
        if not np.any(solid):
            return np.zeros((0, 3), dtype=np.float64)
        # Use only exterior-air-adjacent boundary voxels so closed internal pores
        # do not corrupt registration or outer surface deviation statistics.
        exterior_air = _exterior_air_mask(solid)
        padded_ext = np.pad(exterior_air, 1, mode="constant", constant_values=True)
        touches_exterior = (
            padded_ext[:-2, 1:-1, 1:-1]
            | padded_ext[2:, 1:-1, 1:-1]
            | padded_ext[1:-1, :-2, 1:-1]
            | padded_ext[1:-1, 2:, 1:-1]
            | padded_ext[1:-1, 1:-1, :-2]
            | padded_ext[1:-1, 1:-1, 2:]
        )
        boundary = solid & touches_exterior
        idx = np.argwhere(boundary).astype(np.float64)
        origin = np.asarray(scan.origin_mm, dtype=np.float64)
        voxel_size = np.asarray(scan.voxel_size_mm, dtype=np.float64)
        return np.asarray(origin + (idx + 0.5) * voxel_size, dtype=np.float64)
    if scan.modality == "stl_surface":
        if scan.skin is None:
            raise AsBuiltError("STL scan is missing skin geometry")
        return np.vstack((scan.skin.vertices, scan.skin.middles)).astype(np.float64)
    if scan.points_mm is None:
        raise AsBuiltError("Point-cloud scan is missing points_mm")
    return np.asarray(scan.points_mm, dtype=np.float64)


def _principal_axes(points: FloatArray) -> FloatArray:
    centered = points - points.mean(axis=0)
    cov = (centered.T @ centered) / max(len(points), 1)
    _, vecs = np.linalg.eigh(cov)
    # Sort descending by eigenvalue (eigh returns ascending).
    axes = np.asarray(vecs[:, ::-1], dtype=np.float64)
    if float(np.linalg.det(axes)) < 0.0:
        axes[:, 2] *= -1.0
    return axes


def _validate_rotation_matrix(rot: NDArray[Any]) -> FloatArray:
    arr = np.asarray(rot, dtype=np.float64)
    if arr.shape != (3, 3) or not np.all(np.isfinite(arr)):
        raise AsBuiltError("initial_rotation must be a finite (3, 3) matrix")
    if not np.allclose(arr.T @ arr, np.eye(3), atol=1.0e-3):
        raise AsBuiltError("initial_rotation must be orthogonal (R^T R == I)")
    det = float(np.linalg.det(arr))
    if abs(det - 1.0) > 1.0e-3:
        raise AsBuiltError(
            f"initial_rotation must be a proper rotation with det=+1, got det={det:.6f}"
        )
    return arr


def _validate_translation(vec: NDArray[Any]) -> FloatArray:
    arr = np.asarray(vec, dtype=np.float64)
    if arr.shape != (3,) or not np.all(np.isfinite(arr)):
        raise AsBuiltError("initial_translation_mm must be a finite length-3 vector")
    return arr


def _trimmed_rms(distances: FloatArray, trim_quantile: float) -> float:
    k_keep = max(1, int(math.floor(trim_quantile * len(distances))))
    k_keep = min(k_keep, len(distances))
    kept = np.sort(distances, kind="stable")[:k_keep]
    return float(math.sqrt(float(np.mean(kept * kept))))


def _nominal_surface_frame(
    surface_query: _NominalSurfaceQuery,
) -> tuple[FloatArray, FloatArray]:
    """Exact area-weighted centroid and principal axes of the triangulated surface."""
    corners = surface_query.corners
    areas = surface_query.skin.areas[surface_query.orig_tri_indices]
    area_sum = max(float(np.sum(areas)), 1.0e-30)
    tri_sums = corners.sum(axis=1)  # p0 + p1 + p2
    centroid = np.sum((tri_sums / 3.0) * (areas[:, None] / area_sum), axis=0)
    c = corners - centroid[None, None, :]
    s = c.sum(axis=1)
    # Exact second-moment integral: int_T x x^T dA = (A/12)(sum_i p_i p_i^T + s s^T).
    w = areas / (12.0 * area_sum)
    cov = np.einsum("t,tki,tkj->ij", w, c, c) + np.einsum("t,ti,tj->ij", w, s, s)
    _, vecs = np.linalg.eigh(cov)
    axes = np.asarray(vecs[:, ::-1], dtype=np.float64)
    if float(np.linalg.det(axes)) < 0.0:
        axes[:, 2] *= -1.0
    return centroid, axes


def _coarse_alignment(
    scan_pts: FloatArray,
    nom_pts: FloatArray,
    surface_query: _NominalSurfaceQuery,
    *,
    trim_quantile: float,
) -> tuple[FloatArray, FloatArray]:
    scan_centroid = scan_pts.mean(axis=0)
    # Exact surface integral centroid and principal axes avoid triangulation skew.
    nom_centroid, nom_axes = _nominal_surface_frame(surface_query)
    scan_axes = _principal_axes(scan_pts)
    scan_tree = cKDTree(scan_pts)

    candidates: list[tuple[bool, FloatArray, FloatArray]] = [
        (True, np.eye(3, dtype=np.float64), nom_centroid - scan_centroid)
    ]
    for sx, sy, sz in _PROPER_SIGN_FLIPS:
        r_cand = nom_axes @ np.diag([sx, sy, sz]) @ scan_axes.T
        if float(np.linalg.det(r_cand)) < 0.0:
            continue
        t_cand = nom_centroid - r_cand @ scan_centroid
        candidates.append((False, r_cand, t_cand))

    best_score = float("inf")
    identity_score = float("inf")
    best_r = candidates[0][1]
    best_t = candidates[0][2]
    for is_identity, r_cand, t_cand in candidates:
        pts_cad = (r_cand @ scan_pts.T).T + t_cand
        _, _, d_sn, _ = surface_query.query(pts_cad)
        nom_in_scan = (r_cand.T @ (nom_pts - t_cand).T).T
        d_ns = np.asarray(scan_tree.query(nom_in_scan)[0], dtype=np.float64)
        rms_sn = _trimmed_rms(d_sn, trim_quantile)
        rms_ns = _trimmed_rms(d_ns, trim_quantile)
        score = math.sqrt(0.5 * (rms_sn * rms_sn + rms_ns * rms_ns))
        if is_identity:
            identity_score = score
            best_score = score
            best_r = r_cand
            best_t = t_cand
        elif score < best_score:
            best_score = score
            best_r = r_cand
            best_t = t_cand

    # Prefer identity on near-ties so aligned symmetric parts never flip 180 deg.
    if identity_score <= best_score + 1.0e-6:
        return candidates[0][1], candidates[0][2]
    return best_r, best_t


def _mat3_tuple(mat: FloatArray) -> Mat3:
    return (
        (float(mat[0, 0]), float(mat[0, 1]), float(mat[0, 2])),
        (float(mat[1, 0]), float(mat[1, 1]), float(mat[1, 2])),
        (float(mat[2, 0]), float(mat[2, 1]), float(mat[2, 2])),
    )


def _vec3_tuple(vec: FloatArray) -> Vec3:
    return (float(vec[0]), float(vec[1]), float(vec[2]))


def _empty_refused_registration(
    modality: ScanModality, mesh: CanonicalMesh3D, reason: str
) -> RegistrationResult:
    empty_faces = {
        tag: FaceDeviationSummary(
            face_tag=tag,
            sample_count=0,
            mean_signed_mm=0.0,
            p95_abs_mm=0.0,
            max_underbuild_mm=0.0,
            max_overbuild_mm=0.0,
            coverage_fraction=0.0,
        )
        for tag in sorted(mesh.semantic_face_tags)
    }
    return RegistrationResult(
        status="REFUSED",
        modality=modality,
        rotation_matrix=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        translation_mm=(0.0, 0.0, 0.0),
        rms_deviation_mm=0.0,
        mean_signed_deviation_mm=0.0,
        p95_abs_deviation_mm=0.0,
        max_abs_deviation_mm=0.0,
        max_underbuild_mm=0.0,
        max_overbuild_mm=0.0,
        surface_coverage_fraction=0.0,
        face_deviations=empty_faces,
        refusal_reasons=(reason,),
        icp_iterations=0,
    )


def register_scan_to_nominal(
    mesh: CanonicalMesh3D,
    scan: InspectionScan,
    *,
    threshold: float | None = None,
    initial_rotation: FloatArray | None = None,
    initial_translation_mm: FloatArray | None = None,
    max_registration_rms_mm: float | None = None,
    min_surface_coverage: float = 0.50,
    coverage_radius_mm: float | None = None,
    max_icp_points: int = 4096,
    max_icp_iters: int = 40,
    icp_tol_mm: float = 1.0e-4,
    trim_quantile: float = 0.90,
) -> RegistrationResult:
    """Align an inspection scan to a nominal mesh via trimmed Kabsch SVD ICP."""
    if max_icp_points < _MIN_SCAN_POINTS:
        raise AsBuiltError(f"max_icp_points must be >= {_MIN_SCAN_POINTS}")
    if max_icp_iters < 1:
        raise AsBuiltError("max_icp_iters must be >= 1")
    if not (math.isfinite(icp_tol_mm) and icp_tol_mm >= 0.0):
        raise AsBuiltError("icp_tol_mm must be finite and non-negative")
    if not (math.isfinite(trim_quantile) and 0.0 < trim_quantile <= 1.0):
        raise AsBuiltError("trim_quantile must lie in (0, 1]")
    if not (math.isfinite(min_surface_coverage) and 0.0 <= min_surface_coverage <= 1.0):
        raise AsBuiltError("min_surface_coverage must lie in [0, 1]")
    if max_registration_rms_mm is not None:
        max_rms = _as_finite_float(max_registration_rms_mm, "max_registration_rms_mm")
        if max_rms < 0.0:
            raise AsBuiltError("max_registration_rms_mm must be non-negative")
    else:
        max_rms = None
    if coverage_radius_mm is not None:
        cov_radius = _as_finite_float(coverage_radius_mm, "coverage_radius_mm")
        if cov_radius <= 0.0:
            raise AsBuiltError("coverage_radius_mm must be strictly positive")
    else:
        cov_radius = None

    surface_query = _NominalSurfaceQuery(mesh)
    nom_skin = surface_query.skin
    nom_diag = float(nom_skin.diagonal_mm)
    if max_rms is None:
        max_rms = max(1.0, 0.05 * nom_diag)
    if cov_radius is None:
        cov_radius = max(1.5, 0.08 * nom_diag)

    full_scan_pts = _extract_scan_surface_points(scan, threshold=threshold)
    if len(full_scan_pts) < _MIN_SCAN_POINTS:
        return _empty_refused_registration(
            scan.modality,
            mesh,
            f"Scan yielded only {len(full_scan_pts)} surface points (minimum {_MIN_SCAN_POINTS}).",
        )

    scan_pts = _deterministic_subsample(full_scan_pts, max_icp_points)
    eval_scan_pts = _deterministic_subsample(
        full_scan_pts, max(max_icp_points, _MAX_EVAL_SCAN_POINTS)
    )
    nom_pts = np.vstack((nom_skin.vertices, nom_skin.middles)).astype(np.float64)

    if initial_rotation is not None:
        rot = _validate_rotation_matrix(initial_rotation)
        if initial_translation_mm is not None:
            trans = _validate_translation(initial_translation_mm)
        else:
            trans = nom_pts.mean(axis=0) - rot @ scan_pts.mean(axis=0)
    else:
        if initial_translation_mm is not None:
            rot = np.eye(3, dtype=np.float64)
            trans = _validate_translation(initial_translation_mm)
        else:
            rot, trans = _coarse_alignment(
                scan_pts, nom_pts, surface_query, trim_quantile=trim_quantile
            )

    icp_iters_done = 0
    k_keep = min(
        len(scan_pts),
        max(_MIN_SCAN_POINTS, int(math.floor(trim_quantile * len(scan_pts)))),
    )
    for iteration in range(1, max_icp_iters + 1):
        icp_iters_done = iteration
        pts_cad = (rot @ scan_pts.T).T + trans
        closest, _, dist, _ = surface_query.query(pts_cad)
        inliers = np.argsort(dist, kind="stable")[:k_keep]
        p = scan_pts[inliers]
        q = closest[inliers]
        p_mean = p.mean(axis=0)
        q_mean = q.mean(axis=0)
        h = (p - p_mean).T @ (q - q_mean)
        u, _, vt = np.linalg.svd(h)
        if float(np.linalg.det(u @ vt)) < 0.0:
            u[:, -1] *= -1.0
        rot_new = vt.T @ u.T
        trans_new = q_mean - rot_new @ p_mean
        step = float(
            np.max(
                np.linalg.norm(
                    ((rot_new - rot) @ scan_pts.T).T + (trans_new - trans), axis=1
                )
            )
        )
        rot = rot_new
        trans = trans_new
        if step < icp_tol_mm:
            break

    # Evaluate exact signed deviations on all ICP-sampled scan points (including outliers).
    pts_eval_cad = (rot @ scan_pts.T).T + trans
    _, signed_devs, abs_devs, nearest_tris = surface_query.query(pts_eval_cad)
    rms_dev = float(math.sqrt(float(np.mean(abs_devs * abs_devs))))
    mean_signed = float(np.mean(signed_devs))
    p95_abs = float(np.percentile(abs_devs, 95.0))
    max_abs = float(np.max(abs_devs))
    max_overbuild = float(max(0.0, float(np.max(signed_devs))))
    max_underbuild = float(max(0.0, -float(np.min(signed_devs))))

    # Nominal surface coverage against the aligned scan surface.
    dense_scan_cad = (rot @ eval_scan_pts.T).T + trans
    scan_tree_cad = cKDTree(dense_scan_cad)
    nom_dists = np.asarray(scan_tree_cad.query(nom_pts)[0], dtype=np.float64)
    covered_nom = nom_dists <= cov_radius
    surface_coverage = float(np.mean(covered_nom))

    n_verts = len(nom_skin.vertices)
    tri_covered = covered_nom[n_verts:]
    face_deviations: dict[str, FaceDeviationSummary] = {}
    for tag in sorted(mesh.semantic_face_tags):
        tag_tris = np.asarray(mesh.semantic_face_tags[tag], dtype=np.int64)
        if len(tag_tris) == 0:
            face_deviations[tag] = FaceDeviationSummary(
                face_tag=tag,
                sample_count=0,
                mean_signed_mm=0.0,
                p95_abs_mm=0.0,
                max_underbuild_mm=0.0,
                max_overbuild_mm=0.0,
                coverage_fraction=0.0,
            )
            continue
        face_cov = float(np.mean(tri_covered[tag_tris]))
        on_face = np.isin(nearest_tris, tag_tris)
        if not np.any(on_face):
            face_deviations[tag] = FaceDeviationSummary(
                face_tag=tag,
                sample_count=0,
                mean_signed_mm=0.0,
                p95_abs_mm=0.0,
                max_underbuild_mm=0.0,
                max_overbuild_mm=0.0,
                coverage_fraction=face_cov,
            )
            continue
        fs = signed_devs[on_face]
        fa = abs_devs[on_face]
        face_deviations[tag] = FaceDeviationSummary(
            face_tag=tag,
            sample_count=int(len(fs)),
            mean_signed_mm=float(np.mean(fs)),
            p95_abs_mm=float(np.percentile(fa, 95.0)),
            max_underbuild_mm=float(max(0.0, -float(np.min(fs)))),
            max_overbuild_mm=float(max(0.0, float(np.max(fs)))),
            coverage_fraction=face_cov,
        )

    reasons: list[str] = []
    if rms_dev > max_rms:
        reasons.append(
            f"Registration RMS deviation {rms_dev:.4f} mm exceeds limit {max_rms:.4f} mm."
        )
    if surface_coverage < min_surface_coverage:
        reasons.append(
            f"Surface coverage {surface_coverage:.3f} is below minimum {min_surface_coverage:.3f}."
        )
    status: RegistrationStatus = "REFUSED" if reasons else "REGISTERED"

    return RegistrationResult(
        status=status,
        modality=scan.modality,
        rotation_matrix=_mat3_tuple(rot),
        translation_mm=_vec3_tuple(trans),
        rms_deviation_mm=rms_dev,
        mean_signed_deviation_mm=mean_signed,
        p95_abs_deviation_mm=p95_abs,
        max_abs_deviation_mm=max_abs,
        max_underbuild_mm=max_underbuild,
        max_overbuild_mm=max_overbuild,
        surface_coverage_fraction=surface_coverage,
        face_deviations=face_deviations,
        refusal_reasons=tuple(reasons),
        icp_iterations=icp_iters_done,
    )


# -- 3D pore extraction and threshold-sweep sensitivity ---------------------


def _component_surface_area_mm2(comp: BoolArray, voxel_size: Vec3) -> float:
    dx, dy, dz = voxel_size
    padded = np.pad(comp, 1, mode="constant", constant_values=False)
    fx = int(np.count_nonzero(padded[1:, :, :] != padded[:-1, :, :]))
    fy = int(np.count_nonzero(padded[:, 1:, :] != padded[:, :-1, :]))
    fz = int(np.count_nonzero(padded[:, :, 1:] != padded[:, :, :-1]))
    return fx * dy * dz + fy * dx * dz + fz * dx * dy


def _component_opening_area_mm2(
    comp: BoolArray, nominal_sub_padded: BoolArray, voxel_size: Vec3
) -> float:
    """Area of pore faces directly breaching outside the nominal solid mask."""
    dx, dy, dz = voxel_size
    outside = ~nominal_sub_padded
    # Neighbor across -x, +x, -y, +y, -z, +z
    ox = int(
        np.count_nonzero(comp & outside[:-2, 1:-1, 1:-1])
        + np.count_nonzero(comp & outside[2:, 1:-1, 1:-1])
    )
    oy = int(
        np.count_nonzero(comp & outside[1:-1, :-2, 1:-1])
        + np.count_nonzero(comp & outside[1:-1, 2:, 1:-1])
    )
    oz = int(
        np.count_nonzero(comp & outside[1:-1, 1:-1, :-2])
        + np.count_nonzero(comp & outside[1:-1, 1:-1, 2:])
    )
    return ox * dy * dz + oy * dx * dz + oz * dx * dy


def _projected_area_along_axis(
    local_idx: IntArray, voxel_size: Vec3, axis_scan: FloatArray
) -> float:
    """Project anisotropic pore voxels onto the plane perpendicular to ``axis_scan``."""
    dx, dy, dz = voxel_size
    abs_n = np.abs(axis_scan)
    if float(abs_n[0]) >= 1.0 - 1.0e-6:
        return float(len(np.unique(local_idx[:, [1, 2]], axis=0)) * dy * dz)
    if float(abs_n[1]) >= 1.0 - 1.0e-6:
        return float(len(np.unique(local_idx[:, [0, 2]], axis=0)) * dx * dz)
    if float(abs_n[2]) >= 1.0 - 1.0e-6:
        return float(len(np.unique(local_idx[:, [0, 1]], axis=0)) * dx * dy)

    # Construct orthonormal basis (u, v, n) with n = axis_scan.
    ref = np.array([1.0, 0.0, 0.0]) if abs_n[0] < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(axis_scan, ref)
    u /= np.linalg.norm(u)
    v = np.cross(axis_scan, u)
    basis_2d = np.vstack((u, v))  # (2, 3)

    vsize = np.asarray(voxel_size, dtype=np.float64)
    centers_mm = (local_idx.astype(np.float64) + 0.5) * vsize
    centers_2d = centers_mm @ basis_2d.T

    half = 0.5 * vsize
    axes_e = np.eye(3, dtype=np.float64)
    # The three front faces perpendicular to x, y, z cover the box's exact 2D shadow.
    faces: list[tuple[FloatArray, FloatArray, FloatArray, float]] = []
    for m, (a_idx, b_idx) in ((0, (1, 2)), (1, (0, 2)), (2, (0, 1))):
        ha = basis_2d @ (half[a_idx] * axes_e[a_idx])
        hb = basis_2d @ (half[b_idx] * axes_e[b_idx])
        det = float(ha[0] * hb[1] - ha[1] * hb[0])
        if abs(det) <= 1.0e-15:
            continue
        sign = 1.0 if axis_scan[m] >= 0.0 else -1.0
        shift = basis_2d @ (sign * half[m] * axes_e[m])
        faces.append((shift, ha, hb, det))

    max_half_u = sum(abs(ha[0]) + abs(hb[0]) for _, ha, hb, _ in faces)
    max_half_v = sum(abs(ha[1]) + abs(hb[1]) for _, ha, hb, _ in faces)
    u_min = float(np.min(centers_2d[:, 0]) - max_half_u)
    u_max = float(np.max(centers_2d[:, 0]) + max_half_u)
    v_min = float(np.min(centers_2d[:, 1]) - max_half_v)
    v_max = float(np.max(centers_2d[:, 1]) + max_half_v)
    span = max(u_max - u_min, v_max - v_min, min(voxel_size))
    h = max(0.25 * min(voxel_size), span / 256.0)
    nu = max(1, int(math.ceil((u_max - u_min) / h)))
    nv = max(1, int(math.ceil((v_max - v_min) / h)))
    canvas = np.zeros((nu, nv), dtype=np.bool_)
    u_coords = u_min + (np.arange(nu) + 0.5) * h
    v_coords = v_min + (np.arange(nv) + 0.5) * h

    for shift, ha, hb, det in faces:
        ext_u = abs(ha[0]) + abs(hb[0])
        ext_v = abs(ha[1]) + abs(hb[1])
        inv_det = 1.0 / det
        for c2d in centers_2d:
            fc = c2d + shift
            i0 = max(0, int(math.floor((fc[0] - ext_u - u_min) / h)))
            i1 = min(nu, int(math.ceil((fc[0] + ext_u - u_min) / h)) + 1)
            j0 = max(0, int(math.floor((fc[1] - ext_v - v_min) / h)))
            j1 = min(nv, int(math.ceil((fc[1] + ext_v - v_min) / h)) + 1)
            if i1 <= i0 or j1 <= j0:
                continue
            du = u_coords[i0:i1, None] - fc[0]
            dv = v_coords[None, j0:j1] - fc[1]
            alpha = (du * hb[1] - dv * hb[0]) * inv_det
            beta = (ha[0] * dv - ha[1] * du) * inv_det
            canvas[i0:i1, j0:j1] |= (np.abs(alpha) <= 1.0) & (np.abs(beta) <= 1.0)
    return float(np.count_nonzero(canvas) * h * h)


def _pore_projected_area_mm2(
    local_idx: IntArray, voxel_size: Vec3, axis_scan: FloatArray | None
) -> float:
    if axis_scan is not None:
        return _projected_area_along_axis(local_idx, voxel_size, axis_scan)
    dx, dy, dz = voxel_size
    area_x = float(len(np.unique(local_idx[:, [1, 2]], axis=0)) * dy * dz)
    area_y = float(len(np.unique(local_idx[:, [0, 2]], axis=0)) * dx * dz)
    area_z = float(len(np.unique(local_idx[:, [0, 1]], axis=0)) * dx * dy)
    return max(area_x, area_y, area_z)


def _extract_pores_from_subgrid(
    *,
    as_built_sub: BoolArray,
    nominal_solid_mask: BoolArray,
    interior_core: BoolArray,
    nominal_edt_mm: FloatArray,
    nominal_padded: BoolArray,
    crop_start: tuple[int, int, int],
    voxel_size: Vec3,
    origin: FloatArray,
    rot: FloatArray,
    trans: FloatArray,
    surface_query: _NominalSurfaceQuery,
    min_pore_voxels: int,
    axis_scan: FloatArray | None,
) -> tuple[list[DetectedPore], float, float]:
    """Extract sorted pores, solid volume fraction, and internal porosity fraction."""
    dx, dy, dz = voxel_size
    voxel_arr = np.asarray(voxel_size, dtype=np.float64)
    voxel_vol = dx * dy * dz
    nominal_vox = int(np.count_nonzero(nominal_solid_mask))
    if nominal_vox == 0:
        return [], 0.0, 0.0

    # Flood-fill exterior air from a 1-voxel air border around the cropped subgrid.
    exterior_air_sub = _exterior_air_mask(as_built_sub)

    void_in_nominal = (~as_built_sub) & nominal_solid_mask
    closed_voids = void_in_nominal & (~exterior_air_sub)
    open_voids = void_in_nominal & exterior_air_sub
    crop_offset = np.asarray(crop_start, dtype=np.float64)

    raw_pores: list[tuple[float, float, Vec3, dict[str, Any]]] = []

    def _record_component(
        comp_local: BoolArray,
        sl: tuple[slice, slice, slice],
        *,
        surface_connected: bool,
    ) -> None:
        vox_count = int(np.count_nonzero(comp_local))
        local_idx = np.argwhere(comp_local)
        base_idx = np.array([sl[0].start, sl[1].start, sl[2].start], dtype=np.int64)
        sub_idx = local_idx + base_idx
        mean_idx = sub_idx.mean(axis=0) + crop_offset
        c_scan = origin + (mean_idx + 0.5) * voxel_arr
        c_cad_arr = rot @ c_scan + trans
        centroid = _vec3_tuple(c_cad_arr)
        vol_mm3 = vox_count * voxel_vol
        eq_diam = (6.0 * vol_mm3 / math.pi) ** (1.0 / 3.0)
        bbox_vox = local_idx.max(axis=0) - local_idx.min(axis=0) + 1
        bbox_mm = (
            float(bbox_vox[0] * dx),
            float(bbox_vox[1] * dy),
            float(bbox_vox[2] * dz),
        )
        surf_area = _component_surface_area_mm2(comp_local, voxel_size)
        raw_psi = (
            (math.pi ** (1.0 / 3.0)) * ((6.0 * vol_mm3) ** (2.0 / 3.0)) / surf_area
            if surf_area > 0.0
            else 0.0
        )
        sphericity = min(1.0, max(1.0e-12, float(raw_psi)))
        proj_area = _pore_projected_area_mm2(local_idx, voxel_size, axis_scan)
        sqrt_area = math.sqrt(max(0.0, proj_area))
        dist_surf = (
            0.0 if surface_connected else float(np.min(nominal_edt_mm[sl][comp_local]))
        )
        near_surf = surface_connected or (dist_surf < 0.8 * 0.5 * eq_diam)
        raw_pores.append(
            (
                sqrt_area,
                vol_mm3,
                centroid,
                {
                    "centroid_mm": centroid,
                    "voxel_count": vox_count,
                    "volume_mm3": vol_mm3,
                    "equivalent_diameter_mm": eq_diam,
                    "bounding_box_mm": bbox_mm,
                    "sphericity": sphericity,
                    "projected_area_mm2": proj_area,
                    "sqrt_area_mm": sqrt_area,
                    "distance_to_surface_mm": dist_surf,
                    "surface_connected": surface_connected,
                    "near_surface": near_surf,
                },
            )
        )

    closed_labels, _ = label(closed_voids, structure=_STRUCT6)
    for comp_id, sl in enumerate(find_objects(closed_labels), start=1):
        if sl is None:
            continue
        sl3 = cast(tuple[slice, slice, slice], sl)
        comp_local = closed_labels[sl3] == comp_id
        if int(np.count_nonzero(comp_local)) < min_pore_voxels:
            continue
        _record_component(comp_local, sl3, surface_connected=False)

    open_labels, _ = label(open_voids, structure=_STRUCT6)
    max_pocket_voxels = 0.25 * nominal_vox
    for comp_id, sl in enumerate(find_objects(open_labels), start=1):
        if sl is None:
            continue
        sl3 = cast(tuple[slice, slice, slice], sl)
        comp_local = open_labels[sl3] == comp_id
        vox_count = int(np.count_nonzero(comp_local))
        if vox_count < min_pore_voxels or vox_count >= max_pocket_voxels:
            continue
        if not bool(np.any(comp_local & interior_core[sl3])):
            continue
        surf_area = _component_surface_area_mm2(comp_local, voxel_size)
        nom_slice_padded = nominal_padded[
            sl3[0].start : sl3[0].stop + 2,
            sl3[1].start : sl3[1].stop + 2,
            sl3[2].start : sl3[2].stop + 2,
        ]
        opening_area = _component_opening_area_mm2(
            comp_local, nom_slice_padded, voxel_size
        )
        if opening_area >= 0.5 * surf_area:
            continue
        _record_component(comp_local, sl3, surface_connected=True)

    raw_pores.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    pores: list[DetectedPore] = []
    if raw_pores:
        centroids = np.asarray([item[2] for item in raw_pores], dtype=np.float64)
        _, _, _, nearest_tris = surface_query.query(centroids)
        for idx, (_, _, _, payload) in enumerate(raw_pores, start=1):
            tri_orig = int(nearest_tris[idx - 1])
            pores.append(
                DetectedPore(
                    pore_id=f"P{idx:03d}",
                    nearest_face_tag=surface_query.tag_of_orig_tri.get(tri_orig),
                    **payload,
                )
            )

    solid_in_nom = int(np.count_nonzero(as_built_sub & nominal_solid_mask))
    solid_frac = float(solid_in_nom) / float(nominal_vox)
    pore_vox_total = sum(p.voxel_count for p in pores)
    porosity_frac = float(pore_vox_total) / float(nominal_vox)
    return pores, solid_frac, porosity_frac


def extract_internal_pores(
    mesh: CanonicalMesh3D,
    scan: InspectionScan,
    registration: RegistrationResult,
    *,
    threshold: float | None = None,
    threshold_delta: float | None = None,
    thresholds: tuple[float, float, float] | None = None,
    binary_morph_sensitivity: bool = True,
    min_pore_voxels: int = 2,
    principal_load_axis: Sequence[float] | None = None,
) -> PoreAnalysisResult:
    """Extract closed internal voids and narrow-neck pockets from a registered CT scan."""
    if min_pore_voxels < 1:
        raise AsBuiltError("min_pore_voxels must be >= 1")
    nominal_skin = Skin3D.of_mesh(mesh)
    nominal_vol_mm3 = float(nominal_skin.volume_mm3)

    if registration.status == "REFUSED":
        return PoreAnalysisResult(
            internal_inspection_available=(scan.modality == "ct_volume"),
            status="REFUSED",
            threshold_used=None,
            sensitivity_method="none",
            nominal_solid_volume_mm3=nominal_vol_mm3,
            as_built_solid_volume_mm3=None,
            internal_porosity_fraction=None,
            total_pore_count=None,
            pores=(),
            threshold_sweep=(),
            warnings=(
                "Internal pore extraction refused because scan-to-CAD registration was refused.",
            ),
        )

    if scan.modality != "ct_volume":
        return PoreAnalysisResult(
            internal_inspection_available=False,
            status="NOT_OBSERVABLE_FROM_SURFACE_SCAN",
            threshold_used=None,
            sensitivity_method="none",
            nominal_solid_volume_mm3=nominal_vol_mm3,
            as_built_solid_volume_mm3=None,
            internal_porosity_fraction=None,
            total_pore_count=None,
            pores=(),
            threshold_sweep=(),
            warnings=(_SURFACE_NOT_OBSERVABLE_WARNING,),
        )

    if scan.volume is None or scan.voxel_size_mm is None or scan.origin_mm is None:
        raise AsBuiltError("CT scan is missing volume, voxel_size_mm, or origin_mm")

    rot = np.asarray(registration.rotation_matrix, dtype=np.float64)
    trans = np.asarray(registration.translation_mm, dtype=np.float64)
    axis_scan: FloatArray | None = None
    if principal_load_axis is not None:
        if len(principal_load_axis) != 3:
            raise AsBuiltError("principal_load_axis must have length 3")
        axis_cad = np.asarray(
            [
                _as_finite_float(principal_load_axis[0], "principal_load_axis[0]"),
                _as_finite_float(principal_load_axis[1], "principal_load_axis[1]"),
                _as_finite_float(principal_load_axis[2], "principal_load_axis[2]"),
            ],
            dtype=np.float64,
        )
        norm = float(np.linalg.norm(axis_cad))
        if norm <= 1.0e-12:
            raise AsBuiltError("principal_load_axis must have non-zero magnitude")
        axis_scan = rot.T @ (axis_cad / norm)
        axis_scan /= np.linalg.norm(axis_scan)

    voxel_size = scan.voxel_size_mm
    voxel_arr = np.asarray(voxel_size, dtype=np.float64)
    origin = np.asarray(scan.origin_mm, dtype=np.float64)
    vol_shape = np.asarray(scan.volume.shape, dtype=np.int64)

    # Transform nominal mesh into voxel-index coordinates so filled_share stays
    # exact for arbitrary anisotropic (dx, dy, dz) voxel spacings.
    verts_scan = (nominal_skin.vertices - trans) @ rot
    verts_idx = (verts_scan - origin) / voxel_arr
    lo = np.maximum(np.floor(verts_idx.min(axis=0)).astype(np.int64) - 2, 0)
    hi = np.minimum(np.ceil(verts_idx.max(axis=0)).astype(np.int64) + 2, vol_shape)
    if np.any(hi <= lo):
        return PoreAnalysisResult(
            internal_inspection_available=True,
            status="REFUSED",
            threshold_used=None,
            sensitivity_method="none",
            nominal_solid_volume_mm3=nominal_vol_mm3,
            as_built_solid_volume_mm3=None,
            internal_porosity_fraction=None,
            total_pore_count=None,
            pores=(),
            threshold_sweep=(),
            warnings=(
                "Registered nominal mesh does not overlap the CT volume bounds.",
            ),
        )

    i0, j0, k0 = int(lo[0]), int(lo[1]), int(lo[2])
    i1, j1, k1 = int(hi[0]), int(hi[1]), int(hi[2])
    grid = CellGrid((float(i0), float(j0), float(k0)), (i1 - i0, j1 - j0, k1 - k0), 1.0)
    fill, not_closed = filled_share(verts_idx, nominal_skin.triangles, grid)
    nominal_solid_mask = np.asarray(fill >= 0.5, dtype=np.bool_)
    if not np.any(nominal_solid_mask):
        return PoreAnalysisResult(
            internal_inspection_available=True,
            status="REFUSED",
            threshold_used=None,
            sensitivity_method="none",
            nominal_solid_volume_mm3=nominal_vol_mm3,
            as_built_solid_volume_mm3=None,
            internal_porosity_fraction=None,
            total_pore_count=None,
            pores=(),
            threshold_sweep=(),
            warnings=("Voxelized nominal solid mask is empty on the CT grid.",),
        )

    interior_core = np.asarray(
        binary_erosion(nominal_solid_mask, structure=_STRUCT6, border_value=0),
        dtype=np.bool_,
    )
    nominal_edt_mm = np.asarray(
        distance_transform_edt(nominal_solid_mask, sampling=voxel_size),
        dtype=np.float64,
    )
    nominal_padded = np.pad(
        nominal_solid_mask, 1, mode="constant", constant_values=False
    )
    surface_query = _NominalSurfaceQuery(mesh)

    sensitivity_method, sweep_masks = ct_sweep_solid_masks(
        scan,
        threshold=threshold,
        threshold_delta=threshold_delta,
        thresholds=thresholds,
        binary_morph_sensitivity=binary_morph_sensitivity,
    )

    warnings: list[str] = []
    if not_closed > 0.01:
        warnings.append(
            f"Nominal surface voxelization had {not_closed:.1%} unclosed ray lines."
        )

    sweep_points: list[ThresholdSweepPoint] = []
    nominal_result: tuple[list[DetectedPore], float, float, float, BoolArray] | None = (
        None
    )
    for label_name, t_val, full_mask in sweep_masks:
        sub_mask = full_mask[i0:i1, j0:j1, k0:k1]
        pores_s, solid_frac_s, porosity_s = _extract_pores_from_subgrid(
            as_built_sub=sub_mask,
            nominal_solid_mask=nominal_solid_mask,
            interior_core=interior_core,
            nominal_edt_mm=nominal_edt_mm,
            nominal_padded=nominal_padded,
            crop_start=(i0, j0, k0),
            voxel_size=voxel_size,
            origin=origin,
            rot=rot,
            trans=trans,
            surface_query=surface_query,
            min_pore_voxels=min_pore_voxels,
            axis_scan=axis_scan,
        )
        max_sqrt = pores_s[0].sqrt_area_mm if pores_s else 0.0
        sweep_points.append(
            ThresholdSweepPoint(
                label=label_name,
                threshold=t_val,
                solid_volume_fraction=solid_frac_s,
                internal_porosity_fraction=porosity_s,
                pore_count=len(pores_s),
                max_pore_sqrt_area_mm=max_sqrt,
            )
        )
        if label_name == "nominal":
            nominal_result = (pores_s, solid_frac_s, porosity_s, t_val, sub_mask)

    assert nominal_result is not None
    all_pores, _, porosity_frac, t_used, nominal_sub = nominal_result
    total_count = len(all_pores)
    if total_count > MAX_REPORTED_PORES:
        warnings.append(
            f"Detected {total_count} pores; serialized list truncated to largest "
            f"{MAX_REPORTED_PORES} by (sqrt_area_mm, volume_mm3, centroid_mm)."
        )
    voxel_vol = voxel_size[0] * voxel_size[1] * voxel_size[2]
    as_built_vol_mm3 = float(np.count_nonzero(nominal_sub) * voxel_vol)

    return PoreAnalysisResult(
        internal_inspection_available=True,
        status="EVALUATED",
        threshold_used=t_used,
        sensitivity_method=sensitivity_method,
        nominal_solid_volume_mm3=nominal_vol_mm3,
        as_built_solid_volume_mm3=as_built_vol_mm3,
        internal_porosity_fraction=porosity_frac,
        total_pore_count=total_count,
        pores=tuple(all_pores[:MAX_REPORTED_PORES]),
        threshold_sweep=tuple(sweep_points),
        warnings=tuple(warnings),
    )


__all__ = (
    "MAX_CT_VOXELS",
    "MAX_REPORTED_PORES",
    "MAX_SCAN_BYTES",
    "AsBuiltError",
    "DetectedPore",
    "FaceDeviationSummary",
    "InspectionScan",
    "InternalPoresStatus",
    "PoreAnalysisResult",
    "RegistrationResult",
    "RegistrationStatus",
    "ScanModality",
    "ThresholdSweepPoint",
    "ct_solid_mask_for_threshold",
    "ct_sweep_solid_masks",
    "extract_internal_pores",
    "load_inspection_scan",
    "register_scan_to_nominal",
)
