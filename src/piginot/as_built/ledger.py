"""Per-serial-number hash-chained specimen twin ledger with ASME V&V 10 epistemic cap.

Links nominal CAD brief metadata, as-built inspection scans, immersed stiffness and
Murakami criticality evaluations, receipt-applicability verdicts, and recorded physical
tests into an append-only tamper-evident JSON ledger (``specimen_twin.json``).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import numbers
import os
import re
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, Literal, TypeAlias, cast

from piginot.as_built.mechanics import (
    AsBuiltInspectionReport,
    ReceiptApplicabilityStatus,
)
from piginot.as_built.metrology import AsBuiltError
from piginot.contracts.canonical import canonical_json_bytes, strict_json_loads
from piginot.contracts.errors import ContractValidationError
from piginot.validation.contracts import CouponRole

SPECIMEN_TWIN_SCHEMA: Final[str] = "formamech.specimen-twin-v1"
SPECIMEN_TWIN_FILENAME: Final[str] = "specimen_twin.json"
SPECIMEN_TWIN_SCOPE: Final[str] = (
    "Tamper-evident serial-number evidence ledger linking nominal CAD, inspection "
    "scans, immersed stiffness/criticality evaluations, and recorded physical tests. "
    "Single-specimen ledgers remain UNVALIDATED under ASME V&V 10, do not establish "
    "cohort experimental validation, and never claim absolute fatigue life."
)

SpecimenEventKind: TypeAlias = Literal[
    "registered_nominal",
    "inspection_scan",
    "stiffness_evaluation",
    "fatigue_criticality_ranking",
    "receipt_invalidation",
    "physical_test",
]
SpecimenLatestStatus: TypeAlias = Literal["REGISTERED"] | ReceiptApplicabilityStatus

_SERIAL_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z")
_SHA256_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{64}\Z")

_VALID_EVENT_KINDS: Final[frozenset[str]] = frozenset(
    {
        "registered_nominal",
        "inspection_scan",
        "stiffness_evaluation",
        "fatigue_criticality_ranking",
        "receipt_invalidation",
        "physical_test",
    }
)
_VALID_LATEST_STATUSES: Final[frozenset[str]] = frozenset(
    {
        "REGISTERED",
        "STILL_APPLICABLE",
        "RESCAN_RECOMMENDED",
        "RESOLVE_REQUIRED",
        "REFUSED",
    }
)
_RECORD_KEYS: Final[frozenset[str]] = frozenset(
    {
        "schema",
        "serial_number",
        "nominal_geometry_id",
        "nominal_brief_sha256",
        "manufacturing_metadata",
        "latest_overall_status",
        "latest_as_built_stiffness_n_per_mm",
        "latest_fatigue_criticality_index_mpa_sqrt_m",
        "physical_tests_recorded",
        "events",
        "claim",
        "receipt_sha256",
    }
)
_EVENT_KEYS: Final[frozenset[str]] = frozenset(
    {
        "index",
        "event_kind",
        "timestamp_utc",
        "artifact_sha256",
        "summary",
        "prev_event_sha256",
        "event_sha256",
    }
)
_CLAIM_KEYS: Final[frozenset[str]] = frozenset(
    {
        "numerical_only",
        "experimental_validation_tier",
        "absolute_fatigue_life_claimed",
        "scope",
    }
)


# -- Helpers ----------------------------------------------------------------


def _sha256_canonical(doc: object) -> str:
    return hashlib.sha256(canonical_json_bytes(doc)).hexdigest()


def _deep_copy_json_mapping(mapping: Mapping[str, Any]) -> dict[str, Any]:
    raw = canonical_json_bytes(dict(mapping))
    return cast(dict[str, Any], strict_json_loads(raw))


def _utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _validate_nonempty_str(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise AsBuiltError(f"{name} must be a non-empty string")
    return value


def _resolve_timestamp_utc(timestamp_utc: str | None) -> str:
    if timestamp_utc is None:
        return _utc_now_iso()
    return _validate_nonempty_str(timestamp_utc, "timestamp_utc")


def _validate_manufacturing_metadata(
    metadata: Mapping[str, str] | None,
) -> dict[str, str]:
    if metadata is None:
        return {}
    if not isinstance(metadata, Mapping):
        raise AsBuiltError("manufacturing_metadata must be a mapping")
    cleaned: dict[str, str] = {}
    for key in sorted(metadata, key=repr):
        value = metadata[key]
        if not isinstance(key, str) or not key.strip():
            raise AsBuiltError("manufacturing_metadata keys must be non-empty strings")
        if not isinstance(value, str):
            raise AsBuiltError(f"manufacturing_metadata[{key!r}] must be a string")
        cleaned[key] = value
    return cleaned


def _as_finite_float(value: object, name: str) -> float:
    if (
        isinstance(value, (bool, str, bytes, bytearray))
        or type(value).__name__ == "bool_"
        or not isinstance(value, numbers.Real)
    ):
        raise AsBuiltError(f"{name} must be a real finite number")
    number = float(value)
    if not math.isfinite(number):
        raise AsBuiltError(f"{name} must be finite")
    return number


def _as_positive_float(value: object, name: str) -> float:
    number = _as_finite_float(value, name)
    if number <= 0.0:
        raise AsBuiltError(f"{name} must be strictly positive")
    return number


def _is_real_number(value: object) -> bool:
    return (
        not isinstance(value, (bool, str, bytes, bytearray))
        and type(value).__name__ != "bool_"
        and isinstance(value, numbers.Real)
    )


def _ascii_text_matches(expected_ascii: str, recorded: object) -> bool:
    if not isinstance(recorded, str):
        return False
    try:
        return hmac.compare_digest(
            expected_ascii.encode("ascii"), recorded.encode("utf-8")
        )
    except UnicodeEncodeError:
        return False


def _digest_matches(expected_hex: str, recorded: object) -> bool:
    if not isinstance(recorded, str) or not _SHA256_RE.fullmatch(recorded):
        return False
    return _ascii_text_matches(expected_hex, recorded)


def _validate_key_set(
    raw_keys: set[Any],
    expected_keys: frozenset[str],
    label: str,
    errors: list[str],
) -> tuple[bool, bool]:
    missing = expected_keys - raw_keys
    extra = raw_keys - expected_keys
    if missing:
        errors.append(
            f"{label} missing required keys: "
            + ", ".join(repr(k) for k in sorted(missing, key=repr))
        )
    if extra:
        errors.append(
            f"{label} has unexpected keys: "
            + ", ".join(repr(k) for k in sorted(extra, key=repr))
        )
    return not missing, not extra


def _default_claim() -> dict[str, Any]:
    return {
        "numerical_only": True,
        "experimental_validation_tier": "UNVALIDATED",
        "absolute_fatigue_life_claimed": False,
        "scope": SPECIMEN_TWIN_SCOPE,
    }


def _write_json_atomic(path: Path, doc: Mapping[str, Any]) -> Path:
    """Atomically write canonical UTF-8 JSON (rejecting NaN/Infinity)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = canonical_json_bytes(doc) + b"\n"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return path


# -- Public contracts -------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SpecimenEvent:
    """One hash-chained entry in a specimen's append-only twin ledger."""

    index: int
    event_kind: SpecimenEventKind
    timestamp_utc: str
    artifact_sha256: str | None
    summary: Mapping[str, Any]
    prev_event_sha256: str
    event_sha256: str

    def document(self) -> dict[str, Any]:
        """Return a deep-copied JSON-safe dictionary representation."""
        doc: dict[str, Any] = {
            "index": self.index,
            "event_kind": self.event_kind,
            "timestamp_utc": self.timestamp_utc,
            "artifact_sha256": self.artifact_sha256,
            "summary": _deep_copy_json_mapping(self.summary),
            "prev_event_sha256": self.prev_event_sha256,
            "event_sha256": self.event_sha256,
        }
        return _deep_copy_json_mapping(doc)


@dataclass(frozen=True, slots=True)
class SpecimenTwinRecord:
    """Tamper-evident per-serial-number specimen twin ledger."""

    schema: str
    serial_number: str
    nominal_geometry_id: str
    nominal_brief_sha256: str
    manufacturing_metadata: Mapping[str, str]
    latest_overall_status: SpecimenLatestStatus
    latest_as_built_stiffness_n_per_mm: float | None
    latest_fatigue_criticality_index_mpa_sqrt_m: float | None
    physical_tests_recorded: int
    events: tuple[SpecimenEvent, ...]
    claim: Mapping[str, Any]
    receipt_sha256: str

    def document(self) -> dict[str, Any]:
        """Return a deep-copied JSON-safe dictionary representation."""
        doc: dict[str, Any] = {
            "schema": self.schema,
            "serial_number": self.serial_number,
            "nominal_geometry_id": self.nominal_geometry_id,
            "nominal_brief_sha256": self.nominal_brief_sha256,
            "manufacturing_metadata": dict(sorted(self.manufacturing_metadata.items())),
            "latest_overall_status": self.latest_overall_status,
            "latest_as_built_stiffness_n_per_mm": self.latest_as_built_stiffness_n_per_mm,
            "latest_fatigue_criticality_index_mpa_sqrt_m": (
                self.latest_fatigue_criticality_index_mpa_sqrt_m
            ),
            "physical_tests_recorded": self.physical_tests_recorded,
            "events": [ev.document() for ev in self.events],
            "claim": _deep_copy_json_mapping(self.claim),
            "receipt_sha256": self.receipt_sha256,
        }
        return _deep_copy_json_mapping(doc)


def validate_serial_number(serial_number: str) -> str:
    """Validate and return a path-safe specimen serial number."""
    if not isinstance(serial_number, str):
        raise AsBuiltError("serial_number must be a string")
    if not serial_number or serial_number != serial_number.strip():
        raise AsBuiltError(
            "serial_number must be non-empty without leading or trailing whitespace"
        )
    if ".." in serial_number or "/" in serial_number or "\\" in serial_number:
        raise AsBuiltError(
            f"serial_number contains forbidden path characters: {serial_number!r}"
        )
    if not _SERIAL_RE.fullmatch(serial_number):
        raise AsBuiltError(
            f"serial_number {serial_number!r} must match "
            "^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$"
        )
    return serial_number


def _build_event(
    *,
    index: int,
    event_kind: SpecimenEventKind,
    timestamp_utc: str,
    artifact_sha256: str | None,
    summary: Mapping[str, Any],
    prev_event_sha256: str,
) -> SpecimenEvent:
    safe_summary = _deep_copy_json_mapping(summary)
    event_payload = {
        "index": index,
        "event_kind": event_kind,
        "timestamp_utc": timestamp_utc,
        "artifact_sha256": artifact_sha256,
        "summary": safe_summary,
        "prev_event_sha256": prev_event_sha256,
    }
    event_sha256 = _sha256_canonical(event_payload)
    return SpecimenEvent(
        index=index,
        event_kind=event_kind,
        timestamp_utc=timestamp_utc,
        artifact_sha256=artifact_sha256,
        summary=safe_summary,
        prev_event_sha256=prev_event_sha256,
        event_sha256=event_sha256,
    )


def _append_event(
    events: list[SpecimenEvent],
    *,
    event_kind: SpecimenEventKind,
    timestamp_utc: str,
    artifact_sha256: str | None,
    summary: Mapping[str, Any],
) -> None:
    index = len(events)
    prev_sha = "GENESIS" if index == 0 else events[-1].event_sha256
    events.append(
        _build_event(
            index=index,
            event_kind=event_kind,
            timestamp_utc=timestamp_utc,
            artifact_sha256=artifact_sha256,
            summary=summary,
            prev_event_sha256=prev_sha,
        )
    )


def _finalize_record(
    *,
    serial_number: str,
    nominal_geometry_id: str,
    nominal_brief_sha256: str,
    manufacturing_metadata: Mapping[str, str],
    latest_overall_status: SpecimenLatestStatus,
    latest_as_built_stiffness_n_per_mm: float | None,
    latest_fatigue_criticality_index_mpa_sqrt_m: float | None,
    events: list[SpecimenEvent],
) -> SpecimenTwinRecord:
    claim = _default_claim()
    physical_count = sum(1 for ev in events if ev.event_kind == "physical_test")
    sorted_meta = dict(sorted(manufacturing_metadata.items()))
    unsigned_doc: dict[str, Any] = {
        "schema": SPECIMEN_TWIN_SCHEMA,
        "serial_number": serial_number,
        "nominal_geometry_id": nominal_geometry_id,
        "nominal_brief_sha256": nominal_brief_sha256,
        "manufacturing_metadata": sorted_meta,
        "latest_overall_status": latest_overall_status,
        "latest_as_built_stiffness_n_per_mm": latest_as_built_stiffness_n_per_mm,
        "latest_fatigue_criticality_index_mpa_sqrt_m": (
            latest_fatigue_criticality_index_mpa_sqrt_m
        ),
        "physical_tests_recorded": physical_count,
        "events": [ev.document() for ev in events],
        "claim": claim,
    }
    receipt_sha256 = _sha256_canonical(unsigned_doc)
    return SpecimenTwinRecord(
        schema=SPECIMEN_TWIN_SCHEMA,
        serial_number=serial_number,
        nominal_geometry_id=nominal_geometry_id,
        nominal_brief_sha256=nominal_brief_sha256,
        manufacturing_metadata=sorted_meta,
        latest_overall_status=latest_overall_status,
        latest_as_built_stiffness_n_per_mm=latest_as_built_stiffness_n_per_mm,
        latest_fatigue_criticality_index_mpa_sqrt_m=(
            latest_fatigue_criticality_index_mpa_sqrt_m
        ),
        physical_tests_recorded=physical_count,
        events=tuple(events),
        claim=claim,
        receipt_sha256=receipt_sha256,
    )


def create_or_update_specimen_twin(
    path: Path | str,
    *,
    serial_number: str,
    nominal_geometry_id: str,
    nominal_brief_sha256: str,
    report: AsBuiltInspectionReport | None = None,
    manufacturing_metadata: Mapping[str, str] | None = None,
    timestamp_utc: str | None = None,
) -> SpecimenTwinRecord:
    """Create or append to a per-serial-number hash-chained specimen twin ledger."""
    valid_serial = validate_serial_number(serial_number)
    valid_geom = _validate_nonempty_str(nominal_geometry_id, "nominal_geometry_id")
    valid_brief = _validate_nonempty_str(nominal_brief_sha256, "nominal_brief_sha256")
    validated_meta = _validate_manufacturing_metadata(manufacturing_metadata)
    stamp = _resolve_timestamp_utc(timestamp_utc)
    if report is not None:
        if not isinstance(report, AsBuiltInspectionReport):
            raise AsBuiltError("report must be an AsBuiltInspectionReport or None")
        if report.serial_number != valid_serial:
            raise AsBuiltError(
                f"report.serial_number {report.serial_number!r} does not match "
                f"serial_number {valid_serial!r}"
            )
        if report.nominal_geometry_id != valid_geom:
            raise AsBuiltError(
                f"report.nominal_geometry_id {report.nominal_geometry_id!r} does not "
                f"match nominal_geometry_id {valid_geom!r}"
            )
        if report.nominal_brief_sha256 != valid_brief:
            raise AsBuiltError(
                f"report.nominal_brief_sha256 {report.nominal_brief_sha256!r} does not "
                f"match nominal_brief_sha256 {valid_brief!r}"
            )

    ledger_path = Path(path)
    if ledger_path.exists():
        existing = load_specimen_twin_record(ledger_path)
        if existing.serial_number != valid_serial:
            raise AsBuiltError(
                f"Existing ledger serial_number {existing.serial_number!r} conflicts "
                f"with {valid_serial!r}"
            )
        if existing.nominal_geometry_id != valid_geom:
            raise AsBuiltError(
                f"Existing ledger nominal_geometry_id {existing.nominal_geometry_id!r} "
                f"conflicts with {valid_geom!r}"
            )
        merged_meta = dict(existing.manufacturing_metadata)
        if manufacturing_metadata is not None:
            merged_meta.update(validated_meta)
        events = list(existing.events)
        if report is None and (
            valid_brief != existing.nominal_brief_sha256
            or merged_meta != dict(existing.manufacturing_metadata)
        ):
            _append_event(
                events,
                event_kind="registered_nominal",
                timestamp_utc=stamp,
                artifact_sha256=None,
                summary={
                    "nominal_geometry_id": valid_geom,
                    "nominal_brief_sha256": valid_brief,
                    "previous_brief_sha256": existing.nominal_brief_sha256,
                    "manufacturing_metadata": dict(sorted(merged_meta.items())),
                },
            )
        latest_status: SpecimenLatestStatus = existing.latest_overall_status
        latest_stiffness = existing.latest_as_built_stiffness_n_per_mm
        latest_crit = existing.latest_fatigue_criticality_index_mpa_sqrt_m
    else:
        merged_meta = dict(validated_meta)
        events = []
        _append_event(
            events,
            event_kind="registered_nominal",
            timestamp_utc=stamp,
            artifact_sha256=None,
            summary={
                "nominal_geometry_id": valid_geom,
                "nominal_brief_sha256": valid_brief,
                "manufacturing_metadata": dict(sorted(merged_meta.items())),
            },
        )
        latest_status = "REGISTERED"
        latest_stiffness = None
        latest_crit = None

    if report is not None:
        _append_event(
            events,
            event_kind="inspection_scan",
            timestamp_utc=stamp,
            artifact_sha256=report.scan_source_sha256,
            summary={
                "modality": report.scan_modality,
                "registration_status": report.registration.status,
                "rms_deviation_mm": report.registration.rms_deviation_mm,
                "surface_coverage_fraction": (
                    report.registration.surface_coverage_fraction
                ),
                "internal_inspection_available": (
                    report.pore_analysis.internal_inspection_available
                ),
                "total_pore_count": report.pore_analysis.total_pore_count,
                "internal_porosity_fraction": (
                    report.pore_analysis.internal_porosity_fraction
                ),
                "nominal_brief_sha256": valid_brief,
                "report_receipt_sha256": report.receipt_sha256,
            },
        )
        if report.stiffness is not None:
            _append_event(
                events,
                event_kind="stiffness_evaluation",
                timestamp_utc=stamp,
                artifact_sha256=report.receipt_sha256,
                summary={
                    "homogenization_law": report.stiffness.homogenization_law,
                    "mapping_basis": report.stiffness.mapping_basis,
                    "nominal_stiffness_n_per_mm": (
                        report.stiffness.nominal_stiffness_n_per_mm
                    ),
                    "as_built_stiffness_n_per_mm": (
                        report.stiffness.as_built_stiffness_n_per_mm
                    ),
                    "stiffness_ratio": report.stiffness.stiffness_ratio,
                    "threshold_stiffness_band_n_per_mm": list(
                        report.stiffness.threshold_stiffness_band_n_per_mm
                    ),
                    "threshold_sensitivity_pct": (
                        report.stiffness.threshold_sensitivity_pct
                    ),
                },
            )
            latest_stiffness = report.stiffness.as_built_stiffness_n_per_mm
        else:
            latest_stiffness = None

        if report.fatigue_criticality is not None:
            _append_event(
                events,
                event_kind="fatigue_criticality_ranking",
                timestamp_utc=stamp,
                artifact_sha256=report.receipt_sha256,
                summary={
                    "internal_pores_evaluated": (
                        report.fatigue_criticality.internal_pores_evaluated
                    ),
                    "specimen_criticality_index_mpa_sqrt_m": (
                        report.fatigue_criticality.specimen_criticality_index_mpa_sqrt_m
                    ),
                    "top_location_count": len(report.fatigue_criticality.top_locations),
                    "absolute_fatigue_life_claimed": False,
                },
            )
            latest_crit = (
                report.fatigue_criticality.specimen_criticality_index_mpa_sqrt_m
            )
        else:
            latest_crit = None

        _append_event(
            events,
            event_kind="receipt_invalidation",
            timestamp_utc=stamp,
            artifact_sha256=report.receipt_sha256,
            summary={
                "overall_status": report.overall_status,
                "nominal_brief_sha256": valid_brief,
                "item_count": len(report.receipt_applicability.items),
                "reasons": list(report.receipt_applicability.reasons),
                "recommended_actions": list(
                    report.receipt_applicability.recommended_actions
                ),
            },
        )
        latest_status = report.overall_status

    record = _finalize_record(
        serial_number=valid_serial,
        nominal_geometry_id=valid_geom,
        nominal_brief_sha256=valid_brief,
        manufacturing_metadata=merged_meta,
        latest_overall_status=latest_status,
        latest_as_built_stiffness_n_per_mm=latest_stiffness,
        latest_fatigue_criticality_index_mpa_sqrt_m=latest_crit,
        events=events,
    )
    _write_json_atomic(ledger_path, record.document())
    return record


def record_physical_test_event(
    path: Path | str,
    *,
    role: CouponRole | str,
    measured_stiffness_n_per_mm: float | None = None,
    measurement_std_n_per_mm: float | None = None,
    fixture_stiffness_n_per_mm: float | None = None,
    cycles_to_failure: float | None = None,
    stress_amplitude_mpa: float | None = None,
    load_ratio: float | None = None,
    notes: str = "",
    timestamp_utc: str | None = None,
) -> SpecimenTwinRecord:
    """Append a physical coupon test event while preserving the UNVALIDATED cap."""
    if not isinstance(role, (CouponRole, str)):
        raise AsBuiltError(
            f"role must be a CouponRole or str, got {type(role).__name__}"
        )
    try:
        coupon_role = CouponRole(role)
    except ValueError as exc:
        raise AsBuiltError(
            f"Invalid coupon role {role!r}; expected 'CALIBRATION' or "
            "'VALIDATION_HOLDOUT'"
        ) from exc

    if measured_stiffness_n_per_mm is None and cycles_to_failure is None:
        raise AsBuiltError(
            "At least one physical measurement (measured_stiffness_n_per_mm or "
            "cycles_to_failure) must be provided"
        )

    k_meas = (
        None
        if measured_stiffness_n_per_mm is None
        else _as_positive_float(
            measured_stiffness_n_per_mm, "measured_stiffness_n_per_mm"
        )
    )
    k_std = (
        None
        if measurement_std_n_per_mm is None
        else _as_positive_float(measurement_std_n_per_mm, "measurement_std_n_per_mm")
    )
    k_fix = (
        None
        if fixture_stiffness_n_per_mm is None
        else _as_positive_float(
            fixture_stiffness_n_per_mm, "fixture_stiffness_n_per_mm"
        )
    )
    if k_meas is not None and k_fix is not None and k_meas >= k_fix:
        raise AsBuiltError(
            "measured_stiffness_n_per_mm must be strictly less than "
            "fixture_stiffness_n_per_mm for series compliance separation"
        )
    cycles = (
        None
        if cycles_to_failure is None
        else _as_positive_float(cycles_to_failure, "cycles_to_failure")
    )
    stress_amp = (
        None
        if stress_amplitude_mpa is None
        else _as_positive_float(stress_amplitude_mpa, "stress_amplitude_mpa")
    )
    r_ratio: float | None = None
    if load_ratio is not None:
        r_ratio = _as_finite_float(load_ratio, "load_ratio")
        if not (-1.0 <= r_ratio < 1.0):
            raise AsBuiltError("load_ratio must lie in [-1.0, 1.0)")

    if not isinstance(notes, str):
        raise AsBuiltError("notes must be a string")
    stamp = _resolve_timestamp_utc(timestamp_utc)

    ledger_path = Path(path)
    existing = load_specimen_twin_record(ledger_path)

    corrected_stiffness: float | None = None
    if k_meas is not None and k_fix is not None:
        corrected_stiffness = 1.0 / ((1.0 / k_meas) - (1.0 / k_fix))

    events = list(existing.events)
    _append_event(
        events,
        event_kind="physical_test",
        timestamp_utc=stamp,
        artifact_sha256=None,
        summary={
            "role": coupon_role.value,
            "measured_stiffness_n_per_mm": k_meas,
            "measurement_std_n_per_mm": k_std,
            "fixture_stiffness_n_per_mm": k_fix,
            "corrected_specimen_stiffness_n_per_mm": corrected_stiffness,
            "cycles_to_failure": cycles,
            "stress_amplitude_mpa": stress_amp,
            "load_ratio": r_ratio,
            "notes": notes,
            "experimental_validation_tier": "UNVALIDATED",
        },
    )

    record = _finalize_record(
        serial_number=existing.serial_number,
        nominal_geometry_id=existing.nominal_geometry_id,
        nominal_brief_sha256=existing.nominal_brief_sha256,
        manufacturing_metadata=existing.manufacturing_metadata,
        latest_overall_status=existing.latest_overall_status,
        latest_as_built_stiffness_n_per_mm=(
            existing.latest_as_built_stiffness_n_per_mm
        ),
        latest_fatigue_criticality_index_mpa_sqrt_m=(
            existing.latest_fatigue_criticality_index_mpa_sqrt_m
        ),
        events=events,
    )
    _write_json_atomic(ledger_path, record.document())
    return record


def verify_specimen_twin_record(doc: Mapping[str, Any]) -> tuple[bool, tuple[str, ...]]:
    """Verify schema, hash-chained events, top-level receipt, and epistemic cap."""
    if not isinstance(doc, Mapping):
        return False, ("specimen twin record must be a mapping",)
    errors: list[str] = []

    has_all, no_extra = _validate_key_set(
        set(doc.keys()), _RECORD_KEYS, "specimen twin record", errors
    )

    if doc.get("schema") != SPECIMEN_TWIN_SCHEMA:
        errors.append(
            f"invalid schema {doc.get('schema')!r}; expected {SPECIMEN_TWIN_SCHEMA!r}"
        )

    raw_serial = doc.get("serial_number")
    if not isinstance(raw_serial, str):
        errors.append("serial_number must be a string")
    else:
        try:
            validate_serial_number(raw_serial)
        except AsBuiltError as exc:
            errors.append(str(exc))

    for str_key in ("nominal_geometry_id", "nominal_brief_sha256"):
        val = doc.get(str_key)
        if not isinstance(val, str) or not val.strip():
            errors.append(f"{str_key} must be a non-empty string")

    meta = doc.get("manufacturing_metadata")
    if not isinstance(meta, Mapping):
        errors.append("manufacturing_metadata must be a mapping")
    else:
        for k in sorted(meta.keys(), key=repr):
            v = meta[k]
            if not isinstance(k, str) or not k.strip():
                errors.append(
                    f"manufacturing_metadata key {k!r} must be a non-empty string"
                )
            if not isinstance(v, str):
                errors.append(f"manufacturing_metadata[{k!r}] value must be a string")

    if doc.get("latest_overall_status") not in _VALID_LATEST_STATUSES:
        errors.append(
            f"invalid latest_overall_status {doc.get('latest_overall_status')!r}"
        )

    stiff = doc.get("latest_as_built_stiffness_n_per_mm")
    if stiff is not None:
        stiff_f: float | None = None
        if _is_real_number(stiff):
            try:
                stiff_f = float(stiff)
            except OverflowError:
                stiff_f = None
        if stiff_f is None or not math.isfinite(stiff_f) or stiff_f <= 0.0:
            errors.append(
                "latest_as_built_stiffness_n_per_mm must be a positive finite number or None"
            )

    crit = doc.get("latest_fatigue_criticality_index_mpa_sqrt_m")
    if crit is not None:
        crit_f: float | None = None
        if _is_real_number(crit):
            try:
                crit_f = float(crit)
            except OverflowError:
                crit_f = None
        if crit_f is None or not math.isfinite(crit_f) or crit_f < 0.0:
            errors.append(
                "latest_fatigue_criticality_index_mpa_sqrt_m must be a non-negative "
                "finite number or None"
            )

    claim = doc.get("claim")
    if not isinstance(claim, Mapping):
        errors.append("claim must be a mapping")
    else:
        _validate_key_set(set(claim.keys()), _CLAIM_KEYS, "claim", errors)
        if claim.get("numerical_only") is not True:
            errors.append("claim.numerical_only must be True")
        if claim.get("experimental_validation_tier") != "UNVALIDATED":
            errors.append("claim.experimental_validation_tier must be 'UNVALIDATED'")
        if claim.get("absolute_fatigue_life_claimed") is not False:
            errors.append("claim.absolute_fatigue_life_claimed must be False")
        scope = claim.get("scope")
        if not isinstance(scope, str) or not scope.strip():
            errors.append("claim.scope must be a non-empty string")

    events = doc.get("events")
    physical_count_from_events = 0
    if not isinstance(events, list) or not events:
        errors.append("events must be a non-empty list")
    else:
        prev_sha = "GENESIS"
        for expected_i, ev in enumerate(events):
            label = f"events[{expected_i}]"
            if not isinstance(ev, Mapping):
                errors.append(f"{label} must be a mapping")
                prev_sha = ""
                continue
            ev_has_all, ev_no_extra = _validate_key_set(
                set(ev.keys()), _EVENT_KEYS, label, errors
            )
            ev_idx = ev.get("index")
            if (
                isinstance(ev_idx, bool)
                or not isinstance(ev_idx, int)
                or ev_idx != expected_i
            ):
                errors.append(f"{label}.index must be {expected_i}")
            ev_kind = ev.get("event_kind")
            if ev_kind not in _VALID_EVENT_KINDS:
                errors.append(f"{label}.event_kind {ev_kind!r} is invalid")
            elif ev_kind == "physical_test":
                physical_count_from_events += 1

            ev_ts = ev.get("timestamp_utc")
            if not isinstance(ev_ts, str) or not ev_ts.strip():
                errors.append(f"{label}.timestamp_utc must be a non-empty string")

            art_sha = ev.get("artifact_sha256")
            if art_sha is not None and (
                not isinstance(art_sha, str) or not art_sha.strip()
            ):
                errors.append(
                    f"{label}.artifact_sha256 must be a non-empty string or None"
                )

            ev_summary = ev.get("summary")
            if not isinstance(ev_summary, Mapping):
                errors.append(f"{label}.summary must be a mapping")

            ev_prev = ev.get("prev_event_sha256")
            if expected_i == 0:
                if not _ascii_text_matches("GENESIS", ev_prev):
                    errors.append(f"{label}.prev_event_sha256 must be 'GENESIS'")
            else:
                if not prev_sha or not _digest_matches(prev_sha, ev_prev):
                    errors.append(
                        f"{label}.prev_event_sha256 does not match prior event_sha256"
                    )

            raw_ev_sha = ev.get("event_sha256")
            if not isinstance(raw_ev_sha, str) or not _SHA256_RE.fullmatch(raw_ev_sha):
                errors.append(
                    f"{label}.event_sha256 must be a 64-character lowercase hex digest"
                )
                prev_sha = ""
            else:
                if ev_has_all and ev_no_extra:
                    ev_payload = {
                        "index": ev_idx,
                        "event_kind": ev_kind,
                        "timestamp_utc": ev_ts,
                        "artifact_sha256": art_sha,
                        "summary": ev_summary,
                        "prev_event_sha256": ev_prev,
                    }
                    try:
                        expected_ev_sha = _sha256_canonical(ev_payload)
                    except (ContractValidationError, TypeError, ValueError) as exc:
                        errors.append(f"{label} is not canonical JSON: {exc}")
                    else:
                        if not _digest_matches(expected_ev_sha, raw_ev_sha):
                            errors.append(
                                f"{label}.event_sha256 mismatch (expected "
                                f"{expected_ev_sha}, got {raw_ev_sha!r})"
                            )
                prev_sha = raw_ev_sha

    phys_recorded = doc.get("physical_tests_recorded")
    if (
        isinstance(phys_recorded, bool)
        or not isinstance(phys_recorded, int)
        or phys_recorded < 0
    ):
        errors.append("physical_tests_recorded must be a non-negative integer")
    elif (
        isinstance(events, list)
        and events
        and phys_recorded != physical_count_from_events
    ):
        errors.append(
            f"physical_tests_recorded ({phys_recorded}) does not match count of "
            f"physical_test events ({physical_count_from_events})"
        )

    raw_receipt = doc.get("receipt_sha256")
    if not isinstance(raw_receipt, str) or not _SHA256_RE.fullmatch(raw_receipt):
        errors.append("receipt_sha256 must be a 64-character lowercase hex digest")
    elif has_all and no_extra:
        unsigned = {k: v for k, v in doc.items() if k != "receipt_sha256"}
        try:
            expected_receipt = _sha256_canonical(unsigned)
        except (ContractValidationError, TypeError, ValueError) as exc:
            errors.append(f"specimen twin record is not canonical JSON: {exc}")
        else:
            if not _digest_matches(expected_receipt, raw_receipt):
                errors.append(
                    f"receipt_sha256 mismatch (expected {expected_receipt}, "
                    f"got {raw_receipt!r})"
                )

    return len(errors) == 0, tuple(errors)


def load_specimen_twin_record(path: Path | str) -> SpecimenTwinRecord:
    """Load and cryptographically verify a specimen twin ledger JSON file."""
    ledger_path = Path(path)
    if not ledger_path.is_file():
        raise AsBuiltError(f"Specimen twin ledger not found: {ledger_path}")
    try:
        raw_bytes = ledger_path.read_bytes()
        parsed = strict_json_loads(raw_bytes)
    except (
        OSError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        ContractValidationError,
    ) as exc:
        raise AsBuiltError(
            f"Failed to parse specimen twin ledger {ledger_path}: {exc}"
        ) from exc

    if not isinstance(parsed, Mapping):
        raise AsBuiltError("Specimen twin ledger root JSON value must be an object")

    doc_map = cast(Mapping[str, Any], parsed)
    ok, errors = verify_specimen_twin_record(doc_map)
    if not ok:
        raise AsBuiltError(
            f"Specimen twin ledger failed verification: {'; '.join(errors)}"
        )

    raw_events = cast(list[Mapping[str, Any]], doc_map["events"])
    events_tuple = tuple(
        SpecimenEvent(
            index=int(ev["index"]),
            event_kind=cast(SpecimenEventKind, ev["event_kind"]),
            timestamp_utc=str(ev["timestamp_utc"]),
            artifact_sha256=(
                None if ev["artifact_sha256"] is None else str(ev["artifact_sha256"])
            ),
            summary=_deep_copy_json_mapping(cast(Mapping[str, Any], ev["summary"])),
            prev_event_sha256=str(ev["prev_event_sha256"]),
            event_sha256=str(ev["event_sha256"]),
        )
        for ev in raw_events
    )
    raw_meta = cast(Mapping[str, str], doc_map["manufacturing_metadata"])
    raw_claim = cast(Mapping[str, Any], doc_map["claim"])
    raw_stiff = cast(float | int | None, doc_map["latest_as_built_stiffness_n_per_mm"])
    raw_crit = cast(
        float | int | None, doc_map["latest_fatigue_criticality_index_mpa_sqrt_m"]
    )
    return SpecimenTwinRecord(
        schema=str(doc_map["schema"]),
        serial_number=str(doc_map["serial_number"]),
        nominal_geometry_id=str(doc_map["nominal_geometry_id"]),
        nominal_brief_sha256=str(doc_map["nominal_brief_sha256"]),
        manufacturing_metadata={str(k): str(v) for k, v in sorted(raw_meta.items())},
        latest_overall_status=cast(
            SpecimenLatestStatus, doc_map["latest_overall_status"]
        ),
        latest_as_built_stiffness_n_per_mm=(
            None if raw_stiff is None else float(raw_stiff)
        ),
        latest_fatigue_criticality_index_mpa_sqrt_m=(
            None if raw_crit is None else float(raw_crit)
        ),
        physical_tests_recorded=int(doc_map["physical_tests_recorded"]),
        events=events_tuple,
        claim=_deep_copy_json_mapping(raw_claim),
        receipt_sha256=str(doc_map["receipt_sha256"]),
    )


__all__ = (
    "SPECIMEN_TWIN_FILENAME",
    "SPECIMEN_TWIN_SCHEMA",
    "SPECIMEN_TWIN_SCOPE",
    "SpecimenEvent",
    "SpecimenEventKind",
    "SpecimenLatestStatus",
    "SpecimenTwinRecord",
    "create_or_update_specimen_twin",
    "load_specimen_twin_record",
    "record_physical_test_event",
    "validate_serial_number",
    "verify_specimen_twin_record",
)
