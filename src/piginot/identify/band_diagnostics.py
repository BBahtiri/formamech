"""Band-width and signed-torque identifiability diagnostics for robot digital twins.

Audits prediction-band reports (coverage inside stated bands, band-width
informativeness against angular/linear thresholds, and missing-band motions)
alongside raw joint-log CSV headers and signed torque bidirectionality.

This is a numerical diagnostic over reported motion bands and logged telemetry:
it never invokes ``joint_drives.read_joint_log(..., needs_torque=False)`` and
never claims experimental validation under ASME V&V 10.
"""

from __future__ import annotations

import csv
import hashlib
import hmac
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

from piginot.contracts.canonical import canonical_json_bytes, strict_json_loads
from piginot.contracts.errors import ContractValidationError
from piginot.identify.contracts import ObservationError

BAND_IDENTIFIABILITY_SCHEMA: Final[str] = "formamech.band-identifiability-audit-v1"
BAND_IDENTIFIABILITY_FILENAME: Final[str] = (
    "identification/band_identifiability_audit.json"
)
DEFAULT_MAX_INFORMATIVE_BAND_DEG: Final[float] = 45.0
DEFAULT_MAX_INFORMATIVE_BAND_MM: Final[float] = 10.0
DEFAULT_MAX_OUTSIDE_SHARE: Final[float] = 0.05
DEFAULT_MIN_SIGN_SHARE: Final[float] = 0.05
BAND_AUDIT_SCOPE: Final[str] = (
    "Diagnostic audit of prediction-band coverage, width informativeness, "
    "missing bands, and presence or bidirectionality of signed torque "
    "telemetry. Numerical diagnostic only; not an experimental validation."
)

JointUnit = Literal["deg", "rad", "mm", "m"]
TorqueStatus = Literal["present", "missing", "unidirectional_only", "not_provided"]
OverallAuditStatus = Literal[
    "INFORMATIVE_AND_IDENTIFIABLE",
    "COVERAGE_OR_WIDTH_DEFICIENT",
    "CAUSE_UNIDENTIFIABLE",
]

_VALID_JOINT_UNITS: Final[frozenset[str]] = frozenset({"deg", "rad", "mm", "m"})
_VALID_TORQUE_STATUSES: Final[frozenset[str]] = frozenset(
    {"present", "missing", "unidirectional_only", "not_provided"}
)
_VALID_OVERALL_STATUSES: Final[frozenset[str]] = frozenset(
    {
        "INFORMATIVE_AND_IDENTIFIABLE",
        "COVERAGE_OR_WIDTH_DEFICIENT",
        "CAUSE_UNIDENTIFIABLE",
    }
)
_REQUIRED_REPORT_KEYS: Final[frozenset[str]] = frozenset(
    {
        "schema",
        "overall_status",
        "thresholds",
        "motions_audited",
        "missing_band_motions",
        "findings",
        "outside_band_joints",
        "uninformatively_wide_joints",
        "torque_audit",
        "recommended_measurements",
        "claim",
        "receipt_sha256",
    }
)

_FM_Q_COL: Final[re.Pattern[str]] = re.compile(r"^q_(.+)_(rad|deg|m|mm)$")
_FM_TAU_COL: Final[re.Pattern[str]] = re.compile(r"^tau_(.+)_(nm|n)$")
_GEN_TAU_PREFIX: Final[re.Pattern[str]] = re.compile(
    r"^(?:tau|torque|effort)_(.+)$", re.IGNORECASE
)
_GEN_TAU_SUFFIX: Final[re.Pattern[str]] = re.compile(
    r"^(.+)_(?:tau|torque|effort)$", re.IGNORECASE
)
_GEN_POS_PREFIX: Final[re.Pattern[str]] = re.compile(
    r"^(?:pos|position|angle|q)_(.+)$", re.IGNORECASE
)
_GEN_POS_SUFFIX: Final[re.Pattern[str]] = re.compile(
    r"^(.+)_(?:pos|position|angle)$", re.IGNORECASE
)
_GEN_JOINT_COL: Final[re.Pattern[str]] = re.compile(r"^joint[_-]?(.+)$", re.IGNORECASE)
_GENERIC_POS_TOKENS: Final[tuple[str, ...]] = (
    "pos",
    "position",
    "angle",
    "q_",
    "joint",
)
_NON_POS_TOKENS: Final[frozenset[str]] = frozenset(
    {
        "cmd",
        "command",
        "target",
        "ref",
        "setpoint",
        "error",
        "err",
        "mode",
        "status",
        "state",
        "enable",
        "enabled",
        "flag",
        "limit",
        "max",
        "min",
        "nominal",
        "rated",
        "peak",
        "bound",
        "thresh",
        "threshold",
        "scale",
        "gain",
        "offset",
        "bias",
        "vel",
        "velocity",
        "speed",
        "rate",
        "acc",
        "accel",
        "acceleration",
        "dq",
        "ddq",
        "omega",
        "torque",
        "tau",
        "effort",
        "current",
        "curr",
        "load",
        "pwm",
        "temp",
        "temperature",
        "volt",
        "voltage",
        "power",
    }
)
_TORQUE_METADATA_TOKENS: Final[frozenset[str]] = frozenset(
    {
        "limit",
        "max",
        "min",
        "cap",
        "bound",
        "threshold",
        "cmd",
        "command",
        "target",
        "ref",
        "setpoint",
        "unit",
        "units",
        "scale",
        "rms",
        "std",
        "sigma",
        "error",
        "err",
    }
)
_SIGN_EPS: Final[float] = 1.0e-9
_TOL: Final[float] = 1.0e-12


@dataclass(frozen=True, slots=True)
class JointBandFinding:
    """Band coverage and width audit result for one joint in one motion."""

    motion: str
    joint: str
    share_inside: float
    outside_share: float
    widest_band: float
    band_unit: str
    threshold: float
    largest_off_command: float | None
    flags: tuple[str, ...]

    def document(self) -> dict[str, Any]:
        return {
            "motion": self.motion,
            "joint": self.joint,
            "share_inside": self.share_inside,
            "outside_share": self.outside_share,
            "widest_band": self.widest_band,
            "band_unit": self.band_unit,
            "threshold": self.threshold,
            "largest_off_command": self.largest_off_command,
            "flags": list(self.flags),
        }


@dataclass(frozen=True, slots=True)
class TorqueAuditSummary:
    """Presence and sign-reversal summary from raw joint-log CSV inspection."""

    status: TorqueStatus
    log_format: str | None
    joints_audited: tuple[str, ...]
    joints_missing_torque: tuple[str, ...]
    joints_unidirectional_torque: tuple[str, ...]
    minority_sign_share_by_joint: Mapping[str, float]

    def document(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "log_format": self.log_format,
            "joints_audited": list(self.joints_audited),
            "joints_missing_torque": list(self.joints_missing_torque),
            "joints_unidirectional_torque": list(self.joints_unidirectional_torque),
            "minority_sign_share_by_joint": dict(self.minority_sign_share_by_joint),
        }


@dataclass(frozen=True, slots=True)
class BandIdentifiabilityReport:
    """Cryptographically signed band-width and torque-identifiability audit."""

    schema: str
    overall_status: OverallAuditStatus
    thresholds: Mapping[str, Any]
    motions_audited: tuple[str, ...]
    missing_band_motions: tuple[str, ...]
    findings: tuple[JointBandFinding, ...]
    outside_band_joints: tuple[dict[str, Any], ...]
    uninformatively_wide_joints: tuple[dict[str, Any], ...]
    torque_audit: TorqueAuditSummary
    recommended_measurements: tuple[str, ...]
    claim: Mapping[str, Any]
    receipt_sha256: str

    def document(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "overall_status": self.overall_status,
            "thresholds": dict(self.thresholds),
            "motions_audited": list(self.motions_audited),
            "missing_band_motions": list(self.missing_band_motions),
            "findings": [finding.document() for finding in self.findings],
            "outside_band_joints": [dict(item) for item in self.outside_band_joints],
            "uninformatively_wide_joints": [
                dict(item) for item in self.uninformatively_wide_joints
            ],
            "torque_audit": self.torque_audit.document(),
            "recommended_measurements": list(self.recommended_measurements),
            "claim": dict(self.claim),
            "receipt_sha256": self.receipt_sha256,
        }


def _require_finite_float(
    value: object,
    name: str,
    *,
    positive: bool = False,
    non_negative: bool = False,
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


def _validate_thresholds(
    *,
    max_informative_band_deg: float,
    max_informative_band_mm: float,
    max_outside_share: float,
    min_sign_share: float,
) -> tuple[float, float, float, float]:
    deg_limit = _require_finite_float(
        max_informative_band_deg, "max_informative_band_deg", positive=True
    )
    mm_limit = _require_finite_float(
        max_informative_band_mm, "max_informative_band_mm", positive=True
    )
    out_share = _require_finite_float(
        max_outside_share, "max_outside_share", non_negative=True
    )
    if out_share > 1.0:
        raise ObservationError("max_outside_share must be in [0.0, 1.0]")
    sign_share = _require_finite_float(min_sign_share, "min_sign_share", positive=True)
    if sign_share > 0.5:
        raise ObservationError("min_sign_share must be in (0.0, 0.5]")
    return deg_limit, mm_limit, out_share, sign_share


def _validate_joint_units(
    joint_units: Mapping[str, JointUnit] | None,
) -> dict[str, JointUnit]:
    if joint_units is None:
        return {}
    if not isinstance(joint_units, Mapping):
        raise ObservationError("joint_units must be a mapping")
    validated: dict[str, JointUnit] = {}
    for joint, unit in joint_units.items():
        if not isinstance(joint, str) or not joint.strip():
            raise ObservationError("joint_units keys must be non-empty strings")
        if not isinstance(unit, str) or unit not in _VALID_JOINT_UNITS:
            raise ObservationError(
                f"joint {joint!r}: unit must be one of {sorted(_VALID_JOINT_UNITS)}"
            )
        validated[joint] = unit
    return validated


def _load_report_doc(report_path: Path) -> Mapping[str, Any]:
    path = Path(report_path)
    if not path.is_file():
        raise ObservationError(f"report file does not exist: {path}")
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ObservationError(f"could not read report file {path}: {exc}") from exc
    try:
        parsed = strict_json_loads(raw)
    except (ContractValidationError, ValueError) as exc:
        raise ObservationError(f"invalid JSON in report file {path}: {exc}") from exc
    if not isinstance(parsed, Mapping):
        raise ObservationError(f"report file {path} must contain a JSON object")
    return parsed


def _read_csv_headers_and_rows(csv_path: Path) -> tuple[list[str], list[list[str]]]:
    path = Path(csv_path)
    if not path.is_file():
        raise ObservationError(f"joint log CSV does not exist: {path}")
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ObservationError(f"could not read joint log CSV {path}: {exc}") from exc

    data_lines = [
        line
        for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not data_lines:
        raise ObservationError(f"joint log CSV has no header or data rows: {path}")

    rows = list(csv.reader(data_lines))
    headers = [cell.strip() for cell in rows[0]]
    if not headers or any(not name for name in headers):
        raise ObservationError(f"joint log CSV has empty column name(s): {path}")
    if len(set(headers)) != len(headers):
        raise ObservationError(f"joint log CSV has duplicate column name(s): {path}")

    data_rows = rows[1:]
    if not data_rows:
        raise ObservationError(f"joint log CSV has no data rows: {path}")

    expected_cols = len(headers)
    for row_index, row in enumerate(data_rows, start=2):
        if len(row) != expected_cols:
            raise ObservationError(
                f"joint log CSV {path} row {row_index} has {len(row)} columns, "
                f"expected {expected_cols}"
            )
    return headers, data_rows


_NON_POS_SUFFIXES: Final[tuple[str, ...]] = (
    "_vel",
    "_velocity",
    "_acc",
    "_accel",
    "_acceleration",
    "_speed",
    "_curr",
    "_current",
    "_temp",
)


def _is_torque_metadata_suffix(suffix: str) -> bool:
    tokens = [part for part in re.split(r"[_-]+", suffix.lower()) if part]
    return not tokens or any(token in _TORQUE_METADATA_TOKENS for token in tokens)


def _has_non_pos_token(text: str) -> bool:
    tokens = [part for part in re.split(r"[_-]+", text.lower()) if part]
    return any(token in _NON_POS_TOKENS for token in tokens)


def _classify_generic_torque_joint(col: str) -> str | None:
    lowered = col.lower()
    if lowered in {"torque", "tau", "effort"}:
        return "all"
    for pattern in (_GEN_TAU_PREFIX, _GEN_TAU_SUFFIX):
        if match := pattern.match(col):
            joint = match.group(1).strip()
            if joint and not _is_torque_metadata_suffix(joint):
                return joint
    return None


def _classify_generic_position_joint(col: str) -> str | None:
    lowered = col.lower()
    if lowered.endswith(_NON_POS_SUFFIXES):
        return None
    if match := _GEN_POS_PREFIX.match(col):
        joint = match.group(1).strip()
        return None if not joint or _has_non_pos_token(joint) else joint
    if match := _GEN_POS_SUFFIX.match(col):
        joint = match.group(1).strip()
        return None if not joint or _has_non_pos_token(joint) else joint
    if lowered in {"pos", "position", "angle"}:
        return "all"
    if match := _GEN_JOINT_COL.match(col):
        joint = match.group(1).strip()
        return None if not joint or _has_non_pos_token(joint) else joint
    if any(token in lowered for token in _GENERIC_POS_TOKENS):
        return None if _has_non_pos_token(col) else col
    return None


def _classify_csv_columns(
    headers: Sequence[str],
) -> tuple[str, tuple[str, ...], tuple[str, ...], dict[str, int]]:
    fm_pos: dict[str, int] = {}
    fm_tau: dict[str, int] = {}
    gen_tau_candidates: dict[str, int] = {}
    for idx, col in enumerate(headers):
        if m_q := _FM_Q_COL.match(col):
            fm_pos[m_q.group(1)] = idx
        elif m_tau := _FM_TAU_COL.match(col):
            fm_tau[m_tau.group(1)] = idx
        elif (gen_joint := _classify_generic_torque_joint(col)) is not None:
            gen_tau_candidates[gen_joint] = idx

    if fm_pos or fm_tau:
        # Also accept generic torque headers matching discovered FormaMech joints
        # (e.g., q_j1_rad paired with torque_j1, j1_torque, tau_j1, or effort_j1).
        for joint, idx in gen_tau_candidates.items():
            if joint in fm_pos and joint not in fm_tau:
                fm_tau[joint] = idx
        audited = tuple(sorted(set(fm_pos) | set(fm_tau)))
        missing = tuple(joint for joint in audited if joint not in fm_tau)
        return "formamech_joint_log", audited, missing, fm_tau

    gen_pos: dict[str, int] = {}
    gen_tau: dict[str, int] = dict(gen_tau_candidates)
    for idx, col in enumerate(headers):
        if _classify_generic_torque_joint(col) is not None:
            continue
        if (pos_joint := _classify_generic_position_joint(col)) is not None:
            gen_pos[pos_joint] = idx

    if not gen_pos and not gen_tau:
        raise ObservationError("CSV contains neither position nor torque joint columns")

    if not gen_tau:
        audited = tuple(sorted(gen_pos)) if gen_pos else ("all",)
        return "motor_state_csv", audited, audited, {}

    audited = tuple(sorted(set(gen_pos) | set(gen_tau)))
    missing = tuple(joint for joint in audited if joint not in gen_tau)
    return "motor_state_csv", audited, missing, gen_tau


def inspect_joint_log_torque(
    csv_path: Path, *, min_sign_share: float = DEFAULT_MIN_SIGN_SHARE
) -> TorqueAuditSummary:
    """Inspect raw CSV headers and signed torque samples without silent zero-fill."""
    sign_threshold = _require_finite_float(
        min_sign_share, "min_sign_share", positive=True
    )
    if sign_threshold > 0.5:
        raise ObservationError("min_sign_share must be in (0.0, 0.5]")

    headers, data_rows = _read_csv_headers_and_rows(csv_path)
    log_format, joints_audited, joints_missing, torque_cols = _classify_csv_columns(
        headers
    )

    minority_by_joint: dict[str, float] = {}
    unidirectional: list[str] = []
    for joint, col_idx in sorted(torque_cols.items()):
        n_pos = 0
        n_neg = 0
        for row_idx, row in enumerate(data_rows, start=2):
            raw_cell = row[col_idx].strip()
            try:
                val = float(raw_cell)
            except ValueError as exc:
                raise ObservationError(
                    f"non-numeric torque value {raw_cell!r} for joint {joint!r} "
                    f"at row {row_idx}"
                ) from exc
            if not math.isfinite(val):
                raise ObservationError(
                    f"non-finite torque value {raw_cell!r} for joint {joint!r} "
                    f"at row {row_idx}"
                )
            if val > _SIGN_EPS:
                n_pos += 1
            elif val < -_SIGN_EPS:
                n_neg += 1

        n_nz = n_pos + n_neg
        minority_share = 0.0 if n_nz == 0 else min(n_pos, n_neg) / n_nz
        minority_by_joint[joint] = minority_share
        if minority_share < sign_threshold:
            unidirectional.append(joint)

    status: TorqueStatus
    if joints_missing or not torque_cols:
        status = "missing"
    elif unidirectional:
        status = "unidirectional_only"
    else:
        status = "present"

    return TorqueAuditSummary(
        status=status,
        log_format=log_format,
        joints_audited=joints_audited,
        joints_missing_torque=joints_missing,
        joints_unidirectional_torque=tuple(sorted(unidirectional)),
        minority_sign_share_by_joint=minority_by_joint,
    )


def _extract_motion_band_inputs(
    *,
    report_doc: Mapping[str, Any] | None,
    motions: Mapping[str, Mapping[str, Any]] | None,
    expected_motions: Sequence[str],
) -> tuple[tuple[str, ...], dict[str, Any]]:
    if isinstance(expected_motions, (str, bytes)):
        raise ObservationError("expected_motions must be a sequence of motion names")
    expected_set: set[str] = set()
    for name in expected_motions:
        if not isinstance(name, str) or not name.strip():
            raise ObservationError("expected_motions entries must be non-empty strings")
        expected_set.add(name)

    band_map: dict[str, Any] = {}
    if report_doc is not None:
        if not isinstance(report_doc, Mapping):
            raise ObservationError("report_doc must be a mapping")
        numbers = report_doc.get("numbers")
        if numbers is not None:
            if not isinstance(numbers, Mapping):
                raise ObservationError("report_doc.numbers must be a mapping")
            motions_block = numbers.get("motions")
            if motions_block is not None:
                if not isinstance(motions_block, Mapping):
                    raise ObservationError(
                        "report_doc.numbers.motions must be a mapping"
                    )
                peak_mpa = motions_block.get("peak_mpa")
                if isinstance(peak_mpa, Mapping):
                    expected_set.update(str(k) for k in peak_mpa.keys())
                raw_band = motions_block.get("band")
                if raw_band is not None:
                    if not isinstance(raw_band, Mapping):
                        raise ObservationError(
                            "report_doc.numbers.motions.band must be a mapping"
                        )
                    band_map.update(raw_band)

        checks = report_doc.get("checks")
        if isinstance(checks, Sequence) and not isinstance(checks, (str, bytes)):
            for check in checks:
                if not isinstance(check, Mapping):
                    continue
                val = check.get("value")
                if not isinstance(val, Mapping):
                    continue
                not_inside = val.get("motions_not_inside")
                if isinstance(not_inside, Sequence) and not isinstance(
                    not_inside, (str, bytes)
                ):
                    expected_set.update(str(item) for item in not_inside)

    if motions is not None:
        if not isinstance(motions, Mapping):
            raise ObservationError("motions must be a mapping")
        band_map.update(motions)

    expected_set.update(str(k) for k in band_map.keys())
    return tuple(sorted(expected_set)), band_map


def _convert_band_to_report_unit(
    unit: JointUnit, *, deg_limit: float, mm_limit: float
) -> tuple[float, str, float]:
    if unit == "deg":
        return 1.0, "deg", deg_limit
    if unit == "rad":
        return 180.0 / math.pi, "deg", deg_limit
    if unit == "mm":
        return 1.0, "mm", mm_limit
    return 1000.0, "mm", mm_limit


def _is_missing_band_entry(entry: Any) -> bool:
    if entry is None or not isinstance(entry, Mapping) or not entry:
        return True
    if bool(entry.get("no_band")) or entry.get("status") == "no_band":
        return True
    share_map = entry.get("share_of_the_run_inside")
    wide_map = entry.get("widest_band")
    return (
        not isinstance(share_map, Mapping)
        or not isinstance(wide_map, Mapping)
        or not share_map
        or not wide_map
    )


def _audit_motion_bands(
    *,
    motions_audited: tuple[str, ...],
    band_map: Mapping[str, Any],
    unit_map: Mapping[str, JointUnit],
    deg_limit: float,
    mm_limit: float,
    max_outside_share: float,
) -> tuple[tuple[str, ...], tuple[JointBandFinding, ...]]:
    missing_motions: list[str] = []
    findings: list[JointBandFinding] = []

    for motion in motions_audited:
        entry = band_map.get(motion)
        if not isinstance(entry, Mapping) or _is_missing_band_entry(entry):
            missing_motions.append(motion)
            continue

        share_map: Mapping[str, Any] = entry["share_of_the_run_inside"]
        wide_map: Mapping[str, Any] = entry["widest_band"]
        if set(share_map.keys()) != set(wide_map.keys()):
            raise ObservationError(
                f"motion {motion!r}: joints in share_of_the_run_inside and "
                "widest_band do not match"
            )

        off_map = entry.get("largest_off_command")
        if off_map is not None and not isinstance(off_map, Mapping):
            raise ObservationError(
                f"motion {motion!r}: largest_off_command must be a mapping"
            )

        for joint in sorted(share_map.keys(), key=repr):
            if not isinstance(joint, str) or not joint.strip():
                raise ObservationError(
                    f"motion {motion!r}: joint keys must be non-empty strings"
                )
            share_inside = _require_finite_float(
                share_map[joint], f"{motion}.{joint}.share_of_the_run_inside"
            )
            if share_inside < 0.0 or share_inside > 1.0:
                raise ObservationError(
                    f"{motion}.{joint}.share_of_the_run_inside must be in [0.0, 1.0]"
                )
            outside_share = max(0.0, min(1.0, 1.0 - share_inside))
            raw_wide = _require_finite_float(
                wide_map[joint], f"{motion}.{joint}.widest_band", non_negative=True
            )
            unit = unit_map.get(joint, "deg")
            scale, band_unit, threshold = _convert_band_to_report_unit(
                unit, deg_limit=deg_limit, mm_limit=mm_limit
            )
            widest_band = raw_wide * scale

            largest_off: float | None = None
            if off_map is not None and joint in off_map and off_map[joint] is not None:
                largest_off = (
                    _require_finite_float(
                        off_map[joint],
                        f"{motion}.{joint}.largest_off_command",
                        non_negative=True,
                    )
                    * scale
                )

            flags: list[str] = []
            if outside_share > max_outside_share + _TOL:
                flags.append("OUTSIDE_BAND")
            if widest_band > threshold + _TOL:
                flags.append("UNINFORMATIVE_WIDE")

            findings.append(
                JointBandFinding(
                    motion=motion,
                    joint=joint,
                    share_inside=share_inside,
                    outside_share=outside_share,
                    widest_band=widest_band,
                    band_unit=band_unit,
                    threshold=threshold,
                    largest_off_command=largest_off,
                    flags=tuple(flags),
                )
            )

    findings.sort(key=lambda item: (item.motion, item.joint))
    return tuple(sorted(missing_motions)), tuple(findings)


def _build_recommendations(
    *,
    torque_audit: TorqueAuditSummary,
    min_sign_share: float,
    outside_band_joints: tuple[dict[str, Any], ...],
    uninformatively_wide_joints: tuple[dict[str, Any], ...],
    missing_band_motions: tuple[str, ...],
) -> tuple[str, ...]:
    recs: list[str] = []
    if torque_audit.status == "missing":
        missing_names = ", ".join(torque_audit.joints_missing_torque) or "all joints"
        recs.append(
            f"Record signed joint torque (tau_<joint>_nm) alongside link position "
            f"for {missing_names} so friction, backlash, and compliance causes "
            f"can be separated."
        )
    elif torque_audit.status == "unidirectional_only":
        uni_names = ", ".join(torque_audit.joints_unidirectional_torque)
        recs.append(
            f"Run bidirectional torque reversals (at least {min_sign_share:.1%} "
            f"of nonzero samples in each sign) via robotics.design_joint_excitation "
            f"for {uni_names}."
        )
    if uninformatively_wide_joints:
        top = uninformatively_wide_joints[0]
        recs.append(
            f"Prediction band is uninformatively wide despite coverage "
            f"(widest: {top['joint']} in {top['motion']} at "
            f"{top['widest_band']:.2f} {top['band_unit']} > "
            f"{top['threshold']:.2f} {top['band_unit']}); run tighter drive/payload "
            f"calibration or excitation measurements."
        )
    if missing_band_motions:
        recs.append(
            f"Supply usable prediction bands (via joint friction or drive fit "
            f"and mass verification) for missing-band motion(s): "
            f"{', '.join(missing_band_motions)}."
        )
    if outside_band_joints:
        worst = outside_band_joints[0]
        recs.append(
            f"Reduce out-of-band excursion (worst: {worst['joint']} in "
            f"{worst['motion']} with outside_share={worst['outside_share']:.3f}) "
            f"by updating drive/inertia parameters or re-running band prediction."
        )
    return tuple(recs)


def audit_band_identifiability(
    *,
    report_doc: Mapping[str, Any] | None = None,
    report_path: Path | None = None,
    motions: Mapping[str, Mapping[str, Any]] | None = None,
    expected_motions: Sequence[str] = (),
    joint_log_path: Path | None = None,
    joint_units: Mapping[str, JointUnit] | None = None,
    max_informative_band_deg: float = DEFAULT_MAX_INFORMATIVE_BAND_DEG,
    max_informative_band_mm: float = DEFAULT_MAX_INFORMATIVE_BAND_MM,
    max_outside_share: float = DEFAULT_MAX_OUTSIDE_SHARE,
    min_sign_share: float = DEFAULT_MIN_SIGN_SHARE,
) -> BandIdentifiabilityReport:
    """Audit prediction-band coverage/width and raw signed-torque identifiability."""
    if (
        report_doc is None
        and report_path is None
        and motions is None
        and joint_log_path is None
    ):
        raise ObservationError(
            "at least one of report_doc, report_path, motions, or joint_log_path "
            "must be provided"
        )
    if report_doc is not None and report_path is not None:
        raise ObservationError("provide at most one of report_doc and report_path")

    deg_limit, mm_limit, out_limit, sign_limit = _validate_thresholds(
        max_informative_band_deg=max_informative_band_deg,
        max_informative_band_mm=max_informative_band_mm,
        max_outside_share=max_outside_share,
        min_sign_share=min_sign_share,
    )
    unit_map = _validate_joint_units(joint_units)

    resolved_doc = (
        _load_report_doc(report_path) if report_path is not None else report_doc
    )
    motions_audited, band_map = _extract_motion_band_inputs(
        report_doc=resolved_doc,
        motions=motions,
        expected_motions=expected_motions,
    )
    missing_band_motions, findings = _audit_motion_bands(
        motions_audited=motions_audited,
        band_map=band_map,
        unit_map=unit_map,
        deg_limit=deg_limit,
        mm_limit=mm_limit,
        max_outside_share=out_limit,
    )

    outside_findings = sorted(
        (f for f in findings if "OUTSIDE_BAND" in f.flags),
        key=lambda f: (-f.outside_share, f.motion, f.joint),
    )
    wide_findings = sorted(
        (f for f in findings if "UNINFORMATIVE_WIDE" in f.flags),
        key=lambda f: (-f.widest_band, f.motion, f.joint),
    )
    outside_band_joints = tuple(f.document() for f in outside_findings)
    uninformatively_wide_joints = tuple(f.document() for f in wide_findings)

    if joint_log_path is not None:
        torque_audit = inspect_joint_log_torque(
            joint_log_path, min_sign_share=sign_limit
        )
    else:
        torque_audit = TorqueAuditSummary(
            status="not_provided",
            log_format=None,
            joints_audited=(),
            joints_missing_torque=(),
            joints_unidirectional_torque=(),
            minority_sign_share_by_joint={},
        )

    overall_status: OverallAuditStatus
    if torque_audit.status in ("missing", "unidirectional_only"):
        overall_status = "CAUSE_UNIDENTIFIABLE"
    elif outside_band_joints or uninformatively_wide_joints or missing_band_motions:
        overall_status = "COVERAGE_OR_WIDTH_DEFICIENT"
    else:
        overall_status = "INFORMATIVE_AND_IDENTIFIABLE"

    recommendations = _build_recommendations(
        torque_audit=torque_audit,
        min_sign_share=sign_limit,
        outside_band_joints=outside_band_joints,
        uninformatively_wide_joints=uninformatively_wide_joints,
        missing_band_motions=missing_band_motions,
    )
    thresholds_doc: dict[str, Any] = {
        "max_informative_band_deg": deg_limit,
        "max_informative_band_mm": mm_limit,
        "max_outside_share": out_limit,
        "min_sign_share": sign_limit,
    }
    claim_doc: dict[str, Any] = {
        "numerical_only": True,
        "experimental_validation_tier": "UNVALIDATED",
        "scope": BAND_AUDIT_SCOPE,
    }
    unsigned_doc: dict[str, Any] = {
        "schema": BAND_IDENTIFIABILITY_SCHEMA,
        "overall_status": overall_status,
        "thresholds": thresholds_doc,
        "motions_audited": list(motions_audited),
        "missing_band_motions": list(missing_band_motions),
        "findings": [f.document() for f in findings],
        "outside_band_joints": [dict(item) for item in outside_band_joints],
        "uninformatively_wide_joints": [
            dict(item) for item in uninformatively_wide_joints
        ],
        "torque_audit": torque_audit.document(),
        "recommended_measurements": list(recommendations),
        "claim": claim_doc,
    }
    receipt_sha256 = hashlib.sha256(canonical_json_bytes(unsigned_doc)).hexdigest()

    return BandIdentifiabilityReport(
        schema=BAND_IDENTIFIABILITY_SCHEMA,
        overall_status=overall_status,
        thresholds=thresholds_doc,
        motions_audited=motions_audited,
        missing_band_motions=missing_band_motions,
        findings=findings,
        outside_band_joints=outside_band_joints,
        uninformatively_wide_joints=uninformatively_wide_joints,
        torque_audit=torque_audit,
        recommended_measurements=recommendations,
        claim=claim_doc,
        receipt_sha256=receipt_sha256,
    )


def verify_band_identifiability_report(
    doc: Mapping[str, Any],
) -> tuple[bool, tuple[str, ...]]:
    """Verify schema, keys, ASME V&V 10 claim, and canonical SHA-256 receipt."""
    if not isinstance(doc, Mapping):
        return False, ("report document must be a mapping",)

    errors: list[str] = []
    actual_keys = set(doc.keys())
    missing = sorted(_REQUIRED_REPORT_KEYS - actual_keys, key=repr)
    extra = sorted(actual_keys - _REQUIRED_REPORT_KEYS, key=repr)
    if missing:
        errors.append(f"missing required key(s): {', '.join(repr(k) for k in missing)}")
    if extra:
        errors.append(f"unexpected key(s): {', '.join(repr(k) for k in extra)}")

    if doc.get("schema") != BAND_IDENTIFIABILITY_SCHEMA:
        errors.append(
            f"schema must be {BAND_IDENTIFIABILITY_SCHEMA!r}, got {doc.get('schema')!r}"
        )
    if doc.get("overall_status") not in _VALID_OVERALL_STATUSES:
        errors.append(f"invalid overall_status {doc.get('overall_status')!r}")

    torque_audit = doc.get("torque_audit")
    if not isinstance(torque_audit, Mapping):
        errors.append("torque_audit must be a mapping")
    elif torque_audit.get("status") not in _VALID_TORQUE_STATUSES:
        errors.append(f"invalid torque_audit.status {torque_audit.get('status')!r}")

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
            expected = hashlib.sha256(canonical_json_bytes(unsigned)).hexdigest()
        except (
            ContractValidationError,
            TypeError,
            ValueError,
            UnicodeEncodeError,
        ) as exc:
            errors.append(f"report is not canonical JSON: {exc}")
        else:
            try:
                digest_ok = hmac.compare_digest(
                    expected.encode("ascii"), raw_receipt.encode("utf-8")
                )
            except UnicodeEncodeError:
                digest_ok = False
            if not digest_ok:
                errors.append(
                    f"receipt_sha256 mismatch (expected {expected}, got {raw_receipt!r})"
                )

    return len(errors) == 0, tuple(errors)


__all__ = (
    "BAND_AUDIT_SCOPE",
    "BAND_IDENTIFIABILITY_FILENAME",
    "BAND_IDENTIFIABILITY_SCHEMA",
    "DEFAULT_MAX_INFORMATIVE_BAND_DEG",
    "DEFAULT_MAX_INFORMATIVE_BAND_MM",
    "DEFAULT_MAX_OUTSIDE_SHARE",
    "DEFAULT_MIN_SIGN_SHARE",
    "BandIdentifiabilityReport",
    "JointBandFinding",
    "TorqueAuditSummary",
    "audit_band_identifiability",
    "inspect_joint_log_torque",
    "verify_band_identifiability_report",
)
