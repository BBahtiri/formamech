"""Permanent, tamper-evident failure regression suite and direct FEM replay.

A discovered failure load case (from an operating-envelope hunt or manual audit) is
stored as physical face forces in newton bound to the geometry hash and discovery
brief hash. Re-importing a revised CAD part remaps saved faces in place by physical
surface location and splits forces proportionally by area, failing closed if any face
vanishes or if the saved suite fails SHA-256 verification.

Replaying a suite runs direct nonlinear 3D FEM checks under the current mesh, material
and requirement. Every replay report is numerical verification only — never physical
experimental validation (ASME V&V 10).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import re
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal, cast

from piginot.certify.part_check import (
    PartRequirement,
    PeakCheckMode,
    face_areas_mm2,
    run_part_check,
)
from piginot.certify.same_place import NotAtSamePlace, faces_at_same_place
from piginot.contracts.canonical import canonical_json_bytes, strict_json_loads
from piginot.contracts.errors import ContractValidationError
from piginot.fem.backend_3d import DirichletBC3D, Solver3D, TractionBC3D
from piginot.geometry.mesh3d import CanonicalMesh3D

if TYPE_CHECKING:
    from piginot.certify.peak_stress_3d import FinerMesh

FAILURE_REGRESSION_SUITE_SCHEMA: Final = "formamech.failure-regression-suite-v1"
FAILURE_REGRESSION_REPLAY_SCHEMA: Final = "formamech.failure-regression-replay-v1"
FAILURE_REGRESSION_FILENAME: Final = "certification_3d/failure_regression_cases.json"
REGRESSION_REPLAY_FILENAME: Final = "certification_3d/regression_replay.json"
MAX_REGRESSION_CASES: Final = 32
REGRESSION_REPLAY_SCOPE: Final[str] = (
    "Direct nonlinear 3D FEM replay of saved failure load cases on the current mesh "
    "and brief. Numerical verification only; not physical experimental validation "
    "and not a regulatory certificate."
)

TriggerQoi = Literal["safety_factor", "max_displacement_mm", "non_converged"]
RegressionStatus = Literal["PASS", "FAIL", "UNPROVEN", "REFUSED"]

_VALID_TRIGGERS: Final[frozenset[str]] = frozenset(
    {"safety_factor", "max_displacement_mm", "non_converged"}
)
_VALID_STATUSES: Final[frozenset[str]] = frozenset(
    {"PASS", "FAIL", "UNPROVEN", "REFUSED"}
)
_CASE_ID_RE: Final = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}\Z")
_SUITE_KEYS: Final[frozenset[str]] = frozenset(
    {"schema", "geometry_id", "last_brief_sha256", "cases", "suite_sha256"}
)
_FACE_FORCE_KEYS: Final[frozenset[str]] = frozenset({"face", "force_n"})
_CASE_KEYS: Final[frozenset[str]] = frozenset(
    {
        "case_id",
        "label",
        "face_forces",
        "discovered_on_geometry_id",
        "discovered_on_brief_sha256",
        "trigger_qoi",
        "discovered_value",
        "limit_value",
        "basis_names",
        "coefficients",
        "source_envelope_receipt_sha256",
        "max_displacement_mm_limit",
        "material_perturbation",
        "support_perturbation",
    }
)
_REPLAY_KEYS: Final[frozenset[str]] = frozenset(
    {
        "schema",
        "status",
        "geometry_id",
        "suite_sha256",
        "current_brief_sha256",
        "brief_changed_since_discovery",
        "requirement_summary",
        "outcomes",
        "fem_solves_executed",
        "claim",
        "receipt_sha256",
    }
)
_AREA_EPS_MM2: Final = 1.0e-12


class FailureRegressionError(ValueError):
    """Invalid, tampered, mismatched, or unreplayable failure regression suite."""


def _clean_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise FailureRegressionError(f"{name} must be a finite number")
    num = float(value)
    if not math.isfinite(num):
        raise FailureRegressionError(f"{name} must be finite")
    return 0.0 if num == 0.0 else num


def _clean_nonempty_str(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise FailureRegressionError(f"{name} must be a non-empty string")
    return value


def _clean_optional_str(value: object, name: str) -> str | None:
    if value is None:
        return None
    return _clean_nonempty_str(value, name)


def _clean_force_vec(value: object, name: str) -> tuple[float, float, float]:
    if (
        not isinstance(value, Sequence)
        or isinstance(value, (str, bytes))
        or len(value) != 3
    ):
        raise FailureRegressionError(
            f"{name} must be a 3-element sequence [fx, fy, fz]"
        )
    return (
        _clean_float(value[0], f"{name}[0]"),
        _clean_float(value[1], f"{name}[1]"),
        _clean_float(value[2], f"{name}[2]"),
    )


def _sha256_canonical(doc: object) -> str:
    return hashlib.sha256(canonical_json_bytes(doc)).hexdigest()


def _copy_json_mapping(
    value: Mapping[str, Any] | None, name: str
) -> dict[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise FailureRegressionError(f"{name} must be a mapping or None")
    copied: dict[str, Any] = {}
    for key, item in sorted(value.items()):
        if not isinstance(key, str) or not key:
            raise FailureRegressionError(f"{name} keys must be non-empty strings")
        copied[key] = item
    try:
        canonical_json_bytes(copied)
    except (ContractValidationError, TypeError, ValueError) as exc:
        raise FailureRegressionError(f"{name} is not canonical JSON: {exc}") from exc
    return cast(dict[str, Any], strict_json_loads(canonical_json_bytes(copied)))


@dataclass(frozen=True, slots=True)
class FaceForceEntry:
    """Total force vector (in newton) applied uniformly over one tagged face."""

    face: str
    force_n: tuple[float, float, float]

    def __post_init__(self) -> None:
        _clean_nonempty_str(self.face, "face")
        vec = _clean_force_vec(self.force_n, f"force_n[{self.face}]")
        object.__setattr__(self, "force_n", vec)

    def document(self) -> dict[str, Any]:
        return {
            "face": self.face,
            "force_n": [float(v) for v in self.force_n],
        }

    @classmethod
    def from_document(cls, doc: Mapping[str, Any]) -> FaceForceEntry:
        if not isinstance(doc, Mapping):
            raise FailureRegressionError("face_force entry must be an object")
        diff = set(doc.keys()) ^ _FACE_FORCE_KEYS
        if diff:
            raise FailureRegressionError(
                f"face_force entry keys mismatch: {sorted(diff)}"
            )
        return cls(
            face=_clean_nonempty_str(doc["face"], "face"),
            force_n=_clean_force_vec(doc["force_n"], "force_n"),
        )


@dataclass(frozen=True, slots=True)
class FailureRegressionCase:
    """One saved failure load case bound to its discovery geometry and brief."""

    case_id: str
    label: str
    face_forces: tuple[FaceForceEntry, ...]
    discovered_on_geometry_id: str
    discovered_on_brief_sha256: str
    trigger_qoi: TriggerQoi
    discovered_value: float | None
    limit_value: float | None
    basis_names: tuple[str, ...] = ()
    coefficients: tuple[float, ...] = ()
    source_envelope_receipt_sha256: str | None = None
    max_displacement_mm_limit: float | None = None
    material_perturbation: Mapping[str, float] | None = None
    support_perturbation: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.case_id, str) or not _CASE_ID_RE.match(self.case_id):
            raise FailureRegressionError(
                f"invalid case_id {self.case_id!r}; expected ^[a-z0-9][a-z0-9_-]{{0,47}}$"
            )
        _clean_nonempty_str(self.label, "label")
        if not isinstance(self.face_forces, Sequence) or isinstance(
            self.face_forces, (str, bytes)
        ):
            raise FailureRegressionError("face_forces must be a sequence")
        entries = tuple(self.face_forces)
        if not entries or not all(isinstance(e, FaceForceEntry) for e in entries):
            raise FailureRegressionError(
                "face_forces must be a non-empty sequence of FaceForceEntry"
            )
        total_mag = sum(math.hypot(*e.force_n) for e in entries)
        if not math.isfinite(total_mag) or total_mag <= 0.0:
            raise FailureRegressionError(
                f"case {self.case_id!r} face_forces must have non-zero total magnitude"
            )
        object.__setattr__(self, "face_forces", entries)

        _clean_nonempty_str(self.discovered_on_geometry_id, "discovered_on_geometry_id")
        _clean_nonempty_str(
            self.discovered_on_brief_sha256, "discovered_on_brief_sha256"
        )
        if self.trigger_qoi not in _VALID_TRIGGERS:
            raise FailureRegressionError(
                f"trigger_qoi must be one of {sorted(_VALID_TRIGGERS)}, "
                f"got {self.trigger_qoi!r}"
            )
        if self.trigger_qoi == "non_converged":
            if self.discovered_value is not None or self.limit_value is not None:
                raise FailureRegressionError(
                    "non_converged case must have discovered_value=None and limit_value=None"
                )
        else:
            if self.discovered_value is None or self.limit_value is None:
                raise FailureRegressionError(
                    f"{self.trigger_qoi} case requires finite discovered_value and limit_value"
                )
            object.__setattr__(
                self,
                "discovered_value",
                _clean_float(self.discovered_value, "discovered_value"),
            )
            object.__setattr__(
                self,
                "limit_value",
                _clean_float(self.limit_value, "limit_value"),
            )

        if not isinstance(self.basis_names, Sequence) or isinstance(
            self.basis_names, (str, bytes)
        ):
            raise FailureRegressionError("basis_names must be a sequence of strings")
        bnames = tuple(_clean_nonempty_str(b, "basis_name") for b in self.basis_names)
        if not isinstance(self.coefficients, Sequence) or isinstance(
            self.coefficients, (str, bytes)
        ):
            raise FailureRegressionError("coefficients must be a sequence of numbers")
        coeffs = tuple(_clean_float(c, "coefficient") for c in self.coefficients)
        if len(bnames) != len(coeffs):
            raise FailureRegressionError(
                "basis_names and coefficients must have equal length"
            )
        object.__setattr__(self, "basis_names", bnames)
        object.__setattr__(self, "coefficients", coeffs)

        _clean_optional_str(
            self.source_envelope_receipt_sha256, "source_envelope_receipt_sha256"
        )
        if self.max_displacement_mm_limit is not None:
            disp_lim = _clean_float(
                self.max_displacement_mm_limit, "max_displacement_mm_limit"
            )
            if disp_lim <= 0.0:
                raise FailureRegressionError("max_displacement_mm_limit must be > 0")
            object.__setattr__(self, "max_displacement_mm_limit", disp_lim)

        if self.material_perturbation is not None:
            if not isinstance(self.material_perturbation, Mapping):
                raise FailureRegressionError(
                    "material_perturbation must be a mapping or None"
                )
            mat_clean: dict[str, float] = {}
            for key, val in sorted(self.material_perturbation.items()):
                _clean_nonempty_str(key, "material_perturbation key")
                mat_clean[key] = _clean_float(val, f"material_perturbation[{key}]")
            object.__setattr__(self, "material_perturbation", mat_clean)

        if self.support_perturbation is not None:
            object.__setattr__(
                self,
                "support_perturbation",
                _copy_json_mapping(self.support_perturbation, "support_perturbation"),
            )

    def signature(self) -> str:
        """Canonical SHA-256 over normalized load vectors, trigger, and perturbations."""
        normalized_forces = [
            {"face": e.face, "force_n": [float(v) for v in e.force_n]}
            for e in sorted(self.face_forces, key=lambda x: (x.face, x.force_n))
        ]
        payload: dict[str, Any] = {
            "face_forces": normalized_forces,
            "trigger_qoi": self.trigger_qoi,
            "max_displacement_mm_limit": self.max_displacement_mm_limit,
            "material_perturbation": (
                None
                if self.material_perturbation is None
                else dict(sorted(self.material_perturbation.items()))
            ),
            "support_perturbation": (
                None
                if self.support_perturbation is None
                else dict(sorted(self.support_perturbation.items()))
            ),
        }
        return _sha256_canonical(payload)

    def document(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "label": self.label,
            "face_forces": [e.document() for e in self.face_forces],
            "discovered_on_geometry_id": self.discovered_on_geometry_id,
            "discovered_on_brief_sha256": self.discovered_on_brief_sha256,
            "trigger_qoi": self.trigger_qoi,
            "discovered_value": self.discovered_value,
            "limit_value": self.limit_value,
            "basis_names": list(self.basis_names),
            "coefficients": [float(c) for c in self.coefficients],
            "source_envelope_receipt_sha256": self.source_envelope_receipt_sha256,
            "max_displacement_mm_limit": self.max_displacement_mm_limit,
            "material_perturbation": (
                None
                if self.material_perturbation is None
                else dict(sorted(self.material_perturbation.items()))
            ),
            "support_perturbation": (
                None
                if self.support_perturbation is None
                else dict(sorted(self.support_perturbation.items()))
            ),
        }

    @classmethod
    def from_document(cls, doc: Mapping[str, Any]) -> FailureRegressionCase:
        if not isinstance(doc, Mapping):
            raise FailureRegressionError("regression case must be an object")
        diff = set(doc.keys()) ^ _CASE_KEYS
        if diff:
            raise FailureRegressionError(
                f"regression case keys mismatch: {sorted(diff)}"
            )
        raw_forces = doc["face_forces"]
        if not isinstance(raw_forces, Sequence) or isinstance(raw_forces, (str, bytes)):
            raise FailureRegressionError("face_forces must be a list")
        raw_bnames = doc["basis_names"]
        if not isinstance(raw_bnames, Sequence) or isinstance(raw_bnames, (str, bytes)):
            raise FailureRegressionError("basis_names must be a list")
        raw_coeffs = doc["coefficients"]
        if not isinstance(raw_coeffs, Sequence) or isinstance(raw_coeffs, (str, bytes)):
            raise FailureRegressionError("coefficients must be a list")
        raw_trigger = doc["trigger_qoi"]
        if not isinstance(raw_trigger, str) or raw_trigger not in _VALID_TRIGGERS:
            raise FailureRegressionError(
                f"trigger_qoi must be one of {sorted(_VALID_TRIGGERS)}, got {raw_trigger!r}"
            )
        return cls(
            case_id=_clean_nonempty_str(doc["case_id"], "case_id"),
            label=_clean_nonempty_str(doc["label"], "label"),
            face_forces=tuple(FaceForceEntry.from_document(e) for e in raw_forces),
            discovered_on_geometry_id=_clean_nonempty_str(
                doc["discovered_on_geometry_id"], "discovered_on_geometry_id"
            ),
            discovered_on_brief_sha256=_clean_nonempty_str(
                doc["discovered_on_brief_sha256"], "discovered_on_brief_sha256"
            ),
            trigger_qoi=cast(TriggerQoi, raw_trigger),
            discovered_value=doc["discovered_value"],
            limit_value=doc["limit_value"],
            basis_names=tuple(_clean_nonempty_str(b, "basis_name") for b in raw_bnames),
            coefficients=tuple(_clean_float(c, "coefficient") for c in raw_coeffs),
            source_envelope_receipt_sha256=_clean_optional_str(
                doc["source_envelope_receipt_sha256"],
                "source_envelope_receipt_sha256",
            ),
            max_displacement_mm_limit=doc["max_displacement_mm_limit"],
            material_perturbation=doc["material_perturbation"],
            support_perturbation=doc["support_perturbation"],
        )


def _disambiguate_case_id(case_id: str, used_ids: set[str]) -> str:
    if case_id not in used_ids:
        return case_id
    for n in range(2, 10_000):
        suffix = f"-{n}"
        base = case_id[: max(1, 48 - len(suffix))].rstrip("-_") or case_id[0]
        candidate = f"{base}{suffix}"
        if candidate not in used_ids and _CASE_ID_RE.match(candidate):
            return candidate
    raise FailureRegressionError(
        f"could not disambiguate colliding case_id {case_id!r}"
    )


@dataclass(frozen=True, slots=True)
class FailureRegressionSuite:
    """Signed collection of permanent failure load cases bound to one geometry."""

    geometry_id: str
    cases: tuple[FailureRegressionCase, ...]
    last_brief_sha256: str | None = None

    def __post_init__(self) -> None:
        _clean_nonempty_str(self.geometry_id, "geometry_id")
        _clean_optional_str(self.last_brief_sha256, "last_brief_sha256")
        if not isinstance(self.cases, Sequence) or isinstance(self.cases, (str, bytes)):
            raise FailureRegressionError("cases must be a sequence")
        items = tuple(self.cases)
        if not all(isinstance(c, FailureRegressionCase) for c in items):
            raise FailureRegressionError(
                "cases must contain FailureRegressionCase items"
            )
        if len(items) > MAX_REGRESSION_CASES:
            raise FailureRegressionError(
                f"regression suite exceeds MAX_REGRESSION_CASES ({MAX_REGRESSION_CASES})"
            )
        seen: set[str] = set()
        dupes: list[str] = []
        for case in items:
            if case.case_id in seen:
                dupes.append(case.case_id)
            seen.add(case.case_id)
        if dupes:
            raise FailureRegressionError(
                f"duplicate case_id(s) in regression suite: {', '.join(sorted(set(dupes)))}"
            )
        object.__setattr__(self, "cases", items)

    def document(self) -> dict[str, Any]:
        """Unsigned canonical suite payload (excludes ``suite_sha256``)."""
        return {
            "schema": FAILURE_REGRESSION_SUITE_SCHEMA,
            "geometry_id": self.geometry_id,
            "last_brief_sha256": self.last_brief_sha256,
            "cases": [c.document() for c in self.cases],
        }

    @property
    def suite_sha256(self) -> str:
        return _sha256_canonical(self.document())

    def signed_document(self) -> dict[str, Any]:
        return {**self.document(), "suite_sha256": self.suite_sha256}

    @classmethod
    def from_document(cls, doc: Mapping[str, Any]) -> FailureRegressionSuite:
        if not isinstance(doc, Mapping):
            raise FailureRegressionError("regression suite must be a JSON object")
        if doc.get("schema") != FAILURE_REGRESSION_SUITE_SCHEMA:
            raise FailureRegressionError(
                f"unsupported regression suite schema {doc.get('schema')!r}; "
                f"expected {FAILURE_REGRESSION_SUITE_SCHEMA!r}"
            )
        extra_or_missing = set(doc.keys()) ^ _SUITE_KEYS
        if extra_or_missing:
            raise FailureRegressionError(
                f"regression suite keys mismatch: {sorted(extra_or_missing)}"
            )
        raw_sha = doc.get("suite_sha256")
        if not isinstance(raw_sha, str) or not raw_sha:
            raise FailureRegressionError("regression suite missing valid suite_sha256")
        raw_cases = doc.get("cases")
        if not isinstance(raw_cases, Sequence) or isinstance(raw_cases, (str, bytes)):
            raise FailureRegressionError("regression suite cases must be a list")
        unsigned_raw = {k: v for k, v in doc.items() if k != "suite_sha256"}
        try:
            expected_raw = _sha256_canonical(unsigned_raw)
        except (ContractValidationError, TypeError, ValueError) as exc:
            raise FailureRegressionError(
                f"regression suite is not canonical JSON: {exc}"
            ) from exc
        try:
            digest_ok = hmac.compare_digest(
                expected_raw.encode("ascii"), raw_sha.encode("utf-8")
            )
        except UnicodeEncodeError:
            digest_ok = False
        if not digest_ok:
            raise FailureRegressionError(
                f"regression suite suite_sha256 mismatch (expected {expected_raw}, got {raw_sha})"
            )
        suite = cls(
            geometry_id=_clean_nonempty_str(doc["geometry_id"], "geometry_id"),
            cases=tuple(FailureRegressionCase.from_document(c) for c in raw_cases),
            last_brief_sha256=_clean_optional_str(
                doc["last_brief_sha256"], "last_brief_sha256"
            ),
        )
        return suite

    def with_merged_cases(
        self,
        new_cases: Sequence[FailureRegressionCase],
        *,
        brief_sha256: str | None = None,
    ) -> FailureRegressionSuite:
        """Append non-duplicate failure cases (by signature), disambiguating colliding IDs."""
        seen_sigs = {c.signature() for c in self.cases}
        used_ids = {c.case_id for c in self.cases}
        merged = list(self.cases)
        for case in new_cases:
            sig = case.signature()
            if sig in seen_sigs:
                continue
            if len(merged) + 1 > MAX_REGRESSION_CASES:
                raise FailureRegressionError(
                    f"merging new failure cases exceeds MAX_REGRESSION_CASES ({MAX_REGRESSION_CASES})"
                )
            cid = _disambiguate_case_id(case.case_id, used_ids)
            merged.append(case if cid == case.case_id else replace(case, case_id=cid))
            seen_sigs.add(sig)
            used_ids.add(cid)
        next_brief = (
            _clean_nonempty_str(brief_sha256, "brief_sha256")
            if brief_sha256 is not None
            else self.last_brief_sha256
        )
        return FailureRegressionSuite(
            geometry_id=self.geometry_id,
            cases=tuple(merged),
            last_brief_sha256=next_brief,
        )

    def remap_faces(
        self,
        before_mesh: CanonicalMesh3D,
        after_mesh: CanonicalMesh3D,
        *,
        known_map: Mapping[str, Sequence[str]] | None = None,
    ) -> FailureRegressionSuite:
        """Map every saved case's faces from ``before_mesh`` to ``after_mesh`` by location."""
        all_tags = sorted({e.face for c in self.cases for e in c.face_forces})
        resolved: dict[str, tuple[str, ...]] = {}
        missing: list[str] = []
        for tag in all_tags:
            if known_map is not None and tag in known_map:
                resolved[tag] = tuple(known_map[tag])
            else:
                missing.append(tag)
        if missing:
            try:
                found = faces_at_same_place(before_mesh, missing, after_mesh)
            except NotAtSamePlace as exc:
                raise FailureRegressionError(
                    f"lost regression face {exc.face!r}: {exc}"
                ) from exc
            for tag, targets in found.items():
                resolved[tag] = tuple(targets)

        after_areas = face_areas_mm2(after_mesh)
        clean_map: dict[str, tuple[str, ...]] = {}
        for old_tag, raw_targets in resolved.items():
            targets = tuple(sorted(set(raw_targets)))
            if not targets:
                raise FailureRegressionError(
                    f"regression face {old_tag!r} mapped to no target faces"
                )
            for new_tag in targets:
                if new_tag not in after_mesh.semantic_face_tags:
                    raise FailureRegressionError(
                        f"mapped regression face {new_tag!r} (from {old_tag!r}) "
                        "does not exist on the new mesh"
                    )
                if after_areas.get(new_tag, 0.0) <= _AREA_EPS_MM2:
                    raise FailureRegressionError(
                        f"mapped regression face {new_tag!r} (from {old_tag!r}) "
                        "has zero area on the new mesh"
                    )
            clean_map[old_tag] = targets

        remapped_cases: list[FailureRegressionCase] = []
        for case in self.cases:
            combined: dict[str, list[float]] = {}
            for entry in case.face_forces:
                targets = clean_map[entry.face]
                total_area = sum(after_areas[t] for t in targets)
                for new_tag in targets:
                    share = after_areas[new_tag] / total_area
                    acc = combined.setdefault(new_tag, [0.0, 0.0, 0.0])
                    acc[0] += entry.force_n[0] * share
                    acc[1] += entry.force_n[1] * share
                    acc[2] += entry.force_n[2] * share
            new_entries = tuple(
                FaceForceEntry(face=tag, force_n=(vec[0], vec[1], vec[2]))
                for tag, vec in sorted(combined.items())
            )
            remapped_cases.append(replace(case, face_forces=new_entries))

        return FailureRegressionSuite(
            geometry_id=after_mesh.mesh_id,
            cases=tuple(remapped_cases),
            last_brief_sha256=self.last_brief_sha256,
        )


@dataclass(frozen=True, slots=True)
class RegressionCaseOutcome:
    """Outcome of replaying one saved failure case via direct nonlinear 3D FEM."""

    case_id: str
    label: str
    status: RegressionStatus
    converged: bool
    tier0_refused: bool
    verdict: str
    safety_factor: float | None
    max_displacement_mm: float | None
    violates_stress: bool
    violates_displacement: bool
    part_check_receipt_sha256: str | None
    reasons: tuple[str, ...]

    def document(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "label": self.label,
            "status": self.status,
            "converged": self.converged,
            "tier0_refused": self.tier0_refused,
            "verdict": self.verdict,
            "safety_factor": self.safety_factor,
            "max_displacement_mm": self.max_displacement_mm,
            "violates_stress": self.violates_stress,
            "violates_displacement": self.violates_displacement,
            "part_check_receipt_sha256": self.part_check_receipt_sha256,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True, slots=True)
class FailureRegressionReplayReport:
    """Tamper-evident ASME V&V 10 numerical replay report for a regression suite."""

    schema: str
    status: RegressionStatus
    geometry_id: str
    suite_sha256: str
    current_brief_sha256: str
    brief_changed_since_discovery: bool
    requirement_summary: Mapping[str, Any]
    outcomes: tuple[RegressionCaseOutcome, ...]
    fem_solves_executed: int
    claim: Mapping[str, Any]
    receipt_sha256: str

    def document(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "status": self.status,
            "geometry_id": self.geometry_id,
            "suite_sha256": self.suite_sha256,
            "current_brief_sha256": self.current_brief_sha256,
            "brief_changed_since_discovery": self.brief_changed_since_discovery,
            "requirement_summary": dict(self.requirement_summary),
            "outcomes": [o.document() for o in self.outcomes],
            "fem_solves_executed": self.fem_solves_executed,
            "claim": dict(self.claim),
            "receipt_sha256": self.receipt_sha256,
        }


def face_forces_to_tractions(
    face_forces: Sequence[FaceForceEntry],
    areas_mm2: Mapping[str, float],
    *,
    prefix: str = "regression",
) -> tuple[TractionBC3D, ...]:
    """Convert total face forces (N) into uniform :class:`TractionBC3D` loads (MPa)."""
    if not face_forces:
        raise FailureRegressionError("face_forces must not be empty")
    seen_names: set[str] = set()
    out: list[TractionBC3D] = []
    for idx, entry in enumerate(face_forces):
        if entry.face not in areas_mm2:
            raise FailureRegressionError(
                f"regression face {entry.face!r} is missing from mesh face areas"
            )
        area = _clean_float(areas_mm2[entry.face], f"area[{entry.face}]")
        if area <= _AREA_EPS_MM2:
            raise FailureRegressionError(
                f"regression face {entry.face!r} has non-positive area ({area})"
            )
        name = f"{prefix}_{entry.face}"[:64]
        if name in seen_names:
            suffix = f"_{idx}"
            name = f"{prefix[: max(1, 64 - len(suffix) - len(entry.face) - 1)]}{suffix}_{entry.face}"[
                :64
            ]
        seen_names.add(name)
        out.append(
            TractionBC3D(
                name=name,
                face_tags=(entry.face,),
                traction_mpa=(
                    entry.force_n[0] / area,
                    entry.force_n[1] / area,
                    entry.force_n[2] / area,
                ),
                pin=False,
            )
        )
    return tuple(out)


def load_failure_regression_suite(path: Path) -> FailureRegressionSuite | None:
    """Load and cryptographically verify a saved suite, or ``None`` if absent."""
    if not path.exists():
        return None
    if not path.is_file():
        raise FailureRegressionError(f"regression suite path is not a file: {path}")
    try:
        raw_bytes = path.read_bytes()
        parsed = strict_json_loads(raw_bytes.decode("utf-8"))
    except (
        OSError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        ContractValidationError,
    ) as exc:
        raise FailureRegressionError(
            f"failed to parse regression suite at {path}: {exc}"
        ) from exc
    if not isinstance(parsed, Mapping):
        raise FailureRegressionError("regression suite JSON root must be an object")
    return FailureRegressionSuite.from_document(parsed)


def save_failure_regression_suite(path: Path, suite: FailureRegressionSuite) -> Path:
    """Atomically write a signed regression suite using RFC 8785 canonical JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # canonical_json_bytes enforces strict UTF-8 and rejects NaN/Inf (allow_nan=False).
    payload = canonical_json_bytes(suite.signed_document()) + b"\n"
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
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return path


def _overall_status(outcomes: Sequence[RegressionCaseOutcome]) -> RegressionStatus:
    statuses = {o.status for o in outcomes}
    if "FAIL" in statuses:
        return "FAIL"
    if "REFUSED" in statuses:
        return "REFUSED"
    if "UNPROVEN" in statuses:
        return "UNPROVEN"
    return "PASS"


def replay_regression_suite(
    suite: FailureRegressionSuite,
    *,
    mesh: CanonicalMesh3D,
    dirichlet_bcs: Sequence[DirichletBC3D],
    youngs_modulus_mpa: float,
    poisson_ratio: float,
    density_g_per_cm3: float,
    requirement: PartRequirement,
    current_brief_sha256: str,
    peak_check: PeakCheckMode = "auto",
    load_steps: int = 2,
    charge: Callable[[int], None] | None = None,
    backend: Solver3D | None = None,
    finer: FinerMesh | None = None,
    max_nodes: int = 50_000,
    deadline: float | None = None,
) -> FailureRegressionReplayReport:
    """Replay every saved failure load case against the current mesh and requirement."""
    if suite.geometry_id != mesh.mesh_id:
        raise FailureRegressionError(
            f"regression suite geometry_id ({suite.geometry_id!r}) does not match "
            f"current mesh_id ({mesh.mesh_id!r})"
        )
    _clean_nonempty_str(current_brief_sha256, "current_brief_sha256")
    areas = face_areas_mm2(mesh)
    clamped_faces = {tag for bc in dirichlet_bcs for tag in bc.face_tags}

    for case in suite.cases:
        if case.material_perturbation:
            raise FailureRegressionError(
                f"case {case.case_id!r} specifies material_perturbation; "
                "perturbation replay is reserved for future releases and is not enabled in v0.7"
            )
        if case.support_perturbation:
            raise FailureRegressionError(
                f"case {case.case_id!r} specifies support_perturbation; "
                "perturbation replay is reserved for future releases and is not enabled in v0.7"
            )
        for entry in case.face_forces:
            if entry.face not in mesh.semantic_face_tags:
                raise FailureRegressionError(
                    f"case {case.case_id!r} references unknown face {entry.face!r}"
                )
            if areas.get(entry.face, 0.0) <= _AREA_EPS_MM2:
                raise FailureRegressionError(
                    f"case {case.case_id!r} references zero-area face {entry.face!r}"
                )
            if entry.face in clamped_faces:
                raise FailureRegressionError(
                    f"case {case.case_id!r} targets clamped/supported face {entry.face!r}"
                )

    outcomes: list[RegressionCaseOutcome] = []
    total_solves = 0

    for case in suite.cases:
        tractions = face_forces_to_tractions(
            case.face_forces, areas, prefix=f"reg_{case.case_id}"
        )
        report = run_part_check(
            mesh,
            dirichlet_bcs=dirichlet_bcs,
            traction_bcs=tractions,
            youngs_modulus_mpa=youngs_modulus_mpa,
            poisson_ratio=poisson_ratio,
            density_g_per_cm3=density_g_per_cm3,
            requirement=requirement,
            held_out=False,
            energy_bound=False,
            sensitivities="never",
            peak_check=peak_check,
            load_steps=load_steps,
            charge=charge,
            backend=backend,
            finer=finer,
            max_nodes=max_nodes,
            deadline=deadline,
        )
        total_solves += report.fem_solves_executed
        doc = report.document
        tier0 = doc.get("tier0") or {}
        tier0_refused = report.verdict == "REFUSED" and "converged" not in tier0

        scenarios = doc.get("scenarios") or ()
        nominal = next(
            (
                s
                for s in scenarios
                if isinstance(s, Mapping) and s.get("name") == "nominal"
            ),
            None,
        )
        pos_jac = tier0.get("positive_jacobian")
        min_det_f: object = None
        if nominal is not None and "min_det_f" in nominal:
            min_det_f = nominal.get("min_det_f")
        elif isinstance(pos_jac, Mapping):
            min_det_f = pos_jac.get("min_det_f")

        raw_converged = bool(nominal.get("converged")) if nominal is not None else False
        det_ok = (
            min_det_f is not None
            and not isinstance(min_det_f, bool)
            and isinstance(min_det_f, (int, float))
            and math.isfinite(float(min_det_f))
            and float(min_det_f) > 0.0
        )
        converged = (not tier0_refused) and raw_converged and det_ok

        raw_sf = nominal.get("safety_factor") if nominal is not None else None
        sf = (
            float(raw_sf)
            if isinstance(raw_sf, (int, float))
            and not isinstance(raw_sf, bool)
            and math.isfinite(float(raw_sf))
            else None
        )
        raw_disp = nominal.get("max_displacement_mm") if nominal is not None else None
        disp = (
            float(raw_disp)
            if isinstance(raw_disp, (int, float))
            and not isinstance(raw_disp, bool)
            and math.isfinite(float(raw_disp))
            else None
        )

        violates_stress = report.verdict == "FAIL" or (
            converged and sf is not None and sf < requirement.safety_factor_target
        )
        violates_displacement = (
            converged
            and case.max_displacement_mm_limit is not None
            and disp is not None
            and disp > case.max_displacement_mm_limit
        )

        if tier0_refused:
            status: RegressionStatus = "REFUSED"
        elif not converged or report.verdict == "UNPROVEN":
            status = "UNPROVEN"
        elif report.verdict == "REFUSED":
            status = "REFUSED"
        elif violates_stress or violates_displacement:
            status = "FAIL"
        else:
            status = "PASS"

        reasons = [str(r) for r in (doc.get("reasons") or ())]
        if not tier0_refused and raw_converged and not det_ok:
            reasons.append("element inverted (det F <= 0)")
        if (
            violates_displacement
            and disp is not None
            and case.max_displacement_mm_limit is not None
        ):
            reasons.append(
                f"max displacement {disp:.4g} mm exceeded saved limit "
                f"{case.max_displacement_mm_limit:.4g} mm"
            )

        outcomes.append(
            RegressionCaseOutcome(
                case_id=case.case_id,
                label=case.label,
                status=status,
                converged=converged,
                tier0_refused=tier0_refused,
                verdict=report.verdict,
                safety_factor=sf,
                max_displacement_mm=disp,
                violates_stress=violates_stress,
                violates_displacement=violates_displacement,
                part_check_receipt_sha256=report.receipt_sha256,
                reasons=tuple(reasons),
            )
        )

    brief_changed = (
        suite.last_brief_sha256 is not None
        and suite.last_brief_sha256 != current_brief_sha256
    ) or any(c.discovered_on_brief_sha256 != current_brief_sha256 for c in suite.cases)

    claim: dict[str, Any] = {
        "numerical_only": True,
        "experimental_validation_tier": "UNVALIDATED",
        "scope": REGRESSION_REPLAY_SCOPE,
    }
    req_summary = requirement.document()
    overall = _overall_status(outcomes)
    payload_without_receipt: dict[str, Any] = {
        "schema": FAILURE_REGRESSION_REPLAY_SCHEMA,
        "status": overall,
        "geometry_id": mesh.mesh_id,
        "suite_sha256": suite.suite_sha256,
        "current_brief_sha256": current_brief_sha256,
        "brief_changed_since_discovery": brief_changed,
        "requirement_summary": req_summary,
        "outcomes": [o.document() for o in outcomes],
        "fem_solves_executed": total_solves,
        "claim": claim,
    }
    receipt = _sha256_canonical(payload_without_receipt)
    return FailureRegressionReplayReport(
        schema=FAILURE_REGRESSION_REPLAY_SCHEMA,
        status=overall,
        geometry_id=mesh.mesh_id,
        suite_sha256=suite.suite_sha256,
        current_brief_sha256=current_brief_sha256,
        brief_changed_since_discovery=brief_changed,
        requirement_summary=req_summary,
        outcomes=tuple(outcomes),
        fem_solves_executed=total_solves,
        claim=claim,
        receipt_sha256=receipt,
    )


def verify_regression_replay_report(
    doc: Mapping[str, Any],
) -> tuple[bool, tuple[str, ...]]:
    """Verify schema, required fields, ASME V&V 10 claim invariants, and receipt hash."""
    if not isinstance(doc, Mapping):
        return False, ("replay report must be a mapping",)
    errors: list[str] = []
    if doc.get("schema") != FAILURE_REGRESSION_REPLAY_SCHEMA:
        errors.append(
            f"invalid schema {doc.get('schema')!r}; expected {FAILURE_REGRESSION_REPLAY_SCHEMA!r}"
        )
    diff = set(doc.keys()) ^ _REPLAY_KEYS
    if diff:
        errors.append(f"replay report keys mismatch: {sorted(diff)}")
    if doc.get("status") not in _VALID_STATUSES:
        errors.append(f"invalid status {doc.get('status')!r}")
    for key in (
        "geometry_id",
        "suite_sha256",
        "current_brief_sha256",
        "receipt_sha256",
    ):
        val = doc.get(key)
        if not isinstance(val, str) or not val.strip():
            errors.append(f"{key} must be a non-empty string")
    if not isinstance(doc.get("brief_changed_since_discovery"), bool):
        errors.append("brief_changed_since_discovery must be a boolean")
    if not isinstance(doc.get("requirement_summary"), Mapping):
        errors.append("requirement_summary must be a mapping")
    outcomes = doc.get("outcomes")
    if not isinstance(outcomes, Sequence) or isinstance(outcomes, (str, bytes)):
        errors.append("outcomes must be a sequence")
    elif not all(isinstance(o, Mapping) for o in outcomes):
        errors.append("each outcome must be a mapping")
    solves = doc.get("fem_solves_executed")
    if isinstance(solves, bool) or not isinstance(solves, int) or solves < 0:
        errors.append("fem_solves_executed must be a non-negative integer")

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
    if isinstance(raw_receipt, str) and raw_receipt.strip() and not diff:
        unsigned = {k: v for k, v in doc.items() if k != "receipt_sha256"}
        try:
            expected = _sha256_canonical(unsigned)
        except (ContractValidationError, TypeError, ValueError) as exc:
            errors.append(f"replay report is not canonical JSON: {exc}")
        else:
            try:
                digest_ok = hmac.compare_digest(
                    expected.encode("ascii"), raw_receipt.encode("utf-8")
                )
            except UnicodeEncodeError:
                digest_ok = False
            if not digest_ok:
                errors.append(
                    f"receipt_sha256 mismatch (expected {expected}, got {raw_receipt})"
                )

    return len(errors) == 0, tuple(errors)


__all__ = (
    "FAILURE_REGRESSION_FILENAME",
    "FAILURE_REGRESSION_REPLAY_SCHEMA",
    "FAILURE_REGRESSION_SUITE_SCHEMA",
    "MAX_REGRESSION_CASES",
    "REGRESSION_REPLAY_FILENAME",
    "REGRESSION_REPLAY_SCOPE",
    "FaceForceEntry",
    "FailureRegressionCase",
    "FailureRegressionError",
    "FailureRegressionReplayReport",
    "FailureRegressionSuite",
    "RegressionCaseOutcome",
    "face_forces_to_tractions",
    "load_failure_regression_suite",
    "replay_regression_suite",
    "save_failure_regression_suite",
    "verify_regression_replay_report",
)
