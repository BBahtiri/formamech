"""Convex load-combination hunter and 2D operating envelope for 3D parts.

Given a meshed 3D solid, fixed supports, named basis load cases (stored as physical
face forces in newton), and a convex load polytope, this module:

1. Screens every polytope vertex via a single stiffness factorization of
   :class:`~piginot.optimization.linear_part_3d.LinearPart` using exact 3x3 Cauchy
   stress-tensor superposition (and builds a 2D radial safe contour clipped against the
   allowed polygon with Sutherland-Hodgman when there are two basis loads).
2. Verifies the governing vertices (worst linear stress, worst linear displacement, and
   optional budgeted extras) with direct nonlinear 3D FEM via
   :func:`~piginot.certify.part_check.run_part_check`.
3. Emits actionable, pure-Python candidate edit hints (corner rounding, face offsets
   from first-order sensitivities, or overall stiffness reshaping) and extracts
   permanent :class:`~piginot.certify.failure_regression.FailureRegressionCase` records
   for every verified failure or non-converged solve.

Every report is ASME V&V 10 numerical verification only — never experimental
validation and never a proof of safety over unverified interior nonlinear effects.
"""

from __future__ import annotations

import hashlib
import hmac
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Literal

import numpy as np

from piginot.certify.failure_regression import (
    FaceForceEntry,
    FailureRegressionCase,
    FailureRegressionError,
    face_forces_to_tractions,
)
from piginot.certify.part_check import (
    PartRequirement,
    PeakCheckMode,
    face_areas_mm2,
    face_outward_normals,
    rotate_tractions,
    run_part_check,
    shift_axis_for,
)
from piginot.contracts.canonical import canonical_json_bytes
from piginot.contracts.errors import ContractValidationError
from piginot.fem.backend_3d import DirichletBC3D, Solver3D, TractionBC3D
from piginot.geometry.mesh3d import CanonicalMesh3D
from piginot.optimization.linear_part_3d import LinearPart, von_mises_from_tensors

if TYPE_CHECKING:
    from piginot.certify.peak_stress_3d import FinerMesh
    from piginot.ui.workbench_3d.brief_3d import DesignBrief3D

LOAD_ENVELOPE_SCHEMA: Final = "formamech.load-envelope-3d-v1"
LOAD_ENVELOPE_FILENAME: Final = "certification_3d/load_envelope.json"
MAX_BASIS_LOADS: Final = 6
MAX_POLYGON_VERTICES: Final = 64
DEFAULT_ENVELOPE_RAYS: Final = 72
ENVELOPE_SCOPE: Final[str] = (
    "Linear superposition screens a convex load polytope on a fixed mesh with fixed "
    "supports and small-strain elasticity; on that linear model, von Mises stress and "
    "displacement norm attain their maxima at polytope vertices. Governing vertices are "
    "verified with direct nonlinear 3D FEM and existing peak-stress guards. A search "
    "that finds no counterexample leaves unverified interior nonlinear effects open and "
    "is not a proof of safety. Contact, unilateral pins, buckling, and fracture require "
    "separate searches. Numerical agreement with the discrete FEM model only; not "
    "experimental validation."
)

HuntStatus = Literal["FAILURE_FOUND", "REFUSED", "UNPROVEN", "NO_FAILURE_FOUND"]
LinearStatus = Literal["LINEAR_SAFE", "LINEAR_VIOLATED"]
VertexRole = Literal["worst_stress", "worst_displacement", "budgeted_extra"]
EditHintKind = Literal["round_corners", "move_face", "reshape_part"]

_NAME_RE: Final = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}\Z")
_VALID_STATUSES: Final[frozenset[str]] = frozenset(
    {"FAILURE_FOUND", "REFUSED", "UNPROVEN", "NO_FAILURE_FOUND"}
)
_REPORT_KEYS: Final[frozenset[str]] = frozenset(
    {
        "schema",
        "status",
        "geometry_id",
        "brief_sha256",
        "load_case_sha256",
        "basis_names",
        "basis_cases",
        "polygon_vertices",
        "requirement_summary",
        "linear_screen",
        "worst_linear_stress_vertex",
        "worst_linear_displacement_vertex",
        "verified_vertices",
        "operating_envelope_2d",
        "candidate_edit_hints",
        "warnings",
        "fem_solves_executed",
        "claim",
        "receipt_sha256",
    }
)
_STANDARD_FILLET_RADII_MM: Final[tuple[float, ...]] = (
    0.5,
    1.0,
    1.5,
    2.0,
    2.5,
    3.0,
    4.0,
    5.0,
    6.0,
    8.0,
    10.0,
    12.0,
    15.0,
    20.0,
    25.0,
    30.0,
)
_ZERO_EPS: Final = 1.0e-15
_AREA_EPS: Final = 1.0e-12
_GEOM_EPS: Final = 1.0e-12
_CLIP_AREA_EPS: Final = 1.0e-15
_ANGLE_DEDUP_DEG: Final = 1.0e-6
_TURN_TOL_RAD: Final = 1.0e-6
_STRESS_EPS: Final = 1.0e-12
_DISP_EPS: Final = 1.0e-12
_SENS_SLOPE_EPS: Final = 1.0e-9
_MIN_OFFSET_MM: Final = 0.1
_MAX_OFFSET_MM: Final = 50.0


class LoadEnvelopeError(ValueError):
    """Invalid load basis, non-convex polytope, pin refusal, or envelope failure."""


def _clean_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LoadEnvelopeError(f"{name} must be a finite number")
    num = float(value)
    if not math.isfinite(num):
        raise LoadEnvelopeError(f"{name} must be finite")
    return 0.0 if num == 0.0 else num


def _clean_optional_finite(value: object) -> float | None:
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    num = float(value)
    if not math.isfinite(num):
        return None
    return 0.0 if num == 0.0 else num


def _clean_nonempty_str(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise LoadEnvelopeError(f"{name} must be a non-empty string")
    return value


def _clean_basis_name(value: object, name: str = "basis name") -> str:
    if not isinstance(value, str) or not _NAME_RE.match(value):
        raise LoadEnvelopeError(
            f"invalid {name} {value!r}; expected ^[a-z0-9][a-z0-9_-]{{0,47}}$"
        )
    return value


def _sha256_canonical(doc: object) -> str:
    return hashlib.sha256(canonical_json_bytes(doc)).hexdigest()


def _round_up_standard_radius_mm(radius_mm: float) -> float:
    """Pure-Python standard engineering fillet radius rounding (no CAD import)."""
    if radius_mm <= 0.0:
        return _STANDARD_FILLET_RADII_MM[0]
    for step in _STANDARD_FILLET_RADII_MM:
        if radius_mm <= step + 1.0e-9:
            return step
    return float(math.ceil(radius_mm - 1.0e-9))


def _cross2(
    a: tuple[float, float], b: tuple[float, float], p: tuple[float, float]
) -> float:
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def _signed_area_2d(vertices: Sequence[tuple[float, float]]) -> float:
    n = len(vertices)
    if n < 3:
        return 0.0
    total = 0.0
    for i in range(n):
        x1, y1 = vertices[i]
        x2, y2 = vertices[(i + 1) % n]
        total += x1 * y2 - x2 * y1
    return 0.5 * total


def polygon_area_2d(vertices_ccw: Sequence[tuple[float, float]]) -> float:
    """Non-negative area of a 2D polygon via the shoelace formula."""
    return abs(_signed_area_2d(vertices_ccw))


def _dedupe_ring_2d(
    points: Sequence[tuple[float, float]], eps: float = _GEOM_EPS
) -> tuple[tuple[float, float], ...]:
    out: list[tuple[float, float]] = []
    for pt in points:
        clean = (0.0 if pt[0] == 0.0 else pt[0], 0.0 if pt[1] == 0.0 else pt[1])
        if not out or math.hypot(clean[0] - out[-1][0], clean[1] - out[-1][1]) > eps:
            out.append(clean)
    while (
        len(out) > 1
        and math.hypot(out[0][0] - out[-1][0], out[0][1] - out[-1][1]) <= eps
    ):
        out.pop()
    return tuple(out)


def clip_convex_polygon_2d(
    subject_ccw: Sequence[tuple[float, float]],
    clip_ccw: Sequence[tuple[float, float]],
) -> tuple[tuple[float, float], ...]:
    """Sutherland-Hodgman clip of CCW ``subject_ccw`` against convex CCW ``clip_ccw``."""
    output = [(float(p[0]), float(p[1])) for p in subject_ccw]
    clip = [(float(p[0]), float(p[1])) for p in clip_ccw]
    if len(output) < 3 or len(clip) < 3:
        return ()

    n_clip = len(clip)
    for i in range(n_clip):
        if not output:
            return ()
        a = clip[i]
        b = clip[(i + 1) % n_clip]
        inp = output
        output = []
        s = inp[-1]
        s_val = _cross2(a, b, s)
        s_in = s_val >= -_GEOM_EPS
        for e in inp:
            e_val = _cross2(a, b, e)
            e_in = e_val >= -_GEOM_EPS
            denom = s_val - e_val
            if e_in:
                if not s_in and abs(denom) > 0.0:
                    t = min(1.0, max(0.0, s_val / denom))
                    output.append((s[0] + t * (e[0] - s[0]), s[1] + t * (e[1] - s[1])))
                output.append(e)
            elif s_in and abs(denom) > 0.0:
                t = min(1.0, max(0.0, s_val / denom))
                output.append((s[0] + t * (e[0] - s[0]), s[1] + t * (e[1] - s[1])))
            s = e
            s_val = e_val
            s_in = e_in

    deduped = _dedupe_ring_2d(output)
    if len(deduped) < 3 or polygon_area_2d(deduped) <= _CLIP_AREA_EPS:
        return ()
    return deduped


def _point_in_ccw_convex_polygon(
    point: tuple[float, float], polygon_ccw: Sequence[tuple[float, float]]
) -> bool:
    n = len(polygon_ccw)
    if n < 3:
        return False
    return all(
        _cross2(polygon_ccw[i], polygon_ccw[(i + 1) % n], point) >= -_GEOM_EPS
        for i in range(n)
    )


def _normalize_strict_convex_2d(
    vertices: Sequence[tuple[float, float]],
) -> tuple[tuple[float, float], ...]:
    n = len(vertices)
    if n < 3:
        raise LoadEnvelopeError(
            f"a 2D load polygon requires at least 3 vertices, got {n}"
        )
    for i in range(n):
        for j in range(i + 1, n):
            if (
                math.hypot(
                    vertices[i][0] - vertices[j][0], vertices[i][1] - vertices[j][1]
                )
                <= _GEOM_EPS
            ):
                raise LoadEnvelopeError(
                    f"2D load polygon has coincident vertices at indices {i} and {j}"
                )
    area = _signed_area_2d(vertices)
    if abs(area) <= _AREA_EPS:
        raise LoadEnvelopeError("2D load polygon is degenerate (area <= 1e-12)")
    ordered = tuple(reversed(vertices)) if area < 0.0 else tuple(vertices)

    total_turn = 0.0
    for i in range(n):
        p0 = ordered[i]
        p1 = ordered[(i + 1) % n]
        p2 = ordered[(i + 2) % n]
        e1x, e1y = p1[0] - p0[0], p1[1] - p0[1]
        e2x, e2y = p2[0] - p1[0], p2[1] - p1[1]
        cross = e1x * e2y - e1y * e2x
        dot = e1x * e2x + e1y * e2y
        if cross < -_GEOM_EPS:
            raise LoadEnvelopeError(
                f"2D load polygon is non-convex (reflex angle at vertex {(i + 1) % n})"
            )
        if abs(cross) <= _GEOM_EPS and dot <= 0.0:
            raise LoadEnvelopeError(
                f"2D load polygon backtracks at vertex {(i + 1) % n}"
            )
        total_turn += math.atan2(cross, dot)

    if abs(total_turn - 2.0 * math.pi) > _TURN_TOL_RAD:
        raise LoadEnvelopeError(
            "2D load polygon is self-intersecting or non-simple "
            f"(total exterior turn {total_turn:.6f} rad != 2*pi)"
        )
    return ordered


def _combine_face_forces(
    basis_cases: Sequence[LoadBasisCase],
    coefficients: Sequence[float],
) -> tuple[FaceForceEntry, ...]:
    combined: dict[str, list[float]] = {}
    for basis, coeff in zip(basis_cases, coefficients, strict=True):
        if abs(coeff) <= _ZERO_EPS:
            continue
        for entry in basis.face_forces_n:
            acc = combined.setdefault(entry.face, [0.0, 0.0, 0.0])
            acc[0] += coeff * entry.force_n[0]
            acc[1] += coeff * entry.force_n[1]
            acc[2] += coeff * entry.force_n[2]
    out: list[FaceForceEntry] = []
    for face in sorted(combined):
        fx, fy, fz = combined[face]
        if math.hypot(fx, fy, fz) > _ZERO_EPS:
            out.append(FaceForceEntry(face=face, force_n=(fx, fy, fz)))
    return tuple(out)


def _merge_envelope_angles(
    envelope_rays: int, vertices_2d: Sequence[tuple[float, float]]
) -> tuple[float, ...]:
    # Give vertex angles priority so exact polygon corners are always sampled directly.
    tagged: list[tuple[float, bool]] = [
        (k * 360.0 / float(envelope_rays), False) for k in range(envelope_rays)
    ]
    for vx, vy in vertices_2d:
        if abs(vx) <= _ZERO_EPS and abs(vy) <= _ZERO_EPS:
            continue
        ang = math.degrees(math.atan2(vy, vx)) % 360.0
        tagged.append((0.0 if ang >= 360.0 - _ANGLE_DEDUP_DEG else ang, True))
    tagged.sort(key=lambda item: (item[0], not item[1]))

    kept: list[tuple[float, bool]] = []
    for ang, is_vertex in tagged:
        if not kept:
            kept.append((ang, is_vertex))
            continue
        prev_ang, prev_vertex = kept[-1]
        if ang - prev_ang <= _ANGLE_DEDUP_DEG:
            if is_vertex and not prev_vertex:
                kept[-1] = (ang, True)
        else:
            kept.append((ang, is_vertex))
    if len(kept) > 1 and (360.0 - kept[-1][0] + kept[0][0]) <= _ANGLE_DEDUP_DEG:
        if kept[-1][1] and not kept[0][1]:
            kept[0] = (kept[-1][0], True)
        kept.pop()
    return tuple(ang for ang, _ in kept)


@dataclass(frozen=True, slots=True)
class LoadBasisCase:
    """One named basis load defined by physical face forces (in newton)."""

    name: str
    face_forces_n: tuple[FaceForceEntry, ...]

    def __post_init__(self) -> None:
        _clean_basis_name(self.name, "LoadBasisCase.name")
        if not isinstance(self.face_forces_n, Sequence) or isinstance(
            self.face_forces_n, (str, bytes)
        ):
            raise LoadEnvelopeError("face_forces_n must be a sequence")
        entries = tuple(self.face_forces_n)
        if not entries or not all(isinstance(e, FaceForceEntry) for e in entries):
            raise LoadEnvelopeError(
                f"basis {self.name!r} face_forces_n must be non-empty FaceForceEntry items"
            )
        seen: set[str] = set()
        for entry in entries:
            if entry.face in seen:
                raise LoadEnvelopeError(
                    f"basis {self.name!r} lists face {entry.face!r} more than once"
                )
            seen.add(entry.face)
        total_mag = sum(math.hypot(*e.force_n) for e in entries)
        if not math.isfinite(total_mag) or total_mag <= _ZERO_EPS:
            raise LoadEnvelopeError(
                f"basis {self.name!r} must have non-zero total load magnitude"
            )
        object.__setattr__(self, "face_forces_n", entries)

    def document(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "face_forces_n": [e.document() for e in self.face_forces_n],
        }


@dataclass(frozen=True, slots=True)
class LoadPolygon:
    """Convex polytope of basis-load coefficients (strictly normalized CCW in 2D)."""

    basis_names: tuple[str, ...]
    vertices: tuple[tuple[float, ...], ...]

    def __post_init__(self) -> None:
        if not isinstance(self.basis_names, Sequence) or isinstance(
            self.basis_names, (str, bytes)
        ):
            raise LoadEnvelopeError("basis_names must be a sequence of strings")
        names = tuple(_clean_basis_name(b, "basis_name") for b in self.basis_names)
        if not (2 <= len(names) <= MAX_BASIS_LOADS):
            raise LoadEnvelopeError(
                f"basis_names count must be in [2, {MAX_BASIS_LOADS}], got {len(names)}"
            )
        if len(set(names)) != len(names):
            raise LoadEnvelopeError("basis_names must be unique")

        if not isinstance(self.vertices, Sequence) or isinstance(
            self.vertices, (str, bytes)
        ):
            raise LoadEnvelopeError("vertices must be a sequence")
        if len(self.vertices) > MAX_POLYGON_VERTICES:
            raise LoadEnvelopeError(
                f"polygon exceeds MAX_POLYGON_VERTICES ({MAX_POLYGON_VERTICES})"
            )
        if not self.vertices:
            raise LoadEnvelopeError("polygon vertices must not be empty")

        dim = len(names)
        clean_verts: list[tuple[float, ...]] = []
        for idx, raw_v in enumerate(self.vertices):
            if (
                not isinstance(raw_v, Sequence)
                or isinstance(raw_v, (str, bytes))
                or len(raw_v) != dim
            ):
                raise LoadEnvelopeError(
                    f"vertex[{idx}] must have length {dim} matching basis_names"
                )
            clean_verts.append(
                tuple(
                    _clean_float(c, f"vertex[{idx}][{j}]") for j, c in enumerate(raw_v)
                )
            )

        if not any(abs(c) > _ZERO_EPS for v in clean_verts for c in v):
            raise LoadEnvelopeError("polygon must contain at least one non-zero vertex")

        if dim == 2:
            verts_2d = [(v[0], v[1]) for v in clean_verts]
            normalized = _normalize_strict_convex_2d(verts_2d)
            object.__setattr__(self, "vertices", normalized)
        else:
            object.__setattr__(self, "vertices", tuple(clean_verts))
        object.__setattr__(self, "basis_names", names)

    def document(self) -> dict[str, Any]:
        return {
            "basis_names": list(self.basis_names),
            "vertices": [[float(c) for c in v] for v in self.vertices],
        }


@dataclass(frozen=True, slots=True)
class VertexLinearScreen:
    """Small-strain linear superposition screening result at one polytope vertex."""

    vertex_index: int
    coefficients: tuple[float, ...]
    peak_von_mises_mpa: float
    peak_location_mm: tuple[float, float, float]
    safety_factor_linear: float | None
    max_displacement_mm: float
    violates_stress: bool
    violates_displacement: bool
    linear_status: LinearStatus
    safe_scale_factor: float | None

    def document(self) -> dict[str, Any]:
        return {
            "vertex_index": int(self.vertex_index),
            "coefficients": [float(c) for c in self.coefficients],
            "peak_von_mises_mpa": float(self.peak_von_mises_mpa),
            "peak_location_mm": [float(x) for x in self.peak_location_mm],
            "safety_factor_linear": self.safety_factor_linear,
            "max_displacement_mm": float(self.max_displacement_mm),
            "violates_stress": bool(self.violates_stress),
            "violates_displacement": bool(self.violates_displacement),
            "linear_status": self.linear_status,
            "safe_scale_factor": self.safe_scale_factor,
        }


@dataclass(frozen=True, slots=True)
class VertexVerification:
    """Direct nonlinear 3D FEM verification result at one governing polytope vertex."""

    vertex_index: int
    coefficients: tuple[float, ...]
    role: VertexRole
    converged: bool
    tier0_refused: bool
    verdict: str
    peak_von_mises_mpa: float | None
    stress_for_sf_mpa: float | None
    safety_factor: float | None
    max_displacement_mm: float | None
    violates_stress: bool
    violates_displacement: bool
    linear_stress_mpa: float
    linear_vs_nonlinear_stress_ratio: float | None
    linear_displacement_mm: float
    linear_vs_nonlinear_disp_ratio: float | None
    peak_status: str
    sharp_corners: tuple[dict[str, Any], ...]
    part_check_receipt_sha256: str | None
    reasons: tuple[str, ...]

    def document(self) -> dict[str, Any]:
        return {
            "vertex_index": int(self.vertex_index),
            "coefficients": [float(c) for c in self.coefficients],
            "role": self.role,
            "converged": bool(self.converged),
            "tier0_refused": bool(self.tier0_refused),
            "verdict": self.verdict,
            "peak_von_mises_mpa": self.peak_von_mises_mpa,
            "stress_for_sf_mpa": self.stress_for_sf_mpa,
            "safety_factor": self.safety_factor,
            "max_displacement_mm": self.max_displacement_mm,
            "violates_stress": bool(self.violates_stress),
            "violates_displacement": bool(self.violates_displacement),
            "linear_stress_mpa": float(self.linear_stress_mpa),
            "linear_vs_nonlinear_stress_ratio": self.linear_vs_nonlinear_stress_ratio,
            "linear_displacement_mm": float(self.linear_displacement_mm),
            "linear_vs_nonlinear_disp_ratio": self.linear_vs_nonlinear_disp_ratio,
            "peak_status": self.peak_status,
            "sharp_corners": [dict(c) for c in self.sharp_corners],
            "part_check_receipt_sha256": self.part_check_receipt_sha256,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True, slots=True)
class CandidateEditHint:
    """Actionable geometry-edit suggestion derived from a governing failure or corner."""

    kind: EditHintKind
    priority: int
    target: str
    magnitude_mm: float | None
    capability: str
    suggested_arguments: Mapping[str, Any]
    rationale: str

    def document(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "priority": int(self.priority),
            "target": self.target,
            "magnitude_mm": self.magnitude_mm,
            "capability": self.capability,
            "suggested_arguments": dict(self.suggested_arguments),
            "rationale": self.rationale,
        }


@dataclass(frozen=True, slots=True)
class OperatingEnvelope2D:
    """2D linear screening contour clipped against the allowed polygon plus FEM points."""

    basis_names: tuple[str, str]
    allowed_polygon: tuple[tuple[float, float], ...]
    linear_safe_contour: tuple[dict[str, Any], ...]
    safe_region_polygon: tuple[tuple[float, float], ...]
    linear_safe_area_fraction: float
    verified_points: tuple[dict[str, Any], ...]
    envelope_note: str

    def document(self) -> dict[str, Any]:
        return {
            "basis_names": list(self.basis_names),
            "allowed_polygon": [[float(x), float(y)] for x, y in self.allowed_polygon],
            "linear_safe_contour": [dict(c) for c in self.linear_safe_contour],
            "safe_region_polygon": [
                [float(x), float(y)] for x, y in self.safe_region_polygon
            ],
            "linear_safe_area_fraction": float(self.linear_safe_area_fraction),
            "verified_points": [dict(p) for p in self.verified_points],
            "envelope_note": self.envelope_note,
        }


@dataclass(frozen=True, slots=True)
class LoadHuntReport:
    """Tamper-evident ASME V&V 10 report for a convex load-combination hunt."""

    schema: str
    status: HuntStatus
    geometry_id: str
    brief_sha256: str
    load_case_sha256: str
    basis_names: tuple[str, ...]
    basis_cases: tuple[LoadBasisCase, ...]
    polygon_vertices: tuple[tuple[float, ...], ...]
    requirement_summary: Mapping[str, Any]
    linear_screen: tuple[VertexLinearScreen, ...]
    worst_linear_stress_vertex: int | None
    worst_linear_displacement_vertex: int | None
    verified_vertices: tuple[VertexVerification, ...]
    operating_envelope_2d: OperatingEnvelope2D | None
    candidate_edit_hints: tuple[CandidateEditHint, ...]
    warnings: tuple[str, ...]
    fem_solves_executed: int
    claim: Mapping[str, Any]
    receipt_sha256: str

    def document(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "status": self.status,
            "geometry_id": self.geometry_id,
            "brief_sha256": self.brief_sha256,
            "load_case_sha256": self.load_case_sha256,
            "basis_names": list(self.basis_names),
            "basis_cases": [b.document() for b in self.basis_cases],
            "polygon_vertices": [[float(c) for c in v] for v in self.polygon_vertices],
            "requirement_summary": dict(self.requirement_summary),
            "linear_screen": [v.document() for v in self.linear_screen],
            "worst_linear_stress_vertex": self.worst_linear_stress_vertex,
            "worst_linear_displacement_vertex": self.worst_linear_displacement_vertex,
            "verified_vertices": [v.document() for v in self.verified_vertices],
            "operating_envelope_2d": (
                None
                if self.operating_envelope_2d is None
                else self.operating_envelope_2d.document()
            ),
            "candidate_edit_hints": [h.document() for h in self.candidate_edit_hints],
            "warnings": list(self.warnings),
            "fem_solves_executed": int(self.fem_solves_executed),
            "claim": dict(self.claim),
            "receipt_sha256": self.receipt_sha256,
        }


def axial_lateral_basis_and_polygon(
    mesh: CanonicalMesh3D,
    brief: DesignBrief3D,
    *,
    axial_range: tuple[float, float] = (0.0, 1.15),
    lateral_share: float = 0.30,
    polygon_vertices: Sequence[Sequence[float]] | None = None,
) -> tuple[tuple[LoadBasisCase, LoadBasisCase], LoadPolygon]:
    """Derive orthogonal ``axial`` and ``lateral`` basis loads and a 2D load polygon."""
    loaded_faces = [f for f in brief.faces if f.role == "loaded"]
    if not loaded_faces:
        raise LoadEnvelopeError("design brief has no loaded faces")
    pinned = [f.face_tag for f in loaded_faces if f.pin]
    if pinned:
        raise LoadEnvelopeError(
            "unilateral pin load(s) are not linearly superposable and cannot be "
            f"screened with load envelopes: {', '.join(sorted(pinned))}"
        )

    areas = face_areas_mm2(mesh)
    normals = face_outward_normals(mesh)
    axial_entries: list[FaceForceEntry] = []
    nom_tractions: list[TractionBC3D] = []

    for face in loaded_faces:
        tag = face.face_tag
        if tag not in mesh.semantic_face_tags:
            raise LoadEnvelopeError(
                f"loaded face {tag!r} is missing from mesh semantic_face_tags"
            )
        area = float(areas.get(tag, 0.0))
        if area <= _AREA_EPS:
            raise LoadEnvelopeError(f"loaded face {tag!r} has non-positive area")
        if face.force_n is not None:
            force = (
                _clean_float(face.force_n[0], f"force_n[{tag}][0]"),
                _clean_float(face.force_n[1], f"force_n[{tag}][1]"),
                _clean_float(face.force_n[2], f"force_n[{tag}][2]"),
            )
        elif face.pressure_mpa is not None:
            normal = normals.get(tag)
            if normal is None:
                raise LoadEnvelopeError(
                    f"loaded face {tag!r} has no outward normal for pressure conversion"
                )
            p_mpa = _clean_float(face.pressure_mpa, f"pressure_mpa[{tag}]")
            # Match brief_3d.derive_tractions_mpa sign: positive pressure pushes inward.
            force = (
                -p_mpa * float(normal[0]) * area,
                -p_mpa * float(normal[1]) * area,
                -p_mpa * float(normal[2]) * area,
            )
        else:
            raise LoadEnvelopeError(
                f"loaded face {tag!r} requires either force_n or pressure_mpa"
            )
        axial_entries.append(FaceForceEntry(face=tag, force_n=force))
        nom_tractions.append(
            TractionBC3D(
                name=f"axial_{tag}"[:64],
                face_tags=(tag,),
                traction_mpa=(force[0] / area, force[1] / area, force[2] / area),
                pin=False,
            )
        )

    axial = LoadBasisCase(name="axial", face_forces_n=tuple(axial_entries))
    try:
        axis = shift_axis_for(nom_tractions, areas)
    except ValueError as exc:
        raise LoadEnvelopeError(str(exc)) from exc
    lat_tractions = rotate_tractions(nom_tractions, axis, 90.0)
    lat_entries: list[FaceForceEntry] = []
    for bc in lat_tractions:
        tag = bc.face_tags[0]
        area = float(areas[tag])
        lat_entries.append(
            FaceForceEntry(
                face=tag,
                force_n=(
                    float(bc.traction_mpa[0]) * area,
                    float(bc.traction_mpa[1]) * area,
                    float(bc.traction_mpa[2]) * area,
                ),
            )
        )
    lateral = LoadBasisCase(name="lateral", face_forces_n=tuple(lat_entries))

    if polygon_vertices is None:
        if len(axial_range) != 2:
            raise LoadEnvelopeError("axial_range must be a (min, max) pair")
        a_min = _clean_float(axial_range[0], "axial_range[0]")
        a_max = _clean_float(axial_range[1], "axial_range[1]")
        if a_min >= a_max:
            raise LoadEnvelopeError(
                "axial_range must satisfy axial_range[0] < axial_range[1]"
            )
        lat = _clean_float(lateral_share, "lateral_share")
        if lat <= 0.0:
            raise LoadEnvelopeError("lateral_share must be > 0")
        verts: tuple[tuple[float, float], ...] = (
            (a_min, -lat),
            (a_max, -lat),
            (a_max, lat),
            (a_min, lat),
        )
        polygon = LoadPolygon(basis_names=("axial", "lateral"), vertices=verts)
    else:
        clean_custom: list[tuple[float, ...]] = []
        for i, row in enumerate(polygon_vertices):
            if not isinstance(row, Sequence) or isinstance(row, (str, bytes)):
                raise LoadEnvelopeError(f"polygon_vertices[{i}] must be a sequence")
            clean_custom.append(
                tuple(
                    _clean_float(c, f"polygon_vertices[{i}][{j}]")
                    for j, c in enumerate(row)
                )
            )
        polygon = LoadPolygon(
            basis_names=("axial", "lateral"),
            vertices=tuple(clean_custom),
        )
    return (axial, lateral), polygon


def _is_refusal_without_valid_solve(vertex: VertexVerification) -> bool:
    return vertex.tier0_refused or (vertex.verdict == "REFUSED" and vertex.converged)


def _select_verification_vertices(
    screen: Sequence[VertexLinearScreen],
    worst_stress_idx: int | None,
    worst_disp_idx: int | None,
    max_verified_vertices: int,
) -> list[tuple[int, VertexRole]]:
    selected: list[tuple[int, VertexRole]] = []
    seen: set[int] = set()
    if worst_stress_idx is not None:
        selected.append((worst_stress_idx, "worst_stress"))
        seen.add(worst_stress_idx)
    if (
        len(selected) < max_verified_vertices
        and worst_disp_idx is not None
        and worst_disp_idx not in seen
    ):
        selected.append((worst_disp_idx, "worst_displacement"))
        seen.add(worst_disp_idx)
    if len(selected) < max_verified_vertices:
        extras = [
            v
            for v in screen
            if v.vertex_index not in seen
            and any(abs(c) > _ZERO_EPS for c in v.coefficients)
        ]
        extras.sort(
            key=lambda v: (
                v.safe_scale_factor if v.safe_scale_factor is not None else math.inf,
                v.vertex_index,
            )
        )
        for v in extras[: max_verified_vertices - len(selected)]:
            selected.append((v.vertex_index, "budgeted_extra"))
            seen.add(v.vertex_index)
    return selected


def _build_edit_hints(
    verified: Sequence[VertexVerification],
    sens_by_vertex: Mapping[int, Mapping[str, Any] | None],
    requirement: PartRequirement,
) -> tuple[CandidateEditHint, ...]:
    if not verified:
        return ()

    stress_failures = [
        v
        for v in verified
        if v.converged and v.verdict != "REFUSED" and v.violates_stress
    ]
    disp_failures = [
        v
        for v in verified
        if v.converged and v.verdict != "REFUSED" and v.violates_displacement
    ]
    unproven_corners = [
        v for v in verified if v.verdict == "UNPROVEN" and v.sharp_corners
    ]

    governing: VertexVerification | None = None
    if stress_failures:
        governing = min(
            stress_failures,
            key=lambda v: (
                v.safety_factor if v.safety_factor is not None else math.inf,
                v.vertex_index,
            ),
        )
    elif disp_failures:
        governing = disp_failures[0]
    elif unproven_corners:
        governing = unproven_corners[0]
    if governing is None:
        return ()

    raw_hints: list[
        tuple[float, EditHintKind, str, float | None, str, dict[str, Any], str]
    ] = []

    corner_items: list[tuple[float, dict[str, Any]]] = []
    for corner in governing.sharp_corners:
        raw_r = _clean_optional_finite(corner.get("radius_mm"))
        faces = corner.get("faces")
        if (
            raw_r is None
            or raw_r <= requirement.corner_radius_mm
            or not isinstance(faces, Sequence)
            or isinstance(faces, (str, bytes))
            or len(faces) != 2
        ):
            continue
        rounded = _round_up_standard_radius_mm(raw_r)
        corner_items.append(
            (
                rounded,
                {
                    "faces": [str(faces[0]), str(faces[1])],
                    "radius_mm": rounded,
                },
            )
        )
    corner_items.sort(
        key=lambda item: (item[0], item[1]["faces"][0], item[1]["faces"][1])
    )
    for rounded, corner_arg in corner_items:
        a, b = corner_arg["faces"]
        raw_hints.append(
            (
                rounded,
                "round_corners",
                f"{a}:{b}",
                rounded,
                "design.round_corners_3d",
                {"corners": [corner_arg]},
                (
                    f"Inner corner between {a} and {b} needs at least "
                    f"{rounded:g} mm fillet radius (above assumed "
                    f"{requirement.corner_radius_mm:g} mm)."
                ),
            )
        )

    if governing.violates_stress:
        sens_doc = sens_by_vertex.get(governing.vertex_index)
        stress_target = requirement.limit_mpa / requirement.safety_factor_target
        stress_now = governing.stress_for_sf_mpa
        if (
            isinstance(sens_doc, Mapping)
            and stress_now is not None
            and stress_now > stress_target
        ):
            face_sens = sens_doc.get("face_sensitivities")
            move_items: list[tuple[float, str, float]] = []
            if isinstance(face_sens, Sequence) and not isinstance(
                face_sens, (str, bytes)
            ):
                for entry in face_sens:
                    if not isinstance(entry, Mapping):
                        continue
                    slope = _clean_optional_finite(entry.get("d_peak_vm_mpa_per_mm"))
                    tag = entry.get("face_tag")
                    if (
                        slope is None
                        or slope >= -_SENS_SLOPE_EPS
                        or not isinstance(tag, str)
                        or not tag.strip()
                    ):
                        continue
                    delta = (stress_now - stress_target) / abs(slope)
                    clamped = min(_MAX_OFFSET_MM, max(_MIN_OFFSET_MM, delta))
                    move_items.append((clamped, tag, slope))
            move_items.sort(key=lambda item: (item[0], item[1]))
            for clamped, tag, slope in move_items[:3]:
                raw_hints.append(
                    (
                        clamped,
                        "move_face",
                        tag,
                        clamped,
                        "design.reshape_part_3d",
                        {"face_tag": tag, "offset_mm": clamped},
                        (
                            f"First-order sensitivity d(peak_von_mises)/dn = {slope:.3g} "
                            f"MPa/mm suggests offsetting face '{tag}' outward by about "
                            f"{clamped:.3g} mm to approach {stress_target:.4g} MPa."
                        ),
                    )
                )

    if governing.violates_displacement and not governing.violates_stress:
        raw_hints.append(
            (
                math.inf,
                "reshape_part",
                "overall_stiffness",
                None,
                "design.reshape_part_3d",
                {"goal": "increase_stiffness"},
                (
                    f"Vertex {governing.vertex_index} passes stress limits but exceeds "
                    "the maximum displacement limit; increase section depth or add ribs."
                ),
            )
        )

    hints: list[CandidateEditHint] = []
    for priority, (_, kind, target, mag, cap, args, rationale) in enumerate(
        raw_hints, start=1
    ):
        hints.append(
            CandidateEditHint(
                kind=kind,
                priority=priority,
                target=target,
                magnitude_mm=mag,
                capability=cap,
                suggested_arguments=args,
                rationale=rationale,
            )
        )
    return tuple(hints)


def hunt_worst_load_3d(
    mesh: CanonicalMesh3D,
    *,
    dirichlet_bcs: Sequence[DirichletBC3D],
    basis_cases: Sequence[LoadBasisCase],
    polygon: LoadPolygon,
    youngs_modulus_mpa: float,
    poisson_ratio: float,
    density_g_per_cm3: float,
    requirement: PartRequirement,
    brief_sha256: str,
    load_case_sha256: str,
    max_displacement_mm_limit: float | None = None,
    max_verified_vertices: int = 2,
    peak_check: PeakCheckMode = "auto",
    load_steps: int = 2,
    envelope_rays: int = DEFAULT_ENVELOPE_RAYS,
    charge: Callable[[int], None] | None = None,
    backend: Solver3D | None = None,
    finer: FinerMesh | None = None,
    max_nodes: int = 50_000,
    deadline: float | None = None,
) -> LoadHuntReport:
    """Screen a convex load polytope linearly and verify governing vertices via FEM."""
    _clean_nonempty_str(brief_sha256, "brief_sha256")
    _clean_nonempty_str(load_case_sha256, "load_case_sha256")
    basis_tuple = tuple(basis_cases)
    if tuple(b.name for b in basis_tuple) != polygon.basis_names:
        raise LoadEnvelopeError(
            "basis_cases names must match polygon.basis_names in exact order"
        )
    if (
        isinstance(max_verified_vertices, bool)
        or not isinstance(max_verified_vertices, int)
        or not (1 <= max_verified_vertices <= 8)
    ):
        raise LoadEnvelopeError("max_verified_vertices must be an integer in [1, 8]")
    if (
        isinstance(envelope_rays, bool)
        or not isinstance(envelope_rays, int)
        or envelope_rays < 8
    ):
        raise LoadEnvelopeError("envelope_rays must be an integer >= 8")
    disp_limit: float | None = None
    if max_displacement_mm_limit is not None:
        disp_limit = _clean_float(
            max_displacement_mm_limit, "max_displacement_mm_limit"
        )
        if disp_limit <= 0.0:
            raise LoadEnvelopeError("max_displacement_mm_limit must be > 0")

    areas = face_areas_mm2(mesh)
    clamped_faces = {tag for bc in dirichlet_bcs for tag in bc.face_tags}
    basis_tractions: list[tuple[TractionBC3D, ...]] = []
    for basis in basis_tuple:
        for entry in basis.face_forces_n:
            if entry.face not in mesh.semantic_face_tags:
                raise LoadEnvelopeError(
                    f"basis {basis.name!r} references unknown face {entry.face!r}"
                )
            if areas.get(entry.face, 0.0) <= _AREA_EPS:
                raise LoadEnvelopeError(
                    f"basis {basis.name!r} references zero-area face {entry.face!r}"
                )
            if entry.face in clamped_faces:
                raise LoadEnvelopeError(
                    f"basis {basis.name!r} targets clamped/supported face {entry.face!r}"
                )
        try:
            basis_tractions.append(
                face_forces_to_tractions(
                    basis.face_forces_n, areas, prefix=f"env_{basis.name}"
                )
            )
        except FailureRegressionError as exc:
            raise LoadEnvelopeError(str(exc)) from exc

    spend = charge if charge is not None else (lambda _n: None)
    spend(1)
    try:
        linear = LinearPart(
            mesh,
            youngs_modulus_mpa=float(youngs_modulus_mpa),
            poisson_ratio=float(poisson_ratio),
            dirichlet_bcs=dirichlet_bcs,
            load_cases=basis_tractions,
        )
        u_basis = linear.displacements()
    except ValueError as exc:
        raise LoadEnvelopeError(str(exc)) from exc
    total_solves = 1

    sigma_basis = [linear.stress_tensors(u) for u in u_basis]
    nodes_arr = np.asarray(mesh.nodes, dtype=np.float64)
    cells_arr = np.asarray(linear.cells, dtype=np.int64)
    centroids = nodes_arr[cells_arr].mean(axis=1)
    stress_target = requirement.limit_mpa / requirement.safety_factor_target

    # ---- Stage 1: Exact linear superposition on polytope vertices -----------
    screen_results: list[VertexLinearScreen] = []
    for v_idx, coeffs in enumerate(polygon.vertices):
        if all(abs(c) <= _ZERO_EPS for c in coeffs):
            screen_results.append(
                VertexLinearScreen(
                    vertex_index=v_idx,
                    coefficients=coeffs,
                    peak_von_mises_mpa=0.0,
                    peak_location_mm=(0.0, 0.0, 0.0),
                    safety_factor_linear=None,
                    max_displacement_mm=0.0,
                    violates_stress=False,
                    violates_displacement=False,
                    linear_status="LINEAR_SAFE",
                    safe_scale_factor=None,
                )
            )
            continue

        sigma = np.zeros_like(sigma_basis[0])
        u = np.zeros_like(u_basis[0])
        for coeff, s_k, u_k in zip(coeffs, sigma_basis, u_basis, strict=True):
            if abs(coeff) > _ZERO_EPS:
                sigma += coeff * s_k
                u += coeff * u_k

        vm = von_mises_from_tensors(sigma)
        flat_idx = int(np.argmax(vm))
        peak_elem = int(np.unravel_index(flat_idx, vm.shape)[0])
        peak_vm = float(vm.reshape(-1)[flat_idx])
        loc = centroids[peak_elem]
        peak_loc = (float(loc[0]), float(loc[1]), float(loc[2]))
        max_disp = float(np.max(np.linalg.norm(u, axis=1)))

        sf_linear = float(requirement.limit_mpa / max(peak_vm, _STRESS_EPS))
        s_stress = stress_target / peak_vm if peak_vm > _STRESS_EPS else math.inf
        s_disp = (
            disp_limit / max_disp
            if (disp_limit is not None and max_disp > _DISP_EPS)
            else math.inf
        )
        safe_scale = min(s_stress, s_disp)
        safe_scale_opt = float(safe_scale) if math.isfinite(safe_scale) else None
        violates_stress = peak_vm > stress_target
        violates_disp = disp_limit is not None and max_disp > disp_limit
        lin_status: LinearStatus = (
            "LINEAR_VIOLATED" if (violates_stress or violates_disp) else "LINEAR_SAFE"
        )
        screen_results.append(
            VertexLinearScreen(
                vertex_index=v_idx,
                coefficients=coeffs,
                peak_von_mises_mpa=peak_vm,
                peak_location_mm=peak_loc,
                safety_factor_linear=sf_linear,
                max_displacement_mm=max_disp,
                violates_stress=violates_stress,
                violates_displacement=violates_disp,
                linear_status=lin_status,
                safe_scale_factor=safe_scale_opt,
            )
        )

    nonzero_screen = [
        v for v in screen_results if any(abs(c) > _ZERO_EPS for c in v.coefficients)
    ]
    worst_stress_idx = (
        max(
            nonzero_screen, key=lambda v: (v.peak_von_mises_mpa, -v.vertex_index)
        ).vertex_index
        if nonzero_screen
        else None
    )
    worst_disp_idx = (
        max(
            nonzero_screen, key=lambda v: (v.max_displacement_mm, -v.vertex_index)
        ).vertex_index
        if nonzero_screen
        else None
    )

    warnings: list[str] = []

    # ---- 2D radial contour (linear screening only) --------------------------
    contour_entries: list[dict[str, Any]] = []
    safe_region_polygon: tuple[tuple[float, float], ...] = ()
    linear_safe_area_fraction = 0.0
    allowed_2d: tuple[tuple[float, float], ...] = ()
    if len(polygon.basis_names) == 2:
        allowed_2d = tuple((float(v[0]), float(v[1])) for v in polygon.vertices)
        angles_deg = _merge_envelope_angles(envelope_rays, allowed_2d)
        max_vert_norm = max(math.hypot(x, y) for x, y in allowed_2d)
        far_cap = 100.0 * max(1.0, max_vert_norm)
        s_poly_pts: list[tuple[float, float]] = []
        any_unbounded = False

        for ang_deg in angles_deg:
            rad = math.radians(ang_deg)
            cx, sy = math.cos(rad), math.sin(rad)
            sigma_d = cx * sigma_basis[0] + sy * sigma_basis[1]
            u_d = cx * u_basis[0] + sy * u_basis[1]
            peak_vm_d = float(np.max(von_mises_from_tensors(sigma_d)))
            max_disp_d = float(np.max(np.linalg.norm(u_d, axis=1)))
            s_stress_d = (
                stress_target / peak_vm_d if peak_vm_d > _STRESS_EPS else math.inf
            )
            s_disp_d = (
                disp_limit / max_disp_d
                if (disp_limit is not None and max_disp_d > _DISP_EPS)
                else math.inf
            )
            r = min(s_stress_d, s_disp_d)
            limiting = "displacement" if s_disp_d < s_stress_d else "stress"
            if math.isfinite(r):
                pt = (r * cx, r * sy)
                inside = _point_in_ccw_convex_polygon(pt, allowed_2d)
                contour_entries.append(
                    {
                        "angle_deg": float(ang_deg),
                        "direction": [float(cx), float(sy)],
                        "safe_scale_factor": float(r),
                        "point": [float(pt[0]), float(pt[1])],
                        "limiting_criterion": limiting,
                        "inside_allowed_polygon": inside,
                    }
                )
                s_poly_pts.append(pt)
            else:
                any_unbounded = True
                contour_entries.append(
                    {
                        "angle_deg": float(ang_deg),
                        "direction": [float(cx), float(sy)],
                        "safe_scale_factor": None,
                        "point": None,
                        "limiting_criterion": limiting,
                        "inside_allowed_polygon": False,
                    }
                )
                s_poly_pts.append((far_cap * cx, far_cap * sy))

        if any_unbounded:
            warnings.append(
                "One or more 2D envelope directions had near-zero linear stress and "
                "displacement (degenerate or canceling basis loads); clipping used a "
                "finite outer cap."
            )
        safe_region_polygon = clip_convex_polygon_2d(s_poly_pts, allowed_2d)
        allowed_area = polygon_area_2d(allowed_2d)
        if allowed_area > _AREA_EPS:
            linear_safe_area_fraction = min(
                1.0, max(0.0, polygon_area_2d(safe_region_polygon) / allowed_area)
            )

    # ---- Stage 2: Direct nonlinear 3D FEM verification of governing vertices -
    selected = _select_verification_vertices(
        screen_results, worst_stress_idx, worst_disp_idx, max_verified_vertices
    )
    verified: list[VertexVerification] = []
    sens_by_vertex: dict[int, Mapping[str, Any] | None] = {}

    for idx, (v_idx, role) in enumerate(selected):
        v_screen = screen_results[v_idx]
        combined_forces = _combine_face_forces(basis_tuple, v_screen.coefficients)
        if not combined_forces:
            raise LoadEnvelopeError(
                f"vertex {v_idx} ({v_screen.coefficients}) produces zero net force on every face"
            )
        try:
            v_tractions = face_forces_to_tractions(
                combined_forces, areas, prefix=f"hunt_v{v_idx}"
            )
        except FailureRegressionError as exc:
            raise LoadEnvelopeError(str(exc)) from exc

        report = run_part_check(
            mesh,
            dirichlet_bcs=dirichlet_bcs,
            traction_bcs=v_tractions,
            youngs_modulus_mpa=float(youngs_modulus_mpa),
            poisson_ratio=float(poisson_ratio),
            density_g_per_cm3=float(density_g_per_cm3),
            requirement=requirement,
            held_out=False,
            energy_bound=False,
            peak_check=peak_check,
            sensitivities="auto" if idx == 0 else "never",
            load_steps=load_steps,
            charge=charge,
            backend=backend,
            finer=finer,
            max_nodes=max_nodes,
            deadline=deadline,
        )
        total_solves += report.fem_solves_executed
        doc = report.document
        sens_doc = doc.get("sensitivities")
        sens_by_vertex[v_idx] = sens_doc if isinstance(sens_doc, Mapping) else None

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

        if tier0_refused:
            converged = False
        else:
            raw_conv = bool(nominal.get("converged")) if nominal is not None else False
            if isinstance(pos_jac, Mapping) and pos_jac.get("ok") is False:
                det_ok = False
            elif min_det_f is None:
                det_ok = True
            else:
                det_val = _clean_optional_finite(min_det_f)
                det_ok = det_val is not None and det_val > 0.0
            converged = raw_conv and det_ok

        peak_vm_nl = (
            _clean_optional_finite(nominal.get("peak_von_mises_mpa"))
            if nominal is not None and not tier0_refused
            else None
        )
        stress_sf = (
            _clean_optional_finite(nominal.get("stress_for_sf_mpa"))
            if nominal is not None and not tier0_refused
            else None
        )
        sf_nl = (
            _clean_optional_finite(nominal.get("safety_factor"))
            if nominal is not None and not tier0_refused
            else None
        )
        disp_nl = (
            _clean_optional_finite(nominal.get("max_displacement_mm"))
            if nominal is not None and not tier0_refused
            else None
        )

        violates_stress = (
            not tier0_refused
            and converged
            and report.verdict != "REFUSED"
            and (
                report.verdict == "FAIL"
                or (sf_nl is not None and sf_nl < requirement.safety_factor_target)
            )
        )
        violates_disp = (
            not tier0_refused
            and converged
            and report.verdict != "REFUSED"
            and disp_limit is not None
            and disp_nl is not None
            and disp_nl > disp_limit
        )

        stress_ratio = (
            v_screen.peak_von_mises_mpa / stress_sf
            if (converged and stress_sf is not None and stress_sf > _STRESS_EPS)
            else None
        )
        disp_ratio = (
            v_screen.max_displacement_mm / disp_nl
            if (converged and disp_nl is not None and disp_nl > _DISP_EPS)
            else None
        )
        peak_status = str((doc.get("peak_stress") or {}).get("status", "NOT_CHECKED"))
        sharp_corners = tuple(
            dict(c) for c in (doc.get("sharp_corners") or ()) if isinstance(c, Mapping)
        )
        reasons = [str(r) for r in (doc.get("reasons") or ())]
        if violates_disp and disp_nl is not None and disp_limit is not None:
            reasons.append(
                f"max displacement {disp_nl:.4g} mm exceeded limit {disp_limit:.4g} mm"
            )
        if report.verdict == "NEAR_MISS":
            warnings.append(
                f"Verified vertex {v_idx} ({role}) returned NEAR_MISS "
                f"(safety_factor={sf_nl})."
            )

        verified.append(
            VertexVerification(
                vertex_index=v_idx,
                coefficients=v_screen.coefficients,
                role=role,
                converged=converged,
                tier0_refused=tier0_refused,
                verdict=report.verdict,
                peak_von_mises_mpa=peak_vm_nl,
                stress_for_sf_mpa=stress_sf,
                safety_factor=sf_nl,
                max_displacement_mm=disp_nl,
                violates_stress=violates_stress,
                violates_displacement=violates_disp,
                linear_stress_mpa=v_screen.peak_von_mises_mpa,
                linear_vs_nonlinear_stress_ratio=stress_ratio,
                linear_displacement_mm=v_screen.max_displacement_mm,
                linear_vs_nonlinear_disp_ratio=disp_ratio,
                peak_status=peak_status,
                sharp_corners=sharp_corners,
                part_check_receipt_sha256=report.receipt_sha256,
                reasons=tuple(reasons),
            )
        )

    # ---- Exact HuntStatus precedence ----------------------------------------
    if verified and all(_is_refusal_without_valid_solve(v) for v in verified):
        status: HuntStatus = "REFUSED"
    elif any(
        v.converged
        and v.verdict != "REFUSED"
        and (
            v.verdict == "FAIL"
            or (
                v.safety_factor is not None
                and v.safety_factor < requirement.safety_factor_target
            )
            or v.violates_displacement
        )
        for v in verified
    ):
        status = "FAILURE_FOUND"
    elif not verified or any(
        v.verdict == "UNPROVEN" or not v.converged or v.verdict == "REFUSED"
        for v in verified
    ):
        status = "UNPROVEN"
    else:
        status = "NO_FAILURE_FOUND"

    # ---- Build OperatingEnvelope2D ------------------------------------------
    operating_envelope: OperatingEnvelope2D | None = None
    if len(polygon.basis_names) == 2:
        verified_points = tuple(
            {
                "vertex_index": v.vertex_index,
                "coefficients": [float(v.coefficients[0]), float(v.coefficients[1])],
                "role": v.role,
                "verdict": v.verdict,
                "converged": v.converged,
                "tier0_refused": v.tier0_refused,
                "safety_factor": v.safety_factor,
                "max_displacement_mm": v.max_displacement_mm,
                "violates_stress": v.violates_stress,
                "violates_displacement": v.violates_displacement,
                "verification_basis": "direct_nonlinear_fem",
            }
            for v in verified
        )
        operating_envelope = OperatingEnvelope2D(
            basis_names=(polygon.basis_names[0], polygon.basis_names[1]),
            allowed_polygon=allowed_2d,
            linear_safe_contour=tuple(contour_entries),
            safe_region_polygon=safe_region_polygon,
            linear_safe_area_fraction=linear_safe_area_fraction,
            verified_points=verified_points,
            envelope_note=(
                "linear_safe_contour and safe_region_polygon come from small-strain "
                "linear superposition on the fixed mesh (screening only); "
                "verified_points are direct nonlinear 3D FEM checks. Not experimental "
                "validation."
            ),
        )

    # ---- Stage 3: Candidate edit hints --------------------------------------
    edit_hints = _build_edit_hints(verified, sens_by_vertex, requirement)

    req_summary: dict[str, Any] = {
        **requirement.document(),
        "max_displacement_mm_limit": disp_limit,
    }
    claim: dict[str, Any] = {
        "numerical_only": True,
        "experimental_validation_tier": "UNVALIDATED",
        "scope": ENVELOPE_SCOPE,
    }
    unsigned_doc: dict[str, Any] = {
        "schema": LOAD_ENVELOPE_SCHEMA,
        "status": status,
        "geometry_id": mesh.mesh_id,
        "brief_sha256": brief_sha256,
        "load_case_sha256": load_case_sha256,
        "basis_names": list(polygon.basis_names),
        "basis_cases": [b.document() for b in basis_tuple],
        "polygon_vertices": [[float(c) for c in v] for v in polygon.vertices],
        "requirement_summary": req_summary,
        "linear_screen": [v.document() for v in screen_results],
        "worst_linear_stress_vertex": worst_stress_idx,
        "worst_linear_displacement_vertex": worst_disp_idx,
        "verified_vertices": [v.document() for v in verified],
        "operating_envelope_2d": (
            None if operating_envelope is None else operating_envelope.document()
        ),
        "candidate_edit_hints": [h.document() for h in edit_hints],
        "warnings": warnings,
        "fem_solves_executed": total_solves,
        "claim": claim,
    }
    receipt = _sha256_canonical(unsigned_doc)
    return LoadHuntReport(
        schema=LOAD_ENVELOPE_SCHEMA,
        status=status,
        geometry_id=mesh.mesh_id,
        brief_sha256=brief_sha256,
        load_case_sha256=load_case_sha256,
        basis_names=polygon.basis_names,
        basis_cases=basis_tuple,
        polygon_vertices=polygon.vertices,
        requirement_summary=req_summary,
        linear_screen=tuple(screen_results),
        worst_linear_stress_vertex=worst_stress_idx,
        worst_linear_displacement_vertex=worst_disp_idx,
        verified_vertices=tuple(verified),
        operating_envelope_2d=operating_envelope,
        candidate_edit_hints=edit_hints,
        warnings=tuple(warnings),
        fem_solves_executed=total_solves,
        claim=claim,
        receipt_sha256=receipt,
    )


def regression_cases_from_hunt(
    report: LoadHuntReport,
) -> tuple[FailureRegressionCase, ...]:
    """Extract permanent failure regression cases from failing or non-converged vertices."""
    sf_target = float(report.requirement_summary["safety_factor_target"])
    disp_limit_raw = report.requirement_summary.get("max_displacement_mm_limit")
    disp_limit = float(disp_limit_raw) if disp_limit_raw is not None else None
    out: list[FailureRegressionCase] = []
    for vertex in report.verified_vertices:
        failed_physical = (
            vertex.converged
            and vertex.verdict != "REFUSED"
            and (vertex.violates_stress or vertex.violates_displacement)
        )
        failed_convergence = (not vertex.converged) and (not vertex.tier0_refused)
        if not (failed_physical or failed_convergence):
            continue
        combined = _combine_face_forces(report.basis_cases, vertex.coefficients)
        if not combined:
            continue
        role_slug = vertex.role.replace("_", "-")
        case_id = f"envelope-v{vertex.vertex_index}-{role_slug}"
        if not vertex.converged:
            trigger: Literal[
                "safety_factor", "max_displacement_mm", "non_converged"
            ] = "non_converged"
            discovered: float | None = None
            limit: float | None = None
            label = (
                f"Envelope vertex {vertex.vertex_index} ({vertex.role}) non-converged"
            )
        elif vertex.violates_stress:
            trigger = "safety_factor"
            discovered = vertex.safety_factor
            limit = sf_target
            label = (
                f"Envelope vertex {vertex.vertex_index} ({vertex.role}) stress failure"
            )
        else:
            trigger = "max_displacement_mm"
            discovered = vertex.max_displacement_mm
            limit = disp_limit
            label = f"Envelope vertex {vertex.vertex_index} ({vertex.role}) displacement failure"
        out.append(
            FailureRegressionCase(
                case_id=case_id,
                label=label,
                face_forces=combined,
                discovered_on_geometry_id=report.geometry_id,
                discovered_on_brief_sha256=report.brief_sha256,
                trigger_qoi=trigger,
                discovered_value=discovered,
                limit_value=limit,
                basis_names=report.basis_names,
                coefficients=vertex.coefficients,
                source_envelope_receipt_sha256=report.receipt_sha256,
                max_displacement_mm_limit=disp_limit,
            )
        )
    return tuple(out)


def verify_load_envelope_report(
    doc: Mapping[str, Any],
) -> tuple[bool, tuple[str, ...]]:
    """Verify schema, exact keys, status, ASME V&V 10 claim invariants, and receipt hash."""
    if not isinstance(doc, Mapping):
        return False, ("load envelope report must be a mapping",)
    errors: list[str] = []
    if doc.get("schema") != LOAD_ENVELOPE_SCHEMA:
        errors.append(
            f"invalid schema {doc.get('schema')!r}; expected {LOAD_ENVELOPE_SCHEMA!r}"
        )
    diff = set(doc.keys()) ^ _REPORT_KEYS
    if diff:
        errors.append(f"load envelope report keys mismatch: {sorted(diff)}")
    status = doc.get("status")
    if status not in _VALID_STATUSES:
        errors.append(f"invalid status {status!r}")
    for key in ("geometry_id", "brief_sha256", "load_case_sha256", "receipt_sha256"):
        val = doc.get(key)
        if not isinstance(val, str) or not val.strip():
            errors.append(f"{key} must be a non-empty string")
    if not isinstance(doc.get("requirement_summary"), Mapping):
        errors.append("requirement_summary must be a mapping")
    for seq_key in (
        "basis_names",
        "basis_cases",
        "polygon_vertices",
        "linear_screen",
        "verified_vertices",
        "candidate_edit_hints",
        "warnings",
    ):
        seq = doc.get(seq_key)
        if not isinstance(seq, Sequence) or isinstance(seq, (str, bytes)):
            errors.append(f"{seq_key} must be a sequence")
    solves = doc.get("fem_solves_executed")
    if isinstance(solves, bool) or not isinstance(solves, int) or solves < 0:
        errors.append("fem_solves_executed must be a non-negative integer")

    env_doc = doc.get("operating_envelope_2d")
    if env_doc is not None:
        if not isinstance(env_doc, Mapping):
            errors.append("operating_envelope_2d must be a mapping or None")
        elif "verified_points" not in env_doc:
            errors.append("operating_envelope_2d must include verified_points")
        else:
            vpts = env_doc.get("verified_points")
            if not isinstance(vpts, Sequence) or isinstance(vpts, (str, bytes)):
                errors.append(
                    "operating_envelope_2d.verified_points must be a sequence"
                )
            else:
                for pt in vpts:
                    if (
                        not isinstance(pt, Mapping)
                        or pt.get("verification_basis") != "direct_nonlinear_fem"
                    ):
                        errors.append(
                            "operating_envelope_2d.verified_points entries must tag "
                            "verification_basis='direct_nonlinear_fem'"
                        )
                        break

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
            errors.append(f"load envelope report is not canonical JSON: {exc}")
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
    "DEFAULT_ENVELOPE_RAYS",
    "ENVELOPE_SCOPE",
    "LOAD_ENVELOPE_FILENAME",
    "LOAD_ENVELOPE_SCHEMA",
    "MAX_BASIS_LOADS",
    "MAX_POLYGON_VERTICES",
    "CandidateEditHint",
    "LoadBasisCase",
    "LoadEnvelopeError",
    "LoadHuntReport",
    "LoadPolygon",
    "OperatingEnvelope2D",
    "VertexLinearScreen",
    "VertexVerification",
    "axial_lateral_basis_and_polygon",
    "clip_convex_polygon_2d",
    "hunt_worst_load_3d",
    "polygon_area_2d",
    "regression_cases_from_hunt",
    "verify_load_envelope_report",
)
