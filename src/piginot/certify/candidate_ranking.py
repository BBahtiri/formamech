"""Rank several candidate parts against one design brief, each by a certified check.

A brief names faces of one imported part ("clamp face-0004, load face-0009 with 500 N").
Face names mean nothing on another solid. A changed version of the part has its supports and
loads where they were, and is matched by that (:mod:`piginot.certify.same_place`). For any
other part the brief is turned into *selectors*: the side of the bounding box a briefed face
lies on (``x_min`` ... ``z_max``). When a side has no face on the candidate, or the candidate
would need a face to be both clamped and loaded, the candidate is reported ``UNMATCHED`` and
is not solved: a face is never guessed.

Every matched candidate then goes through :func:`piginot.certify.part_check.run_part_check`
with the material, allowable stress and safety-factor target of the brief, so a row in the
ranking is the check a person gets for a single part, with its own receipt.
The ranking adds the comparison: verdict first (PASS, then NEAR_MISS, UNPROVEN and FAIL),
then the chosen criterion, and the yield of the run (certified parts per exact solve), which
is the number a cheaper screening step has to beat.

All candidates are first compared on the mesh they came with. The peak stress of the one that
leads is then followed onto finer meshes, and when that costs it the lead, so is that of the
next one. The part that comes out on top has a safety factor that holds, and the certificate
of its energy (Tier 1.25), which takes longer than the solves and is left out for the others.

Everything here is numerical agreement with the discrete FEM model of each part. The
ranking orders candidates by those numbers; it does not say that the best one will behave
so in service.
"""

from __future__ import annotations

import csv
import hashlib
import io
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Final, Literal

import numpy as np
from numpy.typing import NDArray

from piginot.certify.part_check import (
    PartCheckReport,
    PartRequirement,
    PeakCheckMode,
    StressBasis,
    face_areas_mm2,
    face_outward_normals,
    load_note,
    pressure_for,
    run_part_check,
)
from piginot.contracts import canonical_json_bytes
from piginot.fem.backend_3d import (
    DirichletBC3D,
    Solver3D,
    TorchFemBackend3D,
    TractionBC3D,
)
from piginot.geometry.mesh3d import CanonicalMesh3D

if TYPE_CHECKING:
    from piginot.certify.peak_stress_3d import FinerMesh

FloatArray = NDArray[np.float64]

CANDIDATE_RANKING_SCHEMA: Final = "formamech.candidate-ranking-3d-v1"

SIDES: Final[tuple[str, ...]] = ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max")
# Faces a CAD kernel describes with a closed formula; everything else (B-splines,
# tori, spheres, ...) is freeform or needs a different tool to dimension.
ANALYTIC_KINDS: Final[frozenset[str]] = frozenset({"planar", "cylindrical", "conical"})

Verdict = Literal[
    "PASS", "NEAR_MISS", "UNPROVEN", "FAIL", "REFUSED", "UNMATCHED", "SKIPPED"
]
RankBy = Literal["lightest", "safety_factor", "sf_per_volume"]

_VERDICT_ORDER: Final[dict[str, int]] = {
    "PASS": 0,
    "NEAR_MISS": 1,
    "UNPROVEN": 2,
    "FAIL": 3,
    "REFUSED": 4,
    "UNMATCHED": 5,
    "SKIPPED": 6,
}
_RANKED: Final[frozenset[str]] = frozenset({"PASS", "NEAR_MISS", "UNPROVEN", "FAIL"})
#: Leading candidates whose peak stress is followed onto finer meshes, at most.
MOST_LEADERS_FOLLOWED: Final = 3

# Run-to-run noise that must stay out of the receipt: nothing in a ranking document is a
# wall time, so only the receipt itself and the paths written after it are excluded.
_ADDED_AFTER_RECEIPT: Final[tuple[str, ...]] = (
    "receipt_sha256",
    "ranking_path",
    "csv_path",
    "steps_dir",
    "workspace_dir",
)


class SelectorError(ValueError):
    """The brief cannot be expressed as selectors that other parts could be matched by."""


class CandidateMismatch(ValueError):
    """A candidate has no face where the brief needs one, or needs one in two roles."""


class _NoSolvesLeft(ValueError):
    """The solve budget refused a solve of a check."""

    def __init__(self, reason: ValueError) -> None:
        super().__init__(str(reason))
        self.reason = reason


def _sha256_doc(doc: object) -> str:
    return hashlib.sha256(canonical_json_bytes(doc)).hexdigest()


def ranking_receipt(document: Mapping[str, Any]) -> str:
    """SHA-256 of a ranking report without the fields added after it was taken."""
    return _sha256_doc(
        {k: v for k, v in document.items() if k not in _ADDED_AFTER_RECEIPT}
    )


def _finite(value: float | None) -> float | None:
    if value is None:
        return None
    v = float(value)
    return v if math.isfinite(v) else None


# ---------------------------------------------------------------------------
# Selectors
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LoadSelector:
    """A load on every face lying on one side of the bounding box."""

    side: str
    force_n: tuple[float, float, float] | None = None
    pressure_mpa: float | None = None
    #: The area of the side on the part whose brief states the pressure.
    area_mm2: float | None = None
    #: A pin or bolt gives the force (see ``TractionBC3D.pin``).
    pin: bool = False

    def __post_init__(self) -> None:
        if self.side not in SIDES:
            raise SelectorError(f"side must be one of {list(SIDES)}, got {self.side!r}")
        if (self.force_n is None) == (self.pressure_mpa is None):
            raise SelectorError(
                "a load selector needs exactly one of force_n or pressure_mpa"
            )

    def document(self) -> dict[str, Any]:
        return {
            "side": self.side,
            "force_n": None
            if self.force_n is None
            else [float(v) for v in self.force_n],
            "pressure_mpa": None
            if self.pressure_mpa is None
            else float(self.pressure_mpa),
            **({} if self.area_mm2 is None else {"area_mm2": float(self.area_mm2)}),
            **({"pin": True} if self.pin else {}),
        }

    @classmethod
    def from_document(cls, doc: Mapping[str, Any]) -> LoadSelector:
        raw_f = doc.get("force_n")
        raw_p = doc.get("pressure_mpa")
        force = (
            None
            if raw_f is None
            else (float(raw_f[0]), float(raw_f[1]), float(raw_f[2]))
        )
        return cls(
            side=str(doc["side"]),
            force_n=force,
            pressure_mpa=None if raw_p is None else float(raw_p),
            area_mm2=None if doc.get("area_mm2") is None else float(doc["area_mm2"]),
            pin=bool(doc.get("pin", False)),
        )


@dataclass(frozen=True, slots=True)
class FaceSelectors:
    """The brief of a reference part as bounding-box sides: what is clamped, what is loaded."""

    clamped_sides: tuple[str, ...]
    loads: tuple[LoadSelector, ...]

    def __post_init__(self) -> None:
        if not self.clamped_sides:
            raise SelectorError("the brief clamps no face")
        if not self.loads:
            raise SelectorError("the brief loads no face")
        overlap = set(self.clamped_sides) & {ld.side for ld in self.loads}
        if overlap:
            raise SelectorError(
                f"the {sorted(overlap)[0]} side is both clamped and loaded in the brief"
            )

    def document(self) -> dict[str, Any]:
        return {
            "clamped_sides": list(self.clamped_sides),
            "loads": [ld.document() for ld in self.loads],
        }

    @classmethod
    def from_document(cls, doc: Mapping[str, Any]) -> FaceSelectors:
        return cls(
            clamped_sides=tuple(str(s) for s in doc["clamped_sides"]),
            loads=tuple(LoadSelector.from_document(d) for d in doc["loads"]),
        )


def _side_of(
    tag: str, bbox: Mapping[str, Sequence[str]], kinds: Mapping[str, str]
) -> str:
    sides = [s for s in SIDES if tag in bbox.get(s, ())]
    if len(sides) == 1:
        return sides[0]
    kind = kinds.get(tag)
    what = f"{tag} ({kind})" if kind and kind != "unknown" else tag
    raise SelectorError(
        f"face {what} does not lie on a side of the bounding box, so a different part "
        "cannot be matched to it by position. Rank candidates against a brief whose "
        "faces are flat sides of the part, or compare them one at a time."
    )


def selectors_from_roles(
    roles: Sequence[Mapping[str, Any]],
    bbox_classification: Mapping[str, Sequence[str]],
    face_kinds: Mapping[str, str] | None = None,
    face_areas: Mapping[str, float] | None = None,
) -> FaceSelectors:
    """Express the faces of a brief as bounding-box sides.

    With ``face_areas`` a pressure remembers the area it was stated on, so that a part
    with a smaller side carries the same total force.

    ``roles`` are the ``FaceRole.document()`` entries of the brief. Every face of a used
    side has to be in the brief with the same role, otherwise the side would clamp or
    load more or less than the brief does on the reference part.
    """
    kinds = dict(face_kinds or {})
    clamped: dict[str, set[str]] = {}
    loaded: dict[str, list[Mapping[str, Any]]] = {}
    for role in roles:
        tag = str(role["face_tag"])
        if str(role["role"]) == "supported":
            raise SelectorError(
                f"face {tag!r} is a pin or roller support; only clamped and loaded "
                "faces can be carried over to another part so far"
            )
        side = _side_of(tag, bbox_classification, kinds)
        if str(role["role"]) == "clamped":
            clamped.setdefault(side, set()).add(tag)
        else:
            loaded.setdefault(side, []).append(role)
    for side in sorted(set(clamped) | set(loaded)):
        on_side = {str(t) for t in bbox_classification.get(side, ())}
        briefed = set(clamped.get(side, set())) | {
            str(r["face_tag"]) for r in loaded.get(side, [])
        }
        if on_side != briefed:
            raise SelectorError(
                f"the {side} side has {len(on_side)} face(s) and the brief covers "
                f"{len(briefed)} of them, so it cannot be matched on another part"
            )
    both = sorted(set(clamped) & set(loaded))
    if both:
        raise SelectorError(
            f"the {both[0]} side is both clamped and loaded in the brief"
        )

    loads: list[LoadSelector] = []
    for side in sorted(loaded):
        entries = loaded[side]
        pins = {bool(e.get("pin")) for e in entries}
        if len(pins) != 1:
            raise SelectorError(
                f"the {side} side mixes a pin load and another load on its faces"
            )
        if all(e.get("force_n") is not None for e in entries):
            total = np.zeros(3, dtype=np.float64)
            for e in entries:
                total += np.asarray(e["force_n"], dtype=np.float64)
            loads.append(
                LoadSelector(
                    side=side,
                    force_n=(float(total[0]), float(total[1]), float(total[2])),
                    pin=pins.pop(),
                )
            )
        elif all(e.get("pressure_mpa") is not None for e in entries):
            values = {float(e["pressure_mpa"]) for e in entries}
            if len(values) != 1:
                raise SelectorError(
                    f"the {side} side carries different pressures on its faces"
                )
            loads.append(
                LoadSelector(
                    side=side,
                    pressure_mpa=values.pop(),
                    area_mm2=None
                    if face_areas is None
                    else sum(face_areas[str(e["face_tag"])] for e in entries),
                )
            )
        else:
            raise SelectorError(
                f"the {side} side mixes a force and a pressure on its faces"
            )
    return FaceSelectors(clamped_sides=tuple(sorted(clamped)), loads=tuple(loads))


# ---------------------------------------------------------------------------
# Matching a candidate
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CandidateSetup:
    """The supports and loads of one candidate, as solver boundary conditions and as a brief."""

    dirichlet_bcs: tuple[DirichletBC3D, ...]
    traction_bcs: tuple[TractionBC3D, ...]
    clamped_faces: tuple[str, ...]
    loaded_faces: tuple[str, ...]
    roles: tuple[dict[str, Any], ...] = field(default=())
    #: What to tell about loads on faces whose area differs from the briefed part.
    notes: tuple[str, ...] = ()


def build_candidate_setup(
    mesh: CanonicalMesh3D,
    bbox_classification: Mapping[str, Sequence[str]],
    selectors: FaceSelectors,
) -> CandidateSetup:
    """Match the selectors to the faces of ``mesh`` or raise :class:`CandidateMismatch`.

    A force keeps its total: the traction is the force divided by the area of every
    matched face, so a wider face carries the same load at lower stress. A pressure
    pushes into each matched face along its outward normal, and is raised where the side
    is smaller than on the briefed part, so that the total does not fall.
    """
    areas = face_areas_mm2(mesh)
    tags_in_mesh = set(mesh.semantic_face_tags)

    def faces_on(side: str) -> tuple[str, ...]:
        found = tuple(
            sorted(
                str(t)
                for t in bbox_classification.get(side, ())
                if str(t) in tags_in_mesh and areas.get(str(t), 0.0) > 1.0e-12
            )
        )
        if not found:
            raise CandidateMismatch(
                f"no face on the {side} side of the bounding box, where the brief needs one"
            )
        return found

    clamped: list[str] = []
    for side in selectors.clamped_sides:
        clamped.extend(faces_on(side))
    loads_faces = {ld.side: faces_on(ld.side) for ld in selectors.loads}
    overlap = set(clamped) & {t for fs in loads_faces.values() for t in fs}
    if overlap:
        raise CandidateMismatch(
            f"face {sorted(overlap)[0]} would be both clamped and loaded"
        )

    roles: list[dict[str, Any]] = [
        {"face_tag": tag, "role": "clamped", "force_n": None, "pressure_mpa": None}
        for tag in clamped
    ]
    notes: list[str] = []
    for ld in selectors.loads:
        faces = loads_faces[ld.side]
        total_area = sum(areas[t] for t in faces)
        pressure = ld.pressure_mpa
        if pressure is not None and ld.area_mm2 is not None:
            pressure = pressure_for(pressure, ld.area_mm2, total_area)
            note = load_note(
                f"the loaded {ld.side} side",
                ld.area_mm2,
                total_area,
                float(ld.pressure_mpa or 0.0),
                pressure,
            )
            if note:
                notes.append(note)
        for tag in faces:
            share = areas[tag] / total_area
            roles.append(
                {
                    "face_tag": tag,
                    "role": "loaded",
                    "force_n": None
                    if ld.force_n is None
                    else [float(v) * share for v in ld.force_n],
                    "pressure_mpa": None if pressure is None else float(pressure),
                    **({"pin": True} if ld.pin else {}),
                }
            )
    return replace(setup_from_roles(mesh, roles), notes=tuple(notes))


def setup_from_roles(
    mesh: CanonicalMesh3D, roles: Sequence[Mapping[str, Any]]
) -> CandidateSetup:
    """The boundary conditions of the faces of a brief, given as ``FaceRole.document()``."""
    areas = face_areas_mm2(mesh)
    normals: dict[str, FloatArray] | None = None
    dirichlet: list[DirichletBC3D] = []
    tractions: list[TractionBC3D] = []
    for role in roles:
        tag = str(role["face_tag"])
        if role["role"] != "loaded":
            ways = tuple(str(c) for c in role.get("fixed") or ("x", "y", "z"))
            dirichlet.append(
                DirichletBC3D(
                    name=f"clamp_{tag}"[:64],
                    face_tags=(tag,),
                    components=ways,
                    values_mm=(0.0,) * len(ways),
                )
            )
            continue
        if role.get("force_n") is not None:
            vec = np.asarray(role["force_n"], dtype=np.float64) / areas[tag]
        else:
            if normals is None:
                normals = face_outward_normals(mesh)
            n = normals.get(tag)
            if n is None:
                raise CandidateMismatch(f"face {tag} has no normal for a pressure load")
            vec = -float(role.get("pressure_mpa") or 0.0) * n
        tractions.append(
            TractionBC3D(
                name=f"load_{tag}"[:64],
                face_tags=(tag,),
                traction_mpa=(float(vec[0]), float(vec[1]), float(vec[2])),
                pin=bool(role.get("pin")),
            )
        )
    return CandidateSetup(
        dirichlet_bcs=tuple(dirichlet),
        traction_bcs=tuple(tractions),
        clamped_faces=tuple(str(r["face_tag"]) for r in roles if r["role"] != "loaded"),
        loaded_faces=tuple(str(r["face_tag"]) for r in roles if r["role"] == "loaded"),
        roles=tuple(dict(r) for r in roles),
    )


# ---------------------------------------------------------------------------
# Candidates and their results
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CandidateInput:
    """One part to check: its mesh, where its faces are, and how it was made.

    ``setup`` is given for the reference part, whose supports and loads are exactly the
    brief, and for a part that has all of them at the same place; every other candidate is
    matched through the selectors.
    """

    candidate_id: str
    label: str
    source: Literal["current", "family", "step"]
    mesh: CanonicalMesh3D
    bbox_classification: Mapping[str, Sequence[str]]
    face_kinds: Mapping[str, str]
    volume_mm3: float
    parameters: Mapping[str, float] = field(default_factory=dict)
    step_file: str | None = None
    setup: CandidateSetup | None = None
    #: How the brief got to this part: ``place`` for one with a ``setup``.
    matched_by: Literal["place", "side"] = "side"
    #: Gives what meshes the part again with smaller elements. Called for a leader only.
    finer: Callable[[], FinerMesh | None] | None = None


@dataclass(frozen=True, slots=True)
class CandidateResult:
    index: int
    candidate_id: str
    label: str
    source: str
    verdict: str
    reasons: tuple[str, ...]
    parameters: Mapping[str, float]
    step_file: str | None
    n_faces: int
    face_kind_counts: Mapping[str, int]
    analytic_face_ratio: float
    volume_mm3: float
    mass_g: float | None
    n_dofs: int
    clamped_faces: tuple[str, ...]
    loaded_faces: tuple[str, ...]
    mesh_id: str = ""
    safety_factor: float | None = None
    held_out_min_sf: float | None = None
    peak_von_mises_mpa: float | None = None
    hotspot_face: str | None = None
    hotspot_on_support: bool = False
    certificate_passed: bool | None = None
    verification_tier: str | None = None
    receipt_sha256: str | None = None
    fem_solves: int = 0
    warnings: tuple[str, ...] = ()
    #: Whether the peak stress holds on finer meshes, as in the part check.
    peak_status: str = "NOT_CHECKED"
    matched_by: str = "side"
    #: Load cycles until a crack starts, when the brief says how often the load comes.
    cycles_until_crack: float | None = None
    rank: int | None = None
    #: What changed about a pressure load on this version; part of ``reasons`` as well.
    load_notes: tuple[str, ...] = ()
    #: Under the stated loads, on the mesh the candidates share (not the finer one of a
    #: followed peak). The ratio of two says how much further a part gives way.
    strain_energy_mj: float | None = None

    @property
    def sf_per_cm3(self) -> float | None:
        if self.safety_factor is None or self.volume_mm3 <= 0.0:
            return None
        return float(self.safety_factor) / (float(self.volume_mm3) / 1000.0)

    def document(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "candidate_id": self.candidate_id,
            "label": self.label,
            "source": self.source,
            "verdict": self.verdict,
            "reasons": list(self.reasons),
            "parameters": {k: float(v) for k, v in sorted(self.parameters.items())},
            "step_file": self.step_file,
            "n_faces": self.n_faces,
            "face_kind_counts": dict(sorted(self.face_kind_counts.items())),
            "analytic_face_ratio": _finite(self.analytic_face_ratio),
            "volume_mm3": _finite(self.volume_mm3),
            "mass_g": _finite(self.mass_g),
            "n_dofs": self.n_dofs,
            "clamped_faces": list(self.clamped_faces),
            "loaded_faces": list(self.loaded_faces),
            "matched_by": self.matched_by,
            "mesh_id": self.mesh_id,
            "safety_factor": _finite(self.safety_factor),
            "held_out_min_sf": _finite(self.held_out_min_sf),
            "peak_von_mises_mpa": _finite(self.peak_von_mises_mpa),
            "strain_energy_mj": _finite(self.strain_energy_mj),
            "peak_status": self.peak_status,
            "sf_per_cm3": _finite(self.sf_per_cm3),
            **(
                {}
                if self.cycles_until_crack is None
                else {
                    "cycles_until_crack": _finite(self.cycles_until_crack),
                    "never_cracks": math.isinf(self.cycles_until_crack),
                }
            ),
            "hotspot_face": self.hotspot_face,
            "hotspot_on_support": self.hotspot_on_support,
            "certificate_passed": self.certificate_passed,
            "verification_tier": self.verification_tier,
            "receipt_sha256": self.receipt_sha256,
            "fem_solves": self.fem_solves,
            "warnings": list(self.warnings),
        }


def _kind_counts(kinds: Mapping[str, str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for kind in kinds.values():
        counts[kind] = counts.get(kind, 0) + 1
    return counts


def analytic_ratio(kinds: Mapping[str, str]) -> float:
    """Share of faces that are planes, cylinders or cones."""
    if not kinds:
        return 0.0
    return sum(1 for k in kinds.values() if k in ANALYTIC_KINDS) / len(kinds)


def _unsolved(
    index: int,
    cand: CandidateInput,
    verdict: str,
    reasons: Sequence[str],
    setup: CandidateSetup | None = None,
) -> CandidateResult:
    return CandidateResult(
        index=index,
        candidate_id=cand.candidate_id,
        label=cand.label,
        source=cand.source,
        verdict=verdict,
        reasons=tuple(reasons),
        parameters=cand.parameters,
        step_file=cand.step_file,
        n_faces=len(cand.face_kinds),
        face_kind_counts=_kind_counts(cand.face_kinds),
        analytic_face_ratio=analytic_ratio(cand.face_kinds),
        volume_mm3=float(cand.volume_mm3),
        mass_g=None,
        n_dofs=3 * len(cand.mesh.nodes),
        clamped_faces=() if setup is None else setup.clamped_faces,
        loaded_faces=() if setup is None else setup.loaded_faces,
        mesh_id=cand.mesh.mesh_id,
        matched_by=cand.matched_by,
    )


# ---------------------------------------------------------------------------
# The ranking
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RankingReport:
    """Ranked candidates, the summary of the run and its receipt."""

    document: dict[str, Any]
    results: tuple[CandidateResult, ...]
    receipt_sha256: str
    fem_solves_executed: int

    def csv_text(self) -> str:
        return ranking_csv(self.results)


def _sort_key(res: CandidateResult, rank_by: RankBy) -> tuple[int, float, float, int]:
    order = _VERDICT_ORDER[res.verdict]
    sf = res.safety_factor if res.safety_factor is not None else 0.0
    if res.verdict == "PASS":
        mass = res.mass_g if res.mass_g is not None else math.inf
        if rank_by == "lightest":
            return (order, mass, -sf, res.index)
        if rank_by == "safety_factor":
            return (order, -sf, mass, res.index)
        return (order, -(res.sf_per_cm3 or 0.0), mass, res.index)
    if res.verdict in _RANKED:
        held = res.held_out_min_sf if res.held_out_min_sf is not None else sf
        return (
            order,
            -sf if res.verdict == "FAIL" else -min(sf, held),
            0.0,
            res.index,
        )
    return (order, 0.0, 0.0, res.index)


CSV_COLUMNS: Final[tuple[str, ...]] = (
    "rank",
    "candidate_id",
    "label",
    "source",
    "verdict",
    "safety_factor",
    "held_out_min_sf",
    "peak_von_mises_mpa",
    "peak_status",
    "cycles_until_crack",
    "volume_mm3",
    "mass_g",
    "sf_per_cm3",
    "n_faces",
    "analytic_face_ratio",
    "verification_tier",
    "hotspot_face",
    "hotspot_on_support",
    "fem_solves",
    "receipt_sha256",
    "reasons",
)


def ranking_csv(results: Sequence[CandidateResult]) -> str:
    """The ranking as CSV, one line per candidate in rank order, numbers at full precision."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(CSV_COLUMNS)
    for res in results:
        doc = res.document()
        row: list[str] = []
        for col in CSV_COLUMNS:
            value = doc.get(col)
            if col == "reasons":
                row.append(" | ".join(str(r) for r in res.reasons))
            elif col == "cycles_until_crack" and doc.get("never_cracks"):
                row.append("never")
            elif value is None:
                row.append("")
            elif isinstance(value, float):
                row.append(repr(value))
            else:
                row.append(str(value))
        writer.writerow(row)
    return buf.getvalue()


def rank_candidates(
    candidates: Sequence[CandidateInput],
    *,
    selectors: FaceSelectors | None,
    no_selectors: str | None = None,
    youngs_modulus_mpa: float,
    poisson_ratio: float,
    density_g_per_cm3: float,
    requirement: PartRequirement,
    held_out: bool = True,
    rank_by: RankBy = "lightest",
    load_steps: int = 2,
    stress_basis: StressBasis = "conservative",
    charge: Callable[[int], None] | None = None,
    precheck: Callable[[CanonicalMesh3D], str | None] | None = None,
    deadline: float | None = None,
    clock: Callable[[], float] = time.monotonic,
    backend: Solver3D | None = None,
    provenance: Mapping[str, str] | None = None,
    material_name: str = "part",
    extra_document: Mapping[str, Any] | None = None,
    extra_from: Callable[[Sequence[CandidateResult]], Mapping[str, Any]] | None = None,
    peak_check: PeakCheckMode = "auto",
    max_nodes: int = 50_000,
) -> RankingReport:
    """Check every candidate against the brief and rank them.

    ``charge(n)`` is called before ``n`` further exact solves are spent. Its refusal on
    the first candidate propagates (nothing could be done); on a later candidate that one
    and every one after it are reported ``SKIPPED`` and the run ends with what it has.
    ``deadline`` is a time on ``clock``; a candidate is not started when the longest one
    so far would not finish before it.

    ``no_selectors`` says why the brief cannot be carried to a part by its sides. A candidate
    that needs that is then UNMATCHED.

    ``extra_from`` adds to the document what can only be said once the candidates are solved.

    With ``peak_check="auto"`` the leader is checked again with its peak stress followed onto
    finer meshes, until one keeps the lead or :data:`MOST_LEADERS_FOLLOWED` were checked. Only
    these get the certificate of the energy as well, which would take most of the time. A
    leader whose peak cannot be followed keeps its place, with a warning: on its own it is
    UNPROVEN, and the ones behind it are known no better.
    """
    if not candidates:
        raise ValueError("no candidates to rank")
    ids = [c.candidate_id for c in candidates]
    if len(set(ids)) != len(ids):
        raise ValueError("candidate ids must be unique")
    be = backend if backend is not None else TorchFemBackend3D()
    results: list[CandidateResult] = []
    solves_total = 0
    stop_reason: str | None = None
    time_limited = False
    longest = 0.0
    setups: dict[int, CandidateSetup] = {}

    def spend(n: int) -> None:
        if charge is not None:
            try:
                charge(n)
            except ValueError as exc:
                raise _NoSolvesLeft(exc) from exc

    def check(
        cand: CandidateInput, setup: CandidateSetup, peak: PeakCheckMode
    ) -> PartCheckReport:
        return run_part_check(
            cand.mesh,
            dirichlet_bcs=setup.dirichlet_bcs,
            traction_bcs=setup.traction_bcs,
            youngs_modulus_mpa=youngs_modulus_mpa,
            poisson_ratio=poisson_ratio,
            requirement=requirement,
            density_g_per_cm3=density_g_per_cm3,
            held_out=held_out,
            sensitivities="never",
            load_steps=load_steps,
            stress_basis=stress_basis,
            artifact_name=material_name,
            provenance={
                **{str(k): str(v) for k, v in (provenance or {}).items()},
                "candidate_id": cand.candidate_id,
                "mesh_id": cand.mesh.mesh_id,
            },
            charge=spend,
            backend=be,
            peak_check=peak,
            # The leaders get it when they are checked again.
            energy_bound=peak == "auto" or peak_check == "never",
            finer=cand.finer() if peak == "auto" and cand.finer is not None else None,
            max_nodes=max_nodes,
            deadline=deadline,
            clock=clock,
        )

    for index, cand in enumerate(candidates):
        if stop_reason is not None:
            results.append(_unsolved(index, cand, "SKIPPED", (stop_reason,)))
            continue
        started = clock()
        if deadline is not None and index > 0 and started + 1.2 * longest > deadline:
            stop_reason = (
                "not started: the per-call time limit would be reached before it "
                "finished; run the remaining candidates in a second call"
            )
            time_limited = True
            results.append(_unsolved(index, cand, "SKIPPED", (stop_reason,)))
            continue
        # ---- match the brief ------------------------------------------------
        setup = cand.setup
        if setup is None:
            if selectors is None and no_selectors is None:
                raise ValueError("candidates without a setup need selectors")
            if selectors is None:
                why = f"its supports and loads are not where the brief has them, and {no_selectors}"
                results.append(_unsolved(index, cand, "UNMATCHED", (why,)))
                continue
            try:
                setup = build_candidate_setup(
                    cand.mesh, cand.bbox_classification, selectors
                )
            except CandidateMismatch as exc:
                results.append(_unsolved(index, cand, "UNMATCHED", (str(exc),)))
                continue
        if precheck is not None:
            refusal = precheck(cand.mesh)
            if refusal:
                results.append(_unsolved(index, cand, "REFUSED", (refusal,), setup))
                continue

        # ---- the certified check -------------------------------------------
        setups[index] = setup
        try:
            report = check(cand, setup, "never")
        except _NoSolvesLeft as exc:
            if index == 0:
                raise exc.reason from None
            stop_reason = f"not run: {exc.reason}"
            results.append(_unsolved(index, cand, "SKIPPED", (stop_reason,), setup))
            continue
        except ValueError as exc:
            results.append(
                _unsolved(index, cand, "REFUSED", (f"the check refused: {exc}",), setup)
            )
            continue
        longest = max(longest, clock() - started)
        solves_total += report.fem_solves_executed
        results.append(
            _evaluated(index, cand, setup, report.document, report.fem_solves_executed)
        )

    # ---- the leader on finer meshes ----------------------------------------
    not_followed: str | None = "it was not asked for" if peak_check == "never" else None
    followed: set[int] = set()
    while not_followed is None:
        lead = min(results, key=lambda r: _sort_key(r, rank_by))
        if lead.verdict != "PASS" or lead.index in followed:
            break
        if len(followed) == MOST_LEADERS_FOLLOWED:
            not_followed = f"{MOST_LEADERS_FOLLOWED} others were followed before it"
            break
        if deadline is not None and clock() + 2.0 * longest > deadline:
            not_followed = "the per-call time limit would be reached"
            break
        cand, setup = candidates[lead.index], setups[lead.index]
        try:
            report = check(cand, setup, "auto")
        except ValueError as exc:
            not_followed = str(exc)
            break
        followed.add(lead.index)
        solves_total += report.fem_solves_executed
        found = _evaluated(
            lead.index,
            cand,
            setup,
            report.document,
            lead.fem_solves + report.fem_solves_executed,
        )
        if _only_not_followed(found, report.document, requirement):
            found = replace(found, verdict=lead.verdict, reasons=lead.reasons)
            not_followed = str(report.document["peak_stress"]["stopped"])
        # The energy stays that of the first solve, on the mesh all candidates share.
        results[lead.index] = replace(found, strain_energy_mj=lead.strain_energy_mj)

    ordered = sorted(results, key=lambda r: _sort_key(r, rank_by))
    ranked: list[CandidateResult] = []
    position = 0
    for res in ordered:
        if res.verdict in _RANKED:
            position += 1
            ranked.append(_with_rank(res, position))
        else:
            ranked.append(res)

    summary = _summary(ranked, solves_total, held_out, time_limited)
    warnings = _warnings(ranked, held_out, time_limited, not_followed)
    document: dict[str, Any] = {
        "schema": CANDIDATE_RANKING_SCHEMA,
        "rank_by": rank_by,
        "held_out": bool(held_out),
        "requirement": requirement.document(),
        "material": {
            "name": material_name,
            "youngs_modulus_mpa": float(youngs_modulus_mpa),
            "poisson_ratio": float(poisson_ratio),
            "density_g_per_cm3": float(density_g_per_cm3),
        },
        "selectors": None if selectors is None else selectors.document(),
        "provenance": {str(k): str(v) for k, v in (provenance or {}).items()},
        "candidates": [r.document() for r in ranked],
        "summary": summary,
        "warnings": warnings,
        **dict(extra_document or {}),
        **(extra_from(ranked) if extra_from else {}),
    }
    receipt = ranking_receipt(document)
    document["receipt_sha256"] = receipt
    return RankingReport(
        document=document,
        results=tuple(ranked),
        receipt_sha256=receipt,
        fem_solves_executed=solves_total,
    )


def _only_not_followed(
    res: CandidateResult, check: Mapping[str, Any], requirement: PartRequirement
) -> bool:
    """Whether a check is UNPROVEN only because its peak could not be followed."""
    return (
        res.verdict == "UNPROVEN"
        and res.peak_status == "NOT_CHECKED"
        and not any(
            c["radius_mm"] > requirement.corner_radius_mm
            for c in check.get("sharp_corners") or ()
        )
    )


def _with_rank(res: CandidateResult, rank: int) -> CandidateResult:
    return replace(res, rank=rank)


def _evaluated(
    index: int,
    cand: CandidateInput,
    setup: CandidateSetup,
    doc: Mapping[str, Any],
    solves: int,
) -> CandidateResult:
    scenarios = list(doc.get("scenarios") or [])
    nominal = next((s for s in scenarios if s.get("name") == "nominal"), None)
    held = [s for s in scenarios if s.get("name") != "nominal"]
    held_sfs = [
        float(s["safety_factor"]) for s in held if s.get("safety_factor") is not None
    ]
    hotspot = doc.get("hotspot") or {}
    part = doc.get("part") or {}
    tier1 = doc.get("tier1_25")
    claim = doc.get("claim") or {}
    return CandidateResult(
        index=index,
        candidate_id=cand.candidate_id,
        label=cand.label,
        source=cand.source,
        verdict=str(doc["verdict"]),
        reasons=(*(str(r) for r in doc.get("reasons") or ()), *setup.notes),
        parameters=cand.parameters,
        load_notes=setup.notes,
        step_file=cand.step_file,
        n_faces=len(cand.face_kinds),
        face_kind_counts=_kind_counts(cand.face_kinds),
        analytic_face_ratio=analytic_ratio(cand.face_kinds),
        volume_mm3=float(part.get("volume_mm3", cand.volume_mm3)),
        mass_g=_finite(part.get("mass_g")),
        n_dofs=int(part.get("dof_count", 3 * len(cand.mesh.nodes))),
        clamped_faces=setup.clamped_faces,
        loaded_faces=setup.loaded_faces,
        mesh_id=cand.mesh.mesh_id,
        safety_factor=None
        if nominal is None or nominal.get("safety_factor") is None
        else float(nominal["safety_factor"]),
        held_out_min_sf=min(held_sfs) if held_sfs else None,
        peak_von_mises_mpa=None
        if nominal is None
        else _finite(nominal.get("stress_for_sf_mpa")),
        strain_energy_mj=None
        if nominal is None
        else _finite(nominal.get("total_strain_energy_mj")),
        hotspot_face=hotspot.get("face_tag"),
        hotspot_on_support=bool(
            hotspot.get("on_clamped_face") or hotspot.get("on_loaded_face")
        ),
        certificate_passed=None
        if tier1 is None
        else bool(tier1.get("passed_tolerance")),
        verification_tier=claim.get("verification_tier"),
        receipt_sha256=str(doc.get("receipt_sha256", "")) or None,
        fem_solves=solves,
        warnings=tuple(str(w) for w in doc.get("warnings") or ()),
        peak_status=str((doc.get("peak_stress") or {}).get("status", "NOT_CHECKED")),
        matched_by=cand.matched_by,
        cycles_until_crack=_cycles_in(nominal),
    )


def _cycles_in(nominal: Mapping[str, Any] | None) -> float | None:
    if nominal is None:
        return None
    return (
        math.inf
        if nominal.get("never_cracks")
        else _finite(nominal.get("cycles_until_crack"))
    )


def _summary(
    ranked: Sequence[CandidateResult],
    solves: int,
    held_out: bool,
    time_limited: bool,
) -> dict[str, Any]:
    counts: dict[str, int] = {v: 0 for v in _VERDICT_ORDER}
    for r in ranked:
        counts[r.verdict] += 1
    passes = counts["PASS"]
    best = next((r for r in ranked if r.verdict == "PASS"), None)
    return {
        "n_candidates": len(ranked),
        "verdict_counts": counts,
        "fem_solves": solves,
        "certified_parts": passes,
        # The yield of checking every candidate exactly: what a cheaper screening step
        # (a surrogate, a router) has to beat to be worth its own cost.
        "certified_parts_per_solve": None if solves == 0 else passes / solves,
        "solves_per_certified_part": None if passes == 0 else solves / passes,
        "best_candidate_id": None if best is None else best.candidate_id,
        "best_peak_status": None if best is None else best.peak_status,
        "peaks_followed": sum(1 for r in ranked if r.peak_status != "NOT_CHECKED"),
        "held_out_run": bool(held_out),
        "time_limited": bool(time_limited),
    }


def _warnings(
    ranked: Sequence[CandidateResult],
    held_out: bool,
    time_limited: bool,
    not_followed: str | None,
) -> list[str]:
    out: list[str] = []
    if not held_out:
        out.append(
            "The held-out loads were not run, so a PASS here only means the nominal load "
            "is carried with the margin; the margin to a larger or turned load is unchecked."
        )
    unproven = [r.candidate_id for r in ranked if r.verdict == "UNPROVEN"]
    if unproven:
        out.append(
            f"The model cannot tell whether {_named(unproven)} carries the load. The "
            "reasons say why, and which radius a sharp inner corner needs."
        )
    out.extend(f"{r.candidate_id}: {note}" for r in ranked for note in r.load_notes)
    best = next((r for r in ranked if r.verdict == "PASS"), None)
    if best is not None and best.peak_status == "NOT_CHECKED":
        out.append(
            f"The peak stress of {best.candidate_id} was not followed onto finer meshes "
            f"({not_followed}), so its safety factor holds for its own mesh only. "
            "certify.check_part_3d calls such a part UNPROVEN."
        )
    on_support = [
        r.candidate_id
        for r in ranked
        if r.hotspot_on_support and r.peak_status == "NOT_CHECKED"
    ]
    if on_support:
        out.append(
            f"The peak stress of {_named(on_support)} sits on a clamped or loaded face. "
            "Stress at a clamp or load edge grows as the mesh is refined, so those safety "
            "factors are upper estimates and orderings between them are soft."
        )
    if time_limited:
        out.append(
            "The run stopped before the per-call time limit; candidates marked SKIPPED "
            "were not checked."
        )
    out.append(
        "Candidates are compared at the mesh size they were made with, except the leaders "
        "whose peak stress was followed onto finer meshes. A safety factor from a coarse "
        "mesh and one from a fine mesh are not comparable; compare like with like."
    )
    return out


def _named(ids: Sequence[str]) -> str:
    return ", ".join(ids[:6]) + (" and others" if len(ids) > 6 else "")


__all__ = (
    "ANALYTIC_KINDS",
    "CANDIDATE_RANKING_SCHEMA",
    "CSV_COLUMNS",
    "CandidateInput",
    "CandidateMismatch",
    "CandidateResult",
    "CandidateSetup",
    "FaceSelectors",
    "LoadSelector",
    "MOST_LEADERS_FOLLOWED",
    "RankBy",
    "RankingReport",
    "SIDES",
    "SelectorError",
    "analytic_ratio",
    "build_candidate_setup",
    "rank_candidates",
    "ranking_csv",
    "ranking_receipt",
    "selectors_from_roles",
    "setup_from_roles",
)
