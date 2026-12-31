"""Judges a changed version of a part against what the old one had to do.

``certify.check_revision_3d`` uses this: what changed between the two shapes, what each
requirement was and is now, and what to decide. The requirements are those of the
contract, and where it says nothing, those of the design brief. A window is judged by the
same rules as :mod:`piginot.certify.requirement_contract`. Nothing here solves anything.

A shape that changed can change the stress anywhere, so a solved value of the old shape
says nothing about the new one. Only the mass comes from the shape alone.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Final

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from piginot.certify.failure_regression import FailureRegressionSuite

from piginot.certify.load_cycles import in_cycles
from piginot.certify.part_check import SAME_LOADED_AREA, face_areas_mm2
from piginot.certify.part_histories import SOLVED_IN, NoAnswer, solved_value
from piginot.certify.requirement_contract import (
    PART_CHECK_SCHEMA_ID,
    QOIS,
    Evidence,
    Requirement,
    RequirementContract,
    evaluate_contract,
    load_case_digest,
    scenario_values,
    verify_part_check_receipt,
)
from piginot.certify.same_place import NotAtSamePlace, Places
from piginot.contracts.canonical import canonical_json_bytes
from piginot.fem.surface_distance_3d import distances_to_surface
from piginot.geometry.mesh3d import CanonicalMesh3D

REVISION_CHECK_SCHEMA: Final = "formamech.revision-check-3d-v1"

PASS: Final = "PASS"
REVIEW: Final = "REVIEW"
FAIL: Final = "FAIL"
SOLVE_AGAIN: Final = "SOLVE_AGAIN"
TEST_NEEDED: Final = "TEST_NEEDED"
NO_LIMIT: Final = "NO_LIMIT"
#: The new shape could not be checked at all.
BLOCKED: Final = "BLOCKED"
#: Worst first: the decision on a revision is the worst of its rows.
DECISIONS: Final = (FAIL, SOLVE_AGAIN, TEST_NEEDED, REVIEW, PASS, NO_LIMIT)

DECISION_WORDS: Final[Mapping[str, str]] = {
    PASS: "Pass",
    REVIEW: "Review",
    FAIL: "Fail",
    SOLVE_AGAIN: "Solve again",
    TEST_NEEDED: "Test needed",
    NO_LIMIT: "No limit",
    BLOCKED: "Blocked",
}

#: A met window that kept less than this share of the margin it had is worth a look.
_KEPT_MARGIN: Final = 0.5
#: A quantity without a limit that got worse by more than this is worth a look.
_WORSE_WITHOUT_LIMIT: Final = 0.10
#: Stated faces whose area differs from the old one by more than this factor are to confirm.
_SAME_AREA: Final = 4.0 / 3.0
_HIGHER_IS_WORSE: Final = frozenset(
    {"mass_g", "max_displacement_mm", "peak_von_mises_mpa"}
)
#: Quantities shown also where no window asks for them.
_ALWAYS_SHOWN: Final = (
    "mass_g",
    "max_displacement_mm",
    "peak_von_mises_mpa",
    "safety_factor",
    "stiffness_n_per_mm",
)

SCOPE: Final = (
    "Values are the worst case over the loads of the part check. They are numerical "
    "agreement with FEM on the meshes of these two shapes, not a physical test."
)

FloatArray = NDArray[np.float64]


#: Why a peak stress study ends when the run had too little time, nodes or budget.
_CUT_SHORT: Final = re.compile(r"the time of the call|are allowed|budget exhausted")


def own_report(report: Mapping[str, Any] | None, brief_doc: Mapping[str, Any]) -> bool:
    """Whether a saved part check is of this brief and shape, and unedited."""
    if report is None or report.get("schema") != PART_CHECK_SCHEMA_ID:
        return False
    if not verify_part_check_receipt(report):
        return False
    provenance = report.get("provenance") or {}
    return str(provenance.get("brief_sha256", "")) == str(
        brief_doc.get("brief_sha256", "")
    ) and str((report.get("part") or {}).get("mesh_id", "")) == str(
        brief_doc.get("geometry_id", "")
    )


def current_report(
    report: Mapping[str, Any] | None,
    brief_doc: Mapping[str, Any],
    requirement: Mapping[str, Any],
) -> bool:
    """Whether a saved part check still answers: asked the same, with all three loads.

    ``requirement`` is what the check has to have compared the part with. A check that was
    refused, or that the limits of its run cut short, is done again.
    """
    if not own_report(report, brief_doc):
        return False
    assert report is not None
    peak = report.get("peak_stress") or {}
    cut = peak.get("status") != "HOLDS" and _CUT_SHORT.search(
        str(peak.get("stopped") or "")
    )
    return (
        report.get("verdict") != "REFUSED"
        and dict(report.get("requirement") or {}) == dict(requirement)
        and len(report.get("scenarios") or ()) == 3
        and not cut
    )


def _totals(
    brief_doc: Mapping[str, Any],
) -> tuple[list[float], float, list[float], list[str], float]:
    """Net force, sum of the forces, pressures, supports and pin forces of a brief."""
    force, in_all, by_pins = [0.0, 0.0, 0.0], 0.0, 0.0
    pressures, held = set(), set()
    for face in brief_doc.get("faces") or ():
        if face.get("force_n") is not None:
            here = [float(v) for v in face["force_n"]]
            force = [a + b for a, b in zip(force, here, strict=True)]
            in_all += math.hypot(*here)
            if face.get("pin"):
                by_pins += math.hypot(*here)
        if face.get("pressure_mpa") is not None:
            pressures.add(round(float(face["pressure_mpa"]), 9))
        if face.get("role") != "loaded":
            held.add(_group(face))
    return force, in_all, sorted(pressures), sorted(held), by_pins


def _group(face: Mapping[str, Any]) -> str:
    """What a face of a brief does, in words."""
    if face.get("pressure_mpa") is not None:
        return f"pressure of {_number(float(face['pressure_mpa']))} MPa"
    if face.get("force_n") is not None:
        return "force"
    return f"{face.get('role')} {''.join(face.get('fixed') or ())}".strip()


def other_loads(old: Mapping[str, Any], new: Mapping[str, Any]) -> str:
    """How the supports and loads of two briefs differ, or "" where they are the same."""
    (f_old, a_old, p_old, h_old, n_old), (f_new, a_new, p_new, h_new, n_new) = (
        _totals(old),
        _totals(new),
    )
    size = max(1.0, a_old)
    said = []
    if any(abs(a - b) > 1.0e-6 * size for a, b in zip(f_old, f_new, strict=True)):
        said.append(
            f"the total force was ({', '.join(_number(v) for v in f_old)}) N and is "
            f"({', '.join(_number(v) for v in f_new)}) N"
        )
    elif abs(a_old - a_new) > 1.0e-6 * size:
        # Forces that cancel each other still load the part.
        said.append(
            f"the forces added up to {_number(a_old)} N and add up to {_number(a_new)} N"
        )
    if abs(n_old - n_new) > 1.0e-6 * size:
        said.append(
            f"pins gave {_number(n_old)} N of the forces and give {_number(n_new)} N"
        )
    if p_old != p_new:
        said.append("the pressures are not the same")
    if h_old != h_new:
        said.append("it is not held in the same way")
    return "; ".join(said)


def _areas(brief_doc: Mapping[str, Any], mesh: CanonicalMesh3D) -> dict[str, float]:
    areas: dict[str, float] = {}
    for face in brief_doc.get("faces") or ():
        group = _group(face)
        areas[group] = areas.get(group, 0.0) + _face(mesh, str(face["face_tag"]))[0]
    return areas


def pressure_load_row(
    old_brief: Mapping[str, Any],
    new_brief: Mapping[str, Any],
    old_mesh: CanonicalMesh3D,
    new_mesh: CanonicalMesh3D,
) -> dict[str, Any] | None:
    """What a new size of a loaded face does to the force of a pressure on it.

    The pressure is kept as stated, so a smaller face carries less and the part looks
    better for it, which is to review. None: there is no pressure, or the force is the same.
    """

    def forces(doc: Mapping[str, Any], mesh: CanonicalMesh3D) -> dict[float, float]:
        areas, out = face_areas_mm2(mesh), dict[float, float]()
        for face in doc.get("faces") or ():
            if face.get("pressure_mpa") is not None:
                mpa = float(face["pressure_mpa"])
                out[mpa] = out.get(mpa, 0.0) + abs(mpa) * areas[str(face["face_tag"])]
        return out

    old, new = forces(old_brief, old_mesh), forces(new_brief, new_mesh)
    changed = [
        mpa
        for mpa in sorted(old)
        if abs(new.get(mpa, 0.0) - old[mpa]) > SAME_LOADED_AREA * old[mpa]
    ]
    if not changed:
        return None
    lighter = any(new.get(mpa, 0.0) < old[mpa] for mpa in changed)
    said = "; ".join(
        f"at {_number(mpa)} MPa the part carried {_number(old[mpa])} N before and "
        f"{_number(new.get(mpa, 0.0))} N now"
        for mpa in changed
    )
    why = f"the loaded face got larger, so the part is judged with more load: {said}"
    if lighter:
        why = (
            f"the loaded face got smaller, so the part is judged with less load: {said}. "
            "If the load is a force, state it as a force on the part"
        )
    return _row(
        "pressure-load",
        "Force from the pressure",
        before=show([sum(old.values())], "N"),
        after=show([sum(new.values())], "N"),
        decision=REVIEW if lighter else PASS,
        why=why,
        capabilities=("cad.set_design_brief_3d",) if lighter else (),
    )


def places_row(
    old_brief: Mapping[str, Any],
    new_brief: Mapping[str, Any],
    old_mesh: CanonicalMesh3D,
    new_mesh: CanonicalMesh3D,
) -> dict[str, Any] | None:
    """For faces a person stated: whether they are much smaller or larger than before.

    A face that was left out, or one that was added, shows as that. None: they are not.
    """
    old, new = _areas(old_brief, old_mesh), _areas(new_brief, new_mesh)
    said = [
        f"{group} on {_number(old[group])} mm² before and {_number(new[group])} mm² now"
        for group in sorted(old.keys() & new.keys())
        if not old[group] / _SAME_AREA <= new[group] <= old[group] * _SAME_AREA
    ]
    if not said:
        return None
    return _row(
        "places",
        "Supports and loads",
        before="as the part states them",
        after="stated for the new version",
        decision=REVIEW,
        why=f"confirm that these are the places: {'; '.join(said)}",
        capabilities=("cad.set_design_brief_3d",),
    )


# -- the shapes ------------------------------------------------------------------------------


def _surface(mesh: CanonicalMesh3D) -> tuple[FloatArray, NDArray[np.int64]]:
    return (
        np.asarray(mesh.nodes, dtype=np.float64),
        np.asarray(mesh.surface_triangles, dtype=np.int64)[:, :3],
    )


def _face(mesh: CanonicalMesh3D, tag: str) -> tuple[float, FloatArray, bool]:
    """Area, centre and flatness of a face."""
    nodes, triangles = _surface(mesh)
    corners = nodes[triangles[list(mesh.semantic_face_tags[tag])]]
    across = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    twice = np.linalg.norm(across, axis=1)
    area = float(twice.sum()) / 2.0
    centre = np.einsum("t,tx->x", twice, corners.mean(axis=1)) / max(
        float(twice.sum()), 1.0e-300
    )
    normals = across / np.maximum(twice, 1.0e-300)[:, None]
    flat = bool(np.min(normals @ normals[0]) > 1.0 - 1.0e-6) if len(normals) else True
    return area, centre, flat


def _unchanged(
    before: CanonicalMesh3D, after: CanonicalMesh3D, element_mm: float
) -> dict[str, str]:
    """Faces that are exactly where and as they were, old tag to new tag."""
    new = {tag: _face(after, tag) for tag in sorted(after.semantic_face_tags)}
    found: dict[str, str] = {}
    for tag in sorted(before.semantic_face_tags):
        area, centre, flat = _face(before, tag)
        # A round face is made of flat triangles, which another mesh puts elsewhere.
        share, apart = (1.0e-6, 1.0e-4) if flat else (0.01, 0.05 * element_mm)
        for other, (area_2, centre_2, flat_2) in new.items():
            if (
                other not in found.values()
                and flat_2 == flat
                and abs(area_2 - area) <= share * area
                and float(np.linalg.norm(centre_2 - centre)) <= apart
            ):
                found[tag] = other
                break
    return found


def _faces(
    before: CanonicalMesh3D, after: CanonicalMesh3D, element_mm: float
) -> dict[str, list[str]]:
    unchanged = _unchanged(before, after, element_mm)
    changed: set[str] = set()
    removed: list[str] = []
    places = Places(before, after)
    for tag in sorted(set(before.semantic_face_tags) - set(unchanged)):
        try:
            found = places.of(tag)
        except NotAtSamePlace:
            removed.append(tag)
            continue
        changed.update(found)
    changed -= set(unchanged.values())
    return {
        "unchanged": sorted(unchanged.values()),
        "changed": sorted(changed),
        "new": sorted(
            set(after.semantic_face_tags) - changed - set(unchanged.values())
        ),
        "removed": removed,
    }


def _farthest(of: CanonicalMesh3D, to: CanonicalMesh3D) -> float:
    """The largest distance of the surface of one shape from that of the other."""
    nodes, triangles = _surface(of)
    points = np.concatenate(
        (nodes[np.unique(triangles)], nodes[triangles].mean(axis=1))
    )
    other_nodes, other_triangles = _surface(to)
    return float(np.max(distances_to_surface(other_nodes, other_triangles, points)))


def _size(mesh: CanonicalMesh3D) -> list[float]:
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    return [float(v) for v in np.ptp(nodes, axis=0)]


def compare_shapes(
    before: CanonicalMesh3D,
    after: CanonicalMesh3D,
    *,
    volume_mm3: tuple[float, float],
    element_mm: float,
) -> dict[str, Any]:
    """What changed from one shape to the other."""
    identical = before.mesh_id == after.mesh_id
    old, new = volume_mm3
    doc: dict[str, Any] = {
        "identical": identical,
        "volume_mm3": [old, new],
        "volume_change_percent": 100.0 * (new - old) / old if old else 0.0,
        "size_mm": [_size(before), _size(after)],
        "surface_area_mm2": [
            sum(face_areas_mm2(before).values()),
            sum(face_areas_mm2(after).values()),
        ],
    }
    if identical:
        doc["faces"] = {
            "unchanged": sorted(after.semantic_face_tags),
            "changed": [],
            "new": [],
            "removed": [],
        }
        doc["moved_up_to_mm"] = 0.0
    else:
        doc["faces"] = _faces(before, after, element_mm)
        doc["moved_up_to_mm"] = max(_farthest(after, before), _farthest(before, after))
    return doc


# -- the requirements ------------------------------------------------------------------------


def _windows(
    contract: RequirementContract | None,
    brief_doc: Mapping[str, Any],
    report: Mapping[str, Any],
) -> list[Requirement]:
    """The windows of the contract, and the brief's own where the contract has none."""
    reqs = list(contract.requirements) if contract is not None else []
    asked = {r.qoi for r in reqs}
    held_out = len(report.get("scenarios") or ()) > 1
    evidence = Evidence.FEM_HELD_OUT if held_out else Evidence.FEM
    if "safety_factor" not in asked:
        reqs.append(
            Requirement(
                "brief-safety-factor",
                "safety_factor",
                min=float(brief_doc.get("safety_factor_target", 1.5)),
                evidence=evidence,
            )
        )
    planned = (brief_doc.get("load_cycles") or {}).get("planned_cycles")
    if planned is not None and "cycles_until_crack" not in asked:
        reqs.append(
            Requirement(
                "brief-load-cycles",
                "cycles_until_crack",
                min=float(planned),
                evidence=evidence,
            )
        )
    return reqs


def _judged(
    reqs: Sequence[Requirement],
    brief_doc: Mapping[str, Any],
    report: Mapping[str, Any] | None,
    results: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Every window against one shape, by the rules of the requirement contract."""
    out: dict[str, dict[str, Any]] = {}
    # A contract holds a limited number of windows, and the brief's come on top.
    own = [r for r in reqs if r.id.startswith("brief-")]
    for group in ([r for r in reqs if r not in own], own):
        if not group:
            continue
        probe = RequirementContract(
            requirements=tuple(group), load_case_sha256=load_case_digest(brief_doc)
        )
        evaluation = evaluate_contract(
            probe, brief_doc=brief_doc, report=report, results=results
        )
        out.update({str(r["id"]): r for r in evaluation["requirements"]})
    return out


def _solved(
    qoi: str,
    results: Mapping[str, Mapping[str, Any]],
    brief_doc: Mapping[str, Any],
) -> tuple[list[float], bool]:
    """A quantity of a solve of its own, and whether solving it (again) can give one."""
    try:
        solved = solved_value(qoi, results.get(SOLVED_IN[qoi].result), brief_doc)
    except NoAnswer as exc:
        return [], exc.solved_again_helps
    return [math.inf if solved.value is None else float(solved.value)], True


def _solved_rows(
    asked: set[str],
    old_brief: Mapping[str, Any],
    old_results: Mapping[str, Mapping[str, Any]],
    new_brief: Mapping[str, Any] | None,
    new_results: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """What a solve of its own is kept of for the part and no window asks for."""
    rows = []
    for qoi, where in SOLVED_IN.items():
        if qoi in asked or where.result not in old_results:
            continue
        old, _ = _solved(qoi, old_results, old_brief)
        new, helps = _solved(
            qoi,
            {} if new_brief is None else new_results,
            old_brief if new_brief is None else new_brief,
        )
        spec = QOIS[qoi]
        if new:
            row = _plain_row(qoi, old, new)
            assert row is not None
        elif helps:
            row = _row(
                spec.short_id,
                spec.label,
                qoi=qoi,
                before=show(old, spec.unit),
                after="not solved",
                decision=SOLVE_AGAIN,
                why=f"the {where.called} was solved for the part before and not for "
                "this version",
                capabilities=(where.capability,),
            )
        else:
            continue
        rows.append(row)
    return rows


def _worst(row: Mapping[str, Any] | None) -> list[float]:
    """The values a window is judged by: the interval, or the worst of the scenarios.

    Empty when there is no value. A count of load cycles without an end is infinite.
    """
    if row is None:
        return []
    if row["interval"] is not None:
        return [float(v) for v in row["interval"]]
    cycles = row["qoi"] in ("cycles_until_crack", "cycles_to_break")
    values = [
        math.inf if s["value"] is None and cycles else s["value"]
        for s in row["scenarios"]
        if s["value"] is not None or cycles
    ]
    if not values:
        return []
    higher_is_worse = row["qoi"] in _HIGHER_IS_WORSE or (
        row["min"] is None and row["max"] is not None
    )
    return [float(max(values) if higher_is_worse else min(values))]


def _margin(values: Sequence[float], low: float | None, high: float | None) -> float:
    """How far inside the window the values are, relative to the nearest limit."""
    margins = []
    if low is not None:
        margins.append((min(values) - low) / (abs(low) or 1.0))
    if high is not None:
        margins.append((high - max(values)) / (abs(high) or 1.0))
    return min(margins)


def _number(value: float) -> str:
    """Three significant digits, without an exponent for values of everyday size."""
    return f"{float(f'{value:.3g}'):,g}"


def show(values: Sequence[float], unit: str) -> str:
    """Values of one shape as a person reads them."""
    if not values:
        return "not known"
    if unit == "load cycles":
        return (
            "no limit found"
            if math.isinf(values[0])
            else f"{in_cycles(values[0], digits=3)} cycles"
        )
    text = " to ".join(_number(v) for v in values)
    return f"{text} {unit}" if unit else text


def _change(old: Sequence[float], new: Sequence[float]) -> float | None:
    if len(old) != 1 or len(new) != 1 or not old[0] or math.isinf(old[0] + new[0]):
        return None
    return 100.0 * (new[0] - old[0]) / abs(old[0])


def _row(
    row_id: str,
    label: str,
    *,
    decision: str,
    why: str,
    before: str,
    after: str,
    limit: str | None = None,
    change_percent: float | None = None,
    qoi: str | None = None,
    capabilities: Sequence[str] = (),
) -> dict[str, Any]:
    return {
        "id": row_id,
        "qoi": qoi,
        "label": label,
        "limit": limit,
        "before": before,
        "after": after,
        "change_percent": change_percent,
        "decision": decision,
        "why": why,
        "next_capabilities": list(capabilities),
    }


def _window_row(
    req: Requirement,
    old: Mapping[str, Any] | None,
    new: Mapping[str, Any],
) -> dict[str, Any]:
    spec = req.spec
    old_values, new_values = _worst(old), _worst(new)
    status = str(new["status"])
    if status == "VIOLATED":
        decision, why = FAIL, str(new["reason"])
    elif status == "MISSING":
        decision, why = SOLVE_AGAIN, str(new["reason"])
    elif status == "UNPROVEN":
        decision, why = REVIEW, str(new["reason"])
    else:
        decision, why = PASS, str(new["reason"])
        if old is not None and old["status"] == "MET" and old_values and new_values:
            had = _margin(old_values, req.min, req.max)
            has = _margin(new_values, req.min, req.max)
            # A count without an end has a margin without one.
            if had > 0.0 and has < _KEPT_MARGIN * had:
                decision = REVIEW
                before = "did not break at all"
                if math.isfinite(had):
                    before = f"was {had:.0%} inside"
                why = (
                    f"it is met, but only {max(has, 0.0):.0%} inside the limit where the "
                    f"old shape {before}"
                )
    return _row(
        req.id,
        spec.label,
        qoi=req.qoi,
        limit=req.window_text(),
        before=show(old_values, spec.unit),
        after=show(new_values, spec.unit),
        change_percent=_change(old_values, new_values),
        decision=decision,
        why=why,
        capabilities=new["next_capabilities"] if decision != PASS else (),
    )


def _plain_values(qoi: str, report: Mapping[str, Any] | None) -> list[float]:
    """The worst value of a quantity that nothing limits."""
    if report is None:
        return []
    if qoi == "mass_g":
        mass = (report.get("part") or {}).get("mass_g")
        return [float(mass)] if isinstance(mass, (int, float)) else []
    values = [v for _, v in scenario_values(qoi, report)]
    if not values:
        return []
    return [max(values) if qoi in _HIGHER_IS_WORSE else min(values)]


def _plain_row(
    qoi: str, old: Sequence[float], new: Sequence[float]
) -> dict[str, Any] | None:
    if not old and not new:
        return None
    spec = QOIS[qoi]
    change = _change(old, new)
    worse = 0.0 if change is None else change / 100.0
    if qoi not in _HIGHER_IS_WORSE:
        worse = -worse
    decision, why = NO_LIMIT, "no requirement limits it"
    # No percentage says how much worse "no limit found" became.
    lost = bool(old) and bool(new) and change is None and math.isinf(old[0])
    if not new:
        decision, why = SOLVE_AGAIN, "there is no value for the new shape"
    elif lost and not math.isinf(new[0]):
        decision = REVIEW
        why = "no limit was found before and now there is one"
    elif worse > _WORSE_WITHOUT_LIMIT:
        decision = REVIEW
        why = f"it got {worse:.0%} worse, and no requirement limits it"
    return _row(
        spec.short_id,
        spec.label,
        qoi=qoi,
        before=show(old, spec.unit),
        after=show(new, spec.unit),
        change_percent=change,
        decision=decision,
        why=why,
    )


_VERDICTS: Final[Mapping[str, str]] = {
    "PASS": PASS,
    "NEAR_MISS": FAIL,
    "FAIL": FAIL,
    "UNPROVEN": REVIEW,
    # The part could not be checked at all, which nothing lets pass.
    "REFUSED": FAIL,
}


def _check_row(old: Mapping[str, Any] | None, new: Mapping[str, Any]) -> dict[str, Any]:
    verdict = str(new.get("verdict"))
    reasons = "; ".join(str(r) for r in new.get("reasons") or ())
    decision = _VERDICTS.get(verdict, REVIEW)
    return _row(
        "part-check",
        "Part check against the brief",
        before="not checked" if old is None else str(old.get("verdict")),
        after=verdict,
        decision=decision,
        why=reasons or "the part check passes",
        capabilities=()
        if decision == PASS
        else ("design.reshape_part_3d", "certify.check_part_3d"),
    )


def requirement_rows(
    contract: RequirementContract | None,
    *,
    old_brief: Mapping[str, Any],
    old_report: Mapping[str, Any] | None,
    old_results: Mapping[str, Mapping[str, Any]],
    new_brief: Mapping[str, Any],
    new_report: Mapping[str, Any],
    new_results: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """One row for the part check and one for every requirement and quantity."""
    reqs = _windows(contract, new_brief, new_report)
    old = _judged(reqs, old_brief, old_report, old_results)
    new = _judged(reqs, new_brief, new_report, new_results)
    rows = [_check_row(old_report, new_report)]
    rows += [_window_row(r, old.get(r.id), new[r.id]) for r in reqs]
    asked = {r.qoi for r in reqs}
    rows += _solved_rows(asked, old_brief, old_results, new_brief, new_results)
    for qoi in _ALWAYS_SHOWN:
        if qoi in asked:
            continue
        row = _plain_row(
            qoi, _plain_values(qoi, old_report), _plain_values(qoi, new_report)
        )
        if row is not None:
            rows.append(row)
    return rows


def blocked_rows(
    contract: RequirementContract | None,
    *,
    old_brief: Mapping[str, Any],
    old_report: Mapping[str, Any] | None,
    old_results: Mapping[str, Mapping[str, Any]],
    new_mass_g: float,
) -> list[dict[str, Any]]:
    """The rows when the new shape has no supports and loads: only its mass is known."""
    if old_report is None:
        return []
    reqs = _windows(contract, old_brief, old_report)
    old = _judged(reqs, old_brief, old_report, old_results)
    why = "where the new shape is held and loaded has to be stated first"
    rows = []
    for req in reqs:
        spec = req.spec
        values = _worst(old.get(req.id))
        if req.qoi == "mass_g":
            inside = (req.min is None or new_mass_g >= req.min) and (
                req.max is None or new_mass_g <= req.max
            )
            rows.append(
                _row(
                    req.id,
                    spec.label,
                    qoi=req.qoi,
                    limit=req.window_text(),
                    before=show(values, spec.unit),
                    after=show([new_mass_g], spec.unit),
                    change_percent=_change(values, [new_mass_g]),
                    decision=PASS if inside else FAIL,
                    why="from the shape and the density of the brief",
                )
            )
            continue
        rows.append(
            _row(
                req.id,
                spec.label,
                qoi=req.qoi,
                limit=req.window_text(),
                before=show(values, spec.unit),
                after="not known",
                decision=SOLVE_AGAIN,
                why=why,
                capabilities=("cad.set_design_brief_3d",),
            )
        )
    asked = {r.qoi for r in reqs}
    return rows + _solved_rows(asked, old_brief, old_results, None, {})


def quick_answers_row(
    old_choice: Mapping[str, Any] | None,
    new_choice: Mapping[str, Any] | None,
    *,
    unchanged: bool,
) -> dict[str, Any] | None:
    """What became of quick answers for other loads. None: the old shape used none.

    ``new_choice`` is the choice whose answers hold for the new version as it is now.
    """
    if old_choice is None or old_choice.get("question") != "other_loads":
        return None
    names = {
        "interpolation": "interpolation",
        "reduced_order_model": "reduced-order model",
        "fem": "FEM for each load",
        "accelerated_fem": "FEM from a prediction",
    }

    def said(choice: Mapping[str, Any]) -> str:
        chosen = str(choice.get("chosen"))
        band = next(
            (
                r.get("band")
                for r in choice.get("methods") or ()
                if r.get("method") == chosen
            ),
            None,
        )
        within = "" if band is None else f", within ±{100.0 * float(band):.2g}%"
        return names.get(chosen, chosen) + within

    if old_choice.get("chosen") not in ("interpolation", "reduced_order_model"):
        return None
    if new_choice is not None and unchanged:
        decision, after = PASS, said(new_choice)
        why = "the shape, supports, loads and material are those they were measured for"
    elif new_choice is not None:
        decision, after = PASS, said(new_choice)
        why = str(new_choice.get("meaning", ""))
        if new_choice.get("chosen") not in ("interpolation", "reduced_order_model"):
            decision = REVIEW
            why = (
                "no quick model is accurate enough for the new shape, so every load is "
                "solved"
            )
    else:
        decision, after = SOLVE_AGAIN, "not measured"
        why = (
            "they do not hold for the part as it is now"
            if unchanged
            else "the model learned the old shape and does not fit the new one"
        )
    return _row(
        "quick-answers",
        "Quick answers for other loads",
        before=said(old_choice),
        after=after,
        decision=decision,
        why=why,
        capabilities=() if decision == PASS else ("surrogate.choose_method_3d",),
    )


def physical_test_row(
    calibration: Mapping[str, Any] | None,
    *,
    unchanged: bool,
    new_calibration: Mapping[str, Any] | None = None,
    edited: bool = False,
) -> dict[str, Any] | None:
    """What became of a calibration on measured readings. None: there was none."""
    if calibration is None:
        return None
    readings = int(calibration.get("readings", 0))
    before = f"calibrated on {readings} measured readings"
    label = "Physical test (sensor calibration)"
    if edited:
        return _row(
            "physical-test",
            label,
            before=before,
            after="not trusted",
            decision=REVIEW,
            why="the saved calibration does not match its receipt (it was edited)",
            capabilities=("identify.calibrate_sensor_twin_3d",),
        )
    if unchanged:
        return _row(
            "physical-test",
            label,
            before=before,
            after=before,
            decision=PASS,
            why="the shape is the same",
        )
    if new_calibration is not None:
        return _row(
            "physical-test",
            label,
            before=before,
            after=f"calibrated on {int(new_calibration.get('readings', 0))} measured "
            "readings",
            decision=PASS,
            why="the new shape was tested",
        )
    return _row(
        "physical-test",
        label,
        before=before,
        after="does not carry over",
        decision=TEST_NEEDED,
        why="the tested part had the old shape, so test a part of the new one",
        capabilities=("identify.calibrate_sensor_twin_3d",),
    )


def regression_load_cases_row(
    old_suite: FailureRegressionSuite | None,
    new_replay: Mapping[str, Any] | None,
    *,
    unchanged: bool,
    blocked: bool,
    suite_edited: bool = False,
    unmapped_reason: str = "",
) -> dict[str, Any] | None:
    """What became of the part's saved failure regression load cases.

    None when the part had no saved failure regression suite and none was edited.
    """
    if old_suite is None and not suite_edited:
        return None
    label = "Saved failure load cases"
    limit = "all saved failure cases pass"
    if suite_edited:
        return _row(
            "regression-load-cases",
            label,
            limit=limit,
            before="edited",
            after="not replayed",
            decision=REVIEW,
            why="saved failure regression cases do not match their receipt",
            capabilities=("certify.hunt_worst_load_3d",),
        )
    assert old_suite is not None
    n = len(old_suite.cases)
    before = f"{n} saved case{'s' if n != 1 else ''}"
    if blocked:
        return _row(
            "regression-load-cases",
            label,
            limit=limit,
            before=before,
            after="not replayed",
            decision=SOLVE_AGAIN,
            why=(
                "supports and loads must be confirmed before replaying saved "
                "failure cases"
            ),
            capabilities=("cad.set_design_brief_3d",),
        )
    if unmapped_reason:
        return _row(
            "regression-load-cases",
            label,
            limit=limit,
            before=before,
            after="face not found",
            decision=REVIEW,
            why=f"could not map saved failure load cases to the new shape: {unmapped_reason}",
            capabilities=("certify.hunt_worst_load_3d",),
        )
    if new_replay is None:
        return _row(
            "regression-load-cases",
            label,
            limit=limit,
            before=before,
            after="not replayed",
            decision=SOLVE_AGAIN,
            why="saved failure load cases have not been replayed on the new shape",
            capabilities=("certify.replay_regression_loads_3d",),
        )
    status = str(new_replay.get("status", ""))
    outcomes = new_replay.get("outcomes") or ()
    if status == "PASS":
        return _row(
            "regression-load-cases",
            label,
            limit=limit,
            before=before,
            after=f"{n}/{n} pass",
            decision=PASS,
            why=(
                "all saved failure load cases pass on the same shape"
                if unchanged
                else "all saved failure load cases pass on the new shape"
            ),
        )
    if status == "FAIL":
        failing = [
            o
            for o in outcomes
            if isinstance(o, Mapping) and str(o.get("status", "")) == "FAIL"
        ]
        failing_ids = [str(o.get("case_id", "unknown")) for o in failing]
        n_fail = len(failing)
        details: list[str] = []
        sfs = [
            float(o["safety_factor"])
            for o in failing
            if isinstance(o.get("safety_factor"), (int, float))
            and not isinstance(o.get("safety_factor"), bool)
            and math.isfinite(float(o["safety_factor"]))
        ]
        disps = [
            float(o["max_displacement_mm"])
            for o in failing
            if isinstance(o.get("max_displacement_mm"), (int, float))
            and not isinstance(o.get("max_displacement_mm"), bool)
            and math.isfinite(float(o["max_displacement_mm"]))
        ]
        if sfs:
            details.append(f"worst SF {_number(min(sfs))}")
        if disps:
            details.append(f"worst displacement {_number(max(disps))} mm")
        suffix = f" ({'; '.join(details)})" if details else ""
        ids_text = ", ".join(failing_ids) if failing_ids else "unknown"
        return _row(
            "regression-load-cases",
            label,
            limit=limit,
            before=before,
            after=f"{n_fail}/{n} fail",
            decision=FAIL,
            why=f"saved failure case(s) still fail: {ids_text}{suffix}",
            capabilities=(
                "design.reshape_part_3d",
                "design.round_corners_3d",
                "certify.replay_regression_loads_3d",
            ),
        )
    if status == "UNPROVEN":
        return _row(
            "regression-load-cases",
            label,
            limit=limit,
            before=before,
            after="unproven",
            decision=SOLVE_AGAIN,
            why=(
                "one or more saved failure load cases could not be proven "
                "(unproven or non-converged)"
            ),
            capabilities=("certify.replay_regression_loads_3d",),
        )
    return _row(
        "regression-load-cases",
        label,
        limit=limit,
        before=before,
        after="refused",
        decision=REVIEW,
        why="replay of saved failure load cases was refused",
        capabilities=("certify.replay_regression_loads_3d",),
    )


def decide(rows: Sequence[Mapping[str, Any]], *, blocked: bool) -> str:
    """The decision on the whole revision: the worst of its rows."""
    if blocked:
        return BLOCKED
    worst = min((DECISIONS.index(str(r["decision"])) for r in rows), default=4)
    return PASS if DECISIONS[worst] == NO_LIMIT else DECISIONS[worst]


def revision_receipt(document: Mapping[str, Any]) -> str:
    """Of what was judged and how it came out, not of how much solving that took."""
    body = {k: v for k, v in document.items() if k not in ("receipt_sha256", "solves")}
    return hashlib.sha256(canonical_json_bytes(body)).hexdigest()


# -- the report ------------------------------------------------------------------------------


def _faces_text(faces: Mapping[str, Sequence[str]]) -> str:
    # A tag in both lists is nearly always one face that moved, so it is said once.
    faces = {
        **faces,
        "removed": [
            t for t in faces.get("removed", ()) if t not in faces.get("new", ())
        ],
    }
    parts = [
        f"{word}: {', '.join(faces[key])}"
        for key, word in (
            ("changed", "changed"),
            ("new", "new or moved"),
            # Tags are numbered per shape, so these are the old shape's own.
            ("removed", "no longer there (old numbering)"),
        )
        if faces.get(key)
    ]
    return "; ".join(parts) if parts else "all where they were"


def shape_text(shape: Mapping[str, Any]) -> str:
    """What changed, in one or two sentences."""
    if shape["identical"]:
        return "The shape is the same as before."
    old, new = shape["volume_mm3"]
    return (
        f"The shape changed: volume {_number(old)} to {_number(new)} mm³ "
        f"({shape['volume_change_percent']:+.1f}%), surfaces moved by up to "
        f"{_number(shape['moved_up_to_mm'])} mm. Faces {_faces_text(shape['faces'])}."
    )


def _cell(text: object) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def report_markdown(document: Mapping[str, Any]) -> str:
    """The revision check as a page a person reviews, or a comment on a pull request."""
    rows = document["rows"]
    open_rows = [r for r in rows if r["decision"] not in (PASS, NO_LIMIT)]
    decision = DECISION_WORDS[document["decision"]]
    before, after = document["before"], document["after"]
    lines = [
        f"# Revision check: {before['step_file']} to {after['step_file']}",
        "",
        f"**Decision: {decision}.** {len(open_rows)} of {len(rows)} checks need a look.",
        "",
        shape_text(document["shape"]),
    ]
    if document.get("blocked_reason"):
        lines += ["", f"**Blocked:** {document['blocked_reason']}"]
    for note in document.get("notes") or ():
        lines += ["", str(note)]
    lines += [
        "",
        "| Requirement | Limit | Old | New | Change | Decision |",
        "|---|---|---:|---:|---:|---|",
    ]
    for r in rows:
        change = r["change_percent"]
        lines.append(
            "| "
            + " | ".join(
                _cell(v)
                for v in (
                    r["label"],
                    r["limit"] or "",
                    r["before"],
                    r["after"],
                    "" if change is None else f"{change:+.1f}%",
                    DECISION_WORDS[r["decision"]],
                )
            )
            + " |"
        )
    if open_rows:
        lines += ["", "## Why", ""]
        lines += [
            f"- **{r['label']}** ({DECISION_WORDS[r['decision']]}): {r['why']}"
            for r in open_rows
        ]
    if document["earlier_results"]:
        lines += ["", "## Earlier results", ""]
        lines += [
            f"- {e['name']}: {'still holds' if e['holds'] else 'no longer holds'} "
            f"({e['why']})"
            for e in document["earlier_results"]
        ]
    if document["next_steps"]:
        lines += ["", "## Next steps", ""]
        lines += [f"- {s}" for s in document["next_steps"]]
    lines += ["", f"_{document['scope']}_", ""]
    return "\n".join(lines)


__all__ = (
    "BLOCKED",
    "DECISIONS",
    "DECISION_WORDS",
    "FAIL",
    "NO_LIMIT",
    "PASS",
    "REVIEW",
    "REVISION_CHECK_SCHEMA",
    "SCOPE",
    "SOLVE_AGAIN",
    "TEST_NEEDED",
    "blocked_rows",
    "compare_shapes",
    "current_report",
    "decide",
    "other_loads",
    "own_report",
    "places_row",
    "pressure_load_row",
    "physical_test_row",
    "quick_answers_row",
    "regression_load_cases_row",
    "report_markdown",
    "requirement_rows",
    "revision_receipt",
    "shape_text",
    "show",
)
