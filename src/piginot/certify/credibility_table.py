"""Sort what a project knows about its part by the credibility factors of ASME V&V 40.

ASME V&V 40-2018 asks 13 questions about a computational model, from the software to
whether a test covers the use of the part, and leaves it to its user how much is enough
for the risk of the decision. This puts the evidence of the project under each question,
for each statement that rests on it, and says where there is none. It grades nothing: no
level of the standard is claimed, and no conformity with it.

Only a comparison with a real part is evidence for the questions about tests. Agreement of
two computations, quick answers with the solver among them, is evidence about the
calculation (:data:`_TEST_FACTORS`).

The names of the factors are those of Table 1 in "Risk-informed credibility goals for finite
element simulation of rib bone plates", PMC13745701, which applies the standard.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Any, Final

CREDIBILITY_TABLE_SCHEMA: Final = "formamech.credibility-table-v1"
STANDARD: Final = "ASME V&V 40-2018"

SCOPE: Final = (
    "The table sorts the evidence in this project by the questions of the standard. How "
    "much is enough for the risk of your decision is for you to set. It is no statement of "
    "conformity, and agreement of two computations is not a test of the part."
)


class Status(StrEnum):
    #: The evidence answers the question for this statement.
    SHOWN = "SHOWN"
    #: There is evidence, and something is missing.
    PARTLY = "PARTLY"
    #: The evidence speaks against the statement.
    AGAINST = "AGAINST"
    NONE = "NONE"


#: The same for a reader.
IN_WORDS: Final[Mapping[Status, str]] = {
    Status.SHOWN: "answered",
    Status.PARTLY: "in part",
    Status.AGAINST: "speaks against it",
    Status.NONE: "no evidence yet",
}


@dataclass(frozen=True, slots=True)
class Factor:
    id: str
    name: str
    group: str
    #: The question, for somebody who does not know the standard.
    asks: str
    #: What would answer it, or answer it better, and the capability that does.
    next: str
    capability: str | None = None


_CODE: Final = "Verification: code"
_CALCULATION: Final = "Verification: calculation"
_MODEL: Final = "Validation: model"
_TEST: Final = "Validation: test"
_COMPARISON: Final = "Validation: comparison"
_APPLICABILITY: Final = "Applicability"
_TWIN: Final = "identify.calibrate_sensor_twin_3d"

FACTORS: Final[tuple[Factor, ...]] = (
    Factor(
        "software_quality_assurance",
        "Software quality assurance",
        _CODE,
        "Does the software do what it should, and is it known which version did it?",
        "Keep the test report of this version of FormaMech with your records.",
    ),
    Factor(
        "numerical_code_verification",
        "Numerical code verification",
        _CODE,
        "Does the solver solve its equations correctly?",
        "Solve a case with a known answer that is close to your part, and compare.",
        "governance.run_benchmarks_3d",
    ),
    Factor(
        "discretization_error",
        "Discretization error",
        _CALCULATION,
        "Is the mesh fine enough?",
        "Check the part again with its peak followed on finer meshes (peak_check auto).",
        "certify.check_part_3d",
    ),
    Factor(
        "numerical_solver_error",
        "Numerical solver error",
        _CALCULATION,
        "Did every solve converge, and are quick answers close to the solver?",
        "Check the error bands with new solves.",
        "surrogate.recheck_bands_3d",
    ),
    Factor(
        "use_error",
        "Use error",
        _CALCULATION,
        "Were the inputs entered and the results read correctly?",
        "Have somebody else go through the brief and the report, and sign it off.",
        "governance.record_hitl_signoff",
    ),
    Factor(
        "model_form",
        "Model form",
        _MODEL,
        "Do the equations of the model describe this part?",
        "Compare the model with a test of the part.",
        _TWIN,
    ),
    Factor(
        "model_inputs",
        "Model inputs",
        _MODEL,
        "How much do uncertain inputs change the answer?",
        "Vary what you are not sure of: loads, stiffness, strength and dimensions.",
        "certify.check_part_3d",
    ),
    Factor(
        "test_samples",
        "Test samples",
        _TEST,
        "Were real parts tested, and how many?",
        "Put strain gages on a real part, load it and calibrate the sensor twin with it.",
        _TWIN,
    ),
    Factor(
        "test_conditions",
        "Test conditions",
        _TEST,
        "Under which loads were they tested?",
        "Test under the load of the brief, held as the brief says.",
        _TWIN,
    ),
    Factor(
        "equivalency_of_input_parameters",
        "Equivalency of input parameters",
        _COMPARISON,
        "Was the test computed the way it was done?",
        "Give the supports and loads of the test, and measure the part that was tested.",
        _TWIN,
    ),
    Factor(
        "output_comparison",
        "Output comparison",
        _COMPARISON,
        "How close do the model and the test come?",
        "Compare the readings of a test with the model.",
        _TWIN,
    ),
    Factor(
        "relevance_of_the_quantities_of_interest",
        "Relevance of the quantities of interest",
        _APPLICABILITY,
        "Was measured what the decision rests on?",
        "Measure strain where the stress of the check peaks.",
        _TWIN,
    ),
    Factor(
        "relevance_of_the_validation_activities",
        "Relevance of the validation activities to the context of use",
        _APPLICABILITY,
        "Does the test cover how the part will be used?",
        "Test up to the largest load of the brief, and in its directions.",
        _TWIN,
    ),
)
#: Only a test of a real part is evidence for these.
_TEST_FACTORS: Final = frozenset(
    f.id for f in FACTORS if f.group in (_TEST, _COMPARISON, _APPLICABILITY)
)

#: An interval for the energy that is wider than this share of it checks nothing.
_CLOSE_ENERGY: Final = 0.1

CHECK: Final = "part_check"
ANSWERS: Final = "other_loads"
LIFE: Final = "life_on_robot"
_COUNT_LOGS: Final = "robotics.part_life_used"


@dataclass(frozen=True, slots=True)
class Evidence:
    """One thing that is known, and what it says about a factor."""

    factor: str
    claims: tuple[str, ...]
    status: Status
    text: str
    #: Project file it was read from.
    source: str | None = None
    #: What to do about it, and the capability for that, when it is not the usual step of
    #: the factor.
    then: tuple[str, str | None] | None = None

    def document(self) -> dict[str, Any]:
        return {
            "claims": list(self.claims),
            "status": self.status.value,
            "text": self.text,
            "source": self.source,
        }


@dataclass(frozen=True, slots=True)
class Known:
    """What the project holds about the part, each as the document that was saved."""

    #: ``part_check.json``. The table is about the part as this check found it.
    check: Mapping[str, Any]
    version: str
    #: Whether the hash chain of the session ledger holds, or ``None`` without one.
    ledger_intact: bool | None = None
    #: Error bands of the quick answers, when they are for the mesh of the check.
    bands: Mapping[str, Any] | None = None
    #: Counts of the later checks of these bands (``BandChecks.summary``).
    band_checks: Mapping[str, Any] | None = None
    #: The counts are not those that the ledger recorded last.
    band_checks_changed: bool = False
    #: Calibration of the sensor twin with known loads, and ``intact`` when it still
    #: matches its receipt.
    twin: Mapping[str, Any] | None = None
    #: Record of what the part went through on a robot (``part_life_used.json``), and
    #: ``intact`` when it still matches its hash.
    life: Mapping[str, Any] | None = None
    #: Last review of this very report: ``approved``, the ``role`` of the reviewer, and
    #: ``intact``. Of a ledger that was changed only the last is known.
    review: Mapping[str, Any] | None = None
    #: Project path of each file above, by its name here, and the SHA-256 it states.
    files: Mapping[str, tuple[str, str]] = field(default_factory=dict)

    def path(self, name: str) -> str | None:
        found = self.files.get(name)
        return None if found is None else found[0]


def build_credibility_table(known: Known) -> dict[str, Any]:
    """The table: statements, what backs each of them for every factor, and what is missing."""
    claims = _claims(known)
    ids = tuple(c["id"] for c in claims)
    evidence = [
        *_about_the_code(known, ids),
        *_about_the_mesh(known, ids),
        *_about_the_solves(known, ids),
        *_about_the_use(known, ids),
        *_about_the_model(known, ids),
        *_about_tests(known, ids),
        *_about_the_life(known),
    ]
    factors = []
    for f in FACTORS:
        about = [e for e in evidence if e.factor == f.id]
        found = [e.document() for e in about]
        usual = (f.next, f.capability)
        text, capability = next((e.then for e in about if e.then), usual)
        status = {c: combined(found, c).value for c in ids}
        done = all(s == Status.SHOWN for s in status.values())
        factors.append(
            {
                "id": f.id,
                "name": f.name,
                "group": f.group,
                "asks": f.asks,
                "status": status,
                "evidence": found,
                "next": None if done else {"text": text, "capability": capability},
            }
        )
    return {
        "schema": CREDIBILITY_TABLE_SCHEMA,
        "standard": STANDARD,
        "claims": claims,
        "factors": factors,
        "reading": _reading(claims, factors),
        "files": [
            {"path": path, "sha256": sha} for path, sha in sorted(known.files.values())
        ],
        "scope": SCOPE,
    }


def combined(evidence: Sequence[Mapping[str, Any]], claim: str) -> Status:
    """What several pieces of evidence say together about one factor of one statement."""
    found = {Status(e["status"]) for e in evidence if claim in e["claims"]}
    found.discard(Status.NONE)
    if not found:
        return Status.NONE
    if Status.AGAINST in found:
        return Status.AGAINST
    return Status.SHOWN if found == {Status.SHOWN} else Status.PARTLY


def table_errors(table: Mapping[str, Any], *, tested: bool) -> tuple[str, ...]:
    """Why a saved table cannot be right. ``tested``: a test of the part is on record."""
    if table.get("schema") != CREDIBILITY_TABLE_SCHEMA:
        return (f"unexpected credibility table schema {table.get('schema')!r}",)
    errors = []
    try:
        claims = [str(c["id"]) for c in table["claims"]]
        rows = list(table["factors"])
        # What a page made from it reads beside the statuses.
        _ = [table[k] for k in ("standard", "reading", "scope", "files")]
        _ = [c[k] for c in table["claims"] for k in ("text", "result")]
        _ = [r[k] for r in rows for k in ("name", "group", "asks")]
        _ = [e["text"] for r in rows for e in r["evidence"]]
        _ = [r["next"]["text"] for r in rows if r["next"] is not None]
        if [r["id"] for r in rows] != [f.id for f in FACTORS]:
            errors.append("the credibility table does not list every factor once")
        for row in rows:
            for claim in claims:
                said = Status(row["status"][claim])
                if said is not combined(row["evidence"], claim):
                    errors.append(
                        f"{row['id']}: the status for {claim} does not follow from its "
                        "evidence"
                    )
                if said is Status.SHOWN and row["id"] in _TEST_FACTORS and not tested:
                    errors.append(
                        f"{row['id']} cannot be shown without a passed experimental "
                        "validation"
                    )
    except (KeyError, TypeError, ValueError) as exc:
        errors.append(f"malformed credibility table: {exc!r}")
    return tuple(errors)


# -- statements ------------------------------------------------------------------------------


def _claims(known: Known) -> list[dict[str, Any]]:
    check = known.check
    need = check["requirement"]
    held_out = len(check["scenarios"]) > 1
    also = (
        f", also when the load is {_percent(need['overload_factor'] - 1.0)} larger or "
        f"turned by {need['direction_shift_deg']:g}°"
        if held_out
        else ""
    )
    cycles = need.get("load_cycles")
    often = f" for {cycles['planned_cycles']:,.0f} load cycles" if cycles else ""
    factor = _safety_factor(check)
    claims = [
        {
            "id": CHECK,
            "text": (
                f"The part keeps a safety factor of {need['safety_factor_target']:g} on its "
                f"peak stress{often}{also}."
            ),
            "result": check["verdict"],
            "found": None if factor is None else f"safety factor {factor:.2f}",
        }
    ]
    if known.bands is not None:
        widest = max(known.bands["quantities"].values())
        claims.append(
            {
                "id": ANSWERS,
                "text": (
                    f"Quick answers for other loads are within {_percent(widest)} of the "
                    f"solver for at least {known.bands['coverage']:.0%} of the loads."
                ),
                "result": (known.band_checks or {}).get("status", "NOT_CHECKED"),
                "found": None,
            }
        )
    if known.life is not None:
        claims.append(_life_claim(known.life))
    return claims


def _life_claim(record: Mapping[str, Any]) -> dict[str, Any]:
    if not record["intact"]:
        text = "How much of its life the part has used on the robot cannot be said."
        return {"id": LIFE, "text": text, "result": "UNPROVEN", "found": None}
    life = record["life"]
    return {
        "id": LIFE,
        "text": (
            f"After {life['hours']:.3g} h on the robot the part has probably used no more "
            f"than {_share_of_life(life['used_range'][1])} of its life."
        ),
        "result": str(life["state"]).upper(),
        "found": f"most likely {_share_of_life(life['used'])}",
    }


def _safety_factor(check: Mapping[str, Any]) -> float | None:
    if not check["scenarios"]:
        return None
    found = check["scenarios"][0].get("safety_factor")
    return None if found is None else float(found)


# -- evidence --------------------------------------------------------------------------------


def _about_the_code(known: Known, ids: tuple[str, ...]) -> list[Evidence]:
    check = known.path("check")
    found = [
        Evidence(
            "software_quality_assurance",
            ids,
            Status.PARTLY,
            f"FormaMech {known.version} made this table, and every report carries a hash "
            "that shows a later change.",
            check,
        )
    ]
    if known.ledger_intact is not None:
        found.append(
            Evidence(
                "software_quality_assurance",
                ids,
                Status.SHOWN if known.ledger_intact else Status.AGAINST,
                "The ledger of this project lists every call, and its hash chain is intact."
                if known.ledger_intact
                else "The hash chain of the project's ledger is broken: an entry was changed "
                "or removed.",
                then=None
                if known.ledger_intact
                else (
                    "Find out which entry was changed.",
                    "governance.verify_session_ledger",
                ),
            )
        )
    bound = known.check.get("tier1_25")
    if bound and bound["passed_tolerance"]:
        width = float(bound["bound"]["relative_half_width"])
        close = width <= _CLOSE_ENERGY
        found.append(
            Evidence(
                "numerical_code_verification",
                ids,
                Status.PARTLY if close else Status.NONE,
                "A second computation, from stresses in balance, encloses the strain energy "
                f"of the solve to ± {_percent(width)}"
                + (
                    ". It checks the elastic solver on this part, and only its energy."
                    if close
                    else ", which is too wide to check the solver with."
                ),
                check,
            )
        )
    return found


def _about_the_mesh(known: Known, ids: tuple[str, ...]) -> list[Evidence]:
    study, source = known.check["peak_stress"], known.path("check")
    meshes = study["on_meshes"]
    weak = [
        c
        for c in known.check["sharp_corners"]
        if c["radius_mm"] > known.check["requirement"]["corner_radius_mm"]
    ]
    found = []
    if study["status"] == "NOT_CHECKED" or len(meshes) < 2:
        text = "The peak stress is that of one mesh. It was not followed on finer ones."
        found.append(
            Evidence("discretization_error", (CHECK,), Status.NONE, text, source)
        )
    else:
        change = _percent(abs(study["change"]))
        holds = study["status"] == "HOLDS"
        found.append(
            Evidence(
                "discretization_error",
                (CHECK,),
                Status.SHOWN if holds else Status.AGAINST,
                f"The peak stress was followed over {len(meshes)} meshes and changed by "
                f"{change} on the last one"
                + (
                    f", less than the {_percent(study['holds_within'])} asked for."
                    if holds
                    else ". It was still changing."
                ),
                source,
            )
        )
    for corner in weak[:1]:
        found.append(
            Evidence(
                "discretization_error",
                ids,
                Status.AGAINST,
                f"The inner corner between {' and '.join(corner['faces'])} is drawn without "
                "a radius. The stress there has no highest value on any mesh.",
                source,
                (
                    "Draw the radius of the real part, or state the smallest one it has "
                    "(corner_radius_mm), and check again.",
                    "certify.check_part_3d",
                ),
            )
        )
    if ANSWERS in ids:
        more = (
            None
            if len(meshes) < 2
            else meshes[-1]["stress_mpa"] / max(meshes[0]["stress_mpa"], 1.0e-300) - 1.0
        )
        fine = more is not None and abs(more) <= study["holds_within"]
        text = (
            "Whether that is fine enough was not checked."
            if more is None
            else f"The check found a peak {_percent(abs(more))} "
            f"{'higher' if more >= 0.0 else 'lower'} on its finest mesh."
        )
        found.append(
            Evidence(
                "discretization_error",
                (ANSWERS,),
                Status.NONE
                if more is None
                else (Status.SHOWN if fine else Status.AGAINST),
                f"Quick answers are for the mesh of the part. {text}",
                source,
                None
                if fine or more is None
                else (
                    "Mesh the part finer, then teach the solver and measure the bands "
                    "again. Until then use quick answers to compare loads, not for the "
                    "peak stress itself.",
                    None,
                ),
            )
        )
    return found


def _about_the_solves(known: Known, ids: tuple[str, ...]) -> list[Evidence]:
    solves = known.check["scenarios"]
    failed = [s["name"] for s in solves if not s["converged"]]
    found = []
    if solves:
        many = f"The solves of all {len(solves)} loads converged."
        found.append(
            Evidence(
                "numerical_solver_error",
                (CHECK,),
                Status.AGAINST if failed else Status.SHOWN,
                f"No solution was found for {' and '.join(failed)}."
                if failed
                else (many if len(solves) > 1 else "The solve converged."),
                known.path("check"),
            )
        )
    if known.bands is not None:
        found.extend(_about_the_bands(known, known.bands))
    return found


def _about_the_bands(known: Known, bands: Mapping[str, Any]) -> list[Evidence]:
    """Quick answers stand in for the solver, so their bands are an error of the solution."""

    def said(
        status: Status,
        text: str,
        source: str | None,
        then: tuple[str, str | None] | None = None,
    ) -> Evidence:
        return Evidence(
            "numerical_solver_error", (ANSWERS,), status, text, source, then
        )

    checks = known.band_checks or {"status": "NOT_CHECKED"}
    # Measured, and looked at again since: that is as good as it gets for a computation.
    again = checks["status"] in ("NOTHING_AGAINST", "CONFIRMED")
    found = [
        said(
            Status.SHOWN if again else Status.PARTLY,
            f"The error bands were measured on {bands['test_loads']} loads that the model "
            f"had not seen, with {bands['confidence']:.0%} confidence.",
            known.path("bands"),
        )
    ]
    if checks["status"] != "NOT_CHECKED":
        solved, out = (sum(checks[k].values()) for k in ("checked", "outside"))
        text = (
            f"Since then {solved} more {'load was' if solved == 1 else 'loads were'} "
            f"solved, and {out or 'none'} of the answers {'were' if out > 1 else 'was'} "
            "outside of a band."
        )
        found.append(
            said(Status.SHOWN, text, known.path("checks"))
            if again
            else said(
                Status.AGAINST,
                f"{text} The bands no longer hold.",
                known.path("checks"),
                (
                    "Measure the bands again, with another seed and twice the test loads.",
                    "surrogate.calibrate_part_3d",
                ),
            )
        )
    if known.band_checks_changed:
        found.append(
            said(
                Status.AGAINST,
                "The counts of the later checks are not the ones that the ledger recorded "
                "last.",
                known.path("checks"),
            )
        )
    return found


def _about_the_use(known: Known, ids: tuple[str, ...]) -> list[Evidence]:
    tests = known.check["tier0"]
    wrong = [
        k
        for k, v in tests.items()
        if isinstance(v, Mapping) and v.get("ok", v.get("passed")) is not True
    ]
    found = [
        Evidence(
            "use_error",
            ids,
            Status.AGAINST if wrong else Status.PARTLY,
            f"Not every check before the solve was passed: {', '.join(wrong)}."
            if wrong
            else "The software checked the mesh, the supports and the solution for mistakes "
            "that show in the numbers. It cannot tell whether the brief is right.",
            known.path("check"),
        )
    ]
    if known.review is not None and not known.review["intact"]:
        found.append(
            Evidence(
                "use_error",
                (CHECK,),
                Status.AGAINST,
                "The ledger of the sign-offs was changed, so no review in it counts.",
                known.path("review"),
            )
        )
    elif known.review is not None:
        role = str(known.review["role"]).replace("_", " ").lower()
        yes = bool(known.review["approved"])
        review = Evidence(
            "use_error",
            (CHECK,),
            Status.SHOWN if yes else Status.AGAINST,
            f"A person ({role}) reviewed this report and "
            f"{'signed it off' if yes else 'turned it down'}.",
            known.path("review"),
        )
        if yes and not wrong:
            # What the software cannot tell, a person has looked at.
            found[0] = replace(found[0], claims=(CHECK,), status=Status.SHOWN)
            if ANSWERS in ids:
                found.append(
                    Evidence(
                        "use_error",
                        (ANSWERS,),
                        Status.PARTLY,
                        "The review was about the check, not about the quick answers.",
                        known.path("review"),
                    )
                )
        found.append(review)
    return found


def _about_the_model(known: Known, ids: tuple[str, ...]) -> list[Evidence]:
    check, source = known.check, known.path("check")
    need, factor = check["requirement"], _safety_factor(check)
    found = []
    if factor is not None:
        used = _percent(1.0 / max(factor, 1.0e-300))
        found.append(
            Evidence(
                "model_form",
                ids,
                Status.PARTLY,
                "The model is an elastic solid, without yielding, damage or creep. The peak "
                f"stress is {used} of the one that the brief allows"
                + (
                    "."
                    if factor >= 1.0
                    else ", where a real part may behave differently."
                ),
                source,
            )
        )
    if any(a["kind"] != "sharp_corner" for a in check["peak_stress"]["set_aside"]):
        found.append(
            Evidence(
                "model_form",
                (CHECK,),
                Status.PARTLY,
                "Stress at the edge of a support or a load is left out, because the model "
                "has no highest value there.",
                source,
            )
        )
    others = check["scenarios"][1:]
    if others:
        lowest = min(
            (s["safety_factor"] for s in others if s.get("safety_factor") is not None),
            default=None,
        )
        found.append(
            Evidence(
                "model_inputs",
                (CHECK,),
                Status.PARTLY,
                f"The load was varied by {_percent(need['overload_factor'] - 1.0)} and "
                f"{need['direction_shift_deg']:g}°"
                + (
                    ""
                    if lowest is None
                    else f", with a safety factor of {lowest:.2f} at the least"
                )
                + ". Stiffness, strength and dimensions were taken as given.",
                source,
            )
        )
    if known.bands is not None:
        of = known.bands["family"]
        turned = f" and turned by up to {of['turn_deg']:g}°" if of["turn_deg"] else ""
        found.append(
            Evidence(
                "model_inputs",
                (ANSWERS,),
                Status.PARTLY,
                f"The bands cover loads from {of['load_from']:g} to {of['load_to']:g} times "
                f"those that were taught{turned}. The material was taken as given.",
                known.path("bands"),
            )
        )
    return found


def _about_tests(known: Known, ids: tuple[str, ...]) -> list[Evidence]:
    twin, source = known.twin, known.path("twin")
    if twin is None:
        return []
    cases = twin["known_load_cases"]
    unusable = None
    if not twin["intact"]:
        unusable = (
            "The calibration of the sensor twin was changed after it was made, so it does "
            "not count."
        )
    # Earlier calibrations do not say whether their readings were measured.
    elif not cases or any(c.get("simulated", True) for c in cases):
        unusable = (
            "The sensor twin was not calibrated on readings that are known to be measured. "
            "Simulated ones say nothing about a real part."
        )
    if unusable is not None:
        return [Evidence("output_comparison", ids, Status.NONE, unusable, source)]
    scale = float(twin["response_scale"])
    off = float(twin["model_error_fraction_without_scale"])
    factor = _safety_factor(known.check)
    target = float(known.check["requirement"]["safety_factor_target"])
    # A part that is strained more than its model has that much less in reserve.
    short = factor is not None and factor >= target > factor / max(scale, 1.0e-300)
    share = _largest_test_load(cases, known.check)
    reach = (
        "How large the test loads were next to the brief is not known."
        if share is None
        else f"The largest test load was {share:.0%} of the load of the brief."
    )
    tests, readings = int(twin["tests"]), int(twin["readings"])

    def said(factor_id: str, text: str, status: Status = Status.PARTLY) -> Evidence:
        return Evidence(factor_id, ids, status, text, source)

    return [
        said(
            "test_samples",
            f"{readings} readings from {tests} test{'' if tests == 1 else 's'} of a part "
            "with sensors were given as measured.",
        ),
        said(
            "test_conditions",
            f"{len(cases)} known load{'' if len(cases) == 1 else 's'}. {reach}",
        ),
        said(
            "equivalency_of_input_parameters",
            "The supports and loads of the test were computed on this part's mesh. The "
            "dimensions and the material of the tested part were not measured.",
        ),
        said(
            "output_comparison",
            f"The part reads {scale:.3f} times what the model says, and the model is off by "
            f"{_percent(off)} of a reading before any correction."
            + (
                " With that much more strain the safety factor would miss its target."
                if short
                else ""
            ),
            Status.AGAINST if short else Status.PARTLY,
        ),
        said(
            "relevance_of_the_quantities_of_interest",
            "Sensors measure strain or displacement where they sit. The decision rests on "
            "the highest stress in the part, which none of them measures.",
        ),
        said("relevance_of_the_validation_activities", reach),
    ]


def _about_the_life(known: Known) -> list[Evidence]:
    """What the record of the part's logs rests on."""
    record, source = known.life, known.path("life")
    if record is None:
        return []

    def said(
        factor: str,
        status: Status,
        text: str,
        then: tuple[str, str | None] | None = None,
    ) -> Evidence:
        return Evidence(factor, (LIFE,), status, text, source, then)

    if not record["intact"]:
        text = "The record of the logs was changed by hand, so its sum does not count."
        then = ("Put the saved record back, or count the logs again.", _COUNT_LOGS)
        return [said("use_error", Status.AGAINST, text, then)]
    runs = record["entries"]
    measured = sum(e["log"]["source"] == "measured" for e in runs)
    jump = max((float(e["stress_jump_rel"]) for e in runs), default=0.0)
    law = record["judged_by"]["fatigue_material"]["source"]
    from_logs = (
        f"{measured} of {len(runs)} logs {'is' if measured == 1 else 'are'} of the real "
        "robot, the others are simulated runs."
        if 0 < measured < len(runs)
        else "All logs are of the real robot."
        if measured
        else "All logs are simulated runs. What the real robot does to the part is not in it."
    )
    found = [
        said(
            "discretization_error",
            Status.PARTLY,
            "The stress over the runs is that of one mesh. The elements that meet where it "
            f"peaks differ by up to {_percent(jump)}.",
        ),
        said(
            "numerical_solver_error",
            Status.SHOWN,
            "The stress is put together from linear solves with one factorisation, which "
            "stop with an error when there is no solution.",
        ),
        said(
            "model_form",
            Status.PARTLY,
            "The damage of every load cycle is added up (Miner) until a crack starts. Cracks "
            "from flaws, corrosion, heat and wear are not in it.",
        ),
        said("model_inputs", Status.PARTLY, f"The S-N curve is from: {law}."),
        said(
            "model_inputs",
            Status.PARTLY,
            from_logs,
            None if measured else ("Count a log of the real robot.", _COUNT_LOGS),
        ),
    ]
    if known.review is not None and known.review["intact"]:
        text = "The review was about the check, not about the life on the robot."
        found.append(said("use_error", Status.PARTLY, text))
    return found


def _largest_test_load(
    cases: Sequence[Mapping[str, Any]], check: Mapping[str, Any]
) -> float | None:
    """The largest total force of a test over the one of the brief."""
    brief = math.hypot(*map(float, check["part"]["net_force_n"]))
    totals = []
    for case in cases:
        forces = [load.get("force_n") for load in case["loads"]]
        if not forces or any(f is None for f in forces):
            return None
        totals.append(
            math.hypot(*(math.fsum(map(float, xs)) for xs in zip(*forces, strict=True)))
        )
    return max(totals) / brief if brief > 0.0 and totals else None


# -- in words --------------------------------------------------------------------------------


def _reading(
    claims: Sequence[Mapping[str, Any]], factors: Sequence[Mapping[str, Any]]
) -> str:
    of = [Status(f["status"][CHECK]) for f in factors]
    shown, partly, against, none = (of.count(s) for s in Status)
    said = [
        f"For the part check {shown} of {len(of)} factors are answered and {partly} in "
        "part."
    ]
    if against:
        names = [
            f["name"].lower() for f in factors if f["status"][CHECK] == Status.AGAINST
        ]
        said.append(f"The evidence speaks against it in: {', '.join(names)}.")
    if none:
        said.append(f"{none} have no evidence yet.")
    tested = any(
        f["status"][CHECK] != Status.NONE for f in factors if f["id"] in _TEST_FACTORS
    )
    if not tested:
        said.append(
            "No test of a real part is in this project, so nothing here says how close the "
            "model comes to it."
        )
    others = {
        ANSWERS: "For the quick answers it speaks against them in",
        LIFE: "For the life on the robot it speaks against it in",
    }
    for claim in claims[1:]:
        worst = [
            f["name"].lower()
            for f in factors
            if f["status"][claim["id"]] == Status.AGAINST
        ]
        if worst:
            said.append(f"{others[claim['id']]}: {', '.join(worst)}.")
    return " ".join(said)


def _share_of_life(share: float) -> str:
    return "0.01 %" if share < 1.0e-4 else _percent(share)


def _percent(share: float) -> str:
    percent = 100.0 * share
    return f"{percent:.0f} %" if percent >= 10.0 else f"{percent:.2g} %"


__all__ = (
    "ANSWERS",
    "CHECK",
    "CREDIBILITY_TABLE_SCHEMA",
    "FACTORS",
    "IN_WORDS",
    "LIFE",
    "STANDARD",
    "Evidence",
    "Factor",
    "Known",
    "Status",
    "build_credibility_table",
    "combined",
    "table_errors",
)
