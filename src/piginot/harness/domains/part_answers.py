"""What a load does to the project's part, from what the solver was taught about it.

Two steps. ``surrogate.calibrate_part_3d`` measures how far the model's answers are from the
solver, on the part's own mesh, and keeps the error bands. ``surrogate.predict_part_3d``
answers loads with them, in a fraction of a second each, and gives every load the bands do
not hold for to the solver. The gate itself is :mod:`piginot.serving.part_answers_3d`.
"""

from __future__ import annotations

import dataclasses
import json
import time
import zipfile
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from piginot.harness.artifacts import ArtifactKind
from piginot.harness.contracts import CapabilityDomain, CapabilitySpec, CostClass
from piginot.harness.domains.banded_answers import (
    clear_unreadable_checks,
    estimates,
    later_checks,
    percent,
    trust_receipt,
)
from piginot.harness.domains.part_inputs import (
    PART_MATERIAL_PROPERTIES,
    save_nodal_fields,
)
from piginot.harness.domains.part_learning import (
    TEACH_SOLVER,
    TIME_SHARE,
    in_words,
    own_part,
    progress_folder,
    taught_model,
)
from piginot.harness.registry import CapabilityRegistry
from piginot.harness.session import HarnessContext

if TYPE_CHECKING:
    from piginot.bounds.rechecks import BandChecks
    from piginot.fem.backend_3d import FemRequest3D
    from piginot.fem.loaded_part_3d import DisplacedState
    from piginot.fem.part_family_3d import PartMembers
    from piginot.serving.part_answers_3d import PartAnswer, PartAnswers3D
    from piginot.serving.part_model_3d import PartModel3D
    from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace

CALIBRATE_PART: Final = "surrogate.calibrate_part_3d"
PREDICT_PART: Final = "surrogate.predict_part_3d"
CALIBRATION_SCHEMA: Final = "formamech.part-answers-calibration-3d-v1"
ANSWERS_SCHEMA: Final = "formamech.part-answers-3d-v1"

#: Resolved argument that tells the ledger which bands a call was answered with.
ANSWERS_SHA256: Final = "part_answers_sha256"

_TOLERANCE: Final = 0.05
#: What surrogate.choose_method_3d writes beside the bands.
CHOICE_FILE: Final = "method_choice.json"
_MOST_LOADS: Final = 200
#: The largest load is found to this share of itself.
_LOAD_STEPS: Final = 24
_ANSWERS_FILE: Final = "answered_loads.json"
_FIELDS_FILE: Final = "answered_load.npz"

#: What to do when later solves show that the bands promise too much.
MEASURE_AGAIN: Final = f"Measure them again with {CALIBRATE_PART}, with another seed and twice the test_loads."

PART_LIMITS: Final = (
    "The band compares the answer with an exact solve on the same mesh. It says nothing "
    "about the mesh, the material model or a test in the lab.",
    "The coverage holds for loads drawn evenly from what was learned, one quantity at a "
    "time. At the corners of that range the answers are less good than in its middle.",
    "One part, with its supports and the faces its loads act on. For anything else the "
    "solver is asked.",
)


# -- how good the answers are ----------------------------------------------------------------


@dataclasses.dataclass(frozen=True, slots=True, eq=False)
class _Trial:
    """A calibration, read from the project and its arguments."""

    ws: Workbench3DWorkspace
    model: PartModel3D
    #: The part under its own loads, and under those the model was taught.
    own: FemRequest3D
    base: FemRequest3D
    coverage: float
    confidence: float
    share_of_part: float
    closer: int
    tests: int
    seed: int


def _trial(ctx: HarnessContext, args: Mapping[str, Any]) -> _Trial:
    from piginot.training.part_model_3d import solves_to_calibrate

    ws, own, _ = own_part(ctx, args)
    model = taught_model(ctx, ws, {})
    if model is None:
        raise FileNotFoundError(
            "the solver has not been taught this part yet, so there are no answers to "
            f"check. Run {TEACH_SOLVER} first"
        )
    coverage = float(args.get("coverage", 0.9))
    confidence = float(args.get("confidence", 0.95))
    base = model.with_taught_loads(own)
    closer, tests = solves_to_calibrate(
        model, base, coverage=coverage, confidence=confidence
    )
    return _Trial(
        ws=ws,
        model=model,
        own=own,
        base=base,
        coverage=coverage,
        confidence=confidence,
        share_of_part=float(args.get("share_of_part", 0.95)),
        closer=closer,
        tests=int(args.get("test_loads", tests)),
        seed=int(args.get("seed", 0)),
    )


def _kept(ctx: HarnessContext, trial: _Trial) -> int:
    """Solves that an earlier call with the same arguments has already spent."""
    from piginot.training.part_model_3d import calibration_solves_kept

    return calibration_solves_kept(
        trial.model,
        trial.base,
        closer=trial.closer,
        tests=trial.tests,
        seed=trial.seed,
        store_root=progress_folder(ctx),
    )


def _solves_to_go(ctx: HarnessContext, args: Mapping[str, Any]) -> int:
    trial = _trial(ctx, args)
    return trial.closer + trial.tests - _kept(ctx, trial)


def _plan_trial(ctx: HarnessContext, args: Mapping[str, Any]) -> dict[str, Any]:
    """What a dry run says: what it will solve, and how long that takes."""
    trial = _trial(ctx, args)
    kept = _kept(ctx, trial)
    one = trial.model.training["on_part_mesh"]["trained_seconds"]
    return {
        "closer_solves": trial.closer,
        "test_solves": trial.tests,
        "solves_kept": kept,
        "part_mesh_nodes": len(trial.base.mesh.nodes),
        "coverage": trial.coverage,
        "confidence": trial.confidence,
        "estimated_seconds": one * (trial.closer + trial.tests - kept),
    }


def _calibrate(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
    from piginot.fem.part_family_3d import PartMembers
    from piginot.serving.part_answers_3d import PartAnswers3D
    from piginot.training.parametric_3d_progress import TrainingControl
    from piginot.training.part_model_3d import calibrate_part_model

    deadline = time.monotonic() + TIME_SHARE * ctx.harness.seconds_per_call
    trial = _trial(ctx, args)
    ctx.check_dofs(len(trial.base.mesh.nodes) * 3)
    ctx.check_mesh_3d(trial.base.mesh)
    ctx.require_fem_solves(trial.closer + trial.tests - _kept(ctx, trial))
    model, bands, report = calibrate_part_model(
        trial.model,
        trial.base,
        coverage=trial.coverage,
        confidence=trial.confidence,
        share_of_part=trial.share_of_part,
        closer=trial.closer,
        tests=trial.tests,
        seed=trial.seed,
        control=TrainingControl(
            deadline=deadline,
            charge_solve=ctx.consume_fem_solves,
            store_root=progress_folder(ctx),
        ),
    )
    answers = PartAnswers3D(model, bands, trial.own)
    room = load_range(
        face_areas(trial.ws), PartMembers(trial.own, bands.family), answers
    )
    model = dataclasses.replace(
        model,
        training={
            **model.training,
            "taught_sha256": trial.model.sha256,
            "calibration": report,
            "range": room,
        },
    )
    folder = trial.ws.part_answers_dir
    for path in (*model.save(folder), bands.save(folder)):
        ctx.record_artifact(path)
    clear_unreadable_checks(folder)
    ctx.state_kv["last_3d_workspace"] = ctx.relative_path(trial.ws.root)
    ctx.set_receipt(bands.sha256)
    stress = max(
        bands.quantities["peak_von_mises_mpa"],
        bands.quantities["quadrature_peak_von_mises_mpa"],
    )
    warnings = []
    if bands.widest > _TOLERANCE:
        warnings.append(
            f"The widest band, ±{percent(bands.widest)}, is wider than the "
            f"±{percent(_TOLERANCE)} that {PREDICT_PART} accepts unless told otherwise, "
            "so it will ask the solver. Teach the solver with more solves (solves) or a "
            "narrower range, and check it again."
        )
    return {
        "schema": CALIBRATION_SCHEMA,
        "workspace_dir": ctx.relative_path(trial.ws.root),
        "meaning": (
            f"On {bands.test_loads} loads that the model had not seen, its peak stress was "
            f"within {percent(stress)} of the solver's and its largest displacement "
            f"within {percent(bands.quantities['max_displacement_mm'])}. That holds for "
            f"at least {bands.coverage:.0%} of the loads in its range, with "
            f"{bands.confidence:.0%} confidence."
        ),
        "warnings": warnings,
        "limits": list(PART_LIMITS),
        "bands": bands.document(),
        "report": report,
        "range": room,
        "seconds_in_words": in_words(report["seconds"]),
    }


# -- answers ---------------------------------------------------------------------------------


def kept_answers(
    ctx: HarnessContext, ws: Workbench3DWorkspace, own: FemRequest3D
) -> tuple[PartAnswers3D | None, BandChecks | None, str]:
    """The model with its bands and their later checks, and why it must not answer.

    The reason is empty when it may. Without a model to ask, the first two are ``None``.
    """
    from piginot.serving.part_answers_3d import AnswerBands, PartAnswers3D
    from piginot.serving.part_model_3d import PartModel3D

    try:
        bands = AnswerBands.load(ws.part_answers_dir)
        model = None if bands is None else PartModel3D.load(ws.part_answers_dir)
        if bands is None or model is None:
            why = "how far quick answers are from the solver has not been measured for "
            return None, None, f"{why}this part"
        answers = PartAnswers3D(model, bands, own)
    except (ValueError, KeyError, TypeError, OSError, zipfile.BadZipFile) as exc:
        return None, None, f"what is kept for quick answers cannot be used: {exc}"
    ctx.record_resolved_argument(ANSWERS_SHA256, bands.sha256)
    if answers.changed is not None:
        return None, None, answers.changed
    return answers, *later_checks(ctx, ws.part_answers_dir, bands.sha256)


def method_of(answers: PartAnswers3D) -> str:
    """By which of the two ways the kept model answers."""
    return str(answers.model.training.get("method", "reduced_order_model"))


def chosen_tolerance(ws: Workbench3DWorkspace, bands_sha256: str | None) -> float:
    """The tolerance that the method was chosen for, while these are still its bands."""
    try:
        kept = json.loads((ws.part_answers_dir / CHOICE_FILE).read_text("utf-8"))
        tolerance = float(kept["tolerance"])
        if kept["bands_sha256"] == bands_sha256 and 0.0 < tolerance <= 1.0:
            return tolerance
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return _TOLERANCE


@dataclasses.dataclass(slots=True, eq=False)
class _Load:
    """One load that is asked about."""

    name: str
    asked: Mapping[str, Any]
    request: FemRequest3D
    answer: PartAnswer | None = None
    #: Why the model is not trusted with it.
    doubts: tuple[str, ...] = ()


def asked_loads(
    ws: Workbench3DWorkspace, members: PartMembers, asked: Sequence[Mapping[str, Any]]
) -> list[_Load]:
    from piginot.ui.workbench_3d.brief_3d import FaceRole, derive_tractions_mpa

    signs = _signs(members)
    loads = []
    for i, one in enumerate(asked):
        name = str(one.get("name") or f"load {i + 1}")
        forces = {
            str(tag): tuple(float(v) for v in force)
            for tag, force in dict(one.get("forces_n", {})).items()
        }
        tilts = one.get("tilt_deg", (0.0, 0.0))
        if signs and any(float(t) for t in tilts[len(signs) :]):
            raise ValueError(
                "a pin only turns around its hole: give one tilt, as range.tilts lists it, "
                "and 0 for the other"
            )
        request = members.loaded(
            name,
            size=float(one.get("scale", 1.0)),
            tilt_deg=[s * float(t) for s, t in zip(signs, tilts, strict=False)],
            face_factors={
                str(tag): float(v)
                for tag, v in dict(one.get("face_scales", {})).items()
            },
            tractions_mpa=derive_tractions_mpa(
                ws,
                [
                    FaceRole(face_tag=tag, role="loaded", force_n=force)  # type: ignore[arg-type]
                    for tag, force in forces.items()
                ],
            ),
        )
        loads.append(_Load(name, one, request))
    return loads


def _signs(members: PartMembers) -> list[float]:
    """So that a positive tilt goes towards a positive axis where there is one."""
    return [1.0 if t[int(np.argmax(np.abs(t)))] > 0.0 else -1.0 for t in members.tilts]


def load_range(
    areas: Mapping[str, float], members: PartMembers, answers: PartAnswers3D | None
) -> dict[str, Any]:
    """What can be asked: how large the loads may be, and where they may tilt."""
    scale, turn_deg = (None, None) if answers is None else _room(members, answers)
    family = None if answers is None else answers.bands.family
    return {
        "scale": scale,
        "tilts": [
            {
                "towards": [round(float(v), 6) + 0.0 for v in sign * tilt],
                "up_to_deg": turn_deg,
            }
            for sign, tilt in zip(_signs(members), members.tilts, strict=True)
        ],
        "share": None if family is None else family.shift,
        "forces_n": forces_of(areas, members.loaded("own")),
    }


def _room(
    members: PartMembers, answers: PartAnswers3D
) -> tuple[list[float] | None, float | None]:
    """How far the part's loads can grow, shrink and tilt within what was learned."""
    from piginot.fem.part_family_3d import NotOfTheFamilyError

    family = answers.bands.family
    try:
        place = answers.members.place_of(members.loaded("own"))
    except NotOfTheFamilyError:
        return None, None
    size = family.load_from + float(place[0]) * (family.load_to - family.load_from)
    turned = 0.0
    if len(members.tilts) and family.turn_deg > 0.0:
        turns = place[1 : 1 + len(members.tilts)]
        turned = family.turn_deg * float(np.linalg.norm(2.0 * turns - 1.0))
    return (
        [family.load_from / size, family.load_to / size],
        max(family.turn_deg - turned, 0.0),
    )


def face_areas(ws: Workbench3DWorkspace) -> dict[str, float]:
    preview = ws.load_preview() or {}
    return {
        str(g["face_tag"]): float(g["area_mm2"]) for g in preview.get("face_groups", ())
    }


def forces_of(
    areas: Mapping[str, float], request: FemRequest3D
) -> dict[str, list[float]]:
    return {
        tag: [round(areas.get(tag, 0.0) * float(v), 9) + 0.0 for v in bc.traction_mpa]
        for bc in request.traction_bcs
        for tag in bc.face_tags
    }


def _requirement(ws: Workbench3DWorkspace) -> dict[str, float] | None:
    from piginot.ui.workbench_3d.brief_3d import load_design_brief

    loaded = load_design_brief(ws)
    if loaded is None:
        return None
    brief = loaded[0]
    return {
        # For all load cycles of the brief, as in the part check.
        "allowable_von_mises_mpa": brief.requirement({}).limit_mpa,
        "safety_factor": float(brief.safety_factor_target),
    }


def _finer_mesh_note(ctx: HarnessContext, ws: Workbench3DWorkspace) -> str | None:
    """What the last part check says about the stress on finer meshes than the part's own.

    The answers, and the solves behind them, are on the mesh of the part.
    """
    path = ws.root / "certification_3d" / "part_check.json"
    if not path.is_file():
        return None
    ctx.record_input(path, ArtifactKind.PART_CHECK)
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
        study, of = report["peak_stress"], report["part"]["mesh_id"]
        stress = [float(m["stress_mpa"]) for m in study["on_meshes"]]
        smallest = float(report["requirement"]["corner_radius_mm"])
        weak = [c for c in report["sharp_corners"] if c["radius_mm"] > smallest]
    except (ValueError, KeyError, TypeError):
        return None  # a check from before the peak was followed, or not a check
    if of != (ws.load_preview() or {}).get("geometry_id") or len(stress) < 2:
        return None
    if weak:
        return (
            f"The inner corner between {' and '.join(weak[0]['faces'])} is drawn without a "
            "radius, and the last part check could not tell whether it carries the load. "
            "The stress there depends on the mesh, and so do these safety factors."
        )
    more = stress[-1] / max(stress[0], 1.0e-300) - 1.0
    if more < 0.02:
        return None
    return (
        f"In the last part check the peak stress came out {percent(more)} higher on finer "
        "meshes than on the mesh of these answers. Expect about the same here, and safety "
        "factors that much lower."
    )


def _estimates(state: DisplacedState, bands: Mapping[str, float]) -> dict[str, Any]:
    from piginot.serving.part_answers_3d import QUANTITIES, quantities_of

    return estimates(quantities_of(state), QUANTITIES, bands)


def _safety(
    estimates: Mapping[str, Any], requirement: Mapping[str, float] | None
) -> dict[str, float] | None:
    """From the larger of the two peaks, as in the part check."""
    if requirement is None:
        return None
    allowed = requirement["allowable_von_mises_mpa"]

    def factor(end: str) -> float:
        peak = max(
            estimates[k][end]
            for k in ("peak_von_mises_mpa", "quadrature_peak_von_mises_mpa")
        )
        return allowed / max(peak, 1.0e-300)

    return {
        "value": factor("value"),
        "lower": factor("upper"),
        "upper": factor("lower"),
    }


def _predict(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
    deadline = time.monotonic() + TIME_SHARE * ctx.harness.seconds_per_call
    call = _Call.of(ctx, args)
    ctx.check_dofs(len(call.own.mesh.nodes) * 3)
    for load in call.loads:
        call.judge(load)
    doubtful = [x for x in call.loads if x.doubts]
    if call.mode != "fast":
        ctx.require_fem_solves(len(doubtful) + int(call.wants_largest))
    entries = []
    fields: str | None = None
    for i, load in enumerate(call.loads):
        entry, state = call.settle(ctx, load, deadline)
        entries.append(entry)
        if i == 0 and state is not None:
            fields = save_nodal_fields(
                ctx,
                call.ws,
                _FIELDS_FILE,
                np.asarray(state.displacement_mm),
                np.asarray(state.nodal_von_mises_mpa),
            )
    largest = call.largest_load(ctx, deadline) if call.wants_largest else None
    by = [e["answered_by"] for e in entries]
    counts = {
        "from_model": by.count("model"),
        "solved": by.count("solver"),
        "unanswered": by.count("nobody"),
    }
    bands = None if call.answers is None else call.answers.bands.document()
    result = {
        "schema": ANSWERS_SCHEMA,
        "workspace_dir": ctx.relative_path(call.ws.root),
        "mode": call.mode,
        "tolerance": call.tolerance,
        "method": None if call.answers is None else method_of(call.answers),
        "requirement": call.requirement,
        "range": load_range(call.areas, call.members, call.answers),
        "bands": bands,
        "band_checks": None if call.checks is None else call.checks.summary(),
        "why_no_bands": call.why_not or None,
        "loads": entries,
        "counts": counts,
        "largest_load": largest,
        "fields_npz": fields,
        "meaning": _meaning(entries, counts, largest),
        "warnings": call.warnings,
        "limits": list(PART_LIMITS) if counts["from_model"] else [],
    }
    call.ws.results_dir.mkdir(parents=True, exist_ok=True)
    kept = call.ws.results_dir / _ANSWERS_FILE
    text = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)
    kept.write_text(text + "\n", encoding="utf-8")
    ctx.record_artifact(kept)
    ctx.state_kv["last_3d_workspace"] = ctx.relative_path(call.ws.root)
    ctx.set_receipt(entries[0]["trust_receipt"]["receipt_sha256"])
    return result


@dataclasses.dataclass(slots=True, eq=False)
class _Call:
    """One question about the part, with everything it is answered from."""

    ws: Workbench3DWorkspace
    own: FemRequest3D
    answers: PartAnswers3D | None
    #: What later solves say about the bands, if any were made.
    checks: BandChecks | None
    why_not: str
    #: Where the solves of this call start from.
    start: PartModel3D | None
    warnings: list[str]
    areas: dict[str, float]
    members: PartMembers
    loads: list[_Load]
    requirement: dict[str, float] | None
    mode: str
    tolerance: float
    wants_largest: bool

    @classmethod
    def of(cls, ctx: HarnessContext, args: Mapping[str, Any]) -> _Call:
        from piginot.fem.part_family_3d import PartFamily, PartMembers

        ws, own, _ = own_part(ctx, args)
        answers, checks, why_not = kept_answers(ctx, ws, own)
        if "tolerance" in args:
            tolerance = float(args["tolerance"])
        else:
            tolerance = chosen_tolerance(
                ws, None if answers is None else answers.bands.sha256
            )
            if tolerance != _TOLERANCE:
                ctx.record_resolved_argument("tolerance", tolerance)
        taught = taught_model(ctx, ws, {})
        warnings = []
        if answers is not None and why_not:
            answers = None
            warnings.append(f"Every load is solved, because {why_not}. {MEASURE_AGAIN}")
        elif answers is None and args.get("mode") != "exact":
            first = "" if taught is not None else f"{TEACH_SOLVER} and then "
            warnings.append(
                f"Run {first}{CALIBRATE_PART} to get answers for loads like these without "
                "a solve."
            )
        if answers is not None and taught is not None:
            if answers.model.training.get("taught_sha256") != taught.sha256:
                warnings.append(
                    "The solver was taught again after the error bands were measured. "
                    f"Run {CALIBRATE_PART} to answer from what it knows now."
                )
        # Loads are asked for as multiples of those the part has now. The answers tell
        # themselves how far that is from the loads that were learned.
        members = PartMembers(
            own, PartFamily() if answers is None else answers.bands.family
        )
        note = _finer_mesh_note(ctx, ws)
        if note is not None:
            warnings.append(note)
        requirement = _requirement(ws)
        wants_largest = bool(args.get("find_largest_load", False))
        if wants_largest and requirement is None:
            raise ValueError(
                "the largest load is the one that keeps the safety factor of the design "
                "brief, and this part has none. Set it with cad.set_design_brief_3d"
            )
        return cls(
            ws=ws,
            own=own,
            answers=answers,
            checks=checks,
            why_not=why_not,
            start=taught if answers is None else answers.model,
            warnings=warnings,
            areas=face_areas(ws),
            members=members,
            loads=asked_loads(ws, members, args.get("loads") or [{}]),
            requirement=requirement,
            mode=str(args.get("mode", "certified")),
            tolerance=tolerance,
            wants_largest=wants_largest,
        )

    def judge(self, load: _Load) -> None:
        if self.mode == "exact":
            load.doubts = ("an exact solve was asked for",)
        elif self.answers is None:
            load.doubts = (self.why_not,)
        else:
            load.answer = self.answers.answer(load.request, tolerance=self.tolerance)
            load.doubts = load.answer.doubts

    def settle(
        self, ctx: HarnessContext, load: _Load, deadline: float
    ) -> tuple[dict[str, Any], DisplacedState | None]:
        """The answer for one load, from the model, from the solver, or none."""
        entry: dict[str, Any] = {
            "name": load.name,
            "asked": {k: v for k, v in load.asked.items() if k != "name"},
            "forces_n": forces_of(self.areas, load.request),
            "answered_by": "nobody",
            "doubts": list(load.doubts),
            "quantities": None,
            "safety_factor": None,
        }
        state: DisplacedState | None = None
        solved: Mapping[str, Any] | None = None
        if not load.doubts and load.answer is not None and self.answers is not None:
            state = load.answer.state
            entry["answered_by"] = "model"
        elif self.mode != "fast":
            if time.monotonic() > deadline:
                entry["doubts"].append("the time for one call ran out before its solve")
            else:
                state, solved = self._solve(ctx, load.request)
                entry["solve"] = solved
                if state is None:
                    entry["doubts"].append(f"the solve did not end: {solved['reason']}")
                else:
                    entry["answered_by"] = "solver"
        if state is not None:
            by_model = entry["answered_by"] == "model" and self.answers is not None
            widths = self.answers.bands.quantities if by_model and self.answers else {}
            entry["quantities"] = _estimates(state, widths)
            entry["safety_factor"] = _safety(entry["quantities"], self.requirement)
        entry["trust_receipt"] = self._receipt(load, entry, solved)
        entry["verification_tier"] = entry["trust_receipt"]["verification_tier"]
        return entry, state

    def _solve(
        self, ctx: HarnessContext, request: FemRequest3D
    ) -> tuple[DisplacedState | None, dict[str, Any]]:
        return solved_load(ctx, request, self.start)

    def _receipt(
        self,
        load: _Load,
        entry: Mapping[str, Any],
        solved: Mapping[str, Any] | None,
    ) -> dict[str, Any]:
        by = entry["answered_by"]
        bands = None if self.answers is None else self.answers.bands
        state = None if load.answer is None else load.answer.state
        checks = () if load.answer is None else load.answer.checks
        return trust_receipt(
            by,
            mode=self.mode,
            model="part_model",
            model_sha256=None if bands is None else bands.model_sha256,
            mesh_id=self.own.mesh.mesh_id,
            request_hash=load.request.request_hash,
            admissibility=None
            if state is None
            else {
                "passed": all(c.passed for c in checks if c.name == "possible"),
                "min_det_f_3d": state.min_det_f,
                "out_of_balance": state.out_of_balance,
            },
            bands=None
            if bands is None or load.answer is None
            else {
                "coverage": bands.coverage,
                "share_of_part": bands.share_of_part,
                "confidence": bands.confidence,
                "test_loads": bands.test_loads,
                "bands_sha256": bands.sha256,
                "half_widths": dict(bands.quantities),
                "field_half_widths": dict(bands.fields),
            },
            checks=checks,
            solved=None
            if solved is None
            else {k: solved[k] for k in ("converged", "iterations", "result_hash")},
            doubts=entry["doubts"],
        )

    def largest_load(self, ctx: HarnessContext, deadline: float) -> dict[str, Any]:
        """How far the first load can grow until the part misses its safety factor."""
        assert self.requirement is not None
        target = self.requirement["safety_factor"]
        first = self.loads[0]
        if self.answers is None:
            return {"found": False, "reason": self.why_not}
        room, _ = _room(self.members, self.answers)
        if room is None:
            return {
                "found": False,
                "reason": "the loads of the part are of another kind than those learned",
            }
        asked = {k: v for k, v in first.asked.items() if k not in ("scale", "name")}
        if "forces_n" in asked:
            return {
                "found": False,
                "reason": "forces given one by one do not grow together. Use scale, "
                "tilt_deg and face_scales",
            }

        def trial(scale: float) -> _Load:
            load = asked_loads(
                self.ws,
                self.members,
                [{"name": "largest load", **asked, "scale": scale}],
            )[0]
            self.judge(load)
            return load

        def keeps(scale: float) -> bool | None:
            load = trial(scale)
            if load.answer is None or load.answer.state is None or self.answers is None:
                return None
            if load.doubts and any(
                not c.passed for c in load.answer.checks if c.name != "balance"
            ):
                return None
            factor = _safety(
                _estimates(load.answer.state, self.answers.bands.quantities),
                self.requirement,
            )
            return factor is not None and factor["lower"] >= target

        low, high = room
        at_low, at_high = keeps(low), keeps(high)
        if at_low is None or at_high is None:
            return {"found": False, "reason": "; ".join(trial(high).doubts)}
        if not at_low:
            return {
                "found": False,
                "reason": f"already the smallest load that was learned, {low:.3g} times "
                "the load of the part, misses the safety factor",
            }
        if not at_high:
            for _ in range(_LOAD_STEPS):
                middle = 0.5 * (low + high)
                low, high = (middle, high) if keeps(middle) else (low, middle)
                if high - low < 1.0e-3 * high:
                    break
        best = trial(high if at_high else low)
        if self.mode != "fast":
            # A limit that somebody will design to is worth one solve.
            best.doubts = ("the largest load is confirmed with a solve",)
        entry, _ = self.settle(ctx, best, deadline)
        factor = entry["safety_factor"]
        return {
            "found": True,
            "scale": high if at_high else low,
            "at_least": bool(at_high),
            "confirmed": entry["answered_by"] == "solver"
            and factor is not None
            and factor["value"] >= target,
            "load": entry,
        }


def solved_load(
    ctx: HarnessContext, request: FemRequest3D, start: PartModel3D | None
) -> tuple[DisplacedState | None, dict[str, Any]]:
    """The part under one load as the solver has it, or ``None`` when it finds none."""
    from piginot.fem.backend_3d import TorchFemBackend3D
    from piginot.fem.loaded_part_3d import LoadedPart3D
    from piginot.serving.trained_start_3d import TrainedStartSolver

    ctx.consume_fem_solves(1)
    plain = TorchFemBackend3D()
    solver = plain if start is None else TrainedStartSolver(plain, start)
    result = solver.solve(request)
    report = {
        "converged": bool(result.converged),
        "iterations": int(result.total_newton_iterations),
        "seconds": float(result.wall_time_s),
        "result_hash": result.result_hash,
        "reason": result.reason,
    }
    if not result.converged:
        return None, report
    return LoadedPart3D(request).state(np.asarray(result.nodal_displacement)), report


def _meaning(
    entries: Sequence[Mapping[str, Any]],
    counts: Mapping[str, int],
    largest: Mapping[str, Any] | None,
) -> str:
    said = []
    if len(entries) == 1:
        one = entries[0]
        if one["quantities"] is None:
            said.append(
                f"There is no answer for this load: {'; '.join(one['doubts'])}."
            )
        else:
            stress, moved = (
                one["quantities"][k]
                for k in ("peak_von_mises_mpa", "max_displacement_mm")
            )
            gap = (
                f" ± {stress['upper'] - stress['value']:.2g}"
                if one["answered_by"] == "model"
                else ""
            )
            said.append(
                f"Under this load the peak stress is {stress['value']:.4g}{gap} MPa and the "
                f"part moves {moved['value']:.4g} mm."
            )
            if one["answered_by"] == "solver":
                said.append(f"It was solved because {'; '.join(one['doubts'])}.")
    else:
        parts = [
            f"{counts['from_model']} answered by the model",
            f"{counts['solved']} solved",
        ]
        if counts["unanswered"]:
            parts.append(f"{counts['unanswered']} without an answer")
        said.append(f"{len(entries)} loads: {', '.join(parts)}.")
    if largest is not None:
        if largest["found"]:
            word = "at least " if largest["at_least"] else ""
            sure = (
                ", confirmed with a solve"
                if largest["confirmed"]
                else ", not confirmed with a solve"
            )
            said.append(
                f"The part keeps its safety factor up to {word}{largest['scale']:.3g} times "
                f"its load{sure}."
            )
        else:
            said.append(f"No largest load was found: {largest['reason']}.")
    return " ".join(said)


def _solves_ahead(ctx: HarnessContext, args: Mapping[str, Any]) -> int:
    if args.get("mode") == "fast":
        return 0
    return int(_plan_answers(ctx, args)["solves"])


def _plan_answers(ctx: HarnessContext, args: Mapping[str, Any]) -> dict[str, Any]:
    """What a dry run says: which loads the model answers, and why others need a solve."""
    call = _Call.of(ctx, args)
    for load in call.loads:
        call.judge(load)
    other = "nobody" if call.mode == "fast" else "solver"
    doubtful = sum(bool(x.doubts) for x in call.loads)
    return {
        "from_model": len(call.loads) - doubtful,
        "solves": 0 if call.mode == "fast" else doubtful + int(call.wants_largest),
        "loads": [
            {
                "name": x.name,
                "answered_by": other if x.doubts else "model",
                "doubts": list(x.doubts),
            }
            for x in call.loads
        ],
        "warnings": call.warnings,
    }


def register_part_answers(reg: CapabilityRegistry) -> None:
    share = {"type": "number", "exclusiveMinimum": 0.0, "exclusiveMaximum": 1.0}
    reg.register(
        CapabilitySpec(
            name=CALIBRATE_PART,
            domain=CapabilityDomain.SURROGATE,
            summary=(
                "Measure how far quick answers about your part are from the solver, so "
                "that loads can be answered without a solve."
            ),
            description=(
                "After surrogate.teach_solver_3d. Solves the part on its own mesh under "
                "loads that the model has not seen and compares its answers: peak stress, "
                "largest displacement and the fields. The largest gaps become error bands "
                "that hold for the stated share of loads with the stated confidence. From "
                "then on surrogate.predict_part_3d answers loads from the model within "
                "those bands. A call that would pass the time limit stops with "
                "TRAINING_STOPPED_AT_TIME_LIMIT and keeps its solves."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "workspace_dir": {"type": "string"},
                    "coverage": {
                        **share,
                        "title": "Share of loads the band holds for",
                        "minimum": 0.5,
                        "maximum": 0.99,
                        "default": 0.9,
                    },
                    "confidence": {
                        **share,
                        "title": "Confidence in that share",
                        "minimum": 0.5,
                        "maximum": 0.99,
                        "default": 0.95,
                    },
                    "share_of_part": {
                        "type": "number",
                        "title": "Share of the part a field band holds for",
                        "minimum": 0.5,
                        "maximum": 1.0,
                        "default": 0.95,
                        "description": (
                            "The rest are the few nodes with the largest gaps, mostly at "
                            "sharp corners and supports."
                        ),
                    },
                    "test_loads": {
                        "type": "integer",
                        "title": "Loads it is tested on",
                        "minimum": 5,
                        "maximum": 500,
                        "description": (
                            "Default: the fewest that give a band, 29 for 90 % of loads "
                            "with 95 % confidence. More make the band narrower."
                        ),
                    },
                    **PART_MATERIAL_PROPERTIES,
                    "seed": {"type": "integer", "minimum": 0, "default": 0},
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.TRAINING_JOB,
            fem_solve_estimate=_solves_to_go,
            dry_run_details=_plan_trial,
            epistemic_scope=(
                "Agreement with the exact solve on the same mesh, for loads like those it "
                "was tested on. Not an experimental validation."
            ),
            tags=("surrogate", "3d", "conformal", "bands", "part"),
        ),
        _calibrate,
    )
    reg.register(
        CapabilitySpec(
            name=PREDICT_PART,
            domain=CapabilityDomain.SURROGATE,
            summary=(
                "Peak stress, displacement and safety factor of your part under other "
                "loads, at once and with an error band, or solved where that is not safe."
            ),
            description=(
                "Answers up to 200 loads from the model of surrogate.teach_solver_3d with "
                "the error bands of surrogate.calibrate_part_3d. An answer counts only when "
                "the part, its material and its mesh are those of the calibration, the "
                "load is of the kind that was learned, the forces balance as well as in "
                "the test loads and the band is within tolerance. Every other load is "
                "solved with FEM (mode certified) or left open (mode fast), and doubts "
                "says why. find_largest_load grows the first load until the part misses "
                "the safety factor of its design brief and confirms that with one solve."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "workspace_dir": {"type": "string"},
                    "loads": {
                        "type": "array",
                        "title": "Loads to ask about",
                        "maxItems": _MOST_LOADS,
                        "description": "Without any, the load the solver was taught.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string"},
                                "scale": {
                                    "type": "number",
                                    "title": "Size, as a multiple of the part's own load",
                                    "exclusiveMinimum": 0.0,
                                },
                                "tilt_deg": {
                                    "type": "array",
                                    "title": "Tilt of the loads (°)",
                                    "minItems": 2,
                                    "maxItems": 2,
                                    "items": {
                                        "type": "number",
                                        "minimum": -90.0,
                                        "maximum": 90.0,
                                    },
                                    "description": (
                                        "Towards the two directions square to the largest "
                                        "load, which the result gives under range.tilts. "
                                        "With a pin load there is one: the second is 0."
                                    ),
                                },
                                "face_scales": {
                                    "type": "object",
                                    "description": (
                                        "Extra factor for the load on single faces, "
                                        "by face tag."
                                    ),
                                },
                                "forces_n": {
                                    "type": "object",
                                    "description": (
                                        "Force [x, y, z] in newton on single faces, by "
                                        "face tag, instead of the load there."
                                    ),
                                },
                            },
                            "additionalProperties": False,
                        },
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["fast", "certified", "exact"],
                        "default": "certified",
                        "description": (
                            "Fast never solves. Certified solves where the bands do not "
                            "hold. Exact solves every load."
                        ),
                    },
                    "tolerance": {
                        "type": "number",
                        "title": "Widest error band that is accepted (share of the value)",
                        "exclusiveMinimum": 0.0,
                        "maximum": 1.0,
                        "default": _TOLERANCE,
                    },
                    "find_largest_load": {
                        "type": "boolean",
                        "title": "Find the largest load that keeps the safety factor",
                        "default": False,
                    },
                    **PART_MATERIAL_PROPERTIES,
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.SURROGATE,
            fem_solve_estimate=_solves_ahead,
            dry_run_details=_plan_answers,
            epistemic_scope=(
                "From the model: within the stated band of an exact solve on the same "
                "mesh for the stated share of loads. Solved: an exact solve. Neither is an "
                "experimental validation."
            ),
            tags=("surrogate", "3d", "conformal", "loads", "what-if", "part"),
        ),
        _predict,
    )


__all__ = (
    "ANSWERS_SCHEMA",
    "CALIBRATE_PART",
    "CALIBRATION_SCHEMA",
    "PREDICT_PART",
    "register_part_answers",
)
