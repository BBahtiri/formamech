"""Which way of answering many loads of the part is the cheapest that is accurate enough.

The ways are solving each load, solving it from a prediction, interpolating between solved
loads and a reduced-order model. ``surrogate.choose_method_3d`` measures the two models on
the part's own mesh where that can pay off, picks one, and keeps it where
``surrogate.predict_part_3d`` finds it. For shape changes of a parametric template it
compares the neural operator with FEM instead. The rule is
:mod:`piginot.verification.method_choice`.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import time
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Final

from piginot.harness.contracts import CapabilityDomain, CapabilitySpec, CostClass
from piginot.harness.domains.banded_answers import clear_unreadable_checks, percent
from piginot.harness.domains.part_answers import (
    CHOICE_FILE,
    PART_LIMITS,
    face_areas,
    kept_answers,
    load_range,
)
from piginot.harness.domains.part_inputs import PART_MATERIAL_PROPERTIES
from piginot.harness.domains.part_learning import (
    TIME_SHARE,
    in_words,
    own_part,
    progress_folder,
    taught_model,
)
from piginot.harness.registry import CapabilityRegistry
from piginot.harness.session import HarnessContext
from piginot.verification.method_choice import (
    MethodCandidate,
    MethodChoice,
    choose_method,
    worth_measuring,
)

if TYPE_CHECKING:
    from piginot.fem.backend_3d import FemRequest3D
    from piginot.fem.part_family_3d import PartFamily
    from piginot.serving.part_answers_3d import PartAnswers3D
    from piginot.serving.part_model_3d import PartModel3D
    from piginot.training.part_model_3d import MethodTrial
    from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace

CHOOSE_METHOD: Final = "surrogate.choose_method_3d"
CHOICE_SCHEMA: Final = "formamech.method-choice-3d-v1"

#: Each method by name, and how it reads after "For 500 loads, ".
_DO: Final[Mapping[str, str]] = {
    "fem": "solve each with FEM",
    "accelerated_fem": "solve each with FEM, starting from a prediction",
    "interpolation": "interpolate between solved loads",
    "reduced_order_model": "use the reduced-order model",
    "neural_operator": "use the neural operator",
}
_MODELS: Final = ("interpolation", "reduced_order_model")
_NAMES: Final[Mapping[str, str]] = {
    "interpolation": "interpolation",
    "reduced_order_model": "the reduced-order model",
}
_FAMILY_ARGS: Final = ("load_from", "load_to", "turn_deg", "shift")
_NO_NEURAL_OPERATOR: Final = (
    "FormaMech's neural operator learns the shapes of a template part, not other loads "
    "on your mesh. For shape changes, give a parametric bundle (bundle_dir)"
)
_ONLY_LOADS: Final = "it is measured for other loads, not for other shapes"
_TIME_LIMIT: Final = (
    "The times are those of this computer, for one call at a time. Another computer takes "
    "other times, and may rank the methods differently."
)


# -- the question ----------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, slots=True, eq=False)
class _Question:
    """A call about other loads, read from the project and its arguments."""

    ws: Workbench3DWorkspace
    own: FemRequest3D
    #: The part under the loads that the range of loads is built around.
    base: FemRequest3D
    family: PartFamily
    taught: PartModel3D | None
    #: A model measured earlier that is within what is asked, if there is one.
    kept: PartAnswers3D | None
    #: The bands that are there now, accurate enough or not.
    bands_sha256: str | None
    expected_loads: int
    tolerance: float
    coverage: float
    confidence: float
    share_of_part: float
    train: int
    tests: int
    seed: int
    warnings: list[str]

    @property
    def share_of_solve(self) -> float:
        """What a solve from the taught prediction takes, as a share of a plain one."""
        times = (
            None if self.taught is None else self.taught.training.get("on_part_mesh")
        )
        if not times or not times.get("cold_seconds"):
            return 1.0
        return float(
            min(max(times["trained_seconds"] / times["cold_seconds"], 0.05), 1.0)
        )


def _question(ctx: HarnessContext, args: Mapping[str, Any]) -> _Question:
    from piginot.bounds.conformal import fewest_cases
    from piginot.fem.part_family_3d import PartFamily, PartMembers
    from piginot.serving.part_model_3d import OtherPartError
    from piginot.training.part_model_3d import recommended_solves

    ws, own, _ = own_part(ctx, args)
    warnings: list[str] = []
    taught = taught_model(ctx, ws, {})
    base, family = own, PartFamily()
    if taught is not None:
        try:
            base = taught.with_taught_loads(own)
        except OtherPartError as exc:
            warnings.append(f"What the solver was taught is not used: {exc}.")
            taught = None
        else:
            family = PartFamily(**taught.training["family"])
    given = {k: float(args[k]) for k in _FAMILY_ARGS if k in args}
    family = dataclasses.replace(family, **given, proportions=0.0)

    tolerance = float(args.get("tolerance", 0.05))
    coverage = float(args.get("coverage", 0.9))
    confidence = float(args.get("confidence", 0.95))
    answers, _, why_not = kept_answers(ctx, ws, own)
    kept = None
    if (
        answers is not None
        and not why_not
        and answers.bands.widest <= tolerance
        and answers.bands.coverage >= coverage
        and answers.bands.confidence >= confidence
        # A range that is asked for has to be the one that was measured.
        and all(getattr(answers.bands.family, k) == v for k, v in given.items())
    ):
        kept = answers
    return _Question(
        ws=ws,
        own=own,
        base=base,
        family=family,
        taught=taught,
        kept=kept,
        bands_sha256=None if answers is None else answers.bands.sha256,
        expected_loads=int(args.get("expected_loads", 100)),
        tolerance=tolerance,
        coverage=coverage,
        confidence=confidence,
        share_of_part=float(args.get("share_of_part", 0.95)),
        train=int(
            args.get(
                "train_loads", recommended_solves(PartMembers(base, family).numbers)
            )
        ),
        tests=int(args.get("test_loads", fewest_cases(1.0 - coverage, confidence))),
        seed=int(args.get("seed", 0)),
        warnings=warnings,
    )


def _solves_to_measure(ctx: HarnessContext, q: _Question) -> int:
    """What measuring still takes, less what an earlier call with the same question kept."""
    from piginot.training.part_model_3d import method_solves_kept

    return (
        q.train
        + q.tests
        - method_solves_kept(
            q.base,
            family=q.family,
            train=q.train,
            tests=q.tests,
            seed=q.seed,
            taught=q.taught,
            store_root=progress_folder(ctx),
        )
    )


def _measures(ctx: HarnessContext, q: _Question) -> bool:
    return q.kept is None and worth_measuring(
        q.expected_loads,
        solves_to_measure=_solves_to_measure(ctx, q),
        solve_share=q.share_of_solve,
    )


def _solve_seconds(q: _Question) -> tuple[float | None, float | None]:
    """What a solve of the part takes, plain and from a prediction, as far as it is known."""
    from piginot.harness.domains.part_learning import latest_solve

    model = q.taught if q.kept is None else q.kept.model
    times = None if model is None else model.training.get("on_part_mesh")
    if times and times.get("cold_seconds"):
        return float(times["cold_seconds"]), float(times["trained_seconds"])
    last = latest_solve(q.ws)
    if last is None or last["mesh_id"] != q.own.mesh.mesh_id:
        return None, None
    seconds = float(last["seconds"])
    if last["from_undeformed_part"]:
        return seconds, None if model is None else seconds * q.share_of_solve
    return None, seconds


# -- the answer ------------------------------------------------------------------------------


def _rows(
    choice: MethodChoice,
    solves: Mapping[str, int | None],
    *,
    timed: bool = True,
    learned: Mapping[str, float] | None = None,
) -> list[dict[str, Any]]:
    """The rows of a choice, with the solves that all the loads take.

    ``learned`` is how far each model was off on the loads it learned from.
    """
    out = []
    for row in choice.rows:
        row = {
            **row,
            "chosen": row["method"] == choice.chosen,
            "solves_for_all_loads": solves.get(row["method"]),
            "error_on_training_loads": (learned or {}).get(row["method"]),
        }
        if not timed:
            row["seconds_per_load"] = row["total_seconds"] = None
        out.append(row)
    return out


def _row_of(rows: list[dict[str, Any]], method: str) -> dict[str, Any]:
    return next(r for r in rows if r["method"] == method)


def _about(seconds: float) -> str:
    return "under 1 s" if seconds < 1.0 else in_words(seconds)


def _meaning(
    rows: list[dict[str, Any]],
    *,
    baseline: str,
    loads: int,
    tolerance: float,
    solves: int,
    break_even: float | None,
    measuring: int,
    coverage: float,
    confidence: float,
) -> str:
    """The choice and why, in words."""
    best = next(r for r in rows if r["chosen"])
    without = _row_of(rows, baseline)
    many = f"{loads} load" + ("" if loads == 1 else "s")
    said = [f"For {many}, {_DO[best['method']]}."]
    if best["band"] is not None:
        took = ""
        # Below a second there is nothing to tell apart.
        if best["total_seconds"] is not None and (without["total_seconds"] or 0) >= 1:
            took = (
                f", and all of them take about {_about(best['total_seconds'])} "
                f"instead of {_about(without['total_seconds'])}"
            )
        said.append(
            f"Its answers are within ±{percent(best['band'])} of the solver's for at "
            f"least {percent(coverage)} of loads ({percent(confidence)} confidence)"
            f"{took}."
        )
        if solves:
            paid = ""
            if break_even is not None:
                paid = (
                    f", which pays off after {math.ceil(break_even)} loads"
                    if break_even <= loads
                    else f", more than these loads save: it pays off after "
                    f"{math.ceil(break_even)}"
                )
            said.append(f"Measuring it took {solves} solves{paid}.")
        return " ".join(said)
    tried = [r for r in rows if r["method"] in _MODELS and r["band"] is not None]
    if any(r["admissible"] for r in tried):
        said.append(
            "A model is within the tolerance, but answers no faster than that on this part."
        )
    elif tried:
        closest = min(tried, key=lambda r: float(r["band"]))
        said.append(
            f"No model came within ±{percent(tolerance)} of the solver: tested on new "
            f"loads, {_NAMES[closest['method']]} was off by up to "
            f"{percent(closest['band'])}."
        )
    elif measuring:
        said.append(
            f"Measuring a model takes {measuring} solves, more than these loads "
            "would cost."
        )
    return " ".join(said)


def _keep(
    ctx: HarnessContext, ws: Workbench3DWorkspace, doc: dict[str, Any]
) -> dict[str, Any]:
    """Write the choice into the project, where quick answers look for it."""
    ws.part_answers_dir.mkdir(parents=True, exist_ok=True)
    text = json.dumps(doc, indent=2, sort_keys=True, allow_nan=False)
    path = ws.part_answers_dir / CHOICE_FILE
    path.write_text(text + "\n", encoding="utf-8")
    ctx.record_artifact(path)
    ctx.set_receipt(hashlib.sha256(text.encode()).hexdigest())
    return doc


def _choice_of_loads(
    ctx: HarnessContext,
    q: _Question,
    choice: MethodChoice,
    rows: list[dict[str, Any]],
    *,
    solves: int,
    seconds: float,
    measuring: int,
    bands_sha256: str | None,
) -> dict[str, Any]:
    # What the loads would be answered with, had nothing been measured.
    baseline = "fem" if q.taught is None else "accelerated_fem"
    ctx.state_kv["last_3d_workspace"] = ctx.relative_path(q.ws.root)
    return _keep(
        ctx,
        q.ws,
        {
            "schema": CHOICE_SCHEMA,
            "question": "other_loads",
            "workspace_dir": ctx.relative_path(q.ws.root),
            "expected_loads": q.expected_loads,
            "tolerance": q.tolerance,
            "coverage": q.coverage,
            "confidence": q.confidence,
            "chosen": choice.chosen,
            "methods": rows,
            "solves": solves,
            "measurement_seconds": seconds,
            "break_even_loads": choice.break_even_loads,
            "bands_sha256": bands_sha256,
            "compared_with": baseline,
            "meaning": _meaning(
                rows,
                baseline=baseline,
                loads=q.expected_loads,
                tolerance=q.tolerance,
                solves=solves,
                break_even=choice.break_even_loads,
                measuring=measuring,
                coverage=q.coverage,
                confidence=q.confidence,
            ),
            "warnings": q.warnings,
            "limits": [*PART_LIMITS, _TIME_LIMIT],
        },
    )


def _answer_seconds(
    answers: PartAnswers3D, request: FemRequest3D, tolerance: float
) -> float:
    """What one answer takes among many: the median of a few, after one that sets up."""
    answers.answer(request, tolerance=tolerance)
    took = []
    for _ in range(5):
        began = time.perf_counter()
        answers.answer(request, tolerance=tolerance)
        took.append(time.perf_counter() - began)
    return sorted(took)[len(took) // 2]


def _without_measuring(ctx: HarnessContext, q: _Question) -> dict[str, Any]:
    """A choice from what is known: a model measured earlier, or the solver."""
    plain, warm = _solve_seconds(q)
    timed = plain is not None or warm is not None
    plain_s = plain if plain is not None else (warm or 1.0) / q.share_of_solve
    warm_s = warm if warm is not None else plain_s * q.share_of_solve
    measuring = 0 if q.kept is not None else _solves_to_measure(ctx, q)
    solves: dict[str, int | None] = {
        "fem": q.expected_loads,
        "accelerated_fem": q.expected_loads,
    }
    has_model = q.taught is not None or q.kept is not None
    candidates = [
        MethodCandidate("fem", plain_s),
        MethodCandidate(
            "accelerated_fem",
            warm_s,
            unavailable=""
            if has_model
            else "there is no model to predict from yet. Teach the solver your part",
        ),
    ]
    kept_name = None
    if q.kept is not None:
        kept_name = str(q.kept.model.training.get("method", "reduced_order_model"))
    for name in _MODELS:
        if q.kept is not None and name == kept_name:
            candidates.append(
                MethodCandidate(
                    name,
                    _answer_seconds(q.kept, q.own, q.tolerance),
                    band=q.kept.bands.widest,
                    fallback_rate=1.0 / (q.kept.bands.test_loads + 1),
                )
            )
            solves[name] = math.ceil(q.expected_loads / (q.kept.bands.test_loads + 1))
        else:
            why = (
                "it was not measured: the model that was measured already is within "
                "the tolerance"
                if q.kept is not None
                else f"measuring it takes {measuring} solves, more than your "
                f"{q.expected_loads} loads would cost"
            )
            candidates.append(MethodCandidate(name, unavailable=why))
    candidates.append(
        MethodCandidate("neural_operator", unavailable=_NO_NEURAL_OPERATOR)
    )
    choice = choose_method(
        candidates,
        tolerance=q.tolerance,
        expected_loads=q.expected_loads,
        fallback_seconds=warm_s,
    )
    return _choice_of_loads(
        ctx,
        q,
        choice,
        _rows(choice, solves, timed=timed),
        solves=0,
        seconds=0.0,
        measuring=measuring,
        bands_sha256=q.bands_sha256,
    )


def _measure(ctx: HarnessContext, q: _Question) -> dict[str, Any]:
    """Solve loads, try both models on them, pick and keep one."""
    from piginot.training.parametric_3d_progress import TrainingControl
    from piginot.training.part_model_3d import measure_methods

    deadline = time.monotonic() + TIME_SHARE * ctx.harness.seconds_per_call
    needed = _solves_to_measure(ctx, q)
    ctx.check_dofs(len(q.base.mesh.nodes) * 3)
    ctx.check_mesh_3d(q.base.mesh)
    ctx.require_fem_solves(needed)
    trial = measure_methods(
        q.base,
        family=q.family,
        train=q.train,
        tests=q.tests,
        tolerance=q.tolerance,
        coverage=q.coverage,
        confidence=q.confidence,
        share_of_part=q.share_of_part,
        seed=q.seed,
        taught=q.taught,
        control=TrainingControl(
            deadline=deadline,
            charge_solve=ctx.consume_fem_solves,
            store_root=progress_folder(ctx),
        ),
    )
    fallback = 1.0 / (q.tests + 1)
    picked = trial.picked
    candidates = [
        MethodCandidate("fem", trial.solve_seconds),
        MethodCandidate("accelerated_fem", trial.warm_seconds),
        *(
            MethodCandidate(
                name,
                trial.answer_seconds,
                band=trial.bands.widest,
                fallback_rate=fallback,
            )
            if name == picked
            else MethodCandidate(name, unavailable=_why_not_picked(trial, name))
            for name in _MODELS
        ),
        MethodCandidate("neural_operator", unavailable=_NO_NEURAL_OPERATOR),
    ]
    choice = choose_method(
        candidates,
        tolerance=q.tolerance,
        expected_loads=q.expected_loads,
        fallback_seconds=trial.warm_seconds,
        measurement_seconds=trial.seconds,
        baseline_seconds=trial.solve_seconds
        if q.taught is None
        else trial.warm_seconds,
    )
    solves: dict[str, int | None] = {
        "fem": q.expected_loads,
        "accelerated_fem": q.expected_loads,
        picked: math.ceil(q.expected_loads * fallback),
    }
    # Kept even where it is too far off: a wider tolerance may still take it.
    bands_sha256 = _keep_model(ctx, q, trial)
    return _choice_of_loads(
        ctx,
        q,
        choice,
        _rows(choice, solves, learned=trial.development),
        # All of them, also those of an earlier call that ran out of time.
        solves=q.train + q.tests,
        seconds=trial.seconds,
        measuring=needed,
        bands_sha256=bands_sha256,
    )


def _why_not_picked(trial: MethodTrial, name: str) -> str:
    mine, other = trial.development[name], trial.development[trial.picked]
    picked = _NAMES[trial.picked]
    said = (
        f"on the loads used to pick a model it was off by up to {percent(mine)}, "
        f"{picked} by {percent(other)}"
    )
    if mine < other:
        said += ", which answers faster"
    return said + ". Only the picked one is tested on new loads"


def _keep_model(ctx: HarnessContext, q: _Question, trial: MethodTrial) -> str:
    """Keep the picked model and its bands as quick answers read them. Their hash."""
    import numpy as np

    from piginot.fem.part_family_3d import PartMembers
    from piginot.serving.part_answers_3d import PartAnswers3D

    name, bands = trial.picked, trial.bands
    model = trial.models[name]
    answers = PartAnswers3D(model, bands, q.own)
    training = {
        "family": q.family.document(),
        "method": name,
        "solves": q.train,
        "seed": q.seed,
        "nodes": len(q.base.mesh.nodes),
        "material_model": q.base.material.model,
        "expected_error": float(np.median(model.regression.left_one_out())),
        "on_part_mesh": {
            "cold_seconds": trial.solve_seconds,
            "trained_seconds": trial.warm_seconds,
        },
        "calibration": {
            "train_solves": q.train,
            "test_solves": q.tests,
            "seed": q.seed,
            "seconds": trial.seconds,
            "gaps": [dict(g) for g in trial.gaps],
        },
        "range": load_range(
            face_areas(q.ws), PartMembers(q.own, bands.family), answers
        ),
    }
    if q.taught is not None:
        training["taught_sha256"] = q.taught.sha256
    model = dataclasses.replace(model, training=training)
    folder = q.ws.part_answers_dir
    for path in (*model.save(folder), bands.save(folder)):
        ctx.record_artifact(path)
    clear_unreadable_checks(folder)
    return bands.sha256


# -- shapes of a template part ---------------------------------------------------------------


def _choose_for_shapes(ctx: HarnessContext, args: Mapping[str, Any]) -> dict[str, Any]:
    """The neural operator of a bundle against FEM, for other shapes of its template."""
    from piginot.training.parametric_3d_bands import read_error_bands
    from piginot.training.parametric_3d_engine import (
        load_parametric_3d_bundle,
        predict_parametric_3d,
    )

    folder = ctx.resolve_path(str(args["bundle_dir"]))
    bundle = load_parametric_3d_bundle(folder)
    measured, why = read_error_bands(folder, bundle_hash=bundle.bundle_hash)
    if measured is None:
        raise FileNotFoundError(
            f"{why}. Measure how far the neural operator is from FEM first: "
            "surrogate.calibrate_bands_3d"
        )
    loads = int(args.get("expected_loads", 100))
    tolerance = float(args.get("tolerance", 0.05))
    fields = measured["field_bands"]
    band = max(
        float(fields[k]["fraction_of_peak"])
        for k in ("von_mises_mpa", "displacement_mm")
    )
    refused = int(measured["refused_design_count"])
    fallback = refused / (refused + int(measured["design_count"]))
    ctx.consume_fem_solves(1)
    middle = bundle.spec.nominal_parameters()
    # The first answer also pays for starting up, which no design after it does. Timed, it
    # would count against the operator for every design.
    predict_parametric_3d(
        bundle, middle, mode="fast", escalate=False, emit_receipt=False
    )
    fast = predict_parametric_3d(
        bundle, middle, mode="fast", escalate=False, emit_receipt=False
    )
    exact = predict_parametric_3d(bundle, middle, mode="exact", emit_receipt=False)
    if not (fast.accepted and exact.accepted):
        raise ValueError(
            "the template's own design cannot be answered: "
            f"{fast.reason if not fast.accepted else exact.reason}"
        )
    choice = choose_method(
        [
            MethodCandidate(
                "fem",
                unavailable="not timed: exact answers of a bundle start from the "
                "neural operator, which is the accelerated FEM row",
            ),
            MethodCandidate("accelerated_fem", exact.wall_time_s),
            MethodCandidate("interpolation", unavailable=_ONLY_LOADS),
            MethodCandidate("reduced_order_model", unavailable=_ONLY_LOADS),
            MethodCandidate(
                "neural_operator",
                fast.wall_time_s,
                band=band,
                fallback_rate=fallback,
            ),
        ],
        tolerance=tolerance,
        expected_loads=loads,
        fallback_seconds=exact.wall_time_s,
    )
    rows = _rows(
        choice,
        {"accelerated_fem": loads, "neural_operator": math.ceil(loads * fallback)},
    )
    best = _row_of(rows, choice.chosen)
    many = f"{loads} design" + ("" if loads == 1 else "s")
    said = [f"For {many}, {_DO[choice.chosen]}."]
    if choice.chosen == "neural_operator":
        said.append(
            f"Its fields are within ±{percent(band)} of the peak that FEM gives for "
            f"{percent(float(measured['nominal_coverage']))} of designs, and all of them "
            f"take about {_about(best['total_seconds'])} instead of "
            f"{_about(loads * exact.wall_time_s)}."
        )
    else:
        said.append(
            f"The neural operator is off by up to {percent(band)} of the peak, more than "
            f"the ±{percent(tolerance)} asked for. Train it on more designs, or allow "
            "more."
        )
    doc = {
        "schema": CHOICE_SCHEMA,
        "question": "other_shapes",
        "bundle_dir": ctx.relative_path(folder),
        "expected_loads": loads,
        "tolerance": tolerance,
        "coverage": float(measured["nominal_coverage"]),
        "confidence": None,
        "chosen": choice.chosen,
        "methods": rows,
        "solves": 1,
        "measurement_seconds": exact.wall_time_s,
        "break_even_loads": None,
        "bands_sha256": measured["bands_sha256"],
        "meaning": " ".join(said),
        "warnings": [],
        "limits": [measured["scope"], _TIME_LIMIT],
    }
    ctx.set_receipt(
        hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()
    )
    return doc


# -- the capability --------------------------------------------------------------------------


def run_method_choice(
    ctx: HarnessContext, args: Mapping[str, Any]
) -> Mapping[str, Any]:
    """What ``surrogate.choose_method_3d`` does, also for a revision of a part."""
    if args.get("bundle_dir"):
        return _choose_for_shapes(ctx, args)
    q = _question(ctx, args)
    return _measure(ctx, q) if _measures(ctx, q) else _without_measuring(ctx, q)


def _solves_ahead(ctx: HarnessContext, args: Mapping[str, Any]) -> int:
    if args.get("bundle_dir"):
        return 1
    q = _question(ctx, args)
    return _solves_to_measure(ctx, q) if _measures(ctx, q) else 0


def _plan(ctx: HarnessContext, args: Mapping[str, Any]) -> dict[str, Any]:
    if args.get("bundle_dir"):
        return {"measures": False, "question": "other_shapes", "solves": 1}
    q = _question(ctx, args)
    measures = _measures(ctx, q)
    solves = _solves_to_measure(ctx, q) if measures else 0
    plain, warm = _solve_seconds(q)
    return {
        "question": "other_loads",
        "measures": measures,
        "solves": solves,
        "train_loads": q.train,
        "test_loads": q.tests,
        "expected_loads": q.expected_loads,
        "model_already_measured": q.kept is not None,
        "estimated_seconds": None if plain is None else solves * (warm or plain),
        "warnings": q.warnings,
    }


def register_method_choice(reg: CapabilityRegistry) -> None:
    share = {"type": "number", "exclusiveMinimum": 0.0, "exclusiveMaximum": 1.0}
    reg.register(
        CapabilitySpec(
            name=CHOOSE_METHOD,
            domain=CapabilityDomain.SURROGATE,
            summary=(
                "Pick the cheapest way to answer many loads of your part within your "
                "tolerance: FEM, warm-started FEM, interpolation or a reduced-order model."
            ),
            description=(
                "Say how many other loads you expect to ask about and how far an answer "
                "may be from the solver. With enough loads for it to pay off, the call "
                "solves loads on the part's own mesh, picks interpolation or a "
                "reduced-order model from how far each is off on those it learned from, "
                "and only then solves new loads to measure the error band of the pick. "
                "surrogate.predict_part_3d then answers with it, at the tolerance of "
                "this call. With few loads, or when the model is not accurate enough, "
                "it says to solve them. A model measured earlier that is within "
                "the tolerance is taken without a solve. With bundle_dir it compares the "
                "neural operator of a parametric bundle with FEM for other shapes, from "
                "the bands of surrogate.calibrate_bands_3d. A call that would pass the "
                "time limit stops with TRAINING_STOPPED_AT_TIME_LIMIT and keeps its "
                "solves."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "workspace_dir": {"type": "string"},
                    "expected_loads": {
                        "type": "integer",
                        "title": "How many other loads you expect to ask about",
                        "minimum": 1,
                        "maximum": 10_000_000,
                        "default": 100,
                    },
                    "tolerance": {
                        **share,
                        "title": "How far an answer may be from the solver (share)",
                        "default": 0.05,
                        "description": "0.05 is 5 % of the value.",
                    },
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
                    },
                    "load_from": {
                        "type": "number",
                        "title": "Smallest load, as a multiple of the part's own",
                        "exclusiveMinimum": 0.0,
                        "maximum": 10.0,
                        "description": "Default: as taught, else 0.2.",
                    },
                    "load_to": {
                        "type": "number",
                        "title": "Largest load, as a multiple of the part's own",
                        "exclusiveMinimum": 0.0,
                        "maximum": 100.0,
                        "description": "Default: as taught, else 1.5.",
                    },
                    "turn_deg": {
                        "type": "number",
                        "title": "The loads turn by up to (°)",
                        "minimum": 0.0,
                        "maximum": 45.0,
                        "description": "Default: as taught, else 15.",
                    },
                    "shift": {
                        "type": "number",
                        "title": "Loads differ from each other by up to this share",
                        "minimum": 0.0,
                        "maximum": 0.9,
                        "description": "Default: as taught, else 0.25.",
                    },
                    "train_loads": {
                        "type": "integer",
                        "title": "Solves the models learn from",
                        "minimum": 8,
                        "maximum": 1000,
                        "description": "Default: 16, or 5 for each thing that varies.",
                    },
                    "test_loads": {
                        "type": "integer",
                        "title": "New loads the picked model is tested on",
                        "minimum": 5,
                        "maximum": 500,
                        "description": (
                            "Default: the fewest that give a band, 29 for 90 % of "
                            "loads with 95 % confidence."
                        ),
                    },
                    "bundle_dir": {
                        "type": "string",
                        "title": "Parametric bundle, for other shapes instead of loads",
                    },
                    **PART_MATERIAL_PROPERTIES,
                    "seed": {"type": "integer", "minimum": 0, "default": 0},
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.TRAINING_JOB,
            fem_solve_estimate=_solves_ahead,
            dry_run_details=_plan,
            epistemic_scope=(
                "Agreement with the exact solve on the same mesh, for loads like those "
                "the models were tested on. Times are measured on this computer. Not an "
                "experimental validation."
            ),
            tags=("surrogate", "3d", "conformal", "bands", "part", "method", "cost"),
        ),
        run_method_choice,
    )


__all__ = (
    "CHOICE_SCHEMA",
    "CHOOSE_METHOD",
    "register_method_choice",
    "run_method_choice",
)
