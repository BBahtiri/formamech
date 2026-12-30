"""Check a model built elsewhere against the solver, on load cases of the project's part.

``validate.prepare_model_test_3d`` writes load cases. The model answers them wherever it
runs. ``validate.check_outside_model_3d`` solves the same cases with the project's reference
solver and writes the evidence report. The comparison and the verdict are those of
:mod:`piginot.qualify.outside_model_3d`.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Final

import numpy as np
from numpy.typing import NDArray

from piginot.harness.contracts import CapabilityDomain, CapabilitySpec, CostClass
from piginot.harness.domains.part_inputs import (
    PART_MATERIAL_PROPERTIES,
    save_nodal_fields,
)
from piginot.harness.domains.part_learning import TIME_SHARE, own_part, progress_folder
from piginot.harness.domains.reference_solver import resolve_for_call
from piginot.harness.registry import CapabilityRegistry
from piginot.harness.session import HarnessContext
from piginot.reference_solvers import REFERENCE_SOLVER_IDS

if TYPE_CHECKING:
    from pathlib import Path

    from piginot.fem.backend_3d import FemRequest3D
    from piginot.qualify.outside_model_3d import Assessed, CaseCheck, ModelTest
    from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace

FloatArray = NDArray[np.float64]

PREPARE_TEST: Final = "validate.prepare_model_test_3d"
CHECK_MODEL: Final = "validate.check_outside_model_3d"
CHECK_SCHEMA: Final = "formamech.outside-model-check-3d-v1"
#: Where a test is written unless the call says otherwise, inside the part workspace.
TEST_FOLDER: Final = "model_test"
LATEST_CHECK: Final = "latest_check.json"
_WORST_CASE: Final = "model_check_worst_case"

#: Calibration cases from which every offered coverage has a band.
_FEWEST_CALIBRATION: Final = 19
_COUNTS: Final = {"calibration": 30, "validation": 10, "holdout": 30}
#: Arguments that decide the part's solve, which a check takes from its test.
_PART_ARGUMENTS: Final = (*PART_MATERIAL_PROPERTIES, "load_steps")

_LABELS: Final[Mapping[str, str]] = {
    "peak_von_mises": "Peak von Mises stress",
    "max_displacement": "Largest displacement",
    "von_mises_field": "Stress field",
    "displacement_field": "Displacement field",
}


def _percent(share: float | None) -> str:
    if share is None:
        return "no comparison"
    return f"{100.0 * share:.3g} %"


def _test_folder(
    ctx: HarnessContext, ws: Workbench3DWorkspace, args: Mapping[str, Any]
) -> Path:
    given = args.get("test_dir")
    return ctx.resolve_path(str(given)) if given else ws.root / TEST_FOLDER


def _part(
    ctx: HarnessContext, args: Mapping[str, Any]
) -> tuple[Workbench3DWorkspace, FemRequest3D]:
    ws, own, _ = own_part(ctx, args)
    ctx.check_dofs(len(own.mesh.nodes) * 3)
    ctx.check_mesh_3d(own.mesh)
    return ws, own


def _workspace(ctx: HarnessContext, args: Mapping[str, Any]) -> str:
    return str(
        args.get("workspace_dir", ctx.state_kv.get("last_3d_workspace", "study_3d"))
    )


# -- solves that are kept --------------------------------------------------------------------


def _solve_all(
    ctx: HarnessContext,
    requests: Sequence[FemRequest3D],
    solver: Any,
    binding: str,
) -> tuple[list[FloatArray | None], list[float]]:
    """The displacement of every request, from an earlier call or solved now.

    ``None`` for one without a solution. A call that runs out of time keeps its solves.
    """
    from piginot.training.parametric_3d_progress import (
        TrainingControl,
        TrainingStoppedAtTimeLimit,
    )

    control = TrainingControl(
        deadline=time.monotonic() + TIME_SHARE * ctx.harness.seconds_per_call,
        store_root=progress_folder(ctx),
    )
    store = control.bind(binding)
    assert store is not None
    ctx.require_fem_solves(
        sum(store.anchor(f"{i:03d}") is None for i in range(len(requests)))
    )
    found: list[FloatArray | None] = []
    seconds: list[float] = []
    for i, request in enumerate(requests):
        moved = store.anchor(f"{i:03d}")
        if moved is None:
            if not control.room_for_a_solve():
                raise TrainingStoppedAtTimeLimit(
                    f"{i} of {len(requests)} load cases are solved and kept. Call again "
                    f"with the same arguments to solve the other {len(requests) - i}.",
                    {"reference_done": i, "reference_total": len(requests)},
                )
            ctx.consume_fem_solves(1)
            began = time.monotonic()
            result = solver.solve(request)
            control.timed_solve(began)
            # One row of no numbers marks a load without a solution.
            moved = (
                np.asarray(result.nodal_displacement, dtype=np.float64)
                if result.converged
                else np.full((1, 3), np.nan)
            )
            store.save_anchor(f"{i:03d}-seconds", np.asarray([result.wall_time_s]))
            store.save_anchor(f"{i:03d}", moved)
        spent = store.anchor(f"{i:03d}-seconds")
        if spent is not None:
            seconds.append(float(spent[0]))
        found.append(None if np.isnan(moved).any() else moved)
    return found, seconds


def _kept(ctx: HarnessContext, binding: str, count: int) -> int:
    from piginot.training.parametric_3d_progress import TrainingProgressStore

    store = TrainingProgressStore(progress_folder(ctx), binding)
    return sum(store.anchor(f"{i:03d}") is not None for i in range(count))


def _binding(of: str, solver: Mapping[str, Any]) -> str:
    from piginot.training.parametric_3d_progress import binding_hash

    return binding_hash(
        {
            "outside_model_references": of,
            "solver": solver.get("id"),
            "version": solver.get("version"),
        }
    )


# -- writing a test --------------------------------------------------------------------------


def _family(args: Mapping[str, Any]) -> Any:
    from piginot.fem.part_family_3d import PartFamily

    default = PartFamily()
    return PartFamily(
        load_from=float(args.get("load_from", default.load_from)),
        load_to=float(args.get("load_to", default.load_to)),
        turn_deg=float(args.get("turn_deg", default.turn_deg)),
        shift=float(args.get("shift", default.shift)),
    )


def _counts(args: Mapping[str, Any]) -> dict[str, int]:
    return {
        split: int(args.get(f"{split}_cases", usual))
        for split, usual in _COUNTS.items()
    }


def _practice_binding(own: FemRequest3D, args: Mapping[str, Any]) -> str:
    from piginot.qualify.outside_model_3d import draw_practice
    from piginot.reference_solvers import in_house_reference_document

    cases = draw_practice(
        own, _family(args), int(args.get("practice_cases", 0)), int(args.get("seed", 0))
    )
    return _binding(
        "practice:" + "".join(request.request_hash for _, request in cases),
        in_house_reference_document(),
    )


def _solves_to_prepare(ctx: HarnessContext, args: Mapping[str, Any]) -> int:
    count = int(args.get("practice_cases", 0))
    if count == 0:
        return 0
    _, own = _part(ctx, args)
    return count - _kept(ctx, _practice_binding(own, args), count)


def _prepare(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
    from piginot.fem.backend_3d import TorchFemBackend3D
    from piginot.qualify.outside_model_3d import (
        CASES_FILE,
        PRACTICE_FILE,
        TEST_FILE,
        draw_practice,
        write_test,
    )

    ws, own = _part(ctx, args)
    family, seed = _family(args), int(args.get("seed", 0))
    counts = _counts(args)
    folder = _test_folder(ctx, ws, args)
    drawn = draw_practice(own, family, int(args.get("practice_cases", 0)), seed)
    practice = []
    if drawn:
        solved, _ = _solve_all(
            ctx,
            [request for _, request in drawn],
            TorchFemBackend3D(),
            _practice_binding(own, args),
        )
        practice = [
            (name, request, moved)
            for (name, request), moved in zip(drawn, solved, strict=True)
            if moved is not None
        ]
    with ctx.writing_results():
        test = write_test(
            folder,
            own,
            family=family,
            counts=counts,
            seed=seed,
            part_arguments={k: args[k] for k in _PART_ARGUMENTS if k in args},
            practice=practice,
        )
        files = [TEST_FILE, CASES_FILE, *([PRACTICE_FILE] if practice else [])]
        for name in files:
            ctx.record_artifact(folder / name)
    ctx.state_kv["last_3d_workspace"] = ctx.relative_path(ws.root)
    ctx.set_receipt(test.sha256)
    total = len(test.case_ids)
    return {
        "test_dir": ctx.relative_path(folder),
        "files": [ctx.relative_path(folder / name) for name in files],
        "cases": counts,
        "practice_cases": len(practice),
        "part_nodes": test.nodes,
        "load_range": family.document(),
        "test_sha256": test.sha256,
        "meaning": (
            f"{total} load cases are in {CASES_FILE}. Let your model predict the "
            f"displacement of each (and, if it has one, its von Mises stress) and save "
            f"case_id, displacement_mm ({total}, {test.nodes}, 3) and von_mises_mpa in "
            f"an .npz file. Then call {CHECK_MODEL} with its path."
        ),
    }


# -- checking a model ------------------------------------------------------------------------


def _read(
    ctx: HarnessContext, args: Mapping[str, Any]
) -> tuple[Workbench3DWorkspace, FemRequest3D, ModelTest, list[tuple[str, str, Any]]]:
    from piginot.qualify.outside_model_3d import read_test

    root = ctx.resolve_path(_workspace(ctx, args))
    folder = (
        ctx.resolve_path(str(args["test_dir"]))
        if args.get("test_dir")
        else root / TEST_FOLDER
    )
    test = read_test(folder)
    ws, own = _part(ctx, {**test.document["part"]["arguments"], **args})
    return ws, own, test, test.cases(own)


def _solves_to_check(ctx: HarnessContext, args: Mapping[str, Any]) -> int:
    from piginot.harness.domains.reference_solver import selected_reference_solver_id
    from piginot.reference_solvers import resolve_reference_solver

    _, _, test, cases = _read(ctx, args)
    solver = resolve_reference_solver(
        str(args.get("reference_solver") or selected_reference_solver_id(ctx))
    )
    return len(cases) - _kept(ctx, _binding(test.sha256, solver.document()), len(cases))


def _enough_calibration(test: ModelTest, coverage: float) -> None:
    from piginot.bounds.conformal import NoFiniteBound, conformal_rank

    have = test.count("calibration")
    try:
        conformal_rank(have, round(1.0 - coverage, 9))
    except NoFiniteBound as exc:
        raise ValueError(
            f"{have} calibration cases are too few for a band that covers "
            f"{_percent(coverage)} of loads. Ask for less coverage, or write a test "
            "with more calibration_cases"
        ) from exc


def _reasons(study: Assessed, max_solver_share: float) -> list[str]:
    """Why a quantity did not pass, in plain words."""
    failed = {c.check_id for c in study.dossier.checks if c.status.value != "PASS"}
    holdout = study.dossier.picp_holdout
    reasons = []
    if "picp.fallback_rate_budget" in failed:
        reasons.append(
            f"{_percent(holdout.fallback_rate)} of the held-out loads would have to be "
            f"solved, and at most {_percent(max_solver_share)} was allowed"
        )
    if "picp.beta_binomial_coverage" in failed:
        reasons.append(
            f"the interval held for only {holdout.covered_count} of "
            f"{holdout.total_count} held-out loads"
        )
    if "picp.wrong_answer_rate" in failed:
        reasons.append(
            f"{len(study.wrongly_answered)} of the {len(study.answered)} held-out loads "
            "it would answer were off by more than your tolerance"
        )
    if "physics.admissibility_invariants" in failed:
        reasons.append("some answers turn elements inside out, which no part can do")
    return reasons


def _sentence(quantity: str, summary: Mapping[str, Any], tolerance: float) -> str:
    n = summary["held_out_cases"]
    answered = summary["answered_by_model"]
    compared = ""
    if summary["median_gap"] is not None:
        compared = (
            f" (median gap {_percent(summary['median_gap'])}, worst "
            f"{_percent(summary['worst_gap'])})"
        )
    text = (
        f"{_LABELS[quantity]}: {summary['within_tolerance']} of {n} held-out loads are "
        f"within {_percent(tolerance)} of the solver{compared}. "
        f"{answered} can be answered by the model and {summary['sent_to_solver']} go to "
        "the solver"
    )
    if answered:
        text += (
            f"; of those answered, {summary['wrongly_answered']} were off by more than "
            f"{_percent(tolerance)}"
        )
    return text + "."


def _field_gaps(checks: Sequence[CaseCheck]) -> dict[str, dict[str, float]]:
    held = [c for c in checks if c.split == "holdout" and not c.rejected]
    if not held:
        return {}
    return {
        name: {
            "median_gap": float(np.median([c.gaps[name] for c in held])),
            "worst_gap": float(np.max([c.gaps[name] for c in held])),
        }
        for name in ("von_mises_field", "displacement_field")
        if name in held[0].gaps
    }


def _physics(checks: Sequence[CaseCheck]) -> dict[str, Any]:
    if checks[0].min_det_f is None:
        return {
            "checked": False,
            "why": "no displacement was given, so the force balance could not be checked",
        }
    balance = [c.out_of_balance for c in checks if c.out_of_balance is not None]
    return {
        "checked": True,
        "median_out_of_balance": float(np.median(balance)) if balance else None,
        "worst_out_of_balance": float(np.max(balance)) if balance else None,
        "impossible_cases": [c.case_id for c in checks if c.impossible],
        "worst_support_error_mm": max(c.support_error_mm or 0.0 for c in checks),
        "off_supports_cases": [c.case_id for c in checks if c.off_supports],
    }


def _times(count: int) -> str:
    return "once" if count == 1 else f"{count} times"


def _markdown(report: Mapping[str, Any]) -> str:
    model, test, physics = report["model"], report["test"], report["physics_check"]
    tolerance = report["tolerance"]
    lines = [
        f"# Check of {model['name']} against the solver",
        "",
        f"**{report['verdict'].replace('_', ' ')}** at {_percent(tolerance)} tolerance.",
        "",
        *(f"- {text}" for text in report["findings"]),
        "",
        "## What was compared",
        "",
        f"- Model: `{model['name']}` ({model['framework']}), predictions "
        f"`{model['predictions_sha256'][:16]}`",
        f"- Part: {test['part_nodes']} nodes, loads {test['load_range']['load_from']} to "
        f"{test['load_range']['load_to']} times its own, turned up to "
        f"{test['load_range']['turn_deg']}°",
        f"- Cases: {test['cases']['calibration']} to calibrate, "
        f"{test['cases']['validation']} to weigh the force balance, "
        f"{test['cases']['holdout']} held out",
        f"- Reference solver: {report['reference_solver']['label']}",
        f"- Earlier checks of this test: {report['times_checked_before']}. A model that "
        "was changed after seeing such a report is no longer tested blind.",
        "",
        "## Results on the held-out loads",
        "",
        "| Quantity | Within tolerance | Median gap | Worst gap | Interval (±) | "
        "Answered by model | Off although answered |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, s in report["quantities"].items():
        lines.append(
            f"| {_LABELS[name]} | {s['within_tolerance']} of {s['held_out_cases']} | "
            f"{_percent(s['median_gap'])} | {_percent(s['worst_gap'])} | "
            f"{'no bound' if s['band'] is None else _percent(s['band'])} | "
            f"{s['answered_by_model']} | "
            f"{s['wrongly_answered']} |"
        )
    for name, s in report["fields"].items():
        lines.append(
            f"| {_LABELS[name]} (95 % of nodes) | | {_percent(s['median_gap'])} | "
            f"{_percent(s['worst_gap'])} | | | |"
        )
    lines += ["", "## Force balance and possible states", ""]
    if physics["checked"]:
        median = physics["median_out_of_balance"]
        lines.append(
            "- Force out of balance, relative to the load: median "
            f"{'n/a' if median is None else f'{median:.3g}'}, worst "
            f"{physics['worst_out_of_balance'] or 0.0:.3g}. A solution has 0."
        )
        lines.append(
            f"- Loads where elements are turned inside out: "
            f"{len(physics['impossible_cases'])}"
        )
        lines.append(
            "- Held nodes were put on their supports before the comparison. The model "
            f"was off there by up to {physics['worst_support_error_mm']:.3g} mm."
        )
    else:
        lines.append(f"- Not checked: {physics['why']}.")
    if report["cases_without_reference"]:
        lines.append(
            f"- The solver found no solution for "
            f"{len(report['cases_without_reference'])} loads. They are left out: "
            f"{', '.join(report['cases_without_reference'])}"
        )
    lines += [
        "",
        "## Evidence",
        "",
        "One folder per quantity holds `study_input.json` and its dossier. Anyone can "
        "repeat the verdict from that file, without the model or a solver:",
        "",
        "```bash",
        "formamech qualify external study_input.json --output repeated",
        "```",
        "",
        "## Limits",
        "",
        *(f"- {limit}" for limit in report["limits"]),
        "",
        f"Report SHA-256: `{report['report_sha256']}`",
        "",
    ]
    return "\n".join(lines)


def _slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "-", name).strip("-")[:40] or "model"


def _set_aside(
    checks: Sequence[CaseCheck], unlike: Sequence[str], tolerance: float
) -> list[str]:
    """What happened to the loads that could not be compared as the model gave them."""
    findings = []
    unsolved = sum(c.solved is None for c in checks)
    if unsolved:
        findings.append(
            f"The solver found no solution for {unsolved} loads. They count against the "
            "model, because nothing shows that it can answer them."
        )
    moved = sum(c.off_supports for c in checks)
    if moved:
        findings.append(
            f"{moved} answers moved a held node by more than {_percent(tolerance)} of "
            "the largest displacement. They count as wrong."
        )
    if unlike:
        findings.append(
            f"{len(unlike)} held-out answers were much further out of force balance "
            "than any in calibration. They go to the solver."
        )
    return findings


def _economics(
    args: Mapping[str, Any], seconds: Sequence[float]
) -> tuple[dict[str, float] | None, str | None]:
    """What the break-even count needs, or why it is left out."""
    if "inference_seconds" not in args or not seconds:
        return None, None
    solve, inference = float(np.mean(seconds)), float(args["inference_seconds"])
    if not 0.0 < inference < solve:
        return None, (
            "No break-even count: the model has to take some time, and less than the "
            f"{solve:.3g} s of one solve."
        )
    economics = {"fem_seconds": solve, "inference_seconds": inference}
    if float(args.get("training_wall_seconds", 0.0)) > 0.0:
        economics["training_wall_seconds"] = float(args["training_wall_seconds"])
    return economics, None


def _check(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
    import hashlib

    from piginot.contracts.canonical import canonical_json_bytes
    from piginot.fem.backend_3d import TorchFemBackend3D
    from piginot.qualify.outside_model_3d import (
        LIMITS,
        assess,
        compare,
        load_keys,
        read_predictions,
    )

    ws, own, test, cases = _read(ctx, args)
    tolerance = float(args.get("tolerance", 0.05))
    coverage = float(args.get("coverage", 0.9))
    max_solver_share = float(args.get("max_solver_share", 0.1))
    # What is wrong with the call is said before anything is solved.
    written_here = {r.get("test_sha256") for _, r in ctx.earlier_results(PREPARE_TEST)}
    if test.sha256 not in written_here:
        raise ValueError(
            "this test is not one that this project wrote, or it was edited since. "
            f"Write it here with {PREPARE_TEST}"
        )
    _enough_calibration(test, coverage)
    path = ctx.resolve_path(str(args["predictions_path"]))
    predictions = read_predictions(path, test)
    reference = resolve_for_call(ctx, args)
    reference.require_material_model(own.material.model)
    solver = reference.document()
    # Counted by the loads, so that writing the same test again does not reset it.
    keys = load_keys(own, [(name, request) for name, _, request in cases])
    times_checked = sum(
        not set(keys).isdisjoint(result.get("load_keys", ()))
        for _, result in ctx.earlier_results(CHECK_MODEL)
    )
    references, seconds = _solve_all(
        ctx,
        [request for _, _, request in cases],
        reference.backend or TorchFemBackend3D(),
        _binding(test.sha256, solver),
    )
    checks = compare(own, cases, predictions, references, tolerance)
    for split in ("calibration", "holdout"):
        if sum(c.split == split and c.solved is not None for c in checks) < 10:
            raise ValueError(
                f"the solver found a solution for too few {split} loads to say anything. "
                "Write a test with smaller loads (load_to)"
            )

    name = str(args["model_name"]).strip()
    metadata = {
        "model_name": name,
        "framework": str(args.get("framework", "external")),
        "reference_solver": str(solver["id"]),
        "dataset_sha256": test.sha256,
        "model_sha256": args.get("model_sha256"),
    }
    economics, no_break_even = _economics(args, seconds)
    studies = assess(
        checks,
        metadata=metadata,
        tolerance=tolerance,
        coverage=coverage,
        max_solver_share=max_solver_share,
        economics=economics,
    )

    quantities = {
        s.quantity: {
            **s.summary(checks, tolerance),
            "why_not": _reasons(s, max_solver_share),
        }
        for s in studies
    }
    qualified = all(s.dossier.qualified for s in studies)
    physics = _physics(checks)
    findings = [_sentence(q, s, tolerance) for q, s in quantities.items()]
    findings += [
        f"{_LABELS[q]} did not pass: {reason}."
        for q, s in quantities.items()
        for reason in s["why_not"]
    ]
    if physics["checked"] is False:
        findings.append(f"The force balance was not checked: {physics['why']}.")
    unlike = studies[0].unlike_calibration
    findings += _set_aside(checks, unlike, tolerance)
    if no_break_even:
        findings.append(no_break_even)
    if times_checked:
        findings.append(
            f"These loads were checked {_times(times_checked)} before. If the model was "
            "changed after such a report, write a new test (another seed)."
        )

    gave = [
        array
        for array, values in (
            ("displacement_mm", predictions.displacement_mm),
            ("von_mises_mpa", predictions.von_mises_mpa),
        )
        if values is not None
    ]
    report: dict[str, Any] = {
        "schema": CHECK_SCHEMA,
        "workspace_dir": ctx.relative_path(ws.root),
        "test_dir": ctx.relative_path(test.folder),
        "test_sha256": test.sha256,
        "verdict": "QUALIFIED" if qualified else "NOT_QUALIFIED",
        "claim_level": "HOLDOUT_VERIFIED" if qualified else "NOT_VERIFIED",
        "tolerance": tolerance,
        "coverage": coverage,
        "max_solver_share": max_solver_share,
        "model": {
            "name": name,
            "framework": metadata["framework"],
            "predictions_sha256": predictions.sha256,
            "gave": gave,
        },
        "test": {
            "part_nodes": test.nodes,
            "cases": dict(test.document["cases"]),
            "load_range": dict(test.document["family"]),
        },
        "reference_solver": solver,
        "quantities": quantities,
        "fields": _field_gaps(checks),
        "physics_check": physics,
        "findings": findings,
        "cases_without_reference": [c.case_id for c in checks if c.solved is None],
        "times_checked_before": times_checked,
        "load_keys": keys,
        "cases": [
            c.document()
            | (
                {
                    "answered_by_model": [
                        s.quantity for s in studies if c.case_id in s.answered
                    ]
                }
                if c.split == "holdout"
                else {}
            )
            for c in checks
        ],
        "limits": list(LIMITS),
    }
    report["report_sha256"] = hashlib.sha256(canonical_json_bytes(report)).hexdigest()

    # A folder for each report: a check at another tolerance does not replace one.
    stamp = str(report["report_sha256"])[:8]
    with ctx.writing_results():
        folder = test.folder / "checks" / f"{_slug(name)}-{stamp}"
        folder.mkdir(parents=True, exist_ok=True)
        written = []
        for study in studies:
            sub = folder / study.quantity
            json_path, md_path = study.dossier.save(sub)
            input_path = sub / "study_input.json"
            input_path.write_text(
                json.dumps(study.study, indent=1, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            written += [input_path, json_path, md_path]
        references_path = folder / "references.npz"
        solved = {c.case_id: c.solved for c in checks if c.solved is not None}
        np.savez_compressed(
            references_path,
            case_id=np.asarray(list(solved), dtype=np.str_),
            displacement_mm=np.stack([s.displacement_mm for s in solved.values()]),
            von_mises_mpa=np.stack([s.nodal_von_mises_mpa for s in solved.values()]),
        )
        markdown_path = folder / "report.md"
        markdown_path.write_text(_markdown(report), encoding="utf-8")
        written += [references_path, markdown_path]

        # The furthest off of the answers that could be compared, else any solved one.
        worst = max(
            (c for c in checks if c.solved is not None),
            key=lambda c: (not c.rejected, c.gaps["peak_von_mises"]),
        )
        assert worst.solved is not None
        fields_npz = save_nodal_fields(
            ctx,
            ws,
            f"{_WORST_CASE}-{stamp}.npz",
            worst.said.displacement_mm,
            worst.said.nodal_von_mises_mpa,
            {
                "solver_von_mises_mpa": worst.solved.nodal_von_mises_mpa,
                "stress_gap_mpa": np.abs(
                    worst.said.nodal_von_mises_mpa - worst.solved.nodal_von_mises_mpa
                ),
            },
        )
        report_path = folder / "report.json"
        result = {
            **report,
            "report_path": ctx.relative_path(report_path),
            "markdown_path": ctx.relative_path(markdown_path),
            "references_path": ctx.relative_path(references_path),
            "worst_case": {"case_id": worst.case_id, "fields_npz": fields_npz},
        }
        text = json.dumps(result, indent=1, allow_nan=False) + "\n"
        report_path.write_text(text, encoding="utf-8")
        latest = test.folder / LATEST_CHECK
        latest.write_text(text, encoding="utf-8")
        for artifact in (*written, report_path, latest):
            ctx.record_artifact(artifact)
    ctx.state_kv["last_3d_workspace"] = ctx.relative_path(ws.root)
    ctx.set_receipt(str(report["report_sha256"]))
    return result


# -- registration ----------------------------------------------------------------------------


def register_outside_model(reg: CapabilityRegistry) -> None:
    """Register the two steps of checking a model built elsewhere."""
    workspace = {"type": "string"}
    cases = {"type": "integer", "maximum": 300}
    reg.register(
        CapabilitySpec(
            name=PREPARE_TEST,
            domain=CapabilityDomain.INGEST_VALIDATE,
            summary=(
                "Write load cases of your part for a model of your own to answer, so "
                "that it can be checked against the solver."
            ),
            description=(
                "For a surrogate built elsewhere (PyTorch, PhysicsNeMo or anything that "
                "can write an .npz file). Draws loads around those of the part's setup "
                "and writes them with the mesh, supports and nodal forces, without any "
                "answer. FormaMech never runs your model. practice_cases adds solved "
                f"loads to check units and node order with. Then {CHECK_MODEL}."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "workspace_dir": workspace,
                    "test_dir": {
                        "type": "string",
                        "title": "Folder for the test",
                        "description": "model_test inside the part workspace unless named.",
                    },
                    "calibration_cases": {
                        **cases,
                        "title": "Loads that set the interval",
                        "minimum": _FEWEST_CALIBRATION,
                        "default": _COUNTS["calibration"],
                    },
                    "validation_cases": {
                        **cases,
                        "title": "Loads that weigh the force balance",
                        "minimum": 0,
                        "default": _COUNTS["validation"],
                    },
                    "holdout_cases": {
                        **cases,
                        "title": "Loads the verdict is about",
                        "minimum": 10,
                        "default": _COUNTS["holdout"],
                    },
                    "practice_cases": {
                        **cases,
                        "title": "Solved loads to hand out (costs one solve each)",
                        "minimum": 0,
                        "default": 0,
                    },
                    "load_from": {
                        "type": "number",
                        "title": "Smallest load, as a multiple of the part's own",
                        "exclusiveMinimum": 0.0,
                        "default": 0.2,
                    },
                    "load_to": {
                        "type": "number",
                        "title": "Largest load, as a multiple of the part's own",
                        "exclusiveMinimum": 0.0,
                        "default": 1.5,
                    },
                    "turn_deg": {
                        "type": "number",
                        "title": "How far the loads turn (°)",
                        "minimum": 0.0,
                        "maximum": 45.0,
                        "default": 15.0,
                    },
                    "shift": {
                        "type": "number",
                        "title": "How much different loads change against each other",
                        "minimum": 0.0,
                        "maximum": 0.9,
                        "default": 0.25,
                    },
                    "seed": {"type": "integer", "minimum": 0, "default": 0},
                    "load_steps": {"type": "integer", "minimum": 1, "maximum": 10},
                    **PART_MATERIAL_PROPERTIES,
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.SOLVER_ORACLE,
            fem_solve_estimate=_solves_to_prepare,
            tags=("validate", "external", "surrogate", "test", "3d", "physicsnemo"),
        ),
        _prepare,
    )
    reg.register(
        CapabilitySpec(
            name=CHECK_MODEL,
            domain=CapabilityDomain.INGEST_VALIDATE,
            summary=(
                "Check the answers of a model of your own against the solver and get "
                "an evidence report."
            ),
            description=(
                f"After {PREPARE_TEST}. Reads an .npz file with case_id, "
                "displacement_mm (cases, nodes, 3) and/or von_mises_mpa (cases, nodes), "
                "solves the same loads with the project's reference solver, checks the "
                "force balance of each answer, and writes a report with a conformal "
                "qualification dossier per quantity. The solves are kept, so another "
                "version of the model is checked without any. A call that would pass "
                "the time limit stops with TRAINING_STOPPED_AT_TIME_LIMIT and keeps "
                "its solves."
            ),
            input_schema={
                "type": "object",
                "required": ["predictions_path", "model_name"],
                "properties": {
                    "workspace_dir": workspace,
                    "test_dir": {"type": "string", "title": "Folder of the test"},
                    "predictions_path": {
                        "type": "string",
                        "title": "Predictions of your model (.npz)",
                    },
                    "model_name": {
                        "type": "string",
                        "title": "Name of your model",
                        "minLength": 1,
                    },
                    "framework": {
                        "type": "string",
                        "title": "Built with",
                        "default": "external",
                    },
                    "model_sha256": {"type": "string"},
                    "tolerance": {
                        "type": "number",
                        "title": "Error you can accept (share of the value)",
                        "exclusiveMinimum": 0.0,
                        "maximum": 1.0,
                        "default": 0.05,
                    },
                    "coverage": {
                        "type": "number",
                        "title": "Share of loads the interval must hold for",
                        "minimum": 0.5,
                        "maximum": 0.99,
                        "default": 0.9,
                    },
                    "max_solver_share": {
                        "type": "number",
                        "title": "Largest share of loads that may go to the solver",
                        "minimum": 0.0,
                        # At 1 a model that answers nothing would pass.
                        "maximum": 0.9,
                        "default": 0.1,
                    },
                    "reference_solver": {
                        "type": "string",
                        "enum": list(REFERENCE_SOLVER_IDS),
                    },
                    "inference_seconds": {
                        "type": "number",
                        "title": "Seconds your model takes for one load",
                        "minimum": 0.0,
                    },
                    "training_wall_seconds": {
                        "type": "number",
                        "title": "Seconds your model took to train",
                        "minimum": 0.0,
                    },
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.SOLVER_ORACLE,
            fem_solve_estimate=_solves_to_check,
            epistemic_scope=(
                "Agreement with the reference solver on the same mesh, for loads drawn "
                "as those of the test. Not an experimental validation."
            ),
            tags=(
                "validate",
                "external",
                "surrogate",
                "qualify",
                "conformal",
                "evidence",
                "3d",
                "physicsnemo",
            ),
        ),
        _check,
    )


__all__ = (
    "CHECK_MODEL",
    "CHECK_SCHEMA",
    "PREPARE_TEST",
    "register_outside_model",
)
