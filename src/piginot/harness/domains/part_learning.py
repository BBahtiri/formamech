"""Teach the solver the project's part, and use what it was taught in every static solve.

The teaching is :mod:`piginot.training.part_model_3d` and the start of a solve
:mod:`piginot.serving.trained_start_3d`. This reads the part from the project, picks a mesh
that is coarse enough to learn on, measures on the part's own mesh what was gained, and says
after how many solves the effort has paid off.
"""

from __future__ import annotations

import dataclasses
import json
import math
import time
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from piginot.harness.contracts import CapabilityDomain, CapabilitySpec, CostClass
from piginot.harness.domains.part_inputs import (
    PART_MATERIAL_PROPERTIES,
    PartMaterial,
    resolve_part_material,
)
from piginot.harness.registry import CapabilityRegistry
from piginot.harness.session import HarnessContext

if TYPE_CHECKING:
    from piginot.fem.backend_3d import FemRequest3D, FemResult3D
    from piginot.fem.part_family_3d import PartFamily
    from piginot.geometry.mesh3d import CanonicalMesh3D
    from piginot.serving.part_model_3d import PartModel3D
    from piginot.serving.trained_start_3d import TrainedStartSolver
    from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace

TEACH_SOLVER: Final = "surrogate.teach_solver_3d"
TAUGHT_SOLVER_SCHEMA: Final = "formamech.taught-solver-3d-v1"

#: Argument of every static solve that can start from what the solver was taught.
TRAINED_START: Final[Mapping[str, Any]] = {
    "type": "string",
    "title": "Start from what the solver was taught",
    "enum": ["auto", "off"],
    "default": "auto",
    "description": (
        "Auto: when the solver has been taught this part (surrogate.teach_solver_3d), "
        "start from its prediction. The result is the same, with fewer iterations."
    ),
}

#: Of the time of one call, as in the other trainings.
TIME_SHARE: Final = 0.85
#: Two answers further apart than this are two different shapes of the part.
_SAME_ANSWER: Final = 1.0e-6
#: Time of a solve over the number of nodes, for estimates only.
_TIME_GROWS_AS: Final = 1.5


def taught_model(
    ctx: HarnessContext, ws: Workbench3DWorkspace, args: Mapping[str, Any]
) -> PartModel3D | None:
    """What the solver was taught about the part in ``ws``, unless the call says no."""
    from piginot.serving.part_model_3d import PartModel3D

    if args.get("trained_start") == "off" or not ws.part_model_dir.is_dir():
        return None
    try:
        model = PartModel3D.load(ws.part_model_dir)
    except (ValueError, KeyError, OSError, zipfile.BadZipFile) as exc:
        raise ValueError(
            f"what the solver was taught about this part cannot be used: {exc}. Teach it "
            f"again ({TEACH_SOLVER}), or solve with trained_start set to off"
        ) from exc
    if model is not None:
        ctx.record_resolved_argument("part_model_sha256", model.sha256)
    return model


def taught_solver(
    ctx: HarnessContext, ws: Workbench3DWorkspace, args: Mapping[str, Any]
) -> TrainedStartSolver | None:
    """:func:`taught_model` as a solver to put in place of the plain one."""
    from piginot.fem.backend_3d import TorchFemBackend3D
    from piginot.serving.trained_start_3d import TrainedStartSolver

    model = taught_model(ctx, ws, args)
    return None if model is None else TrainedStartSolver(TorchFemBackend3D(), model)


def keep_solve_time(ws: Workbench3DWorkspace, result: FemResult3D) -> None:
    """Note what the last static solve took, for the estimate of :func:`_plan`."""
    if not result.converged:
        return
    ws.results_dir.mkdir(parents=True, exist_ok=True)
    (ws.results_dir / _SOLVE_TIME).write_text(
        json.dumps(
            {
                "mesh_id": result.mesh_id,
                "nodes": len(result.nodal_displacement),
                "seconds": result.wall_time_s,
                "iterations": result.total_newton_iterations,
                "from_undeformed_part": (
                    result.snap_stats is None
                    and (result.start or {}).get("from", "undeformed_part")
                    == "undeformed_part"
                ),
            }
        ),
        encoding="utf-8",
    )


_SOLVE_TIME: Final = "latest_solve_time.json"


def latest_solve(ws: Workbench3DWorkspace) -> dict[str, Any] | None:
    """What :func:`keep_solve_time` noted last, or ``None``."""
    try:
        kept = json.loads((ws.results_dir / _SOLVE_TIME).read_text(encoding="utf-8"))
        float(kept["seconds"]), kept["mesh_id"], kept["from_undeformed_part"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return dict(kept)


# -- what a call will do ---------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, slots=True, eq=False)
class _Lesson:
    """A call, read from the project and its arguments."""

    ws: Workbench3DWorkspace
    #: The static solve of the part as it is.
    own: FemRequest3D
    family: PartFamily
    solves: int
    held_out: int
    nodes_wanted: int
    seed: int
    free_numbers: int
    design_brief_sha256: str | None

    def on(self, mesh: CanonicalMesh3D) -> FemRequest3D:
        return dataclasses.replace(self.own, mesh=mesh, request_id="part-family")

    @property
    def learns_on_own_mesh(self) -> bool:
        return len(self.own.mesh.nodes) <= 1.5 * self.nodes_wanted

    @property
    def fem_solves(self) -> int:
        """Of the whole lesson."""
        # Each member held out is solved twice.
        return self.solves + 2 * self.held_out + self.part_mesh_solves

    @property
    def part_mesh_solves(self) -> int:
        """The part itself, with and without the model, on its own mesh at the end."""
        return 0 if self.learns_on_own_mesh else 2


def own_part(
    ctx: HarnessContext, args: Mapping[str, Any]
) -> tuple[Workbench3DWorkspace, FemRequest3D, PartMaterial]:
    """The static solve of the project's part as it is, and where its material is from."""
    from piginot.fem.backend_3d import FemRequest3D
    from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace

    folder = str(
        args.get("workspace_dir", ctx.state_kv.get("last_3d_workspace", "study_3d"))
    )
    ws = Workbench3DWorkspace(ctx.resolve_path(folder))
    mesh = ws.load_mesh()
    if mesh is None:
        raise FileNotFoundError(f"no 3D mesh in workspace {folder}")
    supports, loads = ws.boundary_conditions()
    chosen = resolve_part_material(ctx, ws, args)
    own = FemRequest3D(
        request_id=f"wb3d-{ws.workspace_id}",
        mesh=mesh,
        material=chosen.material,
        dirichlet_bcs=supports,
        traction_bcs=loads,
        load_steps=int(args.get("load_steps", 2)),
        solver_tolerance=chosen.solver_tolerance or 1.0e-9,
    )
    return ws, own, chosen


def _read(ctx: HarnessContext, args: Mapping[str, Any]) -> _Lesson:
    from piginot.fem.part_family_3d import PartFamily, PartMembers
    from piginot.training.part_model_3d import recommended_solves

    ws, own, chosen = own_part(ctx, args)
    default = PartFamily()
    family = PartFamily(
        **{
            f.name: float(args.get(f.name, getattr(default, f.name)))
            for f in dataclasses.fields(PartFamily)
        }
    )
    free = PartMembers(own, family).numbers
    return _Lesson(
        ws=ws,
        own=own,
        family=family,
        solves=int(args.get("solves", recommended_solves(free))),
        held_out=int(args.get("held_out", 4)),
        nodes_wanted=int(args.get("training_nodes", 1500)),
        seed=int(args.get("seed", 0)),
        free_numbers=free,
        design_brief_sha256=chosen.design_brief_sha256,
    )


def _plan(ctx: HarnessContext, args: Mapping[str, Any]) -> dict[str, Any]:
    """What a dry run says: what it will solve, and whether that is worth it."""
    lesson = _read(ctx, args)
    nodes = len(lesson.own.mesh.nodes)
    on = nodes if lesson.learns_on_own_mesh else lesson.nodes_wanted
    plan: dict[str, Any] = {
        "training_solves": lesson.solves,
        "held_out_solves": 2 * lesson.held_out,
        "part_mesh_solves": lesson.part_mesh_solves,
        "training_mesh_nodes": on,
        "part_mesh_nodes": nodes,
        "estimated_seconds": None,
        "estimated_pays_off_after_solves": None,
    }
    path = lesson.ws.results_dir / _SOLVE_TIME
    last = json.loads(path.read_text("utf-8")) if path.is_file() else {}
    if last.get("mesh_id") != lesson.own.mesh.mesh_id or not last.get(
        "from_undeformed_part"
    ):
        plan["estimate_basis"] = (
            "Run the static stress analysis of the part once, and a dry run tells how "
            "long this takes and after how many solves it has paid off."
        )
        return plan
    seconds, iterations = float(last["seconds"]), int(last["iterations"])
    # What the later solves of the training and those that follow it are likely to take.
    shorter = min(1.0, 5.0 / iterations)
    coarse = seconds * (on / nodes) ** _TIME_GROWS_AS
    first = min(2 * (lesson.free_numbers + 1), lesson.solves)
    effort = coarse * (
        first + shorter * (lesson.solves - first) + (1.0 + shorter) * lesson.held_out
    )
    saved = (1.0 - shorter) * seconds
    plan["estimated_seconds"] = effort
    if saved > 0.0:
        plan["estimated_pays_off_after_solves"] = math.ceil(effort / saved)
    plan["estimate_basis"] = (
        f"The last static solve took {seconds:.2g} s and {iterations} iterations. About 5 "
        "are left with a trained start."
    )
    return plan


# -- the lesson ------------------------------------------------------------------------------


def _coarser_mesh(ctx: HarnessContext, lesson: _Lesson) -> CanonicalMesh3D:
    """The part meshed from its CAD file with about as many nodes as wanted, or its own."""
    from piginot.cad.importing_3d import import_cad_3d
    from piginot.geometry.mesh3d import CellType3D

    own = lesson.own.mesh
    preview = lesson.ws.load_preview() or {}
    step = lesson.ws.geometry_dir / str(preview.get("step_file") or "none")
    if lesson.learns_on_own_mesh or not step.is_file():
        return own
    ctx.record_input(step)
    corners = np.asarray(own.nodes)[np.asarray(own.cells)[:, :4]]
    volume = np.linalg.det(corners[:, 1:] - corners[:, :1]) / 6.0
    # The side of an even tetrahedron of the middle volume.
    side = float(6.0 * math.sqrt(2.0) * np.median(volume)) ** (1.0 / 3.0)
    side *= (len(own.nodes) / lesson.nodes_wanted) ** (1.0 / 3.0)
    for _ in range(4):
        mesh = import_cad_3d(
            step, mesh_size_mm=side, element_type=CellType3D.TET10
        ).mesh
        if len(mesh.nodes) <= 1.5 * lesson.nodes_wanted:
            break
        side *= 1.3
    # Small features keep some parts fine whatever the size asked for.
    known = set(own.semantic_face_tags) == set(mesh.semantic_face_tags)
    return mesh if known and len(mesh.nodes) < len(own.nodes) else own


def progress_folder(ctx: HarnessContext) -> Path:
    return ctx.workspace_root / ".formamech-agent" / "training-progress"


def _behind(ctx: HarnessContext, lesson: _Lesson, mesh: CanonicalMesh3D) -> int:
    """Solves that an earlier call with the same arguments has already spent."""
    from piginot.training.part_model_3d import solves_kept

    return solves_kept(
        lesson.on(mesh),
        family=lesson.family,
        solves=lesson.solves,
        held_out=lesson.held_out,
        seed=lesson.seed,
        store_root=progress_folder(ctx),
    )


def _solves_to_go(ctx: HarnessContext, args: Mapping[str, Any]) -> int:
    lesson = _read(ctx, args)
    if not progress_folder(ctx).is_dir():
        return lesson.fem_solves
    return lesson.fem_solves - _behind(ctx, lesson, _coarser_mesh(ctx, lesson))


def _teach_solver(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
    from piginot.training.parametric_3d_progress import TrainingControl
    from piginot.training.part_model_3d import train_part_model

    deadline = time.monotonic() + TIME_SHARE * ctx.harness.seconds_per_call
    lesson = _read(ctx, args)
    ctx.check_dofs(len(lesson.own.mesh.nodes) * 3)
    ctx.check_mesh_3d(lesson.own.mesh)
    mesh = _coarser_mesh(ctx, lesson)
    ctx.require_fem_solves(lesson.fem_solves - _behind(ctx, lesson, mesh))
    model = train_part_model(
        lesson.on(mesh),
        family=lesson.family,
        solves=lesson.solves,
        held_out=lesson.held_out,
        seed=lesson.seed,
        control=TrainingControl(
            deadline=deadline,
            charge_solve=ctx.consume_fem_solves,
            store_root=progress_folder(ctx),
        ),
    )
    gain = _gain(ctx, lesson, model, mesh, deadline)
    training = model.training
    effort = float(training["seconds"])
    saved = gain["cold_seconds"] - gain["trained_seconds"]
    pays_off = math.ceil(effort / saved) if saved > 0.0 else None
    apart = max(float(training["largest_difference"] or 0.0), gain["difference"] or 0.0)
    kept = apart <= _SAME_ANSWER and training["convergence_lost"] == 0
    model = dataclasses.replace(
        model,
        training={
            **training,
            "on_part_mesh": gain,
            "pays_off_after_solves": pays_off,
            "design_brief_sha256": lesson.design_brief_sha256,
        },
    )
    before, after = gain["cold_iterations"], gain["trained_iterations"]
    warnings: list[str] = []
    if kept:
        meaning = (
            f"A static solve of this part now takes about {after:.0f} iterations instead "
            f"of {before:.0f}, and gives the same result. Teaching it took "
            f"{in_words(effort)}"
        )
        meaning += (
            "."
            if pays_off is None
            else f", which has paid off after {pays_off} "
            f"{'solve' if pays_off == 1 else 'solves'}."
        )
        if pays_off is None or before < 1.5 * after:
            warnings.append(
                "There is little to save on this part: its solves are short already."
            )
        for path in model.save(lesson.ws.part_model_dir):
            ctx.record_artifact(path)
        ctx.state_kv["last_3d_workspace"] = ctx.relative_path(lesson.ws.root)
    else:
        meaning = (
            "The solver was not taught this part. From a trained start, a load of the "
            "family led to another shape of the part than from the undeformed one, so the "
            "part has more than one equilibrium there."
        )
        warnings.append(
            "Look for the load at which the part buckles or snaps through "
            "(fem.solve_post_buckling_3d), and teach the solver smaller loads (load_to)."
        )
    if training["failed_solves"]:
        warnings.append(
            f"{training['failed_solves']} members of the family could not be solved and "
            "were left out."
        )
    ctx.set_receipt(model.sha256)
    return {
        **model.document(),
        "schema": TAUGHT_SOLVER_SCHEMA,
        "workspace_dir": ctx.relative_path(lesson.ws.root),
        "kept": kept,
        "meaning": meaning,
        "warnings": warnings,
        "limits": [
            "The prediction is only where a solve starts. Every result is solved to the "
            "same tolerance as without it.",
            "Loads on other faces, other supports or a part of another shape need a new "
            "lesson. Until then they are solved from the undeformed part.",
            "Analyses that follow a load step by step (past yield, rubber cycles, "
            "breaking load) start each step close to its solution already and do not use "
            "it.",
        ],
    }


def _gain(
    ctx: HarnessContext,
    lesson: _Lesson,
    model: PartModel3D,
    mesh: CanonicalMesh3D,
    deadline: float,
) -> dict[str, Any]:
    """What a solve of the part takes, with the model and without."""
    from piginot.fem.backend_3d import TorchFemBackend3D
    from piginot.serving.trained_start_3d import TrainedStartSolver
    from piginot.training.part_model_3d import summary_of

    training = model.training
    tried = training["held_out"]
    solves = summary_of(tried)
    growth = (len(lesson.own.mesh.nodes) / len(mesh.nodes)) ** _TIME_GROWS_AS
    gain = {
        "nodes": len(lesson.own.mesh.nodes),
        "cold_iterations": solves["median_cold_iterations"],
        "trained_iterations": solves["median_trained_iterations"],
        "cold_seconds": growth * float(np.median([t["cold_seconds"] for t in tried])),
        "trained_seconds": growth
        * float(np.median([t["trained_seconds"] for t in tried])),
        "difference": None,
        "measured": False,
    }
    both = gain["cold_seconds"] + gain["trained_seconds"]
    if mesh is lesson.own.mesh or time.monotonic() + 1.5 * both > deadline:
        return gain
    ctx.consume_fem_solves(2)
    plain = TorchFemBackend3D()
    cold = plain.solve(lesson.own)
    warm = TrainedStartSolver(plain, model).solve(lesson.own)
    if not (cold.converged and warm.converged):
        return gain
    there = cold.nodal_displacement
    return {
        "nodes": len(lesson.own.mesh.nodes),
        "cold_iterations": cold.total_newton_iterations,
        "trained_iterations": warm.total_newton_iterations,
        "cold_seconds": cold.wall_time_s,
        "trained_seconds": warm.wall_time_s,
        "difference": float(
            np.linalg.norm(warm.nodal_displacement - there) / np.linalg.norm(there)
        ),
        "measured": True,
    }


def in_words(seconds: float) -> str:
    return f"{seconds:.0f} s" if seconds < 120.0 else f"{seconds / 60.0:.0f} min"


def register_part_learning(reg: CapabilityRegistry) -> None:
    share = {"type": "number", "minimum": 0.0}
    reg.register(
        CapabilitySpec(
            name=TEACH_SOLVER,
            domain=CapabilityDomain.SURROGATE,
            summary=(
                "Teach the solver your part, so that every later static solve of it takes "
                "a third of the iterations."
            ),
            description=(
                "Solves the part on a coarse mesh under loads around those of its setup, "
                "and on request in other proportions, and learns from them where a solve "
                "ends. From then on the static stress analysis, the part check and the "
                "candidate ranking start there, on any mesh of the part, and still solve "
                "to the same tolerance. Tells after how many solves it has paid off; a dry run "
                "estimates that before anything is spent. A call that would pass the time "
                "limit stops with TRAINING_STOPPED_AT_TIME_LIMIT and keeps its solves: "
                "the same call goes on from there."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "workspace_dir": {"type": "string"},
                    "load_from": {
                        **share,
                        "title": "Smallest load, as a multiple of the part's own",
                        "exclusiveMinimum": 0.0,
                        "maximum": 10.0,
                        "default": 0.2,
                    },
                    "load_to": {
                        **share,
                        "title": "Largest load, as a multiple of the part's own",
                        "exclusiveMinimum": 0.0,
                        "maximum": 100.0,
                        "default": 1.5,
                    },
                    "turn_deg": {
                        **share,
                        "title": "The loads turn by up to (°)",
                        "maximum": 45.0,
                        "default": 15.0,
                    },
                    "shift": {
                        **share,
                        "title": "Loads differ from each other by up to this share",
                        "maximum": 0.9,
                        "default": 0.25,
                        "description": (
                            "For two to four different loads. With more they keep their "
                            "shares."
                        ),
                    },
                    "proportions": {
                        **share,
                        "title": "Length, width and height change by up to this share",
                        "maximum": 0.3,
                        "default": 0.0,
                        "description": (
                            "With 0 the shape stays as it is. Take 0.1 before ranking "
                            "candidates or optimising the shape."
                        ),
                    },
                    "solves": {
                        "type": "integer",
                        "title": "Solves to learn from",
                        "minimum": 8,
                        "maximum": 1000,
                        "description": (
                            "Default: 16, or 5 for each thing that varies. More solves "
                            "make the prediction closer."
                        ),
                    },
                    "held_out": {
                        "type": "integer",
                        "title": "Solves kept back to test it",
                        "minimum": 1,
                        "maximum": 100,
                        "default": 4,
                        "description": "Each is solved with and without the start.",
                    },
                    **PART_MATERIAL_PROPERTIES,
                    "training_nodes": {
                        "type": "integer",
                        "title": "Nodes of the mesh it learns on",
                        "minimum": 200,
                        "maximum": 100_000,
                        "default": 1500,
                        "description": (
                            "A part with a finer mesh is meshed again from its CAD file."
                        ),
                    },
                    "load_steps": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 100,
                        "default": 2,
                    },
                    "seed": {"type": "integer", "minimum": 0, "default": 0},
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.TRAINING_JOB,
            fem_solve_estimate=_solves_to_go,
            dry_run_details=_plan,
            epistemic_scope=(
                "A place to start the solver from, never a result. What is solved from it "
                "carries the claim of the exact solve it is."
            ),
            tags=("surrogate", "3d", "newton", "warm-start", "part"),
        ),
        _teach_solver,
    )


__all__ = (
    "TAUGHT_SOLVER_SCHEMA",
    "TEACH_SOLVER",
    "TIME_SHARE",
    "TRAINED_START",
    "in_words",
    "keep_solve_time",
    "own_part",
    "progress_folder",
    "register_part_learning",
    "taught_model",
    "taught_solver",
)
