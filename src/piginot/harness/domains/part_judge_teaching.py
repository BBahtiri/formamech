"""Teach a judge for the designs of a family, from their files and the project's part.

The part says how every design is held and loaded, and of what material it is. The solver
solves each design once, a neural operator learns the stress in them, and the phase-field
solver breaks some that it has not seen, which gives the error band. A call that runs out of
time keeps what it has done, and the same call goes on from there.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from piginot.contracts import canonical_json_bytes
from piginot.harness.artifacts import ArtifactKind
from piginot.harness.contracts import CapabilityDomain, CapabilitySpec, CostClass
from piginot.harness.domains.banded_answers import percent
from piginot.harness.domains.part_breaking import BREAKING_PROPERTIES, brittle_material
from piginot.harness.domains.part_judging import design_files, total_force
from piginot.harness.domains.part_learning import progress_folder
from piginot.harness.domains.part_load_histories import OpenPart, open_part
from piginot.harness.registry import CapabilityRegistry
from piginot.harness.session import HarnessContext

if TYPE_CHECKING:
    from piginot.cad.skin_3d import Skin3D
    from piginot.contracts import Unit
    from piginot.geometry.mesh3d import CanonicalMesh3D
    from piginot.serving.design_judge_3d import (
        BrokenDesign,
        DesignFamily,
        DesignJudge3D,
        LikelyBreak,
    )
    from piginot.training.design_judge_3d import PassReport
    from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace

TEACH_JUDGE: Final = "surrogate.teach_design_judge_3d"
TAUGHT_JUDGE_SCHEMA: Final = "formamech.taught-design-judge-3d-v1"

#: With fewer designs broken, no band holds for 80 % of designs with 90 % confidence.
_FEWEST_BROKEN: Final = 11
#: From here on it holds for 90 %.
_BROKEN_FOR_90: Final = 22
_FEWEST_LESSONS: Final = 20
#: The operator is taught for about this many batches of four, within these passes.
_BATCHES: Final = 2400
_PASSES: Final = (30, 200)
#: Side of the quadratic elements of a lesson, over the ball the stress is averaged over.
_MESH_TO_BALL: Final = 2.0


def _family(
    part: OpenPart, args: Mapping[str, Any], skins: Sequence[Skin3D]
) -> DesignFamily:
    """How the project's part is held and loaded, for all designs."""
    from piginot.cad.skin_3d import Skin3D
    from piginot.serving.design_judge_3d import BrittleLaw
    from piginot.training.design_family_3d import (
        family_around,
        held_and_loaded,
        holes_of,
    )

    if part.brief is None and not part.loads:
        raise ValueError(
            "the part has no load: state its supports, load and material first "
            "(cad.set_design_brief_3d)"
        )
    material, _ = brittle_material(part, args)
    assert material.tensile_strength_mpa is not None
    law = BrittleLaw(
        material.youngs_modulus_mpa,
        material.poisson_ratio,
        material.toughness_n_per_mm,
        material.tensile_strength_mpa,
    )
    mesh, skin = part.own_mesh, Skin3D.of_mesh(part.own_mesh)

    def triangles(faces: Sequence[Any]) -> dict[str, np.ndarray[Any, Any]]:
        return {
            f: np.asarray(mesh.semantic_face_tags[f])
            for b in faces
            for f in b.face_tags
        }

    for support in part.supports:
        if set(support.components) != {"x", "y", "z"} or any(support.values_mm):
            raise ValueError(
                f"{support.name} holds the part in some directions only. The designs of "
                "a family are clamped at their holes"
            )
    force = total_force(part)
    if not np.linalg.norm(force) > 0.0:
        raise ValueError("the loads of the part add up to nothing")
    x, y, z = (float(v) for v in force)
    family = family_around(
        str(args.get("family_name") or part.ws.root.name),
        holes_of(skin, triangles(part.supports), triangles(part.loads)),
        (x, y, z),
        law,
        np.vstack([skin.vertices, *(s.vertices for s in skins)]),
        intact_within_mm=args.get("intact_within_mm"),
    )
    # The family spreads its load evenly, and the part should do the same.
    even = np.asarray(held_and_loaded(family, mesh)[1][0].traction_mpa)
    for load in part.loads:
        off = np.linalg.norm(np.asarray(load.traction_mpa) - even)
        if off > 0.05 * np.linalg.norm(even):
            raise ValueError(
                "the holes of the part carry different loads. A family has one load, "
                "spread evenly over the walls of its loaded holes"
            )
    return family


@dataclasses.dataclass(frozen=True, slots=True, eq=False)
class _Design:
    path: Path
    sha256: str
    skin: Skin3D

    @property
    def key(self) -> str:
        return self.sha256[:24]


@dataclasses.dataclass(slots=True, eq=False)
class _School:
    """What earlier calls have done for the same family, and what this one adds."""

    ctx: HarnessContext
    folder: Path
    family: DesignFamily
    unit: Unit
    mesh_size_mm: float
    max_nodes: int
    #: Why a design is left out.
    left_out: dict[str, str] = dataclasses.field(default_factory=dict)
    broken: dict[str, dict[str, Any]] = dataclasses.field(default_factory=dict)
    #: Why a design could not be broken.
    not_broken: dict[str, str] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("left_out", "broken", "not_broken"):
            path = self.folder / f"{name}.json"
            if path.is_file():
                setattr(self, name, json.loads(path.read_text("utf-8")))

    def _note(self, name: str) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / f"{name}.json"
        fresh = path.with_suffix(".new")
        fresh.write_text(json.dumps(getattr(self, name), indent=1), encoding="utf-8")
        os.replace(fresh, path)

    def lesson_file(self, design: _Design) -> Path:
        return self.folder / "lessons" / f"{design.key}.npz"

    def mesh(self, design: _Design, size_mm: float) -> CanonicalMesh3D:
        from piginot.cad.importing_3d import import_cad_3d

        return import_cad_3d(design.path, unit=self.unit, mesh_size_mm=size_mm).mesh

    def learn(self, design: _Design) -> None:
        """Solve a design, or note why it can be no lesson."""
        from piginot.cad._errors import CadImportError
        from piginot.serving.design_judge_3d import OtherFamilyError, clear
        from piginot.training.design_family_3d import elastic_lesson

        try:
            cells = self.family.read(design.skin)
            clear(self.family, cells)
            mesh = self.mesh(design, self.mesh_size_mm)
            self.ctx.check_dofs(3 * len(mesh.nodes))
            self.ctx.consume_fem_solves(1)
            lesson = elastic_lesson(self.family, design.key, cells, mesh)
        except (OtherFamilyError, CadImportError) as exc:
            self.left_out[design.key] = str(exc)
            self._note("left_out")
            return
        lesson.save(self.folder / "lessons")

    def break_it(
        self, design: _Design, places: Sequence[LikelyBreak], stop_at: float
    ) -> bool:
        """Break a design where the operator expects it. ``False``: out of time."""
        from piginot.training.design_family_3d import NotBrokenError, break_design

        # The solver makes the mesh finer where it breaks.
        mesh = self.mesh(design, 2.0 * self.mesh_size_mm)
        self.ctx.consume_fem_solves(1)
        began = time.perf_counter()
        try:
            found = break_design(
                self.family,
                design.key,
                mesh,
                max_nodes=self.max_nodes,
                starts_near_mm=[p.at_mm for p in places],
                stop_at=stop_at,
            )
        except NotBrokenError as exc:
            self.not_broken[design.key] = str(exc)
            self._note("not_broken")
            return True
        if found is None:
            return False
        self.broken[design.key] = {
            "load_factor": found.load_factor,
            "at_mm": list(found.at_mm),
            "seconds": time.perf_counter() - began,
        }
        self._note("broken")
        return True

    def broken_design(self, key: str) -> BrokenDesign:
        from piginot.serving.design_judge_3d import BrokenDesign

        kept = self.broken[key]
        x, y, z = kept["at_mm"]
        return BrokenDesign(key, kept["load_factor"], (x, y, z))


@dataclasses.dataclass(frozen=True, slots=True, eq=False)
class _Lessons:
    """A call, read from the project and its arguments."""

    ws: Workbench3DWorkspace
    school: _School
    designs: tuple[_Design, ...]
    to_break: int
    seed: int
    passes: int | None

    def known(self, d: _Design) -> bool:
        return d.key in self.school.left_out or self.school.lesson_file(d).is_file()

    def held_back(self, keys: Sequence[str]) -> list[str]:
        """Those that the operator does not learn from, whatever order the files have."""
        mixed = sorted(
            keys, key=lambda k: hashlib.sha256(f"{self.seed} {k}".encode()).digest()
        )
        return mixed[: self.to_break]

    @property
    def fem_solves(self) -> int:
        """That are still to be done."""
        lessons = sum(not self.known(d) for d in self.designs)
        tried = len(self.school.broken) + len(self.school.not_broken)
        return lessons + max(self.to_break - tried, 0)


def _read(ctx: HarnessContext, args: Mapping[str, Any]) -> _Lessons:
    from piginot.cad._errors import CadImportError
    from piginot.cad.skin_3d import read_stl
    from piginot.contracts import Unit

    folder = args.get("workspace_dir") or ctx.state_kv.get(
        "last_3d_workspace", "study_3d"
    )
    part = open_part(ctx, {**args, "workspace_dir": folder})
    unit = Unit(str(args.get("unit", "mm")))
    designs: dict[str, _Design] = {}
    for path in design_files(ctx, args):
        ctx.record_input(path, ArtifactKind.CAD_FILE)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        try:
            skin = read_stl(path, unit)
        except CadImportError as exc:
            raise ValueError(f"{path.name} cannot be used: {exc.message}") from exc
        designs.setdefault(digest, _Design(path, digest, skin))
    to_break = int(args.get("broken", _BROKEN_FOR_90))
    least = to_break + _FEWEST_LESSONS
    if len(designs) < least:
        raise ValueError(
            f"{len(designs)} different designs are too few: {to_break} are kept back to "
            f"test the judge, and it learns from {_FEWEST_LESSONS} or more. Give at least "
            f"{least}. A few hundred make a good judge"
        )
    family = _family(part, args, [d.skin for d in designs.values()])
    size = float(args.get("mesh_size_mm", _MESH_TO_BALL * family.ball_mm))
    max_nodes = int(args.get("max_nodes", 60_000))
    binding = {
        "schema": TAUGHT_JUDGE_SCHEMA,
        "family": family.document(),
        "unit": unit.value,
        "mesh_size_mm": size,
        "max_nodes": max_nodes,
    }
    digest = hashlib.sha256(canonical_json_bytes(binding)).hexdigest()
    school = _School(
        ctx,
        progress_folder(ctx) / f"judge-{digest[:16]}",
        family,
        unit,
        size,
        max_nodes,
    )
    return _Lessons(
        part.ws,
        school,
        tuple(designs.values()),
        to_break,
        int(args.get("seed", 0)),
        None if args.get("passes") is None else int(args["passes"]),
    )


def _solves_to_go(ctx: HarnessContext, args: Mapping[str, Any]) -> int:
    return _read(ctx, args).fem_solves


def _plan(ctx: HarnessContext, args: Mapping[str, Any]) -> dict[str, Any]:
    """What a dry run says."""
    call = _read(ctx, args)
    family = call.school.family
    return {
        "designs": len(call.designs),
        "solved_already": sum(call.known(d) for d in call.designs),
        "to_break": call.to_break,
        "broken_already": len(call.school.broken),
        "mesh_size_mm": call.school.mesh_size_mm,
        "grid_cells": list(family.grid.cells),
        "cell_mm": family.grid.cell_mm,
        "holes": [
            {
                "name": h.name,
                "diameter_mm": 2.0 * h.radius_mm,
                "loaded": h.loaded,
            }
            for h in family.holes
        ],
        "force_n": list(family.loads[0].force_n),
    }


def _stopped(call: _Lessons, passes: tuple[int, int], what: str) -> Exception:
    from piginot.training.parametric_3d_progress import TrainingStoppedAtTimeLimit

    school = call.school
    return TrainingStoppedAtTimeLimit(
        f"the time for one call ran out while {what}",
        {
            "designs_solved": sum(call.known(d) for d in call.designs),
            "designs_total": len(call.designs),
            "epochs_done": passes[0],
            "epochs_total": passes[1],
            "designs_broken": len(school.broken),
            "designs_to_break": call.to_break,
        },
    )


def _teach_judge(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
    from piginot.serving.design_judge_3d import (
        DesignJudge3D,
        JudgeBand,
        clear,
        likely_breaks,
        look,
    )
    from piginot.training.design_family_3d import crack_length_mm
    from piginot.training.design_judge_3d import (
        DesignLesson,
        JudgeTraining,
        teach_operator,
    )

    began = time.perf_counter()
    call = _read(ctx, args)
    school = call.school
    ctx.require_fem_solves(call.fem_solves)
    slowest = 0.0
    for design in call.designs:
        if call.known(design):
            continue
        started = time.perf_counter()
        if started + slowest > ctx.stop_at:
            raise _stopped(call, (0, 1), "the designs were solved")
        school.learn(design)
        slowest = max(slowest, time.perf_counter() - started)
    by_key = {d.key: d for d in call.designs}
    usable = [k for k in by_key if k not in school.left_out]
    if len(usable) < call.to_break + _FEWEST_LESSONS:
        why = "; ".join(sorted({*school.left_out.values()})[:3])
        raise ValueError(
            f"only {len(usable)} of the {len(by_key)} designs belong to the family. Of "
            f"the others: {why}"
        )
    lessons = {
        k: DesignLesson.load(school.lesson_file(by_key[k])) for k in sorted(usable)
    }
    apart = call.held_back(list(lessons))
    learned = [x for k, x in lessons.items() if k not in set(apart)]
    unseen = [lessons[k] for k in apart]
    passes = call.passes or min(
        max(math.ceil(_BATCHES / math.ceil(len(learned) / 4)), _PASSES[0]), _PASSES[1]
    )
    training = JudgeTraining(passes=passes, seed=call.seed)

    def on_pass(report: PassReport) -> None:
        ends = time.perf_counter() + report.seconds
        if report.number < passes and ends > ctx.stop_at:
            raise _stopped(call, (report.number, passes), "the operator was taught")

    keep = hashlib.sha256(
        canonical_json_bytes([sorted(lessons), apart, dataclasses.asdict(training)])
    ).hexdigest()
    taught = teach_operator(
        school.family,
        learned,
        unseen,
        training,
        keep_at=school.folder / f"operator-{keep[:16]}.safetensors",
        on_pass=on_pass,
    )
    values, _ = look(taught.network, [x.design for x in unseen])
    places = {
        x.name: likely_breaks(school.family, x.design, v[0])
        for x, v in zip(unseen, values, strict=True)
    }
    slowest, before = 0.0, len(school.broken) + len(school.not_broken)
    for key in apart:
        if key in school.broken or key in school.not_broken:
            continue
        started = time.perf_counter()
        if started + slowest > ctx.stop_at or not school.break_it(
            by_key[key], places[key], ctx.stop_at
        ):
            tried = len(school.broken) + len(school.not_broken)
            if tried == before and started - began < 60.0:
                raise ValueError(
                    "breaking one design takes longer than a call may: allow longer "
                    "calls (--max-call-seconds), or give fewer max_nodes"
                )
            raise _stopped(call, (passes, passes), "designs were broken to test it")
        slowest = max(slowest, time.perf_counter() - started)
    tested = [k for k in apart if k in school.broken]
    if len(tested) < _FEWEST_BROKEN:
        why = next(iter(school.not_broken.values()), "")
        raise ValueError(
            f"only {len(tested)} of {len(apart)} designs could be broken, too few for an "
            f"error band. The solver says: {why}. Give more max_nodes"
        )
    highest = {
        x.name: float(v[0][clear(school.family, x.design)].max())
        for x, v in zip(unseen, values, strict=True)
    }
    band = JudgeBand.of(
        [school.broken_design(k) for k in tested],
        [highest[k] for k in tested],
        [places[k] for k in tested],
        coverage=0.9 if len(tested) >= _BROKEN_FOR_90 else 0.8,
    )
    judge = DesignJudge3D(
        school.family,
        taught.network,
        taught.shapes,
        band,
        {
            "lessons": len(learned),
            "source": "elastic solves by FormaMech",
            # With which a design is broken as those were that the band is from.
            "solver": {
                "max_nodes": school.max_nodes,
                "length_scale_lc_mm": crack_length_mm(school.family.law),
            },
        },
    )
    names = {d.key: d.path.stem for d in call.designs}
    learned_n = float(np.linalg.norm(school.family.loads[0].force_n))
    test = [
        {
            "name": names[k],
            "solver_n": learned_n * school.broken_design(k).load_factor,
            "judge_n": learned_n * band.stress_factor / highest[k],
            "off_mm": min(
                math.dist(p.at_mm, school.broken_design(k).at_mm) for p in places[k]
            ),
        }
        for k in tested
    ]
    ctx.record_artifact(judge.save(call.ws.design_judge_dir))
    ctx.state_kv["last_judged_workspace"] = ctx.relative_path(call.ws.root)
    ctx.set_receipt(judge.sha256)
    return _told(ctx, call, judge, taught.passes, test, time.perf_counter() - began)


def _told(
    ctx: HarnessContext,
    call: _Lessons,
    judge: DesignJudge3D,
    passes: Sequence[PassReport],
    tested: Sequence[Mapping[str, Any]],
    seconds: float,
) -> dict[str, Any]:
    """What the judge is good for."""
    school, band = call.school, judge.band
    names = {d.key: d.path.stem for d in call.designs}
    wide = math.exp(band.log_width) - 1.0
    warnings = []
    if school.left_out:
        warnings.append(
            f"{len(school.left_out)} designs are not of the family and were left out."
        )
    if school.not_broken:
        warnings.append(
            f"{len(school.not_broken)} designs could not be broken and do not count in the "
            f"error band. The solver says: {next(iter(school.not_broken.values()))}."
        )
    if wide > 0.5:
        warnings.append(
            "The error band is wide. More designs to learn from make it narrower."
        )
    if band.one_place_right < 0.8:
        warnings.append(
            "The judge often names another place than the one where a design breaks, so "
            "the crack solve will search for it."
        )
    return {
        "schema": TAUGHT_JUDGE_SCHEMA,
        "workspace_dir": ctx.relative_path(call.ws.root),
        "meaning": (
            f"The judge learned from {judge.about['lessons']} designs. Of "
            f"{band.designs} others that the solver broke, half came out within "
            f"{percent(band.median_error)} of its load, and {percent(band.one_place_right)}"
            " broke within 10 mm of a place that the judge named. It now ranks designs of "
            "this family without a solve."
        ),
        "judge": {
            "family": school.family.name,
            "sha256": judge.sha256,
            "band": {
                "lower": math.exp(-band.log_width) - 1.0,
                "upper": wide,
                "coverage": band.coverage,
                "confidence": band.confidence,
                "designs": band.designs,
                "median_error": band.median_error,
                "first_place_right": band.first_place_right,
                "one_place_right": band.one_place_right,
            },
        },
        "tested": list(tested),
        "left_out": [
            {"name": names[k], "because": why}
            for k, why in sorted(school.left_out.items())
            if k in names
        ],
        "passes": [
            {
                "number": p.number,
                "median_error": p.median_error,
                "place_right": p.place_right,
            }
            for p in passes
        ],
        "seconds": seconds,
        "warnings": warnings,
        "limits": [
            "The judge knows designs that are held and loaded at the same holes as this "
            "part, of the same material. It says so when it is asked about another one.",
            "Its error is measured against the phase-field solver, not against tests of "
            "real parts.",
        ],
    }


def register_part_judge_teaching(reg: CapabilityRegistry) -> None:
    material = (
        "youngs_modulus_mpa",
        "poisson_ratio",
        "tensile_strength_mpa",
        "fracture_toughness_kic_mpa_sqrt_m",
        "fracture_toughness_gc_n_per_mm",
    )
    reg.register(
        CapabilitySpec(
            name=TEACH_JUDGE,
            domain=CapabilityDomain.SURROGATE,
            summary=(
                "Teach a judge that says of any design of your part, from its shape alone, "
                "at which load it breaks and where."
            ),
            description=(
                "For a brittle part of which you have many designs, held and loaded at the "
                "same holes, such as the results of a topology optimisation. The part of "
                "the project gives the holes, the load and the material. Each design is "
                "solved once, a neural operator learns the stress in them, and the "
                "phase-field solver breaks some designs that it has not seen, which gives "
                "the error band. surrogate.judge_designs_3d then ranks new designs "
                "without a solve. It takes about a minute for each design to "
                "learn from and some minutes for each one to break. A call that would pass "
                "the time limit stops with TRAINING_STOPPED_AT_TIME_LIMIT and keeps what "
                "is done: the same call goes on from there."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "workspace_dir": {
                        "type": "string",
                        "description": (
                            "The part whose design brief says how the designs are held "
                            "and loaded."
                        ),
                    },
                    "designs": {
                        "type": "array",
                        "title": "Design files (STL), or folders of them",
                        "items": {"type": "string"},
                        "minItems": 1,
                        "description": (
                            "In the place of the project's part. A few hundred make a "
                            "good judge."
                        ),
                    },
                    "unit": {
                        "type": "string",
                        "title": "Unit of the STL files",
                        "enum": ["mm", "cm", "m"],
                        "default": "mm",
                    },
                    "family_name": {
                        "type": "string",
                        "title": "Name of the family",
                        "description": "Default: the name of the part's folder.",
                    },
                    **{k: BREAKING_PROPERTIES[k] for k in material},
                    "intact_within_mm": {
                        "type": "number",
                        "title": "Stays whole around the holes (mm)",
                        "exclusiveMinimum": 0.0,
                        "description": (
                            "How far around the holes no crack forms, because a bolt or "
                            "a pin presses there. Default: the radius of the smallest "
                            "hole."
                        ),
                    },
                    "broken": {
                        "type": "integer",
                        "title": "Designs to break as a test",
                        "minimum": _FEWEST_BROKEN,
                        "maximum": 200,
                        "default": _BROKEN_FOR_90,
                        "description": (
                            "They are kept back from the lessons. From 22 on, the error "
                            "band holds for 90 % of designs, and for 80 % below."
                        ),
                    },
                    "mesh_size_mm": {
                        "type": "number",
                        "title": "Mesh size of the lessons (mm)",
                        "exclusiveMinimum": 0.0,
                        "description": (
                            "Default: twice the length over which the stress is averaged, "
                            "which follows from the material."
                        ),
                    },
                    "max_nodes": {
                        "type": "integer",
                        "title": "Most nodes of a crack solve",
                        "minimum": 1000,
                        "maximum": 400_000,
                        "default": 60_000,
                    },
                    "passes": {
                        "type": "integer",
                        "title": "Passes over the lessons",
                        "minimum": 1,
                        "maximum": 1000,
                        "description": "Default: 30 to 200, more for fewer lessons.",
                    },
                    "seed": {"type": "integer", "minimum": 0, "default": 0},
                },
                "required": ["designs"],
                "additionalProperties": False,
            },
            cost_class=CostClass.TRAINING_JOB,
            fem_solve_estimate=_solves_to_go,
            dry_run_details=_plan,
            epistemic_scope=(
                "An estimate with an error band against the phase-field solver, for "
                "designs of the family. Not an experimental validation."
            ),
            tags=(
                "surrogate",
                "3d",
                "fracture",
                "brittle",
                "designs",
                "neural-operator",
                "training",
                "conformal",
            ),
        ),
        _teach_judge,
    )


__all__ = (
    "TAUGHT_JUDGE_SCHEMA",
    "TEACH_JUDGE",
    "register_part_judge_teaching",
)
