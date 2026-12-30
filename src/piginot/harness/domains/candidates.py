"""Rank candidate 3D parts against the design brief of the current part.

``design.rank_candidates_3d`` checks several candidates (variants drawn from the built-in
parametric families, STEP files from the project, and the current part) against one
brief, each solved as in ``certify.check_part_3d``, and ranks them.
``design.adopt_candidate_3d`` turns one ranked candidate into a workspace of its own with
the brief applied, so the Analysis, Certify and export pages work on it at once.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from piginot.harness.artifacts import ArtifactKind
from piginot.harness.contracts import CapabilityDomain, CapabilitySpec, CostClass
from piginot.harness.domains.part_brief import (
    CORNER_RADIUS,
    PEAK_CHECK,
    finer_mesh_of,
    requirement_in,
)
from piginot.harness.domains.part_learning import TRAINED_START, taught_solver
from piginot.harness.registry import CapabilityRegistry
from piginot.harness.session import HarnessContext

if TYPE_CHECKING:
    from piginot.certify.candidate_ranking import CandidateResult

FAMILIES: tuple[str, ...] = (
    "parametric-holed-block",
    "parametric-l-bracket",
    "parametric-mounting-lug",
)
MAX_CANDIDATES = 24
# A call may use this share of the per-call wall-time ceiling before the run stops
# starting new candidates and reports the rest as skipped.
TIME_SHARE = 0.85


def _slug(text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_\-]+", "-", text).strip("-")
    return cleaned or "candidate"


def candidate_workspace(args: Mapping[str, Any]) -> str:
    """The workspace design.adopt_candidate_3d takes a candidate into, as a project path."""
    raw = args.get("target_workspace_dir")
    if isinstance(raw, str) and raw.strip():
        return raw
    return f"study_3d_{_slug(str(args['candidate_id']))}"


def _workspace(ctx: HarnessContext, args: Mapping[str, Any]) -> Any:
    from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace

    return Workbench3DWorkspace(
        ctx.resolve_path(
            str(
                args.get(
                    "workspace_dir", ctx.state_kv.get("last_3d_workspace", "study_3d")
                )
            )
        )
    )


def _family_spec(family: str, mesh_size_mm: float) -> Any:
    from piginot.cad.parametric_3d import (
        default_holed_block_3d_spec,
        default_l_bracket_3d_spec,
        default_mounting_lug_3d_spec,
    )

    if family == "parametric-holed-block":
        return default_holed_block_3d_spec(mesh_size_mm=mesh_size_mm)
    if family == "parametric-l-bracket":
        return default_l_bracket_3d_spec(mesh_size_mm=mesh_size_mm)
    if family == "parametric-mounting-lug":
        return default_mounting_lug_3d_spec(mesh_size_mm=mesh_size_mm)
    raise ValueError(
        f"unknown parametric family {family!r}; choose one of {list(FAMILIES)}"
    )


@dataclass(frozen=True, slots=True)
class MadeVersion:
    """A version of the part of the workspace that the calling step has made."""

    candidate_id: str
    label: str
    step: Path
    parameters: Mapping[str, float]


def _rank(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
    return rank_versions(ctx, args, started=time.monotonic())


def rank_versions(
    ctx: HarnessContext,
    args: Mapping[str, Any],
    *,
    started: float,
    made: Sequence[MadeVersion] = (),
    more: Mapping[str, Any] | None = None,
    more_from: Callable[[Sequence[CandidateResult]], Mapping[str, Any]] | None = None,
) -> Mapping[str, Any]:
    """Checks and ranks candidates, for ``design.rank_candidates_3d`` and the steps that
    make versions of the part. ``more`` is written into the ranking as well, and so is what
    ``more_from`` says about the solved candidates."""
    from piginot.cad.importing_3d import classify_faces_by_bbox, import_cad_3d
    from piginot.cad.parametric_3d import sample_parametric_cad_3d_doe
    from piginot.certify.candidate_ranking import (
        CandidateInput,
        SelectorError,
        rank_candidates,
        selectors_from_roles,
        setup_from_roles,
    )
    from piginot.certify.part_check import face_areas_mm2
    from piginot.certify.peak_stress_3d import finer_from_step
    from piginot.contracts import canonical_json_bytes
    from piginot.mcp.brep_sensitivity import _mesh_volume_mm3
    from piginot.ui.workbench_3d.brief_3d import (
        BriefError,
        brief_at_same_place,
        brief_in_sync,
        changed_load_notes,
        load_design_brief,
    )

    ws = _workspace(ctx, args)
    mesh = ws.load_mesh()
    preview = ws.load_preview()
    if mesh is None or preview is None:
        raise FileNotFoundError(
            "no 3D mesh in this workspace; call cad.import_3d or cad.generate_sample_3d first"
        )
    loaded = load_design_brief(ws)
    if loaded is None:
        raise FileNotFoundError(
            "no design brief for the imported part; call cad.set_design_brief_3d "
            "to state the clamped faces, the loads and the material"
        )
    brief, brief_doc = loaded
    if not brief_in_sync(ws, brief_doc):
        raise BriefError(
            "the supports and loads of this part were changed after the brief was "
            "saved, so the brief no longer describes what would be solved; call "
            "cad.set_design_brief_3d again"
        )

    mesh_size = float(args.get("mesh_size_mm", 6.0))
    include_current = bool(args.get("include_current", True))
    families = list(args.get("families") or [])
    step_paths = [str(p) for p in (args.get("step_paths") or [])]
    max_candidates = int(args.get("max_candidates", 16))
    held_out = bool(args.get("held_out", True))
    rank_by = str(args.get("rank_by", "lightest"))
    if rank_by not in ("lightest", "safety_factor", "sf_per_volume"):
        raise ValueError(
            "rank_by must be one of lightest, safety_factor, sf_per_volume"
        )

    wanted = (
        int(include_current)
        + len(made)
        + len(step_paths)
        + sum(int(f.get("count", 2)) for f in families)
    )
    if wanted < 1:
        raise ValueError(
            "nothing to rank: include the current part, name a family or list STEP files"
        )
    if wanted > min(max_candidates, MAX_CANDIDATES):
        raise ValueError(
            f"{wanted} candidates requested, but max_candidates is "
            f"{min(max_candidates, MAX_CANDIDATES)}; ask for fewer or raise it "
            f"(at most {MAX_CANDIDATES})"
        )

    out_raw = args.get("output_dir")
    out_dir = (
        ctx.resolve_path(str(out_raw))
        if isinstance(out_raw, str) and out_raw.strip()
        else ws.root / "candidates_3d"
    )
    kinds_ref = {
        str(g["face_tag"]): str(g.get("kind", "unknown"))
        for g in preview["face_groups"]
    }
    bbox_ref = {
        str(k): [str(t) for t in v] for k, v in preview["bbox_classification"].items()
    }

    candidates: list[CandidateInput] = []
    if include_current:
        step_name = preview.get("step_file")
        candidates.append(
            CandidateInput(
                candidate_id="current",
                label="Current part",
                source="current",
                mesh=mesh,
                bbox_classification=bbox_ref,
                face_kinds=kinds_ref,
                volume_mm3=_mesh_volume_mm3(mesh),
                step_file=None
                if not step_name
                else ctx.relative_path(ws.geometry_dir / str(step_name)),
                setup=setup_from_roles(mesh, [f.document() for f in brief.faces]),
                matched_by="place",
                finer=partial(finer_mesh_of, ctx, ws, mesh),
            )
        )

    selectors, no_selectors = None, None
    if len(candidates) < wanted:
        try:
            selectors = selectors_from_roles(
                [f.document() for f in brief.faces],
                bbox_ref,
                kinds_ref,
                face_areas_mm2(mesh),
            )
        except SelectorError as exc:
            if families:
                raise
            no_selectors = str(exc)

    taken: set[str] = {c.candidate_id for c in candidates}
    for family_entry in families:
        family = str(family_entry.get("family", ""))
        count = int(family_entry.get("count", 2))
        seed = int(family_entry.get("seed_offset", 1))
        spec = _family_spec(family, mesh_size)
        step_dir = out_dir / "steps" / f"{spec.name}-s{seed}"
        doe = sample_parametric_cad_3d_doe(
            spec, count=count, seed_offset=seed, step_dir=step_dir
        )
        for k, inst in enumerate(doe.instances):
            cid = f"{spec.name}-s{seed}-v{k:03d}"
            if cid in taken:
                raise ValueError(
                    f"{family} with seed_offset {seed} is listed twice; give each entry its own seed_offset"
                )
            taken.add(cid)
            imp = inst.imported
            candidates.append(
                CandidateInput(
                    candidate_id=cid,
                    label=f"{spec.name} #{k + 1}",
                    source="family",
                    mesh=imp.mesh,
                    bbox_classification=classify_faces_by_bbox(imp),
                    face_kinds={f.name: f.kind for f in imp.faces},
                    volume_mm3=float(imp.volume_mm3),
                    parameters=dict(inst.parameters),
                    step_file=ctx.relative_path(step_dir / f"{inst.instance_id}.step"),
                    finer=partial(
                        finer_from_step,
                        step_dir / f"{inst.instance_id}.step",
                        imp.mesh,
                        mesh_size_mm=mesh_size,
                    ),
                )
            )
    versions = list(made)
    taken.update(v.candidate_id for v in made)
    for raw in step_paths:
        path = ctx.resolve_path(raw)
        if not path.is_file():
            raise FileNotFoundError(f"STEP file not found in the workspace: {raw}")
        ctx.record_input(path, ArtifactKind.CAD_FILE)
        cid = f"step-{_slug(path.stem)}"
        n = 2
        while cid in taken:
            cid = f"step-{_slug(path.stem)}-{n}"
            n += 1
        taken.add(cid)
        versions.append(MadeVersion(cid, path.stem, path, {}))
    for version in versions:
        path = version.step
        try:
            imp = import_cad_3d(path, mesh_size_mm=mesh_size)
        except Exception as exc:  # the file is the caller's input, so say which one
            raise ValueError(
                f"could not import {ctx.relative_path(path)}: {exc}"
            ) from exc
        try:
            there, found = brief_at_same_place(brief, mesh, imp.mesh)
            setup = replace(
                setup_from_roles(imp.mesh, [f.document() for f in there.faces]),
                notes=tuple(changed_load_notes(brief, mesh, there, imp.mesh, found)),
            )
        except BriefError:
            setup = None  # another part, which is matched by its sides
        candidates.append(
            CandidateInput(
                candidate_id=version.candidate_id,
                label=version.label,
                source="step",
                mesh=imp.mesh,
                bbox_classification=classify_faces_by_bbox(imp),
                face_kinds={f.name: f.kind for f in imp.faces},
                volume_mm3=float(imp.volume_mm3),
                parameters=dict(version.parameters),
                step_file=ctx.relative_path(path),
                setup=setup,
                matched_by="side" if setup is None else "place",
                finer=partial(finer_from_step, path, imp.mesh, mesh_size_mm=mesh_size),
            )
        )

    requirement = requirement_in(ctx, args, brief)
    ctx.record_resolved_argument("brief_sha256", str(brief_doc["brief_sha256"]))

    def precheck(candidate_mesh: Any) -> str | None:
        try:
            ctx.check_dofs(len(candidate_mesh.nodes) * 3)
            ctx.check_mesh_3d(candidate_mesh)
        except ValueError as exc:
            return str(exc)
        return None

    material = brief.material
    report = rank_candidates(
        candidates,
        selectors=selectors,
        no_selectors=no_selectors,
        youngs_modulus_mpa=material.youngs_modulus_mpa,
        poisson_ratio=material.poisson_ratio,
        density_g_per_cm3=material.density_g_per_cm3,
        requirement=requirement,
        held_out=held_out,
        rank_by=rank_by,  # type: ignore[arg-type]
        load_steps=int(args.get("load_steps", 2)),
        charge=ctx.consume_fem_solves,
        backend=taught_solver(ctx, ws, args),
        precheck=precheck,
        deadline=started + TIME_SHARE * ctx.harness.seconds_per_call,
        provenance={
            "brief_sha256": str(brief_doc["brief_sha256"]),
            "geometry_id": brief.geometry_id,
        },
        material_name=material.name,
        extra_document={
            "mesh_size_mm": mesh_size,
            "material_brief": material.document(),
            "brief_sha256": str(brief_doc["brief_sha256"]),
            **(more or {}),
        },
        extra_from=more_from,
        peak_check=str(args.get("peak_check", "auto")),  # type: ignore[arg-type]
        max_nodes=ctx.max_dofs // 3,
    )

    with ctx.writing_results():
        out_dir.mkdir(parents=True, exist_ok=True)
        ranking_path = out_dir / "ranking.json"
        ranking_path.write_bytes(canonical_json_bytes(report.document) + b"\n")
        csv_path = out_dir / "ranking.csv"
        csv_path.write_text(report.csv_text(), encoding="utf-8")
        ctx.record_artifact(ranking_path)
        ctx.record_artifact(csv_path)
        steps_dir = out_dir / "steps"
        if steps_dir.is_dir():
            for step in sorted(steps_dir.rglob("*.step")):
                ctx.record_artifact(step)
        ctx.set_receipt(report.receipt_sha256)
    doc = dict(report.document)
    doc["ranking_path"] = ctx.relative_path(ranking_path)
    doc["csv_path"] = ctx.relative_path(csv_path)
    doc["workspace_dir"] = ctx.relative_path(ws.root)
    if steps_dir.is_dir():
        doc["steps_dir"] = ctx.relative_path(steps_dir)
    return doc


def _adopt(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
    from piginot.certify.candidate_ranking import (
        CANDIDATE_RANKING_SCHEMA,
        CandidateMismatch,
        FaceSelectors,
        build_candidate_setup,
        ranking_receipt,
    )
    from piginot.ui.workbench_3d.brief_3d import (
        BriefError,
        DesignBrief3D,
        FaceRole,
        MaterialBrief,
        apply_design_brief,
        brief_at_same_place,
        changed_load_notes,
        cycles_from,
        load_design_brief,
    )
    from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace

    ref = _workspace(ctx, args)
    raw_path = args.get("ranking_path")
    ranking_path = (
        ctx.resolve_path(str(raw_path))
        if isinstance(raw_path, str) and raw_path.strip()
        else ref.root / "candidates_3d" / "ranking.json"
    )
    if not ranking_path.is_file():
        raise FileNotFoundError(
            "no ranking to take a candidate from; call design.rank_candidates_3d first"
        )
    doc = json.loads(ranking_path.read_text(encoding="utf-8"))
    if doc.get("schema") != CANDIDATE_RANKING_SCHEMA:
        raise ValueError("that file is not a candidate ranking")
    if ranking_receipt(doc) != str(doc.get("receipt_sha256")):
        raise BriefError(
            "the ranking file was changed after it was made (its receipt does not match)"
        )
    cid = str(args["candidate_id"])
    cand = next(
        (c for c in doc["candidates"] if str(c.get("candidate_id")) == cid), None
    )
    if cand is None:
        ids = ", ".join(str(c.get("candidate_id")) for c in doc["candidates"])
        raise ValueError(
            f"no candidate {cid!r} in this ranking; its candidates are: {ids}"
        )
    if cand.get("source") == "current":
        raise ValueError("that candidate is the part already in the workspace")
    if cand.get("verdict") in ("UNMATCHED", "SKIPPED"):
        raise ValueError(
            f"candidate {cid!r} was not checked ({cand.get('verdict')}): "
            + "; ".join(str(r) for r in cand.get("reasons", ()))
        )
    step_file = cand.get("step_file")
    if not step_file:
        raise FileNotFoundError(f"candidate {cid!r} has no STEP file recorded")
    step = ctx.resolve_path(str(step_file))
    if not step.is_file():
        raise FileNotFoundError(
            f"the STEP file of candidate {cid!r} is gone: {step_file}"
        )
    by_place = cand.get("matched_by") == "place"
    had = load_design_brief(ref) if by_place else None
    part = ref.load_mesh() if by_place else None
    if by_place and (
        had is None
        or part is None
        or str(had[1].get("brief_sha256")) != str(doc.get("brief_sha256"))
    ):
        raise BriefError(
            "the part or its brief changed after this ranking, so the brief cannot be "
            "carried over; call design.rank_candidates_3d again"
        )

    ctx.record_input(step, ArtifactKind.CAD_FILE)
    ws = Workbench3DWorkspace(ctx.resolve_path(candidate_workspace(args)))
    ws.import_step_path(step, mesh_size_mm=float(doc["mesh_size_mm"]))
    preview = ws.load_preview()
    mesh = ws.load_mesh()
    if preview is None or mesh is None:
        raise FileNotFoundError("the candidate could not be imported")
    if by_place and had is not None and part is not None:
        there, found = brief_at_same_place(had[0], part, mesh)
        faces = there.faces
        loads = changed_load_notes(had[0], part, there, mesh, found)
    else:
        try:
            setup = build_candidate_setup(
                mesh,
                {
                    str(k): [str(t) for t in v]
                    for k, v in preview["bbox_classification"].items()
                },
                FaceSelectors.from_document(doc["selectors"]),
            )
        except CandidateMismatch as exc:
            raise BriefError(f"the brief does not fit this candidate: {exc}") from exc
        faces = tuple(FaceRole.from_document(r) for r in setup.roles)
        loads = list(setup.notes)
    material = MaterialBrief.from_document(doc["material_brief"])
    brief = DesignBrief3D(
        geometry_id=str(preview["geometry_id"]),
        faces=faces,
        material=material,
        safety_factor_target=float(doc["requirement"]["safety_factor_target"]),
        load_cycles=cycles_from(doc["requirement"].get("load_cycles"), material),
    )
    brief_doc = apply_design_brief(ws, brief)
    ctx.state_kv["last_3d_workspace"] = ctx.relative_path(ws.root)
    ctx.record_artifact(ws.root / "design_brief_3d.json")
    ctx.record_artifact(ws.preview_path)
    ctx.record_artifact(ws.mesh_path)
    ctx.set_receipt(str(brief_doc["brief_sha256"]))
    same_mesh = cand.get("mesh_id") in (None, mesh.mesh_id)
    return {
        "workspace_dir": ctx.relative_path(ws.root),
        "candidate_id": cid,
        "geometry_id": preview["geometry_id"],
        "mesh_matches_ranking": bool(same_mesh),
        "clamped_faces": [f.face_tag for f in faces if f.role != "loaded"],
        "loaded_faces": [f.face_tag for f in faces if f.role == "loaded"],
        "ranked_safety_factor": cand.get("safety_factor"),
        "ranked_verdict": cand.get("verdict"),
        "ranking_receipt_sha256": doc.get("receipt_sha256"),
        "brief": brief_doc,
        "warnings": loads,
        "note": (
            "The candidate is imported and the brief of the ranking is applied to it, "
            "so certify.check_part_3d and fem.solve_3d_solid work on it now. The ranked "
            "safety factor is only a claim about it until that check is run here."
        ),
    }


def _register(reg: CapabilityRegistry) -> None:
    reg.register(
        CapabilitySpec(
            name="design.rank_candidates_3d",
            domain=CapabilityDomain.OPTIMIZE,
            summary="Check several candidate parts against the design brief and rank them.",
            description=(
                "Takes the design brief of the current part and checks candidates against "
                "it: variants drawn from the built-in parametric families, STEP files in "
                "the project and, optionally, the current part. A changed version of the "
                "part is matched by the place of each briefed face, any other one by the "
                "bounding-box side it is on (x_min ... z_max); a candidate with no face "
                "there is reported UNMATCHED and not solved, never guessed. "
                "Each matched candidate is solved as in "
                "certify.check_part_3d (1 exact solve, or 3 with the held-out loads), with "
                "the brief's material, allowable stress and safety-factor target. The "
                "result ranks PASS before NEAR_MISS, UNPROVEN and FAIL, then by the chosen "
                "criterion, reports the safety factor, the held-out minimum, the volume, "
                "the safety factor per cm3, the face count and the share of planar, "
                "cylindrical and conical faces, and writes ranking.json (with a receipt) "
                "and ranking.csv. The leading part then gets the full check, with its peak "
                "stress followed onto finer meshes (2 to 6 more solves) and the certificate "
                "of its energy, and when that costs it the lead, so does the next one. It "
                "also reports how many certified parts the run found per exact solve."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "workspace_dir": {"type": "string"},
                    "include_current": {"type": "boolean", "default": True},
                    "families": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["family"],
                            "properties": {
                                "family": {"type": "string", "enum": list(FAMILIES)},
                                "count": {
                                    "type": "integer",
                                    "minimum": 1,
                                    "maximum": 12,
                                    "default": 2,
                                },
                                "seed_offset": {
                                    "type": "integer",
                                    "minimum": 0,
                                    "maximum": 10000,
                                    "default": 1,
                                },
                            },
                            "additionalProperties": False,
                        },
                        "maxItems": 6,
                    },
                    "step_paths": {
                        "type": "array",
                        "items": {"type": "string"},
                        "maxItems": MAX_CANDIDATES,
                    },
                    "mesh_size_mm": {
                        "type": "number",
                        "minimum": 2.0,
                        "maximum": 30.0,
                        "default": 6.0,
                    },
                    "held_out": {"type": "boolean", "default": True},
                    "rank_by": {
                        "type": "string",
                        "enum": ["lightest", "safety_factor", "sf_per_volume"],
                        "default": "lightest",
                    },
                    "max_candidates": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": MAX_CANDIDATES,
                        "default": 16,
                    },
                    "overload_factor": {
                        "type": "number",
                        "minimum": 1.0,
                        "maximum": 3.0,
                        "default": 1.10,
                    },
                    "direction_shift_deg": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 45.0,
                        "default": 10.0,
                    },
                    "safety_factor_target": {
                        "type": "number",
                        "minimum": 1.0,
                        "maximum": 20.0,
                    },
                    "allowable_von_mises_mpa": {"type": "number", "minimum": 0.001},
                    "load_steps": {"type": "integer", "minimum": 1, "maximum": 10},
                    "peak_check": PEAK_CHECK,
                    "corner_radius_mm": CORNER_RADIUS,
                    "trained_start": TRAINED_START,
                    "output_dir": {
                        "type": "string",
                        "description": "Defaults to candidates_3d inside the 3D workspace.",
                    },
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.SOLVER_ORACLE,
            default_fem_solves=3,
            tags=("design", "3d", "candidates", "ranking", "safety-factor", "brief"),
            epistemic_scope=(
                "Each row is numerical agreement with the discrete FEM model of that "
                "candidate under the brief; the ranking orders those numbers and does not "
                "say how a part behaves in service. Safety factors are comparable only at "
                "the same mesh size, and only that of the leading part is followed onto "
                "finer meshes. Not an experimental validation."
            ),
        ),
        _rank,
    )
    reg.register(
        CapabilitySpec(
            name="design.adopt_candidate_3d",
            domain=CapabilityDomain.OPTIMIZE,
            summary="Take one ranked candidate into its own workspace with the brief applied.",
            description=(
                "Imports the STEP file of a ranked candidate into a new 3D workspace and "
                "applies the brief of the ranking to it (clamped and loaded faces matched "
                "as in the ranking, same material), so the Analysis, Certify and "
                "export capabilities work on it. Refuses a ranking file whose receipt no "
                "longer matches and a candidate that was not checked."
            ),
            input_schema={
                "type": "object",
                "required": ["candidate_id"],
                "properties": {
                    "workspace_dir": {"type": "string"},
                    "ranking_path": {"type": "string"},
                    "candidate_id": {"type": "string"},
                    "target_workspace_dir": {"type": "string"},
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("design", "3d", "candidates", "brief"),
            epistemic_scope=(
                "Sets up the problem for the candidate. The ranked safety factor stays a "
                "claim about it until certify.check_part_3d is run on the new workspace."
            ),
        ),
        _adopt,
    )


def register_capabilities(reg: CapabilityRegistry) -> None:
    """Register the candidate ranking capabilities into ``reg``."""
    _register(reg)


__all__ = ("register_capabilities",)
