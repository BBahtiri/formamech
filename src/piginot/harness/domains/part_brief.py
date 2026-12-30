"""Design brief and certified part check for a 3D part in the workspace.

``cad.list_faces_3d`` shows the faces of the imported part, ``cad.set_design_brief_3d``
states which are clamped and loaded and what the part is made of, and
``certify.check_part_3d`` runs the certified check against that brief. The same three
steps are available to the Workbench, the command line and an MCP agent.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

from piginot.certify.load_cycles import MOST_COUNTED
from piginot.certify.material_presets import FATIGUE_PRESETS, MATERIAL_PRESETS
from piginot.certify.sharp_corners import SMALLEST_REAL_RADIUS_MM
from piginot.harness.artifacts import ArtifactKind
from piginot.harness.contracts import CapabilityDomain, CapabilitySpec, CostClass
from piginot.harness.domains.part_learning import TRAINED_START, taught_solver
from piginot.harness.registry import CapabilityRegistry
from piginot.harness.session import HarnessContext

if TYPE_CHECKING:
    from piginot.certify.part_check import PartRequirement
    from piginot.certify.peak_stress_3d import FinerMesh
    from piginot.geometry.mesh3d import CanonicalMesh3D
    from piginot.ui.workbench_3d.brief_3d import DesignBrief3D
    from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace

_FACE_ITEM: dict[str, Any] = {
    "type": "object",
    "required": ["face_tag", "role"],
    "properties": {
        "face_tag": {"type": "string"},
        "role": {"type": "string", "enum": ["clamped", "loaded"]},
        "force_n": {
            "type": "array",
            "items": {"type": "number"},
            "minItems": 3,
            "maxItems": 3,
        },
        "pressure_mpa": {"type": "number"},
        "pin": {
            "type": "boolean",
            "description": (
                "A pin or bolt goes through this hole and gives force_n: it presses on "
                "the side it is pushed against and lets go of the other. Name every face "
                "of the hole, each with its share of the force."
            ),
        },
    },
    "additionalProperties": False,
}

_MATERIAL: dict[str, Any] = {
    "type": "object",
    "properties": {
        "preset": {
            "type": "string",
            "enum": sorted(MATERIAL_PRESETS),
            # The Workbench reads the numbers from here, so a preset has one definition.
            "x-presets": {key: dict(value) for key, value in MATERIAL_PRESETS.items()},
        },
        "name": {"type": "string"},
        "youngs_modulus_mpa": {"type": "number", "minimum": 1.0},
        "poisson_ratio": {"type": "number", "minimum": 0.0, "maximum": 0.49},
        "density_g_per_cm3": {"type": "number", "minimum": 0.01},
        "allowable_von_mises_mpa": {"type": "number", "minimum": 0.001},
    },
    "additionalProperties": False,
}


#: Shared with the ranking of candidates.
PEAK_CHECK: dict[str, Any] = {
    "type": "string",
    "enum": ["auto", "never"],
    "default": "auto",
    "description": (
        "auto follows the peak stress onto finer meshes until it holds; never keeps to "
        "the mesh of the part."
    ),
}


CORNER_RADIUS: dict[str, Any] = {
    "type": "number",
    "minimum": 0.001,
    "maximum": 100.0,
    "default": SMALLEST_REAL_RADIUS_MM,
    "description": (
        "Smallest radius (mm) that the real part has in inner corners the CAD file draws "
        "sharp. A corner that needs a larger one to carry the load is UNPROVEN."
    ),
}


LOAD_CYCLES: dict[str, Any] = {
    "type": "object",
    "description": (
        "How often the load comes, when it comes again and again. Leave it out for a load "
        "that comes a few times. The preset metals bring an estimate of their S-N curve; "
        "any other material needs its numbers."
    ),
    # The Workbench offers the typical curve for these.
    "x-presets-with-curve": sorted(FATIGUE_PRESETS),
    "required": ["planned_cycles"],
    "properties": {
        "planned_cycles": {
            "type": "number",
            "title": "Load cycles that it has to take",
            "minimum": 1.0,
            "maximum": MOST_COUNTED,
        },
        "load_ratio": {
            "type": "number",
            "title": "Lowest load of a cycle, over the highest",
            "minimum": -1.0,
            "exclusiveMaximum": 1.0,
            "default": 0.0,
            "description": "0: the load goes away and comes back. -1: it turns around.",
        },
        "alloy_family": {
            "type": "string",
            "enum": ["aluminium", "steel", "titanium"],
            "description": "With ultimate_tensile_mpa, for an estimate of the S-N curve.",
        },
        "ultimate_tensile_mpa": {"type": "number", "exclusiveMinimum": 0.0},
        "fatigue_strength_coeff_mpa": {
            "type": "number",
            "exclusiveMinimum": 0.0,
            "description": "Stress amplitude = coefficient (2 N)^exponent, turned around.",
        },
        "fatigue_strength_exp": {
            "type": "number",
            "exclusiveMinimum": -1.0,
            "exclusiveMaximum": 0.0,
        },
        "endurance_limit_mpa": {
            "type": "number",
            "minimum": 0.0,
            "description": "Stress amplitude below which no crack starts. Default: none.",
        },
    },
    "additionalProperties": False,
}


def _workspace(ctx: HarnessContext, args: Mapping[str, Any]) -> Any:
    from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace

    ws_path = ctx.resolve_path(
        str(
            args.get("workspace_dir", ctx.state_kv.get("last_3d_workspace", "study_3d"))
        )
    )
    return Workbench3DWorkspace(ws_path)


def finer_mesh_of(
    ctx: HarnessContext, ws: Workbench3DWorkspace, mesh: CanonicalMesh3D
) -> FinerMesh | None:
    """Meshes the part of a workspace again from its CAD file, if it came from one."""
    from piginot.certify.peak_stress_3d import finer_from_step

    step = ws.step_file()
    if step is None:
        return None
    ctx.record_input(step, ArtifactKind.CAD_FILE)
    size = (ws.load_preview() or {}).get("mesh_size_mm")
    return finer_from_step(
        step, mesh, mesh_size_mm=None if size is None else float(size)
    )


def requirement_in(
    ctx: HarnessContext, args: Mapping[str, Any], brief: DesignBrief3D
) -> PartRequirement:
    """What the brief asks of the part, unless the call says otherwise."""
    wanted = brief.requirement(args)
    for name in ("safety_factor_target", "allowable_von_mises_mpa"):
        if name not in args:
            ctx.record_resolved_argument(name, getattr(wanted, name))
    return wanted


def check_part(ctx: HarnessContext, args: Mapping[str, Any]) -> dict[str, Any]:
    """What ``certify.check_part_3d`` does, also for capabilities that check a part."""
    from piginot.certify.part_check import run_part_check
    from piginot.certify.passport import with_credibility_table
    from piginot.contracts import canonical_json_bytes
    from piginot.harness.domains.credibility import (
        table_of_check,
        write_passport,
    )
    from piginot.ui.workbench_3d.brief_3d import (
        BriefError,
        brief_in_sync,
        load_design_brief,
    )

    ws = _workspace(ctx, args)
    mesh = ws.load_mesh()
    if mesh is None:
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
            "saved (for example in the classic interface), so the brief no longer "
            "describes what would be solved; call cad.set_design_brief_3d again"
        )
    dirichlet_bcs, traction_bcs = ws.boundary_conditions()

    requirement = requirement_in(ctx, args, brief)
    ctx.record_resolved_argument("brief_sha256", str(brief_doc["brief_sha256"]))

    ctx.check_dofs(len(mesh.nodes) * 3)
    ctx.check_mesh_3d(mesh)
    peak_check = str(args.get("peak_check", "auto"))
    report = run_part_check(
        mesh,
        dirichlet_bcs=dirichlet_bcs,
        traction_bcs=traction_bcs,
        youngs_modulus_mpa=brief.material.youngs_modulus_mpa,
        poisson_ratio=brief.material.poisson_ratio,
        requirement=requirement,
        density_g_per_cm3=brief.material.density_g_per_cm3,
        held_out=bool(args.get("held_out", True)),
        sensitivities=str(args.get("sensitivities", "auto")),  # type: ignore[arg-type]
        max_sensitivity_faces=int(args.get("max_sensitivity_faces", 4)),
        load_steps=int(args.get("load_steps", 2)),
        risk_tier=str(args.get("risk_tier", "MEDIUM")),
        artifact_name=brief.material.name,
        provenance={
            "brief_sha256": str(brief_doc["brief_sha256"]),
            "geometry_id": brief.geometry_id,
        },
        charge=ctx.consume_fem_solves,
        backend=taught_solver(ctx, ws, args),
        peak_check=peak_check,  # type: ignore[arg-type]
        finer=finer_mesh_of(ctx, ws, mesh) if peak_check == "auto" else None,
        max_nodes=ctx.max_dofs // 3,
        deadline=ctx.stop_at,
        clock=time.perf_counter,
    )
    out_raw = args.get("output_dir")
    out_dir = (
        ctx.resolve_path(str(out_raw))
        if isinstance(out_raw, str) and out_raw.strip()
        else ws.root / "certification_3d"
    )
    with ctx.writing_results():
        out_dir.mkdir(parents=True, exist_ok=True)
        report_path = out_dir / "part_check.json"
        doc = dict(report.document)
        passport = doc.get("credibility_passport")
        if isinstance(passport, Mapping):
            # The receipt of the check leaves the passport out, so it can still be added to.
            passport = with_credibility_table(
                passport, table_of_check(ctx, ws, doc, report_path)
            )
            doc["credibility_passport"] = passport
            doc["passport_sha256"] = passport["passport_sha256"]
        report_path.write_bytes(canonical_json_bytes(doc) + b"\n")
        ctx.record_artifact(report_path)
        doc["report_path"] = ctx.relative_path(report_path)
        if isinstance(passport, Mapping):
            doc.update(write_passport(ctx, out_dir, passport))
        nominal = report.nominal_result
        # A nominal solve that did not converge has zero placeholder fields: the check
        # refuses, and nothing is written that later reads as a result of the part.
        if nominal is not None and nominal.converged:
            ws.results_dir.mkdir(parents=True, exist_ok=True)
            # The check's own copy stays put for the Certify page; "latest" is what
            # export.vtu_or_glb_3d and the surrogate capabilities read, so a certified
            # part can be exported and learned from without a second solve.
            for name in ("part_check_fields.npz", "latest_fem_3d.npz"):
                npz_path = ws.results_dir / name
                np.savez(
                    npz_path,
                    nodal_displacement=nominal.nodal_displacement,
                    nodal_von_mises_mpa=nominal.nodal_von_mises_mpa,
                )
                ctx.record_artifact(npz_path)
            doc["fields_npz"] = ctx.relative_path(
                ws.results_dir / "part_check_fields.npz"
            )
        doc["workspace_dir"] = ctx.relative_path(ws.root)
        from piginot.certify.requirement_contract import ContractError
        from piginot.harness.domains.requirements import (
            contract_summary,
            evaluate_workspace,
        )

        # With a requirement contract in the workspace, the agent sees at once which
        # windows this check proved and what is still missing. A broken contract file
        # does not undo a valid check; it is reported beside it.
        try:
            found = evaluate_workspace(ctx, ws, ctx.relative_path(report_path))
        except ContractError as exc:
            doc["contract"] = {"status": "INVALID", "reason": str(exc)}
        else:
            if found is not None:
                doc["contract"] = contract_summary(found[1])
        ctx.set_receipt(report.receipt_sha256)
    return doc


def _register(reg: CapabilityRegistry) -> None:
    def _list_faces(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        from piginot.ui.workbench_3d.brief_3d import (
            brief_status,
            describe_faces,
            load_design_brief,
        )

        ws = _workspace(ctx, args)
        faces = describe_faces(ws)
        preview = ws.load_preview()
        current = load_design_brief(ws)
        return {
            "workspace_dir": ctx.relative_path(ws.root),
            "geometry_id": None if preview is None else preview.get("geometry_id"),
            "face_count": len(faces),
            "faces": faces,
            "brief": brief_status(ws),
            "design_brief": None if current is None else current[1],
            "material_presets": [
                {"id": key, **preset}
                for key, preset in sorted(MATERIAL_PRESETS.items())
            ],
        }

    reg.register(
        CapabilitySpec(
            name="cad.list_faces_3d",
            domain=CapabilityDomain.CAD,
            summary="List the faces of the imported 3D part: kind, area, normal, side, and role.",
            description=(
                "Shows every B-Rep face of the imported part with what a person needs to "
                "recognise it (plane, cylinder, ...; area; outward normal; which side of the "
                "bounding box it lies on) and the role the current design brief gives it."
            ),
            input_schema={
                "type": "object",
                "properties": {"workspace_dir": {"type": "string"}},
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("cad", "3d", "faces", "brief"),
        ),
        _list_faces,
    )

    def _set_brief(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        from piginot.ui.workbench_3d.brief_3d import (
            BriefError,
            DesignBrief3D,
            FaceRole,
            MaterialBrief,
            apply_design_brief,
            cycles_from,
        )

        ws = _workspace(ctx, args)
        preview = ws.load_preview()
        if preview is None:
            raise FileNotFoundError(
                "no 3D geometry in this workspace; call cad.import_3d or "
                "cad.generate_sample_3d first"
            )
        raw_faces = args.get("faces")
        raw_material = args.get("material")
        if not isinstance(raw_faces, list) or not raw_faces:
            raise BriefError("faces must list at least one clamped and one loaded face")
        if not isinstance(raw_material, Mapping):
            raise BriefError("material is required (a preset name or the numbers)")
        material = MaterialBrief.from_document(raw_material)
        brief = DesignBrief3D(
            geometry_id=str(preview["geometry_id"]),
            faces=tuple(FaceRole.from_document(f) for f in raw_faces),
            material=material,
            safety_factor_target=float(args.get("safety_factor_target", 1.5)),
            load_cycles=cycles_from(args.get("load_cycles"), material),
        )
        doc = apply_design_brief(ws, brief)
        ctx.state_kv["last_3d_workspace"] = ctx.relative_path(ws.root)
        ctx.record_artifact(ws.root / "design_brief_3d.json")
        ctx.set_receipt(str(doc["brief_sha256"]))
        return {
            "workspace_dir": ctx.relative_path(ws.root),
            "brief": doc,
            "clamped_faces": [f.face_tag for f in brief.faces if f.role == "clamped"],
            "supported_faces": [
                {"face_tag": f.face_tag, "fixed": list(f.fixed or ())}
                for f in brief.faces
                if f.role == "supported"
            ],
            "loaded_faces": [f.face_tag for f in brief.faces if f.role == "loaded"],
            "note": (
                "The face assignments of the workspace now follow this brief, so "
                "fem.solve_3d_solid solves the same supports and loads."
            ),
        }

    reg.register(
        CapabilitySpec(
            name="cad.set_design_brief_3d",
            domain=CapabilityDomain.CAD,
            summary="State which faces of the 3D part are clamped and loaded, and what it is made of.",
            description=(
                "Writes design_brief_3d.json beside the workspace and sets the face "
                "assignments from it. Clamped faces are held fixed. A loaded face carries "
                "either a force in N spread evenly over it or a pressure in MPa pushing "
                "into it. Every other face is free. The material is a preset (for example "
                "'steel-s355') or explicit numbers, with the allowable von Mises stress. "
                "When the load comes again and again, load_cycles says how often. Every "
                "check, ranking and design step then holds the peak stress below what the "
                "S-N curve of the material allows for that many cycles."
            ),
            input_schema={
                "type": "object",
                "required": ["faces", "material"],
                "properties": {
                    "workspace_dir": {"type": "string"},
                    "faces": {"type": "array", "items": _FACE_ITEM, "minItems": 2},
                    "material": _MATERIAL,
                    "safety_factor_target": {
                        "type": "number",
                        "minimum": 1.0,
                        "maximum": 20.0,
                        "default": 1.5,
                    },
                    "load_cycles": LOAD_CYCLES,
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("cad", "3d", "brief", "loads", "supports", "fatigue", "cycles"),
            epistemic_scope=(
                "A statement of the problem, not a result. Nothing is solved or claimed "
                "until a check or analysis runs against it."
            ),
        ),
        _set_brief,
    )

    reg.register(
        CapabilitySpec(
            name="certify.check_part_3d",
            domain=CapabilityDomain.GOVERNANCE,
            summary="Check the 3D part against its design brief: Tier 0, Tier 1.25, exact FEM, held-out loads.",
            description=(
                "Solves the part under the briefed loads with exact 3D FEM, runs the Tier 0 "
                "admissibility checks and the Tier 1.25 Prager-Synge certificate. Then it "
                "meshes the part again with smaller elements around its most stressed "
                "places, until the peak stress holds, and solves the finest mesh with the "
                "load scaled up (default +10%) and with the load directions turned "
                "(default 10 degrees about one fixed axis). Returns PASS, NEAR_MISS, "
                "UNPROVEN, FAIL or REFUSED with the safety factor of each solve, the "
                "hotspot face and, when the part does not pass, the free faces whose "
                "movement changes the peak stress most. UNPROVEN: the model cannot tell. "
                "Most often an inner corner that is drawn without a radius is the reason. "
                "The report says which radius it needs to carry the load. Draw that of the "
                "real part, or state the smallest one it has (corner_radius_mm). Costs 3 exact solves, 2 to 6 on finer meshes, and one per face "
                "when sensitivities run."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "workspace_dir": {"type": "string"},
                    "held_out": {"type": "boolean", "default": True},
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
                    "sensitivities": {
                        "type": "string",
                        "enum": ["auto", "always", "never"],
                        "default": "auto",
                    },
                    "peak_check": PEAK_CHECK,
                    "corner_radius_mm": CORNER_RADIUS,
                    "max_sensitivity_faces": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 12,
                        "default": 4,
                    },
                    "load_steps": {"type": "integer", "minimum": 1, "maximum": 10},
                    "trained_start": TRAINED_START,
                    "risk_tier": {"type": "string", "enum": ["MEDIUM", "HIGH"]},
                    "output_dir": {
                        "type": "string",
                        "description": "Defaults to certification_3d inside the 3D workspace.",
                    },
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.SOLVER_ORACLE,
            default_fem_solves=6,
            fem_solve_estimate=lambda _ctx, args: (
                1
                + 2 * bool(args.get("held_out", True))
                + 3 * (str(args.get("peak_check", "auto")) == "auto")
            ),
            tags=("certify", "3d", "hypercircle", "safety-factor", "brief"),
            epistemic_scope=(
                "Numerical agreement with the discrete FEM model of the part under the "
                "stated brief. The Tier 1.25 certificate encloses the strain energy, not "
                "the peak stress the safety factor uses. Not an experimental validation, "
                "not a regulatory certificate and not a fatigue or buckling assessment. "
                "Stress at the edge of a support or a load has no highest value in the "
                "model. Where that shows, it is set aside and named."
            ),
        ),
        check_part,
    )


def register_capabilities(reg: CapabilityRegistry) -> None:
    """Register the brief and part-check capabilities into ``reg``."""
    _register(reg)


__all__ = ("check_part", "register_capabilities")
