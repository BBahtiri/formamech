"""2D/3D CAD import, meshing, parametric CAD, and geometry harness capabilities."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from piginot.harness.contracts import CapabilityDomain, CapabilitySpec, CostClass
from piginot.harness.registry import CapabilityRegistry
from piginot.harness.session import HarnessContext


def _register_cad_capabilities(reg: CapabilityRegistry) -> None:
    def _gen_sample_2d(
        ctx: HarnessContext, args: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        from piginot.contracts import Unit
        from piginot.ui.workbench.state import WorkbenchWorkspace

        ws_path = ctx.resolve_path(str(args.get("workspace_dir", "study_2d")))
        ws = WorkbenchWorkspace(ws_path)
        preview = ws.import_sample(
            mesh_size_mm=float(args.get("mesh_size_mm", 4.0)),
        )
        ctx.record_artifact(ws.geometry_dir / "preview.json")
        return {
            "workspace_dir": ctx.relative_path(ws_path),
            "node_count": preview["mesh"]["node_count"],
            "triangle_count": preview["mesh"]["triangle_count"],
            "boundaries": [b["name"] for b in preview["boundaries"]],
            "unit": Unit.MM.value,
        }

    reg.register(
        CapabilitySpec(
            name="cad.generate_sample_2d",
            domain=CapabilityDomain.CAD,
            summary="Generate and mesh a built-in 2D OpenCASCADE bracket STEP study.",
            description="Creates a canonical 2D CAD workspace with mesh and semantic boundary tags.",
            input_schema={
                "type": "object",
                "properties": {
                    "workspace_dir": {"type": "string", "default": "study_2d"},
                    "mesh_size_mm": {"type": "number", "minimum": 0.5, "maximum": 50.0},
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("cad", "2d", "step"),
        ),
        _gen_sample_2d,
    )

    def _gen_sample_3d(
        ctx: HarnessContext, args: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        from piginot.cad.importing_3d import (
            generate_3d_box_step,
            generate_3d_l_bracket_step,
            generate_3d_mounting_lug_step,
        )
        from piginot.geometry.mesh3d import CellType3D
        from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace

        ws_path = ctx.resolve_path(str(args.get("workspace_dir", "study_3d")))
        template = str(args.get("template", "box"))
        mesh_size = float(args.get("mesh_size_mm", 7.0))
        ctype = CellType3D(str(args.get("element_type", "tet10")))
        ws = Workbench3DWorkspace(ws_path)
        ws._ensure_dirs()
        step_file = ws.geometry_dir / f"{template}.step"
        if template == "box":
            generate_3d_box_step(
                step_file,
                lx=float(args.get("lx", 20.0)),
                ly=float(args.get("ly", 8.0)),
                lz=float(args.get("lz", 8.0)),
            )
        elif template == "l-bracket":
            generate_3d_l_bracket_step(step_file)
        elif template == "mounting-lug":
            generate_3d_mounting_lug_step(step_file)
        else:
            raise ValueError(f"unknown 3D sample template {template!r}")
        preview = ws.import_step_path(
            step_file, mesh_size_mm=mesh_size, element_type=ctype
        )
        n_dofs = int(preview["node_count"]) * 3
        ctx.check_dofs(n_dofs)
        ctx.record_artifact(step_file)
        ctx.record_artifact(ws.preview_path)
        ctx.record_artifact(ws.mesh_path)
        ctx.state_kv["last_3d_workspace"] = ctx.relative_path(ws_path)
        return {
            "workspace_dir": ctx.relative_path(ws_path),
            "template": template,
            "geometry_id": preview["geometry_id"],
            "node_count": preview["node_count"],
            "cell_count": preview["cell_count"],
            "dof_count": n_dofs,
            "face_tags": [fg["face_tag"] for fg in preview["face_groups"]],
        }

    reg.register(
        CapabilitySpec(
            name="cad.generate_sample_3d",
            domain=CapabilityDomain.CAD,
            summary="Generate and mesh a 3D OpenCASCADE STEP solid (box, l-bracket, or mounting-lug).",
            description="Persists a canonical TET4/TET10 3D workspace with face tags and default BCs.",
            input_schema={
                "type": "object",
                "properties": {
                    "workspace_dir": {"type": "string", "default": "study_3d"},
                    "template": {
                        "type": "string",
                        "enum": ["box", "l-bracket", "mounting-lug"],
                        "default": "box",
                    },
                    "mesh_size_mm": {"type": "number", "minimum": 1.0, "maximum": 50.0},
                    "element_type": {
                        "type": "string",
                        "enum": ["tet4", "tet10"],
                        "default": "tet10",
                    },
                    "lx": {"type": "number", "minimum": 1.0, "maximum": 500.0},
                    "ly": {"type": "number", "minimum": 1.0, "maximum": 500.0},
                    "lz": {"type": "number", "minimum": 1.0, "maximum": 500.0},
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("cad", "3d", "step"),
        ),
        _gen_sample_3d,
    )

    def _import_3d(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        from piginot.certify.failure_regression import FAILURE_REGRESSION_FILENAME
        from piginot.contracts import Unit
        from piginot.geometry.mesh3d import CellType3D
        from piginot.ui.workbench_3d.brief_3d import BRIEF_FILENAME, import_with_brief
        from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace

        step_path = ctx.resolve_path(str(args["step_path"]))
        ws_path = ctx.resolve_path(str(args.get("workspace_dir", "study_3d")))
        mesh_size = float(args.get("mesh_size_mm", 6.0))
        ctype = CellType3D(str(args.get("element_type", "tet10")))
        ws = Workbench3DWorkspace(ws_path)
        preview, brief = import_with_brief(
            ws,
            step_path,
            mesh_size_mm=mesh_size,
            element_type=ctype,
            unit=Unit(str(args.get("stl_unit", "mm"))),
        )
        n_dofs = int(preview["node_count"]) * 3
        ctx.check_dofs(n_dofs)
        ctx.record_artifact(ws.preview_path)
        ctx.record_artifact(ws.mesh_path)
        if brief["status"] == "carried":
            ctx.record_artifact(ws.root / BRIEF_FILENAME)
        if (brief.get("regression_suite") or {}).get("status") == "carried":
            ctx.record_artifact(ws.root / FAILURE_REGRESSION_FILENAME)
        ctx.state_kv["last_3d_workspace"] = ctx.relative_path(ws_path)
        return {
            "workspace_dir": ctx.relative_path(ws_path),
            "geometry_id": preview["geometry_id"],
            "node_count": preview["node_count"],
            "cell_count": preview["cell_count"],
            "dof_count": n_dofs,
            "face_tags": [fg["face_tag"] for fg in preview["face_groups"]],
            "brief": brief,
            **({"notes": preview["notes"]} if "notes" in preview else {}),
        }

    reg.register(
        CapabilitySpec(
            name="cad.import_3d",
            domain=CapabilityDomain.CAD,
            summary="Import and mesh a 3D part from a STEP/STP or STL file inside the workspace.",
            description=(
                "Enforces DOF ceiling and persists canonical 3D mesh + face tags. A file that "
                "holds only the skin of the part (STL, or STEP faces without a solid) is filled "
                "with formamech[cad-skin]: the mesh follows the skin within 5 % of the mesh "
                "size, holes and flat faces are found and named (hole-1, flat-1, ...), and the "
                "result's notes say so. A skin that does not close around one part is refused. "
                "A changed version of the part that is in the workspace keeps its design "
                "brief when every clamped, supported and loaded face is still where it was."
            ),
            input_schema={
                "type": "object",
                "required": ["step_path"],
                "properties": {
                    "step_path": {
                        "type": "string",
                        "description": "A .step, .stp or .stl file in the workspace.",
                    },
                    "stl_unit": {
                        "type": "string",
                        "enum": ["mm", "cm", "m"],
                        "default": "mm",
                        "description": "Unit of an STL file, which does not say it.",
                    },
                    "workspace_dir": {"type": "string", "default": "study_3d"},
                    "mesh_size_mm": {
                        "type": "number",
                        "minimum": 0.5,
                        "maximum": 100.0,
                    },
                    "element_type": {
                        "type": "string",
                        "enum": ["tet4", "tet10"],
                        "default": "tet10",
                    },
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("cad", "3d", "step", "stl"),
        ),
        _import_3d,
    )

    def _parametric_3d_sample(
        ctx: HarnessContext, args: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        from piginot.cad.parametric_3d import (
            default_holed_block_3d_spec,
            default_l_bracket_3d_spec,
            default_mounting_lug_3d_spec,
            sample_parametric_cad_3d_doe,
        )
        from piginot.contracts import canonical_json_bytes

        tpl = str(args.get("template", "parametric-holed-block"))
        mesh_size = float(args.get("mesh_size_mm", 8.0))
        count = int(args.get("count", 3))
        out_dir = ctx.resolve_path(str(args.get("output_dir", "parametric_3d_doe")))
        out_dir.mkdir(parents=True, exist_ok=True)
        if tpl == "parametric-holed-block":
            spec = default_holed_block_3d_spec(mesh_size_mm=mesh_size)
        elif tpl == "parametric-l-bracket":
            spec = default_l_bracket_3d_spec(mesh_size_mm=mesh_size)
        elif tpl == "parametric-mounting-lug":
            spec = default_mounting_lug_3d_spec(mesh_size_mm=mesh_size)
        else:
            raise ValueError(f"unknown parametric 3D template {tpl!r}")
        doe = sample_parametric_cad_3d_doe(
            spec, count=count, seed_offset=int(args.get("seed_offset", 1))
        )
        manifest = out_dir / "doe-3d-manifest.json"
        doc = {**doe.document(), "report_hash": doe.report_hash}
        manifest.write_bytes(canonical_json_bytes(doc) + b"\n")
        ctx.record_artifact(manifest)
        ctx.set_receipt(doe.report_hash)
        return doc

    reg.register(
        CapabilitySpec(
            name="cad.parametric_3d_sample",
            domain=CapabilityDomain.CAD,
            summary="Generate a topology-guarded Halton QMC 3D parametric CAD DOE.",
            description="Verifies Euler characteristic / ligament bounds across all sampled 3D variants.",
            input_schema={
                "type": "object",
                "properties": {
                    "template": {
                        "type": "string",
                        "enum": [
                            "parametric-holed-block",
                            "parametric-l-bracket",
                            "parametric-mounting-lug",
                        ],
                        "default": "parametric-holed-block",
                    },
                    "count": {"type": "integer", "minimum": 2, "maximum": 64},
                    "mesh_size_mm": {"type": "number", "minimum": 2.0, "maximum": 30.0},
                    "seed_offset": {"type": "integer", "minimum": 0, "maximum": 10000},
                    "output_dir": {"type": "string", "default": "parametric_3d_doe"},
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("cad", "3d", "parametric", "doe"),
        ),
        _parametric_3d_sample,
    )

    def _connector_generate(
        ctx: HarnessContext, args: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        from piginot.cad.connectors import CadConnectorRegistry

        conn = CadConnectorRegistry().get(
            str(args.get("connector", "opencascade-builtin"))
        )
        out_step = ctx.resolve_path(str(args["output_step"]))
        params = {str(k): float(v) for k, v in dict(args.get("parameters", {})).items()}
        model_ref = str(args["model_ref"])
        # A CadQuery script or FreeCAD file, when the connector takes one from the project.
        script = Path(model_ref).resolve()
        if script.is_file() and script.is_relative_to(ctx.workspace_root):
            ctx.record_input(script)
        res = conn.generate_step(model_ref, params, out_step)
        ctx.record_artifact(out_step)
        ctx.set_receipt(res.step_sha256)
        return {**res.document(), "step_path": ctx.relative_path(out_step)}

    reg.register(
        CapabilitySpec(
            name="cad.connector_generate",
            domain=CapabilityDomain.CAD,
            summary="Generate a live parametric STEP part through a registered CAD connector.",
            description="Supports opencascade-builtin, cadquery, freecad-cli, and onshape-rest.",
            input_schema={
                "type": "object",
                "required": ["model_ref", "output_step"],
                "properties": {
                    "connector": {"type": "string", "default": "opencascade-builtin"},
                    "model_ref": {"type": "string"},
                    "parameters": {"type": "object"},
                    "output_step": {"type": "string"},
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("cad", "connector", "step"),
        ),
        _connector_generate,
    )


def register_capabilities(reg: CapabilityRegistry) -> None:
    """Register all cad capabilities into ``reg``."""
    _register_cad_capabilities(reg)
    from piginot.harness.domains import (
        active_twin,
        as_built,
        candidates,
        decision,
        identify,
        load_envelope,
        part_brief,
        part_design,
        requirements,
        revision,
    )

    part_brief.register_capabilities(reg)
    requirements.register_capabilities(reg)
    load_envelope.register_capabilities(reg)
    revision.register_capabilities(reg)
    candidates.register_capabilities(reg)
    decision.register_capabilities(reg)
    part_design.register_capabilities(reg)
    identify.register_capabilities(reg)
    active_twin.register_capabilities(reg)
    as_built.register_capabilities(reg)


__all__ = ("register_capabilities",)
