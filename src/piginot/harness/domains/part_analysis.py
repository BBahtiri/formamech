"""Nonlinear analyses that run on the project's own part.

They take the mesh, the supports and loads and the material from the part workspace, so
nothing that the design brief already states is asked for again, and they save fields the
Workbench viewer and the exports can read.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any, Final

from piginot.harness.contracts import CapabilityDomain, CapabilitySpec, CostClass
from piginot.harness.convergence import NONLINEAR_SOLVE_OUTPUT
from piginot.harness.domains.part_inputs import (
    PART_MATERIAL_PROPERTIES,
    resolve_part_material,
    save_nodal_fields,
)
from piginot.harness.registry import CapabilityRegistry
from piginot.harness.session import HarnessContext

POST_BUCKLING_FILE: Final = "post_buckling.json"


def _receipt(document: Mapping[str, Any]) -> str:
    """Hash of a result without what differs between two runs of the same inputs."""
    kept = {k: v for k, v in document.items() if k != "wall_time_s"}
    text = json.dumps(kept, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _what_it_means(document: Mapping[str, Any]) -> str:
    """The outcome in words, for a reader who sees only the result."""
    limit = document["limit_load_factor"]
    reached = document["max_load_factor_reached"]
    linear = document["linear_buckling_factor"]
    if limit is not None:
        text = f"The part gives way at {limit:.3g} times the stated load."
        if linear is not None:
            text += f" Linear buckling of the perfect part says {linear:.3g} times."
        if limit < 1.0:
            text += " It does not carry the stated load without changing its shape."
        allowable = document["allowable_von_mises_mpa"]
        stress = document["peak_von_mises_mpa_at_limit"]
        if allowable is not None and stress is not None and stress > allowable:
            text += (
                f" Its stress is then {stress:.3g} MPa, above the {allowable:.3g} MPa "
                "that the brief allows, so the real part may fail before it buckles."
            )
        return text
    text = f"The part carried {reached:.3g} times the stated load without giving way"
    ended_by = document["ended_by"]
    if ended_by == "stalled":
        return text + ", and the solver could not follow it further."
    if ended_by == "steps":
        return (
            text + ", and the path ended there because its steps ran out. "
            "Raise max_steps to follow it further."
        )
    text += "."
    if ended_by == "displacement":
        moved = max(document["path"]["max_displacement_mm"])
        text += (
            f" It has then moved by {moved:.3g} mm, where the path ends. "
            "Raise max_displacement_mm to follow it further."
        )
    if linear is not None and reached > 0.9 * linear:
        text += (
            " It bends out near its linear buckling load "
            f"({linear:.3g} times) and goes on carrying."
        )
    return text


def _register(reg: CapabilityRegistry) -> None:
    def _post_buckling(
        ctx: HarnessContext, args: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        from piginot.fem.post_buckling_3d import (
            PostBucklingConfig,
            solve_3d_post_buckling,
        )
        from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace

        folder = args.get(
            "workspace_dir", ctx.state_kv.get("last_3d_workspace", "study_3d")
        )
        ws = Workbench3DWorkspace(ctx.resolve_path(str(folder)))
        mesh = ws.load_mesh()
        if mesh is None:
            raise FileNotFoundError(f"no 3D mesh in workspace {folder}")
        ctx.check_dofs(len(mesh.nodes) * 3)
        ctx.check_mesh_3d(mesh)
        supports, loads = ws.boundary_conditions()
        chosen = resolve_part_material(ctx, ws, args)
        config = PostBucklingConfig(
            **{
                name: args[name]
                for name in (
                    "imperfection_mm",
                    "max_load_factor",
                    "max_displacement_mm",
                    "max_steps",
                )
                if args.get(name) is not None
            }
        )
        ctx.consume_fem_solves(1)
        result = solve_3d_post_buckling(
            mesh,
            chosen.material,
            dirichlet_bcs=supports,
            traction_bcs=loads,
            config=config,
        )
        document: dict[str, Any] = result.document()
        document["material_model"] = chosen.material.model
        document["design_brief_sha256"] = chosen.design_brief_sha256
        document["allowable_von_mises_mpa"] = chosen.allowable_von_mises_mpa
        document["meaning"] = _what_it_means(document)
        document["receipt_sha256"] = _receipt(document)
        document["workspace_dir"] = str(folder)
        # Offsets from the part as drawn, so the viewer shows the shape it really has.
        document["fields_npz"] = save_nodal_fields(
            ctx,
            ws,
            "post_buckling_end.npz",
            result.end_state.displacement_mm + result.imperfection_shape_mm,
            result.end_state.von_mises_mpa,
        )
        document["limit_fields_npz"] = (
            None
            if result.limit_state is None
            else save_nodal_fields(
                ctx,
                ws,
                "post_buckling_limit.npz",
                result.limit_state.displacement_mm + result.imperfection_shape_mm,
                result.limit_state.von_mises_mpa,
            )
        )
        path = ws.results_dir / POST_BUCKLING_FILE
        path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
        ctx.record_artifact(path)
        ctx.set_receipt(document["receipt_sha256"])
        return document

    reg.register(
        CapabilitySpec(
            name="fem.solve_post_buckling_3d",
            domain=CapabilityDomain.FEM,
            summary="Load your part up to and past the point where it buckles or snaps through.",
            description=(
                "Follows the equilibrium of the part in the workspace by arc length, with "
                "an imperfection in the shape of its lowest buckling mode, so the load may "
                "fall as well as rise. Gives the load the part can not be pushed past, "
                "compares it with linear buckling, and saves the load-displacement curve "
                "and the deformed part at the limit load and at the end. Loads keep their "
                "direction, the material stays elastic, and faces that come to touch are "
                "not stopped by each other. Supports must be fixed."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "workspace_dir": {"type": "string"},
                    **PART_MATERIAL_PROPERTIES,
                    "imperfection_mm": {
                        "type": "number",
                        "minimum": 0.0,
                        "description": (
                            "Largest offset of the imperfect shape from the drawn one. "
                            "Default: a thousandth of the longest edge of the part."
                        ),
                    },
                    "max_load_factor": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "maximum": 10_000.0,
                        "default": 2.0,
                        "description": "Stop at this multiple of the stated load.",
                    },
                    "max_displacement_mm": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "description": (
                            "Stop when a point has moved this far. Default: half the "
                            "longest edge of the part."
                        ),
                    },
                    "max_steps": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 2000,
                        "default": 200,
                    },
                },
                "additionalProperties": False,
            },
            output_schema=NONLINEAR_SOLVE_OUTPUT,
            cost_class=CostClass.SOLVER_ORACLE,
            default_fem_solves=1,
            tags=("buckling", "post-buckling", "snap-through", "arc-length", "3d"),
        ),
        _post_buckling,
    )


def register_capabilities(reg: CapabilityRegistry) -> None:
    """Register the analyses of the project's own part."""
    _register(reg)


__all__ = ("POST_BUCKLING_FILE", "register_capabilities")
