"""Design steps on the CAD file of the user's own part.

``design.round_corners_3d`` gives sharp inner corners the radius that the part check says
they need. The result is a new STEP file in the same workspace, meshed and with the brief of
the part, so the check can run again at once. The old file stays beside it.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from piginot.harness.artifacts import ArtifactKind
from piginot.harness.contracts import CapabilityDomain, CapabilitySpec, CostClass
from piginot.harness.domains.part_brief import _workspace
from piginot.harness.registry import CapabilityRegistry
from piginot.harness.session import HarnessContext

if TYPE_CHECKING:
    from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace


def _free_name(step: Path, ending: str) -> Path:
    """A name beside a STEP file that no file has yet."""
    stem = step.stem.split(f"-{ending}")[0]
    n = 1
    while True:
        path = step.with_name(f"{stem}-{ending}{'' if n == 1 else f'-{n}'}.step")
        if not path.exists():
            return path
        n += 1


def _corners_that_need_one(
    ctx: HarnessContext, ws: Workbench3DWorkspace, mesh_id: str
) -> dict[tuple[str, str], float]:
    """The corners that failed the last part check, with the radius each one needs."""
    path = ws.root / "certification_3d" / "part_check.json"
    if not path.is_file():
        raise FileNotFoundError(
            "no part check says which corners need a radius; call certify.check_part_3d "
            "first, or name the corners"
        )
    ctx.record_input(path, ArtifactKind.PART_CHECK)
    report = json.loads(path.read_text(encoding="utf-8"))
    if (report.get("part") or {}).get("mesh_id") != mesh_id:
        raise ValueError(
            "the last part check is of an earlier geometry; call certify.check_part_3d "
            "again, or name the corners"
        )
    assumed = float((report.get("requirement") or {}).get("corner_radius_mm", math.inf))
    return {
        (str(c["faces"][0]), str(c["faces"][1])): float(c["radius_mm"])
        for c in report.get("sharp_corners") or ()
        if float(c["radius_mm"]) > assumed
    }


def _round(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
    from piginot.cad.part_edits import CornerRadius, round_corners, standard_radius_mm
    from piginot.certify.peak_stress_3d import sharp_corners
    from piginot.geometry.mesh3d import CellType3D
    from piginot.ui.workbench_3d.brief_3d import import_with_brief

    ws = _workspace(ctx, args)
    mesh, preview, step = ws.load_mesh(), ws.load_preview(), ws.step_file()
    if mesh is None or preview is None:
        raise FileNotFoundError(
            "no 3D part in this workspace; call cad.import_3d or cad.generate_sample_3d first"
        )
    if step is None:
        raise ValueError(
            "this part has no CAD file to change; import it from a STEP file"
        )
    ctx.record_input(step, ArtifactKind.CAD_FILE)
    on_part = sharp_corners(mesh)
    needed: dict[tuple[str, str], float] = {}
    radii: dict[tuple[str, str], float] = {}
    given: Sequence[Mapping[str, Any]] = args.get("corners") or ()
    if given:
        for corner in given:
            a, b = sorted(str(f) for f in corner["faces"])
            radii[(a, b)] = float(corner["radius_mm"])
    else:
        needed = _corners_that_need_one(ctx, ws, mesh.mesh_id)
        if not needed:
            raise ValueError(
                "every inner corner of this part carries the load with the radius that the "
                "last part check assumed; name the corners to round one all the same"
            )
        own = args.get("radius_mm")
        radii = {
            faces: standard_radius_mm(radius) if own is None else float(own)
            for faces, radius in needed.items()
        }
    for faces in radii:
        if faces not in on_part:
            named = "; ".join(" and ".join(f) for f in sorted(on_part))
            raise ValueError(
                f"{faces[0]} and {faces[1]} do not make a sharp inner corner. "
                + (f"The part has these: {named}" if named else "The part has none")
            )

    out = _free_name(step, "rounded")
    corners = [CornerRadius(faces, radius) for faces, radius in radii.items()]
    before, after = round_corners(
        step, out, corners, along=[on_part[c.faces] for c in corners]
    )
    changed, brief = import_with_brief(
        ws,
        out,
        mesh_size_mm=float(preview.get("mesh_size_mm") or 6.0),
        element_type=CellType3D(str(preview["cell_type"])),
    )
    n_dofs = 3 * int(changed["node_count"])
    ctx.check_dofs(n_dofs)
    ctx.state_kv["last_3d_workspace"] = ctx.relative_path(ws.root)
    for path in (out, ws.preview_path, ws.mesh_path):
        ctx.record_artifact(path)
    if brief["status"] == "carried":
        ctx.record_artifact(ws.root / "design_brief_3d.json")
    return {
        "workspace_dir": ctx.relative_path(ws.root),
        "step_file": ctx.relative_path(out),
        "previous_step_file": ctx.relative_path(step),
        "corners": [
            {
                "faces": list(c.faces),
                "radius_mm": c.radius_mm,
                "needed_radius_mm": needed.get(c.faces),
            }
            for c in corners
        ],
        "volume_change_mm3": after - before,
        "geometry_id": changed["geometry_id"],
        "previous_geometry_id": mesh.mesh_id,
        "dof_count": n_dofs,
        "brief": brief,
    }


def _register(reg: CapabilityRegistry) -> None:
    reg.register(
        CapabilitySpec(
            name="design.round_corners_3d",
            domain=CapabilityDomain.OPTIMIZE,
            summary="Give sharp inner corners of the part the radius they need to carry the load.",
            description=(
                "Rounds inner corners in the CAD file of the part and writes a new STEP "
                "file beside the old one. Without corners it takes those that the last "
                "part check found too sharp, each with the radius it named, rounded up to "
                "one of DIN 250. The part of the workspace is then the new one, meshed "
                "with the same element size, and its design brief is kept: every clamped, "
                "supported and loaded face is found again by where it lies. Run "
                "certify.check_part_3d again to see whether it holds."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "workspace_dir": {"type": "string"},
                    "radius_mm": {
                        "type": "number",
                        "minimum": 0.01,
                        "maximum": 500.0,
                        "description": (
                            "For the corners that the part check found too sharp, instead "
                            "of the radius that each one needs."
                        ),
                    },
                    "corners": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": 50,
                        "description": (
                            "Corners by the two faces that make them, each with its "
                            "radius in mm."
                        ),
                        "items": {
                            "type": "object",
                            "required": ["faces", "radius_mm"],
                            "properties": {
                                "faces": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "minItems": 2,
                                    "maxItems": 2,
                                },
                                "radius_mm": {
                                    "type": "number",
                                    "minimum": 0.01,
                                    "maximum": 500.0,
                                },
                            },
                            "additionalProperties": False,
                        },
                    },
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("design", "cad", "3d", "corner", "radius", "fillet", "step"),
            epistemic_scope=(
                "Changes the shape and solves nothing. The radius is an estimate until "
                "certify.check_part_3d has solved the part with it."
            ),
        ),
        _round,
    )


def register_capabilities(reg: CapabilityRegistry) -> None:
    """Register the design steps on the user's own part into ``reg``."""
    _register(reg)


__all__ = ("register_capabilities",)
