"""What the analyses of the project's own part have in common.

Which material they run with, and how their fields are saved for the viewer.

The order of materials is the same for every such analysis: a material file or numbers named in the
call, the material identified for this part, the one identified in this session, and then
what the design brief states.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

import numpy as np
from numpy.typing import NDArray

from piginot.harness.session import HarnessContext

if TYPE_CHECKING:
    from piginot.contracts import MaterialSpec
    from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace

#: Input schema of the arguments :func:`resolve_part_material` reads.
PART_MATERIAL_PROPERTIES: Final[Mapping[str, Any]] = {
    "material_artifact": {"type": "string"},
    "use_active_material": {"type": "boolean", "default": True},
    "youngs_modulus_mpa": {"type": "number", "minimum": 1.0, "maximum": 1_000_000.0},
    "poisson_ratio": {"type": "number", "minimum": 0.0, "maximum": 0.49},
}


@dataclass(frozen=True, slots=True)
class PartMaterial:
    """The material of a call, and what follows from where it came from."""

    material: MaterialSpec
    #: Residual (N) a stiff part can be solved to; ``None``: the solver's default.
    solver_tolerance: float | None
    #: Set when the design brief supplied the material.
    design_brief_sha256: str | None
    #: Stress the brief allows for that material.
    allowable_von_mises_mpa: float | None = None


def resolve_part_material(
    ctx: HarnessContext, ws: Workbench3DWorkspace, args: Mapping[str, Any]
) -> PartMaterial:
    """The material for an analysis of the part in ``ws``."""
    named = args.get("material_artifact")
    use_active = bool(args.get("use_active_material", True))
    in_session = ctx.state_kv.get("active_material_artifact")
    has_own = use_active and ws.active_material_path.is_file()
    artifact = None
    if isinstance(named, str) and named.strip():
        artifact = ctx.resolve_path(named)
    elif use_active and isinstance(in_session, str) and not has_own:
        artifact = ctx.resolve_path(in_session)

    from_brief = None
    brief_sha: str | None = None
    tolerance: float | None = None
    allowable: float | None = None
    if (
        artifact is None
        and "youngs_modulus_mpa" not in args
        and "poisson_ratio" not in args
        and not has_own
    ):
        from piginot.certify.part_check import neo_hookean_material_spec
        from piginot.ui.workbench_3d.brief_3d import brief_in_sync, load_design_brief

        loaded = load_design_brief(ws)
        if loaded is not None and brief_in_sync(ws, loaded[1]):
            brief, document = loaded
            modulus = brief.material.youngs_modulus_mpa
            ratio = brief.material.poisson_ratio
            from_brief = neo_hookean_material_spec(modulus, ratio)
            brief_sha = str(document["brief_sha256"])
            tolerance = _tolerance_for(modulus)
            allowable = brief.material.allowable_von_mises_mpa
            ctx.record_resolved_argument("youngs_modulus_mpa", modulus)
            ctx.record_resolved_argument("poisson_ratio", ratio)
            ctx.record_resolved_argument("brief_sha256", brief_sha)
    if tolerance is None and "youngs_modulus_mpa" in args:
        tolerance = _tolerance_for(float(args["youngs_modulus_mpa"]))
    material, _ = ws.resolve_material(
        material=from_brief,
        material_artifact=artifact,
        use_active_material=use_active,
        youngs_modulus_mpa=float(args.get("youngs_modulus_mpa", 100.0)),
        poisson_ratio=float(args.get("poisson_ratio", 0.30)),
    )
    return PartMaterial(material, tolerance, brief_sha, allowable)


def _tolerance_for(youngs_modulus_mpa: float) -> float:
    """The residual floor of a stiff part grows with its modulus.

    The part check scales its tolerance the same way. With the default of 1e-9 N, Newton
    on a metal part would stall just above it.
    """
    return max(1.0e-9, 1.0e-12 * max(youngs_modulus_mpa, 1.0))


def save_nodal_fields(
    ctx: HarnessContext,
    ws: Workbench3DWorkspace,
    name: str,
    displacement_mm: NDArray[np.float64],
    von_mises_mpa: NDArray[np.float64],
) -> str:
    """Write nodal fields beside the part's other results; the path in the project."""
    ws.results_dir.mkdir(parents=True, exist_ok=True)
    path = ws.results_dir / name
    np.savez(
        path, nodal_displacement=displacement_mm, nodal_von_mises_mpa=von_mises_mpa
    )
    ctx.record_artifact(path)
    return ctx.relative_path(path)


__all__ = (
    "PART_MATERIAL_PROPERTIES",
    "PartMaterial",
    "resolve_part_material",
    "save_nodal_fields",
)
