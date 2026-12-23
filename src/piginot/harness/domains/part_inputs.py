"""What the analyses of the project's own part have in common.

Which material they run with, and how their fields are saved for the viewer.

The order of materials is the same for every such analysis: a material file or numbers named in the
call, the material identified for this part, the one identified in this session, and then
what the design brief states.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

import numpy as np
from numpy.typing import NDArray

from piginot.harness.registry import CapabilityHandler, validate_json_schema_args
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
    ctx: HarnessContext,
    ws: Workbench3DWorkspace,
    args: Mapping[str, Any],
    *,
    second_part: bool = False,
) -> PartMaterial:
    """The material for an analysis of the part in ``ws``.

    ``second_part``: of two parts in one call, the one that the arguments and the session
    are not about. It has the material identified for it or that of its brief.
    """
    named = args.get("material_artifact")
    use_active = bool(args.get("use_active_material", True))
    in_session = ctx.state_kv.get("active_material_artifact")
    has_own = use_active and ws.active_material_path.is_file()
    artifact = None
    if isinstance(named, str) and named.strip():
        artifact = ctx.resolve_path(named)
    elif use_active and isinstance(in_session, str) and not has_own and not second_part:
        artifact = ctx.resolve_path(in_session)

    numbers = None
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
            numbers = neo_hookean_material_spec(modulus, ratio)
            brief_sha = str(document["brief_sha256"])
            tolerance = _tolerance_for(modulus)
            allowable = brief.material.allowable_von_mises_mpa
            if not second_part:
                ctx.record_resolved_argument("youngs_modulus_mpa", modulus)
                ctx.record_resolved_argument("poisson_ratio", ratio)
                ctx.record_resolved_argument("brief_sha256", brief_sha)
    if tolerance is None and "youngs_modulus_mpa" in args:
        tolerance = _tolerance_for(float(args["youngs_modulus_mpa"]))
    if (
        artifact is None
        and not has_own
        and float(args.get("youngs_modulus_mpa", 0.0)) > _LARGEST_SOFT_MODULUS_MPA
    ):
        # A metal given by its numbers, as a brief gives it.
        from piginot.certify.part_check import neo_hookean_material_spec

        numbers = neo_hookean_material_spec(
            float(args["youngs_modulus_mpa"]), float(args.get("poisson_ratio", 0.30))
        )
    material, _ = ws.resolve_material(
        material=numbers,
        material_artifact=artifact,
        use_active_material=use_active,
        youngs_modulus_mpa=float(args.get("youngs_modulus_mpa", 100.0)),
        poisson_ratio=float(args.get("poisson_ratio", 0.30)),
    )
    return PartMaterial(material, tolerance, brief_sha, allowable)


#: Above this Young's modulus the solver's own Neo-Hookean material is not verified.
_LARGEST_SOFT_MODULUS_MPA: Final = 10_000.0


def _tolerance_for(youngs_modulus_mpa: float) -> float:
    """The residual floor of a stiff part grows with its modulus.

    The part check scales its tolerance the same way. With the default of 1e-9 N, Newton
    on a metal part would stall just above it.
    """
    return max(1.0e-9, 1.0e-12 * max(youngs_modulus_mpa, 1.0))


#: Schema keys of a capability that runs on the project's part or on a built-in test piece.
#: They name the arguments that belong to only one of the two.
PART_ARGUMENTS_KEY: Final = "x-part-arguments"
TEST_PIECE_ARGUMENTS_KEY: Final = "x-test-piece-arguments"
#: Schema key of an argument that means something only with some values of another one, such
#: as the radius of a tool: ``{other argument: [values]}``. The Workbench asks for it then.
#: ``None`` among the values stands for the other one being left out.
ONLY_WITH_KEY: Final = "x-only-with"
#: Schema key of an argument that is the folder of another part of the project. The
#: Workbench offers the parts there are.
PART_FOLDER_KEY: Final = "x-part-folder"


def refuse_idle_arguments(
    properties: Mapping[str, Mapping[str, Any]], args: Mapping[str, Any]
) -> None:
    """Refuse an argument that would change nothing beside the others of the call."""
    for name, schema in properties.items():
        if args.get(name) is None:
            continue
        for other, values in schema.get(ONLY_WITH_KEY, {}).items():
            chosen = args.get(other)
            if chosen is None:
                chosen = properties[other].get("default")
            if chosen not in values:
                told = " or ".join(json.dumps(v) for v in values if v is not None)
                raise ValueError(
                    f"{name} means something only with {other} {told}, and here it is "
                    f"{json.dumps(chosen)}"
                )


@dataclass(frozen=True, slots=True)
class PartOrTestPiece:
    """Arguments of a capability that runs on a part or on a built-in test piece.

    A call that names ``workspace_dir`` runs on the part. Arguments with the same name
    mean the same for both.
    """

    part: Mapping[str, Any]
    test_piece: Mapping[str, Any]

    @property
    def schema(self) -> dict[str, Any]:
        """Input schema with the arguments of both."""
        properties: dict[str, Any] = {
            "workspace_dir": {
                "type": "string",
                "description": (
                    "Folder of the part, such as 'study_3d'. Without it the call runs on "
                    "a built-in test piece."
                ),
            },
            **self.part,
        }
        for name, own in self.test_piece.items():
            properties[name] = (
                _either(self.part[name], own) if name in self.part else own
            )
        return {
            "type": "object",
            "properties": properties,
            "additionalProperties": False,
            PART_ARGUMENTS_KEY: [
                "workspace_dir",
                *(n for n in self.part if n not in self.test_piece),
            ],
            TEST_PIECE_ARGUMENTS_KEY: [
                n for n in self.test_piece if n not in self.part
            ],
        }

    def handler(
        self, on_part: CapabilityHandler, on_test_piece: CapabilityHandler
    ) -> CapabilityHandler:
        """Send a call where it belongs, and refuse one that mixes the two."""

        def handle(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
            own, others = self.test_piece, self.part
            if args.get("workspace_dir"):
                own, others = others, own
            wrong = ", ".join(
                n for n in others if n not in own and args.get(n) is not None
            )
            if wrong and own is self.part:
                raise ValueError(
                    f"{wrong}: only for the built-in test piece. Leave it out to run on "
                    "the part in workspace_dir"
                )
            if wrong:
                raise ValueError(
                    f"{wrong}: only for a part of the project. Name its folder in "
                    "workspace_dir"
                )
            validate_json_schema_args("this run", {"properties": own}, args)
            refuse_idle_arguments(own, args)
            return (on_part if own is self.part else on_test_piece)(ctx, args)

        return handle


def _either(part: Mapping[str, Any], test_piece: Mapping[str, Any]) -> dict[str, Any]:
    """An argument both take: what one of them allows is allowed here."""
    out = {**test_piece, **part}
    for key, looser in (("minimum", min), ("maximum", max)):
        if key in part and key in test_piece:
            out[key] = looser(part[key], test_piece[key])
        else:
            out.pop(key, None)
    if part.get("default") != test_piece.get("default") and "default" in test_piece:
        text = str(part.get("description", ""))
        out["description"] = (
            f"{text} On the test piece the default is {test_piece['default']}.".strip()
        )
    return out


def save_nodal_fields(
    ctx: HarnessContext,
    ws: Workbench3DWorkspace,
    name: str,
    displacement_mm: NDArray[np.float64],
    von_mises_mpa: NDArray[np.float64],
    extra: Mapping[str, NDArray[np.float64]] | None = None,
) -> str:
    """Write nodal fields beside the part's other results; the path in the project."""
    ws.results_dir.mkdir(parents=True, exist_ok=True)
    path = ws.results_dir / name
    fields: dict[str, Any] = {
        "nodal_displacement": displacement_mm,
        "nodal_von_mises_mpa": von_mises_mpa,
        **(extra or {}),
    }
    np.savez(path, **fields)
    ctx.record_artifact(path)
    return ctx.relative_path(path)


__all__ = (
    "ONLY_WITH_KEY",
    "PART_ARGUMENTS_KEY",
    "PART_FOLDER_KEY",
    "PART_MATERIAL_PROPERTIES",
    "TEST_PIECE_ARGUMENTS_KEY",
    "PartMaterial",
    "PartOrTestPiece",
    "refuse_idle_arguments",
    "resolve_part_material",
    "save_nodal_fields",
)
