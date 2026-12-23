"""Pressing a rigid tool, or another part of the project, into the project's own part.

The solve is :mod:`piginot.stateful.pressing_3d`. This reads what it needs from the folders
of the parts and says in words what came out.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from piginot.harness.domains.part_inputs import (
    ONLY_WITH_KEY,
    PART_FOLDER_KEY,
    PART_MATERIAL_PROPERTIES,
)
from piginot.harness.domains.part_load_histories import (
    LOAD_STEPS,
    YIELD_PROPERTIES,
    OpenPart,
    against_allowable,
    finish,
    metal_of,
    open_part,
    short,
    yielding_metal,
)
from piginot.harness.session import HarnessContext

if TYPE_CHECKING:
    from piginot.fem.tool_contact_3d import ToolShape
    from piginot.stateful.constitutive import ConstitutiveModel
    from piginot.stateful.load_history_3d import LoadHistoryConfig
    from piginot.stateful.part_histories_3d import PartHistory

CONTACT_PROPERTIES: Final[Mapping[str, Any]] = {
    **PART_MATERIAL_PROPERTIES,
    "tool_shape": {
        "type": "string",
        "enum": ["ball", "roller", "round_punch", "block", "plate", "part"],
        "default": "ball",
        "description": (
            "A rigid tool, or another part of the project that deforms as well. A plate is "
            "flat and larger than the part."
        ),
    },
    "tool_part_dir": {
        "type": "string",
        "title": "Other part",
        PART_FOLDER_KEY: True,
        "description": (
            "Folder of the other part, with its mesh and material. It is held and moved by "
            "the faces that its setup fixes."
        ),
        ONLY_WITH_KEY: {"tool_shape": ["part"]},
    },
    "tool_part_held_faces": {
        "type": "array",
        "title": "Faces the other part is held by",
        "items": {"type": "string"},
        "minItems": 1,
        "description": (
            "Faces the other part is held and moved by. Default: those its setup fixes."
        ),
        ONLY_WITH_KEY: {"tool_shape": ["part"]},
    },
    "tool_part_in_place": {
        "type": "boolean",
        "title": "Leave the other part where it is modelled",
        "default": False,
        "description": (
            "The other part starts where it is modelled. Otherwise it is turned so that "
            "its held faces are behind it, and their middle is brought in line with the "
            "point aimed at."
        ),
        ONLY_WITH_KEY: {"tool_shape": ["part"]},
    },
    "tool_radius_mm": {
        "type": "number",
        "exclusiveMinimum": 0.0,
        "default": 5.0,
        "description": "Of a ball, roller or round punch.",
        ONLY_WITH_KEY: {"tool_shape": ["ball", "roller", "round_punch"]},
    },
    "tool_size_mm": {
        "type": "array",
        "items": {"type": "number", "exclusiveMinimum": 0.0},
        "minItems": 2,
        "maxItems": 2,
        "description": "Width and depth of a block. Default: 10 by 10 mm.",
        ONLY_WITH_KEY: {"tool_shape": ["block"]},
    },
    "tool_edge_radius_mm": {
        "type": "number",
        "exclusiveMinimum": 0.0,
        "default": 0.5,
        "description": "Rounding of the edges of a punch or block.",
        ONLY_WITH_KEY: {"tool_shape": ["round_punch", "block"]},
    },
    "tool_axis": {
        "type": "array",
        "items": {"type": "number"},
        "minItems": 3,
        "maxItems": 3,
        "description": "Direction of a roller's axis or of a block's width.",
        ONLY_WITH_KEY: {"tool_shape": ["roller", "block"]},
    },
    "contact_face": {
        "type": "string",
        "description": (
            "Face the tool is aimed at. Default: the loaded face of the part."
        ),
    },
    "aim_mm": {
        "type": "array",
        "items": {"type": "number"},
        "minItems": 3,
        "maxItems": 3,
        "description": (
            "Point the tool is aimed at. Default: the middle of the face, or its widest "
            "place where the middle is a hole."
        ),
        ONLY_WITH_KEY: {"tool_part_in_place": [False]},
    },
    "press_direction": {
        "type": "array",
        "items": {"type": "number"},
        "minItems": 3,
        "maxItems": 3,
        "description": "Way the tool moves. Default: straight into the face.",
    },
    "depth_mm": {
        "type": "number",
        "exclusiveMinimum": 0.0,
        "description": "Travel of the tool after it touches. Give this or the force.",
    },
    "force_n": {
        "type": "number",
        "exclusiveMinimum": 0.0,
        "description": (
            "Force of the tool. Default, without a depth: the load that the part's "
            "setup puts on the face."
        ),
    },
    **YIELD_PROPERTIES,
    "with_yielding": {
        "type": "boolean",
        "description": (
            "Let the material yield, so the tool leaves a dent. Default: for the metals "
            "the brief knows, and when a yield stress is given."
        ),
    },
    "contact_mesh_size_mm": {
        "type": "number",
        "exclusiveMinimum": 0.0,
        "description": (
            "Element size under the tool. Default: a quarter of the width of the contact."
        ),
    },
    "load_steps": {
        **LOAD_STEPS,
        "default": 5,
        "description": "Steps to press the tool in. A step that fails is halved by itself.",
    },
}


def _aim(
    part: OpenPart, args: Mapping[str, Any]
) -> tuple[str, tuple[float, ...], tuple[float, ...]]:
    """Face, point and direction of a tool."""
    from piginot.geometry.face_places_3d import place_on_face

    face = args.get("contact_face")
    if face is None:
        if not part.loads:
            raise ValueError("name the face the tool is aimed at in contact_face")
        face = part.loads[0].face_tags[0]
    face = str(face)
    mesh = part.own_mesh
    if face not in mesh.semantic_face_tags:
        raise ValueError(f"the part has no face {face!r}")
    if args.get("aim_mm") is None:
        place = place_on_face(mesh, face)
        aim, normal = place.point_mm, np.asarray(place.normal)
        if place.beside_middle:
            part.warnings.append(
                f"The middle of {face} is a hole or a gap, so the tool is aimed at the "
                "widest place of the face: "
                f"{', '.join(f'{v:.4g}' for v in aim)} mm. For another place, give aim_mm."
            )
    else:
        centers, normals, _ = (
            np.asarray(v, dtype=np.float64)[list(mesh.semantic_face_tags[face])]
            for v in mesh.surface_geometry()
        )
        x, y, z = map(float, args["aim_mm"])
        aim = (x, y, z)
        normal = normals[int(np.argmin(np.linalg.norm(centers - aim, axis=1)))]
    direction = -normal
    if args.get("press_direction") is not None:
        direction = np.asarray(args["press_direction"], dtype=np.float64)
    return face, aim, tuple(map(float, direction + 0.0))


_ROUND_FACES: Final = (
    "The mesh of the project shows round faces as flat facets. They are made round again "
    "from the angles between the facets, so a few elements along a curve are enough."
)


@dataclass(frozen=True, slots=True)
class _Goal:
    """How far to press, or how hard, and with what steps."""

    depth_mm: float | None
    force_n: float | None
    size_mm: float | None
    max_nodes: int
    load_steps: int
    config: LoadHistoryConfig


@dataclass(frozen=True, slots=True, eq=False)
class _Behaviour:
    """The law a part is solved with."""

    law: ConstitutiveModel
    #: ``None`` for a part that stays elastic.
    yield_stress_mpa: float | None
    yield_stress_source: str | None


def _behaviour(part: OpenPart, args: Mapping[str, Any], yields: bool) -> _Behaviour:
    from piginot.stateful.constitutive import StatelessHyperelasticModel
    from piginot.stateful.j2_advanced import FiniteStrainJ2Plasticity

    if not yields:
        return _Behaviour(StatelessHyperelasticModel(part.material), None, None)
    metal, source = yielding_metal(part, args)
    return _Behaviour(FiniteStrainJ2Plasticity(metal), metal.yield_stress_mpa, source)


def _force_of_setup(part: OpenPart, face: str, direction: tuple[float, ...]) -> float:
    """What the loads of the part push into the face with."""
    faces = part.own_mesh.semantic_face_tags[face]
    area = sum(part.own_mesh.surface_geometry()[2][i] for i in faces)
    along = np.asarray(direction) / float(np.linalg.norm(direction))
    force = area * sum(
        float(np.asarray(b.traction_mpa) @ along)
        for b in part.loads
        if face in b.face_tags
    )
    if not force > 0.0:
        raise ValueError(
            f"nothing pushes into {face} in the setup of the part: give force_n or depth_mm"
        )
    return force


def with_round_faces_of(part: OpenPart) -> OpenPart:
    """The part with round faces where its linear mesh has flat facets."""
    from piginot.geometry.mesh3d import CellType3D
    from piginot.geometry.round_faces_3d import with_round_faces

    if (
        part.own_mesh.cell_type is not CellType3D.TET4
        or part.mesh.cell_type is not CellType3D.TET10
    ):
        return part
    return replace(part, mesh=with_round_faces(part.mesh))


def press_into_part(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
    """Press a rigid tool or another part into a face of the part."""
    from piginot.fem.tool_contact_3d import ToolShape
    from piginot.stateful.load_history_3d import LoadHistoryConfig

    other_folder = args.get("tool_part_dir")
    shape = str(args.get("tool_shape", "ball"))
    if shape == "part" and not other_folder:
        raise ValueError("name the folder of the other part in tool_part_dir")
    part = with_round_faces_of(open_part(ctx, args))
    face, aim, direction = _aim(part, args)
    held = {t for b in part.supports for t in b.face_tags}
    if face in held:
        raise ValueError(f"{face} is supported, so nothing can press on it")
    depth = None if args.get("depth_mm") is None else float(args["depth_mm"])
    force = None if args.get("force_n") is None else float(args["force_n"])
    if depth is not None and force is not None:
        raise ValueError("give either depth_mm or force_n, not both")
    force_source = "as given in the call"
    if depth is None and force is None:
        force = _force_of_setup(part, face, direction)
        force_source = f"the load on {face} in the setup of the part"
    yields = args.get("with_yielding")
    if yields is None:
        yields = (
            args.get("yield_stress_mpa") is not None or metal_of(part.brief) is not None
        )
    settings: dict[str, Any] = {
        "tool_shape": shape,
        "contact_face": face,
        "aim_mm": list(aim),
        "press_direction": list(direction),
        "with_yielding": bool(yields),
    }
    own = _behaviour(part, args, bool(yields))
    if yields:
        settings["yield_stress_mpa"] = own.yield_stress_mpa
        settings["yield_stress_source"] = own.yield_stress_source
    if force is not None:
        settings["force_n"], settings["force_source"] = force, force_source
    size = args.get("contact_mesh_size_mm")
    goal = _Goal(
        depth_mm=depth,
        force_n=force,
        size_mm=None if size is None else float(size),
        max_nodes=min(12_000, ctx.max_dofs // 3),
        load_steps=int(args.get("load_steps", 5)),
        config=LoadHistoryConfig(relative_tolerance=1.0e-4, stop_at=ctx.stop_at),
    )
    if other_folder:
        return _with_other_part(
            ctx, args, part, own, goal, str(other_folder), (aim, direction), settings
        )
    history = _with_tool(ctx, args, part, own, goal, ToolShape(shape), settings)
    return finish(
        ctx,
        part,
        history,
        name="tool_contact",
        meaning=_pushes_with(history, "the tool")
        + _left_behind(
            part,
            history,
            who="The metal",
            then="the tool is lifted",
            yields=bool(yields),
        ),
        settings=settings,
        limits=(
            "The tool is rigid and slides without friction.",
            "Only the tool loads the part. The other loads of its setup are left out.",
            _ROUND_FACES,
            "On an elastic half space, the force of a ball is within 4% of Hertz. The "
            "largest pressure depends more on the mesh than the force and the area do.",
        ),
    )


def _with_tool(
    ctx: HarnessContext,
    args: Mapping[str, Any],
    part: OpenPart,
    own: _Behaviour,
    goal: _Goal,
    shape: ToolShape,
    settings: dict[str, Any],
) -> PartHistory:
    from piginot.fem.tool_contact_3d import RigidTool3D, ToolContact3D
    from piginot.stateful.pressing_3d import (
        expected_contact,
        press_tool,
        refined_for_tool,
    )

    aim, direction = settings["aim_mm"], settings["press_direction"]
    axis = args.get("tool_axis")
    size = args.get("tool_size_mm") or (10.0, 10.0)
    tool = RigidTool3D(
        shape,
        (aim[0], aim[1], aim[2]),
        (direction[0], direction[1], direction[2]),
        radius_mm=float(args.get("tool_radius_mm", 5.0)),
        size_mm=(float(size[0]), float(size[1])),
        edge_radius_mm=float(args.get("tool_edge_radius_mm", 0.5)),
        along=None
        if axis is None
        else (float(axis[0]), float(axis[1]), float(axis[2])),
    )
    settings["press_direction"] = (tool.unit_direction + 0.0).tolist()
    held = {t for b in part.supports for t in b.face_tags}
    free = [t for t in part.mesh.semantic_face_tags if t not in held]
    contact = ToolContact3D(
        part.mesh, tool, free, stiffness_mpa=part.youngs_modulus_mpa
    )
    expected = expected_contact(
        contact,
        part.youngs_modulus_mpa,
        force_n=goal.force_n,
        depth_mm=goal.depth_mm,
        yield_stress_mpa=own.yield_stress_mpa,
    )
    mesh = refined_for_tool(
        part.mesh,
        contact,
        expected,
        size_mm=goal.size_mm,
        max_nodes=max(goal.max_nodes, len(part.mesh.nodes)),
    )
    ctx.consume_fem_solves(1)
    return press_tool(
        mesh,
        own.law,
        tool,
        dirichlet_bcs=part.supports,
        contact_faces=free,
        stiffness_mpa=part.youngs_modulus_mpa,
        depth_mm=goal.depth_mm,
        force_n=goal.force_n,
        yield_stress_mpa=own.yield_stress_mpa,
        load_steps=goal.load_steps,
        # An elastic part springs back, so there is nothing to see after lifting.
        lift_off=own.yield_stress_mpa is not None,
        config=goal.config,
    )


def _held_faces_of_other(part: OpenPart, args: Mapping[str, Any]) -> tuple[str, ...]:
    """The faces the second part is held and moved by."""
    faces = part.own_mesh.semantic_face_tags
    held = args.get("tool_part_held_faces")
    if held is None:
        state = part.ws.load_state() or {}
        held = [
            a["face_tag"] for a in state.get("assignments", ()) if a["kind"] == "fixed"
        ]
    held = tuple(dict.fromkeys(map(str, held)))
    unknown = [t for t in held if t not in faces]
    if unknown:
        raise ValueError(
            f"the part in {part.folder} has no face {', '.join(unknown)}: it has "
            f"{', '.join(faces)}"
        )
    if not held:
        raise ValueError(
            f"no face of the part in {part.folder} is fixed in its setup, so nothing moves "
            f"it: name the faces in tool_part_held_faces. It has {', '.join(faces)}"
        )
    if len(held) == len(faces):
        raise ValueError(
            f"every face of the part in {part.folder} is held, so none is free to press"
        )
    return held


def _with_other_part(
    ctx: HarnessContext,
    args: Mapping[str, Any],
    part: OpenPart,
    own: _Behaviour,
    goal: _Goal,
    folder: str,
    aimed: tuple[tuple[float, ...], tuple[float, ...]],
    settings: dict[str, Any],
) -> Mapping[str, Any]:
    from piginot.fem.backend_3d import DirichletBC3D
    from piginot.stateful.pressing_3d import (
        PressedBody,
        aimed_at,
        bring_together,
        press_parts,
    )

    aim, direction = aimed
    other = with_round_faces_of(open_part(ctx, args, second=folder))
    if other.mesh.cell_type is not part.mesh.cell_type:
        raise ValueError(
            "one of the two parts is too large for quadratic elements: mesh it more "
            "coarsely"
        )
    held = _held_faces_of_other(other, args)
    in_place = bool(args.get("tool_part_in_place", False))
    turned = 0.0
    if not in_place:
        mesh, turned = aimed_at(other.mesh, held, aim, direction)
        other = replace(other, mesh=mesh)
    # What the call says about yielding is about the part. The other one yields if its brief
    # names a metal, unless the call wants no yielding at all.
    its = _behaviour(
        other,
        {},
        args.get("with_yielding") is not False and metal_of(other.brief) is not None,
    )
    along = np.asarray(direction) / float(np.linalg.norm(direction))
    settings |= {
        "press_direction": (along + 0.0).tolist(),  # no minus zero
        "tool_part_dir": other.folder,
        "tool_part_held_faces": list(held),
        "tool_part_in_place": in_place,
        "tool_part_turned_deg": turned,
        "tool_part_youngs_modulus_mpa": other.youngs_modulus_mpa,
        "tool_part_poisson_ratio": other.poisson_ratio,
        "tool_part_yield_stress_mpa": its.yield_stress_mpa,
        "tool_part_yield_stress_source": its.yield_stress_source,
        "tool_part_allowable_von_mises_mpa": other.chosen.allowable_von_mises_mpa,
        "tool_part_design_brief_sha256": other.chosen.design_brief_sha256,
    }
    if in_place:
        del settings["aim_mm"]

    def body(
        of: OpenPart, how: _Behaviour, supports: tuple[DirichletBC3D, ...]
    ) -> PressedBody:
        return PressedBody(
            of.mesh,
            of.material,
            how.law,
            tuple(t for b in supports for t in b.face_tags),
            supports,
            of.youngs_modulus_mpa,
            how.yield_stress_mpa,
        )

    pair = bring_together(
        body(part, own, part.supports),
        body(
            other, its, (DirichletBC3D("held", held, ("x", "y", "z"), (0.0, 0.0, 0.0)),)
        ),
        direction,
        depth_mm=goal.depth_mm,
        force_n=goal.force_n,
        size_mm=goal.size_mm,
        max_nodes=max(goal.max_nodes, len(part.mesh.nodes) + len(other.mesh.nodes)),
        ahead_only=in_place,
    )
    ctx.check_dofs(3 * len(pair.mesh.nodes))
    ctx.consume_fem_solves(1)
    stays = {b.yield_stress_mpa for b in (own, its)} != {None}
    history = press_parts(
        pair,
        depth_mm=goal.depth_mm,
        force_n=goal.force_n,
        load_steps=goal.load_steps,
        lift_off=stays,
        config=goal.config,
    )
    part.warnings.extend(f"The other part: {w}" for w in other.warnings)
    meaning = _pushes_with(history, "the other part")
    for of, who, how, name in (
        (part, "Your part", own, ""),
        (other, "The other part", its, "other_part_"),
    ):
        meaning += _left_behind(
            of,
            history,
            who=who,
            then="they are apart again",
            yields=how.yield_stress_mpa is not None,
            name=name,
        )
    return finish(
        ctx,
        part,
        history,
        name="tool_contact",
        meaning=meaning,
        settings=settings,
        limits=(
            "The two parts slide on each other without friction.",
            f"The other part is held and moved by {', '.join(held)}, which "
            f"{'keeps its' if len(held) == 1 else 'keep their'} shape.",
            "Only the other part loads yours. The loads of both setups are left out.",
            _ROUND_FACES,
            "Between two elastic parts, one with a ball-shaped end, the force is within 4% "
            "of Hertz. The largest pressure depends more on the mesh than the force and the "
            "area do.",
        ),
    )


def _pushes_with(history: PartHistory, what: str) -> str:
    """How hard, and on what area."""
    found = history.findings
    said = (
        f"Pressed in by {short(found['tool_travel_mm'])} mm, {what} pushes with "
        f"{found['tool_force_n']:.4g} N"
    )
    if found["contact_resolved"]:
        return (
            f"{said} on {short(found['contact_area_mm2'])} mm². The mean contact pressure "
            f"is {short(found['mean_contact_pressure_mpa'])} MPa."
        )
    if found["estimated_contact_pressure_mpa"] is not None:
        return (
            f"{said}. The contact is narrower than the elements. By formula, its mean "
            f"pressure is about {found['estimated_contact_pressure_mpa']:.2g} MPa."
        )
    if not found["tool_force_n"] > 0.0:
        return f"{said}."
    return f"{said}. It rests on an edge of your part."


def _left_behind(
    part: OpenPart,
    history: PartHistory,
    *,
    who: str,
    then: str,
    yields: bool,
    name: str = "",
) -> str:
    """What it does to one of the parts: its stress, or whether it yields and by how much."""
    found = history.findings
    resolved = found["contact_resolved"]
    if not yields:
        if not resolved:
            return ""
        where = "" if who == "The metal" else f" in {who[0].lower()}{who[1:]}"
        return against_allowable(part, found[f"{name}peak_von_mises_mpa"], where)
    dent = found[f"{name}dent_mm"]
    if not resolved:
        return ""
    if found[f"{name}largest_plastic_strain"] == 0.0:
        return f" {who} does not yield."
    if dent is None:
        return ""
    return f" {who} yields, and a dent of {short(dent)} mm stays when {then}."


__all__ = ("CONTACT_PROPERTIES", "press_into_part", "with_round_faces_of")
