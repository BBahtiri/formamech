"""Design steps on the CAD file of the user's own part.

``design.round_corners_3d`` gives sharp inner corners the radius that the part check says
they need. The result is a new STEP file in the same workspace, meshed and with the brief of
the part, so the check can run again at once. The old file stays beside it.

``design.lighten_part_3d`` cuts pockets into the flat walls of the part where the material
carries the least. It makes several versions, each lighter than the one before, checks them
all against the brief and ranks them like any other candidates.

``design.reshape_part_3d`` moves the flat faces of the part, outwards where it is too weak and
inwards where it is stronger than it has to be, and checks and ranks its versions as well.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from piginot.harness.artifacts import ArtifactKind
from piginot.harness.contracts import CapabilityDomain, CapabilitySpec, CostClass
from piginot.harness.domains.candidates import MadeVersion, rank_versions
from piginot.harness.domains.part_brief import CORNER_RADIUS, PEAK_CHECK, _workspace
from piginot.harness.domains.part_learning import TRAINED_START
from piginot.harness.registry import CapabilityRegistry
from piginot.harness.session import HarnessContext

if TYPE_CHECKING:
    from piginot.certify.candidate_ranking import CandidateResult
    from piginot.certify.part_check import PartRequirement
    from piginot.geometry.mesh3d import CanonicalMesh3D
    from piginot.optimization.pocket_layout_3d import Wall
    from piginot.ui.workbench_3d.brief_3d import DesignBrief3D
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
    from piginot.certify.failure_regression import FAILURE_REGRESSION_FILENAME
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
        keep_push=True,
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
    if (brief.get("regression_suite") or {}).get("status") == "carried":
        ctx.record_artifact(ws.root / FAILURE_REGRESSION_FILENAME)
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
        "warnings": brief.get("warnings", []),
    }


#: Nodes of the mesh on which the search for pockets solves the part.
_SEARCH_NODES = 7_000
#: Share of the time of a call for the search. The checks take most of the rest.
_SEARCH_SHARE = 0.35
_AXES = ("x", "y", "z")
_REDUCTIONS_PCT = (10.0, 20.0, 30.0, 40.0)


def _search_mesh(step: Path, nodes: int) -> tuple[CanonicalMesh3D, float]:
    """The part with about as many nodes as the search has time for, and their distance."""
    from piginot.cad.importing_3d import import_cad_3d

    size = 6.0
    imported = import_cad_3d(step, mesh_size_mm=size)
    for _ in range(3):
        off = len(imported.mesh.nodes) / nodes
        if 0.5 <= off <= 1.6:
            break
        # Between a sheet (squared) and a block (cubed), and no finer than is any use.
        size *= min(max(off ** (1.0 / 2.5), 0.4), 2.5)
        imported = import_cad_3d(step, mesh_size_mm=size)
    return imported.mesh, size


def _wall_outline(mesh: CanonicalMesh3D, wall: Wall) -> list[list[list[float]]]:
    """The edges of the face of a wall in the plane across it, as closed lines."""
    import numpy as np

    triangles = np.asarray(mesh.surface_triangles, dtype=np.int64)[
        np.asarray(mesh.semantic_face_tags[wall.faces[1]], dtype=np.int64)
    ][:, :3]
    sides = {(int(t[i]), int(t[(i + 1) % 3])) for t in triangles for i in range(3)}
    after = {a: b for a, b in sides if (b, a) not in sides}
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    plane = [(wall.axis + 1) % 3, (wall.axis + 2) % 3]
    lines: list[list[list[float]]] = []
    while after:
        start, at = after.popitem()
        line = [start]
        while at != start and at in after:
            line.append(at)
            at = after.pop(at)
        lines.append([[round(float(v), 3) for v in nodes[n][plane]] for n in line])
    return sorted(lines, key=len, reverse=True)


def _part_and_brief(
    ctx: HarnessContext, args: Mapping[str, Any]
) -> tuple[Workbench3DWorkspace, Mapping[str, Any], Path, DesignBrief3D]:
    """The part of the workspace: its preview, its CAD file and what it has to carry."""
    from piginot.ui.workbench_3d.brief_3d import load_design_brief

    ws = _workspace(ctx, args)
    preview, step = ws.load_preview(), ws.step_file()
    if preview is None:
        raise FileNotFoundError(
            "no 3D part in this workspace; call cad.import_3d or cad.generate_sample_3d first"
        )
    if step is None:
        raise ValueError(
            "this part has no CAD file to change; import it from a STEP file"
        )
    loaded = load_design_brief(ws)
    if loaded is None:
        raise FileNotFoundError(
            "no design brief for the imported part; call cad.set_design_brief_3d "
            "to state the clamped faces, the loads and the material"
        )
    ctx.record_input(step, ArtifactKind.CAD_FILE)
    return ws, preview, step, loaded[0]


def _faces_that_stay(
    args: Mapping[str, Any], preview: Mapping[str, Any], brief: DesignBrief3D
) -> frozenset[str]:
    tags = {str(g["face_tag"]) for g in preview["face_groups"]}
    keep = {str(t) for t in args.get("keep_faces") or ()}
    if not keep <= tags:
        raise ValueError(f"the part has no face {sorted(keep - tags)[0]}")
    return frozenset(keep | {f.face_tag for f in brief.faces})


def _output_dir(
    ctx: HarnessContext, args: Mapping[str, Any], ws: Workbench3DWorkspace
) -> Path:
    raw = args.get("output_dir")
    if isinstance(raw, str) and raw.strip():
        return ctx.resolve_path(raw)
    return ws.root / "candidates_3d"


def _lighten(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
    from piginot.cad.part_edits import cut_pockets, standard_radius_mm
    from piginot.certify.candidate_ranking import setup_from_roles
    from piginot.certify.part_check import (
        face_areas_mm2,
        rotate_tractions,
        turn_axis_for,
    )
    from piginot.optimization.lighten_3d import NothingToRemove, lighten
    from piginot.optimization.pocket_layout_3d import walls_of

    started = time.monotonic()
    ws, preview, step, brief = _part_and_brief(ctx, args)
    keep = _faces_that_stay(args, preview, brief)
    axes = [_AXES.index(str(a)) for a in args.get("directions") or _AXES]
    asked = sorted({float(p) for p in args.get("reductions_pct") or _REDUCTIONS_PCT})

    mesh, element = _search_mesh(step, _SEARCH_NODES)
    ctx.check_dofs(3 * len(mesh.nodes))
    size = sorted(
        max(float(n[i]) for n in mesh.nodes) - min(float(n[i]) for n in mesh.nodes)
        for i in range(3)
    )
    min_wall = float(args.get("min_wall_mm") or max(round(0.06 * size[1], 1), 0.5))
    own = args.get("cutter_radius_mm")
    radius = standard_radius_mm(min_wall) if own is None else float(own)
    walls = walls_of(mesh, axes=axes, keep=keep, min_wall_mm=min_wall, radius_mm=radius)
    if own is None and walls:
        # A cutter much longer than it is thick bends away.
        deepest = max(w.thickness_mm for w in walls)
        if radius < 0.1 * deepest:
            radius = standard_radius_mm(0.1 * deepest)
            walls = walls_of(
                mesh, axes=axes, keep=keep, min_wall_mm=min_wall, radius_mm=radius
            )
    if not walls:
        raise NothingToRemove(
            "no flat wall of this part has room for a pocket: beside its rim of "
            f"{min_wall:g} mm it needs {2.0 * radius:g} mm for the cutter, on faces "
            "without a support or a load. A smaller min_wall_mm or cutter_radius_mm may "
            "help"
        )
    ctx.record_resolved_argument("min_wall_mm", min_wall)
    ctx.record_resolved_argument("cutter_radius_mm", radius)

    ctx.consume_fem_solves(1)
    setup = setup_from_roles(mesh, [f.document() for f in brief.faces])
    loads = setup.traction_bcs
    turned = rotate_tractions(
        loads,
        turn_axis_for(mesh, loads, face_areas_mm2(mesh)),
        float(args.get("direction_shift_deg", 10.0)),
    )
    plan = lighten(
        mesh,
        walls,
        youngs_modulus_mpa=brief.material.youngs_modulus_mpa,
        poisson_ratio=brief.material.poisson_ratio,
        dirichlet_bcs=setup.dirichlet_bcs,
        load_cases=(loads, turned),
        reductions=[p / 100.0 for p in asked],
        min_wall_mm=min_wall,
        radius_mm=radius,
        element_mm=element,
        deadline=started + _SEARCH_SHARE * ctx.harness.seconds_per_call,
    )

    out_dir = _output_dir(ctx, args, ws)
    made: list[MadeVersion] = []
    versions: list[dict[str, Any]] = []
    notes = [
        f"The search for pockets ran out of time before {100.0 * r:g}% less"
        for r in plan.not_reached
    ]
    for part in plan.parts:
        share = 100.0 * part.asked
        if not part.pockets:
            notes.append(f"No pocket that is worth making takes {share:g}%")
            continue
        if made and part.removed <= versions[-1]["removed_pct"] / 100.0 + 0.005:
            notes.append(
                f"{share:g}% less is more than pockets with these walls can take"
            )
            continue
        cid = f"lighter-{share:g}".replace(".", "p")
        path = out_dir / "steps" / "lighter" / f"{step.stem}-{cid}.step"
        before, after = cut_pockets(step, path, part.pockets)
        removed = 100.0 * (1.0 - after / before)
        if abs(removed - share) > 0.25 * share:
            notes.append(
                f"{removed:.0f}% less is the nearest to {share:g}% that pockets worth "
                "making come"
            )
        made.append(
            MadeVersion(
                candidate_id=cid,
                label=f"{removed:.0f}% lighter",
                step=path,
                parameters={"pockets": float(len(part.pockets))},
            )
        )
        versions.append(
            {
                "candidate_id": cid,
                "asked_pct": share,
                "removed_pct": removed,
                "pockets": [
                    {
                        "wall": next(k for k, w in enumerate(walls) if w is wall),
                        "depth_mm": round(p.high_mm - p.low_mm, 3),
                        "area_mm2": round(p.area_mm2, 2),
                        "outline_mm": [
                            {
                                "to": [round(float(v), 3) for v in end],
                                "arc": middle is not None,
                            }
                            for _, end, middle in p.outline()
                        ],
                    }
                    for wall, p in zip(part.walls, part.pockets, strict=True)
                ],
            }
        )
    if not made:
        raise NothingToRemove(
            "; ".join(notes) + ". Ask for more, or allow thinner walls"
        )

    def lightened(solved: Sequence[CandidateResult]) -> Mapping[str, Any]:
        # How much further a version gives way, from the exact solves of the two parts
        # under the same loads. Without both solves nothing is said.
        energy = {r.candidate_id: r.strain_energy_mj for r in solved}
        whole = energy.get("current")
        for version in versions:
            own = energy.get(version["candidate_id"])
            if whole and own:
                version["times_softer"] = own / whole
        return {
            "lighten": {
                "min_wall_mm": min_wall,
                "cutter_radius_mm": radius,
                "removable_pct": 100.0 * plan.removable,
                "search_solves": plan.steps,
                "notes": notes,
                "walls": [
                    {
                        "axis": _AXES[w.axis],
                        "faces": list(w.faces),
                        "thickness_mm": round(w.thickness_mm, 3),
                        "outline_mm": _wall_outline(mesh, w),
                    }
                    for w in walls
                ],
                "versions": versions,
            }
        }

    return rank_versions(
        ctx,
        {
            "mesh_size_mm": float(preview.get("mesh_size_mm") or 6.0),
            "load_steps": 1,
            **{k: args[k] for k in _FOR_THE_RANKING if k in args},
        },
        started=started,
        made=made,
        more_from=lightened,
    )


#: Nodes of the meshes on which the versions of a reshaped part are tried.
_TRIAL_NODES = 5_000
#: Just over what is asked for, as the check of a finished part never agrees to the last percent.
_AIMS = (1.05, 1.2, 1.4)


def _share_used(
    ctx: HarnessContext, ws: Workbench3DWorkspace, mesh_id: str, wanted: PartRequirement
) -> float | None:
    """How much of what it may bear the part bears, from its last check if there is one."""
    path = ws.root / "certification_3d" / "part_check.json"
    if not path.is_file():
        return None
    report = json.loads(path.read_text(encoding="utf-8"))
    if (report.get("part") or {}).get("mesh_id") != mesh_id:
        return None
    ctx.record_input(path, ArtifactKind.PART_CHECK)
    used = [
        (1.0 if s["name"] == "nominal" else wanted.held_out_margin)
        * wanted.safety_factor_target
        / float(s["safety_factor"])
        for s in report.get("scenarios") or ()
        if s.get("safety_factor")
    ]
    return max(used, default=None)


def _out_of_reach(
    used: Sequence[float], aims: Sequence[float], target: float
) -> list[str]:
    """What to say when the faces have too little room for the highest aim."""
    if len(used) == len(aims) and used[-1] * aims[-1] <= 1.02:
        return []
    return [
        f"With these faces the part gets to about {target / min(used):.3g} as its safety "
        "factor. Let more faces move, or move them further"
    ]


def _reshape(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
    from piginot.cad.importing_3d import import_cad_3d
    from piginot.cad.part_edits import move_faces
    from piginot.certify.candidate_ranking import setup_from_roles
    from piginot.certify.part_check import (
        face_areas_mm2,
        rotate_tractions,
        turn_axis_for,
    )
    from piginot.optimization.reshape_3d import LoadedPart, reshape, rooms_of
    from piginot.ui.workbench_3d.brief_3d import brief_at_same_place

    started = time.monotonic()
    ws, preview, step, brief = _part_and_brief(ctx, args)
    keep = _faces_that_stay(args, preview, brief)
    aims = sorted({float(a) for a in args.get("aims") or _AIMS})
    first, element = _search_mesh(step, _TRIAL_NODES)
    ctx.check_dofs(3 * len(first.nodes))
    own_limit = args.get("max_move_mm")
    rooms, left_out = rooms_of(
        step,
        first,
        keep=keep,
        keep_outside=bool(args.get("keep_outside", False)),
        may_thin=bool(args.get("may_thin", True)),
        max_move_mm=None if own_limit is None else float(own_limit),
    )
    wanted = brief.requirement(args)
    shift = wanted.direction_shift_deg
    margin = wanted.held_out_margin if args.get("held_out", True) else 0.0

    def loaded(path: Path) -> LoadedPart:
        mesh = first if path == step else import_cad_3d(path, mesh_size_mm=element).mesh
        there = brief_at_same_place(brief, first, mesh)[0]
        setup = setup_from_roles(mesh, [f.document() for f in there.faces])
        loads = setup.traction_bcs
        cases = [(max(1.0, wanted.overload_factor * margin), loads)]
        if margin > 0.0 and shift > 0.0:
            axis = turn_axis_for(mesh, loads, face_areas_mm2(mesh))
            cases.append((margin, rotate_tractions(loads, axis, shift)))
        return LoadedPart(mesh, setup.dirichlet_bcs, cases)

    ctx.consume_fem_solves(1)
    target = float(wanted.safety_factor_target)
    plan = reshape(
        step,
        rooms,
        load=loaded,
        youngs_modulus_mpa=brief.material.youngs_modulus_mpa,
        poisson_ratio=brief.material.poisson_ratio,
        may_bear_mpa=wanted.limit_mpa / target,
        used_now=_share_used(ctx, ws, str(preview["geometry_id"]), wanted),
        aims=aims,
        deadline=started + _SEARCH_SHARE * ctx.harness.seconds_per_call,
    )

    out_dir = _output_dir(ctx, args, ws)
    made: list[MadeVersion] = []
    versions: list[dict[str, Any]] = []
    notes = _out_of_reach([p.used for p in plan.parts], aims, target)
    if plan.refused:
        notes.append(
            f"{plan.refused} of the {plan.refused + plan.solves} versions that the search "
            "tried lost a face, or left a held or loaded one less than half or more than "
            "twice as large, so the search went less far"
        )
    for part in plan.parts:
        if not part.moves or any(list(part.moves) == v["_moves"] for v in versions):
            continue
        cid = f"reshaped-{len(made) + 1}"
        path = out_dir / "steps" / "reshaped" / f"{step.stem}-{cid}.step"
        before, after = move_faces(step, path, part.moves)
        change = 100.0 * (after / before - 1.0)
        size = f"{abs(change):.0f}% {'heavier' if change > 0.0 else 'lighter'}"
        made.append(
            MadeVersion(
                candidate_id=cid,
                label="as heavy as before" if abs(change) < 0.5 else size,
                step=path,
                parameters={"moved_faces": float(len(part.moves))},
            )
        )
        versions.append(
            {
                "_moves": list(part.moves),
                "candidate_id": cid,
                "aim": part.aim,
                "expected_safety_factor": target / part.used,
                "volume_change_pct": change,
                "moves": [{"face": m.face, "by_mm": m.by_mm} for m in part.moves],
            }
        )
    if not made:
        raise ValueError(
            "the part is already the lightest one that these faces can make for its loads"
        )
    return rank_versions(
        ctx,
        {
            "mesh_size_mm": float(preview.get("mesh_size_mm") or 6.0),
            "load_steps": 1,
            **{k: args[k] for k in _FOR_THE_RANKING if k in args},
        },
        started=started,
        made=made,
        more={
            "reshape": {
                "workspace_dir": ctx.relative_path(ws.root),
                "geometry_id": str(preview["geometry_id"]),
                "safety_factor_target": target,
                "safety_factor_found_now": target / plan.used_now,
                "search_solves": plan.solves,
                "notes": notes,
                "faces": [
                    {
                        "face": f.face,
                        "normal": [round(float(c), 6) for c in f.normal],
                        "behind_mm": round(f.behind_mm, 3),
                        "inwards_mm": round(f.inwards_mm, 3),
                        "outwards_mm": round(f.outwards_mm, 3),
                    }
                    for f in rooms
                ],
                "left_out": left_out,
                "versions": [
                    {k: v for k, v in version.items() if k != "_moves"}
                    for version in versions
                ],
            }
        },
    )


#: What a call says about the checks and the ranking.
_FOR_THE_RANKING = (
    "workspace_dir",
    "output_dir",
    "mesh_size_mm",
    "held_out",
    "rank_by",
    "overload_factor",
    "direction_shift_deg",
    "peak_check",
    "corner_radius_mm",
    "trained_start",
)


#: The part of the input that is about the checks and the ranking.
_CHECKS: Mapping[str, Any] = {
    "mesh_size_mm": {
        "type": "number",
        "minimum": 0.1,
        "maximum": 100.0,
        "description": "For the checks. Without it, that of the part.",
    },
    "held_out": {"type": "boolean", "default": True},
    "rank_by": {
        "type": "string",
        "enum": ["lightest", "safety_factor", "sf_per_volume"],
        "default": "lightest",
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
    "peak_check": PEAK_CHECK,
    "corner_radius_mm": CORNER_RADIUS,
    "trained_start": TRAINED_START,
    "output_dir": {
        "type": "string",
        "description": "Defaults to candidates_3d inside the 3D workspace.",
    },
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
            tags=("design", "cad", "3d", "corner", "radius", "round", "step"),
            epistemic_scope=(
                "Changes the shape and solves nothing. The radius is an estimate until "
                "certify.check_part_3d has solved the part with it."
            ),
        ),
        _round,
    )
    reg.register(
        CapabilitySpec(
            name="design.lighten_part_3d",
            domain=CapabilityDomain.OPTIMIZE,
            summary="Cut pockets into your part where it needs the least material, and check every version.",
            description=(
                "Finds the flat walls of the part and cuts pockets through them where the "
                "material carries the least under the design brief (topology optimisation "
                "with one density for the whole depth of a wall, so a milling cutter can "
                "make every pocket: straight sides, round corners of the cutter radius). "
                "Clamped, supported and loaded faces, holes, steps and the rim of each "
                "wall stay as they are. It writes one STEP file for each reduction asked "
                "for and checks all of them and the part itself like "
                "design.rank_candidates_3d: exact solves with the held-out loads, the "
                "lightest version that passes first, and its peak stress followed onto "
                "finer meshes. Take one over with design.adopt_candidate_3d."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "workspace_dir": {"type": "string"},
                    "reductions_pct": {
                        "type": "array",
                        "items": {"type": "number", "minimum": 1.0, "maximum": 80.0},
                        "minItems": 1,
                        "maxItems": 8,
                        "default": list(_REDUCTIONS_PCT),
                        "description": "How much lighter the versions are to be, in percent.",
                    },
                    "min_wall_mm": {
                        "type": "number",
                        "minimum": 0.2,
                        "maximum": 200.0,
                        "description": (
                            "Thinnest wall that stays beside a pocket. Without it, 6% of "
                            "the second largest dimension of the part."
                        ),
                    },
                    "cutter_radius_mm": {
                        "type": "number",
                        "minimum": 0.1,
                        "maximum": 200.0,
                        "description": (
                            "Radius of the corners of the pockets. Without it, that of "
                            "DIN 250 above the thinnest wall."
                        ),
                    },
                    "keep_faces": {
                        "type": "array",
                        "items": {"type": "string"},
                        "maxItems": 200,
                        "description": "More faces that no pocket may go through.",
                    },
                    "directions": {
                        "type": "array",
                        "items": {"type": "string", "enum": list(_AXES)},
                        "minItems": 1,
                        "maxItems": 3,
                        "description": "Along which axes pockets may go. Without it, all.",
                    },
                    **_CHECKS,
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.SOLVER_ORACLE,
            default_fem_solves=16,
            tags=(
                *("design", "3d", "lighter", "mass", "weight", "pockets", "milling"),
                *("topology-optimization", "simp", "step", "brief"),
            ),
            epistemic_scope=(
                "The search says where material is worth the least, on a coarse mesh and "
                "for stiffness. What each version carries comes from its own exact check, "
                "which is numerical agreement with the FEM model and not an experiment."
            ),
        ),
        _lighten,
    )
    reg.register(
        CapabilitySpec(
            name="design.reshape_part_3d",
            domain=CapabilityDomain.OPTIMIZE,
            summary="Move the flat faces of your part until it carries its loads with little material, and check every version.",
            description=(
                "For a part that does not reach its safety factor, or has far more of it "
                "than it needs. Moves flat faces of the CAD file outwards where the part is "
                "too weak and inwards where it is stronger than it has to be; the faces "
                "around them follow. Clamped, supported and loaded faces stay, as do round "
                "and sloped ones and flat ones that end in a round or a slope. The search "
                "tries some 20 versions on a coarse mesh, starting from the last part check "
                "when there is one, and writes one STEP file for each aim. These and the "
                "part itself are then checked and ranked like in "
                "design.rank_candidates_3d, the lightest one that passes first. Take one "
                "over with design.adopt_candidate_3d."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "workspace_dir": {"type": "string"},
                    "aims": {
                        "type": "array",
                        "items": {"type": "number", "minimum": 0.5, "maximum": 5.0},
                        "minItems": 1,
                        "maxItems": 6,
                        "default": list(_AIMS),
                        "description": (
                            "Safety factors that the versions aim at, over the one of the "
                            "brief: 1.05 for just enough."
                        ),
                    },
                    "keep_faces": {
                        "type": "array",
                        "items": {"type": "string"},
                        "maxItems": 200,
                        "description": "More faces that stay where they are.",
                    },
                    "may_thin": {
                        "type": "boolean",
                        "default": True,
                        "description": (
                            "Whether faces may also go inwards, where the part is "
                            "stronger than it has to be."
                        ),
                    },
                    "keep_outside": {
                        "type": "boolean",
                        "default": False,
                        "description": "Whether the part has to stay within its outer dimensions.",
                    },
                    "max_move_mm": {
                        "type": "number",
                        "minimum": 0.1,
                        "maximum": 1000.0,
                        "description": (
                            "Furthest that a face may go. A wall gets at most 45% thinner "
                            "or 90% thicker in any case."
                        ),
                    },
                    **_CHECKS,
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.SOLVER_ORACLE,
            default_fem_solves=13,
            tags=(
                *("design", "3d", "stronger", "thicker", "thinner", "mass", "weight"),
                *("shape-optimization", "faces", "step", "brief"),
            ),
            epistemic_scope=(
                "The search says how far to move the faces, on a coarse mesh and with small "
                "strains. What each version carries comes from its own exact check, which "
                "is numerical agreement with the FEM model and not an experiment."
            ),
        ),
        _reshape,
    )


def register_capabilities(reg: CapabilityRegistry) -> None:
    """Register the design steps on the user's own part into ``reg``."""
    _register(reg)


__all__ = ("register_capabilities",)
