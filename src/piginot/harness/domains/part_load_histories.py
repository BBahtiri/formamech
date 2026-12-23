"""Load histories on the project's own part: past yield, pressure, rubber, contact, impact.

The solver is one (:mod:`piginot.stateful.part_histories_3d`); each function here reads
what a question needs from the part workspace, asks it, and says in words what came out.
The capabilities that call them are registered with the ones that run the same physics on
a test piece, so a caller finds one tool for one question.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from piginot.certify.material_presets import FRACTURE_PRESETS, MATERIAL_PRESETS
from piginot.harness.domains.part_inputs import (
    PART_MATERIAL_PROPERTIES,
    PartMaterial,
    resolve_part_material,
    save_nodal_fields,
)
from piginot.harness.session import HarnessContext

if TYPE_CHECKING:
    from piginot.contracts import MaterialSpec
    from piginot.fem.backend_3d import DirichletBC3D, TractionBC3D
    from piginot.geometry.mesh3d import CanonicalMesh3D
    from piginot.stateful.part_histories_3d import PartHistory, PartState
    from piginot.ui.workbench_3d.brief_3d import DesignBrief3D
    from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace

PART_HISTORY_SCHEMA: Final = "formamech.part-load-history-3d-v1"

_LOAD_FACTOR: Final[Mapping[str, Any]] = {
    "type": "number",
    "exclusiveMinimum": 0.0,
    "maximum": 1000.0,
    "default": 1.0,
    "description": "Multiple of the loads that the part's setup states.",
}
LOAD_STEPS: Final[Mapping[str, Any]] = {
    "type": "integer",
    "minimum": 1,
    "maximum": 400,
    "default": 10,
    "description": "Steps to the full load. A step that fails is halved by itself.",
}
YIELD_PROPERTIES: Final[Mapping[str, Any]] = {
    "yield_stress_mpa": {
        "type": "number",
        "minimum": 0.01,
        "description": (
            "Default: the typical value of the brief's material, or else the stress that "
            "the brief allows."
        ),
    },
    "tangent_modulus_mpa": {
        "type": "number",
        "minimum": 0.0,
        "description": (
            "Slope of the stress-strain curve past yield. Default: a hundredth of "
            "Young's modulus, as EN 1993-1-5 allows for steel."
        ),
    },
}

PLASTICITY_PROPERTIES: Final[Mapping[str, Any]] = {
    **PART_MATERIAL_PROPERTIES,
    **YIELD_PROPERTIES,
    "load_factor": _LOAD_FACTOR,
    "load_steps": LOAD_STEPS,
    "unload": {
        "type": "boolean",
        "default": True,
        "description": "Take the load off again, to see what stays bent.",
    },
}

PRESSURE_PROPERTIES: Final[Mapping[str, Any]] = {
    **PART_MATERIAL_PROPERTIES,
    "pressure_mpa": {
        "type": "number",
        "description": (
            "Pressure on the pressure faces, pushing into the part. Default: the pressures "
            "of the design brief."
        ),
    },
    "pressure_faces": {
        "type": "array",
        "items": {"type": "string"},
        "minItems": 1,
        "description": "Faces under pressure. Default: those of the design brief.",
    },
    "load_factor": _LOAD_FACTOR,
    "load_steps": LOAD_STEPS,
}

RUBBER_PROPERTIES: Final[Mapping[str, Any]] = {
    **PART_MATERIAL_PROPERTIES,
    "stiffness_ratios": {
        "type": "array",
        "items": {"type": "number", "exclusiveMinimum": 0.0},
        "maxItems": 8,
        "description": (
            "Extra stiffness of each relaxing branch over the long-term stiffness. "
            "Default: 0.3. An empty list leaves rate effects out."
        ),
    },
    "relaxation_times_s": {
        "type": "array",
        "items": {"type": "number", "exclusiveMinimum": 0.0},
        "maxItems": 8,
        "description": "Relaxation time of each branch. Default: 0.5 s.",
    },
    "softening": {
        "type": "boolean",
        "default": True,
        "description": "Softening after the first load (Mullins effect).",
    },
    "softening_r": {
        "type": "number",
        "exclusiveMinimum": 1.0,
        "default": 2.5,
        "description": "Ogden-Roxburgh r: the stress falls by at most 1/r.",
    },
    "softening_m_mpa": {
        "type": "number",
        "exclusiveMinimum": 0.0,
        "description": (
            "Ogden-Roxburgh m: the energy density over which softening builds up. "
            "Default: a fortieth of Young's modulus."
        ),
    },
    "softening_beta": {"type": "number", "minimum": 0.0, "default": 0.1},
    "load_factor": _LOAD_FACTOR,
    "cycles": {"type": "integer", "minimum": 1, "maximum": 20, "default": 3},
    "cycle_time_s": {
        "type": "number",
        "exclusiveMinimum": 0.0,
        "default": 1.0,
        "description": "Time to load and unload once.",
    },
    "steps_per_cycle": {
        "type": "integer",
        "minimum": 4,
        "maximum": 400,
        "default": 20,
    },
}

IMPACT_PROPERTIES: Final[Mapping[str, Any]] = {
    **PART_MATERIAL_PROPERTIES,
    "density_g_per_cm3": {
        "type": "number",
        "exclusiveMinimum": 0.0,
        "description": "Default: the density of the design brief. Steel has 7.85.",
    },
    "load_shape": {
        "type": "string",
        "enum": ["sudden", "half_sine"],
        "default": "sudden",
        "description": (
            "Sudden: the load is there at once and stays. Half sine: it rises and falls "
            "within the pulse duration."
        ),
    },
    "pulse_duration_s": {
        "type": "number",
        "exclusiveMinimum": 0.0,
        "description": "Default: half the slowest natural period of the part.",
    },
    "end_time_s": {
        "type": "number",
        "exclusiveMinimum": 0.0,
        "description": "Default: three natural periods after the pulse.",
    },
    "damping_ratio": {
        "type": "number",
        "minimum": 0.0,
        "maximum": 0.9,
        "default": 0.02,
        "description": "Of the slowest natural mode, as a share of critical damping.",
    },
    "steps_per_period": {
        "type": "integer",
        "minimum": 10,
        "maximum": 400,
        "default": 30,
    },
    "load_factor": _LOAD_FACTOR,
}


# -- what every one of them reads ----------------------------------------------------------


@dataclass(frozen=True, slots=True, eq=False)
class OpenPart:
    """The part of a call with what its setup states."""

    folder: str
    ws: Workbench3DWorkspace
    #: As it is in the workspace. The solve may run on a finer one.
    own_mesh: CanonicalMesh3D
    mesh: CanonicalMesh3D
    supports: tuple[DirichletBC3D, ...]
    loads: tuple[TractionBC3D, ...]
    chosen: PartMaterial
    brief: DesignBrief3D | None
    youngs_modulus_mpa: float
    poisson_ratio: float
    warnings: list[str]

    @property
    def material(self) -> MaterialSpec:
        return self.chosen.material


def open_part(
    ctx: HarnessContext, args: Mapping[str, Any], *, second: str | None = None
) -> OpenPart:
    """The part a call is about, or the ``second`` one in the folder of that name.

    The second is there to press on the first. Its loads are left out, and what the call
    says about the material is not about it.
    """
    from piginot.geometry.mesh3d import CellType3D, elevate_to_tet10
    from piginot.stateful.rubber import moduli_at_rest
    from piginot.ui.workbench_3d.brief_3d import brief_in_sync, load_design_brief
    from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace

    folder = second or str(args["workspace_dir"])
    ws = Workbench3DWorkspace(ctx.resolve_path(folder))
    own = ws.load_mesh()
    if own is None:
        raise FileNotFoundError(f"no 3D mesh in workspace {folder}")
    ctx.check_dofs(len(own.nodes) * 3)
    ctx.check_mesh_3d(own)
    supports, loads = ((), ()) if second else ws.boundary_conditions()
    warnings: list[str] = []
    mesh = own
    if own.cell_type is CellType3D.TET4:
        # Linear tetrahedra are far too stiff when a material flows or hardly changes
        # its volume. The corners keep their numbers, so fields still fit the part.
        finer = elevate_to_tet10(own)
        if len(finer.nodes) * 3 <= ctx.max_dofs:
            mesh = finer
        else:
            warnings.append(
                "The mesh has linear elements and is too large to give them a node on "
                "every edge. They are too stiff where a metal flows or rubber is "
                "squeezed: use a coarser mesh of quadratic elements."
            )
    chosen = resolve_part_material(
        ctx, ws, {} if second else args, second_part=second is not None
    )
    if (
        second
        and chosen.design_brief_sha256 is None
        and not ws.active_material_path.is_file()
    ):
        raise ValueError(
            f"the material of the part in {folder} is not known: save a design brief for "
            "that part, with its material and the faces it is held by"
        )
    loaded = load_design_brief(ws)
    brief = None if loaded is None or not brief_in_sync(ws, loaded[1]) else loaded[0]
    modulus, ratio = moduli_at_rest(chosen.material)
    return OpenPart(
        folder, ws, own, mesh, supports, loads, chosen, brief, modulus, ratio, warnings
    )


def preset_of(brief: DesignBrief3D | None) -> str | None:
    """The handbook material a brief was written with, by its name."""
    if brief is None:
        return None
    name = brief.material.name.strip().lower()
    return next(
        (k for k, v in MATERIAL_PRESETS.items() if str(v["name"]).lower() == name), None
    )


def metal_of(brief: DesignBrief3D | None) -> str | None:
    """:func:`preset_of`, for the materials that yield before they break."""
    preset = preset_of(brief)
    return None if preset in FRACTURE_PRESETS else preset


def yield_stress_of(part: OpenPart, args: Mapping[str, Any]) -> tuple[float, str]:
    """The yield stress (MPa), and where it comes from."""
    preset = preset_of(part.brief)
    if preset in FRACTURE_PRESETS and args.get("yield_stress_mpa") is None:
        raise ValueError(
            f"{MATERIAL_PRESETS[preset]['name']} cracks before it yields: look for the "
            "load at which the part breaks (multiphysics.solve_phase_field_fracture_3d), "
            "or give yield_stress_mpa"
        )
    if args.get("yield_stress_mpa") is not None:
        stress, source = float(args["yield_stress_mpa"]), "as given in the call"
    elif preset is not None:
        stress = float(MATERIAL_PRESETS[preset]["allowable_von_mises_mpa"])
        source = f"typical for {MATERIAL_PRESETS[preset]['name']}"
    elif part.brief is not None:
        stress = part.brief.material.allowable_von_mises_mpa
        source = "the stress your brief allows, taken as the yield stress"
    else:
        raise ValueError(
            "the yield stress of the material is not known: give yield_stress_mpa, or "
            "save a design brief with a material"
        )
    return stress, source


def yielding_metal(part: OpenPart, args: Mapping[str, Any]) -> tuple[Any, str]:
    """The metal's law past yield, and where its yield stress comes from."""
    from piginot.stateful.j2_advanced import FiniteStrainJ2Config

    stress, source = yield_stress_of(part, args)
    modulus = part.youngs_modulus_mpa
    tangent = args.get("tangent_modulus_mpa")
    slope = 0.01 * modulus if tangent is None else float(tangent)
    if not slope < modulus:
        raise ValueError("tangent_modulus_mpa must be smaller than Young's modulus")
    law = FiniteStrainJ2Config(
        youngs_modulus_mpa=modulus,
        poisson_ratio=part.poisson_ratio,
        yield_stress_mpa=stress,
        # Stress over plastic strain, from stress over total strain.
        linear_hardening_mpa=slope / (1.0 - slope / modulus),
    )
    return law, source


def _receipt(document: Mapping[str, Any]) -> str:
    """Hash of a result without what differs between two runs of the same inputs."""
    kept = {k: v for k, v in document.items() if k != "wall_time_s"}
    text = json.dumps(kept, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _save_close_up(
    ctx: HarnessContext, part: OpenPart, name: str, history: PartHistory
) -> dict[str, Any]:
    """The surface of the finer mesh with its fields, for the viewer."""
    from piginot.contracts import canonical_json_bytes
    from piginot.stateful.part_fracture_3d import crack_surface
    from piginot.ui.workbench_3d.state_3d import surface_face_groups

    mesh = history.mesh
    triangles = np.asarray(mesh.surface_triangles, dtype=np.int64)
    shown, places = np.unique(triangles, return_inverse=True)
    nodes = np.asarray(mesh.nodes, dtype=np.float64)[shown]
    # Beside the results, not among them: these fields do not fit the part's own mesh.
    folder = part.ws.results_dir / "close_ups"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}_mesh.json"
    path.write_bytes(
        canonical_json_bytes(
            {
                "nodes_mm": nodes.tolist(),
                "triangles": places.reshape(triangles.shape).tolist(),
                "face_groups": surface_face_groups(mesh),
                "node_count": len(mesh.nodes),
                "cell_count": len(mesh.cells),
            }
        )
        + b"\n"
    )
    ctx.record_artifact(path)
    cracks: dict[str, str] = {}
    for state in history.states if "open_damage" in history.findings else ():
        crack = crack_surface(mesh, state.fields, history.findings)
        if crack is None:
            continue
        at = folder / f"{name}_{state.id}_crack.json"
        document = {
            "nodes_mm": crack.at(np.asarray(mesh.nodes, dtype=np.float64)).tolist(),
            "displacement_mm": crack.at(state.fields.displacement_mm).tolist(),
            "triangles": crack.triangles.tolist(),
        }
        at.write_bytes(canonical_json_bytes(document) + b"\n")
        ctx.record_artifact(at)
        cracks[state.id] = ctx.relative_path(at)
    return {
        "mesh": ctx.relative_path(path),
        **({"cracks": cracks} if cracks else {}),
        "fields": {
            state.id: save_nodal_fields(
                ctx,
                part.ws,
                f"{folder.name}/{name}_{state.id}.npz",
                state.fields.displacement_mm[shown],
                state.fields.von_mises_mpa[shown],
                {k: v[shown] for k, v in state.fields.extra.items()},
            )
            for state in history.states
        },
    }


def finish(
    ctx: HarnessContext,
    part: OpenPart,
    history: PartHistory,
    *,
    name: str,
    meaning: str,
    settings: Mapping[str, Any],
    limits: Sequence[str],
    stopped: str | None = None,
    material_model: str | None = None,
) -> Mapping[str, Any]:
    """Save the fields and the result of a history, and return its document.

    ``stopped``: what to say first when the solve ended before its goal, where that is not
    a share of the stated load. ``material_model``: the law that was solved, where it is
    not the one of the brief.
    """
    document: dict[str, Any] = history.result.document()
    document["schema"] = PART_HISTORY_SCHEMA
    document["findings"] = dict(history.findings)
    document["settings"] = dict(settings)
    document["material_model"] = material_model or part.material.model
    document["design_brief_sha256"] = part.chosen.design_brief_sha256
    document["allowable_von_mises_mpa"] = part.chosen.allowable_von_mises_mpa
    document["warnings"] = [*part.warnings, *history.warnings]
    document["limits"] = list(limits)
    states: Sequence[PartState] = history.states
    solved_any = len(history.result.points) > 1
    if not solved_any:
        # What was read from the part at rest is no answer.
        document["findings"] = {}
        states = ()
        meaning = (
            "Not even the first step was solved, so there is no answer: "
            f"{history.result.convergence.reason}."
        )
    elif not history.converged and stopped is not None:
        meaning = stopped
    elif not history.converged:
        reached = history.result.convergence.last_converged_load_factor
        meaning = (
            f"The solve stopped at {reached:.0%} of the way, so this is not the answer "
            "for the whole load. What follows holds up to there. " + meaning
        )
    document["meaning"] = meaning
    document["receipt_sha256"] = _receipt(document)
    document["workspace_dir"] = part.folder
    own_nodes = len(part.own_mesh.nodes)
    document["states"] = [
        {
            "id": state.id,
            "label": state.label,
            "step": state.fields.point_index,
            "fields_npz": save_nodal_fields(
                ctx,
                part.ws,
                f"{name}_{state.id}.npz",
                state.fields.displacement_mm[:own_nodes],
                state.fields.von_mises_mpa[:own_nodes],
                {k: v[:own_nodes] for k, v in state.fields.extra.items()},
            ),
        }
        for state in states
    ]
    if states and history.mesh is not part.mesh:
        document["close_up"] = _save_close_up(ctx, part, name, history)
    path = part.ws.results_dir / f"{name}.json"
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    ctx.record_artifact(path)
    ctx.set_receipt(document["receipt_sha256"])
    return document


def short(value: float) -> str:
    """Three digits, and thousands written out."""
    return f"{float(f'{value:.3g}'):g}"


def _times(factor: float) -> str:
    return (
        "the stated load" if factor == 1.0 else f"{short(factor)} times the stated load"
    )


def against_allowable(part: OpenPart, stress_mpa: float, where: str = "") -> str:
    """The largest stress beside what the brief allows. ``where``: " in your part"."""
    allowed = part.chosen.allowable_von_mises_mpa
    said = f" The largest stress{where} is {short(stress_mpa)} MPa"
    if allowed is None:
        return f"{said}."
    side = "above" if stress_mpa > allowed else "within"
    return f"{said}, {side} the {short(allowed)} MPa that {'its' if where else 'the'} brief allows."


# -- the five questions --------------------------------------------------------------------


def load_part_past_yield(
    ctx: HarnessContext, args: Mapping[str, Any]
) -> Mapping[str, Any]:
    from piginot.stateful.load_history_3d import LoadHistoryConfig
    from piginot.stateful.part_histories_3d import load_past_yield

    part = open_part(ctx, args)
    metal, source = yielding_metal(part, args)
    factor = float(args.get("load_factor", 1.0))
    ctx.consume_fem_solves(1)
    history = load_past_yield(
        part.mesh,
        metal,
        dirichlet_bcs=part.supports,
        traction_bcs=part.loads,
        load_factor=factor,
        load_steps=int(args.get("load_steps", 10)),
        unload=bool(args.get("unload", True)),
        config=LoadHistoryConfig(stop_at=ctx.stop_at),
    )
    found = history.findings
    begins = found["yield_load_factor"]
    strain = found["largest_plastic_strain"]
    meaning = ""
    if strain == 0.0 and begins is not None:
        meaning = (
            f"The part stays elastic under {_times(found['largest_load_factor'])}. It "
            f"begins to yield at about {_times(begins)}."
        )
    elif begins is not None:
        meaning = (
            f"The part begins to yield at about {_times(begins)}. Under "
            f"{_times(found['largest_load_factor'])} it has moved by "
            f"{short(found['displacement_under_load_mm'])} mm, with a plastic strain of up "
            f"to {strain:.2%}."
        )
        stays = found["permanent_displacement_mm"]
        if stays is not None:
            meaning += f" After unloading it stays bent by {short(stays)} mm."
    return finish(
        ctx,
        part,
        history,
        name="past_yield",
        meaning=meaning,
        settings={
            "youngs_modulus_mpa": metal.youngs_modulus_mpa,
            "poisson_ratio": metal.poisson_ratio,
            "yield_stress_mpa": metal.yield_stress_mpa,
            "yield_stress_source": source,
            "hardening_modulus_mpa": metal.linear_hardening_mpa,
            "load_factor": factor,
        },
        limits=(
            "The metal hardens the same way in every direction and at every speed.",
            "Tearing is not part of the model: a large plastic strain is a warning. For the "
            "load at which the metal tears, run "
            "multiphysics.solve_phase_field_fracture_3d.",
            "The first yield is read at points inside the elements. On a coarse mesh it "
            "comes out late, because the stress is largest at the surface.",
            "At a sharp inner corner or a clamped edge the metal yields in a small spot "
            "from a low load on. Judge the plastic strain field, not the first yield "
            "alone.",
        ),
    )


def _pressure_loads(
    part: OpenPart, args: Mapping[str, Any]
) -> tuple[list[Any], list[Any], list[Any]]:
    """Pressures as loads that turn with the surface, the same fixed, and the other loads."""
    from piginot.fem.backend_3d import TractionBC3D
    from piginot.fem.follower_3d import FollowerPressureBC3D
    from piginot.ui.workbench_3d.brief_3d import FaceRole, derive_tractions_mpa

    faces = [str(f) for f in args.get("pressure_faces") or ()]
    stated = {
        f.face_tag: float(f.pressure_mpa)
        for f in (() if part.brief is None else part.brief.faces)
        if f.pressure_mpa is not None
    }
    if args.get("pressure_mpa") is not None:
        value = float(args["pressure_mpa"])
        names = faces or list(stated)
        if not names:
            raise ValueError(
                "the design brief has no face under pressure: name the faces in "
                "pressure_faces"
            )
        stated = dict.fromkeys(names, value)
    elif faces:
        missing = sorted(set(faces) - set(stated))
        if missing:
            raise ValueError(
                f"the design brief states no pressure for {', '.join(missing)}: give "
                "pressure_mpa"
            )
        stated = {f: stated[f] for f in faces}
    if not stated:
        raise ValueError(
            "no pressure to apply: state one for a face in the design brief, or give "
            "pressure_mpa and pressure_faces"
        )
    unknown = sorted(set(stated) - set(part.mesh.semantic_face_tags))
    if unknown:
        raise ValueError(f"the part has no face {', '.join(unknown)}")
    tractions = derive_tractions_mpa(
        part.ws, [FaceRole(t, "loaded", pressure_mpa=p) for t, p in stated.items()]
    )
    return (
        [
            FollowerPressureBC3D(f"pressure_{t}"[:64], (t,), p)
            for t, p in stated.items()
        ],
        [TractionBC3D(f"fixed_{t}"[:64], (t,), v) for t, v in tractions.items()],
        [b for b in part.loads if not set(b.face_tags) & set(stated)],
    )


def put_part_under_pressure(
    ctx: HarnessContext, args: Mapping[str, Any]
) -> Mapping[str, Any]:
    from piginot.stateful.load_history_3d import LoadHistoryConfig
    from piginot.stateful.part_histories_3d import inflate

    part = open_part(ctx, args)
    turning, fixed, others = _pressure_loads(part, args)
    factor = float(args.get("load_factor", 1.0))
    ctx.consume_fem_solves(2)
    history = inflate(
        part.mesh,
        part.material,
        dirichlet_bcs=part.supports,
        pressures=turning,
        fixed_direction=fixed,
        traction_bcs=others,
        load_factor=factor,
        load_steps=int(args.get("load_steps", 10)),
        config=LoadHistoryConfig(stop_at=ctx.stop_at),
    )
    found = history.findings
    moved, straight = (
        found["max_displacement_mm"],
        found["fixed_direction_displacement_mm"],
    )
    meaning = f"Under the pressure the part moves by up to {short(moved)} mm."
    if straight is not None and straight > 0.0:
        change = moved / straight - 1.0
        meaning += (
            f" With loads that keep their direction it would be {short(straight)} mm: "
            + (
                "the turning of the pressure hardly matters here."
                if abs(change) < 0.02
                else f"the turning of the pressure makes a difference of {change:+.0%}."
            )
        )
    meaning += against_allowable(part, found["peak_von_mises_mpa"])
    return finish(
        ctx,
        part,
        history,
        name="under_pressure",
        meaning=meaning,
        settings={
            "pressures_mpa": {b.face_tags[0]: b.pressure_mpa for b in turning},
            "load_factor": factor,
        },
        limits=(
            "The pressure stays the same while the part gives way. A sealed volume "
            "would lose pressure.",
            "The material stays elastic.",
        ),
    )


def cycle_rubber_part(
    ctx: HarnessContext, args: Mapping[str, Any]
) -> Mapping[str, Any]:
    from piginot.fem.visco_hysteresis_3d import MullinsDamageSpec
    from piginot.stateful.load_history_3d import LoadHistoryConfig
    from piginot.stateful.part_histories_3d import cycle_rubber
    from piginot.stateful.rubber import SofteningRubber
    from piginot.stateful.viscoelastic import MaxwellBranch

    part = open_part(ctx, args)
    ratios = [float(v) for v in args.get("stiffness_ratios", (0.3,))]
    times = [float(v) for v in args.get("relaxation_times_s", (0.5,))]
    if args.get("stiffness_ratios") == [] and "relaxation_times_s" not in args:
        times = []
    if len(ratios) != len(times):
        raise ValueError(
            "stiffness_ratios and relaxation_times_s must have the same length"
        )
    softening = MullinsDamageSpec(
        enabled=bool(args.get("softening", True)),
        r_param=float(args.get("softening_r", 2.5)),
        m_energy_density=float(
            args.get("softening_m_mpa", part.youngs_modulus_mpa / 40.0)
        ),
        beta_param=float(args.get("softening_beta", 0.1)),
    )
    cycles = int(args.get("cycles", 3))
    factor = float(args.get("load_factor", 1.0))
    ctx.consume_fem_solves(cycles)
    history = cycle_rubber(
        part.mesh,
        SofteningRubber(
            part.material,
            mullins=softening,
            branches=[MaxwellBranch(g, t) for g, t in zip(ratios, times, strict=True)],
        ),
        dirichlet_bcs=part.supports,
        traction_bcs=part.loads,
        load_factor=factor,
        cycles=cycles,
        cycle_time_s=float(args.get("cycle_time_s", 1.0)),
        steps_per_cycle=int(args.get("steps_per_cycle", 20)),
        config=LoadHistoryConfig(stop_at=ctx.stop_at),
    )
    table = history.findings["cycles"]
    meaning = ""
    if table:
        first, last = table[0], table[-1]
        meaning = (
            f"The first load moves the part by {short(first['peak_displacement_mm'])} mm "
            f"and turns {first['energy_lost_share']:.0%} of its work into heat and "
            "damage."
        )
        if last is not first:
            meaning += (
                f" Load {last['cycle']} moves it by {short(last['peak_displacement_mm'])} mm "
                f"and costs {last['energy_lost_share']:.0%}."
            )
        meaning += f" Unloaded, it is still {short(last['set_mm'])} mm out of shape."
    return finish(
        ctx,
        part,
        history,
        name="rubber_cycles",
        meaning=meaning,
        settings={
            "stiffness_ratios": ratios,
            "relaxation_times_s": times,
            "softening": softening.enabled,
            "softening_r": softening.r_param,
            "softening_m_mpa": softening.m_energy_density,
            "softening_beta": softening.beta_param,
            "load_factor": factor,
        },
        limits=(
            "The softening and relaxation numbers are typical for a filled rubber unless "
            "you gave measured ones. They decide the energy lost.",
            "The part does not warm up. For that, run self-heating.",
        ),
    )


def hit_part(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
    from piginot.fem.modal_3d import solve_3d_modal_analysis
    from piginot.stateful.load_history_3d import LoadHistoryConfig
    from piginot.stateful.part_histories_3d import LoadShape, hit

    part = open_part(ctx, args)
    density = args.get("density_g_per_cm3")
    if density is None:
        if part.brief is None:
            raise ValueError(
                "the density of the material is not known: give density_g_per_cm3, or "
                "save a design brief with a material"
            )
        density = part.brief.material.density_g_per_cm3
    density = float(density)
    ctx.consume_fem_solves(3)
    modes = solve_3d_modal_analysis(
        part.mesh,
        part.material,
        density_t_per_mm3=1.0e-9 * density,
        dirichlet_bcs=part.supports,
        num_modes=1,
    )
    shape = LoadShape(str(args.get("load_shape", "sudden")))
    if shape is LoadShape.SUDDEN and args.get("pulse_duration_s") is not None:
        raise ValueError("pulse_duration_s needs load_shape 'half_sine'")

    def optional(name: str) -> float | None:
        return None if args.get(name) is None else float(args[name])

    history = hit(
        part.mesh,
        part.material,
        dirichlet_bcs=part.supports,
        traction_bcs=part.loads,
        density_t_per_mm3=1.0e-9 * density,
        first_frequency_hz=modes.frequencies_hz[0],
        shape=shape,
        pulse_duration_s=optional("pulse_duration_s"),
        end_time_s=optional("end_time_s"),
        damping_ratio=float(args.get("damping_ratio", 0.02)),
        steps_per_period=int(args.get("steps_per_period", 30)),
        load_factor=float(args.get("load_factor", 1.0)),
        config=LoadHistoryConfig(stop_at=ctx.stop_at),
    )
    found = history.findings
    meaning = (
        f"The load moves the part by up to {short(found['max_displacement_mm'])} mm, after "
        f"{short(1000.0 * found['time_of_max_displacement_s'])} ms."
    )
    more = found["amplification"]
    if more is not None:
        meaning += (
            f" Applied slowly it would be {short(found['slow_load_displacement_mm'])} mm, so "
            f"the {'sudden load' if shape is LoadShape.SUDDEN else 'pulse'} counts "
            f"{more:.2g} times as much."
        )
    meaning += against_allowable(part, found["peak_von_mises_mpa"])
    return finish(
        ctx,
        part,
        history,
        name="sudden_load",
        meaning=meaning,
        settings={
            "density_g_per_cm3": density,
            "load_shape": shape.value,
            "damping_ratio": float(args.get("damping_ratio", 0.02)),
            "load_factor": float(args.get("load_factor", 1.0)),
        },
        limits=(
            "The material stays elastic and does not get stronger with speed.",
            "Motion faster than about ten steps a cycle is smoothed out.",
        ),
    )


__all__ = (
    "IMPACT_PROPERTIES",
    "LOAD_STEPS",
    "PART_HISTORY_SCHEMA",
    "PLASTICITY_PROPERTIES",
    "PRESSURE_PROPERTIES",
    "RUBBER_PROPERTIES",
    "YIELD_PROPERTIES",
    "OpenPart",
    "against_allowable",
    "cycle_rubber_part",
    "finish",
    "hit_part",
    "load_part_past_yield",
    "open_part",
    "metal_of",
    "preset_of",
    "put_part_under_pressure",
    "short",
    "yielding_metal",
)
