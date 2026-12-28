"""At which load the project's own part breaks, and the way its crack goes.

The solve is :mod:`piginot.stateful.part_fracture_3d`. This reads the part, its loads and
its material from the project and says in words what came out.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from piginot.certify.material_presets import (
    FATIGUE_PRESETS,
    FRACTURE_PRESETS,
    MATERIAL_PRESETS,
    TENSILE_TEST_PRESETS,
)
from piginot.harness.domains.part_inputs import (
    ONLY_WITH_KEY,
    PART_MATERIAL_PROPERTIES,
)
from piginot.harness.domains.part_judging import JUDGED_START, expected_break
from piginot.harness.domains.part_load_histories import (
    YIELD_PROPERTIES,
    OpenPart,
    finish,
    metal_of,
    open_part,
    preset_of,
    short,
    yield_stress_of,
)
from piginot.harness.domains.part_pressing import with_round_faces_of
from piginot.harness.session import HarnessContext

if TYPE_CHECKING:
    from piginot.harness.domains.part_judging import ExpectedBreak
    from piginot.stateful.crack_mesh_3d import FlatCrack
    from piginot.stateful.crack_models import BrittleMaterial
    from piginot.stateful.ductile_metal import MetalDatasheet
    from piginot.stateful.part_histories_3d import PartHistory

#: Arguments that metal which yields has no use for, and those that only it has.
_NOT_DUCTILE: Final = {"ductile": [False, None]}
_DUCTILE: Final = {"ductile": [True, None]}
CRACK_MODEL: Final[Mapping[str, Any]] = {
    "type": "string",
    "enum": ["cohesive", "at1", "at2"],
    "description": (
        "Cohesive: a crack starts at the tensile strength and opens against a stress that "
        "fades. AT1 and AT2 are the classic brittle models, whose strength follows from "
        "the length scale."
    ),
}
SOFTENING: Final[Mapping[str, Any]] = {
    "type": "string",
    "enum": ["linear", "exponential", "concrete"],
    "description": (
        "How the stress across a cohesive crack fades as it opens. Default: linear, and "
        "that of concrete when the brief says concrete."
    ),
    ONLY_WITH_KEY: {"crack_model": ["cohesive"]},
}
TENSION_SPLIT: Final[Mapping[str, Any]] = {
    "type": "string",
    "enum": ["spectral", "volumetric_deviatoric"],
    "default": "spectral",
    "description": (
        "Which part of the strain opens a crack: the stretched principal directions, or "
        "growth in volume and shear."
    ),
}

BREAKING_PROPERTIES: Final[Mapping[str, Any]] = {
    **PART_MATERIAL_PROPERTIES,
    "tensile_strength_mpa": {
        "type": "number",
        "exclusiveMinimum": 0.0,
        "description": (
            "Stress at which a brittle material cracks. For a metal that yields, the "
            "tensile strength Rm of its datasheet. Default: the typical value of the "
            "brief's material."
        ),
    },
    "fracture_toughness_kic_mpa_sqrt_m": {
        "type": "number",
        "title": "Fracture toughness K_Ic (MPa√m)",
        "exclusiveMinimum": 0.0,
        "description": (
            "As datasheets give it. Give this or the fracture energy. Default: the "
            "typical value of the brief's material, for cast iron and concrete. A metal "
            "that yields first needs none: it hardly changes when that tears."
        ),
    },
    "fracture_toughness_gc_n_per_mm": {
        "type": "number",
        "title": "Fracture energy G_c (N/mm)",
        "minimum": 1.0e-6,
        "description": (
            "Energy that a crack takes for each area. 1 N/mm is 1000 J/m². For rubber "
            "this is the tear energy."
        ),
    },
    "ductile": {
        "type": "boolean",
        "title": "Metal: let it yield before it tears",
        "description": (
            "Follows the part past yield until it tears, and says how much it carries at "
            "most. Needs the yield stress, the tensile strength and the elongation at "
            "break. Default: on for the metals of the brief, unless the part is cracked "
            "already. The crack model, softening and tension split are not used."
        ),
    },
    "yield_stress_mpa": {
        **YIELD_PROPERTIES["yield_stress_mpa"],
        "title": "Metal: yield stress Re (MPa)",
        ONLY_WITH_KEY: _DUCTILE,
    },
    "elongation_at_break_percent": {
        "type": "number",
        "title": "Metal: elongation at break A (%)",
        "exclusiveMinimum": 0.0,
        "maximum": 100.0,
        "description": (
            "Of a round test bar, over five diameters of its length, as datasheets give it. "
            "Default: the typical value of the brief's material."
        ),
        ONLY_WITH_KEY: _DUCTILE,
    },
    "reduction_of_area_percent": {
        "type": "number",
        "title": "Metal: reduction of area Z (%)",
        "exclusiveMinimum": 0.0,
        "maximum": 95.0,
        "description": (
            "How much smaller the section of the test bar is where it broke. Says better "
            "than the elongation when the metal tears. Default: three times the "
            "elongation at break, and at most 70 %."
        ),
        ONLY_WITH_KEY: _DUCTILE,
    },
    "uniform_elongation_percent": {
        "type": "number",
        "title": "Metal: uniform elongation Ag (%)",
        "exclusiveMinimum": 0.0,
        "maximum": 80.0,
        "description": (
            "Strain of the test bar at its highest load. Default: from the ratio of yield "
            "stress and tensile strength."
        ),
        ONLY_WITH_KEY: _DUCTILE,
    },
    "void_growth_exponent": {
        "type": "number",
        "title": "Metal: how much a notch hastens tearing",
        "minimum": 0.0,
        "maximum": 5.0,
        "description": (
            "Plastic work counts exp(m (T - 1/3)) times for a tear, with T the mean over "
            "the von Mises stress. Fit m to a test of a notched bar where you have one. "
            "Default: 2."
        ),
        ONLY_WITH_KEY: _DUCTILE,
    },
    "large_strains": {
        "type": "boolean",
        "title": "Rubber: follow it at large strains",
        "description": (
            "Follows how a cut in rubber tears on while the part stretches far, with the "
            "stress-strain law of the material. Needs the cut the part has (with_crack) "
            "and the tear energy (fracture energy G_c). The crack model, its strength "
            "and softening and the tension split are not used. Default: on for "
            "materials with a Young's modulus below 100 MPa."
        ),
    },
    "crack_model": {
        **CRACK_MODEL,
        "default": "cohesive",
        ONLY_WITH_KEY: _NOT_DUCTILE,
    },
    "softening": {
        **SOFTENING,
        ONLY_WITH_KEY: {**SOFTENING[ONLY_WITH_KEY], **_NOT_DUCTILE},
    },
    "tension_split": {**TENSION_SPLIT, ONLY_WITH_KEY: _NOT_DUCTILE},
    "with_crack": {
        "type": "boolean",
        "title": "The part is cracked already",
        "default": False,
        "description": "Start from a flat, round crack at a place you name.",
    },
    "crack_center_mm": {
        "type": "array",
        "items": {"type": "number"},
        "minItems": 3,
        "maxItems": 3,
        "description": "Middle of the crack. It is cut off where the part ends.",
        ONLY_WITH_KEY: {"with_crack": [True]},
    },
    "crack_normal": {
        "type": "array",
        "items": {"type": "number"},
        "minItems": 3,
        "maxItems": 3,
        "description": "Direction straight out of the plane of the crack.",
        ONLY_WITH_KEY: {"with_crack": [True]},
    },
    "crack_radius_mm": {
        "type": "number",
        "exclusiveMinimum": 0.0,
        "description": "Depth of a crack whose middle is at a surface.",
        ONLY_WITH_KEY: {"with_crack": [True]},
    },
    "intact_faces": {
        "type": "array",
        "title": "Faces that stay intact",
        "items": {"type": "string"},
        "minItems": 1,
        "description": (
            "No crack comes near these. Name a clamped face when the crack starts at its "
            "edge only because the model holds it perfectly still."
        ),
    },
    "intact_within_mm": {
        "type": "number",
        "title": "Intact within (mm)",
        "exclusiveMinimum": 0.0,
        "description": (
            "How near to those faces no crack comes, such as the width around a bolt hole "
            "that the tightened bolt presses on. Default: the length scale of the crack, "
            "which changes with the mesh."
        ),
    },
    "starts_near_mm": {
        "type": "array",
        "title": "Where it may start (mm)",
        "items": {
            "type": "array",
            "items": {"type": "number"},
            "minItems": 3,
            "maxItems": 3,
        },
        "minItems": 1,
        "maxItems": 12,
        "description": (
            "Places where you expect the crack, from an earlier run of a similar part or "
            "from a quicker estimate. Small elements are put there, in place of those "
            "that the solver names itself. If the part is stretched more elsewhere, "
            "it looks for itself after all."
        ),
        ONLY_WITH_KEY: {"with_crack": [False, None], **_NOT_DUCTILE},
    },
    "judged_start": {
        **JUDGED_START,
        ONLY_WITH_KEY: {"with_crack": [False, None], **_NOT_DUCTILE},
    },
    "follow_until_share": {
        "type": "number",
        "title": "Follow the crack down to (share of the highest load)",
        "minimum": 0.05,
        "maximum": 0.98,
        "description": (
            "The solve ends when the part carries only this share of its highest load. "
            "Default: 0.5, 0.9 for rubber, and 0.95 once a metal that yields has torn."
        ),
    },
    "length_scale_lc_mm": {
        "type": "number",
        "title": "Length scale of the crack (mm)",
        "minimum": 1.0e-3,
        "description": (
            "Length over which the crack is smeared. Default: small beside the section "
            "that breaks, as far as the number of nodes allows."
        ),
    },
    "max_nodes": {
        "type": "integer",
        "title": "Most nodes at the start",
        "minimum": 1000,
        "maximum": 100_000,
        "default": 12_000,
        "description": (
            "Nodes to start within. The mesh may grow to twice as many ahead of the "
            "crack. More nodes give a sharper crack and take longer. Rubber and metals that "
            "yield get an eighth of them, as their elements have a node on every edge."
        ),
    },
}


def brittle_material(
    part: OpenPart, args: Mapping[str, Any]
) -> tuple[BrittleMaterial, str]:
    """The material with what it resists a crack with, and where that comes from."""
    from piginot.stateful.crack_models import (
        BrittleMaterial,
        CrackModel,
        Softening,
        TensionSplit,
        toughness_from_stress_intensity,
    )

    preset = preset_of(part.brief) or ""
    known = FRACTURE_PRESETS.get(preset, {})
    source = f"typical for {MATERIAL_PRESETS[preset]['name']}" if known else ""
    energy = args.get("fracture_toughness_gc_n_per_mm")
    k_ic = args.get("fracture_toughness_kic_mpa_sqrt_m")
    if energy is not None and k_ic is not None:
        raise ValueError(
            "give fracture_toughness_kic_mpa_sqrt_m or fracture_toughness_gc_n_per_mm, "
            "not both"
        )
    if k_ic is not None:
        energy = toughness_from_stress_intensity(
            float(k_ic), part.youngs_modulus_mpa, part.poisson_ratio
        )
    strength = args.get("tensile_strength_mpa")
    if energy is not None or strength is not None:
        source = "as given in the call" + (
            f", the rest {source}" if known and None in (energy, strength) else ""
        )
    energy = known.get("toughness_n_per_mm") if energy is None else energy
    strength = known.get("tensile_strength_mpa") if strength is None else strength
    if energy is None:
        raise ValueError(
            "how tough the material is against cracks is not known: give "
            "fracture_toughness_kic_mpa_sqrt_m from its datasheet, or choose cast iron "
            "or concrete in the design brief. For a metal that yields first, give "
            "elongation_at_break_percent instead"
        )
    if strength is None and not args.get("with_crack"):
        raise ValueError(
            "a part without a crack breaks at its tensile strength: give "
            "tensile_strength_mpa, or the crack that the part has (with_crack)"
        )
    return (
        BrittleMaterial(
            youngs_modulus_mpa=part.youngs_modulus_mpa,
            poisson_ratio=part.poisson_ratio,
            toughness_n_per_mm=float(energy),
            tensile_strength_mpa=None if strength is None else float(strength),
            model=CrackModel(str(args.get("crack_model", "cohesive"))),
            softening=Softening(
                str(args.get("softening") or known.get("softening", "linear"))
            ),
            split=TensionSplit(str(args.get("tension_split", "spectral"))),
        ),
        source,
    )


def crack_that_is_there(args: Mapping[str, Any]) -> FlatCrack | None:
    from piginot.stateful.crack_mesh_3d import FlatCrack

    if not args.get("with_crack"):
        return None
    missing = [
        n
        for n in ("crack_center_mm", "crack_normal", "crack_radius_mm")
        if args.get(n) is None
    ]
    if missing:
        raise ValueError(f"for the crack that is there, give {', '.join(missing)}")
    x, y, z = map(float, args["crack_center_mm"])
    a, b, c = map(float, args["crack_normal"])
    return FlatCrack((x, y, z), (a, b, c), float(args["crack_radius_mm"]))


def faces_to_keep(
    part: OpenPart, args: Mapping[str, Any]
) -> tuple[list[str], float | None]:
    """Faces that no crack comes near, and how near, where that is given."""
    intact = [str(f) for f in args.get("intact_faces") or ()]
    unknown = sorted(set(intact) - set(part.own_mesh.semantic_face_tags))
    if unknown:
        raise ValueError(f"the part has no face {', '.join(unknown)}")
    within = args.get("intact_within_mm")
    if within is not None and not intact:
        raise ValueError("intact_within_mm is about intact_faces: name them too")
    return intact, None if within is None else float(within)


def nodes_to_start_within(
    ctx: HarnessContext, part: OpenPart, wanted: int, *, grows: int = 2
) -> int:
    """The nodes asked for, as far as one solve may have them.

    ``grows``: how many times as many the mesh may come to have.
    """
    allowed = ctx.max_dofs // (3 * grows)
    if wanted > allowed:
        part.warnings.append(
            f"The mesh was kept to {allowed} nodes at the start, not {wanted}, because "
            f"one solve here may have {ctx.max_dofs} unknowns (--max-dofs)."
        )
    return min(wanted, allowed)


def _in_words(part: OpenPart, history: PartHistory, cracked: bool) -> tuple[str, str]:
    """The answer, and what to say instead when the part did not break."""
    found = history.findings
    factor = found["highest_load_factor"]
    if factor is None:
        return "", ""
    load = f"{short(found['highest_load_n'])} N"
    if factor < 1.0:
        says = (
            f"The part does not carry the stated load: it breaks at {short(factor)} times "
            f"that, {load}."
        )
    else:
        says = f"The part breaks at {short(factor)} times the stated load, {load}."
    at, faces = found["crack_starts_at_mm"], found["crack_starts_at_faces"]
    if at is not None:
        place = ", ".join(short(v) for v in at)
        verb = "goes on from" if cracked else "starts at"
        says += f" The crack {verb} ({place}) mm"
        says += f", at {' and '.join(faces[:2])}." if faces else ", inside the part."
    checked = len(found.get("places_checked_mm") or ())
    if checked > 1:
        says += (
            f" {checked} places were nearly as stressed, and the mesh was made fine at "
            "all of them."
        )
    softer = found["softer_at_highest_load"]
    if softer is not None:
        more = (
            f"{softer:.0%} more than"
            if softer < 1.0
            else f"{short(1 + softer)} times as far as"
        )
        says += (
            " There is hardly a sign before it breaks."
            if softer < 0.02
            else f" Just before it breaks it gives way {more} when it is whole."
        )
    reason = history.result.convergence.reason
    holds = (
        f"The part did not break up to {short(factor)} times the stated load, {load}, "
        f"and the solve stopped there: {reason}. It may hold more."
    )
    return says, holds


def _yields_first(part: OpenPart, history: PartHistory) -> str | None:
    """A warning when a metal is past yield before the crack runs."""
    from piginot.stateful.part_fracture_3d import DAMAGE_FIELD

    preset = metal_of(part.brief)
    peak = next((s for s in history.states if s.id == "highest_load"), None)
    if preset is None or peak is None:
        return None
    limit = float(MATERIAL_PRESETS[preset]["allowable_von_mises_mpa"])
    fields = peak.fields
    whole = fields.extra[DAMAGE_FIELD] < 0.05
    if not np.any(fields.von_mises_mpa[whole] > limit):
        return None
    return (
        f"{MATERIAL_PRESETS[preset]['name']} yields at {short(limit)} MPa, and parts of "
        "the uncracked metal are above that when the crack runs here. A ductile metal "
        "gives way before it cracks, so this load is not its breaking load. Run it with "
        "ductile and without the crack to see what it carries past yield."
    )


def _tear_in_words(history: PartHistory) -> tuple[str, str]:
    """The answer, and what to say instead when the part did not tear."""
    found = history.findings
    factor = found["highest_load_factor"]
    if factor is None:
        return "", ""
    load = f"{short(found['highest_load_n'])} N"
    moved = f"{short(found['movement_at_highest_load_mm'])} mm"
    says = (
        "The part does not carry the stated load: the cut tears on at "
        f"{short(factor)} times that, {load}."
        if factor < 1.0
        else f"The cut tears on at {short(factor)} times the stated load, {load}."
    )
    says += f" The loaded faces have moved by {moved} then."
    reason = history.result.convergence.reason
    holds = (
        f"The cut did not tear on up to {short(factor)} times the stated load, {load}, "
        f"where the loaded faces have moved by {moved}, and the solve stopped there: "
        f"{reason}. It may hold more."
    )
    return says, holds


def tear_the_part(
    ctx: HarnessContext, args: Mapping[str, Any], part: OpenPart
) -> Mapping[str, Any]:
    """Raise the loads of a rubber part until the cut in it tears on."""
    from dataclasses import replace

    from piginot.stateful.part_tearing_3d import TEAR_CONFIG, tear_part

    if args.get("fracture_toughness_kic_mpa_sqrt_m") is not None:
        raise ValueError(
            "K_Ic is for stiff materials: for rubber give its tear energy as "
            "fracture_toughness_gc_n_per_mm (1 N/mm is 1 kJ/m²)"
        )
    energy = args.get("fracture_toughness_gc_n_per_mm")
    if energy is None:
        raise ValueError(
            "how tough the rubber is against tearing is not known: give its tear energy "
            "as fracture_toughness_gc_n_per_mm (1 N/mm is 1 kJ/m²)"
        )
    cut = crack_that_is_there(args)
    if cut is None:
        raise ValueError(
            "a rubber part is followed from a cut that it has: give it with with_crack, "
            "such as the largest one that an inspection may miss"
        )
    intact, within = faces_to_keep(part, args)
    length = args.get("length_scale_lc_mm")
    max_nodes = max(
        nodes_to_start_within(ctx, part, int(args.get("max_nodes", 12_000))) // 8, 500
    )
    ctx.consume_fem_solves(1)
    history = tear_part(
        part.mesh,
        part.material,
        float(energy),
        dirichlet_bcs=part.supports,
        traction_bcs=part.loads,
        cut=cut,
        intact_faces=intact,
        intact_within_mm=within,
        length_scale_mm=None if length is None else float(length),
        max_nodes=max_nodes,
        config=replace(
            TEAR_CONFIG,
            follow_until=float(
                args.get("follow_until_share", TEAR_CONFIG.follow_until)
            ),
            stop_at=ctx.stop_at,
        ),
    )
    says, holds = _tear_in_words(history)
    return finish(
        ctx,
        part,
        history,
        name="breaking_load",
        meaning=says,
        stopped=holds,
        settings={
            "youngs_modulus_mpa": part.youngs_modulus_mpa,
            "poisson_ratio": part.poisson_ratio,
            "fracture_energy_n_per_mm": float(energy),
            "strength_and_toughness_source": "as given in the call",
            "crack_model": "rubber",
            "large_strains": True,
            "intact_faces": intact,
            "intact_within_mm": within,
            "with_crack": True,
        },
        limits=(
            "All loads of the setup grow together, slowly, until the cut tears on. They "
            "keep their directions while the part stretches.",
            "The rubber follows its stress-strain law with no softening from earlier loads "
            "and no rate effects. The tear energy of real rubber grows with the speed of "
            "the tear, so use one that was measured slowly.",
            "The tear is smeared over the length scale. On the sheet it was checked with, "
            "the load is within 3 % of that of a sharp cut, and 9 % too low on a coarser "
            "mesh.",
            "The two sides of a tear that is pressed shut do not hold each other.",
        ),
    )


#: Materials softer than this (MPa) stretch far before they tear.
_SOFT_MPA: Final = 100.0


#: What tells about a metal that yields, by the names of :class:`MetalDatasheet`.
_TENSILE_TEST: Final = {
    "elongation_at_break": "elongation_at_break_percent",
    "reduction_of_area": "reduction_of_area_percent",
    "uniform_elongation": "uniform_elongation_percent",
}
#: Energy (N/mm) that a tear takes where the toughness is not known. Five times less or more
#: changes the highest load by less than a percent.
_TEAR_ENERGY: Final = 20.0


def _yields_before_it_tears(part: OpenPart, args: Mapping[str, Any]) -> bool:
    if args.get("ductile") is not None:
        return bool(args["ductile"])
    if args.get("with_crack"):
        return False
    return metal_of(part.brief) is not None or any(
        args.get(name) is not None for name in _TENSILE_TEST.values()
    )


def _datasheet(part: OpenPart, args: Mapping[str, Any]) -> tuple[MetalDatasheet, str]:
    """The tensile test of the metal, and where its numbers come from."""
    from piginot.stateful.ductile_metal import MetalDatasheet

    yields_at, _ = yield_stress_of(part, args)
    preset = metal_of(part.brief) or ""
    known = TENSILE_TEST_PRESETS.get(preset, {})
    given = {
        name: 0.01 * float(args[arg])
        for name, arg in _TENSILE_TEST.items()
        if args.get(arg) is not None
    }
    strength = args.get("tensile_strength_mpa")
    source = f"typical for {MATERIAL_PRESETS[preset]['name']}" if known else ""
    if given or strength is not None:
        # What was measured on one bar says nothing about another.
        measured = {"elongation_at_break", "reduction_of_area"} & set(given)
        all_given = measured and strength is not None
        source = "as given in the call" + (
            f", the rest {source}" if known and not all_given else ""
        )
        known = {k: v for k, v in known.items() if not measured}
    if strength is None:
        strength = FATIGUE_PRESETS.get(preset, {}).get("ultimate_tensile_mpa")
    missing = [
        name
        for name, is_there in (
            ("tensile_strength_mpa", strength is not None),
            (
                "elongation_at_break_percent",
                {"elongation_at_break", "reduction_of_area"} & {*known, *given},
            ),
        )
        if not is_there
    ]
    if missing:
        raise ValueError(
            f"to tell when the metal tears, give {' and '.join(missing)} from its "
            "datasheet, or choose one of the metals in the design brief"
        )
    assert strength is not None
    return (
        MetalDatasheet(
            youngs_modulus_mpa=part.youngs_modulus_mpa,
            poisson_ratio=part.poisson_ratio,
            yield_stress_mpa=yields_at,
            tensile_strength_mpa=float(strength),
            **{**known, **given},
        ),
        source,
    )


def _tear_energy(part: OpenPart, args: Mapping[str, Any]) -> tuple[float, str]:
    """What a tear takes for each area (N/mm), and where that comes from."""
    from piginot.stateful.crack_models import toughness_from_stress_intensity

    energy = args.get("fracture_toughness_gc_n_per_mm")
    k_ic = args.get("fracture_toughness_kic_mpa_sqrt_m")
    if energy is not None and k_ic is not None:
        raise ValueError(
            "give fracture_toughness_kic_mpa_sqrt_m or fracture_toughness_gc_n_per_mm, "
            "not both"
        )
    source = "as given in the call"
    if energy is None and k_ic is None:
        preset = metal_of(part.brief) or ""
        k_ic = FATIGUE_PRESETS.get(preset, {}).get("k_ic_mpa_sqrt_m")
        if k_ic is None:
            return _TEAR_ENERGY, "not known, and taken as usual: it hardly matters here"
        source = f"typical for {MATERIAL_PRESETS[preset]['name']}"
    if k_ic is not None:
        energy = toughness_from_stress_intensity(
            float(k_ic), part.youngs_modulus_mpa, part.poisson_ratio
        )
    assert energy is not None
    return float(energy), source


def _place(findings: Mapping[str, Any]) -> str:
    """Where a crack starts, for a sentence that goes on with it."""
    at, faces = findings["crack_starts_at_mm"], findings["crack_starts_at_faces"]
    if at is None:
        return ""
    where = f" at ({', '.join(short(v) for v in at)}) mm"
    return f"{where}, at {' and '.join(faces[:2])}" if faces else f"{where}, inside"


def _yield_in_words(history: PartHistory) -> tuple[str, str]:
    """The answer, and what to say instead when the part still held at the end."""
    found = history.findings
    factor = found["highest_load_factor"]
    if factor is None:
        return "", ""
    load = f"{short(found['highest_load_n'])} N"
    moved = found["movement_at_highest_load_mm"]
    began = f" It begins to yield at {short(found['yield_load_factor'])} times the stated load."
    says = (
        f"The part does not carry the stated load: it gives way at {short(factor)} times "
        f"that, {load}."
        if factor < 1.0
        else f"The part carries at most {short(factor)} times the stated load, {load}."
    )
    says += f" The loaded faces have moved by {short(moved)} mm then."
    tears_after, place = found["tear_starts_movement_mm"], _place(found)
    tears = "tears through at once," if found["breaks_suddenly"] else "begins to tear,"
    if tears_after is None:
        says += " From there on it moves on under less load, and has not torn so far."
    elif tears_after <= 1.01 * moved:
        says += f" That is where it {tears}{place}."
    else:
        says += (
            " From there on it moves on under less load, and after "
            f"{short(tears_after)} mm it {tears}{place}."
        )
    says += began
    reason = history.result.convergence.reason
    holds = (
        f"The part carried up to {short(factor)} times the stated load, {load}, where the "
        f"loaded faces have moved by {short(moved)} mm, and the solve stopped there: "
        f"{reason}. It may carry more."
    )
    if tears_after is not None:
        holds += f" A tear has started by then{place}."
    return says, holds + began


def load_the_metal_until_it_tears(
    ctx: HarnessContext, args: Mapping[str, Any], part: OpenPart
) -> Mapping[str, Any]:
    """Move the loads of a metal part on until it lets go of them."""
    from dataclasses import replace

    from piginot.stateful.ductile_metal import VOID_GROWTH_EXPONENT
    from piginot.stateful.part_yielding_3d import YIELD_CONFIG, tear_metal_part
    from piginot.stateful.tensile_test import ductile_metal

    if args.get("with_crack"):
        raise ValueError(
            "a metal that yields is followed from the whole part: leave with_crack out, "
            "or set ductile to false for the load at which the crack runs in metal that "
            "stays elastic"
        )
    sheet, source = _datasheet(part, args)
    energy, energy_source = _tear_energy(part, args)
    exponent = float(args.get("void_growth_exponent", VOID_GROWTH_EXPONENT))
    intact, within = faces_to_keep(part, args)
    length = args.get("length_scale_lc_mm")
    max_nodes = max(
        nodes_to_start_within(ctx, part, int(args.get("max_nodes", 12_000)), grows=1)
        // 8,
        300,
    )
    ctx.consume_fem_solves(1)
    metal = ductile_metal(sheet, exponent)
    history = tear_metal_part(
        part.mesh,
        metal,
        energy,
        dirichlet_bcs=part.supports,
        traction_bcs=part.loads,
        intact_faces=intact,
        intact_within_mm=within,
        length_scale_mm=None if length is None else float(length),
        max_nodes=max_nodes,
        config=replace(
            YIELD_CONFIG,
            follow_until=float(
                args.get("follow_until_share", YIELD_CONFIG.follow_until)
            ),
            stop_at=ctx.stop_at,
        ),
    )
    says, holds = _yield_in_words(history)
    return finish(
        ctx,
        part,
        history,
        name="breaking_load",
        meaning=says,
        stopped=holds,
        material_model="ductile_metal",
        settings={
            "youngs_modulus_mpa": sheet.youngs_modulus_mpa,
            "poisson_ratio": sheet.poisson_ratio,
            "yield_stress_mpa": sheet.yield_stress_mpa,
            "yield_stress_source": yield_stress_of(part, args)[1],
            "tensile_strength_mpa": sheet.tensile_strength_mpa,
            "elongation_at_break_percent": (
                None
                if sheet.elongation_at_break is None
                else 100.0 * sheet.elongation_at_break
            ),
            "reduction_of_area_percent": 100.0 * sheet.broken_section,
            "uniform_elongation_percent": 100.0 * sheet.even_strain,
            "tensile_test_source": source,
            "critical_work_mpa": metal.critical_work_mpa,
            "void_growth_exponent": exponent,
            "fracture_energy_n_per_mm": energy,
            "fracture_energy_source": energy_source,
            "crack_model": "ductile",
            "intact_faces": intact,
            "intact_within_mm": within,
            "with_crack": False,
        },
        limits=(
            "All loads of the setup grow together, slowly. They keep their directions while "
            "the part bends.",
            "The equations are solved to the end, but for metal that tears they have not "
            "been verified against enough tests.",
            "The highest load is the firm part of this answer. How far the part moves until "
            "it tears is a guide. For notched test bars of three metals it came out at 0.8 "
            "to 1.7 times the measured movement, and metal in a weld or across the rolling "
            "direction may stretch less.",
            "In a sharp inner corner a tear starts the earlier, the smaller the elements "
            "are. Give such a corner the radius of the real part.",
            "Metal that is sheared rather than pulled can tear earlier than this says.",
            "The metal hardens the same way in every direction and at every speed.",
        ),
    )


def _judged(
    ctx: HarnessContext, part: OpenPart, material: BrittleMaterial
) -> ExpectedBreak | None:
    """Where the project's judge of designs expects the crack, if it knows such parts."""
    from piginot.serving.design_judge_3d import BrittleLaw

    if material.tensile_strength_mpa is None:
        return None
    expected, why_not = expected_break(
        ctx,
        part,
        BrittleLaw(
            material.youngs_modulus_mpa,
            material.poisson_ratio,
            material.toughness_n_per_mm,
            material.tensile_strength_mpa,
        ),
    )
    if why_not is not None:
        part.warnings.append(
            "The judge of designs in this project was not asked where the crack starts: "
            f"{why_not}."
        )
    return expected


def _breaks_at(history: PartHistory) -> list[float] | None:
    """Where the crack starts, or where the part is damaged most at its highest load."""
    from piginot.stateful.part_fracture_3d import DAMAGE_FIELD

    at = history.findings["crack_starts_at_mm"]
    peak = next((s for s in history.states if s.id == "highest_load"), None)
    if at is not None or peak is None:
        return at if at is None else [float(v) for v in at]
    worst = int(np.argmax(peak.fields.extra[DAMAGE_FIELD]))
    return [float(v) for v in history.mesh.nodes[worst]]


def _beside_the_judge(judged: Mapping[str, Any]) -> str:
    away = judged["started_mm_from_nearest_place"]
    if judged["within_band"] is None or away is None:
        return ""
    return (
        f" The judge of designs expected {short(judged['load_factor'])} times, "
        f"{short(judged['low'])} to {short(judged['high'])}, "
        + (
            f"and the part breaks {short(away)} mm from a place it named."
            if away < 15.0
            else "and named other places."
        )
    )


def break_the_part(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
    """Raise the loads of the part's setup until it breaks."""
    from dataclasses import replace

    from piginot.stateful.crack_growth_3d import CrackGrowthConfig
    from piginot.stateful.part_fracture_3d import break_part

    part = with_round_faces_of(open_part(ctx, args))
    if args.get("large_strains", part.youngs_modulus_mpa < _SOFT_MPA):
        return tear_the_part(ctx, args, part)
    if _yields_before_it_tears(part, args):
        return load_the_metal_until_it_tears(ctx, args, part)
    material, source = brittle_material(part, args)
    crack = crack_that_is_there(args)
    intact, within = faces_to_keep(part, args)
    length = args.get("length_scale_lc_mm")
    max_nodes = nodes_to_start_within(ctx, part, int(args.get("max_nodes", 12_000)))
    places = args.get("starts_near_mm") or ()
    expected = None
    if crack is None and not places and args.get("judged_start") != "off":
        expected = _judged(ctx, part, material)
        places = () if expected is None else expected.places_mm
    ctx.consume_fem_solves(1)
    history = break_part(
        part.mesh,
        material,
        dirichlet_bcs=part.supports,
        traction_bcs=part.loads,
        crack=crack,
        intact_faces=intact,
        intact_within_mm=within,
        length_scale_mm=None if length is None else float(length),
        max_nodes=max_nodes,
        config=CrackGrowthConfig(
            follow_until=float(args.get("follow_until_share", 0.5)),
            stop_at=ctx.stop_at,
        ),
        starts_near_mm=places,
    )
    if history.findings.get("started_at_places") is False:
        part.warnings.append(
            "The part is stretched more elsewhere than at the places "
            + ("given in starts_near_mm" if expected is None else "the judge named")
            + ", so the solve looked for the places itself."
        )
    early = _yields_first(part, history)
    if early is not None:
        history = replace(history, warnings=(early, *history.warnings))
    says, holds = _in_words(part, history, crack is not None)
    if expected is not None:
        compared = expected.against(
            history.findings["highest_load_factor"], _breaks_at(history)
        )
        history = replace(history, findings={**history.findings, "judged": compared})
        says += _beside_the_judge(compared)
    return finish(
        ctx,
        part,
        history,
        name="breaking_load",
        meaning=says,
        stopped=holds,
        material_model="linear_elastic",
        settings={
            "youngs_modulus_mpa": material.youngs_modulus_mpa,
            "poisson_ratio": material.poisson_ratio,
            "tensile_strength_mpa": material.tensile_strength_mpa,
            "fracture_energy_n_per_mm": material.toughness_n_per_mm,
            "strength_and_toughness_source": source,
            "crack_model": history.result.model_id.removeprefix("phase-field-"),
            "softening": material.softening.value,
            "tension_split": material.split.value,
            "intact_faces": intact,
            "intact_within_mm": within,
            "with_crack": crack is not None,
        },
        limits=(
            "All loads of the setup grow together, slowly, until the part breaks.",
            "The material stays elastic until it cracks. That fits concrete, cast iron, "
            "ceramics, glass and brittle plastics. Metals that yield first need ductile.",
            "The strength is the same everywhere. Real brittle parts break at their worst "
            "flaw, so leave a margin.",
            "The crack is smeared over the length scale. Results settle once that is "
            "about a tenth of the section that breaks: repeat with more nodes to see.",
        ),
    )


__all__ = (
    "BREAKING_PROPERTIES",
    "CRACK_MODEL",
    "SOFTENING",
    "TENSION_SPLIT",
    "break_the_part",
    "brittle_material",
    "crack_that_is_there",
    "faces_to_keep",
    "load_the_metal_until_it_tears",
    "nodes_to_start_within",
    "tear_the_part",
)
