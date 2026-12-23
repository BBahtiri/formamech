"""At which load the project's own part breaks, and the way its crack goes.

The solve is :mod:`piginot.stateful.part_fracture_3d`. This reads the part, its loads and
its material from the project and says in words what came out.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from piginot.certify.material_presets import FRACTURE_PRESETS, MATERIAL_PRESETS
from piginot.harness.domains.part_inputs import (
    ONLY_WITH_KEY,
    PART_MATERIAL_PROPERTIES,
)
from piginot.harness.domains.part_load_histories import (
    OpenPart,
    finish,
    metal_of,
    open_part,
    preset_of,
    short,
)
from piginot.harness.domains.part_pressing import with_round_faces_of
from piginot.harness.session import HarnessContext

if TYPE_CHECKING:
    from piginot.stateful.crack_mesh_3d import FlatCrack
    from piginot.stateful.crack_models import BrittleMaterial
    from piginot.stateful.part_histories_3d import PartHistory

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
            "Stress at which the material cracks. Default: the typical value of the "
            "brief's material, for cast iron and concrete."
        ),
    },
    "fracture_toughness_kic_mpa_sqrt_m": {
        "type": "number",
        "title": "Fracture toughness K_Ic (MPa√m)",
        "exclusiveMinimum": 0.0,
        "description": (
            "As datasheets give it. Give this or the fracture energy. Default: the "
            "typical value of the brief's material, for cast iron and concrete."
        ),
    },
    "fracture_toughness_gc_n_per_mm": {
        "type": "number",
        "title": "Fracture energy G_c (N/mm)",
        "minimum": 1.0e-6,
        "description": "Energy that a crack takes for each area. 1 N/mm is 1000 J/m².",
    },
    "crack_model": {**CRACK_MODEL, "default": "cohesive"},
    "softening": SOFTENING,
    "tension_split": TENSION_SPLIT,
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
    "follow_until_share": {
        "type": "number",
        "title": "Follow the crack down to (share of the highest load)",
        "minimum": 0.05,
        "maximum": 0.98,
        "default": 0.5,
        "description": (
            "The solve ends when the part carries only this share of its highest load."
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
            "crack. More nodes give a sharper crack and take longer."
        ),
    },
}


def _material(part: OpenPart, args: Mapping[str, Any]) -> tuple[BrittleMaterial, str]:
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
            "or concrete in the design brief"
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


def _crack(args: Mapping[str, Any]) -> FlatCrack | None:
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
        "gives way before it cracks, so this load is not its breaking load. Look at the "
        "load past yield instead."
    )


def break_the_part(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
    """Raise the loads of the part's setup until it breaks."""
    from dataclasses import replace

    from piginot.stateful.crack_growth_3d import CrackGrowthConfig
    from piginot.stateful.part_fracture_3d import break_part

    part = with_round_faces_of(open_part(ctx, args))
    material, source = _material(part, args)
    crack = _crack(args)
    intact = [str(f) for f in args.get("intact_faces") or ()]
    unknown = sorted(set(intact) - set(part.own_mesh.semantic_face_tags))
    if unknown:
        raise ValueError(f"the part has no face {', '.join(unknown)}")
    length = args.get("length_scale_lc_mm")
    # The mesh may double on the way.
    wanted, allowed = int(args.get("max_nodes", 12_000)), ctx.max_dofs // 6
    max_nodes = min(wanted, allowed)
    if wanted > allowed:
        part.warnings.append(
            f"The mesh was kept to {allowed} nodes at the start, not {wanted}, because "
            f"one solve here may have {ctx.max_dofs} unknowns (--max-dofs)."
        )
    ctx.consume_fem_solves(1)
    history = break_part(
        part.mesh,
        material,
        dirichlet_bcs=part.supports,
        traction_bcs=part.loads,
        crack=crack,
        intact_faces=intact,
        length_scale_mm=None if length is None else float(length),
        max_nodes=max_nodes,
        config=CrackGrowthConfig(
            follow_until=float(args.get("follow_until_share", 0.5)),
            stop_at=ctx.stop_at,
        ),
    )
    early = _yields_first(part, history)
    if early is not None:
        history = replace(history, warnings=(early, *history.warnings))
    says, holds = _in_words(part, history, crack is not None)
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
            "with_crack": crack is not None,
        },
        limits=(
            "All loads of the setup grow together, slowly, until the part breaks.",
            "The material stays elastic until it cracks. That fits concrete, cast iron, "
            "ceramics, glass and brittle plastics, not metals that yield first.",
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
)
