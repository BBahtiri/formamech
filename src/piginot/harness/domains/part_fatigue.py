"""How many load cycles the project's own part takes until it breaks.

The solve is :mod:`piginot.stateful.part_fatigue_3d`. This reads the part, its loads and its
material from the project, finds the fatigue data that is not given, and says in words what
came out.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Final

from piginot.certify.load_cycles import SN_CURVE_KEYS, after_cycles, in_cycles
from piginot.certify.material_presets import (
    CRACK_GROWTH_EXPONENT,
    CRACK_GROWTH_THRESHOLDS,
    FATIGUE_PRESETS,
    FRACTURE_PRESETS,
    MATERIAL_PRESETS,
    crack_growth_constant,
)
from piginot.harness.domains.part_breaking import (
    BREAKING_PROPERTIES,
    crack_that_is_there,
    faces_to_keep,
    nodes_to_start_within,
)
from piginot.harness.domains.part_inputs import (
    ONLY_WITH_KEY,
    PART_MATERIAL_PROPERTIES,
    refuse_idle_arguments,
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
    from piginot.stateful.crack_fatigue import GrowthLaw
    from piginot.stateful.crack_models import BrittleMaterial
    from piginot.stateful.fatigue_fracture import FatigueMaterialSpec
    from piginot.stateful.part_histories_3d import PartHistory

FATIGUE_LIFE: Final = "multiphysics.solve_fatigue_life_3d"

FATIGUE_LIFE_PROPERTIES: Final[Mapping[str, Any]] = {
    "workspace_dir": {
        "type": "string",
        "description": "Folder of the part, such as 'study_3d'.",
    },
    **PART_MATERIAL_PROPERTIES,
    "load_factor": {
        "type": "number",
        "title": "Highest load of a cycle (times your load)",
        "exclusiveMinimum": 0.0,
        "default": 1.0,
        "description": "All loads of the setup go up to this and down again in each cycle.",
    },
    "load_ratio": {
        "type": "number",
        "title": "Lowest load of a cycle, over the highest",
        "minimum": -1.0,
        "exclusiveMaximum": 1.0,
        "description": (
            "0: the load goes away and comes back. -1: it turns around. Default: that of "
            "the brief, or 0."
        ),
    },
    "planned_cycles": {
        "type": "number",
        "title": "Load cycles that it has to take",
        "exclusiveMinimum": 0.0,
        "description": (
            "The answer then says whether the part takes them. Default: those of the brief."
        ),
    },
    **{
        name: BREAKING_PROPERTIES[name]
        for name in (
            "with_crack",
            "crack_center_mm",
            "crack_normal",
            "crack_radius_mm",
            "intact_faces",
            "intact_within_mm",
        )
    },
    "starting_crack_mm": {
        "type": "number",
        "title": "Radius of a crack that has just started (mm)",
        "exclusiveMinimum": 0.0,
        "default": 1.0,
        "description": (
            "The S-N curve says when a crack of this size is there. From then on it grows."
        ),
        ONLY_WITH_KEY: {"with_crack": [False]},
    },
    "alloy_family": {
        "type": "string",
        "enum": sorted(CRACK_GROWTH_THRESHOLDS),
        "description": (
            "Finds the fatigue data that is not given. Default: that of the brief's "
            "material."
        ),
    },
    "ultimate_tensile_mpa": {
        "type": "number",
        "title": "Tensile strength (MPa)",
        "exclusiveMinimum": 0.0,
        "description": "Default: the typical value of the brief's material.",
    },
    "fatigue_strength_coeff_mpa": {
        "type": "number",
        "title": "Coefficient of the S-N curve (MPa)",
        "exclusiveMinimum": 0.0,
        "description": (
            "Stress amplitude = coefficient (2 N)^exponent, turned around in every cycle. "
            "Default: estimated from the tensile strength of the metal."
        ),
    },
    "fatigue_strength_exp": {
        "type": "number",
        "title": "Exponent of the S-N curve",
        "exclusiveMinimum": -1.0,
        "exclusiveMaximum": 0.0,
        "description": "Such as -0.09.",
    },
    "endurance_limit_mpa": {
        "type": "number",
        "title": "Endurance limit (MPa)",
        "minimum": 0.0,
        "description": "Stress amplitude below which no crack starts. Default: none.",
    },
    "paris_c_mm_per_cycle": {
        "type": "number",
        "title": "Crack growth constant C (mm in a cycle)",
        "exclusiveMinimum": 0.0,
        "description": (
            "Growth in a cycle at a stress intensity range of 1 MPa√m. Default for a "
            "metal: the upper bound of BS 7910."
        ),
    },
    "paris_m": {
        "type": "number",
        "title": "Crack growth exponent m",
        "exclusiveMinimum": 0.0,
        "maximum": 50.0,
        "description": "da/dN = C ΔK^m. About 3 for metals.",
    },
    "threshold_delta_k_mpa_sqrt_m": {
        "type": "number",
        "title": "Threshold ΔK (MPa√m)",
        "minimum": 0.0,
        "description": "Below this a crack does not grow.",
    },
    "growth_test_load_ratio": {
        "type": "number",
        "title": "Load ratio of the crack growth test",
        "minimum": -1.0,
        "exclusiveMaximum": 1.0,
        "default": 0.0,
        "description": "Of the test that C and m come from.",
    },
    **{
        name: BREAKING_PROPERTIES[name]
        for name in (
            "fracture_toughness_kic_mpa_sqrt_m",
            "fracture_toughness_gc_n_per_mm",
            "length_scale_lc_mm",
        )
    },
    "max_nodes": {
        **BREAKING_PROPERTIES["max_nodes"],
        "description": (
            "Nodes to start within. The mesh may grow to three times as many ahead of the "
            "crack. More nodes give a sharper crack and take longer."
        ),
    },
}


def _as_in_the_brief(
    ctx: HarnessContext, part: OpenPart, args: Mapping[str, Any]
) -> tuple[dict[str, Any], str | None]:
    """The arguments, with the load cycles of the brief where the call says nothing.

    Also where the S-N curve of the brief comes from, when that is the one that counts.
    """
    full = dict(args)
    planned = None if part.brief is None else part.brief.load_cycles
    if planned is None:
        return full, None
    curve, source = planned.curve, None
    of_the_brief = {
        "planned_cycles": planned.planned,
        "load_ratio": planned.load_ratio,
    }
    if not any(args.get(name) is not None for name in SN_CURVE_KEYS):
        of_the_brief |= {
            "ultimate_tensile_mpa": curve.ultimate_tensile_mpa,
            "fatigue_strength_coeff_mpa": curve.fatigue_strength_coeff_mpa,
            "fatigue_strength_exp": curve.fatigue_strength_exp,
            "endurance_limit_mpa": curve.endurance_limit_mpa,
        }
        source = curve.source
    for name, value in of_the_brief.items():
        if args.get(name) is None:
            full[name] = value
            ctx.record_resolved_argument(name, value)
    return full, source


def _family(part: OpenPart, args: Mapping[str, Any]) -> str | None:
    known = FATIGUE_PRESETS.get(preset_of(part.brief) or "", {})
    family = args.get("alloy_family") or known.get("family")
    return None if family is None else str(family)


def _curve_family(
    part: OpenPart, args: Mapping[str, Any], source_in_brief: str | None
) -> str | None:
    """The alloy family of the curve that counts: that of the brief's curve, or of the call."""
    brief = part.brief
    if source_in_brief and brief is not None and brief.load_cycles is not None:
        return brief.load_cycles.curve.family
    return _family(part, args)


def _sn_curve(
    part: OpenPart, args: Mapping[str, Any]
) -> tuple[FatigueMaterialSpec | None, str]:
    """The S-N curve, and where it comes from. None where nothing is known of it."""
    from piginot.robotics.part_health import fatigue_spec_for
    from piginot.stateful.fatigue_fracture import FatigueMaterialSpec

    given = {n: args[n] for n in SN_CURVE_KEYS if args.get(n) is not None}
    preset = preset_of(part.brief) or ""
    known = FRACTURE_PRESETS.get(preset, {})
    if "ultimate_tensile_mpa" not in given and "tensile_strength_mpa" in known:
        given["ultimate_tensile_mpa"] = known["tensile_strength_mpa"]
    curve = {"fatigue_strength_coeff_mpa", "fatigue_strength_exp"} & set(given)
    if not curve and _family(part, args) is None:
        return None, ""
    name = "" if part.brief is None else part.brief.material.name
    if curve and "ultimate_tensile_mpa" not in given and preset in FATIGUE_PRESETS:
        given["ultimate_tensile_mpa"] = FATIGUE_PRESETS[preset]["ultimate_tensile_mpa"]
    spec = fatigue_spec_for(name, given)
    return (
        FatigueMaterialSpec(
            name=name or "as given",
            ultimate_tensile_mpa=spec.ultimate_tensile_mpa,
            fatigue_strength_coeff_mpa=spec.fatigue_strength_coeff_mpa,
            fatigue_strength_exp=spec.fatigue_strength_exp,
            youngs_modulus_mpa=part.youngs_modulus_mpa,
            endurance_limit_mpa=spec.endurance_limit_mpa,
        ),
        "as given in the call" if curve else spec.source,
    )


def _growth_law(
    part: OpenPart, args: Mapping[str, Any]
) -> tuple[GrowthLaw | None, str]:
    """How fast a crack grows, and where that comes from. None where it is not known."""
    from piginot.stateful.crack_fatigue import GrowthLaw

    constant, exponent = args.get("paris_c_mm_per_cycle"), args.get("paris_m")
    threshold = args.get("threshold_delta_k_mpa_sqrt_m")
    if (constant is None) != (exponent is None):
        raise ValueError(
            "a crack growth law needs both paris_c_mm_per_cycle and paris_m"
        )
    if constant is not None and exponent is not None:
        return (
            GrowthLaw(
                float(constant),
                float(exponent),
                threshold=float(threshold or 0.0),
                test_load_ratio=float(args.get("growth_test_load_ratio", 0.0)),
            ),
            "as given in the call",
        )
    family = _family(part, args)
    if family is None:
        return None, ""
    if threshold is None:
        threshold = CRACK_GROWTH_THRESHOLDS[family]
    # An upper bound of tests at any load ratio.
    return (
        GrowthLaw(
            crack_growth_constant(family, part.youngs_modulus_mpa),
            CRACK_GROWTH_EXPONENT,
            threshold=float(threshold),
            walker=1.0,
        ),
        f"upper bound of BS 7910 for {family} in air",
    )


def _material(
    part: OpenPart, args: Mapping[str, Any], strength_mpa: float | None, *, grows: bool
) -> tuple[BrittleMaterial, str]:
    """What the part resists a crack with, and where the toughness comes from.

    ``grows``: whether the growth of a crack is asked for. Else only the stress counts.
    """
    from piginot.stateful.crack_models import (
        BrittleMaterial,
        toughness_from_stress_intensity,
    )

    preset = preset_of(part.brief) or ""
    energy = args.get("fracture_toughness_gc_n_per_mm")
    k_ic = args.get("fracture_toughness_kic_mpa_sqrt_m")
    source = "as given in the call"
    if energy is not None and k_ic is not None:
        raise ValueError(
            "give fracture_toughness_kic_mpa_sqrt_m or fracture_toughness_gc_n_per_mm, "
            "not both"
        )
    if energy is None and k_ic is None:
        energy = FRACTURE_PRESETS.get(preset, {}).get("toughness_n_per_mm")
        k_ic = FATIGUE_PRESETS.get(preset, {}).get("k_ic_mpa_sqrt_m")
        source = f"typical for {MATERIAL_PRESETS[preset]['name']}" if preset else ""
    if k_ic is not None:
        energy = toughness_from_stress_intensity(
            float(k_ic), part.youngs_modulus_mpa, part.poisson_ratio
        )
    if energy is None and not grows:
        energy = 1.0  # any will do
    if energy is None:
        raise ValueError(
            "how tough the material is against cracks is not known: give "
            "fracture_toughness_kic_mpa_sqrt_m from its datasheet. It says how large the "
            "crack is when the part breaks, and most of the life is over before that, so "
            "a careful guess does"
        )
    return (
        BrittleMaterial(
            youngs_modulus_mpa=part.youngs_modulus_mpa,
            poisson_ratio=part.poisson_ratio,
            toughness_n_per_mm=float(energy),
            tensile_strength_mpa=strength_mpa,
        ),
        source,
    )


def _after(count: float) -> str:
    if count < 1.0:
        return "in the first load cycle"
    return after_cycles(count)


def _in_words(
    history: PartHistory, args: Mapping[str, Any], cracked: bool
) -> tuple[str, str]:
    """The answer, and what to say instead when the part did not break."""
    found = history.findings
    planned = args.get("planned_cycles")
    until, total = found["cycles_until_crack"], found["cycles_to_break"]
    at, faces = found["crack_starts_at_mm"], found["crack_starts_at_faces"]
    place = ""
    if at is not None:
        place = f" at ({', '.join(short(v) for v in at)}) mm"
        place += f", on {' and '.join(faces[:2])}," if faces else ", inside the part,"

    def beside_plan(count: float) -> str:
        if planned is None:
            return ""
        wanted = in_cycles(float(planned))
        if count >= float(planned):
            return (
                f" That is {short(count / float(planned))} times the {wanted} it has to "
                "take."
            )
        return f" It has to take {wanted}, so it does not last."

    if found["never_breaks"]:
        says = (
            "The crack does not grow under this load: its stress intensity stays below "
            "the threshold."
            if cracked or until is not None
            else "No crack starts under this load: the stress stays below the endurance "
            "limit everywhere."
        )
        return says + " So by these data the part takes any number of cycles.", says
    through = found["cycles_until_through_wall"]
    if through is not None:
        says = f"The crack is through the wall it is in {_after(through)}."
        says += beside_plan(through)
        if until is not None:
            says += f" It starts{place} {_after(until)}."
        says += (
            " The part still carries the load then, and breaks once another crack has "
            "started and grown. Those cycles are not counted."
        )
        return says, says
    if total is None:
        solved = found["cycles_solved"]
        known = max(until or 0.0, solved or 0.0)
        starts = f"A crack starts{place} {_after(until)}. " if until is not None else ""
        if solved is None:
            says = (
                f"{starts}How many more the part takes until it breaks is not known "
                "without the crack growth law of the material."
            )
        elif solved > 1.01 * (until or 0.0):
            says = (
                f"{starts}The part takes at least {in_cycles(solved)} load cycles: its "
                f"crack is about {short(found['crack_area_mm2'])} mm² large then, and was "
                "not followed any further."
            )
        else:
            says = (
                f"{starts}How the crack grows was not found, and the solve stopped "
                f"there: {history.result.convergence.reason}."
            )
        if planned is not None and known >= float(planned):
            says += beside_plan(known)
        return says, says
    says = (
        "The part does not stand this load even once."
        if total < 1.0
        else f"The part breaks {_after(total)}."
    )
    says += beside_plan(total)
    if until is not None and total >= 1.0:
        says += f" A crack starts{place} " + (
            "in the first one"
            if until < 1.0
            else f"after about {in_cycles(until)} of them"
        )
        says += (
            ", and then grows for the others."
            if total - until >= 0.01 * total
            else ", and the part breaks soon after that."
        )
    area = found["crack_area_before_breaking_mm2"]
    if area and total >= 1.0:
        says += f" It breaks once the crack is about {short(area)} mm² large."
    return says, says


def _flows_each_time(
    part: OpenPart, history: PartHistory, args: Mapping[str, Any]
) -> str | None:
    """A warning when a metal flows at the most stressed place in every cycle."""
    preset, highest = metal_of(part.brief), history.findings["stress_at_start_mpa"]
    if preset is None or highest is None:
        return None
    limit = float(MATERIAL_PRESETS[preset]["allowable_von_mises_mpa"])
    swing = 0.5 * (1.0 - float(args.get("load_ratio", 0.0))) * highest
    if highest <= limit:
        return None
    return (
        f"The highest stress, {short(highest)} MPa, is above the {short(limit)} MPa at "
        f"which {MATERIAL_PRESETS[preset]['name']} yields. "
        + (
            "The metal flows in every cycle there, and an S-N curve counts too many cycles "
            "then."
            if swing > limit
            else "It flows once there and is elastic after that, which this leaves out."
        )
    )


def wear_out_the_part(
    ctx: HarnessContext, args: Mapping[str, Any]
) -> Mapping[str, Any]:
    """Repeat the loads of the part's setup until it breaks."""
    from dataclasses import replace

    from piginot.robotics.part_life_used import estimated_curve_warning
    from piginot.stateful.part_fatigue_3d import MESH_GROWS, LoadCycles, fatigue_part

    refuse_idle_arguments(FATIGUE_LIFE_PROPERTIES, args)
    part = with_round_faces_of(open_part(ctx, args))
    args, source_in_brief = _as_in_the_brief(ctx, part, args)
    crack = crack_that_is_there(args)
    if crack is None and any(bc.pin for bc in part.loads):
        raise ValueError(
            "a pin rubs a hole of this part, where the S-N curve gives far too long a life "
            "until a crack starts. Give the crack to follow from there: with_crack, with "
            "crack_center_mm and crack_normal from pin_hole of certify.check_part_3d, and "
            "crack_radius_mm (0.5 is enough)"
        )
    growth, growth_source = _growth_law(part, args)
    curve, curve_source = _sn_curve(part, args)
    if growth is None and curve is None:
        raise ValueError(
            "how the material wears under load cycles is not known: give alloy_family for "
            "a metal, or its S-N curve (fatigue_strength_coeff_mpa, fatigue_strength_exp, "
            "ultimate_tensile_mpa), or its crack growth law (paris_c_mm_per_cycle, "
            "paris_m) with the crack that the part has"
        )
    material, source = _material(
        part,
        args,
        None if curve is None else curve.ultimate_tensile_mpa,
        grows=growth is not None,
    )
    intact, within = faces_to_keep(part, args)
    length = args.get("length_scale_lc_mm")
    max_nodes = nodes_to_start_within(
        ctx, part, int(args.get("max_nodes", 12_000)), grows=MESH_GROWS
    )
    ctx.consume_fem_solves(1)
    history = fatigue_part(
        part.mesh,
        material,
        LoadCycles(
            float(args.get("load_factor", 1.0)), float(args.get("load_ratio", 0.0))
        ),
        dirichlet_bcs=part.supports,
        traction_bcs=part.loads,
        growth=growth,
        sn_curve=curve,
        crack=crack,
        starting_crack_mm=float(args.get("starting_crack_mm", 1.0)),
        intact_faces=intact,
        intact_within_mm=within,
        length_scale_mm=None if length is None else float(length),
        max_nodes=max_nodes,
        stop_at=ctx.stop_at,
    )
    flows = _flows_each_time(part, history, args)
    if flows is not None:
        history = replace(history, warnings=(flows, *history.warnings))
    # The curve counts the cycles until a crack starts; with a crack there it is not used.
    if crack is None and (source_in_brief or curve_source).startswith("estimate"):
        said = estimated_curve_warning(_curve_family(part, args, source_in_brief))
        history = replace(history, warnings=(*history.warnings, said))
    findings = dict(history.findings)
    planned = args.get("planned_cycles")
    if planned is not None:
        # What is known to be left out of the count only adds to it.
        known = findings["cycles_to_break"] or max(
            findings["cycles_until_crack"] or 0.0, findings["cycles_solved"] or 0.0
        )
        takes = findings["never_breaks"] or known >= float(planned)
        undecided = not takes and findings["cycles_to_break"] is None
        findings["takes_planned_cycles"] = None if undecided else takes
        history = replace(history, findings=findings)
    says, holds = _in_words(history, args, crack is not None)
    settings: dict[str, Any] = {
        "youngs_modulus_mpa": material.youngs_modulus_mpa,
        "poisson_ratio": material.poisson_ratio,
        "load_factor": float(args.get("load_factor", 1.0)),
        "load_ratio": float(args.get("load_ratio", 0.0)),
        "planned_cycles": planned,
        "intact_faces": intact,
        "intact_within_mm": within,
        "with_crack": crack is not None,
        "starting_crack_mm": (
            None if crack is not None else float(args.get("starting_crack_mm", 1.0))
        ),
    }
    if curve is not None:
        settings |= {
            "ultimate_tensile_mpa": curve.ultimate_tensile_mpa,
            "fatigue_strength_coeff_mpa": curve.fatigue_strength_coeff_mpa,
            "fatigue_strength_exp": curve.fatigue_strength_exp,
            "endurance_limit_mpa": curve.endurance_limit_mpa,
            "sn_curve_source": source_in_brief or curve_source,
        }
    if growth is not None:
        settings |= {
            "fracture_energy_n_per_mm": material.toughness_n_per_mm,
            "toughness_source": source,
            "paris_c_mm_per_cycle": growth.constant,
            "paris_m": growth.exponent,
            "threshold_delta_k_mpa_sqrt_m": growth.threshold,
            "crack_growth_source": growth_source,
        }
    limits = [
        "Every cycle has the same load. For a mix of loads count their stresses with "
        "multiphysics.evaluate_fatigue_rainflow.",
        "The S-N curve is that of smooth bars. A rough, welded or rusty surface starts a "
        "crack much sooner, and tests of the same part differ by a factor of two and more.",
        "One crack grows, at the most stressed place or where you put it, and it is round "
        "and flat while it is small.",
        "The material is elastic beside the crack. In a tough metal the last part of the "
        "crack's way is over sooner, by plastic collapse.",
    ]
    if growth is None:
        limits = limits[:2]
    return finish(
        ctx,
        part,
        history,
        name="fatigue_life",
        meaning=says,
        stopped=holds,
        material_model="linear_elastic",
        settings=settings,
        limits=limits,
    )


__all__ = (
    "FATIGUE_LIFE",
    "FATIGUE_LIFE_PROPERTIES",
    "in_cycles",
    "wear_out_the_part",
)
