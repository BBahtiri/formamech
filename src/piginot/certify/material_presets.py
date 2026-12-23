"""Typical handbook materials offered as starting points for a design brief.

Kept free of heavy imports so the capability schemas can carry the numbers."""

from __future__ import annotations

from typing import Final

# Typical handbook values, offered as starting points. They are not a material
# certificate: the allowable stress is the user's decision (yield is only a default).
MATERIAL_PRESETS: Final[dict[str, dict[str, float | str]]] = {
    "aluminium-6061-t6": {
        "name": "Aluminium 6061-T6",
        "youngs_modulus_mpa": 68_900.0,
        "poisson_ratio": 0.33,
        "density_g_per_cm3": 2.70,
        "allowable_von_mises_mpa": 276.0,
    },
    "aluminium-7075-t6": {
        "name": "Aluminium 7075-T6",
        "youngs_modulus_mpa": 71_700.0,
        "poisson_ratio": 0.33,
        "density_g_per_cm3": 2.81,
        "allowable_von_mises_mpa": 503.0,
    },
    "titanium-ti-6al-4v": {
        "name": "Titanium Ti-6Al-4V",
        "youngs_modulus_mpa": 113_800.0,
        "poisson_ratio": 0.342,
        "density_g_per_cm3": 4.43,
        "allowable_von_mises_mpa": 880.0,
    },
    "steel-s355": {
        "name": "Structural steel S355",
        "youngs_modulus_mpa": 210_000.0,
        "poisson_ratio": 0.30,
        "density_g_per_cm3": 7.85,
        "allowable_von_mises_mpa": 355.0,
    },
    "steel-316l": {
        "name": "Stainless steel 316L (annealed)",
        "youngs_modulus_mpa": 193_000.0,
        "poisson_ratio": 0.30,
        "density_g_per_cm3": 8.00,
        "allowable_von_mises_mpa": 170.0,
    },
    # These two do not yield, they crack. Their allowable stress is the tensile strength.
    "cast-iron-gjl-250": {
        "name": "Grey cast iron GJL-250",
        "youngs_modulus_mpa": 110_000.0,
        "poisson_ratio": 0.26,
        "density_g_per_cm3": 7.20,
        "allowable_von_mises_mpa": 250.0,
    },
    "concrete-c30-37": {
        "name": "Concrete C30/37 (without reinforcement)",
        "youngs_modulus_mpa": 33_000.0,
        "poisson_ratio": 0.20,
        "density_g_per_cm3": 2.40,
        "allowable_von_mises_mpa": 2.9,
    },
}

# What the brittle presets resist a crack with. Grey iron: tensile strength of EN 1561, and
# the lower end of the 15 to 20 MPa sqrt(m) that datasheets give for its toughness.
# Concrete: mean tensile strength 0.3 fck^(2/3) and fracture energy 73 fcm^0.18 N/m of the
# fib Model Code 2010, equations 5.1-3 and 5.1-9.
FRACTURE_PRESETS: Final[dict[str, dict[str, float | str]]] = {
    "cast-iron-gjl-250": {
        "tensile_strength_mpa": 250.0,
        "toughness_n_per_mm": 1.9,
        "softening": "linear",
    },
    "concrete-c30-37": {
        "tensile_strength_mpa": 2.9,
        "toughness_n_per_mm": 0.14,
        "softening": "concrete",
    },
}

# Ultimate tensile strength (typical or specified minimum) and the alloy family of each preset,
# for fatigue estimates by the uniform material law when no measured S-N data is given.
# K_Ic, where it is known, across the rolling direction: aluminium from table A7.2 of
# "Mechanical Properties Data" (NIST materials data repository, 11115/177). S355: the upper
# shelf of BS 7910 annex J, 0.54 Cv + 55, for the 27 J of EN 10025-2, which is low for it.
FATIGUE_PRESETS: Final[dict[str, dict[str, float | str]]] = {
    "aluminium-6061-t6": {
        "ultimate_tensile_mpa": 310.0,
        "family": "aluminium",
        "k_ic_mpa_sqrt_m": 29.0,
    },
    "aluminium-7075-t6": {
        "ultimate_tensile_mpa": 572.0,
        "family": "aluminium",
        "k_ic_mpa_sqrt_m": 22.5,
    },
    "titanium-ti-6al-4v": {"ultimate_tensile_mpa": 950.0, "family": "titanium"},
    "steel-s355": {
        "ultimate_tensile_mpa": 470.0,
        "family": "steel",
        "k_ic_mpa_sqrt_m": 70.0,
    },
    "steel-316l": {"ultimate_tensile_mpa": 485.0, "family": "steel"},
}

# How far a tensile test bar of the metals that yield stretches until it breaks, as shares, and
# how much smaller its section is there, where that is known. Aluminium (a 12.7 mm bar) and
# titanium: typical values of their datasheets. S355: the least of EN 10025-2 across the
# rolling direction, up to 16 mm thick. 316L: the least of ASTM A240.
TENSILE_TEST_PRESETS: Final[dict[str, dict[str, float]]] = {
    "aluminium-6061-t6": {"elongation_at_break": 0.17},
    "aluminium-7075-t6": {"elongation_at_break": 0.11},
    "titanium-ti-6al-4v": {"elongation_at_break": 0.14, "reduction_of_area": 0.36},
    "steel-s355": {"elongation_at_break": 0.20},
    "steel-316l": {"elongation_at_break": 0.40},
}

# How fast a crack grows at most in a metal in air, da/dN = C (Delta K)^3 with da/dN in
# mm and Delta K in MPa sqrt(m), and the Delta K below which it stands still. C is the
# upper bound of BS 7910 for steel (5.21e-13 with Delta K in N mm^-3/2, at any load ratio).
# For other metals BS 7910 has the same law at the same Delta K / E. Thresholds: IIW
# recommendations for steel and aluminium, and for Ti-6Al-4V the worst case of Boyce and
# Ritchie, Eng. Fract. Mech. 68 (2001).
CRACK_GROWTH_OF_STEEL: Final = 5.21e-13 * 1000.0**1.5
CRACK_GROWTH_EXPONENT: Final = 3.0
CRACK_GROWTH_THRESHOLDS: Final[dict[str, float]] = {
    "steel": 2.0,
    "aluminium": 0.7,
    "titanium": 1.9,
}


def crack_growth_constant(family: str, youngs_modulus_mpa: float) -> float:
    """``C`` of the upper bound for a metal of one of these families."""
    if family not in CRACK_GROWTH_THRESHOLDS:
        raise ValueError(f"no crack growth law is known for {family}")
    if family == "steel":
        return CRACK_GROWTH_OF_STEEL
    return CRACK_GROWTH_OF_STEEL * (207_000.0 / youngs_modulus_mpa) ** 3


__all__ = (
    "CRACK_GROWTH_EXPONENT",
    "CRACK_GROWTH_THRESHOLDS",
    "FATIGUE_PRESETS",
    "FRACTURE_PRESETS",
    "MATERIAL_PRESETS",
    "TENSILE_TEST_PRESETS",
    "crack_growth_constant",
)
