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
}

# Ultimate tensile strength (typical or specified minimum) and the alloy family of each preset,
# for fatigue estimates by the uniform material law when no measured S-N data is given.
FATIGUE_PRESETS: Final[dict[str, dict[str, float | str]]] = {
    "aluminium-6061-t6": {"ultimate_tensile_mpa": 310.0, "family": "aluminium"},
    "aluminium-7075-t6": {"ultimate_tensile_mpa": 572.0, "family": "aluminium"},
    "titanium-ti-6al-4v": {"ultimate_tensile_mpa": 950.0, "family": "titanium"},
    "steel-s355": {"ultimate_tensile_mpa": 470.0, "family": "steel"},
    "steel-316l": {"ultimate_tensile_mpa": 485.0, "family": "steel"},
}

__all__ = ("FATIGUE_PRESETS", "MATERIAL_PRESETS")
