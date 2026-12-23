"""Metal that yields and tears, beside tensile tests of plain and notched round bars.

Three comparisons for what ``multiphysics.solve_phase_field_fracture_3d`` does with a metal:

* the tensile test of each datasheet, simulated until the bar is as thin as when it broke: the
  highest stress and the elongation should be those of the datasheet, which only went into the
  hardening and into how thin the bar gets,
* notched bars of two structural steels, A572 Grade 50 and HPS70W. Only the tensile test of each
  steel goes in. Tests: Kanvinde and Deierlein (2004), as given by Pericoli and Kanvinde,
  Eng. Fract. Mech. (2018),
* notched bars of aluminium 2024 with the hardening and the smooth bar that Gonzalez et al.
  measured (Metals 14, 1103, 2024).

Takes about ten minutes; ``--only`` runs one of them.

    python -m scripts.verify_ductile_tearing --out docs/assets/validation/ductile_tearing_check.json
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from piginot.certify.material_presets import (
    FATIGUE_PRESETS,
    MATERIAL_PRESETS,
    TENSILE_TEST_PRESETS,
)
from piginot.stateful.ductile_metal import DuctileMetal, MetalDatasheet
from piginot.stateful.j2_advanced import FiniteStrainJ2Config
from piginot.stateful.tensile_test import (
    PulledBar,
    critical_work,
    eighth_of_round_bar,
    pull_round_bar,
)

FloatArray = NDArray[np.float64]

#: From the ratio of the diameters before and after, 1.50 and 1.95.
STEELS: Final = {
    "A572 Grade 50": MetalDatasheet(
        200_000.0, 0.3, 345.0, 586.0, reduction_of_area=1.0 - 1.50**-2
    ),
    "HPS70W": MetalDatasheet(
        200_000.0, 0.3, 552.0, 690.0, reduction_of_area=1.0 - 1.95**-2
    ),
}
#: Radius of the notch (mm), and how far a gauge of 25.4 mm was longer when the bar broke.
NOTCHED_STEEL: Final = {
    "A572 Grade 50": ((1.524, 0.58), (3.175, 0.95), (6.35, 1.26)),
    "HPS70W": ((1.524, 0.84), (3.175, 1.54)),
}
ALUMINIUM_2024: Final = FiniteStrainJ2Config(
    youngs_modulus_mpa=72_400.0,
    poisson_ratio=0.33,
    yield_stress_mpa=265.9,
    linear_hardening_mpa=118.0,
    voce_saturation_mpa=202.4,
    voce_rate=14.2,
)
#: Strain of a gauge of 24 mm when it broke: the smooth bar, and those with a notch (mm).
SMOOTH_ALUMINIUM: Final = 0.2012
NOTCHED_ALUMINIUM: Final = ((8.0, 0.0326), (2.8, 0.0205))
MESHES: Final = (3, 5)


def notch(
    radius: float, small: float, large: float
) -> Callable[[FloatArray], FloatArray]:
    """Radius of a bar (mm) with a round groove in its middle."""

    def at(height: FloatArray) -> FloatArray:
        deep = np.sqrt(np.maximum(radius**2 - height**2, 0.0))
        return np.asarray(
            np.where(height < radius, np.minimum(small + radius - deep, large), large)
        )

    return at


def _moves(bars: list[PulledBar], work: float) -> float:
    """Movement (mm) at which the middle has taken that much work."""
    return float(
        np.interp(
            work, [b.work_mpa for b in bars], [b.point.displacement_mm for b in bars]
        )
    )


def tensile(quick: bool) -> dict[str, Any]:
    sheets = {
        MATERIAL_PRESETS[name]["name"]: MetalDatasheet(
            MATERIAL_PRESETS[name]["youngs_modulus_mpa"],
            MATERIAL_PRESETS[name]["poisson_ratio"],
            float(MATERIAL_PRESETS[name]["allowable_von_mises_mpa"]),
            FATIGUE_PRESETS[name]["ultimate_tensile_mpa"],
            **test,
        )
        for name, test in list(TENSILE_TEST_PRESETS.items())[: 1 if quick else None]
    }
    rows = []
    for name, sheet in sheets.items():
        work = critical_work(sheet)
        # The bar of ``critical_work``: 10 mm wide with a gauge of 50 mm.
        bars = pull_round_bar(
            eighth_of_round_bar(
                25.0, lambda z: np.asarray(5.0 * (0.99 + 0.01 * z / 25.0))
            ),
            DuctileMetal(sheet.hardening(), work),
            lambda bar, work=work: bar.work_mpa >= work,  # type: ignore[misc]
            largest_step_mm=1.25,
        )
        highest = max(4.0 * b.point.load_n for b in bars) / (math.pi * 4.95**2)
        rows.append(
            {
                "metal": name,
                "tensile_strength_mpa": sheet.tensile_strength_mpa,
                "simulated_tensile_strength_mpa": highest,
                "elongation_at_break": sheet.elongation_at_break,
                "simulated_elongation_at_break": _moves(bars, work) / 25.0,
                "reduction_of_area": sheet.broken_section,
                "critical_work_mpa": work,
            }
        )
    return {"metals": rows}


def _notched(
    metal: DuctileMetal, shape: Callable[[FloatArray], FloatArray], half: float, n: int
) -> tuple[list[PulledBar], float]:
    bars = pull_round_bar(
        eighth_of_round_bar(half, shape, across=n, along=14 if n < 5 else 20),
        metal,
        lambda bar: bar.work_mpa >= metal.critical_work_mpa,
        largest_step_mm=0.02 * half,
    )
    return bars, _moves(bars, metal.critical_work_mpa)


def steel(quick: bool) -> dict[str, Any]:
    rows = []
    for name, sheet in STEELS.items():
        metal = DuctileMetal(sheet.hardening(), critical_work(sheet))
        for radius, measured in NOTCHED_STEEL[name][: 1 if quick else None]:
            for n in MESHES[: 1 if quick else None]:
                bars, half_move = _notched(metal, notch(radius, 3.175, 6.35), 12.7, n)
                rows.append(
                    {
                        "steel": name,
                        "notch_radius_mm": radius,
                        "elements_across": n,
                        "highest_load_n": max(4.0 * b.point.load_n for b in bars),
                        "longer_by_mm": 2.0 * half_move,
                        "measured_mm": measured,
                        "of_measured": 2.0 * half_move / measured,
                    }
                )
    return {"bars": rows}


def aluminium(quick: bool) -> dict[str, Any]:
    half = 12.0
    smooth = pull_round_bar(
        eighth_of_round_bar(
            half, lambda z: np.asarray(2.97 * (0.99 + 0.01 * z / half))
        ),
        DuctileMetal(ALUMINIUM_2024, 1_000.0),
        lambda bar: bar.point.displacement_mm >= SMOOTH_ALUMINIUM * half,
        largest_step_mm=0.02 * half,
    )
    work = float(
        np.interp(
            SMOOTH_ALUMINIUM * half,
            [b.point.displacement_mm for b in smooth],
            [b.work_mpa for b in smooth],
        )
    )
    metal = DuctileMetal(ALUMINIUM_2024, work)
    rows = []
    for radius, measured in NOTCHED_ALUMINIUM[: 1 if quick else None]:
        for n in MESHES[: 1 if quick else None]:
            _, half_move = _notched(metal, notch(radius, 2.97, 5.0), half, n)
            rows.append(
                {
                    "notch_radius_mm": radius,
                    "elements_across": n,
                    "strain_of_gauge": half_move / half,
                    "measured": measured,
                    "of_measured": half_move / half / measured,
                }
            )
    return {"critical_work_mpa": work, "bars": rows}


CHECKS: Final[dict[str, Callable[[bool], dict[str, Any]]]] = {
    "tensile": tensile,
    "steel": steel,
    "aluminium": aluminium,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=sorted(CHECKS))
    parser.add_argument("--quick", action="store_true", help="one coarse case of each")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    names = [args.only] if args.only else list(CHECKS)
    found = {name: CHECKS[name](args.quick) for name in names}
    text = json.dumps(found, indent=2)
    if args.out is not None:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
