"""What a part may bear when its load comes again and again.

A load that a part carries once can break it when it comes a million times. The S-N curve of
the material says how high the stress may be for a number of load cycles, so the same check
that compares the peak stress with the allowable one can count load cycles too: the lower of
the two stresses is the limit. That covers the time until a crack starts. How the crack then
grows is solved by ``multiphysics.solve_fatigue_life_3d``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final

if TYPE_CHECKING:
    from piginot.robotics.part_health import FatigueSpec

#: What may be stated about the material, beside the cycles.
SN_CURVE_KEYS: Final = (
    "alloy_family",
    "ultimate_tensile_mpa",
    "fatigue_strength_coeff_mpa",
    "fatigue_strength_exp",
    "endurance_limit_mpa",
)

#: No S-N curve says anything beyond this. At 100 cycles a second it is 300 years.
MOST_COUNTED: Final = 1.0e12


@dataclass(frozen=True, slots=True)
class LoadCycles:
    """How often the load comes, and the S-N curve of the material that carries it."""

    planned: float
    curve: FatigueSpec
    #: Lowest load of a cycle over the highest: 0 comes and goes, -1 turns around.
    load_ratio: float = 0.0
    #: What was stated about the material. The rest of the curve follows from it.
    given: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 1.0 <= self.planned <= MOST_COUNTED:
            raise ValueError("planned_cycles must be from 1 to 1,000 billion")
        if not -1.0 <= self.load_ratio < 1.0:
            raise ValueError("load_ratio must be from -1 to below 1")

    @classmethod
    def of(cls, stated: Mapping[str, Any], material_name: str) -> LoadCycles:
        """From what a person states, or from the :meth:`document` of a saved brief.

        A preset material brings its own S-N curve. For any other one the numbers are needed.
        """
        from piginot.robotics.part_health import (
            FatigueSpec,
            alloy_family_of,
            fatigue_spec_for,
        )

        if stated.get("planned_cycles") is None:
            raise ValueError("load_cycles needs planned_cycles")
        saved = stated.get("sn_curve")
        given: dict[str, Any]
        if isinstance(saved, Mapping):
            given = dict(stated.get("given") or {})
            source = str(saved.get("source", "given"))
            curve = FatigueSpec(
                ultimate_tensile_mpa=float(saved["ultimate_tensile_mpa"]),
                fatigue_strength_coeff_mpa=float(saved["fatigue_strength_coeff_mpa"]),
                fatigue_strength_exp=float(saved["fatigue_strength_exp"]),
                endurance_limit_mpa=float(saved.get("endurance_limit_mpa", 0.0)),
                source=source,
                family=given.get("alloy_family") or alloy_family_of(material_name),
                estimated=source.startswith("estimate"),
            )
        else:
            given = {k: stated[k] for k in SN_CURVE_KEYS if stated.get(k) is not None}
            curve = fatigue_spec_for(material_name, given)
        return cls(
            planned=float(stated["planned_cycles"]),
            curve=curve,
            load_ratio=float(stated.get("load_ratio") or 0.0),
            given=given,
        )

    def as_stated(self) -> dict[str, Any]:
        """What a person stated, for a new brief. Another material brings another curve."""
        return {
            "planned_cycles": float(self.planned),
            "load_ratio": float(self.load_ratio),
            **self.given,
        }

    @property
    def bearable_mpa(self) -> float:
        """The peak stress of a cycle with which a crack starts after the planned cycles."""
        curve = self.curve
        turned_around = max(
            curve.fatigue_strength_coeff_mpa
            * (2.0 * self.planned) ** curve.fatigue_strength_exp,
            curve.endurance_limit_mpa,
        )
        # Goodman: amplitude / (1 - mean / tensile strength) is what counts.
        amplitude, mean = 0.5 * (1.0 - self.load_ratio), 0.5 * (1.0 + self.load_ratio)
        both = amplitude / turned_around + mean / curve.ultimate_tensile_mpa
        return min(1.0 / both, curve.ultimate_tensile_mpa)

    def until_a_crack(self, peak_mpa: float) -> float:
        """Load cycles until a crack starts where the peak stress of a cycle is this high.

        Infinite below an endurance limit, and :data:`MOST_COUNTED` for that many and more.
        """
        curve = self.curve
        if peak_mpa >= curve.ultimate_tensile_mpa:
            return 0.0
        mean = 0.5 * (1.0 + self.load_ratio) * peak_mpa
        amplitude = 0.5 * (1.0 - self.load_ratio) * max(peak_mpa, 0.0)
        counts = amplitude / (1.0 - mean / curve.ultimate_tensile_mpa)
        if counts <= max(curve.endurance_limit_mpa, 1.0e-12):
            return math.inf
        # By the logarithm, as the power itself has no end for a small stress.
        log_reversals = (
            math.log(counts / curve.fatigue_strength_coeff_mpa)
            / curve.fatigue_strength_exp
        )
        if log_reversals >= math.log(2.0 * MOST_COUNTED):
            return MOST_COUNTED
        return 0.5 * math.exp(log_reversals)

    def document(self) -> dict[str, Any]:
        return {
            "planned_cycles": float(self.planned),
            "load_ratio": float(self.load_ratio),
            "bearable_mpa": self.bearable_mpa,
            "sn_curve": self.curve.document(),
            "given": dict(self.given),
        }


def in_cycles(count: float, digits: int = 2) -> str:
    """A number of load cycles as people say it. Two digits are all that a solve is good for."""
    if count < 1.0:
        return "less than one"
    if math.isinf(count):
        return "any number of"
    if count >= MOST_COUNTED:
        return "more than 1,000 billion"
    for size, name in ((1.0e9, " billion"), (1.0e6, " million"), (1.0, "")):
        if count >= size:
            rounded = float(f"{count / size:.{digits}g}")
            whole = rounded >= 10.0 and rounded == round(rounded)
            return f"{rounded:,.0f}{name}" if whole else f"{rounded:g}{name}"
    raise AssertionError(count)


def after_cycles(count: float) -> str:
    """When something happens, with the "about" that a computed count deserves."""
    near = "about " if 1.0 <= count < MOST_COUNTED else ""
    return f"after {near}{in_cycles(count)} load cycles"


__all__ = (
    "MOST_COUNTED",
    "SN_CURVE_KEYS",
    "LoadCycles",
    "after_cycles",
    "in_cycles",
)
