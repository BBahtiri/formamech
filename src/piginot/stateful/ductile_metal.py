r"""A metal that yields, hardens, necks and tears, from the numbers of its datasheet.

A datasheet says at which stress a metal yields, how much its test bar carries, and how far
the bar stretches until it breaks. Three things follow from that.

**The flow stress.** Up to the highest load the bar stretches evenly, so there the true stress
and strain are known, and so is the slope: a bar necks where the flow stress grows as fast as
the section shrinks (Considere). That fixes the two constants of an exponential hardening.

**When it tears.** Metals tear when voids in them have grown together. They grow with the
plastic strain, and the faster the more the metal is pulled on all sides at once. So plastic
work counts here with the weight ``exp(m (T - 1/3))``, where ``T`` is the mean stress over the
flow stress, 1/3 in an even bar. The metal tears once that work reaches a critical value:
the one in the neck of the test bar when it broke, which
:func:`~piginot.stateful.tensile_test.critical_work` finds by pulling a bar until its neck is
as thin as that of the test.

**What a tear costs.** The fracture energy, from the toughness. It hardly matters here, as
most of the work is done before.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Final

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq  # type: ignore[import-untyped]

from piginot.stateful.j2_advanced import FiniteStrainJ2Config

FloatArray = NDArray[np.float64]

#: ``m``: 1.5 by the growth of one void in a metal that does not harden (Rice and Tracey,
#: J. Mech. Phys. Solids 17, 1969). With 2, notched bars of two steels and an aluminium tear
#: closer to where they do in tests, see ``docs/breaking-load.md``.
VOID_GROWTH_EXPONENT: Final = 2.0
#: Ahead of a blunted crack ``T`` is about 3. No more than that counts.
_HIGHEST_TRIAXIALITY: Final = 3.0
#: Slope that the flow stress keeps at large strains, over the tensile strength.
_LATE_SLOPE: Final = 0.25
#: At most this share of the elongation at break comes before the neck.
_EVEN_SHARE: Final = 0.7
#: Reduction of area over the elongation at break, and the largest one that is taken for
#: granted. Steels, stainless steels, aluminium and titanium are all near that.
_NARROWER_THAN_LONGER: Final = 3.0
_NARROWEST: Final = 0.7


@dataclass(frozen=True, slots=True)
class MetalDatasheet:
    """What a tensile test (ISO 6892-1) says about a metal. Shares, not percent."""

    youngs_modulus_mpa: float
    poisson_ratio: float
    #: ``Re`` or ``Rp0.2``.
    yield_stress_mpa: float
    #: ``Rm``: highest load over the section at the start.
    tensile_strength_mpa: float
    #: ``A``: of a round bar, over five diameters of its length.
    elongation_at_break: float | None = None
    #: ``Z``: how much smaller the section is where the bar broke. Default: from ``A``.
    reduction_of_area: float | None = None
    #: ``Ag``: strain at the highest load. Default: by the ratio of the strengths, as measured
    #: on hot-rolled steels (Yun and Gardner, J. Constr. Steel Res. 133, 2017).
    uniform_elongation: float | None = None

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if value is not None and not math.isfinite(value):
                raise ValueError(f"{field.name} must be finite")
        if not self.youngs_modulus_mpa > 0.0:
            raise ValueError("youngs_modulus_mpa must be positive")
        if not 0.0 < self.yield_stress_mpa < self.tensile_strength_mpa:
            raise ValueError(
                "the tensile strength must be larger than the yield stress, and both "
                "positive"
            )
        if self.elongation_at_break is None and self.reduction_of_area is None:
            raise ValueError("give the elongation at break or the reduction of area")
        if self.elongation_at_break is not None and not self.elongation_at_break > 0.0:
            raise ValueError("elongation_at_break must be positive")
        if (
            self.reduction_of_area is not None
            and not 0.0 < self.reduction_of_area < 1.0
        ):
            raise ValueError("reduction_of_area must lie in (0, 1)")
        if self.uniform_elongation is not None and not self.uniform_elongation > 0.0:
            raise ValueError("uniform_elongation must be positive")

    @property
    def even_strain(self) -> float:
        """Engineering strain at the highest load of the test bar."""
        longest = self.elongation_at_break
        if self.uniform_elongation is not None:
            if longest is None:
                return self.uniform_elongation
            return min(self.uniform_elongation, longest)
        ratio = self.yield_stress_mpa / self.tensile_strength_mpa
        # A metal that hardly hardens can not stretch evenly for long: see `hardening`.
        strain = min(max(0.6 * (1.0 - ratio), 0.06), 0.8 * math.sqrt(1.0 - ratio))
        return strain if longest is None else min(strain, _EVEN_SHARE * longest)

    @property
    def broken_section(self) -> float:
        """How much smaller the section of the test bar is where it broke."""
        if self.reduction_of_area is not None:
            return self.reduction_of_area
        assert self.elongation_at_break is not None
        return min(_NARROWER_THAN_LONGER * self.elongation_at_break, _NARROWEST)

    def hardening(self) -> FiniteStrainJ2Config:
        """The flow stress over the plastic strain, up to the neck and beyond."""
        strain = math.log1p(self.even_strain)
        stress = self.tensile_strength_mpa * (1.0 + self.even_strain)
        slope = _LATE_SLOPE * self.tensile_strength_mpa
        rise = stress - self.yield_stress_mpa - slope * strain
        # The slope there is the stress, so x / (exp(x) - 1) is this for x = rate * strain.
        ratio = (stress - slope) * strain / rise if rise > 0.0 else math.inf
        if not 0.0 < ratio < 0.999:
            raise ValueError(
                f"a bar that yields at {self.yield_stress_mpa:.4g} MPa and carries "
                f"{self.tensile_strength_mpa:.4g} MPa necks before it has stretched by "
                f"{self.even_strain:.1%}: check the uniform elongation"
            )
        x = float(brentq(lambda v: v / math.expm1(v) - ratio, 1.0e-6, 500.0))
        return FiniteStrainJ2Config(
            youngs_modulus_mpa=self.youngs_modulus_mpa,
            poisson_ratio=self.poisson_ratio,
            yield_stress_mpa=self.yield_stress_mpa,
            linear_hardening_mpa=slope,
            voce_saturation_mpa=rise / -math.expm1(-x),
            voce_rate=x / strain,
        )


@dataclass(frozen=True, slots=True)
class DuctileMetal:
    """A metal that tears once enough plastic work was done on it."""

    hardening: FiniteStrainJ2Config
    #: Weighted plastic work at which it tears.
    critical_work_mpa: float
    void_growth_exponent: float = VOID_GROWTH_EXPONENT

    def __post_init__(self) -> None:
        if not (math.isfinite(self.critical_work_mpa) and self.critical_work_mpa > 0.0):
            raise ValueError("critical_work_mpa must be finite and positive")
        if not 0.0 <= self.void_growth_exponent <= 5.0:
            raise ValueError("void_growth_exponent must lie in [0, 5]")

    def weight(self, triaxiality: FloatArray) -> FloatArray:
        """How much plastic work counts while the metal is pulled like this."""
        counts = np.minimum(triaxiality, _HIGHEST_TRIAXIALITY) - 1.0 / 3.0
        return np.asarray(np.exp(self.void_growth_exponent * counts))


__all__ = ("VOID_GROWTH_EXPONENT", "DuctileMetal", "MetalDatasheet")
