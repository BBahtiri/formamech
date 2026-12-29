"""Load cycles of a hole that a pin rubs, as a lower bound.

The S-N curve of smooth test bars says far too much there: on test lugs of aluminium 7075 it
gave 42 times the life. A pin that moves in its hole frets the surface, so a crack starts
early and most of the life is its growth. That growth is counted here, as aircraft practice
assumes it (JSSG-2006): a crack of 0.127 mm at the most pulled place of the hole, grown by the
upper bound of BS 7910 until it has taken half of the section. Nothing in it is fitted to the
tests of the lugs, on which it came out 8 to 14 times short.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from piginot.certify.load_cycles import MOST_COUNTED
from piginot.certify.material_presets import (
    CRACK_GROWTH_EXPONENT,
    CRACK_GROWTH_THRESHOLDS,
    crack_growth_constant,
)
from piginot.fem.backend_3d import TractionBC3D, face_node_indices_3d
from piginot.geometry.mesh3d import CanonicalMesh3D
from piginot.stateful.crack_fatigue import GrowthLaw
from piginot.stateful.crack_first_stages_3d import SmallCrack, WholeStress
from piginot.stateful.crack_mesh_3d import FlatCrack, corner_mesh

FloatArray = NDArray[np.float64]

#: The crack that is taken to be there from the start (JSSG-2006, at a fastener hole).
FLAW_MM: Final = 0.127
#: Share of the section at which the count ends. What comes after adds next to nothing.
_ENDS_AT: Final = 0.5
_RADII: Final = 48


@dataclass(frozen=True, slots=True, eq=False)
class PinLife:
    """A crack at a hole that a pin rubs, at the loads of one solve."""

    face_tag: str
    #: Where the crack starts, the direction that pulls it open and that stress.
    xyz_mm: tuple[float, float, float]
    normal: tuple[float, float, float]
    stress_mpa: float
    #: Highest von Mises stress on any face that a pin rubs, to tell if the peak is there.
    on_pin_mpa: float
    radii_mm: FloatArray
    #: Stress intensity (MPa sqrt(m)) at each radius.
    intensity: FloatArray
    law: GrowthLaw
    load_ratio: float

    def cycles(self, factor: float = 1.0) -> float:
        """Load cycles of the crack with ``factor`` times the loads. Infinite: it stays."""
        speed = self.law.growth_mm(factor * self.intensity, self.load_ratio)
        if not speed[0] > 0.0:
            return math.inf
        total = 0.0
        for i in range(1, len(self.radii_mm)):
            if not speed[i] > 0.0:
                break
            # Between two radii the growth in a cycle is a power of the radius.
            ratio = math.log(self.radii_mm[i] / self.radii_mm[i - 1])
            power = 1.0 - math.log(speed[i] / speed[i - 1]) / ratio
            steps = math.expm1(power * ratio) / power if abs(power) > 1.0e-9 else ratio
            total += float(self.radii_mm[i - 1] / speed[i - 1]) * steps
        return min(total, MOST_COUNTED)

    def factor_for(self, planned: float) -> float:
        """The most times the loads with which the crack lasts ``planned`` cycles."""
        high = 1.0
        while self.cycles(high) >= planned and high < 1.0e4:
            high *= 2.0
        low = 0.5 * high
        while self.cycles(low) < planned and low > 1.0e-6:
            low *= 0.5
        for _ in range(30):
            middle = math.sqrt(low * high)
            if self.cycles(middle) >= planned:
                low = middle
            else:
                high = middle
        return low

    def document(self) -> dict[str, Any]:
        grown = self.cycles()
        return {
            "face_tag": self.face_tag,
            "xyz_mm": list(self.xyz_mm),
            "normal": list(self.normal),
            "stress_mpa": self.stress_mpa,
            "flaw_mm": FLAW_MM,
            "cycles_lower_bound": None if math.isinf(grown) else grown,
        }


def pin_hole_life(
    mesh: CanonicalMesh3D,
    displacement: FloatArray,
    von_mises_mpa: FloatArray,
    loads: Sequence[TractionBC3D],
    *,
    youngs_modulus_mpa: float,
    poisson_ratio: float,
    family: str,
    load_ratio: float,
) -> PinLife | None:
    """The shortest life at any face that a pin loads, or None where none is pulled.

    ``displacement`` and ``von_mises_mpa`` are those solved on ``mesh`` under ``loads``.
    """
    tags = sorted(
        {t for bc in loads if bc.pin and any(bc.traction_mpa) for t in bc.face_tags}
    )
    if not tags:
        return None
    on_pin = np.asarray(von_mises_mpa)[list(face_node_indices_3d(mesh, tags))]
    linear, _ = corner_mesh(mesh)
    whole = WholeStress.from_displacement(
        linear, mesh, displacement, youngs_modulus_mpa, poisson_ratio
    )
    law = GrowthLaw(
        crack_growth_constant(family, youngs_modulus_mpa),
        CRACK_GROWTH_EXPONENT,
        CRACK_GROWTH_THRESHOLDS[family],
    )
    lives: list[PinLife] = []
    for tag in tags:
        among = np.zeros(len(linear.nodes), dtype=bool)
        among[list(face_node_indices_3d(linear, [tag]))] = True
        try:
            hot = whole.most_stressed(among)
        except ValueError:  # nothing pulls this face open
            continue
        small = SmallCrack.of(whole, FlatCrack(hot.at_mm, hot.normal, FLAW_MM))
        radii, intensity = [FLAW_MM], [small.at(FLAW_MM)[0]]
        for radius in np.geomspace(FLAW_MM, math.sqrt(small.section_mm2), _RADII)[1:]:
            k, area = small.at(float(radius))
            if area > _ENDS_AT * small.section_mm2 or not math.isfinite(k):
                break
            radii.append(float(radius))
            intensity.append(k)
        lives.append(
            PinLife(
                face_tag=tag,
                xyz_mm=hot.at_mm,
                normal=hot.normal,
                stress_mpa=hot.stress_mpa,
                on_pin_mpa=float(np.max(on_pin)),
                radii_mm=np.asarray(radii),
                intensity=np.asarray(intensity),
                law=law,
                load_ratio=load_ratio,
            )
        )
    return min(lives, key=lambda p: (p.cycles(), -p.stress_mpa), default=None)


__all__ = ("FLAW_MM", "PinLife", "pin_hole_life")
