"""Which radius a sharp inner corner needs to carry its load.

In a perfectly sharp inner corner the stress of a model rises without end as the mesh gets
finer: by ``2**a`` for every halving of the elements, with ``a`` from the angle of the
material (Williams, *J. Appl. Mech.* 19, 1952). A corner with a radius has a highest stress,
and that grows with the same power as the radius gets smaller. So the radius at which the
stress is just allowed follows from the stress on one mesh:

``radius = share * element_size * (stress / allowed) ** (1 / a)``

:data:`_SHARES` is measured: brackets of 210 to 300 degrees, with radii of 0.25 to 2 mm on
walls of 6 mm, were solved until their peak held, and compared with the sharp ones on four
meshes each. The table has about the largest share for each angle, and :data:`_MARGIN` comes
on top. The named radius was then 1.2 to 1.8 times the one that really gave the stress
(``scripts/verify_corner_radius.py``), so it errs on the safe side.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Final

#: Angle of the material (degrees) and radius over element size at the same stress.
_SHARES: Final = (
    (210.0, 1.65),
    (225.0, 1.1),
    (240.0, 0.95),
    (270.0, 0.75),
    (300.0, 0.7),
)
#: On top of the largest share that was measured.
_MARGIN: Final = 1.25
#: Inner corners that a drawing calls sharp still have a radius: ISO 13715 has 0.05 mm there.
SMALLEST_REAL_RADIUS_MM: Final = 0.05


@lru_cache(maxsize=256)
def corner_exponent(angle_deg: float) -> float:
    """The ``a`` with which the stress goes as ``distance ** -a`` in a sharp corner.

    ``angle_deg`` is the angle that the material fills, more than 180 and up to 360.
    """
    if not 180.0 < angle_deg <= 360.0:
        raise ValueError("an inner corner fills more than 180 and up to 360 degrees")
    angle = math.radians(angle_deg)
    low, high = 0.5, 1.0 - 1.0e-9
    # sin(x * angle) + x * sin(angle) = 0 has one root from 1/2 (a crack) to 1 (no corner).
    for _ in range(60):
        middle = 0.5 * (low + high)
        if math.sin(middle * angle) + middle * math.sin(angle) > 0.0:
            low = middle
        else:
            high = middle
    return 1.0 - 0.5 * (low + high)


def radius_needed_mm(
    *,
    angle_deg: float,
    stress_mpa: float,
    element_size_mm: float,
    allowed_mpa: float,
) -> float:
    """The radius with which a corner drawn sharp keeps to the allowed stress, about.

    ``stress_mpa`` is the highest von Mises stress in the sharp corner on a mesh whose
    elements there have edges of up to ``element_size_mm``.
    """
    if not (allowed_mpa > 0.0 and element_size_mm > 0.0 and stress_mpa >= 0.0):
        raise ValueError("stress, element size and allowed stress must be positive")
    over = stress_mpa / allowed_mpa
    share = _SHARES[-1][1]
    if angle_deg <= _SHARES[0][0]:
        share = _SHARES[0][1]
    for (a, at_a), (b, at_b) in zip(_SHARES, _SHARES[1:], strict=False):
        if a <= angle_deg <= b:
            share = at_a + (at_b - at_a) * (angle_deg - a) / (b - a)
    return float(
        _MARGIN * share * element_size_mm * over ** (1.0 / corner_exponent(angle_deg))
    )


__all__ = ("SMALLEST_REAL_RADIUS_MM", "corner_exponent", "radius_needed_mm")
