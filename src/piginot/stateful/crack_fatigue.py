r"""How load cycles wear out the toughness of a material, until a crack starts and grows.

Each cycle adds to a wear ``a`` at every point, and the more of it there is, the less energy
a crack costs there (Carrara et al., *Comput. Methods Appl. Mech. Eng.* 361, 2020; Seles et
al., *Theor. Appl. Fract. Mech.* 112, 2021):

.. math::

    G_c \to \Bigl(\frac{a_0}{a + a_0}\Bigr)^2 G_c, \qquad
    \Delta a = \Bigl(\frac{g(d)\,\psi^+_\text{max}}{\psi_c}\Bigr)^{n}
               \Bigl(\frac{1-R}{2}\Bigr)^{2\kappa n}

``psi+`` is the energy density that opens a crack at the highest load of the cycle, ``psi_c``
that at the strength, and ``R`` the lowest load over the highest. The two numbers of the
material, ``n`` and ``a_0``, follow from the usual test
(Golahmar, Niordson and Martinez-Paneda, arXiv 2612.32290): for an S-N curve
``sigma_a = C N^-b`` of smooth bars ``n = (1/b - 1)/2``, and ``a_0`` comes from one point of
it. A long crack then grows by ``da/dN ~ (Delta K)^{2n+1}`` in each cycle.

Where that growth itself was measured, as for most metals, :class:`GrowthLaw` takes it as it
is (Paris).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from piginot.stateful.crack_models import CrackLaw

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class FatigueLaw:
    """What a load cycle does to the toughness."""

    #: ``n``.
    exponent: float
    #: ``a_0``: the wear at which a quarter of the toughness is left.
    capacity: float
    #: Lowest load of a cycle over the highest.
    load_ratio: float = 0.0
    #: Highest stress in tension, beside an equal one in compression, that never wears.
    endurance_mpa: float = 0.0
    #: ``kappa``: how much the mean of a cycle counts. 0.5 is that of Smith, Watson, Topper.
    mean_exponent: float = 0.5

    def __post_init__(self) -> None:
        for name in ("exponent", "capacity"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"{name} must be finite and positive")
        if not -1.0 <= self.load_ratio < 1.0:
            raise ValueError("load_ratio must lie in [-1, 1)")
        if not (math.isfinite(self.endurance_mpa) and self.endurance_mpa >= 0.0):
            raise ValueError("endurance_mpa must be finite and not negative")
        if not 0.0 <= self.mean_exponent <= 1.0:
            raise ValueError("mean_exponent must lie in [0, 1]")

    @property
    def cycle_share(self) -> float:
        """What a cycle of this load ratio counts beside one that turns the load around."""
        return float(
            (0.5 * (1.0 - self.load_ratio))
            ** (2.0 * self.mean_exponent * self.exponent)
        )

    def wear_per_cycle(self, opening: FloatArray, law: CrackLaw) -> FloatArray:
        """``Delta a``, for the energy density that opens a crack at the highest load."""
        at_strength = 0.5 * law.strength_mpa**2 / law.youngs_modulus_mpa
        never = 0.5 * self.endurance_mpa**2 / law.youngs_modulus_mpa
        swing = (0.5 * (1.0 - self.load_ratio)) ** (2.0 * self.mean_exponent)
        wear = (np.maximum(opening, 0.0) / at_strength) ** self.exponent
        return np.asarray(
            np.where(opening * swing > never, wear * self.cycle_share, 0.0)
        )

    def toughness_left(self, wear: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Share of the toughness, and its slope by the wear."""
        root = self.capacity / (np.maximum(wear, 0.0) + self.capacity)
        return root**2, -2.0 * root**3 / self.capacity

    def cycles_of_bar(self, stress_mpa: float, law: CrackLaw) -> float:
        """Cycles that an even bar takes, at this highest stress of each."""
        share = stress_mpa / law.strength_mpa
        if share >= 1.0:
            return 0.0
        opening = np.asarray([0.5 * stress_mpa**2 / law.youngs_modulus_mpa])
        wear = float(self.wear_per_cycle(opening, law)[0])
        return self.capacity * (1.0 / share - 1.0) / wear if wear > 0.0 else math.inf

    def at_load_ratio(self, load_ratio: float) -> FatigueLaw:
        return replace(self, load_ratio=load_ratio)


def fatigue_from_sn_curve(
    law: CrackLaw,
    *,
    strength_coeff_mpa: float,
    strength_exponent: float,
    endurance_mpa: float = 0.0,
    load_ratio: float = 0.0,
    at_cycles: float = 1.0e5,
) -> FatigueLaw:
    """The law whose even bar fails as an S-N curve says, turned around in every cycle.

    ``sigma_a = strength_coeff_mpa (2 N)^strength_exponent`` (Basquin), with a negative
    exponent. The two agree exactly at ``at_cycles`` and to a few per cent of the stress
    around it. The curve bends down where the stress comes close to the strength.
    """
    if not (math.isfinite(strength_exponent) and -1.0 < strength_exponent < 0.0):
        raise ValueError("the exponent of an S-N curve lies between -1 and 0")
    if not (math.isfinite(strength_coeff_mpa) and strength_coeff_mpa > 0.0):
        raise ValueError("the coefficient of an S-N curve must be finite and positive")
    share = (
        strength_coeff_mpa * (2.0 * at_cycles) ** strength_exponent / law.strength_mpa
    )
    if share >= 1.0:
        raise ValueError(
            f"by this S-N curve the material takes {at_cycles:g} cycles at "
            f"{share * law.strength_mpa:.4g} MPa, which is above the "
            f"{law.strength_mpa:.4g} MPa at which it breaks at once: check the curve, the "
            "tensile strength and the fracture toughness"
        )
    exponent = 0.5 * (-1.0 / strength_exponent - 1.0)
    wear = at_cycles * share ** (2.0 * exponent)
    return FatigueLaw(
        exponent=exponent,
        capacity=wear * share / (1.0 - share),
        load_ratio=load_ratio,
        endurance_mpa=endurance_mpa,
    )


@dataclass(frozen=True, slots=True)
class GrowthLaw:
    """How fast a long crack grows: ``da/dN = C (Delta K)^m``, as handbooks have it."""

    #: ``C``: millimetres for each cycle, at a ``Delta K`` of 1 MPa sqrt(m).
    constant: float
    exponent: float
    #: Below this ``Delta K`` (MPa sqrt(m)) the crack does not grow.
    threshold: float = 0.0
    #: Lowest load over the highest in the test that it comes from.
    test_load_ratio: float = 0.0
    #: Walker's exponent for other load ratios.
    walker: float = 0.5

    def __post_init__(self) -> None:
        for name in ("constant", "exponent"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"{name} must be finite and positive")
        if not (math.isfinite(self.threshold) and self.threshold >= 0.0):
            raise ValueError("threshold must be finite and not negative")
        if not -1.0 <= self.test_load_ratio < 1.0:
            raise ValueError("test_load_ratio must lie in [-1, 1)")

    def growth_mm(self, k_max: FloatArray, load_ratio: float) -> FloatArray:
        """Growth in a cycle whose highest ``K`` is ``k_max`` (MPa sqrt(m)).

        Pressure closes a crack, so only the pulling part of a cycle counts (ASTM E647).
        """
        swing = 1.0 - max(load_ratio, 0.0)
        of_test = 1.0 - max(self.test_load_ratio, 0.0)
        by_walker = k_max * swing * (of_test / swing) ** (1.0 - self.walker)
        return np.asarray(
            np.where(
                k_max * swing > self.threshold,
                self.constant * by_walker**self.exponent,
                0.0,
            )
        )


__all__ = ("FatigueLaw", "GrowthLaw", "fatigue_from_sn_curve")
