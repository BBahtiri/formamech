"""How load cycles wear out the toughness, and how fast a crack grows by a measured law."""

from __future__ import annotations

import math

import numpy as np
import pytest

from piginot.certify.material_presets import (
    CRACK_GROWTH_EXPONENT,
    CRACK_GROWTH_THRESHOLDS,
    crack_growth_constant,
)
from piginot.stateful.crack_fatigue import (
    FatigueLaw,
    GrowthLaw,
    fatigue_from_sn_curve,
)
from piginot.stateful.crack_models import CrackLaw, CrackModel

STEEL = CrackLaw(210_000.0, 0.3, 20.0, 1.0, CrackModel.AT1)


def test_an_even_bar_fails_where_the_sn_curve_says() -> None:
    law = fatigue_from_sn_curve(
        STEEL, strength_coeff_mpa=900.0, strength_exponent=-0.09, load_ratio=-1.0
    )
    assert law.exponent == pytest.approx(0.5 * (1.0 / 0.09 - 1.0))
    at = 900.0 * (2.0e5) ** -0.09
    assert law.cycles_of_bar(at, STEEL) == pytest.approx(1.0e5, rel=1.0e-9)
    # A decade to each side the curve is within a few per cent of the stress.
    for cycles in (1.0e4, 1.0e6):
        stress = 900.0 * (2.0 * cycles) ** -0.09
        off = (law.cycles_of_bar(stress, STEEL) / cycles) ** 0.09
        assert off == pytest.approx(1.0, abs=0.04)
    assert law.cycles_of_bar(1.01 * STEEL.strength_mpa, STEEL) == 0.0


def test_the_bar_fails_when_its_toughness_no_longer_holds_the_stress() -> None:
    law = FatigueLaw(exponent=2.0, capacity=50.0, load_ratio=-1.0)
    stress = 0.6 * STEEL.strength_mpa
    opening = np.asarray([0.5 * stress**2 / STEEL.youngs_modulus_mpa])
    wear = law.cycles_of_bar(stress, STEEL) * law.wear_per_cycle(opening, STEEL)
    left, _ = law.toughness_left(wear)
    # The strength goes with the square root of the toughness.
    assert STEEL.strength_mpa * math.sqrt(left[0]) == pytest.approx(stress)


def test_the_slope_of_the_toughness_left_is_its_derivative() -> None:
    law = FatigueLaw(exponent=1.5, capacity=30.0)
    wear = np.asarray([0.0, 3.0, 40.0, 900.0])
    h = 1.0e-5
    there = law.toughness_left(wear + h)[0] - law.toughness_left(wear - h)[0]
    assert law.toughness_left(wear)[1][1:] == pytest.approx(there[1:] / 2 / h, rel=1e-6)
    assert law.toughness_left(np.asarray([-1.0]))[0] == pytest.approx(1.0)


def test_a_mean_load_and_an_endurance_limit() -> None:
    around = FatigueLaw(exponent=3.0, capacity=10.0, load_ratio=-1.0)
    away = around.at_load_ratio(0.0)
    # Smith, Watson and Topper: sigma_max sigma_a stays the same, so R = 0 counts like a
    # load that turns around at 1 / sqrt(2) of the stress.
    opening = np.asarray([1.0e-3])
    assert away.wear_per_cycle(opening, STEEL) == pytest.approx(
        around.wear_per_cycle(0.5 * opening, STEEL)
    )
    limit = FatigueLaw(3.0, 10.0, load_ratio=-1.0, endurance_mpa=200.0)
    below, above = (0.5 * s**2 / STEEL.youngs_modulus_mpa for s in (199.0, 201.0))
    wear = limit.wear_per_cycle(np.asarray([below, above]), STEEL)
    assert wear[0] == 0.0 and wear[1] > 0.0
    assert math.isinf(limit.cycles_of_bar(199.0, STEEL))


@pytest.mark.parametrize(
    ("change", "said"),
    [
        ({"exponent": 0.0}, "exponent"),
        ({"capacity": math.inf}, "capacity"),
        ({"load_ratio": 1.0}, "load_ratio"),
        ({"endurance_mpa": -1.0}, "endurance_mpa"),
        ({"mean_exponent": 2.0}, "mean_exponent"),
    ],
)
def test_numbers_that_make_no_law(change: dict[str, float], said: str) -> None:
    with pytest.raises(ValueError, match=said):
        FatigueLaw(**{"exponent": 2.0, "capacity": 10.0, **change})


@pytest.mark.parametrize(
    ("coefficient", "exponent", "said"),
    [
        (900.0, 0.09, "between -1 and 0"),
        (-1.0, -0.09, "coefficient"),
        (1.0e5, -0.09, "check the curve"),
    ],
)
def test_sn_curves_that_do_not_fit(
    coefficient: float, exponent: float, said: str
) -> None:
    with pytest.raises(ValueError, match=said):
        fatigue_from_sn_curve(
            STEEL, strength_coeff_mpa=coefficient, strength_exponent=exponent
        )


def test_growth_by_paris_with_threshold_and_load_ratio() -> None:
    law = GrowthLaw(1.0e-8, 3.0, threshold=5.0)
    at = law.growth_mm(np.asarray([4.9, 5.1, 20.0]), 0.0)
    assert at[0] == 0.0
    assert at[1:] == pytest.approx(1.0e-8 * np.asarray([5.1, 20.0]) ** 3)
    # The part of a cycle that pushes the crack shut does nothing.
    assert law.growth_mm(np.asarray([20.0]), -1.0) == pytest.approx(at[2:])
    # Walker: Delta K / (1 - R)^(1 - gamma) counts.
    half = law.growth_mm(np.asarray([20.0]), 0.5)
    assert half == pytest.approx(1.0e-8 * (10.0 / 0.5**0.5) ** 3)
    assert law.growth_mm(np.asarray([9.9]), 0.5)[0] == 0.0
    # An upper bound at any load ratio takes the swing of the load as it is.
    bound = GrowthLaw(1.0e-8, 3.0, walker=1.0)
    assert bound.growth_mm(np.asarray([20.0]), 0.5) == pytest.approx(1.0e-8 * 10.0**3)


@pytest.mark.parametrize(
    ("change", "said"),
    [
        ({"constant": 0.0}, "constant"),
        ({"exponent": math.nan}, "exponent"),
        ({"threshold": -1.0}, "threshold"),
        ({"test_load_ratio": 1.0}, "test_load_ratio"),
    ],
)
def test_numbers_that_make_no_growth_law(change: dict[str, float], said: str) -> None:
    with pytest.raises(ValueError, match=said):
        GrowthLaw(**{"constant": 1.0e-8, "exponent": 3.0, **change})


def test_the_upper_bound_for_metals() -> None:
    # BS 7910: ln A = -28.28 for Delta K in N mm^-3/2.
    steel = crack_growth_constant("steel", 210_000.0)
    assert math.log(steel / 1000.0**1.5) == pytest.approx(-28.28, abs=0.01)
    # At the same strain around the crack tip the growth is the same.
    aluminium = crack_growth_constant("aluminium", 69_000.0)
    assert aluminium == pytest.approx(steel * 3.0**3)
    assert CRACK_GROWTH_EXPONENT == 3.0
    assert set(CRACK_GROWTH_THRESHOLDS) == {"steel", "aluminium", "titanium"}
    with pytest.raises(ValueError, match="wood"):
        crack_growth_constant("wood", 10_000.0)
