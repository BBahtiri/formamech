"""How high the stress of a part may be for the number of load cycles it has to take."""

from __future__ import annotations

import math
from typing import Any

import pytest

from piginot.certify.load_cycles import (
    MOST_COUNTED,
    LoadCycles,
    after_cycles,
    in_cycles,
)

S355 = "Structural steel S355"
#: Numbers of a datasheet, with an endurance limit.
GIVEN: dict[str, Any] = {
    "ultimate_tensile_mpa": 500.0,
    "fatigue_strength_coeff_mpa": 800.0,
    "fatigue_strength_exp": -0.1,
    "endurance_limit_mpa": 150.0,
}


def test_the_bearable_stress_is_basquin_with_goodmans_mean() -> None:
    turned = LoadCycles.of(
        {
            "planned_cycles": 1.0e6,
            "load_ratio": -1.0,
            **GIVEN,
            "endurance_limit_mpa": 0,
        },
        "any",
    )
    assert turned.bearable_mpa == pytest.approx(800.0 * (2.0e6) ** -0.1)
    # A load that comes and goes has a mean of half the peak: 1/peak = 1/2 (1/a + 1/Rm).
    swelling = LoadCycles.of(
        {"planned_cycles": 1.0e6, **GIVEN, "endurance_limit_mpa": 0}, "any"
    )
    amplitude = 800.0 * (2.0e6) ** -0.1
    assert swelling.bearable_mpa == pytest.approx(2.0 / (1.0 / amplitude + 1.0 / 500.0))


@pytest.mark.parametrize("ratio", [-1.0, -0.3, 0.0, 0.5])
@pytest.mark.parametrize("planned", [1.0e3, 1.0e5, 2.0e6])
def test_the_bearable_stress_is_the_one_that_lasts_the_planned_cycles(
    ratio: float, planned: float
) -> None:
    cycles = LoadCycles.of({"planned_cycles": planned, "load_ratio": ratio}, S355)
    assert cycles.until_a_crack(cycles.bearable_mpa) == pytest.approx(planned, rel=1e-6)
    assert cycles.until_a_crack(0.9 * cycles.bearable_mpa) > planned


def test_nothing_lasts_at_the_tensile_strength_and_nothing_wears_below_the_limit() -> (
    None
):
    cycles = LoadCycles.of(
        {"planned_cycles": 1.0e9, "load_ratio": -1.0, **GIVEN}, "any"
    )
    assert cycles.bearable_mpa == pytest.approx(150.0)
    assert math.isinf(cycles.until_a_crack(149.0))
    assert cycles.until_a_crack(500.0) == 0.0
    # The S-N curve of few cycles lies above the tensile strength, and no part does.
    few = LoadCycles.of({"planned_cycles": 1.0, "load_ratio": 0.9}, S355)
    assert few.bearable_mpa <= few.curve.ultimate_tensile_mpa


def test_a_saved_brief_brings_its_curve_and_a_new_material_another_one() -> None:
    first = LoadCycles.of({"planned_cycles": 5.0e5, "load_ratio": -1.0}, S355)
    again = LoadCycles.of(first.document(), "a name that no preset has")
    assert again.document() == first.document()
    # Only what was stated goes into the next brief.
    assert first.as_stated() == {"planned_cycles": 5.0e5, "load_ratio": -1.0}
    soft = LoadCycles.of(first.as_stated(), "Aluminium 6061-T6")
    assert soft.bearable_mpa < first.bearable_mpa
    measured = LoadCycles.of({"planned_cycles": 5.0e5, **GIVEN}, "any")
    assert LoadCycles.of(measured.as_stated(), "any").document() == measured.document()


@pytest.mark.parametrize(
    ("stated", "why"),
    [
        ({}, "planned_cycles"),
        ({"planned_cycles": 0.5}, "from 1 to 1,000 billion"),
        ({"planned_cycles": 2.0e12}, "from 1 to 1,000 billion"),
        ({"planned_cycles": math.nan}, "from 1 to 1,000 billion"),
        ({"planned_cycles": 1.0e5, "load_ratio": 1.0}, "load_ratio"),
    ],
)
def test_what_makes_no_sense_is_refused(stated: dict[str, Any], why: str) -> None:
    with pytest.raises(ValueError, match=why):
        LoadCycles.of(stated, S355)


def test_no_curve_is_read_beyond_what_it_can_say() -> None:
    """Aluminium has no endurance limit, so a small stress gave a number without sense."""
    soft = LoadCycles.of({"planned_cycles": 1.0e6}, "Aluminium 6061-T6")
    assert soft.curve.endurance_limit_mpa == 0.0
    assert soft.until_a_crack(1.0) == soft.until_a_crack(1.0e-9) == MOST_COUNTED
    assert after_cycles(MOST_COUNTED) == "after more than 1,000 billion load cycles"
    assert after_cycles(4.1e6) == "after about 4.1 million load cycles"


def test_a_material_without_fatigue_data_asks_for_it() -> None:
    with pytest.raises(ValueError, match="no fatigue data for the material"):
        LoadCycles.of({"planned_cycles": 1.0e5}, "my own resin")


@pytest.mark.parametrize(
    ("count", "says"),
    [
        (0.2, "less than one"),
        (7.0, "7"),
        (12_345.0, "12,000"),
        (1.25e6, "1.2 million"),
        (4.2e22, "more than 1,000 billion"),
        (math.inf, "any number of"),
    ],
)
def test_cycles_are_said_as_people_say_them(count: float, says: str) -> None:
    assert in_cycles(count) == says


def test_a_stated_number_of_cycles_keeps_its_digits() -> None:
    assert in_cycles(1.25e6, digits=4) == "1.25 million"
    assert in_cycles(12_500_000.0, digits=4) == "12.5 million"
