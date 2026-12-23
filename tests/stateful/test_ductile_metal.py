"""The flow stress and the work until it tears that follow from a metal's datasheet."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from piginot.certify.material_presets import (
    FATIGUE_PRESETS,
    MATERIAL_PRESETS,
    TENSILE_TEST_PRESETS,
)
from piginot.stateful.ductile_metal import DuctileMetal, MetalDatasheet
from piginot.stateful.j2_advanced import FiniteStrainJ2Config
from piginot.stateful.tensile_test import (
    critical_work,
    ductile_metal,
    eighth_of_round_bar,
    pull_round_bar,
)

STEEL = MetalDatasheet(210_000.0, 0.3, 355.0, 470.0, elongation_at_break=0.20)


def _flow(law: FiniteStrainJ2Config, strain: np.ndarray) -> np.ndarray:
    rise = law.voce_saturation_mpa * -np.expm1(-law.voce_rate * strain)
    return law.yield_stress_mpa + law.linear_hardening_mpa * strain + rise


@pytest.mark.parametrize("preset", TENSILE_TEST_PRESETS)
def test_an_even_bar_carries_the_tensile_strength_of_the_datasheet(preset: str) -> None:
    metal = MATERIAL_PRESETS[preset]
    strength = FATIGUE_PRESETS[preset]["ultimate_tensile_mpa"]
    sheet = MetalDatasheet(
        metal["youngs_modulus_mpa"],
        metal["poisson_ratio"],
        metal["allowable_von_mises_mpa"],
        strength,
        **TENSILE_TEST_PRESETS[preset],
    )
    strain = np.linspace(0.0, 0.5, 5_001)
    over_the_start = _flow(sheet.hardening(), strain) * np.exp(-strain)
    assert over_the_start[0] == metal["allowable_von_mises_mpa"]
    assert np.max(over_the_start) == pytest.approx(strength, rel=1.0e-5)
    at = math.expm1(strain[np.argmax(over_the_start)])
    assert at == pytest.approx(sheet.even_strain, abs=2.0e-4)


def test_what_a_datasheet_leaves_out_is_taken_as_usual() -> None:
    assert STEEL.even_strain == pytest.approx(0.7 * 0.20)
    assert STEEL.broken_section == pytest.approx(0.60)
    longer = MetalDatasheet(210_000.0, 0.3, 355.0, 470.0, elongation_at_break=0.26)
    assert longer.even_strain == pytest.approx(0.6 * (1.0 - 355.0 / 470.0))
    stretchy = MetalDatasheet(200_000.0, 0.3, 170.0, 485.0, elongation_at_break=0.40)
    assert stretchy.broken_section == 0.70
    short = MetalDatasheet(72_000.0, 0.33, 503.0, 572.0, elongation_at_break=0.05)
    assert short.even_strain == pytest.approx(0.035)
    given = MetalDatasheet(
        210_000.0, 0.3, 355.0, 470.0, 0.2, reduction_of_area=0.5, uniform_elongation=0.1
    )
    assert (given.broken_section, given.even_strain) == (0.5, 0.1)


@pytest.mark.parametrize(
    ("changed", "said"),
    [
        ({"yield_stress_mpa": 480.0}, "larger than the yield stress"),
        ({"youngs_modulus_mpa": 0.0}, "youngs_modulus_mpa must be positive"),
        ({"tensile_strength_mpa": math.inf}, "must be finite"),
        ({"elongation_at_break": None}, "give the elongation at break or"),
        ({"elongation_at_break": -0.1}, "elongation_at_break must be positive"),
        ({"reduction_of_area": 1.0}, "must lie in"),
        ({"uniform_elongation": 0.0}, "uniform_elongation must be positive"),
    ],
)
def test_a_datasheet_that_can_not_be_is_refused(
    changed: dict[str, Any], said: str
) -> None:
    numbers: dict[str, Any] = {
        "youngs_modulus_mpa": 210_000.0,
        "poisson_ratio": 0.3,
        "yield_stress_mpa": 355.0,
        "tensile_strength_mpa": 470.0,
        "elongation_at_break": 0.2,
    }
    with pytest.raises(ValueError, match=said):
        MetalDatasheet(**{**numbers, **changed})


def test_a_metal_that_hardly_hardens_does_not_stretch_evenly_for_long() -> None:
    sheet = MetalDatasheet(210_000.0, 0.3, 465.0, 470.0, 0.3, uniform_elongation=0.15)
    with pytest.raises(ValueError, match="check the uniform elongation"):
        sheet.hardening()
    for yields in (100.0, 300.0, 465.0, 469.0, 469.99):
        usual = MetalDatasheet(210_000.0, 0.3, yields, 470.0, elongation_at_break=0.3)
        assert usual.hardening().yield_stress_mpa == yields


def test_work_counts_more_where_the_metal_is_pulled_on_all_sides() -> None:
    metal = DuctileMetal(STEEL.hardening(), 1_000.0, 2.0)
    weights = metal.weight(np.array([1.0 / 3.0, 1.0, 3.0, 50.0]))
    assert weights[0] == 1.0
    assert weights[1] == pytest.approx(math.exp(4.0 / 3.0))
    assert weights[2] == weights[3]
    with pytest.raises(ValueError, match="critical_work_mpa"):
        DuctileMetal(STEEL.hardening(), 0.0)
    with pytest.raises(ValueError, match="void_growth_exponent"):
        DuctileMetal(STEEL.hardening(), 1.0, 6.0)


def test_the_test_bar_is_round_and_has_its_planes_of_symmetry() -> None:
    mesh = eighth_of_round_bar(20.0, lambda z: np.full_like(z, 4.0), across=4, along=6)
    nodes = np.asarray(mesh.nodes)
    away = np.linalg.norm(nodes[:, :2], axis=1)
    assert away.max() == pytest.approx(4.0)
    corners = nodes[np.asarray(mesh.cells)]
    sides = corners[:, 1:] - corners[:, :1]
    volumes = np.linalg.det(sides) / 6.0
    assert np.all(volumes > 0.0)
    quarter = 0.25 * math.pi * 16.0 * 20.0
    assert volumes.sum() == pytest.approx(quarter, rel=0.03)


def test_the_simulated_test_bar_stretches_as_far_as_the_datasheet_says() -> None:
    metal = ductile_metal(STEEL)
    assert metal.critical_work_mpa == critical_work(STEEL)
    half = 25.0
    bars = pull_round_bar(
        eighth_of_round_bar(half, lambda z: np.asarray(5.0 * (0.99 + 0.01 * z / half))),
        metal,
        lambda bar: bar.work_mpa >= metal.critical_work_mpa,
        largest_step_mm=1.25,
    )
    # The rest of the bar stops stretching once it necks.
    longer = np.interp(
        metal.critical_work_mpa,
        [b.work_mpa for b in bars],
        [b.point.displacement_mm for b in bars],
    )
    assert longer / half == pytest.approx(0.20, abs=0.03)
    highest = max(4.0 * b.point.load_n for b in bars) / (math.pi * 4.95**2)
    assert highest == pytest.approx(470.0, rel=0.04)
    # Three times the elongation: more than half of the section is gone.
    assert 1.0 - (bars[-1].radius_mm / 5.0) ** 2 > 0.58


def test_a_metal_whose_bar_broke_in_a_thicker_neck_takes_less_work() -> None:
    thick = MetalDatasheet(210_000.0, 0.3, 355.0, 470.0, 0.2, reduction_of_area=0.3)
    assert critical_work(thick) < 0.6 * critical_work(STEEL)
    # Without any weight for being pulled on all sides, less work is counted.
    assert critical_work(STEEL, 0.0) < critical_work(STEEL)
