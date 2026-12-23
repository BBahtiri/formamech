"""What each crack model does to the stiffness, checked against derivatives and formulas."""

from __future__ import annotations

import math

import numpy as np
import pytest

from piginot.stateful.crack_models import (
    BrittleMaterial,
    CrackLaw,
    CrackModel,
    Softening,
    TensionSplit,
    toughness_from_stress_intensity,
)

E, NU, GC, FT = 30_000.0, 0.2, 0.12, 3.0


def _law(
    model: CrackModel = CrackModel.COHESIVE,
    softening: Softening = Softening.CONCRETE,
    split: TensionSplit = TensionSplit.SPECTRAL,
    length: float = 20.0,
) -> CrackLaw:
    return CrackLaw(
        E,
        NU,
        GC,
        length,
        model,
        tensile_strength_mpa=FT if model is CrackModel.COHESIVE else None,
        softening=softening,
        split=split,
    )


EVERY_LAW = [_law(CrackModel.AT1), _law(CrackModel.AT2)] + [
    _law(softening=s) for s in Softening
]


@pytest.mark.parametrize("law", EVERY_LAW, ids=lambda x: f"{x.model}-{x.softening}")
def test_functions_of_the_damage_and_their_derivatives(law: CrackLaw) -> None:
    d = np.linspace(0.01, 0.98, 60)
    step = 1.0e-5
    for function in (law.degradation, law.surface):
        value, first, second = function(d)
        above, below = function(d + step), function(d - step)
        np.testing.assert_allclose(
            first, (above[0] - below[0]) / (2 * step), rtol=1.0e-5, atol=1.0e-5
        )
        np.testing.assert_allclose(
            second, (above[1] - below[1]) / (2 * step), rtol=1.0e-5, atol=1.0e-4
        )
        assert np.all(np.isfinite(value))
    ends = np.asarray([0.0, 1.0])
    np.testing.assert_allclose(law.surface(ends)[0], ends, atol=1.0e-15)
    np.testing.assert_allclose(law.degradation(ends)[0], [1.0, 0.0], atol=2.0e-7)
    assert np.all(np.diff(law.degradation(d)[0]) < 0.0)


@pytest.mark.parametrize("law", EVERY_LAW, ids=lambda x: f"{x.model}-{x.softening}")
def test_an_even_bar_breaks_at_the_strength_that_is_stated(law: CrackLaw) -> None:
    d = np.linspace(1.0e-6, 0.9, 20_000)
    left, slope, _ = law.degradation(d)
    # Strain at which each damage is in balance, and the stress that goes with it.
    opening = -law.surface_density * law.surface(d)[1] / slope
    stress = left * np.sqrt(2.0 * E * opening)
    assert np.max(stress) == pytest.approx(law.strength_mpa, rel=1.0e-4)


@pytest.mark.parametrize("split", list(TensionSplit))
def test_stress_and_tangent_are_derivatives_of_the_energy(split: TensionSplit) -> None:
    law = _law(split=split)
    rng = np.random.default_rng(3)
    strain = rng.normal(size=(40, 3, 3)) * 1.0e-4
    strain = 0.5 * (strain + strain.swapaxes(1, 2))
    strain[0] = np.diag([1.0e-4, 1.0e-4, -2.0e-4])  # two equal principal strains
    strain[1] = 1.0e-4 * np.eye(3)
    left = rng.uniform(0.0, 1.0, size=len(strain))
    left[2:5] = 1.0
    stress, tangent = law.stress_and_tangent(strain, left)
    np.testing.assert_allclose(stress, law.stress(strain, left), atol=1.0e-12)
    way = rng.normal(size=(3, 3))
    way = 0.5 * (way + way.T)
    step = 1.0e-9
    energies = [law.elastic_energy(strain + s * step * way, left) for s in (1, -1)]
    np.testing.assert_allclose(
        np.einsum("nij,ij->n", stress, way),
        (energies[0] - energies[1]) / (2 * step),
        rtol=1.0e-5,
        atol=1.0e-5,
    )
    stresses = [law.stress(strain + s * step * way, left) for s in (1, -1)]
    np.testing.assert_allclose(
        np.einsum("nijkl,kl->nij", tangent, way)[2:],
        ((stresses[0] - stresses[1]) / (2 * step))[2:],
        rtol=1.0e-4,
        atol=2.0,
    )
    np.testing.assert_allclose(tangent, tangent.transpose(0, 3, 4, 1, 2), atol=1.0e-8)


@pytest.mark.parametrize("split", list(TensionSplit))
def test_pressure_from_all_sides_opens_no_crack(split: TensionSplit) -> None:
    law = _law(split=split)
    squeezed = -1.0e-3 * np.eye(3)[None]
    broken = np.asarray([1.0e-7])
    assert law.opening_energy(squeezed)[0] == pytest.approx(0.0, abs=1.0e-18)
    np.testing.assert_allclose(
        law.stress(squeezed, broken), law.stress(squeezed, np.ones(1)), rtol=1.0e-12
    )


def test_a_hundredth_of_the_stiffness_is_left_where_a_crack_is_open() -> None:
    assert _law(CrackModel.AT2).open_damage == pytest.approx(0.9, abs=1.0e-4)
    for law in EVERY_LAW:
        left = law.degradation(np.asarray([law.open_damage]))[0][0]
        assert left == pytest.approx(0.01, rel=1.0e-6)
    assert _law().open_damage < 0.9


@pytest.mark.parametrize("model", list(CrackModel))
def test_the_fitting_length_gives_the_strength_of_the_material(
    model: CrackModel,
) -> None:
    material = BrittleMaterial(E, NU, GC, FT, model=model)
    length = material.fitting_length_mm
    assert length is not None
    assert material.law(length).strength_mpa == pytest.approx(FT, rel=1.0e-12)
    assert material.characteristic_length_mm == pytest.approx(E * GC / FT**2)
    assert BrittleMaterial(E, NU, GC, model=model).fitting_length_mm is None


def test_a_law_says_what_it_can_not_take() -> None:
    with pytest.raises(ValueError, match="at most"):
        _law(length=1.0e4)
    with pytest.raises(ValueError, match="needs a positive tensile_strength_mpa"):
        CrackLaw(E, NU, GC, 1.0, CrackModel.COHESIVE)
    with pytest.raises(ValueError, match="follows from length_scale_mm"):
        CrackLaw(E, NU, GC, 1.0, CrackModel.AT1, tensile_strength_mpa=3.0)
    with pytest.raises(ValueError, match="toughness_n_per_mm"):
        CrackLaw(E, NU, 0.0, 1.0)
    with pytest.raises(ValueError, match="poisson_ratio"):
        CrackLaw(E, 0.5, GC, 1.0)
    with pytest.raises(ValueError, match="residual_stiffness"):
        CrackLaw(E, NU, GC, 1.0, residual_stiffness=0.0)


def test_energy_of_a_crack_from_the_value_on_a_datasheet() -> None:
    # 1 MPa sqrt(m) on 70 GPa glass, plane strain: 13.6 J/m^2.
    energy = toughness_from_stress_intensity(1.0, 70_000.0, 0.22)
    assert energy == pytest.approx((1.0 - 0.22**2) / 70.0)
    with pytest.raises(ValueError, match="K_Ic"):
        toughness_from_stress_intensity(math.nan, 70_000.0, 0.22)


def test_the_document_names_the_strength_of_a_brittle_model() -> None:
    law = _law(CrackModel.AT2)
    document = law.document()
    assert document["strength_of_model_mpa"] == pytest.approx(law.strength_mpa)
    assert document["softening"] is None and document["tensile_strength_mpa"] is None
