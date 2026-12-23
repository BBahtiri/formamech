"""The map of how warm a part gets: what it says, and when it may be trusted."""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import numpy as np
import pytest

from piginot.serving.self_heating_map_3d import (
    HEATING_QUANTITIES,
    MAP_FILE,
    HeatingRange,
    HeatingRun,
    SelfHeatingMap3D,
)

WITHIN = HeatingRange(0.01, 0.1, 0.1, 10.0)
CAPACITY = np.full(6, 0.5)
TAU_S = 0.5


def _run(strain: float, frequency: float) -> HeatingRun:
    """A block that warms evenly but for its ends, and loses heat while it is slow."""
    x = 2.0 * math.pi * frequency * TAU_S
    dissipated = 9.0e4 * strain**2 * (1.0 + 2.0 * strain) * x / (1.0 + x * x)
    lost = 0.4 / (1.0 + frequency)
    shape = np.array([0.5, 1.0, 1.2, 1.3, 1.1, 0.9])
    held = 1.0e-3 * dissipated * (1.0 - lost)
    rise = shape * held / float(CAPACITY @ shape)
    return HeatingRun(
        {
            "peak_temperature_rise_k": float(rise.max()),
            "total_dissipation_mj": dissipated,
            "adiabatic_rise_per_cycle_k_max": 0.6 * float(rise.max()),
        },
        lost,
        rise,
    )


def _places(n: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).random((n, 2))


@pytest.fixture(scope="module")
def heating() -> SelfHeatingMap3D:
    corners = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    places = np.concatenate((corners, _places(16, 1)))
    learned = SelfHeatingMap3D.learn(
        "mesh",
        {"cycles": 2},
        WITHIN,
        places,
        [_run(*WITHIN.load_at(p)) for p in places],
        heat_fraction=1.0,
        node_capacity_j_per_k=CAPACITY,
    )
    loads = [WITHIN.load_at(p) for p in _places(29, 2)]
    tested, gaps = learned.tested([(*load, _run(*load)) for load in loads])
    assert len(gaps) == 29
    assert tested.test_runs == 29
    assert tested.widest == max(g[k] for g in gaps for k in HEATING_QUANTITIES)
    return tested


def test_it_finds_runs_it_has_not_seen(heating: SelfHeatingMap3D) -> None:
    assert heating.widest < 0.02
    covered = []
    for place in _places(100, 3):
        load = WITHIN.load_at(place)
        said, true = heating.predict(*load), _run(*load)
        assert said.nodal_rise_k == pytest.approx(true.nodal_rise_k, rel=0.05)
        covered.append(
            abs(true.quantities["peak_temperature_rise_k"] / said_peak(said) - 1.0)
            <= heating.quantities["peak_temperature_rise_k"]
        )
    assert np.mean(covered) >= 0.9


def said_peak(run: HeatingRun) -> float:
    return run.quantities["peak_temperature_rise_k"]


def test_a_load_of_the_range_is_answered(heating: SelfHeatingMap3D) -> None:
    said = heating.answer("mesh", 0.05, 1.0, tolerance=0.05)
    assert said.trusted
    assert said.doubts == ()
    assert [c.name for c in said.checks] == [
        "same_part",
        "range",
        "balance",
        "tolerance",
    ]


@pytest.mark.parametrize(
    ("strain", "frequency", "what"),
    [
        (0.2, 1.0, "the peak strain is outside"),
        (0.05, 30.0, "the frequency is outside"),
        (0.2, 30.0, "the peak strain and the frequency are outside"),
    ],
)
def test_a_load_past_the_range_is_not(
    heating: SelfHeatingMap3D, strain: float, frequency: float, what: str
) -> None:
    said = heating.answer("mesh", strain, frequency, tolerance=0.05)
    assert not said.trusted
    assert said.run is None
    assert what in said.doubts[0]


def test_the_ends_of_the_range_belong_to_it(heating: SelfHeatingMap3D) -> None:
    assert heating.answer("mesh", 0.1, 10.0, tolerance=0.05).run is not None
    assert WITHIN.load_at(np.array([1.0, 0.0])) == pytest.approx((0.1, 0.1))


def test_another_mesh_is_another_part(heating: SelfHeatingMap3D) -> None:
    said = heating.answer("other", 0.05, 1.0, tolerance=0.05)
    assert said.run is None
    assert said.doubts == ("the mesh of the part has changed since the map",)


def test_heat_that_does_not_add_up_is_noticed(heating: SelfHeatingMap3D) -> None:
    warmer = dataclasses.replace(
        heating, node_capacity_j_per_k=1.2 * heating.node_capacity_j_per_k
    )
    said = warmer.answer("mesh", 0.05, 1.0, tolerance=0.05)
    assert said.run is not None
    assert not said.trusted
    assert "further from adding up" in said.doubts[0]


def test_a_band_wider_than_asked_for(heating: SelfHeatingMap3D) -> None:
    said = heating.answer("mesh", 0.05, 1.0, tolerance=1.0e-9)
    assert not said.trusted
    assert "is wider than the ±1e-09 asked for" in said.doubts[0]


def test_the_largest_strain_that_stays_cool(heating: SelfHeatingMap3D) -> None:
    allowed = said_peak(heating.predict(0.05, 1.0))
    band = heating.quantities["peak_temperature_rise_k"]
    strain = heating.largest_strain(1.0, allowed)
    assert strain is not None
    assert strain < 0.05
    assert said_peak(heating.predict(strain, 1.0)) * (1.0 + band) == pytest.approx(
        allowed, rel=1.0e-3
    )
    assert heating.largest_strain(1.0, 1.0e-9) is None
    assert heating.largest_strain(1.0, 1.0e9) == WITHIN.strain_to


def test_the_grid_covers_the_range(heating: SelfHeatingMap3D) -> None:
    grid = heating.grid(3, 7)
    assert grid["peak_strain"] == pytest.approx([0.01, math.sqrt(0.001), 0.1])
    assert grid["frequency_hz"][-1] == pytest.approx(10.0)
    rise = np.array(grid["peak_temperature_rise_k"])
    assert rise.shape == (3, 7)
    assert np.all(np.diff(rise, axis=0) > 0.0)


def test_it_is_kept_and_a_change_is_noticed(
    heating: SelfHeatingMap3D, tmp_path: Path
) -> None:
    assert SelfHeatingMap3D.load(tmp_path) is None
    heating.save(tmp_path)
    kept = SelfHeatingMap3D.load(tmp_path)
    assert kept is not None
    assert kept.sha256 == heating.sha256
    assert np.array_equal(
        kept.predict(0.03, 2.0).nodal_rise_k, heating.predict(0.03, 2.0).nodal_rise_k
    )
    about = tmp_path / MAP_FILE
    doc = json.loads(about.read_text())
    doc["quantities"]["peak_temperature_rise_k"] *= 0.5
    about.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="hash"):
        SelfHeatingMap3D.load(tmp_path)
    about.write_text(json.dumps({**doc, "schema": "other"}))
    with pytest.raises(ValueError, match="no heating map of this version"):
        SelfHeatingMap3D.load(tmp_path)


@pytest.mark.parametrize(
    "ends", [(0.0, 0.1, 1.0, 2.0), (0.1, 0.1, 1.0, 2.0), (0.01, 0.1, 3.0, 2.0)]
)
def test_a_range_goes_up(ends: tuple[float, float, float, float]) -> None:
    with pytest.raises(ValueError, match="to a larger one"):
        HeatingRange(*ends)


def test_the_share_of_the_part_is_a_share(heating: SelfHeatingMap3D) -> None:
    with pytest.raises(ValueError, match="share_of_part"):
        heating.tested([], share_of_part=0.2)
