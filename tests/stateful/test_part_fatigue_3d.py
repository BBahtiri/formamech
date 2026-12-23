"""How many load cycles a part takes: by hand where that is possible, and what is said."""

from __future__ import annotations

import math
import time
from dataclasses import replace

import numpy as np
import pytest

from piginot.fem.backend_3d import DirichletBC3D, TractionBC3D
from piginot.geometry.mesh3d import make_brick_tet4_mesh, make_brick_tet10_mesh
from piginot.stateful.crack_fatigue import GrowthLaw
from piginot.stateful.crack_mesh_3d import FlatCrack
from piginot.stateful.crack_models import BrittleMaterial
from piginot.stateful.fatigue_fracture import (
    FatigueMaterialSpec,
    evaluate_fatigue_life,
)
from piginot.stateful.part_fatigue_3d import LoadCycles, fatigue_part
from piginot.stateful.part_histories_3d import PartHistory

ALUMINIUM = BrittleMaterial(70_000.0, 0.33, 10.0)
K_IC = math.sqrt(70_000.0 * 10.0 / (1.0 - 0.33**2) / 1000.0)
CURVE = FatigueMaterialSpec(
    name="aluminium",
    ultimate_tensile_mpa=310.0,
    fatigue_strength_coeff_mpa=518.0,
    fatigue_strength_exp=-0.095,
    youngs_modulus_mpa=70_000.0,
    endurance_limit_mpa=0.0,
)
PARIS = GrowthLaw(1.0e-7, 3.0)

LENGTH, WIDTH, HEIGHT = 60.0, 10.0, 12.0
BEAM = make_brick_tet10_mesh(LENGTH, WIDTH, HEIGHT, 12, 2, 2)
CLAMPED = DirichletBC3D("held", ("x_min",), ("x", "y", "z"), (0.0, 0.0, 0.0))
#: 1 MPa of bending stress at the clamp.
DOWN = TractionBC3D(
    "push", ("x_max",), (0.0, 0.0, -(HEIGHT**2) * WIDTH / 6.0 / LENGTH / 120.0)
)


def _bend(cycles: LoadCycles, **how: object) -> PartHistory:
    how = {"growth": PARIS, "sn_curve": CURVE, "max_nodes": 3_000, **how}
    return fatigue_part(
        BEAM,
        ALUMINIUM,
        cycles,
        dirichlet_bcs=[CLAMPED],
        traction_bcs=[DOWN],
        **how,  # type: ignore[arg-type]
    )


@pytest.fixture(scope="module")
def bent() -> PartHistory:
    return _bend(LoadCycles(200.0))


def test_a_beam_lives_until_a_crack_starts_and_then_until_it_has_grown(
    bent: PartHistory,
) -> None:
    found = bent.findings
    assert bent.converged and not found["never_breaks"]
    x, _, z = found["crack_starts_at_mm"]
    assert 0.0 < x < 6.0 and z == HEIGHT  # beside the clamp, on the stretched side
    assert "z_max" in found["crack_starts_at_faces"]
    stress = found["stress_at_start_mpa"]
    assert stress == pytest.approx(200.0 * (1.0 - x / LENGTH), rel=0.05)
    by_curve = evaluate_fatigue_life([stress, 0.0], CURVE, repeating_block=True)
    until = found["cycles_until_crack"]
    assert until == pytest.approx(by_curve.blocks_to_failure)
    small, total = found["cycles_while_small"], found["cycles_to_break"]
    assert small > 0.0 and total == found["cycles_solved"]
    assert total >= (until + small) * (1.0 - 1.0e-12)
    # A half round crack of 1 mm in an even pull: K = 1.065 * 2 s sqrt(a / pi).
    root = 1.065 * 2.0 * math.sqrt(1.0 / math.pi / 1000.0)
    assert found["stress_intensity_at_start_mpa_sqrt_m"] == pytest.approx(
        stress * root, rel=0.1
    )
    assert 1.5 < found["crack_area_before_breaking_mm2"] < WIDTH * HEIGHT
    assert any("edge of a face that is held" in w for w in bent.warnings)


def test_its_curve_and_states_tell_the_same_story(bent: PartHistory) -> None:
    history = bent.result.document()["history"]
    cycles, area = history["peak_cycles"], history["peak_crack_area_mm2"]
    assert len(cycles) == len(area) == len(history["load_factor"])
    assert np.all(np.diff(cycles) >= 0.0) and np.all(np.diff(area) >= -1.0e-9)
    # No crack until the S-N curve says so.
    until = bent.findings["cycles_until_crack"]
    assert area[cycles.index(until)] == 0.0
    assert cycles[-1] == bent.findings["cycles_to_break"]
    # At the full load of the cycles as long as the part stands it.
    loads = np.asarray(history["load_factor"][1:])
    assert loads[0] == 200.0 and np.all(loads[:-2] >= 0.8 * 200.0)
    ids = [s.id for s in bent.states]
    assert ids[0] == "crack_starts" and ids[-1] in ("before_breaking", "broken")
    for state in bent.states:
        assert 0 < state.fields.point_index < len(cycles)


def test_a_growth_law_twice_as_fast_leaves_half_the_growth(bent: PartHistory) -> None:
    fast = _bend(LoadCycles(200.0), growth=GrowthLaw(2.0e-7, 3.0))
    until = bent.findings["cycles_until_crack"]
    assert fast.findings["cycles_until_crack"] == until
    grown = bent.findings["cycles_to_break"] - until
    assert fast.findings["cycles_to_break"] - until == pytest.approx(0.5 * grown)


def test_a_crack_across_a_strip_takes_the_cycles_of_the_handbook() -> None:
    depth, height, width = 5.0, 20.0, 2.0
    strip = make_brick_tet4_mesh(60.0, width, height, 30, 1, 10)
    middles = np.asarray(strip.nodes)[np.asarray(strip.surface_triangles)].mean(axis=1)
    tags = dict(strip.semantic_face_tags)
    tags["anchor"] = tuple(i for i in tags["z_min"] if middles[i, 0] < 2.1)
    strip = replace(strip, semantic_face_tags=tags)
    x = depth / height

    # K = F s sqrt(pi a), F by Tada for ends that are free to turn.
    def intensity(a: np.ndarray, stress: float) -> np.ndarray:
        x = a / height
        shape = 1.12 - 0.231 * x + 10.55 * x**2 - 21.72 * x**3 + 30.39 * x**4
        return np.asarray(shape * stress * np.sqrt(np.pi * a / 1000.0))

    stress = 0.4 * K_IC / float(intensity(np.asarray(depth), 1.0))
    way = np.linspace(depth, 0.6 * height, 2_000)
    k = intensity(way, stress)
    way, k = way[k <= K_IC], k[k <= K_IC]
    slow = 1.0 / PARIS.growth_mm(k, 0.0)
    by_hand = float(np.sum(0.5 * (slow[1:] + slow[:-1]) * np.diff(way)))
    history = fatigue_part(
        strip,
        ALUMINIUM,
        LoadCycles(stress),
        dirichlet_bcs=[
            DirichletBC3D("sides", ("y_min", "y_max"), ("y",), (0.0,)),
            DirichletBC3D("anchor", ("anchor",), ("x", "z"), (0.0, 0.0)),
        ],
        traction_bcs=[
            TractionBC3D("right", ("x_max",), (1.0, 0.0, 0.0)),
            TractionBC3D("left", ("x_min",), (-1.0, 0.0, 0.0)),
        ],
        growth=PARIS,
        crack=FlatCrack((30.0, 0.5 * width, height), (1.0, 0.0, 0.0), depth),
        max_nodes=3_500,
        length_scale_mm=2.5,
    )
    found = history.findings
    assert history.converged and found["cycles_until_crack"] is None
    assert found["stress_intensity_at_start_mpa_sqrt_m"] == pytest.approx(
        0.4 * K_IC, rel=0.08
    )
    # The cube of K counts, so a few per cent of it are many of the cycles.
    assert found["cycles_to_break"] == pytest.approx(by_hand, rel=0.25)
    before = found["crack_area_before_breaking_mm2"] / width
    assert before == pytest.approx(way[-1], rel=0.15)
    first = history.result.points[1].peak_state["crack_area_mm2"] / width
    assert x * height < first < x * height + 2.0


def test_the_sn_curve_alone_gives_the_cycles_until_a_crack_starts(
    bent: PartHistory,
) -> None:
    alone = _bend(LoadCycles(200.0), growth=None)
    found = alone.findings
    assert found["cycles_until_crack"] == bent.findings["cycles_until_crack"]
    assert found["cycles_to_break"] is None and found["cycles_solved"] is None
    assert any("not until the part breaks" in w for w in alone.warnings)
    assert [s.id for s in alone.states] == ["loaded"]
    assert alone.converged
    # At the full load, and with no crack drawn into it.
    assert alone.result.points[-1].load_factor == 200.0
    assert np.max(alone.states[0].fields.extra["nodal_damage"]) == 0.0


def test_a_load_that_the_material_takes_for_ever() -> None:
    calm = _bend(LoadCycles(20.0), sn_curve=replace(CURVE, endurance_limit_mpa=60.0))
    assert calm.findings["never_breaks"] and calm.findings["cycles_to_break"] is None
    assert calm.findings["cycles_until_crack"] is None and calm.converged
    # A crack starts, but the load is too small for it to grow.
    small = _bend(LoadCycles(20.0), growth=GrowthLaw(1.0e-7, 3.0, threshold=10.0))
    assert small.findings["never_breaks"]
    assert small.findings["cycles_until_crack"] > 1.0e6


def test_what_stops_early_says_that_more_was_not_counted() -> None:
    history = _bend(LoadCycles(200.0), stop_at=time.perf_counter() + 6.0)
    found = history.findings
    assert not history.converged and found["cycles_to_break"] is None
    assert found["cycles_until_crack"] is not None


@pytest.mark.parametrize(
    ("how", "said"),
    [
        ({"growth": None, "sn_curve": None}, "give the growth law"),
        ({"sn_curve": None}, "not when one starts"),
        (
            {
                "growth": None,
                "crack": FlatCrack((30.0, 5.0, 12.0), (1.0, 0.0, 0.0), 3.0),
            },
            "not how it grows",
        ),
        ({"starting_crack_mm": 0.0}, "starting_crack_mm"),
    ],
)
def test_what_is_missing_is_named(how: dict[str, object], said: str) -> None:
    with pytest.raises(ValueError, match=said):
        _bend(LoadCycles(100.0), **how)


def test_load_cycles_that_make_no_sense() -> None:
    with pytest.raises(ValueError, match="load_factor"):
        LoadCycles(-1.0)
    with pytest.raises(ValueError, match="turn the loads"):
        LoadCycles(1.0, -2.0)
    with pytest.raises(ValueError, match="no load"):
        fatigue_part(
            BEAM,
            ALUMINIUM,
            LoadCycles(1.0),
            dirichlet_bcs=[CLAMPED],
            traction_bcs=[],
            growth=PARIS,
        )
