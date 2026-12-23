"""A rubber part with a cut, from its mesh to the answer."""

from __future__ import annotations

import numpy as np
import pytest

from piginot.certify.part_check import neo_hookean_material_spec
from piginot.fem.backend_3d import DirichletBC3D, TractionBC3D
from piginot.geometry.mesh3d import make_brick_tet10_mesh
from piginot.stateful.crack_mesh_3d import FlatCrack
from piginot.stateful.part_fracture_3d import DAMAGE_FIELD, crack_surface
from piginot.stateful.part_histories_3d import PartHistory
from piginot.stateful.part_tearing_3d import tear_part

RUBBER = neo_hookean_material_spec(3.0, 0.45)
SHEET = make_brick_tet10_mesh(30.0, 16.0, 1.6, 6, 3, 1)
CLAMPED = DirichletBC3D("held", ("x_min",), ("x", "y", "z"), (0.0, 0.0, 0.0))
PULLED = TractionBC3D("pull", ("x_max",), (1.0, 0.0, 0.0))
#: A straight cut 5 mm deep in the edge at the middle.
CUT = FlatCrack((15.0, -195.0, 0.8), (1.0, 0.0, 0.0), 200.0)
TEAR_ENERGY = 4.0


@pytest.fixture(scope="module")
def torn() -> PartHistory:
    return tear_part(
        SHEET,
        RUBBER,
        TEAR_ENERGY,
        dirichlet_bcs=[CLAMPED],
        traction_bcs=[PULLED],
        cut=CUT,
        length_scale_mm=2.0,
        max_nodes=1_000,
    )


def test_the_cut_tears_on_from_its_end_at_a_load_that_is_known(
    torn: PartHistory,
) -> None:
    found = torn.findings
    assert found["highest_load_known"] is True
    assert 0.3 < found["highest_load_factor"] < 1.0
    assert found["highest_load_n"] == pytest.approx(25.6 * found["highest_load_factor"])
    # Stretched by far more than what is small.
    assert found["movement_at_highest_load_mm"] > 4.0
    x, y, _ = found["crack_starts_at_mm"]
    assert abs(x - 15.0) < 2.0 and 0.0 < y < 7.0
    assert found["softer_at_highest_load"] is None
    assert found["element_size_at_crack_mm"] == pytest.approx(2.0 / 3.0)
    assert torn.result.model_id == "phase-field-rubber"
    assert torn.result.energy_balance_error_rel < 0.02


def test_the_way_up_is_there_to_draw_and_bends_as_rubber_does(
    torn: PartHistory,
) -> None:
    points = torn.result.points
    assert points[0].load_factor == 0.0
    peak = int(np.argmax([p.load_factor for p in points]))
    load = np.asarray([p.load_factor for p in points[1 : peak + 1]])
    moved = np.asarray([p.load_displacement_mm for p in points[1 : peak + 1]])
    assert np.all(np.diff(load) > 0.0) and np.all(np.diff(moved) > 0.0)
    assert load[-1] / moved[-1] < 0.95 * load[0] / moved[0]


def test_the_states_fit_the_mesh_of_the_part(torn: PartHistory) -> None:
    own = np.asarray(SHEET.nodes)
    np.testing.assert_allclose(np.asarray(torn.mesh.nodes)[: len(own)], own)
    assert [s.id for s in torn.states][0] == "highest_load"
    for state in torn.states:
        damage = state.fields.extra[DAMAGE_FIELD]
        assert len(damage) == len(torn.mesh.nodes)
        assert np.isfinite(state.fields.displacement_mm).all()
    crack = crack_surface(torn.mesh, torn.states[-1].fields, torn.findings)
    assert crack is not None


def test_what_can_not_be_solved_is_refused() -> None:
    with pytest.raises(ValueError, match="no load that could tear it"):
        tear_part(
            SHEET,
            RUBBER,
            TEAR_ENERGY,
            dirichlet_bcs=[CLAMPED],
            traction_bcs=[],
            cut=CUT,
        )
    with pytest.raises(ValueError, match="does not cut the part"):
        tear_part(
            SHEET,
            RUBBER,
            TEAR_ENERGY,
            dirichlet_bcs=[CLAMPED],
            traction_bcs=[PULLED],
            cut=FlatCrack((15.0, 90.0, 0.8), (1.0, 0.0, 0.0), 5.0),
        )
