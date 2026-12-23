"""A metal part that is loaded until it tears, from its mesh to the answer."""

from __future__ import annotations

import time
from dataclasses import replace

import numpy as np
import pytest

from piginot.fem.backend_3d import DirichletBC3D, TractionBC3D
from piginot.geometry.mesh3d import make_brick_tet4_mesh, make_brick_tet10_mesh
from piginot.stateful.crack_yielding_3d import DUCTILITY_FIELD, PLASTIC_STRAIN_FIELD
from piginot.stateful.ductile_metal import DuctileMetal, MetalDatasheet
from piginot.stateful.part_fracture_3d import DAMAGE_FIELD, crack_surface
from piginot.stateful.part_histories_3d import PartHistory
from piginot.stateful.part_yielding_3d import YIELD_CONFIG, tear_metal_part

ALUMINIUM = MetalDatasheet(72_000.0, 0.33, 400.0, 480.0, elongation_at_break=0.1)
METAL = DuctileMetal(ALUMINIUM.hardening(), 150.0)
STRIP = make_brick_tet10_mesh(24.0, 6.0, 3.0, 8, 2, 1)
CLAMPED = DirichletBC3D("held", ("x_min",), ("x", "y", "z"), (0.0, 0.0, 0.0))
#: 90 N down on the free end.
PUSHED = TractionBC3D("push", ("x_max",), (0.0, 0.0, -5.0))


@pytest.fixture(scope="module")
def bent() -> PartHistory:
    return tear_metal_part(
        STRIP,
        METAL,
        20.0,
        dirichlet_bcs=[CLAMPED],
        traction_bcs=[PUSHED],
        max_nodes=250,
    )


def test_a_strip_yields_carries_more_and_tears_where_it_is_held(
    bent: PartHistory,
) -> None:
    found = bent.findings
    assert found["highest_load_known"] is True and found["tears"] is True
    factor = found["highest_load_factor"]
    assert found["highest_load_n"] == pytest.approx(90.0 * factor)
    # A strip 3 mm thick and 6 mm wide: elastic to 400 * 6 * 3**2 / 6, a hinge at 1.5 times
    # that, and more as it hardens and as its end swings down.
    elastic = 400.0 * 6.0 * 9.0 / 6.0 / 24.0 / 90.0
    assert found["yield_load_factor"] == pytest.approx(elastic, rel=0.3)
    assert 1.5 * elastic < factor < 4.0 * elastic
    # Far more than an elastic strip could move.
    assert found["movement_at_highest_load_mm"] > 8.0
    assert found["tear_starts_movement_mm"] == pytest.approx(
        found["movement_at_highest_load_mm"], rel=0.03
    )
    assert found["tear_starts_load_factor"] == pytest.approx(factor, rel=0.03)
    assert found["breaks_suddenly"] is True
    assert found["crack_starts_at_mm"][0] < 2.0
    assert "x_min" in found["crack_starts_at_faces"]
    assert any("held" in text for text in bent.warnings)
    assert found["critical_work_mpa"] == 150.0
    assert 0.1 < found["plastic_strain_at_highest_load"] < 0.5
    assert found["work_until_highest_load_n_mm"] > 0.0


def test_both_meshes_say_about_the_same(bent: PartHistory) -> None:
    found = bent.findings
    coarse = found["highest_load_factor_coarser_mesh"]
    assert found["nodes"] > len(make_brick_tet4_mesh(24.0, 6.0, 3.0, 8, 2, 1).nodes)
    assert found["highest_load_factor"] == pytest.approx(coarse, rel=0.1)
    assert not any("coarser mesh" in text for text in bent.warnings)


def test_every_step_is_there_to_draw_and_no_work_is_lost(bent: PartHistory) -> None:
    points = bent.result.points
    assert points[0].load_factor == 0.0
    moved = [p.load_displacement_mm for p in points]
    assert moved == sorted(moved)
    assert bent.result.energy_balance_error_rel < 0.03
    assert bent.result.convergence.converged
    assert bent.result.model_id == "phase-field-ductile"


def test_the_states_fit_the_mesh_of_the_part(bent: PartHistory) -> None:
    own = np.asarray(STRIP.nodes)
    np.testing.assert_allclose(np.asarray(bent.mesh.nodes)[: len(own)], own)
    assert bent.states[0].id == "highest_load"
    assert bent.states[-1].label == "Torn apart"
    for state in bent.states:
        for name in (DAMAGE_FIELD, PLASTIC_STRAIN_FIELD, DUCTILITY_FIELD):
            field = state.fields.extra[name]
            assert len(field) == len(bent.mesh.nodes)
            assert field.min() >= 0.0 and np.isfinite(field).all()
        assert state.fields.extra[DUCTILITY_FIELD].max() <= 1.0
    at_peak, broken = bent.states[0].fields.extra, bent.states[-1].fields.extra
    assert at_peak[DAMAGE_FIELD].max() < 0.2 < broken[DAMAGE_FIELD].max()
    assert crack_surface(bent.mesh, bent.states[-1].fields, bent.findings) is not None


def test_a_part_that_only_necks_is_not_called_torn() -> None:
    bar = make_brick_tet10_mesh(12.0, 3.0, 3.0, 4, 1, 1)
    history = tear_metal_part(
        bar,
        DuctileMetal(ALUMINIUM.hardening(), 1.0e5),
        20.0,
        dirichlet_bcs=[CLAMPED],
        traction_bcs=[TractionBC3D("pull", ("x_max",), (100.0, 0.0, 0.0))],
        length_scale_mm=20.0,
        config=replace(YIELD_CONFIG, follow_until=0.95),
    )
    found = history.findings
    assert found["highest_load_known"] is True and found["tears"] is False
    assert found["tear_starts_movement_mm"] is None
    assert found["breaks_suddenly"] is None
    # The clamp holds the bar together a little.
    assert 4.6 < found["highest_load_factor"] < 5.6
    assert found["crack_area_mm2"] == 0.0
    assert history.states[-1].label == "At the end"


def test_a_run_that_is_cut_short_says_what_it_solved() -> None:
    history = tear_metal_part(
        STRIP,
        METAL,
        20.0,
        dirichlet_bcs=[CLAMPED],
        traction_bcs=[PUSHED],
        config=replace(YIELD_CONFIG, max_steps=3),
    )
    found = history.findings
    assert found["highest_load_known"] is False and found["tears"] is False
    assert found["highest_load_factor"] > found["yield_load_factor"]
    assert "highest_load_factor_coarser_mesh" not in found
    assert history.result.convergence.error_code == "LOAD_PATH_INCOMPLETE"
    # With no time at all there is nothing to say.
    late = tear_metal_part(
        STRIP,
        METAL,
        20.0,
        dirichlet_bcs=[CLAMPED],
        traction_bcs=[PUSHED],
        config=replace(YIELD_CONFIG, stop_at=time.perf_counter() - 1.0),
    )
    assert late.findings["highest_load_factor"] is None
    with pytest.raises(ValueError, match="no load that could tear it"):
        tear_metal_part(STRIP, METAL, 20.0, dirichlet_bcs=[CLAMPED], traction_bcs=[])
