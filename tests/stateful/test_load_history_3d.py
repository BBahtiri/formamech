"""A part taken through a history of loads by the one solver behind five analyses."""

from __future__ import annotations

import math
import time
from dataclasses import replace

import numpy as np
import pytest

from piginot.certify.part_check import neo_hookean_material_spec
from piginot.contracts.convergence import SolveStatus, StopCause
from piginot.fem.backend_3d import DirichletBC3D, TractionBC3D
from piginot.fem.follower_3d import FollowerPressureBC3D, solve_3d_follower_pressure
from piginot.fem.modal_3d import solve_3d_modal_analysis
from piginot.fem.tool_contact_3d import RigidTool3D, ToolContact3D, ToolShape
from piginot.fem.visco_hysteresis_3d import (
    MullinsDamageSpec,
    ViscoHysteresis3DConfig,
    solve_3d_visco_hysteresis,
)
from piginot.geometry.mesh3d import CanonicalMesh3D, make_brick_tet10_mesh
from piginot.stateful.constitutive import StatelessHyperelasticModel
from piginot.stateful.j2_advanced import FiniteStrainJ2Config, FiniteStrainJ2Plasticity
from piginot.stateful.load_history_3d import (
    Inertia3D,
    LoadHistory3D,
    LoadHistoryConfig,
)
from piginot.stateful.rubber import SofteningRubber

RUBBER = neo_hookean_material_spec(2.0, 0.45)
STEEL = FiniteStrainJ2Config(
    youngs_modulus_mpa=210_000.0,
    poisson_ratio=0.3,
    yield_stress_mpa=355.0,
    linear_hardening_mpa=2_100.0,
)
CLAMP = DirichletBC3D("clamp", ("x_min",), ("x", "y", "z"), (0.0, 0.0, 0.0))


def _beam(nx: int = 6) -> CanonicalMesh3D:
    return make_brick_tet10_mesh(30.0, 6.0, 4.0, nx, 1, 1)


def _elastic() -> StatelessHyperelasticModel:
    return StatelessHyperelasticModel(RUBBER)


# -- against a published necking bar ---------------------------------------------------


def _necking_bar(n: int, nz: int) -> CanonicalMesh3D:
    """An eighth of the bar of Simo and Hughes: a brick turned into a cylinder."""
    radius, half = 6.413, 26.667
    box = make_brick_tet10_mesh(1.0, 1.0, 1.0, n, n, nz)
    x = np.asarray(box.nodes)
    cells = np.asarray(box.cells)
    z = x[:, 2] ** 1.5  # smaller elements at the neck
    square = x[:, :2]
    side = np.max(square, axis=1)
    away = np.linalg.norm(square, axis=1)
    disc = side[:, None] * square / np.where(away > 0.0, away, 1.0)[:, None]
    share = (side**2)[:, None]
    # The middle of the bar is 1.8% thinner, so that the neck forms there.
    around = radius * (0.982 + 0.018 * z)
    out = np.column_stack(
        (((1.0 - share) * 0.8 * square + share * disc) * around[:, None], half * z)
    )
    corners = ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))
    for k, (a, b) in enumerate(corners):
        out[cells[:, 4 + k]] = 0.5 * (out[cells[:, a]] + out[cells[:, b]])
    return replace(box, nodes=tuple(map(tuple, out.tolist())))


def test_necking_bar_follows_the_published_radii() -> None:
    """Radius of the neck within 0.15 mm of Simo and Hughes, from 1 to 6 mm of pull."""
    mesh = _necking_bar(2, 8)
    law = FiniteStrainJ2Plasticity(
        FiniteStrainJ2Config(
            youngs_modulus_mpa=206_900.0,
            poisson_ratio=0.29,
            yield_stress_mpa=450.0,
            linear_hardening_mpa=129.24,
            voce_saturation_mpa=265.0,
            voce_rate=16.93,
        )
    )
    steps = 60
    history = LoadHistory3D(
        mesh,
        law,
        dirichlet_bcs=(
            DirichletBC3D("sx", ("x_min",), ("x",), (0.0,)),
            DirichletBC3D("sy", ("y_min",), ("y",), (0.0,)),
            DirichletBC3D("sz", ("z_min",), ("z",), (0.0,)),
            DirichletBC3D("pull", ("z_max",), ("z",), (6.0,)),
        ),
        expected_steps=steps,
    )
    nodes = np.asarray(mesh.nodes)
    neck = int(np.argmax(nodes[:, 0] - 100.0 * nodes[:, 2] - 100.0 * nodes[:, 1]))
    top = np.nonzero(nodes[:, 2] > 26.667 - 1.0e-9)[0]
    published = {1: 6.3, 2: 6.1, 3: 5.9, 4: 5.3, 5: 4.6, 6: 3.7}
    pull: list[float] = []
    for k in range(1, steps + 1):
        assert history.advance(float(k), k / steps)
        now = history._now
        pull.append(float(np.sum(now.assembly.internal_force.reshape(-1, 3)[top, 2])))
        if k % 10 == 0:
            radius = nodes[neck, 0] + now.u.reshape(-1, 3)[neck, 0]
            assert radius == pytest.approx(published[k // 10], abs=0.15), k // 10
    # The force is largest at about 3 mm. A bar of locked elements would not neck.
    assert 2.0 < 0.1 * (int(np.argmax(pull)) + 1) < 4.0
    result = history.result()
    assert result.convergence.status is SolveStatus.CONVERGED
    assert result.energy_balance_error_rel < 0.01


# -- against the solvers it takes over from ------------------------------------------------


def test_pressure_that_turns_with_the_surface_as_before() -> None:
    pressure = FollowerPressureBC3D("p", ("z_max",), 0.004)
    old = solve_3d_follower_pressure(
        _beam(), RUBBER, dirichlet_bcs=(CLAMP,), follower_bcs=(pressure,), load_steps=6
    )
    assert old.converged
    new = LoadHistory3D(
        _beam(), _elastic(), dirichlet_bcs=(CLAMP,), follower_bcs=(pressure,)
    )
    for k in range(1, 7):
        assert new.advance(float(k), k / 6)
    moved = new.fields().displacement_mm
    assert np.max(np.abs(moved)) > 3.0  # far enough for the direction to matter
    np.testing.assert_allclose(
        moved, old.nodal_displacement, atol=1.0e-2 * old.max_displacement_mm
    )
    np.testing.assert_allclose(moved, old.nodal_displacement, atol=1.0e-5)


def test_rubber_softens_as_before() -> None:
    path = (0.0, 0.5, 1.0, 0.5, 0.0, 0.5, 1.0, 0.5)
    load = TractionBC3D("t", ("x_max",), (0.2, 0.0, 0.0))
    spec = MullinsDamageSpec()
    old = solve_3d_visco_hysteresis(
        _beam(3),
        RUBBER,
        dirichlet_bcs=(CLAMP,),
        load_history=path,
        config=ViscoHysteresis3DConfig(mullins=spec, prony_branches=()),
        traction_bcs=(load,),
    )
    assert old.converged
    new = LoadHistory3D(
        _beam(3),
        SofteningRubber(RUBBER, mullins=spec),
        dirichlet_bcs=(CLAMP,),
        traction_bcs=(load,),
        config=LoadHistoryConfig(relative_tolerance=1.0e-9),
    )
    for k, factor in enumerate(path[1:], 1):
        assert new.advance(float(k), factor)
        np.testing.assert_allclose(
            new.fields().displacement_mm, old.displacement_history_mm[k], atol=1.0e-4
        )
    # Only the first loading softens it, and both solvers count the same loss.
    lost = [p.dissipated_energy_n_mm for p in new.points]
    assert lost[2] > 0.0
    np.testing.assert_allclose(lost[2:], lost[2])
    np.testing.assert_allclose(np.cumsum(old.step_dissipation_n_mm), lost, rtol=1.0e-4)
    np.testing.assert_allclose(
        old.stored_energy_n_mm,
        [p.stored_energy_n_mm for p in new.points],
        atol=1.0e-4 * lost[2],
    )
    assert new.result().energy_balance_error_rel < 0.2


# -- the history itself ----------------------------------------------------------------------


def test_a_step_that_is_too_large_is_taken_in_smaller_ones() -> None:
    history = LoadHistory3D(
        _beam(),
        _elastic(),
        dirichlet_bcs=(CLAMP,),
        traction_bcs=(TractionBC3D("t", ("x_max",), (0.0, 0.0, -0.012)),),
        config=LoadHistoryConfig(max_iterations=5),
    )
    assert history.advance(1.0, 1.0)
    result = history.result()
    assert len(result.points) > 2
    assert result.convergence.status is SolveStatus.CONVERGED_WITH_CUTBACKS
    assert result.points[-1].load_factor == 1.0
    smooth = LoadHistory3D(
        _beam(),
        _elastic(),
        dirichlet_bcs=(CLAMP,),
        traction_bcs=(TractionBC3D("t", ("x_max",), (0.0, 0.0, -0.012)),),
    )
    for k in range(1, 9):
        assert smooth.advance(float(k), k / 8)
    np.testing.assert_allclose(
        history.fields().displacement_mm, smooth.fields().displacement_mm, atol=1.0e-4
    )


def test_a_load_that_can_not_be_carried_ends_at_the_last_solved_state() -> None:
    history = LoadHistory3D(
        _beam(),
        _elastic(),
        dirichlet_bcs=(CLAMP,),
        traction_bcs=(TractionBC3D("t", ("x_max",), (-400.0, 0.0, 0.0)),),
        config=LoadHistoryConfig(max_halvings=2, max_iterations=8),
        expected_steps=2,
    )
    assert history.advance(1.0, 1.0e-5)
    kept = history.fields().displacement_mm
    assert not history.advance(2.0, 1.0)
    assert history.failed and not history.advance(3.0, 1.0)
    result = history.result()
    assert not result.converged
    assert result.convergence.status is SolveStatus.PARTIAL_LOAD_PATH
    np.testing.assert_array_equal(history.fields().displacement_mm, kept)
    assert "times the load" in result.convergence.reason


def test_running_out_of_time_keeps_what_was_solved() -> None:
    history = LoadHistory3D(
        _beam(),
        _elastic(),
        dirichlet_bcs=(CLAMP,),
        traction_bcs=(TractionBC3D("t", ("x_max",), (0.0, 0.0, -0.002)),),
        config=LoadHistoryConfig(stop_at=time.perf_counter() + 3600.0),
        expected_steps=2,
    )
    assert history.advance(1.0, 0.5)
    history._cfg = replace(history._cfg, stop_at=time.perf_counter() - 1.0)
    assert not history.advance(2.0, 1.0)
    report = history.result().convergence
    assert report.stopped_by is StopCause.TIME_LIMIT
    assert report.status is SolveStatus.PARTIAL_LOAD_PATH
    assert report.error_code == "LOAD_PATH_INCOMPLETE"
    assert report.last_converged_load_factor == 0.5
    assert report.cutbacks == 0  # a smaller step would not have been any faster
    assert history.points[-1].load_factor == 0.5


def test_going_back_forgets_what_happened_since() -> None:
    history = LoadHistory3D(
        _beam(),
        FiniteStrainJ2Plasticity(STEEL),
        dirichlet_bcs=(CLAMP,),
        traction_bcs=(TractionBC3D("t", ("x_max",), (0.0, 0.0, -20.0)),),
    )
    assert history.advance(1.0, 0.2)
    here = history.snapshot()
    before = history.fields()
    assert history.advance(2.0, 0.8)
    assert history.points[-1].peak_state["plastic_strain"] > 0.0
    history.go_back(here)
    after = history.fields()
    np.testing.assert_array_equal(after.displacement_mm, before.displacement_mm)
    np.testing.assert_array_equal(
        after.extra["nodal_plastic_strain"], np.zeros(len(after.von_mises_mpa))
    )
    assert len(history.points) == 2
    # The state that was left can still be looked at.
    assert history.advance(2.0, 0.4)
    np.testing.assert_array_equal(
        history.fields(here).displacement_mm, before.displacement_mm
    )
    assert history.result().converged


def test_metal_stays_bent_and_its_energy_adds_up() -> None:
    history = LoadHistory3D(
        _beam(),
        FiniteStrainJ2Plasticity(STEEL),
        dirichlet_bcs=(CLAMP,),
        traction_bcs=(TractionBC3D("t", ("x_max",), (0.0, 0.0, -20.0)),),
    )
    for k in range(1, 16):
        assert history.advance(float(k), k / 15)
    under_load = history.points[-1]
    for k in range(1, 5):
        assert history.advance(15.0 + k, 1.0 - k / 4)
    end = history.points[-1]
    assert under_load.peak_state["plastic_strain"] > 0.002
    assert 0.0 < end.max_displacement_mm < under_load.max_displacement_mm
    assert end.dissipated_energy_n_mm > 0.0
    assert history.result().energy_balance_error_rel < 0.02


# -- time matters ----------------------------------------------------------------------------


def test_a_sudden_load_counts_twice_and_swings_at_the_natural_frequency() -> None:
    steel = neo_hookean_material_spec(210_000.0, 0.3)
    density = 7.85e-9
    mesh = _beam(4)
    first = solve_3d_modal_analysis(
        mesh, steel, density_t_per_mm3=density, dirichlet_bcs=(CLAMP,), num_modes=1
    ).frequencies_hz[0]
    load = TractionBC3D("t", ("x_max",), (0.0, -0.5, 0.0))
    law = StatelessHyperelasticModel(steel)
    slow = LoadHistory3D(mesh, law, dirichlet_bcs=(CLAMP,), traction_bcs=(load,))
    assert slow.advance(1.0, 1.0)
    # Across y the first mode of this beam is not the lowest, so take the measured one.
    modes = solve_3d_modal_analysis(
        mesh, steel, density_t_per_mm3=density, dirichlet_bcs=(CLAMP,), num_modes=2
    ).frequencies_hz
    period = 1.0 / modes[1]
    assert modes[1] > first
    history = LoadHistory3D(
        mesh,
        law,
        dirichlet_bcs=(CLAMP,),
        traction_bcs=(load,),
        inertia=Inertia3D(density),
    )
    steps = 40
    for k in range(1, steps + 3):
        assert history.advance(k * period / steps, 1.0)
    moved = np.array([p.max_displacement_mm for p in history.points])
    still = slow.points[-1].max_displacement_mm
    assert np.max(moved) == pytest.approx(2.0 * still, rel=0.05)
    # Back at rest after one period, and largest half a period in.
    assert moved[steps] < 0.1 * still
    assert abs(int(np.argmax(moved[: steps + 1])) - steps // 2) <= 3
    assert history.points[steps // 4].kinetic_energy_n_mm > 0.0
    assert history.result().energy_balance_error_rel < 1.0e-3
    assert np.max(history.fields().extra["nodal_speed_mm_per_s"]) > 0.0


# -- pressed and let go -----------------------------------------------------------------------


def test_a_tool_leaves_the_part_where_it_is() -> None:
    mesh = make_brick_tet10_mesh(20.0, 20.0, 8.0, 5, 5, 2)
    tool = RigidTool3D(
        ToolShape.BLOCK, (10.0, 10.0, 8.0), (0.0, 0.0, -1.0), size_mm=(8.0, 8.0)
    )
    faces = [t for t in mesh.semantic_face_tags if t != "z_min"]
    history = LoadHistory3D(
        mesh,
        FiniteStrainJ2Plasticity(STEEL),
        dirichlet_bcs=(
            DirichletBC3D("base", ("z_min",), ("x", "y", "z"), (0.0, 0.0, 0.0)),
        ),
        tool=ToolContact3D(mesh, tool, faces, stiffness_mpa=210_000.0),
        config=LoadHistoryConfig(relative_tolerance=1.0e-4),
    )
    for k in range(1, 5):
        assert history.advance(float(k), 0.0, 0.03 * k)
    pressed = history.points[-1]
    assert pressed.tool_force_n > 0.0 and pressed.peak_state["plastic_strain"] > 0.0
    assert history.advance(5.0, 0.0, 0.0)
    assert history.advance(6.0, 0.0, -0.1)
    lifted = history.points[-1]
    assert lifted.tool_force_n == 0.0 and lifted.contact_area_mm2 == 0.0
    # The dent stays, and nothing had to be solved once the tool was away.
    assert 0.0 < lifted.max_displacement_mm < pressed.max_displacement_mm
    assert lifted.newton_iterations == 0


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda: LoadHistoryConfig(relative_tolerance=0.0), "relative_tolerance"),
        (lambda: LoadHistoryConfig(max_iterations=0), "max_iterations"),
        (lambda: LoadHistoryConfig(max_halvings=-1), "max_halvings"),
        (lambda: Inertia3D(0.0), "density"),
        (lambda: Inertia3D(1.0, -1.0), "stiffness_damping_s"),
        (lambda: Inertia3D(math.nan), "density"),
        (lambda: LoadHistory3D(_beam(), _elastic(), dirichlet_bcs=()), "support"),
    ],
)
def test_settings_that_make_no_sense_are_refused(make: object, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        make()  # type: ignore[operator]


def test_time_moves_on() -> None:
    history = LoadHistory3D(_beam(2), _elastic(), dirichlet_bcs=(CLAMP,))
    with pytest.raises(ValueError, match="time"):
        history.advance(0.0, 1.0)
