"""Following metal past yield until it tears, against bars that stretch evenly."""

from __future__ import annotations

import math
import time

import numpy as np
import pytest

from piginot.contracts.convergence import SolveStatus, StopCause
from piginot.fem.backend_3d import DirichletBC3D, TractionBC3D
from piginot.geometry.mesh3d import make_brick_tet4_mesh
from piginot.stateful.crack_models import CrackLaw, CrackModel
from piginot.stateful.crack_path_3d import CrackGrowthConfig, TurnAccelerator
from piginot.stateful.crack_yielding_3d import (
    DUCTILITY_FIELD,
    PLASTIC_STRAIN_FIELD,
    YieldingBody3D,
    YieldPath3D,
)
from piginot.stateful.ductile_metal import DuctileMetal
from piginot.stateful.j2_advanced import FiniteStrainJ2Config

HARDENING = FiniteStrainJ2Config(
    youngs_modulus_mpa=200_000.0,
    poisson_ratio=0.3,
    yield_stress_mpa=300.0,
    linear_hardening_mpa=500.0,
)
#: The even bar has worked that much at a plastic strain of 0.2852.
METAL = DuctileMetal(HARDENING, 105.9)
#: The middle of a side of a bar with the planes of symmetry through its axis.
BAR = make_brick_tet4_mesh(4.0, 1.0, 1.0, 2, 1, 1)
LAW = CrackLaw(200_000.0, 0.3, 20.0, 1.0, CrackModel.AT1)


def _held(
    face: str, axes: str, values: tuple[float, ...] | None = None
) -> DirichletBC3D:
    return DirichletBC3D(face, (face,), tuple(axes), values or (0.0,) * len(axes))


SYMMETRY = (_held("x_min", "x"), _held("y_min", "y"), _held("z_min", "z"))


def _even_bar(metal: DuctileMetal = METAL) -> YieldingBody3D:
    return YieldingBody3D(
        BAR, metal, LAW, dirichlet_bcs=(*SYMMETRY, _held("x_max", "x", (1.0,)))
    )


@pytest.fixture(scope="module")
def pulled() -> YieldPath3D:
    path = YieldPath3D(
        _even_bar(), CrackGrowthConfig(damage_tolerance=1.0e-4, max_turns=60)
    )
    while path.advance():
        if path.points[-1].largest_damage > 0.6:
            break
    return path


def _flow(plastic: float) -> float:
    return 300.0 + 500.0 * plastic


def test_an_even_bar_follows_its_flow_stress(pulled: YieldPath3D) -> None:
    whole = [p for p in pulled.points if p.largest_damage == 0.0]
    assert len(whole) >= 4
    # It begins to yield with the first step.
    assert whole[0].load_n == pytest.approx(300.0, rel=0.01)
    for point in whole[1:]:
        strain = math.log1p(point.displacement_mm / 4.0)
        stress = _flow(strain - _flow(strain) / 200_000.0)
        assert point.load_n == pytest.approx(stress * math.exp(-strain), rel=2.0e-3)
        # What the ends have done is stored or lost in the metal.
        found = point.elastic_energy_n_mm + point.plastic_work_n_mm
        assert point.work_n_mm == pytest.approx(found, rel=0.03)


def test_it_begins_to_tear_when_the_critical_work_is_done(pulled: YieldPath3D) -> None:
    body, part = pulled.body, pulled.part
    used = body.ductility_used(part)
    plastic = float(np.max(part.assembly.state["eq_plastic_strain"].numpy()))
    worked = 300.0 * plastic + 250.0 * plastic**2
    assert float(used.max()) == pytest.approx(worked / 105.9, rel=0.01)
    assert used.max() > 1.0 and used.max() - used.min() < 1.0e-3
    for point in pulled.points:
        strain = math.log1p(point.displacement_mm / 4.0)
        work = 300.0 * strain + 250.0 * strain**2
        assert (point.largest_damage > 0.0) == (work > 1.01 * 105.9)
    # AT1 on an even bar: what opens the tear is what it resists with, over what is left.
    resists = 0.5 * LAW.surface_density
    opens = resists + 105.9 * (float(used.max()) - 1.0)
    assert pulled.damage == pytest.approx(1.0 - resists / opens, abs=2.0e-3)
    left = (resists / opens) ** 2
    strain = math.log1p(pulled.points[-1].displacement_mm / 4.0)
    assert pulled.points[-1].load_n == pytest.approx(
        left * _flow(strain) * math.exp(-strain), rel=0.02
    )


def test_the_stress_of_a_torn_part_is_that_over_its_whole_section(
    pulled: YieldPath3D,
) -> None:
    state = pulled.state()
    whole = pulled.body.stresses(pulled.part.assembly)
    assert whole[0] == pytest.approx(np.full(whole[0].shape, 1.0 / 3.0), abs=1.0e-3)
    left = (1.0 - float(pulled.damage.max())) ** 2
    assert state.von_mises_mpa.max() == pytest.approx(left * whole[1].max(), rel=0.02)
    assert state.displacement_mm.shape == (len(BAR.nodes), 3)
    assert state.min_det_f > 0.9
    # No more than all of the ductility.
    assert state.fields[DUCTILITY_FIELD].max() == 1.0
    assert state.fields[PLASTIC_STRAIN_FIELD].min() > 0.28
    with pytest.raises(ValueError, match="only solved at the loads of the path"):
        pulled.state(0.123)
    with pytest.raises(NotImplementedError, match="stays on its mesh"):
        pulled._carry_displacement(pulled.body, np.zeros((1, 2), dtype=np.int64))


@pytest.fixture(scope="module")
def loaded() -> YieldPath3D:
    """The same bar, pulled by a load that comes out for each movement."""
    metal = DuctileMetal(HARDENING, 1.0e4)
    body = YieldingBody3D(
        BAR,
        metal,
        LAW,
        dirichlet_bcs=SYMMETRY,
        traction_bcs=[TractionBC3D("load", ("x_max",), (100.0, 0.0, 0.0))],
    )
    path = YieldPath3D(body, CrackGrowthConfig(follow_until=0.98))
    while path.advance() and not path.finished:
        pass
    return path


def test_the_highest_load_comes_out_where_the_bar_begins_to_neck(
    loaded: YieldPath3D,
) -> None:
    # Considere: 300 + 500 p = 500 at p = 0.4. The nearest step is a little beside that.
    assert loaded.peak_passed
    peak = loaded.peak
    assert peak is not None
    assert peak.load_n == pytest.approx(500.0 * math.exp(-0.4), rel=0.01)
    assert peak.load_factor == pytest.approx(peak.load_n / 100.0)
    # Every point is in balance, wherever the steps end.
    for point in loaded.points[1:]:
        strain = math.log1p(point.displacement_mm / 4.0)
        assert point.load_n == pytest.approx(
            _flow(strain) * math.exp(-strain), rel=5.0e-3
        )
    assert loaded.points[-1].load_n < 0.98 * peak.load_n
    assert np.all(loaded.damage == 0.0)
    report = loaded.report()
    assert report.status is SolveStatus.CONVERGED
    assert report.energy_balance_error_rel is not None
    assert report.energy_balance_error_rel < 0.02


def test_a_guide_from_a_coarser_mesh_takes_fewer_steps_to_the_same_path(
    loaded: YieldPath3D,
) -> None:
    finer = YieldingBody3D(
        make_brick_tet4_mesh(4.0, 1.0, 1.0, 3, 1, 1),
        loaded.body.metal,
        LAW,
        dirichlet_bcs=SYMMETRY,
        traction_bcs=[TractionBC3D("load", ("x_max",), (100.0, 0.0, 0.0))],
    )
    guide = loaded.way.on(loaded.body, finer)
    path = YieldPath3D(finer, CrackGrowthConfig(follow_until=0.98), guide=guide)
    while path.advance() and not path.finished:
        pass
    peak, before = path.peak, loaded.peak
    assert peak is not None and before is not None
    assert peak.load_n == pytest.approx(before.load_n, rel=0.01)
    assert len(path.points) <= len(loaded.points)
    first = loaded.way.up_to(3)
    assert len(first.movements_mm) == len(first.displacements) == 3
    # Through the states themselves, and between them.
    there, factor = loaded.way.at(loaded.way.movements_mm[2])
    np.testing.assert_allclose(there, loaded.way.displacements[2], atol=1.0e-12)
    assert factor == pytest.approx(loaded.way.load_factors[2])


def test_what_has_no_time_or_can_not_be_solved_says_so() -> None:
    late = YieldPath3D(
        _even_bar(), CrackGrowthConfig(stop_at=time.perf_counter() - 1.0)
    )
    assert not late.advance()
    assert late.report().stopped_by is StopCause.TIME_LIMIT
    with pytest.raises(ValueError, match="supports, and something that can move"):
        YieldingBody3D(BAR, METAL, LAW, dirichlet_bcs=())
    with pytest.raises(ValueError, match="loads or supports that move"):
        YieldingBody3D(BAR, METAL, LAW, dirichlet_bcs=SYMMETRY)


def test_the_acceleration_does_not_lead_back_where_a_tear_jumps() -> None:
    """The damage of a tear grows ever faster until it is through."""

    def turns(onward: bool) -> list[float]:
        going = TurnAccelerator(onward=onward)
        floor, d, seen = np.zeros(1), np.zeros(1), [0.0]
        while d[0] < 1.0 and len(seen) < 60:
            new = np.minimum(d + 0.02 + 0.3 * d**1.5, 1.0)
            d = going.next(d, new, floor)
            seen.append(float(d[0]))
        return seen

    assert min(np.diff(turns(True))) > 0.0 and turns(True)[-1] == 1.0
    assert min(np.diff(turns(False))) < 0.0
