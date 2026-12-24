"""Following a crack: a bar that breaks at its strength, a plate with a slit, limits."""

from __future__ import annotations

import time
from collections.abc import Sequence

import numpy as np
import pytest

from piginot.contracts.convergence import SolveStatus, StopCause
from piginot.fem.backend_3d import DirichletBC3D, TractionBC3D
from piginot.geometry.mesh3d import (
    CanonicalMesh3D,
    make_brick_tet4_mesh,
    make_brick_tet10_mesh,
)
from piginot.geometry.refinement_3d import refine_with_parents
from piginot.stateful.crack_growth_3d import (
    CrackGrowthConfig,
    CrackingBody3D,
    CrackPath3D,
)
from piginot.stateful.crack_loading_3d import LoadMethod, settle
from piginot.stateful.crack_models import CrackLaw, CrackModel, Softening

E_MPA, GC, FT = 30_000.0, 0.12, 3.0


def _held(
    face: str, axes: str = "xyz", values: Sequence[float] | None = None
) -> DirichletBC3D:
    return DirichletBC3D(face, (face,), tuple(axes), tuple(values or [0.0] * len(axes)))


BAR = make_brick_tet4_mesh(20.0, 2.0, 2.0, 40, 2, 2)
#: The crack can be in the middle only.
AWAY = np.abs(np.asarray(BAR.nodes)[:, 0] - 10.0) > 6.0
COHESIVE = CrackLaw(
    E_MPA,
    0.0,
    GC,
    4.0,
    CrackModel.COHESIVE,
    tensile_strength_mpa=FT,
    softening=Softening.LINEAR,
)


def _bar(*, by_force: bool = True) -> CrackingBody3D:
    if by_force:
        return CrackingBody3D(
            BAR,
            COHESIVE,
            dirichlet_bcs=[
                _held("x_min", "x"),
                _held("y_min", "y"),
                _held("z_min", "z"),
            ],
            traction_bcs=[TractionBC3D("pull", ("x_max",), (1.0, 0.0, 0.0))],
            intact=AWAY,
        )
    return CrackingBody3D(
        BAR,
        COHESIVE,
        dirichlet_bcs=[_held("x_min"), _held("x_max", "x", [1.0])],
        intact=AWAY,
    )


PLATE = make_brick_tet4_mesh(20.0, 20.0, 2.0, 20, 20, 1)


def _slit(mesh: CanonicalMesh3D = PLATE) -> np.ndarray:
    at = np.asarray(mesh.nodes)
    return ((np.abs(at[:, 1] - 10.0) < 0.1) & (at[:, 0] < 8.1)).astype(float)


def _plate(mesh: CanonicalMesh3D = PLATE) -> CrackingBody3D:
    return CrackingBody3D(
        mesh,
        CrackLaw(E_MPA, 0.2, GC, 2.0),
        dirichlet_bcs=[_held("y_min"), _held("y_max", "xyz", [0.0, 1.0, 0.0])],
    )


def _follow(path: CrackPath3D) -> CrackPath3D:
    while not path.finished and path.advance():
        pass
    return path


@pytest.mark.parametrize("by_force", [True, False])
def test_a_bar_breaks_at_its_strength_and_takes_the_energy_of_a_crack(
    by_force: bool,
) -> None:
    path = _follow(
        CrackPath3D(_bar(by_force=by_force), CrackGrowthConfig(follow_until=0.1))
    )
    report = path.report()
    assert report.status is SolveStatus.CONVERGED and path.finished
    assert report.energy_balance_error_rel is not None
    assert report.energy_balance_error_rel < 1.0e-3
    peak = path.peak
    assert peak is not None
    # 2 x 2 mm at 3 MPa. A step that counts as solved too early gives far more.
    assert peak.load_n == pytest.approx(12.0, rel=3.0e-3)
    # Nearly all of what a full crack through the section takes.
    assert 0.9 * 4.0 < path.points[-1].crack_area_mm2 < 1.02 * 4.0
    assert not np.any(path.damage[AWAY])
    assert np.max(path.damage) > 0.9


def test_a_long_first_step_notices_when_it_went_past_the_highest_load() -> None:
    path = CrackPath3D(_bar(by_force=False), long_first_step=True)
    assert path.advance() and not path.began_past_peak
    assert path.points[0].load_n < 11.9  # and the bar holds 12
    assert path.advance() and path.began_past_peak


def test_a_path_goes_back_where_the_part_snaps() -> None:
    path = _follow(CrackPath3D(_plate(), CrackGrowthConfig(), cracked=_slit()))
    assert path.report().converged
    moved = [p.displacement_mm for p in path.points]
    crack = [p.crack_energy_n_mm for p in path.points]
    assert np.all(np.diff(crack) > 0.0)
    assert moved[-1] < 1.01 * max(moved)
    # Work put in is what the part stores and what the crack took, at every step.
    for p in path.points:
        kept = p.elastic_energy_n_mm + p.crack_energy_n_mm
        assert p.work_n_mm == pytest.approx(kept, rel=2.0e-3)
    # It starts from the slit as it was, spread over the length scale, and never heals.
    assert np.all(path.damage >= path.damage_at_start)
    assert path.damage_at_start.min() >= 0.0


@pytest.mark.parametrize("model", [CrackModel.AT1, CrackModel.COHESIVE])
def test_the_other_models_lead_through_the_plate_too(model: CrackModel) -> None:
    law = CrackLaw(
        E_MPA,
        0.2,
        GC,
        2.0,
        model,
        tensile_strength_mpa=8.0 if model is CrackModel.COHESIVE else None,
    )
    body = CrackingBody3D(
        PLATE,
        law,
        dirichlet_bcs=[_held("y_min"), _held("y_max", "xyz", [0.0, 1.0, 0.0])],
    )
    path = _follow(CrackPath3D(body, CrackGrowthConfig(), cracked=_slit()))
    assert path.report().converged and path.peak is not None
    # Not more than the section that is left carries at the strength of the material.
    left = 12.0 * 2.0
    assert 0.6 * left < path.peak.load_n / law.strength_mpa < left
    last = path.points[-1]
    assert last.work_n_mm == pytest.approx(
        last.elastic_energy_n_mm + last.crack_energy_n_mm, rel=2.0e-3
    )


def test_loads_in_steps_lead_to_the_same_highest_load() -> None:
    body = _plate()
    path = _follow(CrackPath3D(body, CrackGrowthConfig(), cracked=_slit()))
    assert path.peak is not None
    highest = {}
    for method in LoadMethod:
        u, d, loads = body.moved.copy(), path.damage_at_start, []
        for factor in np.linspace(0.7, 1.2, 9) * path.peak.load_factor:
            now = settle(body, u, d, d, float(factor), method=method)
            assert now.converged and now.linear_solves > 0
            assert np.all(now.damage >= d)
            u, d = now.displacement, now.damage
            loads.append(2.0 * factor * body.elastic_energy(u, d)[0])
        highest[method] = max(loads)
    assert highest[LoadMethod.MONOLITHIC] == pytest.approx(
        highest[LoadMethod.STAGGERED], rel=1.0e-3
    )
    assert highest[LoadMethod.STAGGERED] == pytest.approx(path.peak.load_n, rel=0.01)


def test_too_few_turns_are_not_a_solution() -> None:
    body = _plate()
    for method in LoadMethod:
        now = settle(
            body, body.moved, _slit(), _slit(), 0.012, method=method, max_turns=2
        )
        assert not now.converged and now.failure is None and now.turns == 2


def test_a_finer_mesh_takes_the_path_over() -> None:
    path = CrackPath3D(_plate(), CrackGrowthConfig(), cracked=_slit())
    for _ in range(4):
        assert path.advance()
    before = path.points[-1]

    def wanted(centers: np.ndarray) -> np.ndarray:
        near = np.abs(centers[:, 1] - 10.0) < 3.0
        return np.where(near & (centers[:, 0] > 6.0), 0.8, np.inf)

    finer, parents = refine_with_parents(PLATE, wanted, max_nodes=20_000)
    assert len(finer.nodes) == len(PLATE.nodes) + len(parents)
    energy = path.points[-1].crack_energy_n_mm
    path.move_to(_plate(finer), parents)
    assert path.advance()
    after = path.points[-1]
    assert after.crack_energy_n_mm > energy
    assert after.load_n == pytest.approx(before.load_n, rel=0.12)
    with pytest.raises(ValueError, match="does not belong"):
        path.move_to(_plate(), parents)


def test_a_path_that_is_stopped_says_whether_the_highest_load_is_known() -> None:
    path = CrackPath3D(_plate(), CrackGrowthConfig(), cracked=_slit())
    assert path.advance()
    path.stop_here("enough")
    report = path.report()
    assert report.status is SolveStatus.PARTIAL_LOAD_PATH
    assert report.stopped_by is StopCause.LOAD_LIMITED and report.reason == "enough"
    assert not path.advance()

    path = CrackPath3D(_plate(), CrackGrowthConfig(), cracked=_slit())
    while not path.peak_passed:
        assert path.advance()
    path.stop_here("enough")
    assert path.report().converged and path.ended_early == "enough"


def test_a_path_ends_in_time_and_after_its_steps() -> None:
    late = CrackGrowthConfig(stop_at=time.perf_counter() - 1.0)
    path = CrackPath3D(_plate(), late, cracked=_slit())
    assert not path.advance()
    assert path.report().stopped_by is StopCause.TIME_LIMIT
    path = CrackPath3D(_plate(), CrackGrowthConfig(max_steps=2), cracked=_slit())
    _follow(path)
    assert len(path.points) == 2 and "2 steps" in str(path.report().reason)


def test_a_step_that_never_settles_ends_the_path_and_says_so() -> None:
    impatient = CrackGrowthConfig(max_turns=2, damage_tolerance=1.0e-9)
    path = CrackPath3D(_plate(), impatient, cracked=_slit())
    before = path.damage
    _follow(path)
    report = path.report()
    assert not path.points and not report.converged
    assert report.stopped_by is StopCause.MAX_ITER
    assert "did not settle in 2 turns" in str(report.reason)
    assert path.damage is before  # nothing of the steps that failed is kept
    assert report.total_iterations > 2 and report.cutbacks > 0


def test_nothing_cracks_under_pressure_from_all_sides() -> None:
    cube = make_brick_tet4_mesh(2.0, 2.0, 2.0)
    body = CrackingBody3D(
        cube,
        CrackLaw(E_MPA, 0.2, GC, 1.0, CrackModel.AT1),
        dirichlet_bcs=[_held("x_min", "x"), _held("y_min", "y"), _held("z_min", "z")],
        traction_bcs=[
            TractionBC3D("x", ("x_max",), (-1.0, 0.0, 0.0)),
            TractionBC3D("y", ("y_max",), (0.0, -1.0, 0.0)),
            TractionBC3D("z", ("z_max",), (0.0, 0.0, -1.0)),
        ],
    )
    path = CrackPath3D(body)
    assert not path.advance() and path.peak is None
    report = path.report()
    assert report.stopped_by is StopCause.REFUSED
    assert "no load on this part opens a crack" in str(report.reason)


def test_forces_are_the_derivative_of_the_energy() -> None:
    body = _plate()
    rng = np.random.default_rng(5)
    u = 1.0e-3 * rng.normal(size=3 * len(body.nodes))
    d = rng.uniform(0.0, 0.9, size=len(body.nodes))
    way = rng.normal(size=len(u))
    forces, tangent = body.internal_forces(u, d, with_tangent=True)
    assert tangent is not None
    step = 1.0e-7
    ends = [body.elastic_energy(u + s * step * way, d)[0] for s in (1, -1)]
    assert forces @ way == pytest.approx((ends[0] - ends[1]) / (2 * step), rel=1.0e-5)
    # The stress is homogeneous of degree one, so the tangent gives it back.
    np.testing.assert_allclose(tangent @ u, forces, rtol=1.0e-8, atol=1.0e-8)
    out = rng.normal(size=len(d))
    ends = [body.crack_energy(d + s * step * out) for s in (1, -1)]
    assert body.surface_slope(d) @ out == pytest.approx(
        (ends[0] - ends[1]) / (2 * step), rel=1.0e-5
    )


def test_a_body_says_what_it_can_not_take() -> None:
    held = [_held("x_min")]
    pull = [TractionBC3D("pull", ("x_max",), (1.0, 0.0, 0.0))]
    with pytest.raises(ValueError, match="TET4"):
        CrackingBody3D(
            make_brick_tet10_mesh(2.0, 2.0, 2.0),
            COHESIVE,
            dirichlet_bcs=held,
            traction_bcs=pull,
        )
    with pytest.raises(ValueError, match="either loads or supports that move"):
        CrackingBody3D(BAR, COHESIVE, dirichlet_bcs=held)
    with pytest.raises(ValueError, match="needs supports"):
        CrackingBody3D(BAR, COHESIVE, dirichlet_bcs=[], traction_bcs=pull)
    with pytest.raises(ValueError, match="between 0 and 1"):
        CrackPath3D(_bar(), cracked=np.full(len(BAR.nodes), 2.0))
    for wrong in (
        {"damage_tolerance": 0.0},
        {"follow_until": 1.0},
        {"max_turns": 1},
    ):
        with pytest.raises(ValueError, match="must"):
            CrackGrowthConfig(**wrong)  # type: ignore[arg-type]
