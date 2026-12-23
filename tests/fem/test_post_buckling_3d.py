"""Buckling and what comes after it, on solid parts with a known answer."""

from __future__ import annotations

import json
import math
from dataclasses import replace

import numpy as np
import pytest

from piginot.contracts import MaterialSpec, Quantity, Unit
from piginot.contracts.convergence import SolveStatus
from piginot.fem.backend_3d import (
    DirichletBC3D,
    FemRequest3D,
    TorchFemBackend3D,
    TractionBC3D,
)
from piginot.fem.linear_solvers import LinearSolverConfig
from piginot.fem.post_buckling_3d import (
    PathEnd,
    PostBuckling3DResult,
    PostBucklingConfig,
    solve_3d_post_buckling,
)
from piginot.geometry.mesh3d import CanonicalMesh3D, make_brick_tet10_mesh

E_MPA = 2000.0
HELD = (0.0, 0.0, 0.0)


def _material() -> MaterialSpec:
    return MaterialSpec(
        name="plastic",
        model="compressible_neo_hookean",
        properties={
            "elastic_modulus": Quantity(E_MPA, Unit.MPA).to_canonical(),
            "poisson_ratio": Quantity(0.3, Unit.ONE).to_canonical(),
        },
    )


def _arch() -> CanonicalMesh3D:
    """A shallow clamped arch: 200 mm span, 10 mm rise, 3 mm thick."""
    flat = make_brick_tet10_mesh(200.0, 3.0, 6.0, nx=12, ny=1, nz=1)
    nodes = np.asarray(flat.nodes)
    nodes[:, 1] += 10.0 * np.sin(math.pi * nodes[:, 0] / 200.0)
    return replace(flat, nodes=tuple(map(tuple, nodes.tolist())))


ARCH_SUPPORTS = (DirichletBC3D("ends", ("x_min", "x_max"), ("x", "y", "z"), HELD),)
ARCH_LOAD_MPA = 0.01


def _arch_load(factor: float = 1.0) -> tuple[TractionBC3D, ...]:
    return (TractionBC3D("push", ("y_max",), (0.0, -ARCH_LOAD_MPA * factor, 0.0)),)


@pytest.fixture(scope="module")
def snapped_arch() -> PostBuckling3DResult:
    return solve_3d_post_buckling(
        _arch(),
        _material(),
        dirichlet_bcs=ARCH_SUPPORTS,
        traction_bcs=_arch_load(),
        config=PostBucklingConfig(max_load_factor=2.0),
    )


def test_an_arch_snaps_through_and_carries_load_again(
    snapped_arch: PostBuckling3DResult,
) -> None:
    res = snapped_arch
    assert res.converged
    assert res.convergence.status in (
        SolveStatus.CONVERGED,
        SolveStatus.CONVERGED_WITH_CUTBACKS,
    )
    assert res.ended_by is PathEnd.LOAD
    assert res.limit_index is not None and res.limit_load_factor is not None
    load = np.asarray([p.load_factor for p in res.path])
    top = res.limit_index
    # Up to the limit load, down through the unstable branch, and up beyond it again.
    assert np.all(np.diff(load[: top + 1]) > 0.0)
    assert np.min(load[top:]) < 0.6 * res.limit_load_factor
    assert load[-1] >= 2.0 > res.limit_load_factor
    assert res.limit_load_factor == pytest.approx(load[top], rel=0.02)
    # It hangs below its supports in the end: it moved by more than its rise.
    assert res.path[-1].max_displacement_mm > 10.0
    assert res.limit_state is not None
    assert res.limit_state.point_index == top
    assert res.end_state.point_index == len(res.path) - 1


def test_the_work_of_the_load_is_stored_in_the_arch(
    snapped_arch: PostBuckling3DResult,
) -> None:
    assert snapped_arch.energy_balance_error_rel < 0.01
    assert snapped_arch.convergence.energy_balance_error_rel == (
        snapped_arch.energy_balance_error_rel
    )


def test_the_limit_load_is_where_a_load_controlled_solve_stops_following(
    snapped_arch: PostBuckling3DResult,
) -> None:
    """The ordinary solver knows nothing of arc lengths, so it checks the limit load."""
    limit = snapped_arch.limit_load_factor
    assert limit is not None
    bent = np.asarray(_arch().nodes) + snapped_arch.imperfection_shape_mm
    mesh = replace(_arch(), nodes=tuple(map(tuple, bent.tolist())))

    def _load(factor: float) -> float:
        result = TorchFemBackend3D().solve(
            FemRequest3D(
                request_id="arch",
                mesh=mesh,
                material=_material(),
                dirichlet_bcs=ARCH_SUPPORTS,
                traction_bcs=_arch_load(factor),
                load_steps=10,
                solver_tolerance=1.0e-6,
            )
        )
        return result.max_displacement_mm if result.converged else math.inf

    path = snapped_arch.path[: (snapped_arch.limit_index or 0) + 1]
    expected = np.interp(
        0.97 * limit,
        [p.load_factor for p in path],
        [p.max_displacement_mm for p in path],
    )
    assert _load(0.97 * limit) == pytest.approx(expected, rel=0.03)
    # Just above it there is no equilibrium left near the arch as it was.
    assert _load(1.03 * limit) > 5.0 * expected


def test_a_bent_column_reaches_the_euler_load_and_goes_on_carrying() -> None:
    length, thin, wide = 100.0, 4.0, 5.0
    euler_n = math.pi**2 * E_MPA * (wide * thin**3 / 12.0) / (4.0 * length**2)
    res = solve_3d_post_buckling(
        make_brick_tet10_mesh(length, thin, wide, nx=16, ny=1, nz=1),
        _material(),
        dirichlet_bcs=(DirichletBC3D("foot", ("x_min",), ("x", "y", "z"), HELD),),
        traction_bcs=(
            TractionBC3D("press", ("x_max",), (-euler_n / (thin * wide), 0.0, 0.0)),
        ),
        config=PostBucklingConfig(max_displacement_mm=30.0),
    )
    assert res.converged
    assert res.total_load_n == pytest.approx(euler_n)
    assert res.linear_buckling_factor == pytest.approx(1.0, rel=0.02)
    assert res.imperfection_mm == pytest.approx(0.1)
    # A column has no limit load: it bends out at the Euler load and holds it.
    assert res.limit_load_factor is None and res.limit_state is None
    assert res.ended_by is PathEnd.DISPLACEMENT
    bent = [p.load_factor for p in res.path if p.max_displacement_mm > 5.0]
    assert min(bent) == pytest.approx(1.0, abs=0.03)
    # The elastica: a cantilever whose tip moved sideways by 0.3 of its length carries
    # about 3 to 5 % more than the Euler load.
    assert 1.02 < res.path[-1].load_factor < 1.06
    assert res.energy_balance_error_rel < 0.01


def test_a_stocky_part_reaches_its_load_without_buckling() -> None:
    res = solve_3d_post_buckling(
        make_brick_tet10_mesh(10.0, 5.0, 5.0, nx=2, ny=1, nz=1),
        _material(),
        dirichlet_bcs=(DirichletBC3D("foot", ("x_min",), ("x", "y", "z"), HELD),),
        traction_bcs=(TractionBC3D("pull", ("x_max",), (10.0, 0.0, 0.0)),),
        config=PostBucklingConfig(max_load_factor=1.0),
    )
    assert res.converged and res.ended_by is PathEnd.LOAD
    assert res.limit_load_factor is None
    # Hooke: 10 MPa on a 2000 MPa part of 10 mm.
    at_load = np.interp(
        1.0,
        [p.load_factor for p in res.path],
        [p.load_displacement_mm for p in res.path],
    )
    assert at_load == pytest.approx(0.05, rel=0.05)


def test_multigrid_follows_the_path_past_the_limit_load(
    snapped_arch: PostBuckling3DResult,
) -> None:
    """The tangents there have a negative eigenvalue, which plain CG can not solve."""
    pytest.importorskip("pyamg")
    assert snapped_arch.limit_index is not None
    steps = snapped_arch.limit_index + 4
    res = solve_3d_post_buckling(
        _arch(),
        _material(),
        dirichlet_bcs=ARCH_SUPPORTS,
        traction_bcs=_arch_load(),
        config=PostBucklingConfig(max_steps=steps),
        linear_solver=LinearSolverConfig(direct_dof_threshold=0, rtol=1.0e-7),
    )
    assert [p.load_factor for p in res.path] == pytest.approx(
        [p.load_factor for p in snapped_arch.path[: steps + 1]], rel=1.0e-4
    )


def test_running_out_of_steps_is_not_reported_as_reaching_the_load() -> None:
    res = solve_3d_post_buckling(
        _arch(),
        _material(),
        dirichlet_bcs=ARCH_SUPPORTS,
        traction_bcs=_arch_load(),
        config=PostBucklingConfig(max_steps=4),
    )
    assert res.ended_by is PathEnd.STEPS
    assert len(res.path) == 5
    assert res.limit_load_factor is None


def test_the_document_is_plain_json(snapped_arch: PostBuckling3DResult) -> None:
    doc = json.loads(json.dumps(snapped_arch.document(), allow_nan=False))
    path = doc["path"]
    assert {len(v) for v in path.values()} == {len(snapped_arch.path)}
    assert path["load_n"][-1] == pytest.approx(
        path["load_factor"][-1] * ARCH_LOAD_MPA * 200.0 * 6.0, rel=0.02
    )
    assert doc["ended_by"] == "load"
    assert doc["convergence"]["converged"] is True


def test_a_part_without_a_load_or_with_a_moving_support_is_refused() -> None:
    with pytest.raises(ValueError, match="load is needed"):
        solve_3d_post_buckling(
            _arch(), _material(), dirichlet_bcs=ARCH_SUPPORTS, traction_bcs=()
        )
    with pytest.raises(ValueError, match="zero"):
        solve_3d_post_buckling(
            _arch(),
            _material(),
            dirichlet_bcs=(DirichletBC3D("push", ("x_max",), ("x",), (-1.0,)),),
            traction_bcs=_arch_load(),
        )


@pytest.mark.parametrize(
    "wrong",
    [
        {"imperfection_mm": -1.0},
        {"max_displacement_mm": 0.0},
        {"max_load_factor": math.inf},
        {"max_steps": 0},
    ],
)
def test_settings_that_make_no_sense_are_refused(wrong: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        PostBucklingConfig(**wrong)  # type: ignore[arg-type]
