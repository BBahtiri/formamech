"""The 3D solid solver against answers that are known without it.

Patch tests: a mesh of any shape has to reproduce a uniform deformation exactly. Cook's
membrane: bending and shear in a tapered panel, small load against the published value
and large load against the 2D plane-stress solver, which shares no assembly with it.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch
from scipy.optimize import brentq  # type: ignore[import-untyped]

from campaigns.vvuq_suite import cooks_membrane_mesh
from piginot.contracts import (
    BoundaryConditionSpec,
    ExecutionProfile,
    LoadSpec,
    MaterialSpec,
    Quantity,
    Unit,
)
from piginot.fem import FemRequest, FemSolverConfig, ScikitFemBackend
from piginot.fem.backend_3d import (
    DirichletBC3D,
    FemRequest3D,
    FemResult3D,
    TorchFemBackend3D,
    TractionBC3D,
)
from piginot.fem.linear_solvers import (
    LinearSolverConfig,
    LinearSolverMethod,
    is_pyamg_available,
)
from piginot.fem.tangent_assembly_3d import TangentPattern3D, assemble_hyperelastic_3d
from piginot.geometry.mesh3d import (
    TET10_EDGE_PAIRS,
    CanonicalMesh3D,
    CellType3D,
    make_brick_tet4_mesh,
    make_brick_tet10_mesh,
)
from piginot.physics import first_piola

SIZE = (3.0, 2.0, 2.5)

needs_pyamg = pytest.mark.skipif(
    not is_pyamg_available(), reason="multigrid needs the 'scale' extra"
)


def _neo_hookean(modulus_mpa: float, poisson: float) -> MaterialSpec:
    return MaterialSpec(
        name="benchmark",
        model="compressible_neo_hookean",
        properties={
            "elastic_modulus": Quantity(modulus_mpa, Unit.MPA).to_canonical(),
            "poisson_ratio": Quantity(poisson, Unit.ONE).to_canonical(),
        },
    )


MATERIAL = _neo_hookean(10.0, 0.35)


def _distorted_brick(cell_type: CellType3D) -> CanonicalMesh3D:
    """A block whose inner corners are moved about, so no two elements are alike."""
    make = (
        make_brick_tet4_mesh if cell_type is CellType3D.TET4 else make_brick_tet10_mesh
    )
    mesh = make(*SIZE, nx=3, ny=3, nz=3)
    nodes = np.asarray(mesh.nodes)
    n_corners = 4**3
    corners = nodes[:n_corners].copy()
    inside = np.all((corners > 1e-9) & (corners < np.asarray(SIZE) - 1e-9), axis=1)
    rng = np.random.default_rng(7)
    corners[inside] += rng.uniform(-0.15, 0.15, size=(int(inside.sum()), 3))
    nodes[:n_corners] = corners
    if cell_type is CellType3D.TET10:
        for cell in mesh.cells:
            for middle, (a, b) in zip(cell[4:], TET10_EDGE_PAIRS, strict=True):
                nodes[middle] = 0.5 * (nodes[cell[a]] + nodes[cell[b]])
    return replace(mesh, nodes=tuple(map(tuple, nodes.tolist())))


@pytest.fixture(params=[CellType3D.TET4, CellType3D.TET10], ids=["tet4", "tet10"])
def brick(request: pytest.FixtureRequest) -> CanonicalMesh3D:
    return _distorted_brick(request.param)


def _solve(
    mesh: CanonicalMesh3D,
    material: MaterialSpec,
    supports: tuple[DirichletBC3D, ...],
    loads: tuple[TractionBC3D, ...] = (),
    *,
    load_steps: int = 2,
    linear_solver: LinearSolverConfig | None = None,
) -> FemResult3D:
    result = TorchFemBackend3D().solve(
        FemRequest3D(
            request_id="benchmark",
            mesh=mesh,
            material=material,
            dirichlet_bcs=supports,
            traction_bcs=loads,
            load_steps=load_steps,
            solver_tolerance=1.0e-9,
            linear_solver=linear_solver,
        )
    )
    assert result.converged, result.reason
    return result


def _face(tag: str, direction: str, value_mm: float) -> DirichletBC3D:
    return DirichletBC3D(f"{tag}-{direction}", (tag,), (direction,), (value_mm,))


def test_a_uniform_large_stretch_is_reproduced_exactly(brick: CanonicalMesh3D) -> None:
    """25 % longer, 10 % and 5 % thinner, prescribed on the faces only."""
    stretch = np.array([1.25, 0.90, 0.95])
    supports = tuple(
        _face(f"{axis}_{side}", axis, value)
        for axis, length, factor in zip("xyz", SIZE, stretch, strict=True)
        for side, value in (("min", 0.0), ("max", (factor - 1.0) * length))
    )
    result = _solve(brick, MATERIAL, supports)

    exact = np.asarray(brick.nodes) * (stretch - 1.0)
    assert np.max(np.abs(result.nodal_displacement - exact)) < 1.0e-9
    spread = np.ptp(result.nodal_von_mises_mpa)
    assert spread < 1.0e-8 * result.peak_von_mises_mpa


def test_a_uniform_pull_gives_the_stretch_of_a_single_point(
    brick: CanonicalMesh3D,
) -> None:
    """The faces carry a dead load; the sides are free to contract."""
    pull_mpa = 3.0

    def _stress(along: float, across: float) -> torch.Tensor:
        gradient = torch.diag(
            torch.tensor([along, across, across], dtype=torch.float64)
        )
        return first_piola(gradient, MATERIAL)

    def _across(along: float) -> float:
        free = brentq(lambda s: float(_stress(along, s)[1, 1]), 0.5, 1.2, xtol=1e-14)
        return float(free)

    along = float(
        brentq(
            lambda s: float(_stress(s, _across(s))[0, 0]) - pull_mpa,
            1.0,
            2.0,
            xtol=1e-14,
        )
    )
    stretch = np.array([along, _across(along), _across(along)])
    assert along > 1.25  # far outside the linear range

    result = _solve(
        brick,
        MATERIAL,
        tuple(_face(f"{axis}_min", axis, 0.0) for axis in "xyz"),
        (TractionBC3D("pull", ("x_max",), (pull_mpa, 0.0, 0.0)),),
    )
    exact = np.asarray(brick.nodes) * (stretch - 1.0)
    assert np.max(np.abs(result.nodal_displacement - exact)) < 1.0e-8


def test_no_inner_node_feels_a_force_in_a_uniform_shear_and_turn(
    brick: CanonicalMesh3D,
) -> None:
    """Any uniform gradient: what one element takes from an inner node others give back."""
    angle = 0.7
    turn = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    gradient = turn @ np.array([[1.1, 0.4, 0.0], [0.0, 0.9, -0.2], [0.1, 0.0, 1.05]])
    nodes = np.asarray(brick.nodes)
    cells, shape_gradients, volumes, _ = TorchFemBackend3D()._element_geometry(brick)
    force, tangent, stress, _, energy, min_det = assemble_hyperelastic_3d(
        (nodes @ (gradient - np.eye(3)).T).reshape(-1),
        cells,
        shape_gradients,
        volumes,
        TangentPattern3D.from_cells(cells, len(nodes)),
        MATERIAL,
    )
    on_surface = np.any((nodes < 1e-9) | (nodes > np.asarray(SIZE) - 1e-9), axis=1)
    forces = force.reshape(-1, 3)
    assert np.any(~on_surface)
    assert np.max(np.abs(forces[~on_surface])) < 1.0e-12 * np.max(np.abs(forces))

    expected = first_piola(torch.from_numpy(gradient), MATERIAL).numpy()
    np.testing.assert_allclose(stress, np.broadcast_to(expected, stress.shape))
    # Whatever the elements do, the surface forces add up to stress times volume.
    np.testing.assert_allclose(
        forces.T @ nodes, expected * np.prod(SIZE), rtol=0.0, atol=1e-10
    )
    assert min_det == pytest.approx(np.linalg.det(gradient), rel=1e-12)
    assert energy > 0.0
    assert abs(tangent - tangent.T).max() < 1e-12 * abs(tangent).max()


# --- Cook's membrane ------------------------------------------------------------------

PANEL_TIP = (48.0, 52.0)  # the middle of the loaded edge
THICKNESS_MM = 1.0


def _cooks_panel(n: int) -> CanonicalMesh3D:
    """The tapered panel, one element thick: its back face is a symmetry plane."""
    unit = make_brick_tet10_mesh(1.0, 1.0, THICKNESS_MM, nx=n, ny=n, nz=1)
    nodes = np.asarray(unit.nodes)
    s, t = nodes[:, 0].copy(), nodes[:, 1].copy()
    nodes[:, 0] = 48.0 * s
    nodes[:, 1] = 44.0 * s + t * (44.0 * (1.0 - s) + 16.0 * s)
    return replace(unit, nodes=tuple(map(tuple, nodes.tolist())))


def _tip(points: np.ndarray, displacement: np.ndarray) -> np.ndarray:
    distance = np.linalg.norm(points[:, :2] - np.asarray(PANEL_TIP), axis=1)
    if points.shape[1] == 3:
        distance = distance + np.abs(points[:, 2])
    nearest = int(np.argmin(distance))
    assert distance[nearest] < 1.0e-9
    return np.asarray(displacement[nearest][:2])


def _solve_cook(
    n: int,
    material: MaterialSpec,
    shear_mpa: float,
    *,
    load_steps: int,
    linear_solver: LinearSolverConfig | None = None,
) -> FemResult3D:
    return _solve(
        _cooks_panel(n),
        material,
        (
            DirichletBC3D("clamp", ("x_min",), ("x", "y"), (0.0, 0.0)),
            _face("z_min", "z", 0.0),
        ),
        (TractionBC3D("shear", ("x_max",), (0.0, shear_mpa, 0.0)),),
        load_steps=load_steps,
        linear_solver=linear_solver,
    )


def test_cooks_membrane_reaches_the_published_deflection() -> None:
    """23.91 mm for E = 1, nu = 1/3 and unit force, in the limit of a small load."""
    force = 1.0e-4
    result = _solve_cook(
        8,
        _neo_hookean(1.0, 1.0 / 3.0),
        force / (16.0 * THICKNESS_MM),
        load_steps=1,
    )
    tip = _tip(np.asarray(_cooks_panel(8).nodes), result.nodal_displacement)
    assert tip[1] / force == pytest.approx(23.91, rel=0.01)


@pytest.mark.parametrize(
    "linear_solver",
    [
        None,
        pytest.param(
            LinearSolverConfig(
                method=LinearSolverMethod.PCG_AMG, allow_fallback_to_direct=False
            ),
            marks=needs_pyamg,
        ),
    ],
    ids=["default", "multigrid"],
)
def test_cooks_membrane_agrees_with_the_2d_solver_at_large_strain(
    linear_solver: LinearSolverConfig | None,
) -> None:
    """The tip moves by 18 mm, more than the panel is deep there."""
    n, shear_mpa, load_steps = 8, 0.0625, 5
    material = _neo_hookean(1.0985, 0.3)
    result = _solve_cook(
        n, material, shear_mpa, load_steps=load_steps, linear_solver=linear_solver
    )
    tip = _tip(np.asarray(_cooks_panel(n).nodes), result.nodal_displacement)

    def _mm(value: float) -> object:
        return Quantity(value, Unit.MM).to_canonical()

    flat = ScikitFemBackend().solve_many(
        (
            FemRequest(
                request_id="cook-2d",
                mesh=cooks_membrane_mesh(nx=n, ny=n),
                material=material,
                boundary_conditions=(
                    BoundaryConditionSpec(
                        name="clamp",
                        boundary_tag="left",
                        kind="dirichlet",
                        components=("x", "y"),
                        values=(_mm(0.0), _mm(0.0)),  # type: ignore[arg-type]
                    ),
                ),
                loads=(
                    LoadSpec(
                        name="shear",
                        kind="traction",
                        boundary_tag="right",
                        components=("x", "y"),
                        values=(
                            Quantity(0.0, Unit.MPA).to_canonical(),
                            Quantity(shear_mpa, Unit.MPA).to_canonical(),
                        ),
                    ),
                ),
                qois=(),
                config=FemSolverConfig(
                    element_order=2,
                    solver_tolerance=1.0e-9,
                    max_newton_iterations=25,
                    load_steps=load_steps,
                ),
                execution_profile=ExecutionProfile(
                    python_version="3.12",
                    library_versions={},
                    blas_threads=1,
                    device="cpu",
                    dtype="float64",
                    rng_algorithm="none",
                    seed=0,
                ),
            ),
        )
    )[0]
    assert flat.success and flat.result is not None
    reference = _tip(
        np.asarray(flat.result.displacement_dof_coordinates),
        np.asarray(flat.result.displacement),
    )
    assert float(np.linalg.norm(reference)) > 16.0
    np.testing.assert_allclose(tip, reference, rtol=2.0e-3)
    assert result.total_strain_energy_n_mm / THICKNESS_MM == pytest.approx(
        flat.result.total_strain_energy, rel=1.0e-3
    )
