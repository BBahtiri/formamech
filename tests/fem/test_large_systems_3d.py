"""What lets the 3D solvers grow: block assembly, multigrid and reused tangents."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.sparse import csr_matrix, eye, random  # type: ignore[import-untyped]
from scipy.sparse.linalg import eigsh, spsolve  # type: ignore[import-untyped]

import piginot.fem.linear_solvers as linear_solvers
from piginot.certify.part_check import neo_hookean_material_spec
from piginot.fem.backend_3d import (
    DirichletBC3D,
    FemRequest3D,
    TorchFemBackend3D,
    TractionBC3D,
)
from piginot.fem.linear_solvers import (
    DisplacementUnknowns,
    FactoredTangent,
    LinearSolverConfig,
    LinearSolverMethod,
    SingularTangentError,
    TangentSequence,
    is_pyamg_available,
    solve_linear_system,
)
from piginot.fem.tangent_assembly_3d import (
    TangentPattern3D,
    assemble_hyperelastic_3d,
    rounding_of_internal_forces,
    typical_element_size,
)
from piginot.geometry.mesh3d import CanonicalMesh3D, make_brick_tet10_mesh

needs_pyamg = pytest.mark.skipif(
    not is_pyamg_available(), reason="multigrid needs the 'scale' extra"
)


class _Assembled:
    """Tangent of a block at a displacement, and what is needed to solve with it."""

    def __init__(self, mesh: CanonicalMesh3D, modulus_mpa: float = 10.0) -> None:
        self.nodes = np.asarray(mesh.nodes, dtype=np.float64)
        self.material = neo_hookean_material_spec(modulus_mpa, 0.3)
        cells, self.gradients, self.weights, _ = TorchFemBackend3D()._element_geometry(
            mesh
        )
        self.cells = cells
        self.pattern = TangentPattern3D.from_cells(cells, len(self.nodes))

    def at(self, displacement: np.ndarray) -> tuple[np.ndarray, csr_matrix, float]:
        force, tangent, _, _, energy, _ = assemble_hyperelastic_3d(
            displacement,
            self.cells,
            self.gradients,
            self.weights,
            self.pattern,
            self.material,
        )
        return force, tangent, energy

    def held_at_the_end(self, *, sliding: bool) -> tuple[csr_matrix, np.ndarray]:
        """The tangent without load, and the unknowns once one end is supported."""
        held = np.zeros((len(self.nodes), 3), dtype=bool)
        end = self.nodes[:, 0] < 1.0e-9
        held[end] = True
        if sliding:
            held[end] = [True, False, False]
            held[self.nodes[:, 1] < 1.0e-9, 1] = True
            held[self.nodes[:, 2] < 1.0e-9, 2] = True
        free = np.flatnonzero(~held.reshape(-1))
        _, tangent, _ = self.at(np.zeros(self.nodes.size))
        return tangent[free][:, free].tocsr(), free


def _bar(n: int) -> _Assembled:
    return _Assembled(make_brick_tet10_mesh(4.0, 1.0, 1.0, nx=4 * n, ny=n, nz=n))


def test_force_and_tangent_are_the_derivatives_of_the_energy() -> None:
    part = _bar(1)
    rng = np.random.default_rng(3)
    u = rng.uniform(-0.03, 0.03, part.nodes.size)
    direction = rng.standard_normal(u.size)
    force, tangent, _ = part.at(u)
    h = 1.0e-6
    ahead, behind = part.at(u + h * direction), part.at(u - h * direction)
    assert (ahead[2] - behind[2]) / (2 * h) == pytest.approx(
        float(force @ direction), rel=1.0e-7
    )
    np.testing.assert_allclose(
        (ahead[0] - behind[0]) / (2 * h), tangent @ direction, rtol=1e-6, atol=1e-6
    )


def test_an_element_turned_inside_out_has_infinite_energy() -> None:
    part = _bar(1)
    force, tangent, energy = part.at(-2.0 * part.nodes.reshape(-1))
    assert energy == float("inf")
    assert not np.any(force)
    assert tangent.nnz == 0


@needs_pyamg
@pytest.mark.parametrize("sliding", [False, True], ids=["clamped", "sliding"])
def test_multigrid_needs_no_more_iterations_on_a_finer_mesh(sliding: bool) -> None:
    config = LinearSolverConfig(
        method=LinearSolverMethod.PCG_AMG, allow_fallback_to_direct=False
    )
    iterations = []
    for n in (2, 4):
        part = _bar(n)
        tangent, free = part.held_at_the_end(sliding=sliding)
        load = np.tile([0.0, 1.0, 0.0], len(part.nodes))[free]
        x, report = solve_linear_system(
            tangent,
            load,
            config=config,
            is_symmetric=True,
            unknowns=DisplacementUnknowns(part.nodes, free),
        )
        assert report.converged, report.reason
        np.testing.assert_allclose(x, spsolve(tangent.tocsc(), load), rtol=1.0e-6)
        iterations.append(report.iterations)
    # 7 times the unknowns.
    assert iterations[1] < 1.5 * iterations[0]


@needs_pyamg
def test_multigrid_also_serves_a_tangent_that_is_not_symmetric() -> None:
    """Friction, follower loads and thermal coupling make one."""
    part = _bar(2)
    tangent, free = part.held_at_the_end(sliding=True)
    n = tangent.shape[0]
    skew = random(n, n, density=2.0e-4, random_state=5) * float(tangent.max()) * 0.05
    tangent = (tangent + skew - skew.T).tocsr()
    load = np.ones(n)
    x, report = solve_linear_system(
        tangent,
        load,
        config=LinearSolverConfig(
            direct_dof_threshold=0, rtol=1.0e-9, allow_fallback_to_direct=False
        ),
        unknowns=DisplacementUnknowns(part.nodes, free),
    )
    assert report.converged, report.reason
    assert report.method_used is LinearSolverMethod.GMRES_AMG
    np.testing.assert_allclose(x, spsolve(tangent.tocsc(), load), rtol=1.0e-5)


def test_unknowns_must_be_directions_of_nodes_in_order() -> None:
    nodes = np.zeros((2, 3))
    with pytest.raises(ValueError, match="ascending"):
        DisplacementUnknowns(nodes, np.array([2, 1]))
    with pytest.raises(ValueError, match="ascending"):
        DisplacementUnknowns(nodes, np.array([5, 6]))
    with pytest.raises(ValueError, match="shape"):
        DisplacementUnknowns(np.zeros(6), np.array([0]))


class TestFactoredTangent:
    @pytest.mark.parametrize(
        "direct_up_to",
        [15_000, pytest.param(0, marks=needs_pyamg)],
        ids=["direct", "multigrid"],
    )
    def test_solves_past_a_buckling_load(self, direct_up_to: int) -> None:
        """There the tangent has a negative direction, where plain CG may not go."""
        part = _bar(1)
        tangent, free = part.held_at_the_end(sliding=False)
        lowest = float(eigsh(tangent, k=2, sigma=0.0)[0][-1])
        buckled = (tangent - 1.5 * lowest * eye(tangent.shape[0])).tocsr()
        assert np.linalg.eigvalsh(buckled.toarray())[0] < 0.0
        factored = FactoredTangent(
            buckled,
            config=LinearSolverConfig(direct_dof_threshold=direct_up_to),
            unknowns=DisplacementUnknowns(part.nodes, free),
        )
        rng = np.random.default_rng(0)
        for _ in range(2):
            rhs = rng.standard_normal(tangent.shape[0])
            x = factored.solve(rhs)
            assert np.linalg.norm(buckled @ x - rhs) < 1e-8 * np.linalg.norm(rhs)
        assert factored.solves == 2

    def test_a_singular_tangent_is_named(self) -> None:
        with pytest.raises(SingularTangentError):
            FactoredTangent(np.diag([1.0, 0.0, 2.0])).solve(np.ones(3))

    @needs_pyamg
    def test_goes_direct_when_the_iteration_stalls_but_not_on_a_huge_part(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        part = _bar(1)
        tangent, free = part.held_at_the_end(sliding=False)
        unknowns = DisplacementUnknowns(part.nodes, free)
        rhs = np.ones(tangent.shape[0])
        monkeypatch.setattr(
            linear_solvers,
            "_preconditioned_cg",
            lambda *_, **__: (np.zeros_like(rhs), 1, "forced stall"),
        )
        monkeypatch.setattr(
            linear_solvers,
            "_restarted_gmres",
            lambda *_, **__: (np.zeros_like(rhs), 1, "forced stall"),
        )
        small = FactoredTangent(
            tangent,
            config=LinearSolverConfig(direct_dof_threshold=0),
            unknowns=unknowns,
        )
        x = small.solve(rhs)
        assert np.linalg.norm(tangent @ x - rhs) < 1e-8 * np.linalg.norm(rhs)
        huge = FactoredTangent(
            tangent,
            config=LinearSolverConfig(
                direct_dof_threshold=0, direct_fallback_dof_limit=10
            ),
            unknowns=unknowns,
        )
        with pytest.raises(SingularTangentError, match="forced stall"):
            huge.solve(rhs)


def test_a_thin_steel_sheet_is_solved_down_to_its_rounding() -> None:
    """0.2 mm of steel: the residual can not reach 1e-9 N, and need not."""
    mesh = make_brick_tet10_mesh(60.0, 20.0, 0.2, nx=12, ny=4, nz=1)
    result = TorchFemBackend3D().solve(
        FemRequest3D(
            request_id="sheet",
            mesh=mesh,
            material=neo_hookean_material_spec(210_000.0, 0.3),
            dirichlet_bcs=(
                DirichletBC3D("clamp", ("x_min",), ("x", "y", "z"), (0.0, 0.0, 0.0)),
            ),
            traction_bcs=(TractionBC3D("push", ("z_max",), (0.0, 0.0, -2.0e-5)),),
            solver_tolerance=1.0e-9,
        )
    )
    assert result.converged, result.reason
    assert result.max_displacement_mm > 0.2  # more than its own thickness
    part = _Assembled(mesh, 210_000.0)
    u = np.asarray(result.nodal_displacement).reshape(-1)
    _, tangent, _ = part.at(u)
    floor = rounding_of_internal_forces(tangent, u, typical_element_size(part.weights))
    assert 1.0e-9 < floor < 1.0e-5
    assert result.final_residual_norm <= floor


@needs_pyamg
class TestTangentSequence:
    """One multigrid for the tangents of a load history."""

    @pytest.fixture(autouse=True)
    def _multigrid_for_small_parts(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(TangentSequence, "DIRECT_UP_TO", 0)

    def test_keeps_its_multigrid_while_it_serves(self) -> None:
        part = _bar(2)
        tangent, free = part.held_at_the_end(sliding=False)
        solver = TangentSequence(DisplacementUnknowns(part.nodes, free))
        rng = np.random.default_rng(0)
        # Softer from step to step, at random places, as where a metal yields.
        for softer in (1.0, 0.9, 0.7):
            scale = np.sqrt(rng.uniform(softer, 1.0, tangent.shape[0]))
            now = tangent.multiply(scale[:, None]).multiply(scale[None, :]).tocsr()
            rhs = rng.standard_normal(tangent.shape[0])
            x, report = solver.solve(now, rhs, rtol=1.0e-6, is_symmetric=True)
            assert report.converged and not report.used_fallback
            assert np.linalg.norm(now @ x - rhs) <= 1.0e-6 * np.linalg.norm(rhs)
        assert solver.builds == 1

    def test_follows_a_part_that_breaks(self) -> None:
        part = _bar(3)
        middles = part.nodes[np.asarray(part.cells)].mean(axis=1)
        whole = part.weights
        rng = np.random.default_rng(0)
        solver = None
        for reached in (0.0, 0.3, 0.6):  # a cut halfway along, from the side
            broken = (np.abs(middles[:, 0] - 2.0) < 0.2) & (middles[:, 1] < reached)
            left = np.where(broken, 1.0e-5, 1.0)
            part.weights = whole * left[:, None]
            tangent, free = part.held_at_the_end(sliding=False)
            unknowns = DisplacementUnknowns(part.nodes, free)
            rhs = rng.standard_normal(len(free))
            solver = solver or TangentSequence(unknowns)
            x, report = solver.solve(tangent, rhs, rtol=1.0e-6, is_symmetric=True)
            assert np.linalg.norm(tangent @ x - rhs) <= 1.0e-6 * np.linalg.norm(rhs)
            _, anew = TangentSequence(unknowns).solve(
                tangent, rhs, rtol=1.0e-6, is_symmetric=True
            )
            assert report.iterations <= 2 * anew.iterations
        assert solver is not None and solver.builds == 1

    @pytest.mark.parametrize("is_symmetric", [True, False])
    def test_builds_a_new_one_where_the_old_one_does_not_serve(
        self, is_symmetric: bool
    ) -> None:
        part = _bar(2)
        tangent, free = part.held_at_the_end(sliding=False)
        solver = TangentSequence(DisplacementUnknowns(part.nodes, free))
        rhs = np.ones(tangent.shape[0])
        solver.solve(tangent, rhs, rtol=1.0e-6, is_symmetric=is_symmetric)
        # Every other node a thousand times as stiff as it was.
        scale = np.where(free // 3 % 2 == 0, 30.0, 1.0)
        other = tangent.multiply(scale[:, None]).multiply(scale[None, :]).tocsr()
        x, report = solver.solve(other, rhs, rtol=1.0e-6, is_symmetric=is_symmetric)
        assert report.converged
        assert np.linalg.norm(other @ x - rhs) <= 1.0e-6 * np.linalg.norm(rhs)
        assert solver.builds == 2


def test_small_parts_are_solved_directly_in_a_load_history() -> None:
    part = _bar(1)
    tangent, free = part.held_at_the_end(sliding=False)
    solver = TangentSequence(DisplacementUnknowns(part.nodes, free))
    rhs = np.ones(tangent.shape[0])
    x, report = solver.solve(tangent, rhs, rtol=1.0e-2, is_symmetric=True)
    assert report.method_used is LinearSolverMethod.DIRECT and solver.builds == 0
    assert np.linalg.norm(tangent @ x - rhs) <= 1.0e-10 * np.linalg.norm(rhs)


class TestFactorsOfAnEarlierTangent:
    """Nearly incompressible rubber: factors serve where multigrid needs many steps."""

    def _solved(
        self, solver: TangentSequence, tangent: csr_matrix, rhs: np.ndarray
    ) -> None:
        x, report = solver.solve(tangent, rhs, rtol=1.0e-6, is_symmetric=True)
        assert report.converged and not report.used_fallback
        assert np.linalg.norm(tangent @ x - rhs) <= 1.1e-6 * np.linalg.norm(rhs)

    def test_they_are_kept_while_they_serve(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(TangentSequence, "DIRECT_UP_TO", 0)
        part = _bar(2)
        tangent, free = part.held_at_the_end(sliding=False)
        solver = TangentSequence(
            DisplacementUnknowns(part.nodes, free), keep_factors_up_to=100_000
        )
        rng = np.random.default_rng(0)
        for softer in (1.0, 0.95, 0.9):
            scale = np.sqrt(rng.uniform(softer, 1.0, tangent.shape[0]))
            now = tangent.multiply(scale[:, None]).multiply(scale[None, :]).tocsr()
            self._solved(solver, now, rng.standard_normal(tangent.shape[0]))
        assert solver.builds == 1

    def test_new_ones_are_made_where_they_do_not(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(TangentSequence, "DIRECT_UP_TO", 0)
        part = _bar(2)
        tangent, free = part.held_at_the_end(sliding=False)
        solver = TangentSequence(
            DisplacementUnknowns(part.nodes, free), keep_factors_up_to=100_000
        )
        rhs = np.ones(tangent.shape[0])
        self._solved(solver, tangent, rhs)
        rng = np.random.default_rng(1)
        scale = 10.0 ** rng.uniform(-1.5, 1.5, tangent.shape[0])
        other = tangent.multiply(scale[:, None]).multiply(scale[None, :]).tocsr()
        self._solved(solver, other, rhs)
        assert solver.builds == 2
