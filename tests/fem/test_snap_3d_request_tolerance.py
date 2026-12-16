"""A SNAP config must not replace the convergence tolerance of the 3D request it solves."""

from __future__ import annotations

import pytest

pytest.importorskip("torch")
pytest.importorskip("skfem")

from piginot.certify.part_check import neo_hookean_material_spec
from piginot.fem.backend_3d import (
    DirichletBC3D,
    FemRequest3D,
    TorchFemBackend3D,
    TractionBC3D,
)
from piginot.geometry import make_brick_tet10_mesh
from piginot.serving.snap import OperatorTargetProposer, SnapSolverConfig


def test_warm_started_snap_solve_of_a_steel_beam_meets_the_request_tolerance() -> None:
    # Steel: the residual floor sits near 7e-9, above SnapSolverConfig's default 1e-9
    # but well inside the modulus-scaled request tolerance of 2.1e-7.
    e_mpa = 210_000.0
    req = FemRequest3D(
        request_id="steel-beam",
        mesh=make_brick_tet10_mesh(40.0, 10.0, 10.0, nx=4, ny=1, nz=1),
        material=neo_hookean_material_spec(e_mpa, 0.30),
        dirichlet_bcs=(
            DirichletBC3D("clamp", ("x_min",), ("x", "y", "z"), (0.0, 0.0, 0.0)),
        ),
        traction_bcs=(TractionBC3D("tip", ("x_max",), (0.0, 0.0, -5.0)),),
        load_steps=2,
        solver_tolerance=1.0e-12 * e_mpa,
    )
    backend = TorchFemBackend3D()
    cold = backend.solve(req)
    assert cold.converged, cold.reason

    u_prev = cold.nodal_displacement.reshape(-1)
    warm = backend.solve(
        req,
        snap_proposer=OperatorTargetProposer(
            target=lambda lf: float(lf) * u_prev, proposer_id="previous-result"
        ),
        snap_config=SnapSolverConfig(),  # what resolve_snap_config hands over
    )
    assert warm.converged, warm.reason
    assert warm.final_residual_norm <= req.solver_tolerance
    assert warm.max_displacement_mm == pytest.approx(cold.max_displacement_mm, rel=1e-9)
