"""3D TET10 SNAP nonlinear preconditioning + NeuralCoarsePreconditioner tests."""

from __future__ import annotations

import numpy as np
import torch

from piginot.contracts import CanonicalQuantity, MaterialSpec, Unit
from piginot.fem.backend_3d import (
    DirichletBC3D,
    FemRequest3D,
    TorchFemBackend3D,
    TractionBC3D,
    face_node_indices_3d,
)
from piginot.fem.linear_solvers import (
    LinearSolverConfig,
    LinearSolverMethod,
    NeuralCoarsePreconditioner,
)
from piginot.geometry import make_brick_tet10_mesh
from piginot.operators.surface_operator_3d import (
    Surface3DConfig,
    Surface3DEnergyOperator,
)
from piginot.serving.snap import (
    OperatorTargetProposer,
    ResidualAffineProposer,
    SnapSolverConfig,
)
from piginot.training.energy_engine_3d import (
    LoadCase3D,
    PlanarClampLifting3D,
    Surface3DBundle,
    Surface3DTrainingSummary,
    predict_3d_bundle,
)


def _neo_hookean_3d(e_mpa: float = 10.0, nu: float = 0.35) -> MaterialSpec:
    return MaterialSpec(
        name="nh-3d-snap",
        model="compressible_neo_hookean",
        properties={
            "elastic_modulus": CanonicalQuantity(e_mpa, Unit.MPA),
            "poisson_ratio": CanonicalQuantity(nu, Unit.ONE),
        },
    )


def test_snap_3d_composes_with_neural_coarse_deflation_pcg() -> None:
    mesh = make_brick_tet10_mesh(20.0, 5.0, 5.0, nx=2, ny=1, nz=1)
    req = FemRequest3D(
        request_id="snap-3d-pcg-deflation",
        mesh=mesh,
        material=_neo_hookean_3d(10.0, 0.35),
        dirichlet_bcs=(
            DirichletBC3D("clamp", ("x_min",), ("x", "y", "z"), (0.0, 0.0, 0.0)),
        ),
        traction_bcs=(TractionBC3D("tip_load", ("x_max",), (0.2, -0.3, 0.0)),),
        load_steps=2,
        solver_tolerance=1.0e-10,
        linear_solver=LinearSolverConfig(
            method=LinearSolverMethod.PCG_SSOR,
            direct_dof_threshold=0,
            use_neural_coarse_deflation=True,
            rtol=1.0e-11,
        ),
    )
    backend = TorchFemBackend3D()
    cold = backend.solve(req)
    assert cold.converged is True

    # Build free-DOF coarse basis from slightly perturbed solution snapshots
    n_dofs = 3 * len(mesh.nodes)
    clamp_nodes = set(face_node_indices_3d(mesh, ("x_min",)))
    constrained = {3 * n + c for n in clamp_nodes for c in range(3)}
    free_dofs = np.array(
        [d for d in range(n_dofs) if d not in constrained], dtype=np.intp
    )

    u_ref = cold.nodal_displacement.reshape(-1)
    rng = np.random.default_rng(11)
    snaps = [u_ref + 0.05 * rng.standard_normal(n_dofs) for _ in range(3)]
    deflation = NeuralCoarsePreconditioner.from_snapshots(snaps, free_dofs=free_dofs)

    proposer = OperatorTargetProposer(
        target=lambda lf: float(lf) * (0.92 * u_ref),
        proposer_id="snap-3d-surrogate",
    )
    snap_res = backend.solve(
        req,
        neural_preconditioner=deflation,
        snap_proposer=proposer,
        snap_config=SnapSolverConfig(max_cycles=25, solver_tolerance=1.0e-10),
    )
    assert snap_res.converged is True
    assert snap_res.snap_stats is not None
    assert snap_res.snap_stats["neural_proposals_accepted"] >= 1
    assert snap_res.linear_solver_stats is not None
    assert snap_res.linear_solver_stats["used_neural_deflation"] is True

    rel_u = float(
        np.linalg.norm(snap_res.nodal_displacement - cold.nodal_displacement)
    ) / max(float(np.linalg.norm(cold.nodal_displacement)), 1.0e-12)
    assert rel_u < 1.0e-9
    assert "snap_stats" in snap_res.summary_document()


def test_snap_3d_adversarial_proposer_and_folded_start_recovery() -> None:
    mesh = make_brick_tet10_mesh(16.0, 4.0, 4.0, nx=2, ny=1, nz=1)
    req = FemRequest3D(
        request_id="snap-3d-adversarial",
        mesh=mesh,
        material=_neo_hookean_3d(10.0, 0.35),
        dirichlet_bcs=(
            DirichletBC3D("clamp", ("x_min",), ("x", "y", "z"), (0.0, 0.0, 0.0)),
        ),
        traction_bcs=(TractionBC3D("pull", ("x_max",), (0.4, 0.0, 0.0)),),
        load_steps=2,
        solver_tolerance=1.0e-9,
    )
    backend = TorchFemBackend3D()
    cold = backend.solve(req)
    assert cold.converged

    # Adversarial NaN proposer + folded initial displacement
    folded_init = np.full((len(mesh.nodes), 3), -40.0, dtype=np.float64)
    bad_prop = ResidualAffineProposer(
        lambda u, _r, _lf, _it: np.full_like(u, np.nan),
        proposer_id="adv-nan-3d",
    )
    res = backend.solve(
        req,
        initial_displacement=folded_init,
        snap_proposer=bad_prop,
        snap_config=SnapSolverConfig(
            max_cycles=25,
            solver_tolerance=1.0e-9,
            max_consecutive_rejections=1,
        ),
    )
    assert res.converged is True
    assert res.snap_stats is not None
    assert res.snap_stats["neural_proposals_accepted"] == 0
    assert res.snap_stats["cooldown_triggered"] is True
    rel_u = float(
        np.linalg.norm(res.nodal_displacement - cold.nodal_displacement)
    ) / max(float(np.linalg.norm(cold.nodal_displacement)), 1.0e-12)
    assert rel_u < 1.0e-8


def test_predict_3d_bundle_exact_mode_with_snap_config() -> None:
    mesh = make_brick_tet10_mesh(16.0, 4.0, 4.0, nx=2, ny=1, nz=1)
    mat = _neo_hookean_3d(10.0, 0.35)
    torch.manual_seed(0)
    op = Surface3DEnergyOperator(
        Surface3DConfig(
            parameter_dim=1, surface_feature_dim=6, hidden_dim=16, slice_count=4
        )
    ).to(torch.float64)
    bundle = Surface3DBundle(
        mesh=mesh,
        material=mat,
        clamped_face_tags=("x_min",),
        loaded_face_tags=("x_max",),
        lifting=PlanarClampLifting3D(axis="x", plane_coord=0.0, extent_mm=16.0),
        operator=op,
        training_summary=Surface3DTrainingSummary(
            epochs=1,
            n_train_cases=1,
            n_parameters=1,
            initial_loss=1.0,
            final_loss=0.5,
            loss_history=(1.0, 0.5),
            min_det_f_seen=1.0,
            train_wall_time_s=0.1,
            training_mode="deep-ritz-label-free",
        ),
    )
    case = LoadCase3D(
        case_id="pull-0.25",
        parameter_vector=(0.25,),
        traction_bcs=(TractionBC3D("pull", ("x_max",), (0.25, 0.0, 0.0)),),
    )
    rep = predict_3d_bundle(
        bundle,
        case,
        mode="exact",
        snap_config=SnapSolverConfig(max_cycles=25, solver_tolerance=1.0e-9),
    )
    assert rep.fem_result is not None
    assert rep.fem_result.converged is True
    assert rep.fem_result.snap_stats is not None
