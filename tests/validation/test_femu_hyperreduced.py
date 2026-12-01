"""Unit, reduced-adjoint FD, 2D/3D recovery, and G-FEMU-1..3 gate tests."""

from __future__ import annotations

import json

import numpy as np
import pytest

from piginot.contracts import CanonicalQuantity, MaterialSpec, Unit
from piginot.contracts.state_machine import registered_state_machines
from piginot.fem.backend_3d import DirichletBC3D
from piginot.geometry import make_brick_tet4_mesh
from piginot.materials import PolyconvexNeuralConfig, PolyconvexNeuralMaterial
from piginot.validation import (
    FEMU_LIFECYCLE_MACHINE,
    CouponRole,
    ExperimentalValidationTier,
    FemuHyperreducedConfig,
    FemuLifecycleState,
    PodReducedBasis,
    StructuralObservation,
    build_discretization_3d,
    build_escw_reduction,
    discover_neural_material_femu,
    solve_fom_structural,
)
from piginot.validation.femu_gate import evaluate_neural_femu_gate


def test_femu_full_gate_suite_g_pann_1_2_and_g_femu_1_2_3() -> None:
    report = evaluate_neural_femu_gate(include_check8_mms=False)
    assert report.passed is True, json.dumps(report.document(), indent=2)
    for gid in ("G-PANN-1", "G-PANN-2", "G-FEMU-1", "G-FEMU-2", "G-FEMU-3"):
        assert report.check(gid).passed is True, report.check(gid).document()
    assert len(report.report_sha256) == 64
    assert FEMU_LIFECYCLE_MACHINE.machine_id in registered_state_machines()


def test_femu_3d_synthetic_yeoh_recovery_with_escw_compression() -> None:
    """Discover a hidden nonlinear Yeoh law on a 3D multi-element inhomogeneous block."""
    mesh = make_brick_tet4_mesh(12.0, 4.0, 4.0, nx=5, ny=3, nz=2)  # 180 TET4 elements
    disc = build_discretization_3d(
        mesh,
        (
            DirichletBC3D("clamp", ("x_min",), ("x", "y", "z"), (0.0, 0.0, 0.0)),
            DirichletBC3D("twist_pull", ("x_max",), ("x", "y", "z"), (2.4, -0.6, 0.4)),
        ),
    )
    gt_yeoh = MaterialSpec(
        name="hidden-yeoh-3d",
        model="yeoh",
        properties={
            "c10": CanonicalQuantity(1.4, Unit.MPA),
            "c20": CanonicalQuantity(0.25, Unit.MPA),
            "c30": CanonicalQuantity(0.08, Unit.MPA),
            "bulk_modulus": CanonicalQuantity(14.0, Unit.MPA),
        },
    )
    cal_lf = (0.4, 0.75, 1.0)
    hold_lf = (0.6, 1.15)
    u_cal, r_cal = solve_fom_structural(disc, gt_yeoh, cal_lf)
    u_hold, r_hold = solve_fom_structural(disc, gt_yeoh, hold_lf)

    obs_nodes = tuple(range(disc.n_nodes))
    cal_obs = StructuralObservation(
        specimen_id="block-3d-cal",
        role=CouponRole.CALIBRATION,
        load_factors=cal_lf,
        observed_node_indices=obs_nodes,
        observed_displacements_mm=np.stack(
            [u.reshape(disc.n_nodes, 3) for u in u_cal], axis=0
        ),
        displacement_std_mm=0.05,
        reaction_bc_names=("twist_pull",),
        observed_reactions_n=np.stack([[r["twist_pull"]] for r in r_cal], axis=0),
        reaction_std_n=0.5,
        is_physical_experiment=False,
    )
    hold_obs = StructuralObservation(
        specimen_id="block-3d-hold",
        role=CouponRole.VALIDATION_HOLDOUT,
        load_factors=hold_lf,
        observed_node_indices=obs_nodes,
        observed_displacements_mm=np.stack(
            [u.reshape(disc.n_nodes, 3) for u in u_hold], axis=0
        ),
        displacement_std_mm=0.05,
        reaction_bc_names=("twist_pull",),
        observed_reactions_n=np.stack([[r["twist_pull"]] for r in r_hold], axis=0),
        reaction_std_n=0.5,
        is_physical_experiment=False,
    )

    res = discover_neural_material_femu(
        disc,
        (cal_obs, hold_obs),
        config=FemuHyperreducedConfig(
            pann_config=PolyconvexNeuralConfig(
                hidden_dims=(8, 8),
                initial_shear_mpa=2.0,
                initial_bulk_mpa=8.0,
                initial_icnn_scale=0.04,
                seed=7,
            ),
            max_pod_modes=6,
            adam_steps=35,
            adam_lr=8.0e-2,
            lbfgs_steps=25,
            enrichment_interval=15,
            rom_error_tolerance=1.0e-2,
            run_admission_check=True,
        ),
    )
    assert res.state is FemuLifecycleState.COMPLETED
    assert res.validation_tier is ExperimentalValidationTier.UNVALIDATED
    assert res.admission_report is not None and res.admission_report.passed
    assert res.escw.compression_ratio <= 0.25
    assert res.holdout_fom_disp_rel_error is not None
    assert res.holdout_fom_disp_rel_error < 0.02
    assert res.holdout_fom_reaction_rel_error is not None
    assert res.holdout_fom_reaction_rel_error < 0.02
    assert res.hrom_vs_fom_disp_rel_diff < 0.01
    assert len(res.result_sha256) == 64


def test_femu_config_and_escw_validation_guards() -> None:
    with pytest.raises(ValueError, match="max_pod_modes"):
        FemuHyperreducedConfig(max_pod_modes=0)
    with pytest.raises(ValueError, match="adam_lr"):
        FemuHyperreducedConfig(adam_lr=-0.1)

    mesh = make_brick_tet4_mesh(8.0, 2.0, 2.0, nx=2, ny=1, nz=1)
    disc = build_discretization_3d(
        mesh,
        (
            DirichletBC3D("clamp", ("x_min",), ("x", "y", "z"), (0.0, 0.0, 0.0)),
            DirichletBC3D("pull", ("x_max",), ("x",), (0.5,)),
        ),
    )
    mat = PolyconvexNeuralMaterial(PolyconvexNeuralConfig(hidden_dims=(4,), seed=1))
    u_snaps, _ = solve_fom_structural(disc, mat, (0.5, 1.0))
    basis = PodReducedBasis.from_snapshots(disc, [(0.5, u_snaps[0]), (1.0, u_snaps[1])])
    escw = build_escw_reduction(disc, basis, mat, u_snaps)
    assert escw.sampled_elements <= disc.n_elements
    assert bool(np.all(escw.weights > 0.0))
    assert escw.snapshot_force_rel_error < 1.0e-5
