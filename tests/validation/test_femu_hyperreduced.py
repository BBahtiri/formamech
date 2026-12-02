"""Unit, reduced-adjoint FD, 2D/3D recovery, and G-FEMU-1..3 gate tests."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from piginot.contracts import CanonicalMesh, CanonicalQuantity, MaterialSpec, Unit
from piginot.contracts.state_machine import registered_state_machines
from piginot.fem.backend_3d import DirichletBC3D
from piginot.geometry import make_brick_tet4_mesh
from piginot.materials import (
    PolyconvexNeuralConfig,
    PolyconvexNeuralMaterial,
    deserialize_neural_material_bytes,
    serialize_neural_material_bytes,
)
from piginot.materials.admission import admit
from piginot.materials.registry import register_neural_material
from piginot.validation import (
    FEMU_LIFECYCLE_MACHINE,
    CouponRole,
    ExperimentalValidationTier,
    FemuHyperreducedConfig,
    FemuLifecycleState,
    PodReducedBasis,
    StructuralBoundary2D,
    StructuralObservation,
    build_discretization_2d,
    build_discretization_3d,
    build_escw_reduction,
    discover_neural_material_femu,
    evaluate_hyperreduced_loss_and_adjoint_grad,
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


def _make_unit_square_2d_mesh(nx: int = 3, ny: int = 3) -> CanonicalMesh:
    xs = np.linspace(0.0, 1.0, nx + 1)
    ys = np.linspace(0.0, 1.0, ny + 1)
    nodes: list[tuple[float, float]] = []
    for j in range(ny + 1):
        for i in range(nx + 1):
            nodes.append((float(xs[i]), float(ys[j])))
    cells: list[tuple[int, int, int]] = []
    for j in range(ny):
        for i in range(nx):
            n00 = j * (nx + 1) + i
            n10 = n00 + 1
            n01 = n00 + (nx + 1)
            n11 = n01 + 1
            cells.append((n00, n10, n11))
            cells.append((n00, n11, n01))
    left = [(j * (nx + 1), (j + 1) * (nx + 1)) for j in range(ny)]
    right = [(j * (nx + 1) + nx, (j + 1) * (nx + 1) + nx) for j in range(ny)]
    bottom = [(i, i + 1) for i in range(nx)]
    top = [(ny * (nx + 1) + i, ny * (nx + 1) + i + 1) for i in range(nx)]
    facets = left + right + bottom + top
    o1 = len(left)
    o2 = o1 + len(right)
    o3 = o2 + len(bottom)
    return CanonicalMesh(
        mesh_id="unit-square-2d-test",
        nodes=tuple(nodes),
        cells=tuple(cells),
        cell_type="triangle",
        boundary_facets=tuple(facets),
        semantic_tags={
            "left": tuple(range(0, o1)),
            "right": tuple(range(o1, o2)),
            "bottom": tuple(range(o2, o3)),
            "top": tuple(range(o3, len(facets))),
        },
        region_ids=tuple([1] * len(cells)),
        unit=Unit.MM,
        orientation="ccw",
        topology_signature="unit-square-p1",
        quality_metrics={"min_area": 0.5 / (nx * ny)},
        source_provenance={"source": "unit-test"},
    )


def test_isochoric_polyconvex_pann_admission_and_safetensors_roundtrip() -> None:
    coupled_cfg = PolyconvexNeuralConfig(hidden_dims=(6,), seed=0)
    assert "invariant_basis" not in coupled_cfg.document()

    iso_cfg = PolyconvexNeuralConfig(
        hidden_dims=(8,),
        initial_shear_mpa=1.0,
        initial_bulk_mpa=3.0,
        initial_icnn_scale=0.15,
        invariant_basis="isochoric_polyconvex",
        seed=3,
    )
    assert iso_cfg.document()["invariant_basis"] == "isochoric_polyconvex"
    mat = PolyconvexNeuralMaterial(iso_cfg)
    eye = torch.eye(3, dtype=torch.float64)[None]
    assert abs(float(mat.energy_density(eye).item())) < 1.0e-13
    assert float(torch.linalg.norm(mat.first_piola(eye)).item()) < 1.0e-13

    payload = serialize_neural_material_bytes(mat)
    loaded = deserialize_neural_material_bytes(payload)
    assert loaded.config.invariant_basis == "isochoric_polyconvex"
    assert loaded.content_hash == mat.content_hash

    register_neural_material(mat)
    rep = admit(
        mat.to_material_spec("iso-pann-test"),
        stretch_range=(0.75, 1.5),
        samples=120,
        grid=6,
        seed=0,
    )
    assert rep.passed is True


def test_femu_plane_strain_adjoint_fd_continuation_and_frozen_params() -> None:
    mesh = _make_unit_square_2d_mesh(nx=3, ny=3)
    disc = build_discretization_2d(
        mesh,
        (
            StructuralBoundary2D("left", "left", ("x",), (0.0,)),
            StructuralBoundary2D("right", "right", ("x",), (0.45,)),
            StructuralBoundary2D("bottom", "bottom", ("y",), (0.0,)),
            StructuralBoundary2D("top", "top", ("y",), (0.75,)),
        ),
        kinematics_2d="plane_strain",
    )
    assert disc.kinematics_2d == "plane_strain"

    mat = PolyconvexNeuralMaterial(
        PolyconvexNeuralConfig(
            hidden_dims=(6,),
            initial_shear_mpa=1.2,
            initial_bulk_mpa=3.6,
            initial_icnn_scale=0.12,
            invariant_basis="isochoric_polyconvex",
            seed=2,
        )
    )
    # Tangent Dirichlet continuation must handle large 45% x 75% biaxial stretch cleanly
    u_snaps, r_snaps = solve_fom_structural(disc, mat, (0.5, 1.0))
    assert len(u_snaps) == 2
    assert r_snaps[1]["right"][0] > 0.0 and r_snaps[1]["top"][1] > 0.0

    # Target slightly perturbed observation so loss and adjoint gradient are non-zero
    obs = StructuralObservation(
        specimen_id="sq-ps-cal",
        role=CouponRole.CALIBRATION,
        load_factors=(0.5, 1.0),
        observed_node_indices=tuple(range(disc.n_nodes)),
        observed_displacements_mm=np.stack(
            [1.02 * u.reshape(disc.n_nodes, 2) for u in u_snaps], axis=0
        ),
        displacement_std_mm=0.05,
        reaction_bc_names=("right", "top"),
        observed_reactions_n=np.stack(
            [
                np.array([[1.08 * r["right"][0], 0.0], [0.0, 0.94 * r["top"][1]]])
                for r in r_snaps
            ],
            axis=0,
        ),
        reaction_std_n=0.5,
        is_physical_experiment=False,
    )
    basis = PodReducedBasis.from_snapshots(
        disc, [(0.5, u_snaps[0]), (1.0, u_snaps[1])], max_modes=4
    )
    escw = build_escw_reduction(disc, basis, mat, u_snaps)

    # Freeze hidden bias & check frozen-parameter filtering + central FD parity (< 1e-5)
    mat.b0.requires_grad_(False)
    trainable = [p for p in mat.parameters() if p.requires_grad]
    _, grads, _ = evaluate_hyperreduced_loss_and_adjoint_grad(
        disc, basis, escw, mat, (obs,)
    )
    assert len(grads) == len(trainable)

    eps = 1.0e-6
    checked = 0
    for param, grad_t in zip(trainable, grads, strict=True):
        if param.numel() > 2:
            continue
        with torch.no_grad():
            orig = float(param.view(-1)[0].item())
            param.view(-1)[0] = orig + eps
            lp, _, _ = evaluate_hyperreduced_loss_and_adjoint_grad(
                disc, basis, escw, mat, (obs,), compute_grad=False
            )
            param.view(-1)[0] = orig - eps
            lm, _, _ = evaluate_hyperreduced_loss_and_adjoint_grad(
                disc, basis, escw, mat, (obs,), compute_grad=False
            )
            param.view(-1)[0] = orig
        fd = (lp - lm) / (2.0 * eps)
        ana = float(grad_t.view(-1)[0].item())
        assert abs(ana - fd) / max(abs(fd), 1.0e-8) < 1.0e-5
        checked += 1
    assert checked >= 2
