"""Tests for EUCLID weak-form discovery, symbolic distillation & Bayesian PANN (W2.4)."""

from __future__ import annotations

import numpy as np
import torch

from piginot.materials.bayesian_pann import (
    fit_bayesian_pann_laplace,
    recommend_next_lab_test,
    verify_posterior_polyconvexity_invariants,
)
from piginot.materials.neural_polyconvex import (
    PolyconvexNeuralConfig,
    PolyconvexNeuralMaterial,
)
from piginot.materials.symbolic_distill import distill_pann_to_symbolic_yeoh
from piginot.validation.contracts import ExperimentalValidationTier
from piginot.validation.euclid_weak import (
    EuclidDicFrame,
    discover_constitutive_euclid_weak,
    evaluate_euclid_basis_forces,
)


def _make_unit_square_tri_mesh(
    nx: int = 5, ny: int = 5
) -> tuple[np.ndarray, np.ndarray]:
    xs = np.linspace(0.0, 10.0, nx + 1)
    ys = np.linspace(0.0, 10.0, ny + 1)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    nodes = np.column_stack((gx.ravel(), gy.ravel()))
    tris: list[tuple[int, int, int]] = []
    for i in range(nx):
        for j in range(ny):
            n00 = i * (ny + 1) + j
            n10 = (i + 1) * (ny + 1) + j
            n01 = i * (ny + 1) + (j + 1)
            n11 = (i + 1) * (ny + 1) + (j + 1)
            tris.append((n00, n10, n11))
            tris.append((n00, n11, n01))
    return nodes, np.asarray(tris, dtype=np.int64)


def test_euclid_weak_recovers_exact_hyperelastic_law_with_zero_fem_solves() -> None:
    nodes, tris = _make_unit_square_tri_mesh(nx=4, ny=4)
    # Ground-truth polyconvex Yeoh-Mooney law: c10=1.2, c01=0.0, c20=0.45, c30=0.0, bulk=8.0 MPa
    theta_true = np.array([1.2, 0.0, 0.45, 0.0, 8.0], dtype=np.float64)

    right_nodes = np.where(np.isclose(nodes[:, 0], 10.0))[0]
    top_nodes = np.where(np.isclose(nodes[:, 1], 10.0))[0]
    interior_nodes = np.where(
        (nodes[:, 0] > 0.0)
        & (nodes[:, 0] < 10.0)
        & (nodes[:, 1] > 0.0)
        & (nodes[:, 1] < 10.0)
    )[0]
    free_dofs = np.sort(np.concatenate([2 * interior_nodes, 2 * interior_nodes + 1]))

    # Generate 4 homogeneous equilibrium DIC snapshots (exact zero interior force!) across
    # uniaxial, biaxial, and shear kinematics with measured exact boundary reactions
    frames: list[EuclidDicFrame] = []
    f_specs = [
        ("uniax_1", np.array([[0.15, 0.0], [0.0, -0.05]]), right_nodes, 0),
        ("uniax_2", np.array([[0.35, 0.0], [0.0, -0.10]]), right_nodes, 0),
        ("biax_1", np.array([[0.20, 0.0], [0.0, 0.18]]), top_nodes, 1),
        ("shear_1", np.array([[0.05, 0.28], [0.0, 0.02]]), top_nodes, 0),
    ]
    for fid, grad_u, b_nodes, axis in f_specs:
        disp = nodes @ grad_u.T
        f_basis = evaluate_euclid_basis_forces(nodes, tris, disp, thickness_mm=1.0)
        f_true = f_basis @ theta_true
        reac_n = float(np.sum(f_true[2 * b_nodes + axis]))
        frames.append(
            EuclidDicFrame(
                frame_id=fid,
                nodal_displacement_mm=disp,
                reaction_node_indices=b_nodes,
                reaction_axis=axis,
                measured_reaction_n=reac_n,
                thickness_mm=1.0,
            )
        )

    res = discover_constitutive_euclid_weak(
        nodes,
        tris,
        frames,
        free_dof_indices=free_dofs,
        is_physical_experiment=False,
    )
    assert res.forward_fem_solves_used == 0
    # Synthetic DIC MUST remain UNVALIDATED per ASME V&V 10!
    assert res.experimental_validation_tier is ExperimentalValidationTier.UNVALIDATED
    assert res.reaction_relative_error < 1.0e-4
    assert res.interior_equilibrium_residual < 1.0e-10
    assert abs(res.coefficients["c10_I1bar"] - 1.2) < 0.05
    assert abs(res.coefficients["bulk_half_Jm1_sq"] - 8.0) < 0.2


def test_symbolic_distillation_and_bayesian_pann_preserve_polyconvexity_and_plan_lab_tests() -> (
    None
):
    pann = PolyconvexNeuralMaterial(
        PolyconvexNeuralConfig(
            hidden_dims=(8, 8),
            initial_shear_mpa=2.0,
            initial_bulk_mpa=6.0,
            initial_icnn_scale=0.04,
            seed=42,
        )
    )

    # 1. Sparse symbolic distillation into valid S25 law passing admission gate
    distilled = distill_pann_to_symbolic_yeoh(pann, name="pann-distilled")
    assert distilled.admission_passed is True
    assert distilled.probe_r2 > 0.94
    assert distilled.parameters_mpa["c10"] > 0.0
    assert distilled.parameters_mpa["bulk_modulus"] > 0.0

    # 2. Fit Bayesian PANN Laplace posterior strictly on uniaxial tension coupons
    f_uniax = torch.tensor(
        np.stack(
            [
                np.diag([lam, 1.0 / np.sqrt(lam), 1.0 / np.sqrt(lam)])
                for lam in np.linspace(1.05, 1.35, 8)
            ],
            axis=0,
        ),
        dtype=torch.float64,
    )
    post = fit_bayesian_pann_laplace(
        pann, f_uniax, noise_std_mpa=0.10, prior_precision=8.0
    )

    # Every Bayesian posterior draw MUST satisfy W(I)=0, P(I)=0, and W(F)>=0!
    ok_inv, max_w, max_p = verify_posterior_polyconvexity_invariants(
        post, n_samples=10, seed=1
    )
    assert ok_inv is True
    assert max_w < 1.0e-9 and max_p < 1.0e-9

    # Epistemic u_input for ASME V&V 10 is finite and strictly positive
    u_input = post.estimate_vv10_u_input_mpa(f_uniax, n_samples=10, seed=1)
    assert u_input > 0.0

    # Active next-test recommender ranks all 5 physical test modes deterministically
    recs = recommend_next_lab_test(post, n_samples=12, seed=2)
    assert len(recs) == 5
    assert recs[0].priority_rank == 1
    assert recs[0].epistemic_std_mpa >= recs[-1].epistemic_std_mpa
