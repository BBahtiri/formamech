"""Tests for CANTO NURBS operator, exact shape autograd & H(div) stress head (W2.2)."""

from __future__ import annotations

import torch

from piginot.cad.crg import build_crg_from_mesh3d
from piginot.geometry.mesh3d import make_brick_tet4_mesh
from piginot.operators.canto_nurbs import (
    CantoNurbsConfig,
    CantoNurbsEnergyOperator,
    extract_crg_nurbs_tensors,
)
from piginot.operators.dual_stress_head import (
    DualStressHeadConfig,
    MaxwellHDivStressHead,
    constitutive_relation_error_3d,
    kinematic_linear_stress_3d,
    stress_divergence_3d,
)
from piginot.training.canto_engine import (
    CantoTrainConfig,
    CantoTrainSample,
    train_canto_nurbs_operator,
)


def test_canto_control_point_autograd_matches_central_finite_difference() -> None:
    torch.manual_seed(7)
    mesh = make_brick_tet4_mesh(lx=20.0, ly=10.0, lz=8.0, nx=2, ny=2, nz=2)
    crg = build_crg_from_mesh3d(mesh, source_name="canto-lug")
    cp, wts, _ = extract_crg_nurbs_tensors(crg, dtype=torch.float64)

    op = CantoNurbsEnergyOperator(
        CantoNurbsConfig(
            parameter_dim=2,
            hidden_dim=16,
            latent_tokens=6,
            slice_count=4,
            num_heads=2,
            num_blocks=1,
            uv_grid_size=3,
        )
    ).double()

    q_xyz = torch.tensor(mesh.nodes[:12], dtype=torch.float64).unsqueeze(0)
    params = torch.tensor([[1.0, 0.3]], dtype=torch.float64)

    val, grad_ad = op.compute_control_point_sensitivities(
        cp, wts, q_xyz, params, objective="displacement_energy"
    )
    assert val >= 0.0
    assert grad_ad.shape == cp.shape

    # Check exact directional derivative against central finite difference (< 1e-5 rel error!)
    torch.manual_seed(99)
    direction = torch.randn_like(cp)
    direction = direction / torch.linalg.norm(direction)
    eps = 1.0e-6

    with torch.no_grad():
        u_p = op.displacement(
            op.encode_nurbs_patches(cp + eps * direction, wts), q_xyz, params
        )
        u_m = op.displacement(
            op.encode_nurbs_patches(cp - eps * direction, wts), q_xyz, params
        )
        j_p = float((0.5 * torch.mean(torch.sum(u_p * u_p, dim=-1))).item())
        j_m = float((0.5 * torch.mean(torch.sum(u_m * u_m, dim=-1))).item())

    fd_dir = (j_p - j_m) / (2.0 * eps)
    ad_dir = float(torch.sum(grad_ad * direction).item())
    rel_err = abs(ad_dir - fd_dir) / max(abs(fd_dir), 1.0e-12)
    assert rel_err < 1.0e-5


def test_maxwell_hdiv_stress_head_is_identically_divergence_free() -> None:
    torch.manual_seed(13)
    mesh = make_brick_tet4_mesh(lx=16.0, ly=8.0, lz=6.0, nx=2, ny=2, nz=2)
    crg = build_crg_from_mesh3d(mesh, source_name="maxwell-box")
    cp, wts, _ = extract_crg_nurbs_tensors(crg, dtype=torch.float64)

    op = CantoNurbsEnergyOperator(
        CantoNurbsConfig(
            parameter_dim=2,
            hidden_dim=16,
            latent_tokens=6,
            slice_count=4,
            num_heads=2,
            num_blocks=1,
        )
    ).double()
    head = MaxwellHDivStressHead(
        DualStressHeadConfig(latent_dim=16, parameter_dim=2, hidden_dim=16)
    ).double()

    enc = op.encode_nurbs_patches(cp, wts)
    coords = torch.tensor(mesh.nodes[:10], dtype=torch.float64, requires_grad=True)
    params = torch.tensor([1.0, 0.3], dtype=torch.float64)

    sigma_adm = head.predict_admissible_stress(enc, coords, params, create_graph=True)
    assert sigma_adm.shape == (10, 6)

    div_sigma = stress_divergence_3d(sigma_adm, coords)
    max_div = float(torch.max(torch.abs(div_sigma)).item())
    # Mathematically div(sigma) == 0 identically (up to float64 roundoff!)
    assert max_div < 1.0e-10

    # Zero-FEM-assembly CRE gap evaluation
    u_pred = op.displacement(enc, coords.unsqueeze(0), params.unsqueeze(0))[0]
    s_kin = kinematic_linear_stress_3d(
        u_pred, coords, youngs_modulus_mpa=1000.0, poisson_ratio=0.3, create_graph=False
    )
    cre_gap = constitutive_relation_error_3d(
        s_kin, sigma_adm.detach(), youngs_modulus_mpa=1000.0, poisson_ratio=0.3
    )
    assert float(cre_gap.item()) >= 0.0


def test_canto_joint_training_reduces_loss_without_fem_imports() -> None:
    torch.manual_seed(3)
    mesh = make_brick_tet4_mesh(lx=16.0, ly=8.0, lz=6.0, nx=2, ny=2, nz=2)
    crg = build_crg_from_mesh3d(mesh, source_name="train-box")
    cp, wts, _ = extract_crg_nurbs_tensors(crg, dtype=torch.float32)

    op = CantoNurbsEnergyOperator(
        CantoNurbsConfig(
            parameter_dim=2,
            hidden_dim=16,
            latent_tokens=4,
            slice_count=4,
            num_heads=2,
            num_blocks=1,
            uv_grid_size=3,
        )
    )
    head = MaxwellHDivStressHead(
        DualStressHeadConfig(latent_dim=16, parameter_dim=2, hidden_dim=16)
    )
    q_xyz = torch.tensor(mesh.nodes[:8], dtype=torch.float32).unsqueeze(0)
    params = torch.tensor([[1.0, 0.3]], dtype=torch.float32)
    target_u = 0.02 * q_xyz

    res = train_canto_nurbs_operator(
        op,
        [CantoTrainSample(cp, wts, q_xyz, params, target_u)],
        dual_head=head,
        config=CantoTrainConfig(epochs=8, lr=1.0e-2, cre_loss_weight=0.01),
    )
    assert res.final_loss < res.initial_loss
    assert res.final_cre_gap is not None and res.final_cre_gap >= 0.0
