"""Cross-backend <=1e-12 parity, matrix-free, swelling kinematics & adjoint tests (P2-B)."""

from __future__ import annotations

import numpy as np
import torch

from piginot.contracts import MaterialSpec, Quantity, Unit
from piginot.fem.backend_3d import (
    DirichletBC3D,
    FemRequest3D,
    ScikitFemBackend3D,
    TorchFemBackend3D,
    TractionBC3D,
)
from piginot.fem.gpu_assembly_3d import (
    TorchGpuFemBackend3D,
    TorchGpuGeometry3D,
    apply_tangent_matrix_free_3d,
    assemble_3d_hyperelastic_torch,
)
from piginot.fem.torch_sparse_solver import (
    TorchCsrMatrix,
    diagnose_torch_sla,
    torch_sparse_solve_adjoint,
)
from piginot.geometry.mesh3d import (
    CellType3D,
    make_brick_tet4_mesh,
    make_brick_tet10_mesh,
)


def _make_cantilever_request(cell_type: CellType3D = CellType3D.TET10) -> FemRequest3D:
    mesh = (
        make_brick_tet10_mesh(10.0, 4.0, 4.0, nx=2, ny=1, nz=1)
        if cell_type is CellType3D.TET10
        else make_brick_tet4_mesh(10.0, 4.0, 4.0, nx=2, ny=1, nz=1)
    )
    mat = MaterialSpec(
        name="nh-gpu-parity",
        model="compressible_neo_hookean",
        properties={
            "elastic_modulus": Quantity(50.0, Unit.MPA).to_canonical(),
            "poisson_ratio": Quantity(0.35, Unit.ONE).to_canonical(),
        },
    )
    return FemRequest3D(
        request_id="gpu-parity-cantilever",
        mesh=mesh,
        material=mat,
        dirichlet_bcs=(
            DirichletBC3D("clamp", ("x_min",), ("x", "y", "z"), (0.0, 0.0, 0.0)),
        ),
        traction_bcs=(TractionBC3D("tip_load", ("x_max",), (0.0, -0.5, 0.0)),),
        load_steps=2,
        solver_tolerance=1.0e-11,
    )


def test_torch_gpu_assembly_matches_reference_backends_within_1e12() -> None:
    # 1. Exact <=1e-12 parity on TET10 vs CPU TorchFemBackend3D (identical quadrature rule)
    req_p2 = _make_cantilever_request(CellType3D.TET10)
    ref_p2 = TorchFemBackend3D().solve(req_p2)
    gpu_p2 = TorchGpuFemBackend3D(device="cpu").solve(req_p2)
    sk_p2 = ScikitFemBackend3D().solve(req_p2)

    assert ref_p2.converged and gpu_p2.converged and sk_p2.converged
    disp_err_p2 = float(
        np.linalg.norm(gpu_p2.nodal_displacement - ref_p2.nodal_displacement)
        / max(np.linalg.norm(ref_p2.nodal_displacement), 1.0e-12)
    )
    vm_err_p2 = float(
        np.linalg.norm(gpu_p2.nodal_von_mises_mpa - ref_p2.nodal_von_mises_mpa)
        / max(np.linalg.norm(ref_p2.nodal_von_mises_mpa), 1.0e-12)
    )
    energy_err_p2 = abs(
        gpu_p2.total_strain_energy_n_mm - ref_p2.total_strain_energy_n_mm
    ) / max(abs(ref_p2.total_strain_energy_n_mm), 1.0e-12)
    assert disp_err_p2 <= 1.0e-12, f"TET10 disp parity {disp_err_p2:.3e} > 1e-12"
    assert vm_err_p2 <= 1.0e-11, f"TET10 vm parity {vm_err_p2:.3e} > 1e-11"
    assert energy_err_p2 <= 1.0e-12, f"TET10 energy parity {energy_err_p2:.3e} > 1e-12"
    # Cross-quadrature agreement against independent skfem ElementTetP2 (intorder=4)
    sk_p2_err = float(
        np.linalg.norm(gpu_p2.nodal_displacement - sk_p2.nodal_displacement)
        / max(np.linalg.norm(sk_p2.nodal_displacement), 1.0e-12)
    )
    assert sk_p2_err < 1.0e-2

    # 2. Exact <=1e-12 parity on TET4 vs independent ScikitFemBackend3D
    req_p1 = _make_cantilever_request(CellType3D.TET4)
    sk_p1 = ScikitFemBackend3D().solve(req_p1)
    gpu_p1 = TorchGpuFemBackend3D(device="cpu").solve(req_p1)
    assert sk_p1.converged and gpu_p1.converged
    disp_err_p1 = float(
        np.linalg.norm(gpu_p1.nodal_displacement - sk_p1.nodal_displacement)
        / max(np.linalg.norm(sk_p1.nodal_displacement), 1.0e-12)
    )
    energy_err_p1 = abs(
        gpu_p1.total_strain_energy_n_mm - sk_p1.total_strain_energy_n_mm
    ) / max(abs(sk_p1.total_strain_energy_n_mm), 1.0e-12)
    assert disp_err_p1 <= 1.0e-12, f"TET4 skfem parity {disp_err_p1:.3e} > 1e-12"
    assert energy_err_p1 <= 1.0e-12, f"TET4 energy parity {energy_err_p1:.3e} > 1e-12"


def test_matrix_free_tangent_and_swelling_kinematics_fd_parity() -> None:
    req = _make_cantilever_request(CellType3D.TET4)
    geom = TorchGpuGeometry3D.from_mesh(req.mesh, device="cpu")
    rng = np.random.default_rng(123)
    u0 = torch.as_tensor(rng.normal(0.0, 0.02, size=geom.n_dofs), dtype=torch.float64)
    v = torch.as_tensor(rng.normal(0.0, 1.0, size=geom.n_dofs), dtype=torch.float64)

    # Test with multiplicative thermal + chemical swelling stretch F = F_m * (1.02 * 1.03 I)
    asm = assemble_3d_hyperelastic_torch(
        u0, geom, req.material, thermal_stretch=1.02, swelling_stretch=1.03
    )
    # 1. Matrix-free action must match explicit CSR matvec to machine precision
    y_csr = asm.tangent_csr.matvec(v)
    y_mf = apply_tangent_matrix_free_3d(v, geom, asm.consistent_tangent)
    mf_err = float(
        torch.linalg.vector_norm(y_mf - y_csr).item()
        / max(torch.linalg.vector_norm(y_csr).item(), 1.0e-12)
    )
    assert mf_err <= 1.0e-13, f"matrix-free parity {mf_err:.3e} > 1e-13"

    # 2. Central finite difference of internal force matches tangent under F = F_m F_th F_ch
    eps = 1.0e-7
    asm_p = assemble_3d_hyperelastic_torch(
        u0 + eps * v, geom, req.material, thermal_stretch=1.02, swelling_stretch=1.03
    )
    asm_m = assemble_3d_hyperelastic_torch(
        u0 - eps * v, geom, req.material, thermal_stretch=1.02, swelling_stretch=1.03
    )
    fd_kv = (asm_p.f_int - asm_m.f_int) / (2.0 * eps)
    fd_err = float(
        torch.linalg.vector_norm(fd_kv - y_csr).item()
        / max(torch.linalg.vector_norm(y_csr).item(), 1.0e-12)
    )
    assert fd_err <= 1.0e-7, f"swelling tangent FD parity {fd_err:.3e} > 1e-7"


def test_torch_sla_diagnostics_and_o1_adjoint_gradient_parity() -> None:
    diag = diagnose_torch_sla()
    assert "torch_version" in diag
    assert "proprietary NVIDIA EULA" in diag["license_note"]

    # O(1)-graph adjoint verification on a 3D FEM stiffness matrix scaled by scalar theta
    req = _make_cantilever_request(CellType3D.TET4)
    geom = TorchGpuGeometry3D.from_mesh(req.mesh, device="cpu")
    asm = assemble_3d_hyperelastic_torch(
        torch.zeros(geom.n_dofs, dtype=torch.float64), geom, req.material
    )
    # Add small SPD shift to handle unconstrained rigid modes cleanly
    eye_vals = torch.ones(geom.n_dofs, dtype=torch.float64)
    idx = torch.arange(geom.n_dofs, dtype=torch.int64)
    k_base = asm.tangent_csr.to_sparse_csr().to_dense() + torch.diag(eye_vals)
    k_csr_t = k_base.to_sparse_csr()
    crow = k_csr_t.crow_indices().to(dtype=torch.int64)
    col = k_csr_t.col_indices().to(dtype=torch.int64)
    base_vals = k_csr_t.values().detach().clone()
    rhs = torch.linspace(0.1, 1.0, geom.n_dofs, dtype=torch.float64)

    theta = torch.tensor(1.5, dtype=torch.float64, requires_grad=True)
    x_sol = torch_sparse_solve_adjoint(
        crow, col, theta * base_vals, rhs, is_symmetric=True, rtol=1.0e-12
    )
    loss = 0.5 * torch.dot(x_sol, x_sol)
    loss.backward()
    assert theta.grad is not None
    grad_ad = float(theta.grad.item())

    eps = 1.0e-6
    with torch.no_grad():
        xp = torch_sparse_solve_adjoint(
            crow, col, (1.5 + eps) * base_vals, rhs, is_symmetric=True, rtol=1.0e-12
        )
        xm = torch_sparse_solve_adjoint(
            crow, col, (1.5 - eps) * base_vals, rhs, is_symmetric=True, rtol=1.0e-12
        )
        grad_fd = float((0.5 * torch.dot(xp, xp) - 0.5 * torch.dot(xm, xm)).item()) / (
            2.0 * eps
        )
    rel_err = abs(grad_ad - grad_fd) / max(abs(grad_fd), 1.0e-12)
    assert rel_err <= 1.0e-7, f"adjoint FD rel err {rel_err:.3e} > 1e-7"
    _ = (idx, TorchCsrMatrix)
