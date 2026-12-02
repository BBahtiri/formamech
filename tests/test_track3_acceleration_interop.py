"""End-to-end verification tests for Track 3 (3A Pre-PINO, 3B Chunked Surface, 3C Torch Sparse)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.sparse import csr_matrix, diags  # type: ignore[import-untyped]
from scipy.sparse.linalg import spsolve  # type: ignore[import-untyped]

from piginot.cad.parametric_3d import (
    default_holed_block_3d_spec,
    sample_parametric_cad_3d_doe,
)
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
    LinearSolverState,
    NeuralCoarsePreconditioner,
    solve_linear_system,
)
from piginot.fem.torch_sparse_solver import (
    TorchCsrMatrix,
    torch_coo_solve_adjoint,
    torch_sparse_solve_adjoint,
)
from piginot.geometry import make_brick_tet4_mesh, make_brick_tet10_mesh
from piginot.operators.geometry_3d import SURFACE_3D_GALE_FEATURE_DIM
from piginot.operators.surface_operator_3d import (
    Surface3DConfig,
    Surface3DEncodingCache,
    Surface3DEnergyOperator,
)
from piginot.training.energy_engine_3d import (
    LoadCase3D,
    PlanarClampLifting3D,
    Surface3DTrainingConfig,
    load_surface_3d_bundle,
    predict_3d_bundle,
    save_surface_3d_bundle,
    train_surface_3d_operator,
)
from piginot.training.parametric_3d_engine import (
    Parametric3DPhysicsConfig,
    Parametric3DTrainingConfig,
    predict_parametric_3d,
    train_parametric_3d_operator,
)
from piginot.training.preconditioned_pino import (
    ElasticityOperatorPreconditioner,
    MeshHelmholtzPreconditioner,
    PreconditionerKind,
    PrePinoConfig,
    TetDiscreteGradientOperator,
)


def _sample_spd_and_unsym_matrices(n: int = 90) -> tuple[csr_matrix, csr_matrix]:
    rng = np.random.default_rng(7)
    off = -0.35 * np.ones(n - 1, dtype=np.float64)
    off3 = -0.12 * np.ones(n - 3, dtype=np.float64)
    diag = 3.2 + 0.4 * rng.random(n)
    k_spd = diags([off3, off, diag, off, off3], [-3, -1, 0, 1, 3], format="csr")
    skew = diags([0.18 * np.ones(n - 1), -0.18 * np.ones(n - 1)], [-1, 1], format="csr")
    k_unsym = (k_spd + skew).tocsr()
    return k_spd, k_unsym


def _neo_hookean_spec(e_mpa: float = 12.0, nu: float = 0.35) -> MaterialSpec:
    return MaterialSpec(
        name="track3-nh",
        model="compressible_neo_hookean",
        properties={
            "elastic_modulus": CanonicalQuantity(e_mpa, Unit.MPA),
            "poisson_ratio": CanonicalQuantity(nu, Unit.ONE),
        },
    )


# ---------------------------------------------------------------------------
# Pillar 3C: PyTorch Sparse Solvers, Neural Deflation & Implicit Adjoints
# ---------------------------------------------------------------------------


def test_torch_pcg_and_bicgstab_match_scipy_direct_and_enforce_symmetry_guard() -> None:
    k_spd, k_unsym = _sample_spd_and_unsym_matrices(90)
    rng = np.random.default_rng(11)
    rhs = rng.normal(size=90)

    x_ref_spd = np.asarray(spsolve(k_spd.tocsc(), rhs), dtype=np.float64)
    x_pcg, rep_pcg = solve_linear_system(
        k_spd,
        rhs,
        config=LinearSolverConfig(
            method=LinearSolverMethod.TORCH_PCG_JACOBI,
            rtol=1.0e-11,
            block_size=3,
        ),
        is_symmetric=True,
    )
    assert rep_pcg.converged is True
    assert rep_pcg.state is LinearSolverState.CONVERGED
    assert rep_pcg.method_used is LinearSolverMethod.TORCH_PCG_JACOBI
    assert rep_pcg.used_fallback is False
    assert np.linalg.norm(x_pcg - x_ref_spd) / np.linalg.norm(x_ref_spd) < 1.0e-9

    # Symmetry guard must refuse TORCH_PCG_JACOBI on unsymmetric matrices
    with pytest.raises(ValueError, match="unsymmetric"):
        solve_linear_system(
            k_unsym,
            rhs,
            config=LinearSolverConfig(method=LinearSolverMethod.TORCH_PCG_JACOBI),
            is_symmetric=False,
        )

    # Unsymmetric solve via TORCH_BICGSTAB_JACOBI matches SciPy direct
    x_ref_u = np.asarray(spsolve(k_unsym.tocsc(), rhs), dtype=np.float64)
    x_bi, rep_bi = solve_linear_system(
        k_unsym,
        rhs,
        config=LinearSolverConfig(
            method=LinearSolverMethod.TORCH_BICGSTAB_JACOBI,
            rtol=1.0e-11,
            block_size=3,
        ),
        is_symmetric=False,
    )
    assert rep_bi.converged is True
    assert rep_bi.method_used is LinearSolverMethod.TORCH_BICGSTAB_JACOBI
    assert np.linalg.norm(x_bi - x_ref_u) / np.linalg.norm(x_ref_u) < 1.0e-9


def test_torch_pcg_neural_coarse_deflation_reduces_iterations() -> None:
    k_spd, _ = _sample_spd_and_unsym_matrices(150)
    rng = np.random.default_rng(42)
    # Build smooth low-frequency snapshot basis + perturbed target RHS
    t = np.linspace(0.0, np.pi, 150)
    snaps = [np.sin((m + 1) * t) for m in range(6)]
    rhs = k_spd @ (
        0.8 * snaps[0] - 0.5 * snaps[1] + 0.3 * snaps[2]
    ) + 0.05 * rng.normal(size=150)
    deflator = NeuralCoarsePreconditioner.from_snapshots(snaps, max_modes=6)

    x_plain, rep_plain = solve_linear_system(
        k_spd,
        rhs,
        config=LinearSolverConfig(
            method=LinearSolverMethod.TORCH_PCG_JACOBI,
            rtol=1.0e-11,
            use_neural_coarse_deflation=False,
        ),
        is_symmetric=True,
    )
    x_defl, rep_defl = solve_linear_system(
        k_spd,
        rhs,
        config=LinearSolverConfig(
            method=LinearSolverMethod.TORCH_PCG_JACOBI,
            rtol=1.0e-11,
            use_neural_coarse_deflation=True,
        ),
        is_symmetric=True,
        neural_preconditioner=deflator,
    )
    assert rep_plain.converged and rep_defl.converged
    assert rep_defl.used_neural_deflation is True
    assert rep_defl.iterations < rep_plain.iterations
    assert np.linalg.norm(x_defl - x_plain) / np.linalg.norm(x_plain) < 1.0e-9


def test_torch_sparse_and_coo_adjoint_gradients_match_central_fd() -> None:
    k_spd, k_unsym = _sample_spd_and_unsym_matrices(24)
    rng = np.random.default_rng(19)
    probe = torch.tensor(rng.normal(size=24), dtype=torch.float64)

    for is_sym, k_mat in ((True, k_spd), (False, k_unsym)):
        t_csr = TorchCsrMatrix.from_scipy(k_mat, dtype=torch.float64)
        vals = t_csr.values.clone().requires_grad_(True)
        rhs = torch.tensor(rng.normal(size=24), dtype=torch.float64, requires_grad=True)

        u = torch_sparse_solve_adjoint(
            t_csr.crow_indices,
            t_csr.col_indices,
            vals,
            rhs,
            is_symmetric=is_sym,
            rtol=1.0e-12,
        )
        loss = torch.dot(probe, u) + 0.25 * torch.sum(u * u)
        loss.backward()
        assert vals.grad is not None and rhs.grad is not None

        eps = 1.0e-6
        # Check gradients on 4 nonzero entries + 3 RHS entries via central FD
        for idx in (0, 5, 12, vals.numel() - 1):
            with torch.no_grad():
                vp = vals.detach().clone()
                vm = vals.detach().clone()
                vp[idx] += eps
                vm[idx] -= eps
                up = torch_sparse_solve_adjoint(
                    t_csr.crow_indices,
                    t_csr.col_indices,
                    vp,
                    rhs.detach(),
                    is_symmetric=is_sym,
                    rtol=1.0e-12,
                )
                um = torch_sparse_solve_adjoint(
                    t_csr.crow_indices,
                    t_csr.col_indices,
                    vm,
                    rhs.detach(),
                    is_symmetric=is_sym,
                    rtol=1.0e-12,
                )
                lp = float((torch.dot(probe, up) + 0.25 * torch.sum(up * up)).item())
                lm = float((torch.dot(probe, um) + 0.25 * torch.sum(um * um)).item())
            fd = (lp - lm) / (2.0 * eps)
            ana = float(vals.grad[idx].item())
            assert abs(ana - fd) / max(abs(fd), 1.0e-8) < 1.0e-5

        for idx in (0, 9, 23):
            with torch.no_grad():
                bp = rhs.detach().clone()
                bm = rhs.detach().clone()
                bp[idx] += eps
                bm[idx] -= eps
                up = torch_sparse_solve_adjoint(
                    t_csr.crow_indices,
                    t_csr.col_indices,
                    vals.detach(),
                    bp,
                    is_symmetric=is_sym,
                    rtol=1.0e-12,
                )
                um = torch_sparse_solve_adjoint(
                    t_csr.crow_indices,
                    t_csr.col_indices,
                    vals.detach(),
                    bm,
                    is_symmetric=is_sym,
                    rtol=1.0e-12,
                )
                lp = float((torch.dot(probe, up) + 0.25 * torch.sum(up * up)).item())
                lm = float((torch.dot(probe, um) + 0.25 * torch.sum(um * um)).item())
            fd = (lp - lm) / (2.0 * eps)
            ana = float(rhs.grad[idx].item())
            assert abs(ana - fd) / max(abs(fd), 1.0e-8) < 1.0e-5

    # Also verify COO coalescing (duplicate element pairs summed differentiably)
    theta = torch.tensor(1.7, dtype=torch.float64, requires_grad=True)
    rows = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.int64)
    cols = torch.tensor([0, 0, 1, 0, 1, 1], dtype=torch.int64)
    # Duplicate (0,0) = theta + 2.0, (1,1) = 3.0 + theta
    coo_vals = torch.stack(
        [
            theta,
            torch.tensor(2.0, dtype=torch.float64),
            -0.5 * theta,
            -0.5 * theta,
            torch.tensor(3.0, dtype=torch.float64),
            theta,
        ]
    )
    b_vec = torch.tensor([1.0, -2.0], dtype=torch.float64)
    u_coo = torch_coo_solve_adjoint(rows, cols, coo_vals, b_vec, n_dofs=2, rtol=1.0e-13)
    obj = torch.sum(u_coo * u_coo)
    obj.backward()
    assert theta.grad is not None
    # Exact 2x2 dense comparison
    t_val = 1.7
    k_dense = np.array([[t_val + 2.0, -0.5 * t_val], [-0.5 * t_val, t_val + 3.0]])
    u_exact = np.linalg.solve(k_dense, np.array([1.0, -2.0]))
    assert np.allclose(u_coo.detach().numpy(), u_exact, rtol=1.0e-10)
    eps = 1.0e-6
    k_p = np.array(
        [
            [(t_val + eps) + 2.0, -0.5 * (t_val + eps)],
            [-0.5 * (t_val + eps), (t_val + eps) + 3.0],
        ]
    )
    k_m = np.array(
        [
            [(t_val - eps) + 2.0, -0.5 * (t_val - eps)],
            [-0.5 * (t_val - eps), (t_val - eps) + 3.0],
        ]
    )
    fd_t = (
        float(np.sum(np.linalg.solve(k_p, [1.0, -2.0]) ** 2))
        - float(np.sum(np.linalg.solve(k_m, [1.0, -2.0]) ** 2))
    ) / (2.0 * eps)
    assert abs(float(theta.grad.item()) - fd_t) / abs(fd_t) < 1.0e-6


def test_torch_sparse_solver_interoperates_with_torch_fem_backend_3d() -> None:
    mesh = make_brick_tet4_mesh(12.0, 4.0, 4.0, nx=4, ny=2, nz=2)
    mat = _neo_hookean_spec()
    backend = TorchFemBackend3D()

    req_direct = FemRequest3D(
        request_id="beam-direct",
        mesh=mesh,
        material=mat,
        dirichlet_bcs=(
            DirichletBC3D("clamp", ("x_min",), ("x", "y", "z"), (0.0, 0.0, 0.0)),
        ),
        traction_bcs=(TractionBC3D("tip", ("x_max",), (0.0, 0.0, -0.15)),),
        load_steps=2,
        linear_solver=LinearSolverConfig(method=LinearSolverMethod.DIRECT),
    )
    req_torch = FemRequest3D(
        request_id="beam-torch-pcg",
        mesh=mesh,
        material=mat,
        dirichlet_bcs=req_direct.dirichlet_bcs,
        traction_bcs=req_direct.traction_bcs,
        load_steps=2,
        linear_solver=LinearSolverConfig(
            method=LinearSolverMethod.TORCH_PCG_JACOBI,
            rtol=1.0e-11,
            block_size=3,
        ),
    )
    res_d = backend.solve(req_direct)
    res_t = backend.solve(req_torch)
    assert res_d.converged and res_t.converged
    rel_diff = float(
        np.linalg.norm(res_t.nodal_displacement - res_d.nodal_displacement)
        / np.linalg.norm(res_d.nodal_displacement)
    )
    assert rel_diff < 1.0e-9


# ---------------------------------------------------------------------------
# Pillar 3B: Exact Chunked Full-Surface Streaming & Decoupled State Cache
# ---------------------------------------------------------------------------


def test_chunked_surface_encoding_exact_parity_multiblock_masked_and_autograd() -> None:
    torch.manual_seed(3)
    cfg = Surface3DConfig(
        parameter_dim=2,
        surface_feature_dim=6,
        hidden_dim=24,
        slice_count=6,
        num_heads=4,
        num_blocks=3,
        adaptive_temperature=True,
    )
    op = Surface3DEnergyOperator(cfg).to(dtype=torch.float64)
    b, m = 2, 113  # intentionally non-divisible by chunk size
    cent = torch.randn((b, m, 3), dtype=torch.float64)
    norm = torch.nn.functional.normalize(
        torch.randn((b, m, 3), dtype=torch.float64), dim=-1
    )
    area = torch.rand((b, m), dtype=torch.float64) + 0.1
    feat = torch.randn((b, m, 6), dtype=torch.float64)
    mask = torch.ones((b, m), dtype=torch.float64)
    mask[0, 80:] = 0.0
    mask[1, 95:] = 0.0

    # Forward parity across full vs chunked (chunk_size=17)
    enc_full = op.encode_surface(cent, norm, area, feat, surface_mask=mask)
    enc_chunk = op.encode_surface(
        cent, norm, area, feat, surface_mask=mask, encode_chunk_size=17
    )
    assert float((enc_full.origin - enc_chunk.origin).abs().max().item()) < 1.0e-14
    assert float((enc_full.extent - enc_chunk.extent).abs().max().item()) < 1.0e-14
    assert (
        float((enc_full.slice_tokens - enc_chunk.slice_tokens).abs().max().item())
        < 1.0e-12
    )

    # Exact autograd gradient parity between unchunked and chunked streaming
    op.zero_grad()
    loss_full = enc_full.slice_tokens.square().sum()
    loss_full.backward()
    grads_full = [
        p.grad.detach().clone() for p in op.parameters() if p.grad is not None
    ]

    op.zero_grad()
    enc_chunk2 = op.encode_surface(
        cent, norm, area, feat, surface_mask=mask, encode_chunk_size=17
    )
    loss_chunk = enc_chunk2.slice_tokens.square().sum()
    loss_chunk.backward()
    grads_chunk = [
        p.grad.detach().clone() for p in op.parameters() if p.grad is not None
    ]
    assert len(grads_full) == len(grads_chunk) and len(grads_full) > 0
    for gf, gc in zip(grads_full, grads_chunk, strict=True):
        assert float((gf - gc).abs().max().item()) < 1.0e-11


def test_chunked_encoding_scales_to_50k_facets_and_cache_invalidates_on_weight_change() -> (
    None
):
    torch.manual_seed(5)
    cfg = Surface3DConfig(
        parameter_dim=2,
        surface_feature_dim=6,
        hidden_dim=16,
        slice_count=8,
        num_heads=4,
        num_blocks=2,
        encode_chunk_size=4096,
        decode_chunk_size=2048,
    )
    op = Surface3DEnergyOperator(cfg).to(dtype=torch.float32)
    m = 50_000
    cent = torch.rand((1, m, 3), dtype=torch.float32)
    norm = torch.nn.functional.normalize(
        torch.randn((1, m, 3), dtype=torch.float32), dim=-1
    )
    area = torch.ones((1, m), dtype=torch.float32) * 0.01
    feat = torch.zeros((1, m, 6), dtype=torch.float32)

    cache = Surface3DEncodingCache(max_entries=2)
    enc1, hit1 = cache.encode_or_get(
        op,
        geometry_key="mesh-50k-a",
        centroids=cent,
        normals=norm,
        area_weights=area,
        features=feat,
    )
    assert hit1 is False
    assert enc1.slice_tokens.shape == (1, 8, 16)
    assert bool(torch.isfinite(enc1.slice_tokens).all().item())

    # Second query on same geometry hits cache
    enc2, hit2 = cache.encode_or_get(
        op,
        geometry_key="mesh-50k-a",
        centroids=cent,
        normals=norm,
        area_weights=area,
        features=feat,
    )
    assert hit2 is True
    assert torch.equal(enc1.slice_tokens, enc2.slice_tokens)

    # Mutating operator weights invalidates cache automatically
    with torch.no_grad():
        for p in op.parameters():
            p.add_(0.05)
            break
    enc3, hit3 = cache.encode_or_get(
        op,
        geometry_key="mesh-50k-a",
        centroids=cent,
        normals=norm,
        area_weights=area,
        features=feat,
    )
    assert hit3 is False
    assert not torch.equal(enc1.slice_tokens, enc3.slice_tokens)

    # LRU eviction check (max_entries=2)
    cache.encode_or_get(
        op,
        geometry_key="mesh-50k-b",
        centroids=cent[:, :64],
        normals=norm[:, :64],
        area_weights=area[:, :64],
        features=feat[:, :64],
    )
    cache.encode_or_get(
        op,
        geometry_key="mesh-50k-c",
        centroids=cent[:, :64],
        normals=norm[:, :64],
        area_weights=area[:, :64],
        features=feat[:, :64],
    )
    assert cache.size == 2 and cache.evictions >= 1


# ---------------------------------------------------------------------------
# Pillar 3A: Pre-PINO Variational Preconditioning + Full FormaMech Interop
# ---------------------------------------------------------------------------


def test_helmholtz_preconditioner_strict_spd_descent_on_tet4_and_tet10() -> None:
    for mesh in (
        make_brick_tet4_mesh(10.0, 4.0, 4.0, nx=3, ny=2, nz=2),
        make_brick_tet10_mesh(10.0, 4.0, 4.0, nx=2, ny=1, nz=1),
    ):
        nodes_t = torch.tensor(mesh.nodes, dtype=torch.float64)
        clamped = face_node_indices_3d(mesh, ("x_min",))
        pre = MeshHelmholtzPreconditioner.from_mesh_connectivity(
            nodes_t, mesh.cells, clamped_node_indices=clamped, alpha=2.5, cg_sweeps=18
        )
        grad_op = TetDiscreteGradientOperator.from_tet_mesh(nodes_t, mesh.cells)
        assert abs(grad_op.total_volume - 160.0) < 1.0e-8

        torch.manual_seed(0)
        r = torch.randn((2, len(mesh.nodes), 3), dtype=torch.float64)
        z = pre.apply(r)
        # Clamped DOFs must be identically zero
        assert float(z[:, clamped, :].abs().max().item()) == 0.0
        # Strict SPD descent: <r_free, z> > 0 for every batch sample
        r_free = r * pre.free_mask.view(1, -1, 1)
        dots = torch.sum(r_free * z, dim=(1, 2))
        assert bool((dots > 0.0).all().item())

        # Matrix-free linearized elasticity preconditioner K_0^{-1} (pure PyTorch)
        elast_pre = ElasticityOperatorPreconditioner(
            grad_op,
            n_nodes=len(mesh.nodes),
            youngs_modulus_mpa=12.0,
            poisson_ratio=0.35,
            clamped_node_indices=clamped,
            cg_sweeps=30,
        )
        z_el = elast_pre.apply(r)
        assert float(z_el[:, clamped, :].abs().max().item()) == 0.0
        dots_el = torch.sum(r_free * z_el, dim=(1, 2))
        assert bool((dots_el > 0.0).all().item())


def test_pre_pino_improves_label_free_3d_deep_ritz_and_interoperates_with_bundle_serving(
    tmp_path: Path,
) -> None:
    """Zero-label 3D Deep Ritz: Pre-PINO vs raw Adam + save/load bundle + exact torch-PCG serve."""
    mesh = make_brick_tet4_mesh(12.0, 4.0, 4.0, nx=4, ny=2, nz=2)
    mat = _neo_hookean_spec(e_mpa=12.0, nu=0.35)
    lifting = PlanarClampLifting3D(
        axis="x", plane_coord=0.0, extent_mm=12.0, displacement_scale_mm=1.0
    )

    train_cases = (
        LoadCase3D(
            "c1", (-1.0, 0.0), (TractionBC3D("tip", ("x_max",), (0.0, 0.0, -0.10)),)
        ),
        LoadCase3D(
            "c2", (1.0, 0.0), (TractionBC3D("tip", ("x_max",), (0.0, 0.0, -0.20)),)
        ),
    )
    holdout_case = LoadCase3D(
        "ho", (0.0, 0.0), (TractionBC3D("tip", ("x_max",), (0.0, 0.0, -0.15)),)
    )
    # Ground-truth FEM on unseen holdout ONLY (zero labels passed to training!)
    fem_ho = TorchFemBackend3D().solve(
        FemRequest3D(
            request_id="ho-ref",
            mesh=mesh,
            material=mat,
            dirichlet_bcs=(
                DirichletBC3D("clamp", ("x_min",), ("x", "y", "z"), (0.0, 0.0, 0.0)),
            ),
            traction_bcs=holdout_case.traction_bcs,
            load_steps=2,
            linear_solver=LinearSolverConfig(
                method=LinearSolverMethod.TORCH_PCG_JACOBI
            ),
        )
    )
    assert fem_ho.converged
    u_ref = fem_ho.nodal_displacement

    op_cfg = Surface3DConfig(
        parameter_dim=2,
        hidden_dim=24,
        slice_count=6,
        num_heads=4,
        num_blocks=2,
        encode_chunk_size=32,
    )

    # 1) Unpreconditioned baseline (label-free Deep Ritz)
    bundle_raw = train_surface_3d_operator(
        mesh,
        mat,
        clamped_face_tags=("x_min",),
        loaded_face_tags=("x_max",),
        lifting=lifting,
        train_cases=train_cases,
        operator_config=op_cfg,
        training_config=Surface3DTrainingConfig(
            epochs=45, learning_rate=5.0e-3, preconditioning=None, seed=0
        ),
    )
    # 2) Track 3A Pre-PINO (label-free Sobolev/Helmholtz + L-BFGS)
    bundle_pre = train_surface_3d_operator(
        mesh,
        mat,
        clamped_face_tags=("x_min",),
        loaded_face_tags=("x_max",),
        lifting=lifting,
        train_cases=train_cases,
        operator_config=op_cfg,
        training_config=Surface3DTrainingConfig(
            epochs=45,
            learning_rate=5.0e-3,
            preconditioning=PrePinoConfig(
                kind=PreconditionerKind.SOBOLEV_LBFGS,
                lbfgs_steps=120,
            ),
            seed=0,
        ),
    )

    assert (
        bundle_pre.training_summary.training_mode == "variational-pre-pino-label-free"
    )
    diag = bundle_pre.training_summary.preconditioning_diagnostics
    assert diag is not None
    assert diag.mean_energy_descent_dot > 0.0
    assert diag.residual_reduction_ratio < 0.10

    pred_raw = predict_3d_bundle(bundle_raw, holdout_case, mode="fast")
    pred_pre = predict_3d_bundle(bundle_pre, holdout_case, mode="fast")
    err_raw = float(
        np.linalg.norm(pred_raw.nodal_displacement - u_ref) / np.linalg.norm(u_ref)
    )
    err_pre = float(
        np.linalg.norm(pred_pre.nodal_displacement - u_ref) / np.linalg.norm(u_ref)
    )
    assert err_pre < err_raw * 0.35, (
        f"Expected Pre-PINO to cut label-free error by >3x, got pre={err_pre:.4f} vs raw={err_raw:.4f}"
    )

    # Full bundle round-trip + SHA-256 verification + exact warm-started serving!
    bdir = tmp_path / "pre_pino_bundle"
    save_surface_3d_bundle(bundle_pre, bdir)
    reloaded = load_surface_3d_bundle(bdir)
    assert reloaded.bundle_hash == bundle_pre.bundle_hash
    assert reloaded.training_summary.preconditioning_diagnostics is not None

    pred_reloaded = predict_3d_bundle(reloaded, holdout_case, mode="fast")
    assert np.allclose(
        pred_reloaded.nodal_displacement, pred_pre.nodal_displacement, atol=1.0e-12
    )
    pred_exact = predict_3d_bundle(reloaded, holdout_case, mode="exact")
    assert pred_exact.fem_result is not None and pred_exact.fem_result.converged
    assert (
        float(
            np.linalg.norm(pred_exact.nodal_displacement - u_ref)
            / np.linalg.norm(u_ref)
        )
        < 1.0e-8
    )


def test_pre_pino_parametric_3d_multimesh_training_and_chunked_encoding() -> None:
    """Multi-mesh heterogeneous 3D CAD training interoperates with Pre-PINO + chunked 3B encoding."""
    spec = default_holed_block_3d_spec(mesh_size_mm=7.5)
    doe = sample_parametric_cad_3d_doe(spec, count=2, seed_offset=2)
    physics = Parametric3DPhysicsConfig(
        youngs_modulus_mpa=15.0,
        poisson_ratio=0.35,
        traction_mpa=(0.25, 0.0, 0.0),
        load_steps=1,
    )
    bundle = train_parametric_3d_operator(
        spec,
        physics,
        doe.instances,
        operator_config=Surface3DConfig(
            parameter_dim=3,
            surface_feature_dim=SURFACE_3D_GALE_FEATURE_DIM,
            hidden_dim=16,
            slice_count=4,
            num_blocks=1,
            num_heads=2,
            encode_chunk_size=16,
        ),
        training_config=Parametric3DTrainingConfig(
            epochs=8,
            learning_rate=4.0e-3,
            use_fem_supervision=False,
            preconditioning=PrePinoConfig(
                kind=PreconditionerKind.SOBOLEV_LBFGS,
                lbfgs_steps=10,
            ),
            seed=0,
        ),
    )
    assert bundle.training_mode == "variational-pre-pino-label-free"
    assert len(bundle.loss_history) >= 8
    assert bundle.loss_history[-1] < bundle.loss_history[0]
    pred = predict_parametric_3d(bundle, doe.instances[0].parameters, mode="fast")
    assert np.all(np.isfinite(pred.nodal_displacement))
    assert float(np.linalg.norm(pred.nodal_displacement)) > 0.0
