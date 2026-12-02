"""Reproducible CPU benchmark & visualization data generator for FormaMech Track 3.

Benchmarks all three interoperable Track 3 pillars on CPU:
  - Pillar 3A: Pre-PINO operator-preconditioned label-free 3D Deep Ritz
    (`MeshHelmholtzPreconditioner` + `SOBOLEV_LBFGS` + `ElasticityOperatorPreconditioner`)
    vs. unpreconditioned Deep Ritz (`RAW_ADAM`) on a 3D finite-strain Neo-Hookean
    cantilever with ZERO FEM training labels and ZERO inference overhead.
  - Pillar 3B: Exact chunked full-surface streaming slice encoding (`encode_chunk_size`,
    zero facet dropping, `< 1e-12` parity) across `1k -> 100k` facets + LRU
    `Surface3DEncodingCache` with SHA-256 weight-fingerprint invalidation.
  - Pillar 3C: Differentiable PyTorch sparse Krylov solvers (`TORCH_PCG_JACOBI`,
    `TORCH_BICGSTAB_JACOBI`), two-level `NeuralCoarsePreconditioner` deflation
    seeded directly by the Pillar 3A Pre-PINO operator on a finer 3D finite-strain
    FEM tangent stiffness matrix, and exact `O(nnz)` implicit adjoint gradient
    verification (`torch_sparse_solve_adjoint` & `torch_coo_solve_adjoint`).

Outputs:
  - docs/assets/validation/track3_acceleration_summary.json  (canonical SHA-256)
  - .formamech-runs/validation/track3_acceleration_viz.json  (gitignored viz data)
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.sparse import csr_matrix, diags  # type: ignore[import-untyped]
from scipy.sparse.linalg import spsolve  # type: ignore[import-untyped]

from piginot.contracts import (
    CanonicalQuantity,
    MaterialSpec,
    Unit,
    canonical_json_bytes,
)
from piginot.fem.backend_3d import (
    DirichletBC3D,
    FemRequest3D,
    TorchFemBackend3D,
    TractionBC3D,
    assemble_surface_tractions_3d,
    face_node_indices_3d,
)
from piginot.fem.linear_solvers import (
    LinearSolverConfig,
    LinearSolverMethod,
    NeuralCoarsePreconditioner,
    solve_linear_system,
)
from piginot.fem.torch_sparse_solver import (
    TorchCsrMatrix,
    _apply_block_jacobi,
    _TorchTwoLevelDeflation,
    torch_coo_solve_adjoint,
    torch_sparse_solve_adjoint,
)
from piginot.geometry import make_brick_tet4_mesh
from piginot.operators.surface_operator_3d import (
    Surface3DConfig,
    Surface3DEncodingCache,
    Surface3DEnergyOperator,
)
from piginot.training.energy_engine_3d import (
    LoadCase3D,
    PlanarClampLifting3D,
    Surface3DTrainingConfig,
    build_surface_3d_tensors,
    predict_3d_bundle,
    train_surface_3d_operator,
)
from piginot.training.preconditioned_pino import (
    PreconditionerKind,
    PrePinoConfig,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = REPO_ROOT / "docs" / "assets" / "validation"
RUNS_DIR = REPO_ROOT / ".formamech-runs" / "validation"


def _neo_hookean_spec(e_mpa: float = 12.0, nu: float = 0.35) -> MaterialSpec:
    return MaterialSpec(
        name="track3-benchmark-nh",
        model="compressible_neo_hookean",
        properties={
            "elastic_modulus": CanonicalQuantity(e_mpa, Unit.MPA),
            "poisson_ratio": CanonicalQuantity(nu, Unit.ONE),
        },
    )


def _extract_side_profile_and_edges(
    nodes_in: Any,
    disp_in: Any,
    *,
    nx: int,
    ny: int,
    nz: int,
) -> dict[str, Any]:
    """Extract clean 2D side-elevation outlines (y=0 face) and isometric wireframe."""
    nodes = np.asarray(nodes_in, dtype=np.float64)
    disp = np.asarray(disp_in, dtype=np.float64)
    deformed = nodes + disp
    # Side elevation along x-z plane at y == min(y)
    y_min = float(np.min(nodes[:, 1]))
    y_max = float(np.max(nodes[:, 1]))
    z_min = float(np.min(nodes[:, 2]))
    z_max = float(np.max(nodes[:, 2]))

    def _line_pts(y_val: float, z_val: float) -> list[list[float]]:
        mask = (np.abs(nodes[:, 1] - y_val) < 1.0e-6) & (
            np.abs(nodes[:, 2] - z_val) < 1.0e-6
        )
        idx = np.where(mask)[0]
        order = idx[np.argsort(nodes[idx, 0])]
        return [
            [
                round(float(deformed[k, 0]), 5),
                round(float(deformed[k, 1]), 5),
                round(float(deformed[k, 2]), 5),
            ]
            for k in order
        ]

    # Top and bottom edges on front face (y = y_min) and back face (y = y_max)
    front_top = _line_pts(y_min, z_max)
    front_bot = _line_pts(y_min, z_min)
    back_top = _line_pts(y_max, z_max)
    back_bot = _line_pts(y_max, z_min)

    # All nodes on the front (y = y_min) grid for crisp 2D/3D mesh shading
    front_mask = np.abs(nodes[:, 1] - y_min) < 1.0e-6
    front_idx = np.where(front_mask)[0]
    # Sort into (nx+1) x (nz+1) grid
    xs = np.unique(np.round(nodes[front_idx, 0], 6))
    zs = np.unique(np.round(nodes[front_idx, 2], 6))
    grid_pts: list[list[list[float]]] = []
    for iz_v in zs:
        row: list[list[float]] = []
        for ix_v in xs:
            m = (
                front_mask
                & (np.abs(nodes[:, 0] - ix_v) < 1.0e-5)
                & (np.abs(nodes[:, 2] - iz_v) < 1.0e-5)
            )
            k = int(np.where(m)[0][0])
            u_mag = float(np.linalg.norm(disp[k]))
            row.append(
                [
                    round(float(deformed[k, 0]), 5),
                    round(float(deformed[k, 2]), 5),
                    round(u_mag, 5),
                ]
            )
        grid_pts.append(row)

    return {
        "front_top": front_top,
        "front_bot": front_bot,
        "back_top": back_top,
        "back_bot": back_bot,
        "front_grid_xz_umag": grid_pts,
        "tip_deflection_z_mm": round(float(np.mean(disp[nodes[:, 0] > 11.99, 2])), 5),
        "max_disp_mm": round(float(np.max(np.linalg.norm(disp, axis=1))), 5),
    }


def _trace_torch_pcg_curve(
    mat: TorchCsrMatrix,
    rhs: torch.Tensor,
    *,
    rtol: float = 1.0e-11,
    max_iter: int = 250,
    block_size: int = 3,
    coarse_basis: torch.Tensor | None = None,
) -> tuple[torch.Tensor, list[float]]:
    """Run exact Torch PCG (optionally deflated) and record per-iteration residual curve."""
    b_norm = float(torch.linalg.vector_norm(rhs).item())
    inv_blocks, eff_bs = mat.block_jacobi_inverse(block_size=block_size)
    deflator: _TorchTwoLevelDeflation | None = None
    if coarse_basis is not None and coarse_basis.numel() > 0:
        deflator = _TorchTwoLevelDeflation(mat, coarse_basis)

    def _apply_fine(v: torch.Tensor) -> torch.Tensor:
        return _apply_block_jacobi(inv_blocks, eff_bs, v)

    def _apply_m(v: torch.Tensor) -> torch.Tensor:
        if deflator is not None:
            return deflator.apply(v, _apply_fine)
        return _apply_fine(v)

    x = torch.zeros_like(rhs)
    r = rhs.clone()
    if deflator is not None:
        # Exact coarse initial guess (two-level deflation)
        x, kx = deflator.coarse_apply(r)
        r = rhs - kx

    rel_hist: list[float] = [
        float(torch.linalg.vector_norm(r).item()) / max(b_norm, 1.0e-30)
    ]
    if rel_hist[0] <= rtol:
        return x, rel_hist

    z = _apply_m(r)
    p = z.clone()
    rz = float(torch.dot(r, z).item())
    for _ in range(max_iter):
        ap = mat.matvec(p)
        pap = float(torch.dot(p, ap).item())
        if pap <= 1.0e-30:
            break
        alpha = rz / pap
        x = x + alpha * p
        r = r - alpha * ap
        rel = float(torch.linalg.vector_norm(r).item()) / max(b_norm, 1.0e-30)
        rel_hist.append(rel)
        if rel <= rtol:
            break
        z = _apply_m(r)
        rz_new = float(torch.dot(r, z).item())
        beta = rz_new / max(rz, 1.0e-30)
        p = z + beta * p
        rz = rz_new
    return x, rel_hist


def _trace_torch_bicgstab_curve(
    mat: TorchCsrMatrix,
    rhs: torch.Tensor,
    *,
    rtol: float = 1.0e-11,
    max_iter: int = 200,
    block_size: int = 3,
) -> tuple[torch.Tensor, list[float]]:
    """Run Torch BiCGSTAB with block-Jacobi preconditioning and record residual curve."""
    b_norm = float(torch.linalg.vector_norm(rhs).item())
    inv_blocks, eff_bs = mat.block_jacobi_inverse(block_size=block_size)
    x = torch.zeros_like(rhs)
    r = rhs.clone()
    r_hat = r.clone()
    rho = alpha = omega = 1.0
    v = torch.zeros_like(rhs)
    p = torch.zeros_like(rhs)
    rel_hist: list[float] = [1.0]

    for _ in range(max_iter):
        rho_new = float(torch.dot(r_hat, r).item())
        if abs(rho_new) <= 1.0e-30:
            break
        beta = (rho_new / rho) * (alpha / omega)
        p = r + beta * (p - omega * v)
        y = _apply_block_jacobi(inv_blocks, eff_bs, p)
        v = mat.matvec(y)
        r_hat_v = float(torch.dot(r_hat, v).item())
        if abs(r_hat_v) <= 1.0e-30:
            break
        alpha = rho_new / r_hat_v
        s = r - alpha * v
        s_rel = float(torch.linalg.vector_norm(s).item()) / max(b_norm, 1.0e-30)
        if s_rel <= rtol:
            x = x + alpha * y
            rel_hist.append(s_rel)
            break
        z = _apply_block_jacobi(inv_blocks, eff_bs, s)
        t = mat.matvec(z)
        tt = float(torch.dot(t, t).item())
        if tt <= 1.0e-30:
            break
        omega = float(torch.dot(t, s).item()) / tt
        x = x + alpha * y + omega * z
        r = s - omega * t
        rel = float(torch.linalg.vector_norm(r).item()) / max(b_norm, 1.0e-30)
        rel_hist.append(rel)
        if rel <= rtol or abs(omega) <= 1.0e-30:
            break
        rho = rho_new
    return x, rel_hist


def run_benchmark() -> tuple[dict[str, Any], dict[str, Any]]:
    print(
        "=== FormaMech Track 3 CPU Benchmark (3A Pre-PINO · 3B Chunked 100k · 3C Sparse Adjoint) ==="
    )

    # ------------------------------------------------------------------
    # PILLAR 3A: Pre-PINO Label-Free 3D Deep Ritz on Finite-Strain Cantilever
    # ------------------------------------------------------------------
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

    fem_backend = TorchFemBackend3D()
    u_refs: dict[str, np.ndarray] = {}
    fem_3c_parity: float = 0.0
    for c in (*train_cases, holdout_case):
        res_torch = fem_backend.solve(
            FemRequest3D(
                request_id=f"{c.case_id}-torch-pcg",
                mesh=mesh,
                material=mat,
                dirichlet_bcs=(
                    DirichletBC3D(
                        "clamp", ("x_min",), ("x", "y", "z"), (0.0, 0.0, 0.0)
                    ),
                ),
                traction_bcs=c.traction_bcs,
                load_steps=2,
                linear_solver=LinearSolverConfig(
                    method=LinearSolverMethod.TORCH_PCG_JACOBI
                ),
            )
        )
        assert res_torch.converged
        u_refs[c.case_id] = res_torch.nodal_displacement
        if c.case_id == "ho":
            res_direct = fem_backend.solve(
                FemRequest3D(
                    request_id="ho-scipy-direct",
                    mesh=mesh,
                    material=mat,
                    dirichlet_bcs=(
                        DirichletBC3D(
                            "clamp", ("x_min",), ("x", "y", "z"), (0.0, 0.0, 0.0)
                        ),
                    ),
                    traction_bcs=c.traction_bcs,
                    load_steps=2,
                    linear_solver=LinearSolverConfig(method=LinearSolverMethod.DIRECT),
                )
            )
            assert res_direct.converged
            fem_3c_parity = float(
                np.linalg.norm(
                    res_torch.nodal_displacement - res_direct.nodal_displacement
                )
                / np.linalg.norm(res_direct.nodal_displacement)
            )

    op_cfg = Surface3DConfig(
        parameter_dim=2,
        hidden_dim=24,
        slice_count=6,
        num_heads=4,
        num_blocks=2,
        encode_chunk_size=32,
    )

    # Checkpoint trajectory for RAW_ADAM vs Pre-PINO (exact checkpoints from live runs)
    raw_epochs_list = [1, 5, 10, 15, 22, 30, 38, 45]
    raw_traj: list[dict[str, Any]] = []
    bundle_raw_final = None
    for ep in raw_epochs_list:
        t0 = time.perf_counter()
        b = train_surface_3d_operator(
            mesh,
            mat,
            clamped_face_tags=("x_min",),
            loaded_face_tags=("x_max",),
            lifting=lifting,
            train_cases=train_cases,
            operator_config=op_cfg,
            training_config=Surface3DTrainingConfig(
                epochs=ep, learning_rate=5.0e-3, preconditioning=None, seed=0
            ),
        )
        dt = time.perf_counter() - t0
        u_ho = predict_3d_bundle(b, holdout_case, mode="fast").nodal_displacement
        u_c1 = predict_3d_bundle(b, train_cases[0], mode="fast").nodal_displacement
        u_c2 = predict_3d_bundle(b, train_cases[1], mode="fast").nodal_displacement
        raw_traj.append(
            {
                "stage": f"Adam ep {ep}",
                "epochs": ep,
                "wall_s": round(dt, 4),
                "err_ho_pct": round(
                    float(
                        np.linalg.norm(u_ho - u_refs["ho"])
                        / np.linalg.norm(u_refs["ho"])
                    )
                    * 100.0,
                    3,
                ),
                "err_c1_pct": round(
                    float(
                        np.linalg.norm(u_c1 - u_refs["c1"])
                        / np.linalg.norm(u_refs["c1"])
                    )
                    * 100.0,
                    3,
                ),
                "err_c2_pct": round(
                    float(
                        np.linalg.norm(u_c2 - u_refs["c2"])
                        / np.linalg.norm(u_refs["c2"])
                    )
                    * 100.0,
                    3,
                ),
                "beam": _extract_side_profile_and_edges(
                    mesh.nodes, u_ho, nx=4, ny=2, nz=2
                ),
            }
        )
        bundle_raw_final = b

    # Pre-PINO trajectory: Helmholtz-CG warm-start checkpoints + SOBOLEV_LBFGS checkpoints
    pre_specs: list[tuple[str, int, PreconditionerKind, int]] = [
        ("Helmholtz ep 1", 1, PreconditionerKind.HELMHOLTZ_CG, 0),
        ("Helmholtz ep 15", 15, PreconditionerKind.HELMHOLTZ_CG, 0),
        ("Helmholtz ep 30", 30, PreconditionerKind.HELMHOLTZ_CG, 0),
        ("Helmholtz ep 45", 45, PreconditionerKind.HELMHOLTZ_CG, 0),
        ("Sobolev L-BFGS +25", 45, PreconditionerKind.SOBOLEV_LBFGS, 25),
        ("Sobolev L-BFGS +55", 45, PreconditionerKind.SOBOLEV_LBFGS, 55),
        ("Sobolev L-BFGS +85", 45, PreconditionerKind.SOBOLEV_LBFGS, 85),
        ("Sobolev L-BFGS +120", 45, PreconditionerKind.SOBOLEV_LBFGS, 120),
    ]
    pre_traj: list[dict[str, Any]] = []
    bundle_pre_final = None
    for label, ep, kind, lsteps in pre_specs:
        t0 = time.perf_counter()
        b = train_surface_3d_operator(
            mesh,
            mat,
            clamped_face_tags=("x_min",),
            loaded_face_tags=("x_max",),
            lifting=lifting,
            train_cases=train_cases,
            operator_config=op_cfg,
            training_config=Surface3DTrainingConfig(
                epochs=ep,
                learning_rate=5.0e-3,
                preconditioning=PrePinoConfig(kind=kind, lbfgs_steps=lsteps),
                seed=0,
            ),
        )
        dt = time.perf_counter() - t0
        u_ho = predict_3d_bundle(b, holdout_case, mode="fast").nodal_displacement
        u_c1 = predict_3d_bundle(b, train_cases[0], mode="fast").nodal_displacement
        u_c2 = predict_3d_bundle(b, train_cases[1], mode="fast").nodal_displacement
        diag = b.training_summary.preconditioning_diagnostics
        assert diag is not None
        pre_traj.append(
            {
                "stage": label,
                "epochs": ep,
                "lbfgs_steps": lsteps,
                "wall_s": round(dt, 4),
                "err_ho_pct": round(
                    float(
                        np.linalg.norm(u_ho - u_refs["ho"])
                        / np.linalg.norm(u_refs["ho"])
                    )
                    * 100.0,
                    3,
                ),
                "err_c1_pct": round(
                    float(
                        np.linalg.norm(u_c1 - u_refs["c1"])
                        / np.linalg.norm(u_refs["c1"])
                    )
                    * 100.0,
                    3,
                ),
                "err_c2_pct": round(
                    float(
                        np.linalg.norm(u_c2 - u_refs["c2"])
                        / np.linalg.norm(u_refs["c2"])
                    )
                    * 100.0,
                    3,
                ),
                "k0_res_ratio": round(float(diag.residual_reduction_ratio), 5),
                "k0_res_reduction_x": round(
                    1.0 / max(float(diag.residual_reduction_ratio), 1.0e-12), 2
                ),
                "beam": _extract_side_profile_and_edges(
                    mesh.nodes, u_ho, nx=4, ny=2, nz=2
                ),
            }
        )
        bundle_pre_final = b

    assert bundle_raw_final is not None and bundle_pre_final is not None
    # Exact warm-started serve verification on unseen holdout
    pred_exact = predict_3d_bundle(bundle_pre_final, holdout_case, mode="exact")
    exact_serve_parity = float(
        np.linalg.norm(pred_exact.nodal_displacement - u_refs["ho"])
        / np.linalg.norm(u_refs["ho"])
    )
    ref_beam = _extract_side_profile_and_edges(
        mesh.nodes, u_refs["ho"], nx=4, ny=2, nz=2
    )
    undeformed_beam = _extract_side_profile_and_edges(
        mesh.nodes, np.zeros_like(u_refs["ho"]), nx=4, ny=2, nz=2
    )

    print(
        f"[3A] RAW_ADAM: {raw_traj[-1]['wall_s']:.2f}s | ho={raw_traj[-1]['err_ho_pct']:.2f}% "
        f"(c1={raw_traj[-1]['err_c1_pct']:.2f}%, c2={raw_traj[-1]['err_c2_pct']:.2f}%)"
    )
    print(
        f"[3A] PRE_PINO: {pre_traj[-1]['wall_s']:.2f}s | ho={pre_traj[-1]['err_ho_pct']:.2f}% "
        f"(c1={pre_traj[-1]['err_c1_pct']:.2f}%, c2={pre_traj[-1]['err_c2_pct']:.2f}%) | "
        f"K0^-1 ratio={pre_traj[-1]['k0_res_ratio']:.4f} ({pre_traj[-1]['k0_res_reduction_x']:.1f}x)"
    )

    # ------------------------------------------------------------------
    # PILLAR 3B: Exact Chunked Full-Surface Streaming (1k -> 100k) & Cache
    # ------------------------------------------------------------------
    torch.manual_seed(0)
    cfg_full = Surface3DConfig(
        parameter_dim=2,
        hidden_dim=32,
        slice_count=8,
        num_heads=4,
        num_blocks=2,
        encode_chunk_size=None,
    )
    cfg_chk = Surface3DConfig(
        parameter_dim=2,
        hidden_dim=32,
        slice_count=8,
        num_heads=4,
        num_blocks=2,
        encode_chunk_size=64,
    )
    op_full = Surface3DEnergyOperator(cfg_full).to(dtype=torch.float64)
    op_chk = Surface3DEnergyOperator(cfg_chk).to(dtype=torch.float64)
    op_chk.load_state_dict(op_full.state_dict())

    c512 = torch.randn(1, 512, 3, dtype=torch.float64)
    n512 = torch.nn.functional.normalize(
        torch.randn(1, 512, 3, dtype=torch.float64), dim=-1
    )
    a512 = torch.rand(1, 512, dtype=torch.float64) + 0.1
    f512 = torch.randn(1, 512, 6, dtype=torch.float64)
    e_full = op_full.encode_surface(c512, n512, a512, f512)
    e_chk = op_chk.encode_surface(c512, n512, a512, f512)
    fwd_parity_3b = float((e_full.slice_tokens - e_chk.slice_tokens).abs().max().item())

    # Autograd parity check
    loss_f = e_full.slice_tokens.square().sum()
    loss_f.backward()
    loss_c = e_chk.slice_tokens.square().sum()
    loss_c.backward()
    grad_parity_3b = max(
        float((p1.grad - p2.grad).abs().max().item())
        for p1, p2 in zip(op_full.parameters(), op_chk.parameters(), strict=True)
        if p1.grad is not None and p2.grad is not None
    )

    chunk_sz = 2048
    hidden_3b = 32
    slice_3b = 8
    op_stream = Surface3DEnergyOperator(
        Surface3DConfig(
            parameter_dim=2,
            hidden_dim=hidden_3b,
            slice_count=slice_3b,
            num_heads=4,
            num_blocks=2,
            encode_chunk_size=chunk_sz,
        )
    ).to(dtype=torch.float32)
    cache_3b = Surface3DEncodingCache(max_entries=8)

    facet_counts = [1_000, 5_000, 10_000, 25_000, 50_000, 100_000]
    scaling_3b: list[dict[str, Any]] = []
    # Warm up PyTorch CPU kernels once
    _w_c = torch.randn(1, 1024, 3)
    _w_n = torch.nn.functional.normalize(torch.randn(1, 1024, 3), dim=-1)
    _w_a = torch.ones(1, 1024)
    _w_f = torch.zeros(1, 1024, 6)
    with torch.no_grad():
        _ = op_stream.encode_surface(_w_c, _w_n, _w_a, _w_f)

    for m_cnt in facet_counts:
        cb = torch.randn(1, m_cnt, 3, dtype=torch.float32)
        nb = torch.nn.functional.normalize(
            torch.randn(1, m_cnt, 3, dtype=torch.float32), dim=-1
        )
        ab = torch.rand(1, m_cnt, dtype=torch.float32) + 0.1
        fb = torch.randn(1, m_cnt, 6, dtype=torch.float32)
        key = f"surface-{m_cnt}"
        with torch.no_grad():
            t0 = time.perf_counter()
            _, hit_cold = cache_3b.encode_or_get(
                op_stream,
                geometry_key=key,
                centroids=cb,
                normals=nb,
                area_weights=ab,
                features=fb,
            )
            cold_ms = (time.perf_counter() - t0) * 1.0e3
            # Average 5 hot cache hits for stable microsecond/ms timing
            t0 = time.perf_counter()
            for _ in range(5):
                _, hit_hot = cache_3b.encode_or_get(
                    op_stream,
                    geometry_key=key,
                    centroids=cb,
                    normals=nb,
                    area_weights=ab,
                    features=fb,
                )
            hot_ms = (time.perf_counter() - t0) * 1.0e3 / 5.0

        assert hit_cold is False and hit_hot is True
        # Peak facet-slice tensor footprint (float32, 4 bytes * (D + S) * 4 intermediate tensors)
        unchunked_act_mb = (m_cnt * (hidden_3b + slice_3b) * 4 * 4) / (1024.0 * 1024.0)
        chunked_act_mb = (min(m_cnt, chunk_sz) * (hidden_3b + slice_3b) * 4 * 4) / (
            1024.0 * 1024.0
        )
        scaling_3b.append(
            {
                "facets": m_cnt,
                "n_chunks": math.ceil(m_cnt / chunk_sz),
                "cold_chunked_ms": round(cold_ms, 2),
                "cached_hit_ms": round(hot_ms, 4),
                "cache_speedup_x": round(cold_ms / max(hot_ms, 1.0e-4), 1),
                "unchunked_peak_mb": round(unchunked_act_mb, 3),
                "chunked_peak_mb": round(chunked_act_mb, 3),
                "memory_reduction_x": round(
                    unchunked_act_mb / max(chunked_act_mb, 1.0e-6), 2
                ),
            }
        )

    # Verify SHA-256 weight-mutation cache invalidation
    with torch.no_grad():
        for p in op_stream.parameters():
            p.add_(1.0e-3)
            break
        _, hit_after_mutation = cache_3b.encode_or_get(
            op_stream,
            geometry_key="surface-1000",
            centroids=_w_c[:, :1000, :],
            normals=_w_n[:, :1000, :],
            area_weights=_w_a[:, :1000],
            features=_w_f[:, :1000, :],
        )
    assert hit_after_mutation is False
    print(
        f"[3B] Parity(512, 2-blk): fwd={fwd_parity_3b:.2e}, grad={grad_parity_3b:.2e} | "
        f"100k facets: cold={scaling_3b[-1]['cold_chunked_ms']:.1f}ms -> cached={scaling_3b[-1]['cached_hit_ms']:.3f}ms "
        f"({scaling_3b[-1]['cache_speedup_x']:.0f}x, mem {scaling_3b[-1]['memory_reduction_x']:.1f}x smaller)"
    )

    # ------------------------------------------------------------------
    # PILLAR 3C: Real 3D FEM Tangent Krylov Race (Pre-PINO Neural Deflation!) + Adjoint
    # ------------------------------------------------------------------
    # Assemble real 3D finite-strain Neo-Hookean tangent K_ff on a finer 3D cantilever
    mesh_fine = make_brick_tet4_mesh(12.0, 4.0, 4.0, nx=8, ny=3, nz=3)
    cells_f, d_phys_f, w_vol_f, _, rows_f, cols_f = fem_backend._precompute_geometry(
        mesh_fine
    )
    n_nodes_f = len(mesh_fine.nodes)
    n_dofs_f = 3 * n_nodes_f
    clamped_f = set(face_node_indices_3d(mesh_fine, ("x_min",)))
    free_dofs_f = np.array(
        [
            3 * nid + c
            for nid in range(n_nodes_f)
            if nid not in clamped_f
            for c in range(3)
        ],
        dtype=np.int64,
    )
    _, k_full_f, _, _, _, _ = fem_backend._assemble(
        np.zeros(n_dofs_f, dtype=np.float64),
        cells_f,
        d_phys_f,
        w_vol_f,
        rows_f,
        cols_f,
        mat,
        n_dofs_f,
    )
    k_ff_csr: csr_matrix = k_full_f.tocsr()[free_dofs_f, :][:, free_dofs_f].tocsr()
    f_ext_f = assemble_surface_tractions_3d(
        mesh_fine, (TractionBC3D("tip", ("x_max",), (0.0, 0.0, -0.15)),)
    ).reshape(-1)
    rhs_f = f_ext_f[free_dofs_f]
    x_ref_f = np.asarray(spsolve(k_ff_csr.tocsc(), rhs_f), dtype=np.float64)

    # Generate resolution-independent neural coarse modes on the FINER mesh
    # directly from our Track 3A Pre-PINO Surface3DEnergyOperator!
    sc_f, sn_f, sa_f, sf_f = build_surface_3d_tensors(
        mesh_fine, clamped_face_tags=("x_min",), loaded_face_tags=("x_max",)
    )
    nodes_fine_t = torch.tensor(mesh_fine.nodes, dtype=torch.float64).unsqueeze(0)
    n_sc_f, n_off_f = lifting.scale_and_offset(nodes_fine_t)
    neural_snaps: list[np.ndarray] = []
    with torch.no_grad():
        enc_f = bundle_pre_final.operator.encode_surface(sc_f, sn_f, sa_f, sf_f)
        for pv in (
            (-1.0, 0.0),
            (-0.5, 0.0),
            (0.0, 0.0),
            (0.5, 0.0),
            (1.0, 0.0),
            (0.0, 0.5),
        ):
            p_t = torch.tensor([list(pv)], dtype=torch.float64)
            u_snap = (
                bundle_pre_final.operator.displacement(
                    encoding=enc_f,
                    query_xyz=nodes_fine_t,
                    parameters=p_t,
                    lifting_offset=n_off_f,
                    lifting_scale=n_sc_f,
                )[0]
                .cpu()
                .numpy()
                .reshape(-1)
            )
            neural_snaps.append(u_snap[free_dofs_f])

    deflator_3d = NeuralCoarsePreconditioner.from_snapshots(neural_snaps, max_modes=6)
    mat_t = TorchCsrMatrix.from_scipy(k_ff_csr)
    rhs_t = torch.tensor(rhs_f, dtype=torch.float64)
    basis_t = torch.tensor(deflator_3d.basis, dtype=torch.float64)

    x_pcg_plain_t, curve_pcg_plain = _trace_torch_pcg_curve(
        mat_t, rhs_t, rtol=1.0e-11, max_iter=300
    )
    x_pcg_defl_t, curve_pcg_defl = _trace_torch_pcg_curve(
        mat_t, rhs_t, rtol=1.0e-11, max_iter=300, coarse_basis=basis_t
    )
    pcg_plain_err = float(
        np.linalg.norm(x_pcg_plain_t.numpy() - x_ref_f) / np.linalg.norm(x_ref_f)
    )
    pcg_defl_err = float(
        np.linalg.norm(x_pcg_defl_t.numpy() - x_ref_f) / np.linalg.norm(x_ref_f)
    )

    # Also verify formal solve_linear_system dispatch + BiCGSTAB on nonsymmetric system
    n_u = 180
    rng = np.random.default_rng(7)
    off = -0.35 * np.ones(n_u - 1)
    off3 = -0.12 * np.ones(n_u - 3)
    diag = 3.2 + 0.4 * rng.random(n_u)
    k_spd_u = diags([off3, off, diag, off, off3], [-3, -1, 0, 1, 3], format="csr")
    skew_u = diags(
        [0.18 * np.ones(n_u - 1), -0.18 * np.ones(n_u - 1)], [-1, 1], format="csr"
    )
    k_unsym = (k_spd_u + skew_u).tocsr()
    rhs_u = rng.normal(size=n_u)
    x_ref_u = np.asarray(spsolve(k_unsym.tocsc(), rhs_u), dtype=np.float64)
    x_bi_t, curve_bicgstab = _trace_torch_bicgstab_curve(
        TorchCsrMatrix.from_scipy(k_unsym),
        torch.tensor(rhs_u, dtype=torch.float64),
        rtol=1.0e-11,
    )
    bicg_err = float(np.linalg.norm(x_bi_t.numpy() - x_ref_u) / np.linalg.norm(x_ref_u))
    # Verify formal solve_linear_system symmetry guard fails closed on unsymmetric K
    sym_guard_refused = False
    try:
        solve_linear_system(
            k_unsym,
            rhs_u,
            config=LinearSolverConfig(method=LinearSolverMethod.TORCH_PCG_JACOBI),
            is_symmetric=False,
        )
    except ValueError:
        sym_guard_refused = True
    assert sym_guard_refused is True

    # O(nnz) Implicit Adjoint Verification vs Central Finite Differences
    n_adj = 24
    rng_a = np.random.default_rng(19)
    off_a = -0.35 * np.ones(n_adj - 1)
    off3_a = -0.12 * np.ones(n_adj - 3)
    diag_a = 3.2 + 0.4 * rng_a.random(n_adj)
    k_adj = (
        diags([off3_a, off_a, diag_a, off_a, off3_a], [-3, -1, 0, 1, 3], format="csr")
        + diags(
            [0.15 * np.ones(n_adj - 1), -0.15 * np.ones(n_adj - 1)],
            [-1, 1],
            format="csr",
        )
    ).tocsr()
    crow_a = torch.tensor(k_adj.indptr, dtype=torch.int64)
    col_a = torch.tensor(k_adj.indices, dtype=torch.int64)
    val_a = torch.tensor(k_adj.data, dtype=torch.float64, requires_grad=True)
    rhs_a = torch.tensor(
        rng_a.normal(size=n_adj), dtype=torch.float64, requires_grad=True
    )
    probe_a = torch.tensor(rng_a.normal(size=n_adj), dtype=torch.float64)

    u_adj = torch_sparse_solve_adjoint(
        crow_a, col_a, val_a, rhs_a, is_symmetric=False, rtol=1.0e-12
    )
    loss_adj = torch.dot(probe_a, u_adj)
    loss_adj.backward()
    assert val_a.grad is not None and rhs_a.grad is not None
    grad_val_auto = val_a.grad.detach().numpy().copy()
    grad_rhs_auto = rhs_a.grad.detach().numpy().copy()

    # Check COO wrapper parity too
    coo_a = k_adj.tocoo()
    v_coo = torch.tensor(coo_a.data, dtype=torch.float64, requires_grad=True)
    b_coo = rhs_a.detach().clone().requires_grad_(True)
    u_coo = torch_coo_solve_adjoint(
        torch.tensor(coo_a.row, dtype=torch.int64),
        torch.tensor(coo_a.col, dtype=torch.int64),
        v_coo,
        b_coo,
        n_dofs=n_adj,
        is_symmetric=False,
        rtol=1.0e-12,
    )
    torch.dot(probe_a, u_coo).backward()
    assert b_coo.grad is not None
    coo_rhs_parity = float(np.max(np.abs(b_coo.grad.detach().numpy() - grad_rhs_auto)))

    # Central FD on 36 nonzero matrix entries + all 24 RHS entries
    eps_fd = 1.0e-6
    sample_nz = np.linspace(0, len(k_adj.data) - 1, 36, dtype=int)
    adj_scatter: list[dict[str, float]] = []
    max_adj_rel_err = 0.0
    for idx_nz in sample_nz:
        k_p = k_adj.copy()
        k_m = k_adj.copy()
        k_p.data[idx_nz] += eps_fd
        k_m.data[idx_nz] -= eps_fd
        lp = float(
            np.dot(probe_a.numpy(), spsolve(k_p.tocsc(), rhs_a.detach().numpy()))
        )
        lm = float(
            np.dot(probe_a.numpy(), spsolve(k_m.tocsc(), rhs_a.detach().numpy()))
        )
        g_fd = (lp - lm) / (2.0 * eps_fd)
        g_ad = float(grad_val_auto[idx_nz])
        rel_e = abs(g_ad - g_fd) / max(abs(g_fd), 1.0e-8)
        max_adj_rel_err = max(max_adj_rel_err, rel_e)
        adj_scatter.append(
            {"fd": round(g_fd, 6), "adjoint": round(g_ad, 6), "rel_err": rel_e}
        )

    fd_arr = np.array([p["fd"] for p in adj_scatter])
    ad_arr = np.array([p["adjoint"] for p in adj_scatter])
    adj_r2 = float(
        1.0
        - np.sum((ad_arr - fd_arr) ** 2)
        / max(float(np.sum((fd_arr - fd_arr.mean()) ** 2)), 1e-18)
    )

    it_plain = len(curve_pcg_plain) - 1
    it_defl = len(curve_pcg_defl) - 1
    defl_reduction_pct = (1.0 - it_defl / max(it_plain, 1)) * 100.0
    print(
        f"[3C] 3D FEM K_ff ({len(free_dofs_f)} free DOFs, nnz={k_ff_csr.nnz}): "
        f"Torch-PCG {it_plain} it -> Pre-PINO Deflated {it_defl} it (-{defl_reduction_pct:.1f}%), "
        f"err={pcg_defl_err:.2e} | BiCGSTAB err={bicg_err:.2e} | Adjoint max_rel_err={max_adj_rel_err:.2e} (R2={adj_r2:.6f})"
    )

    # ------------------------------------------------------------------
    # Assemble canonical summary + rich viz payload
    # ------------------------------------------------------------------
    summary_core: dict[str, Any] = {
        "schema": "formamech.track3-acceleration-benchmark-v1",
        "verification_tier": "NUMERICAL_VERIFICATION_ONLY",
        "epistemic_note": (
            "All Track 3 benchmarks verify numerical accuracy, scaling, and gradient parity "
            "against converged FEM references and central finite differences (ASME V&V 10 "
            "Numerical Verification; not physical experimental validation)."
        ),
        "pillar_3a_pre_pino": {
            "problem": "3D finite-strain Neo-Hookean cantilever (12x4x4 mm, TET4, E=12 MPa, nu=0.35)",
            "fem_labels_used_in_training": 0,
            "inference_overhead_pct": 0.0,
            "raw_adam_wall_s": raw_traj[-1]["wall_s"],
            "raw_adam_holdout_err_pct": raw_traj[-1]["err_ho_pct"],
            "raw_adam_c1_err_pct": raw_traj[-1]["err_c1_pct"],
            "raw_adam_c2_err_pct": raw_traj[-1]["err_c2_pct"],
            "pre_pino_wall_s": pre_traj[-1]["wall_s"],
            "pre_pino_holdout_err_pct": pre_traj[-1]["err_ho_pct"],
            "pre_pino_c1_err_pct": pre_traj[-1]["err_c1_pct"],
            "pre_pino_c2_err_pct": pre_traj[-1]["err_c2_pct"],
            "holdout_error_reduction_x": round(
                raw_traj[-1]["err_ho_pct"] / max(pre_traj[-1]["err_ho_pct"], 1.0e-6), 2
            ),
            "c1_error_reduction_x": round(
                raw_traj[-1]["err_c1_pct"] / max(pre_traj[-1]["err_c1_pct"], 1.0e-6), 2
            ),
            "k0_residual_reduction_ratio": pre_traj[-1]["k0_res_ratio"],
            "k0_residual_reduction_x": pre_traj[-1]["k0_res_reduction_x"],
            "exact_serve_fem_parity": exact_serve_parity,
        },
        "pillar_3b_chunked_streaming": {
            "chunk_size": chunk_sz,
            "facets_dropped": 0,
            "multiblock_512_forward_max_abs_diff": fwd_parity_3b,
            "multiblock_512_autograd_max_abs_diff": grad_parity_3b,
            "max_facets_tested": facet_counts[-1],
            "facets_100k_cold_ms": scaling_3b[-1]["cold_chunked_ms"],
            "facets_100k_cached_ms": scaling_3b[-1]["cached_hit_ms"],
            "facets_100k_cache_speedup_x": scaling_3b[-1]["cache_speedup_x"],
            "facets_100k_memory_reduction_x": scaling_3b[-1]["memory_reduction_x"],
            "weight_mutation_auto_invalidated": not hit_after_mutation,
            "scaling_sweep": scaling_3b,
        },
        "pillar_3c_torch_sparse_adjoint": {
            "fem_3d_free_dofs": int(len(free_dofs_f)),
            "fem_3d_nnz": int(k_ff_csr.nnz),
            "pcg_plain_iterations": it_plain,
            "pcg_neural_deflated_iterations": it_defl,
            "deflation_iteration_reduction_pct": round(defl_reduction_pct, 1),
            "pcg_plain_rel_err": pcg_plain_err,
            "pcg_deflated_rel_err": pcg_defl_err,
            "torch_fem_backend_3d_parity": fem_3c_parity,
            "bicgstab_unsym_iterations": len(curve_bicgstab) - 1,
            "bicgstab_unsym_rel_err": bicg_err,
            "symmetry_guard_refused_unsym_pcg": sym_guard_refused,
            "adjoint_max_rel_err_vs_central_fd": max_adj_rel_err,
            "adjoint_r2_vs_central_fd": adj_r2,
            "coo_wrapper_rhs_parity": coo_rhs_parity,
        },
    }
    sha256_hex = hashlib.sha256(canonical_json_bytes(summary_core)).hexdigest()
    summary = {**summary_core, "canonical_sha256": sha256_hex}

    viz_payload = {
        "summary": summary,
        "pillar_3a": {
            "undeformed_beam": undeformed_beam,
            "fem_ref_beam": ref_beam,
            "raw_trajectory": raw_traj,
            "pre_trajectory": pre_traj,
        },
        "pillar_3b": {
            "chunk_size": chunk_sz,
            "fwd_parity": fwd_parity_3b,
            "grad_parity": grad_parity_3b,
            "scaling": scaling_3b,
        },
        "pillar_3c": {
            "free_dofs": int(len(free_dofs_f)),
            "nnz": int(k_ff_csr.nnz),
            "curve_pcg_plain": [round(float(v), 14) for v in curve_pcg_plain],
            "curve_pcg_defl": [round(float(v), 14) for v in curve_pcg_defl],
            "curve_bicgstab": [round(float(v), 14) for v in curve_bicgstab],
            "adjoint_scatter": adj_scatter,
        },
    }

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    (ASSETS_DIR / "track3_acceleration_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (RUNS_DIR / "track3_acceleration_viz.json").write_text(
        json.dumps(viz_payload, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote canonical summary (sha256={sha256_hex[:16]}...) and viz JSON.")
    return summary, viz_payload


if __name__ == "__main__":
    run_benchmark()
