"""Reproducible CPU benchmark & visualization generator for FormaMech Track 4.

Benchmarks all three interoperable Track 4 pillars on CPU:
  - Pillar 4A: `STATEFUL_NEURAL` Generalized Standard Material (GSM) — cyclic
    hysteresis + stress-relaxation calibration against `GeneralizedMaxwellViscoelastic`,
    exact thermodynamic admission (SO(3) objectivity, Second Law D >= 0, exact
    consistent algorithmic tangent), tamper-checked safetensors round-trip, and
    3D stateful FEM creep-and-unload with Track 3C `TORCH_PCG_JACOBI`.
  - Pillar 4B: General 3D deformable-deformable CCD-filtered IPC contact —
    two-body soft/stiff hyperelastic `AssemblyMesh3D` compression + Coulomb shear
    (`zero_interpenetration = True`, `min_dist > 0`, `min_det_f > 0`), conservative
    CCD tunneling arrest, and differentiable `ipc_barrier_energy_torch` parity.
  - Pillar 4C: NVIDIA Newton / Warp zero-copy DLPack & batched `B = 1..256`
    coupling throughput (with exact `(B, 6, 6)` tangent stiffness), exact parity
    with `LiveSimulatorCoupler` at `B = 1`, and parallel `B = 16` one-way vs.
    two-way Schur-stabilized compliant rollouts.

Outputs:
  - docs/assets/validation/track4_stateful_ipc_newton_summary.json
  - .formamech-runs/validation/track4_stateful_ipc_newton_viz.json (gitignored)
"""

from __future__ import annotations

import hashlib
import json
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from piginot.contracts import (
    CanonicalQuantity,
    MaterialSpec,
    Unit,
    canonical_json_bytes,
)
from piginot.fem.backend_3d import DirichletBC3D, TractionBC3D, face_node_indices_3d
from piginot.fem.ipc_contact_3d import (
    IpcContact3DConfig,
    assemble_ipc_contact_3d,
    compute_ccd_max_step,
    extract_surface_contact_topology,
    ipc_barrier_energy_torch,
    solve_ipc_deformable_contact_3d,
)
from piginot.fem.linear_solvers import LinearSolverConfig, LinearSolverMethod
from piginot.geometry import CanonicalMesh3D, make_brick_tet4_mesh
from piginot.geometry.assembly_3d import merge_3d_parts
from piginot.materials.neural_polyconvex import PolyconvexNeuralConfig
from piginot.robotics.live_coupling import (
    ContactGeomState,
    ContactResidualNet,
    LiveSimulatorCoupler,
)
from piginot.robotics.newton_warp_bridge import (
    BatchedNewtonWarpCoupler,
    from_dlpack_zero_copy,
)
from piginot.stateful.fem_stepper_3d import (
    LoadStep3D,
    solve_incremental_fem_3d_trajectory,
)
from piginot.stateful.neural_stateful import (
    StatefulNeuralConfig,
    StatefulNeuralMaterial,
    fit_stateful_neural_material,
    load_stateful_neural_material,
    save_stateful_neural_material,
    verify_stateful_neural_admission,
)
from piginot.stateful.viscoelastic import (
    GeneralizedMaxwellConfig,
    GeneralizedMaxwellViscoelastic,
    MaxwellBranch,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = REPO_ROOT / "docs" / "assets" / "validation"
RUNS_DIR = REPO_ROOT / ".formamech-runs" / "validation"


def _neo_hookean_spec(e_mpa: float, nu: float = 0.32) -> MaterialSpec:
    return MaterialSpec(
        name=f"track4-nh-{e_mpa:.1f}",
        model="compressible_neo_hookean",
        properties={
            "elastic_modulus": CanonicalQuantity(e_mpa, Unit.MPA),
            "poisson_ratio": CanonicalQuantity(nu, Unit.ONE),
        },
    )


def _translate_mesh(
    mesh: CanonicalMesh3D, shift: tuple[float, float, float]
) -> CanonicalMesh3D:
    dx, dy, dz = shift
    return CanonicalMesh3D(
        nodes=tuple((x + dx, y + dy, z + dz) for x, y, z in mesh.nodes),
        cells=mesh.cells,
        cell_type=mesh.cell_type,
        surface_triangles=mesh.surface_triangles,
        semantic_face_tags=mesh.semantic_face_tags,
        unit=mesh.unit,
        metadata=dict(mesh.metadata),
    )


def _extract_block_xz_quad(
    nodes_ref: np.ndarray, disp: np.ndarray, part_ids: np.ndarray, target_part: int
) -> list[list[float]]:
    """Extract ordered 4-corner X-Z front-face polygon (y == y_min) of one brick part."""
    mask_p = part_ids == target_part
    y_min = float(np.min(nodes_ref[mask_p, 1]))
    front = np.where(mask_p & (np.abs(nodes_ref[:, 1] - y_min) < 1.0e-6))[0]
    deformed = nodes_ref + disp
    pts = deformed[front]
    # Order counter-clockwise around centroid in X-Z plane
    cx = float(np.mean(pts[:, 0]))
    cz = float(np.mean(pts[:, 2]))
    angles = np.arctan2(pts[:, 2] - cz, pts[:, 0] - cx)
    order = np.argsort(angles)
    return [[round(float(pts[k, 0]), 5), round(float(pts[k, 2]), 5)] for k in order]


def run_benchmark() -> tuple[dict[str, Any], dict[str, Any]]:
    print(
        "=== FormaMech Track 4 CPU Benchmark (4A STATEFUL_NEURAL · 4B 3D IPC · 4C Newton/Warp DLPack) ==="
    )

    # ------------------------------------------------------------------
    # PILLAR 4A: STATEFUL_NEURAL GSM Hysteresis, Relaxation, Calibration & 3D FEM
    # ------------------------------------------------------------------
    ref_model = GeneralizedMaxwellViscoelastic(
        GeneralizedMaxwellConfig(
            equilibrium_modulus_mpa=6.0,
            poisson_ratio=0.35,
            branches=(
                MaxwellBranch(stiffness_ratio=0.50, relaxation_time=0.55),
                MaxwellBranch(stiffness_ratio=0.30, relaxation_time=2.8),
            ),
        )
    )
    # 24-step cyclic simple-shear loading -> relaxation hold -> unloading -> reverse shear -> reload
    # (det F == 1 and tr(eps) == 0 simultaneously, avoiding spurious small-strain volumetric mismatch)
    gammas = [
        0.00,
        0.05,
        0.10,
        0.15,
        0.20,
        0.25,
        0.30,
        0.30,
        0.30,
        0.30,
        0.24,
        0.18,
        0.12,
        0.06,
        0.00,
        -0.08,
        -0.15,
        -0.20,
        -0.12,
        -0.04,
        0.05,
        0.14,
        0.22,
        0.30,
    ]
    dt_4a = 0.15
    f_list: list[torch.Tensor] = []
    p_ref_list: list[torch.Tensor] = []
    st_ref = ref_model.initial_state((1,), dtype=torch.float64)
    f_prev = torch.eye(3, dtype=torch.float64).unsqueeze(0)
    for gam in gammas:
        f_k = torch.tensor(
            [[1.0, gam, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64
        ).unsqueeze(0)
        upd = ref_model.update(f_prev, f_k, st_ref, dt_4a)
        f_list.append(f_k)
        p_ref_list.append(upd.stress.detach())
        st_ref = dict(upd.state_new)
        f_prev = f_k
    f_seq = torch.stack(f_list, dim=0)
    p_ref_seq = torch.stack(p_ref_list, dim=0)

    neural_mat = StatefulNeuralMaterial(
        "track4-elastomer-gsm",
        StatefulNeuralConfig(
            n_branches=2,
            branch_hidden_dim=6,
            equilibrium_config=PolyconvexNeuralConfig(
                hidden_dims=(8, 8),
                initial_shear_mpa=1.2,
                initial_bulk_mpa=4.0,
                invariant_basis="isochoric_polyconvex",
                seed=3,
            ),
            initial_branch_moduli_mpa=(0.5, 0.3),
            initial_relaxation_times_s=(0.3, 1.5),
            seed=3,
        ),
    )

    def _eval_curve(model: StatefulNeuralMaterial) -> tuple[list[float], list[float]]:
        st = model.initial_state((1,), dtype=torch.float64)
        fp = torch.eye(3, dtype=torch.float64).unsqueeze(0)
        p12_vals: list[float] = []
        cum_d: list[float] = []
        acc = 0.0
        for k in range(len(gammas)):
            u = model.update(fp, f_seq[k], st, dt_4a)
            p12_vals.append(round(float(u.stress[0, 0, 1].item()), 5))
            acc += float(u.dissipation.item())
            cum_d.append(round(acc, 6))
            st = dict(u.state_new)
            fp = f_seq[k]
        return p12_vals, cum_d

    p12_init, _ = _eval_curve(neural_mat)
    t0_fit = time.perf_counter()
    fit_stats = fit_stateful_neural_material(
        neural_mat, [(f_seq, p_ref_seq, dt_4a)], epochs=140, lr=8.0e-2
    )
    fit_wall_s = time.perf_counter() - t0_fit
    p12_fit, cum_diss_fit = _eval_curve(neural_mat)
    p12_ref = [
        round(float(p_ref_seq[k, 0, 0, 1].item()), 5) for k in range(len(gammas))
    ]
    rel_l2_p12_pct = float(
        np.linalg.norm(np.array(p12_fit) - np.array(p12_ref))
        / np.linalg.norm(np.array(p12_ref))
        * 100.0
    )

    adm = verify_stateful_neural_admission(neural_mat, dt=dt_4a)
    assert adm.passed is True

    # Verify tamper-checked safetensors round-trip
    with tempfile.TemporaryDirectory() as tmpd:
        w_p = Path(tmpd) / "gsm.safetensors"
        m_p = Path(tmpd) / "gsm.json"
        ref_art = save_stateful_neural_material(neural_mat, w_p, manifest_path=m_p)
        reloaded_mat, _ = load_stateful_neural_material(m_p)
        roundtrip_hash_ok = reloaded_mat.content_hash == neural_mat.content_hash

    # Live 6-step 3D finite-strain stateful FEM creep-and-unload with Track 3C TORCH_PCG_JACOBI
    mesh_bar = make_brick_tet4_mesh(8.0, 3.0, 3.0, nx=2, ny=1, nz=1)
    clamp_bar = DirichletBC3D("clamp", ("x_min",), ("x", "y", "z"), (0.0, 0.0, 0.0))
    fem_steps = (
        LoadStep3D(
            0,
            0.1,
            0.1,
            (clamp_bar,),
            (TractionBC3D("pull", ("x_max",), (0.65, 0.0, 0.0)),),
        ),
        LoadStep3D(
            1,
            0.35,
            0.25,
            (clamp_bar,),
            (TractionBC3D("pull", ("x_max",), (0.65, 0.0, 0.0)),),
        ),
        LoadStep3D(
            2,
            0.85,
            0.50,
            (clamp_bar,),
            (TractionBC3D("pull", ("x_max",), (0.65, 0.0, 0.0)),),
        ),
        LoadStep3D(
            3,
            1.85,
            1.00,
            (clamp_bar,),
            (TractionBC3D("pull", ("x_max",), (0.65, 0.0, 0.0)),),
        ),
        LoadStep3D(
            4,
            1.95,
            0.10,
            (clamp_bar,),
            (TractionBC3D("unload", ("x_max",), (0.0, 0.0, 0.0)),),
        ),
        LoadStep3D(
            5,
            2.95,
            1.00,
            (clamp_bar,),
            (TractionBC3D("recover", ("x_max",), (0.0, 0.0, 0.0)),),
        ),
    )
    traj_3d = solve_incremental_fem_3d_trajectory(
        mesh_bar,
        neural_mat,
        fem_steps,
        solver_tolerance=1.0e-7,
        linear_solver=LinearSolverConfig(method=LinearSolverMethod.TORCH_PCG_JACOBI),
    )
    assert all(s.converged for s in traj_3d.steps)
    fem_3d_curve = [
        {
            "step": s.step_index,
            "time_s": round(s.time_s, 3),
            "max_disp_mm": round(s.max_displacement_mm, 5),
            "dissipation": round(s.dissipation_total, 5),
            "newton_iters": s.newton_iterations,
            "blake2b_prefix": s.state_blake2b[:10],
        }
        for s in traj_3d.steps
    ]
    print(
        f"[4A] Fit loss drop={fit_stats['loss_reduction_x']:.1f}x (P12 rel-L2={rel_l2_p12_pct:.2f}%), "
        f"obj={adm.max_objectivity_error:.2e}, tan={adm.tangent_rel_error:.2e}, "
        f"3D FEM creep {fem_3d_curve[0]['max_disp_mm']:.3f} -> {fem_3d_curve[3]['max_disp_mm']:.3f} mm"
    )

    # ------------------------------------------------------------------
    # PILLAR 4B: 3D Deformable-Deformable IPC Contact & CCD Tunneling Filter
    # ------------------------------------------------------------------
    mat_soft = _neo_hookean_spec(4.0, 0.32)
    mat_stiff = _neo_hookean_spec(6.0, 0.32)
    low_m = make_brick_tet4_mesh(4.0, 4.0, 2.0, nx=1, ny=1, nz=1)
    up_m = _translate_mesh(
        make_brick_tet4_mesh(4.0, 4.0, 2.0, nx=1, ny=1, nz=1), (0.0, 0.0, 2.30)
    )
    asm = merge_3d_parts([("lower", low_m, mat_soft), ("upper", up_m, mat_stiff)])
    topo = extract_surface_contact_topology(asm)
    nodes_asm = np.asarray(asm.mesh.nodes, dtype=np.float64)
    low_top_ids = list(face_node_indices_3d(asm.mesh, ("lower:z_max",)))

    # Progressive stages 0%..100% for smooth Act-2 animation + final exact verification
    ipc_stages: list[dict[str, Any]] = []
    zero_disp = np.zeros_like(nodes_asm)
    ipc_stages.append(
        {
            "factor": 0.0,
            "push_z_mm": 0.0,
            "shear_x_mm": 0.0,
            "min_dist_mm": 0.30,
            "barrier_energy": 0.0,
            "elastic_energy": 0.0,
            "min_det_f": 1.0,
            "low_top_dz_mm": 0.0,
            "low_top_dx_mm": 0.0,
            "lower_quad": _extract_block_xz_quad(
                nodes_asm, zero_disp, topo.vertex_part_id, 0
            ),
            "upper_quad": _extract_block_xz_quad(
                nodes_asm, zero_disp, topo.vertex_part_id, 1
            ),
        }
    )

    res_4b_final = None
    for idx_s, fac in enumerate((0.20, 0.40, 0.60, 0.80, 1.00), start=1):
        pz = -0.65 * fac
        sx = 0.16 * fac
        bcs_s = (
            DirichletBC3D(
                "fix_low", ("lower:z_min",), ("x", "y", "z"), (0.0, 0.0, 0.0)
            ),
            DirichletBC3D("push_up", ("upper:z_max",), ("x", "y", "z"), (sx, 0.0, pz)),
        )
        res_s = solve_ipc_deformable_contact_3d(
            asm,
            dirichlet_bcs=bcs_s,
            config=IpcContact3DConfig(
                d_hat_mm=0.22,
                barrier_stiffness=2.5e2,
                friction_mu=0.25,
                enable_self_contact=False,
                load_steps=max(2, idx_s),
                max_newton_iterations=40,
                residual_tol=1.0e-6,
                linear_solver=LinearSolverConfig(
                    method=LinearSolverMethod.TORCH_PCG_JACOBI
                ),
            ),
            problem_id=f"ipc-stage-{idx_s}",
        )
        assert res_s.converged and res_s.zero_interpenetration
        u_lt = res_s.nodal_displacement[low_top_ids]
        ipc_stages.append(
            {
                "factor": fac,
                "push_z_mm": round(-pz, 4),
                "shear_x_mm": round(sx, 4),
                "min_dist_mm": round(res_s.min_surface_distance_mm, 5),
                "barrier_energy": round(res_s.total_barrier_energy_n_mm, 5),
                "elastic_energy": round(res_s.total_elastic_energy_n_mm, 5),
                "min_det_f": round(res_s.min_det_f, 4),
                "low_top_dz_mm": round(float(np.mean(u_lt[:, 2])), 5),
                "low_top_dx_mm": round(float(np.mean(u_lt[:, 0])), 5),
                "lower_quad": _extract_block_xz_quad(
                    nodes_asm, res_s.nodal_displacement, topo.vertex_part_id, 0
                ),
                "upper_quad": _extract_block_xz_quad(
                    nodes_asm, res_s.nodal_displacement, topo.vertex_part_id, 1
                ),
            }
        )
        res_4b_final = res_s

    assert res_4b_final is not None
    # Conservative CCD tunneling probe: fast -1.20 mm jump across 0.30 mm gap
    du_tunnel = np.zeros_like(nodes_asm)
    du_tunnel[topo.vertex_part_id == 1, 2] = -1.20
    ccd_alpha = compute_ccd_max_step(
        nodes_asm, du_tunnel, topo, d_hat_mm=0.20, enable_self_contact=False, slack=0.8
    )
    # Differentiable PyTorch IPC barrier gradient parity
    x_def_t = torch.tensor(
        nodes_asm + res_4b_final.nodal_displacement,
        dtype=torch.float64,
        requires_grad=True,
    )
    e_torch = ipc_barrier_energy_torch(
        x_def_t, topo, d_hat_mm=0.22, barrier_stiffness=2.5e2, enable_self_contact=False
    )
    (g_torch,) = torch.autograd.grad(e_torch, x_def_t)
    _, g_asm, _, _, _, _, _ = assemble_ipc_contact_3d(
        nodes_asm + res_4b_final.nodal_displacement,
        nodes_asm + res_4b_final.nodal_displacement,
        topo,
        IpcContact3DConfig(
            d_hat_mm=0.22,
            barrier_stiffness=2.5e2,
            friction_mu=0.0,
            enable_self_contact=False,
        ),
    )
    ipc_grad_parity = float(
        np.linalg.norm(g_torch.detach().numpy().reshape(-1) - g_asm)
        / max(float(np.linalg.norm(g_asm)), 1.0e-12)
    )
    print(
        f"[4B] IPC converged: min_dist={res_4b_final.min_surface_distance_mm:.4f}mm > 0, "
        f"min_detF={res_4b_final.min_det_f:.3f}, CCD alpha_max={ccd_alpha:.4f}, grad_parity={ipc_grad_parity:.2e}"
    )

    # ------------------------------------------------------------------
    # PILLAR 4C: NVIDIA Newton / Warp Zero-Copy DLPack Batched Coupling
    # ------------------------------------------------------------------
    rng = np.random.default_rng(42)
    n_pts_4c = 32
    nodes_base = np.ascontiguousarray(rng.uniform(-12.0, 12.0, size=(n_pts_4c, 3)))
    geom_4c = ContactGeomState(
        name="newton_finger",
        position_mm=(0.0, 0.0, 2.0),
        radius_mm=16.0,
        stiffness_n_per_mm=1.6,
        damping_n_s_per_mm=0.05,
        friction_mu=0.35,
    )
    torch.manual_seed(4)
    res_net = ContactResidualNet(hidden_dim=16)

    # Exact B=1 parity vs LiveSimulatorCoupler + zero-copy data_ptr check
    single_c = LiveSimulatorCoupler(nodes_base, residual_model=res_net)
    batched_c = BatchedNewtonWarpCoupler(nodes_base, residual_model=res_net)
    q1 = np.array([1.2, -0.8, 0.5, 0.0, 0.0, 0.0], dtype=np.float64)
    qd1 = np.array([3.5, -2.1, -4.0, 0.0, 0.0, 0.0], dtype=np.float64)
    out_s = single_c.step_coupled(q1, qd1, (geom_4c,), stop_grad_residual=True)
    out_b1 = batched_c.step_dlpack(
        q1[None, :], qd1[None, :], (geom_4c,), stop_grad_residual=True
    )
    parity_4c_w = float(np.max(np.abs(out_b1.wrench_6d[0].numpy() - out_s.wrench_6d)))
    parity_4c_k = float(
        np.max(
            np.abs(
                out_b1.tangent_stiffness_6x6[0].numpy() - out_s.tangent_stiffness_6x6
            )
        )
    )
    zero_copy_ok = from_dlpack_zero_copy(q1).data_ptr() == q1.ctypes.data

    # Batch-scaling sweep B in [1, 4, 16, 32, 64, 128, 256]
    batch_sizes = [1, 4, 16, 32, 64, 128, 256]
    scaling_4c: list[dict[str, Any]] = []
    # Warm up
    _ = batched_c.step_dlpack(
        np.zeros((8, 6), dtype=np.float64),
        np.zeros((8, 6), dtype=np.float64),
        (geom_4c,),
        stop_grad_residual=True,
    )
    for bsz in batch_sizes:
        qb = np.ascontiguousarray(rng.uniform(-3.0, 3.0, size=(bsz, 6)))
        qdb = np.ascontiguousarray(rng.uniform(-5.0, 5.0, size=(bsz, 6)))
        # Average 5 runs for stable timing
        t0 = time.perf_counter()
        for _ in range(5):
            _ = batched_c.step_dlpack(
                qb, qdb, (geom_4c,), stop_grad_residual=True, compute_tangents=True
            )
        ms_tan = (time.perf_counter() - t0) * 1.0e3 / 5.0
        t0 = time.perf_counter()
        for _ in range(5):
            _ = batched_c.step_dlpack(
                qb, qdb, (geom_4c,), stop_grad_residual=True, compute_tangents=False
            )
        ms_notan = (time.perf_counter() - t0) * 1.0e3 / 5.0
        scaling_4c.append(
            {
                "batch_size": bsz,
                "step_ms_with_6x6_tangents": round(ms_tan, 3),
                "env_steps_per_s_with_tangents": round(bsz / (ms_tan / 1000.0), 1),
                "step_ms_wrench_only": round(ms_notan, 3),
                "env_steps_per_s_wrench_only": round(bsz / (ms_notan / 1000.0), 1),
            }
        )

    # Record 20-step B=16 one-way vs two-way Schur-stabilized compliant trajectories for Act 3
    t_steps_r = 20
    b_roll = 16
    dt_r = 1.0 / 60.0
    t_grid = np.linspace(0.0, 1.0, t_steps_r)
    cmd_r = np.zeros((t_steps_r, b_roll, 3), dtype=np.float64)
    for bi in range(b_roll):
        phase = 0.25 * (bi / float(b_roll))
        cmd_r[:, bi, 0] = 7.0 * np.sin(1.5 * np.pi * t_grid + phase)
        cmd_r[:, bi, 2] = 17.0 - 14.5 * t_grid

    cmd_t = torch.tensor(cmd_r, dtype=torch.float64)
    nodes_r0 = (
        torch.tensor(nodes_base, dtype=torch.float64)
        .unsqueeze(0)
        .expand(b_roll, -1, -1)
        .clone()
    )
    roll_coupler = BatchedNewtonWarpCoupler(
        nodes_r0, elastic_stiffness_n_per_mm=0.6, viscous_damping_n_s_per_mm=0.04
    )
    roll_geom = ContactGeomState(
        name="manip",
        position_mm=(0.0, 0.0, 0.0),
        radius_mm=16.0,
        stiffness_n_per_mm=0.6,
        damping_n_s_per_mm=0.04,
    )
    tw_tool = cmd_t[0].clone()
    tw_vel = torch.zeros_like(tw_tool)
    tw_obj = nodes_r0.clone()
    eye3 = torch.eye(3, dtype=torch.float64).unsqueeze(0)
    m_eff = 0.25e-3
    kp_r, kd_r = 1.5, 0.15
    ow_hist_xz: list[list[list[float]]] = []
    tw_hist_xz: list[list[list[float]]] = []
    div_hist: list[float] = []
    for k in range(t_steps_r):
        ow_hist_xz.append(
            [
                [
                    round(float(cmd_t[k, b, 0].item()), 3),
                    round(float(cmd_t[k, b, 2].item()), 3),
                ]
                for b in range(6)
            ]
        )
        tw_hist_xz.append(
            [
                [
                    round(float(tw_tool[b, 0].item()), 3),
                    round(float(tw_tool[b, 2].item()), 3),
                ]
                for b in range(6)
            ]
        )
        div_hist.append(
            round(
                float(
                    torch.linalg.vector_norm(tw_tool - cmd_t[k], dim=-1).mean().item()
                ),
                4,
            )
        )
        if k < t_steps_r - 1:
            v_cmd = (cmd_t[k + 1] - cmd_t[k]) / dt_r
            out_tw = roll_coupler.step_dlpack(
                tw_tool,
                tw_vel,
                (roll_geom,),
                nodes_buffer=tw_obj,
                compute_tangents=True,
            )
            f_ctrl = kp_r * (cmd_t[k + 1] - tw_tool) + kd_r * (v_cmd - tw_vel)
            f_tot = f_ctrl + out_tw.wrench_6d[:, :3]
            k_tan = 0.5 * (
                out_tw.tangent_stiffness_6x6[:, :3, :3]
                + out_tw.tangent_stiffness_6x6[:, :3, :3].transpose(-1, -2)
            )
            evals, evecs = torch.linalg.eigh(k_tan)
            k_psd = torch.matmul(
                evecs * evals.clamp_min(0.0).unsqueeze(-2), evecs.transpose(-1, -2)
            )
            lhs = (
                m_eff + dt_r * kd_r + dt_r * dt_r * kp_r
            ) * eye3 + dt_r * dt_r * k_psd
            dv = torch.linalg.solve(lhs, (dt_r * f_tot).unsqueeze(-1)).squeeze(-1)
            tw_vel = tw_vel + dv
            tw_tool = tw_tool + dt_r * tw_vel
            restoring = -0.15 * 0.6 * (tw_obj - nodes_r0)
            tw_obj = tw_obj + (dt_r / 0.09) * (out_tw.nodal_forces_n + restoring) * 0.2

    print(
        f"[4C] B=256 DLPack: {scaling_4c[-1]['env_steps_per_s_with_tangents']:.0f} env-steps/s (w/ 6x6 K_t) | "
        f"{scaling_4c[-1]['env_steps_per_s_wrench_only']:.0f} env-steps/s (wrench-only) | "
        f"B=1 parity={max(parity_4c_w, parity_4c_k):.2e}, max_2way_div={max(div_hist):.2f}mm"
    )

    summary_core: dict[str, Any] = {
        "schema": "formamech.track4-stateful-ipc-newton-benchmark-v1",
        "verification_tier": "NUMERICAL_VERIFICATION_ONLY",
        "epistemic_note": (
            "All Track 4 benchmarks verify thermodynamic invariants, numerical contact "
            "non-interpenetration, gradient parity, and DLPack throughput on CPU "
            "(ASME V&V 10 Numerical Verification; not physical experimental validation)."
        ),
        "pillar_4a_stateful_neural": {
            "fit_wall_s": round(fit_wall_s, 3),
            "fit_loss_reduction_x": round(fit_stats["loss_reduction_x"], 2),
            "cyclic_p12_rel_l2_pct": round(rel_l2_p12_pct, 2),
            "so3_objectivity_error": adm.max_objectivity_error,
            "algorithmic_tangent_rel_error": adm.tangent_rel_error,
            "min_dissipation_seen": adm.min_dissipation_seen,
            "second_law_passed": adm.second_law_dissipation_passed,
            "safetensors_roundtrip_verified": roundtrip_hash_ok,
            "artifact_kind": ref_art.kind.value,
            "fem_3d_creep_start_mm": fem_3d_curve[0]["max_disp_mm"],
            "fem_3d_creep_peak_mm": fem_3d_curve[3]["max_disp_mm"],
            "fem_3d_unload_residual_mm": fem_3d_curve[4]["max_disp_mm"],
            "fem_3d_total_dissipation": round(
                sum(s.dissipation_total for s in traj_3d.steps), 4
            ),
        },
        "pillar_4b_ipc_contact_3d": {
            "initial_gap_mm": 0.30,
            "prescribed_compression_mm": 0.65,
            "prescribed_lateral_shear_mm": 0.16,
            "friction_mu": 0.25,
            "converged": res_4b_final.converged,
            "zero_interpenetration": res_4b_final.zero_interpenetration,
            "min_surface_distance_mm": round(res_4b_final.min_surface_distance_mm, 5),
            "min_det_f": round(res_4b_final.min_det_f, 4),
            "final_residual_norm": res_4b_final.final_residual_norm,
            "lower_block_compression_mm": round(
                abs(ipc_stages[-1]["low_top_dz_mm"]), 4
            ),
            "lower_block_friction_shear_mm": round(ipc_stages[-1]["low_top_dx_mm"], 4),
            "ccd_tunneling_clipped_alpha": round(ccd_alpha, 4),
            "torch_barrier_grad_parity": ipc_grad_parity,
        },
        "pillar_4c_newton_warp_dlpack": {
            "live_coupler_b1_wrench_parity": parity_4c_w,
            "live_coupler_b1_stiffness_parity": parity_4c_k,
            "zero_copy_data_ptr_verified": zero_copy_ok,
            "max_batch_size": batch_sizes[-1],
            "b256_env_steps_per_s_with_6x6_tangents": scaling_4c[-1][
                "env_steps_per_s_with_tangents"
            ],
            "b256_env_steps_per_s_wrench_only": scaling_4c[-1][
                "env_steps_per_s_wrench_only"
            ],
            "b256_step_ms_with_tangents": scaling_4c[-1]["step_ms_with_6x6_tangents"],
            "rollout_b16_max_twoway_divergence_mm": round(max(div_hist), 3),
            "scaling_sweep": scaling_4c,
        },
    }
    sha_hex = hashlib.sha256(canonical_json_bytes(summary_core)).hexdigest()
    summary = {**summary_core, "canonical_sha256": sha_hex}

    viz_payload = {
        "summary": summary,
        "pillar_4a": {
            "gammas": gammas,
            "p12_ref": p12_ref,
            "p12_init": p12_init,
            "p12_fit": p12_fit,
            "cum_dissipation": cum_diss_fit,
            "fem_3d_creep": fem_3d_curve,
        },
        "pillar_4b": {
            "stages": ipc_stages,
            "ccd_alpha": round(ccd_alpha, 4),
            "d_hat_mm": 0.22,
        },
        "pillar_4c": {
            "scaling": scaling_4c,
            "rollout_ow_xz": ow_hist_xz,
            "rollout_tw_xz": tw_hist_xz,
            "rollout_div_mm": div_hist,
        },
    }
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    (ASSETS_DIR / "track4_stateful_ipc_newton_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (RUNS_DIR / "track4_stateful_ipc_newton_viz.json").write_text(
        json.dumps(viz_payload, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote canonical summary (sha256={sha_hex[:16]}...) and viz JSON.")
    return summary, viz_payload


if __name__ == "__main__":
    run_benchmark()
