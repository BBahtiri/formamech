"""End-to-end verification tests for Track 4 (4A STATEFUL_NEURAL, 4B 3D IPC Contact, 4C Newton/Warp DLPack)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from piginot.contracts import CanonicalQuantity, MaterialSpec, Unit
from piginot.fem.backend_3d import DirichletBC3D, TractionBC3D, face_node_indices_3d
from piginot.fem.ipc_contact_3d import (
    IpcContact3DConfig,
    assemble_ipc_contact_3d,
    compute_ccd_max_step,
    edge_edge_closest,
    extract_surface_contact_topology,
    ipc_barrier_energy_torch,
    ipc_barrier_value_derivs,
    point_triangle_closest,
    solve_ipc_deformable_contact_3d,
)
from piginot.fem.linear_solvers import LinearSolverConfig, LinearSolverMethod
from piginot.geometry import CanonicalMesh3D, make_brick_tet4_mesh
from piginot.geometry.assembly_3d import merge_3d_parts
from piginot.materials.artifact import MaterialArtifactKind, ensure_material_registered
from piginot.materials.neural_polyconvex import PolyconvexNeuralConfig
from piginot.robotics.live_coupling import (
    ContactGeomState,
    ContactResidualNet,
    LiveSimulatorCoupler,
)
from piginot.robotics.newton_warp_bridge import (
    BatchedNewtonWarpCoupler,
    export_newton_warp_scene_manifest,
    from_dlpack_zero_copy,
    run_batched_newton_rollout,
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


def _neo_hookean_spec(e_mpa: float = 10.0, nu: float = 0.35) -> MaterialSpec:
    return MaterialSpec(
        name="track4-nh",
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
    shifted_nodes = tuple((x + dx, y + dy, z + dz) for x, y, z in mesh.nodes)
    return CanonicalMesh3D(
        nodes=shifted_nodes,
        cells=mesh.cells,
        cell_type=mesh.cell_type,
        surface_triangles=mesh.surface_triangles,
        semantic_face_tags=mesh.semantic_face_tags,
        unit=mesh.unit,
        metadata=dict(mesh.metadata),
    )


# ---------------------------------------------------------------------------
# Pillar 4A: STATEFUL_NEURAL Thermodynamically Consistent GSM Constitutive Law
# ---------------------------------------------------------------------------


def test_stateful_neural_thermodynamic_admission_and_second_law_under_cyclic_loading() -> (
    None
):
    mat = StatefulNeuralMaterial(
        "elastomer-visco",
        StatefulNeuralConfig(
            n_branches=2,
            branch_hidden_dim=6,
            initial_branch_moduli_mpa=(2.0, 1.0),
            initial_relaxation_times_s=(0.4, 3.0),
            seed=7,
        ),
    )
    report = verify_stateful_neural_admission(mat, dt=0.2)
    assert report.passed is True
    assert report.zero_reference_passed is True
    assert report.objectivity_passed is True
    assert report.second_law_dissipation_passed is True
    assert report.algorithmic_tangent_passed is True
    assert report.max_objectivity_error < 1.0e-11
    assert report.min_dissipation_seen >= 0.0
    assert report.tangent_rel_error < 1.0e-5

    # Variable-dt cyclic tension/compression + stress-relaxation hold
    state = mat.initial_state((1,), dtype=torch.float64)
    f_prev = torch.eye(3, dtype=torch.float64).unsqueeze(0)
    stretches = [1.05, 1.15, 1.25, 1.25, 1.25, 1.15, 1.05, 1.0, 0.94, 1.0]
    dts = [0.1, 0.1, 0.1, 0.5, 1.0, 0.1, 0.1, 0.2, 0.15, 0.3]
    p11_hist: list[float] = []
    total_diss = 0.0
    for lam, dt in zip(stretches, dts, strict=True):
        lat = 1.0 / math.sqrt(lam)
        f_cur = torch.diag(
            torch.tensor([lam, lat, lat], dtype=torch.float64)
        ).unsqueeze(0)
        upd = mat.update(f_prev, f_cur, state, dt)
        assert upd.admissible is True
        assert float(upd.dissipation.item()) >= 0.0
        total_diss += float(upd.dissipation.item())
        p11_hist.append(float(upd.stress[0, 0, 0].item()))
        state = dict(upd.state_new)
        f_prev = f_cur

    # Stress must relax strictly during constant-stretch hold (steps 2 -> 3 -> 4)
    assert p11_hist[4] < p11_hist[3] < p11_hist[2]
    # Hysteresis: unloading stress at lam=1.15 (step 5) must be strictly below loading (step 1)
    assert p11_hist[5] < p11_hist[1]
    assert total_diss > 0.0


def test_stateful_neural_calibrates_to_maxwell_and_roundtrips_tamper_checked_artifact(
    tmp_path: Path,
) -> None:
    # Generate cyclic finite-strain ground truth from FormaMech's exact GeneralizedMaxwellViscoelastic
    ref_model = GeneralizedMaxwellViscoelastic(
        GeneralizedMaxwellConfig(
            equilibrium_modulus_mpa=6.0,
            poisson_ratio=0.35,
            branches=(
                MaxwellBranch(stiffness_ratio=0.45, relaxation_time=0.6),
                MaxwellBranch(stiffness_ratio=0.25, relaxation_time=3.0),
            ),
        )
    )
    dt = 0.15
    t_steps = 12
    f_list: list[torch.Tensor] = []
    p_list: list[torch.Tensor] = []
    st_ref = ref_model.initial_state((1,), dtype=torch.float64)
    f_prev = torch.eye(3, dtype=torch.float64).unsqueeze(0)
    for k in range(t_steps):
        lam = 1.0 + 0.18 * math.sin(math.pi * (k + 1) / float(t_steps))
        lat = 1.0 / math.sqrt(lam)
        f_k = torch.diag(torch.tensor([lam, lat, lat], dtype=torch.float64)).unsqueeze(
            0
        )
        upd = ref_model.update(f_prev, f_k, st_ref, dt)
        f_list.append(f_k)
        p_list.append(upd.stress.detach())
        st_ref = dict(upd.state_new)
        f_prev = f_k
    f_seq = torch.stack(f_list, dim=0)
    p_seq = torch.stack(p_list, dim=0)

    neural_mat = StatefulNeuralMaterial(
        "calibrated-rubber",
        StatefulNeuralConfig(
            n_branches=2,
            branch_hidden_dim=6,
            equilibrium_config=PolyconvexNeuralConfig(
                hidden_dims=(8, 8),
                initial_shear_mpa=1.2,
                initial_bulk_mpa=3.5,
                invariant_basis="isochoric_polyconvex",
                seed=3,
            ),
            initial_branch_moduli_mpa=(0.5, 0.3),
            initial_relaxation_times_s=(0.3, 1.5),
            seed=3,
        ),
    )
    fit_stats = fit_stateful_neural_material(
        neural_mat, [(f_seq, p_seq, dt)], epochs=100, lr=6.0e-2
    )
    assert fit_stats["final_loss"] < fit_stats["initial_loss"] * 0.15

    # Must STILL satisfy exact thermodynamic admission after unconstrained Adam training!
    adm = verify_stateful_neural_admission(neural_mat, dt=dt)
    assert adm.passed is True

    # Tamper-checked STATEFUL_NEURAL persistence round-trip
    w_path = tmp_path / "rubber_stateful.safetensors"
    m_path = tmp_path / "rubber_stateful.json"
    ref = save_stateful_neural_material(
        neural_mat, w_path, manifest_path=m_path, run_admission=True
    )
    assert ref.kind is MaterialArtifactKind.STATEFUL_NEURAL
    assert ref.admission_passed is True

    reloaded, ref_loaded = load_stateful_neural_material(m_path)
    assert reloaded.content_hash == neural_mat.content_hash
    assert ref_loaded.manifest_sha256 == ref.manifest_sha256

    # Bit-identical constitutive prediction after reload
    st0 = neural_mat.initial_state((1,), dtype=torch.float64)
    u_orig = neural_mat.update(f_seq[0], f_seq[2], st0, dt)
    u_re = reloaded.update(f_seq[0], f_seq[2], st0, dt)
    assert torch.equal(u_orig.stress, u_re.stress)
    assert torch.equal(u_orig.state_new["alpha"], u_re.state_new["alpha"])

    # Preserves G-INTEROP-5 fail-closed boundary in piginot.materials.artifact
    with pytest.raises(NotImplementedError, match="piginot.stateful"):
        ensure_material_registered(ref, tmp_path)

    # 1-byte tamper in weights must fail closed
    tampered_w = bytearray(w_path.read_bytes())
    tampered_w[-1] ^= 0xFF
    w_path.write_bytes(bytes(tampered_w))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_stateful_neural_material(m_path)

    # 1-field tamper in JSON manifest must fail closed
    doc = json.loads(m_path.read_text(encoding="utf-8"))
    doc["material_name"] = "tampered"
    m_path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="manifest_sha256 mismatch"):
        load_stateful_neural_material(m_path)


def test_stateful_neural_interoperates_with_3d_stateful_fem_stepper_and_torch_pcg() -> (
    None
):
    mesh = make_brick_tet4_mesh(8.0, 3.0, 3.0, nx=2, ny=1, nz=1)
    model = StatefulNeuralMaterial(
        "fem3d-gsm",
        StatefulNeuralConfig(
            n_branches=2,
            branch_hidden_dim=6,
            equilibrium_config=PolyconvexNeuralConfig(
                hidden_dims=(8, 8),
                initial_shear_mpa=3.0,
                initial_bulk_mpa=9.0,
                invariant_basis="isochoric_polyconvex",
                seed=0,
            ),
            initial_branch_moduli_mpa=(2.5, 1.5),
            initial_relaxation_times_s=(0.4, 2.5),
            seed=0,
        ),
    )
    clamp = DirichletBC3D("clamp", ("x_min",), ("x", "y", "z"), (0.0, 0.0, 0.0))
    steps = (
        LoadStep3D(
            0, 0.1, 0.1, (clamp,), (TractionBC3D("pull", ("x_max",), (0.6, 0.0, 0.0)),)
        ),
        LoadStep3D(
            1, 0.6, 0.5, (clamp,), (TractionBC3D("pull", ("x_max",), (0.6, 0.0, 0.0)),)
        ),
        LoadStep3D(
            2, 1.6, 1.0, (clamp,), (TractionBC3D("pull", ("x_max",), (0.6, 0.0, 0.0)),)
        ),
        LoadStep3D(
            3,
            1.7,
            0.1,
            (clamp,),
            (TractionBC3D("unload", ("x_max",), (0.0, 0.0, 0.0)),),
        ),
    )
    traj = solve_incremental_fem_3d_trajectory(
        mesh,
        model,
        steps,
        solver_tolerance=1.0e-7,
        linear_solver=LinearSolverConfig(method=LinearSolverMethod.TORCH_PCG_JACOBI),
    )
    assert len(traj.steps) == 4
    assert all(s.converged for s in traj.steps)
    assert all(s.dissipation_total >= 0.0 for s in traj.steps)
    assert sum(s.dissipation_total for s in traj.steps) > 0.0
    # Viscoelastic creep during constant-traction hold: displacement grows from step 0 -> 1 -> 2
    assert (
        traj.steps[2].max_displacement_mm
        > traj.steps[1].max_displacement_mm
        > traj.steps[0].max_displacement_mm
    )
    # Residual delayed-recovery displacement immediately after rapid unloading (step 3)
    assert traj.steps[3].max_displacement_mm > 1.0e-4
    # Distinct BLAKE2b quadrature-state digests across steps
    digests = {s.state_blake2b for s in traj.steps}
    assert len(digests) == 4


# ---------------------------------------------------------------------------
# Pillar 4B: General 3D Deformable-Deformable & Self-Contact (CCD-Filtered IPC)
# ---------------------------------------------------------------------------


def test_ipc_barrier_derivatives_closest_points_and_ccd_tunneling_prevention() -> None:
    d_hat = 0.5
    eps = 1.0e-6
    for d in (0.05, 0.2, 0.4):
        b0, bp, bpp = ipc_barrier_value_derivs(d, d_hat)
        b_p, bp_p, _ = ipc_barrier_value_derivs(d + eps, d_hat)
        b_m, bp_m, _ = ipc_barrier_value_derivs(d - eps, d_hat)
        assert b0 > 0.0 and bp < 0.0 and bpp > 0.0
        assert abs(bp - (b_p - b_m) / (2.0 * eps)) / abs(bp) < 1.0e-6
        assert abs(bpp - (bp_p - bp_m) / (2.0 * eps)) / abs(bpp) < 1.0e-5
    assert ipc_barrier_value_derivs(0.5, d_hat) == (0.0, 0.0, 0.0)
    assert ipc_barrier_value_derivs(0.8, d_hat) == (0.0, 0.0, 0.0)

    # Point-triangle Voronoi interior & edge checks
    a = np.array([0.0, 0.0, 0.0])
    b = np.array([2.0, 0.0, 0.0])
    c = np.array([0.0, 2.0, 0.0])
    d_int, _, w_int = point_triangle_closest(np.array([0.5, 0.5, 0.3]), a, b, c)
    assert abs(d_int - 0.3) < 1.0e-12
    assert abs(sum(w_int) - 1.0) < 1.0e-12
    d_ee, _, s_ee, t_ee = edge_edge_closest(
        np.array([0.0, 0.0, 0.0]),
        np.array([2.0, 0.0, 0.0]),
        np.array([1.0, -1.0, 0.25]),
        np.array([1.0, 1.0, 0.25]),
    )
    assert abs(d_ee - 0.25) < 1.0e-12
    assert abs(s_ee - 0.5) < 1.0e-12 and abs(t_ee - 0.5) < 1.0e-12

    # Conservative CCD tunneling filter must stop a fast colliding block before interpenetration!
    mat = _neo_hookean_spec()
    low = make_brick_tet4_mesh(3.0, 3.0, 2.0, nx=1, ny=1, nz=1)
    up = _translate_mesh(
        make_brick_tet4_mesh(3.0, 3.0, 2.0, nx=1, ny=1, nz=1), (0.0, 0.0, 2.3)
    )
    asm = merge_3d_parts([("lower", low, mat), ("upper", up, mat)])
    topo = extract_surface_contact_topology(asm)
    x0 = np.asarray(asm.mesh.nodes, dtype=np.float64)
    du = np.zeros_like(x0)
    # Move entire upper block downward by 1.2 mm (tunneling straight past the 0.3 mm gap!)
    du[topo.vertex_part_id == 1, 2] = -1.2
    alpha_max = compute_ccd_max_step(x0, du, topo, d_hat_mm=0.2, slack=0.8)
    # Impact happens at 0.3 / 1.2 = 0.25 -> with slack=0.8, alpha_max <= 0.21
    assert 0.0 < alpha_max < 0.25
    x_safe = x0 + alpha_max * du
    z_low_max = float(np.max(x_safe[topo.vertex_part_id == 0, 2]))
    z_up_min = float(np.min(x_safe[topo.vertex_part_id == 1, 2]))
    assert z_up_min > z_low_max  # Strictly zero interpenetration!


def test_ipc_deformable_deformable_two_body_3d_contact_zero_interpenetration_and_friction() -> (
    None
):
    mat_soft = _neo_hookean_spec(e_mpa=4.0, nu=0.32)
    mat_stiff = _neo_hookean_spec(e_mpa=6.0, nu=0.32)
    low = make_brick_tet4_mesh(4.0, 4.0, 2.0, nx=1, ny=1, nz=1)
    # Initial gap = 0.30 mm between z=2.0 and z=2.30
    up = _translate_mesh(
        make_brick_tet4_mesh(4.0, 4.0, 2.0, nx=1, ny=1, nz=1), (0.0, 0.0, 2.30)
    )
    asm = merge_3d_parts([("lower", low, mat_soft), ("upper", up, mat_stiff)])
    topo = extract_surface_contact_topology(asm)

    # Clamp lower base; push upper top downward by 0.65 mm (> 0.30 mm gap!) + lateral shear for friction
    bcs = (
        DirichletBC3D("fix_low", ("lower:z_min",), ("x", "y", "z"), (0.0, 0.0, 0.0)),
        DirichletBC3D("push_up", ("upper:z_max",), ("x", "y", "z"), (0.15, 0.0, -0.65)),
    )
    res = solve_ipc_deformable_contact_3d(
        asm,
        dirichlet_bcs=bcs,
        config=IpcContact3DConfig(
            d_hat_mm=0.22,
            barrier_stiffness=2.5e2,
            friction_mu=0.25,
            enable_self_contact=False,
            load_steps=5,
            max_newton_iterations=40,
            residual_tol=1.0e-6,
            linear_solver=LinearSolverConfig(
                method=LinearSolverMethod.TORCH_PCG_JACOBI
            ),
        ),
        problem_id="two-body-deformable-ipc",
    )
    assert res.converged is True
    assert res.zero_interpenetration is True
    assert res.min_surface_distance_mm > 0.0
    assert res.active_pt_pairs > 0
    assert res.min_det_f > 0.0
    assert res.total_barrier_energy_n_mm > 0.0

    # Lower deformable block's top face must compress downward & shear laterally from IPC contact!
    low_top_nodes = face_node_indices_3d(asm.mesh, ("lower:z_max",))
    u_low_top = res.nodal_displacement[list(low_top_nodes)]
    assert float(np.mean(u_low_top[:, 2])) < -0.05
    assert float(np.mean(u_low_top[:, 0])) > 1.0e-3
    # Verify exact non-interpenetration between deformed surfaces
    x_def = np.asarray(asm.mesh.nodes, dtype=np.float64) + res.nodal_displacement
    z_low_top = float(np.max(x_def[topo.vertex_part_id == 0, 2]))
    z_up_bot = float(np.min(x_def[topo.vertex_part_id == 1, 2]))
    assert z_up_bot > z_low_top
    doc = res.document()
    assert len(doc["receipt_sha256"]) == 64


def test_ipc_barrier_energy_torch_gradient_matches_assembled_force() -> None:
    mat = _neo_hookean_spec()
    low = make_brick_tet4_mesh(3.0, 3.0, 2.0, nx=1, ny=1, nz=1)
    # Gap = 0.12 mm < d_hat = 0.25 mm -> active PT and EE barrier pairs
    up = _translate_mesh(
        make_brick_tet4_mesh(3.0, 3.0, 2.0, nx=1, ny=1, nz=1), (0.0, 0.0, 2.12)
    )
    asm = merge_3d_parts([("lower", low, mat), ("upper", up, mat)])
    topo = extract_surface_contact_topology(asm)
    x_np = np.asarray(asm.mesh.nodes, dtype=np.float64)
    cfg = IpcContact3DConfig(
        d_hat_mm=0.25, barrier_stiffness=100.0, enable_self_contact=False
    )

    e_asm, g_asm, _, _, act_pt, _, _ = assemble_ipc_contact_3d(x_np, x_np, topo, cfg)
    assert act_pt > 0 and e_asm > 0.0

    x_t = torch.tensor(x_np, dtype=torch.float64, requires_grad=True)
    e_t = ipc_barrier_energy_torch(
        x_t,
        topo,
        d_hat_mm=cfg.d_hat_mm,
        barrier_stiffness=cfg.barrier_stiffness,
        enable_self_contact=False,
    )
    (g_t,) = torch.autograd.grad(e_t, x_t)
    assert abs(float(e_t.item()) - e_asm) / abs(e_asm) < 1.0e-12
    assert (
        np.linalg.norm(g_t.detach().numpy().reshape(-1) - g_asm) / np.linalg.norm(g_asm)
        < 1.0e-10
    )


# ---------------------------------------------------------------------------
# Pillar 4C: NVIDIA Newton / Warp Zero-Copy DLPack & Batched GPU-Ready Bridge
# ---------------------------------------------------------------------------


def test_batched_newton_warp_coupler_exact_parity_with_live_simulator_coupler() -> None:
    rng = np.random.default_rng(13)
    nodes = rng.uniform(-15.0, 15.0, size=(48, 3))
    geom = ContactGeomState(
        name="finger_tip",
        position_mm=(0.0, 0.0, 2.0),
        radius_mm=16.0,
        stiffness_n_per_mm=1.8,
        damping_n_s_per_mm=0.06,
        friction_mu=0.35,
    )
    torch.manual_seed(4)
    res_net = ContactResidualNet(hidden_dim=16)

    single = LiveSimulatorCoupler(
        nodes,
        elastic_stiffness_n_per_mm=0.5,
        viscous_damping_n_s_per_mm=0.03,
        residual_model=res_net,
    )
    batched = BatchedNewtonWarpCoupler(
        nodes,
        elastic_stiffness_n_per_mm=0.5,
        viscous_damping_n_s_per_mm=0.03,
        residual_model=res_net,
    )
    q = np.array([1.2, -0.8, 0.5, 0.0, 0.0, 0.0], dtype=np.float64)
    qd = np.array([3.5, -2.1, -4.0, 0.0, 0.0, 0.0], dtype=np.float64)

    for stop_grad in (False, True):
        out_s = single.step_coupled(q, qd, (geom,), stop_grad_residual=stop_grad)
        out_b = batched.step_dlpack(
            q[None, :], qd[None, :], (geom,), stop_grad_residual=stop_grad
        )
        assert np.allclose(out_b.wrench_6d[0].numpy(), out_s.wrench_6d, atol=1.0e-11)
        assert np.allclose(
            out_b.tangent_stiffness_6x6[0].numpy(),
            out_s.tangent_stiffness_6x6,
            atol=1.0e-11,
        )
        assert np.allclose(
            out_b.damping_6x6[0].numpy(), out_s.damping_6x6, atol=1.0e-11
        )
        assert np.allclose(
            out_b.nodal_forces_n[0].numpy(), out_s.nodal_forces_n, atol=1.0e-11
        )


def test_dlpack_zero_copy_roundtrip_and_batched_64_env_vectorization() -> None:
    rng = np.random.default_rng(21)
    batch = 64
    n_pts = 32
    nodes_b = np.ascontiguousarray(rng.uniform(-12.0, 12.0, size=(batch, n_pts, 3)))
    q_np = np.ascontiguousarray(rng.uniform(-3.0, 3.0, size=(batch, 6)))
    qd_np = np.ascontiguousarray(rng.uniform(-5.0, 5.0, size=(batch, 6)))

    # Zero-copy pointer preservation via DLPack
    q_t = from_dlpack_zero_copy(q_np)
    assert q_t.data_ptr() == q_np.ctypes.data

    geom = ContactGeomState(
        name="gripper",
        position_mm=(0.0, 0.0, 0.0),
        radius_mm=14.0,
        stiffness_n_per_mm=1.2,
        damping_n_s_per_mm=0.04,
        friction_mu=0.3,
    )
    coupler = BatchedNewtonWarpCoupler(nodes_b)
    out = coupler.step_dlpack(q_np, qd_np, (geom,), stop_grad_residual=True)
    assert out.wrench_6d.shape == (batch, 6)
    assert out.tangent_stiffness_6x6.shape == (batch, 6, 6)
    assert out.nodal_forces_n.shape == (batch, n_pts, 3)
    assert bool((out.active_contacts_per_env > 0).all().item())

    # Export and re-import zero-copy DLPack capsules
    caps = out.dlpack_capsules()
    w_round = torch.from_dlpack(caps["wrench_6d"])
    k_round = torch.from_dlpack(caps["tangent_stiffness_6x6"])
    assert w_round.data_ptr() == out.wrench_6d.data_ptr()
    assert torch.equal(w_round, out.wrench_6d)
    assert torch.equal(k_round, out.tangent_stiffness_6x6)


def test_batched_newton_rollout_and_cross_track_scene_manifest_interop(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(9)
    batch = 16
    steps = 12
    nodes0 = rng.uniform(-10.0, 10.0, size=(24, 3))
    t_grid = np.linspace(0.0, 1.0, steps)
    cmd = np.zeros((steps, batch, 3), dtype=np.float64)
    for b in range(batch):
        cmd[:, b, 0] = 6.0 * np.sin(2.0 * np.pi * t_grid + 0.1 * b)
        cmd[:, b, 2] = 18.0 - 16.0 * t_grid

    summary = run_batched_newton_rollout(
        nodes0, cmd, dt_s=1.0 / 60.0, contact_radius_mm=16.0
    )
    assert summary.batch_size == batch
    assert summary.steps == steps - 1
    assert summary.env_steps_per_second > 0.0
    assert summary.mean_tool_divergence_mm > 0.0
    assert summary.max_tool_divergence_mm >= summary.mean_tool_divergence_mm
    assert len(summary.document()["receipt_sha256"]) == 64

    # Cross-track manifest binding Pillar 4A STATEFUL_NEURAL + Pillar 4B IPC + Pillar 4C Newton/Warp
    st_mat = StatefulNeuralMaterial("gripper-pad")
    ref_4a = save_stateful_neural_material(
        st_mat, tmp_path / "pad.safetensors", manifest_path=tmp_path / "pad.json"
    )
    ipc_cfg = IpcContact3DConfig(d_hat_mm=0.2, friction_mu=0.3)
    manifest = export_newton_warp_scene_manifest(
        tmp_path,
        scene_name="soft_gripper_track4",
        batch_size=batch,
        n_nodes=24,
        n_cells=40,
        material_artifact_ref=ref_4a.to_manifest_document(),
        ipc_config_doc=ipc_cfg.document(),
        surrogate_bundle_sha256="a" * 64,
    )
    assert Path(manifest["manifest_path"]).is_file()
    assert manifest["material_artifact"]["kind"] == "stateful_neural"
    assert manifest["ipc_contact_config"]["d_hat_mm"] == 0.2
    assert len(manifest["manifest_sha256"]) == 64
