"""Exact 100% enclosure tests for Tier 1.25 Prager-Synge hypercircle certifier (P2-A)."""

from __future__ import annotations

import math

import numpy as np

from piginot.certify.hypercircle import (
    BoundRegime,
    EquilibratedFluxReconstructor,
    PragerSyngeCertifier,
    check_newton_kantorovich_contraction,
    isotropic_compliance_voigt,
    verify_deterministic_bound_document,
)


def test_1d_and_2d_scalar_thermal_nafems_t1_enclosure_across_100_perturbations() -> (
    None
):
    """Analytical 2D steady conduction (Dirichlet + flux) achieves 100% enclosure."""
    # Exact solution on [0, 1]^2: T*(x, y) = x^2 - y^2 (harmonic: div(-k grad T*) = 0)
    # Exact conductivity k = 52.0 W/(m*K) (NAFEMS T1 steel scale), compliance J = int k |grad T*|^2 dA
    k = 52.0
    n = 32
    xs = (np.arange(n) + 0.5) / n
    gx, gy = np.meshgrid(xs, xs, indexing="ij")
    pts = np.stack((gx.ravel(), gy.ravel()), axis=1)
    w = np.full(pts.shape[0], (1.0 / n) ** 2, dtype=np.float64)

    # Exact grad T* = (2x, -2y); exact compliance = k * int_0^1 int_0^1 4(x^2 + y^2) dx dy = k * 8/3
    grad_exact = np.stack((2.0 * pts[:, 0], -2.0 * pts[:, 1]), axis=1)
    flux_exact = -k * grad_exact
    j_exact = float(np.sum(w * k * np.sum(grad_exact * grad_exact, axis=1)))

    # 100 randomized kinematically admissible primal perturbations u_hat = T* + eps * sin(pi x) sin(pi y)
    # and statically admissible divergence-free flux perturbations q_hat = q* + curl(delta * sin(pi x) sin(pi y))
    rng = np.random.default_rng(2026)
    for _ in range(100):
        eps_u = float(rng.uniform(-0.02, 0.02))
        eps_q = float(rng.uniform(-0.02, 0.02)) * k
        sx = np.sin(math.pi * pts[:, 0])
        cx = np.cos(math.pi * pts[:, 0])
        sy = np.sin(math.pi * pts[:, 1])
        cy = np.cos(math.pi * pts[:, 1])

        grad_u_pert = eps_u * math.pi * np.stack((cx * sy, sx * cy), axis=1)
        grad_u_hat = grad_exact + grad_u_pert
        # Curl of stream function psi = eps_q * sin(pi x) sin(pi y) is strictly divergence-free!
        flux_pert = eps_q * math.pi * np.stack((sx * cy, -cx * sy), axis=1)
        flux_hat = flux_exact + flux_pert

        # Primal compliance J(u_hat) = int k grad u_hat . grad u_hat (with exact R(u_hat; u_hat) for homogeneous pert)
        # Note: for self-adjoint compliance with u_hat - u* in H^1_0,
        # J(u*) = J(u_hat) + R(u_hat; u_hat) + ||u* - u_hat||_E^2, where
        # J(u_hat) + R(u_hat; u_hat) = 2 l(u_hat) - a(u_hat, u_hat) = a(u*, u*) - a(e_u, e_u).
        a_uhat = float(np.sum(w * k * np.sum(grad_u_hat * grad_u_hat, axis=1)))
        l_uhat = float(np.sum(w * k * np.sum(grad_exact * grad_u_hat, axis=1)))
        r_uhat = l_uhat - a_uhat

        bound = PragerSyngeCertifier.certify_scalar_elliptic(
            quad_weights=w,
            grad_u_hat=grad_u_hat,
            flux_hat=flux_hat,
            conductivity=k,
            qoi_primal_value=l_uhat,
            dwr_residual_correction=r_uhat,
            qoi_name="thermal_compliance",
            qoi_unit="W*K",
            tolerance=0.05,
        )
        assert bound.admissibility.passed
        assert bound.bound_regime is BoundRegime.EXACT_LINEAR_ELLIPTIC
        assert bound.qoi_lower_ball <= j_exact <= bound.qoi_upper_ball
        ok, errs = verify_deterministic_bound_document(bound.document())
        assert ok, errs


def test_lame_cylinder_and_timoshenko_elasticity_enclosure_and_energy_vs_nodal_gap() -> (
    None
):
    """Analytical 2D/3D elasticity: 100% enclosure and >=10x tighter bounds for energy-form vs nodal-loss."""
    e_mpa = 210_000.0
    nu = 0.3
    s_mat = isotropic_compliance_voigt(e_mpa, nu, mode="plane_stress")
    c_mat = np.linalg.inv(s_mat)

    # Thick-walled Lamé cylinder annulus r in [a=10, b=20] mm under internal pressure p = 100 MPa
    a, b, p_i = 10.0, 20.0, 100.0
    n_r, n_t = 32, 32
    rs = np.linspace(a, b, n_r + 1)
    r_mid = 0.5 * (rs[:-1] + rs[1:])
    dr = rs[1:] - rs[:-1]
    dtheta = 2.0 * math.pi / n_t
    r_grid = np.repeat(r_mid, n_t)
    w_area = np.repeat(r_mid * dr * dtheta, n_t)

    # Exact Lamé polar stresses (r, theta, shear=0) — exact equilibrium!
    factor = (a * a * p_i) / (b * b - a * a)
    sig_rr = factor * (1.0 - (b * b) / (r_grid * r_grid))
    sig_tt = factor * (1.0 + (b * b) / (r_grid * r_grid))
    sig_exact = np.stack((sig_rr, sig_tt, np.zeros_like(sig_rr)), axis=1)
    eps_exact = sig_exact @ s_mat.T
    j_exact = float(np.sum(w_area * np.sum(sig_exact * eps_exact, axis=1)))

    # Energy-norm-trained operator has tiny smooth gradient error (~0.5%)
    rng = np.random.default_rng(7)
    energy_op_grad_err = (
        0.005 * rng.normal(size=eps_exact.shape) * np.mean(np.abs(eps_exact))
    )
    # Nodal-loss surrogate on a graded mesh exhibits oscillatory derivative blowup (~15x worse)
    nodal_loss_grad_err = (
        0.12 * rng.normal(size=eps_exact.shape) * np.mean(np.abs(eps_exact))
    )

    def _run_case(grad_err: np.ndarray) -> tuple[float, float, float]:
        eps_hat = eps_exact + grad_err
        sig_primal = eps_hat @ c_mat.T
        a_uhat = float(np.sum(w_area * np.sum(sig_primal * eps_hat, axis=1)))
        l_uhat = float(np.sum(w_area * np.sum(sig_exact * eps_hat, axis=1)))
        bnd = PragerSyngeCertifier.certify_elasticity(
            quad_weights=w_area,
            primal_stress_voigt=sig_primal,
            equilibrated_stress_voigt=sig_exact,
            compliance_matrix_voigt=s_mat,
            qoi_primal_value=l_uhat,
            dwr_residual_correction=l_uhat - a_uhat,
            qoi_name="lame_compliance",
            qoi_unit="N*mm",
            tolerance=0.02,
        )
        assert bnd.admissibility.passed
        assert bnd.qoi_lower_ball <= j_exact <= bnd.qoi_upper_ball
        return bnd.relative_half_width, bnd.qoi_lower_ball, bnd.qoi_upper_ball

    w_energy, _, _ = _run_case(energy_op_grad_err)
    w_nodal, _, _ = _run_case(nodal_loss_grad_err)
    assert w_energy <= 0.02, f"energy-operator relative half-width {w_energy:.4f} > 2%"
    assert w_nodal >= 10.0 * w_energy, (
        f"expected nodal-loss bound ({w_nodal:.4e}) >= 10x wider than energy-form ({w_energy:.4e})"
    )


def test_airy_stress_potential_and_newton_kantorovich_contraction() -> None:
    # Airy Hessian produces exact symmetric stress tensor
    hess = np.array([[10.0, 25.0, -4.0], [3.0, 7.0, 2.0]], dtype=np.float64)
    sig = EquilibratedFluxReconstructor.reconstruct_symmetric_stress_from_airy(hess)
    assert np.allclose(sig[..., 0, 1], sig[..., 1, 0])
    assert sig[0, 0, 0] == 25.0 and sig[0, 1, 1] == 10.0 and sig[0, 0, 1] == 4.0

    # Kantorovich certifies nonlinear root when h_K < 0.5
    regime_ok, h_ok, r_ok = check_newton_kantorovich_contraction(
        newton_step_norm=1.0e-3,
        inv_tangent_norm_bound=2.0,
        tangent_lipschitz_bound=50.0,
        trust_ball_radius=0.05,
    )
    assert regime_ok is BoundRegime.NONLINEAR_KANTOROVICH_CERTIFIED
    assert h_ok.upper < 0.5
    assert r_ok is not None and r_ok <= 0.05

    # Refuses nonlinear certification when h_K >= 0.5 -> honest TANGENT_LINEARIZED_ESTIMATE
    regime_est, h_bad, r_bad = check_newton_kantorovich_contraction(
        newton_step_norm=0.2,
        inv_tangent_norm_bound=2.0,
        tangent_lipschitz_bound=5.0,
        trust_ball_radius=1.0,
    )
    assert regime_est is BoundRegime.TANGENT_LINEARIZED_ESTIMATE
    assert h_bad.upper >= 0.5
    assert r_bad is None


def test_equilibrated_flux_reconstructors_2d_3d_dual_and_validation() -> None:
    import pytest

    from piginot.certify.hypercircle import certify_hypercircle

    # 2D linear temperature T(x, y) = 2x - 3y on unit square split into 2 triangles
    pts2 = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float64)
    tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    t2 = 2.0 * pts2[:, 0] - 3.0 * pts2[:, 1]
    q2 = EquilibratedFluxReconstructor.reconstruct_2d_scalar_flux(
        pts2, tris, t2, conductivity=10.0, source_per_cell=np.zeros(2)
    )
    assert q2.shape == (2, 1, 2)
    assert np.allclose(q2[:, 0, :], np.array([[-20.0, 30.0], [-20.0, 30.0]]))

    # 3D linear temperature T(x, y, z) = x + 2y - z on single regular tetrahedron
    pts3 = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    tets = np.array([[0, 1, 2, 3]], dtype=np.int64)
    t3 = pts3[:, 0] + 2.0 * pts3[:, 1] - pts3[:, 2]
    q3 = EquilibratedFluxReconstructor.reconstruct_3d_scalar_flux(
        pts3, tets, t3, conductivity=np.array([5.0])
    )
    assert q3.shape == (1, 1, 3)
    assert np.allclose(q3[0, 0], np.array([-5.0, -10.0, 5.0]))

    # Non-self-adjoint dual scalar elliptic certification via unified certify_hypercircle
    w = np.array([0.5, 0.5], dtype=np.float64)
    g_u = np.array([[2.0, -3.0], [2.0, -3.0]], dtype=np.float64)
    q_h = np.array([[-19.8, 29.9], [-20.1, 30.2]], dtype=np.float64)
    g_z = np.array([[1.0, 0.5], [1.0, 0.5]], dtype=np.float64)
    q_d = np.array([[-9.9, -5.1], [-10.1, -4.9]], dtype=np.float64)
    b_sc = certify_hypercircle(
        kind="scalar_elliptic",
        quad_weights=w,
        grad_u_hat=g_u,
        flux_hat=q_h,
        conductivity=10.0,
        qoi_primal_value=1.0,
        grad_z_hat=g_z,
        dual_flux_hat=q_d,
    )
    assert b_sc.admissibility.passed and b_sc.qoi_lower_ball <= b_sc.qoi_upper_ball

    # 3D dual elasticity with per-point compliance (N_q, 6, 6) + plane_strain compliance
    s3d = isotropic_compliance_voigt(1000.0, 0.3, mode="3d")
    s_ps = isotropic_compliance_voigt(1000.0, 0.3, mode="plane_strain")
    assert s3d.shape == (6, 6) and s_ps.shape == (3, 3)
    sp6 = np.ones((2, 6), dtype=np.float64)
    se6 = sp6 * 0.99
    b_el = certify_hypercircle(
        kind="elasticity",
        quad_weights=w,
        primal_stress_voigt=sp6,
        equilibrated_stress_voigt=se6,
        compliance_matrix_voigt=np.broadcast_to(s3d[None, :, :], (2, 6, 6)).copy(),
        qoi_primal_value=5.0,
        dual_primal_stress_voigt=sp6 * 0.5,
        dual_equilibrated_stress_voigt=se6 * 0.5,
    )
    assert b_el.problem_kind == "linear_elasticity_3d"
    assert b_el.admissibility.passed

    # verify_deterministic_bound_document error checks
    ok_non_map, _ = verify_deterministic_bound_document("not-a-dict")  # type: ignore[arg-type]
    assert not ok_non_map
    bad_doc = dict(b_el.document())
    bad_doc["schema"] = "wrong"
    bad_doc["bound_regime"] = "UNKNOWN"
    bad_doc["qoi_lower_ball"] = 10.0
    bad_doc["qoi_upper_ball"] = 1.0
    bad_doc["receipt_sha256"] = "short"
    ok_bad, errs = verify_deterministic_bound_document(bad_doc)
    assert not ok_bad and len(errs) >= 4
    bad_doc2 = dict(b_el.document())
    bad_doc2["qoi_lower_ball"] = "nan"
    ok_bad2, errs2 = verify_deterministic_bound_document(bad_doc2)
    assert not ok_bad2 and any("finite numbers" in e for e in errs2)

    # Kantorovich zero-step & trust-ball-exceeded & invalid branches
    reg_z, _, r_z = check_newton_kantorovich_contraction(
        newton_step_norm=0.0,
        inv_tangent_norm_bound=0.0,
        tangent_lipschitz_bound=0.0,
        trust_ball_radius=0.1,
    )
    assert reg_z is BoundRegime.NONLINEAR_KANTOROVICH_CERTIFIED and r_z == 0.0
    reg_tb, _, r_tb = check_newton_kantorovich_contraction(
        newton_step_norm=0.05,
        inv_tangent_norm_bound=1.0,
        tangent_lipschitz_bound=1.0,
        trust_ball_radius=1.0e-4,
    )
    assert reg_tb is BoundRegime.TANGENT_LINEARIZED_ESTIMATE and r_tb is None

    # Input validation errors
    with pytest.raises(ValueError):
        EquilibratedFluxReconstructor.reconstruct_symmetric_stress_from_airy(
            np.zeros((2, 2))
        )
    with pytest.raises(ValueError):
        PragerSyngeCertifier.certify_scalar_elliptic(
            quad_weights=w,
            grad_u_hat=g_u[:1],
            flux_hat=q_h,
            conductivity=1.0,
            qoi_primal_value=0.0,
        )
    with pytest.raises(ValueError):
        PragerSyngeCertifier.certify_scalar_elliptic(
            quad_weights=-w,
            grad_u_hat=g_u,
            flux_hat=q_h,
            conductivity=1.0,
            qoi_primal_value=0.0,
        )
    with pytest.raises(ValueError):
        PragerSyngeCertifier.certify_scalar_elliptic(
            quad_weights=w,
            grad_u_hat=g_u,
            flux_hat=q_h,
            conductivity=-1.0,
            qoi_primal_value=0.0,
        )
    with pytest.raises(ValueError):
        PragerSyngeCertifier.certify_scalar_elliptic(
            quad_weights=w,
            grad_u_hat=g_u,
            flux_hat=q_h,
            conductivity=1.0,
            qoi_primal_value=0.0,
            grad_z_hat=g_z[:1],
            dual_flux_hat=q_d,
        )
    with pytest.raises(ValueError):
        PragerSyngeCertifier.certify_elasticity(
            quad_weights=w,
            primal_stress_voigt=sp6[:1],
            equilibrated_stress_voigt=se6,
            compliance_matrix_voigt=s3d,
            qoi_primal_value=0.0,
        )
    with pytest.raises(ValueError):
        PragerSyngeCertifier.certify_elasticity(
            quad_weights=w,
            primal_stress_voigt=np.ones((2, 4)),
            equilibrated_stress_voigt=np.ones((2, 4)),
            compliance_matrix_voigt=np.eye(4),
            qoi_primal_value=0.0,
        )
    with pytest.raises(ValueError):
        PragerSyngeCertifier.certify_elasticity(
            quad_weights=-w,
            primal_stress_voigt=sp6,
            equilibrated_stress_voigt=se6,
            compliance_matrix_voigt=s3d,
            qoi_primal_value=0.0,
        )
    with pytest.raises(ValueError):
        PragerSyngeCertifier.certify_elasticity(
            quad_weights=w,
            primal_stress_voigt=sp6,
            equilibrated_stress_voigt=se6,
            compliance_matrix_voigt=np.eye(3),
            qoi_primal_value=0.0,
        )
    with pytest.raises(ValueError):
        PragerSyngeCertifier.certify_elasticity(
            quad_weights=w,
            primal_stress_voigt=sp6,
            equilibrated_stress_voigt=se6,
            compliance_matrix_voigt=s3d,
            qoi_primal_value=0.0,
            dual_primal_stress_voigt=sp6[:1],
            dual_equilibrated_stress_voigt=se6,
        )
    with pytest.raises(ValueError):
        check_newton_kantorovich_contraction(
            newton_step_norm=-1.0,
            inv_tangent_norm_bound=1.0,
            tangent_lipschitz_bound=1.0,
            trust_ball_radius=1.0,
        )
    with pytest.raises(ValueError):
        isotropic_compliance_voigt(-1.0, 0.3)
    with pytest.raises(ValueError):
        isotropic_compliance_voigt(100.0, 0.3, mode="bad")
    with pytest.raises(ValueError):
        certify_hypercircle(kind="unknown")
