"""Tests for 3D Tetrahedral Tier 1.25 Prager-Synge CRE Serving Bridge (W1.1)."""

from __future__ import annotations

import numpy as np

from piginot.certify.hypercircle import BoundRegime, verify_deterministic_bound_document
from piginot.certify.hypercircle_3d_bridge import (
    certify_3d_elasticity_cre,
    compute_3d_element_linear_stress_voigt,
)
from piginot.geometry.mesh3d import make_brick_tet4_mesh


def test_3d_cre_exact_zero_gap_on_uniform_uniaxial_patch() -> None:
    mesh = make_brick_tet4_mesh(lx=20.0, ly=10.0, lz=10.0, nx=2, ny=2, nz=2)
    e_mpa, nu = 1000.0, 0.30
    eps_xx = 0.01
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    # Exact uniaxial stress-state displacement: u = [eps*x, -nu*eps*y, -nu*eps*z]
    u = np.column_stack(
        (eps_xx * nodes[:, 0], -nu * eps_xx * nodes[:, 1], -nu * eps_xx * nodes[:, 2])
    )

    vols, sigma, energy = compute_3d_element_linear_stress_voigt(
        mesh, u, youngs_modulus_mpa=e_mpa, poisson_ratio=nu
    )
    expected_energy = 0.5 * e_mpa * (eps_xx**2) * float(np.sum(vols))
    assert np.isclose(energy, expected_energy, rtol=1.0e-12)
    assert np.allclose(sigma[:, 0], e_mpa * eps_xx, rtol=1.0e-12)
    assert np.allclose(sigma[:, 1:], 0.0, atol=1.0e-10)

    res = certify_3d_elasticity_cre(
        mesh,
        u,
        youngs_modulus_mpa=e_mpa,
        poisson_ratio=nu,
        tolerance=1.0e-6,
    )
    assert res.bound.bound_regime is BoundRegime.EXACT_LINEAR_ELLIPTIC
    assert res.bound.passed_tolerance is True
    assert res.bound.hypercircle_eta.upper < 1.0e-9
    ok, errs = verify_deterministic_bound_document(res.bound.document())
    assert ok is True and errs == ()

    # Passport evidence conversion
    ev = res.to_cre_evidence()
    assert ev.bound_regime == "EXACT_LINEAR_ELLIPTIC"
    assert ev.passed_tolerance is True
    assert ev.qoi_lower <= expected_energy <= ev.qoi_upper


def test_3d_cre_detects_perturbed_field_and_tags_kantorovich_regimes() -> None:
    mesh = make_brick_tet4_mesh(lx=20.0, ly=10.0, lz=10.0, nx=2, ny=2, nz=2)
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    rng = np.random.default_rng(11)
    # Non-uniform bending + perturbation -> non-zero Prager-Synge gap
    u = np.column_stack(
        (
            0.005 * nodes[:, 0] + 0.001 * (nodes[:, 1] ** 2),
            -0.0015 * nodes[:, 1],
            -0.0015 * nodes[:, 2],
        )
    ) + rng.normal(0.0, 1.0e-3, size=nodes.shape)

    # Certified Kantorovich contraction: h = beta * eta0 * L = 0.2 * 0.1 * 1.0 = 0.02 < 0.5
    res_k = certify_3d_elasticity_cre(
        mesh,
        u,
        youngs_modulus_mpa=1000.0,
        poisson_ratio=0.30,
        finite_strain_kantorovich=(0.1, 0.2, 1.0, 5.0),
    )
    assert res_k.bound.bound_regime is BoundRegime.NONLINEAR_KANTOROVICH_CERTIFIED
    assert res_k.bound.hypercircle_eta.upper > 0.0
    assert res_k.to_cre_evidence().kantorovich_h_upper is not None

    # Failed Kantorovich contraction -> honest TANGENT_LINEARIZED_ESTIMATE tag
    res_t = certify_3d_elasticity_cre(
        mesh,
        u,
        youngs_modulus_mpa=1000.0,
        poisson_ratio=0.30,
        finite_strain_kantorovich=(2.0, 1.0, 1.0, 5.0),
    )
    assert res_t.bound.bound_regime is BoundRegime.TANGENT_LINEARIZED_ESTIMATE
