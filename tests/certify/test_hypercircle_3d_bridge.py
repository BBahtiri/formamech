"""Tests for 3D Tetrahedral Tier 1.25 Prager-Synge CRE Serving Bridge (W1.1)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from piginot.certify.hypercircle import BoundRegime, verify_deterministic_bound_document
from piginot.certify.hypercircle_3d_bridge import (
    STATIC_ADMISSIBILITY_REL_TOL,
    certify_3d_elasticity_cre,
    compute_3d_element_linear_stress_voigt,
    compute_3d_linear_stress_field,
)
from piginot.fem.backend_3d import (
    DirichletBC3D,
    FemRequest3D,
    TorchFemBackend3D,
    TractionBC3D,
)
from piginot.geometry.mesh3d import (
    CanonicalMesh3D,
    make_brick_tet4_mesh,
    make_brick_tet10_mesh,
)

E_MPA, NU = 1000.0, 0.30
EPS_XX = 0.01
SIGMA_XX = E_MPA * EPS_XX
MAKERS: dict[str, Callable[..., CanonicalMesh3D]] = {
    "tet4": make_brick_tet4_mesh,
    "tet10": make_brick_tet10_mesh,
}
PULL = (
    TractionBC3D(name="pull+", face_tags=("x_max",), traction_mpa=(SIGMA_XX, 0.0, 0.0)),
    TractionBC3D(
        name="pull-", face_tags=("x_min",), traction_mpa=(-SIGMA_XX, 0.0, 0.0)
    ),
)


def _uniaxial(mesh: CanonicalMesh3D) -> np.ndarray:
    # Exact uniaxial stress-state displacement: u = [eps*x, -nu*eps*y, -nu*eps*z]
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    return np.column_stack(
        (EPS_XX * nodes[:, 0], -NU * EPS_XX * nodes[:, 1], -NU * EPS_XX * nodes[:, 2])
    )


@pytest.mark.parametrize("kind", sorted(MAKERS))
def test_3d_cre_exact_zero_gap_on_uniform_uniaxial_patch(kind: str) -> None:
    mesh = MAKERS[kind](lx=20.0, ly=10.0, lz=10.0, nx=2, ny=2, nz=2)
    u = _uniaxial(mesh)

    vols, sigma, energy = compute_3d_element_linear_stress_voigt(
        mesh, u, youngs_modulus_mpa=E_MPA, poisson_ratio=NU
    )
    expected_energy = 0.5 * E_MPA * (EPS_XX**2) * float(np.sum(vols))
    assert np.isclose(float(np.sum(vols)), 2000.0, rtol=1.0e-12)
    assert np.isclose(energy, expected_energy, rtol=1.0e-12)
    assert np.allclose(sigma[:, 0], SIGMA_XX, rtol=1.0e-12)
    assert np.allclose(sigma[:, 1:], 0.0, atol=1.0e-10)

    res = certify_3d_elasticity_cre(
        mesh,
        u,
        youngs_modulus_mpa=E_MPA,
        poisson_ratio=NU,
        traction_bcs=PULL,
        tolerance=1.0e-6,
    )
    assert res.bound.bound_regime is BoundRegime.EXACT_LINEAR_ELLIPTIC
    assert res.bound.admissibility.passed is True
    assert res.bound.passed_tolerance is True
    assert res.bound.hypercircle_eta.upper < 1.0e-9
    adm = res.static_admissibility
    assert adm.relative_equilibrium_violation < 1.0e-12
    assert adm.relative_neumann_violation < 1.0e-12
    assert adm.document()["admissible"] is True
    ok, errs = verify_deterministic_bound_document(res.bound.document())
    assert ok is True and errs == ()

    # Passport evidence conversion
    ev = res.to_cre_evidence()
    assert ev.bound_regime == "EXACT_LINEAR_ELLIPTIC"
    assert ev.passed_tolerance is True
    assert ev.qoi_lower <= expected_energy <= ev.qoi_upper


def test_the_same_field_without_its_loads_is_not_admissible() -> None:
    """A stress that pulls on faces the caller says are free is not in equilibrium."""
    mesh = make_brick_tet4_mesh(lx=20.0, ly=10.0, lz=10.0, nx=2, ny=2, nz=2)
    res = certify_3d_elasticity_cre(
        mesh,
        _uniaxial(mesh),
        youngs_modulus_mpa=E_MPA,
        poisson_ratio=NU,
        traction_bcs=(),
        equilibrate=False,
    )
    assert res.bound.passed_tolerance is False
    assert res.bound.admissibility.passed is False
    assert res.bound.reason.startswith("SPECIFICATION_CHECK_FAILED")
    assert "neumann_violation" in res.bound.reason
    # The whole x faces carry sigma_xx, which is the peak stress itself.
    assert res.static_admissibility.max_traction_mismatch_mpa == pytest.approx(SIGMA_XX)
    assert res.static_admissibility.relative_neumann_violation == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("components", "admissible"), [(("x",), True), (("y", "z"), False)]
)
def test_a_support_releases_only_the_components_it_holds(
    components: tuple[str, ...], admissible: bool
) -> None:
    mesh = make_brick_tet4_mesh(lx=20.0, ly=10.0, lz=10.0, nx=2, ny=2, nz=2)
    support = (
        DirichletBC3D(
            name="roller",
            face_tags=("x_min",),
            components=components,
            values_mm=tuple(0.0 for _ in components),
        ),
    )
    res = certify_3d_elasticity_cre(
        mesh,
        _uniaxial(mesh),
        youngs_modulus_mpa=E_MPA,
        poisson_ratio=NU,
        traction_bcs=PULL[:1],
        dirichlet_bcs=support,
    )
    assert res.bound.admissibility.passed is admissible


def test_tet10_reads_the_quadratic_field_not_its_corners() -> None:
    """Pure bending u = (a*x*y, -a*x^2/2, 0) is quadratic, so TET10 holds it exactly.

    Its only strain is eps_xx = a*y. The corner nodes alone see a linear field with
    the wrong strain; the energy must match the closed form to rounding.
    """
    lx, ly, lz, a = 24.0, 10.0, 8.0, 1.0e-4
    mesh = make_brick_tet10_mesh(lx=lx, ly=ly, lz=lz, nx=3, ny=2, nz=2)
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    u = np.column_stack(
        (a * nodes[:, 0] * nodes[:, 1], -0.5 * a * nodes[:, 0] ** 2, 0.0 * nodes[:, 2])
    )
    lam = E_MPA * NU / ((1.0 + NU) * (1.0 - 2.0 * NU))
    mu = E_MPA / (2.0 * (1.0 + NU))
    exact = 0.5 * (lam + 2.0 * mu) * a**2 * lx * lz * ly**3 / 3.0

    field = compute_3d_linear_stress_field(
        mesh, u, youngs_modulus_mpa=E_MPA, poisson_ratio=NU
    )
    assert field.strain_energy_mj == pytest.approx(exact, rel=1.0e-12)
    # The cell's own stress at its corners is a*y*(lam + 2mu) in xx.
    y_corner = nodes[np.asarray(mesh.cells)[:, :4], 1]
    assert np.allclose(
        field.corner_stress_voigt[..., 0], (lam + 2.0 * mu) * a * y_corner, rtol=1e-10
    )
    res = certify_3d_elasticity_cre(
        mesh, u, youngs_modulus_mpa=E_MPA, poisson_ratio=NU, traction_bcs=()
    )
    assert res.strain_energy_mj == pytest.approx(exact, rel=1.0e-12)
    # Nothing loads this part, so its energy is zero: the lower side is
    # l(u) - a(u, u)/2 = -exact and the balanced stress is zero.
    assert res.dual_stress_method == "equilibrated"
    assert res.bound.qoi_lower_ball == pytest.approx(-exact, rel=1.0e-12)
    assert res.bound.qoi_lower_ball <= 0.0 <= res.bound.qoi_upper_ball
    assert res.bound.qoi_upper_ball == pytest.approx(0.0, abs=1.0e-9 * exact)


def _cantilever(kind: str, n: int) -> tuple[CanonicalMesh3D, np.ndarray]:
    mesh = MAKERS[kind](lx=24.0, ly=10.0, lz=8.0, nx=4 * n, ny=2 * n, nz=2 * n)
    from piginot.certify.part_check import neo_hookean_material_spec

    res = TorchFemBackend3D().solve(
        FemRequest3D(
            request_id=f"cantilever-{kind}-{n}",
            mesh=mesh,
            material=neo_hookean_material_spec(70_000.0, NU),
            dirichlet_bcs=CANTILEVER_CLAMP,
            traction_bcs=CANTILEVER_LOAD,
            load_steps=1,
            solver_tolerance=1.0e-7,
        )
    )
    assert res.converged
    return mesh, np.asarray(res.nodal_displacement, dtype=np.float64)


CANTILEVER_CLAMP = (
    DirichletBC3D(
        name="clamp",
        face_tags=("x_min",),
        components=("x", "y", "z"),
        values_mm=(0.0, 0.0, 0.0),
    ),
)
CANTILEVER_LOAD = (
    TractionBC3D(name="load", face_tags=("x_max",), traction_mpa=(0.0, 0.0, -5.0)),
)


def test_tet10_cantilever_recovered_stress_is_an_estimate_not_a_bound() -> None:
    """Regression: the nodal-average stress is not in equilibrium, so it can not pass.

    On this beam the old corner-node certificate claimed [30.0, 60.7] mJ while the
    solve's strain energy was 12.77 mJ.
    """
    mesh, u = _cantilever("tet10", 1)
    res = certify_3d_elasticity_cre(
        mesh,
        u,
        youngs_modulus_mpa=70_000.0,
        poisson_ratio=NU,
        traction_bcs=CANTILEVER_LOAD,
        dirichlet_bcs=CANTILEVER_CLAMP,
        equilibrate=False,
    )
    lo, hi = res.bound.qoi_lower_ball, res.bound.qoi_upper_ball
    assert res.dual_stress_method == "recovered"
    # About 12.77 mJ. The upper side misses the energy of a much finer solve
    # (about 13.08 mJ): without equilibrium it is not a bound.
    assert 12.5 < lo < hi < 13.08
    assert res.used_external_dual_stress is False
    assert res.bound.admissibility.passed is False
    assert res.bound.passed_tolerance is False
    adm = res.static_admissibility
    assert adm.relative_neumann_violation > 100 * STATIC_ADMISSIBILITY_REL_TOL
    assert adm.relative_equilibrium_violation > 100 * STATIC_ADMISSIBILITY_REL_TOL
    # The recovered stress is continuous, so it has no jump between cells.
    assert adm.max_interelement_jump_mpa < 1.0e-9 * adm.stress_scale_mpa


@pytest.mark.parametrize("kind", sorted(MAKERS))
def test_cantilever_balanced_stress_makes_the_interval_a_bound(kind: str) -> None:
    """The balanced stress passes the measured audit and the interval holds the
    energy of a much finer solve of the same beam."""
    mesh, u = _cantilever(kind, 1)
    res = certify_3d_elasticity_cre(
        mesh,
        u,
        youngs_modulus_mpa=70_000.0,
        poisson_ratio=NU,
        traction_bcs=CANTILEVER_LOAD,
        dirichlet_bcs=CANTILEVER_CLAMP,
    )
    assert res.dual_stress_method == "equilibrated"
    assert res.dual_stress_note is None
    adm = res.static_admissibility
    assert adm.document()["admissible"] is True
    assert adm.relative_equilibrium_violation < 1.0e-11
    assert adm.relative_neumann_violation < 1.0e-11
    assert res.bound.admissibility.passed is True
    assert res.bound.passed_tolerance is True
    lo, hi = res.bound.qoi_lower_ball, res.bound.qoi_upper_ball
    # A TET10 solve with 8x the cells per direction gives about 13.08 mJ.
    assert lo < 13.08 < hi
    assert res.equilibration is not None
    assert res.equilibration["complementary_energy_mj"] <= hi
    ok, errs = verify_deterministic_bound_document(res.bound.document())
    assert ok is True and errs == ()


def test_balanced_stress_is_refused_for_curved_tet10_and_says_why() -> None:
    mesh = make_brick_tet10_mesh(lx=20.0, ly=10.0, lz=10.0, nx=2, ny=1, nz=1)
    nodes = np.asarray(mesh.nodes, dtype=np.float64).copy()
    mid = int(np.asarray(mesh.cells)[0, 4])
    nodes[mid] += np.array([0.0, 0.0, 0.3])
    curved = CanonicalMesh3D(
        nodes=tuple(tuple(float(v) for v in row) for row in nodes),
        cells=mesh.cells,
        cell_type=mesh.cell_type,
        surface_triangles=mesh.surface_triangles,
        semantic_face_tags=mesh.semantic_face_tags,
        metadata=mesh.metadata,
    )
    res = certify_3d_elasticity_cre(
        curved,
        _uniaxial(curved),
        youngs_modulus_mpa=E_MPA,
        poisson_ratio=NU,
        traction_bcs=PULL,
    )
    assert res.dual_stress_method == "recovered"
    assert res.dual_stress_note is not None
    assert "curved" in res.dual_stress_note


def test_an_external_stress_is_checked_not_trusted() -> None:
    mesh = make_brick_tet4_mesh(lx=20.0, ly=10.0, lz=10.0, nx=2, ny=2, nz=2)
    u = _uniaxial(mesh)
    n_cells = len(mesh.cells)
    exact = np.zeros((n_cells, 6))
    exact[:, 0] = SIGMA_XX
    good = certify_3d_elasticity_cre(
        mesh,
        u,
        youngs_modulus_mpa=E_MPA,
        poisson_ratio=NU,
        traction_bcs=PULL,
        equilibrated_stress_voigt=exact,
    )
    assert good.used_external_dual_stress is True
    assert good.bound.passed_tolerance is True

    rng = np.random.default_rng(3)
    noisy = exact + rng.normal(0.0, 0.05 * SIGMA_XX, size=exact.shape)
    bad = certify_3d_elasticity_cre(
        mesh,
        u,
        youngs_modulus_mpa=E_MPA,
        poisson_ratio=NU,
        traction_bcs=PULL,
        equilibrated_stress_voigt=noisy,
    )
    assert bad.bound.passed_tolerance is False
    assert bad.static_admissibility.max_interelement_jump_mpa > 0.01 * SIGMA_XX

    with pytest.raises(ValueError, match="equilibrated_stress_voigt shape"):
        certify_3d_elasticity_cre(
            mesh,
            u,
            youngs_modulus_mpa=E_MPA,
            poisson_ratio=NU,
            traction_bcs=PULL,
            equilibrated_stress_voigt=exact[:, :3],
        )


def test_an_unknown_face_tag_is_refused() -> None:
    mesh = make_brick_tet4_mesh(lx=20.0, ly=10.0, lz=10.0, nx=1, ny=1, nz=1)
    wrong = (TractionBC3D(name="t", face_tags=("nope",), traction_mpa=(1.0, 0, 0)),)
    with pytest.raises(ValueError, match="unknown face tag"):
        certify_3d_elasticity_cre(
            mesh,
            _uniaxial(mesh),
            youngs_modulus_mpa=E_MPA,
            poisson_ratio=NU,
            traction_bcs=wrong,
        )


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
        traction_bcs=(),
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
        traction_bcs=(),
        finite_strain_kantorovich=(2.0, 1.0, 1.0, 5.0),
    )
    assert res_t.bound.bound_regime is BoundRegime.TANGENT_LINEARIZED_ESTIMATE
