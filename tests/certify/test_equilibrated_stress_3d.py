"""A stress built in exact equilibrium with the loads, for the 3D energy certificate."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from piginot.certify.equilibrated_stress_3d import (
    EquilibratedStress3D,
    PiecewiseStress3D,
    _svd_rows,
    alfeld_reference,
    bernstein_gram,
    bernstein_values,
    equilibrate_stress_3d,
    equilibration_ineligibility,
    measure_piecewise_residuals,
    multi_indices,
    simplex_quadrature,
    solve_linear_galerkin_3d,
)
from piginot.certify.hypercircle_3d_bridge import (
    compute_3d_linear_stress_field,
    recover_corner_stress_3d,
)
from piginot.fem.backend_3d import DirichletBC3D, TractionBC3D
from piginot.geometry.mesh3d import (
    CanonicalMesh3D,
    make_brick_hex8_mesh,
    make_brick_tet4_mesh,
    make_brick_tet10_mesh,
)

E_MPA = 70_000.0
NU = 0.3
CLAMP = (
    DirichletBC3D(
        name="clamp",
        face_tags=("x_min",),
        components=("x", "y", "z"),
        values_mm=(0.0, 0.0, 0.0),
    ),
)
BEND = (TractionBC3D(name="load", face_tags=("x_max",), traction_mpa=(0.0, 0.0, -5.0)),)
MAKERS = {"tet4": make_brick_tet4_mesh, "tet10": make_brick_tet10_mesh}


def _cantilever(kind: str, n: int = 1) -> CanonicalMesh3D:
    return MAKERS[kind](lx=24.0, ly=10.0, lz=8.0, nx=4 * n, ny=2 * n, nz=2 * n)


# ---- reference pieces ----------------------------------------------------------


@pytest.mark.parametrize("degree", [1, 2, 3, 4])
def test_the_quadrature_integrates_its_degree_exactly(degree: int) -> None:
    bary, w = simplex_quadrature(degree, 3)
    assert np.all(w > 0.0)
    assert math.isclose(float(w.sum()), 1.0, rel_tol=0.0, abs_tol=1e-14)
    for a in multi_indices(degree, 3):
        # The mean of a barycentric monomial over the simplex is 3! prod(a_i!) / (|a| + 3)!.
        exact = (
            6.0 * math.prod(math.factorial(x) for x in a) / math.factorial(degree + 3)
        )
        got = float(np.sum(w * np.prod(bary ** np.asarray(a), axis=1)))
        assert got == pytest.approx(exact, rel=1e-12)


@pytest.mark.parametrize("degree", [1, 2])
def test_the_bernstein_gram_is_exact(degree: int) -> None:
    bary, w = simplex_quadrature(2 * degree, 3)
    b = bernstein_values(degree, bary)
    # bernstein_gram is the mean over the simplex (volume 1).
    np.testing.assert_allclose(
        bernstein_gram(degree, 3), (b * w[:, None]).T @ b, atol=1e-14
    )
    # The Bernstein basis is a partition of unity.
    np.testing.assert_allclose(b.sum(axis=1), 1.0, atol=1e-14)


@pytest.mark.parametrize(("degree", "interior"), [(1, 0), (2, 18)])
def test_the_composite_element_reaches_every_balanced_traction(
    degree: int, interior: int
) -> None:
    ref = alfeld_reference(degree)
    # Six rigid-motion conditions remove six of the outer traction data.
    assert ref.compatibility.shape == (6, 4 * ref.n_face * 3)
    assert ref.null.shape[1] == interior
    assert ref.particular.shape[1] == 4 * ref.n_face * 3


# ---- the balanced stress -------------------------------------------------------


@pytest.mark.parametrize("kind", ["tet4", "tet10"])
def test_the_built_stress_is_in_equilibrium_and_above_the_galerkin_energy(
    kind: str,
) -> None:
    mesh = _cantilever(kind)
    eq = equilibrate_stress_3d(
        mesh,
        youngs_modulus_mpa=E_MPA,
        poisson_ratio=NU,
        traction_bcs=BEND,
        dirichlet_bcs=CLAMP,
    )
    res = measure_piecewise_residuals(
        mesh, eq.stress, traction_bcs=BEND, dirichlet_bcs=CLAMP
    )
    scale = float(np.max(np.abs(eq.stress.coefficients)))
    assert res.max_divergence_times_h_mpa < 1e-10 * scale
    assert res.max_interelement_jump_mpa < 1e-10 * scale
    assert res.max_traction_mismatch_mpa < 1e-10 * scale
    assert eq.galerkin_relative_residual < 1e-10
    # Lowering the complementary energy only moves the upper side down, and it stays
    # above the lower side: about 13.08 mJ is the converged energy of this part.
    assert eq.galerkin_energy_mj < 13.08 < eq.complementary_energy_mj
    assert eq.complementary_energy_mj <= eq.descent.start_energy_mj
    assert eq.descent.converged


def test_the_recovered_stress_fails_the_same_measurement() -> None:
    mesh = _cantilever("tet4")
    sol = solve_linear_galerkin_3d(
        mesh,
        youngs_modulus_mpa=E_MPA,
        poisson_ratio=NU,
        traction_bcs=BEND,
        dirichlet_bcs=CLAMP,
    )
    field = compute_3d_linear_stress_field(
        mesh, sol.displacement_mm, youngs_modulus_mpa=E_MPA, poisson_ratio=NU
    )
    rec = PiecewiseStress3D.from_corner_values(
        mesh, recover_corner_stress_3d(mesh, field)
    )
    res = measure_piecewise_residuals(mesh, rec, traction_bcs=BEND, dirichlet_bcs=CLAMP)
    scale = float(np.max(np.abs(rec.coefficients)))
    assert res.max_traction_mismatch_mpa > 0.05 * scale


@pytest.mark.parametrize("kind", ["tet4", "tet10"])
def test_a_uniform_pull_on_rollers_is_reproduced_exactly(kind: str) -> None:
    """Symmetry rollers hold one component each; the exact stress is uniform."""
    mesh = MAKERS[kind](lx=20.0, ly=10.0, lz=10.0, nx=2, ny=1, nz=1)
    rollers = (
        DirichletBC3D("x roller", ("x_min",), ("x",), (0.0,)),
        DirichletBC3D("y roller", ("y_min",), ("y",), (0.0,)),
        DirichletBC3D("z roller", ("z_min",), ("z",), (0.0,)),
    )
    pull = (TractionBC3D("pull", ("x_max",), (10.0, 0.0, 0.0)),)
    eq = equilibrate_stress_3d(
        mesh,
        youngs_modulus_mpa=E_MPA,
        poisson_ratio=NU,
        traction_bcs=pull,
        dirichlet_bcs=rollers,
    )
    exact = 0.5 * 10.0**2 / E_MPA * 20.0 * 10.0 * 10.0
    assert eq.galerkin_energy_mj == pytest.approx(exact, rel=1e-10)
    assert eq.complementary_energy_mj == pytest.approx(exact, rel=1e-8)


def test_a_free_part_under_balanced_loads_is_built_and_an_unbalanced_one_refused() -> (
    None
):
    mesh = make_brick_tet4_mesh(lx=20.0, ly=10.0, lz=10.0, nx=2, ny=1, nz=1)
    both = (
        TractionBC3D("pull+", ("x_max",), (10.0, 0.0, 0.0)),
        TractionBC3D("pull-", ("x_min",), (-10.0, 0.0, 0.0)),
    )
    eq = equilibrate_stress_3d(
        mesh,
        youngs_modulus_mpa=E_MPA,
        poisson_ratio=NU,
        traction_bcs=both,
        dirichlet_bcs=(),
    )
    exact = 0.5 * 10.0**2 / E_MPA * 20.0 * 10.0 * 10.0
    assert eq.complementary_energy_mj == pytest.approx(exact, rel=1e-8)
    with pytest.raises(ValueError, match="balance"):
        equilibrate_stress_3d(
            mesh,
            youngs_modulus_mpa=E_MPA,
            poisson_ratio=NU,
            traction_bcs=both[:1],
            dirichlet_bcs=(),
        )


# ---- what is out of scope says so ----------------------------------------------


def test_what_is_out_of_scope_is_named() -> None:
    hexes = make_brick_hex8_mesh(lx=2.0, ly=1.0, lz=1.0, nx=2, ny=1, nz=1)
    assert "TET4 and TET10" in (equilibration_ineligibility(hexes, ()) or "")

    tets = _cantilever("tet4")
    pushed = (DirichletBC3D("pushed", ("x_min",), ("x",), (0.1,)),)
    assert "non-zero displacement" in (equilibration_ineligibility(tets, pushed) or "")
    assert "cells, more than the 10" in (
        equilibration_ineligibility(tets, CLAMP, max_cells=10) or ""
    )
    assert equilibration_ineligibility(tets, CLAMP) is None
    with pytest.raises(ValueError, match="non-zero displacement"):
        equilibrate_stress_3d(
            tets,
            youngs_modulus_mpa=E_MPA,
            poisson_ratio=NU,
            traction_bcs=BEND,
            dirichlet_bcs=pushed,
        )


# ---- a singular value routine that gives up --------------------------------------


def _refuse(
    monkeypatch: pytest.MonkeyPatch, refused: Callable[[np.ndarray], bool]
) -> list[int]:
    """Make ``np.linalg.svd`` fail like LAPACK's gesdd on the matrices ``refused`` picks.

    With OpenBLAS's AVX-512 kernels it raises on some valid rank-deficient matrices, and
    one of them fails the whole stack. Returns the running count of refusals.
    """
    real = np.linalg.svd
    count = [0]

    def svd(a: np.ndarray, **kwargs: Any) -> Any:
        if any(refused(m) for m in a.reshape(-1, *a.shape[-2:])):
            count[0] += 1
            raise np.linalg.LinAlgError("SVD did not converge")
        return real(a, **kwargs)

    monkeypatch.setattr(np.linalg, "svd", svd)
    return count


def test_only_the_refused_matrix_changes_method(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rng = np.random.default_rng(3)
    stack = rng.standard_normal((5, 12, 4)) @ rng.standard_normal((5, 4, 7))  # rank 4
    sv0, vt0 = _svd_rows(stack, full_matrices=False)
    count = _refuse(monkeypatch, lambda m: np.array_equal(m, stack[2]))
    sv, vt = _svd_rows(stack, full_matrices=False)
    assert count == [2]  # the stack, then the one matrix
    others = [0, 1, 3, 4]
    np.testing.assert_allclose(sv[others], sv0[others], rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(vt[others][:, :4], vt0[others][:, :4], atol=1e-12)
    # The refused one: same singular values, orthonormal rows, and a true null space.
    np.testing.assert_allclose(sv[2], sv0[2], atol=1e-13)
    np.testing.assert_allclose(vt[2] @ vt[2].T, np.eye(7), atol=1e-13)
    np.testing.assert_allclose(stack[2] @ vt[2][4:].T, 0.0, atol=1e-13)


def test_the_stress_stays_balanced_when_the_routine_gives_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One refused matrix used to cost the part its certified interval."""
    mesh = _cantilever("tet10")

    def build() -> EquilibratedStress3D:
        return equilibrate_stress_3d(
            mesh,
            youngs_modulus_mpa=E_MPA,
            poisson_ratio=NU,
            traction_bcs=BEND,
            dirichlet_bcs=CLAMP,
        )

    alfeld_reference(2)  # built once and cached, outside the refusals
    want = build()
    # Every matrix is refused, so the whole construction runs on the second method.
    count = _refuse(monkeypatch, lambda m: True)
    got = build()
    assert count[0] > 1
    # The descent stops when ten steps gain less than 1e-3 of the remaining gap (here
    # 3e-5 of the energy), so the energy is not reproduced to rounding: another CPU
    # kernel alone moves it by about 1e-6.
    assert got.complementary_energy_mj == pytest.approx(
        want.complementary_energy_mj, rel=3e-5
    )
    assert got.descent.converged
    assert got.descent.patterns == want.descent.patterns
    res = measure_piecewise_residuals(
        mesh, got.stress, traction_bcs=BEND, dirichlet_bcs=CLAMP
    )
    scale = float(np.max(np.abs(got.stress.coefficients)))
    assert res.max_divergence_times_h_mpa < 1e-10 * scale
    assert res.max_interelement_jump_mpa < 1e-10 * scale
    assert res.max_traction_mismatch_mpa < 1e-10 * scale
