"""Tests for 3x3 Cauchy stress tensors and von Mises reduction on LinearPart."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from piginot.fem.backend_3d import DirichletBC3D, TractionBC3D
from piginot.geometry.mesh3d import (
    CanonicalMesh3D,
    make_brick_tet4_mesh,
    make_brick_tet10_mesh,
)
from piginot.optimization.linear_part_3d import LinearPart, von_mises_from_tensors


@pytest.mark.parametrize(
    "mesh_factory",
    [make_brick_tet4_mesh, make_brick_tet10_mesh],
    ids=["tet4", "tet10"],
)
def test_stress_tensors_match_von_mises_and_superpose_linearly(
    mesh_factory: Callable[..., CanonicalMesh3D],
) -> None:
    mesh = mesh_factory(30.0, 10.0, 10.0, nx=3, ny=1, nz=1)
    held = [DirichletBC3D("clamp", ("x_min",), ("x", "y", "z"), (0.0, 0.0, 0.0))]
    alpha_1, alpha_2 = 1.15, -0.30
    axial = (2.5, 0.0, 0.0)
    lateral = (0.0, -1.2, 0.8)
    combined = (
        alpha_1 * axial[0] + alpha_2 * lateral[0],
        alpha_1 * axial[1] + alpha_2 * lateral[1],
        alpha_1 * axial[2] + alpha_2 * lateral[2],
    )
    part = LinearPart(
        mesh,
        youngs_modulus_mpa=70_000.0,
        poisson_ratio=0.33,
        dirichlet_bcs=held,
        load_cases=[
            [TractionBC3D("axial", ("x_max",), axial)],
            [TractionBC3D("lateral", ("x_max",), lateral)],
            [TractionBC3D("combined", ("x_max",), combined)],
        ],
    )
    u_1, u_2, u_combo = part.displacements()

    sigma_1 = part.stress_tensors(u_1)
    sigma_2 = part.stress_tensors(u_2)
    sigma_direct = part.stress_tensors(u_combo)

    assert sigma_1.shape == (len(part.cells), part.grads.shape[1], 3, 3)
    assert sigma_1.dtype == np.float64
    assert np.allclose(sigma_1, np.swapaxes(sigma_1, -1, -2), atol=1e-12)
    assert np.allclose(sigma_2, np.swapaxes(sigma_2, -1, -2), atol=1e-12)

    assert np.allclose(
        von_mises_from_tensors(sigma_1), part.von_mises(u_1), rtol=1e-12, atol=1e-12
    )
    assert np.allclose(
        von_mises_from_tensors(sigma_2), part.von_mises(u_2), rtol=1e-12, atol=1e-12
    )

    sigma_combo = alpha_1 * sigma_1 + alpha_2 * sigma_2
    assert np.allclose(sigma_combo, sigma_direct, rtol=1e-10, atol=1e-10)
    assert np.allclose(
        von_mises_from_tensors(sigma_combo),
        part.von_mises(u_combo),
        rtol=1e-10,
        atol=1e-10,
    )


def test_von_mises_from_tensors_convexity_and_zero_tensor() -> None:
    zeros = np.zeros((3, 3), dtype=np.float64)
    assert float(von_mises_from_tensors(zeros)) == pytest.approx(0.0, abs=1e-12)

    hydrostatic = -42.5 * np.eye(3, dtype=np.float64)
    assert float(von_mises_from_tensors(hydrostatic)) == pytest.approx(0.0, abs=1e-12)

    for sigma_0 in (125.0, -75.0):
        uniaxial = np.diag([sigma_0, 0.0, 0.0]).astype(np.float64)
        assert float(von_mises_from_tensors(uniaxial)) == pytest.approx(
            abs(sigma_0), rel=1e-12, abs=1e-12
        )

    rng = np.random.default_rng(7)
    raw_a = rng.normal(scale=50.0, size=(20, 4, 3, 3))
    raw_b = rng.normal(scale=50.0, size=(20, 4, 3, 3))
    sym_a = 0.5 * (raw_a + np.swapaxes(raw_a, -1, -2))
    sym_b = 0.5 * (raw_b + np.swapaxes(raw_b, -1, -2))

    vm_a = von_mises_from_tensors(sym_a)
    vm_b = von_mises_from_tensors(sym_b)
    assert vm_a.shape == (20, 4)
    assert vm_a.dtype == np.float64

    # Positive homogeneity
    assert np.allclose(
        von_mises_from_tensors(2.5 * sym_a), 2.5 * vm_a, rtol=1e-12, atol=1e-12
    )
    assert np.allclose(
        von_mises_from_tensors(-2.5 * sym_a), 2.5 * vm_a, rtol=1e-12, atol=1e-12
    )

    # Convexity / triangle inequality for t in [0, 1]
    for t in (0.0, 0.25, 0.5, 0.75, 1.0):
        vm_mix = von_mises_from_tensors(t * sym_a + (1.0 - t) * sym_b)
        assert np.all(vm_mix <= t * vm_a + (1.0 - t) * vm_b + 1e-12)

    for bad_shape in ((2, 2), (3, 4), (4, 3), (3,), ()):
        with pytest.raises(ValueError, match="3"):
            von_mises_from_tensors(np.zeros(bad_shape, dtype=np.float64))
