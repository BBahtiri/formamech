"""A part riding a robot link: twelve unit load cases against beam theory and a direct solve."""

from __future__ import annotations

import math

import numpy as np
import pytest

from piginot.fem.inertial_loads_3d import (
    COEFFICIENT_LABELS,
    acceleration_field_mm_s2,
    inertial_stress_basis,
    load_coefficients,
    solve_inertial_load,
    von_mises,
)
from piginot.geometry.mesh3d import (
    CellType3D,
    elevate_to_tet10,
    make_brick_tet4_mesh,
    make_brick_tet10_mesh,
)

G = 9.80665
E_AL, NU_AL, RHO_AL = 70_000.0, 0.33, 2.7e-9  # MPa, -, t/mm^3


def _beam(nx: int = 20) -> object:
    return make_brick_tet10_mesh(100.0, 10.0, 10.0, nx=nx, ny=2, nz=2)


def test_the_coefficients_are_the_rigid_body_acceleration_field() -> None:
    rng = np.random.default_rng(3)
    w, al, sf = rng.normal(size=(3, 1, 3))
    c = load_coefficients(w, al, sf)
    assert c.shape == (1, 12) and len(COEFFICIENT_LABELS) == 12
    x = rng.normal(size=(5, 3)) * 50.0
    want = 1000.0 * sf[0] + np.cross(al[0], x) + np.cross(w[0], np.cross(w[0], x))
    assert acceleration_field_mm_s2(c[0], x) == pytest.approx(want, rel=1e-12)


def test_self_weight_of_a_cantilever_matches_beam_theory() -> None:
    basis = inertial_stress_basis(
        _beam(),
        mount_faces=("x_min",),
        youngs_modulus_mpa=E_AL,
        poisson_ratio=NU_AL,
        density_t_per_mm3=RHO_AL,
    )
    # Standing still: a - g = +g (upwards), so the body force -rho (a - g) points down.
    c = np.zeros(12)
    c[2] = G
    s = basis.stress_at(c[None])[0]
    q = RHO_AL * G * 1000.0 * 100.0  # N per mm of length
    x, z = basis.positions_mm[:, 0], basis.positions_mm[:, 2]
    top = np.isclose(x, 50.0) & np.isclose(z, 10.0)
    beam = 6.0 * q * 50.0**2 / 2.0 / (10.0 * 10.0**2)  # tension on top
    assert float(np.mean(s[top, 0])) == pytest.approx(beam, rel=0.03)
    assert basis.mass_t == pytest.approx(RHO_AL * 1.0e4, rel=1e-12)
    inertia = 10.0 * 10.0**3 / 12.0
    f_beam = (
        1.875**2
        / (2 * math.pi)
        * math.sqrt(E_AL * inertia / (RHO_AL * 100.0 * 100.0**4))
    )
    assert basis.first_frequency_hz == pytest.approx(f_beam, rel=0.02)


def test_spin_and_a_carried_mass_pull_the_beam_and_superposition_is_exact() -> None:
    mesh = _beam(10)
    w = 100.0
    c = load_coefficients(
        np.array([[0.0, 0.0, w]]), np.zeros((1, 3)), np.zeros((1, 3))
    )[0]
    args = dict(
        mount_faces=("x_min",),
        tool_faces=("x_max",),
        youngs_modulus_mpa=E_AL,
        poisson_ratio=0.0,
        density_t_per_mm3=RHO_AL,
        payload_t=1.0e-3,
    )
    basis = inertial_stress_basis(mesh, **args)  # type: ignore[arg-type]
    s = basis.stress_at(c[None])[0]
    mid = np.isclose(basis.positions_mm[:, 0], 50.0)
    # Centrifugal pull of the beam beyond x = 50 plus the 1 kg mass at x = 100, over 100 mm^2.
    want = RHO_AL * w**2 * (100.0**2 - 50.0**2) / 2.0 + 1.0e-3 * w**2 * 100.0 / 100.0
    assert float(np.mean(s[mid, 0])) == pytest.approx(want, rel=0.05)
    ids, direct = solve_inertial_load(mesh, c, **args)  # type: ignore[arg-type]
    assert np.array_equal(ids, basis.corner_nodes)
    assert np.max(np.abs(direct - s)) <= 1e-9 * np.max(np.abs(s))
    # A 1 kg mass on a 2.7 g aluminium beam: about the spring-mass 3EI/L^3 frequency.
    k = 3.0 * E_AL * (10.0 * 10.0**3 / 12.0) / 100.0**3 * 1000.0  # N/m
    assert basis.first_frequency_hz == pytest.approx(
        math.sqrt(k / 1.0) / (2 * math.pi), rel=0.05
    )
    assert basis.on_interface[np.isclose(basis.positions_mm[:, 0], 100.0)].all()


def test_von_mises_of_simple_stresses() -> None:
    assert von_mises(np.array([100.0, 0, 0, 0, 0, 0])) == pytest.approx(100.0)
    assert von_mises(np.array([0, 0, 0, 0, 0, 50.0])) == pytest.approx(
        50.0 * math.sqrt(3)
    )
    assert von_mises(np.array([30.0, 30.0, 30.0, 0, 0, 0])) == pytest.approx(
        0.0, abs=1e-12
    )


def test_the_element_order_changes_without_moving_a_corner() -> None:
    tet4 = make_brick_tet4_mesh(20.0, 10.0, 10.0, nx=2, ny=1, nz=1)
    tet10 = elevate_to_tet10(tet4)
    assert tet10.cell_type is CellType3D.TET10
    assert tet10.nodes[: len(tet4.nodes)] == tet4.nodes
    assert tet10.semantic_face_tags == tet4.semantic_face_tags
    assert [c[:4] for c in tet10.cells] == [c[:4] for c in tet4.cells]
    with pytest.raises(ValueError, match="only a TET4"):
        elevate_to_tet10(tet10)


def test_a_part_without_a_mount_or_with_touching_interfaces_is_refused() -> None:
    mesh = make_brick_tet4_mesh(20.0, 10.0, 10.0, nx=2, ny=1, nz=1)
    base = dict(youngs_modulus_mpa=E_AL, poisson_ratio=NU_AL, density_t_per_mm3=RHO_AL)
    with pytest.raises(ValueError, match="mount"):
        inertial_stress_basis(mesh, mount_faces=(), **base)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="no face"):
        inertial_stress_basis(mesh, mount_faces=("nope",), **base)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="touch"):
        inertial_stress_basis(
            mesh,
            mount_faces=("x_min",),
            tool_faces=("z_min",),
            **base,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="tool faces to hang on"):
        inertial_stress_basis(
            mesh,
            mount_faces=("x_min",),
            payload_t=1e-3,
            **base,  # type: ignore[arg-type]
        )
