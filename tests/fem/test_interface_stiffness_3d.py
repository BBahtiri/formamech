"""The 6x6 interface stiffness of a part, checked against bar theory and its own invariants."""

from __future__ import annotations

import numpy as np
import pytest

from piginot.fem.interface_stiffness_3d import (
    INTERFACE_STIFFNESS_SCHEMA,
    interface_stiffness_6x6,
    shift_matrix,
)
from piginot.geometry.mesh3d import make_brick_tet4_mesh, make_brick_tet10_mesh

CLAMP = {"x_min": ("x", "y", "z")}


def test_axial_stiffness_of_a_bar_is_ea_over_l_exactly() -> None:
    # With nu = 0 a uniform axial strain is exact on linear tetrahedra and the clamps add
    # no lateral stress, so the FEM must reproduce E A / L to round-off.
    mesh = make_brick_tet4_mesh(100.0, 10.0, 10.0, 10, 2, 2)
    k = interface_stiffness_6x6(
        mesh,
        held_faces=CLAMP,
        interface_faces=("x_max",),
        youngs_modulus_mpa=1000.0,
        poisson_ratio=0.0,
    )
    assert k.stiffness[0, 0] == pytest.approx(1000.0 * 100.0 / 100.0, rel=1e-12)
    assert k.symmetry_error_rel < 1e-12


def test_tip_bending_compliance_matches_timoshenko_beam_theory() -> None:
    length, b, h, e_mod, nu = 100.0, 10.0, 10.0, 1000.0, 0.3
    mesh = make_brick_tet10_mesh(length, b, h, 20, 2, 2)
    k = interface_stiffness_6x6(
        mesh,
        held_faces=CLAMP,
        interface_faces=("x_max",),
        youngs_modulus_mpa=e_mod,
        poisson_ratio=nu,
    )
    c = np.linalg.inv(k.stiffness)
    inertia = b * h**3 / 12.0
    shear = e_mod / (2.0 * (1.0 + nu)) * (5.0 / 6.0) * b * h
    beam = length**3 / (3.0 * e_mod * inertia) + length / shear
    # Two quadratic elements across the section and the clamp restraining the Poisson
    # contraction make the FEM about 1 % stiffer than the beam on this mesh.
    assert c[1, 1] == pytest.approx(beam, rel=0.02)
    assert c[2, 2] == pytest.approx(beam, rel=0.02)
    torsion = c[3, 3] ** -1
    gj = e_mod / (2.0 * (1.0 + nu)) * 0.1406 * b**4  # square section, beta = 0.1406
    # Saint-Venant torsion; both rigid ends restrain warping, which stiffens a short bar.
    assert torsion == pytest.approx(gj / length, rel=0.06)
    assert torsion > gj / length


def test_a_cantilevers_elastic_centre_is_at_mid_span_and_the_springs_reproduce_it() -> (
    None
):
    mesh = make_brick_tet10_mesh(80.0, 20.0, 10.0, 8, 2, 2)
    k = interface_stiffness_6x6(
        mesh,
        held_faces=CLAMP,
        interface_faces=("x_max",),
        youngs_modulus_mpa=200.0,
        poisson_ratio=0.3,
    )
    assert k.elastic_center_mm == pytest.approx([40.0, 10.0, 5.0], abs=1e-6)
    assert k.spring_model_error_rel < 1e-9
    # The six springs give back the stiffness about the elastic centre.
    at_center = k.stiffness_at(k.elastic_center_mm)
    assert np.allclose(k.spring_model_stiffness(), at_center, rtol=1e-8, atol=1e-8)
    # Moving the reference point is a congruence: the energy of a rigid motion is unchanged.
    r = np.array([3.0, -2.0, 1.0])
    d_o = np.array([0.1, -0.2, 0.05, 0.01, 0.02, -0.01])
    d_p = shift_matrix(r) @ d_o
    k_p = k.stiffness_at(k.reference_point_mm + r)
    assert d_p @ k_p @ d_p == pytest.approx(d_o @ k.stiffness @ d_o, rel=1e-10)
    doc = k.document()
    assert doc["schema"] == INTERFACE_STIFFNESS_SCHEMA
    assert doc["units"]["stiffness_rr"] == "N mm/rad"


def test_an_offset_interface_couples_translation_and_rotation() -> None:
    mesh = make_brick_tet10_mesh(60.0, 10.0, 10.0, 6, 2, 2)
    k = interface_stiffness_6x6(
        mesh,
        held_faces=CLAMP,
        interface_faces=("x_max",),
        youngs_modulus_mpa=100.0,
        poisson_ratio=0.3,
        reference_point_mm=(60.0, 5.0, 5.0),
    )
    assert abs(k.stiffness[1, 5]) > 0.1 * np.sqrt(k.stiffness[1, 1] * k.stiffness[5, 5])
    assert np.all(np.linalg.eigvalsh(k.stiffness) > 0.0)


def test_refusals_name_the_problem() -> None:
    mesh = make_brick_tet4_mesh(40.0, 10.0, 10.0, 4, 2, 2)
    with pytest.raises(ValueError, match="share"):
        interface_stiffness_6x6(
            mesh,
            held_faces=CLAMP,
            interface_faces=("y_min",),
            youngs_modulus_mpa=100.0,
            poisson_ratio=0.3,
        )
    with pytest.raises(ValueError, match="six directions"):
        interface_stiffness_6x6(
            mesh,
            held_faces={"x_min": ("x",)},
            interface_faces=("x_max",),
            youngs_modulus_mpa=100.0,
            poisson_ratio=0.3,
        )
    with pytest.raises(ValueError, match="no face"):
        interface_stiffness_6x6(
            mesh,
            held_faces={"nope": ("x",)},
            interface_faces=("x_max",),
            youngs_modulus_mpa=100.0,
            poisson_ratio=0.3,
        )
    with pytest.raises(ValueError, match="poisson"):
        interface_stiffness_6x6(
            mesh,
            held_faces=CLAMP,
            interface_faces=("x_max",),
            youngs_modulus_mpa=100.0,
            poisson_ratio=0.5,
        )
