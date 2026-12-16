"""Parametric bushing mesh and its 3D stiffness and self-heating FEM."""

from __future__ import annotations

import numpy as np
import pytest

from piginot.fem.bushing_stiffness_3d import (
    assemble_bushing_operators,
    bulk_from_poisson,
    bushing_stiffness_3d,
    complex_bushing_stiffness,
    steady_self_heating,
)
from piginot.geometry.bushing import (
    BushingGeometry,
    analytic_torsional_stiffness,
    make_bushing_mesh,
    rubber_volume_mm3,
)

GEOM = BushingGeometry(inner_radius_mm=12.0, outer_radius_mm=30.0, length_mm=50.0)


@pytest.fixture(scope="module")
def mesh():  # type: ignore[no-untyped-def]
    return make_bushing_mesh(GEOM, n_radial=3, n_circumferential=24, n_axial=4)


def test_mesh_tags_and_volume(mesh) -> None:  # type: ignore[no-untyped-def]
    assert {"inner_sleeve", "outer_sleeve", "end_front", "end_back"} <= set(
        mesh.semantic_face_tags
    )
    exact = np.pi * (30.0**2 - 12.0**2) * 50.0
    # Chords of 24 segments: the polygon annulus is a little smaller than the circle.
    assert rubber_volume_mm3(mesh) == pytest.approx(exact, rel=0.02)


def test_voids_are_tagged_and_make_radial_rates_differ() -> None:
    g = BushingGeometry(void_half_angle_deg=40.0, void_axis="y")
    m = make_bushing_mesh(g, n_radial=3, n_circumferential=24, n_axial=3)
    assert m.semantic_face_tags.get("void")
    s = bushing_stiffness_3d(m, shear_modulus_mpa=1.0, poisson_ratio=0.49)
    # Voids across y take rubber out of the y load path.
    assert s.rates["radial_y"] < 0.7 * s.rates["radial_x"]


def test_torsion_matches_the_exact_formula(mesh) -> None:  # type: ignore[no-untyped-def]
    s = bushing_stiffness_3d(mesh, shear_modulus_mpa=1.0, poisson_ratio=0.49)
    assert s.rates["torsional"] == pytest.approx(
        analytic_torsional_stiffness(GEOM, 1.0), rel=0.03
    )
    assert s.rates["radial_x"] == pytest.approx(s.rates["radial_y"], rel=0.02)


def test_complex_stiffness_energy_balance_and_heating(mesh) -> None:  # type: ignore[no-untyped-def]
    ops = assemble_bushing_operators(mesh)
    g = complex(1.0, 0.15)
    res = complex_bushing_stiffness(
        mesh,
        frequencies_hz=[10.0],
        shear_moduli_mpa=[g],
        bulk_modulus_mpa=bulk_from_poisson(1.0, 0.49),
        case="radial_x",
        operators=ops,
    )
    k = res.stiffness_n_per_mm[0]
    assert k.imag > 0.0
    assert abs(res.dissipation_check_rel[0]) < 1e-8
    heat = steady_self_heating(
        mesh,
        heat_power_w=1.0,
        frequency_hz=10.0,
        shear_modulus_mpa=g,
        bulk_modulus_mpa=bulk_from_poisson(1.0, 0.49),
        case="radial_x",
        convection_w_per_mm2_k=1.0e-5,
        operators=ops,
    )
    assert heat.peak_rise_k > heat.mean_rise_k > 0.0
    assert heat.nodal_rise_k.shape == (len(mesh.nodes),)
