"""Craig-Bampton reduction of a part between a mount and a tool, checked against the full mesh."""

from __future__ import annotations

import math

import numpy as np
import pytest

from piginot.contracts.canonical import canonical_json_bytes
from piginot.fem.craig_bampton_3d import craig_bampton_reduce
from piginot.fem.interface_stiffness_3d import interface_stiffness_6x6
from piginot.geometry.mesh3d import make_brick_tet10_mesh

E, NU, RHO = 70_000.0, 0.33, 2.7e-9  # MPa, -, t/mm^3 (aluminium)


@pytest.fixture(scope="module")
def beam():  # type: ignore[no-untyped-def]
    return make_brick_tet10_mesh(100.0, 10.0, 10.0, 20, 2, 2)


def _reduce(mesh, **kw):  # type: ignore[no-untyped-def]
    args = {
        "mount_faces": ["x_min"],
        "tool_faces": ["x_max"],
        "youngs_modulus_mpa": E,
        "poisson_ratio": NU,
        "density_t_per_mm3": RHO,
        "cutoff_hz": 3000.0,
    } | kw
    return craig_bampton_reduce(mesh, **args)


def test_first_bending_frequency_matches_the_full_mesh_and_beam_theory(beam) -> None:  # type: ignore[no-untyped-def]
    r = _reduce(beam)
    assert r.verdict == "REDUCED"
    assert r.size == 12 + r.n_modes
    first = r.clamped_modes[0]
    assert first.relative_error >= -1e-9  # Rayleigh-Ritz: never below the full model
    assert first.relative_error < 1e-3
    # Euler-Bernoulli cantilever (the tool face is held rigid, a small stiffening).
    eb = (
        1.8751**2
        / (2 * math.pi * 0.1**2)
        * math.sqrt(70e9 * (0.01**4 / 12) / (2700 * 1e-4))
    )
    assert first.full_frequency_hz == pytest.approx(eb, rel=0.02)


def test_reduced_mass_and_stiffness_hold_the_rigid_body(beam) -> None:  # type: ignore[no-untyped-def]
    r = _reduce(beam)
    assert r.mass_kg == pytest.approx(2700 * 1e-4 * 0.1, rel=1e-9)
    assert r.rigid_body_mass_error_rel < 1e-10
    assert r.rigid_body_strain_rel < 1e-10
    np.testing.assert_allclose(r.stiffness_si, r.stiffness_si.T, atol=0)
    assert np.min(np.linalg.eigvalsh(r.mass_si)) > 0.0
    # Modal coordinates have unit modal mass and are uncoupled from the interfaces in K.
    np.testing.assert_allclose(np.diag(r.mass_si)[12:], 1.0, rtol=1e-9)
    assert np.max(np.abs(r.stiffness_si[:12, 12:])) < 1e-6 * np.max(
        np.abs(r.stiffness_si)
    )


def test_statics_are_exact_the_interface_stiffness(beam) -> None:  # type: ignore[no-untyped-def]
    r = _reduce(beam)
    ref = interface_stiffness_6x6(
        beam,
        held_faces={"x_min": ("x", "y", "z")},
        interface_faces=("x_max",),
        youngs_modulus_mpa=E,
        poisson_ratio=NU,
    )
    # N/mm to N/m, N mm/rad to N m/rad; the N/rad coupling blocks are already SI.
    k_si = np.asarray(ref.stiffness, dtype=np.float64).copy()
    k_si[:3, :3] *= 1e3
    k_si[3:, 3:] *= 1e-3
    np.testing.assert_allclose(
        r.interface_stiffness_si, k_si, rtol=1e-6, atol=1e-6 * np.abs(k_si).max()
    )


def test_escalates_when_the_modes_allowed_are_not_enough(beam) -> None:  # type: ignore[no-untyped-def]
    r = _reduce(beam, cutoff_hz=20_000.0, min_modes=1, max_modes=1)
    assert r.verdict == "ESCALATED"
    assert any(c.relative_error > r.tolerance for c in r.clamped_modes)
    assert r.full_model_frequencies_hz and r.full_model_frequencies_hz[-1] <= 20_000.0
    canonical_json_bytes(r.document())


def test_refuses_touching_or_unknown_faces(beam) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValueError, match="no face"):
        _reduce(beam, tool_faces=["flange"])
    with pytest.raises(ValueError, match="touch"):
        _reduce(beam, tool_faces=["y_min"])


def test_six_spring_model_matches_the_rigid_beam_on_its_tip_stiffness(beam) -> None:  # type: ignore[no-untyped-def]
    # The lumped model moves the whole part, rigid, on the tool's 6x6 stiffness. For a uniform
    # cantilever that is a rigid bar on the tip stiffness [[12, -6L], [-6L, 4L^2]] EI/L^3, whose
    # bending frequency is sqrt(12) sqrt(EI/(m L^3)) / 2 pi against 1.8751^2 for the beam.
    r = _reduce(beam)
    assert len(r.lumped_frequencies_hz) == 6
    first = r.clamped_modes[0].frequency_hz
    assert r.lumped_frequencies_hz[0] == pytest.approx(
        first * math.sqrt(12.0) / 1.8751**2, rel=0.01
    )
    assert r.document()["lumped_frequencies_hz"] == list(r.lumped_frequencies_hz)
