"""The radius that a sharp inner corner needs to carry its load."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from piginot.certify.part_check import PartRequirement, run_part_check
from piginot.certify.peak_stress_3d import finer_from_step
from piginot.certify.sharp_corners import corner_exponent, radius_needed_mm
from piginot.fem.backend_3d import DirichletBC3D, TractionBC3D

MEASURED = Path(__file__).parents[2] / "docs/assets/validation/corner_radius_check.json"


def test_exponents_are_those_of_williams() -> None:
    # A crack, a corner at right angles, 225 and 210 degrees.
    known = {360.0: 0.5, 270.0: 0.4555, 225.0: 0.3264, 210.0: 0.2480}
    for angle, exponent in known.items():
        assert corner_exponent(angle) == pytest.approx(exponent, abs=2e-4)
    assert corner_exponent(181.0) < 0.02
    for no_inner_corner in (180.0, 90.0, 361.0):
        with pytest.raises(ValueError):
            corner_exponent(no_inner_corner)


def test_the_radius_does_not_depend_on_the_mesh_it_was_read_from() -> None:
    grows = 2.0 ** corner_exponent(270.0)
    coarse = radius_needed_mm(
        angle_deg=270.0, stress_mpa=100.0, element_size_mm=1.0, allowed_mpa=150.0
    )
    fine = radius_needed_mm(
        angle_deg=270.0,
        stress_mpa=100.0 * grows,
        element_size_mm=0.5,
        allowed_mpa=150.0,
    )
    assert fine == pytest.approx(coarse)


def test_more_stress_and_less_strength_need_a_larger_radius() -> None:
    def needed(stress: float, allowed: float) -> float:
        return radius_needed_mm(
            angle_deg=250.0,
            stress_mpa=stress,
            element_size_mm=0.5,
            allowed_mpa=allowed,
        )

    assert needed(0.0, 100.0) == 0.0
    assert needed(50.0, 100.0) < needed(60.0, 100.0) < needed(60.0, 90.0)
    with pytest.raises(ValueError):
        needed(50.0, 0.0)


def test_the_radius_fits_the_brackets_that_were_solved() -> None:
    """What ``scripts/verify_corner_radius.py`` found, asked again of the formula."""
    found = json.loads(MEASURED.read_text(encoding="utf-8"))
    shares = [
        radius_needed_mm(
            angle_deg=case["angle_deg"],
            stress_mpa=sharp["stress_mpa"],
            element_size_mm=sharp["element_size_mm"],
            allowed_mpa=row["stress_mpa"],
        )
        / row["radius_mm"]
        for case in found["cases"]
        for row in case["with_radius"]
        for sharp in case["sharp"]
    ]
    assert len(shares) == 80
    # Never too small, and less than twice as large as the radius has to be.
    assert 1.1 < min(shares)
    assert max(shares) < 1.9


def test_a_part_with_the_radius_it_was_told_to_have_passes(tmp_path: Path) -> None:
    pytest.importorskip("gmsh")
    import numpy as np

    from piginot.cad.importing_3d import import_cad_3d
    from scripts.verify_corner_radius import ARM_MM, bracket_step

    def check(radius_mm: float) -> dict[str, object]:
        step = tmp_path / f"{radius_mm:.3f}.step"
        bracket_step(step, 270.0, radius_mm)
        mesh = import_cad_3d(step, mesh_size_mm=4.0).mesh
        nodes = np.asarray(mesh.nodes)
        triangles = np.asarray(mesh.surface_triangles)
        ends = {
            axis: next(
                name
                for name, ids in mesh.semantic_face_tags.items()
                if np.allclose(nodes[triangles[list(ids)]][:, :, axis], ARM_MM)
            )
            for axis in (0, 2)
        }
        return run_part_check(
            mesh,
            dirichlet_bcs=(
                DirichletBC3D("held", (ends[2],), ("x", "y", "z"), (0.0, 0.0, 0.0)),
            ),
            traction_bcs=(TractionBC3D("load", (ends[0],), (0.0, 0.0, -100.0 / 48.0)),),
            youngs_modulus_mpa=210_000.0,
            poisson_ratio=0.3,
            requirement=PartRequirement(allowable_von_mises_mpa=300.0),
            finer=finer_from_step(step, mesh, mesh_size_mm=4.0),
            held_out=False,
        ).document

    sharp = check(0.0)
    assert sharp["verdict"] == "UNPROVEN"
    (corner,) = sharp["sharp_corners"]  # type: ignore[misc]
    needed = corner["radius_mm"]  # type: ignore[index]
    assert 0.2 < needed < 1.5
    rounded = check(needed)
    assert rounded["verdict"] == "PASS", rounded["reasons"]
    assert rounded["sharp_corners"] == []
