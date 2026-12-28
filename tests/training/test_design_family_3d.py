"""Lessons and tests for a judge of designs, from the solvers."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from piginot.cad.skin_3d import Skin3D
from piginot.contracts import Unit
from piginot.fem.interface_stiffness_3d import elastic_stress_3d
from piginot.geometry.mesh3d import CanonicalMesh3D, CellType3D, elevate_to_tet10
from piginot.serving.design_judge_3d import DesignFamily, clear, likely_breaks
from piginot.training.design_family_3d import (
    break_design,
    crack_length_mm,
    elastic_lesson,
    faces_at_holes,
    family_around,
    held_and_loaded,
    holes_of,
)
from tests.serving.links import APART, FAMILY, FORCE, HOLE, link_mesh, link_skin

WAIST, AT = 3.0, 24.0
ONE_LOAD = dataclasses.replace(FAMILY, loads=FAMILY.loads[:1])
STRENGTH = FAMILY.law.tensile_strength_mpa


def _family(mesh: CanonicalMesh3D, **given: float) -> DesignFamily:
    skin = Skin3D.of_mesh(mesh)
    held, loaded = (
        {k: np.asarray(mesh.semantic_face_tags[k])} for k in ("held", "pulled")
    )
    holes = holes_of(skin, held, loaded)
    return family_around(
        "links", holes, (FORCE, 0.0, 0.0), FAMILY.law, skin.vertices, **given
    )


def test_the_stress_of_an_even_stretch_is_exact() -> None:
    corners = ((0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (0.0, 3.0, 0.0), (0.0, 0.0, 4.0))
    mesh = CanonicalMesh3D(
        nodes=corners,
        cells=((0, 1, 2, 3),),
        cell_type=CellType3D.TET4,
        surface_triangles=((0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)),
        semantic_face_tags={"all": (0, 1, 2, 3)},
        unit=Unit.MM,
    )
    for m in (mesh, elevate_to_tet10(mesh)):
        # A bar pulled along x, which gets thinner by Poisson's ratio.
        moved = np.asarray(m.nodes) * (1.0e-3, -0.3e-3, -0.3e-3)
        points, volumes, stress = elastic_stress_3d(m, moved, 1000.0, 0.3)
        assert volumes.sum() == pytest.approx(4.0)
        assert volumes @ points / 4.0 == pytest.approx((0.5, 0.75, 1.0))
        expected = np.diag((1.0, 0.0, 0.0))
        assert np.abs(stress - expected).max() < 1.0e-12


def test_a_family_is_read_from_one_part() -> None:
    family = _family(link_mesh(WAIST, AT, layers=1))
    held, pulled = family.holes
    assert (held.loaded, pulled.loaded) == (False, True)
    assert held.radius_mm == pytest.approx(HOLE)
    assert np.abs(held.axis) == pytest.approx((0.0, 0.0, 1.0))
    assert pulled.through_mm[:2] == pytest.approx((APART, 0.0), abs=1e-9)
    assert family.intact_within_mm == pytest.approx(HOLE)
    # E G / f^2 is 3.34 mm for this iron.
    assert family.ball_mm == pytest.approx(0.6 * 3.344, rel=1e-3)
    assert all(n % 2 == 0 for n in family.grid.cells)
    assert family.grid.holds(link_skin(5.0, 20.0).vertices)
    # The judge reads another design of the family with it.
    assert family.read(link_skin(5.0, 20.0)).share.max() == 1.0


def test_a_hole_cut_into_faces_is_one_hole() -> None:
    mesh = link_mesh(WAIST, AT, layers=1)
    skin = Skin3D.of_mesh(mesh)
    wall = np.asarray(mesh.semantic_face_tags["held"])
    left = skin.middles[wall][:, 0] < 0.0
    pulled = {"pulled": np.asarray(mesh.semantic_face_tags["pulled"])}
    holes = holes_of(skin, {"a": wall[left], "b": wall[~left]}, pulled)
    assert [h.name for h in holes] == ["a", "pulled"]


def test_a_part_held_at_a_flat_face_makes_no_family() -> None:
    mesh = link_mesh(WAIST, AT, layers=1)
    skin = Skin3D.of_mesh(mesh)
    end = np.flatnonzero(skin.normals[:, 0] < -0.99)
    pulled = {"pulled": np.asarray(mesh.semantic_face_tags["pulled"])}
    with pytest.raises(ValueError, match="held at end, which is no round hole"):
        holes_of(skin, {"end": end}, pulled)


def test_cells_that_are_too_small_are_refused() -> None:
    with pytest.raises(ValueError, match="too many for designs of this size"):
        _family(link_mesh(WAIST, AT, layers=1), cell_mm=0.1)


def test_the_load_adds_up_on_the_walls() -> None:
    mesh = link_mesh(WAIST, AT, layers=2)
    assert faces_at_holes(FAMILY, mesh) == {"held": ("held",), "pulled": ("pulled",)}
    supports, loads = held_and_loaded(FAMILY, mesh)
    assert supports[0].face_tags == ("held",)
    wall = np.asarray(mesh.semantic_face_tags["pulled"])
    area = Skin3D.of_mesh(mesh).areas[wall].sum()
    assert area * np.asarray(loads[0].traction_mpa) == pytest.approx((FORCE, 0, 0))


def test_a_lesson_has_the_stress_of_the_waist() -> None:
    mesh = elevate_to_tet10(link_mesh(WAIST, AT, layers=2))
    design = ONE_LOAD.read(link_skin(WAIST, AT))
    lesson = elastic_lesson(ONE_LOAD, "one", design, mesh)
    stress = lesson.stress[0].astype(np.float64)
    assert lesson.stress.shape == (1, len(design.cells))
    top = stress[clear(ONE_LOAD, design)].max()
    nominal = FORCE / (2.0 * WAIST * 8.0) / STRENGTH
    # The ball reaches into the thicker metal beside the waist.
    assert 0.85 * nominal < top < 1.15 * nominal
    place = likely_breaks(ONE_LOAD, design, stress)[0].at_mm
    assert abs(place[0] - AT) < 4.0
    # Behind the holes, the metal is pressed.
    assert stress.min() < 0.0
    with pytest.raises(ValueError, match="one load"):
        elastic_lesson(FAMILY, "two", design, mesh)


def test_a_design_is_broken_where_it_was_expected() -> None:
    mesh = link_mesh(WAIST, AT, layers=2)
    assert crack_length_mm(FAMILY.law) == pytest.approx(2.838, rel=1e-3)
    broken = break_design(
        ONE_LOAD, "one", mesh, max_nodes=12_000, starts_near_mm=[(AT, 3.0, 4.0)]
    )
    assert broken is not None
    nominal = STRENGTH * 2.0 * WAIST * 8.0 / FORCE
    assert nominal < broken.load_factor < 1.2 * nominal
    assert abs(broken.at_mm[0] - AT) < 3.0


def test_a_design_that_is_not_broken_says_why() -> None:
    from piginot.training.design_family_3d import NotBrokenError

    mesh = link_mesh(WAIST, AT, layers=2)
    places = [(AT, 3.0, 4.0)]
    with pytest.raises(NotBrokenError, match="nodes were not enough"):
        break_design(ONE_LOAD, "one", mesh, max_nodes=3000, starts_near_mm=places)
    # Out of time before the first step.
    late = break_design(
        ONE_LOAD, "one", mesh, max_nodes=3000, starts_near_mm=places, stop_at=0.0
    )
    assert late is None
