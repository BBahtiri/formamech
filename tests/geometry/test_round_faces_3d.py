"""Round faces from flat facets, and that they stay round when they are refined."""

from __future__ import annotations

import numpy as np
import pytest

from piginot.fem.surface_facets_3d import SurfaceFacets3D
from piginot.geometry.mesh3d import (
    CanonicalMesh3D,
    elevate_to_tet10,
    make_brick_tet4_mesh,
)
from piginot.geometry.refinement_3d import longest_edges, refine_tetrahedra
from piginot.geometry.round_faces_3d import with_round_faces
from tests.geometry.shapes_3d import ball, dome, moved, pin


def _surface(mesh: CanonicalMesh3D, *faces: str) -> np.ndarray:
    facets = SurfaceFacets3D.on_faces(mesh, faces or list(mesh.semantic_face_tags))
    return np.asarray(mesh.nodes)[np.unique(facets.nodes)]


def _off_ball(mesh: CanonicalMesh3D, radius: float) -> np.ndarray:
    return np.abs(np.linalg.norm(_surface(mesh), axis=1) - radius)


def test_ball_is_round_again() -> None:
    coarse = ball(10.0, 8)
    flat = elevate_to_tet10(coarse)
    round_ = with_round_faces(flat)
    # The corners of the mesh stay where they are.
    np.testing.assert_array_equal(
        np.asarray(round_.nodes)[: len(coarse.nodes)], np.asarray(coarse.nodes)
    )
    before, after = _off_ball(flat, 10.0), _off_ball(round_, 10.0)
    assert np.median(before[before > 1.0e-9]) > 0.04
    assert np.median(after) < 0.0005
    # Where the bend would fold an element it is taken back in part, never made worse.
    assert np.max(after) < 0.3 * np.max(before)
    volume = 4.0 / 3.0 * np.pi * 10.0**3
    assert _volume(round_) == pytest.approx(volume, rel=0.003)
    assert _volume(flat) < 0.985 * volume


def _volume(mesh: CanonicalMesh3D) -> float:
    from piginot.fem.backend_3d import TorchFemBackend3D

    return float(np.sum(TorchFemBackend3D()._element_geometry(mesh)[2]))


def test_pin_keeps_its_flat_ends_and_its_edges() -> None:
    flat = elevate_to_tet10(pin(10.0, 12.0, 8))
    round_ = with_round_faces(flat)
    ends = _surface(round_, "z_max")
    np.testing.assert_allclose(ends[:, 2], 12.0, atol=1.0e-12)
    # The rim belongs to the round side and to the flat end.
    rim = np.linalg.norm(ends[:, :2], axis=1)
    rim = rim[rim > 9.9]
    assert np.max(np.abs(rim - 10.0)) < 0.013 and np.median(np.abs(rim - 10.0)) < 1.0e-3
    side = np.linalg.norm(
        _surface(round_, "x_min", "x_max", "y_min", "y_max")[:, :2], axis=1
    )
    assert np.max(np.abs(side - 10.0)) < 0.013


def test_size_and_place_do_not_matter() -> None:
    def shown(scale: float, shift: float) -> np.ndarray:
        part = moved(dome(12.0, 10.0, 6.0, 5), lambda p: scale * p + shift)
        nodes = with_round_faces(elevate_to_tet10(part)).nodes
        return (np.asarray(nodes) - shift) / scale

    np.testing.assert_allclose(shown(1000.0, -7.0), shown(1.0, 0.0), atol=1.0e-9)


def test_flat_part_is_returned_as_it_is() -> None:
    brick = elevate_to_tet10(make_brick_tet4_mesh(10.0, 6.0, 4.0, 3, 2, 2))
    assert with_round_faces(brick) is brick
    with pytest.raises(ValueError, match="TET10"):
        with_round_faces(ball(1.0, 2))


def test_refined_ball_stays_round() -> None:
    round_ = with_round_faces(elevate_to_tet10(ball(10.0, 8)))

    def wanted(points: np.ndarray) -> np.ndarray:
        return 0.3 + 0.8 * np.linalg.norm(points - [0.0, 0.0, 10.0], axis=1)

    fine = refine_tetrahedra(round_, wanted, max_nodes=60_000)
    centers, lengths = longest_edges(fine)
    assert np.all(lengths <= wanted(centers))
    top = _surface(fine)
    top = top[np.linalg.norm(top - [0.0, 0.0, 10.0], axis=1) < 2.0]
    assert len(top) > 100
    # A facet of 2.4 mm would lie 0.07 mm below.
    assert np.max(np.abs(np.linalg.norm(top, axis=1) - 10.0)) < 0.0015
    # The parent elements are filled as they were.
    assert _volume(fine) == pytest.approx(_volume(round_), rel=1.0e-9)
