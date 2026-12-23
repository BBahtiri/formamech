"""Smaller elements where they are wanted, on a mesh that stays sound."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from piginot.geometry.mesh3d import (
    CanonicalMesh3D,
    CellType3D,
    make_brick_hex8_mesh,
    make_brick_tet4_mesh,
    make_brick_tet10_mesh,
)
from piginot.geometry.refinement_3d import (
    carry_over,
    longest_edges,
    refine_tetrahedra,
    refine_with_parents,
)

SPOT = np.array([31.0, 29.0, 60.0])
PAIRS = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))


def _wanted(points: np.ndarray) -> np.ndarray:
    """Elements of 2 mm at a spot on the top face, growing away from it."""
    return np.maximum(2.0, np.linalg.norm(points - SPOT, axis=1))


def _corners(mesh: CanonicalMesh3D) -> np.ndarray:
    return np.asarray(mesh.nodes)[np.asarray(mesh.cells)[:, :4]]


def _volumes(mesh: CanonicalMesh3D) -> np.ndarray:
    p = _corners(mesh)
    return np.asarray(np.linalg.det(p[:, 1:] - p[:, :1]) / 6.0)


def _worst_shape(mesh: CanonicalMesh3D) -> float:
    """1 for a regular tetrahedron, 0 for a flat one."""
    p = _corners(mesh)
    edges = np.stack([p[:, a] - p[:, b] for a, b in PAIRS], axis=1)
    size = np.sqrt(np.mean(np.sum(edges**2, axis=-1), axis=1))
    return float(np.min(6.0 * np.sqrt(2.0) * _volumes(mesh) / size**3))


@pytest.mark.parametrize("make", [make_brick_tet4_mesh, make_brick_tet10_mesh])
def test_refined_mesh_is_sound(make: Callable[..., CanonicalMesh3D]) -> None:
    mesh = make(60.0, 60.0, 60.0, 4, 4, 4)
    fine = refine_tetrahedra(mesh, _wanted)
    assert fine.cell_type is mesh.cell_type
    assert len(fine.cells) > 3 * len(mesh.cells)

    centers, lengths = longest_edges(fine)
    assert np.all(lengths <= _wanted(centers) + 1.0e-9)
    # Nothing was cut far from the spot that did not have to be.
    assert np.max(lengths) > 20.0

    volumes = _volumes(fine)
    assert np.min(volumes) > 0.0
    assert np.sum(volumes) == pytest.approx(60.0**3, rel=1.0e-12)
    assert _worst_shape(fine) > 0.5 * _worst_shape(mesh)

    # Every face has two elements, or one and lies on the surface: no gap, no overlap.
    c = np.asarray(fine.cells)[:, :4]
    faces = np.sort(
        np.concatenate(
            [c[:, [0, 1, 2]], c[:, [0, 1, 3]], c[:, [0, 2, 3]], c[:, [1, 2, 3]]]
        ),
        axis=1,
    )
    unique, count = np.unique(faces, axis=0, return_counts=True)
    assert np.max(count) == 2
    surface = np.sort(np.asarray(fine.surface_triangles)[:, :3], axis=1)
    np.testing.assert_array_equal(unique[count == 1], np.unique(surface, axis=0))
    assert len(np.unique(np.asarray(fine.cells))) == len(fine.nodes)


@pytest.mark.parametrize("make", [make_brick_tet4_mesh, make_brick_tet10_mesh])
def test_nodes_and_faces_of_the_part_are_kept(
    make: Callable[..., CanonicalMesh3D],
) -> None:
    mesh = make(60.0, 60.0, 60.0, 3, 3, 3)
    fine = refine_tetrahedra(mesh, _wanted)
    # The first nodes are the old ones, so a field on the finer mesh fits the part.
    np.testing.assert_array_equal(
        np.asarray(fine.nodes)[: len(mesh.nodes)], np.asarray(mesh.nodes)
    )
    _, normals, areas = fine.surface_geometry()
    assert set(fine.semantic_face_tags) == set(mesh.semantic_face_tags)
    for tag, facets in fine.semantic_face_tags.items():
        assert sum(areas[i] for i in facets) == pytest.approx(60.0**2)
        first = normals[facets[0]]
        assert all(np.dot(normals[i], first) > 1.0 - 1.0e-9 for i in facets), tag


def test_node_limit_stops_the_refinement() -> None:
    mesh = make_brick_tet10_mesh(60.0, 60.0, 60.0, 4, 4, 4)
    limited = refine_tetrahedra(mesh, _wanted, max_nodes=3_000)
    assert len(limited.nodes) <= 3_000
    centers, lengths = longest_edges(limited)
    assert np.any(lengths > _wanted(centers))
    assert np.sum(_volumes(limited)) == pytest.approx(60.0**3, rel=1.0e-12)


def test_mesh_that_is_fine_enough_is_returned_as_it_is() -> None:
    mesh = make_brick_tet4_mesh(10.0, 10.0, 10.0, 2, 2, 2)
    assert refine_tetrahedra(mesh, lambda p: np.full(len(p), 100.0)) is mesh


def test_only_tetrahedra() -> None:
    mesh = make_brick_hex8_mesh(10.0, 10.0, 10.0)
    assert mesh.cell_type is CellType3D.HEX8
    with pytest.raises(ValueError, match="tetrahedr"):
        refine_tetrahedra(mesh, _wanted)


def test_fields_are_carried_to_a_finer_mesh_as_they_are() -> None:
    mesh = make_brick_tet4_mesh(60.0, 60.0, 60.0, 4, 4, 4)
    fine, parents = refine_with_parents(mesh, _wanted)
    assert len(fine.nodes) == len(mesh.nodes) + len(parents)
    nodes = carry_over(np.asarray(mesh.nodes), parents)
    np.testing.assert_allclose(nodes, np.asarray(fine.nodes), atol=1.0e-12)
    # New nodes of new edges are counted after those they lie between.
    assert np.all(parents.max(axis=1) < len(mesh.nodes) + np.arange(len(parents)))
    again, more = refine_with_parents(fine, lambda at: 0.6 * _wanted(at))
    assert again.metadata["refined_from"] == mesh.mesh_id
    both = np.concatenate((parents, more))
    np.testing.assert_allclose(
        carry_over(np.asarray(mesh.nodes)[:, 0], both), np.asarray(again.nodes)[:, 0]
    )
    with pytest.raises(ValueError, match="half way"):
        refine_with_parents(make_brick_tet10_mesh(2.0, 2.0, 2.0), _wanted)
