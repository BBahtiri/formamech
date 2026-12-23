"""Reading a nodal field of one mesh at the points of another."""

from __future__ import annotations

import numpy as np
import pytest

from piginot.geometry.mesh3d import (
    CanonicalMesh3D,
    make_brick_tet4_mesh,
    make_brick_tet10_mesh,
)
from piginot.geometry.point_location_3d import TetMeshInterpolator


def _read(mesh: CanonicalMesh3D, field: np.ndarray, points: np.ndarray) -> np.ndarray:
    reader = TetMeshInterpolator(mesh)
    return reader.interpolate(field, *reader.nearest(points))


def _points(count: int = 200) -> np.ndarray:
    return np.random.default_rng(0).random((count, 3)) * (4.0, 2.0, 1.0)


def test_a_linear_field_is_read_exactly_from_four_node_cells() -> None:
    mesh = make_brick_tet4_mesh(4.0, 2.0, 1.0, 5, 3, 2)
    slope = np.array([[1.0, -2.0], [0.5, 3.0], [4.0, 0.0]])
    points = _points()
    read = _read(mesh, np.asarray(mesh.nodes) @ slope + 1.0, points)
    np.testing.assert_allclose(read, points @ slope + 1.0, atol=1.0e-12)


def test_a_quadratic_field_is_read_exactly_from_ten_node_cells() -> None:
    mesh = make_brick_tet10_mesh(4.0, 2.0, 1.0, 3, 2, 1)

    def field(p: np.ndarray) -> np.ndarray:
        x, y, z = p.T
        return np.stack((x * x - y * z, 2.0 * y * y + x, z * z - x * y), axis=1)

    points = _points()
    read = _read(mesh, field(np.asarray(mesh.nodes)), points)
    np.testing.assert_allclose(read, field(points), atol=1.0e-12)


def test_points_just_outside_carry_the_field_on() -> None:
    mesh = make_brick_tet4_mesh(4.0, 2.0, 1.0, 4, 2, 1)
    outside = np.array([[4.02, 1.0, 0.5], [2.0, -0.01, 0.3], [1.0, 1.0, 1.03]])
    np.testing.assert_allclose(
        _read(mesh, np.asarray(mesh.nodes), outside), outside, atol=1.0e-12
    )
    # Asked which cell holds them, the answer is none.
    cells, _ = TetMeshInterpolator(mesh).locate(outside)
    assert cells.tolist() == [-1, -1, -1]


def test_every_point_inside_is_found_where_the_element_size_changes_fast() -> None:
    # Slabs a hundred times thinner than they are wide: the nearest middles are not
    # those of the cell that holds the point.
    mesh = make_brick_tet4_mesh(4.0, 2.0, 1.0, 1, 1, 100)
    points = _points(50)
    reader = TetMeshInterpolator.from_arrays(
        np.asarray(mesh.nodes), np.asarray(mesh.cells, dtype=np.int64)
    )
    cells, shares = reader.locate(points)
    assert np.all(cells >= 0) and np.all(shares > -1.0e-9)
    np.testing.assert_allclose(
        reader.interpolate(np.asarray(mesh.nodes), cells, shares), points, atol=1.0e-12
    )


def test_points_far_from_the_part_are_in_no_cell() -> None:
    mesh = make_brick_tet4_mesh(4.0, 2.0, 1.0, 1, 1, 30)
    points = np.concatenate((_points(20), _points(20) + (0.0, 0.0, 5.0)))
    cells, shares = TetMeshInterpolator(mesh).locate(points)
    assert np.all(cells[:20] >= 0) and np.all(cells[20:] == -1)
    np.testing.assert_allclose(shares[20:], 0.0)


def test_a_field_of_another_mesh_is_refused() -> None:
    reader = TetMeshInterpolator(make_brick_tet4_mesh(1.0, 1.0, 1.0, 1, 1, 1))
    with pytest.raises(ValueError, match="node count"):
        reader.interpolate(np.ones((3, 3)), *reader.nearest(np.full((1, 3), 0.5)))
