"""Surface of a level of a nodal field in a tetrahedral mesh."""

from __future__ import annotations

from itertools import product

import numpy as np
import pytest

from piginot.geometry.level_surface_3d import (
    edge_turning,
    level_surface,
    triangle_areas,
)
from piginot.geometry.mesh3d import make_brick_tet4_mesh

BOX = make_brick_tet4_mesh(2.0, 2.0, 2.0, nx=12, ny=12, nz=12)
NODES = np.asarray(BOX.nodes, dtype=np.float64)
CELLS = np.asarray(BOX.cells, dtype=np.int64)


def _normals(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    a, b, c = (points[triangles[:, k]] for k in range(3))
    return np.cross(b - a, c - a)


def test_a_flat_level_is_a_flat_cut_with_its_exact_area() -> None:
    surface = level_surface(CELLS, NODES[:, 2], 0.77)
    points = surface.at(NODES)
    np.testing.assert_allclose(points[:, 2], 0.77, atol=1.0e-14)
    assert triangle_areas(points, surface.triangles).sum() == pytest.approx(
        4.0, rel=1.0e-12
    )
    # A linear field is what it should be at each corner.
    np.testing.assert_allclose(
        surface.at(NODES @ np.asarray((1.0, 2.0, 0.0))),
        points @ np.asarray((1.0, 2.0, 0.0)),
        atol=1.0e-13,
    )


def test_a_closed_surface_faces_outwards_and_holds_its_volume() -> None:
    middle = np.asarray((1.0, 1.0, 1.0))
    inside = 0.7 - np.linalg.norm(NODES - middle, axis=1)
    surface = level_surface(CELLS, inside, 0.0)
    points, triangles = surface.at(NODES), surface.triangles
    outwards = _normals(points, triangles)
    assert np.all(np.sum(outwards * (points[triangles[:, 0]] - middle), axis=1) >= 0.0)
    # Every edge belongs to two triangles, which go along it in opposite directions.
    edges = triangles[:, (0, 1, 1, 2, 2, 0)].reshape(-1, 2)
    there = {tuple(e) for e in edges.tolist()}
    assert len(there) == len(edges)
    assert all((b, a) in there for a, b in there)
    volume = np.einsum("ij,ij->", points[triangles[:, 0]] - middle, outwards) / 6.0
    assert volume == pytest.approx(4.0 / 3.0 * np.pi * 0.7**3, rel=0.03)


@pytest.mark.parametrize("above", list(product((False, True), repeat=4)))
def test_one_cell_faces_the_smaller_values_in_every_case(
    above: tuple[bool, ...],
) -> None:
    corners = np.asarray([(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)], dtype=np.float64)
    values = np.where(above, 1.0, 0.0)
    surface = level_surface(np.asarray([[0, 1, 2, 3]]), values, 0.4)
    assert len(surface.triangles) == {0: 0, 1: 1, 2: 2, 3: 1, 4: 0}[sum(above)]
    if not len(surface.triangles):
        assert surface.at(corners).shape == (0, 3)
        return
    points = surface.at(corners)
    down = corners[~np.asarray(above)].mean(0) - corners[np.asarray(above)].mean(0)
    assert np.all(_normals(points, surface.triangles) @ down > 0.0)


def test_the_hull_of_a_sheet_turns_by_half_a_circle_along_the_edge_of_the_sheet() -> (
    None
):
    # Everything within 0.2 of a round sheet that is cut off at the face x = 0.
    radius, half = 1.0, 0.2
    away = NODES - np.asarray((0.0, 1.0, 1.0))
    beyond = np.maximum(np.hypot(away[:, 0], away[:, 1]) - radius + half, 0.0)
    surface = level_surface(CELLS, half - np.hypot(beyond, away[:, 2]), 0.0)
    edges, turned = edge_turning(surface.at(NODES), surface.triangles)
    assert edges.shape == (len(turned), 2)
    # Half a circle all along the edge of the sheet, and that edge itself is round: for
    # everything within h of a disc the integral of 1/r1 + 1/r2 is pi * edge + 8 pi h.
    exact = np.pi * np.pi * (radius - half) + 4.0 * np.pi * half
    assert np.sum(turned) == pytest.approx(exact, rel=0.04)
    # A flat cut does not turn.
    flat = level_surface(CELLS, NODES[:, 2], 0.77)
    _, none = edge_turning(flat.at(NODES), flat.triangles)
    np.testing.assert_allclose(none, 0.0, atol=1.0e-12)


def test_a_ball_turns_the_same_way_everywhere() -> None:
    inside = 0.7 - np.linalg.norm(NODES - 1.0, axis=1)
    surface = level_surface(CELLS, inside, 0.0)
    _, turned = edge_turning(surface.at(NODES), surface.triangles)
    # The mean curvature over a sphere: the integral of 1/r1 + 1/r2 is 8 pi r.
    assert np.sum(turned) == pytest.approx(8.0 * np.pi * 0.7, rel=0.02)
