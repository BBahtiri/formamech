"""Distance of points from a surface of facets that moves, and how it changes."""

from __future__ import annotations

import numpy as np
import pytest

from piginot.fem.surface_distance_3d import FacetedSurface, SurfaceDistance

SIDE = 5
UP = np.asarray((0.0, 0.0, -1.0))


def _hills(curved: bool, seed: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Nodes and facets of a bumpy square of 4 by 4 mm."""
    rng = np.random.default_rng(seed)
    x, y = np.meshgrid(np.arange(SIDE), np.arange(SIDE), indexing="ij")
    height = 0.35 * rng.random((SIDE, SIDE))
    nodes = [*np.stack((x, y, height), axis=-1).reshape(-1, 3).astype(float)]
    facets: list[tuple[int, ...]] = []
    for i in range(SIDE - 1):
        for j in range(SIDE - 1):
            a, b = i * SIDE + j, (i + 1) * SIDE + j
            facets += [(a, b, b + 1), (a, b + 1, a + 1)]
    if curved:
        middle: dict[tuple[int, int], int] = {}
        for k, corners in enumerate(facets):
            for u, v in zip(corners, (*corners[1:], corners[0]), strict=True):
                edge = (min(u, v), max(u, v))
                if edge not in middle:
                    middle[edge] = len(nodes)
                    bump = np.asarray((0.0, 0.0, 0.12 * rng.normal()))
                    nodes.append(0.5 * (nodes[u] + nodes[v]) + bump)
                facets[k] = (*facets[k], middle[edge])
    return np.asarray(nodes), np.asarray(facets, dtype=np.int64)


def _facing(points: np.ndarray) -> np.ndarray:
    return np.broadcast_to(UP, points.shape).copy()


def test_distance_from_a_flat_square_is_the_height() -> None:
    nodes, facets = _hills(False)
    nodes[:, 2] = 2.0
    rng = np.random.default_rng(0)
    points = np.column_stack(
        (rng.uniform(0.1, 3.9, (50, 2)), rng.uniform(1.8, 2.4, 50))
    )
    found = FacetedSurface(facets).distance(nodes, points, _facing(points))
    np.testing.assert_array_equal(found.points, np.arange(50))
    np.testing.assert_allclose(found.distance_mm, points[:, 2] - 2.0, atol=1.0e-12)
    np.testing.assert_allclose(
        found.normal, np.tile([0.0, 0.0, 1.0], (50, 1)), atol=1e-12
    )
    foot = np.einsum("na,nai->ni", found.shares, nodes[facets[found.facets]])
    np.testing.assert_allclose(foot[:, :2], points[:, :2], atol=1.0e-9)


@pytest.mark.parametrize("curved", [False, True], ids=["flat", "curved"])
def test_slope_and_second_derivative_of_the_distance(curved: bool) -> None:
    """Against differences, for the point and for every node of its facet."""
    nodes, facets = _hills(curved)
    surface = FacetedSurface(facets)
    size = facets.shape[1]
    rng = np.random.default_rng(2)
    points = np.column_stack(
        (rng.uniform(0.0, 4.0, (120, 2)), rng.uniform(-0.2, 0.6, 120))
    )
    here = surface.distance(nodes, points, _facing(points))
    ones = np.ones(len(here.points))
    second = here.second_derivatives(ones[:, None], ones)

    def slope(d: SurfaceDistance, row: int) -> np.ndarray:
        return np.concatenate(
            (d.normal[row][None], -d.shares[row][:, None] * d.normal[row][None])
        )

    h, checked = 1.0e-6, 0
    worst = np.zeros(2)
    for row in range(0, len(here.points), 7):
        point, facet = int(here.points[row]), int(here.facets[row])
        way = rng.standard_normal((size + 1, 3))
        ends = []
        for sign in (1.0, -1.0):
            moved, at = nodes.copy(), points.copy()
            at[point] += sign * h * way[0]
            moved[facets[facet]] += sign * h * way[1:]
            ends.append(surface.distance(moved, at, _facing(points)))
        rows = [int(np.flatnonzero(e.points == point)[0]) for e in ends]
        if any(e.facets[r] != facet for e, r in zip(ends, rows, strict=True)):
            continue  # The nearest facet has changed in between.
        checked += 1
        plus, minus = (e.distance_mm[r] for e, r in zip(ends, rows, strict=True))
        expected = float(np.sum(slope(here, row) * way))
        worst[0] = max(worst[0], abs((plus - minus) / (2.0 * h) - expected))
        change = (slope(ends[0], rows[0]) - slope(ends[1], rows[1])) / (2.0 * h)
        predicted = np.einsum("abij,bj->ai", second[row], way)
        off = np.max(np.abs(change - predicted)) / (1.0 + np.max(np.abs(change)))
        worst[1] = max(worst[1], float(off))
    assert checked >= 10
    assert worst[0] < 1.0e-8
    assert worst[1] < 1.0e-6


def test_distance_has_no_jumps_between_flat_facets() -> None:
    nodes, facets = _hills(False)
    path = np.linspace([0.1, 0.2, 0.55], [3.9, 3.7, 0.55], 4001)
    found = FacetedSurface(facets).distance(nodes, path, _facing(path))
    assert len(found.points) == len(path)
    step = float(np.linalg.norm(path[1] - path[0]))
    assert np.max(np.abs(np.diff(found.distance_mm))) <= 1.01 * step
