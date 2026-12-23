"""The surface inside a tetrahedral mesh on which a nodal field has a given value."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

_EDGES: Final = np.asarray(((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)))
# Both tables go around so that the first side is behind, in a cell of positive volume.
#: Where one corner is on a side of its own, the three edges that lead to it.
_AT_CORNER: Final = np.asarray(((0, 1, 2), (0, 4, 3), (1, 3, 5), (2, 5, 4)))
#: Where corner 0 and one more are on a side, the four edges between the sides, around.
_BETWEEN: Final = {1: (1, 2, 4, 3), 2: (2, 0, 3, 5), 3: (0, 1, 5, 4)}


@dataclass(frozen=True, slots=True, eq=False)
class LevelSurface:
    """Triangles whose corners lie on edges of the mesh, between two of its nodes."""

    triangles: IntArray  # (m, 3)
    #: The two nodes of the edge of each corner, and how far along the corner lies.
    nodes: IntArray  # (n, 2)
    share: FloatArray  # (n,)

    def at(self, field: FloatArray) -> FloatArray:
        """A nodal field at the corners. With the node positions: where they are."""
        low, high = field[self.nodes[:, 0]], field[self.nodes[:, 1]]
        share = self.share.reshape(-1, *(1,) * (field.ndim - 1))
        return np.asarray(low + share * (high - low))


def level_surface(cells: IntArray, values: FloatArray, level: float) -> LevelSurface:
    """The surface ``values == level``.

    The field is taken as linear in each tetrahedron. A curved element counts by its
    corners. Seen from where the values are smaller, triangles go around to the left.
    """
    corners = np.asarray(cells, dtype=np.int64)[:, :4]
    above = values[corners] > level
    count = above.sum(axis=1)

    def facing_down(rows: IntArray, up: NDArray[np.bool_]) -> IntArray:
        return np.where(up[:, None], rows, rows[:, ::-1])

    triangles: list[IntArray] = []  # as rows of (cell, edge of the cell)
    for alone in (1, 3):
        at = np.nonzero(count == alone)[0]
        if len(at):
            corner = np.argmax(above[at] == (alone == 1), axis=1)
            up = np.full(len(at), alone == 1)
            triangles.append(facing_down(6 * at[:, None] + _AT_CORNER[corner], up))
    at = np.nonzero(count == 2)[0]
    if len(at):
        partner = 1 + np.argmax(above[at, 1:] == above[at, :1], axis=1)
        for other, (a, b, c, d) in _BETWEEN.items():
            mine = at[partner == other]
            for corner in (np.asarray((a, b, c)), np.asarray((a, c, d))):
                rows = 6 * mine[:, None] + corner
                triangles.append(facing_down(rows, above[mine, 0]))
    if not triangles:
        empty = np.zeros((0, 3), dtype=np.int64)
        return LevelSurface(empty, empty[:, :2], np.zeros(0))
    used = np.concatenate(triangles)
    pairs = np.take_along_axis(
        corners[(used // 6).reshape(-1)], _EDGES[(used % 6).reshape(-1)], axis=1
    )
    pairs.sort(axis=1)
    edges, place = np.unique(
        pairs[:, 0] * len(values) + pairs[:, 1], return_inverse=True
    )
    low, high = edges // len(values), edges % len(values)
    share = (level - values[low]) / (values[high] - values[low])
    return LevelSurface(
        np.asarray(place.reshape(-1, 3), dtype=np.int64),
        np.stack([low, high], axis=1),
        np.asarray(share),
    )


def triangle_areas(points: FloatArray, triangles: IntArray) -> FloatArray:
    a, b, c = (points[triangles[:, k]] for k in range(3))
    return np.asarray(0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1))


def edge_turning(
    points: FloatArray, triangles: IntArray
) -> tuple[IntArray, FloatArray]:
    """By how much a surface turns around each of its inner edges.

    Returns the two points of every edge and its length times the angle (rad) between the
    two triangles there, positive where the surface is convex. The sum over the hull of a
    thin sheet is pi times the length of the edge of the sheet, however rough it is: what
    bends one way on one side of it bends the other way on the other.
    """
    corner = points[triangles]
    normal = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
    size = np.linalg.norm(normal, axis=1)
    normal = normal / np.where(size > 0.0, size, 1.0)[:, None]
    begin, end = triangles.reshape(-1), np.roll(triangles, -1, axis=1).reshape(-1)
    of = np.repeat(np.arange(len(triangles)), 3)
    key = np.minimum(begin, end) * len(points) + np.maximum(begin, end)
    order = np.argsort(key, kind="stable")
    pair = np.nonzero(key[order][1:] == key[order][:-1])[0]
    here, there = order[pair], order[pair + 1]
    along = points[end[here]] - points[begin[here]]
    length = np.linalg.norm(along, axis=1)
    one, other = normal[of[here]], normal[of[there]]
    across = np.sum(np.cross(one, other) * along, axis=1)
    angle = np.arctan2(
        across / np.where(length > 0.0, length, 1.0), np.sum(one * other, axis=1)
    )
    return np.stack([begin[here], end[here]], axis=1), np.asarray(length * angle)


__all__ = ("LevelSurface", "edge_turning", "level_surface", "triangle_areas")
