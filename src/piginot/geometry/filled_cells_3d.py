"""How much of each cell of a regular grid a closed skin fills.

A grid says what a part looks like without a mesh of its inside, and it says the same for
every way the skin is cut into triangles. So a network can read it from any file
(:mod:`piginot.operators.filled_cells_operator_3d`).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

#: Lines through a cell, in each of two directions.
_LINES: Final = 3
#: The lines are moved this far (mm) off round numbers, where edges of triangles often lie.
_OFF: Final = (1.234567e-4, 2.0987639e-4)


@dataclass(frozen=True, slots=True)
class CellGrid:
    """Cubes in rows along x, y and z."""

    corner_mm: tuple[float, float, float]
    cells: tuple[int, int, int]
    cell_mm: float

    def __post_init__(self) -> None:
        if min(self.cells) < 1 or not self.cell_mm > 0.0:
            raise ValueError("a grid needs cells with a size")

    @property
    def top_mm(self) -> FloatArray:
        """The corner across from :attr:`corner_mm`."""
        top = np.asarray(self.corner_mm) + self.cell_mm * np.asarray(self.cells)
        return np.asarray(top, dtype=np.float64)

    def middles(self, numbers: IntArray) -> FloatArray:
        """Places (n, 3) of cells, by their flat numbers."""
        at = np.stack(np.unravel_index(numbers, self.cells), axis=-1)
        return np.asarray(np.asarray(self.corner_mm) + self.cell_mm * (at + 0.5))

    def holds(self, points: FloatArray) -> bool:
        """All points are inside."""
        slack = 1.0e-6 * self.cell_mm
        return bool(
            np.all(points >= np.asarray(self.corner_mm) - slack)
            and np.all(points <= self.top_mm + slack)
        )

    def document(self) -> dict[str, Any]:
        return {
            "corner_mm": list(self.corner_mm),
            "cells": list(self.cells),
            "cell_mm": self.cell_mm,
        }

    @classmethod
    def from_document(cls, doc: Mapping[str, Any]) -> CellGrid:
        x, y, z = (float(v) for v in doc["corner_mm"])
        i, j, k = (int(v) for v in doc["cells"])
        return cls((x, y, z), (i, j, k), float(doc["cell_mm"]))


def filled_share(
    vertices: FloatArray, triangles: IntArray, grid: CellGrid
) -> tuple[FloatArray, float]:
    """The filled share of each cell, in [0, 1], and the share of lines that did not close.

    ``triangles``: of a closed skin, counted so that their normals point outwards. Lines
    along z enter the part where they meet a triangle that looks down and leave it at one
    that looks up. A line that does not come out again, at a gap in the skin, takes the
    values of the one next to it.
    """
    nx, ny, nz = grid.cells
    lines = (nx * _LINES, ny * _LINES)
    step = grid.cell_mm / _LINES
    corners = np.asarray(vertices, dtype=np.float64)[np.asarray(triangles)]
    # In steps between the lines, from the first one.
    x = (corners[:, :, 0] - grid.corner_mm[0] + _OFF[0]) / step - 0.5
    y = (corners[:, :, 1] - grid.corner_mm[1] + _OFF[1]) / step - 0.5
    twice = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (
        y[:, 1] - y[:, 0]
    )
    first_x = np.maximum(np.ceil(x.min(axis=1)), 0).astype(np.int64)
    first_y = np.maximum(np.ceil(y.min(axis=1)), 0).astype(np.int64)
    wide = np.minimum(np.floor(x.max(axis=1)), lines[0] - 1).astype(np.int64)
    deep = np.minimum(np.floor(y.max(axis=1)), lines[1] - 1).astype(np.int64)
    wide, deep = wide - first_x + 1, deep - first_y + 1
    met = np.flatnonzero((wide > 0) & (deep > 0) & (np.abs(twice) > 1.0e-14))
    count = (wide * deep)[met]
    of = np.repeat(met, count)
    number = np.arange(int(count.sum())) - np.repeat(np.cumsum(count) - count, count)
    i = first_x[of] + number % wide[of]
    j = first_y[of] + number // wide[of]
    # Where the line meets the plane of the triangle, by its corners.
    ax, ay = x[of, 0], y[of, 0]
    second = ((i - ax) * (y[of, 2] - ay) - (x[of, 2] - ax) * (j - ay)) / twice[of]
    third = ((x[of, 1] - ax) * (j - ay) - (i - ax) * (y[of, 1] - ay)) / twice[of]
    inside = (second >= 0.0) & (third >= 0.0) & (second + third <= 1.0)
    of, i, j = of[inside], i[inside], j[inside]
    second, third = second[inside], third[inside]
    z = corners[of, :, 2]
    height = z[:, 0] + second * (z[:, 1] - z[:, 0]) + third * (z[:, 2] - z[:, 0])
    height = np.clip((height - grid.corner_mm[2]) / grid.cell_mm, 0.0, nz - 1.0e-9)
    # Everything below a triangle that looks up is filled, less what is below one that
    # looks down.
    looks_up = np.sign(twice[of])
    line = i * lines[1] + j
    level = height.astype(np.int64)
    own: FloatArray = np.zeros((lines[0] * lines[1], nz))
    below: FloatArray = np.zeros((lines[0] * lines[1], nz + 1))
    np.add.at(own, (line, level), looks_up * (height - level))
    np.add.at(below, (line, level), looks_up)
    ends = np.cumsum(below[:, ::-1], axis=1)[:, ::-1]
    filled = own + ends[:, 1:]
    open_lines = np.abs(ends[:, 0]) > 0.5
    touched = np.any(below != 0.0, axis=1)
    if np.any(open_lines):
        from scipy.ndimage import distance_transform_edt  # type: ignore[import-untyped]

        nearest = distance_transform_edt(
            open_lines.reshape(lines), return_distances=False, return_indices=True
        )
        filled = filled.reshape(*lines, nz)[nearest[0], nearest[1]]
    share = np.clip(filled, 0.0, 1.0).reshape(nx, _LINES, ny, _LINES, nz)
    not_closed = float(open_lines.sum()) / max(int(touched.sum()), 1)
    return np.asarray(share.mean(axis=(1, 3)), dtype=np.float64), not_closed


def skin_of_cells(
    share: FloatArray, grid: CellGrid, values: FloatArray
) -> tuple[FloatArray, IntArray, FloatArray]:
    """A smooth skin around the filled cells, to look at: nodes (mm), triangles, values.

    ``values``: of each cell. A node takes the mean of the cells around it, by their filled
    share. The nodes lie between the cells, where half of a cell would be filled (surface
    nets), so a face is about as wide as a cell, whatever the triangles of the part were.
    """
    filled = np.pad(np.asarray(share, dtype=np.float64), 1)
    inside = filled > 0.5
    # A node lies between eight cells, and is named by the first of them.
    between = tuple(n - 1 for n in filled.shape)
    met = np.zeros(math.prod(between))
    at = np.zeros((math.prod(between), 3))
    quads: list[IntArray] = []
    for axis in range(3):
        step = np.eye(3, dtype=np.int64)[axis]
        cut = np.diff(inside, axis=axis)
        low = np.argwhere(cut)
        first, second = filled[tuple(low.T)], filled[tuple((low + step).T)]
        place = low + step * ((0.5 - first) / (second - first))[:, None]
        around = []
        for b, c in ((0, 0), (1, 0), (1, 1), (0, 1)):
            node = low - b * np.roll(step, 1) - c * np.roll(step, 2)
            around.append(np.ravel_multi_index(tuple(node.T), between))
            np.add.at(met, around[-1], 1.0)
            np.add.at(at, around[-1], place)
        quad = np.stack(around, axis=1)
        # Their normals point out of the part.
        quads.append(np.where((first > 0.5)[:, None], quad, quad[:, ::-1]))
    used, corner = np.unique(np.concatenate(quads), return_inverse=True)
    corner = corner.reshape(-1, 4)
    triangles = np.concatenate((corner[:, [0, 1, 2]], corner[:, [0, 2, 3]]))
    # The first cell of the padded grid lies before the corner.
    nodes = np.asarray(grid.corner_mm) + grid.cell_mm * (
        at[used] / met[used][:, None] - 0.5
    )
    known = np.pad(np.asarray(values, dtype=np.float64), 1)
    first_cell = np.stack(np.unravel_index(used, between), axis=1)
    total, weight = np.zeros(len(used)), np.zeros(len(used))
    for beside in np.ndindex(2, 2, 2):
        cell = tuple((first_cell + beside).T)
        total += filled[cell] * known[cell]
        weight += filled[cell]
    return nodes, triangles.astype(np.int64), total / weight


__all__ = ("CellGrid", "filled_share", "skin_of_cells")
