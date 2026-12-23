"""Where points lie in a tetrahedral mesh, to read a nodal field of it elsewhere."""

from __future__ import annotations

from typing import Final, Self

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree  # type: ignore[import-untyped]

from piginot.geometry.mesh3d import CanonicalMesh3D

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

#: The corners on either side of each middle node, in the order of a TET10 cell.
_MIDDLES: Final = np.asarray(((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)))
#: Cells whose middle is closest to a point. One of them nearly always holds it.
_CANDIDATES: Final = 24
#: A point this far outside a cell, in barycentric coordinates, still counts as inside.
_TOLERANCE: Final = 1.0e-9


class TetMeshInterpolator:
    """Locate points in a ``TET4``/``TET10`` mesh and interpolate nodal fields.

    Points are located with the straight-edge tetrahedra spanned by the four
    corner nodes. ``TET10`` fields are interpolated with the quadratic shape
    functions in the node order ``(v0, v1, v2, v3, e01, e12, e20, e03, e13, e23)``.
    """

    def __init__(self, mesh: CanonicalMesh3D) -> None:
        self._set_up(
            np.asarray(mesh.nodes, dtype=np.float64),
            np.asarray(mesh.cells, dtype=np.int64),
        )

    @classmethod
    def from_arrays(cls, nodes: FloatArray, cells: IntArray) -> Self:
        """For a mesh that is kept as its nodes and cells alone."""
        made = cls.__new__(cls)
        made._set_up(nodes, cells)
        return made

    def _set_up(self, nodes: FloatArray, cells: IntArray) -> None:
        if cells.shape[1] not in (4, 10):
            raise ValueError("only TET4 and TET10 meshes can be interpolated")
        self._cells = cells
        corners = nodes[cells[:, :4]]
        self._origin = corners[:, 0]
        self._inverse = np.linalg.inv(
            np.swapaxes(corners[:, 1:] - corners[:, :1], 1, 2)
        )
        self._centers = corners.mean(axis=1)
        #: No point of a cell is farther from its center than its corners are.
        self._reach = np.linalg.norm(corners - self._centers[:, None], axis=2).max(1)
        self._tree = cKDTree(self._centers)
        self.node_count = nodes.shape[0]

    def _best(self, points: FloatArray, near: IntArray) -> tuple[IntArray, FloatArray]:
        """Of the cells ``near (n, k)`` each point, the one it is deepest inside of."""
        inside = np.einsum(
            "ncij,ncj->nci",
            self._inverse[near],
            points[:, None, :] - self._origin[near],
        )
        shares = np.concatenate(
            (1.0 - inside.sum(axis=2, keepdims=True), inside), axis=2
        )
        best = np.argmax(shares.min(axis=2), axis=1)
        rows = np.arange(len(points))
        return near[rows, best], shares[rows, best]

    def nearest(self, points: FloatArray) -> tuple[IntArray, FloatArray]:
        """A cell and barycentric coordinates per point, inside the mesh or not.

        A point outside belongs to the cell it is least outside of, and its field is read
        as if that cell went on. So points of a finer surface just outside a coarser one
        get sensible values.
        """
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        count = min(_CANDIDATES, len(self._cells))
        _, near = self._tree.query(pts, k=count)
        return self._best(pts, np.asarray(near, dtype=np.int64).reshape(-1, count))

    def locate(self, points: FloatArray) -> tuple[IntArray, FloatArray]:
        """Containing cell and barycentric coordinates per point; ``-1`` when outside."""
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        found, bary = self.nearest(pts)
        for i in np.flatnonzero(bary.min(axis=1) < -_TOLERANCE):
            # Where the element size changes fast, the cell may not be among the nearest.
            away = np.linalg.norm(self._centers - pts[i], axis=1)
            around = np.flatnonzero(away <= (1.0 + _TOLERANCE) * self._reach)
            if not len(around):
                found[i], bary[i] = -1, 0.0
                continue
            cell, share = self._best(pts[i : i + 1], around[None])
            within = float(share.min()) >= -_TOLERANCE
            found[i] = cell[0] if within else -1
            bary[i] = share[0] if within else 0.0
        return found, bary

    def interpolate(
        self, nodal: FloatArray, cell_ids: IntArray, bary: FloatArray
    ) -> FloatArray:
        """Interpolate a nodal field ``(N, ...)`` at located points."""
        values = np.asarray(nodal, dtype=np.float64)
        if values.shape[0] != self.node_count:
            raise ValueError("nodal field length must match the mesh node count")
        weights = bary
        if self._cells.shape[1] == 10:
            a, b = bary[:, _MIDDLES[:, 0]], bary[:, _MIDDLES[:, 1]]
            weights = np.concatenate((bary * (2.0 * bary - 1.0), 4.0 * a * b), axis=1)
        return np.asarray(
            np.einsum("nk,nk...->n...", weights, values[self._cells[cell_ids]])
        )


__all__ = ("TetMeshInterpolator",)
