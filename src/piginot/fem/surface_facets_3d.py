"""Boundary facets of a tetrahedral mesh, with the shape functions to integrate on them.

Loads that depend on where the surface is (pressure that follows it, a tool pressed into
it) are integrals over the facets of named faces. :class:`SurfaceFacets3D` holds the
facets once, so that the integrals of every Newton iteration are array operations.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import coo_matrix, csr_matrix  # type: ignore[import-untyped]

from piginot.fem.backend_3d import _build_edge_midside_map
from piginot.geometry.mesh3d import CanonicalMesh3D, CellType3D

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


def triangle_quadrature(is_p2: bool) -> tuple[FloatArray, FloatArray]:
    """Positive-weight symmetric Dunavant rule on the reference triangle."""
    if not is_p2:
        # 3-point degree-2 rule (exact for quadratic integrand N_a * (g1 x g2))
        pts = np.array(
            [[1.0 / 6.0, 1.0 / 6.0], [2.0 / 3.0, 1.0 / 6.0], [1.0 / 6.0, 2.0 / 3.0]],
            dtype=np.float64,
        )
        wts: FloatArray = np.full(3, 1.0 / 6.0, dtype=np.float64)
        return pts, wts
    # 6-point degree-4 symmetric Dunavant rule (exact for P2 follower tangent)
    a1, b1 = 0.445948490915965, 0.108103018168070
    a2, b2 = 0.091576213509771, 0.816847572980459
    w1, w2 = 0.111690794839005, 0.054975871827661
    pts = np.array(
        [[a1, a1], [b1, a1], [a1, b1], [a2, a2], [b2, a2], [a2, b2]],
        dtype=np.float64,
    )
    wts = np.array([w1, w1, w1, w2, w2, w2], dtype=np.float64)
    return pts, wts


def triangle_shape_and_grads(
    is_p2: bool, xi_eta: FloatArray
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return ``(N (Q, n_loc), dN_dxi (Q, n_loc), dN_deta (Q, n_loc))``."""
    q = int(xi_eta.shape[0])
    xi = xi_eta[:, 0]
    eta = xi_eta[:, 1]
    l0 = 1.0 - xi - eta
    l1 = xi
    l2 = eta
    if not is_p2:
        n_val = np.stack((l0, l1, l2), axis=1)
        dn_dxi = np.broadcast_to(
            np.array([-1.0, 1.0, 0.0], dtype=np.float64)[None, :], (q, 3)
        ).copy()
        dn_deta = np.broadcast_to(
            np.array([-1.0, 0.0, 1.0], dtype=np.float64)[None, :], (q, 3)
        ).copy()
        return n_val, dn_dxi, dn_deta

    # 6-node P2 triangle: (v0, v1, v2, e01, e12, e20)
    n_val = np.stack(
        (
            l0 * (2.0 * l0 - 1.0),
            l1 * (2.0 * l1 - 1.0),
            l2 * (2.0 * l2 - 1.0),
            4.0 * l0 * l1,
            4.0 * l1 * l2,
            4.0 * l2 * l0,
        ),
        axis=1,
    )
    dn_dxi = np.stack(
        (
            -(4.0 * l0 - 1.0),
            4.0 * l1 - 1.0,
            np.zeros(q, dtype=np.float64),
            4.0 * (l0 - l1),
            4.0 * l2,
            -4.0 * l2,
        ),
        axis=1,
    )
    dn_deta = np.stack(
        (
            -(4.0 * l0 - 1.0),
            np.zeros(q, dtype=np.float64),
            4.0 * l2 - 1.0,
            -4.0 * l1,
            4.0 * l1,
            4.0 * (l0 - l2),
        ),
        axis=1,
    )
    return n_val, dn_dxi, dn_deta


@dataclass(frozen=True, slots=True, eq=False)
class SurfaceFacets3D:
    """Facets of named faces: corners first, then the midside nodes of a TET10 mesh."""

    nodes: IntArray  # (F, 3) or (F, 6)
    n_mesh_nodes: int
    points: FloatArray  # (Q, 2) in the reference triangle
    weights: FloatArray  # (Q,)
    shape: FloatArray  # (Q, n_loc)
    d_xi: FloatArray  # (Q, n_loc)
    d_eta: FloatArray  # (Q, n_loc)

    @classmethod
    def on_faces(
        cls, mesh: CanonicalMesh3D, face_tags: Sequence[str]
    ) -> SurfaceFacets3D:
        edge_map = _build_edge_midside_map(mesh)
        is_p2 = mesh.cell_type is CellType3D.TET10 and bool(edge_map)
        facets: list[tuple[int, ...]] = []
        seen: set[int] = set()
        for tag in face_tags:
            if tag not in mesh.semantic_face_tags:
                raise ValueError(f"the mesh has no face {tag!r}")
            for tid in mesh.semantic_face_tags[tag]:
                if tid in seen:
                    continue
                seen.add(tid)
                a, b, c = mesh.surface_triangles[tid]
                corners: tuple[int, ...] = (a, b, c)
                if is_p2:
                    corners += tuple(
                        edge_map[(u, v) if u < v else (v, u)]
                        for u, v in ((a, b), (b, c), (c, a))
                    )
                facets.append(corners)
        points, weights = triangle_quadrature(is_p2)
        shape, d_xi, d_eta = triangle_shape_and_grads(is_p2, points)
        return cls(
            nodes=np.asarray(facets, dtype=np.int64).reshape(-1, shape.shape[1]),
            n_mesh_nodes=len(mesh.nodes),
            points=points,
            weights=weights,
            shape=shape,
            d_xi=d_xi,
            d_eta=d_eta,
        )

    @property
    def is_p2(self) -> bool:
        return self.nodes.shape[1] == 6

    def tangents(self, positions: FloatArray) -> tuple[FloatArray, FloatArray]:
        """``dx/dxi`` and ``dx/deta`` at the quadrature points, ``(F, Q, 3)`` each."""
        at = positions[self.nodes]
        return (
            np.einsum("qa,fai->fqi", self.d_xi, at),
            np.einsum("qa,fai->fqi", self.d_eta, at),
        )

    def area_weights(self, positions: FloatArray) -> FloatArray:
        """Area that each quadrature point stands for, ``(F, Q)``."""
        g1, g2 = self.tangents(positions)
        area = np.linalg.norm(np.cross(g1, g2), axis=-1)
        return np.asarray(area * self.weights, dtype=np.float64)

    def interpolate(self, nodal: FloatArray) -> FloatArray:
        """Nodal values at the quadrature points, ``(F, Q, ...)``."""
        return np.asarray(
            np.einsum("qa,fa...->fq...", self.shape, nodal[self.nodes]),
            dtype=np.float64,
        )

    def add_forces(
        self, per_facet: FloatArray, which: IntArray | None = None
    ) -> FloatArray:
        """Sum of facet nodal forces ``(F, n_loc, 3)`` as one vector of the mesh.

        ``which`` names the facets of ``per_facet``. ``None``: all of them.
        """
        out = np.zeros((self.n_mesh_nodes, 3), dtype=np.float64)
        np.add.at(out, self.nodes if which is None else self.nodes[which], per_facet)
        return out.reshape(-1)

    def add_stiffness(self, blocks: FloatArray, which: IntArray) -> csr_matrix:
        """Sum of facet matrices ``(len(which), n_loc, n_loc, 3, 3)`` over the mesh."""
        n_dofs = 3 * self.n_mesh_nodes
        nodes = self.nodes[which]
        shape = blocks.shape
        axes = np.arange(3, dtype=np.int64)
        rows = np.broadcast_to(
            3 * nodes[:, :, None, None, None] + axes[:, None], shape
        ).reshape(-1)
        cols = np.broadcast_to(3 * nodes[:, None, :, None, None] + axes, shape)
        return coo_matrix(
            (blocks.reshape(-1), (rows, cols.reshape(-1))), shape=(n_dofs, n_dofs)
        ).tocsr()


__all__ = ("SurfaceFacets3D", "triangle_quadrature", "triangle_shape_and_grads")
