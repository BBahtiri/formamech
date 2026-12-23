"""Round faces from the flat facets of a mesh.

A mesh of linear tetrahedra shows a round face as flat facets with ridges between them. Two
parts then touch at a ridge or a corner that neither has, and the pressure there is that of
the ridge. Where the facets came from can be told from how they stand to each other: with
the direction the face looks at each corner, every edge gets the curve that fits both its
ends (Nagata, *Computer Aided Geometric Design* 22, 2005). The corner nodes stay where they
are, and flat faces stay flat.
"""

from __future__ import annotations

import math
from typing import Final

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import coo_matrix  # type: ignore[import-untyped]
from scipy.sparse.csgraph import connected_components  # type: ignore[import-untyped]

from piginot.geometry.mesh3d import TET10_EDGE_PAIRS, CanonicalMesh3D, CellType3D

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

#: Largest angle between two facets of one round face, and of two round faces that go over
#: into each other. A wider one is an edge of the part.
_SAME_FACE: Final = math.cos(math.radians(60.0))
_NEXT_FACE: Final = math.cos(math.radians(30.0))
_PAIRS: Final = np.asarray(((0, 1), (1, 2), (2, 0)), dtype=np.int64)


def with_round_faces(mesh: CanonicalMesh3D) -> CanonicalMesh3D:
    """A TET10 mesh with straight edges, with its middle nodes moved onto round faces.

    ``mesh`` comes from :func:`~piginot.geometry.mesh3d.elevate_to_tet10`. It is returned as
    it is when it has no round face. A middle node that would spoil an element stays.
    """
    if mesh.cell_type is not CellType3D.TET10:
        raise ValueError("only a TET10 mesh has nodes to move onto a round face")
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    facets: IntArray = np.asarray(mesh.surface_triangles, dtype=np.int64)
    corners = nodes[facets]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normals = np.asarray(
        normals / np.linalg.norm(normals, axis=1)[:, None], dtype=np.float64
    )
    face = np.full(len(facets), -1, dtype=np.int64)
    flat = np.zeros(len(mesh.semantic_face_tags) + 1, dtype=bool)
    for k, own in enumerate(mesh.semantic_face_tags.values()):
        rows = np.asarray(own, dtype=np.int64)
        face[rows] = k
        flat[k] = bool(np.all(normals[rows] @ normals[rows[0]] > 1.0 - 1.0e-9))

    # The two facets on every edge.
    ends = np.sort(facets[:, _PAIRS], axis=2).reshape(-1, 2)
    edges, at = np.unique(ends, axis=0, return_inverse=True)
    order = np.argsort(at.reshape(-1), kind="stable")
    if len(order) != 2 * len(edges):
        raise ValueError("the surface of the mesh is not closed")
    left, right = order[0::2] // 3, order[1::2] // 3

    # Facets around a node that belong to one smooth face share its normal there.
    together = np.sum(normals[left] * normals[right], axis=1)
    same = face[left] == face[right]
    smooth = (same & (together > _SAME_FACE)) | (
        ~same & ~flat[face[left]] & ~flat[face[right]] & (together > _NEXT_FACE)
    )

    def corner_of(facet: IntArray, node: IntArray) -> IntArray:
        return np.asarray(3 * facet + np.argmax(facets[facet] == node[:, None], axis=1))

    links = [
        (
            corner_of(left[smooth], edges[smooth, k]),
            corner_of(right[smooth], edges[smooth, k]),
        )
        for k in (0, 1)
    ]
    one, two = (np.concatenate(v) for v in zip(*links, strict=True))
    count = 3 * len(facets)
    group = connected_components(
        coo_matrix((np.ones(len(one)), (one, two)), shape=(count, count)),
        directed=False,
    )[1]
    looks = _normals(nodes, facets, normals, group.reshape(-1, 3), flat[face])

    # How far each side wants the middle of the edge to move along its normal.
    chord = nodes[edges[:, 1]] - nodes[edges[:, 0]]
    wants, along = [], []
    for facet in (left, right):
        start = looks[group[corner_of(facet, edges[:, 0])]]
        end = looks[group[corner_of(facet, edges[:, 1])]]
        both = start + end
        size = np.linalg.norm(both, axis=1)
        wants.append(np.sum((end - start) * chord, axis=1) / (4.0 * size))
        along.append(both / size[:, None])
    # The shortest move that suits both. On a smooth face the two are the same.
    cosine = np.sum(along[0] * along[1], axis=1)
    apart = np.where(1.0 - cosine**2 > 1.0e-4, 1.0 - cosine**2, np.inf)
    first = (wants[0] - cosine * wants[1]) / apart
    second = (wants[1] - cosine * wants[0]) / apart
    move = np.where(
        np.isfinite(apart)[:, None],
        first[:, None] * along[0] + second[:, None] * along[1],
        0.5 * (wants[0][:, None] * along[0] + wants[1][:, None] * along[1]),
    )
    moved = np.linalg.norm(move, axis=1) > 1.0e-9 * np.linalg.norm(chord, axis=1)
    if not np.any(moved):
        return mesh
    return _moved(mesh, nodes, edges[moved], move[moved])


def _normals(
    nodes: FloatArray,
    facets: IntArray,
    normals: FloatArray,
    group: IntArray,
    flat: NDArray[np.bool_],
) -> FloatArray:
    """The direction a smooth face looks at each of its corners.

    ``group``: the number of the corner of each facet, shared by the facets of one smooth
    face around a node. On a round face, the normal is that of the bent surface of second
    degree that fits the corners around best. It is right on the rim of a face as well,
    where the mean of the facets leans to one side.
    """
    count = int(group.max()) + 1
    corners = nodes[facets]
    first = np.zeros((count, 3), dtype=np.float64)
    for k in range(3):
        a = corners[:, (k + 1) % 3] - corners[:, k]
        b = corners[:, (k + 2) % 3] - corners[:, k]
        angle = np.arctan2(
            np.linalg.norm(np.cross(a, b), axis=1), np.sum(a * b, axis=1)
        )
        np.add.at(first, group[:, k], angle[:, None] * normals)
    first /= np.linalg.norm(first, axis=1)[:, None]

    place = np.empty(count, dtype=np.int64)
    place[group.reshape(-1)] = facets.reshape(-1)
    one, two = (group[:, _PAIRS[:, k]].reshape(-1) for k in (0, 1))
    beside = coo_matrix(
        (np.ones(2 * len(one)), (np.r_[one, two], np.r_[two, one])),
        shape=(count, count),
    ).tocsr()
    mean = first.copy()
    for row in np.unique(group[~flat]):
        around = beside.indices[beside.indptr[row] : beside.indptr[row + 1]]
        if len(around) < 6:
            around = np.unique(
                np.concatenate(
                    [
                        beside.indices[beside.indptr[r] : beside.indptr[r + 1]]
                        for r in around
                    ]
                )
            )
            around = around[around != row]
        around = around[mean[around] @ mean[row] > _SAME_FACE]
        if len(around) < 5:
            continue
        away = nodes[place[around]] - nodes[place[row]]
        for _ in range(2):
            z = first[row]
            side = np.zeros(3, dtype=np.float64)
            side[int(np.argmin(np.abs(z)))] = 1.0
            x = np.cross(z, side)
            x /= np.linalg.norm(x)
            y = np.cross(z, x)
            u, v, height = away @ x, away @ y, away @ z
            near = 1.0 / (u**2 + v**2 + height**2)
            shape = np.stack((u, v, u * u, u * v, v * v), axis=1)
            # Columns of one size, so that the shortest answer does not depend on units.
            scale = np.linalg.norm(near[:, None] * shape, axis=0)
            fit = np.linalg.lstsq(
                near[:, None] * shape / scale, near * height, rcond=1.0e-6
            )[0]
            tilted = z - fit[0] / scale[0] * x - fit[1] / scale[1] * y
            first[row] = tilted / np.linalg.norm(tilted)
    return first


def _moved(
    mesh: CanonicalMesh3D, nodes: FloatArray, edges: IntArray, move: FloatArray
) -> CanonicalMesh3D:
    """The mesh with the middles of some edges moved, except where an element would fold."""
    cells: IntArray = np.asarray(mesh.cells, dtype=np.int64)
    pairs = np.sort(cells[:, np.asarray(TET10_EDGE_PAIRS, dtype=np.int64)], axis=2)
    stride = len(nodes)
    keys = pairs[..., 0] * stride + pairs[..., 1]
    wanted = edges[:, 0] * stride + edges[:, 1]
    order = np.argsort(wanted)
    place = np.minimum(np.searchsorted(wanted[order], keys), len(wanted) - 1)
    hit = wanted[order][place] == keys
    middle = np.empty(len(edges), dtype=np.int64)
    middle[order[place[hit]]] = cells[:, 4:][hit]
    shift = np.zeros_like(nodes)
    shift[middle] = move
    touched = cells[np.any(hit, axis=1)]
    for _ in range(4):
        bad = touched[_smallest_volume_ratio(nodes + shift, touched) < 0.2]
        if len(bad) == 0:
            break
        shift[bad[:, 4:]] *= 0.5
    else:
        shift[bad[:, 4:]] = 0.0
    from dataclasses import replace

    return replace(
        mesh,
        nodes=tuple(map(tuple, (nodes + shift).tolist())),
        metadata={**dict(mesh.metadata), "round_faces": True},
    )


def _smallest_volume_ratio(nodes: FloatArray, cells: IntArray) -> FloatArray:
    """Smallest local volume of each TET10 element over that with straight edges.

    Read at its corners and at the middles of its edges.
    """
    corner = np.eye(4)
    pairs = np.asarray(TET10_EDGE_PAIRS, dtype=np.int64)
    points = np.concatenate((corner, 0.5 * (corner[pairs[:, 0]] + corner[pairs[:, 1]])))
    # d(shape)/d(barycentric), then along the three edges from the first corner.
    grads = np.zeros((len(points), 10, 4), dtype=np.float64)
    for k in range(4):
        grads[:, k, k] = 4.0 * points[:, k] - 1.0
    for k, (i, j) in enumerate(pairs):
        grads[:, 4 + k, i] = 4.0 * points[:, j]
        grads[:, 4 + k, j] = 4.0 * points[:, i]
    local = grads[:, :, 1:] - grads[:, :, :1]
    volume = np.linalg.det(np.einsum("qak,nai->nqik", local, nodes[cells]))
    x = nodes[cells[:, :4]]
    straight = np.linalg.det(np.swapaxes(x[:, 1:] - x[:, :1], 1, 2))
    return np.asarray(volume.min(axis=1) / straight, dtype=np.float64)


__all__ = ("with_round_faces",)
