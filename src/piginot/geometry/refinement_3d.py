"""Smaller tetrahedra where a solve needs them, without meshing the part again.

Tetrahedra are cut in two at their longest edge, again and again, together with the
neighbours that share the edge, so the mesh stays conforming and its elements keep their
shape (Rivara, *Int. J. Numer. Methods Eng.* 20, 1984). The nodes of the original mesh
keep their numbers and places, so a field on the refined mesh is a field on the original
one when it is cut off after the original number of nodes.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Final

import numpy as np
from numpy.typing import NDArray

from piginot.geometry.mesh3d import (
    TET10_EDGE_PAIRS,
    CanonicalMesh3D,
    CellType3D,
)

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

_TET_EDGES: Final = np.asarray(TET10_EDGE_PAIRS, dtype=np.int64)
_TRIANGLE_EDGES: Final = np.asarray(((0, 1), (1, 2), (2, 0)), dtype=np.int64)

#: Longest edge (mm) that an element at each of these points ``(n, 3)`` may have.
SizeField = Callable[[FloatArray], FloatArray]


def _edge_keys(simplices: IntArray, pairs: IntArray, n_nodes: int) -> IntArray:
    """One number for each edge of each simplex, the same from either side."""
    ends = simplices[:, pairs]
    low, high = ends.min(axis=2), ends.max(axis=2)
    return np.asarray(low * n_nodes + high, dtype=np.int64)


def _cut(
    simplices: IntArray,
    owner: IntArray,
    pairs: IntArray,
    keys: IntArray,
    order: IntArray,
    new_node: IntArray,
    n_nodes: int,
) -> tuple[IntArray, IntArray]:
    """Cut simplices at their marked edges, longest first.

    ``keys`` are the marked edges in ascending order, ``order`` their rank by length. Two
    elements that share a face cut it in the same order, so they still fit together.
    """
    done: list[IntArray] = []
    done_owner: list[IntArray] = []
    while len(simplices):
        edges = _edge_keys(simplices, pairs, n_nodes)
        at = np.minimum(np.searchsorted(keys, edges), len(keys) - 1)
        rank = np.where(keys[at] == edges, order[at], -1)
        longest = np.argmax(rank, axis=1)
        rows = np.arange(len(simplices))
        whole = rank[rows, longest] < 0
        done.append(simplices[whole])
        done_owner.append(owner[whole])
        cut = ~whole
        simplices, owner, longest = simplices[cut], owner[cut], longest[cut]
        middle = new_node[at[cut][np.arange(len(simplices)), longest]]
        halves = []
        for end in (0, 1):
            half = simplices.copy()
            half[np.arange(len(half)), pairs[longest, end]] = middle
            halves.append(half)
        simplices = np.concatenate(halves)
        owner = np.concatenate((owner, owner))
    return np.concatenate(done), np.concatenate(done_owner)


def refine_tetrahedra(
    mesh: CanonicalMesh3D, size_field: SizeField, *, max_nodes: int = 200_000
) -> CanonicalMesh3D:
    """Cut elements until none is longer than ``size_field`` asks for at its centre.

    Stops before a pass that would lead to more than about ``max_nodes`` nodes; compare
    :func:`longest_edges` with the size field to see whether that happened.
    The new nodes of a TET10 mesh are put where its curved elements have them, so a round
    face stays as round as it was.
    """
    return _refine(mesh, size_field, max_nodes)[0]


def refine_with_parents(
    mesh: CanonicalMesh3D, size_field: SizeField, *, max_nodes: int = 200_000
) -> tuple[CanonicalMesh3D, IntArray]:
    """:func:`refine_tetrahedra` of a TET4 mesh, and the two nodes each new node is between.

    :func:`carry_over` takes a field to the finer mesh with them.
    """
    if mesh.cell_type is not CellType3D.TET4:
        raise ValueError(
            "only a TET4 mesh has its new nodes half way between two others"
        )
    return _refine(mesh, size_field, max_nodes)


def carry_over(values: FloatArray, parents: IntArray) -> FloatArray:
    """A field of the coarse mesh on the finer one, where it is the same field."""
    first = len(values)
    out = np.empty((first + len(parents), *values.shape[1:]), dtype=np.float64)
    out[:first] = values
    # A new node can lie between nodes that are new themselves, but always older ones.
    done = first
    while done < len(out):
        ready = int(
            np.argmax(np.append(parents[done - first :].max(axis=1) >= done, True))
        )
        part = slice(done, done + ready)
        out[part] = out[parents[done - first : done - first + ready]].mean(axis=1)
        done += ready
    return out


def _refine(
    mesh: CanonicalMesh3D, size_field: SizeField, max_nodes: int
) -> tuple[CanonicalMesh3D, IntArray]:
    if mesh.cell_type not in (CellType3D.TET4, CellType3D.TET10):
        raise ValueError(
            f"only tetrahedra can be refined here, got {mesh.cell_type.value}"
        )
    quadratic = mesh.cell_type is CellType3D.TET10
    points = np.asarray(mesh.nodes, dtype=np.float64)
    all_nodes = np.asarray(mesh.cells, dtype=np.int64)
    cells = all_nodes[:, :4]
    faces: IntArray = np.asarray(mesh.surface_triangles, dtype=np.int64).reshape(-1, 3)
    face_owner: IntArray = np.arange(len(faces), dtype=np.int64)
    # Nodes that already sit in the middle of an edge.
    known: IntArray = np.zeros(0, dtype=np.int64)
    known_node: IntArray = np.zeros(0, dtype=np.int64)
    stride = 8 * max(max_nodes, len(points))
    if quadratic:
        known, first = np.unique(
            _edge_keys(cells, _TET_EDGES, stride).reshape(-1), return_index=True
        )
        known_node = all_nodes[:, 4:].reshape(-1)[first]
        # Places in the same elements with straight edges, where halves are half ways.
        straight = points.copy()
        straight[known_node] = points[
            np.stack((known // stride, known % stride), axis=1)
        ].mean(axis=1)
    cell_owner: IntArray = np.arange(len(cells), dtype=np.int64)
    parents: list[IntArray] = []
    changed = False
    while True:
        keys = _edge_keys(cells, _TET_EDGES, stride)
        ends = points[cells[:, _TET_EDGES]]
        length = np.linalg.norm(ends[:, :, 0] - ends[:, :, 1], axis=2)
        edges, first, at = np.unique(keys, return_index=True, return_inverse=True)
        at = at.reshape(keys.shape)
        # Rank of every edge by length; ties by its number, the same for all elements.
        by_length = np.lexsort((edges, np.round(length.reshape(-1)[first], 9)))
        rank = np.empty(len(edges), dtype=np.int64)
        rank[by_length] = np.arange(len(edges))
        longest = at[np.arange(len(cells)), np.argmax(rank[at], axis=1)]
        wanted = np.asarray(size_field(points[cells].mean(axis=1)), dtype=np.float64)
        too_long = length.max(axis=1) > wanted
        marked = np.zeros(len(edges), dtype=bool)
        marked[longest[too_long]] = True
        if not np.any(marked):
            break
        while True:
            more = np.any(marked[at], axis=1) & ~marked[longest]
            if not np.any(more):
                break
            marked[longest[more]] = True
        # Every cut edge gives one corner. A TET10 mesh has a node on every edge as well,
        # and about seven edges to a corner.
        corner_count = len(np.unique(cells)) + int(np.sum(marked))
        if corner_count * (8 if quadratic else 1) > max_nodes:
            break
        cut_keys = edges[marked]
        place = np.minimum(np.searchsorted(known, cut_keys), max(len(known) - 1, 0))
        has_node = (
            known[place] == cut_keys
            if len(known)
            else np.zeros(len(cut_keys), dtype=bool)
        )
        middle = np.empty(len(cut_keys), dtype=np.int64)
        middle[has_node] = known_node[place[has_node]]
        fresh = ~has_node
        middle[fresh] = len(points) + np.arange(int(np.sum(fresh)))
        ends_of = np.stack((cut_keys // stride, cut_keys % stride), axis=1)[fresh]
        if quadratic:
            straight = np.concatenate((straight, straight[ends_of].mean(axis=1)))
        else:
            points = np.concatenate((points, points[ends_of].mean(axis=1)))
            parents.append(np.asarray(ends_of, dtype=np.int64))
        order = rank[marked]
        cells, cell_owner = _cut(
            cells,
            cell_owner,
            _TET_EDGES,
            cut_keys,
            order,
            middle,
            stride,
        )
        faces, face_owner = _cut(
            faces, face_owner, _TRIANGLE_EDGES, cut_keys, order, middle, stride
        )
        if quadratic:
            points = _as_curved(points, straight, cells, cell_owner, mesh)
        changed = True
    if not changed:
        return mesh, np.zeros((0, 2), dtype=np.int64)
    corners = cells
    if quadratic:
        keys = _edge_keys(cells, _TET_EDGES, stride)
        edges, at = np.unique(keys, return_inverse=True)
        place = np.minimum(np.searchsorted(known, edges), len(known) - 1)
        has_node = known[place] == edges
        middle = np.empty(len(edges), dtype=np.int64)
        middle[has_node] = known_node[place[has_node]]
        middle[~has_node] = len(points) + np.arange(int(np.sum(~has_node)))
        ends_of = np.stack((edges // stride, edges % stride), axis=1)[~has_node]
        straight = np.concatenate((straight, straight[ends_of].mean(axis=1)))
        corners = np.concatenate((cells, middle[at.reshape(keys.shape)]), axis=1)
        points = _as_curved(points, straight, corners, cell_owner, mesh)
    by_face = np.argsort(face_owner, kind="stable")
    start = np.searchsorted(face_owner[by_face], np.arange(len(mesh.surface_triangles)))
    stop = np.searchsorted(
        face_owner[by_face], np.arange(len(mesh.surface_triangles)), side="right"
    )
    refined = CanonicalMesh3D(
        nodes=tuple(map(tuple, points.tolist())),
        cells=tuple(map(tuple, corners.tolist())),
        cell_type=mesh.cell_type,
        surface_triangles=tuple(map(tuple, faces[by_face].tolist())),
        semantic_face_tags={
            tag: tuple(j for i in triangles for j in range(start[i], stop[i]))
            for tag, triangles in mesh.semantic_face_tags.items()
        },
        unit=mesh.unit,
        # The mesh that all of it began with, also after more than one refinement.
        metadata={"refined_from": mesh.mesh_id, **dict(mesh.metadata)}
        if "refined_from" not in mesh.metadata
        else dict(mesh.metadata),
    )
    return refined, (
        np.concatenate(parents) if parents else np.zeros((0, 2), dtype=np.int64)
    )


def _as_curved(
    points: FloatArray,
    straight: FloatArray,
    cells: IntArray,
    owner: IntArray,
    mesh: CanonicalMesh3D,
) -> FloatArray:
    """``points``, and after them the places of the nodes that came in with the last cut.

    Each lies in the curved TET10 element of ``mesh`` it was cut from, the ``owner`` of the
    ``cells`` around it. A node between two such elements has the same place in both.
    ``straight``: where all nodes are when the edges of ``mesh`` are straight.
    """
    if len(straight) == len(points):
        return points
    at = np.empty(len(straight), dtype=np.int64)
    at[cells.reshape(-1)] = np.repeat(owner, cells.shape[1])
    fresh = np.arange(len(points), len(straight))
    home = np.asarray(mesh.cells, dtype=np.int64)[at[fresh]]
    corner = straight[home[:, 0]]
    edges = np.stack([straight[home[:, k]] - corner for k in (1, 2, 3)], axis=2)
    share = np.linalg.solve(edges, (straight[fresh] - corner)[:, :, None])[:, :, 0]
    share = np.column_stack((1.0 - share.sum(axis=1), share))
    weights = np.concatenate(
        (
            share * (2.0 * share - 1.0),
            4.0 * share[:, _TET_EDGES[:, 0]] * share[:, _TET_EDGES[:, 1]],
        ),
        axis=1,
    )
    places = np.einsum("na,nai->ni", weights, points[home])
    return np.concatenate((points, places))


def longest_edges(mesh: CanonicalMesh3D) -> tuple[FloatArray, FloatArray]:
    """Centre ``(n, 3)`` and longest edge (mm) of every tetrahedron."""
    points = np.asarray(mesh.nodes, dtype=np.float64)
    cells = np.asarray(mesh.cells, dtype=np.int64)[:, :4]
    ends = points[cells[:, _TET_EDGES]]
    length = np.linalg.norm(ends[:, :, 0] - ends[:, :, 1], axis=2)
    return (
        np.asarray(points[cells].mean(axis=1), dtype=np.float64),
        np.asarray(length.max(axis=1), dtype=np.float64),
    )


__all__ = (
    "SizeField",
    "carry_over",
    "longest_edges",
    "refine_tetrahedra",
    "refine_with_parents",
)
