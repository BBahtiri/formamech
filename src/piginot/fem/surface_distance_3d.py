"""Signed distance of points from a surface of facets that moves, with derivatives.

The surface is what the elements make of it: curved facets where they are quadratic. The
distance is that to a facet, an edge or a corner, so it does not jump as a point slides from
one facet to the next, and neither does the energy of a contact made of it.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree  # type: ignore[import-untyped]

from piginot.fem.surface_facets_3d import triangle_shape_and_grads

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

#: The nodes of a facet in its reference triangle: corners, then the middles of the sides.
_PLACES = np.array(
    ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (0.5, 0.0), (0.5, 0.5), (0.0, 0.5)),
    dtype=np.float64,
)
#: Flat triangles that stand for a facet of three or six nodes.
_FLAT = {
    3: np.array(((0, 1, 2),), dtype=np.int64),
    6: np.array(((0, 3, 5), (3, 1, 4), (5, 4, 2), (3, 4, 5)), dtype=np.int64),
}
#: Second derivatives of the six shape functions: xi xi, xi eta, eta eta.
_BENT = np.array(
    (
        (4.0, 4.0, 0.0, -8.0, 0.0, 0.0),
        (4.0, 0.0, 0.0, -4.0, 4.0, -4.0),
        (4.0, 0.0, 4.0, 0.0, 0.0, -8.0),
    ),
    dtype=np.float64,
)


@dataclass(frozen=True, slots=True, eq=False)
class SurfaceDistance:
    """The nearest place of the surface for some points, and how the distance changes.

    The distance is ``g``. A movement ``y = dx - sum(share_i dv_i)`` of the point past the
    place it is next to changes it by ``dg = normal @ y``.
    """

    points: IntArray  # (n,) which points
    facets: IntArray  # (n,)
    distance_mm: FloatArray  # (n,), negative inside
    normal: FloatArray  # (n, 3), to the outer side
    shares: FloatArray  # (n, k) of the facet's nodes in the nearest place
    #: Ways in which the nearest place can slide, and the change of the shares with each.
    #: Zero where it can not: across an edge, and at a corner.
    slides: FloatArray  # (n, 2, 3)
    slide_shares: FloatArray  # (n, 2, k)
    #: How far it slides for a push along the ways, and what that does to the normal.
    gives: FloatArray  # (n, 2, 2)
    bends: FloatArray  # (n, 2, 2)
    #: Directions about which the normal turns when the point moves past an edge or corner.
    turns: FloatArray  # (n, 2, 3)

    def only(self, which: NDArray[np.bool_]) -> SurfaceDistance:
        """The same for some of the points."""
        return SurfaceDistance(*(getattr(self, f.name)[which] for f in fields(self)))

    def second_derivatives(
        self, point_shape: FloatArray, times_distance: FloatArray
    ) -> FloatArray:
        """``d2g`` times a factor, over the nodes of point and facet ``(n, m, m, 3, 3)``.

        ``point_shape`` ``(n, j)`` says how the point follows its own ``j`` nodes, which
        come before the ``k`` of the facet: ``m = j + k``. The factor ``times_distance``
        holds the distance itself, so what is large where the distance is small stays
        finite.
        """
        g, n = self.distance_mm, self.normal
        moved = np.concatenate((point_shape, -self.shares), axis=1)
        turned = np.concatenate(
            (np.zeros((len(g), 2, point_shape.shape[1])), self.slide_shares), axis=2
        )
        # Rows over (node, axis): sliding along the surface, and the facet turning.
        t = np.einsum("nxi,na->nxai", self.slides, moved)
        s = np.einsum("ni,nxa->nxai", n, turned)
        given = -times_distance[:, None, None] * self.gives
        mixed = np.einsum("nxai,nxy,nybj->nabij", t, given, s, optimize=True)
        out = mixed + np.transpose(mixed, (0, 2, 1, 4, 3))
        out += np.einsum(
            "nxai,nxy,nybj->nabij", s, given * g[:, None, None], s, optimize=True
        )
        bent = -times_distance[:, None, None] * self.bends
        out += np.einsum("nxai,nxy,nybj->nabij", t, bent, t, optimize=True)
        b = np.einsum("nxi,na->nxai", self.turns, moved)
        by_turn = np.divide(times_distance, g, out=np.zeros_like(g), where=g != 0.0)
        out += np.einsum("n,nxai,nxbj->nabij", by_turn, b, b, optimize=True)
        return np.asarray(out, dtype=np.float64)


class FacetedSurface:
    """A surface of facets with three or six nodes, their corners to the right."""

    def __init__(self, facets: IntArray) -> None:
        self.facets = np.asarray(facets, dtype=np.int64)
        self._quadratic = self.facets.shape[1] == 6
        flat = _FLAT[self.facets.shape[1]]
        self._triangles = self.facets[:, flat].reshape(-1, 3)
        self._facet_of = np.repeat(np.arange(len(self.facets)), len(flat))
        self._places = np.tile(_PLACES[flat], (len(self.facets), 1, 1))
        ends = np.stack(
            (self._triangles, np.roll(self._triangles, -1, axis=1)), axis=2
        ).reshape(-1, 2)
        edge_of = np.unique(np.sort(ends, axis=1), axis=0, return_inverse=True)[1]
        self._edge_of = np.asarray(edge_of, dtype=np.int64).reshape(-1, 3)
        used, corner_of = np.unique(self._triangles, return_inverse=True)
        self._n_used = len(used)
        self._corner_of = np.asarray(corner_of, dtype=np.int64).reshape(-1, 3)

    def distance(
        self, positions: FloatArray, points: FloatArray, facing: FloatArray
    ) -> SurfaceDistance:
        """The nearest place for every one of ``points`` that has the surface before it.

        ``facing`` holds the outer normals of the surface that the points lie on. Only what
        faces them counts, so a thin part is not seen from behind.
        """
        at, tri, shares, outward = self._nearest_flat(positions, points, facing)
        facet = self._facet_of[tri]
        corners = positions[self.facets[facet]]
        place = np.einsum("nc,nci->ni", shares, self._places[tri])
        place, on = _nearest_on_facets(points[at], corners, place)
        return self._describe(points[at], corners, place, on, outward, at, facet)

    def far_from(self, positions: FloatArray, point: FloatArray) -> float:
        """Distance of a point from the surface, from whichever side.

        With flat triangles between the nodes, so a round facet is a little off.
        """
        corners = positions[self._triangles]
        shares, _ = _nearest_on_triangles(
            np.broadcast_to(point, (len(corners), 3)), corners
        )
        places = np.einsum("na,nai->ni", shares, corners)
        return float(np.min(np.linalg.norm(point - places, axis=1)))

    def _nearest_flat(
        self, positions: FloatArray, points: FloatArray, facing: FloatArray
    ) -> tuple[IntArray, IntArray, FloatArray, FloatArray]:
        """Point, triangle, shares of its corners and outer direction, of flat triangles."""
        corners = positions[self._triangles]
        sides = np.roll(corners, -1, axis=1) - corners  # side k starts at corner k
        normal = np.cross(sides[:, 0], sides[:, 1])
        normal /= np.linalg.norm(normal, axis=1)[:, None]
        center = corners.mean(axis=1)
        around = np.linalg.norm(corners - center[:, None], axis=2).max(axis=1)
        at, tri = _near_pairs(points, center, around)
        kept = np.einsum("ni,ni->n", facing[at], normal[tri]) < 0.0
        tri, at = tri[kept], at[kept]
        shares, feature = _nearest_on_triangles(points[at], corners[tri])
        away = points[at] - np.einsum("na,nai->ni", shares, corners[tri])
        length = np.linalg.norm(away, axis=1)
        order = np.lexsort((length, at))
        first = np.ones(len(order), dtype=bool)
        first[1:] = at[order][1:] != at[order][:-1]
        best = order[first]
        tri, at, shares, feature = tri[best], at[best], shares[best], feature[best]

        # The outer side at an edge or corner is that of all the triangles around it.
        outward = normal[tri]
        on_edge, on_corner = (feature >= 3) & (feature < 6), feature >= 6
        if np.any(on_edge):
            of_edge = np.zeros((int(self._edge_of.max()) + 1, 3), dtype=np.float64)
            for k in range(3):
                np.add.at(of_edge, self._edge_of[:, k], normal)
            outward[on_edge] = of_edge[
                self._edge_of[tri[on_edge], feature[on_edge] - 3]
            ]
        if np.any(on_corner):
            size = np.linalg.norm(sides, axis=2)
            before = np.roll(sides, 1, axis=1)
            cos = -np.sum(sides * before, axis=2) / (size * np.roll(size, 1, axis=1))
            angle = np.arccos(np.clip(cos, -1.0, 1.0))
            of_corner = np.zeros((self._n_used, 3), dtype=np.float64)
            for k in range(3):
                np.add.at(of_corner, self._corner_of[:, k], angle[:, k, None] * normal)
            outward[on_corner] = of_corner[
                self._corner_of[tri[on_corner], feature[on_corner] - 6]
            ]
        return at, tri, shares, outward

    def _describe(
        self,
        points: FloatArray,
        corners: FloatArray,
        place: FloatArray,
        on: IntArray,
        outward: FloatArray,
        at: IntArray,
        facet: IntArray,
    ) -> SurfaceDistance:
        """Everything about the nearest places: ``on`` 0 a facet, 1 an edge, 2 a corner."""
        n, k = len(points), corners.shape[1]
        shares, d1, d2 = triangle_shape_and_grads(self._quadratic, place)
        away = points - np.einsum("na,nai->ni", shares, corners)
        length = np.linalg.norm(away, axis=1)
        grads = np.stack((d1, d2), axis=1)
        ways = np.einsum("nxa,nai->nxi", grads, corners)
        square = np.cross(ways[:, 0], ways[:, 1])
        square /= np.linalg.norm(square, axis=1)[:, None]
        face = on == 0
        side = np.where(face[:, None], square, outward)
        g = np.where(np.einsum("ni,ni->n", away, side) < 0.0, -length, length)
        size = np.linalg.norm(ways[:, 0], axis=1)
        clear = ~face & (length > 1.0e-12 * size)
        normal = square
        normal[clear] = away[clear] / g[clear, None]

        slides = np.zeros((n, 2, 3), dtype=np.float64)
        slide_shares = np.zeros((n, 2, k), dtype=np.float64)
        gives = np.zeros((n, 2, 2), dtype=np.float64)
        bends = np.zeros((n, 2, 2), dtype=np.float64)
        turns = np.zeros((n, 2, 3), dtype=np.float64)
        bent = np.zeros((n, 3), dtype=np.float64)
        if self._quadratic:
            bent = np.einsum("ni,ca,nai->nc", normal, _BENT, corners, optimize=True)

        slides[face], slide_shares[face] = ways[face], grads[face]
        metric = np.einsum("nxi,nyi->nxy", ways[face], ways[face])
        curve = bent[face][:, [[0, 1], [1, 2]]]
        gives[face] = np.linalg.inv(metric - g[face, None, None] * curve)
        bends[face] = np.linalg.inv(metric) @ curve @ gives[face]

        edge = np.nonzero(on == 1)[0]
        if edge.size:
            along = _way_of_edge(place[edge])
            slides[edge, 0] = np.einsum("nx,nxi->ni", along, ways[edge])
            slide_shares[edge, 0] = np.einsum("nx,nxa->na", along, grads[edge])
            twice = np.stack(
                (along[:, 0] ** 2, 2.0 * along[:, 0] * along[:, 1], along[:, 1] ** 2),
                axis=1,
            )
            square_of = np.sum(slides[edge, 0] ** 2, axis=1)
            curve_of = np.sum(twice * bent[edge], axis=1)
            gives[edge, 0, 0] = 1.0 / (square_of - g[edge] * curve_of)
            bends[edge, 0, 0] = curve_of * gives[edge, 0, 0] / square_of
            across = np.cross(normal[edge], slides[edge, 0])
            turns[edge, 0] = across / np.linalg.norm(across, axis=1)[:, None]
        corner = np.nonzero(on == 2)[0]
        if corner.size:
            helper = np.zeros((len(corner), 3), dtype=np.float64)
            helper[
                np.arange(len(corner)), np.argmin(np.abs(normal[corner]), axis=1)
            ] = 1.0
            t1 = np.cross(normal[corner], helper)
            t1 /= np.linalg.norm(t1, axis=1)[:, None]
            turns[corner, 0], turns[corner, 1] = t1, np.cross(normal[corner], t1)
        turns[~clear] = 0.0
        return SurfaceDistance(
            points=at,
            facets=facet,
            distance_mm=g,
            normal=normal,
            shares=shares,
            slides=slides,
            slide_shares=slide_shares,
            gives=gives,
            bends=bends,
            turns=turns,
        )


def _way_of_edge(place: FloatArray) -> FloatArray:
    """Direction in the reference triangle of the edge that each place lies on."""
    beside = np.stack(
        (place[:, 1], 1.0 - place[:, 0] - place[:, 1], place[:, 0]), axis=1
    )
    ways = np.array(((1.0, 0.0), (-1.0, 1.0), (0.0, -1.0)), dtype=np.float64)
    return np.asarray(ways[np.argmin(np.abs(beside), axis=1)], dtype=np.float64)


def _nearest_on_facets(
    points: FloatArray, corners: FloatArray, start: FloatArray
) -> tuple[FloatArray, IntArray]:
    """The nearest place of each facet, from a start that is close to it.

    Second result: 0 inside the facet, 1 on an edge, 2 at a corner.
    """
    place = start.copy()
    on = np.zeros(len(points), dtype=np.int64)
    if len(points) == 0:
        return place, on
    quadratic = corners.shape[1] == 6

    def slopes(
        where: IntArray, at: FloatArray, way: FloatArray | None
    ) -> tuple[FloatArray, FloatArray]:
        """Gradient and matrix of half the squared distance, along ``way`` if given."""
        shape, d1, d2 = triangle_shape_and_grads(quadratic, at)
        near = corners[where]
        away = points[where] - np.einsum("na,nai->ni", shape, near)
        ways = np.einsum("nxa,nai->nxi", np.stack((d1, d2), axis=1), near)
        grad = -np.einsum("nxi,ni->nx", ways, away)
        matrix = np.einsum("nxi,nyi->nxy", ways, ways)
        if quadratic:
            bent = np.einsum("ni,ca,nai->nc", away, _BENT, near, optimize=True)
            full = matrix - bent[:, [[0, 1], [1, 2]]]
            # Far from a strongly bent facet the exact matrix can point the wrong way.
            good = (full[:, 0, 0] > 0.0) & (np.linalg.det(full) > 0.0)
            matrix[good] = full[good]
        if way is not None:
            grad = np.sum(grad * way, axis=1)
            matrix = np.einsum("nx,nxy,ny->n", way, matrix, way)
        return grad, matrix

    everywhere = np.arange(len(points), dtype=np.int64)
    for _ in range(8 if quadratic else 1):
        grad, matrix = slopes(everywhere, place, None)
        move = -np.linalg.solve(matrix, grad[..., None])[..., 0]
        # Stay near the facet: its shape functions mean nothing far outside.
        size = np.max(np.abs(move), axis=1)
        place += move * np.minimum(1.0, 0.5 / np.maximum(size, 1.0e-300))[:, None]
        if float(np.max(size)) < 1.0e-13:
            break

    shares = np.stack(
        (1.0 - place[:, 0] - place[:, 1], place[:, 0], place[:, 1]), axis=1
    )
    out = np.nonzero(np.any(shares < 0.0, axis=1))[0]
    if out.size == 0:
        return place, on
    # The place is outside: on that edge, of the ones it is beyond, that is the nearest.
    best = np.full(len(out), np.inf)
    for k in range(3):
        a, b = _PLACES[k], _PLACES[(k + 1) % 3]
        way = np.broadcast_to(b - a, (len(out), 2))
        s = np.clip(((place[out] - a) @ (b - a)) / float((b - a) @ (b - a)), 0.0, 1.0)
        for _ in range(8):
            grad, matrix = slopes(out, a + s[:, None] * way, way)
            new = np.clip(s - grad / matrix, 0.0, 1.0)
            done = float(np.max(np.abs(new - s))) < 1.0e-13
            s = new
            if done:
                break
        there = a + s[:, None] * way
        shape = triangle_shape_and_grads(quadratic, there)[0]
        gone = np.linalg.norm(
            points[out] - np.einsum("na,nai->ni", shape, corners[out]), axis=1
        )
        better = gone < best
        best[better] = gone[better]
        start[out[better]] = there[better]
        on[out[better]] = np.where((s[better] <= 0.0) | (s[better] >= 1.0), 2, 1)
    place[out] = start[out]
    return place, on


def _near_pairs(
    points: FloatArray, center: FloatArray, around: FloatArray
) -> tuple[IntArray, IntArray]:
    """Pairs of points and triangles that hold the nearest triangle of every point.

    The nearest centre lies on the surface, so nothing farther away than it matters.
    Triangles are searched by size: large ones would otherwise draw in all the small ones.
    """
    if len(points) == 0:
        none = np.zeros(0, dtype=np.int64)
        return none, none
    bound = cKDTree(center).query(points)[0]
    size = np.floor(np.log2(around / float(np.min(around)))).astype(np.int64)
    found_points, found_triangles = [], []
    for value in np.unique(size):
        some = np.nonzero(size == value)[0]
        near = cKDTree(center[some]).query_ball_point(
            points, bound + float(np.max(around[some]))
        )
        count = np.fromiter((len(f) for f in near), dtype=np.int64, count=len(near))
        found_points.append(np.repeat(np.arange(len(points), dtype=np.int64), count))
        found_triangles.append(
            some[
                np.fromiter(
                    (i for f in near for i in f), dtype=np.int64, count=int(count.sum())
                )
            ]
        )
    return np.concatenate(found_points), np.concatenate(found_triangles)


def distances_to_surface(
    positions: FloatArray, triangles: IntArray, points: FloatArray, nearest: int = 32
) -> FloatArray:
    """How far each point is from a surface of flat triangles, from whichever side.

    Looks at the ``nearest`` triangles by their middles, so for many points at once it is
    much faster than :meth:`FacetedSurface.far_from`.
    """
    from scipy.spatial import cKDTree

    corners = positions[triangles]
    k = min(nearest, len(corners))
    _, found = cKDTree(corners.mean(axis=1)).query(points, k=k)
    found = np.asarray(found).reshape(len(points), k)
    near = corners[found].reshape(-1, 3, 3)
    asked = np.repeat(points, k, axis=0)
    shares, _ = _nearest_on_triangles(asked, near)
    places = np.einsum("na,nai->ni", shares, near)
    apart = np.linalg.norm(asked - places, axis=1)
    return np.asarray(apart.reshape(len(points), k).min(axis=1), dtype=np.float64)


def _nearest_on_triangles(
    points: FloatArray, corners: FloatArray
) -> tuple[FloatArray, IntArray]:
    """Shares of the corners in the nearest place of flat triangles, and what it lies on.

    0: the face, 3 to 5: the side from corner 0, 1, 2 to the next, 6 to 8: a corner.
    """
    a = corners[:, 0]
    e1, e2, d = corners[:, 1] - a, corners[:, 2] - a, points - a
    m11, m12, m22, r1, r2 = (
        np.einsum("ni,ni->n", p, q)
        for p, q in ((e1, e1), (e1, e2), (e2, e2), (d, e1), (d, e2))
    )
    det = m11 * m22 - m12 * m12
    s1, s2 = (m22 * r1 - m12 * r2) / det, (m11 * r2 - m12 * r1) / det
    shares = np.stack((1.0 - s1 - s2, s1, s2), axis=1)
    feature = np.zeros(len(points), dtype=np.int64)
    out = np.nonzero(np.any(shares < 0.0, axis=1))[0]
    if out.size == 0:
        return shares, feature
    # Outside of the face: the nearest of the three sides.
    start = corners[out]
    side = np.roll(start, -1, axis=1) - start
    to = points[out, None] - start
    along = np.clip(
        np.einsum("nki,nki->nk", to, side) / np.einsum("nki,nki->nk", side, side),
        0.0,
        1.0,
    )
    gone = np.linalg.norm(to - along[..., None] * side, axis=2)
    k = np.argmin(gone, axis=1)
    rows = np.arange(len(out))
    t = along[rows, k]
    there = np.zeros((len(out), 3), dtype=np.float64)
    there[rows, k] = 1.0 - t
    there[rows, (k + 1) % 3] = t
    shares[out] = there
    feature[out] = np.where(t <= 0.0, 6 + k, np.where(t >= 1.0, 6 + (k + 1) % 3, 3 + k))
    return shares, feature


__all__ = ("FacetedSurface", "SurfaceDistance", "distances_to_surface")
