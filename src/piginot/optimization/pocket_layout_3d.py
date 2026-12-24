"""Where pockets can go through the flat walls of a part, and which shape they get.

A pocket goes straight through a wall, from one flat face to the flat face behind it, along
x, y or z. :func:`walls_of` finds those walls by sending rays through the surface of the mesh.
In every wall it marks what a pocket may take: not the rim, not the surroundings of holes and
steps, and nothing of a face that has to stay.

:func:`pockets_from` turns a field over the walls (low where the part needs no material) into
pockets that a cutter of a given radius can make: straight sides, and round corners of exactly
that radius.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage  # type: ignore[import-untyped]

from piginot.cad.part_edits import Pocket, turns_of
from piginot.geometry.mesh3d import CanonicalMesh3D

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]

#: Rays per thinnest wall that has to stay.
_RAYS_PER_WALL = 4
#: Rays in one direction at most. Larger parts get a coarser grid.
_MOST_RAYS = 160_000
#: Straight sides may leave the outline of a pocket by this much of its width.
_BEND = 0.06
#: A pocket smaller than this many discs of the cutter is not worth making.
_WORTH_IT = 4.0
#: Cosine between a flat face and the pocket through it.
_STRAIGHT_ON = 0.9


@dataclass(frozen=True, slots=True)
class Wall:
    """A flat wall of the part, seen along the way a pocket goes through it."""

    axis: int
    faces: tuple[str, str]
    #: Place of ray (0, 0), and the distance between rays.
    origin_mm: tuple[float, float]
    pitch_mm: float
    #: On the grid of rays: where the wall is, and where a pocket may be.
    inside: BoolArray
    free: BoolArray
    #: Where each ray enters the wall and leaves it.
    low_mm: FloatArray
    high_mm: FloatArray

    @property
    def thickness_mm(self) -> float:
        return float(np.median((self.high_mm - self.low_mm)[self.inside]))

    @property
    def cell_volume_mm3(self) -> FloatArray:
        depth = np.where(self.inside, self.high_mm - self.low_mm, 0.0)
        return np.asarray(depth * self.pitch_mm**2, dtype=np.float64)


@dataclass(frozen=True, slots=True)
class Rays:
    """Where the rays along one axis go in and out of the part."""

    axis: int
    origin_mm: tuple[float, float]
    pitch_mm: float
    shape: tuple[int, int]
    cell: IntArray  # of every piece inside the part, as a flat index
    low: FloatArray
    high: FloatArray
    face_in: IntArray
    face_out: IntArray


def cast_rays(
    nodes: FloatArray, triangles: IntArray, axis: int, pitch: float, face_of: IntArray
) -> Rays:
    """Sends rays along an axis through the middles of a square grid.

    The pieces of a ray inside the part come one after the other, along the axis.
    """
    corner = nodes[triangles[:, :3]]
    a, b = (axis + 1) % 3, (axis + 2) % 3
    # Off the round numbers that parts are drawn with, so no ray runs along an edge.
    start = np.min(nodes, axis=0) - pitch * np.array([0.5137, 0.4871, 0.5059])
    size = np.max(nodes, axis=0) - start
    shape = (int(size[a] / pitch) + 2, int(size[b] / pitch) + 2)
    u = (corner[:, :, a] - start[a]) / pitch
    v = (corner[:, :, b] - start[b]) / pitch
    first_u, last_u = np.ceil(u.min(axis=1)), np.floor(u.max(axis=1))
    first_v, last_v = np.ceil(v.min(axis=1)), np.floor(v.max(axis=1))
    wide = np.maximum(last_u - first_u + 1, 0).astype(np.int64)
    tall = np.maximum(last_v - first_v + 1, 0).astype(np.int64)
    count = wide * tall
    tri = np.repeat(np.arange(len(corner)), count)
    place = np.arange(int(count.sum())) - np.repeat(np.cumsum(count) - count, count)
    iu = first_u[tri] + place // np.maximum(tall[tri], 1)
    iv = first_v[tri] + place % np.maximum(tall[tri], 1)
    du = (u[:, 1] - u[:, 0], u[:, 2] - u[:, 0])
    dv = (v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    twice = du[0] * dv[1] - du[1] * dv[0]
    pu, pv = iu - u[tri, 0], iv - v[tri, 0]
    # A triangle that is seen from its edge is not hit.
    over = 1.0 / np.where(twice == 0.0, np.inf, twice)[tri]
    s = (pu * dv[1][tri] - pv * du[1][tri]) * over
    t = (pv * du[0][tri] - pu * dv[0][tri]) * over
    hit = (s >= 0.0) & (t >= 0.0) & (s + t < 1.0) & (over != 0.0)
    w = corner[:, :, axis]
    depth = (w[tri, 0] + s * (w[tri, 1] - w[tri, 0]) + t * (w[tri, 2] - w[tri, 0]))[hit]
    cell = (iu * shape[1] + iv).astype(np.int64)[hit]
    face = face_of[tri[hit]]
    order = np.lexsort((depth, cell))
    cell, depth, face = cell[order], depth[order], face[order]
    # A ray goes in and out by turns. One that met an edge does not, and is left out.
    _, begin, crossings = np.unique(cell, return_index=True, return_counts=True)
    number = np.arange(len(cell)) - np.repeat(begin, crossings)
    paired = np.repeat(crossings % 2 == 0, crossings)
    into = np.flatnonzero(paired & (number % 2 == 0))
    return Rays(
        axis=axis,
        origin_mm=(float(start[a]), float(start[b])),
        pitch_mm=pitch,
        shape=shape,
        cell=cell[into],
        low=depth[into],
        high=depth[into + 1],
        face_in=face[into],
        face_out=face[into + 1],
    )


def faces_of(
    mesh: CanonicalMesh3D,
) -> tuple[list[str], IntArray, FloatArray, BoolArray]:
    """Names, the face of every surface triangle, its normal, and which faces are flat."""
    names = sorted(mesh.semantic_face_tags)
    face_of = np.full(len(mesh.surface_triangles), -1, dtype=np.int64)
    for k, name in enumerate(names):
        face_of[np.asarray(mesh.semantic_face_tags[name], dtype=np.int64)] = k
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    corner = nodes[np.asarray(mesh.surface_triangles, dtype=np.int64)[:, :3]]
    normal = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1), 1e-300)[:, None]
    of_face = np.zeros((len(names), 3))
    flat = np.zeros(len(names), dtype=bool)
    for k in range(len(names)):
        mine = normal[face_of == k]
        if len(mine):
            of_face[k] = mine[0]
            flat[k] = bool(np.min(mine @ mine[0]) > 1.0 - 1e-6)
    return names, face_of, of_face, flat


def pitch_for(mesh: CanonicalMesh3D, min_wall_mm: float) -> float:
    """Distance between rays that resolves the thinnest wall, on a part of this size."""
    size = np.ptp(np.asarray(mesh.nodes, dtype=np.float64), axis=0)
    largest = max(float(size[i] * size[j]) for i, j in ((0, 1), (1, 2), (0, 2)))
    return max(min_wall_mm / _RAYS_PER_WALL, math.sqrt(largest / _MOST_RAYS))


def walls_of(
    mesh: CanonicalMesh3D,
    *,
    axes: Sequence[int],
    keep: Collection[str],
    min_wall_mm: float,
    radius_mm: float,
) -> tuple[Wall, ...]:
    """The flat walls that a pocket fits into, the thinnest first.

    ``keep``: faces that no pocket may go through. A rim of ``min_wall_mm`` stays around
    every wall, so also around each hole in it and beside each step.
    """
    names, face_of, normals, flat = faces_of(mesh)
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    triangles = np.asarray(mesh.surface_triangles, dtype=np.int64)
    pitch = pitch_for(mesh, min_wall_mm)
    kept = np.array([n in keep for n in names], dtype=bool)
    out: list[Wall] = []
    for axis in axes:
        rays = cast_rays(nodes, triangles, axis, pitch, face_of)
        usable = flat & ~kept & (np.abs(normals[:, axis]) >= _STRAIGHT_ON)
        fits = usable[rays.face_in] & usable[rays.face_out]
        for rows in _pieces(rays, fits):
            wall = _wall(rays, rows, names, min_wall_mm, radius_mm)
            if wall is not None:
                out.append(wall)
    return tuple(sorted(out, key=lambda w: w.thickness_mm))


def _pieces(rays: Rays, fits: BoolArray) -> list[IntArray]:
    """Rays beside each other that go in by one face and out by another."""
    rows = np.flatnonzero(fits)
    if len(rows) == 0:
        return []
    u, v = rays.cell[rows] // rays.shape[1], rays.cell[rows] % rays.shape[1]
    pair = rays.face_in[rows] * (int(rays.face_out.max()) + 1) + rays.face_out[rows]
    pairs, which = np.unique(pair, return_inverse=True)
    out: list[IntArray] = []
    for k in range(len(pairs)):
        mine = np.flatnonzero(which == k)
        grid = np.full(rays.shape, -1, dtype=np.int64)
        grid[u[mine], v[mine]] = mine  # a ray meets a flat face once
        labels, n = ndimage.label(grid >= 0)
        out.extend(rows[grid[labels == i]] for i in range(1, n + 1))
    return out


def _wall(
    rays: Rays, rows: IntArray, names: Sequence[str], min_wall: float, radius: float
) -> Wall | None:
    at = np.unravel_index(rays.cell[rows], rays.shape)
    inside = np.zeros(rays.shape, dtype=bool)
    inside[at] = True
    low, high = np.zeros(rays.shape), np.zeros(rays.shape)
    low[at], high[at] = rays.low[rows], rays.high[rows]
    # The first ray outside is up to one pitch away from the edge, half of one on average.
    apart = ndimage.distance_transform_edt(np.pad(inside, 1))[1:-1, 1:-1]
    free = (apart - 0.5) * rays.pitch_mm >= min_wall
    if not np.any(_middles(free, radius / rays.pitch_mm)):
        return None
    k = rows[0]
    return Wall(
        axis=rays.axis,
        faces=(names[rays.face_in[k]], names[rays.face_out[k]]),
        origin_mm=rays.origin_mm,
        pitch_mm=rays.pitch_mm,
        inside=inside,
        free=free,
        low_mm=low,
        high_mm=high,
    )


def _middles(void: BoolArray, reach: float) -> BoolArray:
    """Where the middle of a cutter can be so that it stays in the void. In grid steps."""
    apart = ndimage.distance_transform_edt(np.pad(void, 1))[1:-1, 1:-1]
    return np.asarray(apart - 0.5 >= reach, dtype=np.bool_)


# -- pockets out of a field --------------------------------------------------------------------


def pockets_from(
    wall: Wall,
    needed: FloatArray,
    below: float,
    *,
    min_wall_mm: float,
    radius_mm: float,
) -> list[Pocket]:
    """Pockets where a field on the grid of the wall is below a value.

    They keep ``min_wall_mm`` between each other, and their corners have ``radius_mm``.
    """
    g = wall.pitch_mm
    reach, gap = radius_mm / g, min_wall_mm / g
    middles = _middles(wall.free & (needed < below), reach + 1.0)
    out: list[Pocket] = []
    taken = np.zeros_like(middles)
    while True:
        labels, n = ndimage.label(middles)
        if n == 0:
            break
        sizes = ndimage.sum_labels(middles, labels, np.arange(1, n + 1))
        one = _without_islands(labels == 1 + int(np.argmax(sizes)), wall, reach, gap)
        # How far straight sides may leave the outline: more for a larger pocket, which is
        # made smaller by as much first.
        bend = min(max(_BEND * math.sqrt(float(np.sum(one))), 1.0), 0.5 * gap + 1.0)
        shrunk = _largest(_middles(one, bend - 1.0)) if bend > 1.0 else one
        path = _outline(shrunk if np.any(shrunk) else one, bend, reach)
        rows = wall.inside & (ndimage.distance_transform_edt(~one) <= reach)
        pocket = Pocket(
            axis=wall.axis,
            path=np.asarray(wall.origin_mm)[None] + g * path,
            radius_mm=radius_mm,
            low_mm=float(np.min(wall.low_mm[rows])),
            high_mm=float(np.max(wall.high_mm[rows])),
        )
        if pocket.area_mm2 >= _WORTH_IT * math.pi * radius_mm**2:
            out.append(pocket)
        taken |= one
        middles &= ndimage.distance_transform_edt(~taken) >= 2.0 * reach + gap + 1.0
    return out


def _largest(points: BoolArray) -> BoolArray:
    labels, n = ndimage.label(points)
    if n <= 1:
        return points
    sizes = ndimage.sum_labels(points, labels, np.arange(1, n + 1))
    return np.asarray(labels == 1 + int(np.argmax(sizes)), dtype=np.bool_)


def _without_islands(one: BoolArray, wall: Wall, reach: float, gap: float) -> BoolArray:
    """A pocket has nothing standing in it: that would fall out, or hold on to nothing.

    What may go is taken as well. Around what has to stay, such as a hole, two bars are
    left, and the largest piece of the pocket between them.
    """
    holes, n = ndimage.label(ndimage.binary_fill_holes(one) & ~one)
    for k in range(1, n + 1):
        hole = holes == k
        if np.all(wall.free[hole]):
            one = one | hole
            continue
        u, v = (int(round(c)) for c in ndimage.center_of_mass(hole))
        half = int(math.ceil(reach + 0.5 * gap))
        one = one.copy()
        one[max(u - half, 0) : u + half + 1, :] = False
        one[:, max(v - half, 0) : v + half + 1] = False
        return _without_islands(_largest(one), wall, reach, gap)
    return one


def _outline(one: BoolArray, bend: float, reach: float) -> FloatArray:
    """The corners of a polygon around the points of a piece, anticlockwise, in grid steps."""
    ring = _trace(one)
    if len(ring) <= 2:
        return ring
    path = _simplify(ring, bend)
    # Sides that end before they are as far out as the cutter reaches are left out.
    while len(path) > 3:
        turns = turns_of(path)
        cut = reach * np.tan(np.maximum(-turns, 0.0) / 2.0)
        side = np.linalg.norm(np.roll(path, -1, axis=0) - path, axis=1)
        short = side - cut - np.roll(cut, -1) <= 0.0
        if not np.any(short):
            break
        k = int(np.flatnonzero(short)[0])
        ends = (k, (k + 1) % len(path))
        # The corner that bends outwards goes, so the pocket gets smaller and not larger.
        path = np.delete(path, max(ends, key=lambda i: turns[i]), axis=0)
    return path


def _trace(one: BoolArray) -> FloatArray:
    """The outer points of a piece in the order of a walk around it."""
    padded = np.pad(one, 1)
    around = ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1))
    row, column = np.argwhere(padded)[0]
    start = (int(row), int(column))
    at, came = start, 7
    ring = [start]
    first: tuple[tuple[int, int], int] | None = None
    while True:
        for turn in range(8):
            way = (came + turn) % 8
            nxt = (at[0] + around[way][0], at[1] + around[way][1])
            if padded[nxt]:
                break
        else:
            break  # a single point
        if first is None:
            first = (at, way)
        elif (at, way) == first:
            break
        at = nxt
        ring.append(at)
        came = (way + 6) % 8 if way % 2 else (way + 7) % 8
    path = np.asarray(ring[:-1] if len(ring) > 1 else ring, dtype=np.float64) - 1.0
    return path


def _simplify(ring: FloatArray, bend: float) -> FloatArray:
    """Leaves out the points that a straight side passes within ``bend`` (Douglas-Peucker)."""
    far = int(np.argmax(np.linalg.norm(ring - ring[0], axis=1)))
    if far == 0:
        return ring[:1]
    base = int(np.argmax(np.linalg.norm(ring - ring[far], axis=1)))
    ring = np.roll(ring, -base, axis=0)
    far = int(np.argmax(np.linalg.norm(ring - ring[0], axis=1)))
    closed = np.vstack([ring, ring[:1]])
    keep = {0, far}
    todo = [(0, far), (far, len(ring))]
    while todo:
        a, b = todo.pop()
        if b - a < 2:
            continue
        away = _from_line(closed[a + 1 : b], closed[a], closed[b])
        k = int(np.argmax(away))
        if away[k] > bend:
            keep.add(a + 1 + k)
            todo += [(a, a + 1 + k), (a + 1 + k, b)]
    path = ring[sorted(keep)]
    x, y = path[:, 0], path[:, 1]
    area = float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    return path if area >= 0.0 else path[::-1]


def _from_line(points: FloatArray, start: FloatArray, end: FloatArray) -> FloatArray:
    way = end - start
    length = float(np.linalg.norm(way))
    off = points - start
    if length <= 1e-12:
        return np.asarray(np.linalg.norm(off, axis=1), dtype=np.float64)
    return np.asarray(
        np.abs(off[:, 0] * way[1] - off[:, 1] * way[0]) / length, dtype=np.float64
    )


__all__ = (
    "Rays",
    "Wall",
    "cast_rays",
    "faces_of",
    "pitch_for",
    "pockets_from",
    "walls_of",
)
