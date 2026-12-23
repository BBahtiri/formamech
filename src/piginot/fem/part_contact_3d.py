"""Contact between two parts that both deform.

Each surface is held off the other by springs at its integration points, each side with
half of them, so neither part is treated as the harder one. The parts live in one mesh. One
is pressed into the other by its own supports, which move.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import coo_matrix, csr_matrix  # type: ignore[import-untyped]
from scipy.sparse.csgraph import connected_components  # type: ignore[import-untyped]

from piginot.fem.surface_distance_3d import FacetedSurface
from piginot.fem.surface_facets_3d import SurfaceFacets3D, triangle_shape_and_grads
from piginot.fem.tool_contact_3d import (
    SPRING_OVER_ELEMENT,
    ToolForces,
    ToolMissesPartError,
    pressure_on_nodes,
    width_in_elements,
)
from piginot.geometry.mesh3d import CanonicalMesh3D

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(frozen=True, slots=True, eq=False)
class PartForces(ToolForces):
    """Contact forces between two parts. ``pressure`` is that on the first."""

    other_pressure: FloatArray


class _Side:
    """The surface of one of the two parts."""

    def __init__(
        self,
        mesh: CanonicalMesh3D,
        face_tags: Sequence[str],
        stiffness_mpa: float,
        part_of: IntArray,
    ) -> None:
        self.facets = SurfaceFacets3D.on_faces(mesh, face_tags)
        nodes = np.asarray(mesh.nodes, dtype=np.float64)
        self.area = self.facets.area_weights(nodes)
        self.surface = FacetedSurface(self.facets.nodes)
        self.own_nodes = np.unique(self.facets.nodes)
        #: Every node of the part, inside as well.
        self.body = np.nonzero(np.isin(part_of, part_of[self.own_nodes]))[0]
        self.spring_mpa_per_mm = np.asarray(
            SPRING_OVER_ELEMENT
            * stiffness_mpa
            / np.sqrt(2.0 * np.sum(self.area, axis=1)),
            dtype=np.float64,
        )

    def points_and_normals(
        self, positions: FloatArray
    ) -> tuple[FloatArray, FloatArray]:
        """Integration points and the outer normals there, ``(F Q, 3)`` each."""
        points = self.facets.interpolate(positions).reshape(-1, 3)
        g1, g2 = self.facets.tangents(positions)
        normal = np.cross(g1, g2).reshape(-1, 3)
        return points, normal / np.linalg.norm(normal, axis=1)[:, None]


class PartContact3D:
    """The contact between two parts of one mesh, the second pressed into the first."""

    def __init__(
        self,
        mesh: CanonicalMesh3D,
        first_faces: Sequence[str],
        second_faces: Sequence[str],
        *,
        direction: Sequence[float],
        stiffness_mpa: float,
    ) -> None:
        """``stiffness_mpa``: of the softer part. ``direction``: that the second moves in."""
        way = np.asarray(direction, dtype=np.float64)
        self.unit_direction: FloatArray = np.asarray(
            way / np.linalg.norm(way), dtype=np.float64
        )
        self._nodes = np.asarray(mesh.nodes, dtype=np.float64)
        part_of = _part_of_node(mesh)
        self._sides = (
            _Side(mesh, first_faces, stiffness_mpa, part_of),
            _Side(mesh, second_faces, stiffness_mpa, part_of),
        )
        if np.intersect1d(self._sides[0].body, self._sides[1].body).size:
            raise ValueError("the two surfaces must belong to parts that share no node")

    def forces(self, u_vec: FloatArray, travel_mm: float) -> PartForces:
        """Contact forces in this state. The travel is in the displacements already."""
        del travel_mm
        positions = self._nodes + u_vec.reshape(-1, 3)
        n_dofs = u_vec.size
        force: FloatArray = np.zeros((len(positions), 3), dtype=np.float64)
        stiffness = csr_matrix((n_dofs, n_dofs), dtype=np.float64)
        energy = 0.0
        pressures = []
        for side, other in (self._sides, self._sides[::-1]):
            pressure = np.zeros(side.area.size, dtype=np.float64)
            pressures.append(pressure)
            points, facing = side.points_and_normals(positions)
            # A point inside the other part is also inside the box around it.
            box = positions[other.body]
            near = np.nonzero(
                np.all(
                    (points >= box.min(axis=0)) & (points <= box.max(axis=0)), axis=1
                )
            )[0]
            if near.size == 0:
                continue
            found = other.surface.distance(positions, points[near], facing[near])
            inside = found.distance_mm < 0.0
            if not np.any(inside):
                continue
            found = found.only(inside)
            at = near[found.points]
            depth = found.distance_mm
            facet, point = np.divmod(at, side.area.shape[1])
            here = side.spring_mpa_per_mm[facet]
            there = other.spring_mpa_per_mm[found.facets]
            # What both sides push with, to report. Each does its own half of the work.
            pressure[at] = -0.5 * (here + there) * depth
            half = 0.5 * here * side.area[facet, point]
            energy += 0.5 * float(np.sum(half * depth**2))
            nodes = np.concatenate(
                (side.facets.nodes[facet], other.facets.nodes[found.facets]),
                axis=1,
            )
            shape = side.facets.shape[point]
            moved = np.concatenate((shape, -found.shares), axis=1)
            np.add.at(
                force,
                nodes,
                -(half * depth)[:, None, None]
                * moved[..., None]
                * found.normal[:, None],
            )
            blocks = np.einsum(
                "n,na,nb,ni,nj->nabij",
                half,
                moved,
                moved,
                found.normal,
                found.normal,
                optimize=True,
            ) + found.second_derivatives(shape, half * depth)
            stiffness = stiffness + _spread(blocks, nodes, n_dofs)
        on_first = np.sum(force[self._sides[0].own_nodes], axis=0)
        return PartForces(
            force=force.reshape(-1),
            stiffness=stiffness,
            pressure=pressures[0].reshape(self._sides[0].area.shape),
            press_force_n=float(on_first @ self.unit_direction),
            total_force_n=np.asarray(on_first, dtype=np.float64),
            energy_n_mm=energy,
            other_pressure=pressures[1].reshape(self._sides[1].area.shape),
        )

    def touching_area_mm2(self, forces: ToolForces) -> float:
        """Area of the contact on the first part."""
        return float(np.sum(self._sides[0].area[forces.pressure > 0.0]))

    def nodal_pressure_mpa(self, forces: ToolForces) -> FloatArray:
        """Contact pressure on every node of the mesh, averaged over the facets there."""
        assert isinstance(forces, PartForces)
        first, second = self._sides
        n_nodes = len(self._nodes)
        return pressure_on_nodes(
            first.facets, first.area, forces.pressure, n_nodes
        ) + pressure_on_nodes(
            second.facets, second.area, forces.other_pressure, n_nodes
        )

    def elements_across(self, made: ToolForces) -> float:
        """Width of the contact, at its narrowest, in elements of the coarser side."""
        assert isinstance(made, PartForces)
        return min(
            width_in_elements(
                side.facets.interpolate(self._nodes), side.area, pressure > 0.0
            )
            for side, pressure in zip(
                self._sides, (made.pressure, made.other_pressure), strict=True
            )
        )


def _part_of_node(mesh: CanonicalMesh3D) -> IntArray:
    """Number of the part of every node: what is joined by elements is one part."""
    cells = np.asarray(mesh.cells, dtype=np.int64)
    starts = np.repeat(cells[:, 0], cells.shape[1] - 1)
    joined = coo_matrix(
        (np.ones(len(starts)), (starts, cells[:, 1:].reshape(-1))),
        shape=(len(mesh.nodes),) * 2,
    )
    return np.asarray(connected_components(joined, directed=False)[1], dtype=np.int64)


def _spread(blocks: FloatArray, nodes: IntArray, n_dofs: int) -> csr_matrix:
    """Sum of the matrices ``(n, m, m, 3, 3)`` of ``nodes`` ``(n, m)`` over the mesh."""
    axes = np.arange(3, dtype=np.int64)
    rows = np.broadcast_to(
        3 * nodes[:, :, None, None, None] + axes[:, None], blocks.shape
    )
    cols = np.broadcast_to(3 * nodes[:, None, :, None, None] + axes, blocks.shape)
    return coo_matrix(
        (blocks.reshape(-1), (rows.reshape(-1), cols.reshape(-1))),
        shape=(n_dofs, n_dofs),
    ).tocsr()


@dataclass(frozen=True, slots=True, eq=False)
class ContactZone:
    """Where two parts are closer than some distance, seen along the way they approach."""

    area_mm2: float
    half_width_mm: float  # at its narrowest
    points: FloatArray  # (n, 3) on the first part


class Approach:
    """Two parts that come together along a straight line, before anything deforms."""

    def __init__(
        self,
        first: tuple[FloatArray, IntArray],
        second: tuple[FloatArray, IntArray],
        direction: Sequence[float] | FloatArray,
        *,
        ahead_only: bool = False,
    ) -> None:
        """Each part is its nodes and the facets that may touch.

        ``ahead_only``: the second starts where it is, with free space before it. Otherwise
        it comes from far away.
        """
        z = np.asarray(direction, dtype=np.float64)
        z = z / np.linalg.norm(z)
        side = np.zeros(3, dtype=np.float64)
        side[int(np.argmin(np.abs(z)))] = 1.0
        x = np.cross(z, side)
        x /= np.linalg.norm(x)
        self._turn = np.stack((x, np.cross(z, x), z), axis=1)
        self._first, self._second = (
            (nodes @ self._turn)[facets] for nodes, facets in (first, second)
        )
        here, there = _flattened(self._first), _flattened(self._second)
        ways = np.concatenate(
            (
                _heights(self._second.reshape(-1, 3), here)[1],
                -_heights(self._first.reshape(-1, 3), there)[1],
            )
        )
        if ahead_only:
            ways = ways[ways >= -1.0e-6 * float(np.ptp(first[0], axis=0).max())]
        if ways.size == 0:
            raise ToolMissesPartError(
                "the pressed part passes the other without touching it: aim it at a "
                "point of the face"
            )
        #: How far the second has to move until they touch. Negative: it has to move back.
        self.way_mm = float(np.min(ways))

    def zone(self, depth_mm: float, *, cells: int = 40) -> ContactZone:
        """Where they would overlap if the second went on by ``depth_mm`` past touching."""
        low = np.maximum(self._first.min(axis=(0, 1)), self._second.min(axis=(0, 1)))[
            :2
        ]
        high = np.minimum(self._first.max(axis=(0, 1)), self._second.max(axis=(0, 1)))[
            :2
        ]
        for _ in range(8):
            step = (high - low) / cells
            at = (np.indices((cells, cells)).reshape(2, -1).T + 0.5) * step + low
            grid = np.column_stack((at, np.zeros(len(at))))
            # The first part is met where it lies highest towards the second, and that
            # where it reaches farthest.
            first, second = np.full(len(at), np.inf), np.full(len(at), -np.inf)
            where, height = _heights(grid, _flattened(self._first, (low, high)))
            np.minimum.at(first, where, height)
            where, height = _heights(grid, _flattened(self._second, (low, high)))
            np.maximum.at(second, where, height)
            apart = first - second - self.way_mm
            close = apart <= depth_mm
            if int(np.sum(close)) >= 0.02 * len(at) or not np.any(np.isfinite(apart)):
                break
            # Too few cells to tell its size: look closer.
            near = close if np.any(close) else apart <= np.nanmin(apart)
            low = np.maximum(low, at[near].min(axis=0) - 2.0 * step)
            high = np.minimum(high, at[near].max(axis=0) + 2.0 * step)
        if not np.any(close):
            return ContactZone(0.0, 0.0, np.zeros((0, 3), dtype=np.float64))
        area = float(np.sum(close)) * float(np.prod(step))
        spread = np.cov(at[close].T, bias=True) + np.diag(step**2 / 12.0)
        narrow = math.sqrt(3.0 * float(np.linalg.eigvalsh(np.atleast_2d(spread))[0]))
        return ContactZone(
            area,
            min(narrow * math.sqrt(4.0 / 3.0), math.sqrt(area / math.pi)),
            np.column_stack((at[close], first[close])) @ self._turn.T,
        )


def _flattened(
    facets: FloatArray, box: tuple[FloatArray, FloatArray] | None = None
) -> FloatArray:
    """Flat triangles ``(n, 3, 3)`` for facets ``(F, 3 or 6, 3)``.

    With a ``box`` in x and y, only those that reach into it, and curved ones cut the finer
    the fewer there are.
    """
    pieces = 2
    if box is not None:
        low, high = box
        near = np.all(
            (facets[..., :2].min(axis=1) <= high)
            & (facets[..., :2].max(axis=1) >= low),
            axis=1,
        )
        facets = facets[near]
        pieces = int(np.clip(math.sqrt(4_000 / max(len(facets), 1)), 2, 24))
    if facets.shape[1] == 3:
        return facets
    line = np.arange(pieces + 1)
    i, j = (v.reshape(-1) for v in np.meshgrid(line, line, indexing="ij"))
    kept = i + j <= pieces
    number = np.full((pieces + 1, pieces + 1), -1, dtype=np.int64)
    number[i[kept], j[kept]] = np.arange(int(np.sum(kept)))
    shape = triangle_shape_and_grads(
        True, np.stack((i[kept], j[kept]), axis=1) / float(pieces)
    )[0]
    lower = [
        (number[a, b], number[a + 1, b], number[a, b + 1])
        for a in range(pieces)
        for b in range(pieces - a)
    ]
    upper = [
        (number[a + 1, b], number[a + 1, b + 1], number[a, b + 1])
        for a in range(pieces - 1)
        for b in range(pieces - 1 - a)
    ]
    places = np.einsum("pa,fai->fpi", shape, facets)
    return np.asarray(places[:, np.array(lower + upper)].reshape(-1, 3, 3))


def parts_overlap(first: CanonicalMesh3D, second: CanonicalMesh3D) -> bool:
    """Whether a corner or the middle of an element of one part lies inside the other.

    Inside, a straight line leaves the part once more than it comes in. Parts that only
    touch do not count: a point has to be deeper than a thousandth of the smaller part.
    """
    sizes = [
        np.ptp(np.asarray(m.nodes, dtype=np.float64), axis=0) for m in (first, second)
    ]
    deep = 1.0e-3 * min(float(np.linalg.norm(s)) for s in sizes)
    for whole, other in ((first, second), (second, first)):
        nodes = np.asarray(whole.nodes, dtype=np.float64)
        corners = nodes[np.asarray(whole.surface_triangles, dtype=np.int64)]
        there = np.asarray(other.nodes, dtype=np.float64)
        skin = np.unique(np.asarray(other.surface_triangles, dtype=np.int64))
        middles = there[np.asarray(other.cells, dtype=np.int64)[:, :4]].mean(axis=1)
        points = np.concatenate((there[skin], middles))
        inside = np.ones(len(points), dtype=bool)
        for axis in range(3):
            turn = np.roll(np.arange(3), axis)
            # Beside the edges of the triangles, where a line would count twice.
            line = points[:, turn] + deep * np.asarray((1.7e-3, 2.9e-3, 0.0))
            for sign in (1.0, -1.0):
                where, height = _heights(line, corners[..., turn])
                ahead = np.bincount(
                    where, weights=sign * height > 0.0, minlength=len(points)
                )
                near = np.bincount(
                    where, weights=np.abs(height) < deep, minlength=len(points)
                )
                inside &= (ahead % 2 == 1) & (near == 0)
        if np.any(inside):
            return True
    return False


def _heights(points: FloatArray, corners: FloatArray) -> tuple[IntArray, FloatArray]:
    """Points that have a triangle above or below them, and how far along z it is."""
    which, found = [np.zeros(0, dtype=np.int64)], [np.zeros(0, dtype=np.float64)]
    low, high = corners.min(axis=1), corners.max(axis=1)
    step = max(1, 4_000_000 // max(len(corners), 1))
    e1, e2 = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    # A triangle seen edge on has no height of its own.
    seen = np.abs(det) > 1.0e-9 * np.linalg.norm(np.cross(e1, e2), axis=1)
    for start in range(0, len(points), step):
        some = points[start : start + step]
        p, t = np.nonzero(
            np.all(
                (some[:, None, :2] >= low[None, :, :2])
                & (some[:, None, :2] <= high[None, :, :2]),
                axis=2,
            )
            & seen
        )
        d = some[p, :2] - corners[t, 0, :2]
        s1 = (d[:, 0] * e2[t, 1] - d[:, 1] * e2[t, 0]) / det[t]
        s2 = (e1[t, 0] * d[:, 1] - e1[t, 1] * d[:, 0]) / det[t]
        on = (s1 >= -1.0e-9) & (s2 >= -1.0e-9) & (s1 + s2 <= 1.0 + 1.0e-9)
        height = corners[t, 0, 2] + s1 * e1[t, 2] + s2 * e2[t, 2] - some[p, 2]
        which.append(start + p[on])
        found.append(height[on])
    return np.concatenate(which), np.concatenate(found)


__all__ = (
    "Approach",
    "ContactZone",
    "PartContact3D",
    "PartForces",
    "parts_overlap",
)
