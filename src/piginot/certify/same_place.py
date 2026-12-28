"""Finds the faces of a part again after its shape was changed.

A CAD file gives its faces new numbers whenever the part is changed, so ``face-0004`` of the
old part says nothing about the new one. What stays is where a face lies: the surface that
is bolted down is still bolted down when a pocket is cut elsewhere, or when a corner gets a
radius. :func:`faces_at_same_place` goes by that, for faces of any kind.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from piginot.fem.surface_distance_3d import FacetedSurface
from piginot.geometry.mesh3d import CanonicalMesh3D

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

#: Share of a new face that has to lie on the old one, and share of the old one that has to
#: be there still. Pockets, holes and radii may take the rest.
_MOSTLY = 0.5
#: Two meshes of a flat face lie on each other, up to this over the length of an element.
_APART_FLAT = 1.0e-3
#: Angle in degrees by which the new face may be turned.
_TURNED = 25.0
#: Points of a face that are looked at, about.
_POINTS = 1_000


class NotAtSamePlace(ValueError):
    """A face of the old part is not on the new one, or not to be told from others."""

    def __init__(self, face: str, why: str) -> None:
        super().__init__(f"{face} {why}")
        self.face = face


class _Facets:
    """The flat triangles of some faces, with their normals and points all over them."""

    def __init__(self, mesh: CanonicalMesh3D, tags: Sequence[str]) -> None:
        self.nodes = np.asarray(mesh.nodes, dtype=np.float64)
        ids = [i for tag in tags for i in mesh.semantic_face_tags[tag]]
        self.triangles: IntArray = np.asarray(
            np.asarray(mesh.surface_triangles, dtype=np.int64)[ids], dtype=np.int64
        ).reshape(-1, 3)
        corner = self.nodes[self.triangles]
        flat_points = corner.reshape(-1, 3) if len(corner) else np.zeros((1, 3))
        self.box = flat_points.min(axis=0), flat_points.max(axis=0)
        across = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
        twice = np.linalg.norm(across, axis=1)
        #: Each triangle in equal pieces, so that a coarse mesh says as much as a fine one.
        pieces = min(math.ceil(math.sqrt(_POINTS / max(len(corner), 1))), 12)
        within = _middles(pieces)
        self.points: FloatArray = np.einsum("pc,tcx->tpx", within, corner).reshape(
            -1, 3
        )
        self.owner: IntArray = np.repeat(np.arange(len(corner)), len(within))
        self.normal = across / np.maximum(twice, 1.0e-300)[:, None]
        self.area = 0.5 * twice
        sides = np.linalg.norm(np.roll(corner, -1, axis=1) - corner, axis=2)
        length = float(np.max(sides)) if len(sides) else 0.0
        flat = len(sides) == 0 or bool(
            np.min(self.normal @ self.normal[0]) > 1.0 - 1e-6
        )
        self.flat = flat
        #: How far two facets of a round face are turned against each other, and how far that
        #: takes the face from a mesh of it with other facets: from the middle of one to the
        #: edge of the other.
        self.turned = 0.0 if flat else self._between_facets()
        self.apart = length * max(_APART_FLAT, 0.6 * math.tan(self.turned / 4.0))

    def _between_facets(self) -> float:
        """The largest angle between two triangles that share an edge, at most 60 degrees."""
        sides = np.sort(self.triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2))
        owner = np.repeat(np.arange(len(self.triangles)), 3)
        order = np.lexsort((sides[:, 1], sides[:, 0]))
        sides, owner = sides[order], owner[order]
        shared = np.flatnonzero(np.all(sides[1:] == sides[:-1], axis=1))
        if len(shared) == 0:
            return math.pi / 3.0
        cosine = np.sum(
            self.normal[owner[shared]] * self.normal[owner[shared + 1]], axis=1
        )
        return min(math.acos(float(np.clip(np.min(cosine), -1.0, 1.0))), math.pi / 3.0)

    def share_on(self, other: _Facets) -> float:
        """How much of this area lies on the other one, looking the same way."""
        if len(self.triangles) == 0 or len(other.triangles) == 0:
            return 0.0
        if self.flat != other.flat:
            return 0.0
        # Faces whose boxes are apart share nothing, which saves measuring them.
        reach = max(self.apart, other.apart) + 1.0e-9
        if np.any(self.box[0] > other.box[1] + reach) or np.any(
            other.box[0] > self.box[1] + reach
        ):
            return 0.0
        looks = self.normal[self.owner]
        found = FacetedSurface(other.triangles).distance(
            other.nodes, self.points, -looks
        )
        turned = np.sum(looks[found.points] * other.normal[found.facets], axis=1)
        near = np.abs(found.distance_mm) <= max(self.apart, other.apart)
        may = max(math.radians(_TURNED), self.turned, other.turned)
        here = found.points[near & (turned >= math.cos(may))]
        area = self.area[self.owner]
        return float(np.sum(area[here]) / np.sum(area))


def _middles(n: int) -> FloatArray:
    """Where the middles of the n² equal pieces of a triangle lie, by its three corners."""
    up = [(3 * i + 1, 3 * j + 1) for i in range(n) for j in range(n - i)]
    down = [(3 * i + 2, 3 * j + 2) for i in range(n - 1) for j in range(n - 1 - i)]
    two = np.array(up + down, dtype=np.float64) / (3.0 * n)
    return np.column_stack([1.0 - two.sum(axis=1), two])


class Places:
    """Where the faces of an old part are on a new one, the new faces read once."""

    def __init__(self, before: CanonicalMesh3D, after: CanonicalMesh3D) -> None:
        self.before, self.after = before, after
        self.new = {
            tag: _Facets(after, (tag,)) for tag in sorted(after.semantic_face_tags)
        }

    def of(self, tag: str) -> tuple[str, ...]:
        """The new faces where ``tag`` lies, or :class:`NotAtSamePlace`."""
        if tag not in self.before.semantic_face_tags:
            raise NotAtSamePlace(tag, "is not a face of the part")
        old = _Facets(self.before, (tag,))
        # More than half: a new face can then belong to one old face only.
        found = tuple(
            k for k, facets in self.new.items() if facets.share_on(old) > _MOSTLY
        )
        if found and old.share_on(_Facets(self.after, found)) > _MOSTLY:
            return found
        if any(old.share_on(facets) > _MOSTLY for facets in self.new.values()):
            raise NotAtSamePlace(
                tag, "is one with other faces around it on the changed part"
            )
        raise NotAtSamePlace(tag, "is not at the same place on the changed part")


def faces_at_same_place(
    before: CanonicalMesh3D, tags: Sequence[str], after: CanonicalMesh3D
) -> dict[str, tuple[str, ...]]:
    """The faces of the new part that lie where each of ``tags`` lies on the old one.

    An old face can be in several pieces on the new part. Raises :class:`NotAtSamePlace`
    when less than half of it is there, or when it is now the smaller part of another face.
    """
    places = Places(before, after)
    return {tag: places.of(tag) for tag in tags}


__all__ = ("NotAtSamePlace", "Places", "faces_at_same_place")
