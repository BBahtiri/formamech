"""Finds the faces of a part again after its shape was changed.

A CAD file gives its faces new numbers whenever the part is changed, so ``face-0004`` of the
old part says nothing about the new one. What stays is where a face lies: the surface that
is bolted down is still bolted down when a pocket is cut elsewhere, or when a corner gets a
radius. :func:`faces_at_same_place` goes by that, for faces of any kind.
"""

from __future__ import annotations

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
#: Two meshes of a round face with 16 elements around are this far apart, over the length of
#: an element. Those of a flat face lie on each other.
_APART_ROUND, _APART_FLAT = 0.06, 1.0e-3
#: Cosine of the angle by which the new face may be turned.
_SAME_WAY = 0.9


class NotAtSamePlace(ValueError):
    """A face of the old part is not on the new one, or not to be told from others."""

    def __init__(self, face: str, why: str) -> None:
        super().__init__(f"{face} {why}")
        self.face = face


class _Facets:
    """The flat triangles of some faces, with their middles, normals and areas."""

    def __init__(self, mesh: CanonicalMesh3D, tags: Sequence[str]) -> None:
        self.nodes = np.asarray(mesh.nodes, dtype=np.float64)
        ids = [i for tag in tags for i in mesh.semantic_face_tags[tag]]
        self.triangles: IntArray = np.asarray(
            np.asarray(mesh.surface_triangles, dtype=np.int64)[ids], dtype=np.int64
        ).reshape(-1, 3)
        corner = self.nodes[self.triangles]
        across = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
        twice = np.linalg.norm(across, axis=1)
        self.middle = corner.mean(axis=1)
        self.normal = across / np.maximum(twice, 1.0e-300)[:, None]
        self.area = 0.5 * twice
        sides = np.linalg.norm(np.roll(corner, -1, axis=1) - corner, axis=2)
        length = float(np.max(sides)) if len(sides) else 0.0
        flat = len(sides) == 0 or bool(
            np.min(self.normal @ self.normal[0]) > 1.0 - 1e-6
        )
        self.flat = flat
        self.apart = length * (_APART_FLAT if flat else _APART_ROUND)

    def share_on(self, other: _Facets) -> float:
        """How much of this area lies on the other one, looking the same way."""
        if len(self.triangles) == 0 or len(other.triangles) == 0:
            return 0.0
        if self.flat != other.flat:
            return 0.0
        found = FacetedSurface(other.triangles).distance(
            other.nodes, self.middle, -self.normal
        )
        turned = np.sum(self.normal[found.points] * other.normal[found.facets], axis=1)
        near = np.abs(found.distance_mm) <= max(self.apart, other.apart)
        here = found.points[near & (turned >= _SAME_WAY)]
        return float(np.sum(self.area[here]) / np.sum(self.area))


def faces_at_same_place(
    before: CanonicalMesh3D, tags: Sequence[str], after: CanonicalMesh3D
) -> dict[str, tuple[str, ...]]:
    """The faces of the new part that lie where each of ``tags`` lies on the old one.

    An old face can be in several pieces on the new part. Raises :class:`NotAtSamePlace`
    when less than half of it is there, or when it is now the smaller part of another face.
    """
    new = {tag: _Facets(after, (tag,)) for tag in sorted(after.semantic_face_tags)}
    out: dict[str, tuple[str, ...]] = {}
    for tag in tags:
        if tag not in before.semantic_face_tags:
            raise NotAtSamePlace(tag, "is not a face of the part")
        old = _Facets(before, (tag,))
        # More than half: a new face can then belong to one old face only.
        found = tuple(k for k, facets in new.items() if facets.share_on(old) > _MOSTLY)
        if found and old.share_on(_Facets(after, found)) > _MOSTLY:
            out[tag] = found
            continue
        larger = [k for k, facets in new.items() if old.share_on(facets) > _MOSTLY]
        if larger:
            raise NotAtSamePlace(
                tag, "is one with other faces around it on the changed part"
            )
        raise NotAtSamePlace(tag, "is not at the same place on the changed part")
    return out


__all__ = ("NotAtSamePlace", "faces_at_same_place")
