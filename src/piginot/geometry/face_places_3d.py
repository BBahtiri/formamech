"""Where on a face of a part something can be put, such as a tool or a probe."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from piginot.geometry.mesh3d import CanonicalMesh3D

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class FacePlace:
    """A point on a face, and the outer normal there."""

    point_mm: tuple[float, float, float]
    normal: tuple[float, float, float]
    #: The middle of the face is a hole or a gap, and this is the widest place instead.
    beside_middle: bool


def place_on_face(mesh: CanonicalMesh3D, face_tag: str) -> FacePlace:
    """The middle of a face, or its widest place where the middle is a hole."""
    chosen = list(mesh.semantic_face_tags[face_tag])
    centers, normals, areas = (
        np.asarray(v, dtype=np.float64)[chosen] for v in mesh.surface_geometry()
    )
    corners = np.asarray(mesh.nodes, dtype=np.float64)[
        np.asarray(mesh.surface_triangles, dtype=np.int64)[chosen]
    ]
    middle = (areas @ centers) / float(np.sum(areas))
    near = int(np.argmin(np.linalg.norm(centers - middle, axis=1)))
    # The middle of a bent face can lie beside it.
    middle = middle - float((middle - centers[near]) @ normals[near]) * normals[near]
    outline = _outline(np.asarray(mesh.surface_triangles, dtype=np.int64)[chosen])
    if len(outline) == 0 or _covered(
        corners, middle, normals[near], reach_mm=float(np.sqrt(areas[near]))
    ):
        return _place(middle, normals[near], beside_middle=False)
    ends = np.asarray(mesh.nodes, dtype=np.float64)[outline]
    room = _from_segments(centers, ends)
    # Of places that are equally wide, the one nearest to the middle.
    away = np.linalg.norm(centers - middle, axis=1)
    best = int(np.argmax(room - 1.0e-3 * away))
    return _place(centers[best], normals[best], beside_middle=True)


def _place(point: FloatArray, normal: FloatArray, *, beside_middle: bool) -> FacePlace:
    x, y, z = map(float, point)
    a, b, c = map(float, normal)
    return FacePlace((x, y, z), (a, b, c), beside_middle)


def _covered(
    corners: FloatArray, point: FloatArray, along: FloatArray, *, reach_mm: float
) -> bool:
    """Whether a line through ``point`` meets one of the triangles close to it."""
    e1, e2 = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    to = point - corners[:, 0]
    across = np.cross(np.broadcast_to(along, e2.shape), e2)
    det = np.einsum("ni,ni->n", e1, across)
    facing = np.abs(det) > 1.0e-9 * float(np.max(np.abs(det)))
    det = np.where(facing, det, 1.0)
    other = np.cross(to, e1)
    s = np.einsum("ni,ni->n", to, across) / det
    t = np.einsum("i,ni->n", along, other) / det
    far = np.einsum("ni,ni->n", e2, other) / det
    slack = 1.0e-6
    return bool(
        np.any(
            facing
            & (s >= -slack)
            & (t >= -slack)
            & (s + t <= 1.0 + slack)
            & (np.abs(far) <= reach_mm)
        )
    )


def _outline(triangles: NDArray[np.int64]) -> NDArray[np.int64]:
    """Sides that only one of the triangles has: the outer edge and the holes."""
    sides = np.sort(triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    sides, count = np.unique(sides, axis=0, return_counts=True)
    return np.asarray(sides[count == 1], dtype=np.int64)


def _from_segments(points: FloatArray, ends: FloatArray) -> FloatArray:
    """Distance of every point from the nearest of the segments ``(n, 2, 3)``."""
    start, along = ends[:, 0], ends[:, 1] - ends[:, 0]
    to = points[:, None] - start
    share = np.clip(
        np.einsum("psi,si->ps", to, along) / np.einsum("si,si->s", along, along),
        0.0,
        1.0,
    )
    gone = np.linalg.norm(to - share[..., None] * along, axis=2)
    return np.asarray(np.min(gone, axis=1), dtype=np.float64)


__all__ = ("FacePlace", "place_on_face")
