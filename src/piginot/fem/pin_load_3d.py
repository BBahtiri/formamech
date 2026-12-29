"""The push of a pin or a bolt on the faces of a hole.

A force that is spread evenly over a hole pulls along the hole at its sides, which no pin can
do, and it stops short at the edge of the face, where the stress of the model then grows with
every finer mesh. A pin only presses: its pressure is highest where the wall faces the force
and falls to nothing where the wall lies along it. Here it falls with the cosine of that angle,
the usual bearing load of CAD/CAE tools.

The faces of one hole are one load: pin faces that touch and push the same way are taken
together, and their pressure adds up to the sum of their forces.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Final

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from piginot.fem.backend_3d import TractionBC3D
    from piginot.geometry.mesh3d import CanonicalMesh3D

FloatArray = NDArray[np.float64]

#: Pin faces push the same way when the cosine of the angle between their forces is this high.
_SAME_WAY: Final = 0.999
#: The share of a pin's force that its pressure may leave over, to be spread evenly: a force
#: that leans along the hole. More than this means that the faces do not take that force.
MOST_LEFT_OVER: Final = 0.25
#: A wall is round when its normals spread this far, as a share of its area, in two
#: directions. A flat face spreads in one.
_ROUND: Final = 0.05


def _areas_and_normals(
    nodes: FloatArray, triangles: NDArray[np.int64]
) -> tuple[FloatArray, FloatArray]:
    """Area and outward normal of surface triangles, which are wound to point out."""
    corners = nodes[triangles]
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    length = np.linalg.norm(cross, axis=1)
    return 0.5 * length, cross / np.maximum(length, 1.0e-300)[:, None]


def pin_loads(
    mesh: CanonicalMesh3D, loads: Sequence[TractionBC3D]
) -> list[dict[int, dict[int, FloatArray]]]:
    """The traction (MPa) on every surface triangle of the pin loads, one entry for each pin.

    An entry maps the index of a load in ``loads`` to the traction on each of its triangles.
    Raises ``ValueError`` where the faces cannot take a force the way a pin would give it.
    """
    pinned = [k for k, bc in enumerate(loads) if bc.pin]
    if not pinned:
        return []
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    triangles = np.asarray(mesh.surface_triangles, dtype=np.int64)
    ids: dict[int, NDArray[np.int64]] = {}
    normals: dict[int, FloatArray] = {}
    areas: dict[int, FloatArray] = {}
    force: dict[int, FloatArray] = {}
    for k in pinned:
        ids[k] = np.asarray(
            [i for tag in loads[k].face_tags for i in mesh.semantic_face_tags[tag]],
            dtype=np.int64,
        )
        areas[k], normals[k] = _areas_and_normals(nodes, triangles[ids[k]])
        force[k] = np.asarray(loads[k].traction_mpa, dtype=np.float64) * areas[k].sum()

    pins = [k for k in pinned if np.linalg.norm(force[k]) > 0.0]
    group = {k: k for k in pins}

    def root(k: int) -> int:
        while group[k] != k:
            group[k] = group[group[k]]
            k = group[k]
        return k

    way = {k: force[k] / np.linalg.norm(force[k]) for k in pins}
    at = {k: np.unique(triangles[ids[k]]) for k in pins}
    for i, k in enumerate(pins):
        for other in pins[i + 1 :]:
            if (
                way[k] @ way[other] > _SAME_WAY
                and np.intersect1d(at[k], at[other]).size
            ):
                group[root(other)] = root(k)

    out: list[dict[int, dict[int, FloatArray]]] = []
    for first in sorted({root(k) for k in pins}):
        members = [k for k in pins if root(k) == first]
        total = np.sum([force[k] for k in members], axis=0)
        size = float(np.linalg.norm(total))
        along = total / size
        normal = np.concatenate([normals[k] for k in members])
        area = np.concatenate([areas[k] for k in members])
        faces = ", ".join(tag for k in members for tag in loads[k].face_tags)
        # Where the wall faces the force, the pin lies against it.
        against = np.maximum(-(normal @ along), 0.0)
        takes = float(np.sum(area * against**2))
        if not takes > 1.0e-6 * float(area.sum()):
            raise ValueError(
                f"a pin cannot push {faces} that way: no part of the wall faces the "
                "force. Select the side of the hole that the pin presses on, or the "
                "whole hole, and check the direction of the force."
            )
        traction = -(size / takes) * against[:, None] * normal
        left = total - np.sum(area[:, None] * traction, axis=0)
        if float(np.linalg.norm(left)) > MOST_LEFT_OVER * size:
            share = float(np.linalg.norm(left)) / size
            raise ValueError(
                f"a pin pressing on {faces} cannot give the force that is stated: "
                f"{share:.0%} of it would be left over. A pin presses across its axis, "
                "on the side that faces the force: select every face of the hole."
            )
        traction += left / float(area.sum())
        entry: dict[int, dict[int, FloatArray]] = {}
        start = 0
        for k in members:
            entry[k] = {int(tri): traction[start + j] for j, tri in enumerate(ids[k])}
            start += len(ids[k])
        out.append(entry)
    return out


def pin_axis(mesh: CanonicalMesh3D, loads: Sequence[TractionBC3D]) -> FloatArray | None:
    """The axis of the hole that takes the largest pin force, or None without such a hole.

    A load that is turned around this axis stays as much across the hole as it was, so a
    pin can still give it. None for pin faces that are not round.
    """
    pins = pin_loads(mesh, loads)
    if not pins:
        return None
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    surface = np.asarray(mesh.surface_triangles, dtype=np.int64)
    walls: list[tuple[float, FloatArray, FloatArray]] = []
    for pin in pins:
        ids = [tri for each in pin.values() for tri in each]
        area, normal = _areas_and_normals(nodes, surface[ids])
        push = np.stack([t for each in pin.values() for t in each.values()])
        walls.append((float(np.linalg.norm(area @ push)), area, normal))
    _, area, normal = max(walls, key=lambda wall: wall[0])
    spread, ways = np.linalg.eigh((normal * area[:, None]).T @ normal)
    if not spread[1] > _ROUND * float(area.sum()):
        return None
    axis = np.asarray(ways[:, 0], dtype=np.float64)
    return axis if axis[np.argmax(np.abs(axis))] > 0.0 else -axis


__all__ = ("MOST_LEFT_OVER", "pin_axis", "pin_loads")
