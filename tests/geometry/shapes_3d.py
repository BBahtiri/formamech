"""Balls, pins, domes and a plate with a gap, made from bricks."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import numpy as np
from numpy.typing import NDArray

from piginot.geometry.mesh3d import CanonicalMesh3D, make_brick_tet4_mesh

FloatArray = NDArray[np.float64]


def moved(
    mesh: CanonicalMesh3D, to: Callable[[FloatArray], FloatArray]
) -> CanonicalMesh3D:
    """The mesh with its nodes sent elsewhere."""
    nodes = to(np.asarray(mesh.nodes, dtype=np.float64))
    return replace(mesh, nodes=tuple(map(tuple, nodes.tolist())))


def ball(radius_mm: float, n: int) -> CanonicalMesh3D:
    """Around the origin, with six faces of ``n`` by ``n`` squares."""

    def onto(p: FloatArray) -> FloatArray:
        p = p - 1.0
        far = np.linalg.norm(p, axis=1)
        return p * (np.abs(p).max(axis=1) / np.where(far > 0.0, far, 1.0))[:, None]

    return moved(
        make_brick_tet4_mesh(2.0, 2.0, 2.0, n, n, n), lambda p: radius_mm * onto(p)
    )


def pin(radius_mm: float, height_mm: float, n: int) -> CanonicalMesh3D:
    """Along z, with ``4 n`` edges around it. Its round side is four faces."""

    def onto(p: FloatArray) -> FloatArray:
        flat = p[:, :2] - 1.0
        far = np.linalg.norm(flat, axis=1)
        share = np.abs(flat).max(axis=1) / np.where(far > 0.0, far, 1.0)
        return np.column_stack((radius_mm * flat * share[:, None], p[:, 2]))

    return moved(make_brick_tet4_mesh(2.0, 2.0, height_mm, n, n, 3), onto)


def dome(
    radius_mm: float, width_mm: float, height_mm: float, n: int, layers: int = 2
) -> CanonicalMesh3D:
    """A block that stands on ``z_min`` with its top in the middle of a round ``z_max``."""

    def onto(p: FloatArray) -> FloatArray:
        beside = np.sum((p[:, :2] - 0.5 * width_mm) ** 2, axis=1)
        drop = radius_mm - np.sqrt(radius_mm**2 - beside)
        return np.column_stack((p[:, :2], p[:, 2] * (1.0 - drop / height_mm)))

    return moved(
        make_brick_tet4_mesh(width_mm, width_mm, height_mm, n, n, layers), onto
    )


def plate_with_gap(
    x_mm: tuple[float, float], y_mm: tuple[float, float]
) -> CanonicalMesh3D:
    """A plate of 40 by 20 by 4 mm whose ``z_max`` leaves out a rectangle."""
    mesh = make_brick_tet4_mesh(40.0, 20.0, 4.0, 20, 10, 1)
    centers = np.asarray(mesh.surface_geometry()[0])
    inside = (np.abs(centers[:, 0] - np.mean(x_mm)) < 0.5 * np.ptp(x_mm)) & (
        np.abs(centers[:, 1] - np.mean(y_mm)) < 0.5 * np.ptp(y_mm)
    )
    top = mesh.semantic_face_tags["z_max"]
    return replace(
        mesh,
        semantic_face_tags={
            **mesh.semantic_face_tags,
            "z_max": tuple(i for i in top if not inside[i]),
        },
    )
