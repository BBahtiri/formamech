"""Built-in push scenario for the batched Newton / Warp coupled rollout.

A rectangular lattice of nodes (the "object", for example a soft pad) is pressed by a
spherical tool that moves straight down on a smooth ramp. Each of the ``B`` environments pushes
a different depth, so one batched run covers a range of loads. The lattice is split into
tetrahedra so the same scene can be handed to a volumetric backend such as Newton, and its
bottom layer is the clamped support.

The scenario exists so the rollout can be run from a form without any file. It is a stand-in
for a real scene (units are mm), not a model of a particular robot or part.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

# Six tetrahedra per lattice cell around the main diagonal (corner 0 -> corner 7); the corner
# index is ``i + 2 * j + 4 * k`` for the offsets (i, j, k) in {0, 1}.
_KUHN: tuple[tuple[int, int, int, int], ...] = (
    (0, 1, 3, 7),
    (0, 1, 5, 7),
    (0, 2, 3, 7),
    (0, 2, 6, 7),
    (0, 4, 5, 7),
    (0, 4, 6, 7),
)


@dataclass(frozen=True, slots=True)
class PushScenario:
    """Lattice, support and tool path of one batched push."""

    nodes_mm: FloatArray  # (N, 3)
    tets: IntArray  # (E, 4)
    fixed_nodes: tuple[int, ...]
    tool_traj_mm: FloatArray  # (T, B, 3) commanded tool centre
    push_depths_mm: FloatArray  # (B,)
    top_z_mm: float
    contact_radius_mm: float


def _lattice(
    grid: tuple[int, int, int], spacing_mm: float
) -> tuple[FloatArray, IntArray]:
    nx, ny, nz = grid
    xs = (np.arange(nx) - 0.5 * (nx - 1)) * spacing_mm
    ys = (np.arange(ny) - 0.5 * (ny - 1)) * spacing_mm
    zs = np.arange(nz) * spacing_mm
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    nodes = np.stack((gx.ravel(), gy.ravel(), gz.ravel()), axis=-1)

    def index(i: int, j: int, k: int) -> int:
        return (i * ny + j) * nz + k

    tets: list[tuple[int, int, int, int]] = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            for k in range(nz - 1):
                corners = [
                    index(i + a, j + b, k + c)
                    for c in (0, 1)
                    for b in (0, 1)
                    for a in (0, 1)
                ]
                for t in _KUHN:
                    quad = [corners[v] for v in t]
                    p = nodes[quad]
                    vol = float(np.linalg.det(p[1:] - p[0]))
                    tets.append(
                        (quad[0], quad[1], quad[2], quad[3])
                        if vol > 0.0
                        else (quad[0], quad[2], quad[1], quad[3])
                    )
    return nodes, np.asarray(tets, dtype=np.int64)


def build_push_scenario(
    *,
    grid_nodes: tuple[int, int, int] = (5, 5, 3),
    spacing_mm: float = 5.0,
    batch_size: int = 8,
    steps: int = 120,
    push_depth_mm: float = 3.0,
    depth_spread: float = 0.5,
    start_gap_mm: float = 6.0,
    contact_radius_mm: float = 10.0,
) -> PushScenario:
    """Build the lattice and the ``(steps + 1, batch_size, 3)`` tool path.

    Environment ``b`` pushes ``push_depth_mm * (1 - depth_spread + 2 * depth_spread * b / (B - 1))``,
    so ``depth_spread = 0.5`` covers half to one and a half times the nominal depth. The deepest
    push must stay below ``spacing_mm``: once the tool reaches the second layer of nodes the
    penalty contact flips direction under the tool and a volumetric object model diverges.
    """
    nx, ny, nz = (int(v) for v in grid_nodes)
    if min(nx, ny, nz) < 2:
        raise ValueError("grid_nodes needs at least 2 nodes along every axis")
    if not all(
        math.isfinite(v) and v > 0.0
        for v in (spacing_mm, push_depth_mm, contact_radius_mm)
    ):
        raise ValueError(
            "spacing_mm, push_depth_mm and contact_radius_mm must be positive"
        )
    if not (0.0 <= depth_spread < 1.0):
        raise ValueError("depth_spread must lie in [0, 1)")
    if not (math.isfinite(start_gap_mm) and start_gap_mm >= 0.0):
        raise ValueError("start_gap_mm must be non-negative")
    if int(batch_size) < 1 or int(steps) < 1:
        raise ValueError("batch_size and steps must be at least 1")

    nodes, tets = _lattice((nx, ny, nz), float(spacing_mm))
    top_z = float(nodes[:, 2].max())
    fixed = tuple(int(i) for i in np.flatnonzero(nodes[:, 2] <= 1.0e-9))

    b = int(batch_size)
    frac = np.linspace(0.0, 1.0, b) if b > 1 else np.full(1, 0.5)
    depths = float(push_depth_mm) * (1.0 - depth_spread + 2.0 * depth_spread * frac)
    if float(depths.max()) >= float(spacing_mm):
        raise ValueError(
            f"the deepest push ({float(depths.max()):.2f} mm) must stay below the node spacing "
            f"({float(spacing_mm):.2f} mm): the contact model loads the top layer of nodes only"
        )
    # The tool centre sits one radius above the surface when it first touches a node.
    z_touch = top_z + float(contact_radius_mm)
    z_start = z_touch + float(start_gap_mm)
    z_end = z_touch - depths  # (B,)
    s = np.linspace(0.0, 1.0, int(steps) + 1)
    ease = 0.5 - 0.5 * np.cos(np.pi * s)  # (T,) smooth start and stop
    z = z_start + ease[:, None] * (z_end[None, :] - z_start)  # (T, B)
    traj = np.zeros((int(steps) + 1, b, 3), dtype=np.float64)
    traj[:, :, 2] = z
    return PushScenario(
        nodes_mm=nodes,
        tets=tets,
        fixed_nodes=fixed,
        tool_traj_mm=traj,
        push_depths_mm=np.asarray(depths, dtype=np.float64),
        top_z_mm=top_z,
        contact_radius_mm=float(contact_radius_mm),
    )


__all__ = ("PushScenario", "build_push_scenario")
