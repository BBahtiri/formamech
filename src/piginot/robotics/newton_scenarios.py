"""Push scenarios for the batched Newton / Warp coupled rollout.

Two scenes share one tool path. ``build_push_scenario`` is a built-in rectangular lattice of
nodes (the "object", for example a soft pad) pressed by a spherical tool that moves straight down
on a smooth ramp, so the rollout can be run from a form without any file. Each of the ``B``
environments pushes a different depth, so one batched run covers a range of loads. The lattice
is split into tetrahedra so the same scene can be handed to a volumetric backend such as Newton,
and its bottom layer is the clamped support.

``build_part_push_scenario`` puts the same tool onto a tetrahedral mesh of the user's own part
instead (units are mm): the bottom of the part is clamped, the tool comes down from above, and the
contact acts on the upward-facing surface nodes only. Neither scene is a model of a particular
robot, and the contact is a penalty force, so what it shows is how much coupling matters for a
controller, in simulation only.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from piginot.contracts.units import Unit

if TYPE_CHECKING:
    from piginot.geometry.mesh3d import CanonicalMesh3D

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
    """Object mesh, support and tool path of one batched push.

    ``contact_nodes`` is ``None`` when the tool may load every node it overlaps (the lattice),
    and otherwise the indices of the only nodes that can take contact (the upward-facing surface
    of a part). ``top_z_mm`` is the height at which the tool first touches the object.
    """

    nodes_mm: FloatArray  # (N, 3)
    tets: IntArray  # (E, 4)
    fixed_nodes: tuple[int, ...]
    tool_traj_mm: FloatArray  # (T, B, 3) commanded tool centre
    push_depths_mm: FloatArray  # (B,)
    top_z_mm: float
    contact_radius_mm: float
    contact_nodes: IntArray | None = None
    contact_point_mm: tuple[float, float, float] | None = None
    edge_length_mm: float | None = None
    support_z_mm: float | None = None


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


def _tool_path(
    touch_z_mm: float,
    contact_radius_mm: float,
    start_gap_mm: float,
    depths_mm: FloatArray,
    steps: int,
    xy_mm: tuple[float, float],
) -> FloatArray:
    """``(steps + 1, B, 3)`` tool-centre path: straight down, eased at both ends.

    The tool centre sits one radius above the surface when it first touches a node, starts
    ``start_gap_mm`` higher and ends ``depths_mm`` below that touching height.
    """
    z_touch = touch_z_mm + contact_radius_mm
    z_start = z_touch + start_gap_mm
    z_end = z_touch - depths_mm  # (B,)
    s = np.linspace(0.0, 1.0, steps + 1)
    ease = 0.5 - 0.5 * np.cos(np.pi * s)  # (T,) smooth start and stop
    z = z_start + ease[:, None] * (z_end[None, :] - z_start)  # (T, B)
    traj = np.zeros((steps + 1, int(depths_mm.shape[0]), 3), dtype=np.float64)
    traj[:, :, 0] = xy_mm[0]
    traj[:, :, 1] = xy_mm[1]
    traj[:, :, 2] = z
    return traj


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
    depths = np.asarray(
        float(push_depth_mm) * (1.0 - depth_spread + 2.0 * depth_spread * frac),
        dtype=np.float64,
    )
    if float(depths.max()) >= float(spacing_mm):
        raise ValueError(
            f"the deepest push ({float(depths.max()):.2f} mm) must stay below the node spacing "
            f"({float(spacing_mm):.2f} mm): the contact model loads the top layer of nodes only"
        )
    traj = _tool_path(
        top_z,
        float(contact_radius_mm),
        float(start_gap_mm),
        depths,
        int(steps),
        (0.0, 0.0),
    )
    return PushScenario(
        nodes_mm=nodes,
        tets=tets,
        fixed_nodes=fixed,
        tool_traj_mm=traj,
        push_depths_mm=np.asarray(depths, dtype=np.float64),
        top_z_mm=top_z,
        contact_radius_mm=float(contact_radius_mm),
    )


_UNIT_TO_MM = {Unit.MM: 1.0, Unit.CM: 10.0, Unit.M: 1000.0}
# A surface triangle counts as upward-facing when its outward normal has at least this z component.
_UPWARD_NORMAL_Z = 0.2


def part_arrays_from_mesh(
    mesh: CanonicalMesh3D,
) -> tuple[FloatArray, IntArray, IntArray]:
    """Nodes in mm, ``(E, 4)`` tetrahedra and surface triangles of a project mesh.

    Quadratic tetrahedra are reduced to their four corner nodes (the Newton solver is linear)
    and the nodes are renumbered to drop the mid-side nodes. Hexahedra are refused: the volumetric
    backend needs tetrahedra.
    """
    from piginot.geometry.mesh3d import CellType3D

    scale = _UNIT_TO_MM.get(Unit(mesh.unit))
    if scale is None:
        raise ValueError(f"cannot use a mesh in unit {mesh.unit!r}; use mm, cm or m")
    if mesh.cell_type is CellType3D.HEX8:
        raise ValueError(
            "the co-simulation needs a tetrahedral mesh (tet4 or tet10); this part is meshed with "
            "hexahedra. Mesh it again with tetrahedra on the Geometry page."
        )
    nodes = np.asarray(mesh.nodes, dtype=np.float64) * scale
    cells = np.asarray(mesh.cells, dtype=np.int64)[:, :4]
    used = np.unique(cells)
    remap = np.full(nodes.shape[0], -1, dtype=np.int64)
    remap[used] = np.arange(used.size, dtype=np.int64)
    tris = remap[np.asarray(mesh.surface_triangles, dtype=np.int64).reshape(-1, 3)]
    if tris.size and bool((tris < 0).any()):
        raise ValueError("a surface triangle uses a node that no tetrahedron uses")
    return nodes[used], remap[cells], tris


def part_contact_damping_n_s_per_mm(
    edge_length_mm: float, dt_s: float, density_kg_m3: float = 1000.0
) -> float:
    """Contact damping a part's surface nodes can carry when the contact is applied once per step.

    The contact force acts for a whole coupling step on a node whose mass is about
    ``density * h^3``. A damping ``c`` changes that node's velocity by ``c dt / m`` of the relative
    velocity, so ``c = m / dt`` would stop it dead in one step and anything above that reverses it.
    Half of that is returned, in N s/mm. The default of the built-in lattice (0.04 N s/mm) is
    orders of magnitude above this for millimetre-sized elements and throws a Newton solid apart.
    """
    if not (edge_length_mm > 0.0 and dt_s > 0.0 and density_kg_m3 > 0.0):
        raise ValueError("edge_length_mm, dt_s and density_kg_m3 must be positive")
    node_mass_kg = density_kg_m3 * (edge_length_mm * 1.0e-3) ** 3
    return 0.5 * node_mass_kg / dt_s * 1.0e-3  # N s/m -> N s/mm


def build_part_push_scenario(
    nodes_mm: FloatArray,
    tets: IntArray,
    surface_triangles: IntArray,
    *,
    batch_size: int = 8,
    steps: int = 120,
    push_depth_mm: float | None = None,
    depth_spread: float = 0.5,
    start_gap_mm: float | None = None,
    contact_radius_mm: float | None = None,
    support_height_fraction: float = 0.1,
    contact_xy_mm: Sequence[float] | None = None,
) -> PushScenario:
    """Press a sphere onto the top of a tetrahedral part clamped at its bottom.

    The part is pressed from above (+z): the nodes in the lowest ``support_height_fraction`` of
    its height are the clamped support, and the sphere comes straight down over ``contact_xy_mm``
    (default: the top-surface node nearest the centre of the top layer) to the highest
    upward-facing surface point within one element length of it. Only upward-facing surface
    nodes take contact, so the sphere cannot load the inside, the walls or the underside.

    Every length the caller leaves out follows the surface element length ``h`` (the median edge
    of the surface triangles): the sphere radius is ``2 h``, the nominal push ``h / 4`` and the
    start gap ``h``. As in the lattice, the deepest push must stay below ``h``: the contact loads
    the surface nodes only, and a deeper sphere flips the contact direction under it.
    """
    nodes = np.asarray(nodes_mm, dtype=np.float64)
    cells = np.asarray(tets, dtype=np.int64)
    tris = np.asarray(surface_triangles, dtype=np.int64)
    if nodes.ndim != 2 or nodes.shape[1] != 3 or not bool(np.isfinite(nodes).all()):
        raise ValueError("nodes_mm must be a finite (N, 3) array")
    if cells.ndim != 2 or cells.shape[1] != 4 or cells.shape[0] < 1:
        raise ValueError("tets must have shape (E, 4) with at least one tetrahedron")
    if tris.ndim != 2 or tris.shape[1] != 3 or tris.shape[0] < 1:
        raise ValueError("surface_triangles must have shape (M, 3) with M >= 1")
    if int(batch_size) < 1 or int(steps) < 1:
        raise ValueError("batch_size and steps must be at least 1")
    if not (0.0 <= depth_spread < 1.0):
        raise ValueError("depth_spread must lie in [0, 1)")
    if not (0.0 < support_height_fraction <= 0.5):
        raise ValueError("support_height_fraction must lie in (0, 0.5]")

    z_min = float(nodes[:, 2].min())
    height = float(nodes[:, 2].max()) - z_min
    if not height > 0.0:
        raise ValueError("the part has no height along z")

    # Outward orientation: a closed surface has positive enclosed volume, otherwise flip it.
    pa, pb, pc = nodes[tris[:, 0]], nodes[tris[:, 1]], nodes[tris[:, 2]]
    if float(np.einsum("ij,ij->i", pa, np.cross(pb, pc)).sum()) < 0.0:
        tris = tris[:, (0, 2, 1)]
        pb, pc = pc, pb
    normals = np.cross(pb - pa, pc - pa)
    lengths = np.linalg.norm(normals, axis=1)
    ok = lengths > 0.0
    up = np.zeros(tris.shape[0], dtype=bool)
    up[ok] = normals[ok, 2] / lengths[ok] > _UPWARD_NORMAL_Z
    if not bool(up.any()):
        raise ValueError(
            "the part has no upward-facing surface for the tool to press on"
        )
    skin = np.unique(tris[up])  # indices of upward-facing surface nodes

    edges = np.concatenate(
        (pb - pa, pc - pb, pa - pc), axis=0
    )  # every surface edge, once per adjacent triangle
    h = float(np.median(np.linalg.norm(edges, axis=1)))
    if not h > 0.0:
        raise ValueError("the surface has zero-length edges")

    skin_xyz = nodes[skin]
    if contact_xy_mm is None:
        top = skin_xyz[:, 2] >= float(skin_xyz[:, 2].max()) - 0.1 * height
        top_xy = skin_xyz[top, :2]
        pick = int(np.argmin(np.linalg.norm(top_xy - top_xy.mean(axis=0), axis=1)))
        xy = (float(top_xy[pick, 0]), float(top_xy[pick, 1]))
    else:
        if len(contact_xy_mm) != 2 or not all(
            math.isfinite(float(v)) for v in contact_xy_mm
        ):
            raise ValueError("contact_xy_mm must be two finite numbers [x, y]")
        xy = (float(contact_xy_mm[0]), float(contact_xy_mm[1]))
    horizontal = np.linalg.norm(skin_xyz[:, :2] - np.asarray(xy), axis=1)
    near = horizontal <= h
    if not bool(near.any()):
        raise ValueError(
            f"contact_xy_mm {list(xy)} is not over the part: the nearest upward-facing surface "
            f"node is {float(horizontal.min()):.3g} mm away (surface element length {h:.3g} mm)"
        )
    touch_z = float(skin_xyz[near, 2].max())

    radius = 2.0 * h if contact_radius_mm is None else float(contact_radius_mm)
    gap = h if start_gap_mm is None else float(start_gap_mm)
    nominal = 0.25 * h if push_depth_mm is None else float(push_depth_mm)
    if not all(math.isfinite(v) and v > 0.0 for v in (radius, nominal)):
        raise ValueError("contact_radius_mm and push_depth_mm must be positive")
    if not (math.isfinite(gap) and gap >= 0.0):
        raise ValueError("start_gap_mm must be non-negative")
    b = int(batch_size)
    frac = np.linspace(0.0, 1.0, b) if b > 1 else np.full(1, 0.5)
    depths = np.asarray(
        nominal * (1.0 - depth_spread + 2.0 * depth_spread * frac), dtype=np.float64
    )
    deepest = float(depths.max())
    if deepest >= h:
        raise ValueError(
            f"the deepest push ({deepest:.3g} mm) must stay below the surface element length "
            f"({h:.3g} mm): the contact loads the surface nodes only. Use a push depth of at most "
            f"{h / (1.0 + depth_spread):.3g} mm at this depth spread, or mesh the part more finely."
        )

    support_z = z_min + support_height_fraction * height
    fixed = np.flatnonzero(nodes[:, 2] <= support_z + 1.0e-9 * height)
    if fixed.size < 3 or fixed.size >= nodes.shape[0]:
        raise ValueError(
            f"the clamped bottom has {int(fixed.size)} of {nodes.shape[0]} nodes; raise "
            "support_height_fraction or mesh the part more finely"
        )
    if deepest >= touch_z - support_z:
        raise ValueError(
            f"the deepest push ({deepest:.3g} mm) reaches the clamped bottom: the part under the "
            f"tool is only {touch_z - support_z:.3g} mm above it. Push less deep or lower "
            "support_height_fraction."
        )

    traj = _tool_path(touch_z, radius, gap, depths, int(steps), xy)
    return PushScenario(
        nodes_mm=nodes,
        tets=cells,
        fixed_nodes=tuple(int(i) for i in fixed),
        tool_traj_mm=traj,
        push_depths_mm=np.asarray(depths, dtype=np.float64),
        top_z_mm=touch_z,
        contact_radius_mm=radius,
        contact_nodes=skin.astype(np.int64),
        contact_point_mm=(xy[0], xy[1], touch_z),
        edge_length_mm=h,
        support_z_mm=support_z,
    )


__all__ = (
    "PushScenario",
    "build_part_push_scenario",
    "build_push_scenario",
    "part_arrays_from_mesh",
    "part_contact_damping_n_s_per_mm",
)
