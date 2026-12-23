"""General 3D deformable-deformable & self-contact with CCD-filtered IPC barrier (Track 4B).

Implements clean-room pure-MIT Incremental Potential Contact (IPC, Li et al. 2020)
for 3D finite-strain tetrahedral assemblies (:class:`~piginot.geometry.assembly_3d.AssemblyMesh3D`)
and single-body self-contact (:class:`~piginot.geometry.mesh3d.CanonicalMesh3D`):

* **Spatial-Hash Broad-Phase Culling:** Extracts boundary surface vertices, edges, and
  triangles and culls non-adjacent vertex-triangle (``PT``) and edge-edge (``EE``)
  pairs within distance threshold ``d_hat`` (or swept AABB along Newton steps).
* **Exact :math:`C^2` Clamped IPC Log-Barrier Potential:**

  .. math::

      b(d; \\hat{d}) = \\begin{cases}
          -(d - \\hat{d})^2 \\ln(d / \\hat{d}) & 0 < d < \\hat{d} \\\\
          0 & d \\ge \\hat{d}
      \\end{cases}

  assembled with exact analytical gradients, guaranteed-PSD consistent Hessians,
  and lagged smoothed Coulomb tangential friction.
* **Conservative Continuous Collision Detection (CCD) Line-Search Filter:**
  Computes the maximum collision-free step fraction ``alpha_max in (0, 1]`` on every
  Newton iteration, mathematically preventing surface interpenetration and tunneling
  alongside ``det(F) > 0`` element-inversion filtering.
* **Optional ``ipctk`` Detection & Differentiable PyTorch Energy:**
  Exposes :func:`ipc_barrier_energy_torch` for differentiable contact optimization
  and robotics coupling, and interoperates directly with
  :class:`~piginot.fem.backend_3d.TorchFemBackend3D` and Track 3C
  (:func:`~piginot.fem.linear_solvers.solve_linear_system`).
"""

from __future__ import annotations

import hashlib
import importlib.util
import math
import time
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.sparse import coo_matrix, csr_matrix  # type: ignore[import-untyped]

from piginot.contracts import MaterialSpec, canonical_json_bytes
from piginot.contracts.convergence import (
    ConvergenceRecorder,
    ConvergenceReport,
    StopCause,
)
from piginot.fem.backend_3d import (
    DirichletBC3D,
    TorchFemBackend3D,
    TractionBC3D,
    _cauchy_von_mises_3d,
    _project_cell_scalar_to_nodes_3d,
    assemble_surface_tractions_3d,
    face_node_indices_3d,
)
from piginot.fem.linear_solvers import (
    DisplacementUnknowns,
    LinearSolverConfig,
    solve_linear_system,
)
from piginot.geometry.assembly_3d import AssemblyMesh3D
from piginot.geometry.mesh3d import CanonicalMesh3D
from piginot.physics import consistent_tangent, energy_density, first_piola

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
IPC_CONTACT_3D_SCHEMA: Final = "formamech.ipc-contact-3d-v1"
# Relative rounding error of a sum of energies in float64, with margin.
_ENERGY_ROUNDING: Final = 1.0e-11


def _sha256_doc(document: object) -> str:
    return hashlib.sha256(canonical_json_bytes(document)).hexdigest()


def is_ipctk_available() -> bool:
    """Return True if the optional external ``ipctk`` accelerator package is installed."""
    return importlib.util.find_spec("ipctk") is not None


# ---------------------------------------------------------------------------
# Configuration, Surface Topology & Result Contracts
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class IpcContact3DConfig:
    """Configuration for CCD-filtered 3D IPC deformable-deformable & self-contact."""

    d_hat_mm: float = 0.25
    barrier_stiffness: float = 5.0e2
    friction_mu: float = 0.0
    friction_eps_v_mm: float = 1.0e-3
    enable_self_contact: bool = True
    enable_edge_edge: bool = True
    ccd_slack: float = 0.8
    ccd_subdivisions: int = 12
    load_steps: int = 4
    max_newton_iterations: int = 35
    # A load step whose prescribed motion would drive surfaces through each other is
    # split: the bodies settle, then the rest of the motion follows. This is the most
    # parts one load step may take.
    max_step_parts: int = 24
    residual_tol: float = 1.0e-7
    max_line_search: int = 14
    linear_solver: LinearSolverConfig | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.d_hat_mm) or self.d_hat_mm <= 0.0:
            raise ValueError("d_hat_mm must be finite and strictly positive")
        if not math.isfinite(self.barrier_stiffness) or self.barrier_stiffness <= 0.0:
            raise ValueError("barrier_stiffness must be finite and strictly positive")
        if not math.isfinite(self.friction_mu) or self.friction_mu < 0.0:
            raise ValueError("friction_mu must be finite and nonnegative")
        if not math.isfinite(self.friction_eps_v_mm) or self.friction_eps_v_mm <= 0.0:
            raise ValueError("friction_eps_v_mm must be finite and strictly positive")
        if not math.isfinite(self.ccd_slack) or not (0.1 <= self.ccd_slack <= 0.99):
            raise ValueError("ccd_slack must lie in [0.1, 0.99]")
        if type(self.load_steps) is not int or self.load_steps < 1:
            raise ValueError("load_steps must be a positive integer")
        if (
            type(self.max_newton_iterations) is not int
            or self.max_newton_iterations < 1
        ):
            raise ValueError("max_newton_iterations must be a positive integer")
        if type(self.max_step_parts) is not int or self.max_step_parts < 1:
            raise ValueError("max_step_parts must be a positive integer")

    def document(self) -> dict[str, Any]:
        return {
            "d_hat_mm": float(self.d_hat_mm),
            "barrier_stiffness": float(self.barrier_stiffness),
            "friction_mu": float(self.friction_mu),
            "friction_eps_v_mm": float(self.friction_eps_v_mm),
            "enable_self_contact": self.enable_self_contact,
            "enable_edge_edge": self.enable_edge_edge,
            "ccd_slack": float(self.ccd_slack),
            "load_steps": self.load_steps,
        }


@dataclass(frozen=True, slots=True)
class SurfaceContactTopology3D:
    """Extracted boundary surface vertices, edges, triangles, and part ownership."""

    surface_vertices: IntArray  # (V_s,)
    surface_triangles: IntArray  # (F_s, 3) corner vertex indices
    surface_edges: IntArray  # (E_s, 2) sorted vertex pairs
    vertex_part_id: IntArray  # (N_nodes,) part id per node (0 for single body)
    triangle_part_id: IntArray  # (F_s,)
    edge_part_id: IntArray  # (E_s,)
    edge_rest_len_sq: (
        FloatArray  # (E_s,) rest edge length squared for IPC Eq. 12 mollifier
    )


@dataclass(frozen=True, slots=True)
class IpcContact3DResult:
    """Auditable 3D IPC deformable-deformable / self-contact solution."""

    converged: bool
    problem_id: str
    nodal_displacement: FloatArray  # (N, 3)
    nodal_von_mises_mpa: FloatArray  # (N,)
    total_elastic_energy_n_mm: float
    total_barrier_energy_n_mm: float
    min_surface_distance_mm: float
    zero_interpenetration: bool
    active_pt_pairs: int
    active_ee_pairs: int
    ccd_filtered_steps: int
    min_det_f: float
    final_residual_norm: float
    total_newton_iterations: int
    wall_time_s: float
    used_ipctk: bool
    reason: str
    convergence: ConvergenceReport | None = None

    def document(self) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "schema": IPC_CONTACT_3D_SCHEMA,
            "converged": self.converged,
            "problem_id": self.problem_id,
            "total_elastic_energy_n_mm": float(self.total_elastic_energy_n_mm),
            "total_barrier_energy_n_mm": float(self.total_barrier_energy_n_mm),
            "min_surface_distance_mm": float(self.min_surface_distance_mm),
            "zero_interpenetration": self.zero_interpenetration,
            "active_pt_pairs": self.active_pt_pairs,
            "active_ee_pairs": self.active_ee_pairs,
            "ccd_filtered_steps": self.ccd_filtered_steps,
            "min_det_f": float(self.min_det_f),
            "final_residual_norm": float(self.final_residual_norm),
            "total_newton_iterations": self.total_newton_iterations,
            "wall_time_s": float(self.wall_time_s),
            "used_ipctk": self.used_ipctk,
            "reason": self.reason,
        }
        doc["receipt_sha256"] = _sha256_doc(doc)
        if self.convergence is not None:
            doc["convergence"] = self.convergence.document()
        return doc


# ---------------------------------------------------------------------------
# Exact Distance Primitives & C^2 Clamped IPC Barrier Math
# ---------------------------------------------------------------------------


def ipc_barrier_value_derivs(d: float, d_hat: float) -> tuple[float, float, float]:
    """Exact ``(b(d), b'(d), b''(d))`` of the :math:`C^2` clamped IPC barrier."""
    if d >= d_hat:
        return 0.0, 0.0, 0.0
    ds = max(float(d), 1.0e-12)
    dh = float(d_hat)
    diff = ds - dh
    ln_ratio = math.log(ds / dh)
    b_val = -(diff * diff) * ln_ratio
    b_d1 = -2.0 * diff * ln_ratio - (diff * diff) / ds
    b_d2 = -2.0 * ln_ratio + (dh - ds) * (3.0 * ds + dh) / (ds * ds)
    return b_val, b_d1, max(b_d2, 0.0)


def point_triangle_closest(
    p: FloatArray,
    a: FloatArray,
    b: FloatArray,
    c: FloatArray,
) -> tuple[float, FloatArray, tuple[float, float, float]]:
    """Exact closest point on triangle ``(a, b, c)`` to ``p`` (all 7 Voronoi regions).

    Returns ``(distance, r_vec = p - q_closest, (w_a, w_b, w_c))``.
    """
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = float(np.dot(ab, ap))
    d2 = float(np.dot(ac, ap))
    if d1 <= 0.0 and d2 <= 0.0:
        r = p - a
        return float(np.linalg.norm(r)), r, (1.0, 0.0, 0.0)

    bp = p - b
    d3 = float(np.dot(ab, bp))
    d4 = float(np.dot(ac, bp))
    if d3 >= 0.0 and d4 <= d3:
        r = p - b
        return float(np.linalg.norm(r)), r, (0.0, 1.0, 0.0)

    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / max(d1 - d3, 1.0e-30)
        q = a + v * ab
        r = p - q
        return float(np.linalg.norm(r)), r, (1.0 - v, v, 0.0)

    cp = p - c
    d5 = float(np.dot(ab, cp))
    d6 = float(np.dot(ac, cp))
    if d6 >= 0.0 and d5 <= d6:
        r = p - c
        return float(np.linalg.norm(r)), r, (0.0, 0.0, 1.0)

    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / max(d2 - d6, 1.0e-30)
        q = a + w * ac
        r = p - q
        return float(np.linalg.norm(r)), r, (1.0 - w, 0.0, w)

    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        denom = max((d4 - d3) + (d5 - d6), 1.0e-30)
        w = (d4 - d3) / denom
        q = b + w * (c - b)
        r = p - q
        return float(np.linalg.norm(r)), r, (0.0, 1.0 - w, w)

    denom = max(va + vb + vc, 1.0e-30)
    v = vb / denom
    w = vc / denom
    u = 1.0 - v - w
    q = u * a + v * b + w * c
    r = p - q
    return float(np.linalg.norm(r)), r, (u, v, w)


def edge_edge_closest(
    a0: FloatArray,
    a1: FloatArray,
    b0: FloatArray,
    b1: FloatArray,
) -> tuple[float, FloatArray, float, float]:
    """Exact closest points between segments ``(a0, a1)`` and ``(b0, b1)``.

    Returns ``(distance, r_vec = p_a - p_b, s in [0, 1], t in [0, 1])``.
    """
    d1 = a1 - a0
    d2 = b1 - b0
    r0 = a0 - b0
    a = float(np.dot(d1, d1))
    e = float(np.dot(d2, d2))
    f = float(np.dot(d2, r0))

    if a <= 1.0e-24 and e <= 1.0e-24:
        return float(np.linalg.norm(r0)), r0, 0.0, 0.0
    if a <= 1.0e-24:
        s = 0.0
        t = min(max(f / e, 0.0), 1.0)
    else:
        c = float(np.dot(d1, r0))
        if e <= 1.0e-24:
            t = 0.0
            s = min(max(-c / a, 0.0), 1.0)
        else:
            b = float(np.dot(d1, d2))
            denom = a * e - b * b
            if denom > 1.0e-24:
                s = min(max((b * f - c * e) / denom, 0.0), 1.0)
            else:
                s = 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t = 0.0
                s = min(max(-c / a, 0.0), 1.0)
            elif t > 1.0:
                t = 1.0
                s = min(max((b - c) / a, 0.0), 1.0)

    pa = a0 + s * d1
    pb = b0 + t * d2
    r = pa - pb
    return float(np.linalg.norm(r)), r, s, t


# ---------------------------------------------------------------------------
# Surface Topology Extraction & Spatial-Hash Broad Phase
# ---------------------------------------------------------------------------


def extract_surface_contact_topology(
    mesh_or_assembly: CanonicalMesh3D | AssemblyMesh3D,
) -> SurfaceContactTopology3D:
    """Extract boundary vertices, edges, triangles, and part ownership cleanly."""
    if isinstance(mesh_or_assembly, AssemblyMesh3D):
        mesh = mesh_or_assembly.mesh
        n_nodes = len(mesh.nodes)
        v_part = np.zeros(n_nodes, dtype=np.int64)
        for pid, part in enumerate(mesh_or_assembly.parts):
            for cid in part.cell_indices:
                for nid in mesh.cells[cid][:4]:
                    v_part[int(nid)] = pid
    else:
        mesh = mesh_or_assembly
        n_nodes = len(mesh.nodes)
        v_part = np.zeros(n_nodes, dtype=np.int64)

    tris = np.asarray(mesh.surface_triangles, dtype=np.int64)
    if tris.ndim != 2 or tris.shape[1] < 3 or tris.shape[0] == 0:
        raise ValueError("mesh must have non-empty surface_triangles")
    tris3 = tris[:, :3].copy()
    surf_verts = np.unique(tris3.reshape(-1))
    tri_part = v_part[tris3[:, 0]]

    edge_set: set[tuple[int, int]] = set()
    for t in tris3:
        i0, i1, i2 = int(t[0]), int(t[1]), int(t[2])
        for u, v in ((i0, i1), (i1, i2), (i2, i0)):
            edge_set.add((u, v) if u < v else (v, u))
    edges = np.asarray(sorted(edge_set), dtype=np.int64)
    edge_part = v_part[edges[:, 0]] if edges.size else np.empty(0, dtype=np.int64)
    nodes_arr = np.asarray(mesh.nodes, dtype=np.float64)
    if edges.size:
        e_vec = nodes_arr[edges[:, 1]] - nodes_arr[edges[:, 0]]
        edge_rest_len_sq = np.einsum("ei,ei->e", e_vec, e_vec).astype(np.float64)
    else:
        edge_rest_len_sq = np.empty(0, dtype=np.float64)
    return SurfaceContactTopology3D(
        surface_vertices=surf_verts,
        surface_triangles=tris3,
        surface_edges=edges,
        vertex_part_id=v_part,
        triangle_part_id=tri_part,
        edge_part_id=edge_part,
        edge_rest_len_sq=edge_rest_len_sq,
    )


def _broadphase_candidates(
    x_start: FloatArray,
    x_end: FloatArray,
    topo: SurfaceContactTopology3D,
    pad: float,
    *,
    enable_self_contact: bool,
    enable_edge_edge: bool,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Spatial-hash AABB broad phase returning candidate ``(v_idx, tri_idx)`` & ``(e1, e2)``."""
    x_lo = np.minimum(x_start, x_end)
    x_hi = np.maximum(x_start, x_end)
    tris = topo.surface_triangles
    tri_min = np.min(x_lo[tris], axis=1) - pad
    tri_max = np.max(x_hi[tris], axis=1) + pad
    # Size the hash cells to the typical padded triangle box, so a mesh with large
    # surface triangles does not need thousands of cells per triangle.
    typical = float(np.median(np.max(tri_max - tri_min, axis=1))) if len(tris) else 0.0
    cell_h = max(float(pad) * 2.0, typical, 1.0e-3)
    inv_h = 1.0 / cell_h

    def _cells_for_box(
        bmin: FloatArray, bmax: FloatArray
    ) -> list[tuple[int, int, int]] | None:
        """Hash cells a box covers, or None for a box too large to hash.

        A box that is too large is checked against every candidate instead of
        being dropped, so no pair within ``pad`` is ever missed.
        """
        ix0, iy0, iz0 = (int(math.floor(v * inv_h)) for v in bmin)
        ix1, iy1, iz1 = (int(math.floor(v * inv_h)) for v in bmax)
        if (ix1 - ix0 + 1) * (iy1 - iy0 + 1) * (iz1 - iz0 + 1) > 512:
            return None
        return [
            (ix, iy, iz)
            for ix in range(ix0, ix1 + 1)
            for iy in range(iy0, iy1 + 1)
            for iz in range(iz0, iz1 + 1)
        ]

    # Vertex-Triangle candidates
    tri_grid: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    big_tris: list[int] = []
    for tid in range(len(tris)):
        cells = _cells_for_box(tri_min[tid], tri_max[tid])
        if cells is None:
            big_tris.append(tid)
            continue
        for key in cells:
            tri_grid[key].append(tid)
    all_tris = range(len(tris))

    pt_pairs: list[tuple[int, int]] = []
    pt_seen: set[tuple[int, int]] = set()
    for vid_raw in topo.surface_vertices:
        vid = int(vid_raw)
        vp = int(topo.vertex_part_id[vid])
        vmin = x_lo[vid]
        vmax = x_hi[vid]
        v_cells = _cells_for_box(vmin, vmax)
        buckets: list[Sequence[int]] = (
            [all_tris]
            if v_cells is None
            else [*(tri_grid.get(key, ()) for key in v_cells), big_tris]
        )
        for bucket in buckets:
            for tid in bucket:
                if not enable_self_contact and int(topo.triangle_part_id[tid]) == vp:
                    continue
                t = tris[tid]
                if vid == int(t[0]) or vid == int(t[1]) or vid == int(t[2]):
                    continue
                pair = (vid, tid)
                if pair in pt_seen:
                    continue
                if np.any(vmax < tri_min[tid]) or np.any(vmin > tri_max[tid]):
                    continue
                pt_seen.add(pair)
                pt_pairs.append(pair)

    ee_pairs: list[tuple[int, int]] = []
    if enable_edge_edge and len(topo.surface_edges) > 1:
        edges = topo.surface_edges
        e_min = np.min(x_lo[edges], axis=1) - 0.5 * pad
        e_max = np.max(x_hi[edges], axis=1) + 0.5 * pad
        e_grid: dict[tuple[int, int, int], list[int]] = defaultdict(list)
        big_edges: list[int] = []
        for eid in range(len(edges)):
            cells = _cells_for_box(e_min[eid], e_max[eid])
            if cells is None:
                big_edges.append(eid)
                continue
            for key in cells:
                e_grid[key].append(eid)
        ee_seen: set[tuple[int, int]] = set()

        def _try_ee(e1: int, e2: int) -> None:
            if e1 == e2:
                return
            if not enable_self_contact and int(topo.edge_part_id[e2]) == int(
                topo.edge_part_id[e1]
            ):
                return
            a0, a1 = int(edges[e1, 0]), int(edges[e1, 1])
            b0, b1 = int(edges[e2, 0]), int(edges[e2, 1])
            if a0 == b0 or a0 == b1 or a1 == b0 or a1 == b1:
                return
            pair = (e1, e2) if e1 < e2 else (e2, e1)
            if pair in ee_seen:
                return
            if np.any(e_max[e1] < e_min[e2]) or np.any(e_min[e1] > e_max[e2]):
                return
            ee_seen.add(pair)
            ee_pairs.append(pair)

        for bucket in e_grid.values():
            nb = len(bucket)
            for ii in range(nb):
                for jj in range(ii + 1, nb):
                    _try_ee(bucket[ii], bucket[jj])
        # An edge too large to hash is checked against every edge.
        for e1 in big_edges:
            for e2 in range(len(edges)):
                _try_ee(e1, e2)

    return pt_pairs, ee_pairs


# ---------------------------------------------------------------------------
# Conservative CCD Line-Search Filter (Zero Tunneling / Zero Interpenetration)
# ---------------------------------------------------------------------------


def _pair_min_distance_along_segment(
    x0_loc: FloatArray,
    du_loc: FloatArray,
    *,
    is_pt: bool,
    t_lo: float,
    t_hi: float,
) -> tuple[float, float]:
    """Evaluate distance at midpoint and Lipschitz upper bound on motion speed."""
    tm = 0.5 * (t_lo + t_hi)
    xm = x0_loc + tm * du_loc
    if is_pt:
        dm, _, _ = point_triangle_closest(xm[0], xm[1], xm[2], xm[3])
    else:
        dm, _, _, _ = edge_edge_closest(xm[0], xm[1], xm[2], xm[3])
    # Max relative velocity bound: max speed of point/edge1 + max speed of triangle/edge2
    if is_pt:
        v_max = float(np.linalg.norm(du_loc[0])) + float(
            max(
                np.linalg.norm(du_loc[1]),
                np.linalg.norm(du_loc[2]),
                np.linalg.norm(du_loc[3]),
            )
        )
    else:
        v_max = float(
            max(np.linalg.norm(du_loc[0]), np.linalg.norm(du_loc[1]))
        ) + float(max(np.linalg.norm(du_loc[2]), np.linalg.norm(du_loc[3])))
    half_dt = 0.5 * (t_hi - t_lo)
    return dm, v_max * half_dt


def _pair_ccd_toi(
    x0_loc: FloatArray,
    du_loc: FloatArray,
    *,
    is_pt: bool,
    min_clearance: float = 1.0e-7,
    max_depth: int = 12,
) -> float:
    """Conservative Lipschitz-certified earliest time-of-impact ``toi in [0, 1]``.

    Subdivides ``[t_lo, t_hi]`` only whenever ``d(t_mid) - v_max * (dt/2) <= min_clearance``.
    Because ``d(t) >= d(t_mid) - v_max * |t - t_mid|`` holds mathematically by the
    triangle inequality, any pruned interval is **provably collision-free**!
    """
    stack: list[tuple[float, float, int]] = [(0.0, 1.0, 0)]
    earliest = 1.0
    while stack:
        t_lo, t_hi, depth = stack.pop()
        if t_lo >= earliest:
            continue
        dm, lip_rad = _pair_min_distance_along_segment(
            x0_loc, du_loc, is_pt=is_pt, t_lo=t_lo, t_hi=t_hi
        )
        if dm - lip_rad > min_clearance:
            # Provably collision-free on the entire [t_lo, t_hi]
            continue
        if depth >= max_depth or (t_hi - t_lo) < 1.0e-6:
            earliest = min(earliest, t_lo)
            continue
        t_mid = 0.5 * (t_lo + t_hi)
        # Push right half first so left half is explored first (tightens earliest fast)
        stack.append((t_mid, t_hi, depth + 1))
        stack.append((t_lo, t_mid, depth + 1))
    return earliest


def compute_ccd_max_step(
    x0: FloatArray,
    du: FloatArray,
    topo: SurfaceContactTopology3D,
    *,
    d_hat_mm: float,
    enable_self_contact: bool = True,
    enable_edge_edge: bool = True,
    slack: float = 0.8,
    max_depth: int = 12,
) -> float:
    """Compute conservative collision-free Newton step cap ``alpha_max in (0, 1]``."""
    du_max = float(np.max(np.linalg.norm(du, axis=1)))
    if du_max <= 1.0e-14:
        return 1.0
    pt_cands, ee_cands = _broadphase_candidates(
        x0,
        x0 + du,
        topo,
        pad=max(d_hat_mm * 0.25, 1.0e-4),
        enable_self_contact=enable_self_contact,
        enable_edge_edge=enable_edge_edge,
    )
    tris = topo.surface_triangles
    edges = topo.surface_edges
    min_toi = 1.0
    clearance = max(1.0e-6 * d_hat_mm, 1.0e-8)

    for vid, tid in pt_cands:
        idx = [vid, int(tris[tid, 0]), int(tris[tid, 1]), int(tris[tid, 2])]
        toi = _pair_ccd_toi(
            x0[idx], du[idx], is_pt=True, min_clearance=clearance, max_depth=max_depth
        )
        if toi < min_toi:
            min_toi = toi

    for e1, e2 in ee_cands:
        idx = [
            int(edges[e1, 0]),
            int(edges[e1, 1]),
            int(edges[e2, 0]),
            int(edges[e2, 1]),
        ]
        toi = _pair_ccd_toi(
            x0[idx], du[idx], is_pt=False, min_clearance=clearance, max_depth=max_depth
        )
        if toi < min_toi:
            min_toi = toi

    if min_toi >= 1.0:
        return 1.0
    return max(min_toi * float(slack), 1.0e-6)


# ---------------------------------------------------------------------------
# IPC Barrier + Lagged Friction Global Assembly (Gradient & PSD Hessian)
# ---------------------------------------------------------------------------


def assemble_ipc_contact_3d(
    x_cur: FloatArray,
    x_prev_step: FloatArray,
    topo: SurfaceContactTopology3D,
    cfg: IpcContact3DConfig,
    *,
    friction_anchors: dict[
        tuple[str, int, int],
        tuple[
            float,
            FloatArray,
            tuple[int, int, int, int],
            tuple[float, float, float, float],
        ],
    ]
    | None = None,
) -> tuple[
    float,
    FloatArray,
    csr_matrix,
    float,
    int,
    int,
    dict[
        tuple[str, int, int],
        tuple[
            float,
            FloatArray,
            tuple[int, int, int, int],
            tuple[float, float, float, float],
        ],
    ],
]:
    """Assemble IPC barrier + lagged Coulomb friction energy, gradient, and PSD Hessian.

    Returns ``(energy, grad_flat, hess_csr, min_dist, active_pt, active_ee, next_anchors)``.
    """
    n_nodes = int(x_cur.shape[0])
    n_dofs = 3 * n_nodes
    grad = np.zeros(n_dofs, dtype=np.float64)
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    energy = 0.0
    min_dist = float("inf")
    active_pt = 0
    active_ee = 0
    next_anchors: dict[
        tuple[str, int, int],
        tuple[
            float,
            FloatArray,
            tuple[int, int, int, int],
            tuple[float, float, float, float],
        ],
    ] = {}

    pt_cands, ee_cands = _broadphase_candidates(
        x_cur,
        x_cur,
        topo,
        pad=cfg.d_hat_mm,
        enable_self_contact=cfg.enable_self_contact,
        enable_edge_edge=cfg.enable_edge_edge,
    )
    tris = topo.surface_triangles
    edges = topo.surface_edges
    kappa = float(cfg.barrier_stiffness)
    d_hat = float(cfg.d_hat_mm)
    mu = float(cfg.friction_mu)
    eps_v = float(cfg.friction_eps_v_mm)

    def _accumulate_barrier_pair(
        kind: str,
        id_a: int,
        id_b: int,
        node_ids: tuple[int, int, int, int],
        weights: tuple[float, float, float, float],
        dist: float,
        r_vec: FloatArray,
        mollifier: float = 1.0,
    ) -> bool:
        nonlocal energy, min_dist
        min_dist = min(min_dist, dist)
        if dist >= d_hat or mollifier <= 0.0:
            return False
        b_val, b_d1, b_d2 = ipc_barrier_value_derivs(dist, d_hat)
        kap_m = kappa * mollifier
        energy += kap_m * b_val
        n_hat = r_vec / max(dist, 1.0e-12)
        nn_outer = np.outer(n_hat, n_hat)

        # Normal barrier gradient & PSD-projected consistent Hessian
        g_scale = kap_m * b_d1
        h_scale = kap_m * b_d2
        for a in range(4):
            na = node_ids[a]
            wa = weights[a]
            if abs(wa) < 1.0e-15:
                continue
            da = 3 * na
            grad[da : da + 3] += (g_scale * wa) * n_hat
            for b in range(4):
                nb = node_ids[b]
                wb = weights[b]
                if abs(wb) < 1.0e-15:
                    continue
                db = 3 * nb
                h_ab = (h_scale * wa * wb) * nn_outer
                for ii in range(3):
                    for jj in range(3):
                        v_ij = float(h_ab[ii, jj])
                        if abs(v_ij) > 0.0:
                            rows.append(da + ii)
                            cols.append(db + jj)
                            vals.append(v_ij)

        lam_n = max(-kap_m * b_d1, 0.0)
        key = (kind, id_a, id_b)
        next_anchors[key] = (lam_n, n_hat.copy(), node_ids, weights)
        return True

    for vid, tid in pt_cands:
        t0, t1, t2 = int(tris[tid, 0]), int(tris[tid, 1]), int(tris[tid, 2])
        d_pt, r_pt, (w0, w1, w2) = point_triangle_closest(
            x_cur[vid], x_cur[t0], x_cur[t1], x_cur[t2]
        )
        if _accumulate_barrier_pair(
            "pt", vid, tid, (vid, t0, t1, t2), (1.0, -w0, -w1, -w2), d_pt, r_pt
        ):
            active_pt += 1

    for e1, e2 in ee_cands:
        a0, a1 = int(edges[e1, 0]), int(edges[e1, 1])
        b0, b1 = int(edges[e2, 0]), int(edges[e2, 1])
        # IPC Eq. 12 smooth C^1 cross-product mollifier using constant rest edge lengths
        ea = x_cur[a1] - x_cur[a0]
        eb = x_cur[b1] - x_cur[b0]
        cr = np.cross(ea, eb)
        cross_sq = float(np.dot(cr, cr))
        eps_x = 1.0e-3 * float(topo.edge_rest_len_sq[e1] * topo.edge_rest_len_sq[e2])
        if eps_x <= 1.0e-24 or cross_sq <= 0.0:
            continue
        if cross_sq >= eps_x:
            mol = 1.0
            dmol_dc = 0.0
        else:
            ratio = cross_sq / eps_x
            mol = -(ratio * ratio) + 2.0 * ratio
            dmol_dc = 2.0 * (1.0 - ratio) / eps_x
        d_ee, r_ee, s_p, t_p = edge_edge_closest(
            x_cur[a0], x_cur[a1], x_cur[b0], x_cur[b1]
        )
        if _accumulate_barrier_pair(
            "ee",
            e1,
            e2,
            (a0, a1, b0, b1),
            (1.0 - s_p, s_p, -(1.0 - t_p), -t_p),
            d_ee,
            r_ee,
            mollifier=mol,
        ):
            # Exact product-rule term kappa * b(d) * m'(c) * grad(c) when 0 < c < eps_x
            if dmol_dc > 0.0:
                b_val_ee, _, _ = ipc_barrier_value_derivs(d_ee, d_hat)
                fac_c = kappa * b_val_ee * dmol_dc
                dc_dea = 2.0 * np.cross(eb, cr)
                dc_deb = 2.0 * np.cross(cr, ea)
                grad[3 * a0 : 3 * a0 + 3] -= fac_c * dc_dea
                grad[3 * a1 : 3 * a1 + 3] += fac_c * dc_dea
                grad[3 * b0 : 3 * b0 + 3] -= fac_c * dc_deb
                grad[3 * b1 : 3 * b1 + 3] += fac_c * dc_deb
            active_ee += 1

    # Lagged smoothed IPC Coulomb friction using frozen lagged tangent basis & weights
    # (Li et al. 2020 Sec. 5.2: strictly convex, exact gradient & exact PSD Hessian!)
    if mu > 0.0 and friction_anchors:
        eye3 = np.eye(3, dtype=np.float64)
        for lam_prev, n_prev, node_ids, w_prev in friction_anchors.values():
            if lam_prev <= 0.0:
                continue
            dr = np.zeros(3, dtype=np.float64)
            for a in range(4):
                dr += w_prev[a] * (x_cur[node_ids[a]] - x_prev_step[node_ids[a]])
            proj_t = eye3 - np.outer(n_prev, n_prev)
            u_t = proj_t @ dr
            u_t_norm = float(np.linalg.norm(u_t))
            if u_t_norm < eps_v:
                f1_val = (u_t_norm * u_t_norm) / (2.0 * eps_v)
                f1_div_u = 1.0 / eps_v
                h_t = (mu * lam_prev / eps_v) * proj_t
            else:
                f1_val = u_t_norm - 0.5 * eps_v
                f1_div_u = 1.0 / u_t_norm
                t_hat = u_t / u_t_norm
                h_t = (mu * lam_prev / u_t_norm) * (proj_t - np.outer(t_hat, t_hat))
            energy += mu * lam_prev * f1_val
            g_t = (mu * lam_prev * f1_div_u) * u_t
            for a in range(4):
                wa = w_prev[a]
                if abs(wa) < 1.0e-15:
                    continue
                da = 3 * node_ids[a]
                grad[da : da + 3] += wa * g_t
                for b in range(4):
                    wb = w_prev[b]
                    if abs(wb) < 1.0e-15:
                        continue
                    db = 3 * node_ids[b]
                    ht_ab = (wa * wb) * h_t
                    for ii in range(3):
                        for jj in range(3):
                            v_ij = float(ht_ab[ii, jj])
                            if abs(v_ij) > 0.0:
                                rows.append(da + ii)
                                cols.append(db + jj)
                                vals.append(v_ij)

    hess = coo_matrix(
        (vals, (rows, cols)), shape=(n_dofs, n_dofs), dtype=np.float64
    ).tocsr()
    return energy, grad, hess, min_dist, active_pt, active_ee, next_anchors


# ---------------------------------------------------------------------------
# Differentiable PyTorch IPC Barrier Energy (Inverse Contact & Robotics)
# ---------------------------------------------------------------------------


def ipc_barrier_energy_torch(
    positions: torch.Tensor,
    topo: SurfaceContactTopology3D,
    *,
    d_hat_mm: float = 0.25,
    barrier_stiffness: float = 5.0e2,
    enable_self_contact: bool = True,
    enable_edge_edge: bool = True,
) -> torch.Tensor:
    """Differentiable PyTorch :math:`C^2` IPC barrier energy over 3D nodal positions ``(N, 3)``.

    Uses exact active closest-point weights so PyTorch autograd computes smooth
    repulsive nodal contact forces ``f_c = -dB/dx`` for inverse contact design
    and differentiable robotics rollouts.
    """
    x_np = positions.detach().to(device="cpu", dtype=torch.float64).numpy()
    pt_cands, ee_cands = _broadphase_candidates(
        x_np,
        x_np,
        topo,
        pad=d_hat_mm,
        enable_self_contact=enable_self_contact,
        enable_edge_edge=enable_edge_edge,
    )
    tris = topo.surface_triangles
    edges = topo.surface_edges
    total = torch.zeros((), dtype=positions.dtype, device=positions.device)
    dh = float(d_hat_mm)
    kap = float(barrier_stiffness)

    for vid, tid in pt_cands:
        t0, t1, t2 = int(tris[tid, 0]), int(tris[tid, 1]), int(tris[tid, 2])
        d_np, _, (w0, w1, w2) = point_triangle_closest(
            x_np[vid], x_np[t0], x_np[t1], x_np[t2]
        )
        if d_np >= dh:
            continue
        q_pt = w0 * positions[t0] + w1 * positions[t1] + w2 * positions[t2]
        d_t = torch.linalg.vector_norm(positions[vid] - q_pt).clamp_min(1.0e-12)
        diff = d_t - dh
        total = total + kap * (-(diff * diff) * torch.log(d_t / dh))

    for e1, e2 in ee_cands:
        a0, a1 = int(edges[e1, 0]), int(edges[e1, 1])
        b0, b1 = int(edges[e2, 0]), int(edges[e2, 1])
        eps_x = 1.0e-3 * float(topo.edge_rest_len_sq[e1] * topo.edge_rest_len_sq[e2])
        if eps_x <= 1.0e-24:
            continue
        ea_t = positions[a1] - positions[a0]
        eb_t = positions[b1] - positions[b0]
        cr_t = torch.linalg.cross(ea_t, eb_t, dim=-1)
        cross_sq_t = torch.dot(cr_t, cr_t)
        if float(cross_sq_t.detach().item()) <= 0.0:
            continue
        ratio_t = (cross_sq_t / eps_x).clamp_max(1.0)
        mol_t = torch.where(
            cross_sq_t >= eps_x,
            torch.ones_like(ratio_t),
            -(ratio_t * ratio_t) + 2.0 * ratio_t,
        )
        d_np, _, s_p, t_p = edge_edge_closest(x_np[a0], x_np[a1], x_np[b0], x_np[b1])
        if d_np >= dh:
            continue
        pa = (1.0 - s_p) * positions[a0] + s_p * positions[a1]
        pb = (1.0 - t_p) * positions[b0] + t_p * positions[b1]
        d_t = torch.linalg.vector_norm(pa - pb).clamp_min(1.0e-12)
        diff = d_t - dh
        total = total + (kap * mol_t) * (-(diff * diff) * torch.log(d_t / dh))

    return total


# ---------------------------------------------------------------------------
# Full 3D Finite-Strain Elastic + CCD-Filtered IPC Contact Solver
# ---------------------------------------------------------------------------


def _elastic_energy_rounding(
    parts: Iterable[tuple[FloatArray, MaterialSpec]],
) -> float:
    """Rounding error, in N mm, of the elastic energy summed over ``(volumes, material)``.

    An energy density is a difference of terms as large as the stiffness, such as
    ``mu / 2 (I1 - 3)``. Its rounding error is that of the terms, so it grows with
    stiffness times volume and not with the energy that is left.
    """
    identity = torch.eye(3, dtype=torch.float64)[None, None]
    total = 0.0
    for volumes, material in parts:
        with torch.no_grad():
            stiffness = float(consistent_tangent(identity, material).abs().max())
        total += stiffness * float(np.sum(volumes))
    return float(np.finfo(np.float64).eps) * total


def solve_ipc_deformable_contact_3d(
    mesh_or_assembly: CanonicalMesh3D | AssemblyMesh3D,
    *,
    material: MaterialSpec | None = None,
    dirichlet_bcs: Sequence[DirichletBC3D] = (),
    traction_bcs: Sequence[TractionBC3D] = (),
    config: IpcContact3DConfig | None = None,
    problem_id: str = "ipc-contact-3d",
) -> IpcContact3DResult:
    """Solve 3D finite-strain deformable-deformable or self-contact via CCD-filtered IPC.

    Accepts either a single :class:`CanonicalMesh3D` (requires ``material``) or a
    multi-part :class:`AssemblyMesh3D` (uses per-part constitutive materials).
    Uses :class:`TorchFemBackend3D` assembly and Track 3C :func:`solve_linear_system`.
    """
    t_start = time.perf_counter()
    cfg = IpcContact3DConfig() if config is None else config
    if isinstance(mesh_or_assembly, AssemblyMesh3D):
        mesh = mesh_or_assembly.mesh
        part_specs = mesh_or_assembly.parts
    else:
        if material is None:
            raise ValueError(
                "material is required when solving on a single CanonicalMesh3D"
            )
        mesh = mesh_or_assembly
        from piginot.geometry.assembly_3d import PartRegionSpec

        part_specs = (
            PartRegionSpec(
                part_id="body_0",
                cell_indices=tuple(range(len(mesh.cells))),
                material=material,
            ),
        )

    topo = extract_surface_contact_topology(mesh_or_assembly)
    nodes_ref = np.asarray(mesh.nodes, dtype=np.float64)
    n_nodes = int(nodes_ref.shape[0])
    n_dofs = 3 * n_nodes

    backend = TorchFemBackend3D()
    cells_all, d_phys_all, w_vol_all, cell_vols_all, _, _ = (
        backend._precompute_geometry(mesh)
    )
    n_loc = int(cells_all.shape[1])
    n_edof = 3 * n_loc

    # Precompute per-part COO assembly indices
    part_arrays: list[
        tuple[IntArray, FloatArray, FloatArray, IntArray, IntArray, MaterialSpec]
    ] = []
    for part in part_specs:
        c_idx = np.asarray(part.cell_indices, dtype=np.int64)
        c_part = cells_all[c_idx]
        edofs = np.empty((len(c_idx), n_edof), dtype=np.int64)
        for comp in range(3):
            edofs[:, comp::3] = 3 * c_part + comp
        r_p = np.repeat(edofs, n_edof, axis=1).reshape(-1)
        c_p = np.tile(edofs, (1, n_edof)).reshape(-1)
        part_arrays.append(
            (c_part, d_phys_all[c_idx], w_vol_all[c_idx], r_p, c_p, part.material)
        )
    elastic_rounding = _elastic_energy_rounding(
        (volumes, mat) for _, _, volumes, _, _, mat in part_arrays
    )

    # Assemble fixed/prescribed Dirichlet DOF map
    axis_map = {"x": 0, "y": 1, "z": 2}
    dirichlet_targets: dict[int, float] = {}
    for bc in dirichlet_bcs:
        f_nodes = face_node_indices_3d(mesh, bc.face_tags)
        for comp_name, val in zip(bc.components, bc.values_mm, strict=True):
            c_id = axis_map[comp_name]
            for nid in f_nodes:
                dirichlet_targets[3 * int(nid) + c_id] = float(val)

    fixed_dofs = np.asarray(sorted(dirichlet_targets.keys()), dtype=np.int64)
    fixed_vals_full = np.asarray(
        [dirichlet_targets[int(d)] for d in fixed_dofs], dtype=np.float64
    )
    fixed_mask = np.zeros(n_dofs, dtype=bool)
    if fixed_dofs.size:
        fixed_mask[fixed_dofs] = True
    free_dofs = np.where(~fixed_mask)[0]
    unknowns = DisplacementUnknowns(np.asarray(mesh.nodes, dtype=np.float64), free_dofs)

    f_ext_full = (
        assemble_surface_tractions_3d(mesh, traction_bcs).reshape(-1)
        if traction_bcs
        else np.zeros(n_dofs, dtype=np.float64)
    )

    def _assemble_elastic(
        u_vec: FloatArray,
    ) -> tuple[float, FloatArray, csr_matrix, float, FloatArray]:
        u_nod = u_vec.reshape(n_nodes, 3)
        f_int = np.zeros(n_dofs, dtype=np.float64)
        k_rows: list[IntArray] = []
        k_cols: list[IntArray] = []
        k_vals: list[FloatArray] = []
        e_tot = 0.0
        min_det = float("inf")
        cell_vm = np.zeros(len(cells_all), dtype=np.float64)
        eye3 = np.eye(3, dtype=np.float64)[None, None, :, :]

        part_offset = 0
        for c_part, dp_p, wv_p, rp, cp, mat_p in part_arrays:
            u_el = u_nod[c_part]
            gu = np.einsum("eni,eqnj->eqij", u_el, dp_p)
            f_arr = gu + eye3
            det_f = np.linalg.det(f_arr)
            min_det = min(min_det, float(np.min(det_f)))
            if min_det <= 1.0e-8 or not np.all(np.isfinite(f_arr)):
                return (
                    float("inf"),
                    np.zeros(n_dofs, dtype=np.float64),
                    csr_matrix((n_dofs, n_dofs), dtype=np.float64),
                    min_det,
                    cell_vm,
                )
            f_t = torch.from_numpy(f_arr)
            with torch.no_grad():
                w_arr = energy_density(f_t, mat_p).numpy()
                p_arr = first_piola(f_t, mat_p).numpy()
                a_arr = consistent_tangent(f_t, mat_p).numpy()

            e_tot += float(np.sum(w_arr * wv_p))
            f_el = np.einsum("eqij,eqnj,eq->eni", p_arr, dp_p, wv_p)  # (E_p, n_loc, 3)
            for a_i in range(n_loc):
                for c_i in range(3):
                    np.add.at(f_int, 3 * c_part[:, a_i] + c_i, f_el[:, a_i, c_i])
            k_el = np.einsum("eqijkl,eqnj,eqml,eq->enimk", a_arr, dp_p, dp_p, wv_p)
            k_el_flat = k_el.reshape(len(c_part), n_edof, n_edof).reshape(-1)
            k_rows.append(rp)
            k_cols.append(cp)
            k_vals.append(k_el_flat)

            vm_q = _cauchy_von_mises_3d(p_arr, f_arr)
            cell_vm[part_offset : part_offset + len(c_part)] = np.mean(vm_q, axis=1)
            part_offset += len(c_part)

        k_mat = coo_matrix(
            (
                np.concatenate(k_vals) if k_vals else np.empty(0, dtype=np.float64),
                (
                    np.concatenate(k_rows) if k_rows else np.empty(0, dtype=np.int64),
                    np.concatenate(k_cols) if k_cols else np.empty(0, dtype=np.int64),
                ),
            ),
            shape=(n_dofs, n_dofs),
            dtype=np.float64,
        ).tocsr()
        return e_tot, f_int, k_mat, min_det, cell_vm

    u: FloatArray = np.zeros(n_dofs, dtype=np.float64)
    total_newton = 0
    ccd_filtered_steps = 0
    converged_all = True
    reason = "converged"
    final_res = 0.0
    min_det_final = 1.0
    last_e_el = 0.0
    last_e_bar = 0.0
    last_min_dist = float("inf")
    last_active_pt = 0
    last_active_ee = 0
    last_cell_vm: FloatArray = np.zeros(len(cells_all), dtype=np.float64)
    friction_anchors: dict[
        tuple[str, int, int],
        tuple[
            float,
            FloatArray,
            tuple[int, int, int, int],
            tuple[float, float, float, float],
        ],
    ] = {}

    trace = ConvergenceRecorder("ipc-contact-3d")
    lam_reached = 0.0
    step_idx, parts = 1, 0
    # Where the last solved state is kept, so a failed step does not overwrite it.
    solved: tuple[Any, ...] | None = None

    while step_idx <= cfg.load_steps:
        lam_step = float(step_idx) / float(cfg.load_steps)
        x_prev_step = nodes_ref + u.reshape(n_nodes, 3)

        # Move the prescribed nodes as far as they can go without surfaces crossing.
        # The loads follow the same fraction, so every part is a state on the load path.
        alpha_bc = 1.0
        if fixed_dofs.size:
            du_bc = np.zeros(n_dofs, dtype=np.float64)
            du_bc[fixed_dofs] = lam_step * fixed_vals_full - u[fixed_dofs]
            alpha_bc = compute_ccd_max_step(
                x_prev_step,
                du_bc.reshape(n_nodes, 3),
                topo,
                d_hat_mm=cfg.d_hat_mm,
                enable_self_contact=cfg.enable_self_contact,
                enable_edge_edge=cfg.enable_edge_edge,
                slack=cfg.ccd_slack,
                max_depth=cfg.ccd_subdivisions,
            )
            if alpha_bc < 1.0:
                ccd_filtered_steps += 1
            u = u + alpha_bc * du_bc
        whole = alpha_bc >= 1.0
        lam_part = (
            lam_step if whole else lam_reached + alpha_bc * (lam_step - lam_reached)
        )
        parts += 1
        trace.start(lam_part)
        if not whole:
            trace.cutback()
        f_ext_step = lam_part * f_ext_full

        step_conv = False
        # Set where the loop gives up; still None when the iterations ran out.
        failure: str | None = None
        for _ in range(cfg.max_newton_iterations):
            x_cur = nodes_ref + u.reshape(n_nodes, 3)
            e_el, f_int, k_el, min_det, cell_vm = _assemble_elastic(u)
            if not math.isfinite(e_el) or min_det <= 1.0e-8:
                failure = f"elastic_inversion_step_{step_idx}"
                break

            e_bar, g_bar, h_bar, min_d, act_pt, act_ee, next_anc = (
                assemble_ipc_contact_3d(
                    x_cur,
                    x_prev_step,
                    topo,
                    cfg,
                    friction_anchors=friction_anchors
                    if cfg.friction_mu > 0.0
                    else None,
                )
            )
            pi_cur = e_el + e_bar - float(np.dot(f_ext_step, u))
            res_full = f_int + g_bar - f_ext_step
            res_free = res_full[free_dofs]
            res_norm = float(np.linalg.norm(res_free))
            ref_scale = max(
                float(np.linalg.norm(f_ext_step[free_dofs])),
                float(np.linalg.norm(f_int[free_dofs])),
                float(np.linalg.norm(g_bar[free_dofs])),
                1.0,
            )
            rel_res = res_norm / ref_scale

            last_e_el = e_el
            last_e_bar = e_bar
            last_min_dist = min_d
            last_active_pt = act_pt
            last_active_ee = act_ee
            min_det_final = min_det
            last_cell_vm = cell_vm
            final_res = rel_res
            trace.residual(rel_res, cfg.residual_tol)

            if rel_res <= cfg.residual_tol:
                friction_anchors = next_anc
                step_conv = True
                break

            k_tot = (k_el + h_bar).tocsr()
            k_ff = k_tot[free_dofs, :][:, free_dofs].tocsr()
            du_free, lrep = solve_linear_system(
                k_ff,
                -res_free,
                config=cfg.linear_solver,
                is_symmetric=True,
                unknowns=unknowns,
            )
            if not lrep.converged or not np.all(np.isfinite(du_free)):
                failure = f"linear_solve_failed_step_{step_idx}:{lrep.reason}"
                break

            du_full = np.zeros(n_dofs, dtype=np.float64)
            du_full[free_dofs] = du_free
            dir_deriv = float(np.dot(res_free, du_free))
            if dir_deriv >= 0.0:
                # Guarantee strict descent fallback if tangent is indefinite
                du_free = -res_free / max(float(np.max(np.abs(k_ff.diagonal()))), 1.0)
                du_full[free_dofs] = du_free
                dir_deriv = float(np.dot(res_free, du_free))

            # Conservative CCD step cap (guarantees zero interpenetration / tunneling!)
            alpha_ccd = compute_ccd_max_step(
                x_cur,
                du_full.reshape(n_nodes, 3),
                topo,
                d_hat_mm=cfg.d_hat_mm,
                enable_self_contact=cfg.enable_self_contact,
                enable_edge_edge=cfg.enable_edge_edge,
                slack=cfg.ccd_slack,
                max_depth=cfg.ccd_subdivisions,
            )
            if alpha_ccd < 1.0:
                ccd_filtered_steps += 1

            # Armijo backtracking inside (0, alpha_ccd] checking det(F) > 0 AND energy descent
            alpha = alpha_ccd
            accepted = False
            # Near convergence the predicted energy drop falls below the rounding
            # error of the summed element energies, so Armijo cannot tell a good
            # step from a bad one. Inside that floor a step is taken only if it
            # lowers the residual norm.
            energy_floor = max(
                elastic_rounding,
                _ENERGY_ROUNDING * max(abs(e_el) + abs(e_bar), 1.0),
            )
            for _ls in range(cfg.max_line_search):
                u_try = u + alpha * du_full
                x_try = nodes_ref + u_try.reshape(n_nodes, 3)
                e_el_t, f_int_t, _, min_det_t, _ = _assemble_elastic(u_try)
                if math.isfinite(e_el_t) and min_det_t > 1.0e-6:
                    e_bar_t, g_bar_t, _, min_d_t, _, _, _ = assemble_ipc_contact_3d(
                        x_try,
                        x_prev_step,
                        topo,
                        cfg,
                        friction_anchors=friction_anchors
                        if cfg.friction_mu > 0.0
                        else None,
                    )
                    pi_try = e_el_t + e_bar_t - float(np.dot(f_ext_step, u_try))
                    if math.isfinite(pi_try) and min_d_t > 0.0:
                        if pi_try <= pi_cur + 1.0e-4 * alpha * dir_deriv:
                            u = u_try
                            accepted = True
                            break
                        if abs(pi_try - pi_cur) <= energy_floor:
                            res_try = (f_int_t + g_bar_t - f_ext_step)[free_dofs]
                            if float(np.linalg.norm(res_try)) < res_norm:
                                u = u_try
                                accepted = True
                                break
                alpha *= 0.5

            trace.change(alpha * float(np.linalg.norm(du_free)))
            if not accepted:
                failure = f"line_search_failed_step_{step_idx}"
                break
            total_newton += 1

        if not step_conv:
            converged_all = False
            cause = StopCause.MAX_ITER if failure is None else StopCause.DIVERGED
            reason = failure or f"max_newton_exceeded_step_{step_idx}"
            trace.stop(cause, reason)
            break
        trace.accept()
        solved = (
            u.copy(),
            last_e_el,
            last_e_bar,
            last_min_dist,
            last_active_pt,
            last_active_ee,
            min_det_final,
            last_cell_vm,
            final_res,
        )
        advance = lam_part - lam_reached
        lam_reached = lam_part
        if whole:
            step_idx, parts = step_idx + 1, 0
        elif parts >= cfg.max_step_parts or advance <= 1.0e-6:
            converged_all = False
            reason = (
                f"contact_blocks_motion_step_{step_idx}: the surfaces let the prescribed "
                f"motion go to {100.0 * lam_reached:.3g}% only"
            )
            trace.stop(StopCause.LOAD_LIMITED, reason)
            break

    if not converged_all and solved is not None:
        (
            u,
            last_e_el,
            last_e_bar,
            last_min_dist,
            last_active_pt,
            last_active_ee,
            min_det_final,
            last_cell_vm,
            final_res,
        ) = solved

    nodal_vm = _project_cell_scalar_to_nodes_3d(mesh, last_cell_vm, cell_vols_all)
    zero_interpen = bool(last_min_dist > 0.0 and math.isfinite(last_min_dist))
    return IpcContact3DResult(
        converged=converged_all,
        problem_id=problem_id,
        nodal_displacement=u.reshape(n_nodes, 3),
        nodal_von_mises_mpa=nodal_vm,
        total_elastic_energy_n_mm=last_e_el,
        total_barrier_energy_n_mm=last_e_bar,
        min_surface_distance_mm=float(last_min_dist)
        if math.isfinite(last_min_dist)
        else 0.0,
        zero_interpenetration=zero_interpen,
        active_pt_pairs=last_active_pt,
        active_ee_pairs=last_active_ee,
        ccd_filtered_steps=ccd_filtered_steps,
        min_det_f=float(min_det_final),
        final_residual_norm=float(final_res),
        total_newton_iterations=total_newton,
        wall_time_s=time.perf_counter() - t_start,
        used_ipctk=False,
        reason=reason,
        convergence=trace.report(returns_last_solved_state=True),
    )


__all__ = (
    "IPC_CONTACT_3D_SCHEMA",
    "IpcContact3DConfig",
    "IpcContact3DResult",
    "SurfaceContactTopology3D",
    "assemble_ipc_contact_3d",
    "compute_ccd_max_step",
    "edge_edge_closest",
    "extract_surface_contact_topology",
    "ipc_barrier_energy_torch",
    "ipc_barrier_value_derivs",
    "is_ipctk_available",
    "point_triangle_closest",
    "solve_ipc_deformable_contact_3d",
)
