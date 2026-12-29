"""Exactly equilibrated stress on straight-sided TET4/TET10 meshes.

The Prager-Synge upper bound on the strain energy needs a stress that balances the
loads exactly: no divergence in any cell, no traction jump between cells, and the
applied traction on every loaded or free face. This module builds such a stress in two
local steps, so its cost grows linearly with the mesh.

1. **Equilibrated face tractions** (Ladevèze's element equilibration). For each face
   of the mesh a traction is chosen whose work against every shape function of each
   neighbouring cell equals that cell's internal force. The conditions split node by
   node into small systems on the cells around the node. On loaded and free faces the
   traction is the applied one; on held components it is free (a reaction). The
   cells' tractions then balance each cell's forces and moments exactly.
2. **A composite equilibrium tetrahedron per cell.** Each cell is split at its
   centroid into four sub-tetrahedra (the Alfeld split). On the split, a symmetric
   stress of the traction's polynomial degree that is divergence-free in each piece,
   continuous in traction between pieces and equal to the cell's tractions on its four
   faces exists for every self-equilibrated traction (degree 1 for TET4, degree 2 for
   TET10; the reference element checks this rank on construction). Among such
   stresses the one nearest the finite-element stress in the energy norm is taken.

The constraints are affine-invariant under the double contravariant Piola map
``sigma = A sigma_ref A^T / det A``, so the null space and particular solution are
computed once on the reference tetrahedron. The stress is returned in Bernstein form
on the sub-tetrahedra, which also lets the admissibility measure bound each residual
over the whole face or cell (the convex-hull property) instead of sampling it.

Scope: straight-sided cells (all TET4, and TET10 whose mid-edge nodes sit at the edge
midpoints), supports with zero prescribed displacement and no body force. Anything
else is reported by :func:`equilibration_ineligibility` so that the caller can fall
back to an estimate and say why.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING, Final

import numpy as np
from numpy.typing import NDArray

from piginot.fem.pin_load_3d import pin_loads
from piginot.geometry.mesh3d import CanonicalMesh3D, CellType3D

if TYPE_CHECKING:
    from piginot.fem.backend_3d import DirichletBC3D, TractionBC3D

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

LOCAL_FACES: Final = ((1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2))
VOIGT_PAIRS: Final = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))
COMPONENT_INDEX: Final = {"x": 0, "y": 1, "z": 2}
# TET10 local mid-edge nodes 4..9 sit on these corner pairs (CanonicalMesh3D order).
TET10_EDGES: Final = ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))
# Relative distance of a TET10 mid-edge node from its edge midpoint above which the
# cell counts as curved.
STRAIGHT_EDGE_REL_TOL: Final = 1.0e-9
# Largest mesh the balanced stress is built for. Time and memory grow about linearly
# (49 152 TET4 cells: about 2 min and 3 GB on one CPU core), so a larger mesh falls
# back to the recovered stress, with this reason, instead of running out of memory.
MAX_EQUILIBRATION_CELLS: Final = 60_000

_REF_VERTICES: Final = np.array(
    [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    dtype=np.float64,
)
_REF_CENTROID: Final = np.full(3, 0.25, dtype=np.float64)
# Sub-tetrahedron s of the Alfeld split: outer face s of the cell plus the centroid
# (label 4).
SUB_TETS: Final = tuple((*LOCAL_FACES[s], 4) for s in range(4))


def _svd_rows(
    matrices: FloatArray, *, full_matrices: bool
) -> tuple[FloatArray, FloatArray]:
    """Singular values and right singular vectors of a matrix or a stack of them.

    NumPy calls LAPACK's divide-and-conquer driver (``gesdd``), which can give up on a
    valid rank-deficient matrix. With OpenBLAS's AVX-512 kernels one ring system in one
    of 19 sample parts did so, which cost that part its certified interval. A refused
    matrix is solved again with the QR-iteration driver (``gesvd``), slower and as
    accurate; all others keep the first driver's result.
    """
    try:
        _, sv, vt = np.linalg.svd(matrices, full_matrices=full_matrices)
        return sv, vt
    except np.linalg.LinAlgError:
        if matrices.ndim > 2:
            parts = [_svd_rows(m, full_matrices=full_matrices) for m in matrices]
            return np.stack([p[0] for p in parts]), np.stack([p[1] for p in parts])
    from scipy.linalg import svd  # type: ignore[import-untyped]

    _, sv, vt = svd(matrices, full_matrices=full_matrices, lapack_driver="gesvd")
    return sv, vt


# ---------------------------------------------------------------------------
# Bernstein polynomials on simplices
# ---------------------------------------------------------------------------


@cache
def multi_indices(degree: int, dim: int) -> tuple[tuple[int, ...], ...]:
    """Multi-indices ``alpha`` with ``dim + 1`` entries summing to ``degree``."""
    if degree < 0:
        return ()
    out = [
        a
        for a in itertools.product(range(degree, -1, -1), repeat=dim + 1)
        if sum(a) == degree
    ]
    return tuple(out)


def bernstein_values(degree: int, bary: FloatArray) -> FloatArray:
    """Bernstein basis ``(P, n)`` of ``degree`` at barycentric points ``(P, d + 1)``."""
    lam = np.asarray(bary, dtype=np.float64)
    dim = lam.shape[1] - 1
    idx = multi_indices(degree, dim)
    out = np.empty((lam.shape[0], len(idx)), dtype=np.float64)
    fact = math.factorial(degree)
    for j, a in enumerate(idx):
        coef = fact / math.prod(math.factorial(x) for x in a)
        out[:, j] = coef * np.prod(lam ** np.asarray(a, dtype=np.float64), axis=1)
    return out


def bernstein_gram(degree: int, dim: int) -> FloatArray:
    """``int B_a B_b`` over a ``dim``-simplex of unit volume (exact)."""
    idx = multi_indices(degree, dim)
    n = len(idx)
    scale = (
        math.factorial(degree) ** 2
        * math.factorial(dim)
        / math.factorial(2 * degree + dim)
    )
    out = np.empty((n, n), dtype=np.float64)
    for i, a in enumerate(idx):
        for j, b in enumerate(idx):
            out[i, j] = scale * math.prod(
                math.factorial(x + y) / (math.factorial(x) * math.factorial(y))
                for x, y in zip(a, b, strict=True)
            )
    return out


def elevate_face_bernstein(coef: FloatArray, degree: int, target: int) -> FloatArray:
    """Raise triangle Bernstein coefficients ``(..., n(degree), m)`` to ``target``."""
    out = np.asarray(coef, dtype=np.float64)
    for k in range(degree, target):
        src = {a: j for j, a in enumerate(multi_indices(k, 2))}
        dst = multi_indices(k + 1, 2)
        nxt = np.zeros((*out.shape[:-2], len(dst), out.shape[-1]), dtype=np.float64)
        for j, g in enumerate(dst):
            for v in range(3):
                if g[v] > 0:
                    lo = list(g)
                    lo[v] -= 1
                    nxt[..., j, :] += (g[v] / (k + 1)) * out[..., src[tuple(lo)], :]
        out = nxt
    return out


def _gauss_jacobi(n: int, alpha: float) -> tuple[FloatArray, FloatArray]:
    """Gauss-Jacobi nodes and weights on [0, 1] for the weight ``(1 - x)^alpha``.

    Golub-Welsch on the Jacobi recurrence (``beta = 0``); weights are positive.
    """
    a, b = alpha, 0.0
    k = np.arange(n, dtype=np.float64)
    diag = np.empty(n, dtype=np.float64)
    off = np.empty(max(n - 1, 0), dtype=np.float64)
    for i in range(n):
        den = (2.0 * k[i] + a + b) * (2.0 * k[i] + a + b + 2.0)
        diag[i] = (b * b - a * a) / den if den != 0.0 else (b - a) / (a + b + 2.0)
    for i in range(1, n):
        s = 2.0 * i + a + b
        off[i - 1] = math.sqrt(
            4.0 * i * (i + a) * (i + b) * (i + a + b) / (s * s * (s + 1.0) * (s - 1.0))
        )
    jac = np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)
    x, vec = np.linalg.eigh(jac)
    mu0 = 2.0 ** (a + b + 1.0) * math.gamma(a + 1.0) * math.gamma(b + 1.0)
    mu0 /= math.gamma(a + b + 2.0)
    w = mu0 * vec[0, :] ** 2
    # map [-1, 1] -> [0, 1]: (1 - t) = 2 (1 - x)/2 ... weight (1 - x01)^a
    x01 = 0.5 * (x + 1.0)
    w01 = w / 2.0 ** (a + 1.0)
    return np.asarray(x01, dtype=np.float64), np.asarray(w01, dtype=np.float64)


@cache
def simplex_quadrature(degree: int, dim: int) -> tuple[FloatArray, FloatArray]:
    """Positive-weight rule on a ``dim``-simplex exact to ``degree``.

    Returns barycentric points ``(Q, dim + 1)`` and weights summing to one (fractions
    of the simplex volume). It is the collapsed (Stroud conical) Gauss-Jacobi product.
    """
    if dim == 3 and degree <= 2:
        a = (5.0 + 3.0 * math.sqrt(5.0)) / 20.0
        b = (5.0 - math.sqrt(5.0)) / 20.0
        pts4 = np.full((4, 4), b, dtype=np.float64)
        np.fill_diagonal(pts4, a)
        return pts4, np.full(4, 0.25, dtype=np.float64)
    n = degree // 2 + 1
    rules = [_gauss_jacobi(n, float(dim - 1 - i)) for i in range(dim)]
    pts: list[FloatArray] = []
    wts: list[float] = []
    for combo in itertools.product(range(n), repeat=dim):
        t = [rules[i][0][combo[i]] for i in range(dim)]
        w = math.prod(rules[i][1][combo[i]] for i in range(dim))
        lam = np.empty(dim + 1, dtype=np.float64)
        rest = 1.0
        for i in range(dim):
            lam[i] = rest * t[i]
            rest *= 1.0 - t[i]
        lam[dim] = rest
        pts.append(lam)
        wts.append(w)
    w_arr = np.asarray(wts, dtype=np.float64)
    return np.asarray(pts, dtype=np.float64), w_arr / float(np.sum(w_arr))


def voigt_basis_tensors() -> FloatArray:
    """Symmetric basis tensors ``(6, 3, 3)`` of the tensor Voigt components."""
    out = np.zeros((6, 3, 3), dtype=np.float64)
    for c, (a, b) in enumerate(VOIGT_PAIRS):
        out[c, a, b] = out[c, b, a] = 1.0
    return out


def voigt_to_tensor(s: FloatArray) -> FloatArray:
    """Voigt stress ``(..., 6)`` to symmetric tensor ``(..., 3, 3)``."""
    return np.asarray(np.einsum("...c,cij->...ij", s, voigt_basis_tensors()))


# ---------------------------------------------------------------------------
# Piecewise-polynomial stress on a simplex sub-mesh
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PiecewiseStress3D:
    """A stress that is a polynomial of ``degree`` on each sub-tetrahedron.

    ``nodes`` keeps the parent mesh's nodes in their order (so its surface triangles
    and face tags still apply) and may append new ones (the cell centroids).
    ``coefficients[s, j]`` is the Voigt stress Bernstein coefficient of multi-index
    ``multi_indices(degree, 3)[j]`` over the vertices ``cells[s]``, in that order.
    """

    nodes: FloatArray  # (P, 3) mm
    cells: IntArray  # (S, 4)
    parent_cell: IntArray  # (S,)
    degree: int
    coefficients: FloatArray  # (S, n_k, 6) MPa
    # Reference coordinates (in the parent cell) of the vertices of the sub-cells of
    # one parent, ``(m, 4, 3)``; sub-cells are stored parent by parent.
    reference_sub_xi: FloatArray

    def values_at(self, bary: FloatArray) -> FloatArray:
        """Stress ``(S, Q, 6)`` at the same barycentric points in every sub-cell."""
        basis = bernstein_values(self.degree, bary)
        return np.asarray(np.einsum("qj,sjc->sqc", basis, self.coefficients))

    @staticmethod
    def from_corner_values(
        mesh: CanonicalMesh3D, corner_stress_voigt: FloatArray
    ) -> PiecewiseStress3D:
        """A stress linear on each corner simplex, given at the 4 corners ``(E, 4, 6)``."""
        corners = np.asarray(mesh.cells, dtype=np.int64)[:, :4]
        sig = np.asarray(corner_stress_voigt, dtype=np.float64)
        # degree-1 multi-indices are e_0..e_3 in this order
        order = [int(np.argmax(a)) for a in multi_indices(1, 3)]
        return PiecewiseStress3D(
            nodes=np.asarray(mesh.nodes, dtype=np.float64),
            cells=corners,
            parent_cell=np.arange(corners.shape[0], dtype=np.int64),
            degree=1,
            coefficients=np.ascontiguousarray(sig[:, order, :]),
            reference_sub_xi=_REF_VERTICES[None, :, :].copy(),
        )


def face_table(
    corners: IntArray,
) -> tuple[IntArray, IntArray, IntArray, IntArray]:
    """Unique triangular faces of a tetrahedral cell array.

    Returns ``(owner_cell (F, 2), owner_local_face (F, 2), face_nodes (F, 3) sorted,
    n_owners (F,))``; the second owner is ``-1`` on boundary faces. Local face ``j``
    is the face opposite local vertex ``j``.
    """
    n_cells = corners.shape[0]
    local = np.asarray(LOCAL_FACES, dtype=np.int64)
    all_faces = corners[:, local].reshape(-1, 3)
    keys = np.sort(all_faces, axis=1)
    uniq, inverse, counts = np.unique(
        keys, axis=0, return_inverse=True, return_counts=True
    )
    if bool(np.any(counts > 2)):
        raise ValueError("found a face shared by more than two cells")
    inverse = inverse.reshape(-1)
    owner = np.full((uniq.shape[0], 2), -1, dtype=np.int64)
    owner_face = np.full((uniq.shape[0], 2), -1, dtype=np.int64)
    cell_ids = np.repeat(np.arange(n_cells, dtype=np.int64), 4)
    face_ids = np.tile(np.arange(4, dtype=np.int64), n_cells)
    order = np.argsort(inverse, kind="stable")
    sorted_inv = inverse[order]
    first = np.ones(sorted_inv.shape[0], dtype=bool)
    first[1:] = sorted_inv[1:] != sorted_inv[:-1]
    slot = np.where(first, 0, 1)
    owner[sorted_inv, slot] = cell_ids[order]
    owner_face[sorted_inv, slot] = face_ids[order]
    return owner, owner_face, uniq.astype(np.int64), counts.astype(np.int64)


def _face_permutation_tables(degree: int) -> dict[tuple[int, ...], IntArray]:
    """For each placement ``p`` of 3 local face vertices in sorted order, the map from
    a face multi-index in local order to its index in sorted order."""
    idx = multi_indices(degree, 2)
    pos = {a: j for j, a in enumerate(idx)}
    out: dict[tuple[int, ...], IntArray] = {}
    for perm in itertools.permutations(range(3)):
        table = np.empty(len(idx), dtype=np.int64)
        for j, a in enumerate(idx):
            s = [0, 0, 0]
            for m in range(3):
                s[perm[m]] = a[m]
            table[j] = pos[tuple(s)]
        out[perm] = table
    return out


def _face_placements(local_ids: IntArray) -> IntArray:
    """``(..., 3)`` global ids in local order -> position of each in sorted order."""
    order = np.argsort(local_ids, axis=-1, kind="stable")
    return np.asarray(np.argsort(order, axis=-1, kind="stable"), dtype=np.int64)


# ---------------------------------------------------------------------------
# Rigorous admissibility measure for a piecewise-polynomial stress
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PiecewiseResiduals:
    """Upper bounds (sup over the cell or face) of the equilibrium residuals."""

    max_divergence_mpa_per_mm: float
    max_divergence_times_h_mpa: float
    max_interelement_jump_mpa: float
    max_traction_mismatch_mpa: float


def measure_piecewise_residuals(
    mesh: CanonicalMesh3D,
    stress: PiecewiseStress3D,
    *,
    traction_bcs: Sequence[TractionBC3D],
    dirichlet_bcs: Sequence[DirichletBC3D],
) -> PiecewiseResiduals:
    """Bound ``div sigma``, ``[sigma n]`` and ``sigma n - t`` over every cell and face.

    Each residual is a polynomial in Bernstein form whose coefficients are linear in
    the stress coefficients. A Bernstein polynomial lies in the convex hull of its
    coefficients, so the largest coefficient norm bounds the residual everywhere on the
    cell or face, not only at sample points.
    """
    nodes = np.asarray(stress.nodes, dtype=np.float64)
    cells = np.asarray(stress.cells, dtype=np.int64)
    k = int(stress.degree)
    coef = np.asarray(stress.coefficients, dtype=np.float64)
    n_k = len(multi_indices(k, 3))
    if coef.shape != (cells.shape[0], n_k, 6) or not bool(np.all(np.isfinite(coef))):
        raise ValueError(
            f"stress coefficients must have finite shape ({cells.shape[0]}, {n_k}, 6)"
        )
    tens = voigt_to_tensor(coef)  # (S, n_k, 3, 3)

    # ---- divergence: Bernstein coefficients of degree k - 1 -----------------------
    p = nodes[cells]  # (S, 4, 3)
    edge_mat = np.stack((p[:, 1] - p[:, 0], p[:, 2] - p[:, 0], p[:, 3] - p[:, 0]), -1)
    det = np.linalg.det(edge_mat)
    if bool(np.any(~np.isfinite(det))) or bool(np.any(np.abs(det) <= 0.0)):
        raise ValueError("a sub-cell is degenerate")
    g123 = np.linalg.inv(edge_mat)  # rows: grad lambda_1..3
    grads = np.concatenate((-np.sum(g123, axis=1, keepdims=True), g123), axis=1)
    edges = np.stack(
        [p[:, b] - p[:, a] for a in range(4) for b in range(a + 1, 4)], axis=1
    )
    h_cell = np.max(np.linalg.norm(edges, axis=-1), axis=1)
    max_div = 0.0
    max_div_h = 0.0
    if k >= 1:
        pos = {a: j for j, a in enumerate(multi_indices(k, 3))}
        for beta in multi_indices(k - 1, 3):
            acc = np.zeros((cells.shape[0], 3), dtype=np.float64)
            for jv in range(4):
                a = list(beta)
                a[jv] += 1
                acc += k * np.einsum("sij,sj->si", tens[:, pos[tuple(a)]], grads[:, jv])
            nrm = np.linalg.norm(acc, axis=1)
            max_div = max(max_div, float(np.max(nrm)))
            max_div_h = max(max_div_h, float(np.max(nrm * h_cell)))

    # ---- faces ----------------------------------------------------------------------
    owner, owner_face, face_nodes, n_owners = face_table(cells)
    p0 = nodes[face_nodes[:, 0]]
    cross = np.cross(nodes[face_nodes[:, 1]] - p0, nodes[face_nodes[:, 2]] - p0)
    normal: FloatArray = np.asarray(
        cross / np.linalg.norm(cross, axis=1, keepdims=True), dtype=np.float64
    )
    tables = _face_permutation_tables(k)
    face_idx = multi_indices(k, 2)
    cell_pos = {a: j for j, a in enumerate(multi_indices(k, 3))}
    # sub-cell coefficient index of face multi-index (local face order) per local face
    restrict = np.empty((4, len(face_idx)), dtype=np.int64)
    for jf in range(4):
        verts = [v for v in range(4) if v != jf]
        for m, fa in enumerate(face_idx):
            full = [0, 0, 0, 0]
            for v, e in zip(verts, fa, strict=True):
                full[v] = e
            restrict[jf, m] = cell_pos[tuple(full)]

    def _face_traction(cell: IntArray, lface: IntArray, n_f: FloatArray) -> FloatArray:
        """Traction coefficients ``(F, n_face, 3)`` in the face's sorted-vertex order."""
        verts_local = np.asarray(
            [[v for v in range(4) if v != jf] for jf in range(4)], dtype=np.int64
        )[lface]  # (F, 3) local vertex ids in ascending order
        glob = cells[cell[:, None], verts_local]
        place = _face_placements(glob)
        out = np.empty((cell.shape[0], len(face_idx), 3), dtype=np.float64)
        for perm, table in tables.items():
            sel = np.flatnonzero(np.all(place == np.asarray(perm), axis=1))
            if sel.size == 0:
                continue
            src = restrict[lface[sel]]  # (f, n_face) cell coefficient per local index
            t_loc = np.einsum(
                "fmij,fj->fmi", tens[cell[sel][:, None], src], n_f[sel]
            )  # local order
            out[sel[:, None], table[None, :]] = t_loc
        return out

    max_jump = 0.0
    interior = np.flatnonzero(n_owners == 2)
    if interior.size:
        t_a = _face_traction(
            owner[interior, 0], owner_face[interior, 0], normal[interior]
        )
        t_b = _face_traction(
            owner[interior, 1], owner_face[interior, 1], normal[interior]
        )
        max_jump = float(np.max(np.linalg.norm(t_a - t_b, axis=-1)))

    boundary = np.flatnonzero(n_owners == 1)
    applied, free = boundary_face_loads(
        mesh,
        face_nodes[boundary],
        traction_bcs=traction_bcs,
        dirichlet_bcs=dirichlet_bcs,
    )
    max_trac = 0.0
    if boundary.size:
        cell = owner[boundary, 0]
        lface = owner_face[boundary, 0]
        opposite = cells[cell, lface]
        n_b = normal[boundary]
        inward = np.einsum("fi,fi->f", nodes[opposite] - p0[boundary], n_b) > 0.0
        n_b = np.where(inward[:, None], -n_b, n_b)
        t_h = _face_traction(cell, lface, n_b)
        miss = np.where(free[:, None, :], t_h - applied[:, None, :], 0.0)
        max_trac = float(np.max(np.linalg.norm(miss, axis=-1)))

    return PiecewiseResiduals(
        max_divergence_mpa_per_mm=max_div,
        max_divergence_times_h_mpa=max_div_h,
        max_interelement_jump_mpa=max_jump,
        max_traction_mismatch_mpa=max_trac,
    )


def boundary_face_loads(
    mesh: CanonicalMesh3D,
    face_corner_nodes: IntArray,
    *,
    traction_bcs: Sequence[TractionBC3D],
    dirichlet_bcs: Sequence[DirichletBC3D],
) -> tuple[FloatArray, NDArray[np.bool_]]:
    """Applied traction ``(F, 3)`` and free-component mask ``(F, 3)`` per boundary face.

    Faces are given by their corner nodes. A face without a load tag is free (zero
    traction); components held by a support are not free.
    """
    known_tags = set(mesh.semantic_face_tags)
    named: list[tuple[str, tuple[str, ...]]] = [
        (bc.name, bc.face_tags) for bc in traction_bcs
    ] + [(bc.name, bc.face_tags) for bc in dirichlet_bcs]
    for name, face_tags in named:
        missing = set(face_tags) - known_tags
        if missing:
            raise ValueError(f"unknown face tag(s) {sorted(missing)} in {name!r}")
    tri_index = {
        tuple(sorted(int(i) for i in tri)): k
        for k, tri in enumerate(mesh.surface_triangles)
    }
    tags_of_tri: dict[int, list[str]] = {}
    for tag, tris in mesh.semantic_face_tags.items():
        for k in tris:
            tags_of_tri.setdefault(int(k), []).append(tag)
    pushed: dict[int, dict[int, FloatArray]] = {}
    for pin in pin_loads(mesh, traction_bcs):
        pushed.update(pin)
    n_f = face_corner_nodes.shape[0]
    applied = np.zeros((n_f, 3), dtype=np.float64)
    free = np.ones((n_f, 3), dtype=bool)
    for row in range(n_f):
        key = tuple(sorted(int(i) for i in face_corner_nodes[row]))
        tags = set(tags_of_tri.get(tri_index.get(key, -1), ()))
        if not tags:
            continue
        for k, tbc in enumerate(traction_bcs):
            if not tags.intersection(tbc.face_tags):
                continue
            if not tbc.pin:
                applied[row] += np.asarray(tbc.traction_mpa, dtype=np.float64)
            elif k in pushed:
                applied[row] += pushed[k].get(tri_index[key], 0.0)
        for dbc in dirichlet_bcs:
            if tags.intersection(dbc.face_tags):
                for comp in dbc.components:
                    free[row, COMPONENT_INDEX[comp]] = False
    return applied, free


# ---------------------------------------------------------------------------
# The reference composite (Alfeld-split) equilibrium tetrahedron
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _AlfeldReference:
    degree: int
    n_k: int
    n_face: int
    particular: FloatArray  # (n, 4 * n_face * 3): outer traction data -> coefficients
    null: FloatArray  # (n, d): stress modes with zero divergence and zero traction
    null_gram: FloatArray  # (6, 6, d, d): N_a^T G N_b summed over sub-tets
    data_gram: FloatArray  # (6, 6, n_out, n_out): P_a^T G P_b
    data_null_gram: FloatArray  # (6, 6, n_out, d): P_a^T G N_b
    compatibility: FloatArray  # (6, n_out): rows w with w . data = 0 iff reachable
    gram: FloatArray  # (n_k, n_k) Bernstein Gram of one sub-tet (ref volume 1/24)
    face_area: FloatArray  # (4,) reference outer face areas
    sub_vertex_xi: FloatArray  # (4, 4, 3) reference coordinates of sub-tet vertices


@cache
def alfeld_reference(degree: int) -> _AlfeldReference:
    """Build and rank-check the reference composite tetrahedron of ``degree``."""
    if degree < 1:
        raise ValueError("degree must be >= 1")
    verts5 = np.vstack((_REF_VERTICES, _REF_CENTROID[None, :]))
    idx3 = multi_indices(degree, 3)
    idx2 = multi_indices(degree, 2)
    pos3 = {a: j for j, a in enumerate(idx3)}
    n_k, n_face = len(idx3), len(idx2)
    n = 4 * n_k * 6
    basis = voigt_basis_tensors()

    def var(s: int, a: tuple[int, ...], c: int) -> int:
        return (s * n_k + pos3[a]) * 6 + c

    rows: list[FloatArray] = []
    for s in range(4):
        x = verts5[list(SUB_TETS[s])]
        g = np.linalg.inv((x[1:] - x[0]).T)
        grads = np.vstack((-g.sum(axis=0), g))
        for beta in multi_indices(degree - 1, 3):
            for i in range(3):
                r = np.zeros(n, dtype=np.float64)
                for jv in range(4):
                    a = list(beta)
                    a[jv] += 1
                    for c in range(6):
                        r[var(s, tuple(a), c)] += degree * float(
                            basis[c, i] @ grads[jv]
                        )
                rows.append(r)
    for va, vb in itertools.combinations(range(4), 2):
        subs = [s for s in range(4) if va in SUB_TETS[s] and vb in SUB_TETS[s]]
        nrm = np.cross(verts5[va] - verts5[4], verts5[vb] - verts5[4])
        labels = (va, vb, 4)
        for fa in idx2:
            for i in range(3):
                r = np.zeros(n, dtype=np.float64)
                for sgn, s in zip((1.0, -1.0), subs, strict=True):
                    a = [0, 0, 0, 0]
                    for e, lab in zip(fa, labels, strict=True):
                        a[SUB_TETS[s].index(lab)] = e
                    for c in range(6):
                        r[var(s, tuple(a), c)] += sgn * float(basis[c, i] @ nrm)
                rows.append(r)
    n_hom = len(rows)
    areas = np.empty(4, dtype=np.float64)
    for s in range(4):
        f = LOCAL_FACES[s]
        nrm = np.cross(verts5[f[1]] - verts5[f[0]], verts5[f[2]] - verts5[f[0]])
        areas[s] = 0.5 * float(np.linalg.norm(nrm))
        nrm /= np.linalg.norm(nrm)
        if float((verts5[s] - verts5[f[0]]) @ nrm) > 0.0:
            nrm = -nrm
        for fa in idx2:
            for i in range(3):
                r = np.zeros(n, dtype=np.float64)
                for c in range(6):
                    r[var(s, (*fa, 0), c)] += float(basis[c, i] @ nrm)
                rows.append(r)
    b_mat = np.asarray(rows, dtype=np.float64)
    u_full, sv, vt = np.linalg.svd(b_mat)
    rank = int(np.sum(sv > 1.0e-10 * sv[0]))
    n_out = 4 * n_face * 3
    # The outer data must reach every self-equilibrated traction: rank = hom + out - 6.
    if rank != n_hom + n_out - 6:
        raise RuntimeError(
            f"composite tetrahedron of degree {degree} does not reach every balanced "
            f"traction (rank {rank}, expected {n_hom + n_out - 6})"
        )
    pinv = np.linalg.pinv(b_mat, rcond=1.0e-10)
    particular = np.ascontiguousarray(pinv[:, n_hom:])
    null = np.ascontiguousarray(vt[rank:].T)
    gram = bernstein_gram(degree, 3) / 24.0
    n4 = null.reshape(4, n_k, 6, -1)
    null_gram = np.einsum("sxad,xy,sybe->abde", n4, gram, n4)
    p4 = particular.reshape(4, n_k, 6, -1)
    data_gram = np.einsum("sxan,xy,sybm->abnm", p4, gram, p4)
    data_null_gram = np.einsum("sxan,xy,sybd->abnd", p4, gram, n4)
    left_null = u_full[:, rank:]  # (rows, 6)
    compat, _ = np.linalg.qr(left_null[n_hom:, :])
    sub_xi = np.stack([verts5[list(SUB_TETS[s])] for s in range(4)])
    return _AlfeldReference(
        degree=degree,
        n_k=n_k,
        n_face=n_face,
        particular=particular,
        null=null,
        null_gram=np.ascontiguousarray(null_gram),
        data_gram=np.ascontiguousarray(data_gram),
        data_null_gram=np.ascontiguousarray(data_null_gram),
        compatibility=np.ascontiguousarray(compat.T),
        gram=gram,
        face_area=areas,
        sub_vertex_xi=sub_xi,
    )


# ---------------------------------------------------------------------------
# Eligibility, linear Galerkin solve
# ---------------------------------------------------------------------------


def equilibration_ineligibility(
    mesh: CanonicalMesh3D,
    dirichlet_bcs: Sequence[DirichletBC3D],
    *,
    max_cells: int = MAX_EQUILIBRATION_CELLS,
) -> str | None:
    """Why an exactly balanced stress can not be built here, or ``None`` if it can."""
    if mesh.cell_type not in (CellType3D.TET4, CellType3D.TET10):
        return f"{mesh.cell_type.value} cells are not covered (TET4 and TET10 are)"
    if len(mesh.cells) > max_cells:
        return (
            f"the mesh has {len(mesh.cells)} cells, more than the {max_cells} the "
            "balanced stress is built for; a coarser TET10 mesh gives a tighter "
            "interval for less work"
        )
    for bc in dirichlet_bcs:
        if any(float(v) != 0.0 for v in bc.values_mm):
            return (
                f"the support {bc.name!r} prescribes a non-zero displacement, which the "
                "energy bounds here do not cover"
            )
    if mesh.cell_type is CellType3D.TET10:
        nodes = np.asarray(mesh.nodes, dtype=np.float64)
        cells = np.asarray(mesh.cells, dtype=np.int64)
        worst = 0.0
        for off, (a, b) in enumerate(TET10_EDGES, start=4):
            pa, pb = nodes[cells[:, a]], nodes[cells[:, b]]
            length = np.linalg.norm(pb - pa, axis=1)
            dev = np.linalg.norm(nodes[cells[:, off]] - 0.5 * (pa + pb), axis=1)
            worst = max(worst, float(np.max(dev / length)))
        if worst > STRAIGHT_EDGE_REL_TOL:
            return (
                "the TET10 mesh has curved cells (a mid-edge node is off its edge by "
                f"{100.0 * worst:.2g}% of the edge length); the balanced stress is built "
                "on straight cells, so use TET4 or straight-sided TET10"
            )
    return None


def _dirichlet_dofs(
    mesh: CanonicalMesh3D, dirichlet_bcs: Sequence[DirichletBC3D]
) -> NDArray[np.bool_]:
    from piginot.fem.backend_3d import face_node_indices_3d

    held = np.zeros((len(mesh.nodes), 3), dtype=bool)
    for bc in dirichlet_bcs:
        nids = np.asarray(face_node_indices_3d(mesh, bc.face_tags), dtype=np.int64)
        for comp in bc.components:
            held[nids, COMPONENT_INDEX[comp]] = True
    return held


def _element_kinematics(
    mesh: CanonicalMesh3D, xi: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """``det J (E, P)`` and physical shape gradients ``(E, P, n_loc, 3)``."""
    from piginot.fem.backend_3d import _tet_shape_grads_ref

    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    cells = np.asarray(mesh.cells, dtype=np.int64)
    grad_ref = _tet_shape_grads_ref(mesh.cell_type, xi)
    jac = np.einsum("eai,paj->epij", nodes[cells], grad_ref)
    det_j = np.linalg.det(jac)
    if not bool(np.all(np.isfinite(det_j))) or bool(np.any(det_j <= 0.0)):
        raise ValueError("every cell needs a strictly positive Jacobian")
    grad = np.einsum("epji,paj->epai", np.linalg.inv(jac), grad_ref)
    return np.asarray(det_j), np.asarray(grad)


def _elasticity_matrix(youngs_modulus_mpa: float, poisson_ratio: float) -> FloatArray:
    from piginot.certify.hypercircle import isotropic_compliance_voigt

    return np.asarray(
        np.linalg.inv(
            isotropic_compliance_voigt(youngs_modulus_mpa, poisson_ratio, mode="3d")
        )
    )


def _b_matrix(grad: FloatArray) -> FloatArray:
    """Engineering-strain operator ``(..., 6, 3 n_loc)`` from gradients ``(..., n_loc, 3)``."""
    shape = grad.shape[:-2]
    n_loc = grad.shape[-2]
    b = np.zeros((*shape, 6, 3 * n_loc), dtype=np.float64)
    gx, gy, gz = grad[..., 0], grad[..., 1], grad[..., 2]
    b[..., 0, 0::3] = gx
    b[..., 1, 1::3] = gy
    b[..., 2, 2::3] = gz
    b[..., 3, 1::3] = gz
    b[..., 3, 2::3] = gy
    b[..., 4, 0::3] = gz
    b[..., 4, 2::3] = gx
    b[..., 5, 0::3] = gy
    b[..., 5, 1::3] = gx
    return b


@dataclass(frozen=True, slots=True)
class LinearGalerkinSolution3D:
    """Linear-elastic Galerkin solution on the mesh, and its own consistency."""

    displacement_mm: FloatArray  # (N, 3)
    element_forces: FloatArray  # (E, n_loc, 3) internal force of each cell, N
    external_forces: FloatArray  # (N, 3) consistent load vector, N
    held: NDArray[np.bool_]  # (N, 3)
    relative_residual: float  # max |K u - F| at free dofs / max |F|


def solve_linear_galerkin_3d(
    mesh: CanonicalMesh3D,
    *,
    youngs_modulus_mpa: float,
    poisson_ratio: float,
    traction_bcs: Sequence[TractionBC3D],
    dirichlet_bcs: Sequence[DirichletBC3D],
) -> LinearGalerkinSolution3D:
    """Small-strain linear elasticity on the mesh with a sparse direct solve.

    The element equilibration needs the exact discrete equilibrium of the field it
    starts from, and the part check's solve is finite-strain, so the linear problem
    the certificate bounds is solved here on the same mesh and loads. Without
    supports the six rigid motions are removed with Lagrange multipliers.
    """
    from scipy.sparse import coo_matrix, csc_matrix, hstack, vstack  # type: ignore[import-untyped]
    from scipy.sparse.linalg import spsolve  # type: ignore[import-untyped]

    from piginot.fem.backend_3d import _tet_quadrature, assemble_surface_tractions_3d

    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    cells = np.asarray(mesh.cells, dtype=np.int64)
    n_nodes, n_loc = nodes.shape[0], cells.shape[1]
    n_dof = 3 * n_nodes
    xi_q, w_q = _tet_quadrature(CellType3D.TET10)  # degree 2: exact stiffness
    det_q, grad_q = _element_kinematics(mesh, xi_q)
    d_mat = _elasticity_matrix(youngs_modulus_mpa, poisson_ratio)
    b = _b_matrix(grad_q)  # (E, Q, 6, 3 n_loc)
    w = det_q * w_q[None, :]
    k_el = np.einsum("eq,eqki,kl,eqlj->eij", w, b, d_mat, b)
    dofs = (3 * cells[:, :, None] + np.arange(3)[None, None, :]).reshape(
        cells.shape[0], -1
    )
    rows = np.repeat(dofs, 3 * n_loc, axis=1).reshape(-1)
    cols = np.tile(dofs, (1, 3 * n_loc)).reshape(-1)
    k_glob = coo_matrix((k_el.reshape(-1), (rows, cols)), shape=(n_dof, n_dof)).tocsr()
    f_ext = assemble_surface_tractions_3d(mesh, traction_bcs)
    held = _dirichlet_dofs(mesh, dirichlet_bcs)
    free = np.flatnonzero(~held.reshape(-1))
    u = np.zeros(n_dof, dtype=np.float64)
    k_ff = k_glob[free][:, free]
    rhs = f_ext.reshape(-1)[free]
    # Rigid motions the supports do not hold are removed with Lagrange multipliers;
    # loads that do not balance in those motions have no solution.
    centre = nodes.mean(axis=0)
    x = (nodes - centre) / max(float(np.max(np.abs(nodes - centre))), 1.0e-300)
    rigid = np.zeros((n_dof, 6), dtype=np.float64)
    for c in range(3):
        rigid[c::3, c] = 1.0
    rigid[1::3, 3], rigid[2::3, 3] = -x[:, 2], x[:, 1]
    rigid[0::3, 4], rigid[2::3, 4] = x[:, 2], -x[:, 0]
    rigid[0::3, 5], rigid[1::3, 5] = -x[:, 1], x[:, 0]
    held_rows = rigid[held.reshape(-1)]
    if held_rows.shape[0]:
        sv, vt = _svd_rows(held_rows, full_matrices=True)
        rank = int(np.sum(sv > 1.0e-10 * max(float(sv[0]), 1.0e-300)))
        loose = rigid @ vt[rank:].T
    else:
        loose = rigid
    if loose.shape[1]:
        unbalanced = np.abs(loose.T @ f_ext.reshape(-1))
        if float(np.max(unbalanced)) > 1.0e-9 * max(
            float(np.sum(np.abs(f_ext))), 1.0e-300
        ):
            raise ValueError(
                "the supports leave the part free to move and the loads do not "
                "balance in that motion"
            )
        scale = float(k_ff.diagonal().max())
        r_s = csc_matrix(loose[free] * scale)
        n_l = loose.shape[1]
        aug = vstack(
            (hstack((k_ff, r_s)), hstack((r_s.T, csc_matrix((n_l, n_l)))))
        ).tocsc()
        sol = spsolve(
            aug, np.concatenate((rhs, np.zeros(n_l))), permc_spec="MMD_AT_PLUS_A"
        )
        u[free] = np.asarray(sol, dtype=np.float64)[: free.size]
    else:
        u[free] = np.asarray(
            spsolve(k_ff.tocsc(), rhs, permc_spec="MMD_AT_PLUS_A"), dtype=np.float64
        )
    if not bool(np.all(np.isfinite(u))):
        raise ValueError(
            "the linear problem is singular: the supports leave the part free to move"
        )
    res = k_glob @ u - f_ext.reshape(-1)
    f_max = max(float(np.max(np.abs(f_ext))), float(np.finfo(np.float64).tiny))
    rel_res = float(np.max(np.abs(res[free]))) / f_max if free.size else 0.0
    u_el = u[dofs]  # (E, 3 n_loc)
    f_el = np.einsum("eij,ej->ei", k_el, u_el).reshape(cells.shape[0], n_loc, 3)
    return LinearGalerkinSolution3D(
        displacement_mm=u.reshape(n_nodes, 3),
        element_forces=f_el,
        external_forces=f_ext,
        held=held,
        relative_residual=rel_res,
    )


# ---------------------------------------------------------------------------
# Step 1: equilibrated face tractions
# ---------------------------------------------------------------------------


def _face_lagrange(degree: int) -> tuple[FloatArray, FloatArray]:
    """Face P_p Lagrange nodes and their Bernstein conversion.

    Returns ``(mass (n, n), lag_to_bern (n, n))`` on a unit-area triangle with
    nodes ``(c0, c1, c2[, m01, m12, m02])``: ``mass[i, j] = int phi_i phi_j`` and
    ``lag_to_bern @ nodal_values`` gives the Bernstein coefficients.
    """
    corners = np.eye(3, dtype=np.float64)
    if degree == 1:
        pts = corners
    else:
        pts = np.vstack((corners, [[0.5, 0.5, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5]]))
    vand = bernstein_values(degree, pts)  # (n_nodes, n_bern): value of B_j at node i
    lag_to_bern = np.linalg.inv(vand)  # nodal values -> Bernstein coefficients
    # phi_i = sum_j (vand^{-1})_{j i} B_j
    gram = bernstein_gram(degree, 2)
    mass = lag_to_bern.T @ gram @ lag_to_bern
    return np.asarray(mass), np.asarray(lag_to_bern)


@dataclass(frozen=True, slots=True)
class _FaceTractions:
    face_nodes: IntArray  # (F, 3) sorted corner ids
    owner: IntArray  # (F, 2)
    owner_face: IntArray  # (F, 2)
    normal: FloatArray  # (F, 3) unit, outward of owner 0
    bernstein: FloatArray  # (F, n_face, 3) traction on ``normal``, sorted-corner order
    known: NDArray[np.bool_]  # (F, n_face, 3) fixed by a load or a free face


def _equilibrated_face_tractions(
    mesh: CanonicalMesh3D,
    galerkin: LinearGalerkinSolution3D,
    corner_stress: FloatArray,
    *,
    traction_bcs: Sequence[TractionBC3D],
    dirichlet_bcs: Sequence[DirichletBC3D],
) -> _FaceTractions:
    """Ladevèze element equilibration of the face tractions, node by node."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components  # type: ignore[import-untyped]
    from scipy.sparse.linalg import spsolve

    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    cells = np.asarray(mesh.cells, dtype=np.int64)
    corners = cells[:, :4]
    n_cells = cells.shape[0]
    p2 = mesh.cell_type is CellType3D.TET10
    degree = 2 if p2 else 1
    nf = 6 if p2 else 3

    owner, owner_face, face_nodes, n_owners = face_table(corners)
    n_faces = face_nodes.shape[0]
    p0 = nodes[face_nodes[:, 0]]
    cross = np.cross(nodes[face_nodes[:, 1]] - p0, nodes[face_nodes[:, 2]] - p0)
    area = 0.5 * np.linalg.norm(cross, axis=1)
    normal = cross / (2.0 * area[:, None])
    opp = corners[owner[:, 0], owner_face[:, 0]]
    flip = np.einsum("fi,fi->f", nodes[opp] - p0, normal) > 0.0
    normal = np.where(flip[:, None], -normal, normal)

    # Lagrange nodes of each face (sorted corners, then mid-edge nodes)
    lagr = np.empty((n_faces, nf), dtype=np.int64)
    lagr[:, :3] = face_nodes
    if p2:
        e_pairs = np.concatenate(
            [np.sort(cells[:, [a, b]], axis=1) for a, b in TET10_EDGES]
        )
        e_mid = np.concatenate([cells[:, off] for off in range(4, 10)])
        n_nodes = nodes.shape[0]
        key = e_pairs[:, 0] * n_nodes + e_pairs[:, 1]
        ukey, first = np.unique(key, return_index=True)
        umid = e_mid[first]
        for col, (a, b) in zip((3, 4, 5), ((0, 1), (1, 2), (0, 2)), strict=True):
            q = face_nodes[:, a] * n_nodes + face_nodes[:, b]
            loc = np.searchsorted(ukey, q)
            if bool(np.any(loc >= ukey.size)) or bool(np.any(ukey[loc] != q)):
                raise ValueError("a face edge has no mid-edge node")
            lagr[:, col] = umid[loc]

    mass_ref, lag_to_bern = _face_lagrange(degree)
    phi_int = mass_ref.sum(axis=1)  # int phi_i over a unit-area face

    # cell -> (face, sign) for each local face
    cell_face = np.empty((n_cells, 4), dtype=np.int64)
    cell_sign = np.empty((n_cells, 4), dtype=np.float64)
    for slot, sign in ((0, 1.0), (1, -1.0)):
        ok = owner[:, slot] >= 0
        cell_face[owner[ok, slot], owner_face[ok, slot]] = np.flatnonzero(ok)
        cell_sign[owner[ok, slot], owner_face[ok, slot]] = sign

    # Known and unknown projections b[f, j, c] = int_face g_c phi_j
    boundary = n_owners == 1
    applied = np.zeros((n_faces, 3), dtype=np.float64)
    free_bc = np.ones((n_faces, 3), dtype=bool)
    bidx = np.flatnonzero(boundary)
    applied[bidx], free_bc[bidx] = boundary_face_loads(
        mesh, face_nodes[bidx], traction_bcs=traction_bcs, dirichlet_bcs=dirichlet_bcs
    )
    known = np.zeros((n_faces, nf, 3), dtype=bool)
    known[boundary] = free_bc[boundary][:, None, :]
    b_known = np.where(
        known, applied[:, None, :] * (area[:, None] * phi_int[None, :])[:, :, None], 0.0
    )

    # Target b_bar: the average of the two cells' stresses on the face, projected.
    # corner_stress (E, 4, 6) is each cell's own (linear) stress at its corners.
    lin_on_face = np.empty((nf, 3), dtype=np.float64)  # int phi_i lambda_m / area
    bq, wq = simplex_quadrature(4, 2)
    phi_q = bernstein_values(degree, bq) @ lag_to_bern  # (Q, nf) Lagrange values
    lin_on_face[:] = np.einsum("q,qi,qm->im", wq, phi_q, bq)
    cell_tens = voigt_to_tensor(corner_stress)  # (E, 4, 3, 3)
    b_bar = np.zeros((n_faces, nf, 3), dtype=np.float64)
    count = np.zeros(n_faces, dtype=np.float64)
    for slot in (0, 1):
        has = np.flatnonzero(owner[:, slot] >= 0)
        cell = owner[has, slot]
        # stress of that cell at the three sorted face corners
        corner_slot = np.argmax(
            corners[cell][:, None, :] == face_nodes[has][:, :, None], axis=2
        )  # (f, 3)
        sig = cell_tens[cell[:, None], corner_slot]  # (f, 3, 3, 3)
        trac = np.einsum("fmij,fj->fmi", sig, normal[has])  # (f, 3 corners, 3)
        b_bar[has] += area[has, None, None] * np.einsum(
            "im,fmc->fic", lin_on_face, trac
        )
        count[has] += 1.0
    b_bar /= count[:, None, None]

    # Unknown numbering
    unknown = ~known
    unk_id = np.full((n_faces, nf, 3), -1, dtype=np.int64)
    unk_id[unknown] = np.arange(int(np.sum(unknown)), dtype=np.int64)
    n_unk = int(np.sum(unknown))

    # Equations: cell e, local node a, component c
    local_face_nodes: list[list[int]] = []
    for s in range(4):
        on_face = list(LOCAL_FACES[s])
        if p2:
            fs = set(LOCAL_FACES[s])
            on_face += [
                off
                for off, (a, b) in enumerate(TET10_EDGES, start=4)
                if a in fs and b in fs
            ]
        local_face_nodes.append(on_face)
    eq_rows: list[IntArray] = []
    eq_cols: list[IntArray] = []
    eq_vals: list[FloatArray] = []
    rhs = galerkin.element_forces.copy()  # (E, n_loc, 3)
    n_loc = cells.shape[1]
    eq_index = (
        np.arange(n_cells)[:, None, None] * n_loc + np.arange(n_loc)[None, :, None]
    ) * 3 + np.arange(3)[None, None, :]
    for s in range(4):
        f_s = cell_face[:, s]
        sgn = cell_sign[:, s]
        for a in local_face_nodes[s]:
            glob = cells[:, a]
            j = np.argmax(lagr[f_s] == glob[:, None], axis=1)
            for c in range(3):
                ids = unk_id[f_s, j, c]
                has = ids >= 0
                rhs[~has, a, c] -= sgn[~has] * b_known[f_s[~has], j[~has], c]
                eq_rows.append(eq_index[has, a, c])
                eq_cols.append(ids[has])
                eq_vals.append(sgn[has])
    n_eq = n_cells * n_loc * 3
    d_mat = coo_matrix(
        (np.concatenate(eq_vals), (np.concatenate(eq_rows), np.concatenate(eq_cols))),
        shape=(n_eq, n_unk),
    ).tocsr()
    rhs_vec = rhs.reshape(-1)

    # Minimise |b - b_bar| subject to D b = rhs: b = b_bar + D^T lam.
    lap = (d_mat @ d_mat.T).tocsr()
    lap.eliminate_zeros()
    n_comp, labels = connected_components(lap, directed=False)
    diag = lap.diagonal()
    row_sum = np.asarray(lap.sum(axis=1)).reshape(-1)
    grounded_row = row_sum > 0.5  # an unknown seen by one cell only (a reaction)
    grounded = np.zeros(n_comp, dtype=bool)
    grounded[labels[grounded_row]] = True
    # Drop one equation per floating component; its consistency is the discrete
    # equilibrium of the Galerkin solution at that node.
    _, first_of = np.unique(labels, return_index=True)
    drop = np.zeros(n_eq, dtype=bool)
    drop[first_of[~grounded]] = True
    drop |= diag == 0.0  # equations with no unknown at all
    keep = np.flatnonzero(~drop)
    b_bar_unk = b_bar[unknown]
    d_k = d_mat[keep]
    lam = spsolve(
        (d_k @ d_k.T).tocsc(),
        rhs_vec[keep] - d_k @ b_bar_unk,
        permc_spec="MMD_AT_PLUS_A",
    )
    b_unk = b_bar_unk + d_k.T @ np.asarray(lam, dtype=np.float64)
    b_all = b_known.copy()
    b_all[unknown] = b_unk

    # Face tractions: nodal values from the projections, then Bernstein coefficients.
    inv_mass = np.linalg.inv(mass_ref)
    nodal = np.einsum("ij,fjc->fic", inv_mass, b_all) / area[:, None, None]
    bern = np.einsum("ij,fjc->fic", lag_to_bern, nodal)
    # Loaded and free faces carry their applied traction exactly.
    bern = np.where(known[:, :1, :], applied[:, None, :], bern)
    return _FaceTractions(
        face_nodes=face_nodes,
        owner=owner,
        owner_face=owner_face,
        normal=normal,
        bernstein=bern,
        known=np.broadcast_to(known[:, :1, :], bern.shape).copy(),
    )


# ---------------------------------------------------------------------------
# Step 2: the energy of each composite tetrahedron as a function of its tractions
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _ElementSystem:
    """Per-cell maps between the global face-traction vector and the composite cell.

    The global vector holds, per face, the Bernstein coefficients of the traction on
    the face normal (outward of its first cell), in sorted-corner order.
    """

    columns: IntArray  # (E, n_out) global index of each local datum (s, m, j)
    to_reference: FloatArray  # (E, 4, 3, 3) sign * area ratio * A^{-1} per face
    det_a: FloatArray  # (E,)
    voigt_t: FloatArray  # (E, 6, 6): voigt(A S A^T) = T voigt(S)
    hessian: FloatArray  # (E, n_out, n_out): |sigma*|^2 = g^T H g (min over modes)
    equilibrium: FloatArray  # (E, 6, n_out): rows that vanish iff the cell balances
    null_solve: FloatArray  # (E, d, n_out): interior modes c = null_solve @ g_ref


def _element_system(
    mesh: CanonicalMesh3D,
    faces: _FaceTractions,
    ref: _AlfeldReference,
    compliance: FloatArray,
) -> _ElementSystem:
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    corners = np.asarray(mesh.cells, dtype=np.int64)[:, :4]
    n_cells = corners.shape[0]
    nfc = ref.n_face
    n_out = 4 * nfc * 3
    tables = _face_permutation_tables(ref.degree)
    cell_face = np.empty((n_cells, 4), dtype=np.int64)
    cell_sign = np.empty((n_cells, 4), dtype=np.float64)
    for slot, sign in ((0, 1.0), (1, -1.0)):
        ok = faces.owner[:, slot] >= 0
        cell_face[faces.owner[ok, slot], faces.owner_face[ok, slot]] = np.flatnonzero(
            ok
        )
        cell_sign[faces.owner[ok, slot], faces.owner_face[ok, slot]] = sign
    columns = np.empty((n_cells, 4, nfc, 3), dtype=np.int64)
    area_ratio = np.empty((n_cells, 4), dtype=np.float64)
    for s in range(4):
        glob = corners[:, list(LOCAL_FACES[s])]
        place = _face_placements(glob)
        f_s = cell_face[:, s]
        for perm, table in tables.items():
            sel = np.flatnonzero(np.all(place == np.asarray(perm), axis=1))
            if sel.size:
                columns[sel, s] = (
                    f_s[sel, None, None] * nfc + table[None, :, None]
                ) * 3 + np.arange(3)[None, None, :]
        pa, pb, pc = (nodes[glob[:, m]] for m in range(3))
        area_ratio[:, s] = (
            0.5 * np.linalg.norm(np.cross(pb - pa, pc - pa), axis=1) / ref.face_area[s]
        )
    x0 = nodes[corners[:, 0]]
    a_mat = np.stack([nodes[corners[:, m]] - x0 for m in (1, 2, 3)], axis=-1)
    det_a = np.linalg.det(a_mat)
    if bool(np.any(~np.isfinite(det_a))) or bool(np.any(det_a <= 0.0)):
        raise ValueError("every cell needs a strictly positive orientation")
    to_ref = (cell_sign * area_ratio)[:, :, None, None] * np.linalg.inv(a_mat)[:, None]
    t_mat = _voigt_transform(a_mat)
    # C = T^T S T: the compliance seen by the reference coefficients
    c_mat = np.einsum(
        "eba,ebd->ead", t_mat, np.einsum("bc,ecd->ebd", compliance, t_mat)
    )
    q_ref = np.einsum("eab,abnm->enm", c_mat, ref.data_gram)
    d = ref.null.shape[1]
    if d:
        pmn = np.einsum("eab,abnd->end", c_mat, ref.data_null_gram)
        nmn = np.einsum("eab,abpq->epq", c_mat, ref.null_gram)
        null_solve = -np.linalg.solve(nmn, np.swapaxes(pmn, 1, 2))  # (E, d, n_out)
        q_ref = q_ref + pmn @ null_solve
    else:
        null_solve = np.zeros((n_cells, 0, n_out), dtype=np.float64)
    q_ref /= det_a[:, None, None]
    q5 = q_ref.reshape(n_cells, 4, nfc, 3, 4, nfc, 3)
    tmp = np.einsum("ebri,ebmrcnt->ebmicnt", to_ref, q5)
    hessian = np.einsum("ebmicnt,ectj->ebmicnj", tmp, to_ref).reshape(
        n_cells, n_out, n_out
    )
    w5 = ref.compatibility.reshape(6, 4, nfc, 3)
    equilibrium = np.einsum("kbmr,ebri->ekbmi", w5, to_ref).reshape(n_cells, 6, n_out)
    return _ElementSystem(
        columns=columns.reshape(n_cells, n_out),
        to_reference=to_ref,
        det_a=det_a,
        voigt_t=t_mat,
        hessian=0.5 * (hessian + np.swapaxes(hessian, 1, 2)),
        equilibrium=equilibrium,
        null_solve=null_solve,
    )


def _apply_hessian(system: _ElementSystem, g: FloatArray) -> FloatArray:
    """``H g`` for the global face-traction vector, without forming ``H``."""
    local = g[system.columns]
    out = np.zeros_like(g)
    np.add.at(out, system.columns, (system.hessian @ local[:, :, None])[:, :, 0])
    return out


# ---------------------------------------------------------------------------
# Step 3: lower the energy with moves that keep every cell in balance
# ---------------------------------------------------------------------------


def _ring_modes(
    faces: _FaceTractions,
    system: _ElementSystem,
    free: NDArray[np.bool_],
    n_face: int,
) -> tuple[NDArray[np.int32], IntArray, FloatArray, FloatArray]:
    """Self-equilibrated traction patterns on the faces around each mesh edge.

    The faces sharing an edge and the cells around it form a ring. A traction pattern
    on those faces that leaves each ring cell in balance can be added to any
    admissible tractions without breaking admissibility. Patterns that would change a
    fixed (loaded or free-face) traction are excluded. Together they span every
    balanced change of the tractions (checked numerically on test meshes), so the
    energy minimum over them is the minimum over the whole composite space.

    Returns the sparse pattern matrix in CSC form ``(row indices, column pointers,
    values)`` over the global traction vector, and each pattern's energy
    ``phi^T H phi`` (for preconditioning).
    """
    face_nodes = faces.face_nodes
    n_faces = face_nodes.shape[0]
    pairs = np.concatenate(
        [face_nodes[:, [0, 1]], face_nodes[:, [1, 2]], face_nodes[:, [0, 2]]]
    )
    face_of = np.tile(np.arange(n_faces, dtype=np.int64), 3)
    big = int(face_nodes.max()) + 1
    key = pairs[:, 0] * big + pairs[:, 1]
    order = np.argsort(key, kind="stable")
    key_s, face_s = key[order], face_of[order]
    starts = np.flatnonzero(np.r_[True, key_s[1:] != key_s[:-1]])
    counts = np.diff(np.r_[starts, key_s.size])
    owner = faces.owner
    per_face = n_face * 3
    n_out_c = system.columns.shape[1]
    g_size = n_faces * per_face
    rows_out: list[NDArray[np.int32]] = []
    nnz_out: list[IntArray] = []
    vals_out: list[FloatArray] = []
    diag_out: list[FloatArray] = []
    n_modes = 0
    for n_f in np.unique(counts):
        ring_ids = np.flatnonzero(counts == n_f)
        ring_faces = face_s[starts[ring_ids][:, None] + np.arange(n_f)[None, :]]
        # ring cells: owners of ring faces, as a fixed-width list per ring
        cand = owner[ring_faces].reshape(ring_faces.shape[0], -1)  # (R, 2 n_f)
        cand_sorted = np.sort(cand, axis=1)
        dup = np.zeros_like(cand_sorted, dtype=bool)
        dup[:, 1:] = cand_sorted[:, 1:] == cand_sorted[:, :-1]
        cand_sorted = np.where(dup | (cand_sorted < 0), -1, cand_sorted)
        n_c_max = int(np.max(np.sum(cand_sorted >= 0, axis=1)))
        ring_cells = -np.sort(-cand_sorted, axis=1)[:, :n_c_max]  # valid first, -1 pad
        n_d = int(n_f) * per_face
        dofs = (ring_faces[:, :, None] * per_face + np.arange(per_face)).reshape(
            ring_faces.shape[0], n_d
        )
        for lo in range(0, ring_ids.size, 512):
            sl = slice(lo, min(lo + 512, ring_ids.size))
            d_g = dofs[sl]
            cells_g = ring_cells[sl]
            n_r = d_g.shape[0]
            mat = np.zeros((n_r, 6 * n_c_max + n_d, n_d), dtype=np.float64)
            h_ring = np.zeros((n_r, n_d, n_d), dtype=np.float64)
            rr = np.arange(n_r)[:, None]
            for jc in range(n_c_max):
                cell = cells_g[:, jc]
                ok = cell >= 0
                safe = np.where(ok, cell, 0)
                cols = system.columns[safe]  # (n_r, n_out) global ids
                # local column of each ring dof in this cell, or -1
                order_c = np.argsort(cols, axis=1)
                sorted_c = np.take_along_axis(cols, order_c, axis=1)
                big_c = int(g_size) + 1
                flat = (sorted_c + rr * big_c).reshape(-1)
                want = (d_g + rr * big_c).reshape(-1)
                pos = np.minimum(np.searchsorted(flat, want), flat.size - 1)
                found = (flat[pos] == want).reshape(n_r, n_d) & ok[:, None]
                p_loc = np.clip(pos.reshape(n_r, n_d) - rr * n_out_c, 0, n_out_c - 1)
                loc = np.take_along_axis(order_c, p_loc, axis=1)
                loc = np.where(found, loc, 0)
                eq = system.equilibrium[safe]  # (n_r, 6, n_out)
                mat[:, 6 * jc : 6 * jc + 6, :] = np.where(
                    found[:, None, :],
                    np.take_along_axis(eq, loc[:, None, :], axis=2),
                    0.0,
                )
                h_e = system.hessian[safe]
                h_sub = h_e[rr[:, :, None], loc[:, :, None], loc[:, None, :]]
                h_ring += np.where(found[:, :, None] & found[:, None, :], h_sub, 0.0)
            fixed = ~free[d_g]  # (n_r, n_d)
            idx = np.arange(n_d)
            mat[:, 6 * n_c_max + idx, idx] = fixed.astype(np.float64)
            scale = np.maximum(
                np.max(np.abs(mat), axis=(1, 2)), np.finfo(np.float64).tiny
            )
            mat /= scale[:, None, None]
            sv, vt = _svd_rows(mat, full_matrices=False)
            null = sv < 1.0e-10 * np.maximum(sv[:, :1], np.finfo(np.float64).tiny)
            r_idx, m_idx = np.nonzero(null)
            if r_idx.size == 0:
                continue
            vecs = vt[r_idx, m_idx, :]  # (M, n_d)
            n_modes += r_idx.size
            rows_out.append(d_g[r_idx].reshape(-1).astype(np.int32))
            nnz_out.append(np.full(r_idx.size, n_d, dtype=np.int64))
            vals_out.append(vecs.reshape(-1))
            energy_all = np.einsum(
                "rmd,rmd->rm", vt, np.swapaxes(h_ring @ np.swapaxes(vt, 1, 2), 1, 2)
            )
            diag_out.append(energy_all[r_idx, m_idx])
    if not rows_out:
        return (
            np.zeros(0, dtype=np.int32),
            np.zeros(1, dtype=np.int64),
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.float64),
        )
    indptr = np.concatenate(([0], np.cumsum(np.concatenate(nnz_out))))
    rows_all = np.concatenate(rows_out)
    rows_out.clear()
    vals_all = np.concatenate(vals_out)
    vals_out.clear()
    return rows_all, indptr, vals_all, np.concatenate(diag_out)


@dataclass(frozen=True, slots=True)
class EnergyDescent:
    """How the complementary energy was lowered from the element-equilibration start."""

    start_energy_mj: float
    final_energy_mj: float
    iterations: int
    patterns: int
    converged: bool


def _lower_energy(
    g0: FloatArray,
    system: _ElementSystem,
    modes: tuple[NDArray[np.int32], IntArray, FloatArray, FloatArray],
    *,
    reference_energy_mj: float,
    max_iterations: int,
    rel_tol: float,
) -> tuple[FloatArray, EnergyDescent]:
    """Preconditioned conjugate gradients on the pattern amplitudes.

    Every iterate is admissible, so stopping early only loosens the bound. It stops
    when the energy dropped by less than ``rel_tol`` of the remaining gap to
    ``reference_energy_mj`` over the last ten iterations.
    """
    from scipy.sparse import csc_matrix

    rows, indptr, vals, diag = modes
    n_modes = int(diag.size)
    start = 0.5 * float(g0 @ _apply_hessian(system, g0))
    if n_modes == 0:
        return g0, EnergyDescent(start, start, 0, 0, True)
    phi = csc_matrix((vals, rows, indptr), shape=(g0.size, n_modes), copy=False)
    phi_t = phi.T  # CSR view, no copy

    def a_op(v: FloatArray) -> FloatArray:
        return np.asarray(phi_t @ _apply_hessian(system, np.asarray(phi @ v)))

    m_inv = 1.0 / np.maximum(diag, 1.0e-30 * max(float(np.max(diag)), 1.0e-300))

    c = np.zeros(n_modes, dtype=np.float64)
    r = -np.asarray(phi_t @ _apply_hessian(system, g0))
    z = m_inv * r
    p = z.copy()
    rz = float(r @ z)
    energy = start
    recent: list[float] = []
    done = 0
    converged = False
    for it in range(1, max_iterations + 1):
        done = it
        if rz <= 0.0:
            converged = True
            break
        ap = a_op(p)
        pap = float(p @ ap)
        if pap <= 0.0:
            converged = True
            break
        alpha = rz / pap
        c += alpha * p
        r -= alpha * ap
        drop = 0.5 * alpha * rz
        energy -= drop
        recent.append(drop)
        # Stop once the last ten steps gained less than rel_tol of the remaining gap,
        # or nothing above rounding of the energy itself.
        floor = 1.0e-13 * abs(energy)
        if len(recent) >= 10:
            gap = max(energy - reference_energy_mj, 0.0)
            if sum(recent[-10:]) <= max(rel_tol * gap, floor):
                converged = True
                break
        elif drop <= floor:
            converged = True
            break
        z = m_inv * r
        rz_new = float(r @ z)
        p = z + (rz_new / rz) * p
        rz = rz_new
    g = g0 + np.asarray(phi @ c)
    final = 0.5 * float(g @ _apply_hessian(system, g))
    return g, EnergyDescent(start, final, done, n_modes, converged)


# ---------------------------------------------------------------------------
# The balanced stress
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class EquilibratedStress3D:
    """The balanced stress and how it was built."""

    stress: PiecewiseStress3D
    complementary_energy_mj: float  # 0.5 * int sigma : S sigma, an upper bound
    galerkin_energy_mj: float  # energy of the linear Galerkin solution, a lower bound
    galerkin_relative_residual: float
    descent: EnergyDescent


def _voigt_transform(a_mat: FloatArray) -> FloatArray:
    """``T (E, 6, 6)`` with ``voigt(A S A^T) = T voigt(S)`` for symmetric ``S``."""
    basis = voigt_basis_tensors()
    m = np.einsum("eia,cab,ejb->ecij", a_mat, basis, a_mat)  # (E, 6, 3, 3)
    t = np.empty((a_mat.shape[0], 6, 6), dtype=np.float64)
    for r, (i, j) in enumerate(VOIGT_PAIRS):
        t[:, r, :] = m[:, :, i, j]
    return t


def _composite_stress(
    mesh: CanonicalMesh3D,
    g: FloatArray,
    system: _ElementSystem,
    ref: _AlfeldReference,
) -> PiecewiseStress3D:
    """Each cell's composite stress for the global tractions ``g`` (Bernstein form)."""
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    corners = np.asarray(mesh.cells, dtype=np.int64)[:, :4]
    n_cells = corners.shape[0]
    nfc, n_k = ref.n_face, ref.n_k
    local = g[system.columns].reshape(n_cells, 4, nfc, 3)
    g_ref = np.einsum("esij,esmj->esmi", system.to_reference, local).reshape(
        n_cells, -1
    )
    x_hat = g_ref @ ref.particular.T
    if ref.null.shape[1]:
        c = np.einsum("edn,en->ed", system.null_solve, g_ref)
        x_hat = x_hat + c @ ref.null.T
    x4 = x_hat.reshape(n_cells, 4, n_k, 6)
    coef = (
        np.einsum("eab,esjb->esja", system.voigt_t, x4)
        / system.det_a[:, None, None, None]
    )
    n_nodes = nodes.shape[0]
    centroid_id = n_nodes + np.arange(n_cells, dtype=np.int64)
    sub_cells = np.empty((n_cells, 4, 4), dtype=np.int64)
    for s in range(4):
        sub_cells[:, s, :3] = corners[:, list(LOCAL_FACES[s])]
        sub_cells[:, s, 3] = centroid_id
    return PiecewiseStress3D(
        nodes=np.vstack((nodes, nodes[corners].mean(axis=1))),
        cells=sub_cells.reshape(-1, 4),
        parent_cell=np.repeat(np.arange(n_cells, dtype=np.int64), 4),
        degree=ref.degree,
        coefficients=coef.reshape(-1, n_k, 6),
        reference_sub_xi=ref.sub_vertex_xi,
    )


def equilibrate_stress_3d(
    mesh: CanonicalMesh3D,
    *,
    youngs_modulus_mpa: float,
    poisson_ratio: float,
    traction_bcs: Sequence[TractionBC3D],
    dirichlet_bcs: Sequence[DirichletBC3D],
    max_iterations: int = 400,
    rel_tol: float = 1.0e-3,
    max_cells: int = MAX_EQUILIBRATION_CELLS,
) -> EquilibratedStress3D:
    """Build a stress in exact equilibrium with the loads (see the module docstring).

    Raises ``ValueError`` when :func:`equilibration_ineligibility` gives a reason or
    the supports leave the part free to move.
    """
    reason = equilibration_ineligibility(mesh, dirichlet_bcs, max_cells=max_cells)
    if reason is not None:
        raise ValueError(reason)
    from piginot.certify.hypercircle import isotropic_compliance_voigt
    from piginot.fem.backend_3d import _tet_quadrature

    galerkin = solve_linear_galerkin_3d(
        mesh,
        youngs_modulus_mpa=youngs_modulus_mpa,
        poisson_ratio=poisson_ratio,
        traction_bcs=traction_bcs,
        dirichlet_bcs=dirichlet_bcs,
    )
    cells = np.asarray(mesh.cells, dtype=np.int64)
    n_cells = cells.shape[0]
    d_mat = _elasticity_matrix(youngs_modulus_mpa, poisson_ratio)
    s_mat = np.asarray(
        isotropic_compliance_voigt(youngs_modulus_mpa, poisson_ratio, mode="3d")
    )
    u_el = galerkin.displacement_mm[cells].reshape(n_cells, -1)
    _, grad_c = _element_kinematics(mesh, _REF_VERTICES)
    corner_stress = np.einsum("kl,eqlj,ej->eqk", d_mat, _b_matrix(grad_c), u_el)
    xi_q, w_q = _tet_quadrature(CellType3D.TET10)
    det_q, grad_q = _element_kinematics(mesh, xi_q)
    sig_q = np.einsum("kl,eqlj,ej->eqk", d_mat, _b_matrix(grad_q), u_el)
    galerkin_energy = 0.5 * float(
        np.sum(det_q * w_q[None, :] * np.einsum("eqk,kl,eql->eq", sig_q, s_mat, sig_q))
    )

    faces = _equilibrated_face_tractions(
        mesh,
        galerkin,
        corner_stress,
        traction_bcs=traction_bcs,
        dirichlet_bcs=dirichlet_bcs,
    )
    ref = alfeld_reference(2 if mesh.cell_type is CellType3D.TET10 else 1)
    system = _element_system(mesh, faces, ref, s_mat)
    g0 = faces.bernstein.reshape(-1)
    free = ~faces.known.reshape(-1)
    modes = _ring_modes(faces, system, free, ref.n_face)
    g, descent = _lower_energy(
        g0,
        system,
        modes,
        reference_energy_mj=galerkin_energy,
        max_iterations=max_iterations,
        rel_tol=rel_tol,
    )
    # Loaded and free faces keep their applied traction bit for bit.
    g = np.where(free, g, g0)
    stress = _composite_stress(mesh, g, system, ref)
    return EquilibratedStress3D(
        stress=stress,
        complementary_energy_mj=descent.final_energy_mj,
        galerkin_energy_mj=galerkin_energy,
        galerkin_relative_residual=galerkin.relative_residual,
        descent=descent,
    )


__all__ = (
    "EnergyDescent",
    "EquilibratedStress3D",
    "MAX_EQUILIBRATION_CELLS",
    "LinearGalerkinSolution3D",
    "PiecewiseResiduals",
    "PiecewiseStress3D",
    "alfeld_reference",
    "boundary_face_loads",
    "equilibrate_stress_3d",
    "equilibration_ineligibility",
    "face_table",
    "measure_piecewise_residuals",
    "multi_indices",
    "simplex_quadrature",
    "solve_linear_galerkin_3d",
)
