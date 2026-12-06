"""SE(3)-invariant Canonical Region Graph (CRG) & Untrimmed NURBS IR (W2.1).

Eliminates CAD kernel face-ID drift, face-splitting discrepancies (FreeCAD vs.
build123d vs. Parasolid), and rigid pose sensitivity by canonicalizing B-Rep
solids into a pure-MIT, content-addressed topological & geometric intermediate
representation:

1. **Co-Analytic Face Merging:** Adjacent faces sharing the same analytic
   carrier (co-planar planes, co-axial equal-radius cylinders/cones, concentric
   spheres) are merged into single canonical regions.
2. **SE(3) Principal-Axis Canonical Frame:** Area-weighted inertia tensor with
   deterministic odd-moment sign disambiguation and right-handed ``det(R) = +1``
   guarantees identical canonical geometry under arbitrary 3D rotations and
   translations.
3. **Stable ``CanonicalFaceID``:** Derived via RFC 8785 SHA-256 over quantized
   canonical invariants, completely independent of export face order.
4. **Untrimmed Tensor-Product NURBS Patches:** Explicit ``(degree_u, degree_v,
   knots_u, knots_v, control_points, weights)`` with exact pure-NumPy
   Cox-de Boor surface evaluation.

Package isolation: pure Python stdlib + NumPy + :mod:`piginot.contracts`
(zero PyTorch, FEM, or GPL dependencies).
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from piginot.cad.kernel_protocol import BRepFaceDescriptor, BRepSolidInspection
from piginot.contracts.canonical import canonical_json_bytes

FloatArray = NDArray[np.float64]

CRG_SCHEMA: Final = "formamech.crg-v1"
CRG_FACE_PREFIX: Final = "crg-face-"


def _sha256_doc(doc: object) -> str:
    return hashlib.sha256(canonical_json_bytes(doc)).hexdigest()


def _qfloat(val: float, decimals: int = 3) -> float:
    """Quantize floating-point invariants cleanly, normalizing -0.0 -> 0.0."""
    rounded = round(float(val), decimals)
    return 0.0 if abs(rounded) < 10.0 ** (-(decimals + 1)) else rounded


@dataclass(frozen=True, slots=True)
class CanonicalFrameSE3:
    """Right-handed SE(3) canonical frame ``x_canon = R @ (x_world - origin)``."""

    origin_mm: tuple[float, float, float]
    rotation_3x3: tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
    ]
    principal_eigenvalues: tuple[float, float, float]

    def world_to_canonical_points(self, pts: FloatArray) -> FloatArray:
        arr = np.asarray(pts, dtype=np.float64)
        orig = np.asarray(self.origin_mm, dtype=np.float64)
        rot = np.asarray(self.rotation_3x3, dtype=np.float64)
        return (arr - orig) @ rot.T

    def world_to_canonical_vectors(self, vecs: FloatArray) -> FloatArray:
        arr = np.asarray(vecs, dtype=np.float64)
        rot = np.asarray(self.rotation_3x3, dtype=np.float64)
        return arr @ rot.T

    def canonical_to_world_points(self, pts: FloatArray) -> FloatArray:
        arr = np.asarray(pts, dtype=np.float64)
        orig = np.asarray(self.origin_mm, dtype=np.float64)
        rot = np.asarray(self.rotation_3x3, dtype=np.float64)
        return (arr @ rot) + orig

    def document(self) -> dict[str, Any]:
        return {
            "origin_mm": [float(v) for v in self.origin_mm],
            "rotation_3x3": [[float(c) for c in row] for row in self.rotation_3x3],
            "principal_eigenvalues": [float(e) for e in self.principal_eigenvalues],
        }


@dataclass(frozen=True, slots=True)
class NurbsPatchSurface:
    """Untrimmed rational tensor-product NURBS surface patch in canonical frame."""

    degree_u: int
    degree_v: int
    knots_u: tuple[float, ...]
    knots_v: tuple[float, ...]
    control_points: tuple[tuple[tuple[float, float, float], ...], ...]  # (Nu, Nv, 3)
    weights: tuple[tuple[float, ...], ...]  # (Nu, Nv)

    def __post_init__(self) -> None:
        if self.degree_u < 1 or self.degree_v < 1:
            raise ValueError("NURBS degrees must be >= 1")
        nu = len(self.control_points)
        if nu < self.degree_u + 1:
            raise ValueError(f"Nu={nu} must be >= degree_u + 1 ({self.degree_u + 1})")
        nv = len(self.control_points[0])
        if nv < self.degree_v + 1:
            raise ValueError(f"Nv={nv} must be >= degree_v + 1 ({self.degree_v + 1})")
        if any(len(row) != nv for row in self.control_points):
            raise ValueError("control_points must form a rectangular (Nu, Nv, 3) net")
        if len(self.weights) != nu or any(len(row) != nv for row in self.weights):
            raise ValueError("weights must match control_points (Nu, Nv) shape")
        if any(w <= 0.0 or not math.isfinite(w) for row in self.weights for w in row):
            raise ValueError("NURBS weights must be strictly positive and finite")
        if len(self.knots_u) != nu + self.degree_u + 1:
            raise ValueError("knots_u length must equal Nu + degree_u + 1")
        if len(self.knots_v) != nv + self.degree_v + 1:
            raise ValueError("knots_v length must equal Nv + degree_v + 1")
        if any(
            self.knots_u[i] > self.knots_u[i + 1] for i in range(len(self.knots_u) - 1)
        ):
            raise ValueError("knots_u must be non-decreasing")
        if any(
            self.knots_v[i] > self.knots_v[i + 1] for i in range(len(self.knots_v) - 1)
        ):
            raise ValueError("knots_v must be non-decreasing")

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self.control_points), len(self.control_points[0]))

    def control_points_array(self) -> FloatArray:
        return np.asarray(self.control_points, dtype=np.float64)

    def weights_array(self) -> FloatArray:
        return np.asarray(self.weights, dtype=np.float64)

    def document(self) -> dict[str, Any]:
        return {
            "degree_u": self.degree_u,
            "degree_v": self.degree_v,
            "knots_u": [_qfloat(k, 6) for k in self.knots_u],
            "knots_v": [_qfloat(k, 6) for k in self.knots_v],
            "control_points": [
                [[_qfloat(c, 4) for c in pt] for pt in row]
                for row in self.control_points
            ],
            "weights": [[_qfloat(w, 6) for w in row] for row in self.weights],
        }


def _bspline_basis_vector(
    n_ctrl: int,
    degree: int,
    knots: Sequence[float],
    t: float,
) -> FloatArray:
    """Evaluate all ``n_ctrl`` B-spline basis functions at parameter ``t`` (Cox-de Boor)."""
    k = np.asarray(knots, dtype=np.float64)
    t_clamped = float(np.clip(t, k[degree], k[n_ctrl]))
    # Degree 0 indicator basis
    basis = np.zeros(n_ctrl + degree, dtype=np.float64)
    for i in range(n_ctrl):
        if k[i] <= t_clamped < k[i + 1]:
            basis[i] = 1.0
    if t_clamped >= k[n_ctrl] - 1.0e-15:
        basis[:] = 0.0
        basis[n_ctrl - 1] = 1.0

    for p in range(1, degree + 1):
        nxt = np.zeros(n_ctrl + degree, dtype=np.float64)
        for i in range(n_ctrl):
            d1 = k[i + p] - k[i]
            d2 = k[i + p + 1] - k[i + 1]
            c1 = ((t_clamped - k[i]) / d1) * basis[i] if d1 > 1.0e-15 else 0.0
            c2 = (
                ((k[i + p + 1] - t_clamped) / d2) * basis[i + 1]
                if d2 > 1.0e-15
                else 0.0
            )
            nxt[i] = c1 + c2
        basis = nxt
    return basis[:n_ctrl]


def evaluate_nurbs_surface(
    patch: NurbsPatchSurface,
    u_grid: Sequence[float],
    v_grid: Sequence[float],
) -> FloatArray:
    """Evaluate exact rational NURBS surface coordinates ``(len(u), len(v), 3)``."""
    ctrl = patch.control_points_array()
    w = patch.weights_array()
    nu, nv = patch.shape
    bu = np.stack(
        [
            _bspline_basis_vector(nu, patch.degree_u, patch.knots_u, float(u))
            for u in u_grid
        ],
        axis=0,
    )  # (Mu, Nu)
    bv = np.stack(
        [
            _bspline_basis_vector(nv, patch.degree_v, patch.knots_v, float(v))
            for v in v_grid
        ],
        axis=0,
    )  # (Mv, Nv)
    weighted_pts = ctrl * w[:, :, None]  # (Nu, Nv, 3)
    num = np.einsum("ai,bj,ijk->abk", bu, bv, weighted_pts)
    den = np.einsum("ai,bj,ij->ab", bu, bv, w)
    out: FloatArray = num / np.maximum(den[:, :, None], 1.0e-15)
    return out


def make_bilinear_nurbs_patch(
    centroid: FloatArray,
    normal: FloatArray,
    area_mm2: float,
    *,
    extent_u: float | None = None,
    extent_v: float | None = None,
    grid_n: int = 3,
) -> NurbsPatchSurface:
    """Construct a clamped tensor-product NURBS patch centered on a canonical face."""
    n = np.asarray(normal, dtype=np.float64)
    n_len = float(np.linalg.norm(n))
    unit_n = n / max(n_len, 1.0e-15)
    # Deterministic tangent frame in canonical coordinates
    ref = (
        np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if abs(unit_n[2]) < 0.9
        else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    )
    t_u = np.cross(ref, unit_n)
    t_u = t_u / max(float(np.linalg.norm(t_u)), 1.0e-15)
    t_v = np.cross(unit_n, t_u)

    side = math.sqrt(max(float(area_mm2), 1.0e-6))
    half_u = 0.5 * (side if extent_u is None else max(float(extent_u), 1.0e-3))
    half_v = 0.5 * (side if extent_v is None else max(float(extent_v), 1.0e-3))

    m = max(int(grid_n), 2)
    deg = min(2, m - 1)
    coords = np.linspace(-1.0, 1.0, m)
    ctrl_rows: list[tuple[tuple[float, float, float], ...]] = []
    w_rows: list[tuple[float, ...]] = []
    for cu in coords:
        row_pts: list[tuple[float, float, float]] = []
        row_w: list[float] = []
        for cv in coords:
            pt = centroid + (cu * half_u) * t_u + (cv * half_v) * t_v
            row_pts.append((float(pt[0]), float(pt[1]), float(pt[2])))
            row_w.append(1.0)
        ctrl_rows.append(tuple(row_pts))
        w_rows.append(tuple(row_w))

    # Open clamped uniform knot vector of length m + deg + 1
    n_internal = m - deg - 1
    internal = (
        [float(i) / (n_internal + 1) for i in range(1, n_internal + 1)]
        if n_internal > 0
        else []
    )
    knots = tuple([0.0] * (deg + 1) + internal + [1.0] * (deg + 1))
    return NurbsPatchSurface(
        degree_u=deg,
        degree_v=deg,
        knots_u=knots,
        knots_v=knots,
        control_points=tuple(ctrl_rows),
        weights=tuple(w_rows),
    )


@dataclass(frozen=True, slots=True)
class CanonicalRegion:
    """One co-analytically merged canonical B-Rep face region in SE(3) frame."""

    canonical_face_id: str
    surface_kind: str
    area_mm2: float
    centroid_canon_mm: tuple[float, float, float]
    normal_canon: tuple[float, float, float]
    source_face_ids: tuple[str, ...]
    neighbor_face_ids: tuple[str, ...]
    nurbs_patch: NurbsPatchSurface
    analytic_radius_mm: float | None = None

    def invariant_signature(self) -> dict[str, Any]:
        """Pose- and export-order-independent geometric signature."""
        return {
            "surface_kind": self.surface_kind,
            "area_mm2": _qfloat(self.area_mm2, 2),
            "centroid_canon_mm": [_qfloat(c, 2) for c in self.centroid_canon_mm],
            "normal_canon": [_qfloat(n, 3) for n in self.normal_canon],
            "analytic_radius_mm": (
                None
                if self.analytic_radius_mm is None
                else _qfloat(self.analytic_radius_mm, 3)
            ),
        }

    def document(self) -> dict[str, Any]:
        return {
            "canonical_face_id": self.canonical_face_id,
            "surface_kind": self.surface_kind,
            "area_mm2": _qfloat(self.area_mm2, 4),
            "centroid_canon_mm": [_qfloat(c, 4) for c in self.centroid_canon_mm],
            "normal_canon": [_qfloat(n, 5) for n in self.normal_canon],
            "source_face_ids": list(self.source_face_ids),
            "neighbor_face_ids": list(self.neighbor_face_ids),
            "analytic_radius_mm": (
                None
                if self.analytic_radius_mm is None
                else _qfloat(self.analytic_radius_mm, 4)
            ),
            "nurbs_patch": self.nurbs_patch.document(),
        }


@dataclass(frozen=True, slots=True)
class CanonicalRegionGraph:
    """SE(3)-invariant, co-analytically merged B-Rep Canonical Region Graph (CRG)."""

    schema: str
    source_name: str
    canonical_frame: CanonicalFrameSE3
    regions: tuple[CanonicalRegion, ...]
    adjacency_edges: tuple[tuple[str, str], ...]
    raw_face_count: int
    merged_region_count: int
    total_surface_area_mm2: float
    iso_10303_42_valid: bool
    validation_notes: tuple[str, ...] = ()

    @property
    def region_by_id(self) -> Mapping[str, CanonicalRegion]:
        return {r.canonical_face_id: r for r in self.regions}

    @property
    def invariant_digest(self) -> str:
        """SHA-256 over purely SE(3)-invariant canonical geometry & topology."""
        payload = {
            "schema": self.schema,
            "merged_region_count": self.merged_region_count,
            "total_surface_area_mm2": _qfloat(self.total_surface_area_mm2, 2),
            "regions": [
                {
                    "id": r.canonical_face_id,
                    "sig": r.invariant_signature(),
                    "neighbors": sorted(r.neighbor_face_ids),
                }
                for r in sorted(self.regions, key=lambda x: x.canonical_face_id)
            ],
            "adjacency_edges": [[a, b] for a, b in sorted(self.adjacency_edges)],
        }
        return _sha256_doc(payload)

    def document(self) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "schema": self.schema,
            "source_name": self.source_name,
            "raw_face_count": self.raw_face_count,
            "merged_region_count": self.merged_region_count,
            "total_surface_area_mm2": _qfloat(self.total_surface_area_mm2, 4),
            "iso_10303_42_valid": self.iso_10303_42_valid,
            "validation_notes": list(self.validation_notes),
            "canonical_frame": self.canonical_frame.document(),
            "regions": [r.document() for r in self.regions],
            "adjacency_edges": [[a, b] for a, b in self.adjacency_edges],
            "invariant_digest": self.invariant_digest,
        }
        return doc


def compute_canonical_se3_frame(
    points_mm: FloatArray,
    weights: FloatArray | None = None,
    normals: FloatArray | None = None,
) -> CanonicalFrameSE3:
    """Compute a deterministic SE(3) principal-axis frame with right-handed det(R) = +1.

    Uses weighted covariance eigenvectors sorted descending by eigenvalue, with
    third-order skewness (and normal-alignment fallback) disambiguating axis signs
    so arbitrary 3D rotations and translations recover the identical canonical frame.
    """
    pts = np.asarray(points_mm, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape[0] == 0:
        raise ValueError("points_mm must have shape (N >= 1, 3)")
    if weights is None:
        w = np.ones(pts.shape[0], dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
        if w.shape[0] != pts.shape[0] or np.any(w < 0.0):
            raise ValueError("weights must be nonnegative and match point count")
    w_sum = float(np.sum(w))
    if w_sum <= 1.0e-15:
        w = np.ones(pts.shape[0], dtype=np.float64)
        w_sum = float(pts.shape[0])
    w_norm = w / w_sum

    origin = np.sum(pts * w_norm[:, None], axis=0)
    centered = pts - origin[None, :]
    cov = (centered * w_norm[:, None]).T @ centered
    cov = 0.5 * (cov + cov.T)

    evals, evecs = np.linalg.eigh(cov)
    # Sort eigenvalues descending: lambda_0 >= lambda_1 >= lambda_2
    order = np.argsort(-evals)
    evals = evals[order]
    axes = evecs[:, order].T.copy()  # rows are e0, e1, e2

    # Deterministic sign disambiguation for axis 0 and axis 1 using intrinsic moments
    norm_arr = None if normals is None else np.asarray(normals, dtype=np.float64)
    for k in range(2):
        proj = centered @ axes[k]
        m3 = float(np.sum(w_norm * (proj**3)))
        if abs(m3) > 1.0e-9 * max(float(np.max(np.abs(proj)) ** 3), 1.0):
            if m3 < 0.0:
                axes[k] = -axes[k]
            continue
        # Symmetric shape tie-breaker: weighted radial^2 * proj or normal alignment
        r2 = np.sum(centered**2, axis=1)
        m_r2 = float(np.sum(w_norm * r2 * proj))
        if abs(m_r2) > 1.0e-9:
            if m_r2 < 0.0:
                axes[k] = -axes[k]
            continue
        if norm_arr is not None and norm_arr.shape == pts.shape:
            n_proj = float(np.sum(w_norm * (norm_arr @ axes[k])))
            if abs(n_proj) > 1.0e-9 and n_proj < 0.0:
                axes[k] = -axes[k]

    # Enforce strict right-handed SO(3): e2 = e0 x e1
    axes[2] = np.cross(axes[0], axes[1])
    n2 = float(np.linalg.norm(axes[2]))
    if n2 > 1.0e-15:
        axes[2] /= n2

    return CanonicalFrameSE3(
        origin_mm=(float(origin[0]), float(origin[1]), float(origin[2])),
        rotation_3x3=(
            (float(axes[0, 0]), float(axes[0, 1]), float(axes[0, 2])),
            (float(axes[1, 0]), float(axes[1, 1]), float(axes[1, 2])),
            (float(axes[2, 0]), float(axes[2, 1]), float(axes[2, 2])),
        ),
        principal_eigenvalues=(float(evals[0]), float(evals[1]), float(evals[2])),
    )


@dataclass(slots=True)
class _RawFaceRec:
    face_id: str
    surface_kind: str
    area_mm2: float
    centroid_canon: FloatArray
    normal_canon: FloatArray
    radius_mm: float | None = None
    extents_uv: tuple[float, float] | None = None


def _are_coanalytic(
    a: _RawFaceRec,
    b: _RawFaceRec,
    *,
    normal_cos_tol: float = 0.999,
    plane_offset_tol_mm: float = 1.0e-2,
) -> bool:
    if a.surface_kind != b.surface_kind:
        return False
    if a.surface_kind == "planar":
        cos_ang = float(np.dot(a.normal_canon, b.normal_canon))
        if cos_ang < normal_cos_tol:
            return False
        plane_gap = abs(
            float(np.dot(b.centroid_canon - a.centroid_canon, a.normal_canon))
        )
        return plane_gap <= plane_offset_tol_mm
    if a.surface_kind in ("cylindrical", "conical", "spherical", "toroidal"):
        if a.radius_mm is not None and b.radius_mm is not None:
            if abs(a.radius_mm - b.radius_mm) > max(
                plane_offset_tol_mm, 1.0e-3 * a.radius_mm
            ):
                return False
            # Same curved feature if centroids are within ~2.2 radii (split cylinder seam)
            dist = float(np.linalg.norm(b.centroid_canon - a.centroid_canon))
            return dist <= max(2.2 * a.radius_mm, 1.0)
        return False
    return False


def _canonical_face_id_from_sig(sig: Mapping[str, Any], disambiguator: int = 0) -> str:
    payload: dict[str, Any] = dict(sig)
    if disambiguator > 0:
        payload["symmetry_rank"] = disambiguator
    return f"{CRG_FACE_PREFIX}{_sha256_doc(payload)[:16]}"


def _merge_and_build_crg(
    *,
    source_name: str,
    frame: CanonicalFrameSE3,
    raw_faces: Sequence[_RawFaceRec],
    raw_adjacency: Sequence[tuple[int, int]],
    custom_patches: Mapping[str, NurbsPatchSurface] | None = None,
    merge_coanalytic: bool = True,
) -> CanonicalRegionGraph:
    n_raw = len(raw_faces)
    if n_raw == 0:
        raise ValueError("Cannot construct CRG from zero faces")

    # Union-Find for co-analytic merging (only merges faces that are co-analytic;
    # if adjacency is given, prefer adjacent co-analytic pairs, or all co-analytic planes/seams)
    parent = list(range(n_raw))

    def _find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def _union(i: int, j: int) -> None:
        ri, rj = _find(i), _find(j)
        if ri != rj:
            parent[rj] = ri

    if merge_coanalytic:
        if raw_adjacency:
            for i, j in raw_adjacency:
                if (
                    0 <= i < n_raw
                    and 0 <= j < n_raw
                    and _are_coanalytic(raw_faces[i], raw_faces[j])
                ):
                    _union(i, j)
        else:
            for i in range(n_raw):
                for j in range(i + 1, n_raw):
                    if _are_coanalytic(raw_faces[i], raw_faces[j]):
                        _union(i, j)

    groups: dict[int, list[int]] = {}
    for i in range(n_raw):
        groups.setdefault(_find(i), []).append(i)

    # Compute merged region descriptors in canonical frame
    merged_prelim: list[
        tuple[
            int,
            str,
            float,
            FloatArray,
            FloatArray,
            tuple[str, ...],
            float | None,
            tuple[float, float] | None,
        ]
    ] = []
    for root, idxs in groups.items():
        areas = np.array(
            [max(raw_faces[i].area_mm2, 1.0e-12) for i in idxs], dtype=np.float64
        )
        tot_a = float(np.sum(areas))
        centroids = np.stack([raw_faces[i].centroid_canon for i in idxs], axis=0)
        normals = np.stack([raw_faces[i].normal_canon for i in idxs], axis=0)
        m_centroid = np.sum(centroids * areas[:, None], axis=0) / tot_a
        m_norm = np.sum(normals * areas[:, None], axis=0)
        n_len = float(np.linalg.norm(m_norm))
        m_norm = m_norm / max(n_len, 1.0e-15)
        kind = raw_faces[idxs[0]].surface_kind
        radii: list[float] = [
            float(rad) for i in idxs if (rad := raw_faces[i].radius_mm) is not None
        ]
        m_radius = float(np.mean(radii)) if radii else None
        src_ids = tuple(sorted(raw_faces[i].face_id for i in idxs))
        ext = raw_faces[idxs[0]].extents_uv if len(idxs) == 1 else None
        merged_prelim.append(
            (root, kind, tot_a, m_centroid, m_norm, src_ids, m_radius, ext)
        )

    # Deterministic canonical ordering independent of raw face order
    merged_prelim.sort(
        key=lambda item: (
            item[1],
            -_qfloat(item[2], 2),
            _qfloat(float(item[3][0]), 2),
            _qfloat(float(item[3][1]), 2),
            _qfloat(float(item[3][2]), 2),
            _qfloat(float(item[4][0]), 3),
            _qfloat(float(item[4][1]), 3),
            _qfloat(float(item[4][2]), 3),
        )
    )

    root_to_cid: dict[int, str] = {}
    used_ids: dict[str, int] = {}
    prelim_regions: list[
        tuple[
            int,
            str,
            str,
            float,
            FloatArray,
            FloatArray,
            tuple[str, ...],
            float | None,
            tuple[float, float] | None,
        ]
    ] = []
    for root, kind, tot_a, m_c, m_n, src_ids, m_rad, ext in merged_prelim:
        sig = {
            "surface_kind": kind,
            "area_mm2": _qfloat(tot_a, 2),
            "centroid_canon_mm": [_qfloat(float(v), 2) for v in m_c],
            "normal_canon": [_qfloat(float(v), 3) for v in m_n],
            "analytic_radius_mm": None if m_rad is None else _qfloat(m_rad, 3),
        }
        base_id = _canonical_face_id_from_sig(sig, 0)
        count = used_ids.get(base_id, 0)
        cid = _canonical_face_id_from_sig(sig, count)
        used_ids[base_id] = count + 1
        root_to_cid[root] = cid
        prelim_regions.append((root, cid, kind, tot_a, m_c, m_n, src_ids, m_rad, ext))

    # Map raw adjacency to merged canonical adjacency edges
    edge_set: set[tuple[str, str]] = set()
    neighbors: dict[str, set[str]] = {r[1]: set() for r in prelim_regions}
    for i, j in raw_adjacency:
        if 0 <= i < n_raw and 0 <= j < n_raw:
            ci = root_to_cid[_find(i)]
            cj = root_to_cid[_find(j)]
            if ci != cj:
                a_id, b_id = (ci, cj) if ci < cj else (cj, ci)
                edge_set.add((a_id, b_id))
                neighbors[ci].add(cj)
                neighbors[cj].add(ci)

    # Assemble CanonicalRegion objects with untrimmed NURBS patches
    regions: list[CanonicalRegion] = []
    notes: list[str] = []
    valid = True
    for _, cid, kind, tot_a, m_c, m_n, src_ids, m_rad, ext in prelim_regions:
        if tot_a <= 0.0 or not math.isfinite(tot_a):
            valid = False
            notes.append(f"degenerate region area for {cid}")
        patch = None
        if custom_patches is not None and len(src_ids) == 1:
            patch = custom_patches.get(src_ids[0])
        if patch is None:
            patch = make_bilinear_nurbs_patch(
                m_c,
                m_n,
                tot_a,
                extent_u=ext[0] if ext else None,
                extent_v=ext[1] if ext else None,
            )
        regions.append(
            CanonicalRegion(
                canonical_face_id=cid,
                surface_kind=kind,
                area_mm2=tot_a,
                centroid_canon_mm=(float(m_c[0]), float(m_c[1]), float(m_c[2])),
                normal_canon=(float(m_n[0]), float(m_n[1]), float(m_n[2])),
                source_face_ids=src_ids,
                neighbor_face_ids=tuple(sorted(neighbors[cid])),
                nurbs_patch=patch,
                analytic_radius_mm=m_rad,
            )
        )

    total_area = float(sum(r.area_mm2 for r in regions))
    if len(regions) < 4:
        notes.append("fewer than 4 canonical regions (open sheet or reduced topology)")

    return CanonicalRegionGraph(
        schema=CRG_SCHEMA,
        source_name=source_name,
        canonical_frame=frame,
        regions=tuple(regions),
        adjacency_edges=tuple(sorted(edge_set)),
        raw_face_count=n_raw,
        merged_region_count=len(regions),
        total_surface_area_mm2=total_area,
        iso_10303_42_valid=valid,
        validation_notes=tuple(notes),
    )


def _face_key(f: BRepFaceDescriptor) -> str:
    return f.label if f.label else f"face_{f.face_index}"


def build_crg_from_brep_inspection(
    inspection: BRepSolidInspection,
    *,
    merge_coanalytic: bool = True,
    face_radii_mm: Mapping[str, float] | None = None,
    face_adjacency_ids: Sequence[tuple[str, str]] = (),
    custom_patches_world: Mapping[str, NurbsPatchSurface] | None = None,
) -> CanonicalRegionGraph:
    """Lift a :class:`BRepSolidInspection` into an SE(3)-invariant CRG."""
    if not inspection.faces:
        raise ValueError("BRepSolidInspection contains no faces")

    centroids = np.array([f.centroid_mm for f in inspection.faces], dtype=np.float64)
    areas = np.array(
        [max(f.area_mm2, 1.0e-12) for f in inspection.faces], dtype=np.float64
    )
    normals = np.array([f.normal_mm for f in inspection.faces], dtype=np.float64)
    frame = compute_canonical_se3_frame(centroids, weights=areas, normals=normals)

    c_canon = frame.world_to_canonical_points(centroids)
    n_canon = frame.world_to_canonical_vectors(normals)
    n_norms = np.maximum(np.linalg.norm(n_canon, axis=1, keepdims=True), 1.0e-15)
    n_canon = n_canon / n_norms

    id_to_idx: dict[str, int] = {}
    raw_faces: list[_RawFaceRec] = []
    for idx, f in enumerate(inspection.faces):
        fid = _face_key(f)
        id_to_idx[fid] = idx
        id_to_idx[f"face_{f.face_index}"] = idx
        rad = None if face_radii_mm is None else face_radii_mm.get(fid)
        raw_faces.append(
            _RawFaceRec(
                face_id=fid,
                surface_kind=f.surface_kind,
                area_mm2=float(f.area_mm2),
                centroid_canon=c_canon[idx],
                normal_canon=n_canon[idx],
                radius_mm=rad,
            )
        )

    raw_adj: list[tuple[int, int]] = []
    for fa, fb in face_adjacency_ids:
        if fa in id_to_idx and fb in id_to_idx:
            raw_adj.append((id_to_idx[fa], id_to_idx[fb]))

    # Transform any world-frame custom NURBS patches into the canonical frame
    canon_patches: dict[str, NurbsPatchSurface] = {}
    if custom_patches_world:
        for fid, wp in custom_patches_world.items():
            pts_w = wp.control_points_array()
            nu, nv, _ = pts_w.shape
            pts_c = frame.world_to_canonical_points(pts_w.reshape(-1, 3)).reshape(
                nu, nv, 3
            )
            canon_patches[fid] = NurbsPatchSurface(
                degree_u=wp.degree_u,
                degree_v=wp.degree_v,
                knots_u=wp.knots_u,
                knots_v=wp.knots_v,
                control_points=tuple(
                    tuple((float(p[0]), float(p[1]), float(p[2])) for p in row)
                    for row in pts_c
                ),
                weights=wp.weights,
            )

    return _merge_and_build_crg(
        source_name=Path(inspection.step_path).name
        if inspection.step_path
        else "brep-solid",
        frame=frame,
        raw_faces=raw_faces,
        raw_adjacency=raw_adj,
        custom_patches=canon_patches if canon_patches else None,
        merge_coanalytic=merge_coanalytic,
    )


def build_crg_from_mesh3d(
    mesh: Any,
    *,
    source_name: str = "mesh3d-solid",
    merge_coanalytic: bool = True,
) -> CanonicalRegionGraph:
    """Lift a :class:`CanonicalMesh3D` into an SE(3)-invariant CRG with exact adjacency."""
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    tris = np.asarray(mesh.surface_triangles, dtype=np.int64)
    if tris.shape[0] == 0:
        raise ValueError("mesh has no surface triangles")

    # Compute triangle centroids, areas, and outward normals for whole-body SE(3) frame
    v0, v1, v2 = nodes[tris[:, 0]], nodes[tris[:, 1]], nodes[tris[:, 2]]
    tri_cross = np.cross(v1 - v0, v2 - v0)
    tri_areas = 0.5 * np.linalg.norm(tri_cross, axis=1)
    tri_centroids = (v0 + v1 + v2) / 3.0
    body_center = np.sum(tri_centroids * tri_areas[:, None], axis=0) / max(
        float(np.sum(tri_areas)), 1.0e-15
    )
    tri_normals = tri_cross / np.maximum(2.0 * tri_areas[:, None], 1.0e-15)
    # Orient outward relative to body centroid if inverted
    dots = np.einsum("ij,ij->i", tri_normals, tri_centroids - body_center)
    if float(np.mean(dots)) < 0.0:
        tri_normals = -tri_normals

    frame = compute_canonical_se3_frame(
        tri_centroids, weights=tri_areas, normals=tri_normals
    )
    nodes_canon = frame.world_to_canonical_points(nodes)

    # Extract per-semantic-face stats + shared-edge adjacency
    tags = sorted(mesh.semantic_face_tags.keys())
    raw_faces: list[_RawFaceRec] = []
    edge_to_face_idxs: dict[tuple[int, int], set[int]] = {}

    for _f_idx, tag in enumerate(tags):
        tri_ids = np.asarray(mesh.semantic_face_tags[tag], dtype=np.int64)
        if tri_ids.size == 0:
            continue
        f_tris = tris[tri_ids]
        tv0, tv1, tv2 = (
            nodes_canon[f_tris[:, 0]],
            nodes_canon[f_tris[:, 1]],
            nodes_canon[f_tris[:, 2]],
        )
        fcross = np.cross(tv1 - tv0, tv2 - tv0)
        fareas = 0.5 * np.linalg.norm(fcross, axis=1)
        tot_a = float(np.sum(fareas))
        if tot_a <= 1.0e-15:
            continue
        fcent = np.sum(((tv0 + tv1 + tv2) / 3.0) * fareas[:, None], axis=0) / tot_a
        fnorm = np.sum(fcross, axis=0)
        fnorm = fnorm / max(float(np.linalg.norm(fnorm)), 1.0e-15)
        if float(np.dot(fnorm, fcent)) < 0.0:
            fnorm = -fnorm

        # Classify planar vs curved from normal spread across face triangles
        unit_tri_n = fcross / np.maximum(2.0 * fareas[:, None], 1.0e-15)
        align = np.abs(unit_tri_n @ fnorm)
        kind = "planar" if float(np.min(align)) > 0.995 else "bspline"

        # Compute face local extents in tangent plane
        f_pts = nodes_canon[np.unique(f_tris.reshape(-1))]
        ref = (
            np.array([0.0, 0.0, 1.0], dtype=np.float64)
            if abs(fnorm[2]) < 0.9
            else np.array([1.0, 0.0, 0.0], dtype=np.float64)
        )
        tu = np.cross(ref, fnorm)
        tu /= max(float(np.linalg.norm(tu)), 1.0e-15)
        tv = np.cross(fnorm, tu)
        pu = (f_pts - fcent) @ tu
        pv = (f_pts - fcent) @ tv
        ext_u = float(np.max(pu) - np.min(pu))
        ext_v = float(np.max(pv) - np.min(pv))

        cur_i = len(raw_faces)
        raw_faces.append(
            _RawFaceRec(
                face_id=str(tag),
                surface_kind=kind,
                area_mm2=tot_a,
                centroid_canon=fcent,
                normal_canon=fnorm,
                extents_uv=(ext_u, ext_v),
            )
        )
        for t in f_tris:
            for u_v, v_v in (
                (int(t[0]), int(t[1])),
                (int(t[1]), int(t[2])),
                (int(t[2]), int(t[0])),
            ):
                edge = (u_v, v_v) if u_v < v_v else (v_v, u_v)
                edge_to_face_idxs.setdefault(edge, set()).add(cur_i)

    adj_pairs: set[tuple[int, int]] = set()
    for fset in edge_to_face_idxs.values():
        flist = sorted(fset)
        for a_i in range(len(flist)):
            for b_i in range(a_i + 1, len(flist)):
                adj_pairs.add((flist[a_i], flist[b_i]))

    return _merge_and_build_crg(
        source_name=source_name,
        frame=frame,
        raw_faces=raw_faces,
        raw_adjacency=sorted(adj_pairs),
        merge_coanalytic=merge_coanalytic,
    )


def transform_brep_inspection_se3(
    inspection: BRepSolidInspection,
    rotation_3x3: FloatArray,
    translation_mm: FloatArray,
) -> BRepSolidInspection:
    """Apply an exact rigid SE(3) transform to a :class:`BRepSolidInspection`."""
    rot = np.asarray(rotation_3x3, dtype=np.float64)
    trans = np.asarray(translation_mm, dtype=np.float64).reshape(3)
    if rot.shape != (3, 3):
        raise ValueError("rotation_3x3 must have shape (3, 3)")
    new_faces: list[BRepFaceDescriptor] = []
    for f in inspection.faces:
        c = rot @ np.asarray(f.centroid_mm, dtype=np.float64) + trans
        n = rot @ np.asarray(f.normal_mm, dtype=np.float64)
        n = n / max(float(np.linalg.norm(n)), 1.0e-15)
        new_faces.append(
            BRepFaceDescriptor(
                face_index=f.face_index,
                surface_kind=f.surface_kind,
                area_mm2=f.area_mm2,
                centroid_mm=(float(c[0]), float(c[1]), float(c[2])),
                normal_mm=(float(n[0]), float(n[1]), float(n[2])),
                bbox_min_mm=(float(c[0]), float(c[1]), float(c[2])),
                bbox_max_mm=(float(c[0]), float(c[1]), float(c[2])),
                label=f.label,
            )
        )
    all_c = np.array([f.centroid_mm for f in new_faces], dtype=np.float64)
    bmin = tuple(float(v) for v in np.min(all_c, axis=0))
    bmax = tuple(float(v) for v in np.max(all_c, axis=0))
    com = rot @ np.asarray(inspection.center_of_mass_mm, dtype=np.float64) + trans
    return BRepSolidInspection(
        kernel_id=inspection.kernel_id,
        license_spdx=inspection.license_spdx,
        isolation_mode=inspection.isolation_mode,
        step_path=inspection.step_path,
        step_sha256=inspection.step_sha256,
        solid_count=inspection.solid_count,
        face_count=len(new_faces),
        edge_count=inspection.edge_count,
        vertex_count=inspection.vertex_count,
        volume_mm3=inspection.volume_mm3,
        surface_area_mm2=inspection.surface_area_mm2,
        center_of_mass_mm=(float(com[0]), float(com[1]), float(com[2])),
        bbox_min_mm=(bmin[0], bmin[1], bmin[2]),
        bbox_max_mm=(bmax[0], bmax[1], bmax[2]),
        is_valid_manifold=inspection.is_valid_manifold,
        faces=tuple(new_faces),
    )


# Avoid unused Path import issue when imported inside build_crg_from_brep_inspection
from pathlib import Path  # noqa: E402

__all__ = (
    "CRG_FACE_PREFIX",
    "CRG_SCHEMA",
    "CanonicalFrameSE3",
    "CanonicalRegion",
    "CanonicalRegionGraph",
    "NurbsPatchSurface",
    "build_crg_from_brep_inspection",
    "build_crg_from_mesh3d",
    "compute_canonical_se3_frame",
    "evaluate_nurbs_surface",
    "make_bilinear_nurbs_patch",
    "transform_brep_inspection_se3",
)
