"""Parametric rubber-metal bushing family: annular rubber body between two sleeves.

A bushing is a rubber annulus bonded to an inner sleeve (radius ``r_i``) and an outer sleeve
(radius ``r_o``) over a length ``L``, with its axis along ``z``. Optional kidney voids (two
diametrically opposite cut-outs through the full length, centred on ``void_axis``) make it
stiffer across the voids than along them, which is how suspension bushings get different
radial rates in ``x`` and ``y``.

The mesh is structured in cylindrical coordinates: ``n_radial x n_circumferential x n_axial``
hexahedra, each split into six tetrahedra by the same Kuhn split as the brick meshes (so faces
match between neighbours, also across the 0/360 degree seam), with optional quadratic ``TET10``
midside nodes. Voids remove whole hexahedra, so their walls follow mesh lines. Face tags:

* ``inner_sleeve`` and ``outer_sleeve``: the bonded surfaces (metal is rigid at these loads, so the
  sleeves enter the analysis as prescribed rigid motions of these faces);
* ``end_front`` (``z = 0``) and ``end_back`` (``z = L``): the free rubber ends;
* ``void``: the walls of the kidney voids, if any.

Sleeves are not meshed. Rubber is nearly incompressible, so use ``TET10``: ``TET4`` locks.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

import numpy as np

from piginot.geometry.mesh3d import CanonicalMesh3D, CellType3D, _split_hex_to_6_tets

BUSHING_GEOMETRY_SCHEMA: Final = "formamech.bushing-geometry-v1"
FACE_TAGS: Final = ("inner_sleeve", "outer_sleeve", "end_front", "end_back", "void")


@dataclass(frozen=True, slots=True)
class BushingGeometry:
    """Dimensions of one member of the bushing family (mm, degrees)."""

    inner_radius_mm: float = 15.0
    outer_radius_mm: float = 23.0
    length_mm: float = 60.0
    void_half_angle_deg: float = 0.0
    void_inner_fraction: float = 0.3
    void_outer_fraction: float = 0.8
    void_axis: str = "y"

    def __post_init__(self) -> None:
        for name in ("inner_radius_mm", "outer_radius_mm", "length_mm"):
            v = getattr(self, name)
            if not (math.isfinite(v) and v > 0.0):
                raise ValueError(f"{name} must be positive")
        if self.outer_radius_mm <= self.inner_radius_mm:
            raise ValueError("outer_radius_mm must exceed inner_radius_mm")
        if not (0.0 <= self.void_half_angle_deg < 90.0):
            raise ValueError("void_half_angle_deg must lie in [0, 90)")
        if not (0.0 <= self.void_inner_fraction < self.void_outer_fraction <= 1.0):
            raise ValueError("need 0 <= void_inner_fraction < void_outer_fraction <= 1")
        if self.void_half_angle_deg > 0.0 and (
            self.void_inner_fraction == 0.0 or self.void_outer_fraction == 1.0
        ):
            raise ValueError("voids must leave rubber bonded to both sleeves")
        if self.void_axis not in ("x", "y"):
            raise ValueError("void_axis must be 'x' or 'y'")

    @property
    def has_voids(self) -> bool:
        return self.void_half_angle_deg > 0.0

    @property
    def wall_thickness_mm(self) -> float:
        return self.outer_radius_mm - self.inner_radius_mm

    def document(self) -> dict[str, Any]:
        return {
            "schema": BUSHING_GEOMETRY_SCHEMA,
            "inner_radius_mm": self.inner_radius_mm,
            "outer_radius_mm": self.outer_radius_mm,
            "length_mm": self.length_mm,
            "void_half_angle_deg": self.void_half_angle_deg,
            "void_inner_fraction": self.void_inner_fraction,
            "void_outer_fraction": self.void_outer_fraction,
            "void_axis": self.void_axis,
        }

    @classmethod
    def from_mapping(cls, doc: Mapping[str, Any]) -> BushingGeometry:
        return cls(
            inner_radius_mm=float(doc.get("inner_radius_mm", 15.0)),
            outer_radius_mm=float(doc.get("outer_radius_mm", 23.0)),
            length_mm=float(doc.get("length_mm", 60.0)),
            void_half_angle_deg=float(doc.get("void_half_angle_deg", 0.0)),
            void_inner_fraction=float(doc.get("void_inner_fraction", 0.3)),
            void_outer_fraction=float(doc.get("void_outer_fraction", 0.8)),
            void_axis=str(doc.get("void_axis", "y")),
        )


def analytic_torsional_stiffness(
    geom: BushingGeometry, shear_modulus_mpa: float
) -> float:
    """Exact torsional rate ``4 pi G L / (1/r_i^2 - 1/r_o^2)`` (N mm/rad) of a void-free bushing.

    The pure-shear field ``u_theta(r)`` leaves the free ends traction-free, so this holds for any
    length and any Poisson ratio: a check of the 3D stiffness solver.
    """
    ri, ro = geom.inner_radius_mm, geom.outer_radius_mm
    return (
        4.0 * math.pi * shear_modulus_mpa * geom.length_mm / (1.0 / ri**2 - 1.0 / ro**2)
    )


def make_bushing_mesh(
    geom: BushingGeometry,
    *,
    n_radial: int = 4,
    n_circumferential: int = 32,
    n_axial: int = 8,
    cell_type: CellType3D = CellType3D.TET10,
) -> CanonicalMesh3D:
    """Structured tetrahedral mesh of the rubber body with sleeve, end and void face tags."""
    if (
        n_radial < 1
        or n_axial < 1
        or n_circumferential < 8
        or n_circumferential % 4 != 0
    ):
        raise ValueError(
            "need n_radial >= 1, n_axial >= 1 and n_circumferential a multiple of 4, >= 8"
        )
    if cell_type is CellType3D.HEX8:
        raise ValueError("bushing meshes are tetrahedral: use tet4 or tet10")
    ri, ro, length = geom.inner_radius_mm, geom.outer_radius_mm, geom.length_mm
    nr, nt, nz = n_radial, n_circumferential, n_axial
    radii = np.linspace(ri, ro, nr + 1)
    thetas = np.arange(nt) * (2.0 * math.pi / nt)
    zs = np.linspace(0.0, length, nz + 1)

    nodes: list[tuple[float, float, float]] = []
    for k in range(nz + 1):
        for j in range(nt):
            for i in range(nr + 1):
                r = float(radii[i])
                nodes.append(
                    (
                        r * math.cos(float(thetas[j])),
                        r * math.sin(float(thetas[j])),
                        float(zs[k]),
                    )
                )

    def nid(i: int, j: int, k: int) -> int:
        return (k * nt + (j % nt)) * (nr + 1) + i

    def is_void(i: int, j: int) -> bool:
        if not geom.has_voids:
            return False
        r_mid = 0.5 * (radii[i] + radii[i + 1])
        frac = (r_mid - ri) / (ro - ri)
        if not (geom.void_inner_fraction <= frac <= geom.void_outer_fraction):
            return False
        t_mid = (j + 0.5) * (2.0 * math.pi / nt)
        axis_angle = 0.5 * math.pi if geom.void_axis == "y" else 0.0
        half = math.radians(geom.void_half_angle_deg)
        for centre in (axis_angle, axis_angle + math.pi):
            d = math.atan2(math.sin(t_mid - centre), math.cos(t_mid - centre))
            if abs(d) <= half:
                return True
        return False

    tets: list[tuple[int, int, int, int]] = []
    for k in range(nz):
        for j in range(nt):
            for i in range(nr):
                if is_void(i, j):
                    continue
                # Same local corner order as the brick meshes: (i, j, k) -> (r, theta, z).
                hexa = (
                    nid(i, j, k),
                    nid(i + 1, j, k),
                    nid(i + 1, j + 1, k),
                    nid(i, j + 1, k),
                    nid(i, j, k + 1),
                    nid(i + 1, j, k + 1),
                    nid(i + 1, j + 1, k + 1),
                    nid(i, j + 1, k + 1),
                )
                tets.extend(_split_hex_to_6_tets(hexa, nodes))
    if not tets:
        raise ValueError("the voids removed every element")

    # Boundary triangles: faces used by exactly one tetrahedron, oriented outward.
    # The orientation test of every face, vectorised: faces (a,c,b), (a,b,d), (a,d,c), (b,c,d)
    # of each tetrahedron, flipped where the normal points at the opposite vertex.
    tet_arr = np.asarray(tets, dtype=np.int64)
    local = np.asarray(
        [[0, 2, 1, 3], [0, 1, 3, 2], [0, 3, 2, 1], [1, 2, 3, 0]], dtype=np.int64
    )
    all_faces = tet_arr[
        :, local
    ]  # (n_tets, 4, 4): three face vertices, then the opposite one
    xyz = np.asarray(nodes, dtype=np.float64)
    p0, p1, p2, po = (xyz[all_faces[..., i]] for i in range(4))
    flip = np.einsum("tfi,tfi->tf", np.cross(p1 - p0, p2 - p0), po - p0) > 0.0
    face_count: dict[tuple[int, int, int], int] = {}
    face_oriented: dict[tuple[int, int, int], tuple[int, int, int]] = {}
    for t_idx in range(tet_arr.shape[0]):
        for f_idx in range(4):
            v0, v1, v2 = (int(v) for v in all_faces[t_idx, f_idx, :3])
            key: tuple[int, int, int] = tuple(sorted((v0, v1, v2)))  # type: ignore[assignment]
            face_count[key] = face_count.get(key, 0) + 1
            face_oriented[key] = (
                (v0, v2, v1) if bool(flip[t_idx, f_idx]) else (v0, v1, v2)
            )
    surface: list[tuple[int, int, int]] = []
    tags: dict[str, list[int]] = {t: [] for t in FACE_TAGS}
    tol = 1.0e-6 * max(ro, length)
    for key, count in face_count.items():
        if count != 1:
            continue
        tri = face_oriented[key]
        pts = np.asarray([nodes[v] for v in tri])
        rr = np.hypot(pts[:, 0], pts[:, 1])
        idx = len(surface)
        surface.append(tri)
        if np.all(np.abs(rr - ri) <= tol):
            tags["inner_sleeve"].append(idx)
        elif np.all(np.abs(rr - ro) <= tol):
            tags["outer_sleeve"].append(idx)
        elif np.all(np.abs(pts[:, 2]) <= tol):
            tags["end_front"].append(idx)
        elif np.all(np.abs(pts[:, 2] - length) <= tol):
            tags["end_back"].append(idx)
        else:
            tags["void"].append(idx)
    if not tags["void"]:
        del tags["void"]

    # Keep only nodes that cells use (voids orphan none in practice, but stay safe).
    used = sorted({v for t in tets for v in t})
    remap = {old: new for new, old in enumerate(used)}
    nodes_c = [nodes[v] for v in used]
    tets_c = [tuple(remap[v] for v in t) for t in tets]
    surf_c = [tuple(remap[v] for v in t) for t in surface]

    cells: list[tuple[int, ...]]
    if cell_type is CellType3D.TET10:
        edge_mid: dict[tuple[int, int], int] = {}

        def mid(a: int, b: int) -> int:
            key2 = (a, b) if a < b else (b, a)
            got = edge_mid.get(key2)
            if got is not None:
                return got
            pa, pb = nodes_c[a], nodes_c[b]
            # Midside nodes on the sleeves sit on the true cylinder, elsewhere on the chord.
            mx, my, mz = (
                0.5 * (pa[0] + pb[0]),
                0.5 * (pa[1] + pb[1]),
                0.5 * (pa[2] + pb[2]),
            )
            ra, rb = math.hypot(pa[0], pa[1]), math.hypot(pb[0], pb[1])
            if abs(ra - rb) <= tol and (abs(ra - ri) <= tol or abs(ra - ro) <= tol):
                rm = math.hypot(mx, my)
                if rm > 0.0:
                    mx, my = mx * ra / rm, my * ra / rm
            edge_mid[key2] = len(nodes_c)
            nodes_c.append((mx, my, mz))
            return edge_mid[key2]

        cells = []
        for v0, v1, v2, v3 in tets_c:
            cells.append(
                (
                    v0,
                    v1,
                    v2,
                    v3,
                    mid(v0, v1),
                    mid(v1, v2),
                    mid(v2, v0),
                    mid(v0, v3),
                    mid(v1, v3),
                    mid(v2, v3),
                )
            )
    else:
        cells = [tuple(t) for t in tets_c]

    return CanonicalMesh3D(
        nodes=tuple(nodes_c),
        cells=tuple(cells),
        cell_type=cell_type,
        surface_triangles=tuple((int(a), int(b), int(c)) for a, b, c in surf_c),
        semantic_face_tags={k: tuple(v) for k, v in tags.items()},
        metadata={
            "kind": "bushing",
            "geometry": geom.document(),
            "resolution": [nr, nt, nz],
        },
    )


def rubber_volume_mm3(mesh: CanonicalMesh3D) -> float:
    """Volume of the meshed rubber (corner-node tetrahedra)."""
    pts = np.asarray(mesh.nodes, dtype=np.float64)
    cells = np.asarray([c[:4] for c in mesh.cells], dtype=np.int64)
    a, b, c, d = (pts[cells[:, i]] for i in range(4))
    return float(np.sum(np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a)) / 6.0)


def free_surface_area_mm2(mesh: CanonicalMesh3D) -> float:
    """Area of the rubber surface not bonded to a sleeve (ends and void walls)."""
    _, _, areas = mesh.surface_geometry()
    total = 0.0
    for tag in ("end_front", "end_back", "void"):
        total += sum(areas[i] for i in mesh.semantic_face_tags.get(tag, ()))
    return float(total)


__all__ = (
    "BUSHING_GEOMETRY_SCHEMA",
    "FACE_TAGS",
    "BushingGeometry",
    "analytic_torsional_stiffness",
    "free_surface_area_mm2",
    "make_bushing_mesh",
    "rubber_volume_mm3",
)
