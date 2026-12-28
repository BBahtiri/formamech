"""Parts of which a file holds only the skin: an STL file, or a STEP file without a solid.

Shapes from topology optimisation, from a 3D scan, from a printing workflow or from a shape
database often come as triangles, or as STEP faces that nobody joined to a solid. Such a skin
has small gaps, slivers and faces that cross, so a mesher that needs a clean solid refuses
it. fTetWild (Hu et al., *ACM Trans. Graph.* 39(4), 2020) fills it instead: it may leave the
skin by a small distance, and in return it always finds a mesh.

A skin has no named faces either. :func:`faces_of_skin` finds the ones that a person would
pick: round holes and pins, flat faces, and what is left between sharp edges.
"""

from __future__ import annotations

import importlib.util
import math
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import coo_matrix  # type: ignore[import-untyped]
from scipy.sparse.csgraph import connected_components  # type: ignore[import-untyped]
from scipy.spatial import cKDTree  # type: ignore[import-untyped]

from piginot.cad._errors import CadImportError
from piginot.contracts import Unit

if TYPE_CHECKING:
    from piginot.geometry.mesh3d import CanonicalMesh3D

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

#: How far the mesh may leave the skin, over the mesh size.
STAYS_WITHIN: Final = 0.05
#: Share of the skin that may be missing from the mesh, or of the mesh's surface that may
#: lie where the file has no skin, before the part counts as another one.
_OTHER_PART: Final = 0.03
#: Neighbours in one plane differ by less than this (degrees), and neighbours across a
#: sharp edge by more than that.
_FLAT_DEG: Final = 1.0
_SHARP_DEG: Final = 35.0
#: A flat face or a round one is worth a name from this share of the skin on.
_WORTH_A_NAME: Final = 2.0e-3
#: A skin takes seconds to minutes. One that takes longer than this (s) has a mesh size
#: that is far too small for it.
_LONGEST_S: Final = 1800.0
#: Corners are one vertex when they agree within the size of the part over this.
_PLACES: Final = 10_000_000
_MM: Final = {Unit.MM: 1.0, Unit.CM: 10.0, Unit.M: 1000.0}


def _groups(joined: IntArray, n: int) -> IntArray:
    """Number of the connected group of each of ``n`` things."""
    ones = np.ones(len(joined))
    graph = coo_matrix((ones, (joined[:, 0], joined[:, 1])), shape=(n, n))
    return np.asarray(connected_components(graph, directed=False)[1], dtype=np.int64)


@dataclass(frozen=True, slots=True, eq=False)
class Skin3D:
    """Triangles around a part, in mm, corners counted so that the normals point outwards."""

    vertices: FloatArray  # (n, 3)
    triangles: IntArray  # (m, 3)

    @classmethod
    def of(cls, corners: FloatArray) -> Skin3D:
        """From loose triangles (m, 3, 3): corners at one place become one vertex."""
        points = np.asarray(corners, dtype=np.float64).reshape(-1, 3)
        if not len(points) or not np.all(np.isfinite(points)):
            raise CadImportError(
                "format", "the file holds no triangles with finite places"
            )
        size = float(np.max(np.ptp(points, axis=0)))
        if not size > 0.0:
            raise CadImportError("format", "all triangles of the file are at one place")
        at = np.round((points - points.min(axis=0)) * (_PLACES / size)).astype(np.int64)
        # One number for each place, as rows take much longer to sort.
        _, line = np.unique(at[:, 0] * (_PLACES + 1) + at[:, 1], return_inverse=True)
        _, first, number = np.unique(
            line * (_PLACES + 1) + at[:, 2], return_index=True, return_inverse=True
        )
        skin = cls(points[first], number.reshape(-1, 3).astype(np.int64))
        return cls(skin.vertices, skin.triangles[skin.areas > 0.0])._outwards()

    @classmethod
    def of_mesh(cls, mesh: CanonicalMesh3D) -> Skin3D:
        """The skin of a meshed part, with its triangles in the order of the mesh."""
        return cls(
            np.asarray(mesh.nodes, dtype=np.float64),
            np.asarray(mesh.surface_triangles, dtype=np.int64)[:, :3],
        )

    def _outwards(self) -> Skin3D:
        """The same with all triangles counted so that their normals point outwards."""
        n = len(self.triangles)
        beside, slots = self.neighbours()
        after = self.triangles[:, [1, 2, 0]]
        up = self.triangles < after
        # Two neighbours agree when they run along their edge in opposite ways.
        agree = up[beside[:, 0], slots[:, 0]] != up[beside[:, 1], slots[:, 1]]
        if np.all(agree):  # also right for a part with a cavity
            whole = self
            turned = np.full(n, self.volume_mm3 < 0.0)
        else:
            # Each triangle once as it is and once turned over, joined where they agree.
            as_is, over = beside.copy(), beside.copy()
            as_is[~agree, 1] += n
            over[:, 0] += n
            over[agree, 1] += n
            sheet = _groups(np.concatenate((as_is, over)), 2 * n)
            piece = np.minimum(sheet[:n], sheet[n:])
            turned = sheet[:n] != piece
            whole = Skin3D(
                self.vertices,
                np.where(turned[:, None], self.triangles[:, ::-1], self.triangles),
            )
            size = np.bincount(piece, weights=whole._cones)
            turned = size[piece] < 0.0
        return Skin3D(
            whole.vertices,
            np.where(turned[:, None], whole.triangles[:, ::-1], whole.triangles),
        )

    @property
    def _cones(self) -> FloatArray:
        """Volume (mm^3) between each triangle and a place in the middle."""
        a = self.vertices[self.triangles[:, 0]] - self.vertices.mean(axis=0)
        return np.asarray(np.sum(a * self._crosses, axis=1) / 6.0)

    @property
    def _crosses(self) -> FloatArray:
        a, b, c = self.vertices[self.triangles].swapaxes(0, 1)
        return np.asarray(np.cross(b - a, c - a), dtype=np.float64)

    @property
    def areas(self) -> FloatArray:
        return np.asarray(0.5 * np.linalg.norm(self._crosses, axis=1))

    @property
    def normals(self) -> FloatArray:
        crosses = self._crosses
        return np.asarray(crosses / np.linalg.norm(crosses, axis=1)[:, None])

    @property
    def middles(self) -> FloatArray:
        return np.asarray(self.vertices[self.triangles].mean(axis=1))

    @property
    def volume_mm3(self) -> float:
        """Volume inside. Exact when the skin has no gap."""
        return float(np.sum(self._cones))

    @property
    def diagonal_mm(self) -> float:
        return float(np.linalg.norm(np.ptp(self.vertices, axis=0)))

    def edges(self) -> tuple[IntArray, IntArray, IntArray]:
        """Edges (k, 2), how many triangles meet at each, and the edges of each triangle."""
        pairs = np.sort(
            self.triangles[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1
        )
        n = len(self.vertices)
        edges, number, count = np.unique(
            pairs[:, 0] * n + pairs[:, 1], return_inverse=True, return_counts=True
        )
        ends = np.stack((edges // n, edges % n), axis=1)
        return ends, count, number.reshape(-1, 3).astype(np.int64)

    def neighbours(self) -> tuple[IntArray, IntArray]:
        """Pairs of triangles with an edge that no third one has, and which edge it is."""
        _, count, of_triangle = self.edges()
        order = np.argsort(of_triangle.reshape(-1), kind="stable")
        first = (np.cumsum(count) - count)[count == 2]
        pairs = np.stack((order[first], order[first + 1]), axis=1)
        return pairs // 3, pairs % 3

    @property
    def open_edges(self) -> int:
        """Edges at which only one triangle ends. A closed skin has none."""
        return int(np.sum(self.edges()[1] == 1))


def read_stl(path: Path, unit: Unit = Unit.MM) -> Skin3D:
    """The skin in an STL file, of text or binary. The format does not say its unit."""
    raw = path.read_bytes()
    count = int.from_bytes(raw[80:84], "little") if len(raw) >= 84 else -1
    if len(raw) >= 84 and len(raw) == 84 + 50 * count:
        # Binary files may start with "solid" too, so the length decides.
        record = np.dtype(
            [("normal", "<f4", 3), ("at", "<f4", (3, 3)), ("rest", "<u2")]
        )
        corners = np.frombuffer(raw, dtype=record, offset=84)["at"]
    elif raw.lstrip()[:5].lower() == b"solid":
        words = raw.split()
        at = [k for k, word in enumerate(words) if word == b"vertex"]
        try:
            corners = np.array([words[k + 1 : k + 4] for k in at], dtype=np.float64)
            corners = corners.reshape(-1, 3, 3)
        except ValueError as exc:
            raise CadImportError(
                "format", f"{path.name} is not a readable STL file"
            ) from exc
    else:
        raise CadImportError("format", f"{path.name} is not a readable STL file")
    return Skin3D.of(_MM[unit] * np.asarray(corners, dtype=np.float64))


# -- its faces -----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SkinFace:
    """A part of the skin that a person would pick as one face."""

    kind: str
    #: Of a round face: is it a hole, its axis, its radius and its middle (mm).
    hole: bool = False
    axis: tuple[float, float, float] | None = None
    radius_mm: float | None = None
    middle_mm: tuple[float, float, float] | None = None

    @property
    def noun(self) -> str:
        """What its name starts with."""
        if self.kind == "cylindrical":
            return "hole" if self.hole else "round"
        return "flat" if self.kind == "planar" else "skin"

    @property
    def label(self) -> str:
        """In words, for the list of faces."""
        if self.radius_mm is None:
            return ""
        return f"{self.noun} {2.0 * self.radius_mm:.4g} mm"


def _round_face(
    points: FloatArray, middles: FloatArray, normals: FloatArray, areas: FloatArray
) -> SkinFace | None:
    """The cylinder that some triangles lie on, or None."""
    # The normals of a cylinder have no share along its axis.
    spread, ways = np.linalg.eigh((normals * areas[:, None]).T @ normals / areas.sum())
    axis = ways[:, 0]
    if spread[0] > 0.01 or spread[1] < 0.05:
        return None
    across = ways[:, 1:]
    flat = points @ across
    # The circle through them: |x|^2 = 2 c x + (r^2 - c^2).
    system = np.column_stack((2.0 * flat, np.ones(len(flat))))
    (cx, cy, rest), *_ = np.linalg.lstsq(system, np.sum(flat**2, axis=1), rcond=None)
    radius = math.sqrt(max(rest + cx**2 + cy**2, 0.0))
    away = np.linalg.norm(flat - (cx, cy), axis=1)
    if not radius > 0.0 or np.max(np.abs(away - radius)) > 0.05 * radius:
        return None
    outwards = np.sum((middles @ across - (cx, cy)) * (normals @ across), axis=1)
    # Written with its largest share positive, so that it is the same on every machine.
    axis = axis * np.sign(axis[np.argmax(np.abs(axis))])
    along = points @ axis
    middle = across @ (cx, cy) + 0.5 * (along.min() + along.max()) * axis
    return SkinFace(
        "cylindrical",
        hole=bool(np.sum(outwards * areas) < 0.0),
        axis=(float(axis[0]), float(axis[1]), float(axis[2])),
        radius_mm=radius,
        middle_mm=(float(middle[0]), float(middle[1]), float(middle[2])),
    )


def round_face(skin: Skin3D, triangles: IntArray) -> SkinFace | None:
    """The cylinder that these triangles of a skin lie on, or ``None``."""
    points = skin.vertices[np.unique(skin.triangles[triangles])]
    return _round_face(
        points,
        skin.middles[triangles],
        skin.normals[triangles],
        skin.areas[triangles],
    )


def _one_cylinder(a: SkinFace, b: SkinFace) -> bool:
    """Same way and same radius, for two round faces next to each other."""
    assert a.axis is not None and b.axis is not None
    assert a.radius_mm is not None and b.radius_mm is not None
    along = abs(float(np.dot(a.axis, b.axis)))
    return (
        a.hole == b.hole
        and along > math.cos(math.radians(2.0))
        and abs(a.radius_mm - b.radius_mm) < 0.02 * b.radius_mm
    )


def faces_of_skin(skin: Skin3D) -> tuple[IntArray, tuple[SkinFace, ...]]:
    """Which face each triangle belongs to, and the faces: round ones, flat ones, the rest."""
    n = len(skin.triangles)
    normals, areas, middles = skin.normals, skin.areas, skin.middles
    beside, _ = skin.neighbours()
    turn = np.sum(normals[beside[:, 0]] * normals[beside[:, 1]], axis=1)

    least = _WORTH_A_NAME * float(areas.sum())
    label = np.full(n, -1, dtype=np.int64)
    faces: list[SkinFace] = []

    def keep(which: IntArray, face: SkinFace) -> None:
        label[which] = len(faces)
        faces.append(face)

    def members(numbers: IntArray, among: IntArray) -> list[IntArray]:
        order = np.argsort(numbers, kind="stable")
        cuts = np.nonzero(np.diff(numbers[order]))[0] + 1
        return [among[part] for part in np.split(order, cuts)]

    everything = np.arange(n)
    # Round faces first: between the sharp edges around them.
    smooth = beside[turn > math.cos(math.radians(_SHARP_DEG))]
    for which in members(_groups(smooth, n), everything):
        if areas[which].sum() < least or len(which) < 6:
            continue
        points = skin.vertices[np.unique(skin.triangles[which])]
        found = _round_face(points, middles[which], normals[which], areas[which])
        if found is None:
            continue
        # A hole of which the triangles come in rings is one hole.
        ring = cKDTree(points)
        same = next(
            (
                k
                for k, other in enumerate(faces)
                if _one_cylinder(found, other)
                and np.min(
                    ring.query(skin.vertices[skin.triangles[label == k][:, 0]])[0]
                )
                < 0.2 * found.radius_mm  # type: ignore[operator]
            ),
            None,
        )
        if same is None:
            keep(which, found)
        else:
            label[which] = same
    # Then flat ones, also where a round edge leads away from them.
    level = beside[turn > math.cos(math.radians(_FLAT_DEG))]
    for which in members(_groups(level, n), everything):
        if areas[which].sum() < least or np.any(label[which] >= 0):
            continue
        mean = areas[which] @ normals[which]
        mean /= np.linalg.norm(mean)
        height = skin.vertices[np.unique(skin.triangles[which])] @ mean
        if np.ptp(height) <= 1.0e-3 * skin.diagonal_mm:
            keep(which, SkinFace("planar"))
    # What is left, between the sharp edges and the named faces.
    free = label < 0
    joined = smooth[free[smooth[:, 0]] & free[smooth[:, 1]]]
    left = np.nonzero(free)[0]
    if len(left):
        numbers = _groups(joined, n)[left]
        pieces = members(numbers, left)
        large = [p for p in pieces if areas[p].sum() >= least]
        if not large and not faces:
            large = [left]
        for which in large:
            keep(which, SkinFace("other"))
        # Slivers go to the nearest face.
        rest = np.nonzero(label < 0)[0]
        if len(rest):
            named = np.nonzero(label >= 0)[0]
            near = cKDTree(middles[named]).query(middles[rest])[1]
            label[rest] = label[named[near]]

    # In an order that does not depend on that of the triangles.
    rank = {"cylindrical": 0, "planar": 1, "other": 2}
    at = [
        np.average(middles[label == k], axis=0, weights=areas[label == k])
        for k in range(len(faces))
    ]
    step = 1.0e-3 * skin.diagonal_mm
    ordered = sorted(
        range(len(faces)),
        key=lambda k: (
            rank[faces[k].kind],
            not faces[k].hole,
            *np.round(at[k] / step).tolist(),
            faces[k].radius_mm or 0.0,
        ),
    )
    new = np.empty(len(faces), dtype=np.int64)
    new[ordered] = np.arange(len(faces))
    return new[label], tuple(faces[k] for k in ordered)


# -- what is inside it ------------------------------------------------------------------------


@dataclass(frozen=True, slots=True, eq=False)
class FilledSkin:
    """Tetrahedra inside a skin, and the face of the skin that each outer triangle is on."""

    nodes: FloatArray  # (n, 3)
    cells: IntArray  # (m, 4)
    surface: IntArray  # (k, 3), normals outwards
    face_of_surface: IntArray  # (k,)
    faces: tuple[SkinFace, ...]
    notes: tuple[str, ...]


#: fTetWild writes a file of its own to the folder that it runs in, and an error inside it
#: ends its process. So it gets both for itself.
_FILL: Final = """
import sys, numpy, pytetwild
skin = numpy.load(sys.argv[1])
nodes, cells = pytetwild.tetrahedralize(
    skin["vertices"], skin["triangles"], edge_length_abs=float(sys.argv[3]),
    epsilon=float(sys.argv[4]), coarsen=True, quiet=True,
)
numpy.savez(sys.argv[2], nodes=nodes, cells=cells)
"""


def _tetrahedra_in(
    skin: Skin3D, mesh_size_mm: float, within_mm: float
) -> tuple[FloatArray, IntArray]:
    if importlib.util.find_spec("pytetwild") is None:
        raise CadImportError(
            "dependency",
            "This file holds only the skin of a part, not a solid. To fill it, install "
            "`formamech[cad-skin]` (pytetwild, MPL-2.0).",
        )
    with tempfile.TemporaryDirectory(prefix="formamech-skin-") as folder:
        given, made = Path(folder) / "skin.npz", Path(folder) / "filled.npz"
        np.savez(
            given, vertices=skin.vertices, triangles=skin.triangles.astype(np.int32)
        )
        numbers = (repr(float(mesh_size_mm)), repr(within_mm / skin.diagonal_mm))
        try:
            ended = subprocess.run(
                [sys.executable, "-c", _FILL, str(given), str(made), *numbers],
                cwd=folder,
                capture_output=True,
                text=True,
                shell=False,
                check=False,
                timeout=_LONGEST_S,
            )
        except subprocess.TimeoutExpired as exc:
            raise CadImportError(
                "mesh_size",
                f"filling the skin with a mesh of {mesh_size_mm:g} mm takes more than "
                f"{_LONGEST_S / 60.0:.0f} minutes. Give a larger mesh_size_mm.",
            ) from exc
        if ended.returncode or not made.is_file():
            said = (ended.stderr or ended.stdout).strip()[-300:]
            raise CadImportError("mesh", f"fTetWild could not fill the skin: {said}")
        with np.load(made) as filled:
            return (
                np.asarray(filled["nodes"], dtype=np.float64),
                np.asarray(filled["cells"], dtype=np.int64),
            )


def _outer_triangles(nodes: FloatArray, cells: IntArray) -> IntArray:
    corners = np.array(((1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1)))
    sides = cells[:, corners].reshape(-1, 3)
    _, first, count = np.unique(
        np.sort(sides, axis=1), axis=0, return_index=True, return_counts=True
    )
    return np.asarray(sides[np.sort(first[count == 1])], dtype=np.int64)


def spread_over(skin: Skin3D, spacing: float) -> tuple[FloatArray, IntArray]:
    """Points on the skin about that far apart, and the triangle of each."""
    share = np.maximum(np.ceil(2.0 * skin.areas / spacing**2), 1.0).astype(np.int64)
    of = np.repeat(np.arange(len(share)), share)
    place = np.random.default_rng(0).random((len(of), 2))
    root = np.sqrt(place[:, :1])
    weights = np.hstack((1.0 - root, root * (1.0 - place[:, 1:]), root * place[:, 1:]))
    return np.einsum("ij,ijk->ik", weights, skin.vertices[skin.triangles[of]]), of


def fill_skin(skin: Skin3D, mesh_size_mm: float) -> FilledSkin:
    """Mesh the inside of a skin with tetrahedra whose edges are about that long.

    Refuses when the result would be another part: where the skin leaves so much open that
    it does not say what is inside, or where it is around several parts.
    """
    within = STAYS_WITHIN * mesh_size_mm
    nodes, tets = _tetrahedra_in(skin, mesh_size_mm, within)
    not_closed = (
        "the triangles of the file do not close around a part. Close the gaps of the "
        "skin, or export the part as a solid."
    )
    if not len(tets):
        raise CadImportError("topology", not_closed)
    corners = nodes[tets]
    volume = np.linalg.det(corners[:, 1:] - corners[:, :1]) / 6.0
    tets[volume < 0.0] = tets[volume < 0.0][:, [0, 2, 1, 3]]
    solid = np.abs(volume) > 1.0e-9 * mesh_size_mm**3
    tets, volume = tets[solid], np.abs(volume[solid])
    joined = tets[:, [[0, 1], [0, 2], [0, 3]]].reshape(-1, 2)
    piece = _groups(joined, len(nodes))[tets[:, 0]]
    size = np.bincount(piece, weights=volume)
    parts = int(np.sum(size > 1.0e-3 * size.sum()))
    if parts > 1:
        raise CadImportError(
            "topology",
            f"the file holds {parts} separate parts, and an analysis takes one. Export "
            "them one by one.",
        )
    used, places = np.unique(tets[piece == int(np.argmax(size))], return_inverse=True)
    nodes, tets = nodes[used], places.reshape(-1, 4).astype(np.int64)

    outer = Skin3D(nodes, _outer_triangles(nodes, tets))
    face_of_triangle, faces = faces_of_skin(skin)
    dense, of = spread_over(skin, 0.25 * mesh_size_mm)
    there, on = spread_over(outer, 0.25 * mesh_size_mm)
    tree = cKDTree(dense)

    def area_apart(one: Skin3D, triangle: IntArray, away: FloatArray) -> float:
        """Area (mm^2) that is further from the other surface than half an element."""
        every = np.bincount(triangle, minlength=len(one.triangles))
        apart = away > 0.5 * mesh_size_mm
        share = np.bincount(triangle, weights=apart, minlength=len(one.triangles))
        return float(np.sum(one.areas * share / every))

    new_area = area_apart(outer, on, tree.query(there)[0])
    lost_area = area_apart(skin, of, cKDTree(there).query(dense)[0])
    whole = float(skin.areas.sum())
    if new_area > _OTHER_PART * whole:
        raise CadImportError("topology", not_closed)
    if lost_area > _OTHER_PART * whole:
        raise CadImportError(
            "mesh_size",
            f"{lost_area / whole:.0%} of the skin would be missing from a mesh of "
            f"{mesh_size_mm:g} mm: parts of it are thinner than that, or lie inside. "
            "Give a smaller mesh_size_mm.",
        )

    # Which face is each outer triangle on: the nearest skin that looks the same way.
    middles, normals, skin_normals = outer.middles, outer.normals, skin.normals
    away, near = tree.query(middles, k=min(24, len(dense)))
    away, near = np.atleast_2d(away), np.atleast_2d(near)
    apart = 1.0 - np.einsum("ij,ikj->ik", normals, skin_normals[of[near]])
    best = np.argmin(away + mesh_size_mm * apart, axis=1)
    chosen = face_of_triangle[of[near[np.arange(len(near)), best]]]

    notes = [
        "The file holds only the skin of the part. It was filled, and the mesh follows "
        f"the skin within {within:.2g} mm."
    ]
    if gaps := skin.open_edges:
        notes.append(
            f"The skin has {gaps} open edges. The gaps there were closed"
            + (
                f", {new_area:.3g} mm² of them wider than the mesh."
                if new_area > 0.0
                else "."
            )
        )
    return FilledSkin(nodes, tets, outer.triangles, chosen, faces, tuple(notes))


__all__ = (
    "STAYS_WITHIN",
    "FilledSkin",
    "Skin3D",
    "SkinFace",
    "faces_of_skin",
    "fill_skin",
    "read_stl",
    "round_face",
    "spread_over",
)
