"""The peak stress of a part, followed onto finer meshes until it holds.

The highest stress a mesh shows depends on how fine it is there. Around a hole it comes out
too low, and rises to the right number as the elements get smaller. In a perfectly sharp
inner corner it rises without end, and so it does at the edge of a rigid support: the model
has no highest stress there, only the mesh has one.

:func:`follow_peak` meshes the part again with smaller elements around its most stressed
places, solves it, and goes on until the peak changes by less than :data:`HOLDS_WITHIN`.
Where the stress keeps rising it sets the place aside, says so, and goes on with the rest of
the part. The edge of a support is an idealisation of what holds the part. A sharp inner
corner is where a real part breaks: :meth:`PeakStudy.corners` says how stressed each one is,
and :mod:`piginot.certify.sharp_corners` which radius it needs to carry that.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree  # type: ignore[import-untyped]

from piginot.fem.backend_3d import DirichletBC3D, FemResult3D
from piginot.geometry.mesh3d import CanonicalMesh3D, CellType3D, elevate_to_tet10
from piginot.geometry.point_location_3d import TetMeshInterpolator
from piginot.geometry.refinement_3d import longest_edges, refine_tetrahedra
from piginot.geometry.round_faces_3d import with_round_faces

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

PeakStatus = Literal["HOLDS", "STILL_CHANGES", "NOT_CHECKED"]
AsideKind = Literal["sharp_corner", "support_edge", "load_edge"]

#: The peak holds when it changes by less than this while the elements there are halved.
HOLDS_WITHIN: Final = 0.03
#: Meshes after the first one, at most.
MOST_MESHES: Final = 6
#: Edge length asked for at a place that is followed, over the longest edges there now. The
#: longest edge of a new element is about 1.4 times what was asked for, so this halves them.
_SMALLER: Final = 0.35
#: Size of the elements away from such a place, over the distance to it.
_GROWS_WITH_DISTANCE: Final = 0.5
#: Places that reach this share of the peak are followed with it. A coarse mesh may show the
#: true peak lower than another one.
_NEARLY_THE_PEAK: Final = 0.7
_MOST_PLACES: Final = 4
#: Two faces that turn by less than this at their edge (degrees) make no sharp corner.
_SHARP_TURN_DEG: Final = 30.0
#: In a corner of 210 degrees the stress rises by 1.19 for every halving, in one of 270 by
#: 1.37 (Williams, *J. Appl. Mech.* 19, 1952). Less than this may still come to an end.
_RISES_WITHOUT_END: Final = 1.10


class FinerSpot(tuple[float, float, float, float]):
    """A place ``(x, y, z)`` in mm and the size (mm) that elements have there."""

    __slots__ = ()


#: Meshes the part again with elements of the given size at each spot.
FinerMesh = Callable[[Sequence[FinerSpot]], CanonicalMesh3D]
#: Solves the part under its load on another mesh of it, from a displacement to start with.
SolveOn = Callable[[CanonicalMesh3D, FloatArray], FemResult3D]


def cut_finer(mesh: CanonicalMesh3D, *, max_nodes: int) -> FinerMesh:
    """A :data:`FinerMesh` without the CAD file: cuts the elements of ``mesh`` in two."""
    quadratic = mesh if mesh.cell_type is CellType3D.TET10 else elevate_to_tet10(mesh)
    start = with_round_faces(quadratic)

    def finer(spots: Sequence[FinerSpot]) -> CanonicalMesh3D:
        return refine_tetrahedra(
            start, lambda at: size_at(at, spots), max_nodes=max_nodes
        )

    return finer


def size_at(points: FloatArray, spots: Sequence[FinerSpot]) -> FloatArray:
    """Size of the elements at each point: small at the spots and larger away from them."""
    size = np.full(len(points), np.inf, dtype=np.float64)
    for spot in spots:
        away = np.linalg.norm(points - np.asarray(spot[:3]), axis=1)
        size = np.minimum(size, np.maximum(spot[3], _GROWS_WITH_DISTANCE * away))
    return size


# -- edges of the part -----------------------------------------------------------------------


@dataclass(frozen=True, slots=True, eq=False)
class _Edges:
    """The edges of a mesh along which two faces of the part meet."""

    ends: FloatArray  # (n, 2, 3)
    faces: IntArray  # (n, 2) numbers of the faces, the smaller one first
    turn_deg: FloatArray  # (n,) by which the surface turns there
    inner: NDArray[np.bool_]  # (n,) whether it turns into the part
    names: tuple[str, ...]

    @classmethod
    def of(cls, mesh: CanonicalMesh3D) -> _Edges:
        nodes = np.asarray(mesh.nodes, dtype=np.float64)
        facets: IntArray = np.asarray(mesh.surface_triangles, dtype=np.int64)
        names = tuple(sorted(mesh.semantic_face_tags))
        face = np.full(len(facets), -1, dtype=np.int64)
        for k, name in enumerate(names):
            face[np.asarray(mesh.semantic_face_tags[name], dtype=np.int64)] = k
        corners = nodes[facets]
        normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        normal /= np.maximum(np.linalg.norm(normal, axis=1), 1.0e-300)[:, None]
        middle = corners.mean(axis=1)

        ends = np.sort(facets[:, [[0, 1], [1, 2], [2, 0]]], axis=2).reshape(-1, 2)
        edges, at, count = np.unique(
            ends, axis=0, return_inverse=True, return_counts=True
        )
        order = np.argsort(at.reshape(-1), kind="stable")
        first = np.cumsum(count) - count
        two = count == 2
        left, right = order[first[two]] // 3, order[first[two] + 1] // 3
        meet = face[left] != face[right]
        left, right, edges = left[meet], right[meet], edges[two][meet]
        cosine = np.clip(np.sum(normal[left] * normal[right], axis=1), -1.0, 1.0)
        return cls(
            ends=nodes[edges],
            faces=np.sort(np.stack((face[left], face[right]), axis=1), axis=1),
            turn_deg=np.degrees(np.arccos(cosine)),
            inner=np.sum((middle[right] - middle[left]) * normal[left], axis=1) > 0.0,
            names=names,
        )

    def around(self, faces: frozenset[str]) -> NDArray[np.bool_]:
        """The edges where one of ``faces`` ends."""
        within = np.asarray([name in faces for name in self.names], dtype=bool)
        return np.asarray(within[self.faces[:, 0]] != within[self.faces[:, 1]])

    def sharp(self) -> NDArray[np.bool_]:
        """The inner edges without a radius."""
        return np.asarray(self.inner & (self.turn_deg >= _SHARP_TURN_DEG))

    def between(self, pair: tuple[str, str]) -> NDArray[np.bool_]:
        return np.asarray(
            [
                (self.names[a], self.names[b]) == pair
                for a, b in self.faces  # few edges, and only when a corner is found
            ],
            dtype=bool,
        )

    def distance(self, points: FloatArray, chosen: NDArray[np.bool_]) -> FloatArray:
        """From each point to the nearest of the chosen edges, ``inf`` without any."""
        return self.nearest(points, chosen)[0]

    def nearest(
        self, points: FloatArray, chosen: NDArray[np.bool_]
    ) -> tuple[FloatArray, IntArray]:
        """The distance from each point to the chosen edges, and which one is nearest."""
        ends = self.ends[chosen]
        if len(ends) == 0:
            none = np.full(len(points), -1, dtype=np.int64)
            return np.full(len(points), np.inf, dtype=np.float64), none
        along = ends[:, 1] - ends[:, 0]
        length = np.linalg.norm(along, axis=1)
        near = cKDTree(ends.mean(axis=1))
        _, at = near.query(points, k=min(12, len(ends)))
        at = np.asarray(at, dtype=np.int64).reshape(len(points), -1)
        away = points[:, None] - ends[at, 0]
        share = np.sum(away * along[at], axis=2) / np.maximum(length[at] ** 2, 1.0e-300)
        foot = np.clip(share, 0.0, 1.0)[:, :, None] * along[at]
        distance = np.linalg.norm(away - foot, axis=2)
        first = np.argmin(distance, axis=1)
        row = np.arange(len(points))
        return distance[row, first], np.flatnonzero(chosen)[at[row, first]]


def sharp_corners(mesh: CanonicalMesh3D) -> dict[tuple[str, str], FloatArray]:
    """Points along every inner corner without a radius, by the two faces that make it."""
    edges = _Edges.of(mesh)
    out: dict[tuple[str, str], FloatArray] = {}
    sharp = edges.sharp()
    for a, b in np.unique(edges.faces[sharp], axis=0):
        here = sharp & np.all(edges.faces == (a, b), axis=1)
        out[(edges.names[a], edges.names[b])] = edges.ends[here].reshape(-1, 3)
    return out


# -- places that have no highest stress ------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SetAside:
    """Edges of the part at which the stress of the model rises without end."""

    kind: AsideKind
    #: The two faces of a sharp corner, or the faces that are held or loaded.
    faces: tuple[str, ...]
    #: Stress closer to the edges than this is not counted.
    within_mm: float
    #: Angle of the material in a sharp corner: 270 for two faces at right angles.
    angle_deg: float | None = None
    #: The place of the highest stress there, and what it was on each mesh.
    xyz_mm: tuple[float, float, float] | None = None
    stress_mpa: tuple[float, ...] = ()

    def edges_in(self, edges: _Edges) -> NDArray[np.bool_]:
        if self.kind == "sharp_corner":
            return edges.between((self.faces[0], self.faces[1])) & edges.inner
        return edges.around(frozenset(self.faces))

    def document(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "faces": list(self.faces),
            "within_mm": float(self.within_mm),
            "angle_deg": self.angle_deg,
            "xyz_mm": None if self.xyz_mm is None else list(self.xyz_mm),
            "stress_mpa": [float(v) for v in self.stress_mpa],
        }


# -- one mesh --------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True, eq=False)
class _Place:
    stress_mpa: float
    xyz: FloatArray


@dataclass(frozen=True, slots=True, eq=False)
class _Solved:
    """The part solved on one mesh, and where its stress is high."""

    mesh: CanonicalMesh3D
    result: FemResult3D
    edges: _Edges
    #: The nodes and then the elements, each with its stress and with the corner points that
    #: have to lie outside a place that is set aside.
    points: FloatArray  # (n + e, 3)
    stress: FloatArray  # (n + e,)
    corners: FloatArray  # (e, 4, 3)
    sizes: FloatArray  # (e,) longest edge
    tree: Any

    @classmethod
    def of(
        cls, mesh: CanonicalMesh3D, result: FemResult3D, *, nodal_only: bool
    ) -> _Solved:
        nodes = np.asarray(mesh.nodes, dtype=np.float64)
        cells: IntArray = np.asarray(mesh.cells, dtype=np.int64)
        centres, sizes = longest_edges(mesh)
        of_nodes = np.asarray(result.nodal_von_mises_mpa, dtype=np.float64)
        of_cells = result.element_peak_von_mises_mpa
        if nodal_only or of_cells is None:
            of_cells = np.full(len(cells), -np.inf, dtype=np.float64)
        return cls(
            mesh=mesh,
            result=result,
            edges=_Edges.of(mesh),
            points=np.concatenate((nodes, centres)),
            stress=np.concatenate((of_nodes, np.asarray(of_cells, dtype=np.float64))),
            corners=nodes[cells[:, :4]],
            sizes=sizes,
            tree=cKDTree(centres),
        )

    def counted(self, asides: Sequence[SetAside]) -> NDArray[np.bool_]:
        """What lies outside every place that is set aside."""
        n = len(self.points) - len(self.corners)
        keep = np.ones(len(self.points), dtype=bool)
        for aside in asides:
            chosen = aside.edges_in(self.edges)
            keep[:n] &= self.edges.distance(self.points[:n], chosen) > aside.within_mm
            away = self.edges.distance(self.corners.reshape(-1, 3), chosen)
            keep[n:] &= away.reshape(-1, 4).min(axis=1) > aside.within_mm
        return keep

    def highest(self, counted: NDArray[np.bool_]) -> _Place | None:
        if not np.any(counted):
            return None
        at = int(np.argmax(np.where(counted, self.stress, -np.inf)))
        return _Place(float(self.stress[at]), self.points[at])

    def places(self, counted: NDArray[np.bool_]) -> list[_Place]:
        """The peak, and other places that nearly reach it."""
        stress = np.where(counted, self.stress, -np.inf)
        out: list[_Place] = []
        lowest = _NEARLY_THE_PEAK * float(np.max(stress))
        while len(out) < _MOST_PLACES:
            at = int(np.argmax(stress))
            if not stress[at] >= lowest or stress[at] <= 0.0:
                break
            out.append(_Place(float(stress[at]), self.points[at]))
            away = np.linalg.norm(self.points - self.points[at], axis=1)
            stress[away < 3.0 * self.size_at(self.points[at])] = -np.inf
        return out

    def size_at(self, xyz: FloatArray) -> float:
        """Longest edge of the elements around a place, in the middle of them."""
        _, near = self.tree.query(xyz, k=min(6, len(self.sizes)))
        return float(np.median(self.sizes[np.atleast_1d(near)]))


# -- the way to the peak ---------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PeakOnMesh:
    """The highest stress outside the places set aside, on one mesh."""

    nodes: int
    element_size_mm: float
    stress_mpa: float
    xyz_mm: tuple[float, float, float]

    def document(self) -> dict[str, Any]:
        return {
            "nodes": self.nodes,
            "element_size_mm": self.element_size_mm,
            "stress_mpa": self.stress_mpa,
            "xyz_mm": list(self.xyz_mm),
        }


@dataclass(frozen=True, slots=True)
class CountedPeak:
    """The highest stress at a node and at an integration point, and where."""

    nodal_mpa: float
    quadrature_mpa: float
    nodal_xyz_mm: tuple[float, float, float] | None
    quadrature_xyz_mm: tuple[float, float, float] | None


@dataclass(frozen=True, slots=True)
class SharpCorner:
    """How stressed an inner corner without a radius is under one load, on one mesh."""

    faces: tuple[str, str]
    angle_deg: float
    stress_mpa: float
    element_size_mm: float
    xyz_mm: tuple[float, float, float]


@dataclass(frozen=True, slots=True, eq=False)
class PeakStudy:
    """What :func:`follow_peak` found."""

    status: PeakStatus
    #: Why the study ended where it did, when that was not because the peak holds.
    stopped: str | None
    on_meshes: tuple[PeakOnMesh, ...]
    set_aside: tuple[SetAside, ...]
    solves: int
    #: How the finer meshes were made: from the CAD file, or by cutting elements.
    meshed_from: str
    finest: _Solved | None = field(repr=False, default=None)
    #: Stress this close to an edge counts as that of the edge.
    reach_mm: float = 0.0
    #: The caller did not want the peak followed. Otherwise it was tried.
    not_wanted: bool = False

    @property
    def change(self) -> float | None:
        """Relative change of the peak between the last two meshes."""
        if len(self.on_meshes) < 2:
            return None
        before, last = (m.stress_mpa for m in self.on_meshes[-2:])
        return (last - before) / max(abs(last), 1.0e-300)

    @property
    def may_still_rise_by(self) -> float:
        """What the peak could still gain on finer meshes, relative to the last one.

        When it holds: the change it last had. Before that every halving of the elements may
        add two thirds of what the one before did, which adds up to twice the last change.
        """
        change = max(0.0, self.change or 0.0)
        return change if self.status == "HOLDS" else 2.0 * change

    def corners(self, result: FemResult3D) -> tuple[SharpCorner, ...]:
        """Every sharp inner corner of the part under a load, on the finest mesh.

        Without those at the edge of a support or a load, which are set aside with it.
        """
        if self.finest is None:
            return ()
        solved = _Solved.of(self.finest.mesh, result, nodal_only=False)
        edges = solved.edges
        away, nearest = edges.nearest(solved.points, edges.sharp())
        counted = (away <= self.reach_mm) & solved.counted(
            [a for a in self.set_aside if a.kind != "sharp_corner"]
        )
        out: list[SharpCorner] = []
        for a, b in np.unique(edges.faces[np.unique(nearest[counted])], axis=0):
            here = counted & np.all(edges.faces[nearest] == (a, b), axis=1)
            at = int(np.argmax(np.where(here, solved.stress, -np.inf)))
            place = _Place(float(solved.stress[at]), solved.points[at])
            out.append(
                SharpCorner(
                    faces=(edges.names[a], edges.names[b]),
                    angle_deg=180.0 + float(edges.turn_deg[nearest[at]]),
                    stress_mpa=place.stress_mpa,
                    element_size_mm=solved.size_at(place.xyz),
                    xyz_mm=_xyz(place),
                )
            )
        return tuple(out)

    def peak_of(self, result: FemResult3D) -> CountedPeak:
        """The highest stress of a load on the finest mesh, without what is set aside."""
        if self.finest is None:
            raise ValueError("the part was not solved on a finer mesh")
        solved = _Solved.of(self.finest.mesh, result, nodal_only=False)
        counted = solved.counted(self.set_aside)
        nodes = np.arange(len(counted)) < len(solved.points) - len(solved.corners)
        of_nodes = solved.highest(counted & nodes)
        of_cells = solved.highest(counted & ~nodes)
        return CountedPeak(
            nodal_mpa=of_nodes.stress_mpa if of_nodes else math.nan,
            quadrature_mpa=of_cells.stress_mpa if of_cells else math.nan,
            nodal_xyz_mm=_xyz(of_nodes) if of_nodes else None,
            quadrature_xyz_mm=_xyz(of_cells) if of_cells else None,
        )

    def counted_nodes(self, mesh: CanonicalMesh3D) -> NDArray[np.bool_]:
        """The nodes of another mesh of the part that lie outside what is set aside."""
        points = np.asarray(mesh.nodes, dtype=np.float64)
        edges = _Edges.of(mesh)
        keep = np.ones(len(points), dtype=bool)
        for aside in self.set_aside:
            keep &= edges.distance(points, aside.edges_in(edges)) > aside.within_mm
        return keep

    def followed(self, xyz: Sequence[float]) -> bool:
        """Whether the elements at a place are about as small as those at the peak."""
        if self.finest is None or not self.on_meshes:
            return False
        size = self.finest.size_at(np.asarray(xyz, dtype=np.float64))
        return size <= 3.0 * self.on_meshes[-1].element_size_mm

    @property
    def finest_mesh(self) -> CanonicalMesh3D | None:
        return None if self.finest is None else self.finest.mesh

    @property
    def finest_result(self) -> FemResult3D | None:
        return None if self.finest is None else self.finest.result

    def document(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "stopped": self.stopped,
            "holds_within": HOLDS_WITHIN,
            "change": self.change,
            "may_still_rise_by": self.may_still_rise_by,
            "meshed_from": self.meshed_from,
            "on_meshes": [m.document() for m in self.on_meshes],
            "set_aside": [a.document() for a in self.set_aside],
        }


def _xyz(place: _Place) -> tuple[float, float, float]:
    return (float(place.xyz[0]), float(place.xyz[1]), float(place.xyz[2]))


def not_checked(why: str, *, not_wanted: bool = False) -> PeakStudy:
    """For a check that kept to the mesh of the part."""
    return PeakStudy("NOT_CHECKED", why, (), (), 0, "none", not_wanted=not_wanted)


def _depth_mm(mesh: CanonicalMesh3D) -> float:
    """Volume over surface: about half the thickness of the walls of a part."""
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    corner = nodes[np.asarray(mesh.cells, dtype=np.int64)[:, :4]]
    volume = float(np.sum(np.linalg.det(corner[:, 1:] - corner[:, :1]))) / 6.0
    facet = nodes[np.asarray(mesh.surface_triangles, dtype=np.int64)]
    across = np.cross(facet[:, 1] - facet[:, 0], facet[:, 2] - facet[:, 0])
    return volume / max(0.5 * float(np.sum(np.linalg.norm(across, axis=1))), 1.0e-300)


def _held_faces(bcs: Sequence[DirichletBC3D], components: int) -> frozenset[str]:
    """Faces that are held in at least so many directions."""
    held: dict[str, set[str]] = {}
    for bc in bcs:
        for tag in bc.face_tags:
            held.setdefault(tag, set()).update(bc.components)
    return frozenset(tag for tag, ways in held.items() if len(ways) >= components)


@dataclass(slots=True, eq=False)
class _Search:
    """What is known while the peak is followed."""

    depth_mm: float
    held: frozenset[str]
    loaded: frozenset[str]
    meshes: list[_Solved]
    asides: list[SetAside]

    def peaks(self) -> list[_Place | None]:
        return [m.highest(m.counted(self.asides)) for m in self.meshes]

    def rises_at(
        self, chosen: Callable[[_Edges], NDArray[np.bool_]], reach: float
    ) -> tuple[float, ...] | None:
        """The stress at some edges on every mesh, when it rises without end there.

        Two finer meshes in a row have to show it, each with much smaller elements.
        """
        if len(self.meshes) < 3:
            return None
        stress: list[float] = []
        sizes: list[float] = []
        for solved in self.meshes:
            edges = chosen(solved.edges)
            if not np.any(edges):
                return None
            size = solved.edges.distance(solved.points, edges)
            place = solved.highest(size <= max(reach, 1.0e-9))
            if place is None:
                return None
            stress.append(place.stress_mpa)
            sizes.append(solved.size_at(place.xyz))
        for k in (-2, -1):
            if not sizes[k] <= 0.8 * sizes[k - 1]:
                return None
            halvings = math.log2(sizes[k - 1] / sizes[k])
            if stress[k] < stress[k - 1] * _RISES_WITHOUT_END**halvings:
                return None
        return tuple(stress)

    def set_aside_at(self, peak: _Place) -> SetAside | None:
        """Whether the peak lies where the stress has no end, and what is there."""
        last = self.meshes[-1]
        edges = last.edges
        # The size of the elements there: a peak in one that touches the edge is at it.
        touch = 1.5 * last.size_at(peak.xyz)
        point = peak.xyz[None]
        xyz = _xyz(peak)
        for kind, faces in (("support_edge", self.held), ("load_edge", self.loaded)):
            if not faces or edges.distance(point, edges.around(faces))[0] > touch:
                continue
            rises = self.rises_at(lambda e, f=faces: e.around(f), self.depth_mm)  # type: ignore[misc]
            if rises is not None:
                return SetAside(
                    kind,  # type: ignore[arg-type]
                    tuple(sorted(faces)),
                    self.depth_mm,
                    xyz_mm=xyz,
                    stress_mpa=rises,
                )
        sharp = edges.sharp()
        if edges.distance(point, sharp)[0] > touch:
            return None
        nearest = int(
            np.argmin(
                np.where(
                    sharp,
                    np.linalg.norm(edges.ends.mean(axis=1) - peak.xyz, axis=1),
                    np.inf,
                )
            )
        )
        a, b = (edges.names[k] for k in edges.faces[nearest])
        rises = self.rises_at(lambda e: e.between((a, b)) & e.sharp(), self.depth_mm)
        if rises is None:
            return None
        return SetAside(
            "sharp_corner",
            (a, b),
            self.depth_mm,
            angle_deg=round(180.0 + float(edges.turn_deg[nearest]), 1),
            xyz_mm=xyz,
            stress_mpa=rises,
        )


def follow_peak(
    mesh: CanonicalMesh3D,
    result: FemResult3D,
    *,
    dirichlet_bcs: Sequence[DirichletBC3D],
    loaded_faces: Sequence[str],
    solve: SolveOn,
    finer: FinerMesh | None = None,
    nodal_only: bool = False,
    max_nodes: int = 50_000,
    refuse: Callable[[CanonicalMesh3D], str | None] | None = None,
    deadline: float | None = None,
    solves_after: int = 0,
    clock: Callable[[], float] = time.monotonic,
) -> PeakStudy:
    """Solve the part on finer and finer meshes until its peak stress holds.

    ``result`` is the solution on ``mesh``. ``finer`` meshes the part again, from its CAD
    file where there is one; without it the elements of ``mesh`` are cut. ``refuse`` looks at
    each new mesh before it is solved. ``solve`` may raise ``ValueError`` when no further
    solve is allowed. The study then ends with what it has, as it does before a mesh of more
    than ``max_nodes``, and before a solve that would not end by ``deadline`` (on ``clock``)
    together with ``solves_after`` further ones that the caller wants to do on that mesh.
    """
    depth = _depth_mm(mesh)
    fixed = _held_faces(dirichlet_bcs, 3)
    first = _Solved.of(mesh, result, nodal_only=nodal_only)
    search = _Search(
        depth_mm=depth,
        held=_held_faces(dirichlet_bcs, 1),
        loaded=frozenset(loaded_faces),
        meshes=[first],
        # A face that cannot move or shrink sideways has no highest stress at its edge.
        asides=[SetAside("support_edge", tuple(sorted(fixed)), depth)] if fixed else [],
    )
    meshed_from = "cad_file" if finer is not None else "cut_elements"
    make = finer if finer is not None else cut_finer(mesh, max_nodes=max_nodes)
    spots: list[FinerSpot] = []
    stopped: str | None = None
    longest = latest = float(result.wall_time_s)
    solves = 0
    status: PeakStatus = "STILL_CHANGES"

    while True:
        # Set aside first what rises without end; what is left may hold already.
        peak = search.peaks()[-1]
        while peak is not None:
            place = search.set_aside_at(peak)
            if place is None or any(
                (a.kind, a.faces) == (place.kind, place.faces) for a in search.asides
            ):
                break
            search.asides.append(place)
            peak = search.peaks()[-1]
        if peak is None:
            return not_checked(
                "all of the part lies close to an edge that is set aside"
            )
        if _holds(search):
            status = "HOLDS"
            break
        if len(search.meshes) > MOST_MESHES:
            stopped = f"it still changed on the last of {MOST_MESHES} finer meshes"
            break

        last = search.meshes[-1]
        spots = _next_spots(spots, last, search.asides)
        if deadline is not None and clock() + (1.5 + solves_after) * longest > deadline:
            stopped = "the time of the call was over"
            break
        try:
            fine = make(spots)
        except ValueError as exc:
            stopped = f"the part could not be meshed finer: {exc}"
            break
        if len(fine.nodes) > max_nodes:
            stopped = (
                f"a finer mesh has {len(fine.nodes)} nodes, and {max_nodes} are allowed"
            )
            break
        why = refuse(fine) if refuse is not None else None
        if why:
            stopped = f"a finer mesh was refused: {why}"
            break
        # The solve on it, and those of the caller, take longer the more nodes it has.
        each = latest * max(1.0, len(fine.nodes) / len(last.mesh.nodes))
        if deadline is not None and clock() + (1 + solves_after) * each > deadline:
            stopped = f"the time of the call was too short for a mesh of {len(fine.nodes)} nodes"
            break
        started = clock()
        try:
            solved = solve(fine, _on_other_mesh(last, fine))
        except ValueError as exc:
            stopped = str(exc)
            break
        solves += 1
        latest = clock() - started
        longest = max(longest, latest)
        if not solved.converged:
            stopped = f"the solve on a finer mesh did not converge: {solved.reason}"
            break
        if deadline is not None and clock() + 1.25 * solves_after * latest > deadline:
            # It took longer than expected. The caller's solves run on the mesh before it.
            stopped = (
                "the time of the call was too short for the changed loads on a mesh of "
                f"{len(fine.nodes)} nodes"
            )
            break
        search.meshes.append(_Solved.of(fine, solved, nodal_only=nodal_only))

    return PeakStudy(
        status=status,
        stopped=stopped,
        on_meshes=tuple(_on_mesh(search)),
        set_aside=tuple(search.asides),
        solves=solves,
        meshed_from=meshed_from,
        finest=search.meshes[-1],
        reach_mm=depth,
    )


def _on_other_mesh(solved: _Solved, mesh: CanonicalMesh3D) -> FloatArray:
    """The displacement of one mesh at the nodes of another."""
    known = TetMeshInterpolator(solved.mesh)
    cells, shares = known.nearest(np.asarray(mesh.nodes, dtype=np.float64))
    return known.interpolate(solved.result.nodal_displacement, cells, shares)


def _on_mesh(search: _Search) -> list[PeakOnMesh]:
    out = []
    for solved, peak in zip(search.meshes, search.peaks(), strict=True):
        if peak is None:
            continue
        out.append(
            PeakOnMesh(
                nodes=len(solved.mesh.nodes),
                element_size_mm=solved.size_at(peak.xyz),
                stress_mpa=peak.stress_mpa,
                xyz_mm=_xyz(peak),
            )
        )
    return out


def _holds(search: _Search) -> bool:
    """Whether two finer meshes are there and the last one changed the peak little."""
    if len(search.meshes) < 3:
        return False
    before, last = search.peaks()[-2:]
    if before is None or last is None:
        return False
    was, now = (m.size_at(last.xyz) for m in search.meshes[-2:])
    if not now <= 0.8 * was:
        return False
    # Less than a halving shows less than its share of the change that is still to come.
    share = min(1.0, math.log2(was / now))
    change = abs(last.stress_mpa - before.stress_mpa) / max(last.stress_mpa, 1.0e-300)
    return change <= HOLDS_WITHIN * share


def _next_spots(
    spots: Sequence[FinerSpot], solved: _Solved, asides: Sequence[SetAside]
) -> list[FinerSpot]:
    """The places that are followed, with elements half as large as they have now."""
    out = list(spots)
    for place in solved.places(solved.counted(asides)):
        size = _SMALLER * solved.size_at(place.xyz)
        out = [
            s
            for s in out
            if not (
                s[3] >= size
                and float(np.linalg.norm(np.asarray(s[:3]) - place.xyz)) < 2.0 * s[3]
            )
        ]
        out.append(FinerSpot((*(float(v) for v in place.xyz), size)))
    return out


def finer_from_step(
    step: Path, own: CanonicalMesh3D, *, mesh_size_mm: float | None = None
) -> FinerMesh | None:
    """A :data:`FinerMesh` that meshes the CAD file of a part again.

    ``None`` when that cannot be done here: without the mesher, when the file holds only the
    skin of the part, or when it does not give the part that ``own`` is a mesh of.
    ``mesh_size_mm``: the size ``own`` was meshed with, read from its elements when it is
    not known.
    """
    from piginot.cad.importing_3d import ImportedCad3D, import_cad_3d

    size = mesh_size_mm or float(np.quantile(longest_edges(own)[1], 0.5))

    def read(spots: Sequence[FinerSpot]) -> ImportedCad3D:
        try:
            return import_cad_3d(
                step, mesh_size_mm=size, second_order_linear=False, finer_at=spots
            )
        except Exception as exc:  # the mesher raises nothing more exact than this
            raise ValueError(str(exc) or type(exc).__name__) from exc

    try:
        again = read(())
    except ValueError:
        return None
    if again.is_filled_skin or not same_part(own, again.mesh):
        return None
    return lambda spots: read(spots).mesh


def same_part(own: CanonicalMesh3D, other: CanonicalMesh3D) -> bool:
    """Whether a new mesh is one of the same part, with the same faces."""
    if set(own.semantic_face_tags) != set(other.semantic_face_tags):
        return False
    a, b = (np.asarray(m.nodes, dtype=np.float64) for m in (own, other))
    size = float(np.max(np.ptp(a, axis=0)))
    corners = (
        np.abs(a.min(axis=0) - b.min(axis=0)),
        np.abs(a.max(axis=0) - b.max(axis=0)),
    )
    return bool(max(float(np.max(c)) for c in corners) <= 0.02 * size)


__all__ = (
    "HOLDS_WITHIN",
    "CountedPeak",
    "FinerMesh",
    "FinerSpot",
    "PeakOnMesh",
    "PeakStatus",
    "PeakStudy",
    "SetAside",
    "SharpCorner",
    "SolveOn",
    "cut_finer",
    "finer_from_step",
    "follow_peak",
    "not_checked",
    "same_part",
    "sharp_corners",
    "size_at",
)
