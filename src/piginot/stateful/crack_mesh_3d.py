"""Meshes for a crack: small elements where it starts and ahead of it, and only there.

The elements at a crack must be small beside the length over which it is smeared
(:class:`~piginot.stateful.crack_models.CrackLaw`). Nobody knows beforehand where it will
go, so the mesh of a part is made fine at the places that are stressed most, and then ahead
of the crack while it grows. The nodes that are there keep their places, so the damage and the
displacement are the same fields on the finer mesh.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Final, Generic

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import coo_matrix  # type: ignore[import-untyped]
from scipy.sparse.csgraph import connected_components  # type: ignore[import-untyped]
from scipy.spatial import cKDTree  # type: ignore[import-untyped]

from piginot.fem.backend_3d import (
    DirichletBC3D,
    TractionBC3D,
    assemble_surface_tractions_3d,
    face_node_indices_3d,
)
from piginot.fem.interface_stiffness_3d import (
    elastic_operators_3d,
    elastic_stress_3d,
)
from piginot.fem.linear_solvers import (
    DisplacementUnknowns,
    LinearSolverConfig,
    solve_linear_system,
)
from piginot.fem.surface_distance_3d import FacetedSurface
from piginot.geometry.level_surface_3d import (
    LevelSurface,
    level_surface,
    triangle_areas,
)
from piginot.geometry.mesh3d import (
    TET10_EDGE_PAIRS,
    CanonicalMesh3D,
    CellType3D,
    elevate_to_tet10,
)
from piginot.geometry.refinement_3d import (
    SizeField,
    longest_edges,
    refine_tetrahedra,
    refine_with_parents,
)
from piginot.stateful.crack_growth_3d import CrackingBody3D
from piginot.stateful.crack_models import BrittleMaterial, CrackLaw, CrackModel
from piginot.stateful.crack_path_3d import BodyT, EnergyPath3D

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

#: Elements to a length scale, by their mean edge, and how much longer than that the
#: longest edge asked for is.
ELEMENTS_TO_LENGTH: Final = 5.0
_LONGEST_TO_MEAN: Final = 1.5
#: The mesh is fine as far as this many length scales from damaged points, and made fine
#: as far as the second one when it is not.
_CLEAR_OF: Final = 0.7
_AHEAD: Final = 1.4
#: Length scales to each side of a crack in which the elements end up small.
_FINE_ACROSS: Final = 2.2
#: Share of the section that a crack is through when the part has let go of its load.
SHARE_TO_FOLLOW: Final = 0.6
#: Of the nodes at the start, those that such a crack may come to need.
_FOR_THE_CRACK: Final = 0.75
#: Lengths that have to go into the side of the section for the breaking load to be
#: trusted. More on two supports, where the part breaks in bending: a notched mortar beam
#: with 3.5 of them broke at 1.26 times the measured load, with 6 at 1.08 times.
_SECTION_TO_LENGTH: Final = 3.0
_SECTION_TO_LENGTH_ON_TWO: Final = 4.0
#: Damage that counts as the crack coming.
_COMING: Final = 0.08
#: Damage of the inner half of a crack, by its width.
_INNER: Final = 0.5
#: Nodes to a cube with the longest edge asked for.
_NODES_TO_CUBE: Final = 7.5
#: How much longer a crack counts than its broken nodes reach, in length scales: measured on
#: how much softer a crack in its edge makes a strip.
TIP_AHEAD: Final = 0.6
#: The same for the load at which it goes on. A cohesive crack gives way there at once. One
#: of the brittle models comes most of a length scale further before its load is highest.
TIP_AHEAD_TO_BREAK: Final = {
    CrackModel.COHESIVE: 0.6,
    CrackModel.AT1: 1.1,
    CrackModel.AT2: 1.1,
}
#: Share of the depth of a crack that the broken nodes may end before it. With a cut in
#: rubber as deep as two and a half length scales, that still gives the right load.
_TIP_AHEAD_AT_MOST: Final = 0.8
#: How fast elements get longer away from the crack.
_GROWTH: Final = 0.6
#: Linear elements are too stiff in bending. Away from the crack they are made small
#: enough for the part to have this share of its elastic movement.
_ELASTIC_ENOUGH: Final = 0.95
#: Of the nodes allowed, those of a mesh that is made for known places. The search for them
#: needs the rest.
_NODES_AT_PLACES: Final = 0.4
#: Share of the largest averaged energy from which on another place is looked at too, and
#: how many are looked at.
_NEARLY_AS_STRESSED: Final = 0.85
_MOST_PLACES: Final = 3
#: Length scales between two places.
_APART: Final = 4.0
#: Points that the average is taken around, at most, and the share of the largest energy
#: of one point from which on they are.
_MOST_AVERAGED: Final = 4000
_WORTH_AVERAGING: Final = 0.15
#: Balls that are gathered at once. Each can hold much of a part that is small beside them.
_BALLS_AT_ONCE: Final = 200
#: Parts to which the longest edge of a triangle is cut, at most, to tell distances from it.
_MOST_STEPS: Final = 32


@dataclass(frozen=True, slots=True)
class FlatCrack:
    """A crack that is there before the load: a disc, cut off where the part ends."""

    center_mm: tuple[float, float, float]
    normal: tuple[float, float, float]
    radius_mm: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.radius_mm) and self.radius_mm > 0.0):
            raise ValueError("the radius of a crack must be finite and positive")
        if not float(np.linalg.norm(self.normal)) > 0.0:
            raise ValueError("the normal of a crack must not be zero")

    @property
    def unit_normal(self) -> FloatArray:
        return np.asarray(self.normal, dtype=np.float64) / float(
            np.linalg.norm(self.normal)
        )

    def distances(self, points: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Height over the plane of the crack, and distance from the edge of its disc.

        The second one is negative over the crack.
        """
        away = points - np.asarray(self.center_mm)
        height = away @ self.unit_normal
        across = np.linalg.norm(away - height[:, None] * self.unit_normal, axis=1)
        return np.asarray(height), np.asarray(across - self.radius_mm)

    def depth_mm(self, nodes: FloatArray, cells: IntArray) -> float:
        """How far the crack reaches into the part, at its deepest place.

        That is the radius where the middle lies in the part. A straight cut in an edge is
        given as the edge of a large disc, whose middle lies far outside.
        """
        at = np.asarray(self.center_mm, dtype=np.float64)
        surface, _ = _plane_through(nodes, cells, at, self.unit_normal)
        if not len(surface.triangles):
            return 0.0
        away = FacetedSurface(surface.triangles).far_from(surface.at(nodes), at)
        return max(self.radius_mm - away, 0.0)

    def cracked(
        self,
        nodes: FloatArray,
        cells: IntArray,
        length_scale_mm: float,
        tip_ahead: float = TIP_AHEAD,
    ) -> FloatArray:
        """1 at both ends of every edge that the crack cuts, and 0 elsewhere.

        The damage fades out over some length ahead of the last broken node, and makes the
        part as soft as a longer crack does. So the broken nodes end before the crack, by
        ``tip_ahead`` length scales, but by no more than ``_TIP_AHEAD_AT_MOST`` of its depth.
        """
        ends = cells[:, np.asarray(TET10_EDGE_PAIRS)].reshape(-1, 2)
        height = self.distances(nodes)[0]
        low, high = height[ends[:, 0]], height[ends[:, 1]]
        cut = (low > 0.0) != (high > 0.0)
        ends, low, high = ends[cut], low[cut], high[cut]
        share = (low / (low - high))[:, None]
        where = nodes[ends[:, 0]] + share * (nodes[ends[:, 1]] - nodes[ends[:, 0]])
        beyond = self.distances(where)[1]
        # A cut may be the edge of a disc that lies mostly outside of the part.
        deep = -float(np.min(beyond, initial=0.0))
        ahead = min(tip_ahead * length_scale_mm, _TIP_AHEAD_AT_MOST * deep)
        inside = (beyond < 0.0) & (beyond <= -ahead)
        out = np.zeros(len(nodes))
        out[ends[inside].reshape(-1)] = 1.0
        return out


# -- the length over which the crack is smeared ---------------------------------------------


def _pieces(ends: IntArray, count: int) -> IntArray:
    """Which connected piece each of ``count`` points is in, for links between them."""
    links = coo_matrix((np.ones(len(ends)), (ends[:, 0], ends[:, 1])), (count, count))
    return np.asarray(connected_components(links, directed=False)[1], dtype=np.int64)


def _plane_through(
    nodes: FloatArray, cells: IntArray, at: FloatArray, normal: FloatArray
) -> tuple[LevelSurface, FloatArray]:
    """Where a plane goes through the part, and the height of the nodes over it."""
    # A little beside the point, where the plane goes through elements and not along them.
    aside = 1.0e-4 * float(np.max(np.ptp(nodes, axis=0)))
    height = (nodes - at) @ normal - aside
    return level_surface(cells, height, 0.0), height


def cross_section_mm2(
    nodes: FloatArray, cells: IntArray, at: FloatArray, normal: FloatArray
) -> tuple[float, NDArray[np.bool_]]:
    """Area of the flat cut through the part at a point, and the elements it goes through.

    Other limbs of the part that the same plane meets are not counted.
    """
    surface, height = _plane_through(nodes, cells, at, normal)
    crossed = np.zeros(len(cells), dtype=bool)
    points, triangles = surface.at(nodes), surface.triangles
    if not len(triangles):
        return 0.0, crossed
    piece = _pieces(triangles[:, (0, 1, 1, 2)].reshape(-1, 2), len(points))
    here = piece[int(np.argmin(np.linalg.norm(points - at, axis=1)))]
    mine = piece[triangles[:, 0]] == here
    area = float(np.sum(triangle_areas(points, triangles)[mine]))
    # The same for the elements: those that are cut and hang together.
    over = height[cells] > 0.0
    cut = np.nonzero(np.any(over, axis=1) & ~np.all(over, axis=1))[0]
    of_nodes = _pieces(cells[cut][:, (0, 1, 1, 2, 2, 3)].reshape(-1, 2), len(nodes))
    nearest = cut[
        int(np.argmin(np.linalg.norm(nodes[cells[cut]].mean(axis=1) - at, axis=1)))
    ]
    crossed[cut[of_nodes[cells[cut, 0]] == of_nodes[cells[nearest, 0]]]] = True
    return area, crossed


def section_to_break_mm2(
    nodes: FloatArray,
    cells: IntArray,
    at: FloatArray,
    held: IntArray,
    loaded: IntArray,
) -> float:
    """Smallest flat cut through a point that parts the loads from the supports.

    On a part that stands on two supports, a cut that parts one from the other counts too.
    In the middle of such a beam the load sits on the very section that breaks, and no cut
    can part it from them.
    """
    # Directions spread evenly over half a sphere.
    k = np.arange(60) + 0.5
    z = k / 60.0
    turn = math.pi * (1.0 + math.sqrt(5.0)) * k
    across = np.sqrt(1.0 - z * z)
    normals = np.column_stack((across * np.cos(turn), across * np.sin(turn), z))
    supports = _supports(cells, held, len(nodes))
    parting, any_cut = math.inf, 0.0
    for normal in np.concatenate((np.eye(3), normals)):
        area, crossed = cross_section_mm2(nodes, cells, at, normal)
        any_cut = max(any_cut, area)
        if not 0.0 < area < parting:
            continue
        left = cells[~crossed]
        piece = _pieces(left[:, (0, 1, 1, 2, 2, 3)].reshape(-1, 2), len(nodes))
        there = np.unique(left)
        on_held, on_loaded = np.intersect1d(held, there), np.intersect1d(loaded, there)
        if 2 * len(on_held) < len(held) or 2 * len(on_loaded) < len(loaded):
            continue  # cuts a corner off where the part is held or loaded
        if not len(np.intersect1d(piece[on_held], piece[on_loaded])) or (
            len(supports) == 2 and _parted(piece, there, supports)
        ):
            parting = area
    # A part held on many sides is parted by no flat cut.
    return parting if math.isfinite(parting) else any_cut


def _supports(cells: IntArray, held: IntArray, count: int) -> list[IntArray]:
    """The places where a part is held, each as its nodes. Specks are left out."""
    nodes = np.unique(held)
    ends = cells[:, (0, 1, 0, 2, 0, 3, 1, 2, 1, 3, 2, 3)].reshape(-1, 2)
    on = np.zeros(count, dtype=bool)
    on[nodes] = True
    patch = _pieces(ends[on[ends].all(axis=1)], count)[nodes]
    found = [nodes[patch == p] for p in np.unique(patch)]
    return [f for f in found if 10 * len(f) >= len(nodes)]


def _parted(piece: IntArray, there: IntArray, pair: list[IntArray]) -> bool:
    """Whether a cut leaves two supports in two pieces."""
    one, other = (np.unique(piece[np.intersect1d(s, there)]) for s in pair)
    return bool(len(one) and len(other)) and not len(np.intersect1d(one, other))


@dataclass(frozen=True, slots=True)
class ChosenLength:
    length_scale_mm: float
    #: The material as it can be followed on a mesh of this size.
    material: BrittleMaterial
    warnings: tuple[str, ...] = ()


def stands_on_two(mesh: CanonicalMesh3D, supports: Sequence[DirichletBC3D]) -> bool:
    """Whether a part is held in two places, as a beam on two supports is."""
    linear, _ = corner_mesh(mesh)
    held = face_node_indices_3d(linear, [t for bc in supports for t in bc.face_tags])
    cells = np.asarray(linear.cells, dtype=np.int64)
    return len(_supports(cells, np.asarray(held), len(linear.nodes))) == 2


def _too_wide(length_mm: float, section_mm2: float, on_two: bool) -> bool:
    """Whether a crack is smeared over much of what it has to break through."""
    needed = _SECTION_TO_LENGTH_ON_TWO if on_two else _SECTION_TO_LENGTH
    return length_mm > math.sqrt(section_mm2) / needed


def choose_length(
    material: BrittleMaterial,
    section_mm2: float,
    max_nodes: int,
    *,
    crack_depth_mm: float | None = None,
    share: float = SHARE_TO_FOLLOW,
    elements: float = ELEMENTS_TO_LENGTH,
    on_two: bool = False,
) -> ChosenLength:
    """Length scale for a crack through ``section_mm2``, and what has to give for it.

    ``crack_depth_mm``: of the crack that the part has. ``share``: how much of the section
    the crack is followed through. ``elements``: to a length scale. ``on_two``: the part
    stands on two supports, so the warning about a wide crack comes sooner.
    """
    affordable = math.sqrt(
        share
        * section_mm2
        * 2.0
        * _FINE_ACROSS
        * _NODES_TO_CUBE
        * (elements / _LONGEST_TO_MEAN) ** 3
        / (_FOR_THE_CRACK * max_nodes)
    )
    wanted = math.sqrt(section_mm2) / 8.0
    warnings: list[str] = []
    if crack_depth_mm is not None:
        wanted = min(wanted, crack_depth_mm / 3.0)
        if affordable > 0.5 * crack_depth_mm:
            warnings.append(
                f"The crack given is small beside the {affordable:.2g} mm over which it "
                "is smeared on a mesh of this size, so the breaking load comes out "
                "inexact. Allow more nodes."
            )
    fitting = material.fitting_length_mm
    if fitting is None:
        return ChosenLength(max(wanted, affordable), material, tuple(warnings))
    cohesive = material.model is CrackModel.COHESIVE
    if affordable <= fitting:
        length = max(min(wanted, 0.6 * fitting), affordable) if cohesive else fitting
        if _too_wide(length, section_mm2, on_two):
            off = "can come out too high" if cohesive else "comes out inexact"
            warnings.append(
                f"A crack is smeared over {length:.3g} mm here, which is much for the "
                f"{section_mm2:.0f} mm2 that it has to break through, so the breaking "
                f"load {off}. "
                + (
                    "Allow more nodes."
                    if cohesive
                    else "The cohesive model can take a shorter length."
                )
            )
        return ChosenLength(length, material, tuple(warnings))
    strength = material.tensile_strength_mpa
    assert strength is not None
    lowered = strength * math.sqrt(fitting / affordable) * (1.0 - 1.0e-9)
    if crack_depth_mm is None:
        warnings.append(
            f"The material is so brittle that elements of "
            f"{fitting / ELEMENTS_TO_LENGTH:.2g} mm would be needed to follow a crack at "
            f"its full strength of {strength:.4g} MPa. On this mesh it is followed with "
            f"{lowered:.3g} MPa. A crack that starts at a notch or a smooth face starts "
            "too early then, so the part holds more than this says."
        )
    return ChosenLength(
        affordable, replace(material, tensile_strength_mpa=lowered), tuple(warnings)
    )


# -- numbers of the nodes ------------------------------------------------------------------


def corner_mesh(mesh: CanonicalMesh3D) -> tuple[CanonicalMesh3D, IntArray]:
    """The TET4 mesh of the corners, and the number of each node in it (-1: none)."""
    if mesh.cell_type is CellType3D.TET4:
        return mesh, np.arange(len(mesh.nodes), dtype=np.int64)
    corners = np.asarray(mesh.cells, dtype=np.int64)[:, :4]
    kept, places = np.unique(corners, return_inverse=True)
    new = np.full(len(mesh.nodes), -1, dtype=np.int64)
    new[kept] = np.arange(len(kept))
    nodes = np.asarray(mesh.nodes, dtype=np.float64)[kept]
    linear = CanonicalMesh3D(
        nodes=tuple(map(tuple, nodes.tolist())),
        cells=tuple(map(tuple, places.reshape(corners.shape).tolist())),
        cell_type=CellType3D.TET4,
        surface_triangles=tuple(
            map(tuple, new[np.asarray(mesh.surface_triangles, dtype=np.int64)].tolist())
        ),
        semantic_face_tags=mesh.semantic_face_tags,
        unit=mesh.unit,
        metadata=dict(mesh.metadata),
    )
    return linear, new


class OwnNumbers:
    """Brings a mesh that was refined back to the node numbers of the part's own one."""

    def __init__(
        self, own: CanonicalMesh3D, number: IntArray, final: CanonicalMesh3D
    ) -> None:
        """``number``: where the own nodes, and maybe more, are in ``final``. -1: nowhere."""
        n_own = len(own.nodes)
        ends = np.repeat(number[:n_own, None], 2, axis=1)
        if own.cell_type is CellType3D.TET10:
            cells = np.asarray(own.cells, dtype=np.int64)
            pairs = cells[:, np.asarray(TET10_EDGE_PAIRS)]
            middle = cells[:, 4:]
            lost = number[middle] < 0
            ends[middle[lost]] = number[pairs[lost]]
        #: Two nodes of ``final`` whose mean is at each own node.
        self._ends = ends
        kept = number[:n_own]
        self._others = np.setdiff1d(np.arange(len(final.nodes)), kept[kept >= 0])
        new = np.empty(len(final.nodes), dtype=np.int64)
        new[kept[kept >= 0]] = np.nonzero(kept >= 0)[0]
        new[self._others] = n_own + np.arange(len(self._others))
        nodes = np.concatenate(
            (
                np.asarray(own.nodes, dtype=np.float64),
                np.asarray(final.nodes, dtype=np.float64)[self._others],
            )
        )
        #: ``final`` with these numbers. Nodes in the middle of an edge that was not cut
        #: are in no element.
        self.mesh = replace(
            final,
            nodes=tuple(map(tuple, nodes.tolist())),
            cells=tuple(map(tuple, new[np.asarray(final.cells)].tolist())),
            surface_triangles=tuple(
                map(tuple, new[np.asarray(final.surface_triangles)].tolist())
            ),
        )

    def of(self, values: FloatArray) -> FloatArray:
        """A field of ``final`` in these numbers."""
        return np.concatenate(
            (values[self._ends].mean(axis=1), values[self._others]), axis=0
        )


# -- the mesh ----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class MeshSetup(ABC, Generic[BodyT]):
    """What stays the same while the mesh changes."""

    law: CrackLaw
    supports: Sequence[DirichletBC3D]
    loads: Sequence[TractionBC3D]
    #: No crack comes near these.
    intact_faces: Sequence[str]
    max_nodes: int
    #: How near. Default: the length over which a crack is smeared.
    intact_within_mm: float | None = field(default=None, kw_only=True)
    #: The model has no true stress at the edges of these, so they do not count either.
    untrue_edges: Sequence[str] = field(default=(), kw_only=True)

    @property
    def elements_to_length(self) -> float:
        """Elements at the crack to a length scale, by their mean edge."""
        return ELEMENTS_TO_LENGTH

    @property
    def most_nodes(self) -> int:
        """To which the mesh may grow ahead of the crack."""
        return 2 * self.max_nodes

    @property
    def longest_edge_mm(self) -> float:
        """Of an element at the crack."""
        return _LONGEST_TO_MEAN * self.law.length_scale_mm / self.elements_to_length

    @property
    def refines_on_the_way(self) -> bool:
        """The state of the part can be brought to a finer mesh while the crack grows."""
        return True

    @property
    def kept_within_mm(self) -> float:
        """How near to the intact faces no crack comes."""
        if self.intact_within_mm is None:
            return self.law.length_scale_mm
        return self.intact_within_mm

    def intact_nodes(self, mesh: CanonicalMesh3D) -> NDArray[np.bool_] | None:
        """The nodes at which no crack can be."""
        nodes = np.asarray(mesh.nodes, dtype=np.float64)
        intact = np.zeros(len(nodes), dtype=bool)
        for faces, within in (
            (self.intact_faces, self.kept_within_mm),
            (self.untrue_edges, self.law.length_scale_mm),
        ):
            if faces:
                on = nodes[list(face_node_indices_3d(mesh, faces))]
                intact |= cKDTree(on).query(nodes)[0] <= within
        return intact if np.any(intact) else None

    @abstractmethod
    def body(self, mesh: CanonicalMesh3D) -> BodyT:
        """The part on this mesh."""


class CrackSetup(MeshSetup[CrackingBody3D]):
    """That of a stiff and brittle part."""

    __slots__ = ()

    def body(self, mesh: CanonicalMesh3D) -> CrackingBody3D:
        return CrackingBody3D(
            mesh,
            self.law,
            dirichlet_bcs=self.supports,
            traction_bcs=self.loads,
            intact=self.intact_nodes(mesh),
        )


def whole_part(body: CrackingBody3D) -> tuple[FloatArray, float]:
    """Displacement and stored energy at ``f = 1`` while there is no crack."""
    whole = np.zeros(len(body.nodes))
    u, off = body.equilibrium(
        body.moved.copy(), whole, tolerance=1.0e-4, corrections=25, accuracy=1.0e-5
    )
    if not off <= 1.0e-2:
        raise ValueError(
            "the part can not be solved without a crack: check that its supports hold it"
        )
    return u, body.elastic_energy(u, whole)[0]


def opening_density(body: CrackingBody3D, u: FloatArray) -> FloatArray:
    """Energy (MPa) that would open a crack at each node of the whole part."""
    density = body.elastic_energy(u, np.zeros(len(body.nodes)))[1] / body.at_nodes(
        body.volumes
    )
    density[body.intact] = 0.0
    return np.asarray(density)


def curved_solution(
    mesh: CanonicalMesh3D, setup: CrackSetup
) -> tuple[FloatArray, float]:
    """Displacement and stored energy at ``f = 1`` with the quadratic elements of a mesh."""
    law = setup.law
    n = len(mesh.nodes)
    held = np.zeros(3 * n, dtype=bool)
    for bc in setup.supports:
        at = np.asarray(face_node_indices_3d(mesh, bc.face_tags), dtype=np.int64)
        for axis in bc.components:
            held[3 * at + "xyz".index(axis)] = True
    free = np.nonzero(~held)[0]
    stiffness = elastic_operators_3d(mesh).stiffness(
        law.youngs_modulus_mpa, law.poisson_ratio
    )
    load = np.asarray(
        assemble_surface_tractions_3d(mesh, setup.loads), dtype=np.float64
    ).reshape(-1)[free]
    u, report = solve_linear_system(
        stiffness[free][:, free],
        load,
        config=LinearSolverConfig(rtol=1.0e-5),
        is_symmetric=True,
        unknowns=DisplacementUnknowns(np.asarray(mesh.nodes, dtype=np.float64), free),
    )
    if not report.converged:
        raise ValueError("the part can not be solved without a crack")
    moved = np.zeros(3 * n)
    moved[free] = u
    return moved.reshape(-1, 3), 0.5 * float(load @ u)


def _finer_near(points: FloatArray, size_mm: float, within_mm: float) -> SizeField:
    """Longest edge: ``size_mm`` within a distance of ``points``, and growing from there."""
    tree = cKDTree(points)

    def wanted(centers: FloatArray) -> FloatArray:
        away = np.asarray(tree.query(centers)[0], dtype=np.float64)
        return np.asarray(size_mm + _GROWTH * np.maximum(away - within_mm, 0.0))

    return wanted


def _finer_along(
    crack: FlatCrack, size_mm: float, within_mm: float, behind_mm: float = 0.0
) -> SizeField:
    """The same around the front of a crack, and half as fine over the crack itself.

    ``behind_mm``: how far behind the front the small elements begin.
    """

    def wanted(centers: FloatArray) -> FloatArray:
        height, beyond = crack.distances(centers)
        ahead = beyond + np.clip(-beyond, 0.0, behind_mm)
        front = np.maximum(np.hypot(height, ahead) - within_mm, 0.0)
        face = np.hypot(height, np.maximum(beyond, 0.0))
        return np.asarray(
            np.minimum(size_mm + _GROWTH * front, 2.0 * size_mm + _GROWTH * face)
        )

    return wanted


def _never_longer(than_mm: float, wanted: SizeField) -> SizeField:
    return lambda centers: np.minimum(wanted(centers), than_mm)


def _expected_nodes(nodes: FloatArray, cells: IntArray, wanted: SizeField) -> int:
    """About how many corners the mesh will have when it is refined like this."""
    corners = nodes[cells]
    volume = np.abs(np.linalg.det(corners[:, 1:] - corners[:, :1])) / 6.0
    of_nodes = wanted(nodes) ** -3.0
    of_centers = wanted(corners.mean(axis=1)) ** -3.0
    to_volume = 0.5 * (of_nodes[cells].mean(axis=1) + of_centers)
    # A tetrahedral mesh has five to six elements to a node.
    return int(np.sum(np.maximum(_NODES_TO_CUBE * volume * to_volume, 1.0 / 5.5)))


@dataclass(frozen=True, slots=True, eq=False)
class StartMesh:
    mesh: CanonicalMesh3D
    #: Of the nodes of the mesh it came from, and of those cut into its edges.
    number: IntArray
    #: Elastic movement of the part beside that with quadratic elements.
    elastic_share: float


def fine_where_it_starts(
    mesh: CanonicalMesh3D, setup: CrackSetup, crack: FlatCrack | None
) -> StartMesh:
    """Small elements at the most stretched places, or along the crack that is there.

    A part that is followed to its breaking load without a crack starts on
    :func:`stressed_places` instead.
    """
    length, size = setup.law.length_scale_mm, setup.longest_edge_mm
    quadratic = mesh.cell_type is CellType3D.TET10
    exact = curved_solution(mesh if quadratic else elevate_to_tet10(mesh), setup)[1]
    longest = math.inf
    for k in range(7):
        linear, number = corner_mesh(mesh)
        body = setup.body(linear)
        u, stored = whole_part(body)
        share = stored / exact
        if k == 6:
            break
        cap = longest
        if share < _ELASTIC_ENOUGH:
            now = longest_edges(linear)[1]
            cap = 0.7 * min(longest, float(np.quantile(now, 0.9)))
        if crack is not None:
            near = _finer_along(crack, size, _AHEAD * length)
        else:
            density = opening_density(body, u)
            if not float(np.max(density)) > 0.0:
                raise ValueError("no load on this part opens a crack")
            for hot in (0.3, 0.5, 0.7, 0.85, 0.95, 1.0):
                near = _finer_near(
                    body.nodes[density >= hot * density.max()], size, _AHEAD * length
                )
                if (
                    _expected_nodes(body.nodes, body.cells, near)
                    < 0.4 * setup.max_nodes
                ):
                    break
        if math.isfinite(cap):
            everywhere = _never_longer(cap, near)
            many = _expected_nodes(body.nodes, body.cells, everywhere)
            if many < 0.6 * setup.max_nodes:
                longest, near = cap, everywhere
            elif math.isfinite(longest):
                near = _never_longer(longest, near)
        finer = refine_tetrahedra(
            mesh,
            near,
            # A mesh with a node on every edge has about eight nodes to a corner.
            max_nodes=setup.max_nodes * (8 if quadratic else 1),
        )
        if finer is mesh:
            break
        mesh = finer
    return StartMesh(linear, number, share)


def _close_to_faces(
    mesh: CanonicalMesh3D, faces: Sequence[str], points: FloatArray, within_mm: float
) -> NDArray[np.bool_]:
    """Which points are within a distance of faces of the part."""
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    triangles = np.asarray(mesh.surface_triangles, dtype=np.int64)
    picked = [i for tag in faces for i in mesh.semantic_face_tags[tag]]
    corners = nodes[triangles[picked][:, :3]]
    longest = np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2).max(axis=1)
    # Points spread over each triangle, close enough to tell the distance from it.
    steps = np.clip(np.ceil(2.0 * longest / within_mm), 1, _MOST_STEPS).astype(np.int64)
    on = []
    for n in np.unique(steps):
        i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        inside = i + j <= n
        shares = np.column_stack((i[inside], j[inside], n - i[inside] - j[inside])) / n
        on.append(np.einsum("qa,tai->tqi", shares, corners[steps == n]).reshape(-1, 3))
    away = cKDTree(np.concatenate(on)).query(points)[0]
    return np.asarray(away <= within_mm)


@dataclass(frozen=True, slots=True, eq=False)
class StressedPlaces:
    """Where a whole part is stressed most for its crack, the most stressed place first."""

    at_mm: FloatArray
    #: Of each place, the average energy that opens a crack, as a share of the first one.
    share_of_most: FloatArray
    #: Stored energy of the whole part (N mm) with quadratic elements.
    elastic_energy_n_mm: float


def stressed_places(mesh: CanonicalMesh3D, setup: CrackSetup) -> StressedPlaces:
    """The places at which the crack of a part without one may start.

    A crack that is smeared over a length feels the energy around it and not at a point. So
    the energy that opens one, of a solve with quadratic elements, is averaged over balls
    with the length scale as their radius. A sharp corner, at which one point has much of
    it and its surroundings little, counts for what it is then. Every place with nearly as
    much as the first one is named too: which of them gives way first is for the solve.
    """
    law = setup.law
    curved = mesh if mesh.cell_type is CellType3D.TET10 else elevate_to_tet10(mesh)
    moved, energy = curved_solution(curved, setup)
    points, volumes, stress = elastic_stress_3d(
        curved, moved, law.youngs_modulus_mpa, law.poisson_ratio
    )
    nu = law.poisson_ratio
    trace = np.trace(stress, axis1=1, axis2=2)[:, None, None]
    strain = ((1.0 + nu) * stress - nu * trace * np.eye(3)) / law.youngs_modulus_mpa
    density = law.opening_energy(strain)
    for faces, within in (
        (setup.intact_faces, setup.kept_within_mm),
        (setup.untrue_edges, law.length_scale_mm),
    ):
        if faces:
            density[_close_to_faces(mesh, faces, points, within)] = 0.0
    largest = float(np.max(density, initial=0.0))
    if not largest > 0.0:
        raise ValueError("no load on this part opens a crack")
    order = np.argsort(-density, kind="stable")[:_MOST_AVERAGED]
    order = order[density[order] >= _WORTH_AVERAGING * largest]
    tree = cKDTree(points)
    averaged = np.empty(len(order))
    for first in range(0, len(order), _BALLS_AT_ONCE):
        balls = tree.query_ball_point(
            points[order[first : first + _BALLS_AT_ONCE]], law.length_scale_mm
        )
        for k, ball in enumerate(balls, first):
            averaged[k] = volumes[ball] @ density[ball] / volumes[ball].sum()
    chosen: list[int] = []
    for k in np.argsort(-averaged, kind="stable"):
        if averaged[k] < _NEARLY_AS_STRESSED * averaged.max():
            break
        away = np.linalg.norm(points[order[chosen]] - points[order[k]], axis=1)
        if np.all(away > _APART * law.length_scale_mm):
            chosen.append(int(k))
        if len(chosen) == _MOST_PLACES:
            break
    return StressedPlaces(
        points[order[chosen]], averaged[chosen] / averaged.max(), energy
    )


def fine_at_places(
    mesh: CanonicalMesh3D, setup: CrackSetup, places: FloatArray
) -> StartMesh:
    """Small elements at the places where the crack is expected, without looking for them.

    ``places``: such as those that a trained operator names. Nothing is solved here. The
    elements elsewhere are as small as :data:`_NODES_AT_PLACES` allows, so that the part
    gives way as it should. See :func:`breaks_elsewhere` for what tells a wrong place.
    """
    many = int(_NODES_AT_PLACES * setup.max_nodes)
    near = _finer_near(
        places, setup.longest_edge_mm, _AHEAD * setup.law.length_scale_mm
    )
    for _ in range(8):
        linear = corner_mesh(mesh)[0]
        nodes = np.asarray(linear.nodes, dtype=np.float64)
        cells = np.asarray(linear.cells, dtype=np.int64)
        low = math.log(setup.longest_edge_mm)
        high = math.log(max(float(longest_edges(linear)[1].max()), math.exp(low)))
        for _ in range(12):
            middle = 0.5 * (low + high)
            wanted = _never_longer(math.exp(middle), near)
            if _expected_nodes(nodes, cells, wanted) > many:
                low = middle
            else:
                high = middle
        finer = refine_tetrahedra(
            mesh,
            _never_longer(math.exp(high), near),
            max_nodes=setup.max_nodes
            * (8 if mesh.cell_type is CellType3D.TET10 else 1),
        )
        if finer is mesh:
            break
        mesh = finer
    return StartMesh(*corner_mesh(mesh), 1.0)


def breaks_elsewhere(
    body: CrackingBody3D, setup: CrackSetup, density: FloatArray, places: FloatArray
) -> bool:
    """The part is stretched more away from the places than at them.

    ``density``: from :func:`opening_density`. The larger elements elsewhere show less than
    there is, so a place that shows up on them is one to look at.
    """
    away = cKDTree(places).query(body.nodes)[0]
    near = away <= 2.0 * _AHEAD * setup.law.length_scale_mm
    return bool(
        np.max(density[~near], initial=0.0) > np.max(density[near], initial=0.0)
    )


def fine_near(
    mesh: CanonicalMesh3D, setup: MeshSetup[BodyT], points: FloatArray
) -> StartMesh:
    """Small elements around points where a crack is known to come, and the rest as it is.

    For a displacement that is quadratic, which needs no smaller elements elsewhere.
    """
    near = _finer_near(
        points, setup.longest_edge_mm, _AHEAD * setup.law.length_scale_mm
    )
    return _refined(mesh, near, setup.max_nodes)


def _refined(mesh: CanonicalMesh3D, wanted: SizeField, max_corners: int) -> StartMesh:
    # A mesh with a node on every edge has about eight nodes to a corner.
    many = max_corners * (8 if mesh.cell_type is CellType3D.TET10 else 1)
    for _ in range(4):
        finer = refine_tetrahedra(mesh, wanted, max_nodes=many)
        if finer is mesh:
            break
        mesh = finer
    return StartMesh(*corner_mesh(mesh), 1.0)


def fine_along_the_crack(
    mesh: CanonicalMesh3D,
    setup: MeshSetup[BodyT],
    crack: FlatCrack,
    *,
    tip_ahead: float = 0.0,
) -> StartMesh:
    """Small elements along a crack that is there, and the rest as it is.

    For a displacement that is quadratic, which needs no smaller elements elsewhere.
    ``tip_ahead``: as in :meth:`FlatCrack.cracked`. What is not broken yet there will be.
    """
    length = setup.law.length_scale_mm
    near = _finer_along(
        crack, setup.longest_edge_mm, _AHEAD * length, tip_ahead * length
    )
    return _refined(mesh, near, setup.max_nodes)


def _where_it_comes(path: EnergyPath3D[BodyT]) -> FloatArray:
    """Points of the damage that grew and has the elements around it made small.

    The inner half of a crack is enough: it takes the elements to where the damage ends on
    both sides, and ahead of it. Where a crack only begins to start, all of it counts.
    """
    nodes, damage = path.body.nodes, path.damage
    grown = (damage - path.damage_at_start >= _COMING) & ~path.body.intact
    inner = grown & (damage >= _INNER)
    if np.any(inner):
        away = np.asarray(cKDTree(nodes[inner]).query(nodes)[0])
        grown &= inner | (away > 2.0 * path.body.law.length_scale_mm)
    return np.asarray(nodes[grown])


def fine_ahead(
    path: EnergyPath3D[BodyT], setup: MeshSetup[BodyT]
) -> tuple[bool, IntArray | None]:
    """Make the elements ahead of the crack small.

    Returns whether they are, and the parents of the nodes that came in.
    """
    length, size = setup.law.length_scale_mm, setup.longest_edge_mm
    coming = _where_it_comes(path)
    if not len(coming):
        return True, None
    tree = cKDTree(coming)

    def too_coarse(mesh: CanonicalMesh3D) -> bool:
        centers, longest = longest_edges(mesh)
        away = np.asarray(tree.query(centers)[0])
        return bool(np.any((away <= _CLEAR_OF * length) & (longest > 1.05 * size)))

    if not too_coarse(path.body.mesh):
        return True, None
    finer, parents = refine_with_parents(
        path.body.mesh,
        _finer_near(coming, size, _AHEAD * length),
        max_nodes=setup.most_nodes,
    )
    if not len(parents):
        return False, None
    path.move_to(setup.body(finer), parents)
    return not too_coarse(finer), parents


__all__ = (
    "ELEMENTS_TO_LENGTH",
    "TIP_AHEAD",
    "TIP_AHEAD_TO_BREAK",
    "ChosenLength",
    "CrackSetup",
    "FlatCrack",
    "MeshSetup",
    "OwnNumbers",
    "StartMesh",
    "StressedPlaces",
    "breaks_elsewhere",
    "choose_length",
    "corner_mesh",
    "cross_section_mm2",
    "curved_solution",
    "fine_ahead",
    "fine_along_the_crack",
    "fine_at_places",
    "fine_near",
    "fine_where_it_starts",
    "opening_density",
    "section_to_break_mm2",
    "stands_on_two",
    "stressed_places",
    "whole_part",
)
