"""Meshes for a crack: small elements where it starts and ahead of it, and only there.

The elements at a crack must be small beside the length over which it is smeared
(:class:`~piginot.stateful.crack_models.CrackLaw`). Nobody knows beforehand where it will
go, so the mesh of a part is made fine at its most stretched places, and then ahead of the
crack while it grows. The nodes that are there keep their places, so the damage and the
displacement are the same fields on the finer mesh.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Final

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
from piginot.fem.interface_stiffness_3d import elastic_operators_3d
from piginot.fem.linear_solvers import (
    DisplacementUnknowns,
    LinearSolverConfig,
    solve_linear_system,
)
from piginot.geometry.level_surface_3d import level_surface, triangle_areas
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
from piginot.stateful.crack_growth_3d import CrackingBody3D, CrackPath3D
from piginot.stateful.crack_models import BrittleMaterial, CrackLaw, CrackModel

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
_FINE_ACROSS: Final = 2.8
#: Share of the section that a crack is through when the part has let go of its load.
_SHARE_TO_FOLLOW: Final = 0.6
#: Damage that counts as the crack coming.
_COMING: Final = 0.08
#: Nodes to a cube with the longest edge asked for.
_NODES_TO_CUBE: Final = 7.5
#: How fast elements get longer away from the crack.
_GROWTH: Final = 0.6
#: Linear elements are too stiff in bending. Away from the crack they are made small
#: enough for the part to have this share of its elastic movement.
_ELASTIC_ENOUGH: Final = 0.95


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

    def cracked(self, nodes: FloatArray, cells: IntArray) -> FloatArray:
        """1 at both ends of every edge that the crack cuts, and 0 elsewhere."""
        ends = cells[:, np.asarray(TET10_EDGE_PAIRS)].reshape(-1, 2)
        height = self.distances(nodes)[0]
        low, high = height[ends[:, 0]], height[ends[:, 1]]
        cut = (low > 0.0) != (high > 0.0)
        ends, low, high = ends[cut], low[cut], high[cut]
        share = (low / (low - high))[:, None]
        where = nodes[ends[:, 0]] + share * (nodes[ends[:, 1]] - nodes[ends[:, 0]])
        inside = self.distances(where)[1] <= 0.0
        out = np.zeros(len(nodes))
        out[ends[inside].reshape(-1)] = 1.0
        return out


# -- the length over which the crack is smeared ---------------------------------------------


def _pieces(ends: IntArray, count: int) -> IntArray:
    """Which connected piece each of ``count`` points is in, for links between them."""
    links = coo_matrix((np.ones(len(ends)), (ends[:, 0], ends[:, 1])), (count, count))
    return np.asarray(connected_components(links, directed=False)[1], dtype=np.int64)


def cross_section_mm2(
    nodes: FloatArray, cells: IntArray, at: FloatArray, normal: FloatArray
) -> tuple[float, NDArray[np.bool_]]:
    """Area of the flat cut through the part at a point, and the elements it goes through.

    Other limbs of the part that the same plane meets are not counted.
    """
    # A little beside the point, where the plane goes through elements and not along them.
    aside = 1.0e-4 * float(np.max(np.ptp(nodes, axis=0)))
    height = (nodes - at) @ normal - aside
    crossed = np.zeros(len(cells), dtype=bool)
    surface = level_surface(cells, height, 0.0)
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
    """Smallest flat cut through a point that parts the loads from the supports."""
    # Directions spread evenly over half a sphere.
    k = np.arange(60) + 0.5
    z = k / 60.0
    turn = math.pi * (1.0 + math.sqrt(5.0)) * k
    across = np.sqrt(1.0 - z * z)
    normals = np.column_stack((across * np.cos(turn), across * np.sin(turn), z))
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
        if not len(np.intersect1d(piece[on_held], piece[on_loaded])):
            parting = area
    # A part held on many sides is parted by no flat cut.
    return parting if math.isfinite(parting) else any_cut


@dataclass(frozen=True, slots=True)
class ChosenLength:
    length_scale_mm: float
    #: The material as it can be followed on a mesh of this size.
    material: BrittleMaterial
    warnings: tuple[str, ...] = ()


def choose_length(
    material: BrittleMaterial,
    section_mm2: float,
    max_nodes: int,
    crack: FlatCrack | None = None,
) -> ChosenLength:
    """Length scale for a crack through ``section_mm2``, and what has to give for it."""
    affordable = math.sqrt(
        _SHARE_TO_FOLLOW
        * section_mm2
        * 2.0
        * _FINE_ACROSS
        * _NODES_TO_CUBE
        * (ELEMENTS_TO_LENGTH / _LONGEST_TO_MEAN) ** 3
        / (0.75 * max_nodes)
    )
    wanted = math.sqrt(section_mm2) / 8.0
    warnings: list[str] = []
    if crack is not None:
        wanted = min(wanted, crack.radius_mm / 3.0)
        if affordable > 0.5 * crack.radius_mm:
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
        if length > math.sqrt(section_mm2) / 3.0:
            warnings.append(
                f"A crack is smeared over {length:.3g} mm here, which is much beside the "
                "part, so the breaking load comes out inexact. "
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
    if crack is None:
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
class CrackSetup:
    """What stays the same while the mesh changes."""

    law: CrackLaw
    supports: Sequence[DirichletBC3D]
    loads: Sequence[TractionBC3D]
    #: No crack comes near these.
    intact_faces: Sequence[str]
    max_nodes: int

    @property
    def longest_edge_mm(self) -> float:
        """Of an element at the crack."""
        return _LONGEST_TO_MEAN * self.law.length_scale_mm / ELEMENTS_TO_LENGTH

    def body(self, mesh: CanonicalMesh3D) -> CrackingBody3D:
        nodes = np.asarray(mesh.nodes, dtype=np.float64)
        intact = None
        if self.intact_faces:
            faces = nodes[list(face_node_indices_3d(mesh, self.intact_faces))]
            intact = cKDTree(faces).query(nodes)[0] <= self.law.length_scale_mm
        return CrackingBody3D(
            mesh,
            self.law,
            dirichlet_bcs=self.supports,
            traction_bcs=self.loads,
            intact=intact,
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


def _energy_of_curved(mesh: CanonicalMesh3D, setup: CrackSetup) -> float:
    """Stored energy of the whole part, solved with the quadratic elements of a mesh."""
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
    return 0.5 * float(load @ u)


def _finer_near(points: FloatArray, size_mm: float, within_mm: float) -> SizeField:
    """Longest edge: ``size_mm`` within a distance of ``points``, and growing from there."""
    tree = cKDTree(points)

    def wanted(centers: FloatArray) -> FloatArray:
        away = np.asarray(tree.query(centers)[0], dtype=np.float64)
        return np.asarray(size_mm + _GROWTH * np.maximum(away - within_mm, 0.0))

    return wanted


def _finer_along(crack: FlatCrack, size_mm: float, within_mm: float) -> SizeField:
    """The same around the front of a crack, and half as fine over the crack itself."""

    def wanted(centers: FloatArray) -> FloatArray:
        height, beyond = crack.distances(centers)
        front = np.maximum(np.hypot(height, beyond) - within_mm, 0.0)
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
    """Small elements at the most stretched places, or along the crack that is there."""
    length, size = setup.law.length_scale_mm, setup.longest_edge_mm
    quadratic = mesh.cell_type is CellType3D.TET10
    exact = _energy_of_curved(mesh if quadratic else elevate_to_tet10(mesh), setup)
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


def fine_ahead(path: CrackPath3D, setup: CrackSetup) -> tuple[bool, IntArray | None]:
    """Make the elements ahead of the crack small.

    Returns whether they are, and the parents of the nodes that came in.
    """
    length, size = setup.law.length_scale_mm, setup.longest_edge_mm
    grown = path.damage - path.damage_at_start
    coming = path.body.nodes[(grown >= _COMING) & ~path.body.intact]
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
        max_nodes=2 * setup.max_nodes,
    )
    if not len(parents):
        return False, None
    path.move_to(setup.body(finer), parents)
    return not too_coarse(finer), parents


__all__ = (
    "ELEMENTS_TO_LENGTH",
    "ChosenLength",
    "CrackSetup",
    "FlatCrack",
    "OwnNumbers",
    "StartMesh",
    "choose_length",
    "corner_mesh",
    "cross_section_mm2",
    "fine_ahead",
    "fine_where_it_starts",
    "opening_density",
    "section_to_break_mm2",
    "whole_part",
)
