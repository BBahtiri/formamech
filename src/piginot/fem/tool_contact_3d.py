"""A rigid tool pressed into a deformable part, with the contact pressure as a field.

:mod:`piginot.fem.diff_contact_3d` lets nodes touch the tool. A tool that is small beside
the elements can then sit between nodes and meet nothing. Here the gap is integrated over
the facets, so any part of the surface can touch.

The pressure is that of a stiff spring against penetration. Its stiffness goes with that
of the element behind the facet, so what is left of the penetration shrinks with the mesh.
Driving it to zero instead would be wrong: a facet can not take the tool's shape, and one
that is forced to touch at all of its points is far too stiff.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]

from piginot.fem.diff_contact_3d import RigidSdfIndenter3D, SdfPrimitiveKind
from piginot.fem.surface_distance_3d import FacetedSurface
from piginot.fem.surface_facets_3d import SurfaceFacets3D
from piginot.geometry.mesh3d import CanonicalMesh3D

FloatArray = NDArray[np.float64]


#: Contact spring over the stiffness of the element behind it.
SPRING_OVER_ELEMENT = 4.0
#: A ball rests on an edge where it leans more than 20 degrees from the facet it touches.
#: Next to the facets of a round face it leans less.
COS_OF_EDGE = math.cos(math.radians(20.0))
MISSES = "the tool passes the part without touching it: aim it at a point of the face"


class ToolMissesPartError(ValueError):
    """The tool passes the part without touching it."""


class ToolShape(StrEnum):
    BALL = "ball"
    ROLLER = "roller"
    ROUND_PUNCH = "round_punch"
    BLOCK = "block"
    PLATE = "plate"


@dataclass(frozen=True, slots=True)
class RigidTool3D:
    """A rigid tool that moves along a straight line onto a point of the part."""

    shape: ToolShape
    aim_mm: tuple[float, float, float]
    direction: tuple[float, float, float]
    #: Ball, roller and round punch.
    radius_mm: float = 5.0
    #: Block: width and depth of its flat end.
    size_mm: tuple[float, float] = (10.0, 10.0)
    #: Rounding of the edges of a punch or block. A sharp edge has no finite pressure.
    edge_radius_mm: float = 0.5
    #: Direction of the roller's axis, or of the block's width. ``None``: the coordinate
    #: axis that is the most square to the direction of travel.
    along: tuple[float, float, float] | None = None

    def __post_init__(self) -> None:
        for name in ("aim_mm", "direction", "size_mm"):
            if not all(math.isfinite(v) for v in getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        if not float(np.linalg.norm(self.direction)) > 0.0:
            raise ValueError("direction must not be zero")
        if not (math.isfinite(self.radius_mm) and self.radius_mm > 0.0):
            raise ValueError("radius_mm must be finite and positive")
        if not all(v > 0.0 for v in self.size_mm):
            raise ValueError("size_mm must be positive")
        if not (math.isfinite(self.edge_radius_mm) and self.edge_radius_mm > 0.0):
            raise ValueError("edge_radius_mm must be finite and positive")
        if self.shape is ToolShape.ROUND_PUNCH and not (
            self.edge_radius_mm < self.radius_mm
        ):
            raise ValueError("edge_radius_mm must be smaller than radius_mm")
        if self.shape is ToolShape.BLOCK and not (
            2.0 * self.edge_radius_mm < min(self.size_mm)
        ):
            raise ValueError("edge_radius_mm must be less than half the block's size")

    @property
    def unit_direction(self) -> FloatArray:
        d = np.asarray(self.direction, dtype=np.float64)
        return np.asarray(d / np.linalg.norm(d), dtype=np.float64)


@dataclass(frozen=True, slots=True, eq=False)
class ToolForces:
    """What the tool does to the part at one state."""

    force: FloatArray  # (3 N,) on the part
    stiffness: csr_matrix  # -d(force)/du
    pressure: FloatArray  # (F, Q) MPa, on the undeformed area
    press_force_n: float  # along the direction of travel
    total_force_n: FloatArray  # (3,)
    #: What the contact springs hold: the potential of the contact forces.
    energy_n_mm: float


def _frame(tool: RigidTool3D) -> FloatArray:
    """Rotation from the tool's axes to the part's. The tool travels along its own -z."""
    z = -tool.unit_direction
    if tool.along is None:
        side: FloatArray = np.zeros(3, dtype=np.float64)
        side[int(np.argmin(np.abs(z)))] = 1.0
    else:
        side = np.asarray(tool.along, dtype=np.float64)
    x = side - (side @ z) * z
    length = float(np.linalg.norm(x))
    if not length > 1.0e-6 * max(float(np.linalg.norm(side)), 1.0e-300):
        raise ValueError("the tool's axis must not point along its travel")
    x = x / length
    return np.stack((x, np.cross(z, x), z), axis=1)


class ToolContact3D:
    """The contact between a rigid tool and the faces of a part."""

    def __init__(
        self,
        mesh: CanonicalMesh3D,
        tool: RigidTool3D,
        face_tags: Sequence[str],
        *,
        stiffness_mpa: float,
    ) -> None:
        self.tool = tool
        self.facets = SurfaceFacets3D.on_faces(mesh, face_tags)
        nodes = np.asarray(mesh.nodes, dtype=np.float64)
        self._nodes = nodes
        self.area = self.facets.area_weights(nodes)
        #: Diagonal of the box around the part.
        extent = float(np.linalg.norm(np.ptp(nodes, axis=0)))
        self.extent_mm = extent
        frame = _frame(tool)
        kind, radius, half, rounding = {
            ToolShape.BALL: (SdfPrimitiveKind.SPHERE, tool.radius_mm, 1.0, 1.0),
            ToolShape.ROLLER: (
                SdfPrimitiveKind.CYLINDER_PIN,
                tool.radius_mm,
                2.0 * extent,
                0.5 * tool.radius_mm,
            ),
            ToolShape.ROUND_PUNCH: (
                SdfPrimitiveKind.FLAT_PUNCH,
                tool.radius_mm,
                extent,
                tool.edge_radius_mm,
            ),
            ToolShape.BLOCK: (SdfPrimitiveKind.BOX, 1.0, extent, tool.edge_radius_mm),
            ToolShape.PLATE: (SdfPrimitiveKind.BOX, 1.0, extent, 0.01 * extent),
        }[tool.shape]
        half_extents = (half, half, half)
        if tool.shape is ToolShape.ROLLER:
            # The primitive's axis is z: turn it so that it lies across the travel.
            frame = np.stack((frame[:, 1], frame[:, 2], frame[:, 0]), axis=1)
        elif tool.shape is ToolShape.BLOCK:
            half_extents = (0.5 * tool.size_mm[0], 0.5 * tool.size_mm[1], half)
        elif tool.shape is ToolShape.PLATE:
            half_extents = (2.0 * extent, 2.0 * extent, half)
        self._frame = frame
        self._shape = RigidSdfIndenter3D(
            name=tool.shape.value,
            kind=kind,
            contact_face_tags=tuple(face_tags),
            center_mm=(0.0, 0.0, 0.0),
            radius_mm=radius,
            half_extents_mm=half_extents,
            corner_rounding_mm=rounding,
        )
        #: A ball meets an edge of the part first, and not a face.
        self.on_edge = False
        self.start_mm = (
            self._first_touch_of_ball()
            if tool.shape is ToolShape.BALL
            else self._first_touch()
        )
        #: Pressure per depth of penetration, of each facet.
        self.spring_mpa_per_mm = np.asarray(
            SPRING_OVER_ELEMENT
            * stiffness_mpa
            / np.sqrt(2.0 * np.sum(self.area, axis=1)),
            dtype=np.float64,
        )

    def clearance_mm(self, points: FloatArray, travel_mm: float) -> FloatArray:
        """Distance of points ``(n, 3)`` from the tool, negative inside it."""
        import torch

        local = (points - self._center(travel_mm)) @ self._frame
        with torch.no_grad():
            phi = self._shape.sdf_torch(torch.from_numpy(local))
        return np.asarray(phi.numpy(), dtype=np.float64)

    @property
    def length_along_axis_mm(self) -> float:
        """Length of the part along the axis of a roller."""
        return float(np.ptp(self._nodes @ self._frame[:, 2]))

    def beside_contact_mm(
        self, points: FloatArray, depth_mm: float, half_width_mm: float
    ) -> FloatArray:
        """Distance of points ``(n, 3)`` from where the tool presses, 0 within it.

        A curved tool stays close to a face far beyond its contact, so its own distance
        would not do there.
        """
        if self.on_edge or self.tool.shape not in (ToolShape.BALL, ToolShape.ROLLER):
            return np.maximum(self.clearance_mm(points, 2.0 * depth_mm), 0.0)
        away = points - self._touch
        if self.tool.shape is ToolShape.ROLLER:
            axis = self._frame[:, 2]
            away = away - np.outer(away @ axis, axis)
        distance = np.linalg.norm(away, axis=1) - half_width_mm
        return np.asarray(np.maximum(distance, 0.0), dtype=np.float64)

    def elements_across(self, made: ToolForces) -> float:
        """Width of the contact, at its narrowest, in elements."""
        return width_in_elements(
            self.facets.interpolate(self._nodes), self.area, made.pressure > 0.0
        )

    def _center(self, travel_mm: float) -> FloatArray:
        return np.asarray(
            self.start_mm + travel_mm * self.tool.unit_direction, dtype=np.float64
        )

    def _first_touch_of_ball(self) -> FloatArray:
        """:meth:`_first_touch` from the exact distance to the surface.

        A small ball could pass between the nodes of large elements.
        """
        surface = FacetedSurface(self.facets.nodes)
        way, radius = self.tool.unit_direction, self.tool.radius_mm
        close = 1.0e-7 * self.extent_mm
        reach = 3.0 * self.extent_mm + radius
        aim = np.asarray(self.tool.aim_mm, dtype=np.float64)
        travelled = 0.0
        for _ in range(2000):
            clear = surface.far_from(self._nodes, aim + (travelled - reach) * way)
            if clear <= radius + close:
                break
            travelled += clear - radius
            if travelled > 2.0 * reach:
                raise ToolMissesPartError(MISSES)
        center = aim + (travelled - reach) * way
        # On to the curved facet, or back from it.
        for _ in range(20):
            near = surface.distance(self._nodes, center[None], way[None])
            if len(near.points) == 0:
                raise ToolMissesPartError(MISSES)
            normal, clear = near.normal[0], float(near.distance_mm[0]) - radius
            if abs(clear) <= close:
                break
            center = center + clear / max(-float(way @ normal), 0.1) * way
        corners = self._nodes[self.facets.nodes[near.facets[0], :3]]
        square = np.cross(corners[1] - corners[0], corners[2] - corners[0])
        leaning = float(normal @ square) / float(np.linalg.norm(square))
        self.on_edge = leaning < COS_OF_EDGE
        self._touch = center - radius * normal
        return np.asarray(center, dtype=np.float64)

    def _first_touch(self) -> FloatArray:
        """Where the tool's centre is when it first touches the undeformed part."""
        points = np.concatenate(
            (
                self._nodes[np.unique(self.facets.nodes)],
                self.facets.interpolate(self._nodes).reshape(-1, 3),
            )
        )
        reach = 2.0 * self.extent_mm + 2.0 * max(
            self.tool.radius_mm, *self.tool.size_mm, self.extent_mm
        )
        aim = np.asarray(self.tool.aim_mm, dtype=np.float64)
        self.start_mm = aim - reach * self.tool.unit_direction
        travelled = 0.0
        # No point is nearer than the distance, so moving on by it never enters the part.
        for _ in range(2000):
            clear = float(np.min(self.clearance_mm(points, travelled)))
            if clear <= 1.0e-7 * self.extent_mm:
                center = self._center(travelled)
                self._touch = center + self.tool.radius_mm * self.tool.unit_direction
                return center
            travelled += clear
            if travelled > 2.0 * reach:
                break
        raise ToolMissesPartError(MISSES)

    def forces(self, u_vec: FloatArray, travel_mm: float) -> ToolForces:
        """Contact forces with the tool ``travel_mm`` past first touch."""
        facets = self.facets
        points = facets.interpolate(self._nodes + u_vec.reshape(-1, 3))
        gap = self.clearance_mm(points.reshape(-1, 3), travel_mm).reshape(
            self.area.shape
        )
        spring = self.spring_mpa_per_mm[:, None]
        pressure = np.maximum(-spring * gap, 0.0)
        touching = pressure > 0.0
        which = np.nonzero(np.any(touching, axis=1))[0]
        if which.size == 0:
            return ToolForces(
                force=np.zeros(u_vec.size, dtype=np.float64),
                stiffness=csr_matrix((u_vec.size, u_vec.size), dtype=np.float64),
                pressure=pressure,
                press_force_n=0.0,
                total_force_n=np.zeros(3, dtype=np.float64),
                energy_n_mm=0.0,
            )
        near = points[which]
        local = (near.reshape(-1, 3) - self._center(travel_mm)) @ self._frame
        _, grad, hess = self._shape.evaluate_sdf_and_derivatives_batch(local)
        normal = (grad @ self._frame.T).reshape(near.shape)
        curved = np.einsum(
            "ia,nab,jb->nij", self._frame, hess, self._frame, optimize=True
        ).reshape(*near.shape, 3)
        push = self.area[which] * pressure[which]
        force = facets.add_forces(
            np.einsum("fq,fqi,qa->fai", push, normal, facets.shape, optimize=True),
            which.astype(np.int64),
        )
        # The exact second derivative of the energy of the springs.
        local_k = np.where(touching[which], spring[which] * self.area[which], 0.0)
        blocks = np.einsum(
            "fqij,qa,qb->fabij",
            local_k[..., None, None] * normal[..., :, None] * normal[..., None, :]
            - push[..., None, None] * curved,
            facets.shape,
            facets.shape,
            optimize=True,
        )
        total = np.einsum("fq,fqi->i", push, normal)
        return ToolForces(
            force=force,
            stiffness=facets.add_stiffness(blocks, which.astype(np.int64)),
            pressure=pressure,
            press_force_n=float(total @ self.tool.unit_direction),
            total_force_n=np.asarray(total, dtype=np.float64),
            energy_n_mm=0.5 * float(np.sum(push * pressure[which] / spring[which])),
        )

    def touching_area_mm2(self, forces: ToolForces) -> float:
        return float(np.sum(self.area[forces.pressure > 0.0]))

    def nodal_pressure_mpa(self, forces: ToolForces) -> FloatArray:
        """Contact pressure on every node of the mesh, averaged over the facets there."""
        return pressure_on_nodes(
            self.facets, self.area, forces.pressure, len(self._nodes)
        )


def pressure_on_nodes(
    facets: SurfaceFacets3D, area: FloatArray, pressure: FloatArray, n_nodes: int
) -> FloatArray:
    """Pressure at the integration points, averaged over the facets around each node."""
    nodes = facets.nodes
    # Weights of the corners only: those of a TET10 facet's own shape functions add up to
    # nothing at its corners.
    xi, eta = facets.points[:, 0], facets.points[:, 1]
    hat = np.stack((1.0 - xi - eta, xi, eta), axis=1)
    corners = nodes[:, :3].reshape(-1)
    load = np.einsum("fq,qc->fc", area * pressure, hat).reshape(-1)
    share = np.einsum("fq,qc->fc", area, hat).reshape(-1)
    out = np.bincount(corners, weights=load, minlength=n_nodes)
    around = np.bincount(corners, weights=share, minlength=n_nodes)
    out = np.divide(out, around, out=np.zeros(n_nodes), where=around > 0.0)
    if facets.is_p2:
        for k, (i, j) in enumerate(((0, 1), (1, 2), (2, 0))):
            out[nodes[:, 3 + k]] = 0.5 * (out[nodes[:, i]] + out[nodes[:, j]])
    return np.asarray(out, dtype=np.float64)


def width_in_elements(
    points: FloatArray, area: FloatArray, pressed: NDArray[np.bool_]
) -> float:
    """Width of a contact at its narrowest, in elements.

    ``points`` ``(F, Q, 3)`` are the integration points of the surface, ``area`` what each
    stands for, and ``pressed`` says which of them touch.
    """
    if not np.any(pressed):
        return 0.0
    spread = np.cov(points[pressed].T, aweights=area[pressed], bias=True)
    # The least spread is across the surface. An even strip is sqrt(12) times as wide as
    # its standard deviation.
    width = math.sqrt(12.0 * float(np.linalg.eigvalsh(spread)[1]))
    facets = np.sum(area, axis=1)[np.any(pressed, axis=1)]
    return width / math.sqrt(2.0 * float(np.mean(facets)))


__all__ = (
    "RigidTool3D",
    "ToolContact3D",
    "ToolForces",
    "ToolMissesPartError",
    "ToolShape",
    "pressure_on_nodes",
    "width_in_elements",
)
