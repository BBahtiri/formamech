"""The time before a crack is large enough to be followed through the mesh of a part.

Most of the load cycles that a part takes go by before that: until a crack starts at its most
stressed place, and while that crack is small. Both follow from the stress in the whole part.

* :meth:`WholeStress.most_stressed` finds the place and the direction that pulls there. How
  many cycles it takes is for the S-N curve of the material to say, as in
  :func:`~piginot.stateful.fatigue_fracture.evaluate_fatigue_life`.
* :class:`SmallCrack` is a round and flat crack that is small beside the part. Its stress
  intensity comes from the stress that the whole part has over the area of the crack, with
  the exact solution for a round crack inside a body, what a free surface adds to it, and
  what is left of the section to take the load.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Final

import numpy as np
from numpy.typing import NDArray

from piginot.fem.backend_3d import _tet_shape_grads_ref
from piginot.geometry.mesh3d import CanonicalMesh3D, elevate_to_tet10
from piginot.geometry.point_location_3d import TetMeshInterpolator
from piginot.stateful.crack_mesh_3d import (
    CrackSetup,
    FlatCrack,
    cross_section_mm2,
    curved_solution,
)

FloatArray = NDArray[np.float64]

#: By how much the free surface raises the mean stress intensity of a round crack, by the
#: share of the disc that is inside the part: a corner, a face, none. The means over the front
#: of the formulas of Newman and Raju (NASA TM-85793, 1984) for a crack as deep as wide.
_INSIDE: Final = (0.25, 0.5, 1.0)
_RAISED: Final = (1.08, 1.065, 1.0)
#: Of the points on the disc: rings, and points on a ring.
_RINGS: Final = 10
_ON_A_RING: Final = 36
#: And in a square around the disc for its area.
_ON_A_SIDE: Final = 100
#: The shape stays that of a small crack while the share of its disc inside the part does
#: not change by more than this: once the front meets another face, the points that need the
#: most are gone from it.
_SAME_SHAPE: Final = 0.01


@dataclass(frozen=True, slots=True)
class HotSpot:
    """The place where the part is pulled the hardest."""

    at_mm: tuple[float, float, float]
    #: Direction of the pull, so that a crack lies across it.
    normal: tuple[float, float, float]
    #: At the loads of the part.
    stress_mpa: float
    #: How far the elements that meet there differ in it, over it. Much more than a tenth
    #: means a peak that the mesh does not resolve, as at a sharp inner corner.
    jump: float


@dataclass(frozen=True, slots=True, eq=False)
class WholeStress:
    """Stress (MPa) at the nodes of a part without a crack, at its loads."""

    mesh: CanonicalMesh3D
    stress: FloatArray  # (n, 3, 3)
    #: Of every element at its corners.
    of_cells: FloatArray  # (e, 4, 3, 3)
    #: No crack starts there.
    intact: NDArray[np.bool_]
    find: TetMeshInterpolator

    @classmethod
    def of(cls, mesh: CanonicalMesh3D, setup: CrackSetup) -> WholeStress:
        """``mesh``: of TET4, small enough elements where the stress matters.

        It is solved with quadratic elements on the same corners.
        """
        curved = elevate_to_tet10(mesh)
        u, _ = curved_solution(curved, setup)
        law = setup.law
        return cls.from_displacement(
            mesh,
            curved,
            u,
            law.youngs_modulus_mpa,
            law.poisson_ratio,
            setup.body(mesh).intact,
        )

    @classmethod
    def from_displacement(
        cls,
        mesh: CanonicalMesh3D,
        curved: CanonicalMesh3D,
        u: FloatArray,
        youngs_modulus_mpa: float,
        poisson_ratio: float,
        intact: NDArray[np.bool_] | None = None,
    ) -> WholeStress:
        """Of a part that is solved already.

        ``u`` at the nodes of ``curved``, and ``mesh`` the TET4 mesh of its corners, with
        the elements in the same order.
        """
        nodes = np.asarray(curved.nodes, dtype=np.float64)
        cells = np.asarray(curved.cells, dtype=np.int64)
        n = len(mesh.nodes)
        corners = np.asarray(mesh.cells, dtype=np.int64)
        at_corners = np.asarray(((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)), float)
        slopes = _tet_shape_grads_ref(curved.cell_type, at_corners)
        jacobian = np.einsum("qai,eaj->eqij", slopes, nodes[cells])
        moved = np.einsum("qai,eaj->eqij", slopes, u[cells])
        gradient = np.linalg.solve(jacobian, moved)
        strain = 0.5 * (gradient + np.swapaxes(gradient, 2, 3))
        nu = poisson_ratio
        shear = youngs_modulus_mpa / (2.0 * (1.0 + nu))
        lame = 2.0 * shear * nu / (1.0 - 2.0 * nu)
        volume_change = np.trace(strain, axis1=2, axis2=3)
        stress = 2.0 * shear * strain + lame * volume_change[..., None, None] * np.eye(
            3
        )
        volumes = np.abs(np.linalg.det(jacobian[:, 0])) / 6.0
        total, weight = np.zeros((n, 3, 3)), np.zeros(n)
        for k in range(4):
            np.add.at(total, corners[:, k], volumes[:, None, None] * stress[:, k])
            np.add.at(weight, corners[:, k], volumes)
        return cls(
            mesh,
            total / weight[:, None, None],
            stress,
            np.zeros(n, dtype=bool) if intact is None else intact,
            TetMeshInterpolator(mesh),
        )

    @property
    def highest_where_intact_mpa(self) -> float:
        """Largest principal stress where no crack may start. 0 without such a place."""
        if not np.any(self.intact):
            return 0.0
        return float(np.max(np.linalg.eigvalsh(self.stress[self.intact])[:, -1]))

    def most_stressed(self, among: NDArray[np.bool_] | None = None) -> HotSpot:
        """Where the largest principal stress is highest, at all nodes or ``among`` some."""
        pulls, ways = np.linalg.eigh(self.stress)
        out = self.intact if among is None else self.intact | ~among
        largest = np.where(out, -math.inf, pulls[:, -1])
        node = int(np.argmax(largest))
        if not largest[node] > 0.0:
            raise ValueError("no load on this part opens a crack")
        x, y, z = self.mesh.nodes[node]
        way = ways[node, :, -1]
        corners = np.asarray(self.mesh.cells, dtype=np.int64)
        there = np.einsum("i,nij,j->n", way, self.of_cells[corners == node], way)
        return HotSpot(
            (float(x), float(y), float(z)),
            (float(way[0]), float(way[1]), float(way[2])),
            float(largest[node]),
            float(np.ptp(there) / largest[node]),
        )

    def area_mm2(self, crack: FlatCrack) -> float:
        """Area of the disc of a crack that is in the part."""
        one, other = _in_its_plane(crack)
        side = (np.arange(_ON_A_SIDE) + 0.5) / _ON_A_SIDE * 2.0 - 1.0
        x, y = np.meshgrid(side, side)
        on = np.hypot(x, y) <= 1.0
        points = np.asarray(crack.center_mm) + crack.radius_mm * (
            np.outer(x[on], one) + np.outer(y[on], other)
        )
        share = float(np.mean(self.find.locate(points)[0] >= 0))
        return share * math.pi * crack.radius_mm**2

    def across(self, crack: FlatCrack) -> tuple[float, float]:
        """The even stress that would do as much to a round crack, and its share inside.

        The stress intensity at a point of the front of a round crack is a mean of the
        stress that opens it, in which what is near to that point counts more (Galin). On
        every ring of the crack the weight is the kernel of Poisson. This is for the point of
        the front with the highest one. The share is that of the disc inside the part.
        """
        normal = crack.unit_normal
        one, other = _in_its_plane(crack)
        # r = a sin(t), so that the weight of the rings has no peak at the front.
        x, weight = np.polynomial.legendre.leggauss(_RINGS)
        t, w = 0.25 * math.pi * (x + 1.0), 0.25 * math.pi * weight
        turn = 2.0 * math.pi * (np.arange(_ON_A_RING) + 0.5) / _ON_A_RING
        ring = np.outer(np.cos(turn), one) + np.outer(np.sin(turn), other)
        # The last ring is the front itself.
        out = np.append(np.sin(t), 1.0)
        points = np.asarray(crack.center_mm) + crack.radius_mm * (
            out[:, None, None] * ring[None]
        )
        cell, shares = self.find.locate(points.reshape(-1, 3))
        inside = cell >= 0
        in_part = inside.reshape(-1, _ON_A_RING).astype(np.float64)
        share = float(w * np.sin(t) * np.cos(t) @ np.mean(in_part[:-1], axis=1)) * 2.0
        if not share > 0.0:
            return 0.0, 0.0
        stress = self.find.interpolate(self.stress, cell[inside], shares[inside])
        opens = np.zeros(in_part.size)
        opens[inside] = np.einsum("i,nij,j->n", normal, stress, normal)
        # The kernel takes the n-th wave around a ring down by (r / a)^n.
        waves = np.arange(_ON_A_RING // 2 + 1)
        smooth = (w * np.sin(t))[:, None] * np.sin(t)[:, None] ** waves
        at_front = [
            np.fft.irfft(
                np.sum(smooth * np.fft.rfft(of_ring[:-1], axis=1), axis=0), _ON_A_RING
            )
            for of_ring in (opens.reshape(in_part.shape), in_part)
        ]
        # A front that has left the part has no point to look at.
        there = in_part[-1] > 0.0 if np.any(in_part[-1]) else at_front[1] > 0.0
        return float(np.max(at_front[0][there] / at_front[1][there])), share


def _in_its_plane(crack: FlatCrack) -> tuple[FloatArray, FloatArray]:
    """Two directions of length 1 along a crack."""
    normal = crack.unit_normal
    one = np.cross(normal, np.eye(3)[int(np.argmin(np.abs(normal)))])
    one = np.asarray(one / np.linalg.norm(one), dtype=np.float64)
    return one, np.cross(normal, one)


@dataclass(frozen=True, slots=True, eq=False)
class SmallCrack:
    """A round and flat crack that grows and stays round and flat."""

    whole: WholeStress
    crack: FlatCrack
    #: Area of the section of the part that it lies in.
    section_mm2: float

    @classmethod
    def of(cls, whole: WholeStress, crack: FlatCrack) -> SmallCrack:
        section, _ = cross_section_mm2(
            np.asarray(whole.mesh.nodes, dtype=np.float64),
            np.asarray(whole.mesh.cells, dtype=np.int64),
            np.asarray(crack.center_mm, dtype=np.float64),
            crack.unit_normal,
        )
        return cls(whole, crack, section)

    def at(self, radius_mm: float) -> tuple[float, float]:
        """Its stress intensity (MPa sqrt(m)) at the loads of the part, and its area.

        What the crack takes from its section raises the stress in the rest. That comes to
        what the formulas of Newman and Raju give at the surface, in a pull and in bending,
        within some per cent until the crack is almost as wide as the part.
        """
        stress, inside = self.whole.across(replace(self.crack, radius_mm=radius_mm))
        raised = float(np.interp(inside, _INSIDE, _RAISED))
        area = inside * math.pi * radius_mm**2
        if area >= self.section_mm2:
            return math.inf, area
        raised /= 1.0 - area / self.section_mm2
        intensity = 2.0 * stress * math.sqrt(radius_mm / math.pi / 1000.0) * raised
        return max(intensity, 0.0), area

    def stays_small_until(self, most_mm: float) -> float:
        """The largest radius up to ``most_mm`` at which it has the shape it starts with."""
        first = self.crack.radius_mm
        shape = self.whole.across(self.crack)[1]
        if not shape > 0.0:
            raise ValueError("the crack given does not cut the part")
        largest = first
        for radius in np.geomspace(first, most_mm, 14)[1:] if most_mm > first else ():
            now = self.whole.across(replace(self.crack, radius_mm=float(radius)))[1]
            if abs(now - shape) > _SAME_SHAPE * shape:
                break
            largest = float(radius)
        return largest


__all__ = ("HotSpot", "SmallCrack", "WholeStress")
