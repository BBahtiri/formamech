"""The damage of a crack that is smeared over a mesh, and what it costs.

:class:`DamagedMesh3D` holds the half of a phase-field solve that is the same for every
material: the energy that a crack takes, and the damage that is in balance with what opens
it. :mod:`~piginot.stateful.crack_growth_3d` adds a part that is stiff and brittle,
:mod:`~piginot.stateful.crack_tearing_3d` one of rubber, and
:mod:`~piginot.stateful.crack_yielding_3d` one of metal that yields first.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final, Protocol

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix, diags  # type: ignore[import-untyped]
from scipy.sparse.linalg import cg, splu  # type: ignore[import-untyped]

from piginot.fem.backend_3d import (
    DirichletBC3D,
    TractionBC3D,
    assemble_surface_tractions_3d,
    face_node_indices_3d,
)
from piginot.geometry.mesh3d import CanonicalMesh3D, CellType3D
from piginot.stateful.crack_models import CrackLaw

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

#: Damage equations up to this size are factorised, larger ones solved by iteration.
_DIRECT_DAMAGE: Final = 3_000
_DAMAGE_NEWTON: Final = 200


class Wear(Protocol):
    """What load cycles take of the toughness (:mod:`~piginot.stateful.crack_fatigue`)."""

    def left(self, cycles: float) -> tuple[FloatArray, FloatArray]:
        """Share of the toughness at each node after ``cycles`` more, and its slope."""
        ...


@dataclass(frozen=True, slots=True)
class DamageStep:
    """The damage that belongs to a displacement."""

    damage: FloatArray
    #: Square of the load factor.
    drive: float
    converged: bool
    #: Load cycles that it took to get there.
    cycles: float = 0.0


@dataclass(frozen=True, slots=True, eq=False)
class BodyState:
    """What there is to see of a part at one load."""

    #: Of every node.
    displacement_mm: FloatArray
    #: Of every element.
    von_mises_mpa: FloatArray
    #: Energy density that opens a crack, at every node.
    opening_mpa: FloatArray
    min_det_f: float
    #: More fields at the nodes, by their names.
    fields: Mapping[str, FloatArray] = field(default_factory=dict)


def held_and_moved(
    mesh: CanonicalMesh3D, supports: Sequence[DirichletBC3D]
) -> tuple[NDArray[np.bool_], FloatArray]:
    """The components of the nodes that are held, and how far they are moved (mm)."""
    held = np.zeros(3 * len(mesh.nodes), dtype=bool)
    moved = np.zeros(3 * len(mesh.nodes))
    for bc in supports:
        at = np.asarray(face_node_indices_3d(mesh, bc.face_tags), dtype=np.int64)
        for axis, value in zip(bc.components, bc.values_mm, strict=True):
            dofs = 3 * at + "xyz".index(axis)
            held[dofs] = True
            moved[dofs] = value
    return held, moved


def load_on(
    mesh: CanonicalMesh3D, loads: Sequence[TractionBC3D]
) -> tuple[FloatArray, float]:
    """The forces on the nodes (N), and what they add up to, each load by itself."""
    each = [np.asarray(assemble_surface_tractions_3d(mesh, (bc,))) for bc in loads]
    whole = np.zeros(3 * len(mesh.nodes))
    for forces in each:
        whole += forces.reshape(-1)
    return whole, sum(float(np.linalg.norm(f.sum(axis=0))) for f in each)


class DamagedMesh3D:
    """A TET4 mesh with a damage at its nodes."""

    #: Load at ``f = 1``: what the forces add up to, each by itself.
    unit_load_n: float

    def __init__(
        self,
        mesh: CanonicalMesh3D,
        law: CrackLaw,
        intact: NDArray[np.bool_] | None = None,
    ) -> None:
        """``intact``: nodes at which no crack can be."""
        if mesh.cell_type is not CellType3D.TET4:
            raise ValueError("a crack is followed on TET4 meshes only")
        self.mesh = mesh
        self.law = law
        self.nodes = np.asarray(mesh.nodes, dtype=np.float64)
        self.cells = np.asarray(mesh.cells, dtype=np.int64)
        n = len(self.nodes)
        corners = self.nodes[self.cells]
        edges = corners[:, 1:] - corners[:, :1]
        determinant = np.linalg.det(edges)
        if not np.all(determinant > 0.0):
            raise ValueError("the mesh has flat or inverted elements")
        self.volumes = determinant / 6.0
        grads = np.empty((len(self.cells), 4, 3))
        grads[:, 1:] = np.linalg.inv(edges).swapaxes(1, 2)
        grads[:, 0] = -grads[:, 1:].sum(axis=1)
        self._grads = grads
        self.intact = np.zeros(n, dtype=bool) if intact is None else intact.copy()
        self._spread_by_element()
        #: Share of the toughness that is left at each node.
        self.toughness_left: FloatArray = np.ones(n)
        self._spread: csr_matrix = self._spread_with(self.toughness_left)
        self._spread_left = self._spread
        #: ``Gc / (c_w l)`` times the volume of every node (N mm).
        self.node_energy = law.surface_density * self.at_nodes(self.volumes)

    def _spread_by_element(self) -> None:
        """What each element adds to the matrix of what a gradient of the damage costs."""
        law, n = self.law, len(self.nodes)
        bending = (2.0 * law.surface_density * law.length_scale_mm**2 * self.volumes)[
            :, None, None
        ] * np.matmul(self._grads, self._grads.swapaxes(1, 2))
        rows = np.repeat(self.cells, 4, axis=1).reshape(-1)
        columns = np.tile(self.cells, (1, 4)).reshape(-1)
        places, where = np.unique(rows * n + columns, return_inverse=True)
        starts = np.searchsorted(places, np.arange(n + 1) * n)
        self._spread_pattern = (places % n, starts)
        self._spread_parts: csr_matrix = csr_matrix(
            (
                bending.reshape(-1),
                (where.reshape(-1), np.repeat(np.arange(len(self.cells)), 16)),
            ),
            shape=(len(places), len(self.cells)),
        )

    def _spread_with(self, left: FloatArray) -> csr_matrix:
        """That matrix for this share of the toughness at each node."""
        n = len(self.nodes)
        data = self._spread_parts @ left[self.cells].mean(axis=1)
        return csr_matrix((data, *self._spread_pattern), shape=(n, n))

    def weaken(self, left: FloatArray) -> None:
        """Leave the material this share of its toughness at each node."""
        self.toughness_left = left
        self._spread_left = self._spread_with(left)

    def at_nodes(self, of_elements: FloatArray) -> FloatArray:
        """A quarter of what each element has, at each of its corners."""
        return np.asarray(
            np.bincount(
                self.cells.reshape(-1),
                np.repeat(0.25 * of_elements, 4),
                len(self.nodes),
            )
        )

    def surface_slope(self, damage: FloatArray) -> FloatArray:
        """Derivative of :meth:`crack_energy`."""
        return np.asarray(
            self.toughness_left * self.node_energy * self.law.surface(damage)[1]
            + self._spread_left @ damage
        )

    def crack_energy(self, damage: FloatArray) -> float:
        """``S``: energy (N mm) that this crack takes with the toughness that is left."""
        return float(
            0.5 * damage @ (self._spread_left @ damage)
            + (self.toughness_left * self.node_energy) @ self.law.surface(damage)[0]
        )

    def crack_size(self, damage: FloatArray) -> float:
        """What the crack would take of the whole toughness (N mm).

        It measures how far a crack is, also where the toughness has been worn.
        """
        return float(
            0.5 * damage @ (self._spread @ damage)
            + self.node_energy @ self.law.surface(damage)[0]
        )

    def damage_change(self, before: FloatArray, after: FloatArray) -> float:
        """Largest change of the damage at a node, or of the stiffness it leaves there.

        A cohesive crack takes much of the stiffness while its damage is still small.
        """
        left = self.law.degradation(after)[0] - self.law.degradation(before)[0]
        return float(max(np.max(np.abs(after - before)), np.max(np.abs(left))))

    def damage_for(
        self,
        opening: FloatArray,
        start: FloatArray,
        floor: FloatArray,
        *,
        drive: float,
        energy: float | None = None,
        tolerance: float = 1.0e-6,
        wear: Wear | None = None,
        cycles: float = 0.0,
    ) -> DamageStep:
        """Damage that is in balance with ``drive * opening`` and nowhere below ``floor``.

        With ``energy``, the :meth:`crack_size` is just that, and the drive is found with
        it. With ``wear``, the toughness is what ``cycles`` more leave of it, and it is
        their number that is found with the ``energy``. Fewer than none come out where the
        crack goes that far by itself.
        """
        law, whole = self.law, self.node_energy
        left, spread = self.toughness_left, self._spread_left
        by_cycles = wear is not None and energy is not None
        most = abs(cycles)
        d = np.maximum(start, floor)
        fall = 1.0
        best = math.inf
        since = 0
        for _ in range(_DAMAGE_NEWTON):
            _, g1, g2 = law.degradation(d)
            _, w1, w2 = law.surface(d)
            fading = left
            if wear is not None:
                left, fading = wear.left(cycles)
                spread = self._spread_with(left)
            node = left * whole
            rest = drive * opening * g1 + node * w1 + spread @ d
            size = node + drive * opening
            free = np.nonzero(
                ~(
                    ((d <= floor) & (rest > 0.0))
                    | ((d >= 1.0) & (rest < 0.0))
                    | self.intact
                )
            )[0]
            off = float(np.max(np.abs(rest[free]) / size[free], initial=0.0))
            gap = 0.0 if energy is None else energy - self.crack_size(d)
            if off <= tolerance and (
                energy is None or abs(gap) <= tolerance * max(energy, 1.0e-300)
            ):
                return DamageStep(d, drive, True, cycles)
            if not len(free):
                if energy is None or gap < 0.0:
                    break
                if by_cycles:
                    cycles = 1.5 * cycles if cycles > 0.0 else most
                else:
                    drive *= 1.5
                continue
            if off < 0.9 * best:
                best, since = off, 0
            else:
                since += 1
                if since > 12:  # goes back and forth between two active sets
                    fall, since, best = max(0.5 * fall, 0.05), 0, math.inf
            # Convex in the damage for every model here, but for a cohesive one where the
            # crack is nearly open. The curvature is kept positive there.
            curvature = np.maximum(drive * opening * g2 + node * w2, 1.0e-3 * node)
            right = [-rest[free]]
            if by_cycles:
                lever = fading * whole * w1 + self._spread_with(fading) @ d
                right.append(-lever[free])
            elif energy is not None:
                right.append(-(opening * g1)[free])
            moves = self.damage_solve(free, curvature[free], right, spread)
            move = moves[0]
            more = 0.0
            if energy is not None:
                slope = (whole * w1 + self._spread @ d)[free]
                gain = float(slope @ moves[1])
                if gain > 0.0:
                    more = (gap - float(slope @ move)) / gain
                    if by_cycles:
                        most = max(most, abs(cycles))
                        more = min(max(more, -most), most)
                    else:
                        more = min(max(more, -0.5 * drive), 1.0 * drive)
                move = move + more * moves[1]
            share = fall * min(1.0, 0.5 / max(float(np.max(np.abs(move))), 1.0e-300))
            d = d.copy()
            d[free] += share * move
            d = np.clip(d, floor, 1.0)
            if by_cycles:
                cycles += share * more
            else:
                drive += share * more
        return DamageStep(d, drive, False, cycles)

    def damage_solve(
        self,
        free: IntArray,
        curvature: FloatArray,
        right: list[FloatArray],
        spread: csr_matrix | None = None,
    ) -> list[FloatArray]:
        """Solve the damage equations of the nodes ``free`` for some right-hand sides."""
        spread = self._spread_left if spread is None else spread
        matrix = (spread[free][:, free] + diags(curvature)).tocsr()
        if len(free) <= _DIRECT_DAMAGE:
            factor = splu(matrix.tocsc())
            return [np.asarray(factor.solve(r)) for r in right]
        scale = diags(1.0 / matrix.diagonal())
        return [np.asarray(cg(matrix, r, rtol=1.0e-7, M=scale)[0]) for r in right]


__all__ = (
    "BodyState",
    "DamageStep",
    "DamagedMesh3D",
    "Wear",
    "held_and_moved",
    "load_on",
)
