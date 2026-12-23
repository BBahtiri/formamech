r"""Following a crack through a part, also where the load it takes goes down.

A crack that has started often needs less load the longer it is. With a prescribed load, or
a prescribed movement, it then runs in one jump that no step can follow. Here a step says
how much *energy the crack takes* instead, and the load comes out (May, Vignollet and de
Borst, *Eng. Fract. Mech.* 161, 2016; Bharali et al., *Comput. Methods Appl. Mech. Eng.*
394, 2022). So the whole path is in equilibrium, and the highest load on it is the load at
which the part breaks.

All loads grow together, by one factor ``f``. The elastic energy of
:class:`~piginot.stateful.crack_models.CrackLaw` is homogeneous of degree two, so the
displacement is ``f`` times that at ``f = 1``, and for a damage ``d`` only that one has to
be solved. A step then looks for

.. math::

    u:\ \text{equilibrium at } f = 1 \text{ with } d,\qquad
    d \ge d_\text{before},\ f:\quad f^2\,g'(d)\,\psi^+(u) + \partial_d S(d) = 0,\quad
    S(d) = S_\text{wanted}

and takes the two in turn until neither changes (each turn lowers the same energy), with
Anderson's acceleration. ``S`` is the energy of the crack surface.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Final

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.sparse import coo_matrix, csr_matrix, diags  # type: ignore[import-untyped]
from scipy.sparse.linalg import cg, splu  # type: ignore[import-untyped]

from piginot.contracts.convergence import (
    ConvergenceRecorder,
    ConvergenceReport,
    StopCause,
)
from piginot.fem.backend_3d import (
    DirichletBC3D,
    TractionBC3D,
    assemble_surface_tractions_3d,
    face_node_indices_3d,
)
from piginot.fem.linear_solvers import DisplacementUnknowns, TangentSequence
from piginot.fem.tangent_assembly_3d import ElementSums, TangentPattern3D
from piginot.geometry.mesh3d import CanonicalMesh3D, CellType3D
from piginot.geometry.refinement_3d import carry_over
from piginot.stateful.crack_models import CrackLaw, CrackModel

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

#: Damage equations up to this size are factorised, larger ones solved by iteration.
_DIRECT_DAMAGE: Final = 3_000
_DAMAGE_NEWTON: Final = 200
#: Earlier turns that Anderson's acceleration looks back on.
_MEMORY: Final = 8


@dataclass(frozen=True, slots=True)
class DamageStep:
    """The damage that belongs to a displacement."""

    damage: FloatArray
    #: Square of the load factor.
    drive: float
    converged: bool


class CrackingBody3D:
    """A meshed part, held and loaded, whose stiffness a crack takes away.

    The energy is summed with the damage at the corners of each tetrahedron, so that every
    equation below is the exact derivative of one discrete energy.
    """

    def __init__(
        self,
        mesh: CanonicalMesh3D,
        law: CrackLaw,
        *,
        dirichlet_bcs: Sequence[DirichletBC3D],
        traction_bcs: Sequence[TractionBC3D] = (),
        held_nodes: Sequence[tuple[int, str]] = (),
        intact: NDArray[np.bool_] | None = None,
        direct_up_to: int | None = None,
    ) -> None:
        """``held_nodes``: single nodes held in a direction, such as a line of a roller.
        ``intact``: nodes at which no crack can be.

        ``direct_up_to``: see :class:`~piginot.fem.linear_solvers.TangentSequence`.
        """
        if mesh.cell_type is not CellType3D.TET4:
            raise ValueError("a crack is followed on TET4 meshes only")
        mesh.validate_incompressibility_locking(law.poisson_ratio)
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

        held = np.zeros(3 * n, dtype=bool)
        moved = np.zeros(3 * n)
        for bc in dirichlet_bcs:
            at = np.asarray(face_node_indices_3d(mesh, bc.face_tags), dtype=np.int64)
            for axis, value in zip(bc.components, bc.values_mm, strict=True):
                dofs = 3 * at + "xyz".index(axis)
                held[dofs] = True
                moved[dofs] = value
        for node, axis in held_nodes:
            held[3 * node + "xyz".index(axis)] = True
        self.free = np.nonzero(~held)[0]
        if not len(self.free) or not np.any(held):
            raise ValueError("a part needs supports, and something that can move")
        self.moved = moved
        self.intact = np.zeros(n, dtype=bool) if intact is None else intact.copy()
        self.load = np.asarray(
            assemble_surface_tractions_3d(mesh, traction_bcs), dtype=np.float64
        ).reshape(-1)
        self.by_force = bool(np.any(self.load[self.free]))
        if self.by_force == bool(np.any(moved)):
            raise ValueError("give either loads or supports that move, not both")
        #: Load at ``f = 1``: what the forces add up to, each by itself.
        self.unit_load_n = sum(
            float(
                np.linalg.norm(assemble_surface_tractions_3d(mesh, (bc,)).sum(axis=0))
            )
            for bc in traction_bcs
        )
        self._pattern = TangentPattern3D.from_cells(self.cells, n)
        self.direct_up_to = (
            TangentSequence.DIRECT_UP_TO if direct_up_to is None else direct_up_to
        )
        self._tangents = TangentSequence(
            DisplacementUnknowns(self.nodes, self.free), direct_up_to=direct_up_to
        )
        self.linear_solves = 0

        rows = np.repeat(self.cells, 4, axis=1).reshape(-1)
        columns = np.tile(self.cells, (1, 4)).reshape(-1)
        bending = (2.0 * law.surface_density * law.length_scale_mm**2 * self.volumes)[
            :, None, None
        ] * np.matmul(grads, grads.swapaxes(1, 2))
        self._spread: csr_matrix = coo_matrix(
            (bending.reshape(-1), (rows, columns)), shape=(n, n)
        ).tocsr()
        #: ``Gc / (c_w l)`` times the volume of every node (N mm).
        self.node_energy = law.surface_density * self.at_nodes(self.volumes)

    def at_nodes(self, of_elements: FloatArray) -> FloatArray:
        """A quarter of what each element has, at each of its corners."""
        return np.asarray(
            np.bincount(
                self.cells.reshape(-1),
                np.repeat(0.25 * of_elements, 4),
                len(self.nodes),
            )
        )

    # -- the displacement --------------------------------------------------------------

    def strain(self, displacement: FloatArray) -> FloatArray:
        gradient = np.matmul(
            displacement.reshape(-1, 3)[self.cells].swapaxes(1, 2), self._grads
        )
        return np.asarray(0.5 * (gradient + gradient.swapaxes(1, 2)))

    def stiffness_left(self, damage: FloatArray) -> FloatArray:
        """What the damage leaves of the stiffness of every element."""
        left = self.law.degradation(damage)[0][self.cells].mean(axis=1)
        return np.asarray(np.minimum(left, 1.0), dtype=np.float64)

    def elastic_energy(
        self, displacement: FloatArray, damage: FloatArray
    ) -> tuple[float, FloatArray]:
        """Stored energy (N mm), and the part of each node that opens a crack."""
        strain = self.strain(displacement)
        opening = self.law.opening_energy(strain)
        lam, mu = self.law.lame_mpa
        whole = 0.5 * lam * np.trace(strain, axis1=1, axis2=2) ** 2 + mu * np.sum(
            strain**2, axis=(1, 2)
        )
        left = self.stiffness_left(damage)
        stored = float(np.dot(whole - (1.0 - left) * opening, self.volumes))
        return stored, self.at_nodes(opening * self.volumes)

    def internal_forces(
        self, displacement: FloatArray, damage: FloatArray, *, with_tangent: bool
    ) -> tuple[FloatArray, csr_matrix | None]:
        sums = ElementSums(
            self.cells, self._grads[:, None], self.volumes[:, None], self._pattern
        )
        strain, left = self.strain(displacement), self.stiffness_left(damage)
        for part in sums.slices():
            if with_tangent:
                stress, tangent = self.law.stress_and_tangent(strain[part], left[part])
                sums.add(
                    part,
                    torch.from_numpy(stress[:, None]),
                    torch.from_numpy(tangent[:, None]),
                )
            else:
                stress = self.law.stress(strain[part], left[part])
                sums.add(part, torch.from_numpy(stress[:, None]), None)
        return sums.force(), sums.matrix() if with_tangent else None

    def imbalance(self, forces: FloatArray) -> float:
        """Force out of balance over the largest forces that should balance."""
        size = max(float(np.linalg.norm(forces)), float(np.linalg.norm(self.load)))
        out = float(np.linalg.norm((self.load - forces)[self.free]))
        return out / size if size > 0.0 else out

    def equilibrium(
        self,
        displacement: FloatArray,
        damage: FloatArray,
        *,
        tolerance: float,
        corrections: int,
        accuracy: float = 1.0e-3,
    ) -> tuple[FloatArray, float]:
        """Displacement at ``f = 1``, and how far it is from balance.

        The energy is convex in the displacement, so a step that lowers it leads to the
        one solution. ``accuracy``: how much a linear solve lowers the imbalance.
        """
        u = displacement
        forces, tangent = self.internal_forces(u, damage, with_tangent=True)
        off = self.imbalance(forces)
        for k in range(corrections):
            if off <= tolerance or tangent is None:
                break
            rest = (self.load - forces)[self.free]
            step = np.zeros_like(u)
            step[self.free], report = self._tangents.solve(
                tangent[self.free][:, self.free], rest, rtol=accuracy, is_symmetric=True
            )
            self.linear_solves += 1
            if not report.converged or not np.all(np.isfinite(step)):
                return u, math.inf
            # The energy is homogeneous of degree two, so the forces tell it.
            before = float((0.5 * forces - self.load) @ u)
            size = 1.0
            for _ in range(12):
                there = u + size * step
                forces, tangent = self.internal_forces(
                    there, damage, with_tangent=k + 1 < corrections
                )
                now = float((0.5 * forces - self.load) @ there)
                if now <= before + 1.0e-10 * abs(before):
                    break
                size *= 0.5
            u = there
            off = self.imbalance(forces)
        return u, off

    def force_scale(self, displacement: FloatArray, damage: FloatArray) -> float:
        """The largest forces that should balance, as :meth:`imbalance` counts them."""
        forces, _ = self.internal_forces(displacement, damage, with_tangent=False)
        return max(float(np.linalg.norm(forces)), float(np.linalg.norm(self.load)))

    # -- the damage ----------------------------------------------------------------------

    def surface_slope(self, damage: FloatArray) -> FloatArray:
        """Derivative of :meth:`crack_energy`."""
        return np.asarray(
            self.node_energy * self.law.surface(damage)[1] + self._spread @ damage
        )

    def crack_energy(self, damage: FloatArray) -> float:
        """``S``: energy (N mm) that the crack has taken."""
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
    ) -> DamageStep:
        """Damage that is in balance with ``drive * opening`` and nowhere below ``floor``.

        With ``energy``, the crack takes just that much, and the drive is found with it.
        """
        law = self.law
        d = np.maximum(start, floor)
        fall = 1.0
        best = math.inf
        since = 0
        for _ in range(_DAMAGE_NEWTON):
            _, g1, g2 = law.degradation(d)
            w2 = law.surface(d)[2]
            surface = self.surface_slope(d)
            rest = drive * opening * g1 + surface
            size = self.node_energy + drive * opening
            free = np.nonzero(
                ~(
                    ((d <= floor) & (rest > 0.0))
                    | ((d >= 1.0) & (rest < 0.0))
                    | self.intact
                )
            )[0]
            off = float(np.max(np.abs(rest[free]) / size[free], initial=0.0))
            gap = 0.0 if energy is None else energy - self.crack_energy(d)
            if off <= tolerance and (
                energy is None or abs(gap) <= tolerance * max(energy, 1.0e-300)
            ):
                return DamageStep(d, drive, True)
            if not len(free):
                if energy is None or gap < 0.0:
                    break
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
            curvature = np.maximum(
                drive * opening * g2 + self.node_energy * w2, 1.0e-3 * self.node_energy
            )
            right = [-rest[free]]
            if energy is not None:
                right.append(-(opening * g1)[free])
            moves = self.damage_solve(free, curvature[free], right)
            move = moves[0]
            more = 0.0
            if energy is not None:
                slope = surface[free]
                gain = float(slope @ moves[1])
                if gain > 0.0:
                    more = (gap - float(slope @ move)) / gain
                    more = min(max(more, -0.5 * drive), 1.0 * drive)
                move = move + more * moves[1]
            share = fall * min(1.0, 0.5 / max(float(np.max(np.abs(move))), 1.0e-300))
            d = d.copy()
            d[free] += share * move
            d = np.clip(d, floor, 1.0)
            drive += share * more
        return DamageStep(d, drive, False)

    def damage_solve(
        self, free: IntArray, curvature: FloatArray, right: list[FloatArray]
    ) -> list[FloatArray]:
        """Solve the damage equations of the nodes ``free`` for some right-hand sides."""
        matrix = (self._spread[free][:, free] + diags(curvature)).tocsr()
        if len(free) <= _DIRECT_DAMAGE:
            factor = splu(matrix.tocsc())
            return [np.asarray(factor.solve(r)) for r in right]
        scale = diags(1.0 / matrix.diagonal())
        return [np.asarray(cg(matrix, r, rtol=1.0e-7, M=scale)[0]) for r in right]


@dataclass(frozen=True, slots=True)
class CrackGrowthConfig:
    #: Largest change of the damage between two turns of a solved step, and of the share
    #: of the stiffness that it leaves.
    damage_tolerance: float = 2.0e-3
    #: Force out of balance over the forces in the part.
    force_tolerance: float = 2.0e-3
    max_turns: int = 80
    max_steps: int = 200
    #: The path ends once the part carries only this share of its highest load.
    follow_until: float = 0.5
    #: A step is as long as the part gets softer by about this share in it, or a point
    #: takes a seventh of its damage.
    softening_per_step: float = 0.05
    #: Reading of ``time.perf_counter()`` at which to end with the steps solved so far.
    stop_at: float | None = None

    def __post_init__(self) -> None:
        for name in ("damage_tolerance", "force_tolerance", "softening_per_step"):
            if not 0.0 < getattr(self, name) < 1.0:
                raise ValueError(f"{name} must lie in (0, 1)")
        if not 0.0 <= self.follow_until < 1.0:
            raise ValueError("follow_until must lie in [0, 1)")
        if self.max_turns < 2 or self.max_steps < 1:
            raise ValueError("max_turns must be at least 2 and max_steps at least 1")


@dataclass(frozen=True, slots=True)
class CrackPoint:
    """The part at one solved step of the path."""

    load_factor: float
    load_n: float
    #: How far the load has moved, so that load times movement is work.
    displacement_mm: float
    #: Energy the crack has taken since the start (N mm), and its area by that.
    crack_energy_n_mm: float
    crack_area_mm2: float
    elastic_energy_n_mm: float
    work_n_mm: float
    largest_damage: float
    turns: int = 0


@dataclass(slots=True)
class TurnAccelerator:
    """Anderson's acceleration of ``d -> G(d)``."""

    points: list[FloatArray] = field(default_factory=list)
    changes: list[FloatArray] = field(default_factory=list)
    best: float = math.inf

    def next(self, d: FloatArray, new: FloatArray, floor: FloatArray) -> FloatArray:
        change = new - d
        size = float(np.max(np.abs(change)))
        if size > 2.0 * self.best:  # it led astray: start over from here
            self.points.clear()
            self.changes.clear()
            self.best = math.inf
        self.best = min(self.best, size)
        self.points.append(d)
        self.changes.append(change)
        del self.points[:-_MEMORY], self.changes[:-_MEMORY]
        if len(self.points) < 2:
            return new
        by_change = np.diff(np.stack(self.changes, axis=1), axis=1)
        by_point = np.diff(np.stack(self.points, axis=1), axis=1)
        weights = np.linalg.lstsq(by_change, change, rcond=1.0e-8)[0]
        return np.asarray(np.clip(new - (by_point + by_change) @ weights, floor, 1.0))


class CrackPath3D:
    """Takes a crack from step to step with :meth:`advance`."""

    def __init__(
        self,
        body: CrackingBody3D,
        config: CrackGrowthConfig | None = None,
        *,
        cracked: FloatArray | None = None,
    ) -> None:
        """``cracked``: damage of the part at the start, 1 where it is cracked already."""
        self.body = body
        self.config = CrackGrowthConfig() if config is None else config
        n = len(body.nodes)
        damage = np.zeros(n) if cracked is None else np.asarray(cracked, dtype=float)
        if damage.shape != (n,) or not np.all((damage >= 0.0) & (damage <= 1.0)):
            raise ValueError("cracked must give each node a damage between 0 and 1")
        if np.any(damage):
            # A crack spreads over its length scale before any load is on the part.
            damage = body.damage_for(np.zeros(n), damage, damage, drive=0.0).damage
        self.damage = damage
        self.damage_at_start = damage
        self.displacement: FloatArray = body.moved.copy()  # at f = 1
        self.points: list[CrackPoint] = []
        self._start_energy = body.crack_energy(damage)
        self._energy = self._start_energy
        self._drive = 0.0
        self._step = 0.0
        self._trace = ConvergenceRecorder("crack-path")
        self._step_mark = 0
        self._ended = False
        #: Why the path ended after its highest load but before the goal of the config.
        self.ended_early: str | None = None
        self._t0 = time.perf_counter()

    # -- what is known so far --------------------------------------------------------------

    @property
    def _highest_factor(self) -> float:
        peak = self.peak
        return 0.0 if peak is None else peak.load_factor

    @property
    def peak(self) -> CrackPoint | None:
        """The point of the highest load."""
        return max(self.points, key=lambda p: p.load_n, default=None)

    @property
    def finished(self) -> bool:
        """The part has let go of the load, down to the share asked for."""
        peak = self.peak
        return (
            peak is not None
            and self.points[-1].load_n <= self.config.follow_until * peak.load_n
        )

    @property
    def peak_passed(self) -> bool:
        """The load has gone down enough to be sure of its highest value."""
        peak = self.peak
        return peak is not None and self.points[-1].load_n <= 0.98 * peak.load_n

    def report(self) -> ConvergenceReport:
        """How the solve went. Load factors are the highest so far, over the last one.

        A path that has passed its highest load has answered at which load the part
        breaks, so it counts as solved, and :attr:`ended_early` says why it is short.
        """
        last = self.points[-1] if self.points else None
        wrong: float | None = None
        if last is not None and last.work_n_mm > 0.0:
            kept = last.elastic_energy_n_mm + last.crack_energy_n_mm
            wrong = abs(last.work_n_mm - kept) / last.work_n_mm
        if self.finished or self.ended_early is not None:
            self._trace.complete()
        return self._trace.report(
            returns_last_solved_state=True,
            irreversibility_violations=0,
            energy_balance_error_rel=wrong,
        )

    def move_to(self, body: CrackingBody3D, parents: IntArray) -> None:
        """Go on with the same part on a finer mesh.

        ``parents``: from :func:`~piginot.geometry.refinement_3d.refine_with_parents`.
        """
        if len(body.nodes) != len(self.damage) + len(parents):
            raise ValueError("the finer mesh does not belong to the present one")
        self.damage = np.clip(carry_over(self.damage, parents), 0.0, 1.0)
        self.damage_at_start = np.minimum(
            carry_over(self.damage_at_start, parents), self.damage
        )
        self.displacement = carry_over(
            self.displacement.reshape(-1, 3), parents
        ).reshape(-1)
        # The same field takes a little less energy when its elements are cut.
        before, self._energy = self._energy, body.crack_energy(self.damage)
        self._start_energy += self._energy - before
        self.body = body

    # -- a step ------------------------------------------------------------------------

    def _onset(self, opening: FloatArray) -> float:
        """Square of the load factor at which the damage starts to grow."""
        body, d = self.body, self.damage
        law = body.law
        resists = body.surface_slope(d)
        opens = -opening * law.degradation(d)[1]
        going = (opens > 0.0) & ~body.intact
        first = float(np.min(resists[going] / opens[going], initial=math.inf))
        if law.model is CrackModel.AT2 or not first > 0.0:
            # Grows from the start. Its highest stress is reached at a damage of 1/4.
            density = float(
                np.max(opening[going] / body.node_energy[going], initial=0.0)
            )
            first = 0.3 / density if density > 0.0 else math.inf
        return first

    def advance(self) -> bool:
        """One step more. ``False``, with the last solved state kept, when it fails."""
        config, body = self.config, self.body
        self._step_mark = self._trace.mark()
        if self._ended or len(self.points) >= config.max_steps:
            self._stop(StopCause.LOAD_LIMITED, f"{config.max_steps} steps were solved")
            return False
        if self._out_of_time():
            return False
        if not self.points:
            u, off = body.equilibrium(
                self.displacement,
                self.damage,
                tolerance=1.0e-2 * config.force_tolerance,
                corrections=25,
            )
            if off > config.force_tolerance:
                self._trace.start(0.0)
                self._stop(StopCause.DIVERGED, "the uncracked part can not be solved")
                return False
            self.displacement = u
            _, opening = body.elastic_energy(u, self.damage)
            self._drive = self._onset(opening)
            if not math.isfinite(self._drive):
                self._trace.start(0.0)
                self._stop(StopCause.REFUSED, "no load on this part opens a crack")
                return False
            first = body.damage_for(
                opening, self.damage, self.damage, drive=1.3 * self._drive
            )
            self._step = body.crack_energy(first.damage) - self._energy
        shortest = 1.0e-3 * self._step
        self._trace.start(self._highest_factor)
        while True:
            if self._solve(self._energy + self._step):
                return True
            if self._ended:
                return False
            self._step *= 0.4
            if self._step < shortest:
                self._stop(
                    StopCause.MAX_ITER,
                    f"step {len(self.points) + 1} did not settle in {config.max_turns} "
                    "turns between displacement and damage, however short it was made",
                )
                return False
            self._trace.cutback()

    def _solve(self, energy: float) -> bool:
        config, body = self.config, self.body
        floor, u, drive = self.damage, self.displacement, self._drive
        d = floor
        turns = TurnAccelerator()
        for turn in range(1, config.max_turns + 1):
            if self._out_of_time():
                return False
            u, off = body.equilibrium(
                u,
                d,
                tolerance=0.1 * config.force_tolerance,
                corrections=1,
                accuracy=0.01,
            )
            if not math.isfinite(off):
                return False
            _, opening = body.elastic_energy(u, d)
            new = body.damage_for(opening, d, floor, drive=drive, energy=energy)
            if not new.converged:
                return False
            drive = new.drive
            change = body.damage_change(d, new.damage)
            self._trace.residual(
                max(change / config.damage_tolerance, off / config.force_tolerance), 1.0
            )
            self._trace.change(change)
            if change <= config.damage_tolerance and off <= config.force_tolerance:
                self._accept(u, new.damage, drive, energy, turn)
                return True
            d = turns.next(d, new.damage, floor)
        return False

    def _accept(
        self, u: FloatArray, damage: FloatArray, drive: float, energy: float, turns: int
    ) -> None:
        body = self.body
        factor = math.sqrt(drive)
        stored, _ = body.elastic_energy(u, damage)
        elastic = drive * stored
        if body.by_force:
            load = factor * body.unit_load_n
        else:
            load = 2.0 * factor * stored / float(np.max(np.abs(body.moved)))
        moved = 2.0 * elastic / load if load > 0.0 else 0.0
        taken = energy - self._start_energy
        before = self.points[-1] if self.points else None
        if before is None:
            # Elastic up to here, but for what the crack took on the way.
            work = 0.5 * load * moved + taken
            softer = 0.0
        else:
            work = before.work_n_mm + 0.5 * (load + before.load_n) * (
                moved - before.displacement_mm
            )
            softer = moved / load * before.load_n / before.displacement_mm - 1.0
        self.points.append(
            CrackPoint(
                load_factor=factor,
                load_n=load,
                displacement_mm=moved,
                crack_energy_n_mm=taken,
                crack_area_mm2=taken / body.law.toughness_n_per_mm,
                elastic_energy_n_mm=elastic,
                work_n_mm=work,
                largest_damage=float(np.max(damage)),
                turns=turns,
            )
        )
        grown = float(np.max(damage - self.damage))
        self.displacement, self.damage = u, damage
        self._drive, self._energy = drive, energy
        self._trace.accept(self._highest_factor)
        longer = min(
            self.config.softening_per_step / max(softer, 1.0e-6),
            0.15 / max(grown, 1.0e-6),
            15.0 / turns,
        )
        self._step *= min(max(longer, 0.4), 4.0)

    def _out_of_time(self) -> bool:
        stop_at = self.config.stop_at
        if stop_at is None or time.perf_counter() < stop_at:
            return False
        self._stop(StopCause.TIME_LIMIT, "the time for this call was over")
        return True

    def stop_here(self, reason: str) -> None:
        """End the path before its goal, for a reason that the caller knows."""
        self._step_mark = self._trace.mark()
        self._stop(StopCause.LOAD_LIMITED, reason)

    def _stop(self, cause: StopCause, reason: str) -> None:
        self._ended = True
        if self.peak_passed:
            self._trace.rewind(self._step_mark)
            self.ended_early = self.ended_early or reason
        else:
            self._trace.stop(cause, reason)


__all__ = (
    "CrackGrowthConfig",
    "CrackPath3D",
    "CrackPoint",
    "CrackingBody3D",
    "DamageStep",
    "TurnAccelerator",
)
