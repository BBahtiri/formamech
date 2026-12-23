r"""Following a metal part past yield until it tears, and the tear through it.

The metal flows as in :class:`~piginot.stateful.j2_advanced.FiniteStrainJ2Plasticity`. A tear
is a damage as in :mod:`~piginot.stateful.crack_growth_3d`, but what drives it is plastic work,
counted as :class:`~piginot.stateful.ductile_metal.DuctileMetal` says. Up to a critical work the
metal stays whole. What is done beyond that opens the tear, against the energy that it takes.
The section that is left carries the stress of whole metal.

A part that yields may move on under the same load, or under a falling one. So a step here
says how far the loads move, and how large they are comes out.

The displacement is quadratic in each tetrahedron and the damage linear, on the same corners:
flowing metal keeps its volume, which linear displacements can not.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Final

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]

from piginot.contracts.convergence import StopCause
from piginot.fem.backend_3d import DirichletBC3D, TractionBC3D, _tet_quadrature
from piginot.fem.linear_solvers import DisplacementUnknowns, TangentSequence
from piginot.geometry.mesh3d import CanonicalMesh3D, elevate_to_tet10
from piginot.geometry.point_location_3d import TetMeshInterpolator
from piginot.stateful.crack_damage_3d import (
    BodyState,
    DamagedMesh3D,
    held_and_moved,
    load_on,
)
from piginot.stateful.crack_models import CrackLaw
from piginot.stateful.crack_path_3d import (
    CrackGrowthConfig,
    CrackPoint,
    EnergyPath3D,
    TurnAccelerator,
)
from piginot.stateful.ductile_metal import DuctileMetal
from piginot.stateful.j2_advanced import FiniteStrainJ2Plasticity
from piginot.stateful.law_assembly_3d import LawAssembly, LawMesh3D

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

#: Largest logarithmic plastic strain around each node, and the share of the critical work
#: that was done there.
PLASTIC_STRAIN_FIELD: Final = "nodal_plastic_strain"
DUCTILITY_FIELD: Final = "nodal_ductility_used"

#: Unknowns up to which the equations are solved with the factors of an earlier tangent.
_KEEP_FACTORS: Final = 90_000
#: How far a linear solve lowers what is out of balance, and how well the movement by the
#: loads alone is known, which only says how much the loads have to change.
_ACCURACY: Final = 2.0e-2
_ACCURACY_BY_LOAD: Final = 0.1
#: Corrections of the displacement in a turn.
_CORRECTIONS: Final = 12
#: Damage that a point takes in a turn. The displacement can not follow much more.
_GROWTH_PER_TURN: Final = 0.25
#: Force out of balance, over the largest forces, that no turn can go on from.
_FAR_FROM_BALANCE: Final = 0.05
#: After this many the force out of balance has halved, or the step is too long.
_HALVED_AFTER: Final = 4
#: Corrections that a step should take.
_CORRECTIONS_WANTED: Final = 7.0
#: Share of the critical work that a step may add: on its own, and with a guide.
_WORK_PER_STEP: Final = 0.08
_WORK_PER_STEP_GUIDED: Final = 0.2
#: A part that carries only this share of its highest load, and has not torn, is given up.
_LEFT_OF_A_NECK: Final = 0.5
#: Damage from which on a tear is there.
TORN: Final = 0.05
#: How closely the movement is found at which it starts, over that movement.
_CLOSE_ENOUGH: Final = 0.02
#: Movement with which it is followed at least, over that so far.
_TOO_SHORT: Final = 1.0e-3


@dataclass(frozen=True, slots=True, eq=False)
class YieldedPart:
    """A part in one state, with what its metal remembers of the way there."""

    #: Of all nodes of the quadratic elements.
    displacement: FloatArray
    load_factor: float
    assembly: LawAssembly
    #: At every point ``(e, q)``: mean stress over flow stress, and the plastic work (MPa)
    #: that counts for a tear.
    triaxiality: FloatArray
    tearing_work_mpa: FloatArray
    #: Plastic work in the whole part (N mm).
    plastic_work_n_mm: float = 0.0


class YieldingBody3D(DamagedMesh3D):
    """A meshed metal part, held and loaded, whose section a tear takes away."""

    def __init__(
        self,
        mesh: CanonicalMesh3D,
        metal: DuctileMetal,
        law: CrackLaw,
        *,
        dirichlet_bcs: Sequence[DirichletBC3D],
        traction_bcs: Sequence[TractionBC3D] = (),
        intact: NDArray[np.bool_] | None = None,
    ) -> None:
        """``law`` says what a tear costs and how wide it is smeared, and no more.

        ``mesh``: a TET4 mesh. The displacement gets nodes at the middle of its edges too.
        """
        super().__init__(mesh, law, intact)
        self.metal = metal
        self._flow = FiniteStrainJ2Plasticity(metal.hardening)
        curved = elevate_to_tet10(mesh)
        #: Of the displacement. The first nodes are those of the mesh.
        self.curved_nodes = np.asarray(curved.nodes, dtype=np.float64)
        self.solid = LawMesh3D(curved, self._flow)
        places, _ = _tet_quadrature(curved.cell_type)
        #: Of the four corners at each point where the law is asked, ``(q, 4)``.
        self._shares = np.column_stack((1.0 - places.sum(axis=1), places))
        self._node_volumes = self._summed(np.ones(self.solid.w_vol.shape))
        held, self.moved = held_and_moved(curved, dirichlet_bcs)
        self.held = np.nonzero(held)[0]
        self.free = np.nonzero(~held)[0]
        if not len(self.free) or not len(self.held):
            raise ValueError("a part needs supports, and something that can move")
        self.load, self.unit_load_n = load_on(curved, traction_bcs)
        self.by_force = bool(np.any(self.load[self.free]))
        if self.by_force == bool(np.any(self.moved)):
            raise ValueError("give either loads or supports that move, not both")
        self._farthest = float(np.max(np.abs(self.moved)))
        self._tangents = TangentSequence(
            DisplacementUnknowns(self.curved_nodes, self.free),
            # A multigrid needs dozens of iterations where the volume hardly changes.
            keep_factors_up_to=_KEEP_FACTORS,
        )
        #: Movement of the free unknowns by the loads at ``f = 1``, with the last tangent.
        self._by_load: FloatArray = np.zeros(len(self.free))
        #: Corrections that the last equilibrium took.
        self.corrections = 0

    # -- what a state means ----------------------------------------------------------------

    def _summed(self, at_points: FloatArray) -> FloatArray:
        sums = (at_points * self.solid.w_vol) @ self._shares
        return np.asarray(
            np.bincount(self.cells.reshape(-1), sums.reshape(-1), len(self.nodes))
        )

    def to_nodes(self, at_points: FloatArray) -> FloatArray:
        """Mean at each node of what the points around it have.

        The mean stress goes up and down from point to point where metal flows. The mean
        over the elements at a node does not.
        """
        return self._summed(at_points) / self._node_volumes

    def section_left(self, damage: FloatArray) -> FloatArray:
        """Share of the section that the damage leaves at every point, ``(e, q)``."""
        left = self.law.degradation(damage[self.cells] @ self._shares.T)[0]
        return np.asarray(np.minimum(left, 1.0))

    def at_rest(self) -> YieldedPart:
        solid = self.solid
        shape = solid.w_vol.shape
        u = np.zeros(3 * len(self.curved_nodes))
        whole = np.broadcast_to(np.eye(3), (*shape, 3, 3)).copy()
        return YieldedPart(
            u,
            0.0,
            solid.assemble(u, whole, solid.initial_state(), 1.0),
            np.zeros(shape),
            np.zeros(shape),
        )

    def movement(self, u: FloatArray, load_factor: float) -> float:
        """How far the loads have moved (mm), so that load times movement is work."""
        if self.by_force:
            return float(self.load @ u) / self.unit_load_n
        return load_factor * self._farthest

    def carried(self, part: YieldedPart) -> float:
        """Load (N) on the part, or force with which it holds against moved supports."""
        if self.by_force:
            return part.load_factor * self.unit_load_n
        return float(part.assembly.internal_force @ self.moved) / self._farthest

    def stresses(self, assembly: LawAssembly) -> tuple[FloatArray, FloatArray]:
        """Mean stress over the von Mises stress, and that one (MPa), at every point.

        They are the true stresses in the section that is left.
        """
        gradient = assembly.gradient
        kirchhoff = np.einsum("eqij,eqkj->eqik", assembly.piola, gradient)
        mean = np.trace(kirchhoff, axis1=2, axis2=3) / 3.0
        rest = kirchhoff - mean[..., None, None] * np.eye(3)
        mises = np.sqrt(1.5 * np.sum(rest * rest, axis=(2, 3)))
        return (
            np.asarray(mean / np.maximum(mises, 1.0e-9)),
            np.asarray(mises / np.linalg.det(gradient)),
        )

    def after(
        self,
        last: YieldedPart,
        u: FloatArray,
        load_factor: float,
        there: LawAssembly,
        left: FloatArray,
    ) -> YieldedPart:
        """The part once it has come from ``last`` to ``there``."""
        before = last.assembly.state["eq_plastic_strain"]
        now = there.state["eq_plastic_strain"]
        done = (self._flow.plastic_work(now) - self._flow.plastic_work(before)).numpy()
        pull = self.stresses(there)[0]
        weight = 0.5 * (
            self.metal.weight(pull)
            + self.metal.weight(np.where(before.numpy() > 0.0, last.triaxiality, pull))
        )
        return YieldedPart(
            u,
            load_factor,
            there,
            pull,
            np.asarray(last.tearing_work_mpa + weight * done),
            last.plastic_work_n_mm + float(np.sum(self.solid.w_vol * left * done)),
        )

    def ductility_used(self, part: YieldedPart) -> FloatArray:
        """Share of the critical work that was done at each node."""
        return self.to_nodes(part.tearing_work_mpa) / self.metal.critical_work_mpa

    def opening(self, part: YieldedPart) -> FloatArray:
        """What opens a tear at each node (N mm).

        It reaches what a tear resists with just when the critical work is done.
        """
        used = self.ductility_used(part)
        enough = self.metal.critical_work_mpa
        starts = 0.5 * self.law.surface_density
        density = starts * np.minimum(used, 1.0) + enough * np.maximum(used - 1.0, 0.0)
        return np.asarray(density * self.at_nodes(self.volumes))

    def state(self, part: YieldedPart, damage: FloatArray) -> BodyState:
        """What there is to see of the part. Stresses are those over the whole section."""
        weights = self.solid.w_vol
        mises = self.stresses(part.assembly)[1] * self.section_left(damage)
        strain = part.assembly.state["eq_plastic_strain"].numpy()
        return BodyState(
            displacement_mm=part.displacement.reshape(-1, 3)[: len(self.nodes)],
            von_mises_mpa=np.sum(mises * weights, axis=1) / self.volumes,
            opening_mpa=self.opening(part) / self.at_nodes(self.volumes),
            min_det_f=part.assembly.min_det_f,
            fields={
                PLASTIC_STRAIN_FIELD: self.to_nodes(strain),
                DUCTILITY_FIELD: np.minimum(self.ductility_used(part), 1.0),
            },
        )

    # -- equilibrium -----------------------------------------------------------------------

    def equilibrium(
        self,
        last: YieldedPart,
        guess: YieldedPart,
        damage: FloatArray,
        movement_mm: float,
        *,
        tolerance: float,
        corrections: int,
        halves: bool = False,
        stop_at: float | None = None,
    ) -> tuple[YieldedPart, float]:
        """The part with its loads this far, one step after ``last``, and how far it is
        from balance.

        That is the force out of balance over the largest forces that should balance, now or
        before the step, as a part that is torn through carries none. It is infinite where the
        step can not be solved. ``halves``: give up early where it does not get half as far
        in the first corrections, as in a step that is too long.
        """
        left, old, load = self.section_left(damage), last.assembly, self.load
        u, factor = guess.displacement, guess.load_factor
        if not self.by_force:
            factor = movement_mm / self._farthest

        def look(at: FloatArray, coming_from: LawAssembly) -> LawAssembly:
            return self.solid.assemble(
                at, old.gradient, old.state, 1.0, after=coming_from, left=left
            )

        there = look(u, guess.assembly)
        before = float(np.linalg.norm(old.internal_force))
        self.corrections = 0
        first = off = math.inf
        while True:
            if not math.isfinite(there.potential):
                return guess, math.inf
            rest = factor * load - there.internal_force
            size = max(
                float(np.linalg.norm(there.internal_force)),
                float(np.linalg.norm(factor * load)),
                before,
            )
            out = float(np.linalg.norm(rest[self.free]))
            off = out / size if size > 0.0 else out
            ahead = factor * self.moved[self.held] - u[self.held]
            gap = movement_mm - self.movement(u, factor)
            aside = max(float(np.max(np.abs(ahead))), abs(gap)) > 1.0e-6 * movement_mm
            if (off <= tolerance and not aside) or self.corrections == corrections:
                break
            first = off if self.corrections == 0 else first
            if (halves and self.corrections >= _HALVED_AFTER and off > 0.5 * first) or (
                stop_at is not None and time.perf_counter() > stop_at
            ):
                return guess, math.inf
            found = self._correction(there, rest, ahead, gap)
            if found is None:
                return guess, math.inf
            step, more = found
            free_to_go = aside or self.corrections == 0
            self.corrections += 1
            # With its loads this far, the part takes the state of the least energy. The
            # first correction may raise it where a thin limb turns, and still be right.
            floor = there.potential + 1.0e-9 * abs(there.potential)
            downhill = float(there.internal_force @ step)
            share = 1.0
            for _ in range(8):
                trial = look(u + share * step, there)
                finite = math.isfinite(trial.potential)
                if finite and (
                    free_to_go or trial.potential <= floor or share <= 0.125
                ):
                    break
                uphill = float(trial.internal_force @ step)
                shorter = 0.5
                if finite and uphill > 0.0 > downhill:
                    shorter = min(max(downhill / (downhill - uphill), 0.1), 0.5)
                share *= shorter
            else:
                return guess, math.inf
            u, factor, there = u + share * step, factor + share * more, trial
        return (
            self.after(last, u, factor, there, left),
            math.inf if aside else off,
        )

    def _correction(
        self, there: LawAssembly, rest: FloatArray, ahead: FloatArray, gap: float
    ) -> tuple[FloatArray, float] | None:
        """Newton's step of the displacement and of the load factor.

        ``ahead``: how far the held nodes have to go. ``gap``: how far the loads have to.
        """
        free, held = self.free, self.held
        rows = there.stiffness[free]
        matrix = rows[:, free].tocsr()
        right = rest[free]
        step = np.zeros(len(rest))
        if np.any(ahead):
            right = right - rows[:, held] @ ahead
            step[held] = ahead
        by_rest = self._solved(matrix, right, np.zeros(len(free)), _ACCURACY)
        if by_rest is None:
            return None
        step[free] = by_rest
        if not self.by_force:
            return step, 0.0
        load = self.load[free]
        by_load = self._solved(matrix, load, self._by_load, _ACCURACY_BY_LOAD)
        if by_load is None:
            return None
        self._by_load = by_load
        # The loads change by as much as takes them the rest of the way.
        way = float(load @ by_load)
        if way == 0.0:
            return None
        more = (gap * self.unit_load_n - float(load @ by_rest)) / way
        step[free] += more * by_load
        return step, more

    def _solved(
        self, matrix: csr_matrix, right: FloatArray, start: FloatArray, rtol: float
    ) -> FloatArray | None:
        """Solution to within ``rtol`` of the right-hand side, from a start near it."""
        size = float(np.linalg.norm(right))
        rest = right - matrix @ start
        left_over = float(np.linalg.norm(rest))
        if not left_over < size:
            start, rest, left_over = np.zeros(len(right)), right, size
        if left_over <= rtol * size:
            return start
        x, report = self._tangents.solve(
            matrix, rest, rtol=rtol * size / left_over, is_symmetric=True
        )
        if not report.converged or not np.all(np.isfinite(x)):
            return None
        return np.asarray(start + x)


@dataclass(frozen=True, slots=True, eq=False)
class Way:
    """How a part moves with its loads: its displacement at some movements of theirs."""

    movements_mm: tuple[float, ...]
    displacements: tuple[FloatArray, ...]
    load_factors: tuple[float, ...]

    def at(self, movement_mm: float) -> tuple[FloatArray, float]:
        """On the curve through the three nearest states, also a little past the last."""
        near = sorted(
            range(len(self.movements_mm)),
            key=lambda k: abs(self.movements_mm[k] - movement_mm),
        )[:3]
        u, factor = np.zeros_like(self.displacements[0]), 0.0
        for k in near:
            here = self.movements_mm[k]
            share = math.prod(
                (movement_mm - self.movements_mm[j]) / (here - self.movements_mm[j])
                for j in near
                if j != k
            )
            u += share * self.displacements[k]
            factor += share * self.load_factors[k]
        return u, factor

    def then(self, movement_mm: float, part: YieldedPart) -> Way:
        return Way(
            (*self.movements_mm, movement_mm),
            (*self.displacements, part.displacement),
            (*self.load_factors, part.load_factor),
        )

    def up_to(self, count: int) -> Way:
        """The first states."""
        return Way(
            self.movements_mm[:count],
            self.displacements[:count],
            self.load_factors[:count],
        )

    def on(self, mine: YieldingBody3D, other: YieldingBody3D) -> Way:
        """The same on another mesh of the part."""
        where = TetMeshInterpolator.from_arrays(mine.curved_nodes, mine.solid.cells)
        found = where.nearest(other.curved_nodes)
        return replace(
            self,
            displacements=tuple(
                where.interpolate(u.reshape(-1, 3), *found).reshape(-1)
                for u in self.displacements
            ),
        )


class YieldPath3D(EnergyPath3D[YieldingBody3D]):
    """The path of a metal part while its loads move on, until it is torn."""

    _growth_per_step = 0.5

    def __init__(
        self,
        body: YieldingBody3D,
        config: CrackGrowthConfig | None = None,
        *,
        guide: Way | None = None,
        largest_step_mm: float = math.inf,
    ) -> None:
        """``guide``: about how the part moves until it tears, as from a coarser mesh.

        With it the steps can be longer.
        """
        super().__init__(body, config)
        self.part = body.at_rest()
        #: Every state solved so far.
        self.way = Way((0.0,), (self.part.displacement,), (0.0,))
        self._guide = guide
        self._largest_step = largest_step_mm
        self._corrections = 0

    def state(self, load_factor: float | None = None) -> BodyState:
        if load_factor is not None and load_factor != self.part.load_factor:
            raise ValueError(
                "metal that yields is only solved at the loads of the path"
            )
        return self.body.state(self.part, self.damage)

    def _carry_displacement(self, body: YieldingBody3D, parents: IntArray) -> None:
        raise NotImplementedError("what yielded metal remembers stays on its mesh")

    def _last_in_balance(self) -> CrackPoint | None:
        """Work that opens a tear is not counted, so only up to there."""
        whole = [p for p in self.points if p.largest_damage < TORN]
        return whole[-1] if whole else None

    @property
    def finished(self) -> bool:
        """The share asked for counts once there is a tear.

        A part that necks carries less before it tears, and where it does is wanted too.
        """
        peak = self.peak
        if peak is None:
            return False
        now, share = self.points[-1], self.config.follow_until
        if now.largest_damage < TORN:
            share = min(share, _LEFT_OF_A_NECK)
        return now.load_n <= share * peak.load_n

    # -- a step ------------------------------------------------------------------------------

    def _shortest(self) -> float:
        """A tear that runs by itself is not worth ever shorter steps."""
        if not self.points or self.points[-1].largest_damage < TORN:
            return super()._shortest()
        if self.peak_passed:
            return self._step
        return max(super()._shortest(), _TOO_SHORT * self.way.movements_mm[-1])

    def _target(self) -> float:
        """How far the loads move with the next step."""
        return self.way.movements_mm[-1] + self._step

    def _set_off(self) -> bool:
        """Up to where the metal begins to yield. Until there one step does."""
        body = self.body
        tiny = 1.0e-6 * float(np.max(np.ptp(body.nodes, axis=0)))
        part, off = body.equilibrium(
            self.part, self.part, self.damage, tiny, tolerance=1.0e-4, corrections=6
        )
        most = float(np.max(body.stresses(part.assembly)[1]))
        if not math.isfinite(off) or not most > 0.0:
            self._trace.start(0.0)
            self._stop(StopCause.DIVERGED, "the part can not be solved")
            return False
        scale = body.metal.hardening.yield_stress_mpa / most
        self._step = min(scale * tiny, self._largest_step)
        scale = self._step / tiny
        self._start = replace(
            part,
            displacement=scale * part.displacement,
            load_factor=scale * part.load_factor,
        )
        return True

    def _ahead(self, movement_mm: float) -> YieldedPart:
        """About where the part is after the step, to start from."""
        guide, now = self._guide, self.part
        if guide is not None and movement_mm <= guide.movements_mm[-1]:
            u, factor = guide.at(movement_mm)
            was, factor_was = guide.at(self.way.movements_mm[-1])
            u = now.displacement + u - was
            factor += now.load_factor - factor_was
        elif not self.points:
            return self._start
        else:
            u, factor = self.way.at(movement_mm)
        return replace(now, displacement=u, load_factor=factor)

    def _solve(self, energy: float) -> bool:
        config, body, movement = self.config, self.body, energy
        floor = d = self.damage
        part = self._ahead(movement)
        turns = TurnAccelerator(onward=True)
        for turn in range(1, config.max_turns + 1):
            if self._out_of_time():
                return False
            part, off = body.equilibrium(
                self.part,
                part,
                d,
                movement,
                tolerance=config.force_tolerance * (0.1 if turn == 1 else 1.0),
                corrections=_CORRECTIONS,
                halves=turn == 1,
                stop_at=config.stop_at,
            )
            if turn == 1:
                self._corrections = body.corrections
            if not off <= _FAR_FROM_BALANCE:
                return False
            if turn == 1 and self._too_far(part, movement):
                return self._solve(self._target())
            new = body.damage_for(body.opening(part), d, floor, drive=1.0)
            if not new.converged:
                return False
            change = body.damage_change(d, new.damage)
            self._trace.residual(
                max(change / config.damage_tolerance, off / config.force_tolerance), 1.0
            )
            self._trace.change(change)
            if change <= config.damage_tolerance and off <= config.force_tolerance:
                self._keep(part, new.damage, movement, turn)
                return True
            further = turns.next(d, new.damage, floor) - d
            d = d + np.clip(further, -_GROWTH_PER_TURN, _GROWTH_PER_TURN)
        return False

    def _too_far(self, part: YieldedPart, movement_mm: float) -> bool:
        """The tear starts well before the end of this step. Makes the step shorter then.

        Where a tear runs through at once, the highest load is the one just before it.
        """
        step = movement_mm - self.way.movements_mm[-1]
        whole = float(np.max(self.damage)) < TORN
        if not whole or step <= _CLOSE_ENOUGH * movement_mm:
            return False
        was, used = self._most_used(self.part), self._most_used(part)
        enough = 1.0 + self._half_open
        if used <= enough:
            return False
        share = (enough - was) / (used - was)
        self._step = max(
            min(max(share, 0.2), 0.8) * step, 0.5 * _CLOSE_ENOUGH * movement_mm
        )
        return True

    def _most_used(self, part: YieldedPart) -> float:
        """Largest share of the critical work that was done where the part may tear."""
        return float(
            np.max(self.body.ductility_used(part)[~self.body.intact], initial=0.0)
        )

    @property
    def _half_open(self) -> float:
        """Work beyond the critical one, over that, which opens the damage about half."""
        return 0.5 * self.body.law.surface_density / self.body.metal.critical_work_mpa

    def _keep(
        self, part: YieldedPart, damage: FloatArray, movement_mm: float, turns: int
    ) -> None:
        """Write down a solved step, and choose the next one."""
        body, before = self.body, self.part
        load = body.carried(part)
        work = 0.5 * load * movement_mm
        if self.points:
            last = self.points[-1]
            work = last.work_n_mm + 0.5 * (load + last.load_n) * (
                movement_mm - last.displacement_mm
            )
        self._energy = body.crack_size(damage)
        taken = self._energy - self._start_energy
        grown = float(np.max(damage - self.damage))
        step = movement_mm - self.way.movements_mm[-1]
        self.part, self.damage = part, damage
        self.way = self.way.then(movement_mm, part)
        self._write(
            CrackPoint(
                load_factor=part.load_factor,
                load_n=load,
                displacement_mm=movement_mm,
                crack_energy_n_mm=taken,
                crack_area_mm2=self._area(damage, taken),
                elastic_energy_n_mm=part.assembly.free_energy,
                work_n_mm=work,
                largest_damage=float(np.max(damage)),
                turns=turns,
                plastic_work_n_mm=part.plastic_work_n_mm,
            )
        )
        self._trace.accept(self._highest_factor)
        longer = min(
            2.0 if self._guide is None else 3.0,
            _CORRECTIONS_WANTED / max(self._corrections, 1),
            15.0 / turns,
            self._growth_per_step / max(grown, 1.0e-6),
            self._longer_by_work(before, part),
        )
        self._step = min(step * max(longer, 0.2), self._largest_step)

    def _longer_by_work(self, before: YieldedPart, now: YieldedPart) -> float:
        """How much longer the next step may be, by the work that the last one did.

        The step that first goes beyond the critical work does so by what opens the damage
        about half. After that it is the damage that says how long a step may be.
        """
        body = self.body
        was, used = (float(np.max(body.ductility_used(p))) for p in (before, now))
        most = _WORK_PER_STEP if self._guide is None else _WORK_PER_STEP_GUIDED
        most_used = self._most_used(now)
        if most_used >= 1.0:
            return math.inf
        if most_used > 0.0:
            most = min(most, 1.0 + self._half_open - most_used)
        return most / max(used - was, 1.0e-9)


__all__ = (
    "DUCTILITY_FIELD",
    "PLASTIC_STRAIN_FIELD",
    "TORN",
    "Way",
    "YieldPath3D",
    "YieldedPart",
    "YieldingBody3D",
)
