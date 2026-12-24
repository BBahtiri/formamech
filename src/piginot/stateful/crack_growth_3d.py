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
from collections.abc import Sequence
from typing import Final

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]

from piginot.contracts.convergence import StopCause
from piginot.fem.backend_3d import DirichletBC3D, TractionBC3D
from piginot.fem.linear_solvers import DisplacementUnknowns, TangentSequence
from piginot.fem.tangent_assembly_3d import ElementSums, TangentPattern3D
from piginot.geometry.mesh3d import CanonicalMesh3D
from piginot.geometry.refinement_3d import carry_over
from piginot.stateful.crack_damage_3d import (
    BodyState,
    DamagedMesh3D,
    DamageStep,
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

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

#: Damage up to which a part moves nearly as if it were whole.
_NEARLY_WHOLE: Final = 0.1
#: How often the load is raised at most to find a place with that much.
_LOOKS_AHEAD: Final = 12


class CrackingBody3D(DamagedMesh3D):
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
        super().__init__(mesh, law, intact)
        mesh.validate_incompressibility_locking(law.poisson_ratio)
        n = len(self.nodes)
        held, moved = held_and_moved(mesh, dirichlet_bcs)
        for node, axis in held_nodes:
            held[3 * node + "xyz".index(axis)] = True
        self.free = np.nonzero(~held)[0]
        if not len(self.free) or not np.any(held):
            raise ValueError("a part needs supports, and something that can move")
        self.moved = moved
        #: Forces at ``f = 1``.
        self.load, self.unit_load_n = load_on(mesh, traction_bcs)
        self.by_force = bool(np.any(self.load[self.free]))
        if self.by_force == bool(np.any(moved)):
            raise ValueError("give either loads or supports that move, not both")
        self._pattern = TangentPattern3D.from_cells(self.cells, n)
        self.direct_up_to = (
            TangentSequence.DIRECT_UP_TO if direct_up_to is None else direct_up_to
        )
        self._tangents = TangentSequence(
            DisplacementUnknowns(self.nodes, self.free), direct_up_to=direct_up_to
        )
        self.linear_solves = 0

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

    def state(self, displacement: FloatArray, damage: FloatArray) -> BodyState:
        """What there is to see of the part with this displacement."""
        strain = self.strain(displacement)
        stress = self.law.stress(strain, self.stiffness_left(damage))
        mean = np.trace(stress, axis1=1, axis2=2) / 3.0
        rest = stress - mean[:, None, None] * np.eye(3)
        opens = self.at_nodes(self.law.opening_energy(strain) * self.volumes)
        return BodyState(
            displacement_mm=displacement.reshape(-1, 3),
            von_mises_mpa=np.sqrt(1.5 * np.sum(rest**2, axis=(1, 2))),
            opening_mpa=opens / self.at_nodes(self.volumes),
            min_det_f=float(1.0 + np.min(np.trace(strain, axis1=1, axis2=2))),
        )

    def force_scale(self, displacement: FloatArray, damage: FloatArray) -> float:
        """The largest forces that should balance, as :meth:`imbalance` counts them."""
        forces, _ = self.internal_forces(displacement, damage, with_tangent=False)
        return max(float(np.linalg.norm(forces)), float(np.linalg.norm(self.load)))


class CrackPath3D(EnergyPath3D[CrackingBody3D]):
    """The path of a crack through a stiff and brittle part."""

    def __init__(
        self,
        body: CrackingBody3D,
        config: CrackGrowthConfig | None = None,
        *,
        cracked: FloatArray | None = None,
        long_first_step: bool = False,
    ) -> None:
        """``cracked``: damage of the part at the start, 1 where it is cracked already.
        ``long_first_step``: the first step goes on until a place has taken some damage,
        and does not end as soon as the damage sets off. See :attr:`began_past_peak`.
        """
        super().__init__(body, config, cracked=cracked)
        self._long_first_step = long_first_step
        self.displacement: FloatArray = body.moved.copy()  # at f = 1
        #: Square of the load factor.
        self._drive = 0.0

    @property
    def began_past_peak(self) -> bool:
        """The highest load so far is that of a long first step, so it may be higher.

        Where the stress is even, a part breaks as soon as its damage sets off. The highest
        load is on the way of a long first step then, and takes short ones to be found.
        """
        return (
            self._long_first_step
            and len(self.points) > 1
            and self.peak is self.points[0]
        )

    def state(self, load_factor: float | None = None) -> BodyState:
        factor = self.points[-1].load_factor if load_factor is None else load_factor
        return self.body.state(factor * self.displacement, self.damage)

    def _carry_displacement(self, body: CrackingBody3D, parents: IntArray) -> None:
        self.displacement = carry_over(
            self.displacement.reshape(-1, 3), parents
        ).reshape(-1)

    def rest_at(self, load_factor: float) -> bool:
        """Solve the part under a load that does not take its crack on, and no more."""
        self._trace.start(0.0)
        self.displacement, off = self.body.equilibrium(
            self.displacement,
            self.damage,
            tolerance=1.0e-2 * self.config.force_tolerance,
            corrections=25,
        )
        self._trace.residual(off / self.config.force_tolerance, 1.0)
        if off > self.config.force_tolerance:
            self._stop(StopCause.DIVERGED, "the part can not be solved")
            return False
        self._write_at_rest(load_factor)
        self._trace.accept(1.0)
        self._trace.complete()
        self._ended = True
        return True

    def _write_at_rest(self, load_factor: float, cycles: float = 0.0) -> None:
        """Write down the part as it is now, under a load."""
        body = self.body
        stored = body.elastic_energy(self.displacement, self.damage)[0]
        load = load_factor * body.unit_load_n
        if not body.by_force:
            load = 2.0 * load_factor * stored / float(np.max(np.abs(body.moved)))
        elastic = load_factor**2 * stored
        self.points.append(
            CrackPoint(
                load_factor=load_factor,
                load_n=load,
                displacement_mm=2.0 * elastic / load,
                crack_energy_n_mm=0.0,
                crack_area_mm2=0.0,
                elastic_energy_n_mm=elastic,
                work_n_mm=elastic,
                largest_damage=float(np.max(self.damage)),
                cycles=cycles,
            )
        )

    def _set_off(self) -> bool:
        body, tolerance = self.body, self.config.force_tolerance
        u, off = body.equilibrium(
            self.displacement,
            self.damage,
            tolerance=1.0e-2 * tolerance,
            corrections=25,
        )
        if off > tolerance:
            self._trace.start(0.0)
            self._stop(StopCause.DIVERGED, "the uncracked part can not be solved")
            return False
        self.displacement = u
        return self._first_step(body.elastic_energy(u, self.damage)[1])

    def _first_step(self, opening: FloatArray) -> bool:
        """Find where the crack sets off, and how long the first step is."""
        body = self.body
        self._drive = self._onset(opening)
        if not math.isfinite(self._drive):
            self._trace.start(0.0)
            self._stop(StopCause.REFUSED, "no load on this part opens a crack")
            return False
        damage, drive = self.damage, self._drive
        for _ in range(_LOOKS_AHEAD if self._long_first_step else 1):
            drive *= 1.3
            ahead = body.damage_for(opening, damage, self.damage, drive=drive)
            taken = float(np.max(ahead.damage - self.damage))
            if self._step and (taken > _NEARLY_WHOLE or not ahead.converged):
                break
            damage = ahead.damage
            self._step = body.crack_size(damage) - self._energy
        return True

    def _damage_for(
        self, opening: FloatArray, damage: FloatArray, last: DamageStep, energy: float
    ) -> DamageStep:
        """The damage of a turn, from that of the turn before."""
        return self.body.damage_for(
            opening, damage, self.damage, drive=last.drive, energy=energy
        )

    def _solve(self, energy: float) -> bool:
        config, body = self.config, self.body
        floor, u = self.damage, self.displacement
        d = floor
        new = DamageStep(d, self._drive, False, self._cycles_of(energy))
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
            new = self._damage_for(opening, d, new, energy)
            if not new.converged:
                return False
            change = body.damage_change(d, new.damage)
            self._trace.residual(
                max(change / config.damage_tolerance, off / config.force_tolerance), 1.0
            )
            self._trace.change(change)
            if change <= config.damage_tolerance and off <= config.force_tolerance:
                return self._accept(u, new, energy, turn)
            d = turns.next(d, new.damage, floor)
        return False

    def _cycles_of(self, energy: float) -> float:
        """About how many load cycles a step to this energy takes."""
        return 0.0

    def _cycles_after(self, new: DamageStep) -> float:
        """Load cycles since the start, with this step."""
        return 0.0

    def _taken(self, u: FloatArray, new: DamageStep, energy: float) -> float:
        """Energy that the crack has taken since the start."""
        return energy - self._start_energy

    def _accept(
        self, u: FloatArray, new: DamageStep, energy: float, turns: int
    ) -> bool:
        """Keep a solved step. ``False`` when it is not one of this path."""
        body, damage, drive = self.body, new.damage, new.drive
        factor = math.sqrt(drive)
        stored, _ = body.elastic_energy(u, damage)
        elastic = drive * stored
        if body.by_force:
            load = factor * body.unit_load_n
        else:
            load = 2.0 * factor * stored / float(np.max(np.abs(body.moved)))
        moved = 2.0 * elastic / load if load > 0.0 else 0.0
        taken = self._taken(u, new, energy)
        if self.points:
            before = self.points[-1]
            work = before.work_n_mm + 0.5 * (load + before.load_n) * (
                moved - before.displacement_mm
            )
        else:
            # Elastic up to here, but for what the crack took on the way.
            work = 0.5 * load * moved + taken
        softer = self._write(
            CrackPoint(
                load_factor=factor,
                load_n=load,
                displacement_mm=moved,
                crack_energy_n_mm=taken,
                crack_area_mm2=self._area(damage, taken),
                elastic_energy_n_mm=elastic,
                work_n_mm=work,
                largest_damage=float(np.max(damage)),
                turns=turns,
                cycles=self._cycles_after(new),
            )
        )
        grown = float(np.max(damage - self.damage))
        self.displacement, self.damage = u, damage
        self._drive, self._energy = drive, energy
        self._choose_next(grown, softer, turns)
        return True


__all__ = (
    "CrackGrowthConfig",
    "CrackPath3D",
    "CrackPoint",
    "CrackingBody3D",
    "DamageStep",
    "TurnAccelerator",
)
