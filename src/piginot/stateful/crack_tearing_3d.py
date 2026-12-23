r"""Following a tear through a rubber part that stretches far.

The same crack as in :mod:`~piginot.stateful.crack_growth_3d`: a step says how much energy
it takes, and the load comes out. What differs is the part around it. At large strains the
displacement is not the load times that at ``f = 1``, so every turn of a step also moves the
load, until the damage of the wanted energy is in balance at just that load.

The displacement is quadratic in each tetrahedron and the damage linear, on the same
corners. Linear displacements could not keep the volume that rubber keeps, and would have to
be far finer where a tear opens to several times its length.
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
from piginot.fem.backend_3d import (
    DirichletBC3D,
    TorchFemBackend3D,
    TractionBC3D,
    _tet_quadrature,
)
from piginot.fem.linear_solvers import DisplacementUnknowns, TangentSequence
from piginot.fem.tangent_assembly_3d import ElementSums, TangentPattern3D
from piginot.geometry.mesh3d import CanonicalMesh3D, elevate_to_tet10
from piginot.geometry.point_location_3d import TetMeshInterpolator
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
from piginot.stateful.crack_rubber import CrackedRubber

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

#: Unknowns up to which the equations are solved with the factors of an earlier step.
_KEEP_FACTORS: Final = 90_000
#: Corrections of the displacement in a turn.
_CORRECTIONS: Final = 8
#: How much a linear solve lowers the imbalance.
_ACCURACY: Final = 1.0e-2
#: No place is squeezed to less than this share of its volume in one correction that also
#: moves the supports.
_SQUEEZE: Final = 0.6
#: Strain that the first load gives the part, and how much it may add in a step.
_FIRST_STRAIN: Final = 0.1
_MORE_LOAD: Final = 0.6
#: A tear that is this close to going on, by the square of the load, goes on.
_SETS_OFF: Final = 1.05
#: The load follows the energy that opens the crack with this power, and by no more than
#: this share in a turn.
_POWER: Final = 0.4
_LARGEST_MOVE: Final = 0.07


class TearingBody3D(DamagedMesh3D):
    """A meshed rubber part, held and loaded, whose stiffness a tear takes away."""

    def __init__(
        self,
        mesh: CanonicalMesh3D,
        rubber: CrackedRubber,
        law: CrackLaw,
        *,
        dirichlet_bcs: Sequence[DirichletBC3D],
        traction_bcs: Sequence[TractionBC3D] = (),
        intact: NDArray[np.bool_] | None = None,
        direct_up_to: int | None = None,
    ) -> None:
        """``law`` says what the tear costs. How stiff the part is comes from ``rubber``.

        ``mesh``: a TET4 mesh. The displacement gets nodes at the middle of its edges too.
        """
        super().__init__(mesh, law, intact)
        self.rubber = rubber
        curved = elevate_to_tet10(mesh)
        #: Of the displacement. The first nodes are those of the mesh.
        self.curved_nodes = np.asarray(curved.nodes, dtype=np.float64)
        self.curved_cells, self._slopes, self._weights, _ = (
            TorchFemBackend3D()._element_geometry(curved)
        )
        places, _ = _tet_quadrature(curved.cell_type)
        #: Of the four corners at each point where the law is asked, ``(q, 4)``.
        self._shares = np.column_stack((1.0 - places.sum(axis=1), places))
        held, self.moved = held_and_moved(curved, dirichlet_bcs)
        self.free = np.nonzero(~held)[0]
        if not len(self.free) or not np.any(held):
            raise ValueError("a part needs supports, and something that can move")
        self.load, self.unit_load_n = load_on(curved, traction_bcs)
        self.by_force = bool(np.any(self.load[self.free]))
        if self.by_force == bool(np.any(self.moved)):
            raise ValueError("give either loads or supports that move, not both")
        self._pattern = TangentPattern3D.from_cells(
            self.curved_cells, len(self.curved_nodes)
        )
        self._tangents = TangentSequence(
            DisplacementUnknowns(self.curved_nodes, self.free),
            direct_up_to=direct_up_to,
            # A multigrid needs dozens of iterations where the volume hardly changes.
            keep_factors_up_to=_KEEP_FACTORS,
        )
        self.linear_solves = 0

    def _stretched(self, displacement: FloatArray) -> torch.Tensor:
        """Gradient of the displacement at every point, ``(e, q, 3, 3)``."""
        moved = displacement.reshape(-1, 3)[self.curved_cells]
        return torch.from_numpy(np.einsum("eni,eqnj->eqij", moved, self._slopes))

    def stiffness_left(self, damage: FloatArray) -> torch.Tensor:
        """What the damage leaves of the stiffness at every point, ``(e, q)``."""
        left = self.law.degradation(damage[self.cells] @ self._shares.T)[0]
        return torch.from_numpy(np.minimum(left, 1.0))

    def elastic_energy(
        self, displacement: FloatArray, damage: FloatArray
    ) -> tuple[float, FloatArray, float]:
        """Stored energy (N mm), the part of each node that opens a crack, and the
        smallest change of volume. The energy is infinite where the last is not positive.
        """
        found = self.rubber.energy(
            self._stretched(displacement), self.stiffness_left(damage)
        )
        smallest = float(found.det_f.min())
        if not found.admissible:
            return math.inf, np.zeros(len(self.nodes)), smallest
        weights = torch.from_numpy(self._weights)
        opens = (found.opening_mpa * weights).numpy() @ self._shares
        opening = np.bincount(
            self.cells.reshape(-1), opens.reshape(-1), len(self.nodes)
        )
        stored = float((found.stored_mpa * weights).sum())
        return stored, np.asarray(opening, dtype=np.float64), smallest

    def internal_forces(
        self, displacement: FloatArray, damage: FloatArray, *, with_tangent: bool
    ) -> tuple[FloatArray, csr_matrix | None]:
        sums = ElementSums(
            self.curved_cells, self._slopes, self._weights, self._pattern
        )
        gradient = self._stretched(displacement)
        left = self.stiffness_left(damage)
        for part in sums.slices():
            sums.add(
                part,
                *self.rubber.stress(
                    gradient[part], left[part], with_tangent=with_tangent
                ),
            )
        return sums.force(), sums.matrix() if with_tangent else None

    def equilibrium(
        self,
        displacement: FloatArray,
        damage: FloatArray,
        factor: float,
        *,
        tolerance: float,
        corrections: int = _CORRECTIONS,
    ) -> tuple[FloatArray, float]:
        """Displacement at the load factor, and how far it is from balance.

        That is the force out of balance over the largest forces that should balance.
        """
        u, free, load = displacement, self.free, factor * self.load
        ahead = factor * self.moved - u
        ahead[free] = 0.0
        to_move = bool(np.max(np.abs(ahead)) > 1.0e-14)
        off = math.inf
        stored, _, smallest = self.elastic_energy(u, damage)
        for k in range(corrections + 1):
            forces, _ = self.internal_forces(u, damage, with_tangent=False)
            size = max(float(np.linalg.norm(forces)), float(np.linalg.norm(load)))
            out = float(np.linalg.norm((load - forces)[free]))
            off = out / size if size > 0.0 else out
            if (off <= tolerance and not to_move) or k == corrections:
                break
            _, tangent = self.internal_forces(u, damage, with_tangent=True)
            assert tangent is not None
            rest = (load - forces)[free]
            if to_move:
                rest -= tangent[free] @ ahead
            step = ahead.copy() if to_move else np.zeros_like(u)
            step[free], report = self._tangents.solve(
                tangent[free][:, free], rest, rtol=_ACCURACY, is_symmetric=True
            )
            self.linear_solves += 1
            if not report.converged or not np.all(np.isfinite(step)):
                return u, math.inf
            if not to_move and float(rest @ step[free]) < 0.0:
                step = -step  # far from balance, the tangent may point uphill
            before, share = stored - float(load @ u), 1.0
            for _ in range(12):
                there = u + share * step
                stored, _, now = self.elastic_energy(there, damage)
                if to_move:
                    good = math.isfinite(stored) and now > _SQUEEZE * min(smallest, 1.0)
                else:
                    good = stored - float(load @ there) <= before + 1e-9 * abs(before)
                if good:
                    break
                share *= 0.5
            else:  # no step this way lowers the energy: this is as near as it comes
                return u, math.inf if to_move else off
            u, smallest = there, now
            if to_move:
                ahead = (1.0 - share) * ahead
                to_move = share < 1.0
        return u, math.inf if to_move else off

    def carried(self, displacement: FloatArray, damage: FloatArray) -> float:
        """Force (N) with which the part holds against the supports that move it."""
        forces, _ = self.internal_forces(displacement, damage, with_tangent=False)
        return float(forces @ self.moved) / float(np.max(np.abs(self.moved)))

    def state(self, displacement: FloatArray, damage: FloatArray) -> BodyState:
        """What there is to see of the part with this displacement. Stresses are true."""
        gradient = self._stretched(displacement)
        left = self.stiffness_left(damage)
        stress, _ = self.rubber.stress(gradient, left, with_tangent=False)
        f, _ = self.rubber.strained(gradient, left)
        det_f = torch.linalg.det(f)
        cauchy = (stress @ f.transpose(-1, -2) / det_f[..., None, None]).numpy()
        rest = cauchy - np.trace(cauchy, axis1=2, axis2=3)[
            ..., None, None
        ] / 3.0 * np.eye(3)
        mises = np.sqrt(1.5 * np.sum(rest**2, axis=(2, 3)))
        _, opens, smallest = self.elastic_energy(displacement, damage)
        return BodyState(
            displacement_mm=displacement.reshape(-1, 3)[: len(self.nodes)],
            von_mises_mpa=np.sum(mises * self._weights, axis=1) / self.volumes,
            opening_mpa=opens / self.at_nodes(self.volumes),
            min_det_f=smallest,
        )


class TearPath3D(EnergyPath3D[TearingBody3D]):
    """The path of a tear through a rubber part.

    :meth:`advance` first raises the load, a step at a time, until the tear sets off.
    """

    _growth_per_step = 0.5

    def __init__(
        self,
        body: TearingBody3D,
        config: CrackGrowthConfig | None = None,
        *,
        cracked: FloatArray | None = None,
    ) -> None:
        """``cracked``: damage of the part at the start, 1 where it is cut already."""
        super().__init__(body, config, cracked=cracked)
        #: At the last solved load, of all nodes of the quadratic elements.
        self.displacement: FloatArray = np.zeros(3 * len(body.curved_nodes))
        self._factor = 0.0
        self._next_factor = 0.0
        #: How much the load goes up in a step before the tear sets off.
        self._more = 0.0

    def state(self, load_factor: float | None = None) -> BodyState:
        if load_factor is not None and load_factor != self._factor:
            raise ValueError("rubber is only solved at the loads of the path")
        return self.body.state(self.displacement, self.damage)

    def _carry_displacement(self, body: TearingBody3D, parents: IntArray) -> None:
        before = self.body
        where = TetMeshInterpolator.from_arrays(
            before.curved_nodes, before.curved_cells
        )
        self.displacement = where.interpolate(
            self.displacement.reshape(-1, 3), *where.nearest(body.curved_nodes)
        ).reshape(-1)

    # -- before the tear goes on -------------------------------------------------------------

    def _set_off(self) -> bool:
        raise NotImplementedError  # the load goes up step by step instead

    def advance(self) -> bool:
        if self._step:
            return super().advance()
        self._step_mark = self._trace.mark()
        if not self._may_go_on():
            return False
        if not self.points and not self._first_load():
            return False
        self._trace.start(self._highest_factor)
        while True:
            u, off = self.body.equilibrium(
                self.displacement,
                self.damage,
                self._next_factor,
                tolerance=0.1 * self.config.force_tolerance,
                corrections=15,
            )
            if off <= self.config.force_tolerance:
                break
            if self._out_of_time():
                return False
            self._more *= 0.4
            if self._more < 1.0e-3 * self._next_factor:
                self._stop(
                    StopCause.DIVERGED,
                    f"the part can not be solved at {self._next_factor:.3g} times its "
                    "load, although the tear has not gone on",
                )
                return False
            self._trace.cutback()
            self._next_factor = self._factor + self._more
        self._trace.residual(off / self.config.force_tolerance, 1.0)
        self.displacement, self._factor = u, self._next_factor
        self._keep(self._energy, 0)
        self._trace.accept(self._highest_factor)
        self._plan()
        return True

    def _first_load(self) -> bool:
        """A load that strains the part a little, from how it moves when it is small."""
        body = self.body
        tiny = 1.0e-4
        u, off = body.equilibrium(
            self.displacement, self.damage, tiny, tolerance=1.0e-3, corrections=15
        )
        if off > 1.0e-2:
            self._trace.start(0.0)
            self._stop(StopCause.DIVERGED, "the part can not be solved")
            return False
        onset = self._onset(body.elastic_energy(u, self.damage)[1])
        if not math.isfinite(onset):
            self._trace.start(0.0)
            self._stop(StopCause.REFUSED, "no load on this part opens a crack")
            return False
        gradient = body._stretched(u)[body.stiffness_left(self.damage) > 0.5]
        strain = 0.5 * float((gradient + gradient.transpose(-1, -2)).abs().max())
        self._more = self._next_factor = tiny * min(
            _FIRST_STRAIN / strain, 0.7 * math.sqrt(onset)
        )
        return True

    def _plan(self) -> None:
        """Another load on the way up, or the first step of the tear."""
        body = self.body
        opening = body.elastic_energy(self.displacement, self.damage)[1]
        onset = self._onset(opening)
        if onset > _SETS_OFF:
            self._more = min(
                max(self._more, _MORE_LOAD * self._factor),
                (math.sqrt(onset) - 1.0) * self._factor,
            )
            self._next_factor = self._factor + self._more
            return
        first = body.damage_for(opening, self.damage, self.damage, drive=1.3 * onset)
        self._step = body.crack_size(first.damage) - self._energy

    # -- while it goes on ----------------------------------------------------------------------

    def _solve(self, energy: float) -> bool:
        config, body = self.config, self.body
        floor, u, factor = self.damage, self.displacement, self._factor
        d = floor
        turns = TurnAccelerator()
        for turn in range(1, config.max_turns + 1):
            if self._out_of_time():
                return False
            u, off = body.equilibrium(u, d, factor, tolerance=config.force_tolerance)
            if not math.isfinite(off):
                return False
            opening = body.elastic_energy(u, d)[1]
            new: DamageStep = body.damage_for(
                opening, d, floor, drive=1.0, energy=energy
            )
            if not new.converged:
                return False
            change = body.damage_change(d, new.damage)
            wrong = max(
                change / config.damage_tolerance,
                off / config.force_tolerance,
                0.5 * abs(new.drive - 1.0) / config.damage_tolerance,
            )
            self._trace.residual(wrong, 1.0)
            self._trace.change(change)
            if wrong <= 1.0:
                grown = float(np.max(new.damage - self.damage))
                self.displacement, self.damage, self._factor = u, new.damage, factor
                softer = self._keep(energy, turn)
                self._choose_next(grown, softer, turn)
                return True
            d = turns.next(d, new.damage, floor)
            factor *= min(
                max(new.drive**_POWER, 1.0 - _LARGEST_MOVE), 1.0 + _LARGEST_MOVE
            )
        return False

    def _keep(self, energy: float, turns: int) -> float:
        """Write down the state that is solved. Returns how much softer the part is."""
        body, u, factor = self.body, self.displacement, self._factor
        elastic = body.elastic_energy(u, self.damage)[0]
        if body.by_force:
            load = factor * body.unit_load_n
            moved = float(body.load @ u) / body.unit_load_n
        else:
            load = body.carried(u, self.damage)
            moved = factor * float(np.max(np.abs(body.moved)))
        self._energy = energy
        taken = energy - self._start_energy
        work = elastic  # all of it is there to be had again, before the tear goes on
        if turns:
            before = self.points[-1]
            work = before.work_n_mm + 0.5 * (load + before.load_n) * (
                moved - before.displacement_mm
            )
        return self._write(
            CrackPoint(
                load_factor=factor,
                load_n=load,
                displacement_mm=moved,
                crack_energy_n_mm=taken,
                crack_area_mm2=self._area(self.damage, taken),
                elastic_energy_n_mm=elastic,
                work_n_mm=work,
                largest_damage=float(np.max(self.damage)),
                turns=turns,
            )
        )


__all__ = ("TearPath3D", "TearingBody3D")
