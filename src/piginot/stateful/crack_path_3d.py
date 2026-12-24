"""The way of a crack through a part, a step of crack energy at a time.

:class:`EnergyPath3D` is what every such path has in common: its solved points, how long a
step is, and what happens when one can not be solved. What a step *is* depends on the
material: :class:`~piginot.stateful.crack_growth_3d.CrackPath3D` follows a stiff and brittle
part, :class:`~piginot.stateful.crack_tearing_3d.TearPath3D` one of rubber, and
:class:`~piginot.stateful.crack_yielding_3d.YieldPath3D` one of metal that yields first.
"""

from __future__ import annotations

import math
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Final, Generic, TypeVar

import numpy as np
from numpy.typing import NDArray

from piginot.contracts.convergence import (
    ConvergenceRecorder,
    ConvergenceReport,
    StopCause,
)
from piginot.geometry.refinement_3d import carry_over
from piginot.stateful.crack_damage_3d import BodyState, DamagedMesh3D
from piginot.stateful.crack_models import CrackModel

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

#: Earlier turns that Anderson's acceleration looks back on.
_MEMORY: Final = 8

BodyT = TypeVar("BodyT", bound=DamagedMesh3D)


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
    #: takes a seventh of its damage (a quarter under load cycles).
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
    #: Load cycles so far, in :class:`~piginot.stateful.crack_fatigue_path_3d.FatiguePath3D`.
    cycles: float = 0.0
    #: In :class:`~piginot.stateful.crack_yielding_3d.YieldPath3D`.
    plastic_work_n_mm: float = 0.0


@dataclass(slots=True)
class TurnAccelerator:
    """Anderson's acceleration of ``d -> G(d)``."""

    #: Never go back against the way that the last turn went. Where the damage of a tear
    #: jumps, the acceleration may lead back to none at all, again and again.
    onward: bool = False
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
        ahead = np.clip(new - (by_point + by_change) @ weights, floor, 1.0)
        if self.onward and float((ahead - d) @ change) <= 0.0:
            self.points.clear()
            self.changes.clear()
            return new
        return np.asarray(ahead)


class EnergyPath3D(ABC, Generic[BodyT]):
    """Takes a crack from step to step with :meth:`advance`."""

    #: Damage that a point takes in a step.
    _growth_per_step = 0.15

    def __init__(
        self,
        body: BodyT,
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
        self.points: list[CrackPoint] = []
        self._start_energy = body.crack_size(damage)
        self._energy = self._start_energy
        #: Crack energy of the next step. 0 until the crack has set off.
        self._step = 0.0
        self._trace = ConvergenceRecorder("crack-path")
        self._step_mark = 0
        self._ended = False
        #: Why the path ended after its highest load but before the goal of the config.
        self.ended_early: str | None = None
        self._t0 = time.perf_counter()

    # -- what depends on the material --------------------------------------------------------

    @abstractmethod
    def state(self, load_factor: float | None = None) -> BodyState:
        """The part at its last solved point. ``load_factor``: under another load."""

    @abstractmethod
    def _set_off(self) -> bool:
        """Take the load to where the crack sets off, and choose the first step."""

    @abstractmethod
    def _solve(self, energy: float) -> bool:
        """Solve the step that takes the crack to ``energy``, and keep it."""

    @abstractmethod
    def _carry_displacement(self, body: BodyT, parents: IntArray) -> None:
        """Bring the displacement to a finer mesh. ``self.body`` is still the old one."""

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
    def began_past_peak(self) -> bool:
        """The first step went past the highest load, so this path does not have it."""
        return False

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
        last = self._last_in_balance()
        wrong: float | None = None
        if last is not None and last.work_n_mm > 0.0:
            kept = (
                last.elastic_energy_n_mm
                + last.crack_energy_n_mm
                + last.plastic_work_n_mm
            )
            wrong = abs(last.work_n_mm - kept) / last.work_n_mm
        if self.finished or self.ended_early is not None:
            self._trace.complete()
        return self._trace.report(
            returns_last_solved_state=True,
            irreversibility_violations=0,
            energy_balance_error_rel=wrong,
        )

    def _last_in_balance(self) -> CrackPoint | None:
        """The last point at which all the work can be accounted for."""
        return self.points[-1] if self.points else None

    def move_to(self, body: BodyT, parents: IntArray) -> None:
        """Go on with the same part on a finer mesh.

        ``parents``: from :func:`~piginot.geometry.refinement_3d.refine_with_parents`.
        """
        if len(body.nodes) != len(self.damage) + len(parents):
            raise ValueError("the finer mesh does not belong to the present one")
        self.damage = np.clip(carry_over(self.damage, parents), 0.0, 1.0)
        self.damage_at_start = np.minimum(
            carry_over(self.damage_at_start, parents), self.damage
        )
        self._carry_displacement(body, parents)
        # The same field takes a little less energy when its elements are cut.
        before, self._energy = self._energy, body.crack_size(self.damage)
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
        self._step_mark = self._trace.mark()
        if not self._may_go_on():
            return False
        if not self._step and not self._set_off():
            return False
        shortest = self._shortest()
        self._trace.start(self._highest_factor)
        while True:
            if self._solve(self._target()):
                return True
            if self._ended:
                return False
            self._step *= 0.4
            if self._step < shortest:
                self._stop(
                    StopCause.MAX_ITER,
                    f"step {len(self.points) + 1} did not settle in {self.config.max_turns} "
                    "turns between displacement and damage, however short it was made",
                )
                return False
            self._trace.cutback()

    def _shortest(self) -> float:
        """The next step is given up rather than made shorter than this."""
        return 1.0e-3 * self._step

    def _target(self) -> float:
        """Where the next step leads: how much energy the crack has taken then."""
        return self._energy + self._step

    def _may_go_on(self) -> bool:
        """There are steps and time left."""
        if self._ended or len(self.points) >= self.config.max_steps:
            self._stop(
                StopCause.LOAD_LIMITED, f"{self.config.max_steps} steps were solved"
            )
            return False
        return not self._out_of_time()

    def _write(self, point: CrackPoint) -> float:
        """Write down a solved step. Returns how much softer the part has become in it."""
        before = self.points[-1] if self.points else None
        self.points.append(point)
        if before is None or not point.load_n > 0.0:
            return 0.0
        return (
            point.displacement_mm
            / point.load_n
            * before.load_n
            / before.displacement_mm
            - 1.0
        )

    def _choose_next(self, grown: float, softer: float, turns: int) -> None:
        """How long the next step is, after one that took so many turns."""
        self._trace.accept(self._highest_factor)
        longer = min(self._longer(grown, softer), 15.0 / turns)
        self._step *= min(max(longer, 0.4), 4.0)

    def _longer(self, grown: float, softer: float) -> float:
        """How much longer the next step may be than the last one.

        In that one a point took the damage ``grown``, and the part got ``softer``.
        """
        return min(
            self.config.softening_per_step / max(softer, 1.0e-6),
            self._growth_per_step / max(grown, 1.0e-6),
        )

    def _area(self, damage: FloatArray, taken: float) -> float:
        """Area of the crack since the start, by the energy that it took."""
        return taken / self.body.law.toughness_n_per_mm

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
    "BodyT",
    "CrackGrowthConfig",
    "CrackPoint",
    "EnergyPath3D",
    "TurnAccelerator",
)
