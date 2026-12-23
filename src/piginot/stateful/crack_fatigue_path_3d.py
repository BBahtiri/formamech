r"""Following a crack through a part that is loaded again and again.

The load goes up to the same height in every cycle. As in
:class:`~piginot.stateful.crack_growth_3d.CrackPath3D` a step says how far the crack goes.
Here the *number of cycles* comes out, so a step takes a million cycles where the crack
creeps and a few where it hurries. There are two ways to it, by what is known of the
material (:mod:`~piginot.stateful.crack_fatigue`).

:class:`FatiguePath3D` wears the toughness out until the crack goes on, from an S-N curve.
A part without a crack gets one that way. :class:`GrowthPath3D` has a measured law for the
growth of a crack. The load at which a single pull would drive the crack on says how large
its stress intensity is, ``K = K_Ic f / f_critical``, and the law says how many cycles the
step takes at that.

At some point the crack goes on by itself: it needs no more cycles. From there on the path is
that of a single load, with the load as the unknown. Either it needs the full load again a
little later, and the cycles count on, or the load that the part still carries falls away and
it is broken.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Final

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree  # type: ignore[import-untyped]

from piginot.geometry.level_surface_3d import (
    edge_turning,
    level_surface,
    triangle_areas,
)
from piginot.geometry.refinement_3d import carry_over
from piginot.stateful.crack_fatigue import FatigueLaw, GrowthLaw
from piginot.stateful.crack_growth_3d import (
    CrackGrowthConfig,
    CrackingBody3D,
    CrackPath3D,
    DamageStep,
    TurnAccelerator,
)
from piginot.stateful.crack_loading_3d import LoadMethod, settle

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


#: Turns between displacement and damage at the first load, and the change of the damage
#: in one of them that ends it.
_TURNS_AT_FIRST: Final = 40
_SETTLED: Final = 1.0e-4


@dataclass(frozen=True, slots=True)
class _Wearing:
    """The toughness after some cycles more."""

    law: FatigueLaw
    wear: FloatArray
    #: Wear of a cycle, in the mean over the step.
    speed: FloatArray

    def left(self, cycles: float) -> tuple[FloatArray, FloatArray]:
        left, slope = self.law.toughness_left(self.wear + cycles * self.speed)
        return left, slope * self.speed


class FatiguePath3D(CrackPath3D):
    """Takes a crack from step to step with :meth:`advance`, and counts the cycles."""

    _growth_per_step = 0.25

    def __init__(
        self,
        body: CrackingBody3D,
        fatigue: FatigueLaw,
        config: CrackGrowthConfig | None = None,
        *,
        load_factor: float = 1.0,
        max_cycles: float = math.inf,
        cracked: FloatArray | None = None,
    ) -> None:
        """``load_factor``: the highest load of every cycle."""
        super().__init__(body, config, cracked=cracked)
        if not (math.isfinite(load_factor) and load_factor > 0.0):
            raise ValueError("load_factor must be finite and positive")
        self.fatigue = fatigue
        self.load_factor = load_factor
        self.max_cycles = max_cycles
        self.wear: FloatArray = np.zeros(len(body.nodes))
        self._drive = load_factor**2
        #: Wear of a cycle, with the part as it is at the end of the last step.
        self._speed: FloatArray | None = None
        self._last_speed: FloatArray = self.wear
        #: Cycles to a unit of crack energy, in the last step.
        self._cycles_to_energy = 0.0
        #: The crack goes on without another cycle.
        self.runs = False
        #: No cycle wears the part anywhere.
        self.endless = False
        self._start_area = self._open_area(self.damage)

    @property
    def cycles(self) -> float:
        return self.points[-1].cycles if self.points else 0.0

    @property
    def holds(self) -> bool:
        """The part has stood the full load so far."""
        return self.points[-1].load_factor >= self.load_factor

    @property
    def broken(self) -> bool:
        """The crack runs, and the load that the part still carries has fallen away."""
        return (
            self.runs
            and self.points[-1].load_factor
            <= self.config.follow_until * self.load_factor
        )

    @property
    def finished(self) -> bool:
        return self.broken or self.endless or self.cycles >= self.max_cycles

    def move_to(self, body: CrackingBody3D, parents: IntArray) -> None:
        super().move_to(body, parents)
        self.wear = carry_over(self.wear, parents)
        if self._speed is not None:
            self._speed = carry_over(self._speed, parents)
        body.weaken(self.fatigue.toughness_left(self.wear)[0])

    def _speed_of(
        self, opening: FloatArray, damage: FloatArray, drive: float
    ) -> FloatArray:
        """Wear of a cycle."""
        body = self.body
        density = drive * opening / body.at_nodes(body.volumes)
        return self.fatigue.wear_per_cycle(
            density * body.law.degradation(damage)[0], body.law
        )

    def _load_once(self, opening: FloatArray) -> FloatArray:
        """The first time up to the highest load, before anything has worn."""
        body, floor = self.body, self.damage
        d: FloatArray = floor
        u, turns = self.displacement, TurnAccelerator()
        for _ in range(_TURNS_AT_FIRST):
            new = body.damage_for(opening, d, floor, drive=self._drive)
            if not new.converged:
                break
            if body.damage_change(d, new.damage) <= _SETTLED:
                self.displacement, self.damage = u, new.damage
                self._energy = body.crack_size(new.damage)
                return opening
            d = turns.next(d, new.damage, floor)
            u, _ = body.equilibrium(
                u, d, tolerance=0.1 * self.config.force_tolerance, corrections=2
            )
            opening = body.elastic_energy(u, d)[1]
        self.runs = True  # more than the part holds, or hardly less
        return body.elastic_energy(self.displacement, floor)[1]

    def _first_step(self, opening: FloatArray) -> bool:
        opening = self._load_once(opening)
        body, d, law = self.body, self.damage, self.fatigue
        self._speed = speed = self._speed_of(opening, d, self._drive)
        self._write_at_rest(self.load_factor)
        # Until the toughness that is left no longer holds the crack at a point.
        opens = -self._drive * opening * body.law.degradation(d)[1]
        going = (opens > 0.0) & (speed > 0.0) & ~body.intact
        holds = np.maximum(body.surface_slope(d)[going] / opens[going], 1.0)
        cycles = law.capacity * (np.sqrt(holds) - 1.0) / speed[going]
        first = float(np.min(cycles, initial=math.inf))
        if not math.isfinite(first):
            self._ended = self.endless = True
            return False
        if first > 0.0:
            self.wear = first * speed
            body.weaken(law.toughness_left(self.wear)[0])
            self._write_at_rest(self.load_factor, cycles=first)
        after = body.damage_for(
            opening,
            d,
            d,
            drive=self._drive if first > 0.0 else 1.3 * self._drive,
            wear=_Wearing(law, self.wear, speed),
            cycles=0.3 * first,
        ).damage
        grown = float(np.max(after - d))
        self._step = body.crack_size(after) - self._energy
        self._step *= min(1.0, self._growth_per_step / grown)
        self._cycles_to_energy = max(0.3 * first, 1.0) / self._step
        return True

    def _cycles_of(self, energy: float) -> float:
        return self._cycles_to_energy * (energy - self._energy)

    def _damage_for(
        self, opening: FloatArray, damage: FloatArray, last: DamageStep, energy: float
    ) -> DamageStep:
        if self.runs:
            return super()._damage_for(opening, damage, last, energy)
        assert self._speed is not None
        now = self._speed_of(opening, damage, last.drive)
        self._last_speed = 0.5 * (self._speed + now)
        return self.body.damage_for(
            opening,
            damage,
            self.damage,
            drive=last.drive,
            energy=energy,
            wear=_Wearing(self.fatigue, self.wear, self._last_speed),
            cycles=last.cycles,
        )

    def _solve(self, energy: float) -> bool:
        for _ in range(2):
            ran = self.runs
            if super()._solve(energy):
                return True
            if self.runs == ran:
                if ran or self._out_of_time():
                    return False
                # It may not have settled because no number of cycles is right.
                self.runs = True
        return False

    def _accept(
        self, u: FloatArray, new: DamageStep, energy: float, turns: int
    ) -> bool:
        if self.runs and new.drive >= self.load_factor**2:
            self.runs = False  # it stops before that, until there were more cycles
            self._drive = self.load_factor**2
            return False
        if not self.runs and new.cycles <= 0.0:
            self.runs = True
            return False
        return super()._accept(u, new, energy, turns)

    def _cycles_after(self, new: DamageStep) -> float:
        return self.cycles + (0.0 if self.runs else new.cycles)

    def _taken(self, u: FloatArray, new: DamageStep, energy: float) -> float:
        body, d = self.body, new.damage
        before = body.surface_slope(self.damage)
        if not self.runs:
            self.wear = self.wear + new.cycles * self._last_speed
            body.weaken(self.fatigue.toughness_left(self.wear)[0])
            self._cycles_to_energy = new.cycles / (energy - self._energy)
        self._speed = self._speed_of(
            body.elastic_energy(u, d)[1], d, self.load_factor**2
        )
        step = 0.5 * float((before + body.surface_slope(d)) @ (d - self.damage))
        return (self.points[-1].crack_energy_n_mm if self.points else 0.0) + step

    def _area(self, damage: FloatArray, taken: float) -> float:
        return self._open_area(damage) - self._start_area

    def _open_area(self, damage: FloatArray) -> float:
        return open_area_mm2(self.body, damage)


def cycle_by_cycle(
    body: CrackingBody3D,
    fatigue: FatigueLaw,
    cycles: int,
    *,
    load_factor: float = 1.0,
    cracked: FloatArray | None = None,
) -> FloatArray:
    """Solve every single load cycle, and return the crack area (mm^2) after each.

    For lives of some hundred cycles, and to check :class:`FatiguePath3D`, which takes many
    cycles in a step. It ends with the cycle in which the part breaks: from there on the
    area is ``nan``.

    Displacement and damage are solved for together. Turns between the two stop with the
    crack a little short in every cycle, and that adds up.
    """
    path = CrackPath3D(body, cracked=cracked)
    u, d = path.displacement, path.damage
    wear: FloatArray = np.zeros(len(body.nodes))
    start = open_area_mm2(body, d)
    areas = np.full(cycles, math.nan)
    volumes = body.at_nodes(body.volumes)
    for k in range(cycles):
        body.weaken(fatigue.toughness_left(wear)[0])
        now = settle(body, u, d, d, load_factor, method=LoadMethod.MONOLITHIC)
        if not now.converged:
            break
        u, d = now.displacement, now.damage
        areas[k] = open_area_mm2(body, d) - start
        opens = load_factor**2 * body.elastic_energy(u, d)[1] / volumes
        wear = wear + fatigue.wear_per_cycle(
            opens * body.law.degradation(d)[0], body.law
        )
    return areas


#: Energy that a crack takes on these meshes, over its area times the toughness: elements
#: of a fifth of the length scale cannot follow the sharp ridge of the damage.
MESH_COST: Final = 1.06

#: Length scales over which the front of a crack that was put there takes its shape, and
#: up to which the loads after that tell what it needs from the start on.
_FORMING, _TELLING = 1.0, 3.0
#: Length scales that the front goes on in a step.
_WAY: Final = 0.5
#: Length scales from the open crack in which the damage may grow. It fades out over two.
_AT_THE_CRACK: Final = 3.0


@dataclass(frozen=True, slots=True)
class _Growth:
    """What a step of the crack was."""

    #: Energy that it took, by the whole toughness.
    energy: float
    front: Front


class GrowthPath3D(CrackPath3D):
    """The way of a crack at the load that drives it on, and the cycles up to there.

    The points are those of a single load, so their load falls where the crack gets longer.
    :meth:`cycles` counts the cycles of ``load_factor`` to each of them.
    """

    def __init__(
        self,
        body: CrackingBody3D,
        growth: GrowthLaw,
        config: CrackGrowthConfig | None = None,
        *,
        cracked: FloatArray,
        load_factor: float = 1.0,
        load_ratio: float = 0.0,
    ) -> None:
        super().__init__(body, config, cracked=cracked)
        if not (math.isfinite(load_factor) and load_factor > 0.0):
            raise ValueError("load_factor must be finite and positive")
        if not np.any(self.damage >= 1.0):
            raise ValueError("a growth law needs a crack to start from")
        self.growth = growth
        self.load_factor = load_factor
        self.load_ratio = load_ratio
        self._intact = body.intact
        self._grown: list[_Growth] = []
        self._front = crack_front(body, self.damage, self.damage)

    @property
    def forming(self) -> bool:
        """The front of the crack that was put there still takes its shape.

        Meanwhile it goes on at any load, which says nothing about the crack.
        """
        return not self._grown or self._advance()[-1] < _FORMING

    @property
    def holds(self) -> bool:
        """The crack has stood the full load so far."""
        return self.forming or self.points[-1].load_factor >= self.load_factor

    @property
    def broken(self) -> bool:
        """A single load of the height of the cycles is more than the part still holds."""
        return not self.forming and (
            self.points[-1].load_factor <= self.config.follow_until * self.load_factor
        )

    @property
    def through(self) -> bool:
        """The crack has gone all the way through the wall it was in, and ends nowhere."""
        if self.forming:
            return False
        # The front of a crack right across a thin sheet is short all the way.
        longest = max(g.front.length_mm for g in self._grown)
        shortest = min(self.body.law.length_scale_mm, longest)
        return self._front.length_mm < 0.5 * shortest

    @property
    def finished(self) -> bool:
        return self.broken or self.through

    def move_to(self, body: CrackingBody3D, parents: IntArray) -> None:
        self._intact = body.intact
        super().move_to(body, parents)

    def advance(self) -> bool:
        """One step more of this crack. The rest of the part stays whole meanwhile.

        The load that drives the crack on is a multiple of the real one, and may be enough
        to start another crack elsewhere. The real one does not.
        """
        body = self.body
        cracked = body.nodes[self.damage >= body.law.open_damage]
        away = np.asarray(cKDTree(cracked).query(body.nodes)[0])
        reach = _AT_THE_CRACK * body.law.length_scale_mm
        body.intact = self._intact | (away > reach)
        return super().advance()

    def _first_step(self, opening: FloatArray) -> bool:
        if not super()._first_step(opening):
            return False
        # Short beside what follows, as the front has no shape yet.
        self._step = max(self._step, 0.2 * self._ordinary_step)
        return True

    @property
    def _ordinary_step(self) -> float:
        law = self.body.law
        unit = law.toughness_n_per_mm * law.length_scale_mm
        return _WAY * unit * self._front.moved_mm

    def _longer(self, grown: float, softer: float) -> float:
        return self._ordinary_step / self._step

    def _area(self, damage: FloatArray, taken: float) -> float:
        return super()._area(damage, taken) / MESH_COST

    def _accept(
        self, u: FloatArray, new: DamageStep, energy: float, turns: int
    ) -> bool:
        before = self._energy
        self._front = crack_front(self.body, new.damage, new.damage - self.damage)
        if not super()._accept(u, new, energy, turns):
            return False
        self._grown.append(_Growth(energy - before, self._front))
        return True

    def _advance(self) -> FloatArray:
        """How far the front has come at every point, in length scales."""
        law = self.body.law
        unit = law.toughness_n_per_mm * law.length_scale_mm
        return np.asarray(
            np.cumsum([g.energy / g.front.moved_mm for g in self._grown]) / unit
        )

    def critical_load_factors(self) -> FloatArray:
        """Load at which a single pull takes the crack on, at every point."""
        loads = np.asarray([p.load_factor for p in self.points])
        advance = self._advance()
        if not len(loads):
            return loads
        formed = advance >= _FORMING
        tell = formed & (advance <= _TELLING)
        if np.count_nonzero(tell) < 3:
            # Too short a way to tell more than the highest of these loads.
            return np.where(formed, loads, np.max(loads))
        slope, at_start = np.polyfit(advance[tell], np.log(loads[tell]), 1)
        return np.where(formed, loads, np.exp(at_start + slope * advance))

    def stress_intensity(self) -> FloatArray:
        """Highest ``K`` of a cycle (MPa sqrt(m)) at every point, at the front of the crack."""
        law = self.body.law
        modulus = law.youngs_modulus_mpa / (1.0 - law.poisson_ratio**2)
        critical = math.sqrt(modulus * MESH_COST * law.toughness_n_per_mm / 1000.0)
        return np.asarray(critical * self.load_factor / self.critical_load_factors())

    def cycles(self) -> FloatArray:
        """Load cycles up to each point. Infinite where the crack does not grow."""
        speed = self.growth.growth_mm(self.stress_intensity(), self.load_ratio)
        runs = self.critical_load_factors() <= self.load_factor
        cost = self.body.law.toughness_n_per_mm * MESH_COST
        with np.errstate(divide="ignore"):
            slow = 1.0 / speed
        formed = np.nonzero(self._advance() >= _FORMING)[0]
        # Which parts of the front move while it takes its shape says nothing either.
        share = self._grown[formed[0]].front.share if len(formed) else 1.0
        count, out = 0.0, []
        for i, step in enumerate(self._grown):
            if not runs[i]:
                front = step.front
                if len(formed) == 0 or i < formed[0]:
                    front = replace(front, share=share)
                mean = 0.5 * (slow[i] + slow[max(i - 1, 0)])
                count += mean * step.energy / cost / front.moved_mm
            out.append(count)
        return np.asarray(out)


def open_area_mm2(body: CrackingBody3D, damage: FloatArray) -> float:
    """Area of the crack. The surface around everything open has it on both sides."""
    around = level_surface(body.cells, damage, body.law.open_damage)
    if not len(around.triangles):
        return 0.0
    return 0.5 * float(np.sum(triangle_areas(around.at(body.nodes), around.triangles)))


@dataclass(frozen=True, slots=True)
class Front:
    """The line inside the part at which a crack ends."""

    length_mm: float
    #: How much of it moved, counted as if that had moved evenly.
    share: float

    @property
    def moved_mm(self) -> float:
        return self.length_mm * self.share


def crack_front(body: CrackingBody3D, damage: FloatArray, grown: FloatArray) -> Front:
    """The front of the crack, and how much of it moved by the damage ``grown`` there.

    The surface around everything open turns by half a circle at the front. A part of the
    front that moved less than the rest counts less: ``(int s db)^2 / int s^2 db`` for a
    front that moves by ``s``.
    """
    around = level_surface(body.cells, damage, body.law.open_damage)
    if not len(around.triangles):
        raise ValueError("nothing is open yet, so there is no front")
    edges, turned = edge_turning(around.at(body.nodes), around.triangles)
    length = turned / math.pi
    moved = np.maximum(around.at(grown)[edges].mean(axis=1), 0.0)
    # No front is shorter than an element.
    whole = max(float(np.sum(length)), 0.2 * body.law.length_scale_mm)
    square = float(length @ moved**2)
    share = float(length @ moved) ** 2 / square / whole if square > 0.0 else 1.0
    return Front(whole, min(max(share, 0.05), 1.2))


__all__ = (
    "MESH_COST",
    "FatiguePath3D",
    "Front",
    "GrowthPath3D",
    "crack_front",
    "cycle_by_cycle",
    "open_area_mm2",
)
