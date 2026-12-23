"""What happens to a part when it is loaded past yield, inflated, cycled or hit.

Each function takes a meshed part with its supports and loads, plays one kind of load
history on :class:`~piginot.stateful.load_history_3d.LoadHistory3D`, and answers the
question that the history was played for: the load at first yield and the bend that stays,
the energy a rubber part turns into heat, how far a sudden load moves the part compared
with a slow one. :mod:`piginot.stateful.pressing_3d` does the same for contact.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import numpy as np
from numpy.typing import NDArray

from piginot.contracts import MaterialSpec
from piginot.fem.backend_3d import DirichletBC3D, TractionBC3D
from piginot.fem.follower_3d import FollowerPressureBC3D
from piginot.geometry.mesh3d import CanonicalMesh3D
from piginot.stateful.constitutive import (
    StatelessHyperelasticModel,
)
from piginot.stateful.j2_advanced import FiniteStrainJ2Config, FiniteStrainJ2Plasticity
from piginot.stateful.load_history_3d import (
    HistoryPoint,
    Inertia3D,
    LoadHistory3D,
    LoadHistory3DResult,
    LoadHistoryConfig,
    PartFields,
)
from piginot.stateful.rubber import SofteningRubber

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class Leg:
    """A stretch of a history on which loads and tool move evenly."""

    time_s: float
    load_factor: float = 0.0
    tool_travel_mm: float = 0.0
    steps: int = 1
    #: Name and wording of the state at its end, when that is worth looking at.
    state: tuple[str, str] | None = None


@dataclass(frozen=True, slots=True, eq=False)
class PartState:
    """The part at a moment that a reader wants to see."""

    id: str
    label: str
    fields: PartFields


@dataclass(frozen=True, slots=True, eq=False)
class PartHistory:
    """A solved history with the answers read from it."""

    result: LoadHistory3DResult
    #: The mesh it was solved on: the part's own, or that one with smaller elements.
    mesh: CanonicalMesh3D
    states: tuple[PartState, ...]
    findings: Mapping[str, Any]
    warnings: tuple[str, ...] = ()
    #: History of a comparison run, where there is one.
    compared_with: LoadHistory3DResult | None = None

    @property
    def converged(self) -> bool:
        return self.result.converged


def _steps(legs: Sequence[Leg]) -> int:
    return sum(leg.steps for leg in legs)


def play(history: LoadHistory3D, legs: Sequence[Leg], states: list[PartState]) -> bool:
    """Go through ``legs``. ``False``, with the last solved state kept, when one fails."""
    for leg in legs:
        start = history.points[-1]
        for k in range(1, leg.steps + 1):
            part = k / leg.steps
            if not history.advance(
                start.time_s + part * (leg.time_s - start.time_s),
                start.load_factor + part * (leg.load_factor - start.load_factor),
                start.tool_travel_mm
                + part * (leg.tool_travel_mm - start.tool_travel_mm),
            ):
                states.append(stopped_at(history))
                return False
        if leg.state is not None:
            states.append(PartState(*leg.state, history.fields()))
    return True


def stopped_at(history: LoadHistory3D) -> PartState:
    return PartState("stopped", "Where the solve stopped", history.fields())


# -- past yield ------------------------------------------------------------------------


def load_past_yield(
    mesh: CanonicalMesh3D,
    metal: FiniteStrainJ2Config,
    *,
    dirichlet_bcs: Sequence[DirichletBC3D],
    traction_bcs: Sequence[TractionBC3D],
    load_factor: float = 1.0,
    load_steps: int = 10,
    unload: bool = True,
    config: LoadHistoryConfig | None = None,
) -> PartHistory:
    """Load a metal part, take the load off again, and see what stays."""
    if not (math.isfinite(load_factor) and load_factor > 0.0):
        raise ValueError("load_factor must be finite and positive")
    # Small enough that every point is still elastic, for the load at first yield.
    first = 1.0e-3 * load_factor
    legs = [
        Leg(first, first),
        Leg(1.0, load_factor, steps=load_steps, state=("loaded", "Under the load")),
    ]
    if unload:
        legs.append(
            Leg(
                2.0,
                0.0,
                steps=max(2, load_steps // 3),
                state=("unloaded", "After unloading"),
            )
        )
    history = LoadHistory3D(
        mesh,
        FiniteStrainJ2Plasticity(metal),
        dirichlet_bcs=dirichlet_bcs,
        config=config,
        traction_bcs=traction_bcs,
        expected_steps=_steps(legs),
    )
    states: list[PartState] = []
    done = play(history, legs, states)
    points = history.points
    elastic = points[1] if len(points) > 1 else None
    loaded = max(points, key=lambda p: p.load_factor)
    return PartHistory(
        result=history.result(),
        mesh=mesh,
        states=tuple(states),
        findings={
            "yield_stress_mpa": metal.yield_stress_mpa,
            "hardening_modulus_mpa": metal.linear_hardening_mpa,
            "yield_load_factor": (
                None
                if elastic is None or not elastic.peak_von_mises_mpa > 0.0
                else elastic.load_factor
                * metal.yield_stress_mpa
                / elastic.peak_von_mises_mpa
            ),
            "largest_load_factor": loaded.load_factor,
            "displacement_under_load_mm": loaded.max_displacement_mm,
            "permanent_displacement_mm": (
                points[-1].max_displacement_mm if done and unload else None
            ),
            "largest_plastic_strain": points[-1].peak_state.get("plastic_strain", 0.0),
            "peak_von_mises_mpa": max(p.peak_von_mises_mpa for p in points),
        },
    )


# -- pressure that stays square to the surface -------------------------------------------


def inflate(
    mesh: CanonicalMesh3D,
    material: MaterialSpec,
    *,
    dirichlet_bcs: Sequence[DirichletBC3D],
    pressures: Sequence[FollowerPressureBC3D],
    traction_bcs: Sequence[TractionBC3D] = (),
    fixed_direction: Sequence[TractionBC3D] = (),
    load_factor: float = 1.0,
    load_steps: int = 10,
    config: LoadHistoryConfig | None = None,
) -> PartHistory:
    """Load a part with pressure that turns with its surface.

    ``fixed_direction`` is the same pressure as loads that keep their direction. When it
    is given, that is solved too, and the findings say how much the difference matters.
    """
    law = StatelessHyperelasticModel(material)
    legs = (
        Leg(1.0, load_factor, steps=load_steps, state=("loaded", "Under pressure")),
    )
    history = LoadHistory3D(
        mesh,
        law,
        dirichlet_bcs=dirichlet_bcs,
        config=config,
        traction_bcs=traction_bcs,
        follower_bcs=pressures,
        expected_steps=load_steps,
    )
    states: list[PartState] = []
    done = play(history, legs, states)
    end = history.points[-1]
    warnings: list[str] = []
    fixed: LoadHistory3DResult | None = None
    if done and fixed_direction:
        other = LoadHistory3D(
            mesh,
            law,
            dirichlet_bcs=dirichlet_bcs,
            traction_bcs=(*traction_bcs, *fixed_direction),
            config=config,
            expected_steps=load_steps,
        )
        play(other, legs, [])
        fixed = other.result()
        if not fixed.converged:
            fixed = None
            warnings.append(
                "The same pressure in a fixed direction could not be solved, so there "
                "is nothing to compare with."
            )
    straight = None if fixed is None else fixed.points[-1].max_displacement_mm
    return PartHistory(
        result=history.result(),
        mesh=mesh,
        states=tuple(states),
        findings={
            "largest_load_factor": end.load_factor,
            "max_displacement_mm": end.max_displacement_mm,
            "fixed_direction_displacement_mm": straight,
            "peak_von_mises_mpa": end.peak_von_mises_mpa,
        },
        warnings=tuple(warnings),
        compared_with=fixed,
    )


# -- rubber under repeated load ----------------------------------------------------------


def cycle_rubber(
    mesh: CanonicalMesh3D,
    rubber: SofteningRubber,
    *,
    dirichlet_bcs: Sequence[DirichletBC3D],
    traction_bcs: Sequence[TractionBC3D],
    load_factor: float = 1.0,
    cycles: int = 3,
    cycle_time_s: float = 1.0,
    steps_per_cycle: int = 20,
    config: LoadHistoryConfig | None = None,
) -> PartHistory:
    """Load and unload a rubber part a few times."""
    if cycles < 1:
        raise ValueError("cycles must be at least 1")
    if steps_per_cycle < 4:
        raise ValueError("steps_per_cycle must be at least 4")
    if not (math.isfinite(cycle_time_s) and cycle_time_s > 0.0):
        raise ValueError("cycle_time_s must be finite and positive")
    half = steps_per_cycle // 2
    legs: list[Leg] = []
    for n in range(cycles):
        up: tuple[str, str] | None = None
        if n == 0:
            up = ("first_peak", "First load")
        elif n == cycles - 1:
            up = ("last_peak", f"Load {cycles}")
        down = ("unloaded", "After the last unloading") if n == cycles - 1 else None
        legs.append(Leg((n + 0.5) * cycle_time_s, load_factor, steps=half, state=up))
        legs.append(Leg((n + 1.0) * cycle_time_s, 0.0, steps=half, state=down))
    history = LoadHistory3D(
        mesh,
        rubber,
        dirichlet_bcs=dirichlet_bcs,
        config=config,
        traction_bcs=traction_bcs,
        expected_steps=_steps(legs),
        timed=True,
    )
    states: list[PartState] = []
    play(history, legs, states)
    points = history.points
    table: list[dict[str, float]] = []
    for n in range(cycles):
        inside = [
            p
            for p in points
            if n * cycle_time_s <= p.time_s <= (n + 1) * cycle_time_s * (1 + 1e-12)
        ]
        if len(inside) < 2 or inside[-1].time_s < (n + 1) * cycle_time_s * (
            1.0 - 1.0e-9
        ):
            break
        put_in = max(p.applied_work_n_mm for p in inside) - inside[0].applied_work_n_mm
        lost = inside[-1].applied_work_n_mm - inside[0].applied_work_n_mm
        table.append(
            {
                "cycle": n + 1,
                "peak_displacement_mm": max(p.max_displacement_mm for p in inside),
                "set_mm": inside[-1].max_displacement_mm,
                "energy_lost_n_mm": lost,
                "energy_lost_share": lost / put_in if put_in > 0.0 else 0.0,
            }
        )
    return PartHistory(
        result=history.result(),
        mesh=mesh,
        states=tuple(states),
        findings={
            "cycles": table,
            "largest_softening": points[-1].peak_state.get("softening", 0.0),
            "peak_von_mises_mpa": max(p.peak_von_mises_mpa for p in points),
        },
    )


# -- a tool pressed into the part ----------------------------------------------------------


# -- a load that comes suddenly ------------------------------------------------------------


class LoadShape(StrEnum):
    #: Applied at once, and stays.
    SUDDEN = "sudden"
    #: Rises and falls like half a wave.
    HALF_SINE = "half_sine"


def hit(
    mesh: CanonicalMesh3D,
    material: MaterialSpec,
    *,
    dirichlet_bcs: Sequence[DirichletBC3D],
    traction_bcs: Sequence[TractionBC3D],
    density_t_per_mm3: float,
    first_frequency_hz: float,
    shape: LoadShape = LoadShape.SUDDEN,
    pulse_duration_s: float | None = None,
    end_time_s: float | None = None,
    damping_ratio: float = 0.02,
    steps_per_period: int = 30,
    load_factor: float = 1.0,
    config: LoadHistoryConfig | None = None,
) -> PartHistory:
    """Apply the loads of a part in a moment, and compare with applying them slowly."""
    if not (math.isfinite(first_frequency_hz) and first_frequency_hz > 0.0):
        raise ValueError("first_frequency_hz must be finite and positive")
    if not 0.0 <= damping_ratio < 1.0:
        raise ValueError("damping_ratio must be at least 0 and below 1")
    if steps_per_period < 10:
        raise ValueError("steps_per_period must be at least 10")
    period = 1.0 / first_frequency_hz
    pulse = 0.5 * period if pulse_duration_s is None else pulse_duration_s
    if not (math.isfinite(pulse) and pulse > 0.0):
        raise ValueError("pulse_duration_s must be finite and positive")
    if shape is LoadShape.SUDDEN:
        pulse = 0.0
    end = pulse + 3.0 * period if end_time_s is None else end_time_s
    if not (math.isfinite(end) and end > 0.0):
        raise ValueError("end_time_s must be finite and positive")
    law = StatelessHyperelasticModel(material)
    slow = LoadHistory3D(
        mesh,
        law,
        dirichlet_bcs=dirichlet_bcs,
        config=config,
        traction_bcs=traction_bcs,
        expected_steps=4,
    )
    play(slow, (Leg(1.0, load_factor, steps=4),), [])
    slow_result = slow.result()
    step = period / steps_per_period
    if pulse > 0.0:
        step = min(step, pulse / 12.0)
    steps = max(1, math.ceil(end / step - 1.0e-9))
    history = LoadHistory3D(
        mesh,
        law,
        dirichlet_bcs=dirichlet_bcs,
        config=config,
        traction_bcs=traction_bcs,
        inertia=Inertia3D(
            density_t_per_mm3,
            # Gives the lowest mode the asked share of critical damping.
            stiffness_damping_s=2.0
            * damping_ratio
            / (2.0 * math.pi * first_frequency_hz),
        ),
        expected_steps=steps,
    )
    states: list[PartState] = []
    farthest = history.snapshot()
    moved = 0.0
    done = True
    for k in range(1, steps + 1):
        now = end * k / steps
        factor = load_factor
        if shape is LoadShape.HALF_SINE:
            factor = load_factor * max(math.sin(math.pi * min(now / pulse, 1.0)), 0.0)
        if not history.advance(now, factor):
            done = False
            break
        if history.points[-1].max_displacement_mm > moved:
            moved = history.points[-1].max_displacement_mm
            farthest = history.snapshot()
    states.append(PartState("farthest", "Farthest out", history.fields(farthest)))
    states.append(
        PartState("end", "At the end", history.fields())
        if done
        else stopped_at(history)
    )
    points: Sequence[HistoryPoint] = history.points
    static = (
        slow_result.points[-1].max_displacement_mm if slow_result.converged else None
    )
    return PartHistory(
        result=history.result(),
        mesh=mesh,
        states=tuple(states),
        findings={
            "first_frequency_hz": first_frequency_hz,
            "pulse_duration_s": pulse if pulse > 0.0 else None,
            "time_step_s": end / steps,
            "damping_ratio": damping_ratio,
            "max_displacement_mm": moved,
            "time_of_max_displacement_s": points[farthest.points - 1].time_s,
            "slow_load_displacement_mm": static,
            "amplification": (
                moved / static if static is not None and static > 0.0 else None
            ),
            "peak_von_mises_mpa": max(p.peak_von_mises_mpa for p in points),
        },
        warnings=(
            ()
            if slow_result.converged
            else (
                "The slowly applied load could not be solved, so there is nothing to "
                "compare with.",
            )
        ),
        compared_with=slow_result if slow_result.converged else None,
    )


__all__ = (
    "Leg",
    "LoadShape",
    "PartHistory",
    "PartState",
    "cycle_rubber",
    "hit",
    "inflate",
    "load_past_yield",
    "play",
    "stopped_at",
)
