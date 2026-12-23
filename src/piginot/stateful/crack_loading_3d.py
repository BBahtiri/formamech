r"""The crack in a part at a load that is given, solved in two ways.

At a prescribed load factor ``f`` displacement and damage minimise one energy,

.. math::

    f^2\,\bigl(E(u, d) - F\cdot u\bigr) + S(d),\qquad d \ge d_\text{before}

with ``u`` the displacement at ``f = 1``
(:class:`~piginot.stateful.crack_growth_3d.CrackingBody3D`).

- ``staggered`` solves for one with the other held, in turn. Each turn lowers the energy.
  It needs many turns in a step in which the crack runs.
- ``monolithic`` moves both at once by the BFGS method, which learns how they act on each
  other from the changes it has seen (Kristensen and Martinez-Paneda, *Theor. Appl. Fract.
  Mech.* 107, 2020; Wu, Huang and Nguyen, *Comput. Methods Appl. Mech. Eng.* 360, 2020).

Where a crack runs at a given load, both arrive at a part that is cracked further, not at
the way it got there. :class:`~piginot.stateful.crack_growth_3d.CrackPath3D` follows that.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

import numpy as np
from numpy.typing import NDArray

from piginot.fem.linear_solvers import (
    DisplacementUnknowns,
    FactoredTangent,
    LinearSolverConfig,
    SingularTangentError,
)
from piginot.stateful.crack_growth_3d import CrackingBody3D, TurnAccelerator

FloatArray = NDArray[np.float64]

#: Steps after which the monolithic solver factorises anew.
_REFRESH: Final = 30


class LoadMethod(StrEnum):
    STAGGERED = "staggered"
    MONOLITHIC = "monolithic"


@dataclass(frozen=True, slots=True, eq=False)
class SettledStep:
    """The part at a given load, or how far the solve got."""

    displacement: FloatArray  # at f = 1
    damage: FloatArray
    converged: bool
    turns: int
    linear_solves: int
    #: Set when the solve broke down instead of running out of turns.
    failure: str | None = None


#: Called with the worst of the two residuals over its tolerance, and the damage change.
Watcher = Callable[[float, float], None]


def settle(
    body: CrackingBody3D,
    displacement: FloatArray,
    damage: FloatArray,
    floor: FloatArray,
    factor: float,
    *,
    method: LoadMethod = LoadMethod.STAGGERED,
    max_turns: int = 400,
    damage_tolerance: float = 1.0e-4,
    force_tolerance: float = 1.0e-5,
    watch: Watcher | None = None,
) -> SettledStep:
    """Displacement and damage in balance at the load factor ``factor``."""
    solve = _staggered if method is LoadMethod.STAGGERED else _monolithic
    before = body.linear_solves
    u, d, turns, converged, failure = solve(
        body,
        displacement,
        np.maximum(damage, floor),
        floor,
        factor**2,
        max_turns,
        (damage_tolerance, force_tolerance),
        watch or (lambda _residual, _change: None),
    )
    return SettledStep(
        u, d, converged, turns, body.linear_solves - before, failure=failure
    )


_Outcome = tuple[FloatArray, FloatArray, int, bool, "str | None"]


def _staggered(
    body: CrackingBody3D,
    u: FloatArray,
    d: FloatArray,
    floor: FloatArray,
    drive: float,
    max_turns: int,
    tolerances: tuple[float, float],
    watch: Watcher,
) -> _Outcome:
    of_damage, of_force = tolerances
    turns = TurnAccelerator()
    for turn in range(1, max_turns + 1):
        u, off = body.equilibrium(u, d, tolerance=0.1 * of_force, corrections=2)
        if not math.isfinite(off):
            return u, d, turn, False, "the displacement solve is singular"
        _, opening = body.elastic_energy(u, d)
        new = body.damage_for(opening, d, floor, drive=drive)
        if not new.converged:
            return u, d, turn, False, "the damage solve did not settle"
        change = body.damage_change(d, new.damage)
        watch(max(change / of_damage, off / of_force), change)
        if change <= of_damage and off <= of_force:
            return u, new.damage, turn, True, None
        d = turns.next(d, new.damage, floor)
    return u, d, max_turns, False, None


def _monolithic(
    body: CrackingBody3D,
    u: FloatArray,
    d: FloatArray,
    floor: FloatArray,
    drive: float,
    max_turns: int,
    tolerances: tuple[float, float],
    watch: Watcher,
) -> _Outcome:
    """BFGS on displacement and damage together, with ``d >= floor`` kept by projection."""
    of_damage, of_force = tolerances
    free = body.free
    n = len(free)
    unknowns = DisplacementUnknowns(body.nodes, free)
    # Elastic balance first, so that the crack starts from the right stresses.
    u, off = body.equilibrium(u, d, tolerance=of_force, corrections=15)
    if not math.isfinite(off):
        return u, d, 1, False, "the displacement solve is singular"

    def energy(at_u: FloatArray, at_d: FloatArray) -> tuple[float, FloatArray]:
        stored, opening = body.elastic_energy(at_u, at_d)
        return (
            drive * (stored - float(body.load @ at_u)) + body.crack_energy(at_d),
            opening,
        )

    def slope(at_u: FloatArray, at_d: FloatArray, opening: FloatArray) -> FloatArray:
        forces, _ = body.internal_forces(at_u, at_d, with_tangent=False)
        return np.concatenate(
            (
                drive * (forces - body.load)[free],
                drive * opening * body.law.degradation(at_d)[1]
                + body.surface_slope(at_d),
            )
        )

    value, opening = energy(u, d)
    g = slope(u, d, opening)
    steps: list[FloatArray] = []
    changes: list[FloatArray] = []
    tangent: FactoredTangent | None = None
    age = 0
    failure: str | None = None
    for turn in range(1, max_turns + 1):
        resists = body.toughness_left * body.node_energy
        size = resists + drive * opening
        stuck = (
            ((d <= floor) & (g[n:] > 0.0)) | ((d >= 1.0) & (g[n:] < 0.0)) | body.intact
        )
        rest = np.where(stuck, 0.0, g[n:])
        # The force scale as in CrackingBody3D.imbalance.
        out = float(np.linalg.norm(g[:n])) / drive
        whole = max(body.force_scale(u, d), 1.0e-300)
        off, wrong = out / whole, float(np.max(np.abs(rest) / size))
        watch(max(wrong / of_damage, off / of_force), wrong)
        if wrong <= of_damage and off <= of_force:
            return u, d, turn, True, None
        if tangent is None or age >= _REFRESH:
            _, matrix = body.internal_forces(u, d, with_tangent=True)
            assert matrix is not None
            try:
                tangent = FactoredTangent(
                    matrix[free][:, free],
                    config=LinearSolverConfig(
                        rtol=1.0e-3, direct_dof_threshold=body.direct_up_to
                    ),
                    unknowns=unknowns,
                )
            except SingularTangentError:
                failure = "the displacement solve is singular"
                break
            curvature = np.maximum(
                drive * opening * body.law.degradation(d)[2]
                + resists * body.law.surface(d)[2],
                1.0e-3 * resists,
            )
            steps.clear()
            changes.clear()
            age = 0
        going = np.concatenate((np.ones(n, dtype=bool), ~stuck))
        # Two loops over what was learnt since the last factorisation.
        q = np.where(going, g, 0.0)
        weights: list[float] = []
        for s, y in zip(reversed(steps), reversed(changes), strict=True):
            a = float(s @ q) / float(s @ y)
            weights.append(a)
            q = q - a * y
        p = np.empty_like(q)
        p[:n] = tangent.solve(q[:n]) / drive
        body.linear_solves += 1
        p[n:] = 0.0
        alive = np.nonzero(~stuck)[0]
        p[n + alive] = body.damage_solve(alive, curvature[alive], [q[n + alive]])[0]
        for s, y, a in zip(steps, changes, reversed(weights), strict=True):
            p = p + (a - float(y @ p) / float(s @ y)) * s
        p = -np.where(going, p, 0.0)
        down = float(g @ p)
        if not down < 0.0:
            if age == 0:
                failure = "no direction lowers the energy"
                break
            tangent = None
            continue
        share = 1.0
        for _ in range(25):
            there_u = u.copy()
            there_u[free] += share * p[:n]
            there_d = np.clip(d + share * p[n:], floor, 1.0)
            now, there_opening = energy(there_u, there_d)
            if now <= value + 1.0e-4 * share * down + 1.0e-13 * abs(value):
                break
            share *= 0.5
        else:
            if age == 0:
                failure = "no step lowers the energy"
                break
            tangent = None
            continue
        there_g = slope(there_u, there_d, there_opening)
        s = np.concatenate((there_u[free] - u[free], there_d - d))
        y = there_g - g
        if float(s @ y) > 1.0e-10 * float(np.linalg.norm(s) * np.linalg.norm(y)):
            steps.append(s)
            changes.append(y)
        u, d, g, opening, value = there_u, there_d, there_g, there_opening, now
        age += 1
    return u, d, max_turns if failure is None else turn, False, failure


__all__ = ("LoadMethod", "SettledStep", "settle")
