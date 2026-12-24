"""The fastest straight move of an arm that the part it carries survives.

A move along the straight line in joint space has one freedom, the pace. With ``s`` the share of the
way done, the joints move with ``q' = way s'`` and ``q'' = way s''``, so the twelve loads on the
carried part (:class:`piginot.robotics.command_guard.PartStress`) and with them its stress are, at
each place on the way, affine in ``s''`` and in ``s'^2``. Von Mises stress is convex, so the allowed
pairs of the two form a convex set, and the fastest move is found as in time-optimal path
parameterisation by reachability (Pham and Pham, IEEE Transactions on Robotics 34, 2018): backwards
along the way, the largest speed from which the rest can still be done at every place; then
forwards, as fast as that and the limits allow.

The move also has to be one that can stop: where the part is over its limit standing still, the
move ends before.
"""

from __future__ import annotations

import math
from typing import Final

import numpy as np
from numpy.typing import NDArray

from piginot.robotics.command_guard import PartStress

FloatArray = NDArray[np.float64]

_PLACES: Final = 300
_HALVINGS: Final = 40


class PartPacedMove:
    """The straight way from ``q0`` to ``q_ref`` at the pace the part and the joints allow.

    ``held_mpa`` is the stress the filter keeps in the part, ``speed`` and ``accel`` are the joints'
    limits. The plan leaves the share ``spare`` of that stress for a controller that does not follow
    it exactly, or half of what the weight alone leaves where that is less. :meth:`ahead` follows
    the plan step by step and waits for a robot that is held back.
    """

    #: How far the plan may be ahead of the robot, as a share of the way.
    AHEAD: Final = 0.05

    def __init__(
        self,
        q0: FloatArray,
        q_ref: FloatArray,
        speed: FloatArray,
        accel: FloatArray,
        part: PartStress,
        held_mpa: float,
        spare: float = 0.05,
    ) -> None:
        self.q0 = np.asarray(q0, dtype=np.float64)
        self.way = np.asarray(q_ref, dtype=np.float64) - self.q0
        far = np.abs(self.way)
        self.still = not bool(np.any(far > 0.0))
        self.at, self.rate = 0.0, 0.0
        #: Seconds from start to target; None when the part keeps the robot from getting there.
        self.duration_s: float | None = 0.0
        if self.still:
            return
        moves = far > 0.0
        self._fastest = float(np.min(speed[moves] / far[moves])) ** 2
        self._push = float(np.min(accel[moves] / far[moves]))
        self._places = np.linspace(0.0, 1.0, _PLACES + 1)
        q = self.q0 + self._places[:, None] * self.way
        none = np.zeros_like(q)
        along = np.broadcast_to(self.way, q.shape)
        rest = part.loads(q, none, none)
        self._rest: FloatArray = part.nodes(rest)
        weight = part.peak(rest)
        self._held: FloatArray = np.maximum(
            (1.0 - spare) * held_mpa, np.minimum(0.5 * (weight + held_mpa), held_mpa)
        )
        self._pushed: FloatArray = part.nodes(part.loads(q, none, along) - rest)
        self._swung: FloatArray = part.nodes(part.loads(q, along, none) - rest)
        self._most = self._speeds()
        self.duration_s = self._duration()

    def _pushes(self, place: int, square: float) -> tuple[float, float]:
        """The least and most ``s''`` allowed at a place with ``s'^2 = square``; crossed if none."""
        a = self._rest[place] + square * self._swung[place]
        b = self._pushed[place]
        aa = np.einsum("pk,pk->p", a, a) - self._held[place] ** 2
        ab = np.einsum("pk,pk->p", a, b)
        bb = np.einsum("pk,pk->p", b, b)
        root = ab * ab - aa * bb
        flat = bb <= 1.0e-24
        if np.any(root < 0.0) or np.any(aa[flat] > 0.0):
            return 1.0, -1.0
        r = np.sqrt(root[~flat])
        low, high = (-ab[~flat] - r) / bb[~flat], (-ab[~flat] + r) / bb[~flat]
        return (
            max(-self._push, float(low.max(initial=-math.inf))),
            min(self._push, float(high.min(initial=math.inf))),
        )

    def _speeds(self) -> FloatArray:
        """The largest ``s'^2`` at each place from which the robot can still stop at the target."""
        step = 2.0 / _PLACES
        most = np.zeros(_PLACES + 1)

        def works(place: int, square: float) -> bool:
            low, high = self._pushes(place, square)
            return (
                low <= high
                and square + step * low <= most[place + 1]
                and square + step * high >= 0.0
            )

        for place in range(_PLACES - 1, -1, -1):
            # Nothing is allowed where the part cannot rest: the robot must be able to stop there.
            if not works(place, 0.0):
                continue
            good, bad = 0.0, self._fastest
            if works(place, bad):
                good = bad
            else:
                for _ in range(_HALVINGS):
                    middle = 0.5 * (good + bad)
                    good, bad = (
                        (middle, bad) if works(place, middle) else (good, middle)
                    )
            most[place] = good
        return most

    def _duration(self) -> float | None:
        step = 1.0 / _PLACES
        square, total = 0.0, 0.0
        for place in range(_PLACES):
            _, high = self._pushes(place, square)
            after = min(self._most[place + 1], square + 2.0 * step * max(high, 0.0))
            pace = math.sqrt(square) + math.sqrt(after)
            if pace <= 1.0e-9:
                return None
            total += 2.0 * step / pace
            square = after
        return total

    def _step(self, at: float, rate: float, dt_s: float) -> tuple[float, float]:
        """One control step on from ``at``: as fast as the plan has it, and never past the end."""

        def allowed(pace: float) -> bool:
            there = at + dt_s * pace
            if there >= 1.0:
                return pace <= 0.0
            # A whole step passes before the next change of speed.
            most = np.interp(there + dt_s * pace, self._places, self._most)
            return pace * pace <= float(most)

        place = min(int(at * _PLACES), _PLACES)
        low, high = self._pushes(place, rate * rate)
        push = max(high, 0.0) if low <= high else 0.0
        fast = rate + dt_s * push
        if allowed(fast):
            return min(at + dt_s * fast, 1.0), fast
        slow = 0.0
        for _ in range(20):
            middle = 0.5 * (slow + fast)
            slow, fast = (middle, fast) if allowed(middle) else (slow, middle)
        return min(at + dt_s * slow, 1.0), slow

    def ahead(self, sent: FloatArray, steps: int, dt_s: float) -> FloatArray:
        """Move on by one step; the joint positions and speeds ``(steps, 2 n)`` from there on.

        ``sent`` is where the robot was sent last.
        """
        if self.still:
            goal = np.concatenate([self.q0, np.zeros_like(self.q0)])
            return np.tile(goal, (steps, 1))
        along = float((sent - self.q0) @ self.way) / float(self.way @ self.way)
        if self.at - along <= self.AHEAD:
            self.at, self.rate = self._step(self.at, self.rate, dt_s)
        at, rate = self.at, self.rate
        out = []
        for _ in range(steps):
            out.append(np.concatenate([self.q0 + at * self.way, rate * self.way]))
            at, rate = self._step(at, rate, dt_s)
        return np.stack(out)


__all__ = ("PartPacedMove",)
