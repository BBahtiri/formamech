"""How heavy and how fast can a humanoid walk, and what stops it?

An arm's move can be planned to its edge (:mod:`piginot.robotics.working_limits`). A walk cannot:
whether the robot keeps its balance shows only when it walks. So the robot walks here, with the
payload on it and the controller of :func:`~piginot.robotics.humanoid_walk.walk_run`, first in short
steps and then in longer ones at the same pace, until something stops it:

* **balance**: it falls, or a foot lands where it should not;
* **reach**: the legs are too short for the step;
* **joint torque** and **joint speed**: against the limits of the robot file;
* **motor heat**: one stride of the steady walk, repeated until the windings settle;
* **the mounted part**: its peak stress in the walk against the limit of its design brief.

Between the longest step that worked and the first that did not, a few more walks find the edge.
What was never walked is not said to work: the edge is a walk that was simulated.

Near its edge a walk hangs on small things, above all on how the floor gives way. So the edge can be
walked again with MuJoCo and its softer floor, and counts only if the robot gets there on both.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from piginot.robotics.actuator_thermal import heat_cycle
from piginot.robotics.drivetrain import LuGreFriction
from piginot.robotics.humanoid_balance import Payload
from piginot.robotics.humanoid_walk import (
    GaitSpec,
    WalkSetup,
    set_up_walk,
    simulate_walk,
)
from piginot.robotics.part_bound import PartBound, build_part_bound
from piginot.robotics.part_health import PartHealthModel, PartStressGate
from piginot.robotics.part_life import PartWithPayload
from piginot.robotics.robot_model import RobotModel
from piginot.robotics.robot_runs import PART_LINK_NAME
from piginot.robotics.working_limits import (
    BALANCE,
    JOINT_SPEED,
    JOINT_TORQUE,
    MOTOR_HEAT,
    PART,
    REACH,
    TORQUE_SHARE,
    WORKING_LIMITS_SCHEMA,
    Motors,
    Use,
    shares,
    why,
)

FloatArray = NDArray[np.float64]
WalkOnce = Callable[[float, float], dict[str, Use]]
"""``(payload in kg, step length in m)`` to the share of each limit that the walk uses."""

SCOPE: Final = (
    "Walks of the rigid-body model of the robot file on flat ground, with FormaMech's controller, "
    "and linear FEM of the part. Another controller, a push, a slope or stairs change the answer, "
    "and nothing here was measured on the robot. Not a rating and not a safety certificate."
)
_GRID: Final = 5
_CLOSER: Final = 2


@dataclass(frozen=True, eq=False)
class Walker:
    """The robot with its payload and part, ready to walk with any payload and step length."""

    model: RobotModel
    setup: Mapping[str, Any]
    """The arguments of :func:`~piginot.robotics.humanoid_walk.set_up_walk` that all walks share."""
    payload_link: str
    payload_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    gate_m: float = 0.02
    torque_share: float = TORQUE_SHARE
    motors: Motors | None = None
    friction: Mapping[str, LuGreFriction] = field(default_factory=dict)
    part: PartWithPayload | None = None
    controller_margin: float | None = None
    """The share of the part's limit that the balance controller keeps free; ``None``: it does not
    know the part."""

    @property
    def gait(self) -> GaitSpec:
        gait: GaitSpec = self.setup.get("gait") or GaitSpec()
        return gait

    def speed_m_s(self, step_length_m: float) -> float:
        return step_length_m / (self.gait.single_support_s + self.gait.double_support_s)

    def _ready(self, payload_kg: float, step_length_m: float) -> WalkSetup:
        load = Payload(self.payload_link, payload_kg, self.payload_offset_m)
        return set_up_walk(
            self.model,
            **{
                **self.setup,
                "gait": replace(self.gait, step_length_m=step_length_m),
                "payload": load if payload_kg > 0.0 else None,
            },
        )

    def _part(self, payload_kg: float) -> tuple[PartHealthModel, PartBound | None]:
        """The part with its payload, and what the balance controller knows of it."""
        assert self.part is not None
        carried = payload_kg if self.payload_link == PART_LINK_NAME else 0.0
        there = self.part.at(carried)
        if self.controller_margin is None:
            return there, None
        return there, build_part_bound(
            there, PART_LINK_NAME, margin_share=self.controller_margin
        )

    def in_mujoco(self, payload_kg: float, step_length_m: float) -> Use:
        """Whether the robot also gets there on MuJoCo's softer floor."""
        ready = self._ready(payload_kg, step_length_m)
        dt_s = float(self.setup.get("dt_s", 0.002))
        run = simulate_walk(
            ready.mujoco_plant(dt_s),
            ready.q0,
            ready.plan,
            effort_limits=ready.robot.effort,
            dt_s=dt_s,
            gate_m=self.gate_m,
            part_bound=None if self.part is None else self._part(payload_kg)[1],
        )
        if run["walked"]:
            return Use(0.0, _went(run))
        return Use(math.inf, f"{_went(run)} on MuJoCo's softer floor")

    def __call__(self, payload_kg: float, step_length_m: float) -> dict[str, Use]:
        """Walk once and say how much of each limit it took."""
        try:
            ready = self._ready(payload_kg, step_length_m)
        except ValueError as exc:
            return {REACH: Use(math.inf, str(exc))}
        dt_s = float(self.setup.get("dt_s", 0.002))
        gate = bound = None
        if self.part is not None:
            there, bound = self._part(payload_kg)
            gate = PartStressGate(
                model=there, tree=ready.robot.tree, link=PART_LINK_NAME
            )
        trace: list[tuple[float, FloatArray, FloatArray, FloatArray, FloatArray]] = []
        run = simulate_walk(
            ready.plant(),
            ready.q0,
            ready.plan,
            effort_limits=ready.robot.effort,
            dt_s=dt_s,
            gate_m=self.gate_m,
            trace=trace,
            part_gate=gate,
            part_bound=bound,
        )
        uses = {BALANCE: Use(0.0 if run["walked"] else math.inf, _went(run))}
        uses |= self._joints(ready, trace)
        if gate is not None:
            uses[PART] = Use(
                float(gate.peak_utilisation), f"{gate.peak_time_s:.2f} s of the walk"
            )
        return uses

    def _joints(
        self,
        ready: WalkSetup,
        trace: Sequence[tuple[float, FloatArray, FloatArray, FloatArray, FloatArray]],
    ) -> dict[str, Use]:
        joints = ready.model.moving_joints
        names = [j.name for j in joints]
        when, _, rates, efforts, _ = zip(*trace, strict=True)
        times = np.array(when)
        speed, torque = np.array(rates)[:, 6:], np.array(efforts)[:, 6:]
        out = {}
        used = np.abs(torque).max(axis=0) / (self.torque_share * ready.robot.effort[6:])
        k = int(np.argmax(used))
        out[JOINT_TORQUE] = Use(float(used[k]), names[k])
        limits = np.array([j.velocity_limit or math.inf for j in joints])
        if bool(np.isfinite(limits).any()):
            fast = np.abs(speed).max(axis=0) / limits
            k = int(np.argmax(fast))
            out[JOINT_SPEED] = Use(float(fast[k]), names[k])
        steps = ready.plan.steps
        if self.motors is not None and len(steps) >= 4:
            stride = (times >= steps[-3].liftoff_s) & (times <= steps[-1].liftoff_s)
            if int(stride.sum()) > 2:
                judged = [names.index(n) for n in self.motors.joints]
                v = speed[stride][:, judged]
                tau = torque[stride][:, judged]
                rubs = np.column_stack(
                    [
                        np.asarray(self.friction[n].steady(v[:, i]))
                        for i, n in enumerate(self.motors.joints)
                    ]
                )
                out[MOTOR_HEAT] = self.motors.use(
                    heat_cycle(self.motors.joints, times[stride], tau, rubs, v)
                )
        return out


def _went(run: Mapping[str, Any]) -> str:
    """How a walk ended, to follow "the robot"."""
    if run["walked"]:
        return "gets there"
    step = int(run["steps_completed"]) + 1
    if run["fell"] is not None:
        return f"falls in step {step}"
    return f"does not land step {step} where it should"


@dataclass(frozen=True, slots=True)
class TriedWalk:
    payload_kg: float
    step_length_m: float
    uses: dict[str, Use]

    @property
    def worst(self) -> tuple[str, Use]:
        """What it uses most of. A walk that did not get there comes first."""
        name = max(self.uses, key=lambda n: self.uses[n].share)
        return name, self.uses[name]

    @property
    def holds(self) -> bool:
        return self.worst[1].share <= 1.0


def _first_limit(ok: TriedWalk, bad: TriedWalk) -> tuple[str, Use, float]:
    """What is reached first on the way from ``ok`` to ``bad``, and at which share of the way."""
    name, worst = bad.worst
    if not math.isfinite(worst.share):
        return (
            name,
            worst,
            0.5,
        )  # It fell somewhere in between; the rest came of the fall.
    way = {
        n: (1.0 - here.share) / (there.share - here.share)
        for n, there in bad.uses.items()
        if there.share > 1.0 and (here := ok.uses.get(n)) is not None
    }
    if not way:
        return name, worst, 0.5
    first = min(way, key=lambda n: way[n])
    return first, bad.uses[first], way[first]


def _between(ok: TriedWalk, bad: TriedWalk) -> float:
    """The step length at which the first limit is likely reached, off both ends of the gap."""
    way = float(np.clip(_first_limit(ok, bad)[2], 0.15, 0.85))
    return ok.step_length_m + way * (bad.step_length_m - ok.step_length_m)


@dataclass(frozen=True, slots=True)
class WalkingEdge:
    """The walks with one payload, and between which two of them its limit is."""

    tried: list[TriedWalk]
    ok: TriedWalk | None  # the longest steps that hold
    bad: TriedWalk | None  # the shortest longer ones that do not
    found: bool  # the search came to its end


def edge_of_walking(
    walk: WalkOnce,
    payload_kg: float,
    step_length_m: tuple[float, float],
    *,
    again: Callable[[float, float], Use] | None = None,
    grid: int = _GRID,
    closer: int = _CLOSER,
    time_left: Callable[[], bool] = lambda: True,
) -> WalkingEdge:
    """The longest steps that hold with one payload.

    ``again`` walks the edge in another simulation. If the robot does not get there, the edge
    goes back to the longest steps with which it does.
    """
    low, high = step_length_m
    tried: list[TriedWalk] = []
    ok = bad = None

    def go(length: float) -> TriedWalk:
        one = TriedWalk(payload_kg, length, walk(payload_kg, length))
        tried.append(one)
        return one

    for length in np.linspace(low, high, grid).tolist():
        if not time_left():
            return WalkingEdge(tried, ok, bad, False)
        one = go(length)
        if not one.holds:
            bad = one
            break
        ok = one
    for _ in range(closer):
        if ok is None or bad is None or not time_left():
            break
        one = go(_between(ok, bad))
        ok, bad = (one, bad) if one.holds else (ok, one)
    if again is None:
        return WalkingEdge(tried, ok, bad, True)

    near = (high - low) / (2.0 * (grid - 1))
    while ok is not None:
        if not time_left():
            return WalkingEdge(tried, None, bad, False)
        went = again(payload_kg, ok.step_length_m)
        if went.share <= 1.0:
            break
        bad = replace(ok, uses={**ok.uses, BALANCE: went})
        tried[tried.index(ok)] = bad
        shorter = [t for t in tried if t.holds and t.step_length_m < bad.step_length_m]
        ok = max(shorter, key=lambda t: t.step_length_m, default=None)
        if ok is not None and bad.step_length_m - ok.step_length_m > near:
            one = go(0.5 * (ok.step_length_m + bad.step_length_m))
            ok, bad = (one, bad) if one.holds else (ok, one)
    return WalkingEdge(tried, ok, bad, True)


def walk_limits(
    walker: Walker,
    payloads_kg: Sequence[float],
    step_length_m: tuple[float, float],
    *,
    mujoco: bool = False,
    stop_at: float = math.inf,
    clock: Callable[[], float] = time.perf_counter,
) -> dict[str, Any]:
    """How fast the robot walks with each payload before something stops it.

    ``mujoco``: the fastest walk with each payload has to get there with MuJoCo as well.
    ``stop_at``: a reading of ``clock`` after which no walk starts. The payloads that were done by
    then are reported.
    """
    began = clock()
    low, high = step_length_m
    if not 0.0 < low < high:
        raise ValueError(
            "step_length_mm goes from a short step above zero to a longer one"
        )
    longest = 0.0
    last = began

    def time_left() -> bool:
        nonlocal longest, last
        now = clock()
        longest, last = max(longest, now - last), now
        return now + longest <= stop_at

    rows: list[dict[str, Any]] = []
    walks: list[dict[str, Any]] = []
    warnings: list[str] = []

    def mm_s(length: float) -> float:
        return round(1000.0 * walker.speed_m_s(length), 2)

    for kg in payloads_kg:
        edge = edge_of_walking(
            walker,
            float(kg),
            step_length_m,
            again=walker.in_mujoco if mujoco else None,
            time_left=time_left,
        )
        ok, bad = edge.ok, edge.bad
        walks += [
            {
                "payload_kg": round(t.payload_kg, 4),
                "step_length_mm": round(1000.0 * t.step_length_m, 2),
                "speed_mm_s": mm_s(t.step_length_m),
                "holds": t.holds,
                "stopped_by": None if t.holds else why(t.worst[0], t.worst[1].by),
                "uses": shares(t.uses),
            }
            for t in edge.tried
        ]
        if not edge.found:
            warnings.append(
                f"The time of the call ended before the edge with {kg:.3g} kg was found. Take "
                "fewer payloads, or a shorter range of steps."
            )
            break
        stop = None
        if bad is not None:
            stop = bad.worst if ok is None else _first_limit(ok, bad)[:2]
        rows.append(
            {
                "payload_kg": round(float(kg), 4),
                "step_length_mm": None
                if ok is None
                else round(1000.0 * ok.step_length_m, 2),
                "speed_mm_s": None if ok is None else mm_s(ok.step_length_m),
                "stopped_by": None if stop is None else why(stop[0], stop[1].by),
                "stopped_at_mm_s": None if bad is None else mm_s(bad.step_length_m),
                "uses": {} if ok is None else shares(ok.uses),
            }
        )
        if ok is None:
            break  # A heavier payload would not walk either.
    if not rows:
        raise ValueError(
            "the time of the call ended before the first edge was found: take fewer steps or a "
            "shorter range of step lengths"
        )
    walked = [r for r in rows if r["speed_mm_s"] is not None]
    if len(walked) < len(rows):
        beyond = rows[-1]["stopped_by"]
    else:
        beyond = None
    if any(r["stopped_by"] is None for r in rows):
        warnings.append(
            f"Nothing stops the robot at steps of {1000.0 * high:g} mm with some payloads: give a "
            "longer step to find the edge there."
        )
    gait = walker.gait
    return {
        "schema": WORKING_LIMITS_SCHEMA,
        "task": "walk",
        "robot": walker.model.name,
        "payload_link": walker.payload_link,
        "payload_offset_mm": [round(1000.0 * v, 4) for v in walker.payload_offset_m],
        "gait": {
            "steps": gait.steps,
            "single_support_s": gait.single_support_s,
            "double_support_s": gait.double_support_s,
            "step_length_mm": [1000.0 * low, 1000.0 * high],
        },
        "limits": rows,
        "heaviest": {
            "payload_kg": max((r["payload_kg"] for r in walked), default=None),
            "stopped_by": beyond,
        },
        "walks": walks,
        "walked_in_mujoco": mujoco,
        "warnings": warnings,
        "wall_time_s": round(clock() - began, 3),
        "claim_level": "numerical result of the robot and part models",
        "scope": SCOPE,
    }


__all__ = (
    "SCOPE",
    "TriedWalk",
    "WalkOnce",
    "Walker",
    "WalkingEdge",
    "edge_of_walking",
    "walk_limits",
)
