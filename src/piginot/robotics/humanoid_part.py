"""The part you mounted on a humanoid while it stands or walks: its limit, its stress, its verdict.

:mod:`piginot.robotics.humanoid_balance` and :mod:`piginot.robotics.humanoid_walk` run the robot.
This module gives both the same view of the part on it: the limit their controller keeps
(:mod:`piginot.robotics.part_bound`), the gate that measures the part's stress at every step
(:class:`~piginot.robotics.part_health.PartStressGate`), and the report after the run, which says
what the controller planned for the part, what the part got, and what it would have got without.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from piginot.robotics.humanoid_balance import Payload
from piginot.robotics.part_bound import REST_ROOM, PartBound
from piginot.robotics.part_health import (
    PartHealthModel,
    PartStressGate,
    part_health_report,
)
from piginot.robotics.rigid_body import KinematicTree
from piginot.robotics.robot_model import RobotModel
from piginot.robotics.tree_state import TreeStateEvaluator

FloatArray = NDArray[np.float64]


def _whole(share: float) -> str:
    return f"{100.0 * share:.0f}%"


@dataclass(frozen=True)
class PartOnRobot:
    """A mounted part's stress model on a robot."""

    model: PartHealthModel
    tree: KinematicTree
    link: str

    def gate(self) -> PartStressGate:
        """A fresh gate, which measures the part's stress over one run."""
        return PartStressGate(model=self.model, tree=self.tree, link=self.link)

    def at_rest(self, q: FloatArray) -> float:
        """The part's stress while the robot stands still in ``q``, as a share of its limit."""
        still = np.zeros(self.tree.n)
        state = TreeStateEvaluator(self.tree, ())(
            np.asarray(q, dtype=np.float64), still
        )
        return self.gate().observe(0.0, state, still)


def part_on_robot(
    model: RobotModel,
    tree: KinematicTree,
    part: PartHealthModel,
    payload: Payload | None,
    *,
    bound: PartBound | None = None,
) -> PartOnRobot:
    """``part`` on ``model``, whose free tree is ``tree``, carrying the run's ``payload`` if it is on it.

    ``bound``, the limit that the run's controller keeps, has to be that of the same part.
    """
    from piginot.robotics.robot_runs import PART_LINK_NAME

    check_part_payload(model, part, payload)
    if bound is not None and not (
        bound.link == PART_LINK_NAME
        and math.isclose(bound.limit_mpa, part.spec.stress_limit_mpa)
        and math.isclose(
            bound.carried_kg, 1000.0 * part.basis.payload_t, abs_tol=1.0e-9
        )
    ):
        raise ValueError(
            "the limit given to the controller is not that of the part and the load it carries"
        )
    return PartOnRobot(model=part, tree=tree, link=PART_LINK_NAME)


def check_part_payload(
    model: RobotModel, part: PartHealthModel, payload: Payload | None
) -> None:
    """The mass the part carries in its stress is the run's payload on the part, if any."""
    from piginot.robotics.robot_runs import PART_LINK_NAME

    if not any(p.link == PART_LINK_NAME for p in model.mounted_parts):
        raise ValueError(
            "the part health check needs a part on the robot: mount the meshed part with "
            "robotics.mount_part_on_robot first"
        )
    on_part = payload is not None and payload.link == PART_LINK_NAME
    carried_kg = part.basis.payload_t * 1000.0
    run_kg = payload.mass_kg if on_part and payload is not None else 0.0
    if not math.isclose(carried_kg, run_kg, rel_tol=1.0e-9, abs_tol=1.0e-12):
        raise ValueError(
            f"the part's stress model carries {carried_kg:g} kg on its tool faces but the robot "
            f"carries {run_kg:g} kg on the part: give the same payload to both"
        )


def limit_acted(run: Mapping[str, Any]) -> bool:
    """Whether the part's limit changed what the controller of a run did."""
    kept = run.get("part_limit")
    return kept is not None and kept["held_back_share"] > 0.0


def _remarks(
    kept: Mapping[str, Any],
    peak: float,
    rest: float,
    without: Mapping[str, Any] | None,
    done: bool,
    what: str,
    during: str | None,
) -> list[str]:
    """What a person should know about the limit in the controller, in this run."""
    keeps = float(kept["held_utilisation"])
    out: list[str] = []
    if rest > keeps:
        out.append(
            f"Standing still the part is at {_whole(rest)} of its limit from the weight alone, "
            f"and the controller is to keep it below {_whole(keeps)}. No motion takes the weight "
            f"off, so the controller lets the motion add at most {_whole(REST_ROOM)} to it: "
            "carry less or stiffen the part."
        )
    elif kept["largest_allowed_utilisation"] > keeps:
        out.append(
            "In some poses on the way the weight alone took the part near what the controller "
            f"keeps, or over it. There it let the motion add up to {_whole(REST_ROOM)}, so the "
            f"part could go to {_whole(kept['largest_allowed_utilisation'])} of its limit."
        )
    planned = float(kept["planned_peak_utilisation"])
    if peak > max(keeps, 1.01 * planned):
        out.append(
            f"The controller planned for at most {_whole(planned)} of the part's limit and the "
            f"part reached {_whole(peak)}{'' if during is None else f' in {during}'}. A foot that "
            "lands and a push from outside shake the part more than the controller can plan for; "
            "its margin is there for them."
        )
    if kept["gave_way_share"] > 0.0:
        out.append(
            f"In {100.0 * kept['gave_way_share']:.2g}% of its steps the robot could not keep "
            "both its balance and the part's limit, and kept its balance."
        )
    if without is not None and without["completed"] and not done:
        out.append(
            f"The robot did not finish the {what} with the part's limit in its controller, and "
            f"did without it, with the part at {_whole(without['peak_utilisation'])} of its "
            "limit. Take slower or shorter steps, carry less, or stiffen the part."
        )
    return out


def _pace_remark(pace: Mapping[str, Any]) -> str:
    """What the walks that were tried for the part came to."""
    asked, last = pace["tried"][0], pace["tried"][-1]
    if pace["times_longer"] is None:
        return (
            f"The part goes to {_whole(asked['peak_utilisation'])} of its limit in this walk, and "
            f"steps that take {last['times_longer']:g} times as long do not make it survive "
            f"({_whole(last['peak_utilisation'])}): carry less, stiffen the part or take shorter "
            "steps."
        )
    return (
        f"With the steps you asked for the part goes to {_whole(asked['peak_utilisation'])} of its "
        f"limit. The robot took steps that last {last['times_longer']:g} times as long, "
        f"{last['single_support_s']:g} s on one foot, which the part survives: "
        f"{last['speed_mm_s']:.0f} mm/s instead of {asked['speed_mm_s']:.0f}."
    )


def humanoid_part_report(
    part: PartOnRobot,
    gate: PartStressGate,
    run: Mapping[str, Any],
    *,
    q0: FloatArray,
    dt_s: float,
    what: Literal["stand", "walk"],
    events: Sequence[tuple[str, float, float]] = (),
    pace: Mapping[str, Any] | None = None,
    without: Mapping[str, Any] | None = None,
    other_runs: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """The part-health report of ``run``, a stand or a walk that ``gate`` watched.

    ``events`` are what shook the robot, each with the time it starts and ends to act on the part.
    ``pace`` says which slower walks were tried for the part, and which one ``run`` is.
    ``without`` is the same run by a controller that does not know the part: its
    ``peak_utilisation``, whether it ``completed`` and the ``steps_completed`` of a walk.
    """
    done = bool(run["stood"] if what == "stand" else run["walked"])
    kept = run.get("part_limit")
    rest = part.at_rest(q0)
    peak = gate.peak_utilisation
    during = next(
        (name for name, start, end in events if start <= gate.peak_time_s <= end), None
    )
    remarks = (
        [] if kept is None else _remarks(kept, peak, rest, without, done, what, during)
    )
    if pace is not None:
        remarks.insert(0, _pace_remark(pace))
    elif what == "walk" and during is not None and peak > 1.0:
        remarks.append(
            f"The part went over its limit in {during}. Steps that take longer land softer: give "
            "a larger single_support_s, or a shorter step_length_mm."
        )
    stops = what == "walk" and part.model.spec.stop_when_overstressed
    return part_health_report(
        part.model,
        gate.coefficients(),
        gate.times_s,
        dt_s=dt_s,
        steps_completed=int(done) if what == "stand" else int(run["steps_completed"]),
        counted="run" if what == "stand" else "step",
        gate={
            "kind": what,
            "stop_when_overstressed": stops,
            "stopped_the_walk": gate.tripped is not None,
            "stopped_at": gate.tripped,
            "peak_utilisation": round(peak, 6),
            "peak_during": during,
            "pace": None if pace is None else dict(pace),
            "nodes_watched": int(part.model.evaluated.sum()),
            "steps_observed": len(gate.history),
            "controller": None
            if kept is None
            else {**kept, "without": None if without is None else dict(without)},
        },
        other_runs=other_runs,
        standing={"at the start": round(rest, 6)},
        remarks=remarks,
    )


__all__ = (
    "PartOnRobot",
    "check_part_payload",
    "humanoid_part_report",
    "limit_acted",
    "part_on_robot",
)
