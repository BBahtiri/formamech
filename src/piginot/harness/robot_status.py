"""Where a robot in the project stands: what was run on it, what no longer fits, what is next.

The robotics steps hand one saved robot to each other: a mounted part or a fitted drive changes
that file, and every pose, run, grasp or export before the change was made for another robot.
:func:`robot_status` walks the steps in the order a person would take them and reads the answer
from what the project already records: the session ledger names, for each run, the robot file it
read and its hash (:mod:`piginot.harness.artifacts`), and keeps the run's result. Nothing is
computed again, and no step needs a record of its own.

A step is ``done`` (run on the robot as it is now), ``check`` (run, and the answer was no),
``out_of_date`` (something it read has changed since) or ``to_do``. The Workbench shows this as the
robot card, ``robotics.robot_status`` gives it to an agent, and :func:`open_steps` turns it into
the next steps offered after every robotics call.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal

from piginot.harness.artifacts import (
    KIND_INFO,
    ArtifactKind,
    beside_robot,
    saved_robots,
)
from piginot.harness.convergence import is_solved_run
from piginot.harness.file_hashes import hash_project_paths

if TYPE_CHECKING:
    from piginot.harness.registry import CapabilityRegistry

ROBOT_STATUS_SCHEMA: Final = "formamech.robot-status-v1"
MAX_NEXT_STEPS: Final = 5

State = Literal["done", "check", "out_of_date", "to_do"]
#: What a result says in one line, and whether the answer is good (None: it has no yes or no).
Headline = Callable[[Mapping[str, Any]], tuple[bool | None, str]]


def _num(value: Any, digits: int = 1) -> str:
    text = f"{float(value):.{digits}f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def _pose(r: Mapping[str, Any]) -> tuple[bool | None, str]:
    dyn = r.get("dynamics") or {}
    if not dyn.get("available"):
        return None, "tool position and limits checked; the robot file has no masses"
    good = bool(dyn["within_effort_limits"])
    most = dyn.get("max_static_payload_kg")
    text = f"{'holds' if good else 'cannot hold'} {_num(r['payload_kg'])} kg"
    if most is not None:
        text += f", at most {_num(most)} kg at this pose"
    return good and not r["self_collision"]["in_collision"], text


#: A move that ends this far off (degrees or mm, any joint) did not get there: the filter stops in
#: front of an obstacle it finds no way past, or the run was too short.
_NOT_THERE: Final = 10.0


def _mpc(r: Mapping[str, Any]) -> tuple[bool | None, str]:
    run = r["closed_loop"]
    # A run with the fast filter is repeated with the lightest and the heaviest payload.
    runs = [run, *(r.get("payload_checks") or ())]
    clear = [
        float(v)
        for one in runs
        for v in (one.get("min_clearance_mm"), one.get("min_self_clearance_mm"))
        if v is not None
    ]
    unit = "°" if set(r.get("joint_units", ())) <= {"deg"} else " (° or mm)"
    short = float(run["max_joint_error_final"]) > _NOT_THERE
    text = f"{'stops' if short else 'ends within'} {_num(run['max_joint_error_final'])}{unit} "
    text += "short of the target" if short else "of the target"
    if clear:
        text = f"closest approach {_num(min(clear))} mm, {text}"
    unfiltered = run["max_filter_ms"] is None
    too_fast = run.get("filter_covers_braking") is False
    if unfiltered:
        text = f"run without the safety filter, {text}"
    elif too_fast:
        text = f"too fast to stop within the filter's look-ahead, {text}"
    hit = any(one["violated"] or one.get("self_collided") for one in runs)
    part_ok, part = _part(r)
    good = not (hit or unfiltered or too_fast or short) and part_ok
    return good, text + part


def _part(r: Mapping[str, Any]) -> tuple[bool, str]:
    """What a run with ``part_health`` says of the mounted part, to put after its headline."""
    health = r.get("part_health")
    if not health:
        return True, ""
    peak = 100.0 * max(
        [health["peak"]["utilisation"], *(health.get("other_runs") or {}).values()]
    )
    if health["verdict"] == "REFUSED":
        return (
            False,
            f", your part at {_num(peak, 0)}% of its stress limit (not judged)",
        )
    if health["verdict"] == "FAIL" and peak <= 100.0:
        return False, ", your part does not last its service life"
    return health[
        "verdict"
    ] == "PASS", f", your part at {_num(peak, 0)}% of its stress limit"


def _fingertip(r: Mapping[str, Any]) -> tuple[bool | None, str]:
    top = r["levels"][-1]
    return None, (
        f"slips at {_num(top['half_slip_tangential_force_n'], 2)} N when squeezed with "
        f"{_num(top['normal_force_n'])} N"
    )


def _grasp(r: Mapping[str, Any]) -> tuple[bool | None, str]:
    mass, force = _num(r["object"]["mass_kg"], 2), _num(r["grasp_force_n"])
    pad, twist = r.get("tactile") or {}, r.get("twist") or {}
    if not r["holds"]:
        return False, f"{mass} kg slips at {force} N"
    if pad.get("pad_holds") is False:
        return False, f"{mass} kg slips off the fingertips at {force} N"
    if twist.get("checked") and not twist["holds"]:
        return False, f"{mass} kg swivels between the fingers at {force} N"
    if not r["joint_torques"]["within_effort_limits"]:
        return False, f"{mass} kg at {force} N asks more torque than a joint has"
    if not pad.get("own_fingertip"):
        return True, f"holds {mass} kg at {force} N"
    if not pad["available"]:
        return False, f"your fingertips were not measured at {force} N"
    return True, f"holds {mass} kg at {force} N on your fingertips"


def _sole(r: Mapping[str, Any]) -> tuple[bool | None, str]:
    return (
        None,
        f"sinks {_num(r['one_foot_sink_mm'], 2)} mm with the weight on one foot",
    )


def _stand(r: Mapping[str, Any]) -> tuple[bool | None, str]:
    run = r["balance"]
    seconds = _num(r["duration_s"], 2)
    part_ok, part = _part(r)
    text = f"stood for {seconds} s" if run["stood"] else f"fell within {seconds} s"
    return bool(run["stood"]) and part_ok, text + part


def _walk(r: Mapping[str, Any]) -> tuple[bool | None, str]:
    run = r["walk"]
    count = f"{run['steps_completed']} of {run['steps_planned']} steps"
    good = bool(run["walked"]) and run["steps_completed"] == run["steps_planned"]
    part_ok, part = _part(r)
    distance = _num(1000.0 * float(run["distance_m"]), 0)
    return good and part_ok, f"{count}, {distance} mm{part}"


def _count(steps: float) -> str:
    """A number of steps to about two digits: 3.4 million."""
    for size, word in ((1e12, "trillion"), (1e9, "billion"), (1e6, "million")):
        if steps >= size:
            return f"{float(f'{steps / size:.2g}'):g} {word}"
    return f"{float(f'{steps:.2g}'):,.0f}"


def _part_life(r: Mapping[str, Any]) -> tuple[bool | None, str]:
    life, peak = r["life"], r["peak"]
    if peak["utilisation"] > 1.0:
        text = f"over its stress limit in the hardest of {r['walks_counted']} walks"
    elif life["steps_to_crack"] is None:
        text = "cracks in its first load cycle"
    elif life["steps_to_crack"] >= life["most_counted"]:
        text = f"no crack in {_count(life['most_counted'])} steps"
    else:
        text = (
            f"cracks after about {_count(life['steps_to_crack'])} steps, likely "
            f"{_count(life['likely_from'])} to {_count(life['likely_to'])}"
        )
    if r["verdict"] == "REFUSED":
        text += ", not proven yet"
    return r["verdict"] == "PASS", text


def _hours(hours: float) -> str:
    """Hours as people say them, in years from two years of work around the clock."""
    if hours >= 17_520.0:
        return f"{_count(hours / 8_760.0)} years"
    return f"{_num(hours, 0 if hours >= 10.0 else 1)} h"


def _life_used(r: Mapping[str, Any]) -> tuple[bool | None, str]:
    life = r["life"]
    if not r["entries"]:
        return None, "a new part, nothing counted yet"
    used = 100.0 * life["used_range"][1]
    text = {
        "fine": f"{f'at most {_num(used)}' if used >= 0.1 else 'under 0.1'}% of its life used",
        "unsure": "the logs do not tell how much of its life is used",
        "plan": "replace it at the next service",
        "replace": "replace it before the robot works on",
        "inspect": "was over its allowable stress, inspect it",
    }[life["state"]]
    if life["state"] in ("fine", "plan"):
        least = life["hours_left_range"][0]
        more = "more than " if least >= life["most_hours"] else "at least "
        text += f", {more}{_hours(least)} left at this work"
    return life["state"] == "fine", text


def _limits(r: Mapping[str, Any]) -> tuple[bool | None, str]:
    """The heaviest payload, and the edge with about half of it."""
    walk = r["task"] == "walk"
    edges = [
        row
        for row in r["limits"]
        if row["speed_mm_s" if walk else "move_time_s"] is not None
    ]
    if not edges:
        return False, f"cannot do it: {r['limits'][0]['stopped_by']['text']}"
    middle = edges[len(edges) // 2]
    text = f"up to {_num(r['heaviest']['payload_kg'])} kg"
    if walk:
        text += f", {_num(middle['speed_mm_s'], 0)} mm/s with "
    else:
        text += f", {_num(middle['move_time_s'], 2)} s a move with "
    text += f"{_num(middle['payload_kg'])} kg"
    if middle["stopped_by"] is not None:
        text += f", then {middle['stopped_by']['text']}"
    return None, text


def _band(r: Mapping[str, Any]) -> tuple[bool | None, str]:
    """What a log of the real robot says, else how far the robot may be off."""
    reached = ""
    over = {k: c for k, c in r["limits"].items() if c["over"]}
    if over:
        what, most = max(over.items(), key=lambda kv: int(kv[1]["over"]))
        limit = {"part": "your part's stress limit"}.get(what, f"a {what[6:]} limit")
        reached = f", but {most['over']} of {most['robots']} robots reach {limit}"
    log = r["log"]
    if log is not None:
        whose = "a simulated log" if log["simulated"] else "the log of the real robot"
        if log["fits"]:
            # A fit says which robots are meant, not that they stay within their limits.
            return not over, f"{whose} fits the band{reached}"
        why = "; ".join(c["text"] for c in log["explained_by"])
        return False, f"{whose} does not fit: {why or 'cause unknown'}"
    text = (
        f"within {_num(r['tool']['most_off_mm'])} mm of its path in "
        f"{_num(100.0 * r['level'])} of 100 cases{reached}"
    )
    return (False if over else None), text


def _heat(r: Mapping[str, Any]) -> tuple[bool | None, str]:
    if r["verdict"] == "PASS":
        return True, "no motor reaches its limit"
    over = r.get("first_over")
    if over:
        minutes = float(over["time_s"]) / 60.0
        return False, f"{over['joint']} overheats after {_num(minutes)} min"
    return False, "no verdict yet: give your motors' datasheet values"


def _contact(r: Mapping[str, Any]) -> tuple[bool | None, str]:
    failing = [name for name, s in r["summary"].items() if s["verdict"] == "fail"]
    if failing:
        return False, f"too much for: {', '.join(failing)}"
    unsolved = [name for name, s in r["summary"].items() if s["verdict"] != "pass"]
    if unsolved or r["verdict"] != "pass":
        return False, f"no answer yet for: {', '.join(unsolved) or 'some regions'}"
    return True, f"within the limits for {', '.join(r['summary'])}"


def _export(r: Mapping[str, Any]) -> tuple[bool | None, str]:
    return None, f"files in {r['output_dir']}"


def _node(r: Mapping[str, Any]) -> tuple[bool | None, str]:
    tested = "the filter you tested" if r["tested_in"] else "a filter no run has tested"
    return None, f"{tested}, in {r['output_dir']}"


def _evidence(r: Mapping[str, Any]) -> tuple[bool | None, str]:
    count = len(r["open_points"])
    points = f"{count} open point{'' if count == 1 else 's'}"
    return None, f"{points if count else 'no open point'}, in {r['package_file']}"


def _contact_log(r: Mapping[str, Any]) -> tuple[bool | None, str]:
    slip, jam = r["slip"], r["jam"]
    if r["verdict"] == "slip_unclear":
        return False, (
            f"sideways force up to {_num(slip['friction_shown'], 2)} times the press, more than "
            f"friction {_num(slip['friction_mu'], 2)} allows on one surface"
        )
    slips = slip["event_count"] if slip["one_surface"] else 0
    if r["verdict"] != "clear":
        found = [
            f"{what} {'once' if n == 1 else f'{n} times'}"
            for what, n in (("slipped", slips), ("jammed", jam["jam_count"]))
            if n
        ]
        return False, " and ".join(found)
    text = f"no slip in {_num(r['contact']['contact_s'])} s of contact"
    return True, text + (", no jam" if jam["checked"] else "; jams not checked")


def _controller(r: Mapping[str, Any]) -> tuple[bool | None, str]:
    checks, where = r["checks"], f"in {r['output_dir']}"
    if not checks["compiled"]:
        return None, f"C code {where}, not compiled here: run its test on your computer"
    other = checks["mujoco"]
    if other is not None and not other["passed"]:
        return False, f"the C code does not get there in MuJoCo: {other['text']}"
    took = checks["step_time_ms"]
    part = r.get("part")
    keeps = f", keeps your part below {_num(part['held_mpa'], 2)} MPa" if part else ""
    return True, (
        f"C code {where}: {checks['native']['text']}, {_num(took['mean'], 2)} ms per step{keeps}"
    )


@dataclass(frozen=True, slots=True)
class FlowStep:
    """One step of bringing a robot from its file to hardware."""

    capability: str
    label: str
    #: The question the step answers, shown while it is open.
    asks: str
    headline: Headline | None = None
    optional: bool = False
    #: ``None`` for every robot, or only ones that ``"stand"`` on feet, or a fixed ``"arm"``.
    robots: Literal["stand", "arm"] | None = None


IMPORT: Final = FlowStep(
    "robotics.import_robot", "Robot in the project", "Which robot are you working on?"
)
MOUNT: Final = FlowStep(
    "robotics.mount_part_on_robot",
    "Your part on the robot",
    "What does your part add to the robot's mass?",
    optional=True,
)
DRIVES: Final = FlowStep(
    "robotics.identify_joint_drives",
    "Real joint friction",
    "How much do the real joints rub?",
    optional=True,
)
#: What the checks and what came out of them are collected in.
EVIDENCE: Final = FlowStep(
    "export.robot_evidence_package",
    "Evidence for a safety engineer",
    "Can someone else judge the robot from what you checked?",
    _evidence,
    optional=True,
)
#: The steps in the order a person takes them. Import, part and drives change the robot itself,
#: so their state is read from the robot; the others are runs of it.
FLOW: Final[tuple[FlowStep, ...]] = (
    IMPORT,
    MOUNT,
    DRIVES,
    FlowStep(
        "robotics.robot_pose",
        "Pose and payload",
        "Can it hold the payload where it has to work?",
        _pose,
    ),
    FlowStep(
        "control.robot_mpc_track",
        "Motion with the safety filter",
        "Does it reach the target without hitting anything?",
        _mpc,
        robots="arm",
    ),
    FlowStep(
        "robotics.fingertip_pad",
        "Your fingertip",
        "When does your own soft pad start to slip?",
        _fingertip,
        optional=True,
    ),
    FlowStep(
        "robotics.robot_grasp_check",
        "Grasp",
        "Will the fingers hold the object?",
        _grasp,
        optional=True,
    ),
    FlowStep(
        "robotics.sole_pad",
        "Soft soles",
        "How far do the feet sink into their pads?",
        _sole,
        optional=True,
        robots="stand",
    ),
    FlowStep(
        "control.humanoid_stand",
        "Standing",
        "Does it keep its balance when pushed?",
        _stand,
        robots="stand",
    ),
    FlowStep(
        "control.humanoid_walk",
        "Walking",
        "Does it get there on its own feet?",
        _walk,
        robots="stand",
    ),
    FlowStep(
        "robotics.part_life",
        "Life of your part",
        "How many steps does your part last when every walk differs?",
        _part_life,
        optional=True,
        robots="stand",
    ),
    FlowStep(
        "robotics.part_life_used",
        "Life your part has used",
        "How much of its life did your part use up in the runs so far?",
        _life_used,
        optional=True,
    ),
    FlowStep(
        "robotics.motor_heat",
        "Motor heat",
        "How long can it repeat the run before a motor overheats?",
        _heat,
    ),
    FlowStep(
        "robotics.working_limits",
        "Payload and speed limits",
        "How heavy and how fast can it work, and what stops it?",
        _limits,
        optional=True,
    ),
    FlowStep(
        "robotics.run_band",
        "Real robot against the plan",
        "How far may the real robot be off, and does its log fit?",
        _band,
        optional=True,
        robots="arm",
    ),
    FlowStep(
        "robotics.contact_pressure_check",
        "Contact with a person",
        "What would the tool do to someone it touches?",
        _contact,
        optional=True,
    ),
    FlowStep(
        "export.robot_model",
        "Robot files for other simulators",
        "Do you need it in MuJoCo, Isaac or ROS?",
        _export,
    ),
    FlowStep(
        "export.ros2_robot_safety_package",
        "ROS 2 safety node",
        "Do you want the limits guarded on the robot?",
        _node,
    ),
    FlowStep(
        "export.humanoid_controller_c99",
        "Controller as C code",
        "Do you want this controller on the robot's own computer?",
        _controller,
        robots="stand",
    ),
    FlowStep(
        "robotics.contact_log_check",
        "Contact log from a test",
        "Did the contact slip or jam in the test?",
        _contact_log,
        optional=True,
    ),
    EVIDENCE,
)


@dataclass(frozen=True, slots=True)
class ProjectView:
    """What the status is read from; the harness fills it in."""

    root: Path
    registry: CapabilityRegistry
    session_state: Mapping[str, Any]
    ledger: Sequence[Mapping[str, Any]]
    stored_result: Callable[[Any], Mapping[str, Any] | None]


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


def _has_feet(robot: Mapping[str, Any]) -> bool:
    from piginot.robotics.robot_model import feet_named

    return feet_named([str(link["name"]) for link in robot["links"]]) is not None


@dataclass(frozen=True, slots=True)
class StepRun:
    """Where one step stands, with the run that says so if there is one."""

    step: FlowStep
    state: State
    detail: str | None
    entry: Mapping[str, Any] | None = None
    result: Mapping[str, Any] | None = None
    #: What the result answers: yes, no, or a number that somebody has to judge.
    good: bool | None = None


def runs_of(
    view: ProjectView, capability: str, robot: str
) -> Iterator[Mapping[str, Any]]:
    """The successful runs of a capability that read this robot, the newest first."""
    for entry in view.ledger[::-1]:
        if entry.get("capability") != capability or not is_solved_run(entry):
            continue
        for row in entry.get("used_files") or ():
            if row.get("kind") == ArtifactKind.ROBOT.value and row["path"] == robot:
                yield entry
                break


def _changed_since(view: ProjectView, entry: Mapping[str, Any]) -> list[str]:
    """What the run read that is not the same any more, in words."""
    own = {row["path"] for row in entry.get("generated_files") or ()}
    read = [r for r in entry.get("used_files") or () if r["path"] not in own]
    now = {
        r["path"]: r.get("sha256")
        for r in hash_project_paths(view.root, [(r["path"], None) for r in read])
    }
    changed = [r for r in read if now.get(r["path"]) != r.get("sha256")]
    labels = [
        KIND_INFO[ArtifactKind(r["kind"])].label for r in changed if r.get("kind")
    ]
    # A file without a kind belongs to one that has one (a mesh to its part), so it is
    # only named when it changed on its own.
    return list(dict.fromkeys(labels or [str(r["path"]) for r in changed]))


def _run_state(view: ProjectView, step: FlowStep, robot: str) -> StepRun:
    entry = next(runs_of(view, step.capability, robot), None)
    if entry is None:
        return StepRun(step, "to_do", None)
    result = view.stored_result(entry.get("result_sha256"))
    changed = _changed_since(view, entry)
    if changed:
        text = f"the {' and the '.join(changed)} changed since"
        return StepRun(step, "out_of_date", text, entry, result)
    if step.headline is None:
        return StepRun(step, "done", None, entry, result)
    if result is None:
        return StepRun(step, "done", "its result is no longer in the project", entry)
    try:
        good, text = step.headline(result)
    except (KeyError, TypeError):
        # Kept by a version that recorded other fields: the answer cannot be read, so ask again.
        text = "its result is from another version of FormaMech"
        return StepRun(step, "out_of_date", text, entry, result)
    state: State = "check" if good is False else "done"
    return StepRun(step, state, text, entry, result, good)


def _mounted_part(
    view: ProjectView, robot: Mapping[str, Any]
) -> tuple[State, str | None]:
    parts = robot.get("mounted_parts") or []
    if not parts:
        return "to_do", None
    part = parts[-1]
    info = KIND_INFO[ArtifactKind.PART_MESH]
    # Mounting keeps the hash of the mesh itself, not of the preview that marks a meshed part.
    mesh = Path(part["workspace_dir"], str(info.workspace_file)).with_name(
        info.with_files[0]
    )
    text = f"{_num(part['mass_kg'], 3)} kg on {part['parent_link']}"
    rows = hash_project_paths(view.root, [(mesh.as_posix(), None)])
    if part.get("mesh_sha256") and (
        not rows or rows[0].get("sha256") != part["mesh_sha256"]
    ):
        return "out_of_date", f"{text}; the part was meshed again since"
    return "done", text


def _fitted_drives(
    view: ProjectView, robot_file: str, robot: Mapping[str, Any]
) -> tuple[State, str | None]:
    ending = KIND_INFO[ArtifactKind.JOINT_DRIVES].beside_robot or ""
    doc = _read_json(view.root / beside_robot(robot_file, ending))
    moving = [j for j in robot["joints"] if j["kind"] != "fixed"]
    from_file = sum(1 for j in moving if float(j.get("friction") or 0.0) > 0.0)
    if doc is None:
        return "to_do", (
            f"{from_file} of {len(moving)} joints have friction from the robot file"
            if from_file
            else None
        )
    rubs = {j["name"]: float(j.get("friction") or 0.0) for j in moving}
    fitted = {
        d["joint"]: float(d["friction"]["coulomb_nm"])
        for d in doc.get("drives", ())
        if d.get("joint") in rubs
    }
    apart = [n for n, c in fitted.items() if abs(rubs[n] - c) > 0.01 * max(rubs[n], c)]
    text = f"{len(fitted)} of {len(moving)} joints fitted to a log"
    if apart:
        return "check", f"{text}, but not written into the robot"
    return "done", text


def _row(step: FlowStep, state: State, detail: str | None) -> dict[str, Any]:
    return {
        "capability": step.capability,
        "label": step.label,
        "asks": step.asks,
        "optional": step.optional,
        "state": state,
        "detail": detail,
    }


def current_robot(view: ProjectView, robot: str | None = None) -> str | None:
    """The robot asked for, else the one the project works on, if its file is there."""
    raw = robot or view.session_state.get("last_robot")
    if not raw:
        return None
    rel = Path(str(raw).replace("\\", "/")).as_posix()
    return rel if (view.root / rel).is_file() else None


def _moving(robot: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    return [j for j in robot["joints"] if j["kind"] != "fixed"]


def step_runs(view: ProjectView, robot_file: str) -> list[StepRun]:
    """Every step that this robot has, in the order of the flow."""
    robot = _read_json(view.root / robot_file)
    if robot is None or "links" not in robot or "joints" not in robot:
        raise ValueError(f"{robot_file} is not a robot saved by robotics.import_robot")
    kind = "stand" if _has_feet(robot) else "arm"
    runs: list[StepRun] = []
    for step in FLOW:
        if step.robots not in (None, kind):
            continue
        if step is IMPORT:
            count = len(_moving(robot))
            moves = "joint that moves" if count == 1 else "joints that move"
            runs.append(StepRun(step, "done", f"{count} {moves}"))
        elif step is MOUNT:
            runs.append(StepRun(step, *_mounted_part(view, robot)))
        elif step is DRIVES:
            runs.append(StepRun(step, *_fitted_drives(view, robot_file, robot)))
        elif step is EVIDENCE:
            runs.append(_with_every_run(view, _run_state(view, step, robot_file), runs))
        else:
            runs.append(_run_state(view, step, robot_file))
    return runs


def _with_every_run(
    view: ProjectView, package: StepRun, others: Sequence[StepRun]
) -> StepRun:
    """The evidence is out of date as soon as a check was made that is not in it."""
    if package.entry is None or package.state == "out_of_date":
        return package
    place = {e.get("entry_sha256"): i for i, e in enumerate(view.ledger)}
    made = place[package.entry.get("entry_sha256")]
    newer = [
        r.step.label
        for r in others
        if r.entry is not None and place[r.entry.get("entry_sha256")] > made
    ]
    if not newer:
        return package
    text = f"newer runs are not in it: {', '.join(newer)}"
    return replace(package, state="out_of_date", detail=text)


def _steps(view: ProjectView, robot_file: str) -> list[dict[str, Any]]:
    from piginot.harness.plan import missing_inputs

    rows: list[dict[str, Any]] = []
    for run in step_runs(view, robot_file):
        row = _row(run.step, run.state, run.detail)
        if run.entry is not None:
            row["run"] = {
                "entry_sha256": run.entry.get("entry_sha256"),
                "timestamp_utc": run.entry.get("timestamp_utc"),
                "receipt_sha256": run.entry.get("receipt_sha256"),
            }
        if run.state != "done":
            spec, _ = view.registry.get(run.step.capability)
            row["missing"] = missing_inputs(
                view.registry,
                spec,
                {"robot": robot_file},
                workspace_root=view.root,
                session_state=view.session_state,
            )
        rows.append(row)
    return rows


def _next(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Open steps that can run now, in the order of the flow; optional ones after the others.

    A step that waits for a file is left out: the steps that make it come before it.
    """
    out: list[dict[str, Any]] = []
    for row in sorted(rows, key=lambda r: bool(r["optional"])):
        if row["state"] == "done" or row["missing"]:
            continue
        why = {
            "out_of_date": f"{row['label']} is out of date: {row['detail']}",
            "check": f"{row['label']} is not good yet: {row['detail']}",
        }.get(str(row["state"]), row["asks"])
        out.append({"capability": row["capability"], "why": why})
    return out


def open_steps(view: ProjectView) -> tuple[str, ...]:
    """Capabilities to offer next for the project's current robot, most useful first."""
    robot = current_robot(view)
    if robot is None:
        return (IMPORT.capability,)
    try:
        rows = _steps(view, robot)
    except ValueError:
        # The saved robot cannot be read. The call these steps follow may not even be about it,
        # so it does not fail; importing the robot again is what helps.
        return (IMPORT.capability,)
    return tuple(str(n["capability"]) for n in _next(rows))


def robot_status(view: ProjectView, robot: str | None = None) -> dict[str, Any]:
    """The robot, each step's state, and what to do next."""
    others = saved_robots(view.root)
    current = current_robot(view, robot)
    if robot and current is None:
        raise FileNotFoundError(
            f"robot file {robot} not found; import it with robotics.import_robot"
        )
    if current is None:
        return {
            "schema": ROBOT_STATUS_SCHEMA,
            "robot": None,
            "robots": others,
            "steps": [_row(IMPORT, "to_do", None)],
            "next_steps": [{"capability": IMPORT.capability, "why": IMPORT.asks}],
        }
    doc = _read_json(view.root / current) or {}
    rows = _steps(view, current)
    return {
        "schema": ROBOT_STATUS_SCHEMA,
        "robot": {
            "file": current,
            "name": doc["name"],
            "model_sha256": doc.get("model_sha256"),
            "joints": len(_moving(doc)),
            "stands": _has_feet(doc),
        },
        "robots": others,
        "steps": rows,
        "next_steps": _next(rows)[:MAX_NEXT_STEPS],
    }


__all__ = (
    "DRIVES",
    "EVIDENCE",
    "FLOW",
    "MAX_NEXT_STEPS",
    "ROBOT_STATUS_SCHEMA",
    "MOUNT",
    "FlowStep",
    "ProjectView",
    "StepRun",
    "current_robot",
    "open_steps",
    "robot_status",
    "runs_of",
    "step_runs",
)
