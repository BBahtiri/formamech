"""Your robot's motors: can they keep repeating a run without overheating?

The torque limits of a robot file say what a joint can do once. What it can do for a shift is
decided by the heat its motor sheds. These capabilities take a run the project already has and
answer that:

* ``robotics.motor_heat`` repeats a run (the joint log that ``control.robot_mpc_track``,
  ``control.humanoid_stand`` and ``control.humanoid_walk`` leave behind, or a logged run of the
  real robot) and follows the winding of every motor: which one passes its limit first and when,
  and how long a rest would make the run sustainable.
* ``robotics.simulate_motor_temperature_log`` writes the log a warm-up of the robot would give
  with known motors, so the fit can be tried and checked against a known answer.
* ``robotics.identify_motor_thermal`` fits each motor's thermal values to a warm-up log and keeps
  them as ``robots/<name>.motors.json``, which ``robotics.motor_heat`` then uses in place of the
  datasheet's.

The friction heat comes from the drives that ``robotics.identify_joint_drives`` fitted, or from
the robot file.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from piginot.harness.contracts import CapabilityDomain, CapabilitySpec, CostClass
from piginot.harness.domains.robotics_drives import (
    _JOINT_NAMES,
    _seal,
    _sibling,
    _torque_unit,
    _write_json,
    _write_text,
)
from piginot.harness.domains.robotics_robots import _ROBOT_ARG, _load_model
from piginot.harness.registry import CapabilityRegistry
from piginot.harness.session import HarnessContext

if TYPE_CHECKING:
    from piginot.identify.joint_drives import JointLog
    from piginot.robotics.actuator_thermal import HeatCycle, MotorThermal
    from piginot.robotics.drivetrain import LuGreFriction

WARM_UP_SCHEMA = "formamech.simulated-warm-up-log-v1"
THERMAL_FIT_SCHEMA = "formamech.motor-thermal-fit-v1"
_SAME_POSE_RAD = math.radians(5.0)
_SAME_POSE_M = 0.01
_PREVIEW_POINTS = 240

_MOTORS_ARG: dict[str, Any] = {
    "type": "array",
    "maxItems": 64,
    "title": "Motors",
    "description": (
        "The motors, from their datasheets. Joints with the same motor share an entry, and an "
        "entry without joints is for every joint no other entry names. Kept in "
        "robots/<name>.motors.json, so give them once. The copper loss needs the winding "
        "resistance, torque constant and gear ratio, or the loss itself."
    ),
    "items": {
        "type": "object",
        "title": "Motor",
        "properties": {
            "joints": {
                **_JOINT_NAMES,
                "title": "Joints with this motor",
                "description": "Default: every joint no other entry names.",
            },
            "winding_resistance_ohm": {
                "type": "number",
                "exclusiveMinimum": 0,
                "title": "Winding resistance (Ω)",
                "description": (
                    "At 25 C, for the current the torque constant is given in: the "
                    "terminal resistance of a DC motor; 1.5 times the phase-to-phase "
                    "resistance when the torque constant is per ampere RMS of a three-phase "
                    "motor."
                ),
            },
            "torque_constant_nm_per_a": {
                "type": "number",
                "exclusiveMinimum": 0,
                "title": "Torque constant, before the gearbox (N·m/A)",
            },
            "gear_ratio": {
                "type": "number",
                "exclusiveMinimum": 0,
                "title": "Gear ratio (motor turns per joint turn)",
            },
            "copper_loss_w_per_nm2": {
                "type": "number",
                "exclusiveMinimum": 0,
                "title": "Copper loss per squared joint torque (W/(N·m)²)",
                "description": (
                    "Instead of the three above: the electrical power that holds a torque at "
                    "standstill, divided by the torque squared (joint side; per N squared for a "
                    "slider)."
                ),
            },
            "max_winding_c": {
                "type": "number",
                "minimum": 40,
                "maximum": 250,
                "default": 120,
                "title": "Highest winding temperature (°C)",
            },
            "winding_housing_k_per_w": {
                "type": "number",
                "exclusiveMinimum": 0,
                "title": "Thermal resistance winding to housing (K/W)",
            },
            "housing_ambient_k_per_w": {
                "type": "number",
                "exclusiveMinimum": 0,
                "title": "Thermal resistance housing to air (K/W)",
            },
            "winding_time_constant_s": {
                "type": "number",
                "exclusiveMinimum": 0,
                "title": "Thermal time constant of the winding (s)",
            },
            "housing_time_constant_s": {
                "type": "number",
                "exclusiveMinimum": 0,
                "title": "Thermal time constant of the motor (s)",
            },
            "winding_j_per_k": {
                "type": "number",
                "exclusiveMinimum": 0,
                "title": "Heat capacity of the winding, instead of its time constant (J/K)",
            },
            "housing_j_per_k": {
                "type": "number",
                "exclusiveMinimum": 0,
                "title": "Heat capacity of the housing, instead of its time constant (J/K)",
            },
        },
        "additionalProperties": False,
    },
}
_AMBIENT_ARG: dict[str, Any] = {
    "type": "number",
    "minimum": -40,
    "maximum": 80,
    "default": 25,
    "title": "Air temperature (°C)",
}
_RUN_ARG: dict[str, Any] = {
    "type": "string",
    "title": "Run",
    "description": (
        "Project path of the run's joint log CSV (time_s, q_<joint>_<unit>, "
        "tau_<joint>_<unit>). Default: the last run of control.robot_mpc_track, "
        "control.humanoid_stand or control.humanoid_walk."
    ),
}


# --- what the project knows about the robot's motors and joints ---------------------------------


def _read_log(ctx: HarnessContext, raw: Any, missing: str) -> tuple[JointLog, str]:
    from piginot.identify.joint_drives import read_joint_log

    if not raw:
        raise FileNotFoundError(missing)
    path = ctx.resolve_path(str(raw))
    if not path.is_file():
        raise FileNotFoundError(f"joint log {raw!r} not found in the project")
    rel = ctx.relative_path(path)
    return read_joint_log(path.read_text(encoding="utf-8"), source={"file": rel}), rel


def _robot_of(
    ctx: HarnessContext, args: Mapping[str, Any], log: JointLog
) -> tuple[Any, Path, list[str]]:
    """The robot a log belongs to: the one asked for, the one the log names, or the last one."""
    named = log.note.get("robot_file")
    own = {**args}
    if not own.get("robot") and named and ctx.resolve_path(str(named)).is_file():
        own["robot"] = str(named)
    model, path = _load_model(ctx, own)
    unknown = sorted(set(log.joints) - {j.name for j in model.moving_joints})
    if unknown:
        raise ValueError(
            f"the log has joints that {ctx.relative_path(path)} does not have: "
            f"{', '.join(unknown)}"
        )
    warnings = []
    was = log.note.get("model_sha256")
    if was and was != model.model_sha256:
        warnings.append(
            "the robot file changed since this run was made (a part mounted, drives fitted): "
            "run it again for torques that fit the robot as it is now"
        )
    return model, path, warnings


def _frictions(
    ctx: HarnessContext, model: Any, path: Path
) -> tuple[dict[str, tuple[LuGreFriction, str]], str | None]:
    """Each joint's friction, from the fitted drives where the project has them."""
    from piginot.robotics.actuator_thermal import joint_frictions
    from piginot.robotics.drivetrain import drives_from_document

    file = _sibling(ctx, path, "drives.json")
    if not file.is_file():
        return joint_frictions(model), None
    names = {j.name for j in model.moving_joints}
    drives = [
        d
        for d in drives_from_document(json.loads(file.read_text(encoding="utf-8")))
        if d.joint in names
    ]
    return joint_frictions(model, drives), ctx.relative_path(file)


def _drives_not_in_run(
    log: JointLog, model: Any, frictions: Mapping[str, tuple[LuGreFriction, str]]
) -> list[str]:
    """Say when a simulated run worked against less, or more, friction than the fitted drives have.

    FormaMech's own runs use the Coulomb friction of the robot file. A drive that was fitted but
    not written into that file is not in their torque.
    """
    if not str(log.note.get("source", "")).startswith("control."):
        return []
    apart = [
        j.name
        for j in model.moving_joints
        if j.name in log.joints
        and frictions[j.name][1] == "fitted drive"
        and abs(frictions[j.name][0].coulomb_nm - j.friction)
        > 0.01 * max(frictions[j.name][0].coulomb_nm, j.friction)
    ]
    if not apart:
        return []
    return [
        f"{', '.join(apart)}: the fitted drive's Coulomb friction is not the one in the robot "
        "file, which this run's torques work against. Fit the drives with apply_to_robot and "
        "run the robot again"
    ]


def _saved_motors(
    ctx: HarnessContext, model: Any, path: Path
) -> dict[str, MotorThermal]:
    from piginot.robotics.actuator_thermal import motors_from_document

    file = _sibling(ctx, path, "motors.json")
    if not file.is_file():
        return {}
    names = {j.name for j in model.moving_joints}
    doc = json.loads(file.read_text(encoding="utf-8"))
    return {m.joint: m for m in motors_from_document(doc) if m.joint in names}


def _save_motors(
    ctx: HarnessContext, model: Any, path: Path, motors: Mapping[str, MotorThermal]
) -> str:
    from piginot.robotics.actuator_thermal import motors_document

    rows = [motors[j.name] for j in model.moving_joints if j.name in motors]
    return _write_json(
        ctx, _sibling(ctx, path, "motors.json"), motors_document(model.name, rows)
    )


def _given_motors(model: Any, args: Mapping[str, Any]) -> dict[str, MotorThermal]:
    """The datasheet entries of a call, one motor per joint."""
    from piginot.robotics.actuator_thermal import datasheet_motor

    names = [j.name for j in model.moving_joints]
    out: dict[str, MotorThermal] = {}
    entries = list(args.get("motors") or [])
    if sum(not e.get("joints") for e in entries) > 1:
        raise ValueError("only one entry of motors may leave out its joints")
    # The entry for the remaining joints comes last.
    for entry in sorted(entries, key=lambda e: not e.get("joints")):
        values = {k: v for k, v in entry.items() if k != "joints"}
        for joint in entry.get("joints") or [n for n in names if n not in out]:
            if joint not in names:
                raise ValueError(
                    f"motors names joint {joint!r}, which the robot does not have; its joints "
                    f"are {', '.join(names)}"
                )
            if joint in out:
                raise ValueError(f"motors gives joint {joint!r} twice")
            out[str(joint)] = datasheet_motor(str(joint), values)
    return out


def _motors(
    ctx: HarnessContext, model: Any, path: Path, args: Mapping[str, Any]
) -> tuple[dict[str, MotorThermal], str | None, list[str]]:
    """The robot's motors: the saved ones, updated by the call's datasheet entries and saved.

    A motor fitted to a warm-up log keeps its fitted thermal values as long as the copper loss
    given is the one it was fitted with.
    """
    motors = _saved_motors(ctx, model, path)
    given = _given_motors(model, args)
    notes: list[str] = []
    kept: list[str] = []
    for joint, new in given.items():
        old = motors.get(joint)
        same = old is not None and math.isclose(
            old.copper_loss_w_per_nm2, new.copper_loss_w_per_nm2, rel_tol=1.0e-6
        )
        if (
            old is not None
            and old.source == "fitted"
            and same
            and bool(args.get("keep_fitted", True))
        ):
            motors[joint] = replace(old, max_winding_c=new.max_winding_c)
            kept.append(joint)
        else:
            motors[joint] = new
    if kept:
        notes.append(
            f"{', '.join(kept)}: the thermal values fitted to a warm-up log are kept over the "
            "datasheet's (keep_fitted: false goes back to the datasheet)"
        )
    file = _sibling(ctx, path, "motors.json")
    rel = ctx.relative_path(file) if file.is_file() else None
    if given:
        rel = _save_motors(ctx, model, path, motors)
    return motors, rel, notes


# --- the run ----------------------------------------------------------------------------------


def _window(log: JointLog, args: Mapping[str, Any]) -> tuple[float, float, str]:
    """The part of the run that is repeated: asked for, named by the run, or all of it."""
    end = log.duration_s
    asked = args.get("from_s") is not None or args.get("to_s") is not None
    named = log.note.get("cycle")
    if asked:
        lo = float(args.get("from_s") or 0.0)
        hi = float(end if args.get("to_s") is None else args["to_s"])
        what = "the part asked for"
    elif isinstance(named, Mapping) and not args.get("whole_run", False):
        lo, hi = float(named["from_s"]), float(named["to_s"])
        what = str(named.get("what", "the part the run names"))
    else:
        return 0.0, end, "the whole run"
    if not (0.0 <= lo < hi <= end + 1.0e-6):
        raise ValueError(
            f"the part of the run from {lo:g} s to {hi:g} s is not inside it (0 to {end:g} s)"
        )
    return lo, min(hi, end), what


def _playback(log: JointLog, inside: Any, kinds: Mapping[str, str], asked: str) -> str:
    """Repeat a run that ends where it started; play any other there and back."""
    if asked != "auto":
        return asked
    q = log.q[inside]
    gap = np.abs(q[-1] - q[0])
    tol = np.array(
        [
            _SAME_POSE_M if kinds[j] == "prismatic" else _SAME_POSE_RAD
            for j in log.joints
        ]
    )
    return "repeat" if bool(np.all(gap <= tol)) else "there_and_back"


class _Run:
    """A joint log turned into the heat sources of its repeated part."""

    def __init__(
        self,
        log: JointLog,
        model: Any,
        frictions: Mapping[str, tuple[LuGreFriction, str]],
        args: Mapping[str, Any],
        *,
        playback: str | None = None,
    ) -> None:
        from piginot.robotics.actuator_thermal import (
            FRICTION_IN_TORQUE,
            heat_cycle,
            held_torque_sq,
            joint_speed,
            motor_torque,
        )

        kinds = {j.name: j.kind for j in model.moving_joints}
        self.kinds = [kinds[j] for j in log.joints]
        contains = str(
            args.get("friction_in_torque") or log.note.get("friction_in_torque", "all")
        )
        if contains not in FRICTION_IN_TORQUE:
            raise ValueError(
                f"the log says its torque holds {contains!r} friction; known are "
                f"{', '.join(FRICTION_IN_TORQUE)}"
            )
        lo, hi, what = _window(log, args)
        speed = joint_speed(log.time_s, log.q)
        tau, friction = motor_torque(
            log.tau,
            speed,
            [frictions[j][0] for j in log.joints],
            contains,  # type: ignore[arg-type]
        )
        half = 0.5 * float(np.median(np.diff(log.time_s)))
        inside = (log.time_s >= lo - half) & (log.time_s <= hi + half)
        self.time_s = log.time_s[inside]
        self.q = log.q[inside]
        self.tau = tau[inside]
        self.friction = friction[inside]
        self.playback = playback or _playback(
            log, inside, kinds, str(args.get("playback", "auto"))
        )
        self.held_sq = held_torque_sq(log.time_s, tau)
        self.cycle: HeatCycle = heat_cycle(
            log.joints,
            self.time_s,
            self.tau,
            self.friction,
            speed[inside],
            playback=self.playback,  # type: ignore[arg-type]
        )
        self.document = {
            "source": log.note.get("source"),
            "simulated": bool(log.note),
            "sha256": log.csv_sha256,
            "duration_s": round(log.duration_s, 6),
            "from_s": round(lo, 6),
            "to_s": round(hi, 6),
            "part": what,
            "playback": self.playback,
            "friction_in_torque": contains,
        }


_NO_RUN = (
    "no run to repeat yet: drive the robot with control.robot_mpc_track, stand or walk it with "
    "control.humanoid_stand or control.humanoid_walk, or give log_path, the joint log of a real "
    "run"
)


def _motor_rows(
    joints: Sequence[str], motors: Mapping[str, MotorThermal]
) -> list[dict[str, Any]]:
    return [
        {k: v for k, v in motors[j].document().items() if k != "log_covariance"}
        for j in joints
        if j in motors
    ]


def register_motor_heat_capabilities(reg: CapabilityRegistry) -> None:
    def _heat(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        from piginot.robotics.actuator_thermal import (
            HeatQuestion,
            example_motors,
            motor_heat_report,
        )

        log, rel = _read_log(
            ctx, args.get("log_path") or ctx.state_kv.get("last_joint_run"), _NO_RUN
        )
        model, path, warnings = _robot_of(ctx, args, log)
        frictions, drives_rel = _frictions(ctx, model, path)
        warnings += _drives_not_in_run(log, model, frictions)
        run = _Run(log, model, frictions, args)
        motors, motors_rel, notes = _motors(ctx, model, path, args)
        if bool(args.get("example_motors", False)):
            for m in example_motors(model):
                if m.joint not in motors or motors[m.joint].thermal is None:
                    motors[m.joint] = m
        minutes = args.get("duration_min")
        start = args.get("start_temperatures_c") or {}
        doc = motor_heat_report(
            run.cycle,
            motors,
            HeatQuestion(
                duration_s=None if minutes is None else 60.0 * float(minutes),
                ambient_c=float(args.get("ambient_c", 25.0)),
                margin_k=float(args.get("margin_k", 10.0)),
                rest_s=float(args.get("rest_s", 0.0)),
                rest_holds_pose=bool(args.get("rest_holds_pose", False)),
                start_c={str(k): (float(v), float(v)) for k, v in start.items()},
            ),
            held_sq=run.held_sq,
            torque_units=[_torque_unit(k) for k in run.kinds],
            friction_sources={j: s for j, (_, s) in frictions.items()},
        )
        left_out = [
            j.name for j in model.moving_joints if j.name not in set(log.joints)
        ]
        if left_out:
            warnings.append(
                f"{', '.join(left_out)}: not in the run (held fixed), so the torque that holds "
                "them and its heat are not judged"
            )
        doc["warnings"] = warnings + notes + doc["warnings"]
        doc["run"] = {"file": rel, **run.document}
        doc["robot_file"] = ctx.relative_path(path)
        doc["model_sha256"] = model.model_sha256
        doc["joints_not_in_run"] = left_out
        doc["motors"] = _motor_rows(log.joints, motors)
        doc["motors_file"] = motors_rel
        doc["drives_file"] = drives_rel
        doc["next_steps"] = [
            "robotics.identify_motor_thermal",
            "robotics.identify_joint_drives",
            "control.robot_mpc_track",
        ]
        return _seal(ctx, doc)

    reg.register(
        CapabilitySpec(
            name="robotics.motor_heat",
            domain=CapabilityDomain.ROBOTICS,
            summary="How long can your robot keep repeating a run before a motor overheats?",
            description=(
                "Repeats a run and follows the winding temperature of every motor. The run is the "
                "last one of control.robot_mpc_track, control.humanoid_stand or "
                "control.humanoid_walk (a walk repeats one steady stride), or a joint log of the "
                "real robot. Each motor is a winding and a housing: the winding takes the copper "
                "loss of the run's torques, the housing the joint's friction loss (from "
                "robotics.identify_joint_drives, or the robot file), and the copper's resistance "
                "rises as it warms. The motors come from their datasheets (motors) or from a "
                "fit to a warm-up log (robotics.identify_motor_thermal), and are kept in "
                "robots/<name>.motors.json. Returns PASS, FAIL or REFUSED; the motor that passes "
                "its limit first and when; the temperature each one settles at, or that it never "
                "settles; the torque each can hold for ever; and the shortest rest per cycle that "
                "makes the run sustainable. REFUSED when a motor has no thermal values, when they "
                "are made-up examples (example_motors), or when the limit lies inside the fitted "
                "values' spread. A model estimate: heat passed between joints, iron losses, "
                "load-dependent gear losses and changing air flow are not modelled. About a second."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "log_path": _RUN_ARG,
                    "robot": _ROBOT_ARG,
                    "duration_min": {
                        "type": "number",
                        "exclusiveMinimum": 0,
                        "maximum": 100000,
                        "title": "How long it must keep going, if not for ever",
                    },
                    "ambient_c": _AMBIENT_ARG,
                    "margin_k": {
                        "type": "number",
                        "minimum": 0,
                        "maximum": 100,
                        "default": 10,
                        "title": "Margin below the highest winding temperature (K)",
                    },
                    "rest_s": {
                        "type": "number",
                        "minimum": 0,
                        "maximum": 86400,
                        "default": 0,
                        "title": "Rest in each cycle",
                    },
                    "rest_holds_pose": {
                        "type": "boolean",
                        "default": False,
                        "title": "The motors hold the pose during the rest",
                        "description": (
                            "On: the rest keeps the torque the run ends with. Off: brakes hold "
                            "the joints, or the robot is parked, and the motors only cool."
                        ),
                    },
                    "motors": _MOTORS_ARG,
                    "example_motors": {
                        "type": "boolean",
                        "default": False,
                        "title": "Fill in made-up example motors",
                        "description": (
                            "For joints without thermal values, to see how the check works. The "
                            "verdict stays REFUSED."
                        ),
                    },
                    "playback": {
                        "type": "string",
                        "enum": ["auto", "repeat", "there_and_back"],
                        "default": "auto",
                        "title": "How the run is repeated",
                        "description": (
                            "auto repeats a run that ends where it started and plays any other "
                            "there and back."
                        ),
                    },
                    "from_s": {
                        "type": "number",
                        "minimum": 0,
                        "title": "Repeat only the part from",
                    },
                    "to_s": {
                        "type": "number",
                        "exclusiveMinimum": 0,
                        "title": "Repeat only the part up to",
                    },
                    "whole_run": {
                        "type": "boolean",
                        "default": False,
                        "title": "Repeat the whole walk, not one stride",
                    },
                    "start_temperatures_c": {
                        "type": "object",
                        "additionalProperties": {
                            "type": "number",
                            "minimum": -40,
                            "maximum": 250,
                        },
                        "maxProperties": 64,
                        "title": "Motors already warm (°C, by joint)",
                    },
                    "friction_in_torque": {
                        "type": "string",
                        "enum": ["all", "viscous", "none"],
                        "title": "Friction already in the log's torque",
                        "description": (
                            "Which friction the logged torque works against: all for a measured "
                            "drive torque; a simulation may leave out Coulomb friction (viscous) "
                            "or all of it (none). Default: what the log says, else all."
                        ),
                    },
                    "keep_fitted": {
                        "type": "boolean",
                        "default": True,
                        "title": "Keep fitted thermal values over the datasheet's",
                    },
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=(
                "robotics",
                "motors",
                "thermal",
                "duty-cycle",
                "drives",
                "digital-twin",
            ),
            units={"duration_min": "min"},
        ),
        _heat,
    )
    _register_warm_up(reg)
    _register_fit(reg)


def _register_warm_up(reg: CapabilityRegistry) -> None:
    def _simulate(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        from piginot.identify.motor_thermal import WarmUpPlan, simulate_warm_up
        from piginot.robotics.actuator_thermal import example_motors, motors_document

        log, rel = _read_log(
            ctx, args.get("log_path") or ctx.state_kv.get("last_joint_run"), _NO_RUN
        )
        model, path, warnings = _robot_of(ctx, args, log)
        frictions, _ = _frictions(ctx, model, path)
        run = _Run(log, model, frictions, args, playback="there_and_back")
        known = {**_saved_motors(ctx, model, path), **_given_motors(model, args)}
        example = {m.joint: m for m in example_motors(model)}
        motors = [
            known[j] if j in known and known[j].thermal is not None else example[j]
            for j in log.joints
        ]
        measure = [str(m) for m in args.get("measure") or ["winding"]]
        plan = WarmUpPlan(
            work_s=60.0 * float(args.get("work_min", 40.0)),
            cool_s=60.0 * float(args.get("cool_min", 20.0)),
            block_s=float(args.get("block_s", 240.0)),
            pause_s=float(args.get("pause_s", 60.0)),
            sample_rate_hz=float(args.get("sample_rate_hz", 10.0)),
            noise_k=float(args.get("noise_k", 0.3)),
            measure=tuple(measure),
            seed=int(args.get("seed", 0)),
        )
        ambient = float(args.get("ambient_c", 25.0))
        text, times, winding = simulate_warm_up(
            run.cycle,
            run.time_s,
            run.q,
            run.tau,
            run.friction,
            motors,
            plan,
            ambient_c=ambient,
            kinds=run.kinds,
            note={
                "source": "robotics.simulate_motor_temperature_log",
                "robot_file": ctx.relative_path(path),
                "model_sha256": model.model_sha256,
                "friction_in_torque": "all",
                "simulated_warm_up": True,
            },
        )
        log_rel = _write_text(ctx, _sibling(ctx, path, "warmup_log.csv"), text)
        truth = motors_document(model.name, motors)
        truth_rel = _write_json(ctx, _sibling(ctx, path, "warmup_motors.json"), truth)
        sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
        ctx.state_kv["last_warm_up_log"] = log_rel
        ctx.state_kv["simulated_warm_up_logs"] = {
            **dict(ctx.state_kv.get("simulated_warm_up_logs") or {}),
            sha: truth_rel,
        }
        idx = np.unique(
            np.linspace(0, times.size - 1, min(_PREVIEW_POINTS, times.size)).astype(int)
        )
        doc: dict[str, Any] = {
            "schema": WARM_UP_SCHEMA,
            "robot_file": ctx.relative_path(path),
            "model_sha256": model.model_sha256,
            "run": {"file": rel, **run.document},
            "joint_names": list(log.joints),
            "log_file": log_rel,
            "log_sha256": sha,
            "motors_file": truth_rel,
            "motors": _motor_rows(log.joints, {m.joint: m for m in motors}),
            "plan": {
                "work_s": plan.work_s,
                "cool_s": plan.cool_s,
                "block_s": plan.block_s,
                "pause_s": plan.pause_s,
                "sample_rate_hz": plan.sample_rate_hz,
                "noise_k": plan.noise_k,
                "resolution_k": plan.resolution_k,
                "measured": measure,
                "seed": plan.seed,
            },
            "ambient_c": ambient,
            "duration_s": round(float(times[-1]), 6),
            "samples": int(times.size),
            "hottest_winding_c": [round(float(v), 3) for v in winding.max(axis=0)],
            "winding_preview": {
                "time_s": [round(float(v), 3) for v in times[idx]],
                "values": [
                    [round(float(v), 3) for v in winding[idx, k]]
                    for k in range(winding.shape[1])
                ],
            },
            "warnings": warnings,
            "epistemic_scope": (
                "A simulated log: FormaMech's own two-node motor model with the values in the "
                "motors file and the noise shown. It tests the fit against a known answer; it "
                "says nothing about the real robot."
            ),
            "next_steps": ["robotics.identify_motor_thermal"],
        }
        return _seal(ctx, doc)

    reg.register(
        CapabilitySpec(
            name="robotics.simulate_motor_temperature_log",
            domain=CapabilityDomain.ROBOTICS,
            summary="Try the motor temperature fit without hardware: simulate a warm-up.",
            description=(
                "Writes the log a warm-up of the robot would give: the last run (or the one "
                "given) played there and back in blocks of work with pauses, then a cool-down, "
                "with motors whose thermal values are known (the project's, those given, or "
                "made-up examples). The log holds joint angles, drive torques, winding or housing "
                "temperatures with sensor noise, and the air temperature, as "
                "robots/<name>.warmup_log.csv; the true motors are written beside it, so "
                "robotics.identify_motor_thermal can be checked against a known answer. It is "
                "also a template for the log to record on the real robot. A few seconds."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "log_path": _RUN_ARG,
                    "robot": _ROBOT_ARG,
                    "motors": _MOTORS_ARG,
                    "work_min": {
                        "type": "number",
                        "minimum": 1,
                        "maximum": 240,
                        "default": 40,
                        "title": "Working time",
                    },
                    "cool_min": {
                        "type": "number",
                        "minimum": 0,
                        "maximum": 240,
                        "default": 20,
                        "title": "Cooling down after it",
                    },
                    "block_s": {
                        "type": "number",
                        "minimum": 10,
                        "maximum": 14400,
                        "default": 240,
                        "title": "Work without a pause for",
                    },
                    "pause_s": {
                        "type": "number",
                        "minimum": 0,
                        "maximum": 3600,
                        "default": 60,
                        "title": "Pause between blocks",
                        "description": (
                            "The pauses show the winding's own fast cooling, which tells it "
                            "apart from the housing."
                        ),
                    },
                    "measure": {
                        "type": "array",
                        "items": {"type": "string", "enum": ["winding", "housing"]},
                        "minItems": 1,
                        "maxItems": 2,
                        "uniqueItems": True,
                        "default": ["winding"],
                        "title": "Temperatures the log holds",
                    },
                    "sample_rate_hz": {
                        "type": "number",
                        "minimum": 5,
                        "maximum": 50,
                        "default": 10,
                    },
                    "noise_k": {
                        "type": "number",
                        "minimum": 0,
                        "maximum": 5,
                        "default": 0.3,
                        "title": "Noise of the temperature readings (K)",
                    },
                    "ambient_c": _AMBIENT_ARG,
                    "seed": {
                        "type": "integer",
                        "minimum": 0,
                        "maximum": 2**31 - 1,
                        "default": 0,
                    },
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("robotics", "motors", "thermal", "identification", "simulation"),
            units={"work_min": "min", "cool_min": "min"},
        ),
        _simulate,
    )


def _known_answer(
    report: Mapping[str, Any], truth: Mapping[str, MotorThermal]
) -> list[dict[str, Any]]:
    """Fitted against true thermal values, per joint, for a log FormaMech simulated."""
    from piginot.robotics.actuator_thermal import THERMAL_NAMES

    rows = []
    for r in report["joints"]:
        true, fit = truth.get(r["joint"]), r.get("estimate")
        if true is None or fit is None:
            continue
        values = []
        for name in THERMAL_NAMES:
            t = getattr(true, name)
            f = float(fit[name]["value"])
            if t is not None and fit[name]["fitted"]:
                values.append(
                    {
                        "name": name,
                        "true": float(t),
                        "fitted": f,
                        "relative_error": (f - float(t)) / float(t),
                    }
                )
        rows.append({"joint": r["joint"], "values": values})
    return rows


def _register_fit(reg: CapabilityRegistry) -> None:
    def _identify(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        from piginot.identify.motor_thermal import identify_motor_thermal
        from piginot.robotics.actuator_thermal import motors_from_document

        log, _ = _read_log(
            ctx,
            args.get("log_path") or ctx.state_kv.get("last_warm_up_log"),
            "no warm-up log: record one on the robot (joint angles, drive torques and "
            "winding_<joint>_c or housing_<joint>_c over ten minutes or more), upload it and "
            "give log_path, or simulate one with robotics.simulate_motor_temperature_log",
        )
        validation = None
        if args.get("validation_log_path"):
            validation, _ = _read_log(ctx, args["validation_log_path"], "")
        model, path, warnings = _robot_of(ctx, args, log)
        frictions, drives_rel = _frictions(ctx, model, path)
        truth_rel = (ctx.state_kv.get("simulated_warm_up_logs") or {}).get(
            log.csv_sha256
        )
        # The note alone also marks a simulated log, such as one opened in another project.
        simulated = bool(truth_rel) or bool(log.note)
        truth: dict[str, MotorThermal] = {}
        if truth_rel and ctx.resolve_path(str(truth_rel)).is_file():
            ctx.record_input(str(truth_rel))
            text = ctx.resolve_path(str(truth_rel)).read_text(encoding="utf-8")
            truth = {m.joint: m for m in motors_from_document(json.loads(text))}
        if simulated:
            motors_rel = None
            motors = {**_saved_motors(ctx, model, path), **_given_motors(model, args)}
            for joint, m in truth.items():
                # Trying it out: the motor's electrical values are known, as from a datasheet.
                sees_winding = joint in log.winding_c
                motors[joint] = replace(
                    m,
                    winding_j_per_k=None if sees_winding else m.winding_j_per_k,
                    winding_housing_k_per_w=None
                    if sees_winding
                    else m.winding_housing_k_per_w,
                    housing_j_per_k=None,
                    housing_ambient_k_per_w=None,
                )
        else:
            motors, motors_rel, notes = _motors(ctx, model, path, args)
            warnings += notes
        report, fitted = identify_motor_thermal(
            log,
            motors,
            {j: f for j, (f, _) in frictions.items()},
            ambient_c=None
            if args.get("ambient_c") is None
            else float(args["ambient_c"]),
            joints=[str(n) for n in args["joints"]] if args.get("joints") else None,
            validation_log=validation,
            simulated=simulated,
        )
        report_rel = _write_json(ctx, _sibling(ctx, path, "motors.report.json"), report)
        saved: list[str] = []
        if fitted and not simulated:
            motors |= {m.joint: m for m in fitted}
            motors_rel = _save_motors(ctx, model, path, motors)
            saved = [m.joint for m in fitted]
        no_friction = [
            r["joint"]
            for r in report["joints"]
            if frictions[r["joint"]][1] == "none" and r.get("estimate")
        ]
        if no_friction:
            warnings.append(
                f"no friction is known for {', '.join(no_friction)}: its heat is taken as "
                "copper loss, which moves the thermal values. Fit the drives first "
                "(robotics.identify_joint_drives)"
            )
        out: dict[str, Any] = {
            "schema": THERMAL_FIT_SCHEMA,
            "report": report,
            "report_file": report_rel,
            "robot_file": ctx.relative_path(path),
            "drives_file": drives_rel,
            "motors_file": motors_rel,
            "saved_joints": saved,
            "simulated_log": simulated,
            "note": (
                "a fit to a simulated log is not kept as your robot's motors"
                if simulated
                else "the identified joints' thermal values are kept in the motors file and "
                "used by robotics.motor_heat"
                if saved
                else "no joint was identified, so the motors file is unchanged"
            ),
            "known_answer": None
            if not truth
            else {"motors_file": truth_rel, "joints": _known_answer(report, truth)},
            "warnings": warnings,
            "next_steps": ["robotics.motor_heat"],
        }
        return _seal(ctx, out)

    reg.register(
        CapabilitySpec(
            name="robotics.identify_motor_thermal",
            domain=CapabilityDomain.ROBOTICS,
            summary="Fit your robot's motors' heat-up and cool-down to a logged warm-up.",
            description=(
                "Reads a joint log CSV with temperatures (time_s, q_<joint>_<unit>, "
                "tau_<joint>_<unit>, winding_<joint>_c as the drive reports it or "
                "housing_<joint>_c, and ambient_c) of ten minutes or more of repeated motion and "
                "the cool-down after it, at 5 Hz or faster. With each motor's copper loss from its "
                "datasheet (motors, or robots/<name>.motors.json) and the joint's fitted "
                "friction, it fits the heat capacities of winding and housing and the thermal "
                "resistances between them and to the air, as built into the robot. Verdict per "
                "joint: IDENTIFIED when the log fixes every value within 20 % and the model "
                "predicts held-out fifths of the log, else AMBIGUOUS or REFUSED with what to log "
                "instead. Identified joints are kept in robots/<name>.motors.json with their "
                "spread, and robotics.motor_heat uses them. A log with only housing temperatures "
                "needs the winding's datasheet values. A validation log gives the misfit on "
                "another run. On a log from robotics.simulate_motor_temperature_log the fitted "
                "values are set against the true ones and not kept. A calibration, not a "
                "validation."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "log_path": {
                        "type": "string",
                        "title": "Warm-up log",
                        "description": (
                            "Project path of the log CSV. Default: the warm-up simulated last."
                        ),
                    },
                    "validation_log_path": {
                        "type": "string",
                        "title": "Second log to test the fit on",
                    },
                    "robot": _ROBOT_ARG,
                    "motors": _MOTORS_ARG,
                    "ambient_c": {
                        "type": "number",
                        "minimum": -40,
                        "maximum": 80,
                        "title": "Air temperature (°C, if the log has no ambient_c)",
                    },
                    "joints": {
                        **_JOINT_NAMES,
                        "description": (
                            "Fit only these joints. Default: every joint with a temperature."
                        ),
                    },
                    "keep_fitted": {
                        "type": "boolean",
                        "default": True,
                        "title": "Keep earlier fitted values for joints this log does not fix",
                    },
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=(
                "robotics",
                "motors",
                "thermal",
                "identification",
                "calibration",
                "digital-twin",
            ),
        ),
        _identify,
    )


__all__ = ("register_motor_heat_capabilities",)
