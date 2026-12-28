"""How far the real robot may be off from a planned run: ``robotics.run_band``.

The other steps simulate one robot, the one in the robot file. This drives the planned run with many
robots that could all be the real one (:mod:`piginot.robotics.run_band`), and later holds a joint log
of the real robot against them. What is known of the robot comes from the project: the run that was
simulated last with its payload, the drives that were fitted with how well the log fixed them, and
the part on the robot with its brief. What is not known is assumed, and the report says how much.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from piginot.harness.contracts import CapabilityDomain, CapabilitySpec, CostClass
from piginot.harness.domains.part_inputs import ONLY_WITH_KEY
from piginot.harness.domains.robotics_drives import _sibling
from piginot.harness.domains.robotics_motor_heat import _frictions
from piginot.harness.domains.robotics_part_health import (
    SHARED_SETTINGS,
    part_health_models,
)
from piginot.harness.domains.robotics_robots import (
    _ROBOT_ARG,
    _TOOL_LINK,
    _VEC3,
    _apply_locks,
    _finish,
    _load_model,
    run_file_for,
)
from piginot.harness.domains.robotics_working_limits import (
    _efforts,
    _Judged,
    _judged_part,
    _part,
    _payload_on,
    _solves,
)
from piginot.harness.registry import CapabilityRegistry
from piginot.harness.session import HarnessContext

if TYPE_CHECKING:
    from piginot.identify.joint_drives import JointLog
    from piginot.robotics.robot_model import RobotModel
    from piginot.robotics.run_band import PerJoint

_TRACK: Final = "control.robot_mpc_track"
_FIT: Final = "robotics.identify_joint_drives"
_FRICTION_ERROR: Final = 0.3
_ROTOR_ERROR: Final = 0.1
_MASS_ERROR: Final = 0.05
_CENTRE_ERROR_MM: Final = 5.0
_PAYLOAD_ERROR: Final = 0.05
_SERVO_HZ: Final = 10.0
_SERVO_ERROR: Final = 0.5
_NO_FRICTION_GIVEN: Final = 0.1
"""Where nothing is known of a joint's friction, it is anything up to this share of the effort limit."""
_DAY_TO_DAY: Final = 0.05
"""A fit sees one day. Friction changes with temperature and wear, and this much is taken for that."""


def _log_at(ctx: HarnessContext, rel: str, *, torque: bool) -> JointLog:
    from piginot.identify.joint_drives import read_joint_log

    path = ctx.resolve_path(rel)
    if not path.is_file():
        raise FileNotFoundError(f"joint log {rel!r} not found in the project")
    ctx.record_input(path)
    return read_joint_log(path.read_text(encoding="utf-8"), needs_torque=torque)


def _planned_run(
    ctx: HarnessContext, args: Mapping[str, Any], robot_file: str
) -> tuple[JointLog, str]:
    """The run the robot is to do: a file of the call, or the last one that was simulated."""
    given = args.get("run_path")
    rel = str(given or run_file_for(robot_file))
    if not given and not ctx.resolve_path(rel).is_file():
        raise FileNotFoundError(
            f"no planned run yet: drive the robot with {_TRACK} first, or name a CSV with time_s "
            "and q_<joint>_<unit> columns as run_path"
        )
    plan = _log_at(ctx, rel, torque=False)
    if str(plan.note.get("source", "")).startswith("control.humanoid"):
        raise ValueError(
            f"{rel} is a run of a robot on its feet. This looks at robots on a fixed base: drive "
            f"one with {_TRACK}, or name another run as run_path"
        )
    return plan, rel


def _as_in_the_run(
    saved: RobotModel, plan: JointLog
) -> tuple[RobotModel, list[dict[str, Any]]]:
    """The robot with the joints that the run moves. The others are held where the run held them."""
    names = {j.name: j for j in saved.moving_joints}
    held = plan.note.get("held_joints") or {}
    return _apply_locks(
        saved,
        {
            "free_joints": list(plan.joints),
            "locked_joints": {
                n: float(v)
                * (1000.0 if names[n].kind == "prismatic" else 180.0 / math.pi)
                for n, v in held.items()
                if n in names and n not in plan.joints
            },
        },
    )


def _fitted_rows(ctx: HarnessContext, path: Path) -> dict[str, Mapping[str, Any]]:
    """What the last drive fit says of each joint that its log fixed, with how well."""
    file = _sibling(ctx, path, "drives.report.json")
    if not file.is_file():
        return {}
    ctx.record_input(file)
    report = json.loads(file.read_text(encoding="utf-8"))
    return {
        str(r["joint"]): r["friction"]["estimate"]
        for r in report.get("joints", ())
        if r.get("verdict") == "IDENTIFIED" and "friction" in r
    }


def _fitted_off(
    fitted: Mapping[str, Mapping[str, Any]], joint: str, name: str, value: float
) -> float | None:
    """The standard deviation of a value from its fit, if the robot has that value."""
    row = (fitted.get(joint) or {}).get(name)
    if row is None or row["std"] is None:
        return None
    if abs(float(row["value"]) - value) > 0.01 * abs(value) + 1.0e-9:
        return None  # Changed since: by hand, or by another fit.
    return math.hypot(float(row["std"]), _DAY_TO_DAY * value)


def _known(
    joints: Sequence[str],
    values: Sequence[float],
    fitted: Mapping[str, Mapping[str, Any]],
    name: str,
    error: float,
) -> PerJoint:
    import numpy as np

    from piginot.robotics.run_band import PerJoint

    by_fit = [
        _fitted_off(fitted, j, name, v) for j, v in zip(joints, values, strict=True)
    ]
    return PerJoint(
        np.array(values, dtype=np.float64),
        np.array(
            [
                error * v if sd is None else sd
                for v, sd in zip(values, by_fit, strict=True)
            ],
            dtype=np.float64,
        ),
        np.array([sd is not None for sd in by_fit]),
    )


def _friction(
    model: RobotModel,
    fitted: Mapping[str, Mapping[str, Any]],
    limits: Any,
    error: float,
) -> tuple[PerJoint, PerJoint, list[dict[str, Any]]]:
    """Coulomb and viscous friction with how far they may be off, and that in words."""
    import numpy as np

    from piginot.robotics.run_band import PerJoint

    joints = model.moving_joints
    names = [j.name for j in joints]
    dry = _known(names, [j.friction for j in joints], fitted, "coulomb_nm", error)
    viscous = _known(names, [j.damping for j in joints], fitted, "viscous_nms", error)
    unknown = (dry.middle <= 0.0) & ~dry.fitted
    half = 0.5 * _NO_FRICTION_GIVEN * np.asarray(limits)
    dry = PerJoint(
        np.where(unknown, half, dry.middle),
        np.where(unknown, half, dry.off),
        dry.fitted,
    )

    def named(which: Any) -> str:
        chosen = [n for n, yes in zip(names, which, strict=True) if yes]
        return "every joint" if len(chosen) == len(names) else ", ".join(chosen)

    told = []
    if dry.fitted.any():
        told.append(
            f"{named(dry.fitted)}: as fitted from a log, with the spread of the fit and "
            f"{100.0 * _DAY_TO_DAY:g}% for temperature and wear"
        )
    stated = ~dry.fitted & ~unknown
    if stated.any():
        told.append(
            f"{named(stated)}: the robot file's, give or take {100.0 * error:g}%"
        )
    if unknown.any():
        told.append(
            f"{named(unknown)}: the robot file has no dry friction, so anything up to "
            f"{100.0 * _NO_FRICTION_GIVEN:g}% of the effort limit"
        )
    return (
        dry,
        viscous,
        [
            {
                "what": "friction",
                "how": "; ".join(told),
                "fitted": bool(dry.fitted.all()),
            }
        ],
    )


def _payload_of(
    ctx: HarnessContext, args: Mapping[str, Any], plan: JointLog
) -> tuple[float, tuple[float, float], str | None, Any]:
    """Expected and possible payload (kg), and its link and place if the run or call names them."""
    noted = plan.note.get("payload") or {}
    given = args.get("payload_kg")
    expected = float(noted.get("mass_kg", 0.0) if given is None else given)
    asked = args.get("payload_range_kg")
    if asked is None:
        low, high = (1.0 - _PAYLOAD_ERROR) * expected, (1.0 + _PAYLOAD_ERROR) * expected
    else:
        low, high = (float(v) for v in asked)
    if not low <= expected <= high:
        raise ValueError(
            f"payload_range_kg has to contain the payload that the robot expects, {expected:g} kg: "
            "give payload_kg as well if the run is to be done with another one"
        )
    link = args.get("tool_link")
    offset = args.get("payload_offset_mm")
    if link is None and noted:
        link = noted["link"]
        offset = noted["offset_mm"] if offset is None else offset
    return expected, (low, high), None if link is None else str(link), offset


#: What makes the band narrower, for each unknown.
_NARROWER: Final[Mapping[str, tuple[str, str | None]]] = {
    "friction": ("fit the drives to a log of the real robot", _FIT),
    "rotor_inertia": ("fit the drives to a log of the real robot", _FIT),
    "payload": ("weigh the payload and give the range that is left", None),
    "masses": ("weigh the robot's links, or ask its maker for their masses", None),
    "servo": (
        "give how stiff the robot's own position control is, or move more slowly",
        None,
    ),
}


#: What to do about a log that does not fit, for each cause that it is put down to.
_IF_SO: Final[Mapping[str, tuple[str, str | None]]] = {
    "payload": ("weigh the payload and run this again with it", None),
    "friction": (
        "look at that joint: a brake that drags, a cable, cold grease. If it stays, fit the drives",
        _FIT,
    ),
    "rotor_inertia": ("fit the drives to a log of the real robot", _FIT),
}


def _run_band(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
    import numpy as np

    from piginot.robotics.part_life import PartWithPayload, payloads_to_solve
    from piginot.robotics.rigid_body import KinematicTree
    from piginot.robotics.run_band import PlannedRun, Spread, run_band
    from piginot.robotics.working_limits import PartOnTool, seal, with_friction

    saved, path = _load_model(ctx, args)
    plan, run_file = _planned_run(ctx, args, ctx.relative_path(path))
    model, held = _as_in_the_run(saved, plan)
    judged = _Judged()
    part = _part(ctx, saved, args, judged)
    expected, possible, link, offset = _payload_of(ctx, args, plan)
    tool = link or model.default_tool_link()
    model.link(tool)
    if possible[1] > 0.0:
        on_part, at = _payload_on(part, tool, offset)
    else:
        on_part, at = False, [float(v) for v in offset or (0.0, 0.0, 0.0)]
    point = (at[0] / 1000.0, at[1] / 1000.0, at[2] / 1000.0)

    frictions, drives_file = _frictions(ctx, model, path)
    real = with_friction(model, {n: f for n, (f, _) in frictions.items()})
    tree = KinematicTree(real, payload_link=tool, payload_point_m=point)
    tree.check_dynamics_ready()
    joints = real.moving_joints
    names = [j.name for j in joints]
    limits = _efforts(real, args.get("effort_limits"))
    fitted = _fitted_rows(ctx, path)

    error = float(args.get("friction_error", _FRICTION_ERROR))
    dry, viscous, unknowns = _friction(real, fitted, limits, error)
    spins = float(args.get("rotor_error", _ROTOR_ERROR))
    rotor = _known(
        names, [j.armature for j in joints], fitted, "rotor_inertia_kgm2", spins
    )
    mass = float(args.get("mass_error", _MASS_ERROR))
    centre = float(args.get("centre_error_mm", _CENTRE_ERROR_MM))
    servo_hz = float(args.get("servo_frequency_hz", _SERVO_HZ))
    servo = float(args.get("servo_error", _SERVO_ERROR))
    unknowns += [
        {
            "what": "rotor_inertia",
            "how": "as fitted from a log, with the spread of the fit"
            if rotor.fitted.all()
            else "none, as in the robot file"
            if not rotor.middle.any()
            else f"the robot file's, give or take {100.0 * spins:g}%"
            + (", or as fitted" if rotor.fitted.any() else ""),
            "fitted": bool(rotor.fitted.all()),
        },
        {
            "what": "masses",
            "how": f"each link's mass give or take {100.0 * mass:g}%, its centre {centre:g} mm "
            "along each axis",
            "fitted": False,
        },
        {
            "what": "payload",
            "how": f"{possible[0]:.4g} to {possible[1]:.4g} kg, and the robot expects {expected:.4g} kg"
            if possible[1] > 0.0
            else "none",
            "fitted": False,
        },
        {
            "what": "servo",
            "how": f"a position control of {servo_hz:g} Hz, its stiffness give or take "
            f"{100.0 * servo:g}%",
            "fitted": False,
        },
    ]
    warnings = []
    without = [
        j.name
        for j, f in zip(joints, rotor.fitted, strict=True)
        if j.armature <= 0.0 and not f
    ]
    if without:
        warnings.append(
            f"The robot file has no rotor inertia for {', '.join(without)}, so none is in the "
            "band. Behind a high gear ratio it can be as much as the arm's own. Fitting the drives "
            "to a log finds it."
        )

    solved = None
    if part is not None:
        heaviest = possible[1] if on_part else 0.0
        solved = PartWithPayload(
            part_health_models(
                ctx,
                part,
                counted="cycle",
                payloads_kg=payloads_to_solve(heaviest),
                payload_point_mm=at if heaviest > 0.0 else None,
            )
        )
        _judged_part(judged, solved)
    order = [plan.joints.index(n) for n in names]
    planned = PlannedRun(
        tree=tree,
        tool=tool,
        point_m=point,
        time_s=plan.time_s,
        path=plan.q[:, order],
        payload_kg=expected,
        limits=limits,
        speed_limits=np.array(
            [math.inf if j.velocity_limit is None else j.velocity_limit for j in joints]
        ),
        spread=Spread(dry, viscous, rotor, mass, centre / 1000.0, possible, servo),
        servo_hz=servo_hz,
        part=None if solved is None else PartOnTool(solved, on_part),
    )
    named = args.get("log_path")
    log = None if named is None else _log_at(ctx, str(named), torque=True)
    doc = run_band(
        planned,
        count=int(args.get("robots", 200)),
        level=float(args.get("level", 0.9)),
        seed=int(args.get("seed", 0)),
        log=log,
        stop_at=ctx.stop_at,
    )
    stuck = [row for row in doc["held_still"] if row["robots"] > 0.1 * doc["robots"]]
    if stuck:
        named = ", ".join(f"{r['joint']} in {r['robots']}" for r in stuck)
        apart = ", ".join(r["joint"] for r in stuck if r["apart"])
        warnings.append(
            f"Friction holds joints (almost) still that the run moves: {named} of {doc['robots']} "
            "simulated robots. Their band says little about where the real joint goes"
            + (f", and the stated chance does not cover {apart}" if apart else "")
            + ". Give the joints' friction, or fit the drives to a log of the robot."
        )
    known = {u["what"]: u["fitted"] for u in unknowns}
    for row in doc["makes_it_wide"]:
        do, step = _NARROWER[row["what"]]
        if known[row["what"]]:
            do, step = "nothing: a log of the robot has fixed it already", None
        row |= {"do": do, "capability": step}
    if log is not None:
        doc["log"]["file"] = str(named)
        doc["log"]["simulated"] = bool(
            log.note.get("source")
            or log.csv_sha256 in (ctx.state_kv.get("simulated_joint_logs") or {})
        )
        for row in doc["log"]["explained_by"]:
            row["do"], row["capability"] = _IF_SO[row["what"]]
    doc |= {
        "model_sha256": model.model_sha256,
        "run_file": run_file,
        "run_source": plan.note.get("source"),
        "drives_file": drives_file,
        "unknowns": unknowns,
        "warnings": warnings,
        "not_checked": judged.document()["not_checked"],
    }
    return _finish(ctx, seal(doc), path, model, saved.model_sha256, held)


def _share(title: str, default: float, more: str = "") -> dict[str, Any]:
    return {
        "type": "number",
        "minimum": 0.0,
        "maximum": 0.95,
        "default": default,
        "title": title,
        **({"description": more} if more else {}),
    }


def register_run_band_capability(reg: CapabilityRegistry) -> None:
    settings = {
        k: SHARED_SETTINGS[k]
        for k in (
            "allowable_von_mises_mpa",
            "safety_factor",
            "interface_band_mm",
            "workspace_dir",
        )
    }
    reg.register(
        CapabilitySpec(
            name="robotics.run_band",
            domain=CapabilityDomain.ROBOTICS,
            summary="How far may the real robot be off from the planned run, and does its log fit?",
            description=(
                "Drives a planned run with many robots that could all be the real one. Their "
                "friction, rotor inertia, masses, payload and the stiffness of their own position "
                "control differ as much as is known: as well as a log fixed them where the drives "
                "were fitted with robotics.identify_joint_drives, else as stated here. Returns the "
                "band in which the whole run of such a robot stays with the asked chance: how far "
                "the tool is off its planned path, and each joint's position and torque. Also how "
                "many of the robots come to a torque or speed limit or take the mounted part over "
                "its stress limit, and which unknown makes the band wide. With log_path, a joint "
                "log of the real robot is held against the band: the torque is predicted along the "
                "measured motion, and if it does not fit, the causes that explain it are named, "
                "such as a heavier payload or a joint that rubs more. The run is the last one of "
                "control.robot_mpc_track unless run_path names another. For robots on a fixed "
                "base. One FEM solve with a part on the robot. About 2 s for each second of the "
                "run with 200 robots."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "robot": _ROBOT_ARG,
                    "run_path": {
                        "type": "string",
                        "title": "Planned run",
                        "description": (
                            "Project path of a CSV with time_s and q_<joint>_rad (or _deg, _m, "
                            "_mm). Default: the last run of control.robot_mpc_track."
                        ),
                    },
                    "log_path": {
                        "type": "string",
                        "title": "Log of the real robot",
                        "description": (
                            "Leave it out before the robot has run. A CSV with time_s, "
                            "q_<joint>_rad and tau_<joint>_nm for every joint that moves, evenly "
                            "spaced. The torque is the drive's at the joint, behind the gear, "
                            "with nothing taken off for friction."
                        ),
                    },
                    "payload_kg": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 10000.0,
                        "title": "Payload that the robot expects (kg)",
                        "description": "Default: the one of the planned run.",
                    },
                    "payload_range_kg": {
                        "type": "array",
                        "items": {"type": "number", "minimum": 0.0, "maximum": 10000.0},
                        "minItems": 2,
                        "maxItems": 2,
                        "title": "Payload it may really have, lightest and heaviest (kg)",
                        "description": "Default: 5% less and more than expected.",
                    },
                    "tool_link": {
                        **_TOOL_LINK,
                        "title": "Link that carries the payload",
                        "description": "Default: as in the planned run, else the end of the arm.",
                    },
                    "payload_offset_mm": {
                        **_VEC3,
                        "title": "Where the payload sits on that link (mm)",
                        "description": "Default: as in the planned run, else the link's origin.",
                    },
                    "friction_error": _share(
                        "Joint friction may be off by this share",
                        _FRICTION_ERROR,
                        "For joints whose drive is not fitted. Fitted ones take the spread of "
                        "their fit.",
                    ),
                    "rotor_error": _share(
                        "Rotor inertia may be off by this share", _ROTOR_ERROR
                    ),
                    "mass_error": _share(
                        "Each link's mass may be off by this share", _MASS_ERROR
                    ),
                    "centre_error_mm": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 1000.0,
                        "default": _CENTRE_ERROR_MM,
                        "title": "Each link's centre of mass may be off by (mm)",
                    },
                    "servo_frequency_hz": {
                        "type": "number",
                        "minimum": 1.0,
                        "maximum": 100.0,
                        "default": _SERVO_HZ,
                        "title": "How fast the robot's own position control is (Hz)",
                        "description": (
                            "The natural frequency with which it brings a joint back that is off."
                        ),
                    },
                    "servo_error": _share(
                        "Its stiffness may be off by this share", _SERVO_ERROR
                    ),
                    "robots": {
                        "type": "integer",
                        "minimum": 40,
                        "maximum": 2000,
                        "default": 200,
                        "title": "Robots to try",
                    },
                    "level": {
                        "type": "number",
                        "minimum": 0.5,
                        "maximum": 0.99,
                        "default": 0.9,
                        "title": "Share of such robots that the band has to hold",
                        "description": "0.99 needs 200 robots or more.",
                    },
                    "check_part": {
                        "type": "boolean",
                        "default": True,
                        "title": "Judge the part mounted on the robot",
                    },
                    "part_health_settings": {
                        **{ONLY_WITH_KEY: {"check_part": [True]}},
                        "type": "object",
                        "title": "Part check settings",
                        "description": (
                            "Leave a field out for the design brief's value or the default."
                        ),
                        "properties": settings,
                        "additionalProperties": False,
                    },
                    "effort_limits": {
                        "type": "array",
                        "items": {"type": "number", "exclusiveMinimum": 0.0},
                        "maxItems": 64,
                    },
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
            fem_solve_estimate=_solves,
            tags=(
                *("robotics", "uncertainty", "sim-to-real", "payload", "friction"),
                *("conformal", "monte-carlo", "log", "part-health", "dynamics"),
            ),
            epistemic_scope=(
                "Rigid-body simulations of robots that differ as stated, each behind a simulated "
                "position control. The chance holds for robots drawn like these. The real robot is "
                "in it only as far as its log was given."
            ),
        ),
        _run_band,
    )


__all__ = ("register_run_band_capability",)
