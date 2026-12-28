"""How heavy and how fast the robot can work, and what stops it: ``robotics.working_limits``.

Other steps check one move or one walk with one payload. This looks for the edge: for each payload the
fastest move (:mod:`piginot.robotics.working_limits`) or walk (:mod:`piginot.robotics.walking_limits`),
and which limit is behind it. Everything it judges by comes from the project: the limits in the
robot file, the fitted drives, the saved motors, the part on the robot with its brief, and the last
grasp that was checked. What is missing is named, with the step that gives it.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from piginot.harness.contracts import CapabilityDomain, CapabilitySpec, CostClass
from piginot.harness.domains.part_inputs import ONLY_WITH_KEY
from piginot.harness.domains.robotics_humanoid import (
    hold_joints,
    saved_sole,
    walk_setup,
)
from piginot.harness.domains.robotics_motor_heat import _frictions, _saved_motors
from piginot.harness.domains.robotics_part_health import (
    SHARED_SETTINGS,
    MountedPartFiles,
    mounted_part,
    part_health_models,
    part_health_settings_arg,
)
from piginot.harness.domains.robotics_robots import (
    _FREE,
    _JOINTS,
    _LOCKED,
    _ROBOT_ARG,
    _TOOL_LINK,
    _VEC3,
    _apply_locks,
    _finish,
    _load_model,
)
from piginot.harness.registry import CapabilityRegistry
from piginot.harness.session import HarnessContext

if TYPE_CHECKING:
    from piginot.robotics.part_life import PartWithPayload
    from piginot.robotics.robot_model import RobotModel
    from piginot.robotics.working_limits import CarriedPart, Motors, Move

_MOVE, _WALK = "move", "walk"
_IF_MOVE: Final = {ONLY_WITH_KEY: {"task": [_MOVE]}}
_IF_WALK: Final = {ONLY_WITH_KEY: {"task": [_WALK]}}
_TRACK: Final = "control.robot_mpc_track"
_WALKING: Final = "control.humanoid_walk"
_STEP_LENGTH_MM: Final = (50.0, 400.0)
#: Without a payload named, a walk is tried with up to this share of the robot's own mass.
_WALK_PAYLOAD_SHARE: Final = 0.2
#: What a walk and this check are asked in the same way.
_AS_IN_THE_WALK: Final = (
    "feet",
    "single_support_s",
    "double_support_s",
    "steps",
    "swing_height_mm",
    "first_foot",
    "crouch_mm",
    "gate_mm",
    "dt_s",
    "friction_mu",
    "soft_soles",
)


class _Judged:
    """What the robot is judged by, and what could not be judged and why."""

    def __init__(self) -> None:
        self.checked: list[dict[str, str]] = []
        self.left_out: list[dict[str, str | None]] = []

    def by(self, what: str, source: str) -> None:
        self.checked.append({"what": what, "with": source})

    def not_by(self, what: str, reason: str, capability: str | None = None) -> None:
        self.left_out.append({"what": what, "why": reason, "capability": capability})

    def document(self) -> dict[str, Any]:
        return {"checked": self.checked, "not_checked": self.left_out}


def _motors(
    ctx: HarnessContext,
    model: RobotModel,
    path: Path,
    args: Mapping[str, Any],
    judged: _Judged,
) -> Motors | None:
    """The saved motors with thermal values, for the joints that move."""
    from piginot.robotics.working_limits import MOTOR_HEAT, Motors

    saved = _saved_motors(ctx, model, path)
    names = [j.name for j in model.moving_joints]
    known = [n for n in names if n in saved and saved[n].thermal is not None]
    if not known:
        judged.not_by(
            MOTOR_HEAT,
            "the project has no thermal values of the motors yet",
            "robotics.motor_heat",
        )
        return None
    missing = [n for n in names if n not in known]
    if missing:
        judged.not_by(
            MOTOR_HEAT,
            f"no thermal values for the motor of {', '.join(missing)}",
            "robotics.motor_heat",
        )
    made_up = [n for n in known if saved[n].made_up]
    judged.by(
        MOTOR_HEAT,
        "the saved motors"
        + (
            f"; made-up values for {', '.join(made_up)}, so take its edge as an example"
            if made_up
            else ""
        ),
    )
    return Motors(
        tuple(saved[n] for n in known),
        ambient_c=float(args.get("ambient_c", 25.0)),
        margin_k=float(args.get("margin_k", 10.0)),
    )


def _part(
    ctx: HarnessContext, saved: RobotModel, args: Mapping[str, Any], judged: _Judged
) -> MountedPartFiles | None:
    """The part on the robot, if there is one that can be judged."""
    from piginot.robotics.robot_runs import PART_LINK_NAME
    from piginot.robotics.working_limits import PART

    if not any(p.link == PART_LINK_NAME for p in saved.mounted_parts):
        judged.not_by(
            PART, "no part is mounted on this robot", "robotics.mount_part_on_robot"
        )
        return None
    if not args.get("check_part", True):
        judged.not_by(PART, "you switched it off")
        return None
    settings = {
        **(args.get("part_health_settings") or {}),
        # An overstressed part ends the search. It does not cut a walk short.
        "stop_when_overstressed": False,
    }
    try:
        part = mounted_part(ctx, saved, settings)
    except (ValueError, FileNotFoundError) as exc:
        judged.not_by(PART, str(exc), "cad.set_design_brief_3d")
        return None
    return part


def _judged_part(judged: _Judged, solved: PartWithPayload) -> None:
    from piginot.robotics.working_limits import PART

    spec = solved.heavy.spec
    judged.by(
        PART,
        f"{spec.stress_limit_mpa:.4g} MPa: {spec.allowable_von_mises_mpa:g} MPa over the safety "
        f"factor {spec.safety_factor:g} of its design brief, with its own vibration",
    )


def _last_move(
    ctx: HarnessContext, model: RobotModel, robot_file: str
) -> Mapping[str, Any] | None:
    """The last move of this arm with the safety filter, if the same joints move now."""
    last = ctx.state_kv.get("last_arm_move")
    names = {j.name for j in model.moving_joints}
    if (
        not isinstance(last, Mapping)
        or last.get("robot_file") != robot_file
        or names - set(last["start"])
    ):
        return None
    return last


def _grasp(
    ctx: HarnessContext,
    move: Move,
    model: RobotModel,
    robot_file: str,
    judged: _Judged,
) -> Any:
    """The last grasp that was checked on this robot, if it holds on to the tool in this move."""
    import numpy as np

    from piginot.robotics.working_limits import GRASP, grasp_on

    asked = "robotics.robot_grasp_check"
    last = ctx.state_kv.get("last_grasp")
    if not isinstance(last, Mapping) or last.get("robot_file") != robot_file:
        judged.not_by(GRASP, "no grasp was checked on this robot yet", asked)
        return None
    pose = dict(last["joints"])
    at = np.array(
        [
            float(pose.get(j.name, q))
            for j, q in zip(model.moving_joints, move.start, strict=True)
        ]
    )
    try:
        grasp = grasp_on(
            move,
            last["contacts"],
            grasp_force_n=float(last["grasp_force_n"]),
            friction_mu=float(last["friction_mu"]),
            safety_factor=float(last["safety_factor"]),
            at=at,
            centre_mm=last["object_center_mm"],
        )
    except (ValueError, KeyError) as exc:
        judged.not_by(GRASP, f"the last grasp does not fit this move: {exc}", asked)
        return None
    judged.by(
        GRASP,
        f"the last grasp: {grasp.force_n:g} N on each contact, friction {grasp.friction_mu:g}, "
        f"safety factor {grasp.safety_factor:g}",
    )
    return grasp.check(move)


def _efforts(model: RobotModel, given: Any) -> Any:
    import numpy as np

    joints = model.moving_joints
    if given is not None:
        limits = np.asarray([float(v) for v in given], dtype=np.float64)
        if limits.size != len(joints) or bool(np.any(limits <= 0.0)):
            raise ValueError(f"effort_limits needs {len(joints)} positive values")
        return limits
    missing = [j.name for j in joints if j.effort_limit is None]
    if missing:
        raise ValueError(
            f"the robot file gives no effort limit for {', '.join(missing)}; pass effort_limits "
            "(N m, or N for sliders), one for each moving joint"
        )
    return np.array([float(j.effort_limit or 0.0) for j in joints])


def _payload_on(
    part: MountedPartFiles | None, link: str, offset_mm: Any
) -> tuple[bool, list[float]]:
    """Whether the payload hangs on the mounted part, and where on its link (mm)."""
    from piginot.robotics.robot_runs import PART_LINK_NAME

    if part is None or link != PART_LINK_NAME:
        at = (0.0, 0.0, 0.0) if offset_mm is None else offset_mm
        return False, [float(v) for v in at]
    if not part.carries:
        raise ValueError(
            "the part carries a payload on the loaded faces of its design brief, and it has "
            "none: mark the face on the Geometry page, or name another tool_link"
        )
    at = part.middle_of_loaded_faces() if offset_mm is None else offset_mm
    return True, [float(v) for v in at]


def _move_limits(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
    import numpy as np

    from piginot.robotics.part_life import PartWithPayload, payloads_to_solve
    from piginot.robotics.rigid_body import KinematicTree
    from piginot.robotics.robot_runs import (
        PART_LINK_NAME,
        control_limits,
        to_display,
        to_internal,
    )
    from piginot.robotics.working_limits import (
        GRASP,
        JOINT_SPEED,
        JOINT_TORQUE,
        MOTOR_HEAT,
        CarriedPart,
        Drives,
        Move,
        joint_speed_check,
        move_limits,
        with_friction,
    )

    saved, path = _load_model(ctx, args)
    robot_file = ctx.relative_path(path)
    model, locked = _apply_locks(saved, args)
    judged = _Judged()
    part = _part(ctx, saved, args, judged)
    last = None
    if args.get("target_joint_positions") is None:
        last = _last_move(ctx, model, robot_file)
        if last is None:
            raise ValueError(
                "no move to look at yet: give target_joint_positions, one value for each moving "
                f"joint, or drive the robot with {_TRACK} first"
            )
    low, high = control_limits(model)

    def place(name: str) -> Any:
        given = args.get(f"{name}_joint_positions")
        if given is None and last is not None:
            given = [last[name][j.name] for j in model.moving_joints]
        return np.clip(to_internal(model, given), low, high)

    start, end = place("start"), place("target")
    tool, offset = args.get("tool_link"), args.get("payload_offset_mm")
    if tool is None and offset is None and last is not None:
        tool, offset = last["payload_link"], last["payload_offset_mm"]
    if tool is None and part is not None and part.carries:
        tool = PART_LINK_NAME
    tool = str(tool or model.default_tool_link())
    model.link(tool)
    on_part, at = _payload_on(part, tool, offset)
    point = (at[0] / 1000.0, at[1] / 1000.0, at[2] / 1000.0)

    frictions, drives_file = _frictions(ctx, model, path)
    names = tuple(j.name for j in model.moving_joints)
    rubbing = {n: frictions[n][0] for n in names}
    real = with_friction(model, rubbing)
    tree = KinematicTree(real, payload_link=tool, payload_point_m=point)
    tree.check_dynamics_ready()
    move = Move(tree, start, end, tool, point)

    limits = _efforts(model, args.get("effort_limits"))
    drives = Drives(move, names, tuple(rubbing[n] for n in names))
    share = float(args.get("torque_share", 0.9))
    checks = {JOINT_TORQUE: drives.torque_check(limits, share)}
    judged.by(
        JOINT_TORQUE,
        f"{100.0 * share:g}% of the effort limits, the rest is for the controller; joint friction "
        + ("from the fitted drives" if drives_file else "from the robot file"),
    )
    speed, no_speed = joint_speed_check(
        move, names, [j.velocity_limit for j in model.moving_joints]
    )
    if speed is not None:
        checks[JOINT_SPEED] = speed
        judged.by(JOINT_SPEED, "the speed limits of the robot file")
    if no_speed:
        judged.not_by(
            JOINT_SPEED,
            f"the robot file gives no speed limit for {', '.join(no_speed)}",
            "robotics.import_robot",
        )
    motors = _motors(ctx, model, path, args, judged)
    if motors is not None:
        checks[MOTOR_HEAT] = drives.heat_check(
            motors, rest_s=float(args.get("rest_s", 0.0))
        )
    grasp = _grasp(ctx, move, model, robot_file, judged)
    if grasp is not None:
        checks[GRASP] = grasp

    def part_for(most_kg: float) -> CarriedPart:
        assert part is not None
        heaviest = most_kg if on_part else 0.0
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
        return CarriedPart(move, solved, on_part)

    most = args.get("payload_kg")
    doc = move_limits(
        real,
        move,
        checks,
        limits=limits,
        part_for=None if part is None else part_for,
        most_kg=None if most is None else float(most),
        points=int(args.get("payloads", 9)),
    )
    doc["model_sha256"] = model.model_sha256
    doc["as_in_the_last_run"] = last is not None
    doc["drives_file"] = drives_file
    doc |= judged.document()
    if doc["trials"]:
        # The filter keeps room of its own, so the run is one in the middle of the payloads.
        kg = float(doc["trials"][len(doc["trials"]) // 2]["payload_kg"])
        doc["look_at"] = {
            "capability": _TRACK,
            "arguments": {
                **{
                    k: args[k]
                    for k in ("robot", "locked_joints", "free_joints", "effort_limits")
                    if args.get(k) is not None
                },
                "start_joint_positions": [
                    round(v, 6) for v in to_display(model, start)
                ],
                "target_joint_positions": [round(v, 6) for v in to_display(model, end)],
                "tool_link": tool,
                "payload_offset_mm": at,
                "payload_range_kg": [0.0, kg],
                "true_payload_kg": kg,
                "assumed_payload_kg": kg,
                # Without a part there is nothing here for the filter to keep the robot from.
                **(
                    {"safety_filter": False}
                    if part is None
                    else {"filter_type": "fast", "part_health": True}
                ),
            },
        }
    return _sealed(ctx, doc, path, model, saved.model_sha256, locked)


def _walk_limits(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
    import numpy as np

    from piginot.robotics.part_bound import PART_MARGIN_SHARE
    from piginot.robotics.part_life import PartWithPayload, payloads_to_solve
    from piginot.robotics.robot_runs import PART_LINK_NAME
    from piginot.robotics.walking_limits import Walker, walk_limits
    from piginot.robotics.working_limits import (
        BALANCE,
        JOINT_SPEED,
        JOINT_TORQUE,
        with_friction,
    )

    saved, path = _load_model(ctx, args)
    model, feet, locked = hold_joints(saved, args)
    judged = _Judged()
    part = _part(ctx, saved, args, judged)
    carries = part is not None and part.carries
    link = args.get("tool_link") or (PART_LINK_NAME if carries else model.base_link)
    link = str(link)
    model.link(link)
    on_part, at = _payload_on(part, link, args.get("payload_offset_mm"))
    most = args.get("payload_kg")
    if most is None:
        mass = sum(lk.inertial.mass_kg for lk in model.links if lk.inertial is not None)
        most = float(f"{_WALK_PAYLOAD_SHARE * mass:.2g}")
    most = float(most)
    low, high = (float(v) for v in args.get("step_length_mm") or _STEP_LENGTH_MM)

    settings = args.get("part_health_settings") or {}
    solved = None
    if part is not None:
        heaviest = most if on_part else 0.0
        solved = PartWithPayload(
            part_health_models(
                ctx,
                part,
                counted="step",
                payloads_kg=payloads_to_solve(heaviest),
                payload_point_mm=at if heaviest > 0.0 else None,
            )
        )
        _judged_part(judged, solved)
    frictions, drives_file = _frictions(ctx, model, path)
    friction = {n: f for n, (f, _) in frictions.items()}
    share = float(args.get("torque_share", 0.9))
    mujoco = args.get("mujoco_check")
    if mujoco is None:
        mujoco = importlib.util.find_spec("mujoco") is not None
    judged.by(
        BALANCE,
        "each walk, simulated with FormaMech's walking controller"
        + (", and the fastest again on MuJoCo's softer floor" if mujoco else ""),
    )
    if not mujoco:
        judged.not_by(
            BALANCE,
            "the fastest walks were not repeated on MuJoCo's softer floor, where the robot can "
            "fall earlier"
            + (
                ", you switched it off"
                if args.get("mujoco_check") is False
                else ". It needs pip install 'formamech[sim-mujoco]'"
            ),
        )
    judged.by(
        JOINT_TORQUE,
        f"{100.0 * share:g}% of the effort limits, the rest is for balance",
    )
    without = [j.name for j in model.moving_joints if j.velocity_limit is None]
    if len(without) < len(model.moving_joints):
        judged.by(JOINT_SPEED, "the speed limits of the robot file")
    if without:
        judged.not_by(
            JOINT_SPEED,
            f"the robot file gives no speed limit for {', '.join(without)}",
            "robotics.import_robot",
        )
    motors = _motors(ctx, model, path, args, judged)
    shared = {
        k: args[k]
        for k in (*_AS_IN_THE_WALK, "start_joint_positions", "effort_limits")
        if args.get(k) is not None and k != "feet"
    }
    sole = saved_sole(ctx, path) if args.get("soft_soles") else None
    real = with_friction(model, friction)
    setup, gate_m = walk_setup(real, feet, sole, shared)
    if motors is not None and setup["gait"].steps < 4:
        raise ValueError(
            "steps must be at least 4 for the motors' heat: a shorter walk has no steady stride"
        )
    keep = settings.get("hold_in_controller", True)
    walker = Walker(
        real,
        {k: v for k, v in setup.items() if k != "payload"},
        payload_link=link,
        payload_offset_m=(at[0] / 1000.0, at[1] / 1000.0, at[2] / 1000.0),
        gate_m=gate_m,
        torque_share=share,
        motors=motors,
        friction=friction,
        part=solved,
        controller_margin=float(settings.get("controller_margin", PART_MARGIN_SHARE))
        if keep and solved is not None
        else None,
    )
    loads = np.linspace(0.0, most, int(args.get("payloads", 4)))
    doc = walk_limits(
        walker,
        [0.0] if most <= 0.0 else loads.tolist(),
        (low / 1000.0, high / 1000.0),
        mujoco=bool(mujoco),
        stop_at=ctx.stop_at,
    )
    doc["model_sha256"] = model.model_sha256
    doc["drives_file"] = drives_file
    doc |= judged.document()
    walked = [r for r in doc["limits"] if r["speed_mm_s"] is not None]
    if walked:
        edge = walked[-1]
        again: dict[str, Any] = {**shared, "step_length_mm": edge["step_length_mm"]}
        for k in ("robot", "locked_joints", "free_joints", "feet"):
            if args.get(k) is not None:
                again[k] = args[k]
        if edge["payload_kg"] > 0.0:
            again["payload"] = {
                "link": link,
                "mass_kg": edge["payload_kg"],
                "offset_mm": at,
            }
        if mujoco:
            again["mujoco_check"] = True
        if part is not None:
            again["part_health"] = True
            # At the pace it was walked with here.
            again["part_health_settings"] = {**settings, "slow_down": False}
        doc["look_at"] = {"capability": _WALKING, "arguments": again}
    return _sealed(ctx, doc, path, model, saved.model_sha256, locked)


def _sealed(
    ctx: HarnessContext,
    doc: dict[str, Any],
    path: Path,
    model: RobotModel,
    saved_sha: str,
    locked: list[dict[str, Any]],
) -> Mapping[str, Any]:
    from piginot.robotics.working_limits import seal

    return _finish(ctx, seal(doc), path, model, saved_sha, locked)


def _working_limits(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
    from piginot.robotics.robot_model import feet_named

    task = args.get("task")
    if task is None:
        saved, _ = _load_model(ctx, args)
        task = _MOVE if feet_named([lk.name for lk in saved.links]) is None else _WALK
    return _walk_limits(ctx, args) if task == _WALK else _move_limits(ctx, args)


def _solves(ctx: HarnessContext, args: Mapping[str, Any]) -> int:
    """One factorisation of the mounted part, and none for a robot without one."""
    if not args.get("check_part", True):
        return 0
    try:
        saved, _ = _load_model(ctx, args)
    except (OSError, ValueError):
        return 0  # The call says itself what is wrong with the robot file.
    return int(bool(saved.mounted_parts))


def register_working_limits_capability(reg: CapabilityRegistry) -> None:
    walk = reg.get(_WALKING)[0].input_schema["properties"]
    own = part_health_settings_arg("step")["properties"]
    settings = {
        **{k: SHARED_SETTINGS[k] for k in ("allowable_von_mises_mpa", "safety_factor")},
        **{k: SHARED_SETTINGS[k] for k in ("interface_band_mm", "workspace_dir")},
        **{k: own[k] for k in ("hold_in_controller", "controller_margin")},
    }
    reg.register(
        CapabilitySpec(
            name="robotics.working_limits",
            domain=CapabilityDomain.ROBOTICS,
            summary="How heavy and how fast can your robot work, and what stops it?",
            description=(
                "Finds the edge of what the robot can do, for each payload, and names what is "
                "behind it. For an arm (task move): the shortest time a straight joint move takes, "
                "against the joints' speed limits, their torque (inverse dynamics with the "
                "friction of the fitted drives), the motors' heat when the move repeats there and "
                "back for ever, the peak stress of the mounted part with its own vibration, and "
                "the grasp you checked last. The move is the last one of "
                "control.robot_mpc_track unless target_joint_positions names another. Up to three "
                "points of the edge are then driven in closed loop with torque limits, friction "
                "and payload. For a humanoid (task walk): walks with longer and longer steps, "
                "simulated with the walking controller until it falls, its legs do not reach, or "
                "a joint, a motor or the part meets its limit. The fastest walk with each payload "
                "is repeated in MuJoCo, where it has to hold as well. Returns the edge for each payload "
                "with the limit behind it, the heaviest payload, how much of every other limit is "
                "used there, and which checks are missing in the project. A computed envelope of "
                "the models, not a rating or a certificate. One FEM solve with a part on the "
                "robot. Seconds for a move, about 2 to 4 s for each walk tried, some 30 of them."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "robot": _ROBOT_ARG,
                    "task": {
                        "type": "string",
                        "enum": [_MOVE, _WALK],
                        "title": "What it does",
                        "description": (
                            "A move of the joints from one pose to another, or a walk. Default: a "
                            "walk if the robot has two feet, else the last move. Choose one to "
                            "set more."
                        ),
                    },
                    "target_joint_positions": {
                        **_JOINTS,
                        **_IF_MOVE,
                        "title": "Target",
                        "description": (
                            "One value per moving joint, in joint order: degrees, or mm for "
                            "sliders. Default: where the last run of control.robot_mpc_track "
                            "went, from where it started."
                        ),
                    },
                    "start_joint_positions": _JOINTS,
                    "payload_kg": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 10000.0,
                        "title": "Heaviest payload to look at (kg)",
                        "description": (
                            "Default: for a move the heaviest that the robot can take along the "
                            "way slowly, for a walk a fifth of the robot's mass."
                        ),
                    },
                    "payloads": {
                        "type": "integer",
                        "minimum": 2,
                        "maximum": 21,
                        "title": "Payloads to try, from none to the heaviest",
                        "description": "Default: 9 for a move, 4 for a walk.",
                    },
                    "tool_link": {
                        **_TOOL_LINK,
                        "title": "Link that carries the payload",
                        "description": (
                            "Default: the mounted part if its brief has a loaded face, else the "
                            "end of the arm, or the base of a robot that walks."
                        ),
                    },
                    "payload_offset_mm": {
                        **_VEC3,
                        "title": "Where the payload sits on that link (mm)",
                        "description": (
                            "Default: the middle of the part's loaded faces, else the link's origin."
                        ),
                    },
                    "rest_s": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 86400.0,
                        "default": 0.0,
                        **_IF_MOVE,
                        "title": "Rest at the target in each cycle (s)",
                        "description": "The motors hold the pose and the payload during the rest.",
                    },
                    "step_length_mm": {
                        "type": "array",
                        "items": {
                            "type": "number",
                            "minimum": 1.0,
                            "maximum": walk["step_length_mm"]["maximum"],
                        },
                        "minItems": 2,
                        "maxItems": 2,
                        "default": list(_STEP_LENGTH_MM),
                        **_IF_WALK,
                        "title": "Step length, shortest and longest to try (mm)",
                    },
                    **{k: {**walk[k], **_IF_WALK} for k in _AS_IN_THE_WALK},
                    "mujoco_check": {
                        "type": "boolean",
                        **_IF_WALK,
                        "title": "Walk the fastest again in MuJoCo",
                        "description": (
                            "On its softer floor the robot can fall earlier. The edge then goes "
                            "back to the longest steps with which it gets there in both. "
                            "Default: yes, if formamech[sim-mujoco] is installed."
                        ),
                    },
                    "torque_share": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "maximum": 1.0,
                        "default": 0.9,
                        "title": "Share of the torque limits to use",
                        "description": "What is left is for the controller.",
                    },
                    "ambient_c": {
                        "type": "number",
                        "minimum": -40.0,
                        "maximum": 100.0,
                        "default": 25.0,
                        "title": "Air temperature (°C)",
                    },
                    "margin_k": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 100.0,
                        "default": 10.0,
                        "title": "Margin below the highest winding temperature (K)",
                    },
                    "check_part": {
                        "type": "boolean",
                        "default": True,
                        "title": "Judge the part mounted on the robot",
                    },
                    "part_health_settings": {
                        "type": "object",
                        "title": "Part check settings",
                        "description": (
                            "Leave a field out for the design brief's value or the default."
                        ),
                        "properties": settings,
                        "additionalProperties": False,
                    },
                    "locked_joints": _LOCKED,
                    "free_joints": _FREE,
                    "effort_limits": {
                        "type": "array",
                        "items": {"type": "number", "exclusiveMinimum": 0.0},
                        "maxItems": 64,
                    },
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            # The part is factorised once; a robot without one spends no solve.
            fem_solve_estimate=_solves,
            tags=(
                *("robotics", "payload", "speed", "limits", "envelope", "dynamics"),
                *(
                    "motor",
                    "thermal",
                    "part-health",
                    "grasp",
                    "humanoid",
                    "walking",
                    "fem",
                ),
            ),
            epistemic_scope=(
                "A computed envelope: rigid-body dynamics with the limits of the robot file, motor "
                "and friction values of the project, and linear FEM of the part. Obstacles, the "
                "floor under an arm and self-collision are not looked at, and nothing here is an "
                "experiment."
            ),
        ),
        _working_limits,
    )


__all__ = ("register_working_limits_capability",)
