"""How long the part on a walking robot lasts: ``robotics.part_life``.

``control.humanoid_walk`` with ``part_health`` counts what one walk does to the part. This walks
the robot many times, each with its own payload, steps, pace and push, and adds up the damage
(:mod:`piginot.robotics.part_life`). It takes the robot, the part on it, its design brief and the
sole pad from the project, and the same arguments as the walk.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from piginot.harness.contracts import CapabilityDomain, CapabilitySpec, CostClass
from piginot.harness.domains.robotics_humanoid import (
    hold_joints,
    saved_sole,
    walk_setup,
)
from piginot.harness.domains.robotics_part_health import (
    MountedPartFiles,
    mounted_part,
    part_health_models,
)
from piginot.harness.domains.robotics_robots import _VEC3, _finish, _load_model
from piginot.harness.registry import CapabilityRegistry
from piginot.harness.session import HarnessContext

_WALK = "control.humanoid_walk"
#: What a walk and this check are asked in the same way.
_AS_IN_THE_WALK = (
    "robot",
    "feet",
    "start_joint_positions",
    "locked_joints",
    "free_joints",
    "steps",
    "double_support_s",
    "swing_height_mm",
    "first_foot",
    "crouch_mm",
    "gate_mm",
    "dt_s",
    "friction_mu",
    "soft_soles",
    "effort_limits",
)
_PAYLOAD_KG = (0.0, 1.0)
_STEP_LENGTH_MM = (40.0, 80.0)
_SINGLE_SUPPORT_S = (0.5, 0.7)
_PUSH_N = 50.0


def _span(
    args: Mapping[str, Any], name: str, default: tuple[float, float], scale: float = 1.0
) -> tuple[float, float]:
    low, high = (float(v) for v in args.get(name) or default)
    if low > high:
        raise ValueError(f"{name} goes from the lowest value to the highest")
    return low * scale, high * scale


def _part_life(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
    from piginot.robotics.part_bound import PART_MARGIN_SHARE
    from piginot.robotics.part_life import (
        PartWithPayload,
        WalkRanges,
        part_life,
        payloads_to_solve,
    )
    from piginot.robotics.robot_runs import PART_LINK_NAME

    saved, path = _load_model(ctx, args)
    model, feet, locked = hold_joints(saved, args)
    push, load = args.get("push") or {}, args.get("payload") or {}
    ranges = WalkRanges(
        payload_kg=_span(args, "payload_kg", _PAYLOAD_KG),
        step_length_m=_span(args, "step_length_mm", _STEP_LENGTH_MM, 1.0e-3),
        single_support_s=_span(args, "single_support_s", _SINGLE_SUPPORT_S),
        push_n=float(push.get("force_n", _PUSH_N)),
        push_link=str(push.get("link") or model.base_link),
        push_duration_s=float(push.get("duration_s", 0.1)),
    )
    model.link(ranges.push_link)
    # An overstressed part fails the check; it does not cut a walk short, whose steps count.
    settings = {
        **(args.get("part_health_settings") or {}),
        "stop_when_overstressed": False,
    }
    part = mounted_part(ctx, saved, settings)
    link = load.get("link")
    if link is None:
        link = PART_LINK_NAME if part.carries else model.base_link
    link, at = str(link), load.get("offset_mm")
    model.link(link)
    most = ranges.payload_kg[1] if link == PART_LINK_NAME else 0.0
    if most > 0.0 and not part.carries:
        raise ValueError(
            "the part carries a payload on the loaded faces of its design brief, and it has "
            "none: mark the face on the Geometry page, or name another link that carries it"
        )
    if most > 0.0 and at is None:
        at = _middle_of(part)
    at = [float(v) for v in at or (0.0, 0.0, 0.0)]
    solved = part_health_models(
        ctx,
        part,
        counted="step",
        payloads_kg=payloads_to_solve(most),
        payload_point_mm=at if most > 0.0 else None,
    )
    sole = saved_sole(ctx, path) if args.get("soft_soles") else None
    shared = {
        k: v
        for k, v in args.items()
        if k in _AS_IN_THE_WALK and k not in ("robot", "feet")
    }
    setup, gate_m = walk_setup(model, feet, sole, shared)
    doc = part_life(
        model,
        PartWithPayload(solved),
        ranges,
        setup={k: v for k, v in setup.items() if k != "payload"},
        payload_link=link,
        payload_offset_m=(at[0] / 1000.0, at[1] / 1000.0, at[2] / 1000.0),
        gate_m=gate_m,
        controller_margin=float(settings.get("controller_margin", PART_MARGIN_SHARE))
        if settings.get("hold_in_controller", True)
        else None,
        walks=int(args.get("walks", 24)),
        seed=int(args.get("seed", 0)),
        stop_at=ctx.stop_at,
    )
    # The walk that did the most, as arguments of the walk itself, to look at it.
    worst = doc["walks"][doc["worst_walk"] - 1]
    again: dict[str, Any] = {
        **{k: v for k, v in shared.items() if k != "steps"},
        "steps": doc["steps_per_walk"],
        "step_length_mm": worst["step_length_mm"],
        "single_support_s": worst["single_support_s"],
        "part_health": True,
        # At the pace it was walked with here.
        "part_health_settings": {
            **(args.get("part_health_settings") or {}),
            "slow_down": False,
        },
    }
    if args.get("robot"):
        again["robot"] = args["robot"]
    if args.get("feet"):
        again["feet"] = feet
    if worst["payload_kg"] > 0.0:
        again["payload"] = {
            "link": link,
            "mass_kg": worst["payload_kg"],
            "offset_mm": at,
        }
    if worst["push_force_n"] is not None:
        again["push"] = {
            "link": ranges.push_link,
            "force_n": worst["push_force_n"],
            "start_s": worst["push_start_s"],
            "duration_s": ranges.push_duration_s,
        }
    doc["look_at_worst"] = {"capability": _WALK, "arguments": again}
    doc["payload_offset_mm"] = at
    return _finish(ctx, _sealed(doc), path, model, saved.model_sha256, locked)


def _middle_of(part: MountedPartFiles) -> tuple[float, float, float]:
    """The middle of the part's loaded faces (mm), where a payload sits by default."""
    import numpy as np

    from piginot.fem.backend_3d import face_node_indices_3d

    held = np.asarray(face_node_indices_3d(part.mesh, part.faces("loaded")))
    x, y, z = np.asarray(part.mesh.nodes, dtype=np.float64)[held].mean(axis=0)
    return round(float(x), 4), round(float(y), 4), round(float(z), 4)


def _sealed(doc: dict[str, Any]) -> dict[str, Any]:
    from piginot.robotics.humanoid_balance import _sha

    doc.pop("receipt_sha256", None)
    doc["receipt_sha256"] = _sha(doc)
    return doc


def _two(title: str, low: float, high: float, default: tuple[float, float]) -> Any:
    return {
        "type": "array",
        "items": {"type": "number", "minimum": low, "maximum": high},
        "minItems": 2,
        "maxItems": 2,
        "default": list(default),
        "title": title,
    }


def register_part_life_capability(reg: CapabilityRegistry) -> None:
    walk = reg.get(_WALK)[0].input_schema["properties"]
    settings = walk["part_health_settings"]
    reg.register(
        CapabilitySpec(
            name="robotics.part_life",
            domain=CapabilityDomain.ROBOTICS,
            summary="How many steps does the part on your robot last, over walks that all differ?",
            description=(
                "control.humanoid_walk with part_health counts the fatigue damage of one walk and "
                "repeats it over the service life. This walks the humanoid many times (24 by "
                "default), each with its own payload, step length, pace and horizontal push, "
                "spread evenly over the ranges given, and adds up what they do to the part "
                "mounted with robotics.mount_part_on_robot at one place and on one plane. "
                "Reports the steps until a crack starts, the likely range of that life for "
                "walks like these (bootstrap over the walks), what a single walk repeated would "
                "have said, which of payload, step length, pace and push wears the part, the "
                "peak stress over all walks, and the walk that did the most as arguments of "
                "control.humanoid_walk. FAIL when a walk takes the part over its stress limit "
                "or the damage is over its budget. REFUSED when the evidence of a walk does not "
                "hold, fewer than two thirds of the walks got there, or the likely range crosses "
                "the budget: then more walks help. Takes faces, material and S-N curve from the "
                "part's design brief, and walks with the part's stress limit in the balance "
                "controller, as control.humanoid_walk does. One FEM solve and about 3 seconds per "
                "walk; when the time of the call ends, the walks done by then count."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "robot": walk["robot"],
                    "walks": {
                        "type": "integer",
                        "minimum": 8,
                        "maximum": 200,
                        "default": 24,
                        "title": "Walks",
                    },
                    "payload_kg": _two(
                        "Payload, lightest and heaviest (kg)", 0.0, 100.0, _PAYLOAD_KG
                    ),
                    "step_length_mm": _two(
                        "Step length, shortest and longest (mm)",
                        -300.0,
                        300.0,
                        _STEP_LENGTH_MM,
                    ),
                    "single_support_s": _two(
                        "Time on one foot per step, quickest and slowest (s)",
                        0.2,
                        2.0,
                        _SINGLE_SUPPORT_S,
                    ),
                    "push": {
                        "type": "object",
                        "title": "Push",
                        "description": (
                            "Each walk gets one horizontal push between none and this force, "
                            "from any side and at any time of the walk."
                        ),
                        "properties": {
                            "force_n": {
                                "type": "number",
                                "minimum": 0.0,
                                "maximum": 5000.0,
                                "default": _PUSH_N,
                                "title": "Hardest push (N)",
                            },
                            "duration_s": {
                                "type": "number",
                                "exclusiveMinimum": 0.0,
                                "maximum": 2.0,
                                "default": 0.1,
                                "title": "Lasts (s)",
                            },
                            "link": {
                                "type": "string",
                                "maxLength": 128,
                                "title": "Link pushed (default: the base)",
                            },
                        },
                        "additionalProperties": False,
                    },
                    "payload": {
                        "type": "object",
                        "title": "Where the payload sits",
                        "properties": {
                            "link": {
                                "type": "string",
                                "maxLength": 128,
                                "title": "Link that carries it (default: the part if its brief has a loaded face, else the base)",
                            },
                            "offset_mm": {
                                **_VEC3,
                                "title": "Where on the link (mm; default on the part: the middle of its loaded faces)",
                            },
                        },
                        "additionalProperties": False,
                    },
                    "part_health_settings": {
                        **settings,
                        "description": (
                            "Limits and fatigue data for the part; leave a field out for the "
                            "design brief's value or the default."
                        ),
                        "properties": {
                            k: v
                            for k, v in settings["properties"].items()
                            if k not in ("stop_when_overstressed", "slow_down")
                        },
                    },
                    "seed": {
                        "type": "integer",
                        "minimum": 0,
                        "default": 0,
                        "title": "Seed (another one draws other walks)",
                    },
                    **{k: walk[k] for k in _AS_IN_THE_WALK if k != "robot"},
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.SOLVER_ORACLE,
            default_fem_solves=1,
            tags=(
                *("robotics", "humanoid", "walking", "part-health", "fatigue", "life"),
                *("payload", "push", "monte-carlo", "fem"),
            ),
            epistemic_scope=(
                "Rigid-body walks inside the ranges given and linear FEM of the part with its own "
                "vibration. The likely range covers other walks like these, not the scatter of the "
                "material, and nothing here is an experiment."
            ),
        ),
        _part_life,
    )


__all__ = ("register_part_life_capability",)
