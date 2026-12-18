"""Humanoids on their own feet: the robot imported with ``robotics.import_robot`` off its stand.

* ``control.humanoid_stand`` frees the robot's floating base, puts its feet on a flat floor and
  balances it with a whole-body QP, optionally through a push, beside a stiff-hold baseline and,
  with ``mujoco_check``, with MuJoCo as the plant.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from piginot.harness.contracts import CapabilityDomain, CapabilitySpec, CostClass
from piginot.harness.domains.robotics_robots import (
    _FREE,
    _JOINTS,
    _LOCKED,
    _ROBOT_ARG,
    _VEC3,
    _finish,
    _load_model,
)
from piginot.harness.registry import CapabilityRegistry
from piginot.harness.session import HarnessContext

_FEET = {
    "type": "array",
    "items": {"type": "string", "maxLength": 128},
    "minItems": 1,
    "maxItems": 4,
    "description": (
        "Links that stand on the floor (their collision spheres or boxes are the contact "
        "points). Default: the two links named like an ankle-roll or foot link."
    ),
}


def register_humanoid_capabilities(reg: CapabilityRegistry) -> None:
    def _stand(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        from piginot.robotics.floating_base import FallLimits, GroundContact, guess_feet
        from piginot.robotics.humanoid_balance import Push, leg_joints, stand_run
        from piginot.robotics.robot_runs import lock_joints_for_run, to_internal

        saved, path = _load_model(ctx, args)
        feet = [str(f) for f in args.get("feet") or guess_feet(saved)]
        free = args.get("free_joints")
        if free is None:
            # By default only the legs move; arms, waist and head are held at home, and a
            # leg joint named in locked_joints is held too.
            held = set(args.get("locked_joints") or {})
            free = [n for n in leg_joints(saved, feet) if n not in held]
        model, locked = lock_joints_for_run(
            saved,
            locked_joints=args.get("locked_joints"),
            free_joints=None if free is None else [str(n) for n in free],
        )
        push_args = args.get("push")
        push = None
        if push_args:
            force = [float(v) for v in push_args["force_n"]]
            push = Push(
                link=str(push_args.get("link") or model.base_link),
                force_n=(force[0], force[1], force[2]),
                start_s=float(push_args.get("start_s", 0.5)),
                duration_s=float(push_args.get("duration_s", 0.1)),
                point_m=_mm_to_m(push_args.get("point_mm")),
            )
        doc = stand_run(
            model,
            feet=feet,
            start_joint_positions=(
                None
                if args.get("start_joint_positions") is None
                else to_internal(model, args["start_joint_positions"])
            ),
            duration_s=float(args.get("duration_s", 2.0)),
            dt_s=float(args.get("dt_s", 0.002)),
            push=push,
            ground=GroundContact(friction_mu=float(args.get("friction_mu", 0.8))),
            effort_limits=args.get("effort_limits"),
            compare_stiff_hold=bool(args.get("compare_stiff_hold", True)),
            mujoco_check=bool(args.get("mujoco_check", False)),
            fall=FallLimits(),
        )
        return _finish(ctx, doc, path, model, saved.model_sha256, locked)

    reg.register(
        CapabilitySpec(
            name="control.humanoid_stand",
            domain=CapabilityDomain.SURROGATE,
            summary="Stand your humanoid on its own feet and push it: does it keep its balance?",
            description=(
                "Takes the humanoid imported with robotics.import_robot (its base pinned) off "
                "its stand: the floating base gets its six degrees of freedom back and the feet "
                "stand on a flat floor at their collision spheres or boxes (a compliant floor "
                "with Coulomb friction). A whole-body QP balance controller computes the joint "
                "torques each step: the centre of mass follows a point over the feet, the base "
                "stays upright and the feet still, inside the effort limits and the friction "
                "cones. An optional push on a link tests recovery. Reports whether it stood or "
                "when and why it fell, the centre-of-mass margin inside the support polygon, "
                "foot forces, slip and torque use over time, beside a stiff-hold baseline (every "
                "joint held by a stiff PD). mujoco_check runs the same controller with MuJoCo "
                "as the plant (optional extra sim-mujoco). By default only the legs move: the "
                "other joints and any in locked_joints are held. Try it on the built-in "
                "demo_biped_12dof, or a G1 or H1 imported with fix_floating_base. Runs about 20 "
                "to 60 s."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "robot": _ROBOT_ARG,
                    "feet": _FEET,
                    "start_joint_positions": _JOINTS,
                    "locked_joints": _LOCKED,
                    "free_joints": _FREE,
                    "duration_s": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "maximum": 10.0,
                        "default": 2.0,
                        "title": "Duration (s)",
                    },
                    "dt_s": {
                        "type": "number",
                        "minimum": 0.0005,
                        "maximum": 0.005,
                        "default": 0.002,
                        "title": "Time step (s)",
                    },
                    "friction_mu": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "maximum": 2.0,
                        "default": 0.8,
                        "title": "Floor friction coefficient",
                    },
                    "push": {
                        "type": "object",
                        "title": "Push",
                        "properties": {
                            "link": {
                                "type": "string",
                                "maxLength": 128,
                                "title": "Link pushed (default: the base)",
                            },
                            "force_n": {**_VEC3, "title": "Force (N, world x y z)"},
                            "point_mm": {**_VEC3, "title": "Point on the link (mm)"},
                            "start_s": {
                                "type": "number",
                                "minimum": 0.0,
                                "default": 0.5,
                                "title": "Starts at (s)",
                            },
                            "duration_s": {
                                "type": "number",
                                "exclusiveMinimum": 0.0,
                                "maximum": 2.0,
                                "default": 0.1,
                                "title": "Lasts (s)",
                            },
                        },
                        "required": ["force_n"],
                        "additionalProperties": False,
                    },
                    "compare_stiff_hold": {
                        "type": "boolean",
                        "default": True,
                        "description": "Also run the stiff-hold baseline from the same start.",
                    },
                    "mujoco_check": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "Run the balance controller again with MuJoCo's floor and "
                            "integrator as the plant and report how far the base paths drift "
                            "apart. Needs pip install 'formamech[sim-mujoco]'."
                        ),
                    },
                    "effort_limits": {
                        "type": "array",
                        "items": {"type": "number", "exclusiveMinimum": 0.0},
                        "maxItems": 64,
                    },
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("robotics", "humanoid", "balance", "floating-base", "contact", "qp"),
        ),
        _stand,
    )


def _mm_to_m(values: Any) -> tuple[float, float, float]:
    if values is None:
        return (0.0, 0.0, 0.0)
    v = [float(x) / 1000.0 for x in values]
    return (v[0], v[1], v[2])


__all__ = ("register_humanoid_capabilities",)
