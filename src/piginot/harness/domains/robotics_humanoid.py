"""Humanoids on their own feet: the robot imported with ``robotics.import_robot`` off its stand.

* ``control.humanoid_stand`` frees the robot's floating base, puts its feet on a flat floor and
  balances it with a whole-body QP, optionally through a push, beside a stiff-hold baseline and,
  with ``mujoco_check``, with MuJoCo as the plant.
* ``robotics.sole_pad`` measures with the contact FEM how a rubber or foam sole pad under the
  feet pushes back, and saves the law beside the robot for the two runs below (``soft_soles``).
* ``control.humanoid_walk`` plans footsteps and a centre-of-mass path for the same free robot and
  walks it with the balance QP, a capture-point step gate and standing as the backup, optionally
  carrying a payload and checked against MuJoCo. With ``sensors`` it also reads the robot's IMU,
  encoders and ankle force/torque sensors, estimates the base state from them, reports the
  estimate's drift and saves everything as a ROS 2 bag beside the robot.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from piginot.harness.contracts import CapabilityDomain, CapabilitySpec, CostClass
from piginot.harness.domains.robotics_robots import (
    _FREE,
    _JOINTS,
    _LOCKED,
    _ROBOT_ARG,
    _VEC3,
    _brief_material,
    _finish,
    _load_model,
)
from piginot.harness.registry import CapabilityRegistry
from piginot.harness.session import HarnessContext

if TYPE_CHECKING:
    from piginot.robotics.state_estimation import SensorSpec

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
            sole=_saved_sole(ctx, path) if args.get("soft_soles") else None,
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
                "demo_biped_12dof, or a G1 or H1 imported with fix_floating_base. Runs about 10 "
                "to 30 s."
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
                    "soft_soles": {
                        "type": "boolean",
                        "default": False,
                        "title": "Stand on the soft soles from robotics.sole_pad",
                        "description": (
                            "Use the sole pad law that robotics.sole_pad measured with FEM for "
                            "this robot's feet as the floor's give at each sole point. MuJoCo, "
                            "when it runs, keeps its own contact softness."
                        ),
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
    _register_walk(reg)
    _register_sole_pad(reg)


def _register_walk(reg: CapabilityRegistry) -> None:
    def _walk(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        from piginot.robotics.floating_base import GroundContact, guess_feet
        from piginot.robotics.humanoid_balance import leg_joints
        from piginot.robotics.humanoid_walk import GaitSpec, Payload, walk_run
        from piginot.robotics.robot_runs import lock_joints_for_run, to_internal

        saved, path = _load_model(ctx, args)
        feet = [str(f) for f in args.get("feet") or guess_feet(saved)]
        free = args.get("free_joints")
        if free is None:
            held = set(args.get("locked_joints") or {})
            free = [n for n in leg_joints(saved, feet) if n not in held]
        model, locked = lock_joints_for_run(
            saved,
            locked_joints=args.get("locked_joints"),
            free_joints=[str(n) for n in free],
        )
        payload_args = args.get("payload")
        payload = None
        if payload_args:
            payload = Payload(
                link=str(payload_args.get("link") or model.base_link),
                mass_kg=float(payload_args["mass_kg"]),
                offset_m=_mm_to_m(payload_args.get("offset_mm")),
            )
        crouch = args.get("crouch_mm")
        spec = sensor_spec(bool(args.get("sensors")), args.get("sensor_settings"))
        bag_rel = None if spec is None else bag_dir_for(ctx.relative_path(path))
        gait = GaitSpec(
            steps=int(args.get("steps", 4)),
            step_length_m=float(args.get("step_length_mm", 60.0)) / 1000.0,
            single_support_s=float(args.get("single_support_s", 0.6)),
            double_support_s=float(args.get("double_support_s", 0.2)),
            swing_height_m=float(args.get("swing_height_mm", 40.0)) / 1000.0,
            first_foot=None
            if args.get("first_foot") is None
            else str(args["first_foot"]),
        )
        doc = walk_run(
            model,
            feet=feet,
            start_joint_positions=(
                None
                if args.get("start_joint_positions") is None
                else to_internal(model, args["start_joint_positions"])
            ),
            gait=gait,
            crouch_m=None if crouch is None else float(crouch) / 1000.0,
            dt_s=float(args.get("dt_s", 0.002)),
            ground=GroundContact(friction_mu=float(args.get("friction_mu", 0.8))),
            effort_limits=args.get("effort_limits"),
            payload=payload,
            mujoco_check=bool(args.get("mujoco_check", False)),
            gate_m=float(args.get("gate_mm", 20.0)) / 1000.0,
            sole=_saved_sole(ctx, path) if args.get("soft_soles") else None,
            sensors=spec,
            ros2_bag_dir=None if bag_rel is None else ctx.resolve_path(bag_rel),
        )
        if bag_rel is not None:
            _record_bag(ctx, doc, bag_rel)
        return _finish(ctx, doc, path, model, saved.model_sha256, locked)

    reg.register(
        CapabilitySpec(
            name="control.humanoid_walk",
            domain=CapabilityDomain.SURROGATE,
            summary="Walk your humanoid a few steps on its own feet: does it get there?",
            description=(
                "Takes the humanoid imported with robotics.import_robot off its stand, bends "
                "its knees (crouch_mm, default 8% of the hip height) and walks it on a flat "
                "floor. The footsteps are laid out first (the first step one step length, the "
                "middle ones two, the last closes the feet), and the centre-of-mass path comes "
                "from ZMP preview control on the linear inverted pendulum. The whole-body "
                "balance QP of control.humanoid_stand tracks it, with capture-point feedback "
                "that keeps the ZMP on the soles and swing feet that rise, travel and come "
                "down in turn. A step gate checks before each lift-off that the stance sole "
                "alone can still steer the capture point; if not, the robot does not lift the "
                "foot and stands on both feet instead (the backup). Reports whether it walked, "
                "or where it stopped or fell and why, the distance and speed, each landing's "
                "error, the CoM, ZMP and capture point over time, foot forces, slip and torque "
                "use, and the pose at each landing. The native floor solves contact impulses "
                "each step; mujoco_check walks it again with MuJoCo as the plant (optional "
                "extra sim-mujoco). payload adds a carried mass. Try it on demo_biped_12dof or "
                "a G1 or H1 imported with fix_floating_base. Runs about 20 s to a minute."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "robot": _ROBOT_ARG,
                    "feet": {**_FEET, "minItems": 2, "maxItems": 2},
                    "start_joint_positions": _JOINTS,
                    "locked_joints": _LOCKED,
                    "free_joints": _FREE,
                    "steps": {
                        "type": "integer",
                        "minimum": 2,
                        "maximum": 20,
                        "default": 4,
                        "title": "Steps (the last closes the feet)",
                    },
                    "step_length_mm": {
                        "type": "number",
                        "minimum": -300.0,
                        "maximum": 300.0,
                        "default": 60.0,
                        "title": "Step length (mm, negative walks backwards)",
                    },
                    "single_support_s": {
                        "type": "number",
                        "minimum": 0.2,
                        "maximum": 2.0,
                        "default": 0.6,
                        "title": "Time on one foot per step (s)",
                    },
                    "double_support_s": {
                        "type": "number",
                        "minimum": 0.04,
                        "maximum": 1.0,
                        "default": 0.2,
                        "title": "Time on both feet between steps (s)",
                    },
                    "swing_height_mm": {
                        "type": "number",
                        "minimum": 5.0,
                        "maximum": 150.0,
                        "default": 40.0,
                        "title": "Swing foot height (mm)",
                    },
                    "first_foot": {
                        "type": "string",
                        "maxLength": 128,
                        "title": "Foot that steps first (default: the first foot)",
                    },
                    "crouch_mm": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 500.0,
                        "title": "Knee bend: how far the base sits lower (mm)",
                    },
                    "gate_mm": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 200.0,
                        "default": 20.0,
                        "title": "Step gate (mm the ZMP may need beyond the stance sole)",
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
                    "payload": {
                        "type": "object",
                        "title": "Payload",
                        "properties": {
                            "link": {
                                "type": "string",
                                "maxLength": 128,
                                "title": "Link that carries it (default: the base)",
                            },
                            "mass_kg": {
                                "type": "number",
                                "exclusiveMinimum": 0.0,
                                "maximum": 100.0,
                                "title": "Mass (kg)",
                            },
                            "offset_mm": {**_VEC3, "title": "Where on the link (mm)"},
                        },
                        "required": ["mass_kg"],
                        "additionalProperties": False,
                    },
                    "soft_soles": {
                        "type": "boolean",
                        "default": False,
                        "title": "Stand on the soft soles from robotics.sole_pad",
                        "description": (
                            "Use the sole pad law that robotics.sole_pad measured with FEM for "
                            "this robot's feet as the floor's give at each sole point. MuJoCo, "
                            "when it runs, keeps its own contact softness."
                        ),
                    },
                    "sensors": {
                        "type": "boolean",
                        "default": False,
                        "title": "Simulate the robot's sensors and estimate its state",
                        "description": (
                            "Reads an IMU in the base link, the joint encoders and a "
                            "force/torque sensor at each ankle at every control step, estimates "
                            "the base pose and velocity from them alone (orientation filter plus "
                            "leg odometry) and reports how far the estimate drifts from the "
                            "truth. Saves the readings, the estimate and the truth as a ROS 2 bag "
                            "(<robot>.walk_bag) for ros2 bag play, Foxglove or PlotJuggler."
                        ),
                    },
                    "sensor_settings": _SENSOR_SETTINGS_ARG,
                    "mujoco_check": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "Walk it again with MuJoCo's floor and integrator as the plant and "
                            "report whether it gets as far. Needs pip install "
                            "'formamech[sim-mujoco]'."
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
            tags=(
                "robotics",
                "humanoid",
                "walking",
                "floating-base",
                "contact",
                "qp",
                "zmp",
            ),
        ),
        _walk,
    )


def _mm_to_m(values: Any) -> tuple[float, float, float]:
    if values is None:
        return (0.0, 0.0, 0.0)
    v = [float(x) / 1000.0 for x in values]
    return (v[0], v[1], v[2])


__all__ = ("register_humanoid_capabilities",)


_SENSOR_SETTINGS_ARG: dict[str, Any] = {
    "type": "object",
    "title": "Sensor settings",
    "description": (
        "Noise, bias and resolution of the sensors when sensors is on; leave a field out for "
        "its default."
    ),
    "properties": {
        "gyro_noise_deg_s": {"type": "number", "minimum": 0.0, "default": 0.1},
        "gyro_bias_deg_s": {"type": "number", "minimum": 0.0, "default": 0.2},
        "accel_noise_m_s2": {"type": "number", "minimum": 0.0, "default": 0.02},
        "accel_bias_m_s2": {"type": "number", "minimum": 0.0, "default": 0.05},
        "encoder_bits": {"type": "integer", "minimum": 8, "maximum": 24, "default": 14},
        "ft_force_noise_n": {"type": "number", "minimum": 0.0, "default": 1.0},
        "ft_torque_noise_nm": {"type": "number", "minimum": 0.0, "default": 0.05},
        "contact_threshold_fraction": {
            "type": "number",
            "exclusiveMinimum": 0.0,
            "exclusiveMaximum": 1.0,
            "default": 0.1,
            "description": "A foot is down when its ankle sensor reads this share of the weight.",
        },
        "seed": {"type": "integer", "minimum": 0, "default": 0},
    },
    "additionalProperties": False,
}


def sensor_spec(enabled: bool, settings: Any) -> SensorSpec | None:
    """The :class:`SensorSpec` a run asks for with ``sensors`` on, or None with it off."""
    if not enabled:
        return None
    from piginot.robotics.state_estimation import SensorSpec

    if settings is None:
        return SensorSpec()
    if not isinstance(settings, Mapping):
        raise ValueError("sensor_settings must be an object")
    spec = SensorSpec(**{str(k): v for k, v in settings.items()})
    spec.check()
    return spec


def bag_dir_for(robot_file: str) -> str:
    """Project path of the ROS 2 bag a walk saves for a robot (``<name>.walk_bag``)."""
    return sole_file_for(robot_file)[: -len(".sole.json")] + ".walk_bag"


def _record_bag(ctx: HarnessContext, doc: dict[str, Any], bag_rel: str) -> None:
    """Name the bag's project path in the report, record its files, and reseal the receipt."""
    from piginot.contracts.canonical import canonical_json_bytes

    bag = doc["state_estimate"]["ros2_bag"]
    bag["path"] = bag_rel
    for name in bag["files"]:
        ctx.record_artifact(ctx.resolve_path(f"{bag_rel}/{name}"))
    doc.pop("receipt_sha256", None)
    doc["receipt_sha256"] = hashlib.sha256(canonical_json_bytes(doc)).hexdigest()


def sole_file_for(robot_file: str) -> str:
    """Project path of the sole pad law saved for a robot (``<name>.sole.json``)."""
    stem = (
        robot_file[: -len(".robot.json")]
        if robot_file.endswith(".robot.json")
        else robot_file
    )
    return f"{stem}.sole.json"


def _saved_sole(ctx: HarnessContext, robot_path: Path) -> dict[str, Any]:
    path = ctx.resolve_path(sole_file_for(ctx.relative_path(robot_path)))
    if not path.is_file():
        raise FileNotFoundError(
            f"no sole pad measured for {ctx.relative_path(robot_path)} yet; run "
            "robotics.sole_pad first, or switch soft_soles off"
        )
    doc: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return doc


def _register_sole_pad(reg: CapabilityRegistry) -> None:
    def _sole(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        from piginot.contracts.canonical import canonical_json_bytes
        from piginot.robotics.floating_base import guess_feet
        from piginot.robotics.humanoid_balance import free_robot
        from piginot.robotics.soft_sole import FEM_SOLVES, SolePad, sole_pad_law

        saved, path = _load_model(ctx, args)
        feet = [str(f) for f in args.get("feet") or guess_feet(saved)]
        robot = free_robot(saved, feet=feet)
        youngs = float(args.get("youngs_modulus_mpa", 3.0))
        poisson = float(args.get("poisson_ratio", 0.45))
        source = "arguments"
        if args.get("pad_from_design_brief", False):
            youngs, poisson = _brief_material(ctx, args)
            source = "design brief"
        pad = SolePad(
            thickness_mm=float(args.get("thickness_mm", 6.0)),
            youngs_modulus_mpa=youngs,
            # The FEM pad takes at most 0.49; a brief's 0.5 (incompressible) is capped and said so.
            poisson_ratio=min(poisson, 0.49),
            damping_ratio=float(args.get("damping_ratio", 0.3)),
        )
        pad.check()
        ctx.require_fem_solves(FEM_SOLVES)
        doc = sole_pad_law(
            pad,
            points=robot.points,
            feet=robot.feet,
            mass_kg=robot.free.total_mass_kg,
            friction_mu=float(args.get("friction_mu", 0.8)),
        )
        ctx.consume_fem_solves(FEM_SOLVES)
        doc["robot"] = saved.name
        doc["model_sha256"] = saved.model_sha256
        doc["material_source"] = source
        if poisson > 0.49:
            doc["poisson_ratio_capped_from"] = poisson
        rel = sole_file_for(ctx.relative_path(path))
        doc["sole_file"] = rel
        doc.pop("receipt_sha256", None)
        doc["receipt_sha256"] = hashlib.sha256(canonical_json_bytes(doc)).hexdigest()
        out = ctx.resolve_path(rel)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(canonical_json_bytes(doc))
        ctx.record_artifact(out)
        return _finish(ctx, doc, path, saved, saved.model_sha256, [])

    reg.register(
        CapabilitySpec(
            name="robotics.sole_pad",
            domain=CapabilityDomain.SURROGATE,
            summary="Give your humanoid's feet soft soles: how hard does the pad push back?",
            description=(
                "Measures with the finite-strain contact FEM (fem.solve_sdf_contact_3d, 4 "
                "solves) how a sole pad of rubber or foam bonded under the feet of the robot "
                "imported with robotics.import_robot pushes back as the floor presses into it. "
                "The patch of sole around one contact point is pressed by a rigid flat floor at "
                "2, 5, 10 and 20% of the pad's thickness, and F = a d + b d^2 is fitted through "
                "the forces. A thin pad of nearly incompressible rubber cannot bulge, so it is "
                "several times stiffer than E A / h; the report gives that factor, how far the "
                "pad sinks with the whole weight on one foot, and the damping from the stated "
                "ratio. The law is saved beside the robot (robots/<name>.sole.json); "
                "control.humanoid_stand and control.humanoid_walk use it with soft_soles. The "
                "material can come from the design brief. Refuses a pad that would compress "
                "more than 20% under the robot's weight on one foot."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "robot": _ROBOT_ARG,
                    "feet": {**_FEET, "minItems": 2, "maxItems": 2},
                    "thickness_mm": {
                        "type": "number",
                        "minimum": 0.5,
                        "maximum": 50.0,
                        "default": 6.0,
                        "title": "Pad thickness (mm)",
                    },
                    "youngs_modulus_mpa": {
                        "type": "number",
                        "minimum": 0.05,
                        "maximum": 2000.0,
                        "default": 3.0,
                        "title": "Young's modulus of the pad (MPa)",
                        "description": "About 1 to 5 MPa for rubber, 0.1 to 1 MPa for foam.",
                    },
                    "poisson_ratio": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 0.49,
                        "default": 0.45,
                        "title": "Poisson's ratio of the pad",
                    },
                    "damping_ratio": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 2.0,
                        "default": 0.3,
                        "title": "Damping ratio of the pad",
                    },
                    "pad_from_design_brief": {
                        "type": "boolean",
                        "default": False,
                        "title": "Take the pad's material from the design brief",
                    },
                    "friction_mu": {
                        "type": "number",
                        "minimum": 0.05,
                        "maximum": 2.0,
                        "default": 0.8,
                    },
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.SOLVER_ORACLE,
            default_fem_solves=4,
            tags=("robotics", "humanoid", "sole", "contact", "fem", "elastomer"),
        ),
        _sole,
    )
