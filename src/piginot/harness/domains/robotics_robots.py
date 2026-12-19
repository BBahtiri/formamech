"""Bring your own robot: import a URDF or MJCF file and run FormaMech's controllers on it.

The imported robot is saved as a project artefact (``robots/<name>.robot.json``) so every later
step works on the same model and can prove it by its hash:

* ``robotics.import_robot`` reads a URDF or MJCF file from the project (or the built-in demo arm).
* ``robotics.robot_pose`` checks a pose: tool position, joint limits, manipulability, the torques
  that hold the arm against gravity and the heaviest payload it can hold there.
* ``robotics.mount_part_on_robot`` fixes the part meshed on the Geometry page to a link, with its
  real mass and inertia, so payload and dynamics include the part.
* ``control.robot_reach_clik`` moves the tool to a target with the closed-loop IK controller of the
  tendon arm, around an optional obstacle.
* ``control.robot_mpc_track`` drives the robot with torque MPC behind the rollout safety filter,
  with an uncertain payload, and compares with the unfiltered controller.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from piginot.harness.contracts import CapabilityDomain, CapabilitySpec, CostClass
from piginot.harness.registry import CapabilityRegistry
from piginot.harness.session import HarnessContext

_NAME_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"
_VEC3 = {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}
_JOINTS = {
    "type": "array",
    "items": {"type": "number"},
    "maxItems": 64,
    "description": "One value per moving joint, in joint order: degrees, or mm for sliders.",
}
_ROBOT_ARG = {
    "type": "string",
    "description": (
        "Project path of a robot saved by robotics.import_robot (robots/<name>.robot.json). "
        "Default: the robot imported last."
    ),
}
_TOOL_LINK = {
    "type": "string",
    "maxLength": 128,
    "description": "Link whose origin is the tool point. Default: the end of the longest chain.",
}
_LOCKED = {
    "type": "object",
    "additionalProperties": {"type": "number"},
    "maxProperties": 64,
    "description": (
        "Joints held still for this run, by name, at a position in degrees (mm for sliders). "
        "They become fixed joints, so joint position lists then cover only the joints that "
        "still move, in joint order (the result lists them as joint_names)."
    ),
}
_FREE = {
    "type": "array",
    "items": {"type": "string", "maxLength": 128},
    "maxItems": 64,
    "description": (
        "Only these joints move; every other joint is held at its value in locked_joints, or "
        "at home when it has none. For a humanoid on a stand: the joints of one arm."
    ),
}
ROBOTS_DIR = "robots"


def _apply_locks(
    model: Any, args: Mapping[str, Any]
) -> tuple[Any, list[dict[str, Any]]]:
    from piginot.robotics.robot_runs import lock_joints_for_run

    free = args.get("free_joints")
    return lock_joints_for_run(
        model,
        locked_joints=args.get("locked_joints"),
        free_joints=None if free is None else [str(n) for n in free],
    )


def _finish(
    ctx: HarnessContext,
    doc: dict[str, Any],
    path: Path,
    model: Any,
    base_sha: str,
    locked: list[dict[str, Any]],
) -> dict[str, Any]:
    """Name the saved robot and the joints held, then seal the receipt over all of it."""
    from piginot.contracts.canonical import canonical_json_bytes

    doc["robot_file"] = ctx.relative_path(path)
    if locked:
        doc.pop("receipt_sha256", None)
        doc.setdefault("joint_names", [j.name for j in model.moving_joints])
        doc["locked_joints"] = locked
        doc["robot_file_model_sha256"] = base_sha
        doc["receipt_sha256"] = hashlib.sha256(canonical_json_bytes(doc)).hexdigest()
    ctx.set_receipt(str(doc["receipt_sha256"]))
    return doc


def _robot_path(ctx: HarnessContext, args: Mapping[str, Any]) -> Path:
    raw = args.get("robot") or ctx.state_kv.get("last_robot")
    if not raw:
        raise FileNotFoundError(
            "no robot in this project yet: import a URDF or MJCF file with "
            "robotics.import_robot first"
        )
    return ctx.resolve_path(str(raw))


def part_density_kg_m3(args: Mapping[str, Any], ws: Any) -> float:
    """The part's density in kg/m3: given, or from the design brief's material.

    ``ws`` is the part's ``Workbench3DWorkspace``.
    """
    if args.get("density_kg_m3") is not None:
        return float(args["density_kg_m3"])
    from piginot.ui.workbench_3d.brief_3d import load_design_brief

    loaded = load_design_brief(ws)
    if loaded is None:
        raise ValueError(
            "density_kg_m3 is needed: the mesh does not store what the part is made of. Give "
            "it (steel is about 7850, aluminium 2700, PLA 1240) or state a design brief with "
            "a material on the Geometry page"
        )
    return float(loaded[0].material.density_g_per_cm3) * 1000.0


def _load_model(ctx: HarnessContext, args: Mapping[str, Any]) -> tuple[Any, Path]:
    from piginot.robotics.robot_model import RobotModel

    path = _robot_path(ctx, args)
    if not path.is_file():
        raise FileNotFoundError(
            f"robot file {ctx.relative_path(path)} not found; import it with robotics.import_robot"
        )
    return RobotModel.from_document(json.loads(path.read_text(encoding="utf-8"))), path


def _save_model(ctx: HarnessContext, model: Any, path: Path) -> dict[str, Any]:
    from piginot.contracts.canonical import canonical_json_bytes

    doc = model.document()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(canonical_json_bytes(doc))
    rel = ctx.record_artifact(path)
    ctx.state_kv["last_robot"] = rel
    return {"robot_file": rel, "model_sha256": doc["model_sha256"]}


def _safe_name(value: Any) -> str:
    name = re.sub(r"[^A-Za-z0-9_-]", "_", str(value))[:64].strip("_") or "robot"
    if (
        re.fullmatch(_NAME_PATTERN, name) is None
    ):  # pragma: no cover - guarded by the sub above
        raise ValueError("name may only use letters, digits, '_' and '-' (up to 64)")
    return name


def register_robot_capabilities(reg: CapabilityRegistry) -> None:
    def _import(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        from piginot.robotics.collision import SelfCollision
        from piginot.robotics.rigid_body import KinematicTree
        from piginot.robotics.robot_import import (
            load_builtin_robot,
            load_robot_file,
            summary_document,
        )
        from piginot.robotics.robot_runs import robot_drawing

        raw_path = args.get("robot_path")
        builtin = args.get("builtin")
        if not raw_path and not builtin:
            raise ValueError(
                "give robot_path (a .urdf or MJCF .xml file in the project) or builtin "
                "('demo_arm_6dof')"
            )
        if raw_path:
            src = ctx.resolve_path(str(raw_path))
            if not src.is_file():
                raise FileNotFoundError(
                    f"robot file {raw_path!r} not found in the project; upload it first"
                )
            model = load_robot_file(
                src,
                source_path=ctx.relative_path(src),
                fix_floating_base=bool(args.get("fix_floating_base", False)),
                mesh_root=ctx.workspace_root,
            )
        else:
            model = load_builtin_robot(str(builtin))
        name = _safe_name(args.get("name") or model.name)
        saved = _save_model(
            ctx, model, ctx.resolve_path(f"{ROBOTS_DIR}/{name}.robot.json")
        )
        tree = KinematicTree(model)
        doc: dict[str, Any] = {
            "schema": "formamech.robot-import-v1",
            **saved,
            "summary": summary_document(model),
            "self_collision": SelfCollision(model, tree).summary(),
            "dynamics": {
                "ready": not tree.massless_bodies(),
                "massless_links": list(tree.massless_bodies()),
            },
            "home_drawing": robot_drawing(model, tree, model.home_configuration()),
            "next_steps": [
                "robotics.robot_pose",
                "robotics.mount_part_on_robot",
                "control.robot_reach_clik",
                "control.robot_mpc_track",
            ],
        }
        from piginot.contracts.canonical import canonical_json_bytes

        doc["receipt_sha256"] = hashlib.sha256(canonical_json_bytes(doc)).hexdigest()
        ctx.set_receipt(str(doc["receipt_sha256"]))
        return doc

    reg.register(
        CapabilitySpec(
            name="robotics.import_robot",
            domain=CapabilityDomain.SURROGATE,
            summary="Import your robot from a URDF or MJCF file into the project.",
            description=(
                "Reads a URDF or MuJoCo MJCF file (revolute, continuous, prismatic and fixed joints; "
                "hinge and slide joints in MJCF) into FormaMech's robot model and saves it as "
                "robots/<name>.robot.json with a hash, for the pose check, part mounting and the "
                "controllers. Fixed links are kept as frames and their mass is lumped onto the "
                "moving body. Floating bases, ball joints, includes and entity declarations are "
                "refused with a reason, except that fix_floating_base pins a floating or free "
                "root joint where the file puts it (a humanoid on a stand); mimic joints, "
                "transmissions, tendons and equality constraints are imported with a warning "
                "that says what is left out. Drawing meshes are referenced, not loaded; "
                "collision meshes (STL or OBJ, found next to the robot file in the project) "
                "are read and covered by capsules for the self-collision check, and the result "
                "says how many link pairs are checked. builtin 'demo_arm_6dof' is a 6-joint arm "
                "that ships with FormaMech; robot_path wins when both are given."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "robot_path": {
                        "type": "string",
                        "description": "Project path of a .urdf or MJCF .xml file.",
                    },
                    "builtin": {"type": "string", "enum": ["demo_arm_6dof"]},
                    "name": {"type": "string", "pattern": _NAME_PATTERN},
                    "fix_floating_base": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "Pin a floating (URDF) or free (MJCF) joint on the robot's base "
                            "where the file puts it, as if the robot were mounted on a stand. "
                            "The robot then cannot fall or walk; a warning says so."
                        ),
                    },
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("robotics", "urdf", "mjcf", "import", "interop", "dynamics"),
        ),
        _import,
    )

    def _pose(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        from piginot.robotics.robot_runs import pose_report

        saved, path = _load_model(ctx, args)
        model, locked = _apply_locks(saved, args)
        doc = pose_report(
            model,
            joint_positions=args.get("joint_positions"),
            tool_link=args.get("tool_link"),
            payload_kg=float(args.get("payload_kg", 0.0)),
            payload_offset_mm=tuple(args.get("payload_offset_mm", (0.0, 0.0, 0.0))),
        )
        return _finish(ctx, doc, path, model, saved.model_sha256, locked)

    reg.register(
        CapabilitySpec(
            name="robotics.robot_pose",
            domain=CapabilityDomain.SURROGATE,
            summary="Check a pose of your robot: tool position, joint limits, holding torques and payload.",
            description=(
                "Forward kinematics and statics of the imported robot at the given joint "
                "positions (degrees, mm for sliders; default home). Returns the tool position and "
                "orientation, whether each joint is inside its limits, the singular values of the "
                "position Jacobian (a small one means a near-singular pose), the torque each joint "
                "needs to hold the arm and payload against gravity against its effort limit, and "
                "the heaviest payload the arm can hold still at this pose. Dynamics are reported "
                "as unavailable, with the reason, when a moving link has no mass in the file."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "robot": _ROBOT_ARG,
                    "joint_positions": _JOINTS,
                    "tool_link": _TOOL_LINK,
                    "locked_joints": _LOCKED,
                    "free_joints": _FREE,
                    "payload_kg": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 10000.0,
                    },
                    "payload_offset_mm": _VEC3,
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("robotics", "kinematics", "statics", "payload", "dynamics"),
        ),
        _pose,
    )

    def _mount(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        from piginot.robotics.newton_scenarios import part_arrays_from_mesh
        from piginot.robotics.robot_runs import mount_part
        from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace

        model, path = _load_model(ctx, args)
        ws_path = ctx.resolve_path(
            str(
                args.get(
                    "workspace_dir", ctx.state_kv.get("last_3d_workspace", "study_3d")
                )
            )
        )
        ws = Workbench3DWorkspace(ws_path)
        density = part_density_kg_m3(args, ws)
        mesh = ws.load_mesh()
        if mesh is None:
            raise FileNotFoundError(
                f"no 3D mesh in workspace {ctx.relative_path(ws_path)}: import and mesh the part "
                "on the Geometry page first"
            )
        nodes_mm, tets, _ = part_arrays_from_mesh(mesh)
        mesh_sha = (
            hashlib.sha256(ws.mesh_path.read_bytes()).hexdigest()
            if ws.mesh_path.is_file()
            else ""
        )
        compliance = None
        if args.get("compliant", False):
            from piginot.harness.domains.robotics_exports import load_part_compliance

            compliance = load_part_compliance(ctx, mesh_sha)
        new_model, doc = mount_part(
            model,
            nodes_mm=nodes_mm,
            tets=tets,
            density_kg_m3=density,
            parent_link=args.get("parent_link"),
            offset_mm=tuple(args.get("offset_mm", (0.0, 0.0, 0.0))),
            rpy_deg=tuple(args.get("rpy_deg", (0.0, 0.0, 0.0))),
            mesh_sha256=mesh_sha,
            workspace_dir=ctx.relative_path(ws_path),
            compliance=compliance,
        )
        doc.update(_save_model(ctx, new_model, path))
        ctx.set_receipt(str(doc["receipt_sha256"]))
        return doc

    reg.register(
        CapabilitySpec(
            name="robotics.mount_part_on_robot",
            domain=CapabilityDomain.SURROGATE,
            summary="Mount the part you meshed on a link of your robot, with its real mass and inertia.",
            description=(
                "Takes the tetrahedral mesh of the Geometry page, computes its exact volume, mass, "
                "centre of mass and inertia at the given density, and fixes it to a robot link "
                "(default: the tool link) at offset_mm and rpy_deg in that link's frame. The robot "
                "file is saved again with the part, so the pose check and the controllers carry "
                "it. A part mounted earlier is replaced. The part is rigid in the robot "
                "dynamics; with compliant, its springs from robotics.part_interface_stiffness "
                "are recorded for export.robot_model."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "robot": _ROBOT_ARG,
                    "workspace_dir": {"type": "string"},
                    "density_kg_m3": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "maximum": 30000.0,
                        "description": (
                            "Density of the part in kg/m3. Default: the material of the "
                            "design brief."
                        ),
                    },
                    "parent_link": {"type": "string", "maxLength": 128},
                    "offset_mm": _VEC3,
                    "rpy_deg": _VEC3,
                    "compliant": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "Record the part's springs from robotics.part_interface_stiffness "
                            "for the exports."
                        ),
                    },
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("robotics", "cad", "mass-properties", "payload", "interop"),
        ),
        _mount,
    )

    def _reach(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        from piginot.robotics.robot_runs import reach_target

        saved, path = _load_model(ctx, args)
        model, locked = _apply_locks(saved, args)
        doc = reach_target(
            model,
            target_mm=args.get("target_mm"),
            reach_joint_positions=args.get("reach_joint_positions"),
            start_joint_positions=args.get("start_joint_positions"),
            tool_link=args.get("tool_link"),
            iterations=int(args.get("iterations", 40)),
            tolerance_mm=float(args.get("tolerance_mm", 1.0)),
            obstacle_center_mm=args.get("obstacle_center_mm"),
            obstacle_radius_mm=float(args.get("obstacle_radius_mm", 50.0)),
            safety_filter=bool(args.get("safety_filter", True)),
            safety_margin_mm=float(args.get("safety_margin_mm", 5.0)),
            max_clearance_loss_per_step=float(
                args.get("max_clearance_loss_per_step", 0.5)
            ),
        )
        return _finish(ctx, doc, path, model, saved.model_sha256, locked)

    reg.register(
        CapabilitySpec(
            name="control.robot_reach_clik",
            domain=CapabilityDomain.SURROGATE,
            summary="Move your robot's tool to a target position with closed-loop IK, around an obstacle.",
            description=(
                "Damped least-squares closed-loop inverse kinematics on the imported robot's exact "
                "Jacobian, inside its joint limits: the controller of control.steer_tendon_arm_clik "
                "with a rigid arm in place of the tendon arm. Give target_mm, or leave it out to "
                "aim at the tool position of reach_joint_positions. An optional sphere obstacle is "
                "kept clear of the whole arm by the nullspace and, with safety_filter on, by the "
                "adaptive conformal barrier filter. A target the arm cannot reach is reported as "
                "not reached. Kinematic only: no joint speeds or torques."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "robot": _ROBOT_ARG,
                    "target_mm": _VEC3,
                    "reach_joint_positions": _JOINTS,
                    "start_joint_positions": _JOINTS,
                    "tool_link": _TOOL_LINK,
                    "locked_joints": _LOCKED,
                    "free_joints": _FREE,
                    "iterations": {"type": "integer", "minimum": 1, "maximum": 200},
                    "tolerance_mm": {"type": "number", "minimum": 0.01},
                    "obstacle_center_mm": _VEC3,
                    "obstacle_radius_mm": {"type": "number", "exclusiveMinimum": 0.0},
                    "safety_filter": {"type": "boolean", "default": True},
                    "safety_margin_mm": {"type": "number", "minimum": 0.0},
                    "max_clearance_loss_per_step": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "maximum": 1.0,
                        "default": 0.5,
                    },
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("robotics", "clik", "inverse-kinematics", "obstacle", "cbf"),
        ),
        _reach,
    )

    def _mpc(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        from piginot.robotics.robot_runs import track_with_mpc

        saved, path = _load_model(ctx, args)
        model, locked = _apply_locks(saved, args)
        prange = [float(v) for v in args.get("payload_range_kg", [0.0, 2.0])]
        if len(prange) != 2:
            raise ValueError("payload_range_kg must be [low, high]")
        doc = track_with_mpc(
            model,
            target_joint_positions=args["target_joint_positions"],
            start_joint_positions=args.get("start_joint_positions"),
            tool_link=args.get("tool_link"),
            payload_range_kg=(prange[0], prange[1]),
            true_payload_kg=(
                None
                if args.get("true_payload_kg") is None
                else float(args["true_payload_kg"])
            ),
            assumed_payload_kg=(
                None
                if args.get("assumed_payload_kg") is None
                else float(args["assumed_payload_kg"])
            ),
            payload_offset_mm=tuple(args.get("payload_offset_mm", (0.0, 0.0, 0.0))),
            floor_z_mm=None
            if args.get("floor_z_mm") is None
            else float(args["floor_z_mm"]),
            keep_out_center_mm=args.get("keep_out_center_mm"),
            keep_out_radius_mm=float(args.get("keep_out_radius_mm", 100.0)),
            self_collision=bool(args.get("self_collision", True)),
            safety_filter=bool(args.get("safety_filter", True)),
            safety_margin_mm=float(args.get("safety_margin_mm", 5.0)),
            steps=int(args.get("steps", 100)),
            dt_s=float(args.get("dt_s", 0.01)),
            horizon=int(args.get("horizon", 12)),
            filter_horizon=int(args.get("filter_horizon", 15)),
            effort_limits=args.get("effort_limits"),
            mujoco_check=bool(args.get("mujoco_check", False)),
        )
        return _finish(ctx, doc, path, model, saved.model_sha256, locked)

    reg.register(
        CapabilitySpec(
            name="control.robot_mpc_track",
            domain=CapabilityDomain.SURROGATE,
            summary="Drive your robot with torque MPC behind a safety filter that knows the payload is uncertain.",
            description=(
                "Simulates the imported robot's rigid-body dynamics with the true payload at the "
                "tool. A condensed QP-MPC with gravity compensation for the assumed payload drives "
                "it to the target joint positions within the joints' effort limits. With "
                "safety_filter on, each torque passes the rollout safety filter of "
                "control.mpc_track, which rolls the robot forward under the lowest, middle and "
                "highest payload of payload_range_kg with a braking backup and keeps the moving "
                "link origins above floor_z_mm and outside the keep-out sphere and, with "
                "self_collision, the robot's links apart (capsules around the collision shapes of "
                "the robot file, such as an arm and the torso); the unfiltered run "
                "is returned alongside for comparison. mujoco_check replays both runs in "
                "MuJoCo (optional extra sim-mujoco) as an independent check of the dynamics. "
                "Robots whose file gives no effort limits "
                "need effort_limits. Runs about 10 to 60 s with the filter."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "robot": _ROBOT_ARG,
                    "target_joint_positions": _JOINTS,
                    "start_joint_positions": _JOINTS,
                    "tool_link": _TOOL_LINK,
                    "locked_joints": _LOCKED,
                    "free_joints": _FREE,
                    "payload_range_kg": {
                        "type": "array",
                        "items": {"type": "number", "minimum": 0.0},
                        "minItems": 2,
                        "maxItems": 2,
                    },
                    "true_payload_kg": {"type": "number", "minimum": 0.0},
                    "assumed_payload_kg": {"type": "number", "minimum": 0.0},
                    "payload_offset_mm": _VEC3,
                    "floor_z_mm": {"type": "number"},
                    "keep_out_center_mm": _VEC3,
                    "keep_out_radius_mm": {"type": "number", "exclusiveMinimum": 0.0},
                    "mujoco_check": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "Replay both runs' torques in MuJoCo from the same start and say "
                            "how far the joint and tool paths drift apart: an independent check "
                            "of the dynamics. Needs pip install 'formamech[sim-mujoco]'."
                        ),
                    },
                    "self_collision": {
                        "type": "boolean",
                        "default": True,
                        "description": (
                            "Keep the robot's own links apart too (capsules around the "
                            "collision shapes in the robot file). Off: only the floor and the "
                            "keep-out sphere."
                        ),
                    },
                    "safety_filter": {"type": "boolean", "default": True},
                    "safety_margin_mm": {"type": "number", "minimum": 0.0},
                    "steps": {"type": "integer", "minimum": 5, "maximum": 400},
                    "dt_s": {"type": "number", "minimum": 0.001, "maximum": 0.05},
                    "horizon": {"type": "integer", "minimum": 2, "maximum": 40},
                    "filter_horizon": {"type": "integer", "minimum": 2, "maximum": 60},
                    "effort_limits": {
                        "type": "array",
                        "items": {"type": "number", "exclusiveMinimum": 0.0},
                        "maxItems": 64,
                    },
                },
                "required": ["target_joint_positions"],
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("robotics", "mpc", "cbf", "safety", "payload", "dynamics"),
        ),
        _mpc,
    )


__all__ = ("ROBOTS_DIR", "register_robot_capabilities")
