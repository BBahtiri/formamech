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
  with an uncertain payload, and compares with the unfiltered controller. With ``part_health`` the
  mounted part's stress is followed and, by the fast filter, kept below its limit.
* ``robotics.robot_grasp_check`` checks whether two or more contacts on the robot's links (two
  fingertips, both hands) hold an object by friction, with the joint torques for that grasp and an
  optional tactile-pad FEM check of partial slip.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from piginot.harness.artifacts import ROBOTS_DIR, beside_robot
from piginot.harness.contracts import CapabilityDomain, CapabilitySpec, CostClass
from piginot.harness.domains.robotics_part_health import (
    mounted_part,
    part_health_models,
    part_health_settings_arg,
)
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


def fingertip_file_for(robot_file: str) -> str:
    """Project path of the fingertip law saved for a robot (``<name>.fingertip.json``)."""
    return beside_robot(robot_file, ".fingertip.json")


def _saved_fingertip(ctx: HarnessContext, robot_path: Path) -> dict[str, Any]:
    path = ctx.resolve_path(fingertip_file_for(ctx.relative_path(robot_path)))
    if not path.is_file():
        raise FileNotFoundError(
            f"no fingertip measured for {ctx.relative_path(robot_path)} yet; run "
            "robotics.fingertip_pad first, or switch own_fingertip off"
        )
    doc: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return doc


def _keep_guard(
    ctx: HarnessContext, doc: dict[str, Any], path: Path, *, keep: bool
) -> None:
    """Save the filter a run tested beside the robot, for the ROS 2 node, and name it.

    A run with joints held still tested a filter that knows only the others, so it is not kept.
    """
    from piginot.contracts.canonical import canonical_json_bytes
    from piginot.robotics.ros2_package import guarded_things

    guard = dict(doc["guard"])
    runs = [doc["closed_loop"], *doc["payload_checks"]]
    near = [
        float(r[key])
        for r in runs
        for key in ("min_clearance_mm", "min_self_clearance_mm")
        if r[key] is not None
    ]
    tested = {
        "capability": "control.robot_mpc_track",
        "payload_range_kg": doc["payload_range_kg"],
        "run_s": len(doc["closed_loop"]["joint_positions"]) * doc["dt_s"],
        # Whether the filter had anything to do: a move that is clear by itself tests little.
        "acted": doc["closed_loop"]["filter_modified_fraction"] > 0.0,
        "clear": not any(r["violated"] for r in runs),
        "closest_mm": min(near) if near else None,
        # The largest stress in the carried part over its limit, if the filter knows that part.
        "part_peak_utilisation": max(float(r["part_peak_utilisation"]) for r in runs)
        if guard.get("part")
        else None,
        # The same from the weight alone, at the start or the target: no filter can lower that.
        "part_rest_utilisation": max(doc["part_health"]["standing"].values())
        if guard.get("part")
        else None,
    }
    doc["guard"] = {
        "file": None,
        "keeps": guarded_things(guard),
        "rate_hz": guard["rate_hz"],
        "acceleration_from": guard["acceleration_from"],
        "pairs_left_out": guard["pairs_left_out"],
        **tested,
    }
    if not keep:
        return
    rel = beside_robot(ctx.relative_path(path), ".guard.json")
    out = ctx.resolve_path(rel)
    out.write_bytes(canonical_json_bytes({**guard, "tested_in": tested}))
    doc["guard"]["file"] = rel
    ctx.record_artifact(out)


def run_file_for(robot_file: str) -> str:
    """Project path of the joint log of a robot's last simulated run (``<name>.run.csv``)."""
    return beside_robot(robot_file, ".run.csv")


def record_joint_run(
    ctx: HarnessContext,
    doc: dict[str, Any],
    path: Path,
    model: Any,
    *,
    base_sha: str,
    source: str,
    time_s: Any,
    q: Any,
    tau: Any,
    cycle: Mapping[str, Any] | None = None,
    locked: Sequence[Mapping[str, Any]] = (),
    carried: tuple[str, float, Sequence[float]] | None = None,
    imu: tuple[Any, Any] | None = None,
) -> None:
    """Keep a run's joint positions and torques as a joint log and name it in the report.

    ``robotics.motor_heat`` repeats the log to see whether the motors can keep it up, and
    ``robotics.part_life_used`` counts what it did to the mounted part. ``cycle`` is the part of the run
    worth repeating (a stride of a walk); ``base_sha`` is the saved robot's hash; ``locked`` are the
    joints held still; ``carried`` is the link, the mass (kg) and the place (mm) of a payload;
    ``imu`` is what the base's gyro and accelerometer read. The report's receipt is sealed again over
    the added block.
    """
    from piginot.contracts.canonical import canonical_json_bytes
    from piginot.identify.joint_drives import joint_log_csv
    from piginot.robotics.actuator_thermal import FRICTION_IN_SIMULATED_TORQUE
    from piginot.robotics.part_life_used import STEPPED

    moving = model.moving_joints
    rel = run_file_for(ctx.relative_path(path))
    note = {
        "source": source,
        "robot_file": ctx.relative_path(path),
        "model_sha256": base_sha,
        "friction_in_torque": FRICTION_IN_SIMULATED_TORQUE,
        "steps": STEPPED,
        "cycle": None if cycle is None else dict(cycle),
        "held_joints": {
            str(j["joint"]): float(j["position"])
            * (1.0e-3 if j["unit"] == "mm" else math.pi / 180.0)
            for j in locked
        },
        "payload": None
        if carried is None or carried[1] <= 0.0
        else {
            "link": carried[0],
            "mass_kg": carried[1],
            "offset_mm": [float(v) for v in carried[2]],
        },
    }
    text = joint_log_csv(
        [j.name for j in moving],
        time_s,
        q,
        tau,
        kinds=[j.kind for j in moving],
        note=note,
        imu=imu,
    )
    out = ctx.resolve_path(rel)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8", newline="\n")
    ctx.record_artifact(out)
    ctx.state_kv["last_joint_run"] = rel
    doc["joint_run"] = {
        "file": rel,
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "samples": len(time_s),
        "next_step": "robotics.motor_heat",
    }
    doc["robot_file"] = ctx.relative_path(path)
    doc.pop("receipt_sha256", None)
    doc["receipt_sha256"] = hashlib.sha256(canonical_json_bytes(doc)).hexdigest()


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


# Most FEM solves the pad check of robotics.robot_grasp_check spends (grasp.PAD_CHECK_MAX_SOLVES,
# kept as a literal so that registering the capability does not import the robotics stack).
_GRASP_TACTILE_SOLVES = 11


def _brief_material(
    ctx: HarnessContext, args: Mapping[str, Any]
) -> tuple[float, float]:
    """Young's modulus (MPa) and Poisson's ratio of the design brief's material."""
    from piginot.ui.workbench_3d.brief_3d import load_design_brief
    from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace

    ws_path = ctx.resolve_path(
        str(
            args.get("workspace_dir", ctx.state_kv.get("last_3d_workspace", "study_3d"))
        )
    )
    loaded = load_design_brief(Workbench3DWorkspace(ws_path))
    if loaded is None:
        raise ValueError(
            "pad_from_design_brief needs a design brief with a material on the Geometry page; "
            "state one there or give pad_youngs_modulus_mpa and pad_poisson_ratio"
        )
    material = loaded[0].material
    return float(material.youngs_modulus_mpa), float(material.poisson_ratio)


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


def visual_file_for(robot_file: str) -> str:
    """Project path of the 3D view's shapes for a saved robot (``<name>.visual.json``)."""
    return beside_robot(robot_file, ".visual.json")


def _draw_mounted_part(
    ctx: HarnessContext, model: Any, doc: Mapping[str, Any], nodes_mm: Any, tets: Any
) -> str:
    """Put the mounted part's surface into the robot's 3D view file and return its path."""
    import numpy as np

    from piginot.contracts.canonical import canonical_json_bytes
    from piginot.robotics.collision import boundary_triangles
    from piginot.robotics.robot_runs import PART_LINK_NAME
    from piginot.robotics.robot_visual import visual_document, with_part_mesh

    rel = visual_file_for(str(doc["robot_file"]))
    path = ctx.resolve_path(rel)
    ctx.record_input(path)
    try:
        current = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        # Saved before the 3D view existed: primitives only, meshes are not re-read here.
        current = visual_document(model, None, None)
    surface = boundary_triangles(np.asarray(nodes_mm, dtype=np.float64) / 1000.0, tets)
    updated = with_part_mesh(
        current, PART_LINK_NAME, surface, label="Geometry page part"
    )
    path.write_bytes(canonical_json_bytes(updated))
    return ctx.record_artifact(path)


def _safe_name(value: Any) -> str:
    name = re.sub(r"[^A-Za-z0-9_-]", "_", str(value))[:64].strip("_") or "robot"
    if (
        re.fullmatch(_NAME_PATTERN, name) is None
    ):  # pragma: no cover - guarded by the sub above
        raise ValueError("name may only use letters, digits, '_' and '-' (up to 64)")
    return name


def register_robot_capabilities(reg: CapabilityRegistry) -> None:
    def _import(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        from piginot.contracts.canonical import canonical_json_bytes
        from piginot.robotics.collision import SelfCollision
        from piginot.robotics.rigid_body import KinematicTree
        from piginot.robotics.robot_import import (
            load_builtin_robot,
            load_robot_file,
            robot_mesh_files,
            summary_document,
        )
        from piginot.robotics.robot_runs import robot_drawing
        from piginot.robotics.robot_visual import visual_document, visual_summary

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
            fixed = bool(args.get("fix_floating_base", False))
            for mesh_file in robot_mesh_files(
                src, ctx.workspace_root, fix_floating_base=fixed
            ):
                ctx.record_input(mesh_file)
            model = load_robot_file(
                src,
                source_path=ctx.relative_path(src),
                fix_floating_base=fixed,
                mesh_root=ctx.workspace_root,
            )
        else:
            src = None
            model = load_builtin_robot(str(builtin))
        name = _safe_name(args.get("name") or model.name)
        saved = _save_model(
            ctx, model, ctx.resolve_path(f"{ROBOTS_DIR}/{name}.robot.json")
        )
        visual = visual_document(
            model,
            None if src is None else src.resolve().parent,
            ctx.workspace_root,
        )
        visual_path = ctx.resolve_path(visual_file_for(saved["robot_file"]))
        visual_path.write_bytes(canonical_json_bytes(visual))
        visual_rel = ctx.record_artifact(visual_path)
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
            "visual": visual_summary(visual, visual_rel),
            "next_steps": [
                "robotics.robot_pose",
                "robotics.mount_part_on_robot",
                "control.robot_reach_clik",
                "control.robot_mpc_track",
                "robotics.fingertip_pad",
                "robotics.robot_grasp_check",
                "robotics.sole_pad",
                "control.humanoid_stand",
                "control.humanoid_walk",
            ],
        }
        doc["receipt_sha256"] = hashlib.sha256(canonical_json_bytes(doc)).hexdigest()
        ctx.set_receipt(str(doc["receipt_sha256"]))
        return doc

    reg.register(
        CapabilitySpec(
            name="robotics.import_robot",
            domain=CapabilityDomain.ROBOTICS,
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
                "and 'demo_biped_12dof' a two-legged robot (for control.humanoid_stand and control.humanoid_walk) that "
                "ship with FormaMech; robot_path wins when both are given."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "robot_path": {
                        "type": "string",
                        "description": "Project path of a .urdf or MJCF .xml file.",
                    },
                    "builtin": {
                        "type": "string",
                        "enum": ["demo_arm_6dof", "demo_biped_12dof"],
                    },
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
            domain=CapabilityDomain.ROBOTICS,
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
        doc["visual_file"] = _draw_mounted_part(ctx, new_model, doc, nodes_mm, tets)
        ctx.set_receipt(str(doc["receipt_sha256"]))
        return doc

    reg.register(
        CapabilitySpec(
            name="robotics.mount_part_on_robot",
            domain=CapabilityDomain.ROBOTICS,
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
            domain=CapabilityDomain.ROBOTICS,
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
        from piginot.robotics.guard_setup import PART_MARGIN_SHARE
        from piginot.robotics.robot_runs import (
            PART_LINK_NAME,
            to_internal,
            track_with_mpc,
        )

        saved, path = _load_model(ctx, args)
        model, locked = _apply_locks(saved, args)
        prange = [float(v) for v in args.get("payload_range_kg", [0.0, 2.0])]
        if len(prange) != 2:
            raise ValueError("payload_range_kg must be [low, high]")
        rubbing = [float(v) for v in args.get("friction_range", [0.7, 1.3])]
        if len(rubbing) != 2:
            raise ValueError("friction_range must be [low, high]")
        true_kg = (
            0.5 * (prange[0] + prange[1])
            if args.get("true_payload_kg") is None
            else float(args["true_payload_kg"])
        )
        tool, offset = args.get("tool_link"), args.get("payload_offset_mm")
        parts: tuple[Any, ...] = ()
        settings = args.get("part_health_settings")
        if args.get("part_health"):
            part = mounted_part(ctx, saved, settings)
            carried = sorted({prange[0], prange[1], true_kg})
            if tool is None and part.carries and carried[-1] > 0.0:
                tool = PART_LINK_NAME
            on_part = tool == PART_LINK_NAME
            parts = part_health_models(
                ctx,
                part,
                counted="cycle",
                payloads_kg=carried if on_part else (0.0,),
                payload_point_mm=offset if on_part else None,
            )
            if on_part and offset is None:
                # Where the brief's loaded faces are, for the robot's dynamics as for the part.
                offset = parts[-1].basis.payload_point_mm
        doc = track_with_mpc(
            model,
            target_joint_positions=args["target_joint_positions"],
            start_joint_positions=args.get("start_joint_positions"),
            tool_link=tool,
            payload_range_kg=(prange[0], prange[1]),
            true_payload_kg=true_kg,
            assumed_payload_kg=(
                None
                if args.get("assumed_payload_kg") is None
                else float(args["assumed_payload_kg"])
            ),
            payload_offset_mm=(0.0, 0.0, 0.0) if offset is None else tuple(offset),
            floor_z_mm=None
            if args.get("floor_z_mm") is None
            else float(args["floor_z_mm"]),
            keep_out_center_mm=args.get("keep_out_center_mm"),
            keep_out_radius_mm=float(args.get("keep_out_radius_mm", 100.0)),
            self_collision=bool(args.get("self_collision", True)),
            safety_filter=bool(args.get("safety_filter", True)),
            safety_margin_mm=float(args.get("safety_margin_mm", 5.0)),
            steps=None if args.get("steps") is None else int(args["steps"]),
            dt_s=float(args.get("dt_s", 0.01)),
            horizon=int(args.get("horizon", 12)),
            filter_horizon=int(args.get("filter_horizon", 25)),
            effort_limits=args.get("effort_limits"),
            filter_type=args.get("filter_type", "rollout"),
            velocity_limits=args.get("velocity_limits"),
            acceleration_limits=args.get("acceleration_limits"),
            friction_compensation=bool(args.get("friction_compensation", True)),
            friction_range=(rubbing[0], rubbing[1]),
            mujoco_check=bool(args.get("mujoco_check", False)),
            part_health=parts,
            hold_part=bool((settings or {}).get("hold_in_filter", True)),
            part_margin=float((settings or {}).get("filter_margin", PART_MARGIN_SHARE)),
        )
        run = doc["closed_loop"]
        if "guard" in doc:
            _keep_guard(ctx, doc, path, keep=not locked)
        record_joint_run(
            ctx,
            doc,
            path,
            model,
            base_sha=saved.model_sha256,
            source="control.robot_mpc_track",
            time_s=[float(doc["dt_s"]) * k for k in range(len(run["torque_applied"]))],
            q=[to_internal(model, row) for row in run["joint_positions"]],
            tau=run["torque_applied"],
            locked=locked,
            carried=(
                doc["tool_link"],
                true_kg,
                (0.0, 0.0, 0.0) if offset is None else offset,
            ),
        )
        # robotics.working_limits looks for the fastest this move can go.
        names = [j.name for j in model.moving_joints]
        ctx.state_kv["last_arm_move"] = {
            "robot_file": ctx.relative_path(path),
            "start": dict(zip(names, run["joint_positions"][0], strict=True)),
            "target": dict(zip(names, args["target_joint_positions"], strict=True)),
            "payload_link": doc["tool_link"],
            "payload_offset_mm": [float(v) for v in offset or (0.0, 0.0, 0.0)],
        }
        return _finish(ctx, doc, path, model, saved.model_sha256, locked)

    reg.register(
        CapabilitySpec(
            name="control.robot_mpc_track",
            domain=CapabilityDomain.ROBOTICS,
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
                "is returned alongside for comparison. filter_type fast runs the filter of the "
                "generated ROS 2 node instead, saves it as robots/<name>.guard.json for "
                "export.ros2_robot_safety_package, and repeats the run with the lightest and "
                "the heaviest payload. The joints' dry friction, from the robot "
                "file or fitted with robotics.identify_joint_drives, holds a joint still until "
                "its torque breaks it loose; the controller adds the torque that overcomes it "
                "(friction_compensation) and the filter also covers friction_range. "
                "mujoco_check replays both runs in "
                "MuJoCo (optional extra sim-mujoco) as an independent check of the dynamics. "
                "Robots whose file gives no effort limits "
                "need effort_limits. The run's joint angles and torques are kept as "
                "robots/<name>.run.csv, so robotics.motor_heat can say how long the motors can "
                "keep repeating it. With part_health, the part mounted with "
                "robotics.mount_part_on_robot is followed through every run: its stress from its "
                "link's motion and the payload it carries (one FEM solve), and after the run its "
                "peak stress, its fatigue damage over a service life of such moves and a PASS, "
                "FAIL or REFUSED verdict. The fast filter then also keeps the part below its "
                "stress limit, at any payload in the range: it slows the robot, and stops it only "
                "as hard as the part survives, and the controller plans the fastest straight move "
                "that the part takes. The node that "
                "export.ros2_robot_safety_package writes does the same. Runs about 10 to 60 s "
                "with the rollout filter, a few seconds with the fast one."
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
                    "friction_compensation": {
                        "type": "boolean",
                        "default": True,
                        "description": (
                            "Add the torque that overcomes each joint's known dry friction in "
                            "the direction the plan moves it. Off: see how far short of the "
                            "target the friction leaves the arm. No effect on a robot without "
                            "joint friction."
                        ),
                    },
                    "friction_range": {
                        "type": "array",
                        "items": {"type": "number", "minimum": 0.0, "maximum": 10.0},
                        "minItems": 2,
                        "maxItems": 2,
                        "default": [0.7, 1.3],
                        "description": (
                            "Shares of the robot's joint friction the safety filter has to "
                            "cope with, lowest and highest, for example [0.7, 1.3] when the "
                            "values are good to 30 percent. 1 must lie inside."
                        ),
                    },
                    "safety_filter": {"type": "boolean", "default": True},
                    "filter_type": {
                        "type": "string",
                        "enum": ["rollout", "fast"],
                        "default": "rollout",
                        "description": (
                            "rollout: simulates the robot ahead with every payload and friction "
                            "in the ranges; the most careful one, but far slower than the "
                            "robot. fast: the filter of the ROS 2 node "
                            "(export.ros2_robot_safety_package) in front of a joint servo, "
                            "about 2 ms a step; what you test here is saved and is what the "
                            "node runs."
                        ),
                    },
                    "safety_margin_mm": {"type": "number", "minimum": 0.0},
                    "velocity_limits": {
                        "type": "array",
                        "items": {"type": "number", "exclusiveMinimum": 0.0},
                        "maxItems": 64,
                        "description": (
                            "For the fast filter: the speed each joint may move at (degrees/s, "
                            "mm/s for a slider). Default: 95% of the robot file's; MJCF files give "
                            "none."
                        ),
                    },
                    "acceleration_limits": {
                        "type": "array",
                        "items": {"type": "number", "exclusiveMinimum": 0.0},
                        "maxItems": 64,
                        "description": (
                            "For the fast filter: how fast each joint may speed up and brake "
                            "(degrees/s^2, mm/s^2 for a slider). Default: what the effort "
                            "limits allow with the heaviest payload."
                        ),
                    },
                    "part_health": {
                        "type": "boolean",
                        "default": False,
                        "title": "Keep the part mounted on the robot within its limits",
                        "description": (
                            "Follows the stress in the part from robotics.mount_part_on_robot "
                            "through the run, with the design brief's faces (clamped and "
                            "supported hold it, loaded faces carry the payload) and material. "
                            "The payload hangs on the part when tool_link is formamech_part, "
                            "which is the default here if the brief loads a face. With "
                            "filter_type fast the filter keeps the part below its limit. Spends "
                            "one FEM solve."
                        ),
                    },
                    "part_health_settings": part_health_settings_arg("cycle"),
                    "steps": {
                        "type": "integer",
                        "minimum": 5,
                        "maximum": 400,
                        "description": (
                            "Default: 100, or long enough to arrive with the fast filter."
                        ),
                    },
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
            # The part check factorises the mounted part once; a run alone spends no solve.
            fem_solve_estimate=lambda _ctx, a: 1 if a.get("part_health") else 0,
            tags=(
                "robotics",
                "mpc",
                "cbf",
                "safety",
                "payload",
                "dynamics",
                "part-health",
                "fatigue",
                "fem",
            ),
        ),
        _mpc,
    )

    def _grasp(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        from piginot.robotics.fingertip import FingertipLaw
        from piginot.robotics.grasp import grasp_check
        from piginot.robotics.robot_runs import to_display, to_internal

        saved, path = _load_model(ctx, args)
        model, locked = _apply_locks(saved, args)
        own = None
        if args.get("own_fingertip", False):
            own = FingertipLaw(_saved_fingertip(ctx, path))
        tactile = own is None and bool(args.get("tactile", False))
        youngs = float(args.get("pad_youngs_modulus_mpa", 0.25))
        poisson = float(args.get("pad_poisson_ratio", 0.48))
        pad_source = "arguments"
        if tactile and args.get("pad_from_design_brief", False):
            youngs, poisson = _brief_material(ctx, args)
            pad_source = "design brief"
        if tactile:
            ctx.require_fem_solves(_GRASP_TACTILE_SOLVES)
        q = to_internal(model, args.get("joint_positions"))
        doc = grasp_check(
            model,
            q,
            contacts=list(args.get("contacts", ())),
            object_mass_kg=float(args.get("object_mass_kg", 0.5)),
            grasp_force_n=float(args.get("grasp_force_n", 20.0)),
            friction_mu=float(
                args.get("friction_mu", 0.6 if own is None else own.friction_mu)
            ),
            object_acceleration_m_s2=tuple(
                args.get("object_acceleration_m_s2", (0.0, 0.0, 0.0))
            ),
            object_center_mm=args.get("object_center_mm"),
            object_com_offset_mm=args.get("object_com_offset_mm"),
            object_radius_mm=float(
                args.get(
                    "object_radius_mm", 30.0 if own is None else own.object_radius_mm
                )
            ),
            safety_factor=float(args.get("safety_factor", 1.5)),
            tactile=tactile,
            pad_youngs_modulus_mpa=youngs,
            pad_poisson_ratio=poisson,
            joint_values=to_display(model, q),
            fingertip=own,
        )
        # robotics.working_limits swings this grasp around.
        ctx.state_kv["last_grasp"] = {
            "robot_file": ctx.relative_path(path),
            "joints": dict(
                zip([j.name for j in model.moving_joints], q.tolist(), strict=True)
            ),
            "object_center_mm": doc["object"]["center_mm"],
            "contacts": [
                {k: c[k] for k in ("link", "point_mm")} for c in doc["contacts"]
            ],
            **{k: doc[k] for k in ("grasp_force_n", "friction_mu", "safety_factor")},
        }
        if tactile:
            ctx.consume_fem_solves(int(doc["tactile"]["fem_solves"]))
            doc.pop("receipt_sha256", None)
            doc["tactile"]["material_source"] = pad_source
            from piginot.contracts.canonical import canonical_json_bytes

            doc["receipt_sha256"] = hashlib.sha256(
                canonical_json_bytes(doc)
            ).hexdigest()
        return _finish(ctx, doc, path, model, saved.model_sha256, locked)

    reg.register(
        CapabilitySpec(
            name="robotics.robot_grasp_check",
            domain=CapabilityDomain.ROBOTICS,
            summary="Check a grasp: will your robot hold this object with its hands or fingertips?",
            description=(
                "The imported robot touches an object at two or more points on its links (two "
                "fingertips, or both hands around a box). Each contact squeezes towards the "
                "object centre with the grasp force and the contacts share the object's weight "
                "and acceleration. Reports per contact the normal and tangential force and how "
                "close it is to slipping (|Ft| / mu Fn), the smallest grasp force that holds and a "
                "recommended one with the safety factor, and the joint torques for that grasp at "
                "the pose against the effort limits. With tactile on, the worst contact is also "
                "solved with the finite-strain tactile pad FEM (up to 11 solves): pressed to its "
                "normal force and sheared until half of it slips, giving the share of the contact "
                "already slipping at the load. With object_com_offset_mm and two contacts, the "
                "twist the off-centre load puts about the line through them is checked: point "
                "contacts hold none, and with tactile on the fingertip pads hold what friction "
                "over their FEM contact patch gives. The pad material can come from the design "
                "brief on the Geometry page. With own_fingertip the check uses the law of the "
                "robot's own fingertip from robotics.fingertip_pad instead, without a solve, and "
                "also gives the smallest squeeze at which those pads hold the object."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "robot": _ROBOT_ARG,
                    "joint_positions": _JOINTS,
                    "locked_joints": _LOCKED,
                    "free_joints": _FREE,
                    "contacts": {
                        "type": "array",
                        "minItems": 2,
                        "maxItems": 10,
                        "description": (
                            "Where the robot touches the object: a link and a point in that "
                            "link's frame (mm). Two fingertips, or the left and right hand."
                        ),
                        "items": {
                            "type": "object",
                            "properties": {
                                "link": {
                                    "type": "string",
                                    "maxLength": 128,
                                    "title": "Link",
                                },
                                "point_mm": {
                                    **_VEC3,
                                    "title": "Point on the link (mm)",
                                },
                            },
                            "required": ["link"],
                            "additionalProperties": False,
                        },
                    },
                    "object_mass_kg": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 1000.0,
                    },
                    "object_acceleration_m_s2": {
                        **_VEC3,
                        "description": (
                            "Acceleration of the object in the robot base frame, m/s2. "
                            "Gravity acts along -z of that frame."
                        ),
                    },
                    "object_center_mm": {
                        **_VEC3,
                        "description": "Default: the mean of the contact points.",
                    },
                    "object_com_offset_mm": {
                        **_VEC3,
                        "description": (
                            "Where the object's centre of mass sits from its centre, mm. With "
                            "two contacts, the twist it puts about the line through them is "
                            "checked against the fingertip pads (tactile)."
                        ),
                    },
                    "object_radius_mm": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "maximum": 2000.0,
                        "description": "Curvature radius of the object at the contacts (pad check).",
                    },
                    "grasp_force_n": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 100000.0,
                    },
                    "friction_mu": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "maximum": 5.0,
                    },
                    "safety_factor": {
                        "type": "number",
                        "minimum": 1.0,
                        "maximum": 10.0,
                    },
                    "own_fingertip": {
                        "type": "boolean",
                        "default": False,
                        "title": "Use the fingertip from robotics.fingertip_pad",
                        "description": (
                            "The law measured on your own fingertip, saved beside the robot, "
                            "in place of the built-in pad. Friction and object radius are the "
                            "ones it was measured with."
                        ),
                    },
                    "tactile": {
                        "type": "boolean",
                        "description": (
                            "Solve the worst contact on the built-in pad, a flat 18 x 24 x 4 "
                            "mm brick. Not needed with own_fingertip."
                        ),
                    },
                    "pad_youngs_modulus_mpa": {
                        "type": "number",
                        "minimum": 0.01,
                        "maximum": 1000.0,
                    },
                    "pad_poisson_ratio": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 0.49,
                    },
                    "pad_from_design_brief": {"type": "boolean"},
                    "workspace_dir": {"type": "string", "maxLength": 512},
                },
                "required": ["contacts"],
                "additionalProperties": False,
            },
            cost_class=CostClass.SOLVER_ORACLE,
            default_fem_solves=0,
            fem_solve_estimate=lambda _ctx, a: (
                _GRASP_TACTILE_SOLVES
                if a.get("tactile") and not a.get("own_fingertip")
                else 0
            ),
            tags=(
                "robotics",
                "grasp",
                "grasp",
                "friction",
                "tactile",
                "humanoid",
                "hand",
            ),
        ),
        _grasp,
    )


__all__ = ("ROBOTS_DIR", "register_robot_capabilities")
