"""Hand the robot and the part to simulators and ROS 2: stiffness, URDF/MJCF/USD, safety package.

* ``robotics.part_interface_stiffness`` measures the 6x6 stiffness of the meshed part between the
  faces the design brief holds and the faces it loads (FEM, one factorisation, six load cases),
  and its six-spring model at the elastic centre. Saved as ``robots/part_stiffness.json``.
* ``export.robot_model`` writes the robot imported with ``robotics.import_robot`` (with the part
  mounted on it, rigid or on its springs), or the part on its own, as URDF, MJCF and OpenUSD with
  physics, and checks the URDF and MJCF by reading them back.
* ``export.ros2_robot_safety_package`` generates a ROS 2 package whose node guards the robot's
  joint position and velocity limits and fails closed.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from piginot.harness.contracts import CapabilityDomain, CapabilitySpec, CostClass
from piginot.harness.domains.robotics_robots import (
    _NAME_PATTERN,
    _ROBOT_ARG,
    ROBOTS_DIR,
    _load_model,
    _safe_name,
    part_density_kg_m3,
)
from piginot.harness.registry import CapabilityRegistry
from piginot.harness.session import HarnessContext

PART_STIFFNESS_FILE = f"{ROBOTS_DIR}/part_stiffness.json"
_WORKSPACE_ARG = {
    "type": "string",
    "description": "3D workspace of the part. Default: the one used last.",
}


def _workspace(ctx: HarnessContext, args: Mapping[str, Any]) -> Any:
    from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace

    ws_path = ctx.resolve_path(
        str(
            args.get("workspace_dir", ctx.state_kv.get("last_3d_workspace", "study_3d"))
        )
    )
    return Workbench3DWorkspace(ws_path)


def _mesh_and_sha(ctx: HarnessContext, ws: Any) -> tuple[Any, str]:
    mesh = ws.load_mesh()
    if mesh is None:
        raise FileNotFoundError(
            f"no 3D mesh in workspace {ctx.relative_path(ws.root)}: import and mesh the part "
            "on the Geometry page first"
        )
    sha = (
        hashlib.sha256(ws.mesh_path.read_bytes()).hexdigest()
        if ws.mesh_path.is_file()
        else ""
    )
    return mesh, sha


def load_part_compliance(ctx: HarnessContext, mesh_sha256: str) -> Any:
    """The saved part stiffness as a spring record, refused when it belongs to another mesh."""
    from piginot.robotics.robot_runs import part_compliance_from_stiffness

    path = ctx.resolve_path(PART_STIFFNESS_FILE)
    if not path.is_file():
        raise FileNotFoundError(
            "no part stiffness in this project yet: run robotics.part_interface_stiffness first"
        )
    raw = path.read_bytes()
    doc = json.loads(raw.decode("utf-8"))
    if str(doc.get("mesh_sha256", "")) != mesh_sha256:
        raise ValueError(
            "the saved part stiffness was computed for another mesh of the part; run "
            "robotics.part_interface_stiffness again on the current mesh"
        )
    return part_compliance_from_stiffness(
        doc, stiffness_sha256=str(doc["receipt_sha256"])
    )


def register_robot_export_capabilities(reg: CapabilityRegistry) -> None:
    def _stiffness(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        from piginot.contracts.canonical import canonical_json_bytes
        from piginot.fem.interface_stiffness_3d import interface_stiffness_6x6
        from piginot.ui.workbench_3d.brief_3d import load_design_brief

        ws = _workspace(ctx, args)
        mesh, mesh_sha = _mesh_and_sha(ctx, ws)
        if str(getattr(mesh.unit, "value", mesh.unit)).lower() != "mm":
            raise ValueError("the part mesh must be in millimetres")
        loaded = load_design_brief(ws)
        brief = loaded[0] if loaded is not None else None
        held: dict[str, tuple[str, ...]] = {}
        iface: list[str] = []
        if "held_faces" in args or "interface_faces" in args:
            held = {str(t): ("x", "y", "z") for t in args.get("held_faces", [])}
            iface = [str(t) for t in args.get("interface_faces", [])]
        elif brief is not None:
            for face in brief.faces:
                if face.role == "clamped":
                    held[face.face_tag] = ("x", "y", "z")
                elif face.role == "supported":
                    held[face.face_tag] = tuple(face.fixed or ())
                elif face.role == "loaded":
                    iface.append(face.face_tag)
        if not held or not iface:
            raise ValueError(
                "say which faces hold the part and which carry the load: state the design "
                "brief on the Geometry page (cad.set_design_brief_3d), or give held_faces and "
                "interface_faces"
            )
        e_mod = args.get("youngs_modulus_mpa")
        nu = args.get("poisson_ratio")
        if e_mod is None or nu is None:
            if brief is None:
                raise ValueError(
                    "give youngs_modulus_mpa and poisson_ratio, or state a design brief with "
                    "a material on the Geometry page"
                )
            e_mod = brief.material.youngs_modulus_mpa if e_mod is None else e_mod
            nu = brief.material.poisson_ratio if nu is None else nu
        ctx.consume_fem_solves(1)
        result = interface_stiffness_6x6(
            mesh,
            held_faces=held,
            interface_faces=tuple(iface),
            youngs_modulus_mpa=float(e_mod),
            poisson_ratio=float(nu),
        )
        doc = result.document()
        doc.update(
            {
                "mesh_sha256": mesh_sha,
                "workspace_dir": ctx.relative_path(ws.root),
                "brief_sha256": loaded[0].brief_sha256 if loaded is not None else None,
                "claim_level": "numerical",
                "scope": (
                    "Small-strain linear-elastic FEM of the meshed part with the loaded faces "
                    "moving as one rigid interface and the held faces fixed. Numerical "
                    "verification of the discrete model only; mesh convergence is not checked "
                    "here, and nothing is validated against a physical test."
                ),
            }
        )
        doc["receipt_sha256"] = hashlib.sha256(canonical_json_bytes(doc)).hexdigest()
        out = ctx.resolve_path(PART_STIFFNESS_FILE)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(canonical_json_bytes(doc))
        doc["files"] = [ctx.record_artifact(out)]
        ctx.set_receipt(str(doc["receipt_sha256"]))
        return doc

    reg.register(
        CapabilitySpec(
            name="robotics.part_interface_stiffness",
            domain=CapabilityDomain.SURROGATE,
            summary="Measure the 6x6 stiffness of your part between its held and loaded faces.",
            description=(
                "Runs a linear FEM of the part meshed on the Geometry page: the faces the design "
                "brief clamps or supports hold it, the loaded faces move as one rigid interface "
                "by a unit translation or rotation in each of six directions (one factorisation, "
                "six load cases). Returns the 6x6 stiffness about the interface centre and about "
                "the elastic centre, and three slide and three hinge springs along the principal "
                "axes with the relative error of that spring model. Material from the brief "
                "unless given. Saved as robots/part_stiffness.json for "
                "robotics.mount_part_on_robot (compliant) and export.robot_model."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "workspace_dir": _WORKSPACE_ARG,
                    "youngs_modulus_mpa": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "description": "Default: the design brief's material.",
                    },
                    "poisson_ratio": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 0.49,
                        "description": "Default: the design brief's material.",
                    },
                    "held_faces": {
                        "type": "array",
                        "items": {"type": "string"},
                        "maxItems": 64,
                        "description": "Clamped face tags. Default: from the design brief.",
                    },
                    "interface_faces": {
                        "type": "array",
                        "items": {"type": "string"},
                        "maxItems": 64,
                        "description": "Loaded face tags. Default: from the design brief.",
                    },
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.SOLVER_ORACLE,
            tags=("robotics", "fem", "stiffness", "compliance", "interop"),
        ),
        _stiffness,
    )

    def _export(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        from piginot.robotics.newton_scenarios import part_arrays_from_mesh
        from piginot.robotics.robot_export import (
            EXPORT_FORMATS,
            PartSurface,
            export_robot_files,
        )
        from piginot.robotics.robot_runs import mount_part, part_only_model

        formats = tuple(str(f) for f in args.get("formats", EXPORT_FORMATS))
        surface: PartSurface | None = None
        robot_file: Path | None = None
        if args.get("part_only", False):
            ws = _workspace(ctx, args)
            mesh, mesh_sha = _mesh_and_sha(ctx, ws)
            density = part_density_kg_m3(args, ws)
            nodes_mm, tets, tris = part_arrays_from_mesh(mesh)
            compliance = (
                load_part_compliance(ctx, mesh_sha)
                if args.get("compliant", False)
                else None
            )
            name = _safe_name(args.get("name", "formamech_part_model"))
            model, _ = mount_part(
                part_only_model(name),
                nodes_mm=nodes_mm,
                tets=tets,
                density_kg_m3=float(density),
                parent_link="mount",
                mesh_sha256=mesh_sha,
                workspace_dir=ctx.relative_path(ws.root),
                compliance=compliance,
            )
            surface = PartSurface(nodes_mm, tris)
            source = "part"
        else:
            model, path = _load_model(ctx, args)
            robot_file = path
            source = ctx.relative_path(path)
            if model.mounted_parts:
                from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace

                part = model.mounted_parts[0]
                ws = Workbench3DWorkspace(ctx.resolve_path(part.workspace_dir))
                mesh = ws.load_mesh()
                if mesh is not None and ws.mesh_path.is_file():
                    sha = hashlib.sha256(ws.mesh_path.read_bytes()).hexdigest()
                    if sha == part.mesh_sha256:
                        nodes_mm, _, tris = part_arrays_from_mesh(mesh)
                        surface = PartSurface(nodes_mm, tris)
        out_dir = ctx.resolve_path(
            str(args.get("output_dir", f"exports/robots/{_safe_name(model.name)}"))
        )
        from piginot.harness.domains.robotics_drives import drive_export_notes

        manifest = export_robot_files(
            model,
            Path(out_dir),
            formats=formats,
            part_surface=surface,
            damping_ratio=float(args.get("damping_ratio", 0.05)),
            extra_notes=drive_export_notes(ctx, model, robot_file),
        )
        manifest["source"] = source
        manifest["part_surface_exported"] = surface is not None
        files = [ctx.record_artifact(out_dir / f["path"]) for f in manifest["files"]]
        files.append(ctx.record_artifact(out_dir / f"{model.name}.export.json"))
        ctx.set_receipt(str(manifest["manifest_sha256"]))
        return {
            **manifest,
            "output_dir": ctx.relative_path(out_dir),
            "artifact_paths": files,
        }

    reg.register(
        CapabilitySpec(
            name="export.robot_model",
            domain=CapabilityDomain.EXPORT,
            summary="Export your robot, with your part on it, as URDF, MJCF and OpenUSD with physics.",
            description=(
                "Writes the robot imported with robotics.import_robot, including a part mounted "
                "with robotics.mount_part_on_robot, as URDF (ROS 2, MoveIt), MJCF (MuJoCo) and "
                "OpenUSD with UsdPhysics (Isaac Sim, Newton): full inertia tensors, joint limits, "
                "damping and effort limits, the part's surface as an STL mesh. A part mounted as "
                "compliant hangs on six springs from its FEM interface stiffness (MJCF and USD; "
                "URDF cannot carry springs and says so). With part_only the part is exported on "
                "its own, held by a fixed mount. URDF and MJCF are read back and their mass "
                "matrix and gravity torques compared with the model."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "robot": _ROBOT_ARG,
                    "formats": {
                        "type": "array",
                        "items": {"type": "string", "enum": ["urdf", "mjcf", "usd"]},
                        "minItems": 1,
                        "uniqueItems": True,
                    },
                    "part_only": {"type": "boolean", "default": False},
                    "compliant": {
                        "type": "boolean",
                        "default": False,
                        "description": "part_only: hang the part on its stiffness springs.",
                    },
                    "workspace_dir": _WORKSPACE_ARG,
                    "density_kg_m3": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "maximum": 30000.0,
                    },
                    "name": {"type": "string", "pattern": _NAME_PATTERN},
                    "damping_ratio": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 2.0,
                        "default": 0.05,
                        "description": "Damping of the part's springs, as a fraction of critical.",
                    },
                    "output_dir": {"type": "string"},
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=(
                "export",
                "urdf",
                "mjcf",
                "usd",
                "mujoco",
                "isaac",
                "newton",
                "robotics",
            ),
        ),
        _export,
    )

    def _ros2(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        from piginot.robotics.ros2_package import generate_ros2_safety_package

        model, path = _load_model(ctx, args)
        default_pkg = _safe_name(model.name).lower().replace("-", "_") + "_safety"
        package = str(args.get("package_name", default_pkg))
        out_dir = ctx.resolve_path(str(args.get("output_dir", "exports/ros2")))
        manifest = generate_ros2_safety_package(
            model,
            Path(out_dir),
            package_name=package,
            node_name=str(args.get("node_name", package)),
            control_rate_hz=float(args["control_rate_hz"]),
            margin_fraction=float(args.get("margin_fraction", 0.02)),
            command_in_topic=str(
                args.get("command_in_topic", "/controller/nominal_cmd")
            ),
            command_out_topic=str(
                args.get("command_out_topic", "/controller/safe_cmd")
            ),
            margin_topic=str(args.get("margin_topic", "/formamech/limit_margin")),
        )
        manifest["source"] = ctx.relative_path(path)
        files = [ctx.record_artifact(out_dir / f["path"]) for f in manifest["files"]]
        files.append(ctx.record_artifact(out_dir / package / "formamech_manifest.json"))
        ctx.set_receipt(str(manifest["manifest_sha256"]))
        return {
            **manifest,
            "output_dir": ctx.relative_path(out_dir),
            "artifact_paths": files,
        }

    reg.register(
        CapabilitySpec(
            name="export.ros2_robot_safety_package",
            domain=CapabilityDomain.EXPORT,
            summary="Generate a ROS 2 package whose node keeps your robot inside its joint limits.",
            description=(
                "Writes an ament_python package (package.xml, setup.py, launch file, parameters, "
                "node, unit tests) for the robot imported with robotics.import_robot. The node "
                "takes joint position targets and joint states, publishes targets clamped to the "
                "joint limits less a margin and to each joint's velocity limit per tick, holds "
                "the last safe target when commands or joint states are bad or late, and "
                "publishes how close it runs to a limit. Kinematic limits only; not a certified "
                "safety function."
            ),
            input_schema={
                "type": "object",
                "required": ["control_rate_hz"],
                "properties": {
                    "robot": _ROBOT_ARG,
                    "control_rate_hz": {
                        "type": "number",
                        "minimum": 1.0,
                        "maximum": 10000.0,
                    },
                    "package_name": {
                        "type": "string",
                        "pattern": r"^[a-z][a-z0-9_]{1,62}$",
                    },
                    "node_name": {
                        "type": "string",
                        "pattern": r"^[a-z][a-z0-9_]{1,62}$",
                    },
                    "margin_fraction": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 0.49,
                        "default": 0.02,
                        "description": "Margin kept from each limit, as a fraction of the range.",
                    },
                    "command_in_topic": {"type": "string"},
                    "command_out_topic": {"type": "string"},
                    "margin_topic": {"type": "string"},
                    "output_dir": {"type": "string"},
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("export", "ros2", "safety", "robotics", "codegen"),
        ),
        _ros2,
    )


__all__ = (
    "PART_STIFFNESS_FILE",
    "load_part_compliance",
    "register_robot_export_capabilities",
)
