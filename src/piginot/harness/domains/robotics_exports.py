"""Hand the robot and the part to simulators and ROS 2: stiffness, URDF/MJCF/USD, safety package.

* ``robotics.part_interface_stiffness`` measures the 6x6 stiffness of the meshed part between the
  faces the design brief holds and the faces it loads (FEM, one factorisation, six load cases),
  and its six-spring model at the elastic centre. Saved as ``robots/part_stiffness.json``.
* ``robotics.reduce_flexible_part`` reduces the part to a flexible body (Craig-Bampton: its two
  rigid interfaces and the modes below a cutoff, checked against the full mesh). Saved as
  ``robots/part_flexible.json``.
* ``export.robot_model`` writes the robot imported with ``robotics.import_robot`` (with the part
  mounted on it, rigid or on its springs), or the part on its own, as URDF, MJCF and OpenUSD with
  physics, and checks the URDF and MJCF by reading them back.
* ``export.ros2_robot_safety_package`` generates a ROS 2 package whose node runs the safety filter
  that ``control.robot_mpc_track`` tested on the robot (without one, its joint limits and links),
  and brakes when commands or joint states are bad or late.
* ``export.humanoid_controller_c99`` writes the balance or walking controller that
  ``control.humanoid_stand`` or ``control.humanoid_walk`` tested as C code for the robot's own
  computer, and walks the simulated robot with that C code before it hands it over.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from piginot.harness.artifacts import ArtifactKind, beside_robot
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
PART_FLEXIBLE_FILE = f"{ROBOTS_DIR}/part_flexible.json"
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


def _faces_and_material(
    args: Mapping[str, Any], ws: Any
) -> tuple[Any, dict[str, tuple[str, ...]], list[str], float, float]:
    """Held faces, loaded faces and the elastic material: given, or from the design brief."""
    from piginot.ui.workbench_3d.brief_3d import load_design_brief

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
    return loaded, held, iface, float(e_mod), float(nu)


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


def load_part_flexible(ctx: HarnessContext, mesh_sha256: str) -> dict[str, Any]:
    """The saved reduced flexible body, refused when it belongs to another mesh."""
    path = ctx.resolve_path(PART_FLEXIBLE_FILE)
    if not path.is_file():
        raise FileNotFoundError(
            "no flexible body of the part in this project yet: run "
            "robotics.reduce_flexible_part first"
        )
    doc: dict[str, Any] = json.loads(path.read_bytes().decode("utf-8"))
    if str(doc.get("mesh_sha256", "")) != mesh_sha256:
        raise ValueError(
            "the saved flexible body was reduced from another mesh of the part; run "
            "robotics.reduce_flexible_part again on the current mesh"
        )
    return doc


#: Arguments that make a new guard file, so they cannot change a tested one.
_NEW_GUARD_ARGS = ("margin_fraction", "velocity_limits", "acceleration_limits")


def _brief_changed(ctx: HarnessContext, provenance: Mapping[str, Any]) -> bool:
    """Whether the brief a part's stress limit came from is no longer the one in its workspace."""
    from piginot.harness.artifacts import ArtifactKind
    from piginot.ui.workbench_3d.brief_3d import BRIEF_FILENAME, load_design_brief
    from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace

    ws = Workbench3DWorkspace(ctx.resolve_path(str(provenance["workspace_dir"])))
    for file, kind in (
        (ws.root / BRIEF_FILENAME, ArtifactKind.DESIGN_BRIEF),
        (ws.preview_path, ArtifactKind.PART_MESH),
    ):
        if file.is_file():
            ctx.record_input(file, kind)
    loaded = load_design_brief(ws)
    return loaded is None or str(loaded[0].brief_sha256) != provenance["brief_sha256"]


def _node_guard(
    ctx: HarnessContext, args: Mapping[str, Any], model: Any, path: Path
) -> dict[str, Any]:
    """The guard file for the node: the one tested on this robot, else its own limits."""
    from piginot.robotics.guard_setup import guard_document
    from piginot.robotics.robot_runs import speeds_to_internal

    rate = args.get("control_rate_hz")
    saved = ctx.resolve_path(beside_robot(ctx.relative_path(path), ".guard.json"))
    if args.get("tested_filter", True) and saved.is_file():
        guard: dict[str, Any] = json.loads(saved.read_bytes().decode("utf-8"))
        off = "; or set tested_filter to false for a node that knows the joint limits only"
        if guard.get("model_sha256") != model.model_sha256:
            raise ValueError(
                "the robot changed after its filter was tested: run control.robot_mpc_track "
                "with filter_type fast again" + off
            )
        if not guard["tested_in"]["clear"]:
            raise ValueError(
                "the robot touched something in the run that tested its filter: raise "
                "safety_margin_mm and run control.robot_mpc_track again" + off
            )
        part, peak = guard.get("part"), guard["tested_in"].get("part_peak_utilisation")
        rest = guard["tested_in"].get("part_rest_utilisation")
        if part and rest is not None and rest > 1.0:
            raise ValueError(
                f"the weight alone takes the carried part to {100.0 * rest:.0f}% of its stress "
                "limit at the start or the target of the run that tested the filter, so no filter "
                "can keep it there: carry less, stiffen the part or choose other poses, and run "
                "control.robot_mpc_track again" + off
            )
        if part and peak is not None and peak > 1.0:
            raise ValueError(
                f"the carried part reached {100.0 * peak:.0f}% of its stress limit in the run "
                "that tested the filter: give lower acceleration_limits or a larger "
                "filter_margin and run "
                "control.robot_mpc_track again" + off
            )
        if part and _brief_changed(ctx, part["provenance"]):
            raise ValueError(
                "the design brief of the carried part changed after the filter was tested with "
                "its stress limit: run control.robot_mpc_track with filter_type fast and "
                "part_health again" + off
            )
        given = [k for k in _NEW_GUARD_ARGS if args.get(k) is not None]
        if rate is not None and float(rate) != float(guard["rate_hz"]):
            given.append("control_rate_hz")
        if given:
            raise ValueError(
                f"{', '.join(given)} would change the filter that was tested (at "
                f"{guard['rate_hz']:g} Hz): give it to control.robot_mpc_track instead"
                + off
            )
        return guard
    return guard_document(
        model,
        rate_hz=100.0 if rate is None else float(rate),
        limit_margin_share=float(args.get("margin_fraction", 0.02)),
        velocity_limits=None
        if args.get("velocity_limits") is None
        else speeds_to_internal(model, "velocity_limits", args["velocity_limits"]),
        acceleration_limits=None
        if args.get("acceleration_limits") is None
        else speeds_to_internal(
            model, "acceleration_limits", args["acceleration_limits"]
        ),
    )


def register_robot_export_capabilities(reg: CapabilityRegistry) -> None:
    def _stiffness(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        from piginot.contracts.canonical import canonical_json_bytes
        from piginot.fem.interface_stiffness_3d import interface_stiffness_6x6

        ws = _workspace(ctx, args)
        mesh, mesh_sha = _mesh_and_sha(ctx, ws)
        if str(getattr(mesh.unit, "value", mesh.unit)).lower() != "mm":
            raise ValueError("the part mesh must be in millimetres")
        loaded, held, iface, e_mod, nu = _faces_and_material(args, ws)
        ctx.consume_fem_solves(1)
        result = interface_stiffness_6x6(
            mesh,
            held_faces=held,
            interface_faces=tuple(iface),
            youngs_modulus_mpa=e_mod,
            poisson_ratio=nu,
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
            domain=CapabilityDomain.ROBOTICS,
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

    def _flexible(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        from piginot.contracts.canonical import canonical_json_bytes
        from piginot.fem.craig_bampton_3d import craig_bampton_reduce

        ws = _workspace(ctx, args)
        mesh, mesh_sha = _mesh_and_sha(ctx, ws)
        if str(getattr(mesh.unit, "value", mesh.unit)).lower() != "mm":
            raise ValueError("the part mesh must be in millimetres")
        loaded, held, iface, e_mod, nu = _faces_and_material(args, ws)
        density = part_density_kg_m3(args, ws)
        partial = sorted(t for t, comps in held.items() if len(comps) < 3)
        ctx.consume_fem_solves(1)
        body = craig_bampton_reduce(
            mesh,
            mount_faces=tuple(held),
            tool_faces=tuple(iface),
            youngs_modulus_mpa=e_mod,
            poisson_ratio=nu,
            density_t_per_mm3=density * 1.0e-12,  # kg/m^3 to t/mm^3
            cutoff_hz=float(args.get("cutoff_hz", 1000.0)),
            tolerance=float(args.get("tolerance", 0.01)),
            max_modes=int(args.get("max_modes", 40)),
        )
        doc = body.document()
        notes: list[str] = []
        if partial:
            notes.append(
                f"{', '.join(partial)}: supported in the brief (held in some directions only), "
                "held rigid in all six here as part of the mount interface"
            )
        if body.verdict == "ESCALATED":
            notes.append(
                f"{body.n_modes} modes did not bring every frequency below {body.cutoff_hz:g} Hz "
                f"within {100 * body.tolerance:g} % of the full mesh: use the full model's "
                "frequencies listed here, lower the cutoff, or raise max_modes; exports refuse "
                "this body"
            )
        doc.update(
            {
                "mount_faces": sorted(held),
                "tool_faces": sorted(iface),
                "material": {
                    "youngs_modulus_mpa": e_mod,
                    "poisson_ratio": nu,
                    "density_kg_m3": density,
                },
                "notes": notes,
                "mesh_sha256": mesh_sha,
                "workspace_dir": ctx.relative_path(ws.root),
                "brief_sha256": loaded[0].brief_sha256 if loaded is not None else None,
                "frame": "the part's mesh frame (the mounted part's link frame), in m",
                "claim_level": "numerical",
                "scope": (
                    "Craig-Bampton reduction of the small-strain linear-elastic FEM of the meshed "
                    "part, with the held faces moving as one rigid mount interface and the loaded "
                    "faces as one rigid tool interface. The reduced frequencies with the mount "
                    "held are checked against the full mesh's up to the cutoff. Numerical "
                    "verification of the discrete model only; mesh convergence is not checked "
                    "here, and nothing is validated against a physical test."
                ),
            }
        )
        doc["receipt_sha256"] = hashlib.sha256(canonical_json_bytes(doc)).hexdigest()
        out = ctx.resolve_path(PART_FLEXIBLE_FILE)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(canonical_json_bytes(doc))
        ctx.set_receipt(str(doc["receipt_sha256"]))
        summary = {k: v for k, v in doc.items() if k not in ("stiffness", "mass")}
        summary["size"] = body.size
        summary["files"] = [ctx.record_artifact(out)]
        return summary

    reg.register(
        CapabilitySpec(
            name="robotics.reduce_flexible_part",
            domain=CapabilityDomain.ROBOTICS,
            summary="Reduce your part to a flexible body for multibody simulators (Craig-Bampton).",
            description=(
                "Reduces the part meshed on the Geometry page to a flexible body: the faces the "
                "design brief clamps or supports are the mount interface, the loaded faces the "
                "tool interface, each rigid with six coordinates, plus the part's normal modes "
                "with both held (Craig-Bampton). Modes are added until every natural frequency "
                "below cutoff_hz with the mount held is within the tolerance of the full mesh's; "
                "if max_modes is not enough the body is refused (ESCALATED) and the full mesh's "
                "frequencies are given instead. Also gives the frequencies of the six-spring "
                "model, to show what the lumped springs miss. Saved as "
                "robots/part_flexible.json for export.robot_model (flexible), which writes it "
                "for Simscape Multibody's Reduced Order Flexible Solid."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "workspace_dir": _WORKSPACE_ARG,
                    "cutoff_hz": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "maximum": 1.0e6,
                        "default": 1000.0,
                        "description": (
                            "Highest frequency the body must get right, in Hz: above what the "
                            "robot's drives and contacts excite."
                        ),
                    },
                    "tolerance": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "maximum": 0.2,
                        "default": 0.01,
                        "description": "Allowed relative error of each frequency below the cutoff.",
                    },
                    "max_modes": {
                        "type": "integer",
                        "minimum": 4,
                        "maximum": 100,
                        "default": 40,
                    },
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
                    "density_kg_m3": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "maximum": 30000.0,
                        "description": "Default: the design brief's material.",
                    },
                    "held_faces": {
                        "type": "array",
                        "items": {"type": "string"},
                        "maxItems": 64,
                        "description": "Mount face tags. Default: from the design brief.",
                    },
                    "interface_faces": {
                        "type": "array",
                        "items": {"type": "string"},
                        "maxItems": 64,
                        "description": "Tool face tags. Default: from the design brief.",
                    },
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.SOLVER_ORACLE,
            tags=("robotics", "fem", "modal", "flexible", "craig-bampton", "interop"),
        ),
        _flexible,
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
        flexible: dict[str, Any] | None = None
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
            if args.get("flexible", False):
                flexible = load_part_flexible(ctx, mesh_sha)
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
                if args.get("flexible", False):
                    flexible = load_part_flexible(ctx, part.mesh_sha256)
            elif args.get("flexible", False):
                raise ValueError(
                    "flexible needs a part on the robot: mount it with "
                    "robotics.mount_part_on_robot, or export it with part_only"
                )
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
            flexible_body=flexible,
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
            domain=CapabilityDomain.ROBOTICS,
            summary="Export your robot, with your part on it, as URDF, MJCF and OpenUSD with physics.",
            description=(
                "Writes the robot imported with robotics.import_robot, including a part mounted "
                "with robotics.mount_part_on_robot, as URDF (ROS 2, MoveIt), MJCF (MuJoCo) and "
                "OpenUSD with UsdPhysics (Isaac Sim, Newton): full inertia tensors, joint limits, "
                "damping and effort limits, the part's surface as an STL mesh. A part mounted as "
                "compliant hangs on six springs from its FEM interface stiffness (MJCF and USD; "
                "URDF cannot carry springs and says so). With part_only the part is exported on "
                "its own, held by a fixed mount. With flexible, the part's reduced flexible body "
                "from robotics.reduce_flexible_part is written beside them (CSV matrices and a "
                "MATLAB script for Simscape Multibody's Reduced Order Flexible Solid). URDF and "
                "MJCF are read back and their mass matrix and gravity torques compared with the "
                "model."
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
                    "flexible": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "Also write the part's reduced flexible body "
                            "(robotics.reduce_flexible_part) for Simscape Multibody."
                        ),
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
        guard = _node_guard(ctx, args, model, path)
        default_pkg = _safe_name(model.name).lower().replace("-", "_") + "_safety"
        package = str(args.get("package_name", default_pkg))
        out_dir = ctx.resolve_path(str(args.get("output_dir", "exports/ros2")))
        manifest = generate_ros2_safety_package(
            guard,
            Path(out_dir),
            package_name=package,
            node_name=str(args.get("node_name", package)),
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
            domain=CapabilityDomain.ROBOTICS,
            summary="Generate a ROS 2 node that runs the safety filter you tested on your robot.",
            description=(
                "Writes an ament_python package (package.xml, setup.py, launch file, parameters, "
                "node, tests) for the robot imported with robotics.import_robot. The node takes "
                "joint position targets and joint states and publishes targets that keep each "
                "joint's position, speed and acceleration limits and from which the robot can "
                "always still stop. When control.robot_mpc_track ran with filter_type fast, the "
                "node runs that same filter from the same file, so it also keeps clear of the "
                "floor, the keep-out sphere and the robot's own links as tested, and, if the run "
                "had part_health, keeps the mounted part below its stress limit; without such a "
                "run it knows the joint limits and the links only. It brakes when commands or "
                "joint states are bad or late, and publishes how close it runs. Not a certified "
                "safety function."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "robot": _ROBOT_ARG,
                    "tested_filter": {
                        "type": "boolean",
                        "default": True,
                        "description": (
                            "Ship the filter that the last control.robot_mpc_track run with "
                            "filter_type fast tested on this robot, when there is one. Off: a "
                            "node that knows the joint limits and the robot's links only."
                        ),
                    },
                    "control_rate_hz": {
                        "type": "number",
                        "minimum": 1.0,
                        "maximum": 10000.0,
                        "description": "Default: the rate the filter was tested at, or 100 Hz.",
                    },
                    "velocity_limits": {
                        "type": "array",
                        "items": {"type": "number", "exclusiveMinimum": 0.0},
                        "maxItems": 64,
                        "description": (
                            "Speed limit of each joint (degrees/s, mm/s for a slider) for a "
                            "node without a tested filter. Default: 95% of the robot file's."
                        ),
                    },
                    "acceleration_limits": {
                        "type": "array",
                        "items": {"type": "number", "exclusiveMinimum": 0.0},
                        "maxItems": 64,
                        "description": (
                            "Acceleration limit of each joint (degrees/s^2, mm/s^2 for a "
                            "slider) for a node without a tested filter. Default: what the "
                            "effort limits allow."
                        ),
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
                        "description": (
                            "Margin kept from each joint limit, as a fraction of its range, for "
                            "a node without a tested filter. Default 0.02."
                        ),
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
    _register_controller_export(reg)


def _tested_motion(
    ctx: HarnessContext, saved: Any, path: Path
) -> tuple[Any, dict[str, Any], list[dict[str, Any]], list[str]]:
    """The last stand or walk that got there, set up again: the motion, its record, the joints it
    held still, and what of it the C code leaves out."""
    from piginot.harness.domains.robotics_humanoid import (
        controller_file_for,
        hold_joints,
        push_of,
        saved_sole,
        sole_file_for,
        stand_setup,
        walk_setup,
    )
    from piginot.robotics.controller_export import TestedMotion
    from piginot.robotics.humanoid_balance import set_up_stand
    from piginot.robotics.humanoid_walk import set_up_walk
    from piginot.robotics.part_bound import PartBound

    file = ctx.resolve_path(controller_file_for(ctx.relative_path(path)))
    if not file.is_file():
        raise FileNotFoundError(
            f"no stand or walk of {ctx.relative_path(path)} has got there yet: run "
            "control.humanoid_walk or control.humanoid_stand first"
        )
    record: dict[str, Any] = json.loads(file.read_text(encoding="utf-8"))
    again = f"run {record['tested_in']['capability']} again"
    if record["model_sha256"] != saved.model_sha256:
        raise ValueError(f"the robot changed after its controller was tested: {again}")
    args = record["arguments"]
    notes: list[str] = []
    sole = None
    if args.get("soft_soles"):
        ctx.record_input(sole_file_for(ctx.relative_path(path)), ArtifactKind.SOLE_PAD)
        sole = saved_sole(ctx, path)
        if sole["receipt_sha256"] != record["sole_receipt_sha256"]:
            raise ValueError(
                f"the sole pad was measured again after the controller was tested: {again}"
            )
    part = None
    if record.get("part"):
        part = PartBound.from_document(record["part"])
        if _brief_changed(ctx, part.provenance):
            raise ValueError(
                "the design brief of the mounted part changed after the controller was tested "
                f"with its stress limit: {again}"
            )
        peak = float(record["tested_in"]["part_peak_utilisation"])
        if peak > 1.0:
            raise ValueError(
                f"the mounted part reached {100.0 * peak:.0f}% of its stress limit in the run "
                "that tested the controller: carry less, stiffen the part or ask less of the "
                f"robot, and {again}"
            )
        notes.append(
            "The mounted part's stress on the robot. The controller plans for it and does not "
            "measure it."
            + (
                " In the tested walk a gate also worked it out from the motion the robot really "
                "made, and would have kept a foot down after an overstress; the C code has no "
                "such gate."
                if record["motion"] == "walk"
                else ""
            )
        )
    elif record["tested_in"]["part_checked"]:
        notes.append(
            "The mounted part's stress. The tested run checked it, but the controller does not "
            "know the part: run it again with hold_in_controller on for one that does."
        )
    model, feet, held = hold_joints(saved, args)
    if record["motion"] == "walk":
        setup, gate_m = walk_setup(model, feet, sole, args)
        motion = TestedMotion(
            set_up_walk(model, **setup),
            dt_s=setup["dt_s"],
            push=push_of(model, args),
            gate_m=gate_m,
            part=part,
        )
    else:
        setup, push = stand_setup(model, feet, sole, args)
        motion = TestedMotion(
            set_up_stand(model, **setup),
            dt_s=setup["dt_s"],
            duration_s=setup["duration_s"],
            push=push,
            part=part,
        )
    return motion, record, held, notes


def _register_controller_export(reg: CapabilityRegistry) -> None:
    def _controller(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        from piginot.robotics.controller_export import MANIFEST_NAME, export_controller

        saved, path = _load_model(ctx, args)
        motion, record, held, notes = _tested_motion(ctx, saved, path)
        default = f"{_safe_name(saved.name).lower().replace('-', '_')}_{motion.motion}"
        package = str(args.get("package_name", default))
        out_dir = ctx.resolve_path(str(args.get("output_dir", "exports/controller")))
        doc = export_controller(
            motion,
            out_dir,
            package=package,
            model_sha256=saved.model_sha256,
            held_joints=held,
            mujoco_check=bool(args.get("mujoco_check", False)),
            notes=notes,
        )
        files = [ctx.record_artifact(out_dir / f["path"]) for f in doc["files"]]
        files.append(ctx.record_artifact(out_dir / package / MANIFEST_NAME))
        ctx.set_receipt(str(doc["manifest_sha256"]))
        return {
            **doc,
            "robot_file": ctx.relative_path(path),
            "tested_in": record["tested_in"],
            "output_dir": ctx.relative_path(out_dir),
            "artifact_paths": files,
        }

    reg.register(
        CapabilitySpec(
            name="export.humanoid_controller_c99",
            domain=CapabilityDomain.ROBOTICS,
            summary="Get your humanoid's balance or walking controller as C code for the robot.",
            description=(
                "Writes the controller of the last control.humanoid_walk or "
                "control.humanoid_stand run that got there as C99: every control step it takes "
                "the joint positions and speeds and the base's pose and velocity, and gives each "
                "motor its torque. No heap, no library but the C maths library, and about a "
                "tenth of a millisecond per step on a desktop computer. Before the folder is "
                "handed over, the C code is compiled and compared with the Python controller at "
                "every step of the tested run, and then drives the simulated robot itself "
                "through that run (with mujoco_check also in MuJoCo); it is refused when it "
                "does not get there. Without a C compiler (gcc or clang) the folder is written "
                "unchecked and says so. The folder builds with CMake or as a package in a ROS 2 "
                "workspace and has a test to run on the robot's computer, a README on how to "
                "connect it, and the joint order and start position. The controller refuses to "
                "start from a wrong pose, keeps a foot down when lifting it would be unsafe, and "
                "switches the torques off when the robot falls. When the run had part_health, it "
                "also keeps the mounted part below its stress limit, as tested. The base's pose and velocity "
                "have to come from your own state estimator. Not tested on a real robot."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "robot": _ROBOT_ARG,
                    "mujoco_check": {
                        "type": "boolean",
                        "default": False,
                        "title": "Also drive the robot with the C code in MuJoCo",
                        "description": (
                            "Repeats the run with the C controller and MuJoCo's floor and "
                            "integrator. Needs pip install 'formamech[sim-mujoco]'."
                        ),
                    },
                    "package_name": {
                        "type": "string",
                        "pattern": r"^[a-z][a-z0-9_]{1,62}$",
                        "description": "Default: the robot's name with _walk or _stand.",
                    },
                    "output_dir": {
                        "type": "string",
                        "description": "Default: exports/controller.",
                    },
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=(
                "export",
                "c99",
                "embedded",
                "controller",
                "humanoid",
                "robotics",
                "codegen",
                "ros2",
            ),
        ),
        _controller,
    )


__all__ = (
    "PART_STIFFNESS_FILE",
    "load_part_compliance",
    "register_robot_export_capabilities",
)
