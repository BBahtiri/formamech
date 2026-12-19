"""Contact with a person: an ISO 10218-2 force and pressure pre-check, and a pad that passes.

* ``robotics.robot_effective_mass`` gives the robot's effective mass at the tool along a
  direction, at a pose, from the robot imported with ``robotics.import_robot``.
* ``robotics.contact_pressure_check`` presses the contact face of the project's part, rigid with
  its edge radius and any pad, into each body region's soft layer (contact FEM) and compares the
  force and pressure of a collision at the given speed, and of clamping at the given force, with
  the limits the user gives per body region, zone by zone of the face. Saved as
  ``robots/contact_pressure_check.json``.
* ``robotics.contact_pad_redesign`` tries the least change that passes where the check failed:
  rounder edges, then a compliant pad, written as STEP.

All of it is a numerical pre-check. The limits come from the user, with their source; FormaMech
ships none.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Mapping
from typing import Any

from piginot.harness.contracts import CapabilityDomain, CapabilitySpec, CostClass
from piginot.harness.domains.robotics_exports import _mesh_and_sha, _workspace
from piginot.harness.domains.robotics_robots import (
    _JOINTS,
    _ROBOT_ARG,
    _TOOL_LINK,
    _VEC3,
    ROBOTS_DIR,
    _load_model,
)
from piginot.harness.registry import CapabilityRegistry
from piginot.harness.session import HarnessContext

CONTACT_CHECK_FILE = f"{ROBOTS_DIR}/contact_pressure_check.json"
PAD_DESIGN_FILE = f"{ROBOTS_DIR}/contact_pad_design.json"
_TIME_SHARE = 0.7
PAD_STEP_FILE = f"{ROBOTS_DIR}/contact_pad.step"
_REGION_REQUIRED = (
    "name",
    "max_force_n",
    "max_pressure_n_per_cm2",
    "effective_mass_kg",
    "spring_constant_n_per_mm",
    "layer_youngs_modulus_mpa",
    "layer_thickness_mm",
    "source",
)
_REGION = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "minLength": 1, "maxLength": 64},
        "max_force_n": {
            "type": "number",
            "exclusiveMinimum": 0.0,
            "description": "Quasi-static force limit of the region, N.",
        },
        "max_pressure_n_per_cm2": {
            "type": "number",
            "exclusiveMinimum": 0.0,
            "description": "Quasi-static pressure limit of the region, N/cm².",
        },
        "transient_factor": {
            "type": "number",
            "minimum": 1.0,
            "default": 1.0,
            "description": "How far the transient limits lie above the quasi-static ones.",
        },
        "effective_mass_kg": {
            "type": "number",
            "exclusiveMinimum": 0.0,
            "description": "Effective mass of the body region, kg.",
        },
        "spring_constant_n_per_mm": {
            "type": "number",
            "exclusiveMinimum": 0.0,
            "description": "Spring constant of the body region, N/mm.",
        },
        "layer_youngs_modulus_mpa": {
            "type": "number",
            "exclusiveMinimum": 0.0,
            "description": (
                "Young's modulus of the region's soft layer (the measuring device's layer or "
                "the tissue over bone), MPa."
            ),
        },
        "layer_thickness_mm": {
            "type": "number",
            "exclusiveMinimum": 0.0,
            "maximum": 100.0,
            "description": "Thickness of that layer, mm.",
        },
        "layer_poisson_ratio": {
            "type": "number",
            "minimum": 0.0,
            "maximum": 0.49,
            "default": 0.45,
        },
        "source": {
            "type": "string",
            "minLength": 1,
            "maxLength": 300,
            "description": "Where these values come from (standard, table, your risk assessment).",
        },
    },
    "required": list(_REGION_REQUIRED),
    "additionalProperties": False,
}
_REGIONS = {
    "type": "array",
    "items": _REGION,
    "minItems": 1,
    "maxItems": 8,
    "description": (
        "The body regions the tool may touch, each with its limits and their source. FormaMech "
        "ships no limits: take them from your risk assessment and the standard you work to."
    ),
}
_PAD = {
    "type": "object",
    "properties": {
        "youngs_modulus_mpa": {"type": "number", "exclusiveMinimum": 0.0},
        "thickness_mm": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 100.0},
        "poisson_ratio": {
            "type": "number",
            "minimum": 0.0,
            "maximum": 0.49,
            "default": 0.45,
        },
    },
    "required": ["youngs_modulus_mpa", "thickness_mm"],
    "additionalProperties": False,
    "description": "A compliant pad the tool already has over its contact face.",
}
_COLLISION_PROPS: dict[str, Any] = {
    "body_regions": _REGIONS,
    "speed_mm_s": {
        "type": "number",
        "exclusiveMinimum": 0.0,
        "maximum": 5000.0,
        "description": "Relative speed at contact, mm/s.",
    },
    "robot_effective_mass_kg": {
        "type": "number",
        "exclusiveMinimum": 0.0,
        "description": (
            "Effective mass of the robot at the contact point, kg. Default: from the imported "
            "robot at joint_positions along contact_direction."
        ),
    },
    "robot": _ROBOT_ARG,
    "joint_positions": _JOINTS,
    "contact_direction": {
        **_VEC3,
        "description": "Direction the tool moves at contact, robot base frame. Default: down.",
    },
    "tool_link": _TOOL_LINK,
    "payload_kg": {"type": "number", "minimum": 0.0, "default": 0.0},
    "clamp_force_n": {
        "type": "number",
        "exclusiveMinimum": 0.0,
        "description": "Force the robot can clamp with (quasi-static case), N. Optional.",
    },
}


def _regions(args: Mapping[str, Any]) -> list[Any]:
    from piginot.robotics.contact_pressure import BodyRegionLimit

    raw = args.get("body_regions")
    if not isinstance(raw, list) or not raw:
        raise ValueError(
            "give body_regions: each body region the tool may touch, with its force and "
            "pressure limits, its effective mass and spring constant, and their source"
        )
    out = []
    for item in raw:
        if not isinstance(item, Mapping):
            raise ValueError("each body region must be an object")
        out.append(BodyRegionLimit.from_mapping(item))
    names = [r.name for r in out]
    if len(set(names)) != len(names):
        raise ValueError("body region names must be unique")
    return out


def _collision(
    ctx: HarnessContext, args: Mapping[str, Any]
) -> tuple[Any, dict[str, Any]]:
    """The collision and where the robot's effective mass came from."""
    from piginot.robotics.contact_pressure import Collision

    speed = args.get("speed_mm_s")
    if speed is None:
        raise ValueError("give speed_mm_s, the relative speed at contact")
    clamp = args.get("clamp_force_n")
    given = args.get("robot_effective_mass_kg")
    if given is not None:
        mass = float(given)
        origin: dict[str, Any] = {"from": "given", "effective_mass_kg": mass}
    else:
        from piginot.robotics.robot_runs import effective_mass_report

        try:
            model, path = _load_model(ctx, args)
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"{exc}. Or give robot_effective_mass_kg directly."
            ) from exc
        report = effective_mass_report(
            model,
            joint_positions=args.get("joint_positions"),
            direction=tuple(args.get("contact_direction", (0.0, 0.0, -1.0))),
            tool_link=args.get("tool_link"),
            payload_kg=float(args.get("payload_kg", 0.0)),
        )
        mass = float(report["effective_mass_kg"])
        origin = {"from": "robot", "robot_file": ctx.relative_path(path), **report}
    collision = Collision(
        robot_mass_kg=mass,
        speed_mm_s=float(speed),
        clamp_force_n=None if clamp is None else float(clamp),
    )
    return collision, origin


def _pad(raw: Any) -> Any:
    from piginot.robotics.contact_pressure import Pad

    if raw is None:
        return None
    if (
        not isinstance(raw, Mapping)
        or "youngs_modulus_mpa" not in raw
        or "thickness_mm" not in raw
    ):
        raise ValueError("pad needs youngs_modulus_mpa and thickness_mm")
    return Pad(
        youngs_modulus_mpa=float(raw["youngs_modulus_mpa"]),
        thickness_mm=float(raw["thickness_mm"]),
        poisson_ratio=float(raw.get("poisson_ratio", 0.45)),
    )


def _contact_face(args: Mapping[str, Any], brief: Any) -> str:
    contact = args.get("contact_face")
    if contact is not None:
        return str(contact)
    loaded = (
        [] if brief is None else [f.face_tag for f in brief.faces if f.role == "loaded"]
    )
    if len(loaded) != 1:
        raise ValueError(
            "say which face touches the person: give contact_face"
            + (f" (the design brief loads {', '.join(loaded)})" if loaded else "")
        )
    return str(loaded[0])


def _finish(ctx: HarnessContext, doc: dict[str, Any], rel_path: str) -> dict[str, Any]:
    from piginot.contracts.canonical import canonical_json_bytes

    doc["receipt_sha256"] = hashlib.sha256(canonical_json_bytes(doc)).hexdigest()
    out = ctx.resolve_path(rel_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(canonical_json_bytes(doc))
    files = [ctx.record_artifact(out)]
    ctx.set_receipt(str(doc["receipt_sha256"]))
    return {**doc, "files": files + list(doc.get("files", []))}


def _deadline(ctx: HarnessContext, started: float) -> float:
    """When to stop starting work: a share of the per-call time ceiling, leaving room for
    the load step under way and the report."""
    return started + _TIME_SHARE * float(ctx.harness.budget.max_call_wall_time_s)


def _region_count(args: Mapping[str, Any]) -> int:
    raw = args.get("body_regions")
    return len(raw) if isinstance(raw, list) and raw else 1


def _estimate_check(_ctx: Any, args: Mapping[str, Any]) -> int:
    """One solve per region, and up to two deeper ones when the force of interest lies beyond."""
    return 3 * _region_count(args)


def _estimate_redesign(ctx: Any, args: Mapping[str, Any]) -> int:
    regions = 1
    path = ctx.resolve_path(CONTACT_CHECK_FILE)
    if path.is_file():
        try:
            regions = len(json.loads(path.read_text(encoding="utf-8"))["body_regions"])
        except (ValueError, KeyError):
            regions = 1
    return 2 * int(args.get("max_candidates", 8)) * max(regions, 1)


def register_contact_safety_capabilities(reg: CapabilityRegistry) -> None:
    def _mass(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        from piginot.contracts.canonical import canonical_json_bytes
        from piginot.robotics.robot_runs import effective_mass_report

        model, path = _load_model(ctx, args)
        doc = effective_mass_report(
            model,
            joint_positions=args.get("joint_positions"),
            direction=tuple(args.get("contact_direction", (0.0, 0.0, -1.0))),
            tool_link=args.get("tool_link"),
            payload_kg=float(args.get("payload_kg", 0.0)),
        )
        doc["schema"] = "formamech.robot-effective-mass-v1"
        doc["robot_file"] = ctx.relative_path(path)
        doc["scope"] = (
            "Rigid-body model with every joint free: brakes, gear friction and controller "
            "stiffness are not counted, so the mass a person feels can differ. Measure it on "
            "the robot."
        )
        doc["receipt_sha256"] = hashlib.sha256(canonical_json_bytes(doc)).hexdigest()
        ctx.set_receipt(doc["receipt_sha256"])
        return doc

    reg.register(
        CapabilitySpec(
            name="robotics.robot_effective_mass",
            domain=CapabilityDomain.SURROGATE,
            summary="The mass a person would feel if the robot's tool hit them, at a pose.",
            description=(
                "From the robot imported with robotics.import_robot, with any mounted part: the "
                "effective mass 1/(u^T J M^-1 J^T u) at the tool along a direction, at the given "
                "joint positions, with an optional payload. The input to the transient contact "
                "case of robotics.contact_pressure_check."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "robot": _ROBOT_ARG,
                    "joint_positions": _JOINTS,
                    "contact_direction": _COLLISION_PROPS["contact_direction"],
                    "tool_link": _TOOL_LINK,
                    "payload_kg": {"type": "number", "minimum": 0.0, "default": 0.0},
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("robotics", "safety", "dynamics", "collaborative"),
        ),
        _mass,
    )

    def _check(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        from piginot.robotics.contact_pressure import (
            CONTACT_CHECK_SCHEMA,
            REMAINING_MEASUREMENTS,
            SCOPE,
            ToolFace,
            check_contact,
            face_frame,
        )
        from piginot.ui.workbench_3d.brief_3d import load_design_brief

        started = time.perf_counter()
        regions = _regions(args)
        collision, mass_origin = _collision(ctx, args)
        pad = _pad(args.get("pad"))
        ws = _workspace(ctx, args)
        mesh, mesh_sha = _mesh_and_sha(ctx, ws)
        if str(getattr(mesh.unit, "value", mesh.unit)).lower() != "mm":
            raise ValueError("the part mesh must be in millimetres")
        loaded = load_design_brief(ws)
        brief = loaded[0] if loaded is not None else None
        frame = face_frame(mesh, _contact_face(args, brief))
        axes = ("xyz"[frame.in_plane[0]], "xyz"[frame.in_plane[1]])
        tool = ToolFace(
            width_mm=frame.upper_mm[0] - frame.lower_mm[0],
            length_mm=frame.upper_mm[1] - frame.lower_mm[1],
            edge_radius_mm=float(args.get("edge_radius_mm", 0.5)),
            axes=axes,
        )
        ctx.require_fem_solves(len(regions))
        result = check_contact(
            tool,
            regions,
            collision,
            pad=pad,
            depth_fraction=float(args.get("depth_fraction", 0.15)),
            before_solve=lambda: ctx.consume_fem_solves(1),
            deadline=_deadline(ctx, started),
        )
        doc: dict[str, Any] = {
            "schema": CONTACT_CHECK_SCHEMA,
            **result,
            "face": {
                "tag": frame.tag,
                "normal": f"{'+' if frame.sign > 0 else '-'}{'xyz'[frame.normal_axis]}",
                "in_plane_axes": list(axes),
                "size_mm": [tool.width_mm, tool.length_mm],
            },
            "body_regions": [r.document() for r in regions],
            "collision": {**collision.document(), "robot_mass_from": mass_origin},
            "mesh_sha256": mesh_sha,
            "workspace_dir": ctx.relative_path(ws.root),
            "brief_sha256": loaded[0].brief_sha256 if loaded is not None else None,
            "claim_level": "numerical",
            "scope": SCOPE,
            "remaining_measurements": list(REMAINING_MEASUREMENTS),
        }
        return _finish(ctx, doc, CONTACT_CHECK_FILE)

    reg.register(
        CapabilitySpec(
            name="robotics.contact_pressure_check",
            domain=CapabilityDomain.SURROGATE,
            summary=(
                "Pre-check the force and pressure your tool would put on a person "
                "(ISO 10218-2, power and force limiting)."
            ),
            description=(
                "Takes the contact face of the part from the Geometry page (a flat face aligned "
                "with the part's axes, the design brief's loaded face unless named), rigid with "
                "the radius of its edges and any pad, and presses it into each body region's "
                "soft layer with 3D contact FEM, as a measuring device would. Per body region "
                "and zone of the face (the face, each pair of edges, the corners): the peak "
                "force and pressure of a collision at speed_mm_s (two-body model, the robot's "
                "effective mass given or from the imported robot), the pressure when clamping "
                "at clamp_force_n, each against the limits you give with their source, and the "
                "highest speed that stays within them. Says where the face fails and which "
                "physical measurements remain. Numerical pre-check only: it does not show that "
                "a cell meets ISO 10218-2. A body region the call has no time left for is "
                "listed as unsolved with out_of_time: check it on its own. Saved as "
                "robots/contact_pressure_check.json for robotics.contact_pad_redesign."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "workspace_dir": {
                        "type": "string",
                        "description": "3D workspace of the part. Default: the one used last.",
                    },
                    "contact_face": {
                        "type": "string",
                        "description": (
                            "Face tag that touches the person. Default: the design brief's one "
                            "loaded face."
                        ),
                    },
                    "edge_radius_mm": {
                        "type": "number",
                        "minimum": 0.2,
                        "default": 0.5,
                        "description": (
                            "Radius of the contact face's edges, mm; 0.5 for an edge that is "
                            "only broken."
                        ),
                    },
                    "pad": _PAD,
                    **_COLLISION_PROPS,
                    "depth_fraction": {
                        "type": "number",
                        "minimum": 0.05,
                        "maximum": 0.5,
                        "default": 0.15,
                        "description": (
                            "First press depth, as a fraction of the layer (and pad) thickness."
                        ),
                    },
                },
                "required": ["body_regions", "speed_mm_s"],
                "additionalProperties": False,
            },
            cost_class=CostClass.SOLVER_ORACLE,
            default_fem_solves=3,
            fem_solve_estimate=_estimate_check,
            tags=("robotics", "safety", "contact", "fem", "iso-10218", "collaborative"),
        ),
        _check,
    )

    def _redesign(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        from piginot.robotics.contact_pressure import (
            EDGE_RADII_MM,
            PAD_DESIGN_SCHEMA,
            PAD_MODULI_MPA,
            PAD_THICKNESSES_MM,
            REMAINING_MEASUREMENTS,
            SCOPE,
            BodyRegionLimit,
            Collision,
            ToolFace,
            redesign,
            write_pad_step,
        )

        started = time.perf_counter()
        path = ctx.resolve_path(CONTACT_CHECK_FILE)
        if not path.is_file():
            raise FileNotFoundError(
                "no contact pressure check in this project yet: run "
                "robotics.contact_pressure_check first"
            )
        check = json.loads(path.read_text(encoding="utf-8"))
        ws = _workspace(ctx, {"workspace_dir": check["workspace_dir"]})
        _, mesh_sha = _mesh_and_sha(ctx, ws)
        if str(check.get("mesh_sha256", "")) != mesh_sha:
            raise ValueError(
                "the saved contact check was run on another mesh of the part; run "
                "robotics.contact_pressure_check again on the current mesh"
            )
        if check["tool"].get("pad") is not None:
            raise ValueError(
                "the saved check is of a tool that already has a pad; run the check without "
                "the pad to search a design, or change the pad and check it again"
            )
        regions = [BodyRegionLimit.from_mapping(r) for r in check["body_regions"]]
        col = check["collision"]
        collision = Collision(
            robot_mass_kg=float(col["robot_effective_mass_kg"]),
            speed_mm_s=float(args.get("speed_mm_s", col["speed_mm_s"])),
            clamp_force_n=col.get("clamp_force_n"),
        )
        t = check["tool"]
        tool = ToolFace(
            width_mm=float(t["size_mm"][0]),
            length_mm=float(t["size_mm"][1]),
            edge_radius_mm=float(t["edge_radius_mm"]),
            axes=(str(t["axes"][0]), str(t["axes"][1])),
        )
        severity = {r.name: 0.0 for r in regions}
        for row in check["rows"]:
            tr = row["transient"]
            ratio = max(
                tr["peak_force_n"] / tr["force_limit_n"],
                tr["peak_pressure_n_per_cm2"] / tr["pressure_limit_n_per_cm2"],
            )
            if "quasi_static" in row:
                q = row["quasi_static"]
                ratio = max(
                    ratio,
                    q["force_n"] / q["force_limit_n"],
                    q["peak_pressure_n_per_cm2"] / q["pressure_limit_n_per_cm2"],
                )
            severity[row["region"]] = max(severity.get(row["region"], 0.0), ratio)
        for u in check.get("unsolved", []):
            severity[u["region"]] = float("inf")
        order = sorted(severity, key=lambda n: -severity[n])
        depth_fraction = float(args.get("depth_fraction", 0.15))
        previous: list[Mapping[str, Any]] = []
        continued = False
        earlier_path = ctx.resolve_path(PAD_DESIGN_FILE)
        if earlier_path.is_file() and not bool(args.get("start_over", False)):
            earlier = json.loads(earlier_path.read_text(encoding="utf-8"))
            # Go on from a run of the same check, speed and depth that ran out of time.
            if (
                earlier.get("check_receipt_sha256") == check.get("receipt_sha256")
                and earlier.get("speed_mm_s") == collision.speed_mm_s
                and earlier.get("depth_fraction") == depth_fraction
                and earlier.get("out_of_time")
            ):
                previous = list(earlier.get("candidates_tried", []))
                continued = True
        ctx.require_fem_solves(1)
        result = redesign(
            tool,
            regions,
            collision,
            region_order=order,
            edge_radii_mm=tuple(args.get("edge_radii_mm", EDGE_RADII_MM)),
            moduli_mpa=tuple(args.get("moduli_mpa", PAD_MODULI_MPA)),
            thicknesses_mm=tuple(args.get("thicknesses_mm", PAD_THICKNESSES_MM)),
            max_candidates=int(args.get("max_candidates", 8)),
            depth_fraction=depth_fraction,
            before_solve=lambda: ctx.consume_fem_solves(1),
            deadline=_deadline(ctx, started),
            previous=previous,
        )
        files: list[str] = []
        design = result["design"]
        if design is not None and design["pad"] is not None:
            thick = float(design["pad"]["thickness_mm"])
            # The pad's outer edges follow the tool's edge radius plus its own thickness.
            pad_r = min(
                float(design["edge_radius_mm"]) + thick,
                thick,
                0.25 * min(tool.width_mm, tool.length_mm),
            )
            step = write_pad_step(
                ctx.resolve_path(PAD_STEP_FILE),
                tool.width_mm,
                tool.length_mm,
                thick,
                pad_r,
            )
            step["edge_radius_mm"] = pad_r
            if step.get("written"):
                files.append(ctx.record_artifact(ctx.resolve_path(PAD_STEP_FILE)))
                step["path"] = PAD_STEP_FILE
            result["step"] = step
        doc: dict[str, Any] = {
            "schema": PAD_DESIGN_SCHEMA,
            **result,
            "change": (
                None
                if design is None
                else "pad"
                if design["pad"] is not None
                else "edge_radius"
            ),
            "check_receipt_sha256": check.get("receipt_sha256"),
            "face": check["face"],
            "tool": check["tool"],
            "speed_mm_s": collision.speed_mm_s,
            "depth_fraction": depth_fraction,
            "continued_from_earlier_run": continued,
            "claim_level": "numerical",
            "scope": SCOPE
            + " A pad is modelled as a layer of its thickness between the tool and the body; "
            "run the check again on the tool with the change made before you measure.",
            "remaining_measurements": list(REMAINING_MEASUREMENTS),
            "files": files,
        }
        return _finish(ctx, doc, PAD_DESIGN_FILE)

    reg.register(
        CapabilitySpec(
            name="robotics.contact_pad_redesign",
            domain=CapabilityDomain.SURROGATE,
            summary=(
                "Find the least change to the tool face that passes the contact check: rounder "
                "edges or a pad, as STEP."
            ),
            description=(
                "Reads robots/contact_pressure_check.json and tries changes to the contact face, "
                "least change first: rounder edges (edge_radii_mm), then a compliant pad over "
                "the face, thin and stiff first, softer (moduli_mpa), then thicker "
                "(thicknesses_mm). Each change is solved on the body region that failed worst "
                "first, and only a change that passes there is tried on the others. The first "
                "that passes everywhere is the design; a pad is written as "
                "robots/contact_pad.step (needs formamech[cad-occ]). A call stops starting new "
                "changes when its time runs short and says out_of_time; run it again and it "
                "goes on from the changes already tried (start_over to try them all again). "
                "Numerical pre-check."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "edge_radii_mm": {
                        "type": "array",
                        "items": {"type": "number", "exclusiveMinimum": 0.0},
                        "maxItems": 8,
                        "description": "Edge radii to try, mm. Default: 1, 2, 3, 5.",
                    },
                    "moduli_mpa": {
                        "type": "array",
                        "items": {"type": "number", "exclusiveMinimum": 0.0},
                        "maxItems": 8,
                        "description": "Pad moduli to try, MPa. Default: 5, 2, 1.",
                    },
                    "thicknesses_mm": {
                        "type": "array",
                        "items": {
                            "type": "number",
                            "exclusiveMinimum": 0.0,
                            "maximum": 100.0,
                        },
                        "maxItems": 8,
                        "description": "Pad thicknesses to try, mm. Default: 3, 5, 8.",
                    },
                    "max_candidates": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 16,
                        "default": 8,
                    },
                    "start_over": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "Try every change again instead of going on from an earlier run "
                            "of the same check that ran out of time."
                        ),
                    },
                    "speed_mm_s": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "maximum": 5000.0,
                        "description": "Default: the speed of the check.",
                    },
                    "depth_fraction": {
                        "type": "number",
                        "minimum": 0.05,
                        "maximum": 0.5,
                        "default": 0.15,
                    },
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.SOLVER_ORACLE,
            default_fem_solves=16,
            fem_solve_estimate=_estimate_redesign,
            tags=(
                "robotics",
                "safety",
                "contact",
                "fem",
                "design",
                "step",
                "collaborative",
            ),
        ),
        _redesign,
    )


__all__ = ("register_contact_safety_capabilities",)
