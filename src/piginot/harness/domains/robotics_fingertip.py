"""Your own soft fingertip on the robot: measured with contact FEM, used by the grasp check.

``robotics.fingertip_pad`` takes the part meshed on the Geometry page as the robot's fingertip:
the faces the design brief holds are bonded to the finger, the face it loads touches the object,
and the brief's material is its rubber. A rigid ball of the object's radius is pressed into it at
three squeezes and dragged until half the contact slips. The law is saved beside the robot
(``robots/<name>.fingertip.json``); ``robotics.robot_grasp_check`` reads it with
``own_fingertip``.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Mapping
from typing import Any

from piginot.harness.contracts import CapabilityDomain, CapabilitySpec, CostClass
from piginot.harness.domains.robotics_exports import (
    _WORKSPACE_ARG,
    _faces_and_material,
    _mesh_and_sha,
    _workspace,
)
from piginot.harness.domains.robotics_robots import (
    _ROBOT_ARG,
    _finish,
    _load_model,
    fingertip_file_for,
)
from piginot.harness.registry import CapabilityRegistry
from piginot.harness.session import HarnessContext

# Leaves room in a call's wall time for the load step under way and the report.
_TIME_SHARE = 0.85


def register_fingertip_capability(reg: CapabilityRegistry) -> None:
    """Register the fingertip measurement."""

    def _fingertip(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        from piginot.contracts.canonical import canonical_json_bytes
        from piginot.robotics.fingertip import (
            FEM_SOLVES,
            FingertipRefusedError,
            measure_fingertip,
        )

        started = time.perf_counter()
        saved, path = _load_model(ctx, args)
        ws = _workspace(ctx, args)
        mesh, mesh_sha = _mesh_and_sha(ctx, ws)
        if str(getattr(mesh.unit, "value", mesh.unit)).lower() != "mm":
            raise ValueError("the part mesh must be in millimetres")
        loaded, held, contact, youngs, poisson = _faces_and_material(args, ws)
        given = [k for k in ("youngs_modulus_mpa", "poisson_ratio") if k in args]
        ctx.require_fem_solves(FEM_SOLVES)
        try:
            doc = measure_fingertip(
                mesh,
                contact_faces=tuple(contact),
                bonded_faces=tuple(held),
                youngs_modulus_mpa=youngs,
                poisson_ratio=poisson,
                friction_mu=float(args.get("friction_mu", 0.6)),
                object_radius_mm=float(args.get("object_radius_mm", 30.0)),
                squeeze_force_n=float(args.get("squeeze_force_n", 20.0)),
                deadline=started
                + _TIME_SHARE * float(ctx.harness.budget.max_call_wall_time_s),
            )
        except FingertipRefusedError as exc:
            ctx.consume_fem_solves(exc.fem_solves)
            raise
        ctx.consume_fem_solves(int(doc["fem"]["fem_solves"]))
        doc["robot"] = saved.name
        doc["model_sha256"] = saved.model_sha256
        doc["mesh_sha256"] = mesh_sha
        doc["workspace_dir"] = ctx.relative_path(ws.root)
        doc["brief_sha256"] = None if loaded is None else loaded[0].brief_sha256
        doc["material"]["source"] = (
            "design brief"
            if not given
            else "arguments"
            if len(given) == 2
            else "arguments and design brief"
        )
        rel = fingertip_file_for(ctx.relative_path(path))
        doc["fingertip_file"] = rel
        doc.pop("receipt_sha256", None)
        doc["receipt_sha256"] = hashlib.sha256(canonical_json_bytes(doc)).hexdigest()
        out = ctx.resolve_path(rel)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(canonical_json_bytes(doc))
        ctx.record_artifact(out)
        return _finish(ctx, doc, path, saved, saved.model_sha256, [])

    reg.register(
        CapabilitySpec(
            name="robotics.fingertip_pad",
            domain=CapabilityDomain.ROBOTICS,
            summary="Put your own soft fingertip on the robot: how much does it hold before it slips?",
            description=(
                "Takes the part meshed on the Geometry page as the fingertip of the robot "
                "imported with robotics.import_robot, flat or domed: the faces the design brief "
                "holds are bonded to the finger, the face it loads touches the object, and the "
                "brief gives the rubber's stiffness. The finite-strain contact FEM presses a "
                "rigid ball of the object's radius into it at a quarter, half and all of "
                "squeeze_force_n and drags it sideways until half the contact slips (3 solves "
                "of many steps, about a minute for a mesh of 2000 nodes; it says so early when a "
                "mesh is too fine for the time one call has). Returns per squeeze the "
                "depth, the contact patch, the slip force and the twist the pad holds. The law "
                "is saved beside the robot (robots/<name>.fingertip.json); "
                "robotics.robot_grasp_check uses it with own_fingertip, without more solves, "
                "for objects of this radius and friction. Refuses a mesh too coarse to show "
                "where the contact slips, and a pad too soft for the squeeze."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "robot": _ROBOT_ARG,
                    "object_radius_mm": {
                        "type": "number",
                        "minimum": 1.0,
                        "maximum": 2000.0,
                        "default": 30.0,
                        "title": "Radius of the object (mm)",
                        "description": (
                            "Curvature of the object where the finger touches it. Take a large "
                            "radius for a flat side."
                        ),
                    },
                    "squeeze_force_n": {
                        "type": "number",
                        "minimum": 0.05,
                        "maximum": 10000.0,
                        "default": 20.0,
                        "title": "Largest squeeze per finger (N)",
                        "description": (
                            "The fingertip is measured at a quarter, half and all of it; the "
                            "grasp check works in between."
                        ),
                    },
                    "friction_mu": {
                        "type": "number",
                        "minimum": 0.05,
                        "maximum": 2.0,
                        "default": 0.6,
                        "title": "Friction between fingertip and object",
                    },
                    "interface_faces": {
                        "type": "array",
                        "items": {"type": "string"},
                        "maxItems": 64,
                        "title": "Faces that touch the object",
                        "description": "Default: the faces the design brief loads.",
                    },
                    "held_faces": {
                        "type": "array",
                        "items": {"type": "string"},
                        "maxItems": 64,
                        "title": "Faces bonded to the finger",
                        "description": "Default: the faces the design brief holds.",
                    },
                    "youngs_modulus_mpa": {
                        "type": "number",
                        "minimum": 0.01,
                        "maximum": 10000.0,
                        "title": "Young's modulus of the fingertip (MPa)",
                        "description": "Default: the design brief's material.",
                    },
                    "poisson_ratio": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 0.49,
                        "title": "Poisson's ratio of the fingertip",
                        "description": "Default: the design brief's material.",
                    },
                    "workspace_dir": _WORKSPACE_ARG,
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.SOLVER_ORACLE,
            default_fem_solves=3,
            tags=(
                "robotics",
                "grasp",
                "tactile",
                "fingertip",
                "contact",
                "fem",
                "elastomer",
            ),
        ),
        _fingertip,
    )


__all__ = ("register_fingertip_capability",)
