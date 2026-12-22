"""Did a logged contact slip or jam? The next step after ``robotics.import_wrench_trace``.

``robotics.contact_log_check`` reads a contact-force log from a simulator or a robot test, judges
slip against the friction (or against the robot's own fingertip from ``robotics.fingertip_pad``)
and, when the log has the tool's position and command, finds where the tool jammed.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import Any

from piginot.harness.contracts import CapabilityDomain, CapabilitySpec, CostClass
from piginot.harness.domains.robotics_robots import (
    _ROBOT_ARG,
    _load_model,
    _saved_fingertip,
)
from piginot.harness.registry import CapabilityRegistry
from piginot.harness.session import HarnessContext

_SETTINGS = (
    "normal_axis",
    "contact_force_n",
    "min_slip_s",
    "stall_speed_mm_s",
    "stall_window_s",
    "jam_behind_mm",
    "safety_factor",
    "tare_s",
)


def register_contact_log_capability(reg: CapabilityRegistry) -> None:
    """Register the slip and jam check of a contact log."""

    def _check(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        from piginot.contracts.canonical import canonical_json_bytes
        from piginot.robotics.bridges import import_simulator_wrench_trace
        from piginot.robotics.contact_log import ContactLogSettings, check_contact_log
        from piginot.robotics.fingertip import FingertipLaw

        own = None
        robot: dict[str, Any] = {"robot": None, "robot_file": None}
        # A log can be checked in a project without a robot; with one, it is that robot's.
        last = ctx.state_kv.get("last_robot")
        if (
            args.get("own_fingertip")
            or args.get("robot")
            or (last and ctx.resolve_path(str(last)).is_file())
        ):
            saved, path = _load_model(ctx, args)
            robot = {"robot": saved.name, "robot_file": ctx.relative_path(path)}
            if args.get("own_fingertip"):
                own = FingertipLaw(_saved_fingertip(ctx, path))
        log = ctx.resolve_path(str(args["input_path"]))
        trace = import_simulator_wrench_trace(
            log,
            length_unit_scale_to_mm=float(args.get("length_unit_scale_to_mm", 1000.0)),
        )
        settings = ContactLogSettings(
            friction_mu=float(
                args.get("friction_mu", 0.6 if own is None else own.friction_mu)
            ),
            **{k: args[k] for k in _SETTINGS if args.get(k) is not None},
        )
        doc = check_contact_log(trace, settings, fingertip=own)
        doc.update(robot)
        doc["slip"]["friction_from"] = (
            "argument"
            if "friction_mu" in args
            else "own_fingertip"
            if own is not None
            else "default"
        )
        if own is not None:
            doc["slip"]["fingertip_receipt_sha256"] = own.document["receipt_sha256"]
        doc["input_path"] = ctx.relative_path(log)
        doc.pop("receipt_sha256", None)
        doc["receipt_sha256"] = hashlib.sha256(canonical_json_bytes(doc)).hexdigest()
        ctx.set_receipt(str(doc["receipt_sha256"]))
        return doc

    reg.register(
        CapabilitySpec(
            name="robotics.contact_log_check",
            domain=CapabilityDomain.ROBOTICS,
            summary="Did the contact in a force log slip, or did the tool jam?",
            description=(
                "Reads the same CSV or JSON log as robotics.import_wrench_trace (t, fx, fy, fz in "
                "newtons), from a robot test or a simulator. Slip: where the sideways force stays "
                "at the friction limit of the pressing force, when, for how long, and how hard "
                "the contact would have to be pressed at least. With own_fingertip the limit is "
                "the one of the robot's own soft fingertip (robotics.fingertip_pad), where half of "
                "the pad slips. It also gives the friction the log shows; far above friction_mu "
                "the force does not come from one such surface (slip_unclear). Jam: with the tool "
                "position (x, y, z) and the commanded one (x_cmd, y_cmd, z_cmd) in the log, where "
                "the loaded tool stands while its command moves on by more than jam_behind_mm. "
                "Without the command it reports where the tool pushed without moving. Physics "
                "checks, not a trained detector; no solver runs."
            ),
            # A dimensionless factor, whatever its name ends in.
            units={"length_unit_scale_to_mm": None},
            input_schema={
                "type": "object",
                "required": ["input_path"],
                "properties": {
                    "input_path": {
                        "type": "string",
                        "title": "Contact log",
                        "description": (
                            "Project path of a CSV or JSON log with the columns t, fx, fy, fz, "
                            "and x, y, z, x_cmd, y_cmd, z_cmd to see a jam."
                        ),
                    },
                    "friction_mu": {
                        "type": "number",
                        "minimum": 0.01,
                        "maximum": 5.0,
                        "title": "Friction between the two surfaces",
                        "description": (
                            "Default: 0.6, or with own_fingertip the friction it was measured "
                            "with."
                        ),
                    },
                    "own_fingertip": {
                        "type": "boolean",
                        "default": False,
                        "title": "Use the fingertip from robotics.fingertip_pad",
                        "description": (
                            "The log is from a finger with your own soft fingertip: count it as "
                            "slipping once half of that pad slips."
                        ),
                    },
                    "normal_axis": {
                        "type": "string",
                        "enum": ["auto", "x", "y", "z"],
                        "default": "auto",
                        "title": "Axis that presses into the contact",
                        "description": (
                            "In the log's own frame. auto takes the axis with the most force."
                        ),
                    },
                    "tare_s": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 3600.0,
                        "default": 0.0,
                        "title": "Free time at the start (s)",
                        "description": (
                            "With nothing touching for this long at the start, its mean force is "
                            "taken as the sensor's zero."
                        ),
                    },
                    "contact_force_n": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "maximum": 1.0e6,
                        "title": "Least force that counts as contact (N)",
                        "description": "Default: 10% of the hardest press in the log.",
                    },
                    "min_slip_s": {
                        "type": "number",
                        "minimum": 1.0e-4,
                        "maximum": 10.0,
                        "default": 0.02,
                        "title": "Shortest slip that counts (s)",
                    },
                    "stall_speed_mm_s": {
                        "type": "number",
                        "minimum": 1.0e-3,
                        "maximum": 1000.0,
                        "default": 1.0,
                        "title": "Slower than this is standing still (mm/s)",
                    },
                    "stall_window_s": {
                        "type": "number",
                        "minimum": 1.0e-3,
                        "maximum": 60.0,
                        "default": 0.25,
                        "title": "Shortest jam that counts (s)",
                    },
                    "jam_behind_mm": {
                        "type": "number",
                        "minimum": 1.0e-3,
                        "maximum": 1000.0,
                        "default": 2.0,
                        "title": "A jam leaves the tool this far behind its command (mm)",
                        "description": (
                            "The tolerance of the task: a tool that reaches its end stop is a "
                            "little behind a command that overshoots it."
                        ),
                    },
                    "safety_factor": {
                        "type": "number",
                        "minimum": 1.0,
                        "maximum": 10.0,
                        "default": 1.5,
                        "title": "Safety factor on the suggested press",
                    },
                    "length_unit_scale_to_mm": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "default": 1000.0,
                        "title": "Multiplier from the log's length unit to mm",
                        "description": "1000 for positions in m, 1 for mm.",
                    },
                    "robot": _ROBOT_ARG,
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=(
                "robotics",
                "contact",
                "slip",
                "jam",
                "stall",
                "wrench",
                "friction",
                "log",
                "insertion",
                "mujoco",
                "ros2",
            ),
        ),
        _check,
    )


__all__ = ("register_contact_log_capability",)
