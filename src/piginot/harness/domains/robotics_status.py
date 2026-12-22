"""The robot card for an agent: what is done, missing or out of date, and what to do next."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from piginot.harness.contracts import CapabilityDomain, CapabilitySpec, CostClass
from piginot.harness.domains.robotics_robots import _ROBOT_ARG
from piginot.harness.registry import CapabilityRegistry
from piginot.harness.session import HarnessContext


def register_robot_status_capability(reg: CapabilityRegistry) -> None:
    def _status(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        doc = ctx.harness.robot_status(args.get("robot"))
        if args.get("make_current") and doc["robot"] is not None:
            ctx.state_kv["last_robot"] = doc["robot"]["file"]
        return doc

    reg.register(
        CapabilitySpec(
            name="robotics.robot_status",
            domain=CapabilityDomain.ROBOTICS,
            summary="Where does your robot stand: what is done, out of date or missing, and what next?",
            description=(
                "Start here when you work on a robot. Lists the steps from the robot file to "
                "hardware (your part mounted, real joint friction, pose, motion, grasp, standing, "
                "walking, motor heat, contact with a person, exports) with a state each: done "
                "(run on the robot as it is now, with its answer), check (run, and the answer was "
                "no), out_of_date (the robot or a file the step read has changed since) or to_do, "
                "with the files a step still misses and the capabilities that make them. "
                "next_steps names what to run next and why. It reads the session ledger and the "
                "files of the project and computes nothing, so it says what was run, not that the "
                "answers are right."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "robot": _ROBOT_ARG,
                    "make_current": {
                        "type": "boolean",
                        "default": False,
                        "description": (
                            "Make this the robot that every step works on when its robot "
                            "argument is left out."
                        ),
                    },
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("robotics", "status", "plan", "next-steps", "robot-import"),
        ),
        _status,
    )


__all__ = ("register_robot_status_capability",)
