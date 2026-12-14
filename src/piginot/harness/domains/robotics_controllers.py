"""Robot controllers as harness capabilities: MPC, tendon-arm shape control, tactile slip.

Each one runs on a model that already exists in FormaMech, so the result is connected to the rest of
the project instead of being a stand-alone demo:

* ``control.mpc_track`` drives the built-in contact scenarios with a condensed QP-MPC, with the
  rollout safety filter between the controller and the plant when asked.
* ``control.steer_tendon_arm_clik`` steers the Cosserat tendon arm of ``fem.solve_tendon_continuum_3d``
  to a target tip position, optionally around a spherical obstacle.
* ``control.tactile_slip_sweep`` shears the tactile pad of ``fem.solve_sdf_contact_3d`` until the
  contact slips, which is the number a grasp controller needs.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Any

from piginot.harness.contracts import CapabilityDomain, CapabilitySpec, CostClass
from piginot.harness.registry import CapabilityRegistry
from piginot.harness.session import HarnessContext

_VEC2 = {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}
_VEC3 = {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}
_VEC3_POSITIVE = {
    "type": "array",
    "items": {"type": "number", "exclusiveMinimum": 0.0},
    "minItems": 3,
    "maxItems": 3,
}
_VEC3_NONNEG = {
    "type": "array",
    "items": {"type": "number", "minimum": 0.0},
    "minItems": 3,
    "maxItems": 3,
}
_VEC4 = {
    "type": "array",
    "items": {"type": "number", "minimum": 0.0},
    "minItems": 4,
    "maxItems": 4,
}


def register_controller_capabilities(reg: CapabilityRegistry) -> None:
    def _mpc_track(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        from piginot.robotics.mpc_scenarios import simulate_mpc_closed_loop

        scenario = str(args.get("scenario", "block_wall"))
        urange = tuple(float(v) for v in args.get("uncertainty_range", [0.8, 1.2]))
        if len(urange) != 2 or not urange[0] <= urange[1]:
            raise ValueError("uncertainty_range must be [low, high] with low <= high")
        state = [float(v) for v in args.get("state", [0.2, 0.0])]
        low, high = urange
        common: dict[str, Any] = {
            "x0": (state[0], state[1]),
            "true_uncertainty": float(args.get("true_uncertainty", 0.5 * (low + high))),
            "target_position": float(args.get("target_position", 0.8)),
            "steps": int(args.get("steps", 80)),
            "horizon": int(args.get("horizon", 12)),
            "assumed_uncertainty": (
                None
                if args.get("assumed_uncertainty") is None
                else float(args["assumed_uncertainty"])
            ),
            "uncertainty_range": (low, high),
            "seed": int(args.get("seed", 0)),
        }
        filtered = bool(args.get("safety_filter", True))
        out: dict[str, Any] = {
            "closed_loop": simulate_mpc_closed_loop(
                scenario, filtered=filtered, **common
            )
        }
        if filtered and args.get("compare_unfiltered", True):
            bare = simulate_mpc_closed_loop(scenario, filtered=False, **common)
            bare["rollout_margin"] = [None] * len(bare["rollout_margin"])
            out["closed_loop_unfiltered"] = bare
        return out

    reg.register(
        CapabilitySpec(
            name="control.mpc_track",
            domain=CapabilityDomain.SURROGATE,
            summary="Track a target with a real-time MPC on a contact scenario, optionally behind the safety filter.",
            description=(
                "Condensed linearised QP-MPC plans over a horizon with a model that assumes a nominal "
                "mass or friction; the plant has the true value. With safety_filter on, every command "
                "passes through the rollout safety filter before it reaches the plant, and "
                "compare_unfiltered also returns the same run without it. Reports the solve time per "
                "step against the control period."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "scenario": {
                        "type": "string",
                        "enum": ["block_wall", "stick_slip_wall"],
                    },
                    "state": _VEC2,
                    "target_position": {"type": "number"},
                    "true_uncertainty": {"type": "number"},
                    "assumed_uncertainty": {"type": "number"},
                    "uncertainty_range": _VEC2,
                    "horizon": {"type": "integer", "minimum": 2, "maximum": 40},
                    "steps": {"type": "integer", "minimum": 1, "maximum": 400},
                    "safety_filter": {"type": "boolean", "default": True},
                    "compare_unfiltered": {"type": "boolean", "default": True},
                    "seed": {"type": "integer"},
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("robotics", "mpc", "qp", "control", "contact", "safety", "run3"),
        ),
        _mpc_track,
    )

    def _steer_arm(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        from piginot.robotics.clik_runs import steer_tendon_arm

        ctx.consume_fem_solves(1)
        doc = steer_tendon_arm(
            length_mm=float(args.get("length_mm", 180.0)),
            num_disks=int(args.get("num_disks", 4)),
            youngs_modulus_mpa=float(args.get("youngs_modulus_mpa", 58_000.0)),
            poisson_ratio=float(args.get("poisson_ratio", 0.33)),
            outer_radius_mm=float(args.get("outer_radius_mm", 1.1)),
            inner_radius_mm=float(args.get("inner_radius_mm", 0.0)),
            target_tip_mm=args.get("target_tip_mm"),
            reach_tensions_n=args.get("reach_tensions_n"),
            start_tensions_n=args.get("start_tensions_n", (0.5, 0.5, 0.0, 0.0)),
            max_tension_n=float(args.get("max_tension_n", 15.0)),
            iterations=int(args.get("iterations", 10)),
            tolerance_mm=float(args.get("tolerance_mm", 1.0)),
            obstacle_center_mm=args.get("obstacle_center_mm"),
            obstacle_radius_mm=float(args.get("obstacle_radius_mm", 10.0)),
            safety_filter=bool(args.get("safety_filter", True)),
            safety_margin_mm=float(args.get("safety_margin_mm", 0.5)),
            max_clearance_loss_per_step=float(
                args.get("max_clearance_loss_per_step", 0.5)
            ),
        )
        ctx.set_receipt(str(doc["receipt_sha256"]))
        return doc

    reg.register(
        CapabilitySpec(
            name="control.steer_tendon_arm_clik",
            domain=CapabilityDomain.SURROGATE,
            summary="Steer a tendon-driven continuum arm to a target tip position with closed-loop shape control.",
            description=(
                "Shape-space damped least-squares CLIK on the exact finite-rotation Cosserat backbone "
                "(the model of fem.solve_tendon_continuum_3d). Give a target tip position, or leave it "
                "out to aim at the tip of a reachable pose (reach_tensions_n). An optional sphere "
                "obstacle is avoided by the nullspace and, with safety_filter on, held by an adaptive "
                "conformal barrier filter. Returns tip error, tendon tensions and the backbone shape "
                "per iteration. A target the arm cannot reach is reported as not reached."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "length_mm": {"type": "number", "minimum": 10.0},
                    "num_disks": {"type": "integer", "minimum": 3, "maximum": 8},
                    "youngs_modulus_mpa": {"type": "number", "minimum": 1.0},
                    "poisson_ratio": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 0.49,
                    },
                    "outer_radius_mm": {"type": "number", "minimum": 0.1},
                    "inner_radius_mm": {"type": "number", "minimum": 0.0},
                    "target_tip_mm": _VEC3,
                    "reach_tensions_n": _VEC4,
                    "start_tensions_n": _VEC4,
                    "max_tension_n": {"type": "number", "minimum": 1.0},
                    "iterations": {"type": "integer", "minimum": 1, "maximum": 40},
                    "tolerance_mm": {"type": "number", "minimum": 0.01},
                    "obstacle_center_mm": _VEC3,
                    "obstacle_radius_mm": {"type": "number", "minimum": 0.1},
                    "safety_filter": {"type": "boolean", "default": True},
                    "safety_margin_mm": {"type": "number", "minimum": 0.0},
                    "max_clearance_loss_per_step": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "maximum": 1.0,
                        "default": 0.5,
                        "description": "Share of the remaining clearance one update may use up.",
                    },
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.SOLVER_ORACLE,
            default_fem_solves=1,
            tags=(
                "robotics",
                "clik",
                "continuum",
                "tendon",
                "cosserat",
                "obstacle",
                "run3",
            ),
        ),
        _steer_arm,
    )

    def _slip_sweep(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        from piginot.robotics.tactile_sweep import tactile_slip_sweep

        steps = int(args.get("steps", 7))
        ctx.consume_fem_solves(steps)
        doc = tactile_slip_sweep(
            youngs_modulus_mpa=float(args.get("youngs_modulus_mpa", 0.25)),
            poisson_ratio=float(args.get("poisson_ratio", 0.48)),
            friction_mu=float(args.get("friction_mu", 0.65)),
            probe_x_mm=float(args.get("probe_x_mm", 9.0)),
            probe_y_mm=float(args.get("probe_y_mm", 12.0)),
            depth_mm=float(args.get("depth_mm", 0.6)),
            indenter_radius_mm=float(args.get("indenter_radius_mm", 4.0)),
            shear_max_mm=float(args.get("shear_max_mm", 1.2)),
            steps=steps,
        )
        ctx.set_receipt(str(doc["receipt_sha256"]))
        return doc

    reg.register(
        CapabilitySpec(
            name="control.tactile_slip_sweep",
            domain=CapabilityDomain.SURROGATE,
            summary="Find how far a tactile pad can be sheared before the contact starts to slip.",
            description=(
                "Presses a spherical probe into the elastomer pad of fem.solve_sdf_contact_3d and "
                "shears it step by step with the finite-strain contact FEM. Reports the worst "
                "tangential-to-Coulomb-limit ratio per step, the shear at which it first reaches one, "
                "and the per-taxel maps at the largest shear. One FEM solve per step."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "youngs_modulus_mpa": {"type": "number", "minimum": 0.01},
                    "poisson_ratio": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 0.49,
                    },
                    "friction_mu": {"type": "number", "exclusiveMinimum": 0.0},
                    "probe_x_mm": {"type": "number"},
                    "probe_y_mm": {"type": "number"},
                    "depth_mm": {"type": "number", "exclusiveMinimum": 0.0},
                    "indenter_radius_mm": {"type": "number", "exclusiveMinimum": 0.0},
                    "shear_max_mm": {"type": "number", "exclusiveMinimum": 0.0},
                    "steps": {"type": "integer", "minimum": 2, "maximum": 15},
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.SOLVER_ORACLE,
            default_fem_solves=7,
            tags=("robotics", "tactile", "slip", "grasp", "contact", "run3"),
        ),
        _slip_sweep,
    )


def _numbers(value: Any) -> list[float]:
    """Flatten a number or a list of numbers (for the finite check on a result)."""
    if isinstance(value, (int, float)):
        return [float(value)]
    if isinstance(value, (list, tuple)):
        return [float(v) for v in value if isinstance(v, (int, float))]
    return []


_NAME_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"
_MAX_TRACE_POINTS = 400


def register_bridge_capabilities(reg: CapabilityRegistry) -> None:
    """Hand-off to and from other robotics tools: simulator logs in, MuJoCo and ROS 2 out."""

    def _import_trace(
        ctx: HarnessContext, args: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        import numpy as np

        from piginot.robotics.bridges import import_simulator_wrench_trace

        trace = import_simulator_wrench_trace(
            ctx.resolve_path(str(args["input_path"])),
            source_simulator=str(args.get("source_simulator", "mujoco")),
            body_name=str(args.get("body_name", "end_effector")),
            torque_unit_scale_to_n_mm=float(
                args.get("torque_unit_scale_to_n_mm", 1000.0)
            ),
        )
        ctx.set_receipt(trace.trace_sha256)
        count = int(trace.times_s.size)
        keep = np.unique(
            np.linspace(0, count - 1, min(count, _MAX_TRACE_POINTS)).astype(int)
        )
        doc = dict(trace.document())
        doc["times_s"] = [float(v) for v in trace.times_s[keep]]
        doc["force_magnitude_n"] = [
            float(v) for v in np.linalg.norm(trace.forces_n[keep], axis=1)
        ]
        doc["torque_magnitude_n_mm"] = [
            float(v) for v in np.linalg.norm(trace.torques_n_mm[keep], axis=1)
        ]
        doc["points_shown"] = int(keep.size)
        return doc

    reg.register(
        CapabilitySpec(
            name="robotics.import_wrench_trace",
            domain=CapabilityDomain.SURROGATE,
            summary="Bring a contact-wrench log from MuJoCo, Newton or ROS 2 into the project.",
            description=(
                "Reads a CSV or JSON log with columns t, fx, fy, fz and optionally tx, ty, tz, converts "
                "the torques to N mm, hashes the file, and returns the duration and the peak force and "
                "torque with the force and torque magnitudes over time (thinned to 400 points)."
            ),
            input_schema={
                "type": "object",
                "required": ["input_path"],
                "properties": {
                    "input_path": {"type": "string"},
                    "source_simulator": {"type": "string"},
                    "body_name": {"type": "string"},
                    "torque_unit_scale_to_n_mm": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "default": 1000.0,
                        "description": "Multiplier from the log's torque unit to N mm (1000 for N m).",
                    },
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("robotics", "mujoco", "newton", "ros2", "import", "wrench", "run3"),
        ),
        _import_trace,
    )

    def _rollout_newton(
        ctx: HarnessContext, args: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        from importlib.metadata import entry_points

        from piginot.harness.circuit_breaker import BackendUnavailableError
        from piginot.robotics.newton_scenarios import build_push_scenario
        from piginot.robotics.newton_warp_bridge import (
            ROBOTICS_BACKEND_GROUP,
            is_newton_available,
            is_warp_available,
            run_batched_newton_rollout,
        )

        backend = str(args.get("backend", "builtin"))
        newton_ready = is_newton_available() and is_warp_available()
        plugin_ready = any(
            ep.name == "newton" for ep in entry_points(group=ROBOTICS_BACKEND_GROUP)
        )
        if backend == "newton" and not (newton_ready and plugin_ready):
            missing = [
                label
                for label, ok in (
                    ("the `newton` package", is_newton_available()),
                    ("`warp-lang`", is_warp_available()),
                    ("the `formamech-newton` plugin", plugin_ready),
                )
                if not ok
            ]
            raise BackendUnavailableError(
                "backend 'newton' needs " + ", ".join(missing) + ". Install with "
                "`pip install newton warp-lang` and `pip install -e plugins/formamech-newton`, "
                "or run with backend 'builtin'."
            )

        grid = tuple(int(v) for v in args.get("grid_nodes", [5, 5, 3]))
        if len(grid) != 3 or not all(2 <= v <= 9 for v in grid):
            raise ValueError("grid_nodes must be [nx, ny, nz] with 2 to 9 nodes each")
        batch = int(args.get("batch_size", 8))
        steps = int(args.get("steps", 120))
        dt_s = float(args.get("dt_s", 1.0 / 60.0))
        if not 0.0 < dt_s <= 0.1:
            raise ValueError("dt_s must lie in (0, 0.1]")
        for key in (
            "tool_stiffness_n_per_mm",
            "object_stiffness_n_per_mm",
            "youngs_modulus_mpa",
        ):
            if key in args and not float(args[key]) > 0.0:
                raise ValueError(f"{key} must be positive")
        if "poisson_ratio" in args and not 0.0 < float(args["poisson_ratio"]) < 0.5:
            raise ValueError("poisson_ratio must lie in (0, 0.5)")
        if "damping" in args and float(args["damping"]) < 0.0:
            raise ValueError("damping must be non-negative")
        # Newton on a CPU runs about 5 environment-steps per second; the caps keep one call
        # well inside the per-call wall-time ceiling.
        limits = {"builtin": (64, 400, 64 * 400), "newton": (16, 120, 240)}[backend]
        if (
            not 1 <= batch <= limits[0]
            or not 2 <= steps <= limits[1]
            or batch * steps > limits[2]
        ):
            raise ValueError(
                f"backend {backend!r} allows batch_size 1..{limits[0]}, steps 2..{limits[1]} "
                f"and batch_size x steps up to {limits[2]}"
            )
        scenario = build_push_scenario(
            grid_nodes=(grid[0], grid[1], grid[2]),
            spacing_mm=float(args.get("spacing_mm", 5.0)),
            batch_size=batch,
            steps=steps,
            push_depth_mm=float(args.get("push_depth_mm", 3.0)),
            depth_spread=float(args.get("depth_spread", 0.5)),
            contact_radius_mm=float(args.get("contact_radius_mm", 10.0)),
        )
        backend_options: dict[str, Any] | None = None
        if backend == "newton":
            backend_options = {
                "tets": scenario.tets,
                "youngs_mpa": float(args.get("youngs_modulus_mpa", 0.05)),
                "poisson": float(args.get("poisson_ratio", 0.45)),
                "fixed_nodes": scenario.fixed_nodes,
                "damping": float(args.get("damping", 5.0)),
            }
        summary = run_batched_newton_rollout(
            scenario.nodes_mm,
            scenario.tool_traj_mm,
            dt_s=dt_s,
            tool_kp_n_per_mm=float(args.get("tool_stiffness_n_per_mm", 1.5)),
            object_stiffness_n_per_mm=float(args.get("object_stiffness_n_per_mm", 0.6)),
            contact_radius_mm=scenario.contact_radius_mm,
            object_step_fn=None if backend == "builtin" else "newton",
            object_backend_options=backend_options,
            record_traces=True,
        )
        doc = summary.document()
        ctx.set_receipt(str(doc["receipt_sha256"]))
        traces = dict(summary.traces or {})
        warnings: list[str] = []
        lattice_height_mm = float(scenario.top_z_mm)
        peak_object_div = max(traces.get("object_divergence_max_mm", [0.0]) or [0.0])
        if (
            not all(
                math.isfinite(float(v)) for key in traces for v in _numbers(traces[key])
            )
            or peak_object_div > 2.0 * lattice_height_mm
        ):
            warnings.append(
                "The object model went unstable in at least one environment (the one-way and "
                f"two-way objects ended {peak_object_div:.4g} mm apart on a {lattice_height_mm:g} mm "
                "tall lattice). Do not read the divergence numbers: use a shallower push, a softer "
                "contact stiffness or a smaller step."
            )
        return {
            **doc,
            "warnings": warnings,
            "object_backend": backend,
            "object_model": (
                "Newton tetrahedral Neo-Hookean solver"
                if backend == "newton"
                else "built-in spring-damper stand-in"
            ),
            "newton_installed": is_newton_available(),
            "warp_installed": is_warp_available(),
            "scenario": {
                "kind": "sphere pressing a clamped lattice",
                "n_nodes": int(scenario.nodes_mm.shape[0]),
                "n_tets": int(scenario.tets.shape[0]),
                "grid_nodes": list(grid),
                "spacing_mm": float(args.get("spacing_mm", 5.0)),
                "contact_radius_mm": scenario.contact_radius_mm,
                "dt_s": dt_s,
                "push_depths_mm": [float(v) for v in scenario.push_depths_mm],
            },
            **traces,
        }

    reg.register(
        CapabilitySpec(
            name="robotics.rollout_newton",
            domain=CapabilityDomain.SURROGATE,
            summary="Co-simulate a compliant tool pressing a deformable object in parallel environments, one-way against two-way coupled.",
            description=(
                "Presses a sphere into a clamped lattice in B parallel environments, each to a "
                "different depth, with the batched Newton/Warp coupler (zero-copy DLPack). The "
                "one-way run moves the tool along its command and ignores the object's reaction; the "
                "two-way run lets the compliant tool react to the contact force with a Schur-"
                "stabilised update. The result is how far the real tool falls short of its command "
                "and how much the object moves differently, per step. The object model is the "
                "built-in spring-damper stand-in by default, or the Newton tetrahedral Neo-Hookean "
                "solver with backend 'newton' (needs the optional newton, warp-lang and "
                "formamech-newton packages). The scene is a built-in lattice, not your part."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "backend": {
                        "type": "string",
                        "enum": ["builtin", "newton"],
                        "default": "builtin",
                    },
                    "batch_size": {"type": "integer", "minimum": 1, "maximum": 64},
                    "steps": {"type": "integer", "minimum": 2, "maximum": 400},
                    "dt_s": {"type": "number", "exclusiveMinimum": 0.0, "maximum": 0.1},
                    "push_depth_mm": {"type": "number", "exclusiveMinimum": 0.0},
                    "depth_spread": {"type": "number", "minimum": 0.0, "maximum": 0.95},
                    "contact_radius_mm": {"type": "number", "exclusiveMinimum": 0.0},
                    "grid_nodes": {
                        "type": "array",
                        "items": {"type": "integer", "minimum": 2, "maximum": 9},
                        "minItems": 3,
                        "maxItems": 3,
                    },
                    "spacing_mm": {"type": "number", "exclusiveMinimum": 0.0},
                    "tool_stiffness_n_per_mm": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                    },
                    "object_stiffness_n_per_mm": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                    },
                    "youngs_modulus_mpa": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "description": "Newton backend only.",
                    },
                    "poisson_ratio": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "exclusiveMaximum": 0.5,
                        "description": "Newton backend only.",
                    },
                    "damping": {
                        "type": "number",
                        "minimum": 0.0,
                        "description": "Newton backend only.",
                    },
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("robotics", "newton", "warp", "dlpack", "cosimulation", "batched"),
        ),
        _rollout_newton,
    )

    def _export_mujoco(
        ctx: HarnessContext, args: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        from piginot.robotics.bridges import export_mujoco_compliance_plugin

        out_dir = ctx.resolve_path(str(args.get("output_dir", "exports/mujoco")))
        name = _safe_name(args["component_name"], "component_name")
        manifest = export_mujoco_compliance_plugin(
            out_dir,
            component_name=name,
            stiffness_xyz_n_per_m=_triple(args["stiffness_xyz_n_per_m"]),
            damping_xyz_n_s_per_m=_triple(args["damping_xyz_n_s_per_m"]),
            mass_kg=float(args["mass_kg"]),
            max_safe_force_n=float(args["max_safe_force_n"]),
            step_path=None if args.get("step_path") is None else str(args["step_path"]),
            bundle_sha256=str(args.get("bundle_sha256", "")),
        )
        ctx.set_receipt(str(manifest["manifest_sha256"]))
        files = [
            ctx.record_artifact(out_dir / f"{name}_compliance.xml"),
            ctx.record_artifact(out_dir / f"{name}_mujoco_manifest.json"),
        ]
        return {**manifest, "files": files}

    reg.register(
        CapabilitySpec(
            name="export.mujoco_compliance",
            domain=CapabilityDomain.EXPORT,
            summary="Export a compliant link as a MuJoCo model fragment (MJCF) with a hashed manifest.",
            description=(
                "Writes an MJCF fragment with one sliding joint per axis carrying the given stiffness "
                "and damping, plus the safe force limit, and a JSON manifest that records the hash of "
                "the XML and of the surrogate bundle it came from."
            ),
            input_schema={
                "type": "object",
                "required": [
                    "component_name",
                    "stiffness_xyz_n_per_m",
                    "damping_xyz_n_s_per_m",
                    "mass_kg",
                    "max_safe_force_n",
                ],
                "properties": {
                    "component_name": {"type": "string", "pattern": _NAME_PATTERN},
                    "stiffness_xyz_n_per_m": {**_VEC3_POSITIVE},
                    "damping_xyz_n_s_per_m": {**_VEC3_NONNEG},
                    "mass_kg": {"type": "number", "exclusiveMinimum": 0.0},
                    "max_safe_force_n": {"type": "number", "exclusiveMinimum": 0.0},
                    "step_path": {"type": "string"},
                    "bundle_sha256": {"type": "string"},
                    "output_dir": {"type": "string", "default": "exports/mujoco"},
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("export", "mujoco", "mjcf", "robotics", "interop", "run3"),
        ),
        _export_mujoco,
    )

    def _export_ros2(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        from piginot.robotics.bridges import export_ros2_node_manifest

        out_dir = ctx.resolve_path(str(args.get("output_dir", "exports/ros2")))
        name = _safe_name(args["node_name"], "node_name")
        extra = {
            key: str(args[key])
            for key in (
                "wrench_topic",
                "safety_topic",
                "command_in_topic",
                "command_out_topic",
            )
            if key in args
        }
        manifest = export_ros2_node_manifest(
            out_dir,
            node_name=name,
            control_rate_hz=float(args["control_rate_hz"]),
            bundle_sha256=str(args.get("bundle_sha256", "")),
            **extra,
        )
        ctx.set_receipt(str(manifest["manifest_sha256"]))
        files = [ctx.record_artifact(out_dir / f"{name}_ros2_manifest.json")]
        return {**manifest, "files": files}

    reg.register(
        CapabilitySpec(
            name="export.ros2_safety_node",
            domain=CapabilityDomain.EXPORT,
            summary="Export the interface of a ROS 2 safety node: topics, message types and fail-closed behaviour.",
            description=(
                "Writes a JSON manifest of the topics a safety node subscribes and publishes "
                "(nominal command in, safe command out, certified wrench, barrier margin), the control "
                "rate, and the hash of the surrogate bundle behind it. It is an interface contract to "
                "implement against, not generated node code."
            ),
            input_schema={
                "type": "object",
                "required": ["node_name", "control_rate_hz"],
                "properties": {
                    "node_name": {"type": "string", "pattern": _NAME_PATTERN},
                    "control_rate_hz": {"type": "number", "exclusiveMinimum": 0.0},
                    "wrench_topic": {"type": "string"},
                    "safety_topic": {"type": "string"},
                    "command_in_topic": {"type": "string"},
                    "command_out_topic": {"type": "string"},
                    "bundle_sha256": {"type": "string"},
                    "output_dir": {"type": "string", "default": "exports/ros2"},
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("export", "ros2", "safety", "robotics", "interop", "run3"),
        ),
        _export_ros2,
    )


def _safe_name(value: Any, label: str) -> str:
    """A name that becomes part of a file name: letters, digits, underscore and hyphen only."""
    name = str(value)
    if re.fullmatch(_NAME_PATTERN, name) is None:
        raise ValueError(
            f"{label} may only use letters, digits, '_' and '-' (up to 64)"
        )
    return name


def _triple(value: Any) -> tuple[float, float, float]:
    a, b, c = (float(v) for v in value)
    return (a, b, c)


__all__ = ("register_bridge_capabilities", "register_controller_capabilities")
