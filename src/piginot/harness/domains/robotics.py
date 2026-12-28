"""Real-time certified robotics, surgical physics AI, contact, Cosserat, PHNN/CBF, and live coupling capabilities."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from piginot.harness.contracts import CapabilityDomain, CapabilitySpec, CostClass
from piginot.harness.convergence import NONLINEAR_SOLVE_OUTPUT
from piginot.harness.domains.part_inputs import (
    PartOrTestPiece,
)
from piginot.harness.domains.part_load_histories import (
    PRESSURE_PROPERTIES,
    RUBBER_PROPERTIES,
    cycle_rubber_part,
    put_part_under_pressure,
)
from piginot.harness.domains.part_pressing import CONTACT_PROPERTIES, press_into_part
from piginot.harness.registry import CapabilityRegistry
from piginot.harness.session import HarnessContext


def _register_v6_robotics_capabilities(reg: CapabilityRegistry) -> None:
    """Register V6-R1..V6-R6 robotics continuum FEM, tactile, dynamics & control tools."""

    def _solve_follower_3d(
        _ctx: HarnessContext, args: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        from piginot.contracts import MaterialSpec, Quantity, Unit
        from piginot.fem.backend_3d import DirichletBC3D
        from piginot.fem.follower_3d import (
            FollowerPressureBC3D,
            solve_3d_follower_pressure,
        )
        from piginot.geometry.mesh3d import make_brick_tet10_mesh

        mesh = make_brick_tet10_mesh(
            float(args.get("lx_mm", 20.0)),
            float(args.get("ly_mm", 8.0)),
            float(args.get("lz_mm", 4.0)),
            nx=int(args.get("nx", 3)),
            ny=int(args.get("ny", 2)),
            nz=int(args.get("nz", 1)),
        )
        mat = MaterialSpec(
            name="robotics-elastomer",
            model="compressible_neo_hookean",
            properties={
                "elastic_modulus": Quantity(
                    float(args.get("youngs_modulus_mpa", 2.0)), Unit.MPA
                ).to_canonical(),
                "poisson_ratio": Quantity(
                    float(args.get("poisson_ratio", 0.45)), Unit.ONE
                ).to_canonical(),
            },
        )
        res = solve_3d_follower_pressure(
            mesh,
            mat,
            dirichlet_bcs=(
                DirichletBC3D("clamp", ("x_min",), ("x", "y", "z"), (0.0, 0.0, 0.0)),
            ),
            follower_bcs=(
                FollowerPressureBC3D(
                    "top_pressure",
                    ("z_max",),
                    pressure_mpa=float(args.get("pressure_mpa", 0.02)),
                ),
            ),
            load_steps=int(args.get("load_steps", 4)),
        )
        return res.summary_document()

    follower_pressure_3d_arguments = PartOrTestPiece(
        PRESSURE_PROPERTIES,
        {
            "lx_mm": {"type": "number", "minimum": 2.0},
            "ly_mm": {"type": "number", "minimum": 2.0},
            "lz_mm": {"type": "number", "minimum": 1.0},
            "nx": {"type": "integer", "minimum": 1, "maximum": 8},
            "ny": {"type": "integer", "minimum": 1, "maximum": 8},
            "nz": {"type": "integer", "minimum": 1, "maximum": 4},
            "youngs_modulus_mpa": {"type": "number", "minimum": 0.05},
            "poisson_ratio": {
                "type": "number",
                "minimum": 0.0,
                "maximum": 0.49,
            },
            "pressure_mpa": {"type": "number"},
            "load_steps": {
                "type": "integer",
                "minimum": 1,
                "maximum": 100,
                "default": 4,
            },
        },
    )
    reg.register(
        CapabilitySpec(
            name="fem.solve_follower_pressure_3d",
            domain=CapabilityDomain.FEM,
            summary="Load your part with a pressure that stays square to its surface as it bends.",
            description=(
                "With workspace_dir: the pressures of the design brief turn with the surface (Nanson's "
                "law, with the unsymmetric load stiffness), and the result says how far that differs "
                "from loads that keep their direction. Without workspace_dir: a clamped TET10 test "
                "piece under pressure on its top face."
            ),
            input_schema=follower_pressure_3d_arguments.schema,
            output_schema=NONLINEAR_SOLVE_OUTPUT,
            cost_class=CostClass.SOLVER_ORACLE,
            default_fem_solves=1,
            tags=("robotics", "follower-pressure", "soft-robotics", "3d", "v6"),
        ),
        follower_pressure_3d_arguments.handler(
            put_part_under_pressure,
            _solve_follower_3d,
        ),
    )

    def _solve_tendon_continuum(
        _ctx: HarnessContext, args: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        from piginot.fem.tendon_3d import (
            CosseratBackboneSpec,
            solve_3d_tendon_continuum_backbone,
        )

        spec = CosseratBackboneSpec(
            length_mm=float(args.get("length_mm", 540.0)),
            num_disks=int(args.get("num_disks", 9)),
            youngs_modulus_mpa=float(args.get("youngs_modulus_mpa", 55_000.0)),
            poisson_ratio=float(args.get("poisson_ratio", 0.33)),
            outer_radius_mm=float(args.get("outer_radius_mm", 1.1)),
            inner_radius_mm=float(args.get("inner_radius_mm", 0.6)),
        )
        tensions = tuple(
            float(v) for v in args.get("tendon_tensions_n", [5.0, 0.0, 0.0, 0.0])
        )
        res = solve_3d_tendon_continuum_backbone(spec, tensions)
        return res.summary_document()

    reg.register(
        CapabilitySpec(
            name="fem.solve_tendon_continuum_3d",
            domain=CapabilityDomain.FEM,
            summary="Solve exact finite-rotation 3D Cosserat tendon-driven continuum backbone.",
            description="Returns 6-DOF disk poses, FBG bending microstrains, tendon strokes, and base 6D wrench.",
            input_schema={
                "type": "object",
                "properties": {
                    "length_mm": {"type": "number", "minimum": 10.0},
                    "num_disks": {"type": "integer", "minimum": 2, "maximum": 30},
                    "youngs_modulus_mpa": {"type": "number", "minimum": 1.0},
                    "poisson_ratio": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 0.49,
                    },
                    "outer_radius_mm": {"type": "number", "minimum": 0.1},
                    "inner_radius_mm": {"type": "number", "minimum": 0.0},
                    "tendon_tensions_n": {
                        "type": "array",
                        "items": {"type": "number", "minimum": 0.0},
                        "minItems": 4,
                        "maxItems": 4,
                    },
                },
                "additionalProperties": False,
            },
            output_schema=NONLINEAR_SOLVE_OUTPUT,
            cost_class=CostClass.SOLVER_ORACLE,
            default_fem_solves=1,
            tags=("robotics", "continuum", "tendon", "cosserat", "fbg", "v6"),
        ),
        _solve_tendon_continuum,
    )

    def _solve_sdf_contact(
        _ctx: HarnessContext, args: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        from piginot.fem.diff_contact_3d import SdfPrimitiveKind
        from piginot.robotics.tactile import (
            TactileSensorSpec,
            simulate_tactile_probe_fem,
        )

        spec = TactileSensorSpec(
            youngs_modulus_mpa=float(args.get("youngs_modulus_mpa", 0.25)),
            poisson_ratio=float(args.get("poisson_ratio", 0.48)),
            mesh_div_xyz=(3, 4, 1),
        )
        sample = simulate_tactile_probe_fem(
            spec,
            case_id="harness-probe",
            probe_x_mm=float(args.get("probe_x_mm", 9.0)),
            probe_y_mm=float(args.get("probe_y_mm", 12.0)),
            depth_mm=float(args.get("depth_mm", 0.6)),
            shear_dx_mm=float(args.get("shear_dx_mm", 0.0)),
            shear_dy_mm=float(args.get("shear_dy_mm", 0.0)),
            indenter_radius_mm=float(args.get("indenter_radius_mm", 4.0)),
            indenter_kind=SdfPrimitiveKind(str(args.get("indenter_kind", "sphere"))),
            load_steps=int(args.get("load_steps", 2)),
        )
        return {
            "converged": True,  # a probe that did not converge raises
            "convergence": (
                None if sample.convergence is None else sample.convergence.document()
            ),
            "case_id": sample.case_id,
            "wrench_6d": list(sample.wrench_6d),
            "max_slip_ratio": sample.max_slip_ratio,
            "peak_von_mises_mpa": sample.peak_von_mises_mpa,
            "fem_wall_time_s": sample.fem_wall_time_s,
        }

    sdf_contact_3d_arguments = PartOrTestPiece(
        CONTACT_PROPERTIES,
        {
            "youngs_modulus_mpa": {"type": "number", "minimum": 0.01},
            "poisson_ratio": {
                "type": "number",
                "minimum": 0.0,
                "maximum": 0.49,
            },
            "probe_x_mm": {"type": "number"},
            "probe_y_mm": {"type": "number"},
            "depth_mm": {"type": "number", "minimum": 0.05, "maximum": 2.5},
            "shear_dx_mm": {"type": "number"},
            "shear_dy_mm": {"type": "number"},
            "indenter_radius_mm": {"type": "number", "minimum": 0.5},
            "indenter_kind": {
                "type": "string",
                "enum": [
                    "sphere",
                    "flat_punch",
                    "cylinder_pin",
                    "box",
                    "wedge_edge",
                ],
            },
            "load_steps": {
                "type": "integer",
                "minimum": 1,
                "maximum": 100,
                "default": 2,
            },
        },
    )
    reg.register(
        CapabilitySpec(
            name="fem.solve_sdf_contact_3d",
            domain=CapabilityDomain.FEM,
            summary="Press a rigid tool, or another part of the project, into your part.",
            description=(
                "With workspace_dir: presses a ball, roller, punch, block or plate, or another meshed "
                "part that deforms as well (tool_part_dir), into a face to a depth or to a force, with "
                "a finer mesh where they touch, and gives the contact pressure, the area, the stress "
                "and, for a metal, the dent that stays. Frictionless. Without workspace_dir: a probe on "
                "an elastomer test pad with Coulomb friction, with its wrench and slip ratio."
            ),
            input_schema=sdf_contact_3d_arguments.schema,
            output_schema=NONLINEAR_SOLVE_OUTPUT,
            cost_class=CostClass.SOLVER_ORACLE,
            default_fem_solves=1,
            tags=("robotics", "tactile", "sdf-contact", "elastomer", "3d", "v6"),
        ),
        sdf_contact_3d_arguments.handler(press_into_part, _solve_sdf_contact),
    )


def _register_v7_robotics_capabilities(reg: CapabilityRegistry) -> None:
    """Register V7-R1..V7-R6 hysteresis, ACP-CQR CBF, CLIK, PANO, coupling & scaling tools."""

    def _solve_visco_hysteresis(
        _ctx: HarnessContext, args: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        from piginot.contracts import MaterialSpec, Quantity, Unit
        from piginot.fem.backend_3d import DirichletBC3D
        from piginot.fem.follower_3d import FollowerPressureBC3D
        from piginot.fem.visco_hysteresis_3d import (
            MullinsDamageSpec,
            PronyBranch,
            ViscoHysteresis3DConfig,
            solve_3d_visco_hysteresis,
        )
        from piginot.geometry.mesh3d import make_brick_tet10_mesh

        mesh = make_brick_tet10_mesh(
            float(args.get("lx_mm", 20.0)),
            float(args.get("ly_mm", 8.0)),
            float(args.get("lz_mm", 4.0)),
            nx=int(args.get("nx", 2)),
            ny=int(args.get("ny", 2)),
            nz=int(args.get("nz", 1)),
        )
        mat = MaterialSpec(
            name="visco-elastomer",
            model="compressible_neo_hookean",
            properties={
                "elastic_modulus": Quantity(
                    float(args.get("youngs_modulus_mpa", 2.0)), Unit.MPA
                ).to_canonical(),
                "poisson_ratio": Quantity(
                    float(args.get("poisson_ratio", 0.45)), Unit.ONE
                ).to_canonical(),
            },
        )
        load_hist = tuple(
            float(v) for v in args.get("load_history", [0.0, 0.5, 1.0, 0.5, 0.0])
        )
        cfg = ViscoHysteresis3DConfig(
            prony_branches=(
                PronyBranch(
                    weight_gamma=float(args.get("prony_gamma", 0.25)),
                    relaxation_time_s=float(args.get("prony_tau_s", 0.5)),
                ),
            ),
            mullins=MullinsDamageSpec(enabled=bool(args.get("enable_mullins", True))),
            dt_s=float(args.get("dt_s", 0.1)),
        )
        res = solve_3d_visco_hysteresis(
            mesh,
            mat,
            dirichlet_bcs=(
                DirichletBC3D("clamp", ("x_min",), ("x", "y", "z"), (0.0, 0.0, 0.0)),
            ),
            load_history=load_hist,
            config=cfg,
            follower_bcs=(
                FollowerPressureBC3D(
                    "top_pressure",
                    ("z_max",),
                    pressure_mpa=float(args.get("pressure_mpa", 0.002)),
                ),
            ),
        )
        return res.document()

    visco_hysteresis_3d_arguments = PartOrTestPiece(
        RUBBER_PROPERTIES,
        {
            "lx_mm": {"type": "number", "minimum": 2.0},
            "ly_mm": {"type": "number", "minimum": 2.0},
            "lz_mm": {"type": "number", "minimum": 1.0},
            "nx": {"type": "integer", "minimum": 1, "maximum": 6},
            "ny": {"type": "integer", "minimum": 1, "maximum": 6},
            "nz": {"type": "integer", "minimum": 1, "maximum": 4},
            "youngs_modulus_mpa": {"type": "number", "minimum": 0.05},
            "poisson_ratio": {
                "type": "number",
                "minimum": 0.0,
                "maximum": 0.49,
            },
            "pressure_mpa": {"type": "number"},
            "prony_gamma": {"type": "number", "minimum": 0.01, "maximum": 0.9},
            "prony_tau_s": {"type": "number", "minimum": 0.01},
            "dt_s": {"type": "number", "minimum": 0.001},
            "enable_mullins": {"type": "boolean"},
            "load_history": {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 2,
            },
        },
    )
    reg.register(
        CapabilitySpec(
            name="fem.solve_visco_hysteresis_3d",
            domain=CapabilityDomain.FEM,
            summary="Load and unload your rubber part a few times: softening, energy lost, set.",
            description=(
                "With workspace_dir: cycles the loads of the part's setup on a hyperelastic material with "
                "Mullins softening and relaxing branches, and gives for each cycle the movement, the "
                "energy lost and the set. Without workspace_dir: the same effects on a test piece "
                "under pressure, with a check that the dissipation is not negative."
            ),
            input_schema=visco_hysteresis_3d_arguments.schema,
            output_schema=NONLINEAR_SOLVE_OUTPUT,
            cost_class=CostClass.SOLVER_ORACLE,
            default_fem_solves=1,
            tags=("robotics", "viscoelastic", "hysteresis", "mullins", "3d", "v7"),
        ),
        visco_hysteresis_3d_arguments.handler(
            cycle_rubber_part, _solve_visco_hysteresis
        ),
    )

    def _identify_constitutive_pano(
        _ctx: HarnessContext, args: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        from piginot.operators.constitutive_op import (
            PalpationProbe,
            PanoConstitutiveIdentifier,
        )

        raw_probes = args.get("probes", [])
        probes = tuple(
            PalpationProbe(
                mode=int(p.get("mode", 0)),
                strain=float(p["strain"]),
                stress_pa=float(p["stress_pa"]),
            )
            for p in raw_probes
        )
        ident = PanoConstitutiveIdentifier()
        res = ident.identify(probes)
        return res.document()

    reg.register(
        CapabilitySpec(
            name="validate.identify_constitutive_pano",
            domain=CapabilityDomain.INGEST_VALIDATE,
            summary="Infer local hyperelastic shear modulus and Ogden exponent from 1-3 sparse palpation probes.",
            description="Physics-Augmented Neural Operator (PANO) online constitutive fingerprinting in < 5 ms.",
            input_schema={
                "type": "object",
                "required": ["probes"],
                "properties": {
                    "probes": {
                        "type": "array",
                        "minItems": 1,
                        "items": {
                            "type": "object",
                            "required": ["strain", "stress_pa"],
                            "properties": {
                                "mode": {"type": "integer", "enum": [0, 1, 2]},
                                "strain": {"type": "number"},
                                "stress_pa": {"type": "number"},
                            },
                            "additionalProperties": False,
                        },
                    }
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("robotics", "surgical", "palpation", "pano", "constitutive", "v7"),
        ),
        _identify_constitutive_pano,
    )

    def _scaling_benchmark(
        _ctx: HarnessContext, args: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        from piginot.benchmarks.scaling_3d import (
            Scaling3DConfig,
            run_surface_3d_scaling_benchmark,
        )

        counts = tuple(int(v) for v in args.get("node_counts", [2048, 8192]))
        cfg = Scaling3DConfig(
            node_counts=counts,
            anchor_count=int(args.get("anchor_count", 256)),
            decode_chunk_size=int(args.get("decode_chunk_size", 4096)),
            timed_runs=int(args.get("timed_runs", 2)),
            verify_export_parity=bool(args.get("verify_export_parity", True)),
            export_parity_nodes=int(args.get("export_parity_nodes", 1024)),
        )
        rep = run_surface_3d_scaling_benchmark(cfg)
        return rep.document()

    reg.register(
        CapabilitySpec(
            name="verify.surface_3d_scaling_benchmark",
            domain=CapabilityDomain.SURROGATE,
            summary="Benchmark Surface3DEnergyOperator latency, peak RSS, and export parity across mesh sizes.",
            description="Deterministic 10k-1M surface node scaling audit with SHA-256 trust receipt.",
            input_schema={
                "type": "object",
                "properties": {
                    "node_counts": {
                        "type": "array",
                        "items": {"type": "integer", "minimum": 64},
                        "minItems": 1,
                    },
                    "anchor_count": {"type": "integer", "minimum": 8},
                    "decode_chunk_size": {"type": "integer", "minimum": 64},
                    "timed_runs": {"type": "integer", "minimum": 1, "maximum": 10},
                    "verify_export_parity": {"type": "boolean"},
                    "export_parity_nodes": {"type": "integer", "minimum": 64},
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("benchmark", "scaling", "surface-3d", "onnx", "memory", "v7"),
        ),
        _scaling_benchmark,
    )


def _register_run2_robotics_capabilities(reg: CapabilityRegistry) -> None:
    """Rollout (Sim2CBF-style) safety filter, runnable from MCP / CLI / UI."""

    def _filter_rollout_cbf(
        _ctx: HarnessContext, args: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        from piginot.robotics.rollout_cbf_scenarios import (
            build_scenario_filter,
            simulate_closed_loop,
        )

        scenario = str(args.get("scenario", "block_wall"))
        urange = tuple(float(v) for v in args.get("uncertainty_range", [0.8, 1.2]))
        if len(urange) != 2 or not urange[0] <= urange[1]:
            raise ValueError("uncertainty_range must be [low, high] with low <= high")
        state = [float(v) for v in args.get("state", [0.2, 0.5])]
        u_nominal = float(args.get("u_nominal", 3.0))
        filt = build_scenario_filter(
            scenario,
            uncertainty_range=(urange[0], urange[1]),
            horizon=int(args.get("horizon", 30)),
            num_candidates=int(args.get("num_candidates", 16)),
            seed=int(args.get("seed", 0)),
        )
        import numpy as np

        decision = filt.filter_action(np.array(state), np.array([u_nominal])).document()
        out: dict[str, Any] = {"decision": decision}
        if args.get("simulate_steps"):
            truth = float(args.get("true_uncertainty", 0.5 * (urange[0] + urange[1])))
            out["closed_loop"] = simulate_closed_loop(
                scenario,
                x0=(state[0], state[1]),
                true_uncertainty=truth,
                steps=int(args["simulate_steps"]),
                u_nominal=u_nominal,
                uncertainty_range=(urange[0], urange[1]),
                seed=int(args.get("seed", 0)),
            )
            if args.get("compare_unfiltered"):
                # Same truth and nominal command with the filter off, so the benefit of
                # the filter is visible. Its margin is not computed (NaN), recorded as null.
                bare = simulate_closed_loop(
                    scenario,
                    x0=(state[0], state[1]),
                    true_uncertainty=truth,
                    steps=int(args["simulate_steps"]),
                    u_nominal=u_nominal,
                    uncertainty_range=(urange[0], urange[1]),
                    seed=int(args.get("seed", 0)),
                    filtered=False,
                )
                bare["rollout_margin"] = [None] * len(bare["rollout_margin"])
                out["closed_loop_unfiltered"] = bare
        return out

    reg.register(
        CapabilitySpec(
            name="control.filter_rollout_cbf",
            domain=CapabilityDomain.ROBOTICS,
            summary="Derivative-free rollout safety filter for contact-rich control under bounded uncertainty.",
            description=(
                "Sim2CBF-style filter: evaluates candidate controls by forward rollouts under a backup "
                "policy and N disturbance samples, interpolates, then verifies by rollout (fail-closed "
                "to the backup action). Built-in scenarios: block_wall (unknown mass), stick_slip_wall "
                "(non-smooth friction). Set simulate_steps to also return a closed-loop trajectory."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "scenario": {
                        "type": "string",
                        "enum": ["block_wall", "stick_slip_wall"],
                    },
                    "state": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 2,
                        "maxItems": 2,
                    },
                    "u_nominal": {"type": "number"},
                    "uncertainty_range": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 2,
                        "maxItems": 2,
                    },
                    "true_uncertainty": {"type": "number"},
                    "horizon": {"type": "integer", "minimum": 1, "maximum": 200},
                    "num_candidates": {"type": "integer", "minimum": 3, "maximum": 256},
                    "simulate_steps": {"type": "integer", "minimum": 1, "maximum": 400},
                    "compare_unfiltered": {
                        "type": "boolean",
                        "default": False,
                        "description": "With simulate_steps, also return the same run with the filter off.",
                    },
                    "seed": {"type": "integer"},
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("robotics", "cbf", "safety", "contact", "derivative-free", "run2"),
        ),
        _filter_rollout_cbf,
    )


def register_capabilities(reg: CapabilityRegistry) -> None:
    """Register all robotics capabilities into ``reg``."""
    _register_v6_robotics_capabilities(reg)
    _register_v7_robotics_capabilities(reg)
    _register_run2_robotics_capabilities(reg)
    from piginot.harness.domains.robotics_awareness import (
        register_awareness_capabilities,
    )

    register_awareness_capabilities(reg)
    from piginot.harness.domains.robotics_contact_log import (
        register_contact_log_capability,
    )
    from piginot.harness.domains.robotics_controllers import (
        register_bridge_capabilities,
        register_controller_capabilities,
    )
    from piginot.harness.domains.robotics_drives import register_drive_capabilities
    from piginot.harness.domains.robotics_evidence import register_evidence_capability
    from piginot.harness.domains.robotics_exports import (
        register_robot_export_capabilities,
    )
    from piginot.harness.domains.robotics_fingertip import (
        register_fingertip_capability,
    )
    from piginot.harness.domains.robotics_humanoid import register_humanoid_capabilities
    from piginot.harness.domains.robotics_motor_heat import (
        register_motor_heat_capabilities,
    )
    from piginot.harness.domains.robotics_part_life import (
        register_part_life_capability,
    )
    from piginot.harness.domains.robotics_part_life_used import (
        register_part_life_used_capability,
    )
    from piginot.harness.domains.robotics_robots import register_robot_capabilities
    from piginot.harness.domains.robotics_run_band import register_run_band_capability
    from piginot.harness.domains.robotics_safety import (
        register_contact_safety_capabilities,
    )
    from piginot.harness.domains.robotics_status import (
        register_robot_status_capability,
    )
    from piginot.harness.domains.robotics_working_limits import (
        register_working_limits_capability,
    )

    register_controller_capabilities(reg)
    register_bridge_capabilities(reg)
    register_contact_log_capability(reg)
    register_robot_status_capability(reg)
    register_robot_capabilities(reg)
    register_fingertip_capability(reg)
    register_humanoid_capabilities(reg)
    register_part_life_capability(reg)
    register_part_life_used_capability(reg)
    register_working_limits_capability(reg)
    register_run_band_capability(reg)
    register_robot_export_capabilities(reg)
    register_evidence_capability(reg)
    register_drive_capabilities(reg)
    register_motor_heat_capabilities(reg)
    register_contact_safety_capabilities(reg)


__all__ = ("register_capabilities",)
