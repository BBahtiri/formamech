"""2D/3D nonlinear FEM, multiphysics, shells/beams, buckling, dynamics, and fracture capabilities."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from piginot.harness.contracts import CapabilityDomain, CapabilitySpec, CostClass
from piginot.harness.convergence import NONLINEAR_SOLVE_OUTPUT, RESUME_STATE_KEY
from piginot.harness.domains.part_breaking import (
    BREAKING_PROPERTIES,
    CRACK_MODEL,
    SOFTENING,
    TENSION_SPLIT,
    break_the_part,
)
from piginot.harness.domains.part_inputs import (
    ONLY_WITH_KEY,
    PART_MATERIAL_PROPERTIES,
    PartOrTestPiece,
    resolve_part_material,
    save_nodal_fields,
)
from piginot.harness.domains.part_learning import (
    TRAINED_START,
    keep_solve_time,
    taught_model,
)
from piginot.harness.domains.part_load_histories import (
    IMPACT_PROPERTIES,
    PLASTICITY_PROPERTIES,
    hit_part,
    load_part_past_yield,
)
from piginot.harness.registry import CapabilityRegistry
from piginot.harness.session import HarnessContext

_RESUME_FROM = "resume_from"


def _register_fem_and_multiphysics_capabilities(reg: CapabilityRegistry) -> None:
    def _solve_3d_solid(
        ctx: HarnessContext, args: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        from piginot.fem.linear_solvers import LinearSolverConfig, LinearSolverMethod
        from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace

        ws_path = ctx.resolve_path(
            str(
                args.get(
                    "workspace_dir", ctx.state_kv.get("last_3d_workspace", "study_3d")
                )
            )
        )
        ws = Workbench3DWorkspace(ws_path)
        mesh = ws.load_mesh()
        if mesh is None:
            raise FileNotFoundError(f"no 3D mesh in workspace {ws_path}")
        ctx.check_dofs(len(mesh.nodes) * 3)
        ctx.check_mesh_3d(mesh)
        ctx.consume_fem_solves(1)
        ls_cfg = LinearSolverConfig(
            method=LinearSolverMethod(str(args.get("linear_solver", "auto")))
        )
        snap_mode = str(args.get("snap_mode", "auto"))
        chosen = resolve_part_material(ctx, ws, args)
        res = ws.solve_preview_fem(
            youngs_modulus_mpa=float(args.get("youngs_modulus_mpa", 100.0)),
            poisson_ratio=float(args.get("poisson_ratio", 0.30)),
            load_steps=int(args.get("load_steps", 2)),
            linear_solver=ls_cfg,
            material=chosen.material,
            snap_mode=snap_mode,
            solver_tolerance=chosen.solver_tolerance,
            part_model=taught_model(ctx, ws, args),
        )
        keep_solve_time(ws, res)
        # Exports and the next solve's starting guess read the latest result, so only a
        # solved one goes there. The last state of a solve that stopped on the way is
        # kept beside it, to be looked at.
        saved: dict[str, str | None] = {"fields_npz": None, "stopped_fields_npz": None}
        if res.converged or bool(np.any(res.nodal_displacement)):
            key, name = (
                ("fields_npz", "latest_fem_3d.npz")
                if res.converged
                else ("stopped_fields_npz", "stopped_fem_3d.npz")
            )
            saved[key] = save_nodal_fields(
                ctx, ws, name, res.nodal_displacement, res.nodal_von_mises_mpa
            )
        ctx.set_receipt(res.result_hash)
        return {
            **res.summary_document(),
            "material_model": chosen.material.model,
            "snap_mode": snap_mode,
            **saved,
            "design_brief_sha256": chosen.design_brief_sha256,
        }

    reg.register(
        CapabilitySpec(
            name="fem.solve_3d_solid",
            domain=CapabilityDomain.FEM,
            summary="Solve 3D nonlinear finite-strain hyperelastic FEM on an imported 3D workspace.",
            description=(
                "Runs TorchFemBackend3D with exact consistent tangents, det(F)>0 checks, "
                "automatic active PANN material resolution, optional SNAP preconditioning, "
                "and saves nodal displacement and von Mises fields for VTU/GLB export."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "workspace_dir": {"type": "string"},
                    **PART_MATERIAL_PROPERTIES,
                    "snap_mode": {
                        "type": "string",
                        "enum": ["auto", "on", "off"],
                        "default": "auto",
                    },
                    "trained_start": TRAINED_START,
                    "load_steps": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 100,
                        "default": 2,
                    },
                    "linear_solver": {
                        "type": "string",
                        "enum": [
                            "auto",
                            "direct",
                            "pcg-jacobi",
                            "pcg-ssor",
                            "pcg-ilu",
                            "pcg-amg",
                            "gmres-ilu",
                            "gmres-amg",
                        ],
                        "default": "auto",
                    },
                },
                "additionalProperties": False,
            },
            output_schema=NONLINEAR_SOLVE_OUTPUT,
            cost_class=CostClass.SOLVER_ORACLE,
            default_fem_solves=1,
            tags=("fem", "3d", "hyperelastic", "snap", "pann"),
        ),
        _solve_3d_solid,
    )

    def _solve_stateful_j2_3d(
        ctx: HarnessContext, args: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        from piginot.ui.workbench_3d.stateful_editor import (
            run_stateful_3d_cyclic_preview,
        )

        out_dir = ctx.resolve_path(str(args.get("output_dir", "stateful_3d")))
        ux_seq = [float(v) for v in args.get("ux_sequence_mm", [0.05, 0.25, 0.10])]
        ctx.consume_fem_solves(len(ux_seq))
        traj, summary = run_stateful_3d_cyclic_preview(
            out_dir,
            ux_sequence_mm=ux_seq,
            model_kind=str(args.get("model_kind", "j2_combined")),
            youngs_modulus_mpa=float(args.get("youngs_modulus_mpa", 20_000.0)),
            yield_stress_mpa=float(args.get("yield_stress_mpa", 250.0)),
        )
        doc = traj.document()
        ctx.set_receipt(traj.steps[-1].state_blake2b if traj.steps else "")
        return {
            **doc,
            "converged": traj.converged,
            "all_converged": summary.all_converged,
            "total_dissipation": summary.total_dissipation,
        }

    stateful_j2_3d_arguments = PartOrTestPiece(
        PLASTICITY_PROPERTIES,
        {
            "output_dir": {"type": "string", "default": "stateful_3d"},
            "model_kind": {
                "type": "string",
                "enum": ["j2_combined", "finite_strain_j2"],
                "default": "j2_combined",
            },
            "ux_sequence_mm": {"type": "array"},
            "youngs_modulus_mpa": {"type": "number", "minimum": 10.0},
            "yield_stress_mpa": {"type": "number", "minimum": 1.0},
        },
    )
    reg.register(
        CapabilitySpec(
            name="multiphysics.solve_stateful_j2_3d",
            domain=CapabilityDomain.MULTIPHYSICS,
            summary="Load your metal part past yield, take the load off, and see what stays bent.",
            description=(
                "With workspace_dir: loads the part with the loads of its setup, unloads it, and gives the "
                "load at first yield, the plastic strain and the bend that stays, as fields on the part. "
                "Finite-strain J2 plasticity with isotropic hardening. Without workspace_dir: a cyclic "
                "run on a test piece that verifies non-negative plastic dissipation and emits BLAKE2b "
                "state digests."
            ),
            input_schema=stateful_j2_3d_arguments.schema,
            output_schema=NONLINEAR_SOLVE_OUTPUT,
            cost_class=CostClass.SOLVER_ORACLE,
            default_fem_solves=3,
            tags=("plasticity", "3d", "stateful"),
        ),
        stateful_j2_3d_arguments.handler(load_part_past_yield, _solve_stateful_j2_3d),
    )

    def _solve_cyclic_self_heating_3d(
        ctx: HarnessContext, args: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        from piginot.fem.self_heating_3d import (
            CyclicLoadSpec,
            SelfHeatingThermal,
            solve_cyclic_self_heating_3d,
        )
        from piginot.fem.thermo_mechanical_3d import ThermalMaterialSpec
        from piginot.stateful.energy_audit import EnergyAuditConfig
        from piginot.stateful.viscoelastic import (
            GeneralizedMaxwellConfig,
            MaxwellBranch,
        )
        from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace

        ws_path = ctx.resolve_path(
            str(
                args.get(
                    "workspace_dir", ctx.state_kv.get("last_3d_workspace", "study_3d")
                )
            )
        )
        ws = Workbench3DWorkspace(ws_path)
        mesh = ws.load_mesh()
        if mesh is None:
            raise FileNotFoundError(f"no 3D mesh in workspace {ws_path}")
        ratios = [float(v) for v in args.get("stiffness_ratios", [1.0, 0.6])]
        times = [float(v) for v in args.get("relaxation_times_s", [0.5, 4.0])]
        if len(ratios) != len(times) or not (1 <= len(ratios) <= 8):
            raise ValueError(
                "stiffness_ratios and relaxation_times_s must have the same length (1 to 8)"
            )
        law = GeneralizedMaxwellConfig(
            equilibrium_modulus_mpa=float(args.get("equilibrium_modulus_mpa", 3.0)),
            poisson_ratio=float(args.get("poisson_ratio", 0.40)),
            branches=tuple(
                MaxwellBranch(g, t) for g, t in zip(ratios, times, strict=True)
            ),
            activation_temperature_k=float(args.get("activation_temperature_k", 0.0)),
            reference_temperature_k=float(args.get("reference_temperature_k", 293.15)),
        )
        load = CyclicLoadSpec(
            axis=str(args.get("axis", "x")),
            peak_strain=float(args.get("peak_strain", 0.05)),
            frequency_hz=float(args.get("frequency_hz", 1.0)),
            cycles=int(args.get("cycles", 2)),
            steps_per_cycle=int(args.get("steps_per_cycle", 16)),
            waveform=str(args.get("waveform", "pulsating")),
        )
        thermal = SelfHeatingThermal(
            material=ThermalMaterialSpec(
                conductivity_w_per_mm_k=float(
                    args.get("conductivity_w_per_mm_k", 2.0e-4)
                ),
                density_t_per_mm3=float(args.get("density_t_per_mm3", 1.1e-9)),
                specific_heat_mj_per_t_k=float(
                    args.get("specific_heat_mj_per_t_k", 1.8e9)
                ),
                thermal_expansion_per_k=0.0,
            ),
            initial_temperature_k=float(args.get("initial_temperature_k", 293.15)),
            ambient_temperature_k=float(args.get("ambient_temperature_k", 293.15)),
            convection_w_per_mm2_k=float(args.get("convection_w_per_mm2_k", 1.0e-5)),
            heat_fraction=float(args.get("heat_fraction", 1.0)),
        )
        ctx.check_dofs(len(mesh.nodes) * 3)
        ctx.check_mesh_3d(mesh)
        # One FEM solve per resolved load cycle (each is `steps_per_cycle` incremental solves).
        ctx.consume_fem_solves(load.cycles)
        res = solve_cyclic_self_heating_3d(
            mesh,
            law,
            load,
            thermal,
            audit_config=EnergyAuditConfig(
                closure_tolerance=float(args.get("closure_tolerance", 0.10))
            ),
        )
        # As for a static solve: fields are written for the whole load history or not at
        # all, so the last complete result stays in place.
        fields_npz: str | None = None
        if res.converged:
            res_dir = ws.results_dir
            res_dir.mkdir(parents=True, exist_ok=True)
            npz_path = res_dir / "latest_self_heating_3d.npz"
            np.savez(
                npz_path,
                nodal_temperature_rise_k=res.nodal_temperature_k
                - thermal.initial_temperature_k,
                nodal_temperature_k=res.nodal_temperature_k,
                nodal_cycle_dissipation_mj_per_mm3=(
                    res.nodal_cycle_dissipation_mj_per_mm3
                ),
                nodal_displacement=res.nodal_displacement,
            )
            ctx.record_artifact(npz_path)
            fields_npz = ctx.relative_path(npz_path)
        doc = dict(res.document())
        ctx.set_receipt(str(doc["result_sha256"]))
        warnings: list[str] = []
        audit = res.ledger
        if not audit.closure_ok:
            warnings.append(
                f"The energy balance closes only to {audit.closure_error:.1%} of the "
                "dissipation (limit "
                f"{audit.config.closure_tolerance:.0%}): the time step is too coarse for the "
                "fastest relaxation time. Increase steps_per_cycle; the error falls in "
                "proportion to the step."
            )
        if not audit.second_law_ok:
            warnings.append("A step reported negative dissipation.")
        if audit.cycle_work_ok is False:
            warnings.append("The net work over the closed cycle is negative.")
        doc["fields_npz"] = fields_npz
        doc["warnings"] = warnings
        if res.convergence is not None and not res.converged:
            doc["reason"] = res.convergence.reason
        return doc

    reg.register(
        CapabilitySpec(
            name="multiphysics.solve_cyclic_self_heating_3d",
            domain=CapabilityDomain.MULTIPHYSICS,
            summary="Cyclic loading of a viscoelastic part: dissipation heats it, heat shifts relaxation.",
            description=(
                "Drives a finite-strain generalized-Maxwell law through a cyclic displacement "
                "of the part (min face clamped, max face driven along one axis) and couples it "
                "to transient heat conduction with convection. Reports the hysteresis loop, the "
                "dissipation per cycle and per relaxation level, the temperature field, the "
                "adiabatic heating rate, and two energy balances: mechanical (work against stored "
                "energy plus dissipation, closed-cycle work) and thermal (heat released against "
                "stored heat plus convective loss)."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "workspace_dir": {"type": "string"},
                    "axis": {"type": "string", "enum": ["x", "y", "z"], "default": "x"},
                    "waveform": {
                        "type": "string",
                        "enum": ["pulsating", "reversed"],
                        "default": "pulsating",
                    },
                    "peak_strain": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "maximum": 0.3,
                        "default": 0.05,
                    },
                    "frequency_hz": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "default": 1.0,
                    },
                    "cycles": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 12,
                        "default": 2,
                    },
                    "steps_per_cycle": {
                        "type": "integer",
                        "minimum": 4,
                        "maximum": 64,
                        "default": 16,
                    },
                    "equilibrium_modulus_mpa": {
                        "type": "number",
                        "minimum": 0.05,
                        "maximum": 10000.0,
                        "default": 3.0,
                    },
                    "poisson_ratio": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 0.49,
                        "default": 0.4,
                    },
                    "stiffness_ratios": {
                        "type": "array",
                        "items": {"type": "number", "exclusiveMinimum": 0.0},
                        "minItems": 1,
                        "maxItems": 8,
                        "default": [1.0, 0.6],
                    },
                    "relaxation_times_s": {
                        "type": "array",
                        "items": {"type": "number", "exclusiveMinimum": 0.0},
                        "minItems": 1,
                        "maxItems": 8,
                        "default": [0.5, 4.0],
                    },
                    "activation_temperature_k": {
                        "type": "number",
                        "minimum": 0.0,
                        "default": 0.0,
                    },
                    "reference_temperature_k": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "default": 293.15,
                    },
                    "conductivity_w_per_mm_k": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "default": 2.0e-4,
                    },
                    "density_t_per_mm3": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "default": 1.1e-9,
                    },
                    "specific_heat_mj_per_t_k": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "default": 1.8e9,
                    },
                    "convection_w_per_mm2_k": {
                        "type": "number",
                        "minimum": 0.0,
                        "default": 1.0e-5,
                    },
                    "initial_temperature_k": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "default": 293.15,
                    },
                    "ambient_temperature_k": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "default": 293.15,
                    },
                    "heat_fraction": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 1.0,
                        "default": 1.0,
                    },
                    "closure_tolerance": {
                        "type": "number",
                        "minimum": 0.0,
                        "default": 0.10,
                    },
                },
                "additionalProperties": False,
            },
            output_schema=NONLINEAR_SOLVE_OUTPUT,
            cost_class=CostClass.SOLVER_ORACLE,
            default_fem_solves=2,
            tags=(
                "viscoelastic",
                "self-heating",
                "thermo-mechanical",
                "3d",
                "stateful",
            ),
            epistemic_scope=(
                "Numerical agreement with the discrete model: a generalized-Maxwell law with "
                "temperature-dependent relaxation, dissipation as the only heat source, one-step "
                "lagged coupling, no thermoelastic effect or thermal expansion. Energy closure is "
                "first order in the step. Not an experimental validation."
            ),
        ),
        _solve_cyclic_self_heating_3d,
    )

    def _solve_thermo_3d(
        ctx: HarnessContext, args: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        from piginot.contracts import MaterialSpec, Quantity, Unit
        from piginot.fem.backend_3d import DirichletBC3D
        from piginot.fem.thermo_mechanical_3d import (
            TemperatureBC3D,
            ThermalMaterialSpec,
            solve_3d_thermo_mechanical,
        )
        from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace

        ws_path = ctx.resolve_path(
            str(
                args.get(
                    "workspace_dir", ctx.state_kv.get("last_3d_workspace", "study_3d")
                )
            )
        )
        ws = Workbench3DWorkspace(ws_path)
        mesh = ws.load_mesh()
        preview = ws.load_preview()
        if mesh is None or preview is None:
            raise FileNotFoundError(f"no 3D mesh in workspace {ws_path}")
        ctx.check_dofs(len(mesh.nodes) * 3)
        ctx.consume_fem_solves(1)

        bbox = preview["bbox_classification"]
        mat = MaterialSpec(
            name="thermo-3d-nh",
            model="compressible_neo_hookean",
            properties={
                "elastic_modulus": Quantity(
                    float(args.get("youngs_modulus_mpa", 1_000.0)), Unit.MPA
                ).to_canonical(),
                "poisson_ratio": Quantity(
                    float(args.get("poisson_ratio", 0.30)), Unit.ONE
                ).to_canonical(),
            },
        )
        thermal = ThermalMaterialSpec(
            conductivity_w_per_mm_k=float(args.get("conductivity_w_per_mm_k", 0.05)),
            density_t_per_mm3=float(args.get("density_t_per_mm3", 7.8e-9)),
            specific_heat_mj_per_t_k=float(args.get("specific_heat_mj_per_t_k", 5.0e8)),
            thermal_expansion_per_k=float(args.get("thermal_expansion_per_k", 1.2e-5)),
            reference_temp_k=float(args.get("reference_temp_k", 293.15)),
        )
        t_hot = float(args.get("hot_temp_k", 393.15))
        t_cold = float(args.get("cold_temp_k", 293.15))
        res = solve_3d_thermo_mechanical(
            mesh,
            mat,
            thermal,
            dirichlet_bcs=(
                DirichletBC3D(
                    "fix_x_min",
                    tuple(bbox["x_min"]),
                    ("x", "y", "z"),
                    (0.0, 0.0, 0.0),
                ),
            ),
            temperature_bcs=(
                TemperatureBC3D("cold", tuple(bbox["x_min"]), t_cold),
                TemperatureBC3D("hot", tuple(bbox["x_max"]), t_hot),
            ),
            load_steps=int(args.get("load_steps", 2)),
        )
        doc = res.document()
        return {
            "converged": res.converged,
            "reason": doc["reason"],
            "convergence": doc["convergence"],
            "min_temp_k": float(np.min(res.nodal_temperature_k)),
            "max_temp_k": float(np.max(res.nodal_temperature_k)),
            "max_displacement_mm": float(
                np.max(np.linalg.norm(res.nodal_displacement, axis=1))
            ),
            "peak_von_mises_mpa": float(np.max(res.nodal_von_mises_mpa)),
            "min_det_f": float(res.min_det_f),
        }

    reg.register(
        CapabilitySpec(
            name="multiphysics.solve_thermo_mechanical_3d",
            domain=CapabilityDomain.MULTIPHYSICS,
            summary="Solve coupled 3D steady heat conduction + multiplicative F = F_m F_th mechanics.",
            description="Solves thermal field and coupled finite-strain thermal expansion stresses.",
            input_schema={
                "type": "object",
                "properties": {
                    "workspace_dir": {"type": "string"},
                    "youngs_modulus_mpa": {
                        "type": "number",
                        "minimum": 1.0,
                        "maximum": 10000.0,
                    },
                    "poisson_ratio": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 0.49,
                    },
                    "cold_temp_k": {"type": "number", "minimum": 1.0},
                    "hot_temp_k": {"type": "number", "minimum": 1.0},
                    "thermal_expansion_per_k": {"type": "number", "minimum": 0.0},
                    "load_steps": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 100,
                        "default": 2,
                    },
                },
                "additionalProperties": False,
            },
            output_schema=NONLINEAR_SOLVE_OUTPUT,
            cost_class=CostClass.SOLVER_ORACLE,
            default_fem_solves=1,
            tags=("thermo-mechanical", "heat", "3d"),
        ),
        _solve_thermo_3d,
    )

    def _solve_modal_3d(
        ctx: HarnessContext, args: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        from piginot.contracts import MaterialSpec, Quantity, Unit
        from piginot.fem.backend_3d import DirichletBC3D
        from piginot.fem.modal_3d import solve_3d_modal_analysis
        from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace

        ws_path = ctx.resolve_path(
            str(
                args.get(
                    "workspace_dir", ctx.state_kv.get("last_3d_workspace", "study_3d")
                )
            )
        )
        ws = Workbench3DWorkspace(ws_path)
        mesh = ws.load_mesh()
        preview = ws.load_preview()
        if mesh is None or preview is None:
            raise FileNotFoundError(f"no 3D mesh in workspace {ws_path}")
        ctx.check_dofs(len(mesh.nodes) * 3)
        ctx.consume_fem_solves(1)
        bbox = preview["bbox_classification"]
        mat = MaterialSpec(
            name="modal-3d-nh",
            model="compressible_neo_hookean",
            properties={
                "elastic_modulus": Quantity(
                    float(args.get("youngs_modulus_mpa", 5_000.0)), Unit.MPA
                ).to_canonical(),
                "poisson_ratio": Quantity(
                    float(args.get("poisson_ratio", 0.30)), Unit.ONE
                ).to_canonical(),
            },
        )
        res = solve_3d_modal_analysis(
            mesh,
            mat,
            density_t_per_mm3=float(args.get("density_t_per_mm3", 2.7e-9)),
            dirichlet_bcs=(
                DirichletBC3D(
                    "fix_x_min",
                    tuple(bbox["x_min"]),
                    ("x", "y", "z"),
                    (0.0, 0.0, 0.0),
                ),
            ),
            num_modes=int(args.get("num_modes", 4)),
        )
        return res.document()

    reg.register(
        CapabilitySpec(
            name="multiphysics.solve_modal_3d",
            domain=CapabilityDomain.MULTIPHYSICS,
            summary="Compute 3D structural natural eigenfrequencies and mode shapes.",
            description="Assembles consistent/lumped mass and solves K_t phi = omega^2 M phi.",
            input_schema={
                "type": "object",
                "properties": {
                    "workspace_dir": {"type": "string"},
                    "youngs_modulus_mpa": {
                        "type": "number",
                        "minimum": 1.0,
                        "maximum": 10000.0,
                    },
                    "poisson_ratio": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 0.49,
                    },
                    "density_t_per_mm3": {"type": "number", "minimum": 1e-12},
                    "num_modes": {"type": "integer", "minimum": 1, "maximum": 20},
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.SOLVER_ORACLE,
            default_fem_solves=1,
            tags=("modal", "eigenfrequency", "3d"),
        ),
        _solve_modal_3d,
    )


def _register_v4_physics_capabilities(reg: CapabilityRegistry) -> None:
    """Register V4-3 shells/beams, buckling/Riks, dynamics, fatigue, and fracture."""

    def _solve_shell_plate(
        ctx: HarnessContext, args: Mapping[str, Any]
    ) -> dict[str, Any]:
        from piginot.fem.shells_beams_3d import (
            ShellDirichletBC,
            make_rectangular_plate_shell_mesh,
            solve_3d_dkt_shell,
        )

        lx = float(args.get("lx_mm", 100.0))
        ly = float(args.get("ly_mm", 100.0))
        t_mm = float(args.get("thickness_mm", 2.0))
        nx = int(args.get("nx", 8))
        ny = int(args.get("ny", 8))
        bc_kind = str(args.get("boundary_condition", "clamped"))
        mesh = make_rectangular_plate_shell_mesh(
            lx, ly, nx=nx, ny=ny, thickness_mm=t_mm
        )
        ctx.check_dofs(len(mesh.nodes) * 6)
        ctx.consume_fem_solves(1)
        if bc_kind == "simply_supported":
            bcs = (
                ShellDirichletBC(
                    "ss",
                    "perimeter",
                    components=(0, 1, 2),
                    values=(0.0, 0.0, 0.0),
                ),
            )
        else:
            bcs = (ShellDirichletBC("clamped", "perimeter"),)
        res = solve_3d_dkt_shell(
            mesh,
            youngs_modulus_mpa=float(args.get("youngs_modulus_mpa", 210_000.0)),
            poisson_ratio=float(args.get("poisson_ratio", 0.3)),
            dirichlet_bcs=bcs,
            uniform_pressure_mpa=float(args.get("pressure_mpa", 0.01)),
        )
        return res.document()

    reg.register(
        CapabilitySpec(
            name="fem.solve_shell_plate_3d",
            domain=CapabilityDomain.FEM,
            summary="Solve a shear-locking-free 3D DKT-CST flat/curved triangular shell.",
            description="6-DOF/node membrane CST + Discrete Kirchhoff Triangle bending plate/shell.",
            input_schema={
                "type": "object",
                "properties": {
                    "lx_mm": {"type": "number", "minimum": 1.0},
                    "ly_mm": {"type": "number", "minimum": 1.0},
                    "thickness_mm": {"type": "number", "minimum": 0.01},
                    "nx": {"type": "integer", "minimum": 2, "maximum": 32},
                    "ny": {"type": "integer", "minimum": 2, "maximum": 32},
                    "youngs_modulus_mpa": {"type": "number", "minimum": 1.0},
                    "poisson_ratio": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 0.49,
                    },
                    "pressure_mpa": {"type": "number"},
                    "boundary_condition": {
                        "type": "string",
                        "enum": ["clamped", "simply_supported"],
                    },
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.SOLVER_ORACLE,
            default_fem_solves=1,
            tags=("shell", "dkt", "plate", "3d"),
        ),
        _solve_shell_plate,
    )

    def _solve_beam_3d(ctx: HarnessContext, args: Mapping[str, Any]) -> dict[str, Any]:
        import numpy as np

        from piginot.fem.shells_beams_3d import (
            BeamSection3D,
            solve_3d_timoshenko_beam,
        )

        length = float(args.get("length_mm", 100.0))
        width = float(args.get("width_mm", 10.0))
        height = float(args.get("height_mm", 10.0))
        n_el = int(args.get("num_elements", 4))
        ctx.check_dofs((n_el + 1) * 6)
        ctx.consume_fem_solves(1)
        xs = np.linspace(0.0, length, n_el + 1)
        nodes = np.column_stack((xs, np.zeros_like(xs), np.zeros_like(xs)))
        elems = np.column_stack((np.arange(n_el), np.arange(1, n_el + 1)))
        loads = np.zeros((n_el + 1, 6), dtype=np.float64)
        loads[-1, 1] = float(args.get("tip_load_y_n", 100.0))
        loads[-1, 2] = float(args.get("tip_load_z_n", 0.0))
        res = solve_3d_timoshenko_beam(
            nodes,
            elems,
            section=BeamSection3D.rectangular(width, height),
            youngs_modulus_mpa=float(args.get("youngs_modulus_mpa", 210_000.0)),
            poisson_ratio=float(args.get("poisson_ratio", 0.3)),
            constrained_dofs={c: 0.0 for c in range(6)},
            nodal_loads_n=loads,
        )
        return res.document()

    reg.register(
        CapabilitySpec(
            name="fem.solve_timoshenko_beam_3d",
            domain=CapabilityDomain.FEM,
            summary="Solve a 3D Timoshenko shear-deformable cantilever beam.",
            description="Exact 12-DOF/element 3D Timoshenko beam solver with transverse shear.",
            input_schema={
                "type": "object",
                "properties": {
                    "length_mm": {"type": "number", "minimum": 1.0},
                    "width_mm": {"type": "number", "minimum": 0.1},
                    "height_mm": {"type": "number", "minimum": 0.1},
                    "num_elements": {"type": "integer", "minimum": 1, "maximum": 64},
                    "youngs_modulus_mpa": {"type": "number", "minimum": 1.0},
                    "poisson_ratio": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 0.49,
                    },
                    "tip_load_y_n": {"type": "number"},
                    "tip_load_z_n": {"type": "number"},
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.SOLVER_ORACLE,
            default_fem_solves=1,
            tags=("beam", "timoshenko", "3d"),
        ),
        _solve_beam_3d,
    )

    def _solve_buckling_3d(
        ctx: HarnessContext, args: Mapping[str, Any]
    ) -> dict[str, Any]:
        from piginot.contracts import MaterialSpec, Quantity, Unit
        from piginot.fem.backend_3d import DirichletBC3D, TractionBC3D
        from piginot.fem.buckling_3d import solve_3d_linear_buckling
        from piginot.geometry.mesh3d import make_brick_tet4_mesh

        mesh = make_brick_tet4_mesh(
            float(args.get("length_mm", 40.0)),
            float(args.get("width_mm", 6.0)),
            float(args.get("depth_mm", 6.0)),
            nx=int(args.get("nx", 6)),
            ny=int(args.get("ny", 2)),
            nz=int(args.get("nz", 2)),
        )
        ctx.check_dofs(len(mesh.nodes) * 3)
        ctx.consume_fem_solves(1)
        mat = MaterialSpec(
            name="buckling-nh",
            model="compressible_neo_hookean",
            properties={
                "elastic_modulus": Quantity(
                    float(args.get("youngs_modulus_mpa", 1000.0)), Unit.MPA
                ).to_canonical(),
                "poisson_ratio": Quantity(
                    float(args.get("poisson_ratio", 0.3)), Unit.ONE
                ).to_canonical(),
            },
        )
        res = solve_3d_linear_buckling(
            mesh,
            mat,
            dirichlet_bcs=(
                DirichletBC3D("clamp", ("x_min",), ("x", "y", "z"), (0.0, 0.0, 0.0)),
            ),
            traction_bcs=(
                TractionBC3D(
                    "compress",
                    ("x_max",),
                    (-abs(float(args.get("compressive_stress_mpa", 1.0))), 0.0, 0.0),
                ),
            ),
            num_modes=int(args.get("num_modes", 2)),
        )
        return res.document()

    reg.register(
        CapabilitySpec(
            name="fem.solve_linear_buckling_3d",
            domain=CapabilityDomain.FEM,
            summary="Solve 3D linearized eigen-buckling (K_0 + lambda K_G) phi = 0.",
            description="Computes lowest positive critical buckling load factors on a 3D solid.",
            input_schema={
                "type": "object",
                "properties": {
                    "length_mm": {"type": "number", "minimum": 2.0},
                    "width_mm": {"type": "number", "minimum": 1.0},
                    "depth_mm": {"type": "number", "minimum": 1.0},
                    "nx": {"type": "integer", "minimum": 2, "maximum": 20},
                    "ny": {"type": "integer", "minimum": 1, "maximum": 8},
                    "nz": {"type": "integer", "minimum": 1, "maximum": 8},
                    "youngs_modulus_mpa": {
                        "type": "number",
                        "minimum": 1.0,
                        "maximum": 10000.0,
                    },
                    "poisson_ratio": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 0.49,
                    },
                    "compressive_stress_mpa": {"type": "number", "minimum": 1.0e-6},
                    "num_modes": {"type": "integer", "minimum": 1, "maximum": 6},
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.SOLVER_ORACLE,
            default_fem_solves=1,
            tags=("buckling", "stability", "eigen", "3d"),
        ),
        _solve_buckling_3d,
    )

    def _solve_transient_dynamics(
        ctx: HarnessContext, args: Mapping[str, Any]
    ) -> dict[str, Any]:
        from piginot.contracts import MaterialSpec, Quantity, Unit
        from piginot.fem.backend_3d import DirichletBC3D, TractionBC3D
        from piginot.fem.dynamics_3d import (
            DynamicsScheme,
            TransientDynamicsConfig,
            solve_3d_transient_dynamics,
        )
        from piginot.geometry.mesh3d import make_brick_tet4_mesh

        mesh = make_brick_tet4_mesh(
            float(args.get("lx_mm", 20.0)),
            float(args.get("ly_mm", 6.0)),
            float(args.get("lz_mm", 6.0)),
            nx=int(args.get("nx", 3)),
            ny=int(args.get("ny", 1)),
            nz=int(args.get("nz", 1)),
        )
        ctx.check_dofs(len(mesh.nodes) * 3)
        ctx.consume_fem_solves(1)
        mat = MaterialSpec(
            name="dyn-nh",
            model="compressible_neo_hookean",
            properties={
                "elastic_modulus": Quantity(
                    float(args.get("youngs_modulus_mpa", 1000.0)), Unit.MPA
                ).to_canonical(),
                "poisson_ratio": Quantity(
                    float(args.get("poisson_ratio", 0.3)), Unit.ONE
                ).to_canonical(),
            },
        )
        cfg = TransientDynamicsConfig(
            scheme=DynamicsScheme(str(args.get("scheme", "newmark-beta"))),
            dt_s=float(args.get("dt_s", 1.0e-4)),
            num_steps=int(args.get("num_steps", 15)),
            density_t_per_mm3=float(args.get("density_t_per_mm3", 7.85e-9)),
            rayleigh_alpha=float(args.get("rayleigh_alpha", 0.0)),
            rayleigh_beta=float(args.get("rayleigh_beta", 0.0)),
        )
        res = solve_3d_transient_dynamics(
            mesh,
            mat,
            dirichlet_bcs=(
                DirichletBC3D("clamp", ("x_min",), ("x", "y", "z"), (0.0, 0.0, 0.0)),
            ),
            traction_bcs=(
                TractionBC3D(
                    "pulse",
                    ("x_max",),
                    (float(args.get("traction_x_mpa", 0.5)), 0.0, 0.0),
                ),
            ),
            config=cfg,
        )
        return res.document()

    transient_dynamics_3d_arguments = PartOrTestPiece(
        IMPACT_PROPERTIES,
        {
            "scheme": {
                "type": "string",
                "enum": ["newmark-beta", "hht-alpha", "explicit-central-diff"],
            },
            "dt_s": {"type": "number", "minimum": 1.0e-9},
            "num_steps": {"type": "integer", "minimum": 1, "maximum": 500},
            "density_t_per_mm3": {"type": "number", "minimum": 1.0e-12},
            "rayleigh_alpha": {"type": "number", "minimum": 0.0},
            "rayleigh_beta": {"type": "number", "minimum": 0.0},
            "lx_mm": {"type": "number", "minimum": 1.0},
            "ly_mm": {"type": "number", "minimum": 1.0},
            "lz_mm": {"type": "number", "minimum": 1.0},
            "nx": {"type": "integer", "minimum": 1, "maximum": 12},
            "ny": {"type": "integer", "minimum": 1, "maximum": 6},
            "nz": {"type": "integer", "minimum": 1, "maximum": 6},
            "youngs_modulus_mpa": {
                "type": "number",
                "minimum": 1.0,
                "maximum": 10000.0,
            },
            "poisson_ratio": {
                "type": "number",
                "minimum": 0.0,
                "maximum": 0.49,
            },
            "traction_x_mpa": {"type": "number"},
        },
    )
    reg.register(
        CapabilitySpec(
            name="multiphysics.solve_transient_dynamics_3d",
            domain=CapabilityDomain.MULTIPHYSICS,
            summary="See how far a sudden load moves your part, compared with the same load applied slowly.",
            description=(
                "With workspace_dir: applies the loads of the part's setup at once or as a half-sine pulse, "
                "follows the motion with large deformations and damping, and gives the largest movement "
                "and stress. Without workspace_dir: linear elastodynamics of a test piece "
                "(Newmark-beta, HHT-alpha, or explicit with an automatic CFL guard)."
            ),
            input_schema=transient_dynamics_3d_arguments.schema,
            cost_class=CostClass.SOLVER_ORACLE,
            default_fem_solves=1,
            tags=("dynamics", "newmark", "hht", "explicit", "3d"),
        ),
        transient_dynamics_3d_arguments.handler(hit_part, _solve_transient_dynamics),
    )

    def _evaluate_fatigue(
        ctx: HarnessContext, args: Mapping[str, Any]
    ) -> dict[str, Any]:
        from piginot.stateful.fatigue_fracture import (
            FatigueMaterialSpec,
            FatigueModel,
            MeanStressModel,
            evaluate_fatigue_life,
        )

        hist = [float(v) for v in args["stress_history_mpa"]]
        mat = FatigueMaterialSpec(
            name=str(args.get("material_name", "steel-generic")),
            ultimate_tensile_mpa=float(args.get("ultimate_tensile_mpa", 600.0)),
            fatigue_strength_coeff_mpa=float(
                args.get("fatigue_strength_coeff_mpa", 950.0)
            ),
            fatigue_strength_exp=float(args.get("fatigue_strength_exp", -0.09)),
            youngs_modulus_mpa=float(args.get("youngs_modulus_mpa", 210_000.0)),
            endurance_limit_mpa=float(args.get("endurance_limit_mpa", 0.0)),
        )
        res = evaluate_fatigue_life(
            hist,
            mat,
            model=FatigueModel(str(args.get("model", "basquin-sn"))),
            mean_stress_model=MeanStressModel(
                str(args.get("mean_stress_model", "goodman"))
            ),
            block_repetitions=float(args.get("block_repetitions", 1.0)),
        )
        return res.document()

    reg.register(
        CapabilitySpec(
            name="multiphysics.evaluate_fatigue_rainflow",
            domain=CapabilityDomain.MULTIPHYSICS,
            summary="Evaluate cyclic fatigue life via ASTM E1049 rainflow & Palmgren-Miner damage.",
            description="Supports Basquin S-N, Coffin-Manson E-N, and Goodman/Gerber mean-stress.",
            input_schema={
                "type": "object",
                "properties": {
                    "stress_history_mpa": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 2,
                    },
                    "material_name": {"type": "string"},
                    "ultimate_tensile_mpa": {"type": "number", "minimum": 1.0},
                    "fatigue_strength_coeff_mpa": {"type": "number", "minimum": 1.0},
                    "fatigue_strength_exp": {"type": "number", "maximum": -1.0e-6},
                    "youngs_modulus_mpa": {"type": "number", "minimum": 1.0},
                    "endurance_limit_mpa": {"type": "number", "minimum": 0.0},
                    "model": {
                        "type": "string",
                        "enum": ["basquin-sn", "coffin-manson-en"],
                    },
                    "mean_stress_model": {
                        "type": "string",
                        "enum": ["none", "goodman", "gerber"],
                    },
                    "block_repetitions": {"type": "number", "minimum": 1.0e-6},
                },
                "required": ["stress_history_mpa"],
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("fatigue", "rainflow", "miner", "durability"),
        ),
        _evaluate_fatigue,
    )

    def _solve_phase_field(
        ctx: HarnessContext, args: Mapping[str, Any]
    ) -> dict[str, Any]:
        from piginot.fem.backend_3d import DirichletBC3D
        from piginot.geometry.mesh3d import make_brick_tet4_mesh
        from piginot.stateful.crack_loading_3d import LoadMethod
        from piginot.stateful.crack_models import CrackModel, Softening, TensionSplit
        from piginot.stateful.fatigue_fracture import (
            PhaseFieldConfig,
            load_phase_field_state,
            phase_field_problem_sha256,
            save_phase_field_state,
            solve_phase_field_fracture,
        )

        mesh = make_brick_tet4_mesh(
            float(args.get("lx_mm", 10.0)),
            float(args.get("ly_mm", 4.0)),
            float(args.get("lz_mm", 4.0)),
            nx=int(args.get("nx", 3)),
            ny=int(args.get("ny", 1)),
            nz=int(args.get("nz", 1)),
        )
        ctx.check_dofs(len(mesh.nodes) * 3)
        ctx.consume_fem_solves(1)
        u_end = float(args.get("end_displacement_x_mm", 0.05))
        cfg = PhaseFieldConfig(
            youngs_modulus_mpa=float(args.get("youngs_modulus_mpa", 20_000.0)),
            poisson_ratio=float(args.get("poisson_ratio", 0.25)),
            fracture_toughness_gc_n_per_mm=float(
                args.get("fracture_toughness_gc_n_per_mm", 0.5)
            ),
            length_scale_lc_mm=float(args.get("length_scale_lc_mm", 2.0)),
            load_steps=int(args.get("load_steps", 6)),
            staggered_iters=int(args.get("staggered_iters", 400)),
            method=LoadMethod(str(args.get("method", "staggered"))),
            model=CrackModel(str(args.get("crack_model", "at2"))),
            tensile_strength_mpa=(
                None
                if args.get("tensile_strength_mpa") is None
                else float(args["tensile_strength_mpa"])
            ),
            softening=Softening(str(args.get("softening", "linear"))),
            split=TensionSplit(str(args.get("tension_split", "spectral"))),
        )
        bcs = (
            DirichletBC3D("x0", ("x_min",), ("x", "y", "z"), (0.0, 0.0, 0.0)),
            DirichletBC3D("x1", ("x_max",), ("x",), (u_end,)),
        )
        problem = phase_field_problem_sha256(mesh, bcs, cfg)
        earlier = None
        if args.get(_RESUME_FROM):
            state_in = ctx.resolve_path(str(args[_RESUME_FROM]))
            ctx.record_input(state_in)
            earlier = load_phase_field_state(state_in, problem_sha256=problem)
        res = solve_phase_field_fracture(
            mesh, dirichlet_bcs=bcs, config=cfg, resume_from=earlier
        )
        # The state holds solved steps only, so it is worth keeping whether or not the
        # solve got to the end: it is what a stopped run goes on from.
        state_file: str | None = None
        if res.load_factors:
            folder = ctx.resolve_path(str(args.get("output_dir", "phase_field_3d")))
            state_out = folder / f"state-{problem[:12]}.npz"
            save_phase_field_state(state_out, res, problem_sha256=problem)
            ctx.record_artifact(state_out)
            state_file = ctx.relative_path(state_out)
        return {
            **res.document(),
            "resumed_from_load_factor": (
                None
                if earlier is None or not earlier.load_factors
                else earlier.load_factors[-1]
            ),
            RESUME_STATE_KEY: state_file,
            "curve": {
                "displacement_mm": [u_end * f for f in res.load_factors],
                "reaction_force_n": list(res.reaction_force_history_n),
                "max_damage": list(res.max_damage_history),
            },
        }

    fracture_arguments = PartOrTestPiece(
        BREAKING_PROPERTIES,
        {
            "lx_mm": {"type": "number", "minimum": 1.0},
            "ly_mm": {"type": "number", "minimum": 1.0},
            "lz_mm": {"type": "number", "minimum": 1.0},
            "nx": {"type": "integer", "minimum": 1, "maximum": 10},
            "ny": {"type": "integer", "minimum": 1, "maximum": 4},
            "nz": {"type": "integer", "minimum": 1, "maximum": 4},
            "end_displacement_x_mm": {"type": "number"},
            "youngs_modulus_mpa": {"type": "number", "minimum": 1.0},
            "poisson_ratio": {"type": "number", "minimum": 0.0, "maximum": 0.49},
            "fracture_toughness_gc_n_per_mm": {"type": "number", "minimum": 1.0e-6},
            "length_scale_lc_mm": {"type": "number", "minimum": 1.0e-3},
            "crack_model": {**CRACK_MODEL, "default": "at2"},
            "tensile_strength_mpa": {
                "type": "number",
                "exclusiveMinimum": 0.0,
                "description": "Stress at which the material cracks.",
                ONLY_WITH_KEY: {"crack_model": ["cohesive"]},
            },
            "softening": SOFTENING,
            "tension_split": TENSION_SPLIT,
            "method": {
                "type": "string",
                "enum": ["staggered", "monolithic"],
                "default": "staggered",
                "description": (
                    "Solve for displacement and damage in turn, or for both at once by "
                    "BFGS. Try the second when a step in which the crack runs does not "
                    "settle. Both lead to the same loads."
                ),
            },
            "load_steps": {
                "type": "integer",
                "minimum": 1,
                "maximum": 200,
                "default": 6,
            },
            "staggered_iters": {
                "type": "integer",
                "minimum": 1,
                "maximum": 5000,
                "default": 400,
                "description": (
                    "Most passes between displacement and damage in one load step."
                ),
            },
            _RESUME_FROM: {
                "type": "string",
                "description": (
                    "The resume_state file of an earlier run of the same part, loads and "
                    "material. Its solved steps are kept."
                ),
            },
            "output_dir": {"type": "string", "default": "phase_field_3d"},
        },
    )
    reg.register(
        CapabilitySpec(
            name="multiphysics.solve_phase_field_fracture_3d",
            domain=CapabilityDomain.MULTIPHYSICS,
            summary=(
                "Load your part until it breaks: breaking load, where the crack starts "
                "and which way it goes."
            ),
            description=(
                "Follows a crack through a brittle part by phase-field fracture. With "
                "workspace_dir: raises the loads of the part's setup, follows the crack "
                "past the highest load, also where it runs by itself, and makes the mesh "
                "finer ahead of it. Without it: pulls a small brick in even steps, stops "
                "at the first one that does not settle, keeps those solved before it, and "
                "can go on from them with resume_from. Cracks never heal, and compression "
                "does not open any."
            ),
            input_schema=fracture_arguments.schema,
            output_schema=NONLINEAR_SOLVE_OUTPUT,
            cost_class=CostClass.SOLVER_ORACLE,
            default_fem_solves=1,
            tags=(
                "fracture",
                "phase-field",
                "crack",
                "breaking-load",
                "brittle",
                "concrete",
                "3d",
            ),
        ),
        fracture_arguments.handler(break_the_part, _solve_phase_field),
    )


def register_capabilities(reg: CapabilityRegistry) -> None:
    """Register all fem_multiphysics capabilities into ``reg``."""
    _register_fem_and_multiphysics_capabilities(reg)
    _register_v4_physics_capabilities(reg)


__all__ = ("register_capabilities",)
