"""SNAP nonlinear preconditioning, PANN/FEMU discovery, PI-CP conformal, and FormaBench trust capabilities."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

import numpy as np

from piginot.harness.contracts import CapabilityDomain, CapabilitySpec, CostClass
from piginot.harness.convergence import NONLINEAR_SOLVE_OUTPUT
from piginot.harness.domains.outside_model import register_outside_model
from piginot.harness.registry import CapabilityRegistry
from piginot.harness.session import HarnessContext


def _register_v8_snap_and_femu_capabilities(reg: CapabilityRegistry) -> None:
    """Register SNAP nonlinear preconditioning, PANN admission, and Hyperreduced FEMU."""

    def _solve_snap_3d(
        ctx: HarnessContext, args: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        from piginot.contracts import CanonicalQuantity, MaterialSpec, Unit
        from piginot.fem.backend_3d import (
            DirichletBC3D,
            FemRequest3D,
            TorchFemBackend3D,
            TractionBC3D,
        )
        from piginot.geometry import make_brick_tet4_mesh, make_brick_tet10_mesh
        from piginot.materials import load_material_artifact
        from piginot.serving.snap import (
            OperatorTargetProposer,
            SnapSolverConfig,
        )
        from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace

        ws_arg = args.get("workspace_dir")
        mat_art_raw = args.get("material_artifact")
        use_active_mat = bool(args.get("use_active_material", False))
        e_mpa = float(args.get("youngs_modulus_mpa", 10.0))
        nu = float(args.get("poisson_ratio", 0.35))
        tx = float(args.get("traction_x_mpa", 0.3))
        ty = float(args.get("traction_y_mpa", -0.2))
        tz = float(args.get("traction_z_mpa", 0.0))

        if isinstance(ws_arg, str) and ws_arg.strip():
            ws = Workbench3DWorkspace(ctx.resolve_path(ws_arg))
            mesh = ws.load_mesh()
            preview = ws.load_preview()
            if mesh is None or preview is None:
                raise FileNotFoundError(f"no 3D mesh in workspace {ws.root}")
            bbox = preview["bbox_classification"]
            clamp_tags = tuple(bbox["x_min"])
            load_tags = tuple(bbox["x_max"])
            mat, _ = ws.resolve_material(
                material_artifact=(
                    ctx.resolve_path(str(mat_art_raw))
                    if isinstance(mat_art_raw, str) and mat_art_raw.strip()
                    else None
                ),
                use_active_material=True,
                youngs_modulus_mpa=e_mpa,
                poisson_ratio=nu,
            )
        else:
            lx = float(args.get("lx_mm", 16.0))
            ly = float(args.get("ly_mm", 4.0))
            lz = float(args.get("lz_mm", 4.0))
            nx = int(args.get("nx", 2))
            ny = int(args.get("ny", 1))
            nz = int(args.get("nz", 1))
            order = int(args.get("element_order", 2))
            mesh = (
                make_brick_tet10_mesh(lx, ly, lz, nx=nx, ny=ny, nz=nz)
                if order == 2
                else make_brick_tet4_mesh(lx, ly, lz, nx=nx, ny=ny, nz=nz)
            )
            clamp_tags = ("x_min",)
            load_tags = ("x_max",)
            if (
                not (isinstance(mat_art_raw, str) and mat_art_raw.strip())
                and use_active_mat
                and isinstance(ctx.state_kv.get("active_material_artifact"), str)
            ):
                mat_art_raw = str(ctx.state_kv["active_material_artifact"])
            if isinstance(mat_art_raw, str) and mat_art_raw.strip():
                mat, _ = load_material_artifact(ctx.resolve_path(mat_art_raw))
            else:
                mat = MaterialSpec(
                    name="snap-3d-nh",
                    model="compressible_neo_hookean",
                    properties={
                        "elastic_modulus": CanonicalQuantity(e_mpa, Unit.MPA),
                        "poisson_ratio": CanonicalQuantity(nu, Unit.ONE),
                    },
                )

        ctx.check_dofs(len(mesh.nodes) * 3)
        ctx.consume_fem_solves(1)
        req = FemRequest3D(
            request_id=str(args.get("request_id", "harness-snap-3d")),
            mesh=mesh,
            material=mat,
            dirichlet_bcs=(
                DirichletBC3D("clamp", clamp_tags, ("x", "y", "z"), (0.0, 0.0, 0.0)),
            ),
            traction_bcs=(TractionBC3D("tip", load_tags, (tx, ty, tz)),),
            load_steps=int(args.get("load_steps", 2)),
            solver_tolerance=float(args.get("solver_tolerance", 1.0e-9)),
        )
        backend = TorchFemBackend3D()
        snap_cfg = SnapSolverConfig(
            max_cycles=int(args.get("max_cycles", 25)),
            solver_tolerance=float(args.get("solver_tolerance", 1.0e-9)),
            max_consecutive_rejections=int(args.get("max_consecutive_rejections", 2)),
        )
        proposer = None
        cold_iters: int | None = None
        if bool(args.get("compare_cold", False)):
            cold = backend.solve(req)
            cold_iters = cold.total_newton_iterations
            u_ref = cold.nodal_displacement.reshape(-1)
            proposer = OperatorTargetProposer(
                target=lambda lf: float(lf) * (0.9 * u_ref),
                proposer_id="harness-surrogate-target",
            )
        res = backend.solve(req, snap_proposer=proposer, snap_config=snap_cfg)
        doc = res.summary_document()
        doc["material_model"] = mat.model
        if cold_iters is not None:
            doc["cold_newton_iterations"] = cold_iters
        out_rel = str(args.get("output_relpath", "snap_3d_report.json"))
        out_path = ctx.resolve_path(out_rel)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
        ctx.record_artifact(out_path)
        ctx.set_receipt(res.result_hash)
        return {
            "converged": res.converged,
            "reason": res.reason,
            "convergence": doc.get("convergence"),
            "material_model": mat.model,
            "total_newton_iterations": res.total_newton_iterations,
            "cold_newton_iterations": cold_iters,
            "max_displacement_mm": res.max_displacement_mm,
            "peak_von_mises_mpa": res.peak_von_mises_mpa,
            "snap_stats": None if res.snap_stats is None else dict(res.snap_stats),
            "artifact_paths": [out_rel],
        }

    reg.register(
        CapabilitySpec(
            name="fem.solve_snap_3d",
            domain=CapabilityDomain.FEM,
            summary="Solve 3D nonlinear finite-strain FEM using SNAP safeguarded neural preconditioning.",
            description=(
                "Executes Safeguarded Neurally-Accelerated Preconditioning (SNAP, arXiv:2610.38790) "
                "on either a workspace CAD mesh or brick TET4/TET10 solid with active PANN support, "
                "Armijo/det(F) guards, and adaptive classical cooldown."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "workspace_dir": {"type": "string"},
                    "material_artifact": {"type": "string"},
                    "use_active_material": {"type": "boolean"},
                    "request_id": {"type": "string"},
                    "lx_mm": {"type": "number", "exclusiveMinimum": 0},
                    "ly_mm": {"type": "number", "exclusiveMinimum": 0},
                    "lz_mm": {"type": "number", "exclusiveMinimum": 0},
                    "nx": {"type": "integer", "minimum": 1, "maximum": 12},
                    "ny": {"type": "integer", "minimum": 1, "maximum": 12},
                    "nz": {"type": "integer", "minimum": 1, "maximum": 12},
                    "element_order": {"type": "integer", "enum": [1, 2]},
                    "youngs_modulus_mpa": {"type": "number", "exclusiveMinimum": 0},
                    "poisson_ratio": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 0.49,
                    },
                    "traction_x_mpa": {"type": "number"},
                    "traction_y_mpa": {"type": "number"},
                    "traction_z_mpa": {"type": "number"},
                    "load_steps": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 100,
                        "default": 2,
                    },
                    "max_cycles": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 200,
                        "default": 25,
                    },
                    "solver_tolerance": {"type": "number", "exclusiveMinimum": 0},
                    "max_consecutive_rejections": {"type": "integer", "minimum": 1},
                    "compare_cold": {"type": "boolean"},
                    "output_relpath": {"type": "string"},
                },
                "additionalProperties": False,
            },
            output_schema=NONLINEAR_SOLVE_OUTPUT,
            cost_class=CostClass.SOLVER_ORACLE,
            tags=("fem", "3d", "snap", "preconditioning", "safeguarded"),
        ),
        _solve_snap_3d,
    )

    def _admit_neural_pann(
        ctx: HarnessContext, args: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        from piginot.contracts import canonical_json_bytes
        from piginot.materials import (
            PolyconvexNeuralConfig,
            PolyconvexNeuralMaterial,
            export_material_artifact,
            load_material_artifact,
            neural_material_for,
            register_neural_material,
        )
        from piginot.materials.admission import admit
        from piginot.materials.fem_admission import check_fem
        from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace

        artifact_rel = args.get("artifact_path")
        if not (isinstance(artifact_rel, str) and artifact_rel.strip()):
            active_art = ctx.state_kv.get("active_material_artifact")
            if isinstance(active_art, str) and active_art.strip():
                artifact_rel = active_art

        saved_rel: str | None = None
        if isinstance(artifact_rel, str) and artifact_rel.strip():
            art_path = ctx.resolve_path(artifact_rel)
            spec, _ = load_material_artifact(art_path, material_name="harness-pann")
            mat_opt = neural_material_for(spec.model)
            assert mat_opt is not None
            mat = mat_opt
            saved_rel = ctx.relative_path(art_path)
        else:
            hidden = tuple(int(v) for v in args.get("hidden_dims", [8, 8]))
            cfg = PolyconvexNeuralConfig(
                hidden_dims=hidden,
                initial_shear_mpa=float(args.get("initial_shear_mpa", 3.0)),
                initial_bulk_mpa=float(args.get("initial_bulk_mpa", 10.0)),
                seed=int(args.get("seed", 0)),
            )
            mat = PolyconvexNeuralMaterial(cfg)
            saved_rel = str(args.get("save_relpath", "neural_pann.safetensors"))
            export_material_artifact(
                mat,
                ctx.resolve_path(saved_rel),
                base_dir=ctx.workspace_root,
                material_name="harness-pann",
            )
            spec = mat.to_material_spec("harness-pann")

        register_neural_material(mat)
        lo = float(args.get("stretch_min", 0.7))
        hi = float(args.get("stretch_max", 1.45))
        rep = admit(
            spec,
            stretch_range=(lo, hi),
            samples=int(args.get("samples", 200)),
            grid=int(args.get("grid", 8)),
            seed=0,
        )
        doc = rep.document()
        if bool(args.get("include_check8_mms", False)):
            mms = check_fem(spec)
            doc["check8_mms"] = mms.document()
            doc["passed"] = bool(doc["passed"] and mms.passed)
        admission_sha = hashlib.sha256(canonical_json_bytes(doc)).hexdigest()
        doc["admission_sha256"] = admission_sha

        out_rel = str(args.get("output_relpath", "pann_admission_report.json"))
        out_path = ctx.resolve_path(out_rel)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
        ctx.record_artifact(out_path)

        ws_rel = args.get("workspace_dir", ctx.state_kv.get("last_3d_workspace"))
        active_rel = saved_rel
        if isinstance(ws_rel, str) and ws_rel.strip():
            ws = Workbench3DWorkspace(ctx.resolve_path(ws_rel))
            if ws.root.is_dir():
                ws.save_active_material(
                    mat,
                    material_name=mat.model_name,
                    admission_passed=bool(doc["passed"]),
                    admission_sha256=admission_sha,
                )
                active_rel = ctx.relative_path(ws.active_material_path)
                ctx.record_artifact(ws.active_material_path)

        if active_rel is not None:
            ctx.state_kv["active_material_artifact"] = active_rel
            ctx.state_kv["active_material_model"] = mat.model_name
            ctx.state_kv["active_material_admitted"] = bool(doc["passed"])
        ctx.set_receipt(admission_sha)

        artifacts = [out_rel] if saved_rel is None else [saved_rel, out_rel]
        return {
            "model_name": mat.model_name,
            "content_hash": mat.content_hash,
            "passed": doc["passed"],
            "admission_sha256": admission_sha,
            "active_material_artifact": active_rel,
            "admission": doc,
            "artifact_paths": artifacts,
        }

    reg.register(
        CapabilitySpec(
            name="materials.admit_neural_pann",
            domain=CapabilityDomain.INGEST_VALIDATE,
            summary="Verify a finite-strain Polyconvex Neural Material (PANN) through FormaMech's Material Admission Gate.",
            description=(
                "Authenticates a tamper-checked safetensors/manifest PANN (or active session material) "
                "and runs Checks 1-7 plus optional Check 8 P2 FEM MMS convergence, activating the "
                "admitted material for downstream FEM, operator training, and serving."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "workspace_dir": {"type": "string"},
                    "artifact_path": {"type": "string"},
                    "save_relpath": {"type": "string"},
                    "output_relpath": {"type": "string"},
                    "hidden_dims": {
                        "type": "array",
                        "items": {"type": "integer", "minimum": 2},
                        "minItems": 1,
                    },
                    "initial_shear_mpa": {"type": "number", "exclusiveMinimum": 0},
                    "initial_bulk_mpa": {"type": "number", "exclusiveMinimum": 0},
                    "stretch_min": {
                        "type": "number",
                        "exclusiveMinimum": 0,
                        "maximum": 0.99,
                    },
                    "stretch_max": {"type": "number", "minimum": 1.01},
                    "samples": {"type": "integer", "minimum": 16, "maximum": 2000},
                    "grid": {"type": "integer", "minimum": 4, "maximum": 16},
                    "include_check8_mms": {"type": "boolean"},
                    "seed": {"type": "integer"},
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("materials", "pann", "polyconvex", "admission"),
        ),
        _admit_neural_pann,
    )

    def _discover_neural_femu(
        ctx: HarnessContext, args: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        from piginot.contracts import CanonicalQuantity, MaterialSpec, Unit
        from piginot.fem.backend_3d import DirichletBC3D
        from piginot.geometry import make_brick_tet4_mesh
        from piginot.materials import (
            PolyconvexNeuralConfig,
            export_material_artifact,
            register_neural_material,
        )
        from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace
        from piginot.validation.contracts import CouponRole
        from piginot.validation.femu_hyperreduced import (
            FemuHyperreducedConfig,
            StructuralObservation,
            build_discretization_3d,
            discover_neural_material_femu,
            solve_fom_structural,
        )

        ws_rel = args.get("workspace_dir", ctx.state_kv.get("last_3d_workspace"))
        ws_opt: Workbench3DWorkspace | None = None
        if isinstance(ws_rel, str) and ws_rel.strip():
            ws_cand = Workbench3DWorkspace(ctx.resolve_path(ws_rel))
            if ws_cand.root.is_dir():
                ws_opt = ws_cand

        use_ws_mesh = bool(args.get("use_workspace_mesh", False))
        if use_ws_mesh and ws_opt is not None:
            ws_mesh = ws_opt.load_mesh()
            ws_prev = ws_opt.load_preview()
            if ws_mesh is None or ws_prev is None:
                raise FileNotFoundError(
                    f"use_workspace_mesh=True requested but no 3D mesh in {ws_opt.root}"
                )
            bbox = ws_prev["bbox_classification"]
            mesh = ws_mesh
            clamp_tags = tuple(bbox["x_min"])
            pull_tags = tuple(bbox["x_max"])
        else:
            nx = int(args.get("nx", 3))
            ny = int(args.get("ny", 2))
            nz = int(args.get("nz", 2))
            mesh = make_brick_tet4_mesh(12.0, 4.0, 4.0, nx=nx, ny=ny, nz=nz)
            clamp_tags = ("x_min",)
            pull_tags = ("x_max",)

        disc = build_discretization_3d(
            mesh,
            (
                DirichletBC3D("clamp", clamp_tags, ("x", "y", "z"), (0.0, 0.0, 0.0)),
                DirichletBC3D("pull", pull_tags, ("x", "y"), (2.0, -0.5)),
            ),
        )

        obs_path_raw = args.get("observations_path")
        if isinstance(obs_path_raw, str) and obs_path_raw.strip():
            obs_payload = json.loads(
                ctx.resolve_path(obs_path_raw).read_text(encoding="utf-8")
            )
            obs_items = (
                obs_payload.get("observations", obs_payload)
                if isinstance(obs_payload, dict)
                else obs_payload
            )
            observations = tuple(
                StructuralObservation(
                    specimen_id=str(o["specimen_id"]),
                    role=CouponRole(str(o["role"])),
                    load_factors=tuple(float(v) for v in o["load_factors"]),
                    observed_node_indices=tuple(
                        int(i) for i in o["observed_node_indices"]
                    ),
                    observed_displacements_mm=np.asarray(
                        o["observed_displacements_mm"], dtype=np.float64
                    ),
                    displacement_std_mm=float(o.get("displacement_std_mm", 0.05)),
                    reaction_bc_names=tuple(
                        str(n) for n in o.get("reaction_bc_names", ())
                    ),
                    observed_reactions_n=(
                        None
                        if o.get("observed_reactions_n") is None
                        else np.asarray(o["observed_reactions_n"], dtype=np.float64)
                    ),
                    reaction_std_n=float(o.get("reaction_std_n", 0.5)),
                    is_physical_experiment=bool(o.get("is_physical_experiment", False)),
                )
                for o in obs_items
            )
        else:
            target_model = str(args.get("synthetic_target_model", "mooney_rivlin"))
            if target_model == "yeoh":
                gt_spec = MaterialSpec(
                    name="synthetic-yeoh",
                    model="yeoh",
                    properties={
                        "c10": CanonicalQuantity(1.4, Unit.MPA),
                        "c20": CanonicalQuantity(0.2, Unit.MPA),
                        "c30": CanonicalQuantity(0.05, Unit.MPA),
                        "bulk_modulus": CanonicalQuantity(12.0, Unit.MPA),
                    },
                )
            else:
                gt_spec = MaterialSpec(
                    name="synthetic-mooney-rivlin",
                    model="mooney_rivlin",
                    properties={
                        "c10": CanonicalQuantity(1.2, Unit.MPA),
                        "c01": CanonicalQuantity(0.45, Unit.MPA),
                        "bulk_modulus": CanonicalQuantity(12.0, Unit.MPA),
                    },
                )

            cal_lf = (0.4, 0.75, 1.0)
            hold_lf = (0.6, 1.15)
            u_cal, r_cal = solve_fom_structural(disc, gt_spec, cal_lf)
            u_hold, r_hold = solve_fom_structural(disc, gt_spec, hold_lf)
            obs_nodes = tuple(range(disc.n_nodes))
            observations = (
                StructuralObservation(
                    specimen_id="synthetic-3d-cal",
                    role=CouponRole.CALIBRATION,
                    load_factors=cal_lf,
                    observed_node_indices=obs_nodes,
                    observed_displacements_mm=np.stack(
                        [u.reshape(disc.n_nodes, 3) for u in u_cal], axis=0
                    ),
                    displacement_std_mm=0.05,
                    reaction_bc_names=("pull",),
                    observed_reactions_n=np.stack([[r["pull"]] for r in r_cal], axis=0),
                    reaction_std_n=0.5,
                    is_physical_experiment=False,
                ),
                StructuralObservation(
                    specimen_id="synthetic-3d-hold",
                    role=CouponRole.VALIDATION_HOLDOUT,
                    load_factors=hold_lf,
                    observed_node_indices=obs_nodes,
                    observed_displacements_mm=np.stack(
                        [u.reshape(disc.n_nodes, 3) for u in u_hold], axis=0
                    ),
                    displacement_std_mm=0.05,
                    reaction_bc_names=("pull",),
                    observed_reactions_n=np.stack(
                        [[r["pull"]] for r in r_hold], axis=0
                    ),
                    reaction_std_n=0.5,
                    is_physical_experiment=False,
                ),
            )

        cfg = FemuHyperreducedConfig(
            pann_config=PolyconvexNeuralConfig(
                hidden_dims=(8, 8),
                initial_shear_mpa=2.0,
                initial_bulk_mpa=8.0,
                initial_icnn_scale=0.04,
                seed=int(args.get("seed", 0)),
            ),
            max_pod_modes=int(args.get("max_pod_modes", 6)),
            adam_steps=int(args.get("adam_steps", 25)),
            lbfgs_steps=int(args.get("lbfgs_steps", 12)),
            enrichment_interval=int(args.get("enrichment_interval", 12)),
            run_admission_check=bool(args.get("run_admission_check", True)),
        )
        res = discover_neural_material_femu(disc, observations, config=cfg)
        register_neural_material(res.material)

        adm_passed = (
            None if res.admission_report is None else bool(res.admission_report.passed)
        )
        mat_rel = str(args.get("material_relpath", "discovered_pann.safetensors"))
        mat_path = ctx.resolve_path(mat_rel)
        export_material_artifact(
            res.material,
            mat_path,
            base_dir=ctx.workspace_root,
            material_name=res.material.model_name,
            admission_passed=adm_passed,
        )
        ctx.record_artifact(mat_path)

        active_art_rel = mat_rel
        if ws_opt is not None:
            ws_opt.save_active_material(
                res.material,
                material_name=res.material.model_name,
                weights_filename="discovered_pann.safetensors",
                admission_passed=adm_passed,
                metadata={"femu_result_sha256": res.result_sha256},
            )
            active_art_rel = ctx.relative_path(ws_opt.active_material_path)
            ctx.record_artifact(ws_opt.active_material_path)

        ctx.state_kv["active_material_artifact"] = active_art_rel
        ctx.state_kv["active_material_model"] = res.material.model_name
        ctx.state_kv["active_material_admitted"] = bool(adm_passed)

        dossier_rel = str(args.get("dossier_relpath", "femu_discovery_dossier.json"))
        dossier_doc = {
            **res.document(),
            "material_model": res.material.model_name,
            "result_sha256": res.result_sha256,
            "active_material_artifact": active_art_rel,
        }
        d_path = ctx.resolve_path(dossier_rel)
        d_path.parent.mkdir(parents=True, exist_ok=True)
        d_path.write_text(json.dumps(dossier_doc, indent=2), encoding="utf-8")
        ctx.record_artifact(d_path)
        ctx.set_receipt(res.result_sha256)
        return {
            **dossier_doc,
            "artifact_paths": [mat_rel, dossier_rel],
        }

    reg.register(
        CapabilitySpec(
            name="validate.discover_neural_femu",
            domain=CapabilityDomain.INGEST_VALIDATE,
            summary="Discover a finite-strain Polyconvex Neural Material via adaptive POD + ESCW hyperreduced FEMU.",
            description=(
                "Runs intrusive POD + positive-weight ESCW hyperreduction with exact reduced "
                "adjoint sensitivities (arXiv:2610.31322), verifies full-order FEM holdout "
                "accuracy, executes the Material Admission Gate, activates the discovered PANN "
                "in the session/workspace, and enforces ASME V&V 10 epistemic tier caps."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "workspace_dir": {"type": "string"},
                    "use_workspace_mesh": {"type": "boolean"},
                    "observations_path": {"type": "string"},
                    "synthetic_target_model": {
                        "type": "string",
                        "enum": ["mooney_rivlin", "yeoh"],
                    },
                    "nx": {"type": "integer", "minimum": 2, "maximum": 8},
                    "ny": {"type": "integer", "minimum": 1, "maximum": 6},
                    "nz": {"type": "integer", "minimum": 1, "maximum": 6},
                    "max_pod_modes": {"type": "integer", "minimum": 1, "maximum": 20},
                    "adam_steps": {"type": "integer", "minimum": 1, "maximum": 200},
                    "lbfgs_steps": {"type": "integer", "minimum": 0, "maximum": 50},
                    "enrichment_interval": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 100,
                    },
                    "run_admission_check": {"type": "boolean"},
                    "material_relpath": {"type": "string"},
                    "dossier_relpath": {"type": "string"},
                    "seed": {"type": "integer"},
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.TRAINING_JOB,
            tags=("femu", "hyperreduction", "escw", "pod", "pann", "inverse", "vv10"),
        ),
        _discover_neural_femu,
    )


def _register_v9_picp_and_trust_capabilities(reg: CapabilityRegistry) -> None:
    """Register PI-CP and model-agnostic external surrogate qualification capabilities."""

    def _qualify_external_picp(
        ctx: HarnessContext, args: Mapping[str, Any]
    ) -> dict[str, Any]:
        from piginot.contracts.canonical import strict_json_loads
        from piginot.qualify.external import qualify_external_from_document

        in_path_arg = args.get("input_path")
        inline_doc = args.get("document")
        if (in_path_arg is None) == (inline_doc is None):
            raise ValueError("provide exactly one of input_path or document")

        if in_path_arg is not None:
            src_p = ctx.resolve_path(str(in_path_arg))
            raw_doc = strict_json_loads(src_p.read_text(encoding="utf-8"))
            if not isinstance(raw_doc, Mapping):
                raise ValueError("input_path must contain a JSON object")
            payload: Mapping[str, Any] = raw_doc
        else:
            assert isinstance(inline_doc, Mapping)
            payload = inline_doc

        dossier = qualify_external_from_document(payload)
        ctx.set_receipt(dossier.dossier_sha256)

        out_dir_arg = args.get("output_dir")
        emitted: dict[str, str] = {}
        if out_dir_arg is not None:
            out_dir = ctx.resolve_path(str(out_dir_arg))
            json_p, md_p = dossier.save(out_dir)
            emitted["json_path"] = ctx.record_artifact(json_p)
            emitted["markdown_path"] = ctx.record_artifact(md_p)

        return {
            "verdict": dossier.verdict.value,
            "qualified": dossier.qualified,
            "granted_claim_level": dossier.granted_claim_level.value,
            "dossier_sha256": dossier.dossier_sha256,
            "picp_calibration": dossier.picp_calibration.document(),
            "picp_holdout": dossier.picp_holdout.document(),
            "checks": [c.document() for c in dossier.checks],
            "epistemic_assurance": dict(dossier.epistemic_assurance),
            "amortization": (
                None
                if dossier.amortization is None
                else dossier.amortization.document()
            ),
            "artifacts": emitted,
        }

    reg.register(
        CapabilitySpec(
            name="validate.qualify_external_picp",
            domain=CapabilityDomain.INGEST_VALIDATE,
            summary="Qualify any external surrogate via PI-CP and emit a 6-layer ASME V&V 10 / VVUQ-70 dossier.",
            description=(
                "Fits PDE-residual-weighted split conformal prediction (PI-CP), evaluates blind "
                "holdout coverage, spatial adaptivity (width_cv), draft SAE ARP6983 / ED-324 conservative shifts, "
                "FEM fallback rate, and honest N* economics, and emits a SHA-256 hash-pinned dossier."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "input_path": {"type": "string"},
                    "document": {"type": "object"},
                    "output_dir": {"type": "string"},
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=(
                "picp",
                "conformal",
                "uq",
                "qualify",
                "external",
                "vvuq70",
                "arp6983",
                "ed324",
                "as6983",
                "vv10",
            ),
        ),
        _qualify_external_picp,
    )


def register_capabilities(reg: CapabilityRegistry) -> None:
    """Register all snap_femu_trust capabilities into ``reg``."""
    _register_v8_snap_and_femu_capabilities(reg)
    _register_v9_picp_and_trust_capabilities(reg)
    register_outside_model(reg)


__all__ = ("register_capabilities",)
