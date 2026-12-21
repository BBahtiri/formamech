"""Handlers for CAD geometry preparation, hierarchy, convergence, and adaptation."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from piginot.cad.configuration import prepare_campaign
from piginot.cad.mesh_policy import MeshPolicy
from piginot.cad.project import (
    build_project_hierarchy,
    evaluate_project_geometry_convergence,
    inspect_geometry,
    prepare_geometry,
)
from piginot.cad.resource import load_geometry_resource
from piginot.contracts import MaterialSpec, Quantity, Unit
from piginot.reference_solvers import ReferenceSolverUnavailableError


def _run_cad_adapt(args: argparse.Namespace) -> tuple[dict[str, Any], int]:
    """Adapt a pretrained ``BoundaryEnergyOperator`` to a CAD project via LoRA."""
    import torch

    from piginot.lifting import AffineDirichletLifting
    from piginot.objectives.energy import PotentialEnergyConfig, TriangleDomain
    from piginot.operators import (
        AdaptationPlan,
        AdaptationStatus,
        BoundaryRoleMap,
        GeometryTokenizer,
        LowRankAdapterConfig,
        adapt_boundary_operator_energy,
        boundary_energy_module_digest,
        load_boundary_operator_checkpoint,
        load_geometry_ood_detector,
        save_geometry_adapter,
    )

    project_manifest = Path(args.project) / "geometry.json"
    raw = project_manifest.read_bytes()
    resource = load_geometry_resource(project_manifest, hashlib.sha256(raw).hexdigest())
    mesh = resource.mesh(1)

    cfg_doc = json.loads(Path(args.config).read_text(encoding="utf-8"))
    roles = BoundaryRoleMap(dict(cfg_doc["boundary_roles"]))
    base_op = load_boundary_operator_checkpoint(Path(args.checkpoint))
    tok = GeometryTokenizer(
        subdivisions_per_facet=int(cfg_doc.get("subdivisions_per_facet", 1))
    )
    ood_report = None
    if args.ood_detector is not None:
        detector = load_geometry_ood_detector(Path(args.ood_detector))
        ood_report = detector.score(mesh, roles, tokenizer=tok)

    dtype = next(base_op.parameters()).dtype
    batch = tok.tokenize_batch([(mesh, roles)], dtype=dtype)
    domain = TriangleDomain(
        vertices=torch.tensor(mesh.nodes, dtype=dtype),
        cells=torch.tensor(mesh.cells, dtype=torch.int64),
    )

    mat_doc = cfg_doc["material"]
    material = MaterialSpec(
        name=str(mat_doc.get("name", "cad-adapt-material")),
        model=str(mat_doc.get("model", "compressible_neo_hookean")),
        properties={
            str(k): Quantity(float(v["value"]), Unit(str(v["unit"]))).to_canonical()
            for k, v in mat_doc["properties"].items()
        },
    )
    strain = float(cfg_doc.get("nominal_strain", 0.10))
    origin_x = float(batch.frame.origin[0, 0].item())
    origin_y = float(batch.frame.origin[0, 1].item())
    extent_x = float(batch.frame.extent[0, 0].item())
    extent_y = float(batch.frame.extent[0, 1].item())

    def _lift(q: torch.Tensor) -> AffineDirichletLifting:
        sx = (q[..., 0] - origin_x) / extent_x
        sy = (q[..., 1] - origin_y) / extent_y
        offset = torch.stack(
            (strain * (q[..., 0] - origin_x), torch.zeros_like(sy)), dim=-1
        )
        scale = torch.stack((4.0 * sx * (1.0 - sx), sy), dim=-1)
        return AffineDirichletLifting(offset=offset, scale=scale)

    param_vals = [float(v) for v in cfg_doc.get("parameter_vector", [0.0])]
    params_t = torch.tensor([param_vals], dtype=dtype)
    ad_doc = dict(cfg_doc.get("adapter", {}))
    if "target_substrings" in ad_doc:
        ad_doc["target_substrings"] = tuple(ad_doc["target_substrings"])
    adapter_cfg = LowRankAdapterConfig(**ad_doc)
    en_doc = dict(cfg_doc.get("energy", {}))
    energy_cfg = PotentialEnergyConfig(**en_doc)
    plan = AdaptationPlan(
        base_model_digest=boundary_energy_module_digest(base_op),
        target_mesh_id=mesh.mesh_id,
        adapter_config=adapter_cfg,
        energy_config=energy_cfg,
        ood_report=ood_report,
    )
    adapted_op, adapt_res = adapt_boundary_operator_energy(
        base_op,
        plan=plan,
        domain=domain,
        boundary_xy=batch.boundary_xy,
        boundary_normals=batch.boundary_normals,
        boundary_features=batch.boundary_features,
        boundary_weights=batch.weights,
        boundary_mask=batch.mask,
        frame=batch.frame,
        parameters=params_t,
        lifting=_lift,
        material=material,
    )
    if adapted_op is None or adapt_res.status is not AdaptationStatus.COMPLETED:
        return (
            {
                "status": adapt_res.status.value,
                "reason": adapt_res.reason,
                "result": adapt_res.document(),
                "ood_report": None if ood_report is None else ood_report.document(),
                "claim_level": "NOT_VERIFIED",
            },
            2,
        )
    manifest = save_geometry_adapter(
        Path(args.output),
        adapted_operator=adapted_op,
        result=adapt_res,
        ood_report=ood_report,
    )
    return manifest, 0


def _run_cad_parametric(args: argparse.Namespace) -> tuple[dict[str, Any], int]:
    """Handle ``formamech cad parametric init|sample|train|predict|qualify`` (M4)."""
    from piginot.cad.parametric import (
        ParametricCadSpec,
        default_holed_plate_spec,
        default_notched_bracket_spec,
        init_parametric_project,
        load_parametric_project,
        sample_parametric_cad_doe,
    )
    from piginot.cad.parametric_adapter import (
        ParametricPhysicsConfig,
        ParametricTrainingConfig,
        load_parametric_bundle,
        predict_parametric_cad,
        qualify_parametric_bundle,
        save_parametric_bundle,
        train_parametric_cad_surrogate,
    )
    from piginot.contracts import canonical_json_bytes

    action = str(args.parametric_command)
    if action == "init":
        if args.spec is not None:
            raw = json.loads(Path(args.spec).read_text(encoding="utf-8"))
            spec = ParametricCadSpec.from_document(raw)
        elif args.template == "holed-plate":
            spec = default_holed_plate_spec(mesh_size_mm=float(args.mesh_size_mm))
        else:
            spec = default_notched_bracket_spec(mesh_size_mm=float(args.mesh_size_mm))
        manifest = init_parametric_project(
            spec, Path(args.output), verify_nominal=not bool(args.no_verify_nominal)
        )
        return manifest, 0

    if action == "sample":
        spec = load_parametric_project(Path(args.project))
        out_dir = Path(args.output)
        out_dir.mkdir(parents=True, exist_ok=True)
        doe = sample_parametric_cad_doe(
            spec,
            count=int(args.count),
            seed_offset=int(args.seed_offset),
            step_dir=out_dir / "steps" if bool(args.write_steps) else None,
        )
        doc = {**doe.document(), "report_hash": doe.report_hash}
        (out_dir / "doe-manifest.json").write_bytes(canonical_json_bytes(doc) + b"\n")
        return doc, 0

    if action == "train":
        spec = load_parametric_project(Path(args.project))
        physics = (
            ParametricPhysicsConfig.from_document(
                json.loads(Path(args.physics).read_text(encoding="utf-8"))
            )
            if args.physics is not None
            else ParametricPhysicsConfig()
        )
        doe = sample_parametric_cad_doe(
            spec,
            count=int(args.count),
            seed_offset=int(args.seed_offset),
        )
        t_cfg = ParametricTrainingConfig(
            epochs=int(args.epochs),
            learning_rate=float(args.learning_rate),
            points_per_cell=int(args.points_per_cell),
            seed=int(args.seed),
            use_fem_supervision=bool(args.supervise),
        )
        bundle = train_parametric_cad_surrogate(
            spec, physics, doe.instances, config=t_cfg
        )
        manifest = save_parametric_bundle(bundle, Path(args.output))
        return manifest, 0

    if action == "predict":
        bundle = load_parametric_bundle(Path(args.bundle))
        params_doc = json.loads(Path(args.cad_params).read_text(encoding="utf-8"))
        if not isinstance(params_doc, dict):
            raise ValueError(
                "cad-params JSON must be an object mapping parameter names"
            )
        params_map = {str(k): float(v) for k, v in params_doc.items()}
        report = predict_parametric_cad(bundle, parameters=params_map, mode=args.mode)
        doc = {**report.document(), "report_hash": report.report_hash}
        if args.output is not None:
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output).write_bytes(canonical_json_bytes(doc) + b"\n")
        return doc, (0 if report.accepted else 2)

    if action == "qualify":
        bundle = load_parametric_bundle(Path(args.bundle))
        q_report = qualify_parametric_bundle(
            bundle,
            holdout_count=int(args.count),
            seed_offset=int(args.seed_offset),
            max_mean_displacement_rel_l2=float(args.max_disp_error),
            max_mean_reaction_rel_error=float(args.max_reaction_error),
            output_path=None if args.output is None else Path(args.output),
        )
        doc = {**q_report.document(), "manifest_hash": q_report.manifest_hash}
        return doc, (0 if q_report.passed else 2)

    raise ValueError(f"unknown parametric CAD command: {action}")


def _run_cad_parametric_3d(args: argparse.Namespace) -> tuple[dict[str, Any], int]:
    """Handle ``formamech cad parametric-3d sample|train|predict|qualify|discretization``."""
    from piginot.cad.parametric_3d import (
        default_holed_block_3d_spec,
        default_l_bracket_3d_spec,
        default_mounting_lug_3d_spec,
        sample_parametric_cad_3d_doe,
    )
    from piginot.contracts import canonical_json_bytes
    from piginot.training.parametric_3d_engine import (
        Parametric3DPhysicsConfig,
        Parametric3DTrainingConfig,
        load_parametric_3d_bundle,
        predict_parametric_3d,
        qualify_parametric_3d_bundle,
        save_parametric_3d_bundle,
        train_parametric_3d_operator,
    )

    action = str(args.parametric_3d_command)

    def _spec_for_template(tmpl: str, mesh_size: float) -> Any:
        if tmpl == "l-bracket":
            return default_l_bracket_3d_spec(mesh_size_mm=mesh_size)
        if tmpl == "mounting-lug":
            return default_mounting_lug_3d_spec(mesh_size_mm=mesh_size)
        return default_holed_block_3d_spec(mesh_size_mm=mesh_size)

    if action == "sample":
        spec = _spec_for_template(str(args.template), float(args.mesh_size_mm))
        out_dir = Path(args.output)
        out_dir.mkdir(parents=True, exist_ok=True)
        doe = sample_parametric_cad_3d_doe(
            spec, count=int(args.count), seed_offset=int(args.seed_offset)
        )
        doc = {**doe.document(), "report_hash": doe.report_hash}
        (out_dir / "doe-3d-manifest.json").write_bytes(
            canonical_json_bytes(doc) + b"\n"
        )
        return doc, 0

    if action == "train":
        spec = _spec_for_template(str(args.template), float(args.mesh_size_mm))
        doe = sample_parametric_cad_3d_doe(spec, count=int(args.count), seed_offset=1)
        mat_art = getattr(args, "material_artifact", None)
        if mat_art is not None:
            from piginot.materials import load_material_artifact

            mat_spec, _ = load_material_artifact(Path(mat_art))
            physics_cfg = Parametric3DPhysicsConfig.from_material_spec(mat_spec)
        else:
            physics_cfg = Parametric3DPhysicsConfig()
        training = Parametric3DTrainingConfig(
            epochs=int(args.epochs),
            use_fem_supervision=bool(args.supervise),
        )
        bundle = train_parametric_3d_operator(
            spec, physics_cfg, doe.instances, training_config=training
        )
        manifest = save_parametric_3d_bundle(
            bundle, Path(args.output), training=training
        )
        return manifest, 0

    if action == "predict":
        from piginot.reference_solvers import resolve_reference_solver
        from piginot.training.parametric_3d_bundle_info import (
            RedTeamReportInvalid,
            certified_check_policy,
            fence_containing,
            read_red_team,
        )

        bundle = load_parametric_3d_bundle(Path(args.bundle))
        raw = json.loads(Path(args.cad_params).read_text(encoding="utf-8"))
        params = {str(k): float(v) for k, v in raw.items()}
        # Only an exact solve rests on a reference solver; the others never run one.
        reference = (
            resolve_reference_solver(getattr(args, "reference_solver", None))
            if args.mode == "exact"
            else None
        )
        if reference is not None:
            reference.require_material_model(bundle.physics.material_model)
        error_tolerance = getattr(args, "error_tolerance", None)
        no_escalate = bool(getattr(args, "no_escalate", False))
        if args.mode != "certified" and (error_tolerance is not None or no_escalate):
            raise ValueError(
                "--error-tolerance and --no-escalate apply to --mode certified only"
            )
        tolerance: float | None = None
        tolerance_source: str | None = None
        escalate_because: str | None = None
        if args.mode == "certified":
            # The same rule as the harness: the caller's tolerance, else the red
            # team's, else the default; a design inside a red-team fence goes to FEM.
            fences_unknown = False
            try:
                red_team, _ = read_red_team(
                    Path(args.bundle), bundle_hash=bundle.bundle_hash
                )
            except RedTeamReportInvalid:
                red_team, fences_unknown = None, True
            fence = fence_containing(red_team, params)
            tolerance, tolerance_source, escalate_because = certified_check_policy(
                red_team, fence, error_tolerance, fences_unknown=fences_unknown
            )
        rep = predict_parametric_3d(
            bundle,
            params,
            mode=args.mode,
            snap_mode=str(getattr(args, "snap", "auto")),
            backend=None if reference is None else reference.backend,
            escalate=not no_escalate,
            dwr_tolerance=tolerance,
            escalate_because=escalate_because,
        )
        doc = {
            **rep.document(),
            **(
                {}
                if tolerance_source is None
                else {"error_tolerance_source": tolerance_source}
            ),
            "material_model": bundle.physics.material_model,
            "snap_stats": (
                None
                if rep.fem_result is None or rep.fem_result.snap_stats is None
                else dict(rep.fem_result.snap_stats)
            ),
            "report_hash": rep.report_hash,
        }
        if args.output is not None:
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output).write_bytes(canonical_json_bytes(doc) + b"\n")
        return doc, (0 if rep.accepted else 2)

    if action == "qualify":
        from piginot.reference_solvers import resolve_reference_solver

        bundle = load_parametric_3d_bundle(Path(args.bundle))
        # The solver is resolved before any solve is spent: one that is missing, or
        # that can not express this bundle's material, is refused with the reason.
        reference = resolve_reference_solver(getattr(args, "reference_solver", None))
        reference.require_material_model(bundle.physics.material_model)
        q_rep = qualify_parametric_3d_bundle(
            bundle,
            holdout_count=int(args.count),
            max_mean_displacement_rel_l2=float(args.max_disp_error),
            backend=reference.backend,
            max_peak_stress_rel_error=getattr(args, "max_peak_stress_error", None),
        )
        doc = {**q_rep.document(), "manifest_hash": q_rep.manifest_hash}
        # Beside the bundle, so `export fmu`, the harness and the Workbench all see
        # the claim this run earned (a failed run is recorded too).
        from piginot.training.parametric_3d_bundle_info import write_qualification

        write_qualification(Path(args.bundle), q_rep.document())
        if args.output is not None:
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output).write_bytes(canonical_json_bytes(doc) + b"\n")
        return doc, (0 if q_rep.passed else 2)

    if action == "discretization":
        from piginot.reference_solvers import resolve_reference_solver
        from piginot.training.parametric_3d_bundle_info import (
            write_discretization_check,
        )
        from piginot.training.parametric_3d_discretization import (
            DiscretizationCheckConfig,
            check_parametric_3d_discretization,
        )

        bundle = load_parametric_3d_bundle(Path(args.bundle))
        reference = resolve_reference_solver(getattr(args, "reference_solver", None))
        reference.require_material_model(bundle.physics.material_model)
        d_rep = check_parametric_3d_discretization(
            bundle,
            backend=reference.backend,
            config=DiscretizationCheckConfig(
                holdout_count=int(args.count),
                mesh_scales=tuple(float(v) for v in args.mesh_scales),
                max_surrogate_error=float(args.max_surrogate_error),
                max_surrogate_spread=float(args.max_surrogate_spread),
                max_reference_drift=float(args.max_reference_drift),
            ),
        )
        doc = {**d_rep.document(), "report_hash": d_rep.report_hash}
        # Beside the bundle, like qualification.json: `surrogate.inspect_bundle`,
        # the FMU export and the Workbench Surrogate page read it from there.
        write_discretization_check(Path(args.bundle), d_rep.document())
        if args.output is not None:
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output).write_bytes(canonical_json_bytes(doc) + b"\n")
        return doc, (0 if d_rep.passed else 2)

    if action == "red-team":
        import json as _json

        from piginot.reference_solvers import resolve_reference_solver
        from piginot.training.parametric_3d_bundle_info import (
            read_lineage,
            read_qualification,
            read_red_team,
            write_red_team,
        )
        from piginot.training.parametric_3d_red_team import (
            RedTeamConfig,
            RedTeamVerdict,
            red_team_parametric_3d,
        )

        proposed: list[dict[str, float]] = []
        if args.propose is not None:
            raw = _json.loads(Path(args.propose).read_text(encoding="utf-8"))
            if not isinstance(raw, list):
                raise ValueError("--propose must hold a JSON list of designs")
            proposed = [{str(k): float(v) for k, v in dict(d).items()} for d in raw]
        bundle = load_parametric_3d_bundle(Path(args.bundle))
        reference = resolve_reference_solver(getattr(args, "reference_solver", None))
        reference.require_material_model(bundle.physics.material_model)
        qualification, _ = read_qualification(
            Path(args.bundle), bundle_hash=bundle.bundle_hash
        )
        # Counterexamples of an earlier search of this bundle are kept; a report
        # that fails its checks refuses the search.
        previous, _ = read_red_team(Path(args.bundle), bundle_hash=bundle.bundle_hash)
        r_rep = red_team_parametric_3d(
            bundle,
            backend=reference.backend,
            qualification=qualification,
            previous=previous,
            lineage=read_lineage(Path(args.bundle)),
            config=RedTeamConfig(
                fem_budget=int(args.fem_budget),
                screen_count=int(args.screen_count),
                seed=int(args.seed),
                max_field_error=float(args.max_field_error),
                max_peak_stress_error=float(args.max_peak_stress_error),
                max_displacement_error=float(args.max_displacement_error),
                fence_half_width=float(args.fence_half_width),
                proposed_designs=tuple(proposed),
            ),
        )
        doc = {**r_rep.document(), "report_hash": r_rep.report_hash}
        # Beside the bundle, like qualification.json: predictions, the FMU export and
        # the Workbench read the fences from there.
        write_red_team(Path(args.bundle), r_rep.document())
        if args.output is not None:
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output).write_bytes(canonical_json_bytes(doc) + b"\n")
        return doc, (0 if r_rep.verdict is RedTeamVerdict.NONE_FOUND else 2)

    raise ValueError(f"unknown parametric-3d command: {action}")


def run(args: argparse.Namespace) -> int:
    try:
        if args.cad_command == "import":
            sizing = {"mesh_size_mm": args.mesh_size_mm}
            if args.mesh_policy:
                sizing = {"mesh_policy": MeshPolicy.load(args.mesh_policy)}
            result = prepare_geometry(
                args.source,
                args.output,
                unit=Unit(args.unit),
                **sizing,
            )
            if getattr(args, "hierarchy", False):
                hier = build_project_hierarchy(
                    args.output,
                    output=args.output / "hierarchy.json",
                )
                result = {
                    **result,
                    "hierarchy_path": str(args.output / "hierarchy.json"),
                    "hierarchy_hash": hier["hierarchy_hash"],
                }
        elif args.cad_command == "inspect":
            result = inspect_geometry(args.project)
        elif args.cad_command == "prepare":
            result = prepare_campaign(
                args.project,
                args.settings,
                args.output,
                execution_profile=args.execution_profile,
            )
        elif args.cad_command == "hierarchy":
            result = build_project_hierarchy(
                args.project,
                output=args.output,
                geometry_tolerance_mm=args.geometry_tolerance_mm,
            )
        elif args.cad_command == "convergence":
            result = evaluate_project_geometry_convergence(
                args.source,
                unit=Unit(args.unit),
                mesh_sizes_mm=tuple(float(v) for v in args.mesh_sizes),
                max_relative_area_change=args.max_area_change,
                max_relative_perimeter_change=args.max_perimeter_change,
                max_chord_error_mm=args.max_chord_error_mm,
                output=args.output,
            )
        elif args.cad_command == "adapt":
            result, code = _run_cad_adapt(args)
            print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
            return code
        elif args.cad_command == "parametric":
            result, code = _run_cad_parametric(args)
            print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
            return code
        elif args.cad_command == "parametric-3d":
            result, code = _run_cad_parametric_3d(args)
            print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
            return code
        elif args.cad_command == "import-3d":
            from piginot.cad.importing_3d import prepare_geometry_3d
            from piginot.geometry.mesh3d import CellType3D

            result = prepare_geometry_3d(
                args.source,
                args.output,
                unit=Unit(args.unit),
                mesh_size_mm=float(args.mesh_size_mm),
                element_type=CellType3D(args.element),
                poisson_ratio=args.poisson_ratio,
            )
        elif args.cad_command == "inspect-3d":
            from piginot.cad.importing_3d import inspect_geometry_3d

            result = inspect_geometry_3d(args.project)
        elif args.cad_command == "sample-3d":
            from piginot.cad.importing_3d import (
                generate_3d_box_step,
                generate_3d_l_bracket_step,
                generate_3d_mounting_lug_step,
            )

            tmpl = str(args.template)
            if tmpl == "box":
                out_p = generate_3d_box_step(args.output)
            elif tmpl == "l-bracket":
                out_p = generate_3d_l_bracket_step(args.output)
            else:
                out_p = generate_3d_mounting_lug_step(args.output)
            result = {"template": tmpl, "step_path": str(out_p)}
        else:
            raise ValueError(f"unknown CAD action: {args.cad_command}")
    except (
        OSError,
        ValueError,
        ImportError,
        KeyError,
        TypeError,
        ReferenceSolverUnavailableError,
    ) as error:
        print(
            json.dumps({"status": "REFUSED", "reason": str(error)}, allow_nan=False),
            file=sys.stderr,
        )
        return 2
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0
