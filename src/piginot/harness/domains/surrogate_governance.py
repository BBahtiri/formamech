"""Surrogate serving, optimization, ingestion, export, generative design, fleet, and continual qualification capabilities."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, cast

import numpy as np

from piginot.harness.contracts import CapabilityDomain, CapabilitySpec, CostClass
from piginot.harness.domains.band_checks import register_band_checks
from piginot.harness.domains.banded_answers import checks_in_ledger
from piginot.harness.domains.bundle_3d import register_bundle_3d_capabilities
from piginot.harness.domains.credibility import (
    register_capabilities as register_credibility,
)
from piginot.harness.domains.edge_export import register_edge_export_capabilities
from piginot.harness.domains.method_choice import register_method_choice
from piginot.harness.domains.part_answers import register_part_answers
from piginot.harness.domains.part_judge_teaching import register_part_judge_teaching
from piginot.harness.domains.part_judging import register_part_judging
from piginot.harness.domains.part_learning import register_part_learning
from piginot.harness.domains.reference_solver import (
    register_capabilities as register_reference_solver_capabilities,
)
from piginot.harness.domains.reference_solver import resolve_for_call
from piginot.harness.registry import CapabilityRegistry
from piginot.harness.session import HarnessContext
from piginot.reference_solvers import REFERENCE_SOLVER_IDS

if TYPE_CHECKING:
    from piginot.certify.finer_mesh import MeshCheckBudget

# Arguments that set what a bundle is (its geometry, mesh, material and load). With
# base_bundle_dir they come from the base bundle, so giving them too is refused.
_BASE_FIXED_ARGUMENTS: tuple[str, ...] = (
    "mesh_size_mm",
    "material_artifact",
    "use_active_material",
    "youngs_modulus_mpa",
    "poisson_ratio",
    "traction_x_mpa",
)
_MAX_EXTRA_DESIGNS = 16
# Input schema of the exports that can write another result than the latest one.
_FIELDS_NPZ: Final[Mapping[str, Any]] = {
    "type": "string",
    "description": (
        "Another result file of the same part to export instead of its latest stress "
        "analysis, such as results_3d/post_buckling_limit.npz in its workspace."
    ),
}
# Share of the per-call wall-time limit 3D training may use before it stops and
# keeps its progress (the share the red-team search and elastomer design use).
_TRAIN_TIME_SHARE: Final = 0.85


@dataclass(frozen=True, slots=True)
class _TrainPlan:
    """What a surrogate.train_parametric_3d call will train and spend."""

    base_dir: Path | None
    base_training: Mapping[str, Any]
    train_count: int
    epochs: int
    use_fem: bool
    seed: int
    extra_designs: tuple[Mapping[str, float], ...]

    @property
    def fem_solves(self) -> int:
        """One exact FEM solve per training design when supervised, else none."""
        return self.train_count + len(self.extra_designs) if self.use_fem else 0


def _same_design(a: Mapping[str, float], b: Mapping[str, float]) -> bool:
    return set(a) == set(b) and all(abs(float(a[k]) - float(b[k])) <= 1e-9 for k in a)


def _train_plan(ctx: HarnessContext, args: Mapping[str, Any]) -> _TrainPlan:
    """Resolve the training a call asks for, reading only the base bundle's manifest.

    Without ``base_bundle_dir`` the call's own arguments and the capability's
    defaults apply. With it, the retrain repeats the base bundle: the same sampled
    designs (its training count less the designs it was given on purpose), its
    training mode, epochs and seed unless overridden, and every design it was
    already given plus the new ones.
    """
    new_extra = [dict(d) for d in args.get("extra_designs", ()) or ()]
    raw_base = args.get("base_bundle_dir")
    if not (isinstance(raw_base, str) and raw_base.strip()):
        return _TrainPlan(
            base_dir=None,
            base_training={},
            train_count=int(args.get("train_count", 3)),
            epochs=int(args.get("epochs", 10)),
            use_fem=bool(args.get("use_fem_supervision", False)),
            seed=int(args.get("seed", 0)),
            extra_designs=tuple(new_extra),
        )
    fixed = [k for k in _BASE_FIXED_ARGUMENTS if k in args]
    if fixed:
        raise ValueError(
            f"{', '.join(fixed)} come from base_bundle_dir; leave them out to retrain "
            "like the base bundle, or train without base_bundle_dir"
        )
    base_dir = ctx.resolve_path(raw_base)
    manifest_path = base_dir / "bundle.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"no parametric 3D bundle at {raw_base!r}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    training = manifest.get("training")
    training = dict(training) if isinstance(training, Mapping) else {}
    earlier = [dict(d) for d in manifest.get("extra_designs", ()) or ()]
    combined = list(earlier)
    for d in new_extra:
        if not any(_same_design(d, e) for e in combined):
            combined.append(d)
    if len(combined) > _MAX_EXTRA_DESIGNS:
        raise ValueError(
            f"the base bundle was given {len(earlier)} designs and "
            f"{len(combined) - len(earlier)} new ones are added: at most "
            f"{_MAX_EXTRA_DESIGNS} in total; pass the worst ones only"
        )
    # Bundles saved before their training settings were recorded: the epochs are
    # the length of the loss history, the mode says whether FEM supervised it.
    history = manifest.get("loss_history") or ()
    epochs = int(
        args.get("epochs", training.get("epochs", min(max(len(history), 1), 200)))
    )
    use_fem = bool(
        args.get(
            "use_fem_supervision",
            training.get(
                "use_fem_supervision",
                manifest.get("training_mode") == "multi-fidelity-label-efficient",
            ),
        )
    )
    sampled = int(manifest.get("train_count", 0)) - len(earlier)
    return _TrainPlan(
        base_dir=base_dir,
        base_training=training,
        train_count=int(args.get("train_count", max(sampled, 2))),
        epochs=epochs,
        use_fem=use_fem,
        seed=int(args.get("seed", training.get("seed", 0))),
        extra_designs=tuple(combined),
    )


def _train_solves(ctx: Any, args: Mapping[str, Any]) -> int:
    """FEM solves a training call spends: one per design when FEM supervises it."""
    return _train_plan(ctx, args).fem_solves


def _register_surrogate_opt_ingest_export_governance(reg: CapabilityRegistry) -> None:
    def _inspect_bundle(
        ctx: HarnessContext, args: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        from piginot.training.parametric_3d_bundle_info import inspect_bundle_dir

        return inspect_bundle_dir(ctx.resolve_path(str(args["bundle_path"])))

    reg.register(
        CapabilitySpec(
            name="surrogate.inspect_bundle",
            domain=CapabilityDomain.SURROGATE,
            summary="Inspect a verified bundle manifest, parameter envelope, claim level, and QoIs.",
            description=(
                "Verifies SHA-256 integrity of the bundle and reports envelope bounds. "
                "Accepts both 2D verified bundles and parametric 3D bundle directories "
                "(for 3D it also reports the earned claim from qualification.json)."
            ),
            input_schema={
                "type": "object",
                "required": ["bundle_path"],
                "properties": {"bundle_path": {"type": "string"}},
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("bundle", "inspect"),
        ),
        _inspect_bundle,
    )

    def _predict_verified(
        ctx: HarnessContext, args: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        from piginot.bundle import inputs_outside_envelope, load_bundle
        from piginot.bundle.problem import PortableProblem
        from piginot.cli import parse_request
        from piginot.serving import ServingMode, load_recipe, serve
        from piginot.serving.hybrid import recipe_path

        bpath = ctx.resolve_path(str(args["bundle_path"]))
        bundle = load_bundle(bpath)
        ctx.check_dofs(len(bundle.reference_mesh.nodes) * 2)
        mode = ServingMode(str(args.get("mode", "certified")))
        if mode is ServingMode.EXACT:
            ctx.consume_fem_solves(1)
        raw_inputs = dict(args["inputs"])
        parsed_inputs, parsed_queries = parse_request({"inputs": raw_inputs})
        is_portable = isinstance(
            getattr(bundle.model, "problem", None), PortableProblem
        )
        recipe = None
        if mode is not ServingMode.FAST and not is_portable:
            ctx.record_input(recipe_path(bpath))
            recipe = load_recipe(bundle, bpath)
        snap_mode = str(args.get("snap_mode", "auto"))
        served = serve(
            bundle,
            parsed_inputs,
            cast("Sequence[Sequence[float]] | None", parsed_queries),
            mode=mode,
            recipe=recipe,
            corrected=mode is not ServingMode.FAST,
            snap_mode=snap_mode,
            emit_receipt=True,
        )
        doc = served.document()
        if isinstance(doc.get("trust_receipt_sha256"), str):
            ctx.set_receipt(doc["trust_receipt_sha256"])
        return {
            "mode": doc["mode"],
            "serving_path": doc["path"],
            "snap_mode": snap_mode,
            "verdict": doc["prediction"]["verdict"],
            "reason_codes": list(doc["prediction"].get("reason_codes", [])),
            "claim_level": doc["prediction"].get("claim_level"),
            "limitations": doc["prediction"].get("limitations"),
            "out_of_envelope": inputs_outside_envelope(bundle, raw_inputs),
            "qois": doc["prediction"].get("qois", []),
            "trust_receipt": doc.get("trust_receipt"),
            "trust_receipt_sha256": doc.get("trust_receipt_sha256"),
        }

    reg.register(
        CapabilitySpec(
            name="surrogate.predict_verified",
            domain=CapabilityDomain.SURROGATE,
            summary="Serve a 3-tier verified prediction (fast/certified/exact) with RFC 8785 Trust Receipt.",
            description="Enforces envelope bounds, Tier 0 det(F)>0 admissibility, optional SNAP preconditioning, and Trust Receipt signing.",
            input_schema={
                "type": "object",
                "required": ["bundle_path", "inputs"],
                "properties": {
                    "bundle_path": {"type": "string"},
                    "inputs": {"type": "object"},
                    "mode": {
                        "type": "string",
                        "enum": ["fast", "certified", "exact"],
                        "default": "certified",
                    },
                    "snap_mode": {
                        "type": "string",
                        "enum": ["auto", "on", "off"],
                        "default": "auto",
                    },
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.SURROGATE,
            tags=("serve", "predict", "receipt", "snap"),
        ),
        _predict_verified,
    )

    def _train_p3d(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        # Training returns before the per-call wall-time limit, keeping its progress,
        # instead of being cut off with nothing (as the red-team search does).
        deadline = time.monotonic() + _TRAIN_TIME_SHARE * float(
            ctx.harness.budget.max_call_wall_time_s
        )
        import torch

        from piginot.cad.parametric_3d import (
            TopologyStabilityGuard3D,
            default_holed_block_3d_spec,
            sample_parametric_cad_3d_doe,
        )
        from piginot.materials import load_material_artifact
        from piginot.operators.geometry_3d import SURFACE_3D_GALE_FEATURE_DIM
        from piginot.operators.surface_operator_3d import Surface3DConfig
        from piginot.training.parametric_3d_engine import (
            Parametric3DPhysicsConfig,
            Parametric3DTrainingConfig,
            load_parametric_3d_bundle,
            save_parametric_3d_bundle,
            train_parametric_3d_operator,
        )
        from piginot.training.parametric_3d_progress import TrainingControl

        plan = _train_plan(ctx, args)
        out_dir = ctx.resolve_path(str(args.get("output_dir", "parametric_3d_bundle")))
        if plan.base_dir is not None and out_dir == plan.base_dir:
            raise ValueError(
                "output_dir is the base bundle's folder; retrain into a new folder so "
                "the base bundle and its reports stay as they are"
            )
        base = (
            None if plan.base_dir is None else load_parametric_3d_bundle(plan.base_dir)
        )
        spec = (
            default_holed_block_3d_spec(
                mesh_size_mm=float(args.get("mesh_size_mm", 8.5))
            )
            if base is None
            else base.spec
        )
        # Designs added on purpose (for example the counterexamples of a red-team
        # search), built and topology-checked before any budget is spent so a bad
        # design is refused without cost.
        extra_instances = []
        extra_params: list[dict[str, float]] = []
        guard = TopologyStabilityGuard3D(spec)
        for i, design in enumerate(plan.extra_designs):
            params = {str(k): float(v) for k, v in dict(design).items()}
            names = {p.name for p in spec.parameters}
            if set(params) != names:
                raise ValueError(
                    f"extra design {i} must name exactly the parameters "
                    f"{sorted(names)}; got {sorted(params)}"
                )
            for p in spec.parameters:
                if not p.lower <= params[p.name] <= p.upper:
                    raise ValueError(
                        f"extra design {i}: {p.name}={params[p.name]:g} is outside "
                        f"the envelope [{p.lower:g}, {p.upper:g}]"
                    )
            extra_instances.append(
                guard.build_and_verify(params, instance_id=f"{spec.name}-x{i:03d}")
            )
            extra_params.append(params)
        # The whole plan must fit before anything runs, but each FEM anchor and each
        # epoch is charged as it runs: a run stopped at the time limit spends less,
        # and the call that continues it does not pay for anchors already solved.
        ctx.require_training_epochs(plan.epochs)
        if plan.use_fem:
            ctx.require_fem_solves(plan.train_count + len(extra_instances))
        doe = sample_parametric_cad_3d_doe(spec, count=plan.train_count, seed_offset=1)

        if base is not None:
            # Like for like: the base bundle's geometry, mesh, material, load,
            # network and precision, and its training settings unless overridden.
            physics = base.physics
            operator_config = base.operator.config
            dtype = next(base.operator.parameters()).dtype
        else:
            traction_vec = (float(args.get("traction_x_mpa", 0.35)), 0.0, 0.0)
            mat_art_raw = args.get("material_artifact")
            use_active_mat = bool(args.get("use_active_material", True))
            if (
                not (isinstance(mat_art_raw, str) and mat_art_raw.strip())
                and use_active_mat
            ):
                active_art = ctx.state_kv.get("active_material_artifact")
                if isinstance(active_art, str) and active_art.strip():
                    mat_art_raw = active_art

            if isinstance(mat_art_raw, str) and mat_art_raw.strip():
                mat_spec, _ = load_material_artifact(ctx.resolve_path(mat_art_raw))
                physics = Parametric3DPhysicsConfig.from_material_spec(
                    mat_spec,
                    traction_mpa=traction_vec,
                    load_steps=1,
                )
            else:
                physics = Parametric3DPhysicsConfig(
                    youngs_modulus_mpa=float(args.get("youngs_modulus_mpa", 15.0)),
                    poisson_ratio=float(args.get("poisson_ratio", 0.35)),
                    traction_mpa=traction_vec,
                    load_steps=1,
                )
            operator_config = Surface3DConfig(
                parameter_dim=len(spec.parameters),
                surface_feature_dim=SURFACE_3D_GALE_FEATURE_DIM,
                hidden_dim=24,
                slice_count=4,
                num_blocks=1,
                num_heads=2,
            )
            dtype = torch.float32
        defaults = Parametric3DTrainingConfig()
        settings = plan.base_training
        training = Parametric3DTrainingConfig(
            epochs=plan.epochs,
            learning_rate=float(settings.get("learning_rate", defaults.learning_rate)),
            barrier_weight=float(
                settings.get("barrier_weight", defaults.barrier_weight)
            ),
            barrier_threshold=float(
                settings.get("barrier_threshold", defaults.barrier_threshold)
            ),
            supervision_weight=float(
                settings.get("supervision_weight", defaults.supervision_weight)
            ),
            quadrature_subsample=(
                32
                if base is None
                else int(
                    settings.get("quadrature_subsample", defaults.quadrature_subsample)
                )
            ),
            use_fem_supervision=plan.use_fem,
            seed=plan.seed,
        )
        bundle = train_parametric_3d_operator(
            spec,
            physics,
            [*doe.instances, *extra_instances],
            operator_config=operator_config,
            training_config=training,
            dtype=dtype,
            control=TrainingControl(
                deadline=deadline,
                charge_solve=ctx.consume_fem_solves,
                charge_epochs=ctx.consume_training_epochs,
                # Kept progress is bound to the run's own hash, so another run in
                # this workspace never picks it up.
                store_root=ctx.workspace_root
                / ".formamech-agent"
                / "training-progress",
            ),
        )
        manifest = save_parametric_3d_bundle(
            bundle,
            out_dir,
            extra_designs=extra_params,
            training=training,
            retrained_from=(
                None
                if base is None or plan.base_dir is None
                else {
                    "bundle_dir": ctx.relative_path(plan.base_dir),
                    "bundle_hash": base.bundle_hash,
                }
            ),
        )
        ctx.record_artifact(out_dir / "bundle.json")
        ctx.record_artifact(out_dir / "weights.safetensors")
        if (out_dir / "neural_material.safetensors").is_file():
            ctx.record_artifact(out_dir / "neural_material.safetensors")
        rel_out = ctx.relative_path(out_dir)
        ctx.state_kv["active_parametric_bundle_3d"] = rel_out
        ctx.set_receipt(bundle.bundle_hash)
        return {
            "bundle_dir": rel_out,
            "bundle_hash": bundle.bundle_hash,
            "material_model": bundle.physics.material_model,
            "embedded_neural_material": "neural_material_file" in manifest,
            "train_count": bundle.train_count,
            "extra_designs": len(extra_instances),
            "training_mode": bundle.training_mode,
            "dtype": str(dtype).removeprefix("torch."),
            "epochs": plan.epochs,
            "retrained_from": manifest.get("retrained_from"),
            "fem_solves": plan.fem_solves,
            "final_loss": bundle.loss_history[-1] if bundle.loss_history else None,
            "claim_level": bundle.claim_level,
        }

    reg.register(
        CapabilitySpec(
            name="surrogate.train_parametric_3d",
            domain=CapabilityDomain.SURROGATE,
            summary="Train and persist a geometry-generalizing 3D parametric Surface3DEnergyOperator.",
            description=(
                "Trains a 16-channel GALE 3D operator + GeometryOODDetector3D across a 3D DOE, "
                "automatically inheriting and embedding any active admitted PANN material. "
                "extra_designs adds chosen designs to the sampled ones, for example the "
                "counterexamples a red-team search found; base_bundle_dir retrains like "
                "an existing bundle, so the retrained one can be compared with it. "
                "With use_fem_supervision each training design costs one FEM solve. "
                "Solves and epochs are charged as they run. A run that would pass the "
                "per-call time limit stops with TRAINING_STOPPED_AT_TIME_LIMIT and keeps "
                "its FEM anchors and epochs; calling again with the same arguments "
                "continues and gives the same bundle as an uninterrupted run."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "output_dir": {"type": "string", "default": "parametric_3d_bundle"},
                    "material_artifact": {"type": "string"},
                    "use_active_material": {"type": "boolean", "default": True},
                    "train_count": {"type": "integer", "minimum": 2, "maximum": 32},
                    "epochs": {"type": "integer", "minimum": 1, "maximum": 200},
                    "mesh_size_mm": {"type": "number", "minimum": 2.0, "maximum": 30.0},
                    "use_fem_supervision": {"type": "boolean", "default": False},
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
                    "seed": {"type": "integer", "minimum": 0},
                    "base_bundle_dir": {
                        "type": "string",
                        "description": (
                            "Retrain like this bundle: its template, mesh, material, "
                            "load, network and precision, its sampled designs, the "
                            "designs it was already given, and its training mode, "
                            "epochs and seed unless set here. Leave out mesh_size_mm "
                            "and the material and load arguments. Use it with "
                            "extra_designs to retrain on red-team counterexamples."
                        ),
                    },
                    "extra_designs": {
                        "type": "array",
                        "maxItems": 16,
                        "items": {
                            "type": "object",
                            "additionalProperties": {"type": "number"},
                        },
                        "description": (
                            "Designs to train on in addition to the sampled ones, in "
                            "parameter units, for example the retrain_designs of "
                            "surrogate.red_team_3d."
                        ),
                    },
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.TRAINING_JOB,
            # One FEM solve per training design when FEM supervises it.
            fem_solve_estimate=_train_solves,
            tags=("surrogate", "3d", "parametric", "train", "pann"),
        ),
        _train_p3d,
    )

    def _predict_p3d(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        from piginot.training.parametric_3d_bundle_info import (
            NOT_VERIFIED,
            RedTeamReportInvalid,
            certified_check_policy,
            claim_at_design,
            read_qualification,
            read_red_team,
        )
        from piginot.training.parametric_3d_engine import (
            load_parametric_3d_bundle,
            predict_parametric_3d,
        )

        raw_bdir = args.get(
            "bundle_dir", ctx.state_kv.get("active_parametric_bundle_3d")
        )
        if not isinstance(raw_bdir, str) or not raw_bdir.strip():
            raise FileNotFoundError(
                "no bundle_dir provided and no active_parametric_bundle_3d in session"
            )
        bdir = ctx.resolve_path(raw_bdir)
        mode = str(args.get("mode", "fast"))
        snap_mode = str(args.get("snap_mode", "auto"))
        if mode != "certified":
            for key in ("error_tolerance", "escalate"):
                if key in args:
                    raise ValueError(
                        f"{key} applies to mode='certified' only (got mode={mode!r})"
                    )
        # Only an exact solve rests on a reference solver. A fast prediction must keep
        # working when the project's chosen solver is not installed on this machine.
        reference = resolve_for_call(ctx, args) if mode == "exact" else None
        bundle = load_parametric_3d_bundle(bdir)
        if reference is not None:
            reference.require_material_model(bundle.physics.material_model)
        if mode in ("certified", "exact"):
            ctx.consume_fem_solves(1)
        params = {str(k): float(v) for k, v in dict(args["parameters"]).items()}
        # The claim this design may carry: what qualification earned for the bundle,
        # lowered to NOT_VERIFIED inside a red-team fence. Never raised.
        qualification, _ = read_qualification(bdir, bundle_hash=bundle.bundle_hash)
        red_team_note: str | None = None
        red_team: dict[str, Any] | None = None
        fences_unknown = False
        try:
            red_team, _ = read_red_team(bdir, bundle_hash=bundle.bundle_hash)
            earned, fence = claim_at_design(qualification, red_team, params)
        except RedTeamReportInvalid as exc:
            # The fences are unknown, so no design of this bundle may carry a claim.
            earned, fence, fences_unknown = NOT_VERIFIED, None, True
            red_team_note = f"{exc}; every prediction of this bundle is NOT_VERIFIED"
        tolerance, tolerance_source, escalate_because = certified_check_policy(
            red_team,
            fence,
            None if "error_tolerance" not in args else float(args["error_tolerance"]),
            fences_unknown=fences_unknown,
        )
        from piginot.training.parametric_3d_bands import (
            bands_for_answer,
            qoi_record_from,
            read_error_bands,
        )

        bands_doc, bands_why = read_error_bands(bdir, bundle_hash=bundle.bundle_hash)
        rep = predict_parametric_3d(
            bundle,
            params,
            mode=cast(Any, mode),
            snap_mode=snap_mode,
            backend=None if reference is None else reference.backend,
            escalate=bool(args.get("escalate", True)),
            dwr_tolerance=tolerance,
            escalate_because=escalate_because,
            conformal_record=None if bands_doc is None else qoi_record_from(bands_doc),
        )
        ctx.set_receipt(rep.report_hash)
        snap_stats = (
            None
            if rep.fem_result is None or rep.fem_result.snap_stats is None
            else dict(rep.fem_result.snap_stats)
        )
        if not rep.accepted:
            # A refused prediction carries no answer, so it carries no claim either,
            # whatever qualification earned for the designs the bundle does answer.
            earned = NOT_VERIFIED
        return {
            **rep.document(),
            "material_model": bundle.physics.material_model,
            "snap_mode": snap_mode,
            "snap_stats": snap_stats,
            "report_hash": rep.report_hash,
            "earned_claim_level": earned,
            "red_team_fence": fence,
            "red_team_note": red_team_note,
            "error_bands": bands_for_answer(bands_doc, bands_why, rep),
            **(
                {"error_tolerance_source": tolerance_source}
                if mode == "certified"
                else {}
            ),
        }

    reg.register(
        CapabilitySpec(
            name="surrogate.predict_parametric_3d",
            domain=CapabilityDomain.SURROGATE,
            summary="Predict (or OOD-refuse) an unseen 3D parametric CAD variant.",
            description=(
                "Supports fast, certified, and SNAP-accelerated exact TET10 FEM verification "
                "with automatic cross-process PANN material reload. A certified answer "
                "carries its own error estimates and falls back to exact FEM when one "
                "exceeds error_tolerance, when the state is folded or unstable, or when "
                "the design lies inside a red-team fence (escalated, escalation_reason)."
            ),
            input_schema={
                "type": "object",
                "required": ["parameters"],
                "properties": {
                    "bundle_dir": {"type": "string"},
                    "parameters": {"type": "object"},
                    "mode": {
                        "type": "string",
                        "enum": ["fast", "certified", "exact"],
                        "default": "fast",
                    },
                    "snap_mode": {
                        "type": "string",
                        "enum": ["auto", "on", "off"],
                        "default": "auto",
                    },
                    "reference_solver": {
                        "type": "string",
                        "enum": list(REFERENCE_SOLVER_IDS),
                        "description": (
                            "Solver for the exact verification solve (exact mode only). "
                            "Defaults to the project's choice, then to the built-in FEM."
                        ),
                    },
                    "error_tolerance": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "maximum": 10.0,
                        "description": (
                            "Certified mode only. The relative error a checked answer "
                            "may carry: when any of its error estimates (compliance, "
                            "strain energy, peak stress, field change) is larger, it "
                            "falls back to an exact FEM solve. Defaults to the "
                            "tightest tolerance of the bundle's red team, else 0.25."
                        ),
                    },
                    "escalate": {
                        "type": "boolean",
                        "default": True,
                        "description": (
                            "Certified mode only. False serves the surrogate answer "
                            "even when its checks ask for FEM; its receipt is then "
                            "not DWR-bounded and escalation_reason says why."
                        ),
                    },
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.SURROGATE,
            # A certified or exact prediction runs one FEM solve; fast runs none.
            fem_solve_estimate=lambda _ctx, a: (
                1 if a.get("mode") in ("certified", "exact") else 0
            ),
            tags=("surrogate", "3d", "parametric", "ood", "snap"),
        ),
        _predict_p3d,
    )

    def _ingest_archive(
        ctx: HarnessContext, args: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        from piginot.ui.workbench_3d.vv10_panel import run_cae_ingest_summary

        arch = ctx.resolve_path(str(args["archive_dir"]))
        return run_cae_ingest_summary(arch)

    reg.register(
        CapabilitySpec(
            name="ingest.screen_cae_archive",
            domain=CapabilityDomain.INGEST_VALIDATE,
            summary="Screen external CAE archives (VTU/XDMF/CalculiX) for duplicates, det(F), & outliers.",
            description="Produces a deterministic screening report and leak-free TRAIN/DEV/HOLDOUT split.",
            input_schema={
                "type": "object",
                "required": ["archive_dir"],
                "properties": {"archive_dir": {"type": "string"}},
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("ingest", "cae", "screening"),
        ),
        _ingest_archive,
    )

    def _validate_vv10(
        ctx: HarnessContext, args: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        from piginot.ui.workbench_3d.vv10_panel import run_vv10_calibration_summary

        ds_path = ctx.resolve_path(str(args["dataset_path"]))
        return run_vv10_calibration_summary(
            ds_path, u_num_mpa=float(args.get("u_num_mpa", 0.05))
        )

    reg.register(
        CapabilitySpec(
            name="validate.experimental_vv10",
            domain=CapabilityDomain.INGEST_VALIDATE,
            summary="Run differentiable inverse material calibration & ASME V&V 10 validation budget.",
            description="Emits orthogonal ExperimentalValidationTier without mutating S14 ClaimLevel.",
            input_schema={
                "type": "object",
                "required": ["dataset_path"],
                "properties": {
                    "dataset_path": {"type": "string"},
                    "u_num_mpa": {"type": "number", "minimum": 0.0},
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.TRAINING_JOB,
            tags=("validation", "vv10", "inverse"),
        ),
        _validate_vv10,
    )

    def _load_3d_result(ctx: HarnessContext, args: Mapping[str, Any]) -> Any:
        """Mesh and nodal fields of the 3D study named by ``workspace_dir``.

        The fields are the latest solved ones unless ``fields_npz`` names another result
        of the same part, such as its shape after buckling.
        """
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
        named = args.get("fields_npz")
        npz = (
            ctx.resolve_path(str(named))
            if named
            else ws.results_dir / "latest_fem_3d.npz"
        )
        if named and not npz.is_file():
            raise FileNotFoundError(f"no result file {named}")
        disp = None
        vm = None
        if npz.is_file():
            with np.load(npz, allow_pickle=False) as data:
                disp = np.asarray(data["nodal_displacement"], dtype=np.float64)
                vm = np.asarray(data["nodal_von_mises_mpa"], dtype=np.float64)
            if disp.shape != (len(mesh.nodes), 3) or vm.shape != (len(mesh.nodes),):
                raise ValueError(
                    f"{npz.name} belongs to another mesh: it has {len(disp)} nodes, the "
                    f"part has {len(mesh.nodes)}"
                )
        return ws, mesh, npz, disp, vm

    def _export_3d(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        from piginot.export.vtu_export import export_deformed_glb, export_fields_to_vtu

        out_path = ctx.resolve_path(str(args["output_path"]))
        fmt = str(args.get("format", "vtu"))
        _ws, mesh, _npz, disp, vm = _load_3d_result(ctx, args)

        if fmt == "glb":
            rep = export_deformed_glb(
                mesh, out_path, displacement=disp, scalar_field=vm
            )
            sha = str(rep["file_sha256"])
        else:
            pfields: dict[str, Any] = {}
            if disp is not None:
                pfields["displacement_mm"] = disp
            if vm is not None:
                pfields["von_mises_mpa"] = vm
            vrep = export_fields_to_vtu(mesh, out_path, point_fields=pfields or None)
            rep = vrep.document()
            sha = vrep.file_sha256

        ctx.record_artifact(out_path)
        ctx.set_receipt(sha)
        return {**rep, "output_path": ctx.relative_path(out_path)}

    reg.register(
        CapabilitySpec(
            name="export.vtu_or_glb_3d",
            domain=CapabilityDomain.EXPORT,
            summary="Export a 3D workspace mesh and solved fields to ParaView .vtu or glTF 2.0 .glb.",
            description="Writes content-hashed 3D visualization files strictly inside the workspace.",
            input_schema={
                "type": "object",
                "required": ["output_path"],
                "properties": {
                    "workspace_dir": {"type": "string"},
                    "fields_npz": _FIELDS_NPZ,
                    "output_path": {"type": "string"},
                    "format": {
                        "type": "string",
                        "enum": ["vtu", "glb"],
                        "default": "vtu",
                    },
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("export", "vtu", "glb", "paraview"),
        ),
        _export_3d,
    )

    def _export_usd_3d(
        ctx: HarnessContext, args: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        from piginot import __version__
        from piginot.contracts.units import Unit
        from piginot.export.usd_export import export_deformed_usd

        out_path = ctx.resolve_path(str(args["output_path"]))
        ws, mesh, npz, disp, vm = _load_3d_result(ctx, args)
        unit_m = {Unit.MM: 1.0e-3, Unit.CM: 1.0e-2, Unit.M: 1.0}.get(Unit(mesh.unit))
        if unit_m is None:
            raise ValueError(f"cannot export a mesh in unit {mesh.unit!r} to USD")
        provenance: dict[str, object] = {
            "formamechVersion": __version__,
            "exportedBy": "export.usd_3d",
            "scope": (
                "Numerical output of the discrete FEM model for this mesh and load. "
                "Not an experimental validation."
            ),
            "fields": "none" if vm is None else "displacement_mm, von_mises_mpa",
        }
        if ws.mesh_path.is_file():
            provenance["meshSha256"] = hashlib.sha256(
                ws.mesh_path.read_bytes()
            ).hexdigest()
        if npz.is_file():
            provenance["resultsSha256"] = hashlib.sha256(npz.read_bytes()).hexdigest()
        rep = export_deformed_usd(
            mesh,
            out_path,
            displacement=disp,
            scalar_field=vm,
            displacement_scale=float(args.get("displacement_scale", 1.0)),
            length_unit_m=unit_m,
            provenance=provenance,
        )
        ctx.record_artifact(out_path)
        ctx.set_receipt(str(rep["file_sha256"]))
        return {
            **rep,
            "output_path": ctx.relative_path(out_path),
            "results_included": vm is not None,
        }

    reg.register(
        CapabilitySpec(
            name="export.usd_3d",
            domain=CapabilityDomain.EXPORT,
            summary="Export the 3D result surface to OpenUSD (.usda) for Omniverse, Isaac Sim, Blender and usdview.",
            description=(
                "Writes the part surface as one USD mesh strictly inside the workspace: the undeformed "
                "and deformed shape as time samples, von Mises stress and displacement as per-vertex "
                "primvars (stress also colours the surface), the length unit and up axis, and the hashes "
                "of the mesh and result files with the scope of the numbers in the layer metadata. "
                "Visualisation and hand-off only: it writes no physics schemas."
            ),
            input_schema={
                "type": "object",
                "required": ["output_path"],
                "properties": {
                    "workspace_dir": {"type": "string"},
                    "fields_npz": _FIELDS_NPZ,
                    "output_path": {"type": "string", "pattern": r"\.usda$"},
                    "displacement_scale": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "default": 1.0,
                        "description": "Exaggeration of the deformed frame (1 is true scale).",
                    },
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("export", "usd", "openusd", "omniverse", "interop"),
        ),
        _export_usd_3d,
    )

    def _export_umat(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        from piginot.export.umat_export import export_pann_umat
        from piginot.materials.neural_polyconvex import load_neural_material

        material = load_neural_material(ctx.resolve_path(str(args["material_path"])))
        out_dir = ctx.resolve_path(str(args.get("output_dir", "exports/umat")))
        report = export_pann_umat(
            material,
            out_dir,
            name=str(args.get("name", "pann")),
            verify=bool(args.get("verify", True)),
            target=str(args.get("target", "abaqus")),
        )
        files = [
            out_dir / str(report["source_file"]),
            out_dir / str(report["inp_file"]),
            out_dir / str(report["report_file"]),
        ]
        for path in files:
            ctx.record_artifact(path)
        ctx.set_receipt(str(report["source_sha256"]))
        return {
            **report,
            "output_dir": ctx.relative_path(out_dir),
            "files": [ctx.relative_path(p) for p in files],
        }

    reg.register(
        CapabilitySpec(
            name="export.umat",
            domain=CapabilityDomain.EXPORT,
            summary="Export a neural hyperelastic material as an Abaqus or CalculiX UMAT (Fortran 90) and check it against FormaMech.",
            description=(
                "Writes the identified polyconvex neural material as a self-contained free-form Fortran "
                "user material for 3D solid elements, plus an input-deck snippet and a report. The weights "
                "are embedded, and stress and tangent come from one exact forward-mode pass, so there is "
                "no finite difference in the solver. When a Fortran compiler is installed it compiles the "
                "file and compares stress and Jacobian with the PyTorch material at random finite "
                "deformations; a failed check raises an error. It is a material-point check of the "
                "generated code, not a run inside Abaqus or CalculiX and not an experimental validation. The target "
                "decides the stress frame: Abaqus keeps the Cauchy stress in the global basis, CalculiX's "
                "ABAQUSNL adapter expects it in the corotational frame, so a CalculiX run needs the calculix "
                "target."
            ),
            input_schema={
                "type": "object",
                "required": ["material_path"],
                "properties": {
                    "material_path": {
                        "type": "string",
                        "description": "A saved neural material (.safetensors), for example from identify.amortized_material.",
                    },
                    "output_dir": {"type": "string", "default": "exports/umat"},
                    "name": {
                        "type": "string",
                        "pattern": r"^[A-Za-z][A-Za-z0-9_]{0,31}$",
                        "default": "pann",
                        "description": "Material name used in the file names and the input-deck snippet.",
                    },
                    "verify": {
                        "type": "boolean",
                        "default": True,
                        "description": "Compile the file and check it against FormaMech when a Fortran compiler is available.",
                    },
                    "target": {
                        "type": "string",
                        "enum": ["abaqus", "calculix"],
                        "default": "abaqus",
                        "description": (
                            "abaqus: spatial Cauchy stress (Abaqus convention). calculix: the corotational stress "
                            "that CalculiX's ABAQUSNL adapter expects; use it for any CalculiX run."
                        ),
                    },
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("export", "umat", "abaqus", "calculix", "constitutive", "interop"),
        ),
        _export_umat,
    )

    def _export_fmu(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        from piginot.export import (
            Parametric3DFmuInstance,
            export_bundle_to_fmu,
            export_parametric_3d_to_fmu,
        )
        from piginot.training.parametric_3d_bundle_info import is_parametric_3d_bundle

        bpath = ctx.resolve_path(str(args["bundle_path"]))
        out_path = ctx.resolve_path(str(args["output_path"]))
        if is_parametric_3d_bundle(bpath):
            res3 = export_parametric_3d_to_fmu(bpath, out_path)
            sha3 = hashlib.sha256(out_path.read_bytes()).hexdigest()
            ctx.record_artifact(out_path)
            ctx.set_receipt(sha3)
            # Re-open the archive: checks every embedded digest and reads the claim back.
            claim = str(Parametric3DFmuInstance(out_path).manifest["claim_level"])
            return {
                "fmu_path": ctx.relative_path(out_path),
                "fmu_sha256": sha3,
                "bundle_manifest_sha256": res3.bundle_manifest_sha256,
                "format": "parametric-3d",
                "embeds_bundle": True,
                "claim_level": claim,
                "inputs": list(res3.input_variables),
                "outputs": list(res3.output_variables),
            }
        res = export_bundle_to_fmu(bpath, out_path)
        sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
        ctx.record_artifact(out_path)
        ctx.set_receipt(sha)
        return {
            "fmu_path": ctx.relative_path(out_path),
            "fmu_sha256": sha,
            "bundle_manifest_sha256": res.bundle_manifest_sha256,
        }

    reg.register(
        CapabilitySpec(
            name="export.fmu",
            domain=CapabilityDomain.EXPORT,
            summary="Package a verified bundle as an FMI 3.0 Co-Simulation .fmu archive.",
            description=(
                "Emits an FMI 3.0 FMU with embedded envelope guards. A 2D verified bundle "
                "is referenced by path; a parametric 3D bundle directory is embedded in "
                "the archive together with its qualification report, if one exists."
            ),
            input_schema={
                "type": "object",
                "required": ["bundle_path", "output_path"],
                "properties": {
                    "bundle_path": {"type": "string"},
                    "output_path": {"type": "string"},
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("export", "fmu", "fmi3"),
        ),
        _export_fmu,
    )

    def _verify_receipt(
        ctx: HarnessContext, args: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        from piginot.certify import verify_receipt_document

        obj = args.get("receipt")
        if obj is None:
            rpath = ctx.resolve_path(str(args["receipt_path"]))
            obj = json.loads(rpath.read_text(encoding="utf-8"))
        ok, errs = verify_receipt_document(obj)
        return {"verified": ok, "errors": list(errs)}

    reg.register(
        CapabilitySpec(
            name="governance.verify_receipt",
            domain=CapabilityDomain.GOVERNANCE,
            summary="Independently verify an RFC 8785 Trust Receipt SHA-256 and epistemic scope.",
            description="Catches any byte or claim-level tampering in Trust Receipts.",
            input_schema={
                "type": "object",
                "properties": {
                    "receipt": {"type": "object"},
                    "receipt_path": {"type": "string"},
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("governance", "receipt", "verify"),
        ),
        _verify_receipt,
    )

    def _verify_ledger(
        ctx: HarnessContext, _args: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        ok, errs = ctx.harness.verify_ledger()
        entries = ctx.harness.read_ledger()
        return {
            "session_id": ctx.harness.session_id,
            "verified": ok,
            "entry_count": len(entries),
            "errors": list(errs),
            "chain_restarts": list(ctx.harness.ledger_restarts()),
            "band_checks": checks_in_ledger(entries),
        }

    reg.register(
        CapabilitySpec(
            name="governance.verify_session_ledger",
            domain=CapabilityDomain.GOVERNANCE,
            summary="Verify the SHA-256 hash chain of the current AI-agent session ledger.",
            description=(
                "Confirms zero retroactive tampering across all recorded tool calls and "
                "receipts, and says what the re-checks of error bands in it came to."
            ),
            input_schema={
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("governance", "ledger", "audit"),
        ),
        _verify_ledger,
    )

    def _export_lineage(
        ctx: HarnessContext, args: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        from piginot.governance.lineage import build_lineage, lineage_jsonld_bytes

        ledgers = args.get("audit_ledgers")
        for rel in ledgers or ():
            ctx.record_input(str(rel))
        doc = build_lineage(
            ctx.workspace_root,
            ctx.harness.read_ledger(),
            harness_chain=ctx.harness.verify_ledger(),
            audit_ledgers=None if ledgers is None else [str(x) for x in ledgers],
        )
        out = ctx.resolve_path(str(args.get("output_path", "lineage/prov.jsonld")))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(lineage_jsonld_bytes(doc))
        ctx.record_artifact(out)
        return {
            "schema": doc["schema"],
            "jsonld_path": ctx.relative_path(out),
            "summary": doc["summary"],
            "ledgers": doc["ledgers"],
            "files": doc["files"][:50],
            "scope": doc["scope"],
        }

    reg.register(
        CapabilitySpec(
            name="governance.export_lineage",
            domain=CapabilityDomain.GOVERNANCE,
            summary="Where each project file came from, as W3C PROV-O JSON-LD.",
            description=(
                "Reads the session ledger and the serving and sign-off ledgers "
                "(audit-ledger.jsonl, hitl-audit-ledger.jsonl) and writes a PROV-O "
                "graph: each run is a prov:Activity, each file version a prov:Entity "
                "named by its SHA-256, with wasGeneratedBy, used, wasDerivedFrom and "
                "wasRevisionOf; sign-offs point at the file version they approve. "
                "The result lists each file's versions and whether the file on disk "
                "is still the one the ledger last recorded. Runs from before file "
                "hashes were recorded are listed as unhashed."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "output_path": {
                        "type": "string",
                        "description": "Project path of the JSON-LD file.",
                        "default": "lineage/prov.jsonld",
                    },
                    "audit_ledgers": {
                        "type": "array",
                        "items": {"type": "string"},
                        "maxItems": 16,
                        "description": (
                            "Project paths of serving or sign-off ledgers; defaults "
                            "to audit-ledger.jsonl and hitl-audit-ledger.jsonl."
                        ),
                    },
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("governance", "ledger", "lineage", "prov", "audit"),
        ),
        _export_lineage,
    )

    def _run_bench(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        from piginot.benchmarks import run_benchmark_suite_3d

        ctx.consume_fem_solves(4)
        wdir = ctx.resolve_path(str(args.get("workdir", "bench_3d")))
        rep = run_benchmark_suite_3d(
            wdir, profile=cast(Any, str(args.get("profile", "quick")))
        )
        md_path = wdir / "benchmark-report.md"
        md_path.write_text(rep.to_markdown(), encoding="utf-8")
        ctx.record_artifact(md_path)
        ctx.set_receipt(rep.report_hash)
        return {
            **rep.document(),
            "report_hash": rep.report_hash,
            "markdown_path": ctx.relative_path(md_path),
        }

    reg.register(
        CapabilitySpec(
            name="governance.run_benchmarks_3d",
            domain=CapabilityDomain.GOVERNANCE,
            summary="Run reproducible B1-B4 3D solver scaling, foundation LoRA, OOD & parity benchmarks.",
            description="Emits a content-hashed JSON + Markdown credibility report.",
            input_schema={
                "type": "object",
                "properties": {
                    "profile": {
                        "type": "string",
                        "enum": ["quick", "full"],
                        "default": "quick",
                    },
                    "workdir": {"type": "string", "default": "bench_3d"},
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.SOLVER_ORACLE,
            default_fem_solves=4,
            tags=("benchmarks", "3d", "scaling", "foundation"),
        ),
        _run_bench,
    )

    def _adapt_foundation(
        ctx: HarnessContext, args: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        from piginot.contracts import MaterialSpec, Quantity, Unit
        from piginot.operators.low_rank_adapter_3d import LowRankAdapter3DConfig
        from piginot.training.foundation_pretrain import (
            adapt_foundation_to_3d_part,
            default_foundation_checkpoint_dir,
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
        steps = int(args.get("steps", 6))
        ctx.consume_training_epochs(steps)
        ckpt_dir = (
            ctx.resolve_path(str(args["checkpoint_dir"]))
            if args.get("checkpoint_dir")
            else default_foundation_checkpoint_dir()
        )
        bbox = preview["bbox_classification"]
        mat = MaterialSpec(
            name="lora-3d-nh",
            model="compressible_neo_hookean",
            properties={
                "elastic_modulus": Quantity(
                    float(args.get("youngs_modulus_mpa", 100.0)), Unit.MPA
                ).to_canonical(),
                "poisson_ratio": Quantity(
                    float(args.get("poisson_ratio", 0.30)), Unit.ONE
                ).to_canonical(),
            },
        )
        _, res = adapt_foundation_to_3d_part(
            ckpt_dir,
            mesh=mesh,
            material=mat,
            clamped_face_tags=tuple(bbox["x_min"]),
            loaded_face_tags=tuple(bbox["x_max"]),
            adapter_config=LowRankAdapter3DConfig(
                rank=int(args.get("rank", 4)),
                max_steps=steps,
                from_scratch_reference_steps=max(100, steps * 10),
                allow_ood_adaptation=True,
            ),
        )
        return res.document()

    reg.register(
        CapabilitySpec(
            name="surrogate.adapt_foundation_lora_3d",
            domain=CapabilityDomain.SURROGATE,
            summary="Adapt the shipped struct3d-base-v1 foundation checkpoint to a 3D part via 3D LoRA.",
            description="Freezes base weights and trains <=10% LoRA parameters label-free on 3D energy.",
            input_schema={
                "type": "object",
                "properties": {
                    "workspace_dir": {"type": "string"},
                    "checkpoint_dir": {"type": "string"},
                    "rank": {"type": "integer", "minimum": 1, "maximum": 16},
                    "steps": {"type": "integer", "minimum": 1, "maximum": 50},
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
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.TRAINING_JOB,
            tags=("foundation", "lora", "3d", "transfer"),
        ),
        _adapt_foundation,
    )


def _mesh_check_budget(ctx: HarnessContext) -> MeshCheckBudget:
    """What the finer-mesh check of an optimiser may spend of this call's budgets."""
    from piginot.certify.finer_mesh import MOST_MESHES, MeshCheckBudget

    # One solve of the budget is the optimiser's own.
    left = ctx.harness.budget.max_fem_solves - ctx.harness.fem_solves_used - 1
    return MeshCheckBudget(
        max_dofs=ctx.max_dofs,
        max_solves=min(MOST_MESHES, max(left, 0)),
        deadline=ctx.stop_at,
    )


def _register_v4_generative_capabilities(reg: CapabilityRegistry) -> None:
    """Register V4-4 multi-topology OOD, 3D SIMP topology opt, and FFD shape opt."""

    def _run_topology_simp_3d(
        ctx: HarnessContext, args: Mapping[str, Any]
    ) -> dict[str, Any]:
        from piginot.fem.backend_3d import DirichletBC3D, TractionBC3D
        from piginot.geometry.mesh3d import make_brick_tet4_mesh
        from piginot.optimization.topology_opt_3d import (
            TopologyOpt3DConfig,
            optimize_3d_topology_simp,
        )

        mesh = make_brick_tet4_mesh(
            float(args.get("lx_mm", 24.0)),
            float(args.get("ly_mm", 12.0)),
            float(args.get("lz_mm", 6.0)),
            nx=int(args.get("nx", 4)),
            ny=int(args.get("ny", 2)),
            nz=int(args.get("nz", 1)),
        )
        ctx.check_dofs(len(mesh.nodes) * 3)
        budget = _mesh_check_budget(ctx)
        ctx.consume_fem_solves(1)
        cfg = TopologyOpt3DConfig(
            volume_fraction=float(args.get("volume_fraction", 0.55)),
            penalization=float(args.get("penalization", 3.0)),
            filter_radius_mm=float(args.get("filter_radius_mm", 5.0)),
            max_iterations=int(args.get("max_iterations", 12)),
            threshold_density=float(args.get("threshold_density", 0.35)),
            youngs_modulus_mpa=float(args.get("youngs_modulus_mpa", 1000.0)),
            poisson_ratio=float(args.get("poisson_ratio", 0.30)),
        )
        res = optimize_3d_topology_simp(
            mesh,
            dirichlet_bcs=(
                DirichletBC3D("clamp", ("x_min",), ("x", "y", "z"), (0.0, 0.0, 0.0)),
            ),
            traction_bcs=(
                TractionBC3D(
                    "shear",
                    ("x_max",),
                    (0.0, float(args.get("traction_y_mpa", -1.0)), 0.0),
                ),
            ),
            config=cfg,
            mesh_check_budget=budget,
        )
        if res.mesh_check is not None:
            ctx.consume_fem_solves(res.mesh_check.fem_solves)
        ctx.set_receipt(res.receipt_sha256)
        doc = res.document()
        if args.get("output_dir"):
            out_dir = ctx.resolve_path(str(args["output_dir"]))
            out_dir.mkdir(parents=True, exist_ok=True)
            npz_path = out_dir / "simp_3d_result.npz"
            np.savez_compressed(
                npz_path,
                nodes=np.asarray(mesh.nodes, dtype=np.float64),
                cells=np.asarray(mesh.cells, dtype=np.int64),
                element_densities=res.element_densities,
                solid_element_mask=res.solid_element_mask,
                compliance_history=np.asarray(res.compliance_history, dtype=np.float64),
            )
            ctx.record_artifact(npz_path)
            doc["artifact_npz"] = ctx.relative_path(npz_path)
        return doc

    reg.register(
        CapabilitySpec(
            name="optimize.topology_simp_3d",
            domain=CapabilityDomain.OPTIMIZE,
            summary="Run 3D SIMP topology optimization and check the result on finer meshes.",
            description=(
                "Density-based 3D SIMP with cone filter, Heaviside projection and exact "
                "adjoint sensitivities. The thresholded solid is solved again on finer "
                "meshes of its shape until the numbers settle; the certified numbers are "
                "those of the finest one, and mesh_check shows how far the coarse mesh "
                "of the search was off."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "lx_mm": {"type": "number", "minimum": 2.0},
                    "ly_mm": {"type": "number", "minimum": 2.0},
                    "lz_mm": {"type": "number", "minimum": 1.0},
                    "nx": {"type": "integer", "minimum": 2, "maximum": 12},
                    "ny": {"type": "integer", "minimum": 1, "maximum": 8},
                    "nz": {"type": "integer", "minimum": 1, "maximum": 6},
                    "volume_fraction": {
                        "type": "number",
                        "minimum": 0.1,
                        "maximum": 0.95,
                    },
                    "penalization": {"type": "number", "minimum": 1.0, "maximum": 5.0},
                    "filter_radius_mm": {"type": "number", "minimum": 0.0},
                    "max_iterations": {"type": "integer", "minimum": 1, "maximum": 60},
                    "threshold_density": {
                        "type": "number",
                        "minimum": 0.05,
                        "maximum": 0.99,
                    },
                    "youngs_modulus_mpa": {"type": "number", "minimum": 1.0},
                    "poisson_ratio": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 0.49,
                    },
                    "traction_y_mpa": {"type": "number"},
                    "output_dir": {"type": "string"},
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.SOLVER_ORACLE,
            default_fem_solves=6,
            tags=("topology-optimization", "simp", "generative", "3d"),
        ),
        _run_topology_simp_3d,
    )

    def _run_ffd_shape_3d(
        ctx: HarnessContext, args: Mapping[str, Any]
    ) -> dict[str, Any]:
        from piginot.contracts import MaterialSpec, Quantity, Unit
        from piginot.fem.backend_3d import DirichletBC3D, TractionBC3D
        from piginot.geometry.mesh3d import make_brick_tet4_mesh
        from piginot.optimization.ffd_shape_opt_3d import optimize_3d_ffd_shape

        mesh = make_brick_tet4_mesh(
            float(args.get("lx_mm", 20.0)),
            float(args.get("ly_mm", 8.0)),
            float(args.get("lz_mm", 8.0)),
            nx=int(args.get("nx", 3)),
            ny=int(args.get("ny", 1)),
            nz=int(args.get("nz", 1)),
        )
        ctx.check_dofs(len(mesh.nodes) * 3)
        budget = _mesh_check_budget(ctx)
        ctx.consume_fem_solves(1)
        mat = MaterialSpec(
            name="ffd-nh",
            model="compressible_neo_hookean",
            properties={
                "elastic_modulus": Quantity(
                    float(args.get("youngs_modulus_mpa", 100.0)), Unit.MPA
                ).to_canonical(),
                "poisson_ratio": Quantity(
                    float(args.get("poisson_ratio", 0.30)), Unit.ONE
                ).to_canonical(),
            },
        )
        res = optimize_3d_ffd_shape(
            mesh,
            mat,
            dirichlet_bcs=(
                DirichletBC3D("clamp", ("x_min",), ("x", "y", "z"), (0.0, 0.0, 0.0)),
            ),
            traction_bcs=(
                TractionBC3D(
                    "load",
                    ("x_max",),
                    (float(args.get("traction_x_mpa", 0.4)), 0.0, 0.0),
                ),
            ),
            max_displacement_limit_mm=float(
                args.get("max_displacement_limit_mm", 0.25)
            ),
            design_mesh_limit_mm=(
                float(args["design_mesh_limit_mm"])
                if "design_mesh_limit_mm" in args
                else None
            ),
            iterations=int(args.get("iterations", 4)),
            mesh_check_budget=budget,
        )
        if res.mesh_check is not None:
            ctx.consume_fem_solves(res.mesh_check.fem_solves)
        ctx.set_receipt(res.receipt_sha256)
        doc = res.document()
        if args.get("output_dir"):
            out_dir = ctx.resolve_path(str(args["output_dir"]))
            out_dir.mkdir(parents=True, exist_ok=True)
            npz_path = out_dir / "ffd_3d_result.npz"
            np.savez_compressed(
                npz_path,
                initial_nodes=np.asarray(mesh.nodes, dtype=np.float64),
                optimized_nodes=np.asarray(res.optimized_mesh.nodes, dtype=np.float64),
                cells=np.asarray(mesh.cells, dtype=np.int64),
                surface_triangles=np.asarray(mesh.surface_triangles, dtype=np.int64),
                delta_control_mm=res.delta_control_mm,
            )
            ctx.record_artifact(npz_path)
            doc["artifact_npz"] = ctx.relative_path(npz_path)
        return doc

    reg.register(
        CapabilitySpec(
            name="optimize.ffd_shape_3d",
            domain=CapabilityDomain.OPTIMIZE,
            summary="Optimize 3D solid shape via Bernstein FFD cage with det J > 0 & FEM guard.",
            description=(
                "Minimizes 3D mass via Free-Form Deformation subject to a FEM displacement "
                "bound. The shape it ends with is solved again on finer meshes; where the "
                "bound does not hold there, the call says so and suggests what to hold "
                "the optimiser's own mesh to (design_mesh_limit_mm)."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "lx_mm": {"type": "number", "minimum": 2.0},
                    "ly_mm": {"type": "number", "minimum": 2.0},
                    "lz_mm": {"type": "number", "minimum": 2.0},
                    "nx": {"type": "integer", "minimum": 1, "maximum": 8},
                    "ny": {"type": "integer", "minimum": 1, "maximum": 4},
                    "nz": {"type": "integer", "minimum": 1, "maximum": 4},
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
                    "max_displacement_limit_mm": {"type": "number", "minimum": 1.0e-5},
                    "design_mesh_limit_mm": {
                        "type": "number",
                        "minimum": 1.0e-5,
                        "description": (
                            "Hold the optimiser's own mesh to less than the limit, "
                            "where a finer mesh shows that it is too stiff. The limit "
                            "is still what is checked."
                        ),
                    },
                    "iterations": {"type": "integer", "minimum": 1, "maximum": 20},
                    "output_dir": {"type": "string"},
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.SOLVER_ORACLE,
            default_fem_solves=4,
            tags=("ffd", "shape-optimization", "generative", "3d"),
        ),
        _run_ffd_shape_3d,
    )


def _register_v4_fleet_continual_capabilities(reg: CapabilityRegistry) -> None:
    """Register V4-5 distributed fleet execution and continual qualification status."""

    def _fleet_submit_3d(
        ctx: HarnessContext, args: Mapping[str, Any]
    ) -> dict[str, Any]:
        from piginot.training.fleet import (
            FleetTaskSpec,
            KubernetesJobFleet,
            LocalMultiprocessFleet,
            SlurmScriptFleet,
            WorkerBackend,
        )

        backend_kind = str(args.get("backend", "local-threads"))
        job_id = str(args.get("job_id", "fleet-3d-batch"))
        raw_tasks = args.get("tasks", [{"lx_mm": 18.0}, {"lx_mm": 22.0}])
        tasks = [
            FleetTaskSpec(task_id=f"t{i:03d}", payload=dict(item))
            for i, item in enumerate(raw_tasks)
        ]
        if backend_kind in ("local-threads", "local-multiprocess"):
            ctx.consume_fem_solves(len(tasks))
        workdir = ctx.resolve_path(str(args.get("workdir", "fleet-jobs")))
        backend: WorkerBackend
        if backend_kind == "slurm":
            backend = SlurmScriptFleet()
        elif backend_kind == "kubernetes":
            backend = KubernetesJobFleet()
        elif backend_kind == "local-multiprocess":
            backend = LocalMultiprocessFleet(
                max_workers=int(args.get("max_workers", 2)), use_threads=False
            )
        else:
            backend = LocalMultiprocessFleet(
                max_workers=int(args.get("max_workers", 2)), use_threads=True
            )
        rep = backend.submit_batch(job_id, tasks, workdir=workdir)
        return rep.document()

    reg.register(
        CapabilitySpec(
            name="governance.fleet_submit_3d",
            domain=CapabilityDomain.GOVERNANCE,
            summary="Dispatch a batch of 3D FEM tasks to Local, Slurm, or Kubernetes fleet workers.",
            description="Orchestrates parallel local solves or emits deterministic Slurm/K8s manifests.",
            input_schema={
                "type": "object",
                "properties": {
                    "backend": {
                        "type": "string",
                        "enum": [
                            "local-threads",
                            "local-multiprocess",
                            "slurm",
                            "kubernetes",
                        ],
                    },
                    "job_id": {"type": "string"},
                    "workdir": {"type": "string"},
                    "max_workers": {"type": "integer", "minimum": 1, "maximum": 16},
                    "tasks": {
                        "type": "array",
                        "items": {"type": "object"},
                        "minItems": 1,
                    },
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.SOLVER_ORACLE,
            default_fem_solves=2,
            tags=("fleet", "slurm", "kubernetes", "parallel", "3d"),
        ),
        _fleet_submit_3d,
    )

    def _continual_status(
        ctx: HarnessContext, args: Mapping[str, Any]
    ) -> dict[str, Any]:
        from piginot.serving.audit_ledger import SignedAuditLedger
        from piginot.store.dataset_3d import ShardedMeshDataset3D

        ledger_p = ctx.resolve_path(str(args.get("ledger_path", "audit-ledger.jsonl")))
        ds_p = ctx.resolve_path(str(args.get("dataset_dir", "dataset-3d")))
        ledger = SignedAuditLedger(ledger_p)
        ds = ShardedMeshDataset3D(ds_p)
        chain_valid, chain_errors = ledger.verify_chain()
        return {
            "ledger_valid": chain_valid,
            "ledger_errors": list(chain_errors),
            "ledger_entry_count": len(ledger.read_entries()),
            "fallback_count": len(ledger.query_fallbacks()),
            "dataset": ds.summary(),
        }

    reg.register(
        CapabilitySpec(
            name="governance.continual_status",
            domain=CapabilityDomain.GOVERNANCE,
            summary="Inspect SignedAuditLedger integrity, fallback backlog & sharded 3D dataset status.",
            description="Reports continual qualification readiness and hash-chain verification.",
            input_schema={
                "type": "object",
                "properties": {
                    "ledger_path": {"type": "string"},
                    "dataset_dir": {"type": "string"},
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("continual", "clpm", "audit-ledger", "dataset-3d"),
        ),
        _continual_status,
    )

    def _continual_query_fallbacks(
        ctx: HarnessContext, args: Mapping[str, Any]
    ) -> dict[str, Any]:
        from piginot.serving.audit_ledger import SignedAuditLedger

        ledger_p = ctx.resolve_path(str(args.get("ledger_path", "audit-ledger.jsonl")))
        limit = int(args.get("limit", 50))
        min_trigger = int(args.get("min_fallbacks_to_trigger", 1))
        ledger = SignedAuditLedger(ledger_p)
        chain_valid, chain_errors = ledger.verify_chain()
        if not chain_valid:
            return {
                "ledger_valid": False,
                "ledger_errors": list(chain_errors),
                "fallback_count": 0,
                "ready_for_cycle": False,
                "fallbacks": [],
            }
        fallbacks = ledger.query_fallbacks()
        selected = fallbacks[-limit:] if limit > 0 else []
        return {
            "ledger_valid": True,
            "ledger_errors": [],
            "fallback_count": len(fallbacks),
            "min_fallbacks_to_trigger": min_trigger,
            "ready_for_cycle": len(fallbacks) >= min_trigger,
            "fallbacks": [dict(entry) for entry in selected],
        }

    reg.register(
        CapabilitySpec(
            name="governance.continual_query_fallbacks",
            domain=CapabilityDomain.GOVERNANCE,
            summary="Verify SignedAuditLedger chain and inspect queued FEM_FALLBACK / OOD_REFUSED events.",
            description=(
                "Read-only CLPM preflight inspecting hash-chain integrity and listing "
                "fallback/OOD events eligible to trigger a continual qualification cycle."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "ledger_path": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 500},
                    "min_fallbacks_to_trigger": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 1000,
                    },
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("continual", "clpm", "fallbacks", "ood", "audit-ledger"),
        ),
        _continual_query_fallbacks,
    )

    def _continual_run_cycle(
        ctx: HarnessContext, args: Mapping[str, Any]
    ) -> dict[str, Any]:
        from piginot.contracts.canonical import strict_json_loads
        from piginot.training.continual_clpm import (
            ContinualQualificationConfig,
            run_continual_cycle_from_spec,
        )

        ctx.consume_training_epochs(1)
        cycle_id = str(args["cycle_id"])
        active_dir = ctx.resolve_path(str(args["active_checkpoint_dir"]))
        ledger_p = ctx.resolve_path(str(args.get("ledger_path", "audit-ledger.jsonl")))
        ds_p = ctx.resolve_path(str(args.get("dataset_dir", "dataset-3d")))
        wd_p = ctx.resolve_path(str(args.get("workdir", "clpm-workdir")))

        fb_ds_arg = args.get("fallback_dataset_dir")
        fb_json_arg = args.get("solved_fallbacks_path")
        fb_ds_p = None if fb_ds_arg is None else ctx.resolve_path(str(fb_ds_arg))
        fb_json_p = None if fb_json_arg is None else ctx.resolve_path(str(fb_json_arg))

        cand_arg = args.get("shadow_candidate_dir")
        cand_p = None if cand_arg is None else ctx.resolve_path(str(cand_arg))

        hitl_arg = args.get("hitl_signoff_path")
        hitl_p = None if hitl_arg is None else ctx.resolve_path(str(hitl_arg))

        eval_inline = args.get("shadow_evaluation")
        eval_path_arg = args.get("shadow_evaluation_path")
        if (eval_inline is None) == (eval_path_arg is None):
            raise ValueError(
                "provide exactly one of shadow_evaluation or shadow_evaluation_path"
            )
        if eval_path_arg is not None:
            eval_p = ctx.resolve_path(str(eval_path_arg))
            loaded_eval = strict_json_loads(eval_p.read_text(encoding="utf-8"))
            if not isinstance(loaded_eval, Mapping):
                raise ValueError("shadow_evaluation_path must contain a JSON object")
            shadow_eval: Mapping[str, Any] = loaded_eval
        else:
            assert isinstance(eval_inline, Mapping)
            shadow_eval = eval_inline

        cfg = ContinualQualificationConfig(
            min_fallbacks_to_trigger=int(args.get("min_fallbacks_to_trigger", 1)),
            max_holdout_regression_tol=float(
                args.get("max_holdout_regression_tol", 1.0e-6)
            ),
            max_allowed_holdout_error=float(
                args.get("max_allowed_holdout_error", 0.25)
            ),
            require_fallback_improvement=bool(
                args.get("require_fallback_improvement", True)
            ),
            replay_max_records=int(args.get("replay_max_records", 64)),
            require_hitl_signoff=bool(args.get("require_hitl_signoff", False)),
        )
        pointer_p = wd_p / "active-checkpoint.json"
        ctx.record_input(pointer_p)  # Left by an earlier cycle in this folder.
        res = run_continual_cycle_from_spec(
            cycle_id=cycle_id,
            active_checkpoint_dir=active_dir,
            ledger_path=ledger_p,
            dataset_dir=ds_p,
            workdir=wd_p,
            shadow_evaluation=shadow_eval,
            fallback_dataset_dir=fb_ds_p,
            solved_fallbacks_path=fb_json_p,
            shadow_candidate_dir=cand_p,
            hitl_signoff_path=hitl_p,
            config=cfg,
        )
        ctx.set_receipt(res.receipt_sha256)
        if pointer_p.is_file():
            ctx.record_artifact(pointer_p)
        doc = res.document()
        doc["state_history"] = [snap.state.value for snap in res.state_history]
        return doc

    reg.register(
        CapabilitySpec(
            name="governance.continual_run_cycle",
            domain=CapabilityDomain.GOVERNANCE,
            summary="Execute one fail-closed Continual Qualification Loop (CLPM) cycle with shadow gating.",
            description=(
                "Verifies SignedAuditLedger integrity, checks ShardedMeshDataset3D split leakage, "
                "curates replay-protected batches, evaluates shadow vs. active metrics on frozen blind "
                "HOLDOUT + fallbacks, enforces optional HITL signoff, and atomically promotes or rolls back."
            ),
            input_schema={
                "type": "object",
                "required": ["cycle_id", "active_checkpoint_dir"],
                "properties": {
                    "cycle_id": {"type": "string"},
                    "active_checkpoint_dir": {"type": "string"},
                    "ledger_path": {"type": "string"},
                    "dataset_dir": {"type": "string"},
                    "workdir": {"type": "string"},
                    "fallback_dataset_dir": {"type": "string"},
                    "solved_fallbacks_path": {"type": "string"},
                    "shadow_candidate_dir": {"type": "string"},
                    "shadow_evaluation": {"type": "object"},
                    "shadow_evaluation_path": {"type": "string"},
                    "hitl_signoff_path": {"type": "string"},
                    "min_fallbacks_to_trigger": {"type": "integer", "minimum": 1},
                    "max_holdout_regression_tol": {"type": "number", "minimum": 0.0},
                    "max_allowed_holdout_error": {"type": "number", "minimum": 0.0},
                    "require_fallback_improvement": {"type": "boolean"},
                    "replay_max_records": {"type": "integer", "minimum": 1},
                    "require_hitl_signoff": {"type": "boolean"},
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.TRAINING_JOB,
            tags=(
                "continual",
                "clpm",
                "promotion",
                "rollback",
                "hitl",
                "audit-ledger",
            ),
        ),
        _continual_run_cycle,
    )


def _register_run2_reuse_economics(reg: CapabilityRegistry) -> None:
    """Break-even reuse decision: serve, test-time LoRA, retrain, or exact FEM."""

    def _decide_reuse(
        _ctx: HarnessContext, args: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        from piginot.verification.amortization import (
            ReuseCosts,
            RevisionKind,
            reuse_decision,
        )

        decision = reuse_decision(
            ReuseCosts(**dict(args["costs"])),
            revision=RevisionKind(str(args.get("revision", "parameter_shift"))),
            expected_queries=float(args["expected_queries"]),
        )
        doc = decision.document()
        doc["adapt_allowed"] = decision.adapt_allowed
        return doc

    reg.register(
        CapabilitySpec(
            name="governance.decide_reuse",
            domain=CapabilityDomain.GOVERNANCE,
            summary="Decide whether to serve, adapt (LoRA), retrain, or fall back to exact FEM after a revision.",
            description=(
                "Break-even reuse economics: totals the cost of each path for the expected remaining "
                "query count after a parameter, boundary-operator or geometry change and returns the "
                "cheapest option plus each path's break-even query count. Ties resolve to exact FEM. "
                "Pass the same object as `reuse_gate` to any training capability to enforce it."
            ),
            input_schema={
                "type": "object",
                "required": ["costs", "expected_queries"],
                "properties": {
                    "costs": {
                        "type": "object",
                        "required": [
                            "fem_seconds",
                            "inference_seconds",
                            "lora_adapt_seconds",
                            "retrain_seconds",
                        ],
                        "properties": {
                            "fem_seconds": {"type": "number", "exclusiveMinimum": 0},
                            "inference_seconds": {
                                "type": "number",
                                "exclusiveMinimum": 0,
                            },
                            "lora_adapt_seconds": {"type": "number", "minimum": 0},
                            "retrain_seconds": {"type": "number", "minimum": 0},
                            "recalibration_cases": {"type": "integer", "minimum": 0},
                            "lora_rollback_probability": {
                                "type": "number",
                                "minimum": 0,
                                "maximum": 1,
                            },
                            "fem_fallback_rate": {
                                "type": "number",
                                "minimum": 0,
                                "maximum": 1,
                                "description": (
                                    "Fraction of served predictions their check sends "
                                    "back to FEM; each pays the prediction and one solve."
                                ),
                            },
                        },
                        "additionalProperties": False,
                    },
                    "expected_queries": {"type": "number", "minimum": 0},
                    "revision": {
                        "type": "string",
                        "enum": [
                            "none",
                            "parameter_shift",
                            "boundary_operator_change",
                            "geometry_change",
                        ],
                    },
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("break-even", "economics", "reuse", "lora", "qualification", "run2"),
        ),
        _decide_reuse,
    )


def _register_run2_amortized_identification(reg: CapabilityRegistry) -> None:
    """One-pass constitutive identification from full-field frames."""

    def _identify(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        import hashlib

        from piginot.materials.neural_polyconvex import save_neural_material
        from piginot.operators.amortized_constitutive import (
            identify_material,
            load_amortized_operator,
            observation_from_npz,
        )

        op = load_amortized_operator(ctx.resolve_path(str(args["operator_path"])))
        obs = observation_from_npz(ctx.resolve_path(str(args["observation_path"])))
        doc = identify_material(
            op,
            obs,
            max_stretch=float(args.get("max_stretch", 1.5)),
            points=int(args.get("points", 25)),
        )
        material = doc.pop("material")
        raw_out = args.get("output_path")
        if raw_out is not None:
            out = ctx.resolve_path(str(raw_out))
            # The standard authenticated neural-material artifact (safetensors + content
            # hash), so it can go straight to materials.admit_neural_pann.
            save_neural_material(material, out)
            doc["material_state_path"] = ctx.record_artifact(out)
        ctx.set_receipt(hashlib.sha256(str(doc["theta_sha256"]).encode()).hexdigest())
        doc["epistemic_note"] = (
            "Identified by a learned operator in one forward pass; admissible by construction. "
            "Not experimentally validated: run validate.experimental_vv10 before any physical claim."
        )
        return doc

    reg.register(
        CapabilitySpec(
            name="identify.amortized_material",
            domain=CapabilityDomain.SURROGATE,
            summary="Identify a polyconvex hyperelastic material from full-field DIC frames in one forward pass.",
            description=(
                "Loads a trained amortized operator and an observation (.npz with load_factors, "
                "reactions and per-frame element deformation gradients frame_f2d), returns the identified "
                "material's admissibility checks (stress-free reference, objectivity) and a uniaxial "
                "response curve. Replaces an iterative inverse-FEM loop when a trained operator exists. "
                "Claims stay UNVALIDATED."
            ),
            input_schema={
                "type": "object",
                "required": ["operator_path", "observation_path"],
                "properties": {
                    "operator_path": {"type": "string"},
                    "observation_path": {"type": "string"},
                    "output_path": {"type": "string"},
                    "max_stretch": {
                        "type": "number",
                        "exclusiveMinimum": 1.0,
                        "maximum": 3.0,
                    },
                    "points": {"type": "integer", "minimum": 3, "maximum": 200},
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("constitutive", "dic", "inverse", "amortized", "pann", "run2"),
        ),
        _identify,
    )


def register_capabilities(reg: CapabilityRegistry) -> None:
    """Register all surrogate_governance capabilities into ``reg``."""
    _register_surrogate_opt_ingest_export_governance(reg)
    register_bundle_3d_capabilities(reg)
    register_part_learning(reg)
    register_part_answers(reg)
    register_method_choice(reg)
    register_part_judge_teaching(reg)
    register_part_judging(reg)
    register_band_checks(reg)
    register_credibility(reg)
    register_edge_export_capabilities(reg)
    register_reference_solver_capabilities(reg)
    _register_run2_reuse_economics(reg)
    _register_run2_amortized_identification(reg)
    _register_v4_generative_capabilities(reg)
    _register_v4_fleet_continual_capabilities(reg)


__all__ = ("register_capabilities",)
