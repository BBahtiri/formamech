"""Active digital twin experiment planning, band diagnostics, and benchmark capabilities.

Exposes three capabilities without adding a new top-level domain registrar:

- ``identify.recommend_next_measurement_3d`` — decision-driven EVSI and information-gain
  ranking of candidate sensor placements, support inspections, or stopping on the
  current linear-elastic sensor twin.
- ``identify.audit_band_identifiability`` — zero-solve audit of prediction-band
  coverage, band width, missing bands, and signed-torque telemetry bidirectionality.
- ``governance.run_active_twin_benchmark`` — built-in equal-cost frozen-policy
  3-channel active twin benchmark (``decision_voi`` vs. matched information gain,
  always-fourth-channel, and never-ask baselines).
"""

from __future__ import annotations

import os
import re
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

from piginot.contracts.canonical import canonical_json_bytes
from piginot.harness.artifacts import ArtifactKind
from piginot.harness.contracts import CapabilityDomain, CapabilitySpec, CostClass
from piginot.harness.domains.identify import (
    _RECONSTRUCT_PROPERTIES,
    _calibration_summary,
    _load_context,
    _material,
    _twin_setup,
)
from piginot.harness.registry import CapabilityRegistry
from piginot.harness.session import HarnessContext

if TYPE_CHECKING:
    from piginot.identify.band_diagnostics import JointUnit
    from piginot.identify.experiment_planner import PolicyMode

# Mirrored lightweight constants so build_default_registry() never imports
# scipy/torch/fem engines at discovery time (parity verified in tests).
_ACTIVE_TWIN_SCOPE = (
    "Decision-driven experimental design over linear-elastic FEM sensor-twin "
    "hypotheses (small strain, elastic regime, stated supports and material). "
    "Expected decision-risk reduction and information gain are computed from "
    "the Gaussian posterior predictive distribution of the tested hypotheses "
    "only. A recommendation to take no further evidence holds only within the "
    "candidate hypothesis set and stated loss model; unmodelled supports, "
    "yielding, contact, or sensor placement errors remain outside scope. "
    "Numerical inference only; not an experimental validation."
)
_BAND_AUDIT_SCOPE = (
    "Diagnostic audit of prediction-band coverage, width informativeness, "
    "missing bands, and presence or bidirectionality of signed torque "
    "telemetry. Numerical diagnostic only; not an experimental validation."
)
_ACTIVE_TWIN_BENCHMARK_SCOPE = (
    "Equal-cost frozen-policy benchmark of decision-driven 3-channel active "
    "digital twin measurement planning against matched-budget information gain, "
    "always-read-fourth-channel, and never-ask baselines. Synthetic LinearPartModel "
    "runs evaluate linear-elastic FEM surrogates under stated supports and noise; "
    "retrospective SUM4Re replays re-score recorded laboratory beam datasets using "
    "a split-calibrated model. All outputs are numerical verification or "
    "retrospective evaluation only and do not establish blind experimental "
    "validation (experimental_validation_tier remains UNVALIDATED)."
)
_DEFAULT_MAX_INFORMATIVE_BAND_DEG = 45.0
_DEFAULT_MAX_INFORMATIVE_BAND_MM = 10.0
_DEFAULT_MAX_OUTSIDE_SHARE = 0.05
_DEFAULT_MIN_SIGN_SHARE = 0.05
_DEFAULT_BENCH_FALSE_PASS_COST = 30.0
_DEFAULT_BENCH_FALSE_FAIL_COST = 10.0
_DEFAULT_BENCH_UNRESOLVED_COST = 4.0
_DEFAULT_BENCH_MC_OUTER_SAMPLES = 64
_DEFAULT_BENCH_STRESS_DRAWS = 256

_SHARED_TWIN_KEYS: tuple[str, ...] = (
    "workspace_dir",
    "readings_path",
    "clamped_faces",
    "supported_faces",
    "alternative_supports",
    "candidate_load_faces",
    "max_loaded_faces",
    "material",
    "allowable_von_mises_mpa",
    "noise_sigma_microstrain",
    "noise_sigma_mm",
    "model_error_fraction",
    "folds",
    "draws",
    "seed",
    "use_calibration",
)


def _write_json_atomic(path: Path, doc: Mapping[str, Any]) -> Path:
    """Atomically write canonical UTF-8 JSON (rejecting NaN/Infinity)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = canonical_json_bytes(doc) + b"\n"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return path


def _sanitize_action_id(raw_id: str, index: int, seen: set[str]) -> str:
    """Convert an arbitrary label into a unique ``^[a-z0-9][a-z0-9_-]{0,47}$`` id."""
    cleaned = re.sub(r"[^a-z0-9_-]+", "_", raw_id.strip().lower()).strip("_-")
    if not cleaned:
        base = f"cand_{index + 1}"
    elif not cleaned[0].isalnum():
        base = f"s_{cleaned}"
    else:
        base = cleaned
    base = base[:48].rstrip("_-") or f"cand_{index + 1}"
    candidate = base
    suffix = 1
    while candidate in seen:
        tag = f"_{suffix}"
        candidate = f"{base[: 48 - len(tag)].rstrip('_-') or 'c'}{tag}"
        suffix += 1
    seen.add(candidate)
    return candidate


def _recommend_fem_solve_estimate(_ctx: HarnessContext, args: Mapping[str, Any]) -> int:
    return 1 + len(args.get("alternative_supports") or ())


def _benchmark_fem_solve_estimate(
    _ctx: HarnessContext, _args: Mapping[str, Any]
) -> int:
    return 2


def register_capabilities(reg: CapabilityRegistry) -> None:
    """Register active digital twin capabilities into ``reg``."""

    def _recommend(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        from piginot.identify.experiment_planner import (
            ACTIVE_TWIN_REQUEST_FILENAME,
            CandidateMeasurementAction,
            ExperimentPolicy,
            TwinDecisionRequirement,
            load_candidate_sensors,
            plan_next_measurement,
        )
        from piginot.identify.response import LinearPartModel, build_sensor_operator
        from piginot.identify.sensors import read_sensor_file

        ws, mesh, brief, _brief_doc = _load_context(ctx, args)
        readings_path = ctx.resolve_path(str(args["readings_path"]))
        obs = read_sensor_file(readings_path)
        material = _material(args, brief)
        supports, hypotheses, settings, calibration, allowable = _twin_setup(
            ctx, args, mesh, brief, ws, material
        )

        if "safety_factor_target" in args:
            sf_target = float(args["safety_factor_target"])
        elif brief is not None:
            sf_target = float(brief.safety_factor_target)
        else:
            sf_target = 1.5
        raw_disp_limit = args.get("max_displacement_mm")
        disp_limit = None if raw_disp_limit is None else float(raw_disp_limit)
        requirement = TwinDecisionRequirement(
            allowable_von_mises_mpa=allowable,
            safety_factor_target=sf_target,
            max_displacement_mm_limit=disp_limit,
        )
        policy = ExperimentPolicy(
            mode=cast("PolicyMode", str(args.get("policy_mode", "decision_voi"))),
            false_pass_cost=float(args.get("false_pass_cost", 15.0)),
            false_fail_cost=float(args.get("false_fail_cost", 5.0)),
            unresolved_cost=float(args.get("unresolved_cost", 2.0)),
            min_net_benefit=float(args.get("min_net_benefit", 0.0)),
            min_info_gain_per_cost=float(args.get("min_info_gain_per_cost", 0.0)),
            mc_outer_samples=int(args.get("mc_outer_samples", 96)),
            stress_draws_per_hypothesis=int(
                args.get("stress_draws_per_hypothesis", 128)
            ),
            seed=int(args.get("seed", 0)),
        )

        sensor_cost = float(args.get("sensor_cost", 1.0))
        candidate_actions: list[CandidateMeasurementAction] = []
        seen_ids: set[str] = set()
        raw_cand_path = args.get("candidate_sensors_path")
        if isinstance(raw_cand_path, str) and raw_cand_path.strip():
            cand_path = ctx.resolve_path(raw_cand_path)
            cand_readings = load_candidate_sensors(cand_path)
            for idx, reading in enumerate(cand_readings):
                aid = _sanitize_action_id(reading.sensor_id, idx, seen_ids)
                candidate_actions.append(
                    CandidateMeasurementAction(
                        action_id=aid,
                        kind="sensor_placement",
                        label=f"Measure {reading.kind} at {reading.sensor_id}",
                        cost=sensor_cost,
                        sensor=reading,
                    )
                )

        if bool(args.get("include_support_inspection", True)) and len(supports) >= 2:
            raw_support_cost = args.get("support_inspection_cost")
            support_cost = 1.0 if raw_support_cost is None else float(raw_support_cost)
            aid = _sanitize_action_id(
                "support_inspection", len(candidate_actions), seen_ids
            )
            candidate_actions.append(
                CandidateMeasurementAction(
                    action_id=aid,
                    kind="support_inspection",
                    label="Verify active support configuration",
                    cost=support_cost,
                )
            )

        ctx.check_dofs(len(mesh.nodes) * 3)
        ctx.check_mesh_3d(mesh)
        ctx.consume_fem_solves(len(supports))

        models = [
            LinearPartModel(
                mesh, material.youngs_modulus_mpa, material.poisson_ratio, s
            )
            for s in supports
        ]
        operator = build_sensor_operator(mesh, obs.readings)
        report = plan_next_measurement(
            models,
            operator,
            obs,
            hypotheses,
            requirement=requirement,
            policy=policy,
            candidate_actions=candidate_actions,
            settings=settings,
            auto_generate_surface_candidates=bool(
                args.get("auto_surface_candidates", True)
            ),
            max_surface_candidates=int(args.get("max_surface_candidates", 8)),
            candidate_sensor_kind=cast(
                Literal["strain", "displacement"],
                str(args.get("candidate_sensor_kind", "strain")),
            ),
            gage_length_mm=float(args.get("gage_length_mm", 5.0)),
            sensor_cost=sensor_cost,
        )

        out_path = ws.root / ACTIVE_TWIN_REQUEST_FILENAME
        with ctx.writing_results():
            _write_json_atomic(out_path, report.document())
            ctx.record_artifact(out_path)
            ctx.set_receipt(report.receipt_sha256)
        ctx.state_kv["last_3d_workspace"] = ctx.relative_path(ws.root)
        return {
            **report.document(),
            "workspace_dir": ctx.relative_path(ws.root),
            "report_path": ctx.relative_path(out_path),
            "calibration": _calibration_summary(ctx, ws, calibration, settings, args),
        }

    recommend_props: dict[str, Any] = {
        key: _RECONSTRUCT_PROPERTIES[key] for key in _SHARED_TWIN_KEYS
    }
    recommend_props.update(
        {
            "safety_factor_target": {
                "type": "number",
                "minimum": 1.0,
                "maximum": 20.0,
                "description": (
                    "Target safety factor for pass/fail decision risk; defaults to "
                    "the design brief's target when present, otherwise 1.5."
                ),
            },
            "max_displacement_mm": {
                "type": "number",
                "exclusiveMinimum": 0.0,
                "description": "Optional displacement limit included in the pass event.",
            },
            "candidate_sensors_path": {
                "type": "string",
                "description": (
                    "Optional value-free CSV or JSON file listing candidate sensor "
                    "locations and directions to score."
                ),
            },
            "auto_surface_candidates": {
                "type": "boolean",
                "default": True,
                "description": (
                    "Automatically propose surface measurement locations oriented "
                    "along the difference between the leading competing explanations."
                ),
            },
            "max_surface_candidates": {
                "type": "integer",
                "minimum": 0,
                "maximum": 24,
                "default": 8,
            },
            "candidate_sensor_kind": {
                "type": "string",
                "enum": ["strain", "displacement"],
                "default": "strain",
            },
            "gage_length_mm": {
                "type": "number",
                "minimum": 0.0,
                "default": 5.0,
            },
            "sensor_cost": {
                "type": "number",
                "exclusiveMinimum": 0.0,
                "default": 1.0,
            },
            "support_inspection_cost": {
                "type": "number",
                "exclusiveMinimum": 0.0,
                "description": (
                    "Cost assigned to verifying the active support configuration "
                    "when two or more supports are tested; defaults to 1.0."
                ),
            },
            "include_support_inspection": {
                "type": "boolean",
                "default": True,
            },
            "policy_mode": {
                "type": "string",
                "enum": ["decision_voi", "information_gain"],
                "default": "decision_voi",
            },
            "false_pass_cost": {
                "type": "number",
                "exclusiveMinimum": 0.0,
                "default": 15.0,
            },
            "false_fail_cost": {
                "type": "number",
                "exclusiveMinimum": 0.0,
                "default": 5.0,
            },
            "unresolved_cost": {
                "type": "number",
                "exclusiveMinimum": 0.0,
                "default": 2.0,
            },
            "min_net_benefit": {
                "type": "number",
                "minimum": 0.0,
                "default": 0.0,
            },
            "min_info_gain_per_cost": {
                "type": "number",
                "minimum": 0.0,
                "default": 0.0,
            },
            "mc_outer_samples": {
                "type": "integer",
                "minimum": 16,
                "maximum": 1000,
                "default": 96,
            },
            "stress_draws_per_hypothesis": {
                "type": "integer",
                "minimum": 32,
                "maximum": 2000,
                "default": 128,
            },
        }
    )

    reg.register(
        CapabilitySpec(
            name="identify.recommend_next_measurement_3d",
            domain=CapabilityDomain.INGEST_VALIDATE,
            summary=(
                "Rank next sensor placements or support inspections by expected "
                "decision value of information."
            ),
            description=(
                "Evaluates competing linear-elastic sensor-twin hypotheses under an "
                "asymmetric Bayes decision loss (false_pass_cost, false_fail_cost, "
                "unresolved_cost) and ranks candidate sensor placements, support "
                "inspections, and taking no further evidence by expected value of "
                "sample information (EVSI) or information gain per unit cost. Fails "
                "closed without ranking when held-out misfit, yield stress, or "
                "small-strain limits falsify the linear-elastic twin."
            ),
            input_schema={
                "type": "object",
                "required": ["readings_path"],
                "properties": recommend_props,
                "additionalProperties": False,
            },
            cost_class=CostClass.SOLVER_ORACLE,
            default_fem_solves=1,
            fem_solve_estimate=_recommend_fem_solve_estimate,
            tags=(
                "identify",
                "3d",
                "sensors",
                "active-twin",
                "experiment-design",
                "evsi",
            ),
            epistemic_scope=_ACTIVE_TWIN_SCOPE,
        ),
        _recommend,
    )

    def _audit_bands(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        from piginot.identify.band_diagnostics import (
            BAND_IDENTIFIABILITY_FILENAME,
            audit_band_identifiability,
        )

        rp: Path | None = None
        raw_report_path = args.get("report_path")
        if isinstance(raw_report_path, str) and raw_report_path.strip():
            rp = ctx.resolve_path(raw_report_path)
            ctx.record_input(rp)

        jp: Path | None = None
        raw_log_path = args.get("joint_log_path")
        if isinstance(raw_log_path, str) and raw_log_path.strip():
            jp = ctx.resolve_path(raw_log_path)
            ctx.record_input(jp, ArtifactKind.JOINT_LOG)

        raw_motions = args.get("motions")
        motions = (
            cast(Mapping[str, Mapping[str, Any]], raw_motions)
            if raw_motions is not None
            else None
        )
        raw_units = args.get("joint_units")
        joint_units = (
            cast("Mapping[str, JointUnit]", raw_units)
            if raw_units is not None
            else None
        )
        expected_motions = tuple(str(m) for m in (args.get("expected_motions") or ()))

        report = audit_band_identifiability(
            report_path=rp,
            motions=motions,
            expected_motions=expected_motions,
            joint_log_path=jp,
            joint_units=joint_units,
            max_informative_band_deg=float(
                args.get("max_informative_band_deg", _DEFAULT_MAX_INFORMATIVE_BAND_DEG)
            ),
            max_informative_band_mm=float(
                args.get("max_informative_band_mm", _DEFAULT_MAX_INFORMATIVE_BAND_MM)
            ),
            max_outside_share=float(
                args.get("max_outside_share", _DEFAULT_MAX_OUTSIDE_SHARE)
            ),
            min_sign_share=float(args.get("min_sign_share", _DEFAULT_MIN_SIGN_SHARE)),
        )

        raw_out = args.get("output_path")
        raw_ws = args.get("workspace_dir")
        if isinstance(raw_out, str) and raw_out.strip():
            out_path = ctx.resolve_path(raw_out)
        elif isinstance(raw_ws, str) and raw_ws.strip():
            out_path = ctx.resolve_path(raw_ws) / BAND_IDENTIFIABILITY_FILENAME
        else:
            out_path = ctx.resolve_path(BAND_IDENTIFIABILITY_FILENAME)

        with ctx.writing_results():
            _write_json_atomic(out_path, report.document())
            ctx.record_artifact(out_path)
            ctx.set_receipt(report.receipt_sha256)
        return {
            **report.document(),
            "report_path": ctx.relative_path(out_path),
        }

    reg.register(
        CapabilitySpec(
            name="identify.audit_band_identifiability",
            domain=CapabilityDomain.INGEST_VALIDATE,
            summary=(
                "Audit prediction-band coverage, width informativeness, missing "
                "bands, and signed torque telemetry."
            ),
            description=(
                "Zero-solve diagnostic that scores reported motion prediction bands "
                "against angular and linear width thresholds alongside coverage, "
                "flags missing-band motions, and inspects raw joint-log CSV headers "
                "and signed torque bidirectionality to separate coverage failures "
                "from unidentifiable causes."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "workspace_dir": {"type": "string"},
                    "report_path": {
                        "type": "string",
                        "description": (
                            "Optional JSON report (such as e2e_robot_arm_check.json) "
                            "containing motion prediction bands."
                        ),
                    },
                    "joint_log_path": {
                        "type": "string",
                        "description": (
                            "Optional CSV joint log inspected for signed torque "
                            "columns and bidirectionality."
                        ),
                    },
                    "motions": {
                        "type": "object",
                        "description": "Optional inline motion-band mapping.",
                    },
                    "expected_motions": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "joint_units": {
                        "type": "object",
                        "additionalProperties": {
                            "type": "string",
                            "enum": ["deg", "rad", "mm", "m"],
                        },
                    },
                    "max_informative_band_deg": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "default": _DEFAULT_MAX_INFORMATIVE_BAND_DEG,
                    },
                    "max_informative_band_mm": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "default": _DEFAULT_MAX_INFORMATIVE_BAND_MM,
                    },
                    "max_outside_share": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 1.0,
                        "default": _DEFAULT_MAX_OUTSIDE_SHARE,
                    },
                    "min_sign_share": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "maximum": 0.5,
                        "default": _DEFAULT_MIN_SIGN_SHARE,
                    },
                    "output_path": {"type": "string"},
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=(
                "identify",
                "bands",
                "diagnostics",
                "robotics",
                "torque",
                "identifiability",
            ),
            epistemic_scope=_BAND_AUDIT_SCOPE,
        ),
        _audit_bands,
    )

    def _run_benchmark(
        ctx: HarnessContext, args: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        from piginot.benchmarks.active_twin_benchmark import (
            ACTIVE_TWIN_BENCHMARK_FILENAME,
            run_builtin_active_twin_benchmark,
        )
        from piginot.identify.experiment_planner import ExperimentPolicy

        policy = ExperimentPolicy(
            mode="decision_voi",
            false_pass_cost=float(
                args.get("false_pass_cost", _DEFAULT_BENCH_FALSE_PASS_COST)
            ),
            false_fail_cost=float(
                args.get("false_fail_cost", _DEFAULT_BENCH_FALSE_FAIL_COST)
            ),
            unresolved_cost=float(
                args.get("unresolved_cost", _DEFAULT_BENCH_UNRESOLVED_COST)
            ),
            min_net_benefit=float(args.get("min_net_benefit", 0.0)),
            mc_outer_samples=int(
                args.get("mc_outer_samples", _DEFAULT_BENCH_MC_OUTER_SAMPLES)
            ),
            stress_draws_per_hypothesis=int(
                args.get("stress_draws_per_hypothesis", _DEFAULT_BENCH_STRESS_DRAWS)
            ),
            seed=int(args.get("seed", 0)),
        )
        ctx.consume_fem_solves(2)
        report = run_builtin_active_twin_benchmark(
            moments=int(args.get("moments", 12)),
            fourth_channel_cost=float(args.get("fourth_channel_cost", 1.0)),
            support_inspection_cost=float(args.get("support_inspection_cost", 1.0)),
            policy=policy,
            seed=int(args.get("seed", 0)),
        )
        raw_out_dir = args.get("output_dir")
        cleaned_out_dir = (
            raw_out_dir.strip().strip("/") if isinstance(raw_out_dir, str) else ""
        )
        out_dir = ctx.resolve_path(cleaned_out_dir or "benchmarks")
        out_path = out_dir / Path(ACTIVE_TWIN_BENCHMARK_FILENAME).name
        with ctx.writing_results():
            _write_json_atomic(out_path, report.document())
            ctx.record_artifact(out_path)
            ctx.set_receipt(report.receipt_sha256)
        return {
            **report.document(),
            "report_path": ctx.relative_path(out_path),
        }

    reg.register(
        CapabilitySpec(
            name="governance.run_active_twin_benchmark",
            domain=CapabilityDomain.GOVERNANCE,
            summary=(
                "Run the built-in equal-cost 3-channel active digital twin policy "
                "benchmark."
            ),
            description=(
                "Compares decision_voi against matched-budget information gain, "
                "always reading the fourth channel, and never asking on a built-in "
                "3D linear-elastic beam benchmark with two support configurations "
                "and a held-out fourth channel. Writes a signed report with "
                "SHA-256 policy and payload digests."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "output_dir": {"type": "string", "default": "benchmarks"},
                    "moments": {
                        "type": "integer",
                        "minimum": 6,
                        "maximum": 36,
                        "default": 12,
                    },
                    "fourth_channel_cost": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "default": 1.0,
                    },
                    "support_inspection_cost": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "default": 1.0,
                    },
                    "false_pass_cost": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "default": _DEFAULT_BENCH_FALSE_PASS_COST,
                    },
                    "false_fail_cost": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "default": _DEFAULT_BENCH_FALSE_FAIL_COST,
                    },
                    "unresolved_cost": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "default": _DEFAULT_BENCH_UNRESOLVED_COST,
                    },
                    "min_net_benefit": {
                        "type": "number",
                        "minimum": 0.0,
                        "default": 0.0,
                    },
                    "mc_outer_samples": {
                        "type": "integer",
                        "minimum": 16,
                        "maximum": 1000,
                        "default": _DEFAULT_BENCH_MC_OUTER_SAMPLES,
                    },
                    "stress_draws_per_hypothesis": {
                        "type": "integer",
                        "minimum": 32,
                        "maximum": 2000,
                        "default": _DEFAULT_BENCH_STRESS_DRAWS,
                    },
                    "seed": {"type": "integer", "minimum": 0, "default": 0},
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.SOLVER_ORACLE,
            default_fem_solves=2,
            fem_solve_estimate=_benchmark_fem_solve_estimate,
            tags=(
                "governance",
                "benchmark",
                "active-twin",
                "evsi",
                "information-gain",
            ),
            epistemic_scope=_ACTIVE_TWIN_BENCHMARK_SCOPE,
        ),
        _run_benchmark,
    )


__all__ = ("register_capabilities",)
