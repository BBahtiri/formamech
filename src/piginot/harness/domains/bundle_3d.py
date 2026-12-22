"""Qualification and mesh-size sensitivity of parametric 3D surrogate bundles."""

from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

from piginot.harness.artifacts import ArtifactKind
from piginot.harness.contracts import CapabilityDomain, CapabilitySpec, CostClass
from piginot.harness.domains.reference_solver import resolve_for_call
from piginot.harness.registry import CapabilityRegistry
from piginot.harness.session import HarnessContext
from piginot.reference_solvers import REFERENCE_SOLVER_IDS

# Share of the per-call wall-time limit a red-team search may use, leaving the rest
# for writing its report (the same share elastomer design uses).
_RED_TEAM_TIME_SHARE: Final = 0.85


def _red_team_solves(_ctx: Any, args: Mapping[str, Any]) -> int:
    """The most FEM solves a red-team call may spend: its whole budget."""
    from piginot.training.parametric_3d_red_team import RedTeamConfig

    return int(args.get("fem_budget", RedTeamConfig().fem_budget))


def _retrain_designs(
    bundle_dir: Any, counterexamples: Sequence[Mapping[str, Any]]
) -> tuple[list[dict[str, float]], int]:
    """Counterexample designs for a retrain, worst first, within the trainer's cap.

    The trainer takes at most ``_MAX_EXTRA_DESIGNS`` added designs in total, the
    ones the bundle was already given included (the same rule the Workbench's
    retrain button applies). Returns the designs and how many were left out.
    """
    from piginot.harness.domains.surrogate_governance import (
        _MAX_EXTRA_DESIGNS,
        _same_design,
    )

    manifest_path = Path(bundle_dir) / "bundle.json"
    earlier: list[dict[str, float]] = []
    if manifest_path.is_file():
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        earlier = [dict(d) for d in raw.get("extra_designs", ()) or ()]
    worst_first = sorted(counterexamples, key=lambda c: -float(c.get("score", 0.0)))
    fresh: list[dict[str, float]] = []
    for c in worst_first:
        d = {str(k): float(v) for k, v in dict(c["parameters"]).items()}
        if not any(_same_design(d, e) for e in (*earlier, *fresh)):
            fresh.append(d)
    room = max(0, _MAX_EXTRA_DESIGNS - len(earlier))
    return fresh[:room], max(0, len(fresh) - room)


def _record_base_bundle(ctx: HarnessContext, bundle_dir: Path) -> None:
    """Note the bundle this one was retrained from, and its red-team report, as inputs.

    Only the bundle's own manifest names them (see ``read_lineage``).
    """
    from piginot.training.parametric_3d_bundle_info import retrained_from

    origin = retrained_from(bundle_dir)
    if origin is None:
        return
    try:
        base = ctx.resolve_path(str(origin.get("bundle_dir", "")))
    except (ValueError, PermissionError):
        return  # Outside the project: read_lineage does not read it either.
    ctx.record_input(base / "bundle.json", ArtifactKind.SURROGATE_BUNDLE_3D)
    ctx.record_input(base / "red_team.json", ArtifactKind.RED_TEAM_REPORT)


def _discretization_solves(_ctx: Any, args: Mapping[str, Any]) -> int:
    """One exact FEM solve per held-out design and mesh scale."""
    from piginot.training.parametric_3d_discretization import (
        DiscretizationCheckConfig,
    )

    defaults = DiscretizationCheckConfig()
    holdout = int(args.get("holdout_count", defaults.holdout_count))
    scales = args.get("mesh_scales", defaults.mesh_scales)
    return holdout * len(tuple(scales))


def register_bundle_3d_capabilities(reg: CapabilityRegistry) -> None:
    def _qualify_p3d(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        from piginot.training.parametric_3d_bundle_info import write_qualification
        from piginot.training.parametric_3d_engine import (
            load_parametric_3d_bundle,
            qualify_parametric_3d_bundle,
        )

        raw_bdir = args.get(
            "bundle_dir", ctx.state_kv.get("active_parametric_bundle_3d")
        )
        if not isinstance(raw_bdir, str) or not raw_bdir.strip():
            raise FileNotFoundError(
                "no bundle_dir provided and no active_parametric_bundle_3d in session"
            )
        bdir = ctx.resolve_path(raw_bdir)
        holdout = int(args.get("holdout_count", 3))
        # Resolve the reference solver first: one that is missing or can not express
        # this bundle's material is refused before any solve is spent.
        reference = resolve_for_call(ctx, args)
        bundle = load_parametric_3d_bundle(bdir)
        reference.require_material_model(bundle.physics.material_model)
        # One exact nonlinear FEM solve per held-out design.
        ctx.consume_fem_solves(holdout)
        report = qualify_parametric_3d_bundle(
            bundle,
            holdout_count=holdout,
            seed_offset=int(args.get("seed_offset", 101)),
            max_mean_displacement_rel_l2=float(
                args.get("max_mean_displacement_rel_l2", 0.25)
            ),
            backend=reference.backend,
            max_peak_stress_rel_error=(
                None
                if args.get("max_peak_stress_rel_error") is None
                else float(args["max_peak_stress_rel_error"])
            ),
        )
        doc = report.document()
        sidecar = write_qualification(bdir, doc)
        ctx.record_artifact(sidecar)
        ctx.set_receipt(report.manifest_hash)
        return {
            **doc,
            "manifest_hash": report.manifest_hash,
            "bundle_dir": ctx.relative_path(bdir),
            "qualification_path": ctx.relative_path(sidecar),
            "claim_level": report.granted_claim_level,
            "scope": (
                f"Numerical agreement with {reference.label} on unseen designs "
                "inside the envelope; not experimental validation."
            ),
        }

    reg.register(
        CapabilitySpec(
            name="surrogate.qualify_parametric_3d",
            domain=CapabilityDomain.SURROGATE,
            summary=(
                "Qualify a parametric 3D surrogate bundle on unseen designs and "
                "OOD refusal probes."
            ),
            description=(
                "Runs one exact nonlinear FEM solve per held-out in-envelope design, "
                "compares the zero-FEM prediction, and probes that out-of-envelope "
                "designs are refused. The mean displacement-field error decides "
                "the pass; the peak stress error is reported, and gated too with "
                "max_peak_stress_rel_error. A pass grants HOLDOUT_VERIFIED (numerical "
                "agreement with the discrete FEM model, never experimental "
                "validation) and writes qualification.json beside the bundle so "
                "export.fmu and surrogate.inspect_bundle can carry the claim."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "bundle_dir": {"type": "string"},
                    "holdout_count": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 8,
                        "default": 3,
                    },
                    "seed_offset": {"type": "integer", "minimum": 0, "default": 101},
                    "max_mean_displacement_rel_l2": {
                        "type": "number",
                        "exclusiveMinimum": 0,
                        "maximum": 0.5,
                        "default": 0.25,
                    },
                    "max_peak_stress_rel_error": {
                        "type": "number",
                        "exclusiveMinimum": 0,
                        "maximum": 1.0,
                        "description": (
                            "Also require the worst relative error of the Gauss-point "
                            "peak von Mises stress over the held-out designs to stay "
                            "within this limit. Left out, the peak stress is measured "
                            "and reported but does not decide the pass."
                        ),
                    },
                    "reference_solver": {
                        "type": "string",
                        "enum": list(REFERENCE_SOLVER_IDS),
                        "description": (
                            "Solver the surrogate is compared with. Defaults to the "
                            "project's choice (validate.select_reference_solver), "
                            "then to the built-in FEM."
                        ),
                    },
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.SOLVER_ORACLE,
            # One exact FEM solve per held-out design.
            fem_solve_estimate=lambda _ctx, a: int(a.get("holdout_count", 3)),
            tags=("surrogate", "3d", "parametric", "qualify", "holdout", "bundle"),
        ),
        _qualify_p3d,
    )

    def _calibrate_bands_p3d(
        ctx: HarnessContext, args: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        from piginot.bounds.conformal import NoFiniteBound
        from piginot.training.parametric_3d_bands import (
            DEFAULT_BAND_COUNT,
            DEFAULT_BAND_SEED,
            ERROR_BANDS_SCOPE,
            BandCalibrationError,
            calibrate_parametric_3d_bands,
            write_error_bands,
        )
        from piginot.training.parametric_3d_engine import load_parametric_3d_bundle

        raw_bdir = args.get(
            "bundle_dir", ctx.state_kv.get("active_parametric_bundle_3d")
        )
        if not isinstance(raw_bdir, str) or not raw_bdir.strip():
            raise FileNotFoundError(
                "no bundle_dir provided and no active_parametric_bundle_3d in session"
            )
        bdir = ctx.resolve_path(raw_bdir)
        count = int(args.get("design_count", DEFAULT_BAND_COUNT))
        coverage = float(args.get("coverage", 0.9))
        reference = resolve_for_call(ctx, args)
        bundle = load_parametric_3d_bundle(bdir)
        reference.require_material_model(bundle.physics.material_model)
        # One exact FEM solve per calibration design.
        ctx.consume_fem_solves(count)
        try:
            cal = calibrate_parametric_3d_bands(
                bundle,
                count=count,
                alpha=1.0 - coverage,
                seed_offset=int(args.get("seed_offset", DEFAULT_BAND_SEED)),
                backend=reference.backend,
            )
        except NoFiniteBound as exc:
            raise BandCalibrationError(
                f"{count} designs are too few for {coverage:.0%} coverage: {exc}"
            ) from exc
        doc = cal.document()
        sidecar = write_error_bands(bdir, doc)
        ctx.record_artifact(sidecar)
        ctx.set_receipt(doc["bands_sha256"])
        return {
            **doc,
            "bundle_dir": ctx.relative_path(bdir),
            "bands_path": ctx.relative_path(sidecar),
            "reference_label": reference.label,
            "scope": ERROR_BANDS_SCOPE,
        }

    reg.register(
        CapabilitySpec(
            name="surrogate.calibrate_bands_3d",
            domain=CapabilityDomain.SURROGATE,
            summary=(
                "Calibrate error bands for a parametric 3D surrogate: how far its "
                "answers may be from FEM, over the whole part."
            ),
            description=(
                "Solves design_count fresh designs inside the envelope with exact FEM "
                "and compares the surrogate's answers. Fits split-conformal bands at "
                "the asked coverage: an interval for each quantity (peak von Mises "
                "stress, largest displacement, compliance) and one half-width for the "
                "whole von Mises and displacement fields, as a fraction of the "
                "predicted peak, so every node is covered at once. Designs the "
                "surrogate refuses are skipped and replaced, since it never serves "
                "them. Writes error_bands.json beside the bundle; from then on "
                "surrogate.predict_parametric_3d returns error_bands with every fast "
                "or checked answer. Numerical agreement with the FEM model, not "
                "experimental validation."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "bundle_dir": {"type": "string"},
                    "design_count": {
                        "type": "integer",
                        "minimum": 2,
                        "maximum": 64,
                        "default": 19,
                        "description": (
                            "Fresh designs solved with FEM. At 90 % coverage at "
                            "least 9 are needed, at 95 % at least 19."
                        ),
                    },
                    "coverage": {
                        "type": "number",
                        "minimum": 0.5,
                        "maximum": 0.99,
                        "default": 0.9,
                        "description": "Share of answers the bands should cover.",
                    },
                    "seed_offset": {"type": "integer", "minimum": 0, "default": 211},
                    "reference_solver": {
                        "type": "string",
                        "enum": list(REFERENCE_SOLVER_IDS),
                        "description": (
                            "Solver the surrogate is compared with. Defaults to the "
                            "project's choice, then to the built-in FEM."
                        ),
                    },
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.SOLVER_ORACLE,
            fem_solve_estimate=lambda _ctx, a: int(a.get("design_count", 19)),
            tags=("surrogate", "3d", "parametric", "conformal", "bands", "bundle"),
        ),
        _calibrate_bands_p3d,
    )

    def _check_discretization_p3d(
        ctx: HarnessContext, args: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        from piginot.training.parametric_3d_bundle_info import (
            read_qualification,
            verified_claim_level,
            write_discretization_check,
        )
        from piginot.training.parametric_3d_discretization import (
            DISCRETIZATION_SCOPE,
            DiscretizationCheckConfig,
            check_parametric_3d_discretization,
        )
        from piginot.training.parametric_3d_engine import load_parametric_3d_bundle

        raw_bdir = args.get(
            "bundle_dir", ctx.state_kv.get("active_parametric_bundle_3d")
        )
        if not isinstance(raw_bdir, str) or not raw_bdir.strip():
            raise FileNotFoundError(
                "no bundle_dir provided and no active_parametric_bundle_3d in session"
            )
        bdir = ctx.resolve_path(raw_bdir)
        defaults = DiscretizationCheckConfig()
        config = DiscretizationCheckConfig(
            holdout_count=int(args.get("holdout_count", defaults.holdout_count)),
            seed_offset=int(args.get("seed_offset", defaults.seed_offset)),
            mesh_scales=tuple(
                float(v) for v in args.get("mesh_scales", defaults.mesh_scales)
            ),
            probe_count=int(args.get("probe_count", defaults.probe_count)),
            max_surrogate_error=float(
                args.get("max_surrogate_error", defaults.max_surrogate_error)
            ),
            max_surrogate_spread=float(
                args.get("max_surrogate_spread", defaults.max_surrogate_spread)
            ),
            max_reference_drift=float(
                args.get("max_reference_drift", defaults.max_reference_drift)
            ),
        )
        # Resolve the reference solver first (as qualification does): one that is
        # missing or can not express this bundle's material is refused before any
        # solve is spent.
        reference = resolve_for_call(ctx, args)
        bundle = load_parametric_3d_bundle(bdir)
        reference.require_material_model(bundle.physics.material_model)
        report = check_parametric_3d_discretization(
            bundle,
            config=config,
            backend=reference.backend,
            dof_guard=ctx.check_dofs,
            # One exact FEM solve per design and mesh scale.
            solve_guard=ctx.consume_fem_solves,
        )
        doc = report.document()
        sidecar = write_discretization_check(bdir, doc)
        ctx.record_artifact(sidecar)
        ctx.set_receipt(report.report_hash)
        qualification, _ = read_qualification(bdir, bundle_hash=bundle.bundle_hash)
        return {
            **doc,
            "report_hash": report.report_hash,
            "bundle_dir": ctx.relative_path(bdir),
            "discretization_path": ctx.relative_path(sidecar),
            "claim_level": verified_claim_level(qualification),
            "scope": DISCRETIZATION_SCOPE,
        }

    reg.register(
        CapabilitySpec(
            name="surrogate.check_discretization_3d",
            domain=CapabilityDomain.SURROGATE,
            summary=(
                "Check how a parametric 3D surrogate and its FEM reference behave "
                "when the same designs are remeshed."
            ),
            description=(
                "Remeshes a few held-out designs from CAD at several mesh sizes, runs "
                "exact FEM and the surrogate on every mesh and compares the fields at "
                "points inside all of them: surrogate error against the FEM of the "
                "same mesh, how far the surrogate moves between meshes, how far the "
                "FEM itself moves (the reference floor) and whether the surrogate is "
                "refused on any mesh. Writes discretization_check.json beside the "
                "bundle. Measured agreement across the tested mesh sizes, not a "
                "continuum error bound and not experimental validation; the claim "
                "level from qualification is not changed."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "bundle_dir": {"type": "string"},
                    "holdout_count": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 8,
                        "default": 2,
                    },
                    "mesh_scales": {
                        "type": "array",
                        "description": (
                            "Mesh sizes as multiples of the bundle's own mesh size. "
                            "1.0 is always included; at least one value must be "
                            "below 1.0 (a finer mesh)."
                        ),
                        "items": {"type": "number", "minimum": 0.4, "maximum": 2.5},
                        "minItems": 2,
                        "maxItems": 5,
                        "default": [0.7, 1.0, 1.5],
                    },
                    "seed_offset": {"type": "integer", "minimum": 0, "default": 101},
                    "probe_count": {
                        "type": "integer",
                        "minimum": 20,
                        "maximum": 2000,
                        "default": 200,
                    },
                    "max_surrogate_error": {
                        "type": "number",
                        "exclusiveMinimum": 0,
                        "maximum": 1,
                        "default": 0.25,
                    },
                    "max_surrogate_spread": {
                        "type": "number",
                        "exclusiveMinimum": 0,
                        "maximum": 1,
                        "default": 0.05,
                    },
                    "max_reference_drift": {
                        "type": "number",
                        "exclusiveMinimum": 0,
                        "maximum": 1,
                        "default": 0.05,
                    },
                    "reference_solver": {
                        "type": "string",
                        "enum": list(REFERENCE_SOLVER_IDS),
                        "description": (
                            "Solver that produces the reference solution on every "
                            "mesh. Defaults to the project's choice "
                            "(validate.select_reference_solver), then to the built-in "
                            "FEM."
                        ),
                    },
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.SOLVER_ORACLE,
            fem_solve_estimate=_discretization_solves,
            tags=("surrogate", "3d", "parametric", "discretization", "mesh", "bundle"),
        ),
        _check_discretization_p3d,
    )

    def _red_team_p3d(
        ctx: HarnessContext, args: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        # The search returns before the per-call wall-time limit with what it has
        # measured, instead of being cut off with nothing (as elastomer design does).
        deadline = time.monotonic() + _RED_TEAM_TIME_SHARE * float(
            ctx.harness.budget.max_call_wall_time_s
        )
        from piginot.training.parametric_3d_bundle_info import (
            read_lineage,
            read_qualification,
            read_red_team,
            red_team_summary,
            verified_claim_level,
            write_red_team,
        )
        from piginot.training.parametric_3d_engine import load_parametric_3d_bundle
        from piginot.training.parametric_3d_red_team import (
            RED_TEAM_CLAIM_EFFECT,
            RED_TEAM_SCOPE,
            RedTeamConfig,
            red_team_parametric_3d,
        )

        raw_bdir = args.get(
            "bundle_dir", ctx.state_kv.get("active_parametric_bundle_3d")
        )
        if not isinstance(raw_bdir, str) or not raw_bdir.strip():
            raise FileNotFoundError(
                "no bundle_dir provided and no active_parametric_bundle_3d in session"
            )
        bdir = ctx.resolve_path(raw_bdir)
        defaults = RedTeamConfig()
        config = RedTeamConfig(
            fem_budget=int(args.get("fem_budget", defaults.fem_budget)),
            screen_count=int(args.get("screen_count", defaults.screen_count)),
            seed=int(args.get("seed", defaults.seed)),
            max_field_error=float(
                args.get("max_field_error", defaults.max_field_error)
            ),
            max_peak_stress_error=float(
                args.get("max_peak_stress_error", defaults.max_peak_stress_error)
            ),
            max_displacement_error=float(
                args.get("max_displacement_error", defaults.max_displacement_error)
            ),
            fence_half_width=float(
                args.get("fence_half_width", defaults.fence_half_width)
            ),
            proposed_designs=tuple(
                dict(d) for d in args.get("proposed_designs", ()) or ()
            ),
        )
        # Resolve the reference solver first (as qualification does): one that is
        # missing or can not express this bundle's material is refused before any
        # solve is spent.
        reference = resolve_for_call(ctx, args)
        bundle = load_parametric_3d_bundle(bdir)
        reference.require_material_model(bundle.physics.material_model)
        qualification, _ = read_qualification(bdir, bundle_hash=bundle.bundle_hash)
        # An earlier report for this bundle is carried forward, so searching again
        # never lifts a fence; one that fails its checks refuses the search.
        previous, _ = read_red_team(bdir, bundle_hash=bundle.bundle_hash)
        _record_base_bundle(ctx, bdir)
        report = red_team_parametric_3d(
            bundle,
            config=config,
            backend=reference.backend,
            qualification=qualification,
            dof_guard=ctx.check_dofs,
            # The whole budget must fit before the first exact solve, but only the
            # solves that run are charged (a search stopped at the time limit
            # spends less).
            solve_guard=ctx.require_fem_solves,
            charge=ctx.consume_fem_solves,
            deadline=deadline,
            previous=previous,
            # A retrained bundle re-checks its base bundle's counterexamples and the
            # designs the base refused first; the base is looked up in the workspace.
            lineage=read_lineage(bdir, resolve=ctx.resolve_path),
        )
        doc = report.document()
        sidecar = write_red_team(bdir, doc)
        ctx.record_artifact(sidecar)
        ctx.set_receipt(report.report_hash)
        retrain, left_out = _retrain_designs(bdir, doc["counterexamples"])
        return {
            **doc,
            "report_hash": report.report_hash,
            "bundle_dir": ctx.relative_path(bdir),
            "red_team_path": ctx.relative_path(sidecar),
            "red_team_summary": red_team_summary(doc),
            # The bundle-wide claim from qualification; fenced designs are lower.
            "claim_level": verified_claim_level(qualification),
            "claim_effect": RED_TEAM_CLAIM_EFFECT,
            # The worst counterexamples first, as many as one retrain takes beside
            # the designs this bundle was already given.
            "retrain_designs": retrain,
            "retrain_left_out": left_out,
            # Pass these to surrogate.train_parametric_3d (with a new output_dir) to
            # retrain like for like: same settings, plus the counterexamples.
            "retrain_arguments": {
                "base_bundle_dir": ctx.relative_path(bdir),
                "extra_designs": retrain,
            },
            "scope": RED_TEAM_SCOPE,
        }

    reg.register(
        CapabilitySpec(
            name="surrogate.red_team_3d",
            domain=CapabilityDomain.SURROGATE,
            summary=(
                "Try to break a parametric 3D surrogate: search its envelope for "
                "designs where it disagrees with exact FEM."
            ),
            description=(
                "Screens many designs inside the envelope with the surrogate alone "
                "(no FEM), then spends a fixed budget of exact FEM solves where the "
                "surrogate is most likely wrong: farthest from its training data "
                "first, then by a Gaussian-process bound on the measured error. "
                "Designs in proposed_designs (for example ones an agent suspects) are "
                "checked first. Every disagreement beyond the declared tolerance is a "
                "counterexample with its own hashed receipt and a fence around it; "
                "predictions inside a fence are NOT_VERIFIED whatever qualification "
                "granted. Writes red_team.json beside the bundle; counterexamples of "
                "an earlier search of the same bundle are kept, so only retraining "
                "lifts a fence. Each exact solve is charged as it runs; a search "
                "that would pass the per-call time limit returns early as INCOMPLETE "
                "with what it measured, and calling it again continues without "
                "solving the same designs twice. Finding nothing raises no claim. Numerical agreement with the discrete FEM model, "
                "not experimental validation."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "bundle_dir": {"type": "string"},
                    "fem_budget": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 64,
                        "default": 12,
                        "description": (
                            "Most exact FEM solves the search may spend. The whole "
                            "budget must fit before the first solve; only the solves "
                            "that run are charged. A search that would pass the "
                            "per-call time limit stops early as INCOMPLETE and keeps "
                            "its probes; calling it again continues from there."
                        ),
                    },
                    "screen_count": {
                        "type": "integer",
                        "minimum": 8,
                        "maximum": 1024,
                        "default": 64,
                        "description": "Designs screened with the surrogate alone.",
                    },
                    "seed": {"type": "integer", "minimum": 0, "default": 0},
                    "max_field_error": {
                        "type": "number",
                        "exclusiveMinimum": 0,
                        "maximum": 10,
                        "default": 0.25,
                        "description": "Tolerance on the displacement field (relative L2).",
                    },
                    "max_peak_stress_error": {
                        "type": "number",
                        "exclusiveMinimum": 0,
                        "maximum": 10,
                        "default": 0.25,
                        "description": "Tolerance on the peak von Mises stress (relative).",
                    },
                    "max_displacement_error": {
                        "type": "number",
                        "exclusiveMinimum": 0,
                        "maximum": 10,
                        "default": 0.25,
                        "description": "Tolerance on the largest displacement (relative).",
                    },
                    "fence_half_width": {
                        "type": "number",
                        "exclusiveMinimum": 0,
                        "maximum": 0.5,
                        "default": 0.1,
                        "description": (
                            "Half-width of the fence around a counterexample, as a "
                            "fraction of each parameter's range."
                        ),
                    },
                    "proposed_designs": {
                        "type": "array",
                        "maxItems": 16,
                        "items": {
                            "type": "object",
                            "additionalProperties": {"type": "number"},
                        },
                        "description": (
                            "Designs to check first, in parameter units, naming every "
                            "parameter of the envelope. They count against fem_budget."
                        ),
                    },
                    "reference_solver": {
                        "type": "string",
                        "enum": list(REFERENCE_SOLVER_IDS),
                        "description": (
                            "Solver the surrogate is compared with. Defaults to the "
                            "project's choice (validate.select_reference_solver), "
                            "then to the built-in FEM."
                        ),
                    },
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.SOLVER_ORACLE,
            # The most it may spend; a search stopped at the time limit spends less.
            fem_solve_estimate=_red_team_solves,
            tags=(
                "surrogate",
                "3d",
                "parametric",
                "red-team",
                "falsification",
                "counterexample",
                "bundle",
            ),
        ),
        _red_team_p3d,
    )


__all__ = ("register_bundle_3d_capabilities",)
