"""Qualification of parametric 3D surrogate bundles (earns the verified claim)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from piginot.harness.contracts import CapabilityDomain, CapabilitySpec, CostClass
from piginot.harness.domains.reference_solver import resolve_for_call
from piginot.harness.registry import CapabilityRegistry
from piginot.harness.session import HarnessContext
from piginot.reference_solvers import REFERENCE_SOLVER_IDS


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
                "designs are refused. A pass grants HOLDOUT_VERIFIED (numerical "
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
            tags=("surrogate", "3d", "parametric", "qualify", "holdout", "bundle"),
        ),
        _qualify_p3d,
    )


__all__ = ("register_bundle_3d_capabilities",)
