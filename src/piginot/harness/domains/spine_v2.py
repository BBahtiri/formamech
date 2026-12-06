"""FormaMech 2.0 Phase 0 spine capabilities (``.fmb`` v2.0 & Credibility Passports)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from piginot.harness.contracts import CapabilityDomain, CapabilitySpec, CostClass
from piginot.harness.registry import CapabilityRegistry
from piginot.harness.session import HarnessContext


def register_capabilities(reg: CapabilityRegistry) -> None:
    """Register Phase 0 ``.fmb`` v2.0 and Credibility Passport governance capabilities."""

    def _verify_fmb_v2(
        ctx: HarnessContext, args: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        from piginot.bundle.compat import verify_any_bundle

        target = ctx.resolve_path(str(args["bundle_path"]))
        summary, _ = verify_any_bundle(target)
        return {"verified": True, **summary.document()}

    reg.register(
        CapabilitySpec(
            name="governance.verify_fmb_v2",
            domain=CapabilityDomain.GOVERNANCE,
            summary="Verify any FormaMech v1 or .fmb v2.0 container (archive, directory, or OCI layout).",
            description=(
                "Fail-closed cryptographic verification of .fmb v2.0 archives, directories, "
                "OCI layouts, and legacy piginot-bundle-v1 containers inside the sandboxed workspace."
            ),
            input_schema={
                "type": "object",
                "required": ["bundle_path"],
                "properties": {
                    "bundle_path": {
                        "type": "string",
                        "description": "Relative path to .fmb archive, bundle directory, or OCI layout.",
                    }
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("fmb", "bundle", "provenance", "v2"),
        ),
        _verify_fmb_v2,
    )

    def _verify_passport(
        ctx: HarnessContext, args: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        from piginot.certify.passport import (
            load_passport_from_path,
            verify_credibility_passport_document,
        )

        target = ctx.resolve_path(str(args["target_path"]))
        doc = load_passport_from_path(target)
        ok, errors = verify_credibility_passport_document(doc)
        return {
            "verified": ok,
            "errors": list(errors),
            "passport_id": doc.get("passport_id"),
            "artifact_name": doc.get("artifact_name"),
            "passport_sha256": doc.get("passport_sha256"),
            "epistemic_posture": doc.get("epistemic_posture"),
            "context_of_use": doc.get("context_of_use"),
        }

    reg.register(
        CapabilitySpec(
            name="governance.verify_credibility_passport",
            domain=CapabilityDomain.GOVERNANCE,
            summary="Audit a JSON-LD Credibility Passport file or embedded .fmb passport.jsonld.",
            description=(
                "Verifies RFC 8785 digest, ASME V&V 40 risk classification, ASME V&V 10 "
                "orthogonality, and regulatory non-claim ceiling fail-closed."
            ),
            input_schema={
                "type": "object",
                "required": ["target_path"],
                "properties": {
                    "target_path": {
                        "type": "string",
                        "description": "Path to passport.jsonld or .fmb bundle inside workspace.",
                    }
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("passport", "vv10", "vv40", "governance", "v2"),
        ),
        _verify_passport,
    )


__all__ = ("register_capabilities",)
