"""End-to-end tests for the 5-Primitive Bi-Directional Sensitivity MCP Oracle (W1.2)."""

from __future__ import annotations

from pathlib import Path

from piginot.bundle import FMB_PASSPORT_PATH, FmbArtifactKind, write_fmb_archive
from piginot.certify.passport import (
    ContextOfUseSpec,
    CredibilityPassport,
    verify_credibility_passport_document,
)
from piginot.certify.receipt import VerificationTier
from piginot.mcp.oracle_profile import ORACLE_TOOL_NAMES
from piginot.mcp_server import FormaMechMcpServer
from piginot.validation.contracts import ExperimentalValidationTier


def test_oracle_profile_exposes_exact_five_primitives_and_fixes_failing_part(
    tmp_path: Path,
) -> None:
    server = FormaMechMcpServer(tmp_path, max_dof_limit=50_000, profile="oracle")
    names = tuple(t["name"] for t in server.list_tools())
    assert names == ORACLE_TOOL_NAMES

    # Step 1: Verify an initially thin cantilever beam under bending traction (fails stress limit!)
    v1 = server.call_tool(
        "verify_cad_physics",
        {
            "brick_dims_mm": {"lx": 24.0, "ly": 6.0, "lz": 6.0},
            "nx": 4,
            "ny": 2,
            "nz": 2,
            "loads": {"traction_mpa": [0.0, -4.0, 0.0]},
            "youngs_modulus_mpa": 10_000.0,
            "poisson_ratio": 0.30,
            "allowable_von_mises_mpa": 25.0,
            "risk_tier": "HIGH",
        },
    )
    assert v1["converged"] is True
    assert v1["structural_pass"] is False
    assert v1["peak_von_mises_mpa"] > 25.0
    assert v1["hotspot_face_tag"]
    # The energy interval rests on a stress in exact balance with the load.
    assert v1["cre_dual_stress"]["method"] == "equilibrated"
    assert v1["cre_static_admissibility"]["admissible"] is True
    assert v1["cre_bound"]["passed_tolerance"] is True
    ok_pp, errs_pp = verify_credibility_passport_document(v1["credibility_passport"])
    assert ok_pp is True and errs_pp == ()

    # Step 2: Query face-anchored B-Rep sensitivities to see WHICH face reduces peak stress most
    sens = server.call_tool(
        "compute_brep_sensitivities",
        {
            "brick_dims_mm": {"lx": 24.0, "ly": 6.0, "lz": 6.0},
            "nx": 4,
            "ny": 2,
            "nz": 2,
            "loads": {"traction_mpa": [0.0, -4.0, 0.0]},
            "youngs_modulus_mpa": 10_000.0,
            "poisson_ratio": 0.30,
            "objective": "peak_von_mises",
        },
    )
    assert sens["fem_solves_executed"] >= 2
    assert len(sens["face_sensitivities"]) >= 3
    top = sens["face_sensitivities"][0]
    assert top["priority_rank"] == 1
    assert (
        "Offset face" in top["recommended_action"]
        or "low-sensitivity" in top["recommended_action"]
    )
    # Increasing bending height (y_min / y_max outward) must have negative stress gradient!
    y_grads = [
        f["d_peak_vm_mpa_per_mm"]
        for f in sens["face_sensitivities"]
        if f["face_tag"] in ("y_min", "y_max")
    ]
    assert y_grads and min(y_grads) < 0.0

    # Step 3: Apply the sensitivity-directed CAD edit (increase height ly: 6 -> 12 mm) and re-verify!
    v2 = server.call_tool(
        "verify_cad_physics",
        {
            "brick_dims_mm": {"lx": 24.0, "ly": 12.0, "lz": 6.0},
            "nx": 4,
            "ny": 2,
            "nz": 2,
            "loads": {"traction_mpa": [0.0, -4.0, 0.0]},
            "youngs_modulus_mpa": 10_000.0,
            "poisson_ratio": 0.30,
            "allowable_von_mises_mpa": 25.0,
            "risk_tier": "HIGH",
        },
    )
    assert v2["converged"] is True
    assert v2["peak_von_mises_mpa"] < v1["peak_von_mises_mpa"]
    assert v2["structural_pass"] is True


def test_oracle_audit_passport_and_export_oci(tmp_path: Path) -> None:
    passport = CredibilityPassport(
        passport_id="oracle-export-pp",
        artifact_name="lug-oracle",
        artifact_version="2.0.0",
        context_of_use=ContextOfUseSpec(
            intended_use="Oracle test",
            question_of_interest="Verify passport & OCI export",
            operational_envelope="Test",
        ),
        numerical_claim_level="NOT_VERIFIED",
        verification_tier=VerificationTier.DISCRETE_FEM_VERIFIED,
        experimental_validation_tier=ExperimentalValidationTier.UNVALIDATED,
        limitations=("Unit test only.",),
    )
    fmb_path = tmp_path / "lug.fmb"
    write_fmb_archive(
        fmb_path,
        {FMB_PASSPORT_PATH: passport.canonical_bytes()},
        name="lug-oracle",
        version="2.0.0",
        artifact_kind=FmbArtifactKind.OPERATOR_3D,
        created_utc="2026-12-06T08:50:00Z",
    )

    server = FormaMechMcpServer(tmp_path, profile="oracle")
    audit = server.call_tool(
        "audit_credibility_passport",
        {
            "target_path": "lug.fmb",
            "render_html_path": "out/card.html",
            "render_markdown_path": "out/card.md",
        },
    )
    assert audit["verified"] is True
    assert (tmp_path / "out" / "card.html").is_file()
    assert (tmp_path / "out" / "card.md").is_file()

    exp = server.call_tool(
        "export_qualified_twin",
        {
            "bundle_path": "lug.fmb",
            "output_path": "out/oci_lug",
            "target": "fmb_oci",
        },
    )
    assert exp["exported"] is True
    assert (tmp_path / "out" / "oci_lug" / "oci-layout").is_file()
