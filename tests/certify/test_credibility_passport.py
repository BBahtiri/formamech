"""Unit & mutant tests for unified JSON-LD Credibility Passports (W0.2)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from formamech.verify_cli import main as verify_cli_main
from piginot.bundle import FMB_PASSPORT_PATH, FmbArtifactKind, write_fmb_archive
from piginot.certify.passport import (
    CREDIBILITY_PASSPORT_SCHEMA,
    AsmeVv10Evidence,
    ConformalEvidence,
    ContextOfUseSpec,
    CredibilityPassport,
    DecisionConsequence,
    DeterministicCreEvidence,
    ModelInfluence,
    ModelRiskTier,
    compute_model_risk_tier,
    load_passport_from_path,
    render_passport_html,
    render_passport_markdown,
    verify_credibility_passport_document,
)
from piginot.certify.receipt import VerificationTier
from piginot.governance.plm_dossier import (
    DesignPopulationPackage,
    DesignVariantSummary,
    plm_package_to_credibility_passport,
)
from piginot.validation.contracts import ExperimentalValidationTier


def _sample_passport() -> CredibilityPassport:
    return CredibilityPassport(
        passport_id="fm-passport-sum4re-v1",
        artifact_name="sum4re-ipe200-digital-twin",
        artifact_version="2.0.0",
        context_of_use=ContextOfUseSpec(
            intended_use="Real-time strain and hidden pin-stress estimation on reclaimed IPE 200 beam.",
            question_of_interest="Does peak von Mises stress stay below yield under operational load?",
            operational_envelope="Axial/bending crane load 0-50 kN; reclaimed IPE 200 geometry.",
            model_influence=ModelInfluence.HIGH,
            decision_consequence=DecisionConsequence.MEDIUM,
        ),
        numerical_claim_level="HOLDOUT_VERIFIED",
        verification_tier=VerificationTier.HYPERCIRCLE_CERTIFIED,
        experimental_validation_tier=ExperimentalValidationTier.HOLDOUT_EXPERIMENTALLY_VALIDATED,
        limitations=(
            "Validated on reclaimed IPE 200 beam FOS data only; does not generalize to unseen sections.",
            "Out-of-envelope loads and unmodeled fracture modes are refused fail-closed.",
        ),
        provenance_digests={"mesh_sha256": "b" * 64},
        asme_vv10=AsmeVv10Evidence(
            dataset_name="SUM4Re Reclaimed IPE 200 Crane Beam FOS",
            dataset_source="https://zenodo.org/records/22686007",
            dataset_license_tier="TIER_A_COMMERCIAL_CLEAN",
            unit="microstrain",
            u_num=4.5,
            u_input=3.0,
            u_exp=8.0,
            comparison_error_e=10.71,
            blind_holdout_count=21327,
            is_synthetic_only=False,
            passed=True,
        ),
        conformal=ConformalEvidence(
            method="nfcp",
            alpha=0.10,
            empirical_coverage=0.912,
            mean_interval_width=14.2,
            unit="microstrain",
            simultaneous_field_coverage=True,
            ood_refusal_rate=1.0,
        ),
        deterministic_cre=DeterministicCreEvidence(
            bound_regime="EXACT_LINEAR_ELLIPTIC",
            arithmetic_mode="ieee754-outward-ball",
            qoi_name="midspan_compliance",
            unit="mJ",
            hypercircle_eta_upper=0.042,
            qoi_lower=12.11,
            qoi_upper=12.19,
            passed_tolerance=True,
        ),
        created_utc="2026-12-06T08:15:00Z",
    )


def test_asme_vv40_risk_matrix() -> None:
    assert (
        compute_model_risk_tier(ModelInfluence.LOW, DecisionConsequence.LOW)
        is ModelRiskTier.LOW
    )
    assert (
        compute_model_risk_tier(ModelInfluence.MEDIUM, DecisionConsequence.MEDIUM)
        is ModelRiskTier.MEDIUM
    )
    assert (
        compute_model_risk_tier(ModelInfluence.HIGH, DecisionConsequence.MEDIUM)
        is ModelRiskTier.HIGH
    )
    assert (
        compute_model_risk_tier(ModelInfluence.LOW, DecisionConsequence.HIGH)
        is ModelRiskTier.MEDIUM
    )


def test_credibility_passport_round_trip_and_mutant_tamper_guards() -> None:
    passport = _sample_passport()
    doc = passport.document()
    assert doc["schema"] == CREDIBILITY_PASSPORT_SCHEMA
    assert doc["regulatory_certification_claimed"] is False
    assert doc["context_of_use"]["risk_tier"] == "HIGH"

    ok, errors = verify_credibility_passport_document(doc)
    assert ok is True
    assert errors == ()

    # Mutant 1: Flip a single numeric field without updating hash.
    m1 = copy.deepcopy(doc)
    m1["evidence"]["asme_vv10"]["comparison_error_e"] = 0.01
    ok1, err1 = verify_credibility_passport_document(m1)
    assert ok1 is False
    assert any("passport_sha256 mismatch" in e for e in err1)

    # Mutant 2: Attempt to claim regulatory certification (even if rehashed!).
    m2 = copy.deepcopy(doc)
    m2["regulatory_certification_claimed"] = True
    ok2, err2 = verify_credibility_passport_document(m2)
    assert ok2 is False
    assert any("regulatory_certification_claimed" in e for e in err2)

    # Mutant 3: Attempt to escalate synthetic-only data to experimental validation.
    with pytest.raises(ValueError, match="synthetic or simulation-only"):
        CredibilityPassport(
            passport_id="bad-synth",
            artifact_name="euclid-synth",
            artifact_version="1.0.0",
            context_of_use=passport.context_of_use,
            numerical_claim_level="NOT_VERIFIED",
            verification_tier=VerificationTier.CONFORMAL_BOUNDED,
            experimental_validation_tier=ExperimentalValidationTier.HOLDOUT_EXPERIMENTALLY_VALIDATED,
            limitations=("Synthetic test only.",),
            asme_vv10=AsmeVv10Evidence(
                dataset_name="EUCLID Synthetic",
                dataset_source="https://doi.org/10.3929/ethz-b-000505693",
                dataset_license_tier="TIER_B_EVAL_ONLY_SHAREALIKE",
                unit="MPa",
                u_num=0.1,
                u_input=0.1,
                u_exp=0.0,
                comparison_error_e=0.05,
                blind_holdout_count=20,
                is_synthetic_only=True,
                passed=True,
            ),
        )

    # Mutant 4: Attempt to exceed frozen ClaimLevel ceiling.
    with pytest.raises(ValueError, match="illegal numerical_claim_level"):
        CredibilityPassport(
            passport_id="bad-claim",
            artifact_name="x",
            artifact_version="1.0.0",
            context_of_use=passport.context_of_use,
            numerical_claim_level="REGULATORY_VERIFIED",
            verification_tier=VerificationTier.DISCRETE_FEM_VERIFIED,
            experimental_validation_tier=ExperimentalValidationTier.UNVALIDATED,
            limitations=("Limitation.",),
        )

    # Mutant 5: Tampered u_val Pythagorean inconsistency caught even alongside hash check.
    m5 = copy.deepcopy(doc)
    m5["evidence"]["asme_vv10"]["u_val"] = 999.0
    ok5, err5 = verify_credibility_passport_document(m5)
    assert ok5 is False
    assert any("u_val inconsistent" in e for e in err5)


def test_passport_embedded_in_fmb_v2_and_verify_cli_renders_html_md(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    passport = _sample_passport()
    fmb_path = tmp_path / "sum4re-twin.fmb"
    write_fmb_archive(
        fmb_path,
        {
            FMB_PASSPORT_PATH: passport.canonical_bytes(),
            "model/meta.json": b'{"family":"ipe200"}',
        },
        name=passport.artifact_name,
        version=passport.artifact_version,
        artifact_kind=FmbArtifactKind.OPERATOR_3D,
        created_utc="2026-12-06T08:15:00Z",
        claim_level="HOLDOUT_VERIFIED",
        experimental_validation_tier="HOLDOUT_EXPERIMENTALLY_VALIDATED",
    )

    loaded = load_passport_from_path(fmb_path)
    assert loaded["passport_sha256"] == passport.passport_sha256

    md = render_passport_markdown(loaded)
    assert "ASME V&V 10 Physical Validation Budget" in md
    assert "VERIFIED" not in md or "HOLDOUT_VERIFIED" in md
    html_card = render_passport_html(loaded)
    assert "Simulate 1-Byte Tamper" in html_card
    assert passport.passport_sha256 in html_card

    html_out = tmp_path / "card.html"
    md_out = tmp_path / "dossier.md"
    rc_bundle = verify_cli_main(["bundle", str(fmb_path)])
    assert rc_bundle == 0
    bundle_json = json.loads(capsys.readouterr().out)
    assert bundle_json["verified"] is True
    assert bundle_json["has_passport"] is True

    rc_pp = verify_cli_main(
        ["passport", str(fmb_path), "--html", str(html_out), "--markdown", str(md_out)]
    )
    assert rc_pp == 0
    pp_json = json.loads(capsys.readouterr().out)
    assert pp_json["verified"] is True
    assert html_out.is_file()
    assert md_out.is_file()


def test_plm_population_package_to_credibility_passport_bridge() -> None:
    pkg = DesignPopulationPackage(
        package_id="lug-opt-2026",
        intended_purpose="Aerospace mounting lug lightweighting screening",
        operational_design_domain="Ti-6Al-4V linear/hyperelastic load 1-20 kN",
        surrogate_model_id="surface-3d-lug-v2",
        training_archive_sha256="c" * 64,
        numerical_claim_level="DEVELOPMENT_VERIFIED",
        experimental_validation_tier="UNVALIDATED",
        mean_physical_error_summary={"von_mises_mpa": 1.8},
        worst_case_physical_error_summary={"von_mises_mpa": 4.2},
        variants=(
            DesignVariantSummary(
                variant_id="v01",
                parameters={"fillet_r_mm": 6.0},
                mass_kg=0.42,
                compliance_mj=8.4,
                peak_von_mises_mpa=210.0,
                feasible=True,
                pareto_optimal=True,
            ),
        ),
        promoted_variant_id="v01",
    )
    passport = plm_package_to_credibility_passport(pkg)
    ok, errors = verify_credibility_passport_document(passport.document())
    assert ok is True
    assert errors == ()
