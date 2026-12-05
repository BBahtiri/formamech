"""Mutation & TrustReceipt backward-compatibility tests for Tier 1.25 (P2-A)."""

from __future__ import annotations

import numpy as np
import pytest

from piginot.certify.hypercircle import (
    BoundRegime,
    PragerSyngeCertifier,
    isotropic_compliance_voigt,
    verify_deterministic_bound_document,
)
from piginot.certify.receipt import (
    ArtifactDigests,
    TrustReceipt,
    VerificationTier,
    verify_receipt_document,
)


def test_admissibility_mutants_refused_fail_closed() -> None:
    s_mat = isotropic_compliance_voigt(100.0, 0.3, mode="plane_stress")
    w = np.ones(8, dtype=np.float64)
    sp = np.ones((8, 3), dtype=np.float64)
    se = np.ones((8, 3), dtype=np.float64)

    # 1. 1e-3 Dirichlet violation -> SPECIFICATION_CHECK_FAILED
    b_dir = PragerSyngeCertifier.certify_elasticity(
        quad_weights=w,
        primal_stress_voigt=sp,
        equilibrated_stress_voigt=se,
        compliance_matrix_voigt=s_mat,
        qoi_primal_value=1.0,
        dirichlet_violation=1.0e-3,
    )
    assert b_dir.admissibility.passed is False
    assert b_dir.passed_tolerance is False
    assert "SPECIFICATION_CHECK_FAILED" in b_dir.reason

    # 2. 1e-3 divergence / equilibrium violation -> SPECIFICATION_CHECK_FAILED
    b_div = PragerSyngeCertifier.certify_elasticity(
        quad_weights=w,
        primal_stress_voigt=sp,
        equilibrated_stress_voigt=se,
        compliance_matrix_voigt=s_mat,
        qoi_primal_value=1.0,
        equilibrium_violation=1.0e-3,
    )
    assert b_div.admissibility.passed is False
    assert "SPECIFICATION_CHECK_FAILED" in b_div.reason

    # 3. Tampering receipt JSON breaks RFC 8785 digest
    doc = b_div.document()
    doc["admissibility_passed"] = True
    ok, errs = verify_deterministic_bound_document(doc)
    assert not ok and any("mismatch" in e for e in errs)


def test_trust_receipt_hypercircle_tier_and_v1_bit_compatibility() -> None:
    # Legacy receipt without tier125_hypercircle must not include the key at all
    r_legacy = TrustReceipt(
        mode="fast",
        serving_path="operator",
        claim_level="HOLDOUT_VERIFIED",
        verification_tier=VerificationTier.SURROGATE_ADMISSIBLE,
        artifact_digests=ArtifactDigests(),
        tier0_admissibility={"passed": True},
    )
    doc_legacy = r_legacy.document()
    assert "tier125_hypercircle" not in doc_legacy["evidence"]
    ok_l, errs_l = verify_receipt_document(doc_legacy)
    assert ok_l, errs_l

    # Valid EXACT_LINEAR_ELLIPTIC Tier 1.25 promotes cleanly to HYPERCIRCLE_CERTIFIED
    s_mat = isotropic_compliance_voigt(100.0, 0.3, mode="3d")
    bnd = PragerSyngeCertifier.certify_elasticity(
        quad_weights=np.ones(4),
        primal_stress_voigt=np.ones((4, 6)),
        equilibrated_stress_voigt=np.ones((4, 6)),
        compliance_matrix_voigt=s_mat,
        qoi_primal_value=1.0,
    )
    r_hc = TrustReceipt(
        mode="certified",
        serving_path="operator+certificate",
        claim_level="HOLDOUT_VERIFIED",
        verification_tier=VerificationTier.HYPERCIRCLE_CERTIFIED,
        artifact_digests=ArtifactDigests(),
        tier0_admissibility={"passed": True},
        tier125_hypercircle=bnd.document(),
    )
    doc_hc = r_hc.document()
    assert doc_hc["epistemic_scope"]["deterministic_pde_enclosure"] is True
    assert doc_hc["epistemic_scope"]["experimental_validation"] is False
    ok_hc, errs_hc = verify_receipt_document(doc_hc)
    assert ok_hc, errs_hc

    # TANGENT_LINEARIZED_ESTIMATE must be refused from HYPERCIRCLE_CERTIFIED
    bnd_est = PragerSyngeCertifier.certify_elasticity(
        quad_weights=np.ones(4),
        primal_stress_voigt=np.ones((4, 6)),
        equilibrated_stress_voigt=np.ones((4, 6)),
        compliance_matrix_voigt=s_mat,
        qoi_primal_value=1.0,
        bound_regime=BoundRegime.TANGENT_LINEARIZED_ESTIMATE,
    )
    with pytest.raises(ValueError, match="HYPERCIRCLE_CERTIFIED"):
        TrustReceipt(
            mode="certified",
            serving_path="operator+certificate",
            claim_level="HOLDOUT_VERIFIED",
            verification_tier=VerificationTier.HYPERCIRCLE_CERTIFIED,
            artifact_digests=ArtifactDigests(),
            tier125_hypercircle=bnd_est.document(),
        )
