"""Per-prediction physics certificates (S21) and CAD numerical trust reports (Feature D)."""

from __future__ import annotations

from typing import Any

from piginot.certify.certificate import Certificate, CertificateVerdict
from piginot.certify.receipt import (
    TRUST_RECEIPT_SCHEMA,
    ArtifactDigests,
    TrustReceipt,
    VerificationTier,
    epistemic_scope,
    verify_receipt_document,
)
from piginot.certify.trust_report import (
    CAD_TRUST_REPORT_SCHEMA,
    SUPPORTED_QOI_KINDS,
    CADTrustReport,
    DiscretizationErrorRecord,
    GeometryErrorRecord,
    QoITrustResult,
    StatisticalCalibrationRecord,
    SurrogateErrorRecord,
    TrustStatus,
    build_cad_trust_report,
    reduce_qoi_trust_status,
)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "CREDIBILITY_PASSPORT_JSONLD_CONTEXT": (
        "piginot.certify.passport",
        "CREDIBILITY_PASSPORT_JSONLD_CONTEXT",
    ),
    "CREDIBILITY_PASSPORT_SCHEMA": (
        "piginot.certify.passport",
        "CREDIBILITY_PASSPORT_SCHEMA",
    ),
    "CREDIBILITY_PASSPORT_TYPE": (
        "piginot.certify.passport",
        "CREDIBILITY_PASSPORT_TYPE",
    ),
    "NON_REGULATORY_DISCLAIMER": (
        "piginot.certify.passport",
        "NON_REGULATORY_DISCLAIMER",
    ),
    "AsmeVv10Evidence": ("piginot.certify.passport", "AsmeVv10Evidence"),
    "ConformalEvidence": ("piginot.certify.passport", "ConformalEvidence"),
    "ContextOfUseSpec": ("piginot.certify.passport", "ContextOfUseSpec"),
    "CredibilityPassport": ("piginot.certify.passport", "CredibilityPassport"),
    "DecisionConsequence": ("piginot.certify.passport", "DecisionConsequence"),
    "DeterministicCreEvidence": (
        "piginot.certify.passport",
        "DeterministicCreEvidence",
    ),
    "ModelInfluence": ("piginot.certify.passport", "ModelInfluence"),
    "ModelRiskTier": ("piginot.certify.passport", "ModelRiskTier"),
    "compute_model_risk_tier": ("piginot.certify.passport", "compute_model_risk_tier"),
    "load_passport_from_path": ("piginot.certify.passport", "load_passport_from_path"),
    "render_passport_html": ("piginot.certify.passport", "render_passport_html"),
    "render_passport_markdown": (
        "piginot.certify.passport",
        "render_passport_markdown",
    ),
    "verify_credibility_passport_document": (
        "piginot.certify.passport",
        "verify_credibility_passport_document",
    ),
    "AdmissibilityThresholds": (
        "piginot.certify.admissibility",
        "AdmissibilityThresholds",
    ),
    "CoerciveInertia": ("piginot.certify.guards", "CoerciveInertia"),
    "DifferentiableQoi": ("piginot.certify.adjoint", "DifferentiableQoi"),
    "DwrEstimate": ("piginot.certify.adjoint", "DwrEstimate"),
    "Inertia": ("piginot.certify.guards", "Inertia"),
    "ReactionForceQoi": ("piginot.certify.adjoint", "ReactionForceQoi"),
    "RegionalAverageStressQoi": (
        "piginot.certify.adjoint",
        "RegionalAverageStressQoi",
    ),
    "SmoothedPeakVonMisesQoi": (
        "piginot.certify.adjoint",
        "SmoothedPeakVonMisesQoi",
    ),
    "Tier0AdmissibilityResult": (
        "piginot.certify.admissibility",
        "Tier0AdmissibilityResult",
    ),
    "TotalStrainEnergyQoi": ("piginot.certify.adjoint", "TotalStrainEnergyQoi"),
    "certify": ("piginot.certify.estimator", "certify"),
    "certify_with_correction": ("piginot.certify.estimator", "certify_with_correction"),
    "coercive_inertia": ("piginot.certify.guards", "coercive_inertia"),
    "estimate_qoi_dwr": ("piginot.certify.adjoint", "estimate_qoi_dwr"),
    "evaluate_cad_trust": ("piginot.certify.cad_trust", "evaluate_cad_trust"),
    "evaluate_tier0_admissibility": (
        "piginot.certify.admissibility",
        "evaluate_tier0_admissibility",
    ),
    "field_difference_l2": ("piginot.certify.estimator", "field_difference_l2"),
    "field_l2": ("piginot.certify.estimator", "field_l2"),
    "symmetric_inertia": ("piginot.certify.guards", "symmetric_inertia"),
    "DWR_3D_CERTIFICATION_SCHEMA": (
        "piginot.certify.adjoint_3d",
        "DWR_3D_CERTIFICATION_SCHEMA",
    ),
    "ComplianceQoi3D": ("piginot.certify.adjoint_3d", "ComplianceQoi3D"),
    "DifferentiableQoi3D": ("piginot.certify.adjoint_3d", "DifferentiableQoi3D"),
    "Dwr3DCertificationResult": (
        "piginot.certify.adjoint_3d",
        "Dwr3DCertificationResult",
    ),
    "DwrEstimate3D": ("piginot.certify.adjoint_3d", "DwrEstimate3D"),
    "Linearized3DState": ("piginot.certify.adjoint_3d", "Linearized3DState"),
    "ReactionForceQoi3D": ("piginot.certify.adjoint_3d", "ReactionForceQoi3D"),
    "SmoothedPeakVonMisesQoi3D": (
        "piginot.certify.adjoint_3d",
        "SmoothedPeakVonMisesQoi3D",
    ),
    "TotalStrainEnergyQoi3D": (
        "piginot.certify.adjoint_3d",
        "TotalStrainEnergyQoi3D",
    ),
    "estimate_qoi_dwr_3d": ("piginot.certify.adjoint_3d", "estimate_qoi_dwr_3d"),
    "linearize_3d_state": ("piginot.certify.adjoint_3d", "linearize_3d_state"),
    "BC_LAYOUT_OOD_SCHEMA": (
        "piginot.certify.regime_guards",
        "BC_LAYOUT_OOD_SCHEMA",
    ),
    "REGIME_GUARD_3D_SCHEMA": (
        "piginot.certify.regime_guards",
        "REGIME_GUARD_3D_SCHEMA",
    ),
    "BcLayoutDescriptor3D": (
        "piginot.certify.regime_guards",
        "BcLayoutDescriptor3D",
    ),
    "BcLayoutOODDetector3D": (
        "piginot.certify.regime_guards",
        "BcLayoutOODDetector3D",
    ),
    "ContactGapPairSpec": (
        "piginot.certify.regime_guards",
        "ContactGapPairSpec",
    ),
    "PhysicsRegimeGuard3D": (
        "piginot.certify.regime_guards",
        "PhysicsRegimeGuard3D",
    ),
    "PhysicsRegimeGuardConfig3D": (
        "piginot.certify.regime_guards",
        "PhysicsRegimeGuardConfig3D",
    ),
    "RegimeFlag": ("piginot.certify.regime_guards", "RegimeFlag"),
    "RegimeGuardVerdict": ("piginot.certify.regime_guards", "RegimeGuardVerdict"),
    "CRE_3D_BRIDGE_SCHEMA": (
        "piginot.certify.hypercircle_3d_bridge",
        "CRE_3D_BRIDGE_SCHEMA",
    ),
    "Cre3DCertificationResult": (
        "piginot.certify.hypercircle_3d_bridge",
        "Cre3DCertificationResult",
    ),
    "certify_3d_elasticity_cre": (
        "piginot.certify.hypercircle_3d_bridge",
        "certify_3d_elasticity_cre",
    ),
    "EquilibratedStress3D": (
        "piginot.certify.equilibrated_stress_3d",
        "EquilibratedStress3D",
    ),
    "equilibrate_stress_3d": (
        "piginot.certify.equilibrated_stress_3d",
        "equilibrate_stress_3d",
    ),
    "compute_bc_layout_descriptor_3d": (
        "piginot.certify.regime_guards",
        "compute_bc_layout_descriptor_3d",
    ),
    "BallArray": ("piginot.certify.ball_quadrature", "BallArray"),
    "BallScalar": ("piginot.certify.ball_quadrature", "BallScalar"),
    "DETERMINISTIC_PDE_BOUND_SCHEMA": (
        "piginot.certify.hypercircle",
        "DETERMINISTIC_PDE_BOUND_SCHEMA",
    ),
    "AdmissibilityAudit": ("piginot.certify.hypercircle", "AdmissibilityAudit"),
    "BoundRegime": ("piginot.certify.hypercircle", "BoundRegime"),
    "DeterministicPdeBound": ("piginot.certify.hypercircle", "DeterministicPdeBound"),
    "EquilibratedFluxReconstructor": (
        "piginot.certify.hypercircle",
        "EquilibratedFluxReconstructor",
    ),
    "PragerSyngeCertifier": ("piginot.certify.hypercircle", "PragerSyngeCertifier"),
    "certify_hypercircle": ("piginot.certify.hypercircle", "certify_hypercircle"),
    "check_newton_kantorovich_contraction": (
        "piginot.certify.hypercircle",
        "check_newton_kantorovich_contraction",
    ),
    "isotropic_compliance_voigt": (
        "piginot.certify.hypercircle",
        "isotropic_compliance_voigt",
    ),
    "verify_deterministic_bound_document": (
        "piginot.certify.hypercircle",
        "verify_deterministic_bound_document",
    ),
}


def __getattr__(name: str) -> Any:
    """Lazily load FEM-backed certification exports so runtime-only imports stay light."""
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    module_name, attribute_name = _LAZY_EXPORTS[name]
    value = getattr(import_module(module_name), attribute_name)
    globals()[name] = value
    return value


__all__ = (
    "CAD_TRUST_REPORT_SCHEMA",
    "BC_LAYOUT_OOD_SCHEMA",
    "DETERMINISTIC_PDE_BOUND_SCHEMA",
    "DWR_3D_CERTIFICATION_SCHEMA",
    "REGIME_GUARD_3D_SCHEMA",
    "CREDIBILITY_PASSPORT_JSONLD_CONTEXT",
    "CREDIBILITY_PASSPORT_SCHEMA",
    "CREDIBILITY_PASSPORT_TYPE",
    "CRE_3D_BRIDGE_SCHEMA",
    "NON_REGULATORY_DISCLAIMER",
    "SUPPORTED_QOI_KINDS",
    "TRUST_RECEIPT_SCHEMA",
    "AdmissibilityAudit",
    "AdmissibilityThresholds",
    "ArtifactDigests",
    "AsmeVv10Evidence",
    "BallArray",
    "BallScalar",
    "BcLayoutDescriptor3D",
    "BcLayoutOODDetector3D",
    "BoundRegime",
    "CADTrustReport",
    "Certificate",
    "CertificateVerdict",
    "CoerciveInertia",
    "ComplianceQoi3D",
    "ConformalEvidence",
    "ContactGapPairSpec",
    "ContextOfUseSpec",
    "Cre3DCertificationResult",
    "CredibilityPassport",
    "DecisionConsequence",
    "DeterministicCreEvidence",
    "DeterministicPdeBound",
    "DifferentiableQoi",
    "DifferentiableQoi3D",
    "DiscretizationErrorRecord",
    "Dwr3DCertificationResult",
    "DwrEstimate",
    "DwrEstimate3D",
    "EquilibratedFluxReconstructor",
    "GeometryErrorRecord",
    "Inertia",
    "Linearized3DState",
    "ModelInfluence",
    "ModelRiskTier",
    "PhysicsRegimeGuard3D",
    "PhysicsRegimeGuardConfig3D",
    "PragerSyngeCertifier",
    "QoITrustResult",
    "ReactionForceQoi",
    "ReactionForceQoi3D",
    "RegimeFlag",
    "RegimeGuardVerdict",
    "RegionalAverageStressQoi",
    "SmoothedPeakVonMisesQoi",
    "SmoothedPeakVonMisesQoi3D",
    "StatisticalCalibrationRecord",
    "SurrogateErrorRecord",
    "Tier0AdmissibilityResult",
    "TotalStrainEnergyQoi",
    "TotalStrainEnergyQoi3D",
    "TrustReceipt",
    "TrustStatus",
    "VerificationTier",
    "EquilibratedStress3D",
    "build_cad_trust_report",
    "certify",
    "certify_3d_elasticity_cre",
    "equilibrate_stress_3d",
    "certify_hypercircle",
    "certify_with_correction",
    "check_newton_kantorovich_contraction",
    "coercive_inertia",
    "compute_bc_layout_descriptor_3d",
    "compute_model_risk_tier",
    "epistemic_scope",
    "estimate_qoi_dwr",
    "estimate_qoi_dwr_3d",
    "evaluate_cad_trust",
    "evaluate_tier0_admissibility",
    "field_difference_l2",
    "field_l2",
    "isotropic_compliance_voigt",
    "linearize_3d_state",
    "load_passport_from_path",
    "reduce_qoi_trust_status",
    "render_passport_html",
    "render_passport_markdown",
    "symmetric_inertia",
    "verify_credibility_passport_document",
    "verify_deterministic_bound_document",
    "verify_receipt_document",
)
