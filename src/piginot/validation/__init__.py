"""ASME V&V 10 experimental validation, inverse calibration & hybrid grounding (V3-3 / V5-2)."""

from __future__ import annotations

from typing import Any

from piginot.validation.component_test_contracts import (
    COMPONENT_EXPERIMENT_SCHEMA,
    HYBRID_GROUNDING_DOSSIER_SCHEMA,
    HYBRID_GROUNDING_MACHINE,
    ComponentTestRecord,
    HybridGroundingDossier,
    HybridGroundingState,
    SensorObservationKind,
)
from piginot.validation.contracts import (
    EXPERIMENTAL_DATASET_SCHEMA,
    VALIDATION_LIFECYCLE_MACHINE,
    VV10_VALIDATION_DOSSIER_SCHEMA,
    CalibratedParameterEstimate,
    CouponRole,
    ExperimentalCouponDataset,
    ExperimentalTestMode,
    ExperimentalValidationDossier,
    ExperimentalValidationTier,
    ValidationLifecycleState,
)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "FEMU_HYPERREDUCED_SCHEMA": (
        "piginot.validation.femu_hyperreduced",
        "FEMU_HYPERREDUCED_SCHEMA",
    ),
    "FEMU_LIFECYCLE_MACHINE": (
        "piginot.validation.femu_hyperreduced",
        "FEMU_LIFECYCLE_MACHINE",
    ),
    "EscwMeshReduction": (
        "piginot.validation.femu_hyperreduced",
        "EscwMeshReduction",
    ),
    "FemuHyperreducedConfig": (
        "piginot.validation.femu_hyperreduced",
        "FemuHyperreducedConfig",
    ),
    "FemuLifecycleState": (
        "piginot.validation.femu_hyperreduced",
        "FemuLifecycleState",
    ),
    "HyperreducedFemuResult": (
        "piginot.validation.femu_hyperreduced",
        "HyperreducedFemuResult",
    ),
    "PodReducedBasis": (
        "piginot.validation.femu_hyperreduced",
        "PodReducedBasis",
    ),
    "StructuralBoundary2D": (
        "piginot.validation.femu_hyperreduced",
        "StructuralBoundary2D",
    ),
    "StructuralDiscretization": (
        "piginot.validation.femu_hyperreduced",
        "StructuralDiscretization",
    ),
    "StructuralObservation": (
        "piginot.validation.femu_hyperreduced",
        "StructuralObservation",
    ),
    "build_discretization_2d": (
        "piginot.validation.femu_hyperreduced",
        "build_discretization_2d",
    ),
    "build_discretization_3d": (
        "piginot.validation.femu_hyperreduced",
        "build_discretization_3d",
    ),
    "build_escw_reduction": (
        "piginot.validation.femu_hyperreduced",
        "build_escw_reduction",
    ),
    "discover_neural_material_femu": (
        "piginot.validation.femu_hyperreduced",
        "discover_neural_material_femu",
    ),
    "evaluate_hyperreduced_loss_and_adjoint_grad": (
        "piginot.validation.femu_hyperreduced",
        "evaluate_hyperreduced_loss_and_adjoint_grad",
    ),
    "solve_fom_structural": (
        "piginot.validation.femu_hyperreduced",
        "solve_fom_structural",
    ),
    "HybridDiscrepancyModel": (
        "piginot.validation.hybrid_grounding",
        "HybridDiscrepancyModel",
    ),
    "HybridGroundingConfig": (
        "piginot.validation.hybrid_grounding",
        "HybridGroundingConfig",
    ),
    "SensorMeshAlignmentReport": (
        "piginot.validation.hybrid_grounding",
        "SensorMeshAlignmentReport",
    ),
    "align_sensor_observations_to_mesh": (
        "piginot.validation.hybrid_grounding",
        "align_sensor_observations_to_mesh",
    ),
    "ground_simulation_with_experiments": (
        "piginot.validation.hybrid_grounding",
        "ground_simulation_with_experiments",
    ),
    "INTEROP_GATE_SCHEMA": (
        "piginot.validation.interop_gate",
        "INTEROP_GATE_SCHEMA",
    ),
    "InteroperabilityGateReport": (
        "piginot.validation.interop_gate",
        "InteroperabilityGateReport",
    ),
    "InteropGateCheck": (
        "piginot.validation.interop_gate",
        "InteropGateCheck",
    ),
    "evaluate_interoperability_gate": (
        "piginot.validation.interop_gate",
        "evaluate_interoperability_gate",
    ),
    "CalibrationModelFamily": (
        "piginot.validation.inverse",
        "CalibrationModelFamily",
    ),
    "InverseCalibrationConfig": (
        "piginot.validation.inverse",
        "InverseCalibrationConfig",
    ),
    "calibrate_material_from_experiments": (
        "piginot.validation.inverse",
        "calibrate_material_from_experiments",
    ),
    "predict_coupon_stress_torch": (
        "piginot.validation.inverse",
        "predict_coupon_stress_torch",
    ),
}


def __getattr__(name: str) -> Any:
    """Lazily load SciPy/PyTorch validation solvers so contract-only imports stay light."""
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    module_name, attribute_name = _LAZY_EXPORTS[name]
    value = getattr(import_module(module_name), attribute_name)
    globals()[name] = value
    return value


__all__ = (
    "COMPONENT_EXPERIMENT_SCHEMA",
    "EXPERIMENTAL_DATASET_SCHEMA",
    "FEMU_HYPERREDUCED_SCHEMA",
    "FEMU_LIFECYCLE_MACHINE",
    "HYBRID_GROUNDING_DOSSIER_SCHEMA",
    "HYBRID_GROUNDING_MACHINE",
    "INTEROP_GATE_SCHEMA",
    "VALIDATION_LIFECYCLE_MACHINE",
    "VV10_VALIDATION_DOSSIER_SCHEMA",
    "CalibratedParameterEstimate",
    "CalibrationModelFamily",
    "ComponentTestRecord",
    "CouponRole",
    "EscwMeshReduction",
    "ExperimentalCouponDataset",
    "ExperimentalTestMode",
    "ExperimentalValidationDossier",
    "ExperimentalValidationTier",
    "FemuHyperreducedConfig",
    "FemuLifecycleState",
    "HybridDiscrepancyModel",
    "HybridGroundingConfig",
    "HybridGroundingDossier",
    "HybridGroundingState",
    "HyperreducedFemuResult",
    "InteropGateCheck",
    "InteroperabilityGateReport",
    "InverseCalibrationConfig",
    "PodReducedBasis",
    "SensorMeshAlignmentReport",
    "SensorObservationKind",
    "StructuralBoundary2D",
    "StructuralDiscretization",
    "StructuralObservation",
    "ValidationLifecycleState",
    "align_sensor_observations_to_mesh",
    "build_discretization_2d",
    "build_discretization_3d",
    "build_escw_reduction",
    "calibrate_material_from_experiments",
    "discover_neural_material_femu",
    "evaluate_hyperreduced_loss_and_adjoint_grad",
    "evaluate_interoperability_gate",
    "ground_simulation_with_experiments",
    "predict_coupon_stress_torch",
    "solve_fom_structural",
)
