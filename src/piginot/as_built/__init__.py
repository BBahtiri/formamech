"""As-built inspection metrology, rigid registration, 3D pores, mechanics, and ledger.

All exports are resolved lazily via PEP 562 ``__getattr__`` so importing
``piginot.as_built`` never eagerly imports ``metrology``, ``mechanics``, ``ledger``,
NumPy, SciPy, ``piginot.fem``, or PyTorch.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from piginot.as_built.ledger import (
        SPECIMEN_TWIN_FILENAME as SPECIMEN_TWIN_FILENAME,
    )
    from piginot.as_built.ledger import (
        SPECIMEN_TWIN_SCHEMA as SPECIMEN_TWIN_SCHEMA,
    )
    from piginot.as_built.ledger import (
        SPECIMEN_TWIN_SCOPE as SPECIMEN_TWIN_SCOPE,
    )
    from piginot.as_built.ledger import (
        SpecimenEvent as SpecimenEvent,
    )
    from piginot.as_built.ledger import (
        SpecimenEventKind as SpecimenEventKind,
    )
    from piginot.as_built.ledger import (
        SpecimenLatestStatus as SpecimenLatestStatus,
    )
    from piginot.as_built.ledger import (
        SpecimenTwinRecord as SpecimenTwinRecord,
    )
    from piginot.as_built.ledger import (
        create_or_update_specimen_twin as create_or_update_specimen_twin,
    )
    from piginot.as_built.ledger import (
        load_specimen_twin_record as load_specimen_twin_record,
    )
    from piginot.as_built.ledger import (
        record_physical_test_event as record_physical_test_event,
    )
    from piginot.as_built.ledger import (
        validate_serial_number as validate_serial_number,
    )
    from piginot.as_built.ledger import (
        verify_specimen_twin_record as verify_specimen_twin_record,
    )
    from piginot.as_built.mechanics import (
        AS_BUILT_REPORT_FILENAME as AS_BUILT_REPORT_FILENAME,
    )
    from piginot.as_built.mechanics import (
        AS_BUILT_REPORT_SCHEMA as AS_BUILT_REPORT_SCHEMA,
    )
    from piginot.as_built.mechanics import (
        AS_BUILT_SCOPE as AS_BUILT_SCOPE,
    )
    from piginot.as_built.mechanics import (
        FATIGUE_RANKING_SCOPE_WARNING as FATIGUE_RANKING_SCOPE_WARNING,
    )
    from piginot.as_built.mechanics import (
        ApplicabilityThresholds as ApplicabilityThresholds,
    )
    from piginot.as_built.mechanics import (
        AsBuiltInspectionReport as AsBuiltInspectionReport,
    )
    from piginot.as_built.mechanics import (
        AsBuiltStiffnessResult as AsBuiltStiffnessResult,
    )
    from piginot.as_built.mechanics import (
        FatigueCriticalityReport as FatigueCriticalityReport,
    )
    from piginot.as_built.mechanics import (
        FatigueCriticalLocation as FatigueCriticalLocation,
    )
    from piginot.as_built.mechanics import (
        FixtureComplianceSpec as FixtureComplianceSpec,
    )
    from piginot.as_built.mechanics import (
        FixtureCorrectionResult as FixtureCorrectionResult,
    )
    from piginot.as_built.mechanics import (
        HomogenizationConfig as HomogenizationConfig,
    )
    from piginot.as_built.mechanics import (
        HomogenizationLaw as HomogenizationLaw,
    )
    from piginot.as_built.mechanics import (
        ReceiptApplicabilityItem as ReceiptApplicabilityItem,
    )
    from piginot.as_built.mechanics import (
        ReceiptApplicabilityReport as ReceiptApplicabilityReport,
    )
    from piginot.as_built.mechanics import (
        ReceiptApplicabilityStatus as ReceiptApplicabilityStatus,
    )
    from piginot.as_built.mechanics import (
        calibrate_fixture_compliance_from_records as calibrate_fixture_compliance_from_records,
    )
    from piginot.as_built.mechanics import (
        evaluate_as_built_stiffness as evaluate_as_built_stiffness,
    )
    from piginot.as_built.mechanics import (
        evaluate_receipt_applicability as evaluate_receipt_applicability,
    )
    from piginot.as_built.mechanics import (
        inspect_as_built_specimen as inspect_as_built_specimen,
    )
    from piginot.as_built.mechanics import (
        map_as_built_element_scales as map_as_built_element_scales,
    )
    from piginot.as_built.mechanics import (
        rank_fatigue_critical_locations as rank_fatigue_critical_locations,
    )
    from piginot.as_built.mechanics import (
        rank_specimens_by_fatigue_criticality as rank_specimens_by_fatigue_criticality,
    )
    from piginot.as_built.mechanics import (
        separate_fixture_compliance as separate_fixture_compliance,
    )
    from piginot.as_built.mechanics import (
        verify_as_built_report as verify_as_built_report,
    )
    from piginot.as_built.metrology import (
        MAX_CT_VOXELS as MAX_CT_VOXELS,
    )
    from piginot.as_built.metrology import (
        MAX_REPORTED_PORES as MAX_REPORTED_PORES,
    )
    from piginot.as_built.metrology import (
        MAX_SCAN_BYTES as MAX_SCAN_BYTES,
    )
    from piginot.as_built.metrology import (
        AsBuiltError as AsBuiltError,
    )
    from piginot.as_built.metrology import (
        DetectedPore as DetectedPore,
    )
    from piginot.as_built.metrology import (
        FaceDeviationSummary as FaceDeviationSummary,
    )
    from piginot.as_built.metrology import (
        InspectionScan as InspectionScan,
    )
    from piginot.as_built.metrology import (
        InternalPoresStatus as InternalPoresStatus,
    )
    from piginot.as_built.metrology import (
        PoreAnalysisResult as PoreAnalysisResult,
    )
    from piginot.as_built.metrology import (
        RegistrationResult as RegistrationResult,
    )
    from piginot.as_built.metrology import (
        RegistrationStatus as RegistrationStatus,
    )
    from piginot.as_built.metrology import (
        ScanModality as ScanModality,
    )
    from piginot.as_built.metrology import (
        ThresholdSweepPoint as ThresholdSweepPoint,
    )
    from piginot.as_built.metrology import (
        ct_solid_mask_for_threshold as ct_solid_mask_for_threshold,
    )
    from piginot.as_built.metrology import (
        ct_sweep_solid_masks as ct_sweep_solid_masks,
    )
    from piginot.as_built.metrology import (
        extract_internal_pores as extract_internal_pores,
    )
    from piginot.as_built.metrology import (
        load_inspection_scan as load_inspection_scan,
    )
    from piginot.as_built.metrology import (
        register_scan_to_nominal as register_scan_to_nominal,
    )

_METROLOGY_EXPORTS: tuple[str, ...] = (
    "MAX_CT_VOXELS",
    "MAX_REPORTED_PORES",
    "MAX_SCAN_BYTES",
    "AsBuiltError",
    "DetectedPore",
    "FaceDeviationSummary",
    "InspectionScan",
    "InternalPoresStatus",
    "PoreAnalysisResult",
    "RegistrationResult",
    "RegistrationStatus",
    "ScanModality",
    "ThresholdSweepPoint",
    "ct_solid_mask_for_threshold",
    "ct_sweep_solid_masks",
    "extract_internal_pores",
    "load_inspection_scan",
    "register_scan_to_nominal",
)

_MECHANICS_EXPORTS: tuple[str, ...] = (
    "AS_BUILT_REPORT_FILENAME",
    "AS_BUILT_REPORT_SCHEMA",
    "AS_BUILT_SCOPE",
    "FATIGUE_RANKING_SCOPE_WARNING",
    "ApplicabilityThresholds",
    "AsBuiltInspectionReport",
    "AsBuiltStiffnessResult",
    "FatigueCriticalLocation",
    "FatigueCriticalityReport",
    "FixtureComplianceSpec",
    "FixtureCorrectionResult",
    "HomogenizationConfig",
    "HomogenizationLaw",
    "ReceiptApplicabilityItem",
    "ReceiptApplicabilityReport",
    "ReceiptApplicabilityStatus",
    "calibrate_fixture_compliance_from_records",
    "evaluate_as_built_stiffness",
    "evaluate_receipt_applicability",
    "inspect_as_built_specimen",
    "map_as_built_element_scales",
    "rank_fatigue_critical_locations",
    "rank_specimens_by_fatigue_criticality",
    "separate_fixture_compliance",
    "verify_as_built_report",
)

_LEDGER_EXPORTS: tuple[str, ...] = (
    "SPECIMEN_TWIN_FILENAME",
    "SPECIMEN_TWIN_SCHEMA",
    "SPECIMEN_TWIN_SCOPE",
    "SpecimenEvent",
    "SpecimenEventKind",
    "SpecimenLatestStatus",
    "SpecimenTwinRecord",
    "create_or_update_specimen_twin",
    "load_specimen_twin_record",
    "record_physical_test_event",
    "validate_serial_number",
    "verify_specimen_twin_record",
)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    **{name: ("piginot.as_built.metrology", name) for name in _METROLOGY_EXPORTS},
    **{name: ("piginot.as_built.mechanics", name) for name in _MECHANICS_EXPORTS},
    **{name: ("piginot.as_built.ledger", name) for name in _LEDGER_EXPORTS},
}


def __getattr__(name: str) -> Any:
    """Lazily resolve package exports on first attribute access."""
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    module_name, attribute_name = _LAZY_EXPORTS[name]
    value = getattr(import_module(module_name), attribute_name)
    globals()[name] = value
    return value


__all__ = tuple(sorted(_LAZY_EXPORTS))
