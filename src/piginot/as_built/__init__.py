"""As-built inspection metrology, rigid registration, and 3D pore extraction.

All exports are resolved lazily via PEP 562 ``__getattr__`` so importing
``piginot.as_built`` never eagerly imports ``metrology``, NumPy, SciPy,
``piginot.fem``, or PyTorch.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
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

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    name: ("piginot.as_built.metrology", name) for name in _METROLOGY_EXPORTS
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
