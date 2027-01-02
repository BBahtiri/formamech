"""Maps every harness capability to the Workbench page that owns it.

The map is deliberately explicit: ``tests/workbench_api`` fails when a
registered capability has no page, so a new capability can never ship without a
place in the UI (it is at least reachable through the generated form).
"""

from __future__ import annotations

from typing import Final

PAGES: Final[tuple[tuple[str, str, str], ...]] = (
    ("geometry", "Geometry", "Build"),
    ("material", "Material", "Build"),
    ("analysis", "Analysis", "Build"),
    ("surrogate", "Surrogate", "Learn"),
    ("design", "Design", "Design"),
    ("validate", "Validate", "Trust"),
    ("certify", "Certify", "Trust"),
    ("robotics", "Robotics", "Robotics"),
    ("bushing", "Elastomer bushing", "Workflows"),
    ("deliver", "Deliver", "Deliver"),
    ("discover", "Discover", "Help"),
)

_EXACT: Final[dict[str, str]] = {
    "cad.synthesize_brep_3d": "design",
    "materials.admit_neural_pann": "material",
    "identify.amortized_material": "material",
    "identify.audit_band_identifiability": "validate",
    "identify.calibrate_sensor_twin_3d": "validate",
    "identify.recommend_next_measurement_3d": "validate",
    "identify.reconstruct_from_sensors_3d": "validate",
    "identify.replay_sensor_log_3d": "validate",
    "identify.simulate_sensor_readings_3d": "validate",
    "validate.discover_neural_femu": "material",
    "validate.identify_constitutive_pano": "material",
    "surrogate.estimate_archive_breakeven": "surrogate",
    "governance.decide_reuse": "surrogate",
    "verify.surface_3d_scaling_benchmark": "surrogate",
    "governance.fleet_submit_3d": "deliver",
    "governance.run_benchmarks_3d": "deliver",
    "governance.run_industry_benchmarks": "deliver",
    "ingest.screen_cae_archive": "validate",
    "active.recommend_physical_test": "validate",
    "cad.generate_bushing_3d": "bushing",
    "validate.calibrate_bushing_twin": "bushing",
    "export.bushing_material": "bushing",
    "design.bushing_for_hysteresis": "bushing",
    "design.adopt_bushing_design": "bushing",
    "export.robot_model": "robotics",
    "export.robot_evidence_package": "robotics",
    "export.ros2_robot_safety_package": "robotics",
    "export.humanoid_controller_c99": "robotics",
}

_PREFIX: Final[tuple[tuple[str, str], ...]] = (
    ("cad.", "geometry"),
    ("fem.", "analysis"),
    ("multiphysics.", "analysis"),
    ("surrogate.", "surrogate"),
    ("optimize.", "design"),
    ("validate.", "validate"),
    ("control.", "robotics"),
    ("robotics.", "robotics"),
    ("governance.", "certify"),
    ("certify.", "certify"),
    ("design.", "design"),
    ("export.", "deliver"),
    ("discover.", "discover"),
)


def page_for(capability: str) -> str | None:
    """Return the page id that owns ``capability`` or ``None`` if unmapped."""
    if capability in _EXACT:
        return _EXACT[capability]
    for prefix, page in _PREFIX:
        if capability.startswith(prefix):
            return page
    return None


def page_catalog() -> list[dict[str, str]]:
    """Ordered page descriptors (id, title, group) for the navigation rail."""
    return [{"id": pid, "title": title, "group": group} for pid, title, group in PAGES]
