"""Lazy logical domain facade planes for FormaMech 2.0 (W0.4).

Provides clean architectural grouping across the 9 FormaMech 2.0 domain planes
without eagerly loading heavy numerical, ML, CAD, or FEM dependencies on import
and without shadowing ``formamech.* <-> piginot.*`` compatibility imports.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any, Final


@dataclass(frozen=True, slots=True)
class LazyDomainPlane:
    """Metadata-light namespace resolving backing modules lazily on attribute access."""

    plane_name: str
    description: str
    backing_modules: tuple[str, ...]
    symbol_map: tuple[tuple[str, str, str], ...]

    def __getattr__(self, attr: str) -> Any:
        for exported_name, mod_path, obj_name in self.symbol_map:
            if exported_name == attr:
                module = importlib.import_module(mod_path)
                return getattr(module, obj_name)
        raise AttributeError(
            f"FormaMech domain plane {self.plane_name!r} has no attribute {attr!r}"
        )

    def available_symbols(self) -> tuple[str, ...]:
        return tuple(name for name, _, _ in self.symbol_map)


core: Final = LazyDomainPlane(
    plane_name="core",
    description="Pure-MIT contracts, RFC 8785 hashing, universal .fmb v2.0 container & provenance.",
    backing_modules=("piginot.contracts", "piginot.bundle", "piginot.security"),
    symbol_map=(
        ("write_fmb_archive", "piginot.bundle.fmb_v2", "write_fmb_archive"),
        ("write_fmb_directory", "piginot.bundle.fmb_v2", "write_fmb_directory"),
        ("verify_fmb", "piginot.bundle.fmb_v2", "verify_fmb"),
        ("export_fmb_oci_layout", "piginot.bundle.fmb_v2", "export_fmb_oci_layout"),
        ("verify_any_bundle", "piginot.bundle.compat", "verify_any_bundle"),
        ("wrap_v1_as_fmb_v2", "piginot.bundle.compat", "wrap_v1_as_fmb_v2"),
        (
            "sign_bundle_directory",
            "piginot.security.sigstore_provenance",
            "sign_bundle_directory",
        ),
        (
            "verify_bundle_signature",
            "piginot.security.sigstore_provenance",
            "verify_bundle_signature",
        ),
    ),
)

cad: Final = LazyDomainPlane(
    plane_name="cad",
    description="Backend-agnostic B-Rep CAD kernel protocol, OpenCASCADE/STEP ingestion & canonical meshes.",
    backing_modules=("piginot.cad", "piginot.geometry", "piginot.morphing"),
    symbol_map=(
        ("BRepSolidInspection", "piginot.cad.kernel_protocol", "BRepSolidInspection"),
        ("CanonicalRegionGraph", "piginot.cad.crg", "CanonicalRegionGraph"),
        (
            "build_crg_from_brep_inspection",
            "piginot.cad.crg",
            "build_crg_from_brep_inspection",
        ),
        ("build_crg_from_mesh3d", "piginot.cad.crg", "build_crg_from_mesh3d"),
        (
            "build_crg_from_step_file",
            "piginot.cad.ocp_nurbs",
            "build_crg_from_step_file",
        ),
        ("Build123dOcpKernel", "piginot.cad.ocp_kernel", "Build123dOcpKernel"),
        ("CadKernelProtocol", "piginot.cad.kernel_protocol", "CadKernelProtocol"),
        (
            "ExternalMesherProtocol",
            "piginot.cad.kernel_protocol",
            "ExternalMesherProtocol",
        ),
        ("resolve_cad_kernel", "piginot.cad.ocp_kernel", "resolve_cad_kernel"),
        ("import_cad_3d", "piginot.cad.importing_3d", "import_cad_3d"),
        (
            "synthesize_watertight_brep_step",
            "piginot.cad.brep_synthesis",
            "synthesize_watertight_brep_step",
        ),
        (
            "diagnose_mesher_environment",
            "piginot.cad.subprocess_gmsh",
            "diagnose_mesher_environment",
        ),
    ),
)

physics: Final = LazyDomainPlane(
    plane_name="physics",
    description="Pure continuum kinematics, hyperelasticity, polyconvex PANN & thermodynamic GSM.",
    backing_modules=(
        "piginot.physics",
        "piginot.materials",
        "piginot.stateful",
        "piginot.lifting",
    ),
    symbol_map=(
        (
            "PolyconvexNeuralMaterial",
            "piginot.materials.neural_polyconvex",
            "PolyconvexNeuralMaterial",
        ),
        (
            "StatefulNeuralMaterial",
            "piginot.stateful.neural_stateful",
            "StatefulNeuralMaterial",
        ),
        ("admit", "piginot.materials.admission", "admit"),
        (
            "BayesianPannPosterior",
            "piginot.materials.bayesian_pann",
            "BayesianPannPosterior",
        ),
        (
            "fit_bayesian_pann_laplace",
            "piginot.materials.bayesian_pann",
            "fit_bayesian_pann_laplace",
        ),
        (
            "recommend_next_lab_test",
            "piginot.materials.bayesian_pann",
            "recommend_next_lab_test",
        ),
        (
            "distill_pann_to_symbolic_yeoh",
            "piginot.materials.symbolic_distill",
            "distill_pann_to_symbolic_yeoh",
        ),
    ),
)

discovery: Final = LazyDomainPlane(
    plane_name="discovery",
    description="Reality-closed constitutive discovery, ASME V&V 10 hybrid grounding & active lab test planning.",
    backing_modules=("piginot.validation", "piginot.active", "piginot.ingest"),
    symbol_map=(
        (
            "discover_neural_material_femu",
            "piginot.validation.femu_hyperreduced",
            "discover_neural_material_femu",
        ),
        (
            "discover_constitutive_euclid_weak",
            "piginot.validation.euclid_weak",
            "discover_constitutive_euclid_weak",
        ),
        (
            "ground_simulation_with_experiments",
            "piginot.validation.hybrid_grounding",
            "ground_simulation_with_experiments",
        ),
        (
            "ExperimentalValidationTier",
            "piginot.validation.contracts",
            "ExperimentalValidationTier",
        ),
    ),
)

operators: Final = LazyDomainPlane(
    plane_name="operators",
    description="Variational energy-form neural operators, 3D surface slice attention & Pre-PINO training.",
    backing_modules=("piginot.operators", "piginot.objectives", "piginot.training"),
    symbol_map=(
        (
            "Surface3DEnergyOperator",
            "piginot.operators.surface_operator_3d",
            "Surface3DEnergyOperator",
        ),
        ("Surface3DConfig", "piginot.operators.surface_operator_3d", "Surface3DConfig"),
        (
            "CantoNurbsEnergyOperator",
            "piginot.operators.canto_nurbs",
            "CantoNurbsEnergyOperator",
        ),
        ("CantoNurbsConfig", "piginot.operators.canto_nurbs", "CantoNurbsConfig"),
        (
            "MaxwellHDivStressHead",
            "piginot.operators.dual_stress_head",
            "MaxwellHDivStressHead",
        ),
        (
            "GeometryOODDetector3D",
            "piginot.operators.geometry_3d",
            "GeometryOODDetector3D",
        ),
    ),
)

solvers: Final = LazyDomainPlane(
    plane_name="solvers",
    description="Dual-backend nonlinear 2D/3D FEM, GPU torch-sla-3d, IPC contact & SNAP preconditioning.",
    backing_modules=("piginot.fem", "piginot.serving"),
    symbol_map=(
        ("TorchFemBackend3D", "piginot.fem.backend_3d", "TorchFemBackend3D"),
        ("TorchGpuFemBackend3D", "piginot.fem.gpu_assembly_3d", "TorchGpuFemBackend3D"),
        ("run_snap_solver", "piginot.serving.snap", "run_snap_solver"),
        ("PrecisionDialEngine", "piginot.serving.dial", "PrecisionDialEngine"),
        ("DialLevel", "piginot.serving.dial", "DialLevel"),
        ("solve_hints_pcg", "piginot.serving.fpno_hints", "solve_hints_pcg"),
        (
            "ShadowCorrectionBuffer",
            "piginot.serving.shadow_buffer",
            "ShadowCorrectionBuffer",
        ),
        ("serve", "piginot.serving.hybrid", "serve"),
    ),
)

certify: Final = LazyDomainPlane(
    plane_name="certify",
    description="Proof-carrying certification: Credibility Passports, Tier 1.25 Prager-Synge CRE, PI-CP & FormaBench.",
    backing_modules=(
        "piginot.certify",
        "piginot.bounds",
        "piginot.qualify",
        "piginot.governance",
    ),
    symbol_map=(
        ("CredibilityPassport", "piginot.certify.passport", "CredibilityPassport"),
        (
            "NormalizedFunctionalConformalCalibrator",
            "piginot.bounds.nfcp",
            "NormalizedFunctionalConformalCalibrator",
        ),
        (
            "certify_3d_elasticity_cre",
            "piginot.certify.hypercircle_3d_bridge",
            "certify_3d_elasticity_cre",
        ),
        (
            "verify_credibility_passport_document",
            "piginot.certify.passport",
            "verify_credibility_passport_document",
        ),
        ("render_passport_html", "piginot.certify.passport", "render_passport_html"),
        (
            "render_passport_markdown",
            "piginot.certify.passport",
            "render_passport_markdown",
        ),
        ("certify_hypercircle", "piginot.certify.hypercircle", "certify_hypercircle"),
        (
            "verify_receipt_document",
            "piginot.certify.receipt",
            "verify_receipt_document",
        ),
        ("FormaBenchRunner", "piginot.benchmarks.formabench", "FormaBenchRunner"),
    ),
)

deploy: Final = LazyDomainPlane(
    plane_name="deploy",
    description="Production exports (C99, native FMI 3.0, eFMI, WebGPU .fmb, ONNX, VTU), HOCBF/smooth contact robotics & federated FormaHub.",
    backing_modules=("piginot.export", "piginot.robotics", "piginot.hub"),
    symbol_map=(
        (
            "emit_c99_edge_runtime",
            "piginot.export.c99_codegen",
            "emit_c99_edge_runtime",
        ),
        (
            "export_native_fmi3_fmu",
            "piginot.export.fmi3_native",
            "export_native_fmi3_fmu",
        ),
        (
            "export_efmi_container",
            "piginot.export.efmi_export",
            "export_efmi_container",
        ),
        (
            "HigherOrderCbfSafetyFilter",
            "piginot.robotics.hocbf",
            "HigherOrderCbfSafetyFilter",
        ),
        ("BucklingRegimeGuard", "piginot.robotics.hocbf", "BucklingRegimeGuard"),
        (
            "smooth_separating_hyperplane_contact",
            "piginot.fem.smooth_gap_contact",
            "smooth_separating_hyperplane_contact",
        ),
        (
            "publish_fmb_to_hub_index",
            "piginot.hub.registry",
            "publish_fmb_to_hub_index",
        ),
        ("pull_hub_entry", "piginot.hub.oci_hf", "pull_hub_entry"),
        (
            "export_fmb_for_webgpu",
            "piginot.export.webgpu_export",
            "export_fmb_for_webgpu",
        ),
        (
            "build_webgpu_fmb_bundle",
            "piginot.export.webgpu_export",
            "build_webgpu_fmb_bundle",
        ),
        (
            "export_surface_3d_runtime",
            "piginot.export.onnx_export_3d",
            "export_surface_3d_runtime",
        ),
        (
            "BatchedNewtonWarpCoupler",
            "piginot.robotics.newton_warp_bridge",
            "BatchedNewtonWarpCoupler",
        ),
    ),
)

mcp: Final = LazyDomainPlane(
    plane_name="mcp",
    description="Sandboxed MCP server (full + 5-primitive Sensitivity Oracle + Streamable HTTP), Agent Harness & CloakFEM circuit breaker.",
    backing_modules=("piginot.mcp_server", "piginot.mcp", "piginot.harness"),
    symbol_map=(
        ("FormaMechMcpServer", "piginot.mcp_server", "FormaMechMcpServer"),
        ("ORACLE_TOOL_NAMES", "piginot.mcp.oracle_profile", "ORACLE_TOOL_NAMES"),
        (
            "compute_3d_face_sensitivities",
            "piginot.mcp.brep_sensitivity",
            "compute_3d_face_sensitivities",
        ),
        (
            "create_mcp_http_server",
            "piginot.mcp.http_transport",
            "create_mcp_http_server",
        ),
        ("serve_mcp_http", "piginot.mcp.http_transport", "serve_mcp_http"),
        ("FormaMechAgentHarness", "piginot.harness", "FormaMechAgentHarness"),
        ("build_default_registry", "piginot.harness.catalog", "build_default_registry"),
    ),
)

ALL_PLANES: Final[tuple[LazyDomainPlane, ...]] = (
    core,
    cad,
    physics,
    discovery,
    operators,
    solvers,
    certify,
    deploy,
    mcp,
)

__all__ = (
    "ALL_PLANES",
    "LazyDomainPlane",
    "cad",
    "certify",
    "core",
    "deploy",
    "discovery",
    "mcp",
    "operators",
    "physics",
    "solvers",
)
