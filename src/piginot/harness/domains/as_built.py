"""As-built specimen digital twin inspection, ledger, and benchmark capabilities.

Exposes three lazily wired capabilities without adding a new top-level domain
registrar:

- ``validate.inspect_as_built_specimen_3d`` — ingest a CT volume, STL skin, or
  point cloud, rigidly register it to the nominal CAD mesh, extract 3D internal
  pores (failing closed on surface-only scans), evaluate immersed linear-elastic
  stiffness redistribution and relative Murakami defect criticality, check saved
  nominal FormaMech receipts, and optionally update the per-serial-number ledger.
- ``validate.get_specimen_twin_record`` — read, verify, or append a physical
  coupon test event to ``specimens/<serial_number>/specimen_twin.json``.
- ``governance.run_as_built_benchmark`` — run the built-in synthetic cantilever
  CT stiffness and matched-group relative fatigue-criticality ranking benchmark.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

from piginot.contracts.canonical import canonical_json_bytes
from piginot.harness.artifacts import ArtifactKind
from piginot.harness.contracts import CapabilityDomain, CapabilitySpec, CostClass
from piginot.harness.registry import CapabilityRegistry
from piginot.harness.session import HarnessContext

if TYPE_CHECKING:
    from piginot.as_built.mechanics import HomogenizationLaw

# Mirrored lightweight constants so build_default_registry() never imports
# numpy/scipy/torch/fem or piginot.as_built / as_built_benchmark at discovery
# time (exact parity verified in tests/harness/test_as_built_capabilities.py).
_AS_BUILT_SCOPE = (
    "Immersed linear-elastic stiffness redistribution and relative Murakami "
    "defect-criticality ranking on the registered nominal tetrahedral mesh only. "
    "Does not resolve pore-root nonlinear fracture or contact, does not claim "
    "absolute fatigue life or cycles-to-failure, and is numerical verification "
    "only — not physical experimental validation (ASME V&V 10)."
)
_SPECIMEN_TWIN_SCOPE = (
    "Tamper-evident serial-number evidence ledger linking nominal CAD, inspection "
    "scans, immersed stiffness/criticality evaluations, and recorded physical tests. "
    "Single-specimen ledgers remain UNVALIDATED under ASME V&V 10, do not establish "
    "cohort experimental validation, and never claim absolute fatigue life."
)
_AS_BUILT_BENCHMARK_SCOPE = (
    "Whole-specimen as-built stiffness validation with calibration-only series "
    "fixture-compliance separation and segmentation-threshold uncertainty, plus "
    "matched-group relative Murakami fatigue-criticality ranking benchmarked "
    "against bulk porosity. Synthetic benchmarks remain strictly UNVALIDATED "
    "under ASME V&V 10, and fatigue-criticality ranking never claims absolute "
    "fatigue life or cycles-to-failure."
)


def _write_json_atomic(path: Path, doc: Mapping[str, Any]) -> Path:
    """Atomically write canonical UTF-8 JSON (rejecting NaN/Infinity)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = canonical_json_bytes(doc) + b"\n"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return path


def _resolve_workspace_dir(ctx: HarnessContext, args: Mapping[str, Any]) -> Path:
    default_ws = str(ctx.state_kv.get("last_3d_workspace") or "study_3d")
    raw = args.get("workspace_dir")
    if raw is None:
        return ctx.resolve_path(default_ws)
    ws_str = str(raw).strip()
    return ctx.resolve_path(ws_str or default_ws)


def _normalize_benchmark_output_dir(raw: object) -> str:
    """Map None/whitespace to ``"benchmarks"`` while preserving leading ``/``."""
    if raw is None:
        return "benchmarks"
    if isinstance(raw, str):
        stripped = raw.strip()
        return stripped if stripped else "benchmarks"
    return str(raw)


def _record_if_present(
    ctx: HarnessContext, path: Path, kind: ArtifactKind | None = None
) -> Path | None:
    """Resolve and record an existing file (rejecting escaping symlinks)."""
    if not (path.exists() or path.is_symlink()):
        return None
    safe_path = ctx.resolve_path(path)
    if not safe_path.is_file():
        return None
    ctx.record_input(safe_path, kind)
    return safe_path


def register_capabilities(reg: CapabilityRegistry) -> None:
    """Register as-built specimen twin capabilities into ``reg``."""

    def _inspect_specimen(
        ctx: HarnessContext, args: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        from dataclasses import replace

        from piginot.as_built.ledger import (
            SPECIMEN_TWIN_FILENAME,
            create_or_update_specimen_twin,
            load_specimen_twin_record,
            validate_serial_number,
        )
        from piginot.as_built.mechanics import (
            AS_BUILT_REPORT_FILENAME,
            ApplicabilityThresholds,
            FixtureComplianceSpec,
            HomogenizationConfig,
            inspect_as_built_specimen,
        )
        from piginot.as_built.metrology import AsBuiltError, load_inspection_scan
        from piginot.contracts import Unit
        from piginot.contracts.canonical import strict_json_loads
        from piginot.contracts.errors import ContractValidationError
        from piginot.ui.workbench_3d.brief_3d import (
            BriefError,
            brief_in_sync,
            load_design_brief,
        )
        from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace

        # Validate serial_number FIRST before constructing or resolving any specimen path.
        serial = validate_serial_number(str(args["serial_number"]))
        ws = Workbench3DWorkspace(_resolve_workspace_dir(ctx, args))

        mesh = ws.load_mesh()
        if mesh is None:
            raise FileNotFoundError(
                "no 3D mesh in this workspace; call cad.import_3d or "
                "cad.generate_sample_3d first"
            )
        loaded_brief = load_design_brief(ws)
        if loaded_brief is None:
            raise FileNotFoundError(
                "no design brief for the imported part; call cad.set_design_brief_3d "
                "to state the clamped faces, the loads and the material"
            )
        brief, brief_doc = loaded_brief
        if not brief_in_sync(ws, brief_doc):
            raise BriefError(
                "the supports and loads of this part were changed after the brief was "
                "saved, so the brief no longer describes what would be solved; call "
                "cad.set_design_brief_3d again"
            )
        has_pin_load = any(f.role == "loaded" and f.pin for f in brief.faces)
        if has_pin_load:
            raise AsBuiltError(
                "Unilateral pin loads are not supported by immersed as-built inspection."
            )

        dirichlet_bcs, load_cases = ws.boundary_conditions()
        if any(bc.pin for bc in load_cases):
            raise AsBuiltError(
                "Unilateral pin loads are not supported by immersed as-built inspection."
            )

        scan_path = ctx.resolve_path(str(args["scan_path"]))
        ctx.record_input(scan_path, ArtifactKind.INSPECTION_SCAN)

        raw_meta_path = args.get("metadata_path")
        meta_path: Path | None = None
        if isinstance(raw_meta_path, str) and raw_meta_path.strip():
            meta_path = ctx.resolve_path(raw_meta_path)
            ctx.record_input(meta_path, ArtifactKind.INSPECTION_SCAN)
        elif scan_path.suffix.lower() in (".npy", ".raw"):
            _record_if_present(
                ctx, scan_path.with_suffix(".json"), ArtifactKind.INSPECTION_SCAN
            )

        receipt_specs: tuple[tuple[str, Path, ArtifactKind], ...] = (
            (
                "part_check",
                ws.root / "certification_3d" / "part_check.json",
                ArtifactKind.PART_CHECK,
            ),
            (
                "load_envelope",
                ws.root / "certification_3d" / "load_envelope.json",
                ArtifactKind.LOAD_ENVELOPE,
            ),
            (
                "failure_regression",
                ws.root / "certification_3d" / "failure_regression_cases.json",
                ArtifactKind.FAILURE_REGRESSION_SUITE,
            ),
            (
                "requirement_contract",
                ws.root / "requirement_contract_3d.json",
                ArtifactKind.REQUIREMENT_CONTRACT,
            ),
        )
        saved_receipts: dict[str, tuple[str, Mapping[str, Any]]] = {}
        for key, path, kind in receipt_specs:
            safe_path = _record_if_present(ctx, path, kind)
            if safe_path is None:
                continue
            rel = ctx.relative_path(safe_path)
            try:
                parsed = strict_json_loads(safe_path.read_bytes())
            except (ContractValidationError, ValueError, OSError, UnicodeDecodeError):
                saved_receipts[key] = (rel, {"_malformed": True})
            else:
                saved_receipts[key] = (
                    rel,
                    parsed if isinstance(parsed, dict) else {"_malformed": True},
                )

        nominal_geometry_id = str(brief_doc.get("geometry_id", mesh.mesh_id))
        nominal_brief_sha256 = str(brief_doc.get("brief_sha256", ""))
        update_ledger = bool(args.get("update_ledger", True))
        specimen_dir = ctx.resolve_path(ws.root / "specimens" / serial)
        report_path = ctx.resolve_path(specimen_dir / AS_BUILT_REPORT_FILENAME)
        ledger_path = ctx.resolve_path(specimen_dir / SPECIMEN_TWIN_FILENAME)
        if update_ledger:
            safe_ledger = _record_if_present(
                ctx, ledger_path, ArtifactKind.SPECIMEN_TWIN_RECORD
            )
            if safe_ledger is not None:
                existing = load_specimen_twin_record(safe_ledger)
                if existing.serial_number != serial:
                    raise AsBuiltError(
                        f"Existing ledger serial_number {existing.serial_number!r} "
                        f"conflicts with {serial!r}"
                    )
                if existing.nominal_geometry_id != nominal_geometry_id:
                    raise AsBuiltError(
                        f"Existing ledger nominal_geometry_id "
                        f"{existing.nominal_geometry_id!r} conflicts with "
                        f"{nominal_geometry_id!r}"
                    )

        raw_mfg_meta = args.get("manufacturing_metadata")
        mfg_meta: dict[str, str] | None = None
        if raw_mfg_meta is not None:
            if not isinstance(raw_mfg_meta, Mapping):
                raise AsBuiltError("manufacturing_metadata must be a mapping")
            mfg_meta = {str(k): str(v) for k, v in raw_mfg_meta.items()}

        fixture_spec: FixtureComplianceSpec | None = None
        if args.get("fixture_stiffness_n_per_mm") is not None:
            fixture_spec = FixtureComplianceSpec(
                fixture_stiffness_n_per_mm=float(args["fixture_stiffness_n_per_mm"]),
                fixture_stiffness_std_n_per_mm=float(
                    args.get("fixture_stiffness_std_n_per_mm", 0.0)
                ),
                source="stated",
            )

        homog_cfg = HomogenizationConfig(
            law=cast(
                "HomogenizationLaw",
                str(args.get("homogenization_law", "mori_tanaka")),
            ),
            gibson_ashby_exponent=float(args.get("gibson_ashby_exponent", 2.0)),
            stiffness_floor=float(args.get("stiffness_floor", 1.0e-3)),
        )
        app_thresholds = ApplicabilityThresholds(
            max_surface_deviation_mm=float(args.get("max_surface_deviation_mm", 0.5)),
            max_stiffness_drop_pct=float(args.get("max_stiffness_drop_pct", 10.0)),
            pore_resolve_sqrt_area_mm=float(args.get("pore_resolve_sqrt_area_mm", 0.5)),
            warn_surface_coverage=float(args.get("warn_surface_coverage", 0.85)),
        )

        scan = load_inspection_scan(
            scan_path,
            modality=cast(
                Literal["auto", "ct_volume", "stl_surface", "point_cloud"],
                str(args.get("scan_modality", "auto")),
            ),
            metadata_path=meta_path,
            unit=Unit(str(args.get("unit", "mm"))),
        )
        if (
            bool(args.get("invert_intensity", False))
            and scan.modality == "ct_volume"
            and not scan.invert_intensity
        ):
            scan = replace(scan, invert_intensity=True)

        ctx.check_dofs(len(mesh.nodes) * 3)
        ctx.check_mesh_3d(mesh)
        ctx.consume_fem_solves(1)

        raw_threshold = args.get("threshold")
        raw_delta = args.get("threshold_delta")
        raw_max_rms = args.get("max_registration_rms_mm")
        report = inspect_as_built_specimen(
            mesh,
            scan,
            serial_number=serial,
            brief_doc=brief_doc,
            youngs_modulus_mpa=float(brief.material.youngs_modulus_mpa),
            poisson_ratio=float(brief.material.poisson_ratio),
            density_g_per_cm3=float(brief.material.density_g_per_cm3),
            dirichlet_bcs=dirichlet_bcs,
            load_cases=load_cases,
            has_pin_load=has_pin_load,
            saved_receipts=saved_receipts,
            threshold=None if raw_threshold is None else float(raw_threshold),
            threshold_delta=None if raw_delta is None else float(raw_delta),
            binary_morph_sensitivity=bool(args.get("binary_morph_sensitivity", True)),
            min_pore_voxels=int(args.get("min_pore_voxels", 2)),
            homogenization=homog_cfg,
            applicability_thresholds=app_thresholds,
            max_registration_rms_mm=(
                None if raw_max_rms is None else float(raw_max_rms)
            ),
            min_surface_coverage=float(args.get("min_surface_coverage", 0.50)),
        )

        nominal_geometry_id = str(brief_doc.get("geometry_id", mesh.mesh_id))
        nominal_brief_sha256 = str(brief_doc.get("brief_sha256", ""))
        with ctx.writing_results():
            _write_json_atomic(report_path, report.document())
            ctx.record_artifact(report_path)
            if update_ledger:
                create_or_update_specimen_twin(
                    ledger_path,
                    serial_number=serial,
                    nominal_geometry_id=nominal_geometry_id,
                    nominal_brief_sha256=nominal_brief_sha256,
                    report=report,
                    manufacturing_metadata=mfg_meta,
                )
                ctx.record_artifact(ledger_path)
            ctx.set_receipt(report.receipt_sha256)
        ctx.state_kv["last_3d_workspace"] = ctx.relative_path(ws.root)

        result: dict[str, Any] = {
            **report.document(),
            "workspace_dir": ctx.relative_path(ws.root),
            "report_path": ctx.relative_path(report_path),
            "ledger_path": ctx.relative_path(ledger_path) if update_ledger else None,
        }
        if fixture_spec is not None:
            result["fixture_spec"] = fixture_spec.document()
        return result

    reg.register(
        CapabilitySpec(
            name="validate.inspect_as_built_specimen_3d",
            domain=CapabilityDomain.INGEST_VALIDATE,
            summary=(
                "Register an inspection scan to the nominal 3D part, evaluate "
                "immersed stiffness and relative defect criticality, and audit "
                "saved nominal receipts."
            ),
            description=(
                "Ingests a volumetric CT array (.npz, .npy+JSON, .raw+JSON), STL "
                "surface scan, or CSV/NPY point cloud, rigidly aligns it to the "
                "nominal CAD mesh, extracts 3D internal pores (reporting "
                "NOT_OBSERVABLE_FROM_SURFACE_SCAN on surface-only scans), evaluates "
                "immersed linear-elastic stiffness redistribution with conservative "
                "overbuild capping (rho_e <= 1.0), ranks relative Murakami "
                "defect-criticality sites without claiming absolute fatigue life, "
                "checks saved nominal receipts, and optionally appends to "
                "specimens/<serial_number>/specimen_twin.json."
            ),
            input_schema={
                "type": "object",
                "required": ["serial_number", "scan_path"],
                "properties": {
                    "serial_number": {"type": "string"},
                    "scan_path": {"type": "string"},
                    "workspace_dir": {"type": "string", "default": "study_3d"},
                    "scan_modality": {
                        "type": "string",
                        "enum": ["auto", "ct_volume", "stl_surface", "point_cloud"],
                        "default": "auto",
                    },
                    "metadata_path": {"type": "string"},
                    "unit": {
                        "type": "string",
                        "enum": ["mm", "cm", "m"],
                        "default": "mm",
                    },
                    "threshold": {"type": "number"},
                    "threshold_delta": {"type": "number", "exclusiveMinimum": 0.0},
                    "invert_intensity": {"type": "boolean", "default": False},
                    "binary_morph_sensitivity": {"type": "boolean", "default": True},
                    "min_pore_voxels": {"type": "integer", "minimum": 1, "default": 2},
                    "homogenization_law": {
                        "type": "string",
                        "enum": ["mori_tanaka", "gibson_ashby", "linear_void"],
                        "default": "mori_tanaka",
                    },
                    "gibson_ashby_exponent": {
                        "type": "number",
                        "minimum": 1.0,
                        "maximum": 4.0,
                        "default": 2.0,
                    },
                    "stiffness_floor": {
                        "type": "number",
                        "minimum": 1e-6,
                        "maximum": 0.1,
                        "default": 1e-3,
                    },
                    "fixture_stiffness_n_per_mm": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                    },
                    "fixture_stiffness_std_n_per_mm": {
                        "type": "number",
                        "minimum": 0.0,
                        "default": 0.0,
                    },
                    "max_registration_rms_mm": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                    },
                    "min_surface_coverage": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 1.0,
                        "default": 0.50,
                    },
                    "max_surface_deviation_mm": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "default": 0.5,
                    },
                    "max_stiffness_drop_pct": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "maximum": 100.0,
                        "default": 10.0,
                    },
                    "pore_resolve_sqrt_area_mm": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "default": 0.5,
                    },
                    "warn_surface_coverage": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 1.0,
                        "default": 0.85,
                    },
                    "manufacturing_metadata": {
                        "type": "object",
                        "additionalProperties": {"type": "string"},
                    },
                    "update_ledger": {"type": "boolean", "default": True},
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.SOLVER_ORACLE,
            default_fem_solves=1,
            fem_solve_estimate=lambda _ctx, _args: 1,
            tags=(
                "validate",
                "as-built",
                "ct",
                "metrology",
                "porosity",
                "murakami",
                "specimen-twin",
            ),
            epistemic_scope=_AS_BUILT_SCOPE,
        ),
        _inspect_specimen,
    )

    def _get_specimen_twin(
        ctx: HarnessContext, args: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        from piginot.as_built.ledger import (
            SPECIMEN_TWIN_FILENAME,
            load_specimen_twin_record,
            record_physical_test_event,
            validate_serial_number,
        )

        # Validate serial_number FIRST before constructing or resolving any specimen path.
        serial = validate_serial_number(str(args["serial_number"]))
        ws_root = _resolve_workspace_dir(ctx, args)
        ledger_path = ctx.resolve_path(
            ws_root / "specimens" / serial / SPECIMEN_TWIN_FILENAME
        )
        if not ledger_path.is_file():
            raise FileNotFoundError(
                f"no specimen twin ledger found for {serial!r} at "
                f"{ctx.relative_path(ledger_path)}"
            )
        ctx.record_input(ledger_path, ArtifactKind.SPECIMEN_TWIN_RECORD)

        raw_event = args.get("record_physical_test")
        if raw_event is not None:
            raw_meas = raw_event.get("measured_stiffness_n_per_mm")
            raw_std = raw_event.get("measurement_std_n_per_mm")
            raw_fix = raw_event.get("fixture_stiffness_n_per_mm")
            raw_cycles = raw_event.get("cycles_to_failure")
            raw_stress = raw_event.get("stress_amplitude_mpa")
            raw_ratio = raw_event.get("load_ratio")
            with ctx.writing_results():
                rec = record_physical_test_event(
                    ledger_path,
                    role=str(raw_event["role"]),
                    measured_stiffness_n_per_mm=(
                        None if raw_meas is None else float(raw_meas)
                    ),
                    measurement_std_n_per_mm=(
                        None if raw_std is None else float(raw_std)
                    ),
                    fixture_stiffness_n_per_mm=(
                        None if raw_fix is None else float(raw_fix)
                    ),
                    cycles_to_failure=(
                        None if raw_cycles is None else float(raw_cycles)
                    ),
                    stress_amplitude_mpa=(
                        None if raw_stress is None else float(raw_stress)
                    ),
                    load_ratio=None if raw_ratio is None else float(raw_ratio),
                    notes=str(raw_event.get("notes", "")),
                )
                ctx.record_artifact(ledger_path)
                ctx.set_receipt(rec.receipt_sha256)
        else:
            rec = load_specimen_twin_record(ledger_path)
            ctx.set_receipt(rec.receipt_sha256)

        return {
            **rec.document(),
            "verified": True,
            "workspace_dir": ctx.relative_path(ws_root),
            "ledger_path": ctx.relative_path(ledger_path),
        }

    reg.register(
        CapabilitySpec(
            name="validate.get_specimen_twin_record",
            domain=CapabilityDomain.INGEST_VALIDATE,
            summary=(
                "Read, verify, or append a physical test event to a specimen "
                "twin ledger."
            ),
            description=(
                "Loads and cryptographically verifies "
                "specimens/<serial_number>/specimen_twin.json. When "
                "record_physical_test is supplied, appends a hash-chained coupon "
                "test event while preserving the single-specimen UNVALIDATED cap "
                "under ASME V&V 10."
            ),
            input_schema={
                "type": "object",
                "required": ["serial_number"],
                "properties": {
                    "serial_number": {"type": "string"},
                    "workspace_dir": {"type": "string", "default": "study_3d"},
                    "record_physical_test": {
                        "type": "object",
                        "required": ["role"],
                        "properties": {
                            "role": {
                                "type": "string",
                                "enum": ["CALIBRATION", "VALIDATION_HOLDOUT"],
                            },
                            "measured_stiffness_n_per_mm": {
                                "type": "number",
                                "exclusiveMinimum": 0.0,
                            },
                            "measurement_std_n_per_mm": {
                                "type": "number",
                                "exclusiveMinimum": 0.0,
                            },
                            "fixture_stiffness_n_per_mm": {
                                "type": "number",
                                "exclusiveMinimum": 0.0,
                            },
                            "cycles_to_failure": {
                                "type": "number",
                                "exclusiveMinimum": 0.0,
                            },
                            "stress_amplitude_mpa": {
                                "type": "number",
                                "exclusiveMinimum": 0.0,
                            },
                            "load_ratio": {
                                "type": "number",
                                "minimum": -1.0,
                                "exclusiveMaximum": 1.0,
                            },
                            "notes": {"type": "string"},
                        },
                        "additionalProperties": False,
                    },
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("validate", "as-built", "specimen-twin", "ledger", "physical-test"),
            epistemic_scope=_SPECIMEN_TWIN_SCOPE,
        ),
        _get_specimen_twin,
    )

    def _run_benchmark(
        ctx: HarnessContext, args: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        from piginot.benchmarks.as_built_benchmark import (
            AS_BUILT_BENCHMARK_FILENAME,
            run_builtin_as_built_benchmark,
        )

        out_dir_str = _normalize_benchmark_output_dir(args.get("output_dir"))
        out_dir = ctx.resolve_path(out_dir_str)
        out_path = ctx.resolve_path(out_dir / Path(AS_BUILT_BENCHMARK_FILENAME).name)

        ctx.consume_fem_solves(2)
        report = run_builtin_as_built_benchmark(
            n_specimens=int(args.get("n_specimens", 8)),
            homogenization_law=cast(
                "HomogenizationLaw",
                str(args.get("homogenization_law", "mori_tanaka")),
            ),
            fixture_stiffness_n_per_mm=float(
                args.get("fixture_stiffness_n_per_mm", 2500.0)
            ),
            seed=int(args.get("seed", 0)),
        )
        with ctx.writing_results():
            _write_json_atomic(out_path, report.document())
            ctx.record_artifact(out_path)
            ctx.set_receipt(report.receipt_sha256)
        return {
            **report.document(),
            "report_path": ctx.relative_path(out_path),
        }

    reg.register(
        CapabilitySpec(
            name="governance.run_as_built_benchmark",
            domain=CapabilityDomain.GOVERNANCE,
            summary=(
                "Run the built-in synthetic cantilever CT stiffness and "
                "fatigue-criticality ranking benchmark."
            ),
            description=(
                "Runs a synthetic cantilever CT cohort evaluating whole-specimen "
                "stiffness with calibration-only series fixture-compliance "
                "separation and threshold uncertainty propagation, alongside "
                "matched-group relative Murakami criticality ranking compared "
                "against bulk porosity. Remains strictly UNVALIDATED under "
                "ASME V&V 10 and never claims absolute fatigue life."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "output_dir": {"type": "string", "default": "benchmarks"},
                    "n_specimens": {
                        "type": "integer",
                        "minimum": 6,
                        "maximum": 24,
                        "default": 8,
                    },
                    "homogenization_law": {
                        "type": "string",
                        "enum": ["mori_tanaka", "gibson_ashby", "linear_void"],
                        "default": "mori_tanaka",
                    },
                    "fixture_stiffness_n_per_mm": {
                        "type": "number",
                        "exclusiveMinimum": 0.0,
                        "default": 2500.0,
                    },
                    "seed": {"type": "integer", "minimum": 0, "default": 0},
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.SOLVER_ORACLE,
            default_fem_solves=2,
            fem_solve_estimate=lambda _ctx, _args: 2,
            tags=(
                "governance",
                "benchmark",
                "as-built",
                "stiffness",
                "murakami",
                "specimen-twin",
            ),
            epistemic_scope=_AS_BUILT_BENCHMARK_SCOPE,
        ),
        _run_benchmark,
    )


__all__ = ("register_capabilities",)
