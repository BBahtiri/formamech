"""Study 8 — As-Built Whole-Specimen Stiffness & Fatigue-Ranking Benchmark CLI.

Supports three modes:

1. ``--mode synthetic`` (default): runs the fast built-in synthetic cantilever CT
   stiffness & relative fatigue-criticality ranking benchmark (remains strictly
   ``UNVALIDATED`` under ASME V&V 10 and never claims absolute fatigue life).
2. ``--mode hannover``: loads a ``formamech.as-built-stiffness-manifest-v1`` JSON
   manifest, evaluates each specimen's CT/surface scan through registration, pore
   extraction, immersed stiffness FEM, and Murakami criticality ranking, then runs
   Track 1 stiffness validation with calibration-only fixture separation.
3. ``--mode fatigue-316l``: loads a ``formamech.as-built-fatigue-manifest-v1`` JSON
   manifest, evaluates each specimen through the full as-built pipeline, then runs
   Track 2 matched-group relative criticality ranking against bulk porosity.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np

from piginot.as_built.mechanics import (
    FixtureComplianceSpec,
    HomogenizationConfig,
    HomogenizationLaw,
    evaluate_as_built_stiffness,
    rank_fatigue_critical_locations,
)
from piginot.as_built.metrology import (
    AsBuiltError,
    extract_internal_pores,
    load_inspection_scan,
    register_scan_to_nominal,
)
from piginot.benchmarks.as_built_benchmark import (
    FATIGUE_MANIFEST_SCHEMA,
    STIFFNESS_MANIFEST_SCHEMA,
    FatigueRankingSpecimenCase,
    StiffnessSpecimenCase,
    evaluate_fatigue_ranking_validation,
    evaluate_stiffness_validation,
    run_builtin_as_built_benchmark,
    verify_as_built_benchmark_report,
)
from piginot.contracts import Unit
from piginot.contracts.canonical import strict_json_loads
from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace

_VALID_LAWS: tuple[HomogenizationLaw, ...] = (
    "mori_tanaka",
    "gibson_ashby",
    "linear_void",
)
_VALID_MODALITIES: frozenset[str] = frozenset(
    {"auto", "ct_volume", "stl_surface", "point_cloud"}
)


def _write_json_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _resolve_manifest_path(base_dir: Path, raw: object, field_name: str) -> Path:
    if not isinstance(raw, str) or not raw.strip():
        raise AsBuiltError(f"{field_name} must be a non-empty path string")
    candidate = Path(raw)
    return candidate if candidate.is_absolute() else (base_dir / candidate).resolve()


def _require_bool(raw: object, field_name: str) -> bool:
    if not isinstance(raw, bool):
        raise AsBuiltError(
            f"{field_name} must be a JSON boolean (true/false), got {raw!r}"
        )
    return raw


def _require_strict_int(raw: object, field_name: str) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise AsBuiltError(f"{field_name} must be a JSON integer, got {raw!r}")
    return raw


def _require_finite_float(raw: object, field_name: str) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise AsBuiltError(f"{field_name} must be a finite JSON number, got {raw!r}")
    try:
        val = float(raw)
    except OverflowError as exc:
        raise AsBuiltError(
            f"{field_name} must be a finite JSON number, got {raw!r}"
        ) from exc
    if not math.isfinite(val):
        raise AsBuiltError(f"{field_name} must be a finite JSON number, got {raw!r}")
    return val


def _require_key(mapping: Mapping[str, Any], key: str, context: str) -> Any:
    if key not in mapping:
        raise AsBuiltError(f"Missing required field {context}.{key}")
    return mapping[key]


def _load_manifest(manifest_path: Path, expected_schema: str) -> dict[str, Any]:
    if not manifest_path.is_file():
        raise AsBuiltError(f"Manifest file does not exist: {manifest_path}")
    parsed = strict_json_loads(manifest_path.read_bytes())
    if not isinstance(parsed, dict):
        raise AsBuiltError("Manifest JSON root must be an object")
    if parsed.get("schema") != expected_schema:
        raise AsBuiltError(
            f"Manifest schema must be {expected_schema!r}, got {parsed.get('schema')!r}"
        )
    return parsed


def _parse_fixture_spec(raw: object) -> FixtureComplianceSpec | None:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise AsBuiltError("fixture_spec must be a JSON object or null")
    src = raw.get("source", "stated")
    if src not in ("stated", "calibrated_from_training_specimens"):
        raise AsBuiltError(f"Unsupported fixture_spec.source: {src!r}")
    k_fix = _require_finite_float(
        _require_key(raw, "fixture_stiffness_n_per_mm", "fixture_spec"),
        "fixture_spec.fixture_stiffness_n_per_mm",
    )
    k_std = _require_finite_float(
        raw.get("fixture_stiffness_std_n_per_mm", 0.0),
        "fixture_spec.fixture_stiffness_std_n_per_mm",
    )
    return FixtureComplianceSpec(
        fixture_stiffness_n_per_mm=k_fix,
        fixture_stiffness_std_n_per_mm=k_std,
        source=src,
    )


def _evaluate_specimen_entry(
    entry: Mapping[str, Any],
    *,
    base_dir: Path,
    default_e_mpa: float,
    default_nu: float,
    default_density: float,
    default_law: HomogenizationLaw,
) -> dict[str, Any]:
    serial = str(_require_key(entry, "serial_number", "specimen"))
    ws_dir = _resolve_manifest_path(
        base_dir, entry.get("workspace_dir"), f"{serial}.workspace_dir"
    )
    scan_path = _resolve_manifest_path(
        base_dir, entry.get("scan_path"), f"{serial}.scan_path"
    )
    meta_raw = entry.get("metadata_path")
    metadata_path = (
        None
        if meta_raw is None
        else _resolve_manifest_path(base_dir, meta_raw, f"{serial}.metadata_path")
    )

    modality_raw = str(entry.get("modality", "auto"))
    if modality_raw not in _VALID_MODALITIES:
        raise AsBuiltError(f"{serial}.modality {modality_raw!r} is unsupported")
    modality = cast(
        Literal["auto", "ct_volume", "stl_surface", "point_cloud"], modality_raw
    )
    unit = Unit(str(entry.get("unit", "mm")))

    workspace = Workbench3DWorkspace(ws_dir)
    mesh = workspace.load_mesh()
    if mesh is None:
        raise AsBuiltError(f"Workspace {ws_dir} has no persisted nominal mesh")
    dirichlet_bcs, load_cases = workspace.boundary_conditions()

    e_mpa = float(entry.get("youngs_modulus_mpa", default_e_mpa))
    nu = float(entry.get("poisson_ratio", default_nu))
    density = float(entry.get("density_g_per_cm3", default_density))
    law_raw = str(entry.get("homogenization_law", default_law))
    if law_raw not in _VALID_LAWS:
        raise AsBuiltError(f"{serial}.homogenization_law {law_raw!r} is unsupported")
    law: HomogenizationLaw = law_raw

    init_rot_raw = entry.get("initial_rotation")
    init_trans_raw = entry.get("initial_translation_mm")
    init_rot = (
        None if init_rot_raw is None else np.asarray(init_rot_raw, dtype=np.float64)
    )
    init_trans = (
        None if init_trans_raw is None else np.asarray(init_trans_raw, dtype=np.float64)
    )
    threshold_raw = entry.get("threshold")
    threshold = None if threshold_raw is None else float(threshold_raw)
    threshold_delta_raw = entry.get("threshold_delta")
    threshold_delta = (
        None if threshold_delta_raw is None else float(threshold_delta_raw)
    )
    thresholds_raw = entry.get("thresholds")
    thresholds: tuple[float, float, float] | None = None
    if thresholds_raw is not None:
        if not isinstance(thresholds_raw, list) or len(thresholds_raw) != 3:
            raise AsBuiltError(f"{serial}.thresholds must be a 3-element JSON list")
        thresholds = (
            _require_finite_float(thresholds_raw[0], f"{serial}.thresholds[0]"),
            _require_finite_float(thresholds_raw[1], f"{serial}.thresholds[1]"),
            _require_finite_float(thresholds_raw[2], f"{serial}.thresholds[2]"),
        )
    principal_axis = entry.get("principal_load_axis")

    scan = load_inspection_scan(
        scan_path,
        modality=modality,
        metadata_path=metadata_path,
        unit=unit,
    )
    registration = register_scan_to_nominal(
        mesh,
        scan,
        threshold=threshold,
        initial_rotation=init_rot,
        initial_translation_mm=init_trans,
    )
    pores = extract_internal_pores(
        mesh,
        scan,
        registration,
        threshold=threshold,
        threshold_delta=threshold_delta,
        thresholds=thresholds,
        principal_load_axis=principal_axis,
    )
    if pores.status == "REFUSED":
        raise AsBuiltError(
            f"{serial}: internal pore analysis was refused "
            f"({'; '.join(pores.warnings) or 'unknown reason'})"
        )
    if pores.internal_porosity_fraction is None:
        raise AsBuiltError(
            f"{serial}: internal porosity is not observable (status={pores.status}); "
            "Study 8 micro-CT manifest modes require a volumetric CT scan"
        )
    stiffness, sigma_nom = evaluate_as_built_stiffness(
        mesh,
        scan,
        registration,
        pores,
        youngs_modulus_mpa=e_mpa,
        poisson_ratio=nu,
        density_g_per_cm3=density,
        dirichlet_bcs=dirichlet_bcs,
        load_cases=load_cases,
        config=HomogenizationConfig(law=law),
        threshold=threshold,
        threshold_delta=threshold_delta,
        thresholds=thresholds,
    )
    fatigue = rank_fatigue_critical_locations(mesh, registration, pores, sigma_nom)
    return {
        "serial_number": serial,
        "geometry_id": mesh.mesh_id,
        "scan_source_sha256": scan.source_sha256,
        "registration_status": registration.status,
        "pore_status": pores.status,
        "internal_porosity_fraction": float(pores.internal_porosity_fraction),
        "stiffness": stiffness.document(),
        "fatigue_criticality": fatigue.document(),
    }


def _run_synthetic(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    report = run_builtin_as_built_benchmark(
        n_specimens=int(args.n_specimens),
        homogenization_law=cast(HomogenizationLaw, args.homogenization_law),
        fixture_stiffness_n_per_mm=float(args.fixture_stiffness_n_per_mm),
        seed=int(args.seed),
    )
    doc = report.document()
    ok, errors = verify_as_built_benchmark_report(doc)
    if not ok:
        raise RuntimeError(f"synthetic benchmark receipt invalid: {errors}")
    return {
        "mode": "synthetic",
        "elapsed_s": round(time.perf_counter() - t0, 4),
        "verified": ok,
        "report": doc,
    }


def _run_hannover(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    manifest_path = cast(Path, args.manifest).resolve()
    manifest = _load_manifest(manifest_path, STIFFNESS_MANIFEST_SCHEMA)
    base_dir = manifest_path.parent
    dataset_name = str(_require_key(manifest, "dataset_name", "manifest"))
    is_synthetic_only = _require_bool(
        manifest.get("is_synthetic_only", True), "is_synthetic_only"
    )
    default_e = _require_finite_float(
        _require_key(manifest, "youngs_modulus_mpa", "manifest"),
        "manifest.youngs_modulus_mpa",
    )
    default_nu = _require_finite_float(
        _require_key(manifest, "poisson_ratio", "manifest"),
        "manifest.poisson_ratio",
    )
    default_density = _require_finite_float(
        _require_key(manifest, "density_g_per_cm3", "manifest"),
        "manifest.density_g_per_cm3",
    )
    default_law_raw = str(manifest.get("homogenization_law", args.homogenization_law))
    if default_law_raw not in _VALID_LAWS:
        raise AsBuiltError(f"Unsupported homogenization_law: {default_law_raw!r}")
    default_law: HomogenizationLaw = default_law_raw
    coverage_k = _require_finite_float(
        manifest.get("coverage_factor_k", 2.0), "manifest.coverage_factor_k"
    )
    fixture_spec = _parse_fixture_spec(manifest.get("fixture_spec"))

    specimens = manifest.get("specimens")
    if not isinstance(specimens, list) or not specimens:
        raise AsBuiltError("Manifest 'specimens' must be a non-empty list")

    cases: list[StiffnessSpecimenCase] = []
    evaluations: list[dict[str, Any]] = []
    for entry in specimens:
        if not isinstance(entry, Mapping):
            raise AsBuiltError("Each specimen entry must be a JSON object")
        ev = _evaluate_specimen_entry(
            entry,
            base_dir=base_dir,
            default_e_mpa=default_e,
            default_nu=default_nu,
            default_density=default_density,
            default_law=default_law,
        )
        stiff_doc = ev["stiffness"]
        band = stiff_doc["threshold_stiffness_band_n_per_mm"]
        raw_meta = entry.get("metadata", {})
        if not isinstance(raw_meta, Mapping):
            raise AsBuiltError(f"{ev['serial_number']}.metadata must be an object")
        cases.append(
            StiffnessSpecimenCase(
                serial_number=ev["serial_number"],
                role=str(_require_key(entry, "role", ev["serial_number"])),
                nominal_stiffness_n_per_mm=float(
                    stiff_doc["nominal_stiffness_n_per_mm"]
                ),
                as_built_stiffness_n_per_mm=float(
                    stiff_doc["as_built_stiffness_n_per_mm"]
                ),
                threshold_stiffness_band_n_per_mm=(float(band[0]), float(band[1])),
                measured_stiffness_n_per_mm=_require_finite_float(
                    _require_key(
                        entry, "measured_stiffness_n_per_mm", ev["serial_number"]
                    ),
                    f"{ev['serial_number']}.measured_stiffness_n_per_mm",
                ),
                measurement_std_n_per_mm=_require_finite_float(
                    _require_key(
                        entry, "measurement_std_n_per_mm", ev["serial_number"]
                    ),
                    f"{ev['serial_number']}.measurement_std_n_per_mm",
                ),
                u_num_n_per_mm=_require_finite_float(
                    entry.get("u_num_n_per_mm", 0.0),
                    f"{ev['serial_number']}.u_num_n_per_mm",
                ),
                porosity_fraction=ev["internal_porosity_fraction"],
                metadata={str(k): str(v) for k, v in raw_meta.items()},
            )
        )
        evaluations.append(ev)

    validation = evaluate_stiffness_validation(
        cases,
        dataset_name=dataset_name,
        is_synthetic_only=is_synthetic_only,
        fixture_spec=fixture_spec,
        coverage_factor_k=coverage_k,
    )
    return {
        "mode": "hannover",
        "elapsed_s": round(time.perf_counter() - t0, 4),
        "manifest_path": str(manifest_path),
        "stiffness_validation": validation.document(),
        "specimen_evaluations": evaluations,
    }


def _run_fatigue_316l(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    manifest_path = cast(Path, args.manifest).resolve()
    manifest = _load_manifest(manifest_path, FATIGUE_MANIFEST_SCHEMA)
    base_dir = manifest_path.parent
    dataset_name = str(_require_key(manifest, "dataset_name", "manifest"))
    is_synthetic_only = _require_bool(
        manifest.get("is_synthetic_only", True), "is_synthetic_only"
    )
    default_e = _require_finite_float(
        _require_key(manifest, "youngs_modulus_mpa", "manifest"),
        "manifest.youngs_modulus_mpa",
    )
    default_nu = _require_finite_float(
        _require_key(manifest, "poisson_ratio", "manifest"),
        "manifest.poisson_ratio",
    )
    default_density = _require_finite_float(
        _require_key(manifest, "density_g_per_cm3", "manifest"),
        "manifest.density_g_per_cm3",
    )
    default_law_raw = str(manifest.get("homogenization_law", args.homogenization_law))
    if default_law_raw not in _VALID_LAWS:
        raise AsBuiltError(f"Unsupported homogenization_law: {default_law_raw!r}")
    default_law: HomogenizationLaw = default_law_raw
    top_k_worst = _require_strict_int(
        manifest.get("top_k_worst", 2), "manifest.top_k_worst"
    )

    specimens = manifest.get("specimens")
    if not isinstance(specimens, list) or not specimens:
        raise AsBuiltError("Manifest 'specimens' must be a non-empty list")

    cases: list[FatigueRankingSpecimenCase] = []
    evaluations: list[dict[str, Any]] = []
    for entry in specimens:
        if not isinstance(entry, Mapping):
            raise AsBuiltError("Each specimen entry must be a JSON object")
        ev = _evaluate_specimen_entry(
            entry,
            base_dir=base_dir,
            default_e_mpa=default_e,
            default_nu=default_nu,
            default_density=default_density,
            default_law=default_law,
        )
        fat_doc = ev["fatigue_criticality"]
        cases.append(
            FatigueRankingSpecimenCase(
                serial_number=ev["serial_number"],
                condition_group=str(
                    _require_key(entry, "condition_group", ev["serial_number"])
                ),
                criticality_index_mpa_sqrt_m=float(
                    fat_doc["specimen_criticality_index_mpa_sqrt_m"]
                ),
                bulk_porosity_fraction=ev["internal_porosity_fraction"],
                observed_cycles_to_failure=_require_finite_float(
                    _require_key(
                        entry, "observed_cycles_to_failure", ev["serial_number"]
                    ),
                    f"{ev['serial_number']}.observed_cycles_to_failure",
                ),
                runout=_require_bool(
                    entry.get("runout", False), f"{ev['serial_number']}.runout"
                ),
            )
        )
        evaluations.append(ev)

    validation = evaluate_fatigue_ranking_validation(
        cases,
        dataset_name=dataset_name,
        is_synthetic_only=is_synthetic_only,
        top_k_worst=top_k_worst,
    )
    return {
        "mode": "fatigue-316l",
        "elapsed_s": round(time.perf_counter() - t0, 4),
        "manifest_path": str(manifest_path),
        "fatigue_ranking_validation": validation.document(),
        "specimen_evaluations": evaluations,
    }


def _validate_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    if args.mode in ("hannover", "fatigue-316l") and args.manifest is None:
        parser.error(f"--manifest is required for --mode {args.mode}")
    n_spec = int(args.n_specimens)
    if not (6 <= n_spec <= 24):
        parser.error("--n-specimens must satisfy 6 <= n <= 24")
    k_fix = float(args.fixture_stiffness_n_per_mm)
    if not (math.isfinite(k_fix) and k_fix > 0.0):
        parser.error("--fixture-stiffness-n-per-mm must be finite and > 0")
    if int(args.seed) < 0:
        parser.error("--seed must be non-negative")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument(
        "--mode",
        choices=("synthetic", "hannover", "fatigue-316l"),
        default="synthetic",
    )
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--n-specimens", type=int, default=8)
    parser.add_argument(
        "--homogenization-law",
        choices=_VALID_LAWS,
        default="mori_tanaka",
    )
    parser.add_argument("--fixture-stiffness-n-per-mm", type=float, default=2500.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    _validate_args(args, parser)
    if args.mode == "synthetic":
        payload = _run_synthetic(args)
    elif args.mode == "hannover":
        payload = _run_hannover(args)
    else:
        payload = _run_fatigue_316l(args)

    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output is not None:
        _write_json_atomic(args.output, text)

    if args.mode == "synthetic":
        summary: dict[str, Any] = {
            "mode": payload["mode"],
            "elapsed_s": payload["elapsed_s"],
            "verified": payload["verified"],
            "receipt_sha256": payload["report"]["receipt_sha256"],
            "stiffness_validation": {
                "experimental_validation_tier": payload["report"][
                    "stiffness_validation"
                ]["experimental_validation_tier"],
                "passed_vv10": payload["report"]["stiffness_validation"]["passed_vv10"],
                "nominal_median_rel_error_pct": payload["report"][
                    "stiffness_validation"
                ]["nominal_median_rel_error_pct"],
                "as_built_raw_median_rel_error_pct": payload["report"][
                    "stiffness_validation"
                ]["as_built_raw_median_rel_error_pct"],
                "as_built_fixture_corrected_median_rel_error_pct": payload["report"][
                    "stiffness_validation"
                ]["as_built_fixture_corrected_median_rel_error_pct"],
                "threshold_band_coverage_rate": payload["report"][
                    "stiffness_validation"
                ]["threshold_band_coverage_rate"],
            },
            "fatigue_ranking_validation": {
                "absolute_fatigue_life_claimed": payload["report"][
                    "fatigue_ranking_validation"
                ]["absolute_fatigue_life_claimed"],
                "cycles_to_failure_predicted": payload["report"][
                    "fatigue_ranking_validation"
                ]["cycles_to_failure_predicted"],
                "mean_spearman_alignment": payload["report"][
                    "fatigue_ranking_validation"
                ]["mean_spearman_alignment"],
                "bulk_porosity_mean_spearman_alignment": payload["report"][
                    "fatigue_ranking_validation"
                ]["bulk_porosity_mean_spearman_alignment"],
            },
        }
    elif args.mode == "hannover":
        summary = {
            "mode": payload["mode"],
            "elapsed_s": payload["elapsed_s"],
            "experimental_validation_tier": payload["stiffness_validation"][
                "experimental_validation_tier"
            ],
            "passed_vv10": payload["stiffness_validation"]["passed_vv10"],
            "calibration_sha256": payload["stiffness_validation"]["calibration_sha256"],
        }
    else:
        summary = {
            "mode": payload["mode"],
            "elapsed_s": payload["elapsed_s"],
            "absolute_fatigue_life_claimed": payload["fatigue_ranking_validation"][
                "absolute_fatigue_life_claimed"
            ],
            "cycles_to_failure_predicted": payload["fatigue_ranking_validation"][
                "cycles_to_failure_predicted"
            ],
            "mean_spearman_alignment": payload["fatigue_ranking_validation"][
                "mean_spearman_alignment"
            ],
            "bulk_porosity_mean_spearman_alignment": payload[
                "fatigue_ranking_validation"
            ]["bulk_porosity_mean_spearman_alignment"],
        }
    print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
