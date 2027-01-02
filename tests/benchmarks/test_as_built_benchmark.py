"""Tests for FormaMech v0.9 as-built stiffness & fatigue-ranking benchmarks and Study 8."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from piginot.as_built.mechanics import FixtureComplianceSpec
from piginot.as_built.metrology import AsBuiltError
from piginot.benchmarks.as_built_benchmark import (
    AS_BUILT_BENCHMARK_SCHEMA,
    FATIGUE_MANIFEST_SCHEMA,
    STIFFNESS_MANIFEST_SCHEMA,
    FatigueRankingSpecimenCase,
    StiffnessSpecimenCase,
    evaluate_fatigue_ranking_validation,
    evaluate_stiffness_validation,
    run_builtin_as_built_benchmark,
    verify_as_built_benchmark_report,
)
from piginot.geometry.mesh3d import make_brick_tet4_mesh
from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace
from piginot.validation.contracts import CouponRole, ExperimentalValidationTier

_HEX64_RE = re.compile(r"^[0-9a-f]{64}\Z")
_STUDY8_SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "scripts"
    / "studies_3d"
    / "study8_as_built_specimens.py"
)


def _write_synthetic_ct_npz(
    path: Path,
    *,
    lx: float = 40.0,
    ly: float = 12.0,
    lz: float = 12.0,
    pore_center: tuple[float, float, float] | None = None,
    pore_radius: float = 0.0,
) -> None:
    """Write a coarse smooth-intensity CT volume matching a brick nominal mesh."""
    origin = np.array([-2.0, -2.0, -2.0], dtype=np.float64)
    voxel_size = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    shape = (44, 16, 16)
    xs = origin[0] + (np.arange(shape[0], dtype=np.float64) + 0.5) * voxel_size[0]
    ys = origin[1] + (np.arange(shape[1], dtype=np.float64) + 0.5) * voxel_size[1]
    zs = origin[2] + (np.arange(shape[2], dtype=np.float64) + 0.5) * voxel_size[2]
    grid_x, grid_y, grid_z = np.meshgrid(xs, ys, zs, indexing="ij")

    d_box = np.maximum.reduce(
        [
            -grid_x,
            grid_x - lx,
            -grid_y,
            grid_y - ly,
            -grid_z,
            grid_z - lz,
        ]
    )
    if pore_center is not None and pore_radius > 0.0:
        cx, cy, cz = pore_center
        d_pore = pore_radius - np.sqrt(
            (grid_x - cx) ** 2 + (grid_y - cy) ** 2 + (grid_z - cz) ** 2
        )
        sdf = np.maximum(d_box, d_pore)
    else:
        sdf = d_box

    volume = np.clip(0.5 - sdf * 0.7, 0.15, 0.85)
    np.savez_compressed(
        path,
        volume=volume.astype(np.float32),
        voxel_size_mm=voxel_size,
        origin_mm=origin,
        threshold=np.float64(0.5),
    )


def _setup_cantilever_workspace(ws_dir: Path) -> None:
    """Create a minimal Workbench3DWorkspace for a cantilever bending bar."""
    mesh = make_brick_tet4_mesh(40.0, 12.0, 12.0, nx=6, ny=2, nz=2)
    ws = Workbench3DWorkspace(ws_dir)
    ws.import_canonical_mesh(
        mesh, source="study8_test_cantilever", fixed_tags=("x_min",)
    )
    state = ws.load_state()
    assert state is not None
    ack = ws.apply_face_event(
        {
            "event_id": "evt-tip-bending-1",
            "geometry_id": state["geometry_id"],
            "draft_revision": state["draft_revision"],
            "face_tag": "x_max",
            "assignment": {
                "face_tag": "x_max",
                "name": "tip_bending",
                "kind": "traction",
                "components": [],
                "values_mm": [],
                "traction_mpa": [0.0, 0.0, -10.0],
                "pin": False,
            },
        }
    )
    assert ack["status"] == "accepted", ack


def test_builtin_as_built_benchmark_runs_fast_beats_baselines_and_stays_unvalidated() -> (
    None
):
    t0 = time.perf_counter()
    report = run_builtin_as_built_benchmark(
        n_specimens=8,
        homogenization_law="mori_tanaka",
        fixture_stiffness_n_per_mm=2500.0,
        seed=0,
    )
    elapsed = time.perf_counter() - t0

    assert elapsed < 30.0, f"builtin benchmark too slow: {elapsed:.2f}s"
    assert report.schema == AS_BUILT_BENCHMARK_SCHEMA
    assert report.n_specimens == 8
    assert report.homogenization_law == "mori_tanaka"
    assert _HEX64_RE.fullmatch(report.receipt_sha256)
    assert _HEX64_RE.fullmatch(report.stiffness_validation.calibration_sha256)

    stiff = report.stiffness_validation
    assert stiff.is_synthetic_only is True
    assert stiff.experimental_validation_tier is ExperimentalValidationTier.UNVALIDATED
    assert stiff.passed_vv10 is False
    assert stiff.fixture_spec is not None
    assert stiff.fixture_spec.source == "calibrated_from_training_specimens"
    assert len(stiff.calibration_specimen_ids) >= 2
    assert len(stiff.holdout_specimen_ids) >= 4
    assert stiff.as_built_fixture_corrected_median_rel_error_pct < (
        stiff.as_built_raw_median_rel_error_pct
    )
    assert stiff.as_built_fixture_corrected_median_rel_error_pct < (
        stiff.nominal_median_rel_error_pct
    )
    assert stiff.threshold_band_coverage_rate >= 0.75

    fat = report.fatigue_ranking_validation
    assert fat.is_synthetic_only is True
    assert fat.absolute_fatigue_life_claimed is False
    assert fat.cycles_to_failure_predicted is None
    assert len(fat.group_metrics) == 1
    assert fat.mean_spearman_alignment > fat.bulk_porosity_mean_spearman_alignment
    assert fat.mean_kendall_alignment > fat.bulk_porosity_mean_kendall_alignment
    assert fat.mean_c_index > fat.bulk_porosity_mean_c_index
    assert fat.mean_top_k_worst_recall >= fat.bulk_porosity_mean_top_k_worst_recall

    assert report.claim["numerical_only"] is True
    assert report.claim["is_synthetic_only"] is True
    assert report.claim["experimental_validation_tier"] == "UNVALIDATED"
    assert report.claim["absolute_fatigue_life_claimed"] is False

    doc = report.document()
    ok, errors = verify_as_built_benchmark_report(doc)
    assert ok, f"report failed verification: {errors}"

    # Mutating document() must never leak back into the frozen report object.
    doc["claim"]["experimental_validation_tier"] = "HOLDOUT_EXPERIMENTALLY_VALIDATED"
    doc["stiffness_validation"]["holdout_specimen_summaries"][0]["serial_number"] = (
        "TAMPERED"
    )
    doc["fatigue_ranking_validation"]["group_metrics"][0]["condition_group"] = "HACK"
    assert report.claim["experimental_validation_tier"] == "UNVALIDATED"
    assert (
        report.stiffness_validation.holdout_specimen_summaries[0]["serial_number"]
        != "TAMPERED"
    )
    assert report.fatigue_ranking_validation.group_metrics[0].condition_group != "HACK"

    with pytest.raises(AsBuiltError):
        run_builtin_as_built_benchmark(n_specimens=4)
    with pytest.raises(AsBuiltError):
        run_builtin_as_built_benchmark(fixture_stiffness_n_per_mm=0.0)


def test_stiffness_validation_anti_leakage_and_vv10_promotion() -> None:
    k_fix = 2500.0

    def _series(k_spec: float) -> float:
        return 1.0 / (1.0 / k_spec + 1.0 / k_fix)

    cal_cases = [
        StiffnessSpecimenCase(
            serial_number="CAL-01",
            role=CouponRole.CALIBRATION,
            nominal_stiffness_n_per_mm=1800.0,
            as_built_stiffness_n_per_mm=1500.0,
            threshold_stiffness_band_n_per_mm=(1470.0, 1530.0),
            measured_stiffness_n_per_mm=_series(1502.0),
            measurement_std_n_per_mm=8.0,
            u_num_n_per_mm=5.0,
            porosity_fraction=0.04,
            metadata={"batch": "A"},
        ),
        StiffnessSpecimenCase(
            serial_number="CAL-02",
            role="CALIBRATION",
            nominal_stiffness_n_per_mm=1800.0,
            as_built_stiffness_n_per_mm=1600.0,
            threshold_stiffness_band_n_per_mm=(1570.0, 1630.0),
            measured_stiffness_n_per_mm=_series(1598.0),
            measurement_std_n_per_mm=8.0,
            u_num_n_per_mm=5.0,
            porosity_fraction=0.02,
        ),
    ]
    holdout_cases = [
        StiffnessSpecimenCase(
            serial_number="HLD-01",
            role=CouponRole.VALIDATION_HOLDOUT,
            nominal_stiffness_n_per_mm=1800.0,
            as_built_stiffness_n_per_mm=1420.0,
            threshold_stiffness_band_n_per_mm=(1390.0, 1450.0),
            measured_stiffness_n_per_mm=_series(1425.0),
            measurement_std_n_per_mm=10.0,
            u_num_n_per_mm=5.0,
            porosity_fraction=0.06,
        ),
        StiffnessSpecimenCase(
            serial_number="HLD-02",
            role="VALIDATION_HOLDOUT",
            nominal_stiffness_n_per_mm=1800.0,
            as_built_stiffness_n_per_mm=1550.0,
            threshold_stiffness_band_n_per_mm=(1520.0, 1580.0),
            measured_stiffness_n_per_mm=_series(1545.0),
            measurement_std_n_per_mm=10.0,
            u_num_n_per_mm=5.0,
            porosity_fraction=0.03,
        ),
    ]

    # Deep copy check on StiffnessSpecimenCase.document()
    c_doc = cal_cases[0].document()
    c_doc["metadata"]["batch"] = "MUTATED"
    assert cal_cases[0].metadata["batch"] == "A"

    # Synthetic must stay UNVALIDATED even when max_validation_ratio <= 1.0.
    syn = evaluate_stiffness_validation(
        [*cal_cases, *holdout_cases],
        dataset_name="syn-check",
        is_synthetic_only=True,
    )
    assert syn.max_validation_ratio <= 1.0
    assert syn.passed_vv10 is False
    assert syn.experimental_validation_tier is ExperimentalValidationTier.UNVALIDATED

    # Non-synthetic with calibration + 2 holdouts and r_i <= 1.0 promotes.
    real_ok = evaluate_stiffness_validation(
        [*cal_cases, *holdout_cases],
        dataset_name="real-ok",
        is_synthetic_only=False,
    )
    assert real_ok.max_validation_ratio <= 1.0
    assert real_ok.passed_vv10 is True
    assert (
        real_ok.experimental_validation_tier
        is ExperimentalValidationTier.HOLDOUT_EXPERIMENTALLY_VALIDATED
    )

    # Non-synthetic with stated fixture compliance + 2 holdouts also promotes.
    stated_fix = FixtureComplianceSpec(
        fixture_stiffness_n_per_mm=k_fix,
        fixture_stiffness_std_n_per_mm=30.0,
        source="stated",
    )
    stated_ok = evaluate_stiffness_validation(
        holdout_cases,
        dataset_name="stated-ok",
        is_synthetic_only=False,
        fixture_spec=stated_fix,
    )
    assert stated_ok.passed_vv10 is True
    assert (
        stated_ok.experimental_validation_tier
        is ExperimentalValidationTier.HOLDOUT_EXPERIMENTALLY_VALIDATED
    )

    # Calibrated fixture without calibration specimens must NOT promote.
    cal_fix_no_cal = FixtureComplianceSpec(
        fixture_stiffness_n_per_mm=k_fix,
        fixture_stiffness_std_n_per_mm=30.0,
        source="calibrated_from_training_specimens",
    )
    no_promote_cal = evaluate_stiffness_validation(
        holdout_cases,
        dataset_name="cal-fix-no-cal",
        is_synthetic_only=False,
        fixture_spec=cal_fix_no_cal,
    )
    assert no_promote_cal.passed_vv10 is False
    assert (
        no_promote_cal.experimental_validation_tier
        is ExperimentalValidationTier.UNVALIDATED
    )

    # Single holdout specimen cannot promote (stays COUPON_CALIBRATED).
    one_holdout = evaluate_stiffness_validation(
        [*cal_cases, holdout_cases[0]],
        dataset_name="one-holdout",
        is_synthetic_only=False,
    )
    assert one_holdout.passed_vv10 is False
    assert (
        one_holdout.experimental_validation_tier
        is ExperimentalValidationTier.COUPON_CALIBRATED
    )

    # Failing validation ratio stays COUPON_CALIBRATED.
    bad_holdout = [
        holdout_cases[0],
        StiffnessSpecimenCase(
            serial_number="HLD-BAD",
            role=CouponRole.VALIDATION_HOLDOUT,
            nominal_stiffness_n_per_mm=1800.0,
            as_built_stiffness_n_per_mm=1550.0,
            threshold_stiffness_band_n_per_mm=(1549.0, 1551.0),
            measured_stiffness_n_per_mm=_series(1100.0),
            measurement_std_n_per_mm=2.0,
            u_num_n_per_mm=1.0,
        ),
    ]
    failed_vv10 = evaluate_stiffness_validation(
        [*cal_cases, *bad_holdout],
        dataset_name="failed-vv10",
        is_synthetic_only=False,
    )
    assert failed_vv10.max_validation_ratio > 1.0
    assert failed_vv10.passed_vv10 is False
    assert (
        failed_vv10.experimental_validation_tier
        is ExperimentalValidationTier.COUPON_CALIBRATED
    )

    # Duplicate serial number within same role or across roles fails closed.
    with pytest.raises(AsBuiltError):
        evaluate_stiffness_validation(
            [cal_cases[0], cal_cases[0], *holdout_cases],
            dataset_name="dup-cal",
            is_synthetic_only=False,
        )
    renamed_cross = StiffnessSpecimenCase(
        serial_number="CAL-01",
        role=CouponRole.VALIDATION_HOLDOUT,
        nominal_stiffness_n_per_mm=1800.0,
        as_built_stiffness_n_per_mm=1499.0,
        threshold_stiffness_band_n_per_mm=(1470.0, 1530.0),
        measured_stiffness_n_per_mm=_series(1499.0),
        measurement_std_n_per_mm=8.0,
    )
    with pytest.raises(AsBuiltError):
        evaluate_stiffness_validation(
            [*cal_cases, renamed_cross, holdout_cases[0]],
            dataset_name="overlap-serial",
            is_synthetic_only=False,
        )

    # Renamed duplicate measurement hash across CAL/HOLDOUT fails closed.
    renamed_dup_measurement = StiffnessSpecimenCase(
        serial_number="HLD-CLONE",
        role=CouponRole.VALIDATION_HOLDOUT,
        nominal_stiffness_n_per_mm=cal_cases[0].nominal_stiffness_n_per_mm,
        as_built_stiffness_n_per_mm=cal_cases[0].as_built_stiffness_n_per_mm,
        threshold_stiffness_band_n_per_mm=cal_cases[
            0
        ].threshold_stiffness_band_n_per_mm,
        measured_stiffness_n_per_mm=cal_cases[0].measured_stiffness_n_per_mm,
        measurement_std_n_per_mm=cal_cases[0].measurement_std_n_per_mm,
        u_num_n_per_mm=cal_cases[0].u_num_n_per_mm,
    )
    with pytest.raises(AsBuiltError):
        evaluate_stiffness_validation(
            [*cal_cases, renamed_dup_measurement, holdout_cases[0]],
            dataset_name="hash-leak",
            is_synthetic_only=False,
        )

    # No holdout specimens fails closed.
    with pytest.raises(AsBuiltError):
        evaluate_stiffness_validation(
            cal_cases,
            dataset_name="no-holdout",
            is_synthetic_only=False,
        )

    # Unphysical measured stiffness >= fixture stiffness fails closed.
    impossible_fix = FixtureComplianceSpec(
        fixture_stiffness_n_per_mm=500.0,
        fixture_stiffness_std_n_per_mm=5.0,
        source="stated",
    )
    with pytest.raises(AsBuiltError):
        evaluate_stiffness_validation(
            holdout_cases,
            dataset_name="bad-fix",
            is_synthetic_only=False,
            fixture_spec=impossible_fix,
        )


def test_fatigue_ranking_validation_excludes_runouts_and_keeps_groups_separate() -> (
    None
):
    cases = [
        # Group A (4 non-runout + 1 runout): criticality strictly matches shorter life,
        # while bulk porosity is inverted.
        FatigueRankingSpecimenCase("A-01", "group_A", 4.0, 0.01, 10_000.0),
        FatigueRankingSpecimenCase("A-02", "group_A", 3.0, 0.02, 40_000.0),
        FatigueRankingSpecimenCase("A-03", "group_A", 2.0, 0.04, 150_000.0),
        FatigueRankingSpecimenCase("A-04", "group_A", 1.0, 0.06, 500_000.0),
        FatigueRankingSpecimenCase(
            "A-RO", "group_A", 9.0, 0.09, 2_000_000.0, runout=True
        ),
        # Group B (3 non-runout): shifted life scale; criticality still ranks perfectly.
        FatigueRankingSpecimenCase("B-01", "group_B", 10.0, 0.02, 100_000.0),
        FatigueRankingSpecimenCase("B-02", "group_B", 8.0, 0.05, 250_000.0),
        FatigueRankingSpecimenCase("B-03", "group_B", 6.0, 0.07, 600_000.0),
        # Group C (only 2 non-runout + 1 runout): must be excluded from correlation.
        FatigueRankingSpecimenCase("C-01", "group_C", 5.0, 0.01, 20_000.0),
        FatigueRankingSpecimenCase("C-02", "group_C", 4.0, 0.03, 90_000.0),
        FatigueRankingSpecimenCase(
            "C-RO", "group_C", 1.0, 0.08, 2_000_000.0, runout=True
        ),
    ]
    res = evaluate_fatigue_ranking_validation(
        cases,
        dataset_name="blankenhagen-check",
        is_synthetic_only=False,
        top_k_worst=2,
    )
    assert res.absolute_fatigue_life_claimed is False
    assert res.cycles_to_failure_predicted is None
    assert res.total_specimens == 11
    assert res.excluded_runout_count == 2
    assert [g.condition_group for g in res.group_metrics] == ["group_A", "group_B"]
    assert res.group_metrics[0].specimen_count == 4
    assert res.group_metrics[0].excluded_runout_count == 1
    assert res.mean_spearman_alignment == pytest.approx(1.0)
    assert res.mean_kendall_alignment == pytest.approx(1.0)
    assert res.mean_c_index == pytest.approx(1.0)
    assert res.mean_top_k_worst_recall == pytest.approx(1.0)
    assert res.bulk_porosity_mean_spearman_alignment == pytest.approx(-1.0)
    assert res.bulk_porosity_mean_c_index == pytest.approx(0.0)
    assert "no absolute fatigue life" in res.fatigue_scope_warning.lower()

    # Constant criticality input returns 0.0 (no NaN) for Spearman/Kendall and 0.5 C-index.
    const_cases = [
        FatigueRankingSpecimenCase("K-01", "const", 2.0, 0.03, 10_000.0),
        FatigueRankingSpecimenCase("K-02", "const", 2.0, 0.03, 50_000.0),
        FatigueRankingSpecimenCase("K-03", "const", 2.0, 0.03, 100_000.0),
    ]
    const_res = evaluate_fatigue_ranking_validation(
        const_cases,
        dataset_name="const-check",
        is_synthetic_only=True,
    )
    assert const_res.mean_spearman_alignment == 0.0
    assert const_res.mean_kendall_alignment == 0.0
    assert const_res.mean_c_index == pytest.approx(0.5)

    # Fewer than 3 non-runout specimens in every group raises AsBuiltError.
    with pytest.raises(AsBuiltError):
        evaluate_fatigue_ranking_validation(
            cases[-3:],
            dataset_name="too-small",
            is_synthetic_only=False,
        )


def test_benchmark_report_tamper_and_lazy_import_isolation() -> None:
    report = run_builtin_as_built_benchmark(n_specimens=6, seed=1)
    doc = report.document()
    ok, errors = verify_as_built_benchmark_report(doc)
    assert ok, errors

    # Tampered receipt digest
    bad_receipt = json.loads(json.dumps(doc))
    bad_receipt["receipt_sha256"] = "0" * 64
    ok_r, errs_r = verify_as_built_benchmark_report(bad_receipt)
    assert not ok_r
    assert any("receipt_sha256" in e for e in errs_r)

    # Tampered calibration digest
    bad_cal = json.loads(json.dumps(doc))
    bad_cal["stiffness_validation"]["calibration_sha256"] = "f" * 64
    ok_c, errs_c = verify_as_built_benchmark_report(bad_cal)
    assert not ok_c
    assert any("calibration_sha256" in e for e in errs_c)

    # Unexpected key
    extra_key = json.loads(json.dumps(doc))
    extra_key["extra_field"] = 123
    ok_e, errs_e = verify_as_built_benchmark_report(extra_key)
    assert not ok_e
    assert any("'extra_field'" in e for e in errs_e)

    # Epistemic escalation on synthetic report rejected
    escalated = json.loads(json.dumps(doc))
    escalated["stiffness_validation"]["experimental_validation_tier"] = (
        "HOLDOUT_EXPERIMENTALLY_VALIDATED"
    )
    escalated["stiffness_validation"]["passed_vv10"] = True
    escalated["claim"]["experimental_validation_tier"] = (
        "HOLDOUT_EXPERIMENTALLY_VALIDATED"
    )
    ok_s, errs_s = verify_as_built_benchmark_report(escalated)
    assert not ok_s
    assert any("UNVALIDATED" in e for e in errs_s)

    # Fatigue life claim rejected
    bad_fat = json.loads(json.dumps(doc))
    bad_fat["fatigue_ranking_validation"]["cycles_to_failure_predicted"] = 50000.0
    bad_fat["fatigue_ranking_validation"]["absolute_fatigue_life_claimed"] = True
    bad_fat["claim"]["absolute_fatigue_life_claimed"] = True
    ok_f, errs_f = verify_as_built_benchmark_report(bad_fat)
    assert not ok_f
    assert any("fatigue" in e.lower() for e in errs_f)

    # Non-ASCII hex digest handled without crashing
    non_ascii = json.loads(json.dumps(doc))
    non_ascii["receipt_sha256"] = "é" * 64
    ok_u, errs_u = verify_as_built_benchmark_report(non_ascii)
    assert not ok_u
    assert errs_u

    # PEP 562 lazy import isolation for piginot.benchmarks
    root = Path(__file__).resolve().parents[2]
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            filter(None, (str(root / "src"), os.environ.get("PYTHONPATH", "")))
        ),
    }
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import piginot.benchmarks; "
                "assert 'piginot.benchmarks.as_built_benchmark' not in sys.modules; "
                "assert 'piginot.as_built' not in sys.modules; "
                "assert 'piginot.fem' not in sys.modules; "
                "assert 'torch' not in sys.modules"
            ),
        ],
        cwd=root,
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr


def test_study8_cli_synthetic_and_manifest_modes_with_atomic_output(
    tmp_path: Path,
) -> None:
    # 1. Synthetic mode with atomic output file
    syn_out = tmp_path / "out" / "study8_syn.json"
    proc_syn = subprocess.run(
        [
            sys.executable,
            str(_STUDY8_SCRIPT),
            "--mode",
            "synthetic",
            "--n-specimens",
            "6",
            "--homogenization-law",
            "mori_tanaka",
            "--output",
            str(syn_out),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc_syn.returncode == 0, proc_syn.stderr
    assert syn_out.is_file()
    assert not list(syn_out.parent.glob("*.tmp"))
    syn_payload = json.loads(syn_out.read_text(encoding="utf-8"))
    ok, errors = verify_as_built_benchmark_report(syn_payload["report"])
    assert ok, errors
    stdout_summary = json.loads(proc_syn.stdout)
    assert stdout_summary["verified"] is True

    # 2. Shared workspace and CT scans for manifest modes
    ws_dir = tmp_path / "ws"
    _setup_cantilever_workspace(ws_dir)
    scan_dir = tmp_path / "scans"
    scan_dir.mkdir()
    pore_specs: list[tuple[str, tuple[float, float, float], float]] = [
        ("SN-01", (8.0, 6.0, 9.2), 1.6),
        ("SN-02", (28.0, 6.0, 6.0), 2.8),
        ("SN-03", (8.0, 6.0, 9.0), 1.8),
        ("SN-04", (29.0, 6.0, 6.0), 3.0),
    ]
    for serial, center, radius in pore_specs:
        _write_synthetic_ct_npz(
            scan_dir / f"{serial}.npz", pore_center=center, pore_radius=radius
        )

    # First run Hannover stiffness manifest (using reasonable series fixture compliance)
    hannover_manifest = tmp_path / "hannover.json"
    hannover_doc: dict[str, Any] = {
        "schema": STIFFNESS_MANIFEST_SCHEMA,
        "dataset_name": "hannover-mini",
        "is_synthetic_only": True,
        "youngs_modulus_mpa": 70_000.0,
        "poisson_ratio": 0.33,
        "density_g_per_cm3": 2.67,
        "homogenization_law": "mori_tanaka",
        "coverage_factor_k": 2.0,
        "fixture_spec": {
            "fixture_stiffness_n_per_mm": 2500.0,
            "fixture_stiffness_std_n_per_mm": 25.0,
            "source": "stated",
        },
        "specimens": [
            {
                "serial_number": "SN-01",
                "role": "CALIBRATION",
                "workspace_dir": "ws",
                "scan_path": "scans/SN-01.npz",
                "measured_stiffness_n_per_mm": 1200.0,
                "measurement_std_n_per_mm": 15.0,
                "u_num_n_per_mm": 10.0,
            },
            {
                "serial_number": "SN-02",
                "role": "VALIDATION_HOLDOUT",
                "workspace_dir": "ws",
                "scan_path": "scans/SN-02.npz",
                "measured_stiffness_n_per_mm": 1210.0,
                "measurement_std_n_per_mm": 15.0,
                "u_num_n_per_mm": 10.0,
            },
            {
                "serial_number": "SN-03",
                "role": "VALIDATION_HOLDOUT",
                "workspace_dir": "ws",
                "scan_path": "scans/SN-03.npz",
                "measured_stiffness_n_per_mm": 1190.0,
                "measurement_std_n_per_mm": 15.0,
                "u_num_n_per_mm": 10.0,
            },
        ],
    }
    hannover_manifest.write_text(json.dumps(hannover_doc), encoding="utf-8")
    han_out = tmp_path / "hannover_out.json"
    proc_han = subprocess.run(
        [
            sys.executable,
            str(_STUDY8_SCRIPT),
            "--mode",
            "hannover",
            "--manifest",
            str(hannover_manifest),
            "--output",
            str(han_out),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc_han.returncode == 0, proc_han.stderr
    han_payload = json.loads(han_out.read_text(encoding="utf-8"))
    assert han_payload["mode"] == "hannover"
    assert han_payload["stiffness_validation"]["experimental_validation_tier"] == (
        "UNVALIDATED"
    )
    assert _HEX64_RE.fullmatch(
        han_payload["stiffness_validation"]["calibration_sha256"]
    )
    assert len(han_payload["specimen_evaluations"]) == 3

    # Fatigue 316L manifest mode
    fatigue_manifest = tmp_path / "fatigue.json"
    fatigue_doc: dict[str, Any] = {
        "schema": FATIGUE_MANIFEST_SCHEMA,
        "dataset_name": "blankenhagen-mini",
        "is_synthetic_only": True,
        "youngs_modulus_mpa": 200_000.0,
        "poisson_ratio": 0.30,
        "density_g_per_cm3": 8.0,
        "homogenization_law": "mori_tanaka",
        "top_k_worst": 2,
        "specimens": [
            {
                "serial_number": "SN-01",
                "condition_group": "bending_R0.1",
                "workspace_dir": "ws",
                "scan_path": "scans/SN-01.npz",
                "observed_cycles_to_failure": 50_000.0,
                "runout": False,
            },
            {
                "serial_number": "SN-02",
                "condition_group": "bending_R0.1",
                "workspace_dir": "ws",
                "scan_path": "scans/SN-02.npz",
                "observed_cycles_to_failure": 500_000.0,
                "runout": False,
            },
            {
                "serial_number": "SN-03",
                "condition_group": "bending_R0.1",
                "workspace_dir": "ws",
                "scan_path": "scans/SN-03.npz",
                "observed_cycles_to_failure": 30_000.0,
                "runout": False,
            },
            {
                "serial_number": "SN-04",
                "condition_group": "bending_R0.1",
                "workspace_dir": "ws",
                "scan_path": "scans/SN-04.npz",
                "observed_cycles_to_failure": 650_000.0,
                "runout": False,
            },
        ],
    }
    fatigue_manifest.write_text(json.dumps(fatigue_doc), encoding="utf-8")
    fat_out = tmp_path / "fatigue_out.json"
    proc_fat = subprocess.run(
        [
            sys.executable,
            str(_STUDY8_SCRIPT),
            "--mode",
            "fatigue-316l",
            "--manifest",
            str(fatigue_manifest),
            "--output",
            str(fat_out),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc_fat.returncode == 0, proc_fat.stderr
    fat_payload = json.loads(fat_out.read_text(encoding="utf-8"))
    assert fat_payload["mode"] == "fatigue-316l"
    fat_val = fat_payload["fatigue_ranking_validation"]
    assert fat_val["absolute_fatigue_life_claimed"] is False
    assert fat_val["cycles_to_failure_predicted"] is None
    assert (
        fat_val["mean_spearman_alignment"]
        > (fat_val["bulk_porosity_mean_spearman_alignment"])
    )
    assert len(fat_payload["specimen_evaluations"]) == 4

    # Missing --manifest in manifest modes exits non-zero
    proc_missing = subprocess.run(
        [sys.executable, str(_STUDY8_SCRIPT), "--mode", "hannover"],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc_missing.returncode != 0


def _write_brick_binary_stl(path: Path) -> None:
    """Write a watertight binary STL for the 40x12x12 cantilever brick."""
    mesh = make_brick_tet4_mesh(40.0, 12.0, 12.0, nx=6, ny=2, nz=2)
    verts = np.asarray(mesh.nodes, dtype=np.float32)
    tris = np.asarray(mesh.surface_triangles, dtype=np.int64)
    tri_corners = verts[tris]
    e1 = tri_corners[:, 1] - tri_corners[:, 0]
    e2 = tri_corners[:, 2] - tri_corners[:, 0]
    normals = np.cross(e1, e2)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, np.maximum(norms, 1.0e-12))

    header = b"FormaMech study8 surface STL".ljust(80, b"\x00")
    count = np.uint32(len(tris)).tobytes()
    record = np.dtype([("normal", "<f4", 3), ("at", "<f4", (3, 3)), ("rest", "<u2")])
    records = np.zeros(len(tris), dtype=record)
    records["normal"] = normals
    records["at"] = tri_corners
    path.write_bytes(header + count + records.tobytes())


def _resign_report(doc: dict[str, Any]) -> dict[str, Any]:
    import hashlib

    from piginot.contracts.canonical import canonical_json_bytes

    out = json.loads(json.dumps(doc))
    unsigned = {k: v for k, v in out.items() if k != "receipt_sha256"}
    out["receipt_sha256"] = hashlib.sha256(canonical_json_bytes(unsigned)).hexdigest()
    return out


def test_study8_manifest_rejects_non_boolean_flags(tmp_path: Path) -> None:
    ws_dir = tmp_path / "ws"
    _setup_cantilever_workspace(ws_dir)
    scan_path = tmp_path / "sn1.npz"
    _write_synthetic_ct_npz(scan_path, pore_center=(8.0, 6.0, 9.2), pore_radius=1.6)

    for bad_val in (0, ""):
        han_manifest = tmp_path / f"han_{type(bad_val).__name__}.json"
        han_manifest.write_text(
            json.dumps(
                {
                    "schema": STIFFNESS_MANIFEST_SCHEMA,
                    "dataset_name": "bad-bool",
                    "is_synthetic_only": bad_val,
                    "youngs_modulus_mpa": 70_000.0,
                    "poisson_ratio": 0.33,
                    "density_g_per_cm3": 2.67,
                    "specimens": [
                        {
                            "serial_number": "SN-01",
                            "role": "VALIDATION_HOLDOUT",
                            "workspace_dir": "ws",
                            "scan_path": "sn1.npz",
                            "measured_stiffness_n_per_mm": 1200.0,
                            "measurement_std_n_per_mm": 15.0,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        proc = subprocess.run(
            [
                sys.executable,
                str(_STUDY8_SCRIPT),
                "--mode",
                "hannover",
                "--manifest",
                str(han_manifest),
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert proc.returncode != 0
        assert "is_synthetic_only" in proc.stderr
        assert "boolean" in proc.stderr.lower()

    fat_bad_syn = tmp_path / "fat_bad_syn.json"
    fat_bad_syn.write_text(
        json.dumps(
            {
                "schema": FATIGUE_MANIFEST_SCHEMA,
                "dataset_name": "bad-syn",
                "is_synthetic_only": 0,
                "youngs_modulus_mpa": 200_000.0,
                "poisson_ratio": 0.30,
                "density_g_per_cm3": 8.0,
                "specimens": [
                    {
                        "serial_number": "SN-01",
                        "condition_group": "g1",
                        "workspace_dir": "ws",
                        "scan_path": "sn1.npz",
                        "observed_cycles_to_failure": 50_000.0,
                        "runout": False,
                        "initial_rotation": [
                            [1.0, 0.0, 0.0],
                            [0.0, 1.0, 0.0],
                            [0.0, 0.0, 1.0],
                        ],
                        "initial_translation_mm": [0.0, 0.0, 0.0],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    proc_fs = subprocess.run(
        [
            sys.executable,
            str(_STUDY8_SCRIPT),
            "--mode",
            "fatigue-316l",
            "--manifest",
            str(fat_bad_syn),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc_fs.returncode != 0
    assert "is_synthetic_only" in proc_fs.stderr
    assert "boolean" in proc_fs.stderr.lower()

    fat_bad_runout = tmp_path / "fat_bad_runout.json"
    fat_bad_runout.write_text(
        json.dumps(
            {
                "schema": FATIGUE_MANIFEST_SCHEMA,
                "dataset_name": "bad-runout",
                "is_synthetic_only": True,
                "youngs_modulus_mpa": 200_000.0,
                "poisson_ratio": 0.30,
                "density_g_per_cm3": 8.0,
                "specimens": [
                    {
                        "serial_number": "SN-01",
                        "condition_group": "g1",
                        "workspace_dir": "ws",
                        "scan_path": "sn1.npz",
                        "observed_cycles_to_failure": 50_000.0,
                        "runout": "false",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    proc_ro = subprocess.run(
        [
            sys.executable,
            str(_STUDY8_SCRIPT),
            "--mode",
            "fatigue-316l",
            "--manifest",
            str(fat_bad_runout),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc_ro.returncode != 0
    assert "runout" in proc_ro.stderr
    assert "boolean" in proc_ro.stderr.lower()


def test_study8_manifest_rejects_surface_only_scan_missing_porosity(
    tmp_path: Path,
) -> None:
    ws_dir = tmp_path / "ws"
    _setup_cantilever_workspace(ws_dir)
    stl_path = tmp_path / "surface_only.stl"
    _write_brick_binary_stl(stl_path)

    for mode, manifest_doc in (
        (
            "hannover",
            {
                "schema": STIFFNESS_MANIFEST_SCHEMA,
                "dataset_name": "stl-hannover",
                "is_synthetic_only": True,
                "youngs_modulus_mpa": 70_000.0,
                "poisson_ratio": 0.33,
                "density_g_per_cm3": 2.67,
                "specimens": [
                    {
                        "serial_number": "SN-01",
                        "role": "VALIDATION_HOLDOUT",
                        "workspace_dir": "ws",
                        "scan_path": "surface_only.stl",
                        "measured_stiffness_n_per_mm": 1200.0,
                        "measurement_std_n_per_mm": 15.0,
                        "initial_rotation": [
                            [1.0, 0.0, 0.0],
                            [0.0, 1.0, 0.0],
                            [0.0, 0.0, 1.0],
                        ],
                        "initial_translation_mm": [0.0, 0.0, 0.0],
                    }
                ],
            },
        ),
        (
            "fatigue-316l",
            {
                "schema": FATIGUE_MANIFEST_SCHEMA,
                "dataset_name": "stl-fatigue",
                "is_synthetic_only": True,
                "youngs_modulus_mpa": 200_000.0,
                "poisson_ratio": 0.30,
                "density_g_per_cm3": 8.0,
                "specimens": [
                    {
                        "serial_number": "SN-01",
                        "condition_group": "g1",
                        "workspace_dir": "ws",
                        "scan_path": "surface_only.stl",
                        "observed_cycles_to_failure": 50_000.0,
                        "runout": False,
                        "initial_rotation": [
                            [1.0, 0.0, 0.0],
                            [0.0, 1.0, 0.0],
                            [0.0, 0.0, 1.0],
                        ],
                        "initial_translation_mm": [0.0, 0.0, 0.0],
                    }
                ],
            },
        ),
    ):
        manifest_path = tmp_path / f"{mode}_stl.json"
        manifest_path.write_text(json.dumps(manifest_doc), encoding="utf-8")
        proc = subprocess.run(
            [
                sys.executable,
                str(_STUDY8_SCRIPT),
                "--mode",
                mode,
                "--manifest",
                str(manifest_path),
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode != 0
        assert "not observable" in proc.stderr.lower()
        assert "volumetric ct" in proc.stderr.lower()


def test_verifier_rejects_non_bool_and_mismatched_is_synthetic_only() -> None:
    report = run_builtin_as_built_benchmark(n_specimens=6, seed=2)
    base_doc = report.document()
    ok, errs = verify_as_built_benchmark_report(base_doc)
    assert ok, errs

    # 1. Integer 1 instead of boolean True in each section (even when re-signed)
    for section in ("claim", "stiffness_validation", "fatigue_ranking_validation"):
        tampered = json.loads(json.dumps(base_doc))
        tampered[section]["is_synthetic_only"] = 1
        resigned = _resign_report(tampered)
        ok_t, errs_t = verify_as_built_benchmark_report(resigned)
        assert not ok_t
        assert any(
            f"{section}.is_synthetic_only" in e and "boolean" in e.lower()
            for e in errs_t
        )

    # 2. stiffness_validation.is_synthetic_only=True with claim.numerical_only=False
    stiff_only_syn = json.loads(json.dumps(base_doc))
    stiff_only_syn["claim"]["is_synthetic_only"] = False
    stiff_only_syn["fatigue_ranking_validation"]["is_synthetic_only"] = False
    stiff_only_syn["stiffness_validation"]["is_synthetic_only"] = True
    stiff_only_syn["claim"]["numerical_only"] = False
    ok_m, errs_m = verify_as_built_benchmark_report(_resign_report(stiff_only_syn))
    assert not ok_m
    assert any("must agree" in e for e in errs_m)
    assert any("claim.numerical_only must be True" in e for e in errs_m)

    # 3. fatigue_ranking_validation.is_synthetic_only=True blocks VV10 promotion
    fat_only_syn = json.loads(json.dumps(base_doc))
    fat_only_syn["claim"]["is_synthetic_only"] = False
    fat_only_syn["stiffness_validation"]["is_synthetic_only"] = False
    fat_only_syn["fatigue_ranking_validation"]["is_synthetic_only"] = True
    fat_only_syn["claim"]["numerical_only"] = False
    fat_only_syn["claim"]["experimental_validation_tier"] = (
        "HOLDOUT_EXPERIMENTALLY_VALIDATED"
    )
    fat_only_syn["stiffness_validation"]["experimental_validation_tier"] = (
        "HOLDOUT_EXPERIMENTALLY_VALIDATED"
    )
    fat_only_syn["stiffness_validation"]["passed_vv10"] = True
    ok_f, errs_f = verify_as_built_benchmark_report(_resign_report(fat_only_syn))
    assert not ok_f
    assert any("must agree" in e for e in errs_f)
    assert any("claim.numerical_only must be True" in e for e in errs_f)
    assert any("UNVALIDATED" in e for e in errs_f)
    assert any("passed_vv10 must be False" in e for e in errs_f)


def _make_valid_nonsynthetic_report() -> dict[str, Any]:
    import hashlib

    from piginot.contracts.canonical import canonical_json_bytes

    base = run_builtin_as_built_benchmark(n_specimens=6, seed=3).document()
    base["claim"]["is_synthetic_only"] = False
    base["claim"]["numerical_only"] = False
    base["claim"]["experimental_validation_tier"] = "HOLDOUT_EXPERIMENTALLY_VALIDATED"
    base["stiffness_validation"]["is_synthetic_only"] = False
    base["stiffness_validation"]["experimental_validation_tier"] = (
        "HOLDOUT_EXPERIMENTALLY_VALIDATED"
    )
    base["stiffness_validation"]["passed_vv10"] = True
    base["stiffness_validation"]["calibration_specimen_ids"] = ["CAL-01"]
    base["stiffness_validation"]["holdout_specimen_ids"] = ["HO-01", "HO-02"]
    base["stiffness_validation"]["max_validation_ratio"] = 0.75
    base["stiffness_validation"]["calibration_sha256"] = hashlib.sha256(
        canonical_json_bytes(
            {
                "fixture_spec": base["stiffness_validation"]["fixture_spec"],
                "calibration_specimen_ids": ["CAL-01"],
            }
        )
    ).hexdigest()
    base["fatigue_ranking_validation"]["is_synthetic_only"] = False
    return _resign_report(base)


def test_verifier_enforces_nonsynthetic_vv10_invariants() -> None:
    good = _make_valid_nonsynthetic_report()
    ok, errs = verify_as_built_benchmark_report(good)
    assert ok, errs

    # passed_vv10 must be strict bool
    d_bool = json.loads(json.dumps(good))
    d_bool["stiffness_validation"]["passed_vv10"] = 1
    assert not verify_as_built_benchmark_report(_resign_report(d_bool))[0]

    # invalid tier string
    d_tier = json.loads(json.dumps(good))
    d_tier["stiffness_validation"]["experimental_validation_tier"] = "BOGUS_TIER"
    d_tier["claim"]["experimental_validation_tier"] = "BOGUS_TIER"
    assert not verify_as_built_benchmark_report(_resign_report(d_tier))[0]

    # max_validation_ratio = 999.0 with passed_vv10=True
    d_ratio = json.loads(json.dumps(good))
    d_ratio["stiffness_validation"]["max_validation_ratio"] = 999.0
    ok_r, errs_r = verify_as_built_benchmark_report(_resign_report(d_ratio))
    assert not ok_r
    assert any("max_validation_ratio" in e for e in errs_r)

    # max_validation_ratio bool rejected
    d_ratio_b = json.loads(json.dumps(good))
    d_ratio_b["stiffness_validation"]["max_validation_ratio"] = False
    assert not verify_as_built_benchmark_report(_resign_report(d_ratio_b))[0]

    # len(holdout_specimen_ids) == 1 with passed_vv10=True
    d_ho = json.loads(json.dumps(good))
    d_ho["stiffness_validation"]["holdout_specimen_ids"] = ["HO-01"]
    ok_h, errs_h = verify_as_built_benchmark_report(_resign_report(d_ho))
    assert not ok_h
    assert any("holdout_specimen_ids" in e for e in errs_h)

    # empty calibration_specimen_ids and non-stated fixture_spec with passed_vv10=True
    d_cal = json.loads(json.dumps(good))
    d_cal["stiffness_validation"]["calibration_specimen_ids"] = []
    d_cal["stiffness_validation"]["fixture_spec"] = None
    d_cal["stiffness_validation"]["calibration_sha256"] = _resign_report(
        {
            "fixture_spec": None,
            "calibration_specimen_ids": [],
        }
    )["receipt_sha256"]
    assert not verify_as_built_benchmark_report(_resign_report(d_cal))[0]

    # passed_vv10=False forbids HOLDOUT_EXPERIMENTALLY_VALIDATED
    d_false = json.loads(json.dumps(good))
    d_false["stiffness_validation"]["passed_vv10"] = False
    ok_f, errs_f = verify_as_built_benchmark_report(_resign_report(d_false))
    assert not ok_f
    assert any("HOLDOUT_EXPERIMENTALLY_VALIDATED" in e for e in errs_f)

    # non-string entry in holdout_specimen_ids rejected
    d_hs = json.loads(json.dumps(good))
    d_hs["stiffness_validation"]["holdout_specimen_ids"] = ["HO-01", 42]
    assert not verify_as_built_benchmark_report(_resign_report(d_hs))[0]


def test_study8_minor_input_validation_and_lf_output(tmp_path: Path) -> None:
    out_syn = tmp_path / "syn_lf.json"
    proc_syn = subprocess.run(
        [
            sys.executable,
            str(_STUDY8_SCRIPT),
            "--mode",
            "synthetic",
            "--n-specimens",
            "6",
            "--output",
            str(out_syn),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc_syn.returncode == 0, proc_syn.stderr
    assert b"\r\n" not in out_syn.read_bytes()

    ws_dir = tmp_path / "ws"
    _setup_cantilever_workspace(ws_dir)
    scan_path = tmp_path / "sn1.npz"
    _write_synthetic_ct_npz(scan_path, pore_center=(8.0, 6.0, 9.2), pore_radius=1.6)

    # thresholds as string rejected
    m_thr = tmp_path / "bad_thr.json"
    m_thr.write_text(
        json.dumps(
            {
                "schema": STIFFNESS_MANIFEST_SCHEMA,
                "dataset_name": "bad-thr",
                "is_synthetic_only": True,
                "youngs_modulus_mpa": 70_000.0,
                "poisson_ratio": 0.33,
                "density_g_per_cm3": 2.67,
                "specimens": [
                    {
                        "serial_number": "SN-01",
                        "role": "VALIDATION_HOLDOUT",
                        "workspace_dir": "ws",
                        "scan_path": "sn1.npz",
                        "thresholds": "abc",
                        "measured_stiffness_n_per_mm": 1200.0,
                        "measurement_std_n_per_mm": 15.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    proc_thr = subprocess.run(
        [
            sys.executable,
            str(_STUDY8_SCRIPT),
            "--mode",
            "hannover",
            "--manifest",
            str(m_thr),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc_thr.returncode != 0
    assert "AsBuiltError" in proc_thr.stderr

    # top_k_worst as bool rejected
    m_topk = tmp_path / "bad_topk.json"
    m_topk.write_text(
        json.dumps(
            {
                "schema": FATIGUE_MANIFEST_SCHEMA,
                "dataset_name": "bad-topk",
                "is_synthetic_only": True,
                "youngs_modulus_mpa": 200_000.0,
                "poisson_ratio": 0.30,
                "density_g_per_cm3": 8.0,
                "top_k_worst": True,
                "specimens": [],
            }
        ),
        encoding="utf-8",
    )
    proc_tk = subprocess.run(
        [
            sys.executable,
            str(_STUDY8_SCRIPT),
            "--mode",
            "fatigue-316l",
            "--manifest",
            str(m_topk),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc_tk.returncode != 0
    assert "AsBuiltError" in proc_tk.stderr

    # fixture_spec bool stiffness rejected
    m_fix = tmp_path / "bad_fix.json"
    m_fix.write_text(
        json.dumps(
            {
                "schema": STIFFNESS_MANIFEST_SCHEMA,
                "dataset_name": "bad-fix",
                "is_synthetic_only": True,
                "youngs_modulus_mpa": 70_000.0,
                "poisson_ratio": 0.33,
                "density_g_per_cm3": 2.67,
                "fixture_spec": {
                    "fixture_stiffness_n_per_mm": True,
                    "source": "stated",
                },
                "specimens": [],
            }
        ),
        encoding="utf-8",
    )
    proc_fix = subprocess.run(
        [
            sys.executable,
            str(_STUDY8_SCRIPT),
            "--mode",
            "hannover",
            "--manifest",
            str(m_fix),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc_fix.returncode != 0
    assert "AsBuiltError" in proc_fix.stderr

    # missing required manifest key raises AsBuiltError (not bare KeyError)
    m_miss = tmp_path / "miss_key.json"
    m_miss.write_text(
        json.dumps(
            {
                "schema": STIFFNESS_MANIFEST_SCHEMA,
                "dataset_name": "miss-key",
                "is_synthetic_only": True,
                "poisson_ratio": 0.33,
                "density_g_per_cm3": 2.67,
                "specimens": [],
            }
        ),
        encoding="utf-8",
    )
    proc_miss = subprocess.run(
        [
            sys.executable,
            str(_STUDY8_SCRIPT),
            "--mode",
            "hannover",
            "--manifest",
            str(m_miss),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc_miss.returncode != 0
    assert "AsBuiltError" in proc_miss.stderr
