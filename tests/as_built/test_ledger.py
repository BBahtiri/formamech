"""Tests for FormaMech v0.9 per-serial-number hash-chained specimen twin ledger."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from piginot.fem.backend_3d import DirichletBC3D, TractionBC3D
from piginot.geometry.mesh3d import make_brick_tet4_mesh
from piginot.validation.contracts import CouponRole


def _make_brief_doc(
    mesh_id: str,
    brief_sha256: str = "a" * 64,
    allowable_mpa: float = 250.0,
) -> dict[str, Any]:
    return {
        "schema": "formamech.brief-v1",
        "geometry_id": mesh_id,
        "brief_sha256": brief_sha256,
        "allowable_von_mises_mpa": allowable_mpa,
        "safety_factor_target": 1.5,
        "clamped_faces": ["x_min"],
        "load_cases": [
            {
                "name": "axial_pull",
                "face_tag": "x_max",
                "traction_mpa": [20.0, 0.0, 0.0],
            }
        ],
    }


def _make_ct_scan(tmp_path: Path, name: str, lx: float, ly: float, lz: float) -> Any:
    from piginot.as_built.metrology import load_inspection_scan

    dx = dy = dz = 1.0
    pad = 2
    origin = (-pad * dx, -pad * dy, -pad * dz)
    nx = int(round(lx / dx)) + 2 * pad
    ny = int(round(ly / dy)) + 2 * pad
    nz = int(round(lz / dz)) + 2 * pad
    xs = origin[0] + (np.arange(nx) + 0.5) * dx
    ys = origin[1] + (np.arange(ny) + 0.5) * dy
    zs = origin[2] + (np.arange(nz) + 0.5) * dz
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    solid = (
        (gx >= 0.0) & (gx <= lx) & (gy >= 0.0) & (gy <= ly) & (gz >= 0.0) & (gz <= lz)
    )
    # Carve one small interior void so pore analysis and Murakami criticality are non-trivial.
    void = (
        (gx >= 8.0)
        & (gx <= 11.0)
        & (gy >= 4.0)
        & (gy <= 6.0)
        & (gz >= 4.0)
        & (gz <= 6.0)
    )
    vol = np.where(solid & (~void), 900.0, 100.0).astype(np.float64)
    path = tmp_path / f"{name}.npz"
    np.savez(
        path,
        volume=vol,
        voxel_size_mm=np.array([dx, dy, dz]),
        origin_mm=np.array(origin),
        threshold=500.0,
    )
    return load_inspection_scan(path)


def _inspect_specimen(
    tmp_path: Path,
    *,
    serial_number: str = "SN-001",
    brief_sha256: str = "a" * 64,
    max_registration_rms_mm: float | None = None,
) -> Any:
    from piginot.as_built.mechanics import inspect_as_built_specimen

    mesh = make_brick_tet4_mesh(20.0, 10.0, 10.0, 2, 2, 2)
    scan = _make_ct_scan(tmp_path, f"{serial_number}_ct", 20.0, 10.0, 10.0)
    brief = _make_brief_doc(mesh.mesh_id, brief_sha256=brief_sha256)
    return inspect_as_built_specimen(
        mesh,
        scan,
        serial_number=serial_number,
        brief_doc=brief,
        youngs_modulus_mpa=70_000.0,
        poisson_ratio=0.33,
        density_g_per_cm3=2.7,
        dirichlet_bcs=[
            DirichletBC3D("clamp", ("x_min",), ("x", "y", "z"), (0.0, 0.0, 0.0))
        ],
        load_cases=[TractionBC3D("pull", ("x_max",), (10.0, 0.0, 0.0))],
        max_registration_rms_mm=max_registration_rms_mm,
    )


def test_specimen_ledger_lifecycle_appends_hash_chained_events_and_physical_tests(
    tmp_path: Path,
) -> None:
    from piginot.as_built.ledger import (
        SPECIMEN_TWIN_FILENAME,
        SPECIMEN_TWIN_SCHEMA,
        create_or_update_specimen_twin,
        load_specimen_twin_record,
        record_physical_test_event,
        verify_specimen_twin_record,
    )

    report = _inspect_specimen(tmp_path, serial_number="SN-2026-01")
    ledger_path = tmp_path / "SN-2026-01" / SPECIMEN_TWIN_FILENAME

    # 1. Initial nominal registration (no inspection report yet)
    reg_rec = create_or_update_specimen_twin(
        ledger_path,
        serial_number="SN-2026-01",
        nominal_geometry_id=report.nominal_geometry_id,
        nominal_brief_sha256=report.nominal_brief_sha256,
        manufacturing_metadata={"lot": "LOT-42", "process": "LPBF"},
        timestamp_utc="2026-01-10T08:00:00Z",
    )
    assert reg_rec.schema == SPECIMEN_TWIN_SCHEMA
    assert reg_rec.latest_overall_status == "REGISTERED"
    assert reg_rec.latest_as_built_stiffness_n_per_mm is None
    assert reg_rec.latest_fatigue_criticality_index_mpa_sqrt_m is None
    assert reg_rec.physical_tests_recorded == 0
    assert len(reg_rec.events) == 1
    assert reg_rec.events[0].index == 0
    assert reg_rec.events[0].event_kind == "registered_nominal"
    assert reg_rec.events[0].prev_event_sha256 == "GENESIS"
    assert reg_rec.claim["numerical_only"] is True
    assert reg_rec.claim["experimental_validation_tier"] == "UNVALIDATED"
    assert reg_rec.claim["absolute_fatigue_life_claimed"] is False

    ok, errs = verify_specimen_twin_record(reg_rec.document())
    assert ok, errs
    assert load_specimen_twin_record(ledger_path) == reg_rec

    # Returned document() must be deep-copied
    doc_copy = reg_rec.document()
    doc_copy["claim"]["numerical_only"] = False
    doc_copy["events"][0]["summary"]["manufacturing_metadata"]["lot"] = "MUTATED"
    assert reg_rec.claim["numerical_only"] is True
    assert reg_rec.events[0].summary["manufacturing_metadata"]["lot"] == "LOT-42"

    # 2. Append as-built inspection report
    inspected_rec = create_or_update_specimen_twin(
        ledger_path,
        serial_number="SN-2026-01",
        nominal_geometry_id=report.nominal_geometry_id,
        nominal_brief_sha256=report.nominal_brief_sha256,
        report=report,
        timestamp_utc="2026-01-11T09:30:00Z",
    )
    assert [ev.event_kind for ev in inspected_rec.events] == [
        "registered_nominal",
        "inspection_scan",
        "stiffness_evaluation",
        "fatigue_criticality_ranking",
        "receipt_invalidation",
    ]
    for idx, ev in enumerate(inspected_rec.events):
        assert ev.index == idx
        if idx == 0:
            assert ev.prev_event_sha256 == "GENESIS"
        else:
            assert ev.prev_event_sha256 == inspected_rec.events[idx - 1].event_sha256
    assert inspected_rec.latest_overall_status == report.overall_status
    assert report.stiffness is not None
    assert report.fatigue_criticality is not None
    assert inspected_rec.latest_as_built_stiffness_n_per_mm == pytest.approx(
        report.stiffness.as_built_stiffness_n_per_mm
    )
    assert inspected_rec.latest_fatigue_criticality_index_mpa_sqrt_m == pytest.approx(
        report.fatigue_criticality.specimen_criticality_index_mpa_sqrt_m
    )
    ok, errs = verify_specimen_twin_record(inspected_rec.document())
    assert ok, errs
    assert load_specimen_twin_record(ledger_path) == inspected_rec

    # 3. Record physical tests (calibration stiffness + holdout cyclic)
    tested_1 = record_physical_test_event(
        ledger_path,
        role=CouponRole.CALIBRATION,
        measured_stiffness_n_per_mm=150_000.0,
        measurement_std_n_per_mm=1_500.0,
        fixture_stiffness_n_per_mm=400_000.0,
        notes="Frame A pull test",
        timestamp_utc="2026-01-12T10:00:00Z",
    )
    tested_2 = record_physical_test_event(
        ledger_path,
        role="VALIDATION_HOLDOUT",
        cycles_to_failure=125_000.0,
        stress_amplitude_mpa=140.0,
        load_ratio=-1.0,
        notes="R=-1 holdout cyclic",
        timestamp_utc="2026-01-13T11:00:00Z",
    )
    assert tested_1.physical_tests_recorded == 1
    assert tested_2.physical_tests_recorded == 2
    assert len(tested_2.events) == 7
    assert tested_2.events[-2].event_kind == "physical_test"
    assert tested_2.events[-1].event_kind == "physical_test"
    # Epistemic cap MUST remain UNVALIDATED / numerical_only=True / no fatigue life claim
    assert tested_2.claim["numerical_only"] is True
    assert tested_2.claim["experimental_validation_tier"] == "UNVALIDATED"
    assert tested_2.claim["absolute_fatigue_life_claimed"] is False
    ok, errs = verify_specimen_twin_record(tested_2.document())
    assert ok, errs

    # 4. Refused inspection report (stiffness=None, fatigue_criticality=None) must
    #    record refusal cleanly and clear stale latest stiffness/criticality metrics.
    refused_report = _inspect_specimen(
        tmp_path,
        serial_number="SN-2026-01",
        brief_sha256="b" * 64,
        max_registration_rms_mm=1.0e-12,
    )
    assert refused_report.overall_status == "REFUSED"
    assert refused_report.stiffness is None
    assert refused_report.fatigue_criticality is None

    refused_rec = create_or_update_specimen_twin(
        ledger_path,
        serial_number="SN-2026-01",
        nominal_geometry_id=refused_report.nominal_geometry_id,
        nominal_brief_sha256="b" * 64,
        report=refused_report,
        timestamp_utc="2026-01-14T12:00:00Z",
    )
    assert refused_rec.latest_overall_status == "REFUSED"
    assert refused_rec.latest_as_built_stiffness_n_per_mm is None
    assert refused_rec.latest_fatigue_criticality_index_mpa_sqrt_m is None
    assert refused_rec.nominal_brief_sha256 == "b" * 64
    assert refused_rec.physical_tests_recorded == 2
    assert [ev.event_kind for ev in refused_rec.events[-2:]] == [
        "inspection_scan",
        "receipt_invalidation",
    ]
    ok, errs = verify_specimen_twin_record(refused_rec.document())
    assert ok, errs
    assert load_specimen_twin_record(ledger_path) == refused_rec


def test_serial_sanitization_tamper_detection_and_geometry_conflict_refusal(
    tmp_path: Path,
) -> None:
    from piginot.as_built.ledger import (
        SPECIMEN_TWIN_FILENAME,
        create_or_update_specimen_twin,
        load_specimen_twin_record,
        record_physical_test_event,
        validate_serial_number,
        verify_specimen_twin_record,
    )
    from piginot.as_built.metrology import AsBuiltError

    # 1. Serial-number sanitization
    assert validate_serial_number("SN-001_A.2") == "SN-001_A.2"
    bad_serials: list[Any] = [
        123,
        None,
        "",
        "   ",
        " SN-1",
        "SN-1 ",
        "..",
        "SN..01",
        "a/b",
        "a\\b",
        ".hidden",
        "-dash",
        "SN-1\n",
        "A" * 65,
    ]
    untouched_path = tmp_path / "should_not_exist" / SPECIMEN_TWIN_FILENAME
    for bad in bad_serials:
        with pytest.raises(AsBuiltError):
            validate_serial_number(bad)
        with pytest.raises(AsBuiltError):
            create_or_update_specimen_twin(
                untouched_path,
                serial_number=bad,
                nominal_geometry_id="geom-1",
                nominal_brief_sha256="a" * 64,
            )
    assert not untouched_path.parent.exists()

    with pytest.raises(AsBuiltError):
        create_or_update_specimen_twin(
            untouched_path,
            serial_number="SN-100",
            nominal_geometry_id="   ",
            nominal_brief_sha256="a" * 64,
        )
    with pytest.raises(AsBuiltError):
        create_or_update_specimen_twin(
            untouched_path,
            serial_number="SN-100",
            nominal_geometry_id="geom-1",
            nominal_brief_sha256="",
        )

    # 2. Geometry & serial-number conflict refusal
    report = _inspect_specimen(tmp_path, serial_number="SN-100")
    ledger_path = tmp_path / "SN-100" / SPECIMEN_TWIN_FILENAME
    create_or_update_specimen_twin(
        ledger_path,
        serial_number="SN-100",
        nominal_geometry_id=report.nominal_geometry_id,
        nominal_brief_sha256=report.nominal_brief_sha256,
        report=report,
    )
    with pytest.raises(AsBuiltError, match="serial_number"):
        create_or_update_specimen_twin(
            ledger_path,
            serial_number="SN-OTHER",
            nominal_geometry_id=report.nominal_geometry_id,
            nominal_brief_sha256=report.nominal_brief_sha256,
        )
    with pytest.raises(AsBuiltError, match="nominal_geometry_id"):
        create_or_update_specimen_twin(
            ledger_path,
            serial_number="SN-100",
            nominal_geometry_id="wrong-geom",
            nominal_brief_sha256=report.nominal_brief_sha256,
        )

    mismatched_serial_report = _inspect_specimen(tmp_path, serial_number="SN-999")
    with pytest.raises(AsBuiltError):
        create_or_update_specimen_twin(
            ledger_path,
            serial_number="SN-100",
            nominal_geometry_id=report.nominal_geometry_id,
            nominal_brief_sha256=report.nominal_brief_sha256,
            report=mismatched_serial_report,
        )

    # 3. Physical test argument validation
    with pytest.raises(AsBuiltError):
        record_physical_test_event(
            tmp_path / "missing.json",
            role=CouponRole.CALIBRATION,
            measured_stiffness_n_per_mm=100_000.0,
        )
    with pytest.raises(AsBuiltError):
        record_physical_test_event(
            ledger_path,
            role="INVALID_ROLE",
            measured_stiffness_n_per_mm=100_000.0,
        )
    with pytest.raises(AsBuiltError):
        record_physical_test_event(ledger_path, role=CouponRole.CALIBRATION)
    for kwargs in (
        {"measured_stiffness_n_per_mm": 0.0},
        {"measured_stiffness_n_per_mm": True},
        {"measured_stiffness_n_per_mm": float("nan")},
        {"measured_stiffness_n_per_mm": 100_000.0, "measurement_std_n_per_mm": -1.0},
        {
            "measured_stiffness_n_per_mm": 200_000.0,
            "fixture_stiffness_n_per_mm": 150_000.0,
        },
        {"cycles_to_failure": 0.0},
        {"cycles_to_failure": 1000.0, "stress_amplitude_mpa": -10.0},
        {"cycles_to_failure": 1000.0, "load_ratio": 1.0},
        {"cycles_to_failure": 1000.0, "load_ratio": -1.1},
    ):
        with pytest.raises(AsBuiltError):
            record_physical_test_event(
                ledger_path,
                role=CouponRole.CALIBRATION,
                **kwargs,  # type: ignore[arg-type]
            )

    # 4. Tamper detection (both in-memory verify_specimen_twin_record and disk load)
    valid_doc = load_specimen_twin_record(ledger_path).document()
    assert verify_specimen_twin_record(valid_doc) == (True, ())

    # Non-string key must never raise TypeError
    non_str_doc: dict[Any, Any] = {**valid_doc, 42: "unexpected"}
    ok, errs = verify_specimen_twin_record(non_str_doc)
    assert not ok
    assert any("42" in err for err in errs)

    # Tampered receipt / event / claim / physical count / non-hex digest
    tamper_cases: list[dict[str, Any]] = []

    d_claim = copy.deepcopy(valid_doc)
    d_claim["claim"]["experimental_validation_tier"] = (
        "HOLDOUT_EXPERIMENTALLY_VALIDATED"
    )
    tamper_cases.append(d_claim)

    d_event = copy.deepcopy(valid_doc)
    d_event["events"][1]["summary"]["total_pore_count"] = 9999
    tamper_cases.append(d_event)

    d_chain = copy.deepcopy(valid_doc)
    d_chain["events"][1]["prev_event_sha256"] = "0" * 64
    tamper_cases.append(d_chain)

    d_count = copy.deepcopy(valid_doc)
    d_count["physical_tests_recorded"] = 3
    tamper_cases.append(d_count)

    d_hex = copy.deepcopy(valid_doc)
    d_hex["receipt_sha256"] = valid_doc["receipt_sha256"].upper()
    tamper_cases.append(d_hex)

    d_extra = copy.deepcopy(valid_doc)
    d_extra["unexpected"] = 1
    tamper_cases.append(d_extra)

    for bad_doc in tamper_cases:
        ok, errs = verify_specimen_twin_record(bad_doc)
        assert not ok
        assert errs

    # Disk tamper + malformed JSON
    ledger_path.write_text(json.dumps(d_event), encoding="utf-8")
    with pytest.raises(AsBuiltError):
        load_specimen_twin_record(ledger_path)

    ledger_path.write_text('{"a": 1, "a": 2}', encoding="utf-8")
    with pytest.raises(AsBuiltError):
        load_specimen_twin_record(ledger_path)

    # Non-ASCII events[0].prev_event_sha256 must fail closed without TypeError
    d_non_ascii_genesis = copy.deepcopy(valid_doc)
    d_non_ascii_genesis["events"][0]["prev_event_sha256"] = "GENÉSIS"
    ok, errs = verify_specimen_twin_record(d_non_ascii_genesis)
    assert not ok
    assert any("prev_event_sha256" in err for err in errs)
    ledger_path.write_text(
        json.dumps(d_non_ascii_genesis, ensure_ascii=False), encoding="utf-8"
    )
    with pytest.raises(AsBuiltError):
        load_specimen_twin_record(ledger_path)


def test_as_built_init_lazily_exports_ledger_symbols() -> None:
    code = (
        "import sys, piginot.as_built\n"
        "loaded = set(sys.modules)\n"
        "bad = loaded & {'piginot.as_built.ledger', 'piginot.as_built.mechanics', 'piginot.as_built.metrology', 'torch', 'piginot.fem', 'scipy.sparse'}\n"
        "assert not bad, f'eagerly imported: {sorted(bad)}'\n"
        "fn = piginot.as_built.create_or_update_specimen_twin\n"
        "assert callable(fn)\n"
        "assert 'piginot.as_built.ledger' in sys.modules\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_ledger_brief_hash_match_registered_nominal_audit_and_overflow_guard(
    tmp_path: Path,
) -> None:
    from piginot.as_built.ledger import (
        SPECIMEN_TWIN_FILENAME,
        create_or_update_specimen_twin,
        verify_specimen_twin_record,
    )
    from piginot.as_built.metrology import AsBuiltError

    report = _inspect_specimen(
        tmp_path, serial_number="SN-AUDIT", brief_sha256="a" * 64
    )
    ledger_path = tmp_path / "SN-AUDIT" / SPECIMEN_TWIN_FILENAME

    # Important #7a: mismatched report.nominal_brief_sha256 must raise AsBuiltError
    with pytest.raises(AsBuiltError, match="nominal_brief_sha256"):
        create_or_update_specimen_twin(
            ledger_path,
            serial_number="SN-AUDIT",
            nominal_geometry_id=report.nominal_geometry_id,
            nominal_brief_sha256="c" * 64,
            report=report,
            timestamp_utc="2026-01-10T00:00:00Z",
        )
    assert not ledger_path.exists()

    # Important #7b: updating brief or metadata with report=None appends registered_nominal event
    r0 = create_or_update_specimen_twin(
        ledger_path,
        serial_number="SN-AUDIT",
        nominal_geometry_id=report.nominal_geometry_id,
        nominal_brief_sha256="a" * 64,
        manufacturing_metadata={"lot": "L1"},
        timestamp_utc="2026-01-10T00:00:00Z",
    )
    assert len(r0.events) == 1

    r_noop = create_or_update_specimen_twin(
        ledger_path,
        serial_number="SN-AUDIT",
        nominal_geometry_id=report.nominal_geometry_id,
        nominal_brief_sha256="a" * 64,
        manufacturing_metadata={"lot": "L1"},
        timestamp_utc="2026-01-10T01:00:00Z",
    )
    assert len(r_noop.events) == 1

    r_brief = create_or_update_specimen_twin(
        ledger_path,
        serial_number="SN-AUDIT",
        nominal_geometry_id=report.nominal_geometry_id,
        nominal_brief_sha256="d" * 64,
        timestamp_utc="2026-01-10T02:00:00Z",
    )
    assert len(r_brief.events) == 2
    assert r_brief.events[-1].event_kind == "registered_nominal"
    assert r_brief.events[-1].summary["previous_brief_sha256"] == "a" * 64
    assert r_brief.events[-1].summary["nominal_brief_sha256"] == "d" * 64
    assert verify_specimen_twin_record(r_brief.document()) == (True, ())

    r_meta = create_or_update_specimen_twin(
        ledger_path,
        serial_number="SN-AUDIT",
        nominal_geometry_id=report.nominal_geometry_id,
        nominal_brief_sha256="d" * 64,
        manufacturing_metadata={"machine": "EOS-M290"},
        timestamp_utc="2026-01-10T03:00:00Z",
    )
    assert len(r_meta.events) == 3
    assert r_meta.events[-1].event_kind == "registered_nominal"
    assert r_meta.events[-1].summary["manufacturing_metadata"] == {
        "lot": "L1",
        "machine": "EOS-M290",
    }
    assert verify_specimen_twin_record(r_meta.document()) == (True, ())

    # Minor 3: gigantic int must not raise OverflowError in verify_specimen_twin_record
    huge_doc = copy.deepcopy(r_meta.document())
    huge_doc["latest_as_built_stiffness_n_per_mm"] = 10**400
    huge_doc["latest_fatigue_criticality_index_mpa_sqrt_m"] = 10**400
    ok_h, errs_h = verify_specimen_twin_record(huge_doc)
    assert not ok_h
    assert any("latest_as_built_stiffness_n_per_mm" in e for e in errs_h)
    assert any("latest_fatigue_criticality_index_mpa_sqrt_m" in e for e in errs_h)
