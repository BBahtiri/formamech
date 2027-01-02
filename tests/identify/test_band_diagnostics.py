"""Tests for band-width and signed-torque identifiability diagnostics."""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import pytest

from piginot.identify.band_diagnostics import (
    BAND_AUDIT_SCOPE,
    BAND_IDENTIFIABILITY_FILENAME,
    BAND_IDENTIFIABILITY_SCHEMA,
    DEFAULT_MAX_INFORMATIVE_BAND_DEG,
    DEFAULT_MAX_INFORMATIVE_BAND_MM,
    DEFAULT_MAX_OUTSIDE_SHARE,
    DEFAULT_MIN_SIGN_SHARE,
    BandIdentifiabilityReport,
    JointBandFinding,
    TorqueAuditSummary,
    audit_band_identifiability,
    inspect_joint_log_torque,
    verify_band_identifiability_report,
)
from piginot.identify.contracts import ObservationError

REPO_ROOT = Path(__file__).resolve().parents[2]
E2E_ROBOT_ARM_CHECK = (
    REPO_ROOT / "docs" / "assets" / "validation" / "e2e_robot_arm_check.json"
)


def _write_csv(path: Path, lines: list[str]) -> Path:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_audit_real_e2e_robot_arm_check_flags_wrist_flex_wide_band_and_missing_motion() -> (
    None
):
    assert E2E_ROBOT_ARM_CHECK.is_file()
    assert BAND_IDENTIFIABILITY_SCHEMA == "formamech.band-identifiability-audit-v1"
    assert (
        BAND_IDENTIFIABILITY_FILENAME
        == "identification/band_identifiability_audit.json"
    )
    assert DEFAULT_MAX_INFORMATIVE_BAND_DEG == 45.0
    assert DEFAULT_MAX_INFORMATIVE_BAND_MM == 10.0
    assert DEFAULT_MAX_OUTSIDE_SHARE == 0.05
    assert DEFAULT_MIN_SIGN_SHARE == 0.05
    assert "not an experimental validation" in BAND_AUDIT_SCOPE.lower()

    report = audit_band_identifiability(report_path=E2E_ROBOT_ARM_CHECK)
    assert isinstance(report, BandIdentifiabilityReport)
    assert report.schema == BAND_IDENTIFIABILITY_SCHEMA
    assert report.overall_status == "COVERAGE_OR_WIDTH_DEFICIENT"
    assert report.torque_audit == TorqueAuditSummary(
        status="not_provided",
        log_format=None,
        joints_audited=(),
        joints_missing_torque=(),
        joints_unidirectional_torque=(),
        minority_sign_share_by_joint={},
    )
    assert "large_amplitude" in report.missing_band_motions
    assert len(report.motions_audited) == 8

    wrist_wide = [
        f
        for f in report.findings
        if f.joint == "wrist_flex" and "UNINFORMATIVE_WIDE" in f.flags
    ]
    assert wrist_wide
    worst_wrist = max(wrist_wide, key=lambda f: f.widest_band)
    assert isinstance(worst_wrist, JointBandFinding)
    assert worst_wrist.widest_band > 170.0
    assert worst_wrist.outside_share == pytest.approx(0.0)
    assert "OUTSIDE_BAND" not in worst_wrist.flags
    assert report.uninformatively_wide_joints[0]["joint"] == "wrist_flex"
    assert report.uninformatively_wide_joints[0]["widest_band"] > 170.0

    rec_text = " ".join(report.recommended_measurements)
    assert "large_amplitude" in rec_text
    assert "wrist_flex" in rec_text
    assert report.claim == {
        "numerical_only": True,
        "experimental_validation_tier": "UNVALIDATED",
        "scope": BAND_AUDIT_SCOPE,
    }

    doc = report.document()
    ok, errors = verify_band_identifiability_report(doc)
    assert ok is True
    assert errors == ()

    tampered = copy.deepcopy(doc)
    tampered["receipt_sha256"] = "0" * 64
    ok_tampered, err_tampered = verify_band_identifiability_report(tampered)
    assert ok_tampered is False
    assert err_tampered

    non_ascii = copy.deepcopy(doc)
    non_ascii["receipt_sha256"] = "é" * 64
    ok_non_ascii, _ = verify_band_identifiability_report(non_ascii)
    assert ok_non_ascii is False

    lone_surrogate = copy.deepcopy(doc)
    lone_surrogate["receipt_sha256"] = "\ud800" * 64
    ok_surrogate, _ = verify_band_identifiability_report(lone_surrogate)
    assert ok_surrogate is False

    bad_claim = copy.deepcopy(doc)
    bad_claim["claim"]["numerical_only"] = False
    ok_claim, _ = verify_band_identifiability_report(bad_claim)
    assert ok_claim is False

    bad_keys: dict[Any, Any] = copy.deepcopy(doc)
    bad_keys[123] = "unexpected"
    ok_keys, err_keys = verify_band_identifiability_report(bad_keys)
    assert ok_keys is False
    assert any("unexpected" in msg for msg in err_keys)


def test_inspect_joint_log_torque_distinguishes_missing_unidirectional_and_bidirectional(
    tmp_path: Path,
) -> None:
    clean_motions = {
        "calm_reach": {
            "share_of_the_run_inside": {"j1": 1.0},
            "widest_band": {"j1": 12.0},
            "largest_off_command": {"j1": 1.5},
        }
    }

    # 1. FormaMech position-only CSV -> missing torque
    pos_only = _write_csv(
        tmp_path / "pos_only.csv",
        [
            "# formamech.joint-log-v1 source=bench",
            "time_s, q_j1_rad",
            "0.00, 0.1",
            "0.01, 0.2",
        ],
    )
    summary_pos = inspect_joint_log_torque(pos_only)
    assert summary_pos.status == "missing"
    assert summary_pos.log_format == "formamech_joint_log"
    assert summary_pos.joints_audited == ("j1",)
    assert summary_pos.joints_missing_torque == ("j1",)
    report_pos = audit_band_identifiability(
        motions=clean_motions, joint_log_path=pos_only
    )
    assert report_pos.overall_status == "CAUSE_UNIDENTIFIABLE"

    # 2. SAGE-style state_motor.csv -> missing torque
    sage_csv = _write_csv(
        tmp_path / "state_motor.csv",
        [
            "timestamp, pos_0, vel_0",
            "0.00, 0.0, 0.5",
            "0.01, 0.005, 0.5",
        ],
    )
    summary_sage = inspect_joint_log_torque(sage_csv)
    assert summary_sage.status == "missing"
    assert summary_sage.log_format == "motor_state_csv"
    assert summary_sage.joints_missing_torque == summary_sage.joints_audited
    report_sage = audit_band_identifiability(
        motions=clean_motions, joint_log_path=sage_csv
    )
    assert report_sage.overall_status == "CAUSE_UNIDENTIFIABLE"

    # 3. FormaMech CSV with 99% positive / 1% negative torque -> unidirectional_only
    uni_rows = ["# formamech.joint-log-v1", "time_s,q_j1_rad,tau_j1_nm"]
    for i in range(99):
        uni_rows.append(f"{i * 0.01:.2f},0.1,2.5")
    uni_rows.append("0.99,0.1,-1.2")
    uni_csv = _write_csv(tmp_path / "unidirectional.csv", uni_rows)
    summary_uni = inspect_joint_log_torque(uni_csv)
    assert summary_uni.status == "unidirectional_only"
    assert summary_uni.log_format == "formamech_joint_log"
    assert summary_uni.joints_missing_torque == ()
    assert summary_uni.joints_unidirectional_torque == ("j1",)
    assert summary_uni.minority_sign_share_by_joint["j1"] == pytest.approx(0.01)
    report_uni = audit_band_identifiability(
        motions=clean_motions, joint_log_path=uni_csv
    )
    assert report_uni.overall_status == "CAUSE_UNIDENTIFIABLE"
    assert any(
        "robotics.design_joint_excitation" in msg
        for msg in report_uni.recommended_measurements
    )

    # 4. FormaMech CSV with bidirectional torque (>= 5% each sign) + narrow clean bands
    bidir_rows = ["time_s,q_j1_rad,tau_j1_nm"]
    for i in range(18):
        bidir_rows.append(f"{i * 0.01:.2f},0.1,2.0")
    for i in range(18, 20):
        bidir_rows.append(f"{i * 0.01:.2f},-0.1,-2.0")
    bidir_csv = _write_csv(tmp_path / "bidirectional.csv", bidir_rows)
    summary_bidir = inspect_joint_log_torque(bidir_csv)
    assert summary_bidir.status == "present"
    assert summary_bidir.joints_missing_torque == ()
    assert summary_bidir.joints_unidirectional_torque == ()
    assert summary_bidir.minority_sign_share_by_joint["j1"] == pytest.approx(0.1)

    report_bidir = audit_band_identifiability(
        motions=clean_motions, joint_log_path=bidir_csv
    )
    assert report_bidir.overall_status == "INFORMATIVE_AND_IDENTIFIABLE"
    ok, errors = verify_band_identifiability_report(report_bidir.document())
    assert ok is True
    assert errors == ()


def test_prismatic_mm_units_rad_m_conversions_and_status_precedence(
    tmp_path: Path,
) -> None:
    pos_only = _write_csv(
        tmp_path / "pos_only.csv",
        [
            "time_s,q_slider_mm,q_rail_m,q_arm_rad",
            "0.0,1.0,0.01,0.1",
            "0.1,2.0,0.02,0.2",
        ],
    )
    motions = {
        "m_ok_rail": {
            "share_of_the_run_inside": {"slider": 1.0, "rail": 1.0, "arm": 0.90},
            "widest_band": {"slider": 12.0, "rail": 0.008, "arm": 1.0},
            "largest_off_command": {"slider": 0.5, "rail": 0.001, "arm": 0.2},
        },
        "m_wide_rail": {
            "share_of_the_run_inside": {"rail": 1.0},
            "widest_band": {"rail": 0.015},
        },
        "m_missing": {"no_band": True},
    }
    report = audit_band_identifiability(
        motions=motions,
        expected_motions=("m_ok_rail", "m_wide_rail", "m_missing", "m_absent"),
        joint_log_path=pos_only,
        joint_units={"slider": "mm", "rail": "m", "arm": "rad"},
        max_informative_band_deg=45.0,
        max_informative_band_mm=10.0,
    )

    # Precedence: CAUSE_UNIDENTIFIABLE beats COVERAGE_OR_WIDTH_DEFICIENT,
    # while every band list stays populated.
    assert report.overall_status == "CAUSE_UNIDENTIFIABLE"
    assert report.torque_audit.status == "missing"
    assert report.missing_band_motions == ("m_absent", "m_missing")
    assert len(report.outside_band_joints) == 1
    assert report.outside_band_joints[0]["joint"] == "arm"
    assert report.outside_band_joints[0]["outside_share"] == pytest.approx(0.10)

    by_key = {(f.motion, f.joint): f for f in report.findings}
    assert by_key[("m_ok_rail", "slider")].band_unit == "mm"
    assert by_key[("m_ok_rail", "slider")].threshold == 10.0
    assert "UNINFORMATIVE_WIDE" in by_key[("m_ok_rail", "slider")].flags

    assert by_key[("m_ok_rail", "rail")].band_unit == "mm"
    assert by_key[("m_ok_rail", "rail")].widest_band == pytest.approx(8.0)
    assert "UNINFORMATIVE_WIDE" not in by_key[("m_ok_rail", "rail")].flags

    assert by_key[("m_wide_rail", "rail")].band_unit == "mm"
    assert by_key[("m_wide_rail", "rail")].widest_band == pytest.approx(15.0)
    assert "UNINFORMATIVE_WIDE" in by_key[("m_wide_rail", "rail")].flags

    assert by_key[("m_ok_rail", "arm")].band_unit == "deg"
    assert by_key[("m_ok_rail", "arm")].widest_band == pytest.approx(180.0 / math.pi)
    assert by_key[("m_ok_rail", "arm")].threshold == 45.0
    assert by_key[("m_ok_rail", "arm")].flags == ("OUTSIDE_BAND", "UNINFORMATIVE_WIDE")

    assert len(report.uninformatively_wide_joints) == 3
    ok, errors = verify_band_identifiability_report(report.document())
    assert ok is True
    assert errors == ()


def test_input_validation_rejects_invalid_arguments(tmp_path: Path) -> None:
    with pytest.raises(ObservationError):
        audit_band_identifiability()

    with pytest.raises(ObservationError):
        audit_band_identifiability(
            motions={},
            max_informative_band_deg=True,  # type: ignore[arg-type]
        )

    with pytest.raises(ObservationError):
        audit_band_identifiability(motions={}, max_informative_band_mm=0.0)

    with pytest.raises(ObservationError):
        audit_band_identifiability(motions={}, max_outside_share=1.5)

    with pytest.raises(ObservationError):
        audit_band_identifiability(motions={}, min_sign_share=0.6)

    with pytest.raises(ObservationError):
        audit_band_identifiability(
            motions={},
            joint_units={"j1": "km"},  # type: ignore[dict-item]
        )

    bad_csv = _write_csv(tmp_path / "bad.csv", ["time_s,foo,bar", "0.0,1.0,2.0"])
    with pytest.raises(ObservationError):
        inspect_joint_log_torque(bad_csv)


def test_generic_csv_ignores_non_position_suffixes_and_torque_metadata(
    tmp_path: Path,
) -> None:
    # (a) Generic CSV with pos_0, pos_0_vel, torque_0 -> present (pos_0_vel ignored)
    vel_csv = _write_csv(
        tmp_path / "generic_vel.csv",
        [
            "timestamp, pos_0, pos_0_vel, torque_0",
            "0.00, 0.0, 0.5, 1.5",
            "0.01, 0.1, 0.5, -1.5",
        ],
    )
    summary_vel = inspect_joint_log_torque(vel_csv)
    assert summary_vel.status == "present"
    assert summary_vel.log_format == "motor_state_csv"
    assert summary_vel.joints_audited == ("0",)
    assert summary_vel.joints_missing_torque == ()

    # (b1) Generic CSV with pos_0, torque_limit -> missing (torque_limit ignored)
    limit_only_csv = _write_csv(
        tmp_path / "generic_limit_only.csv",
        [
            "timestamp, pos_0, torque_limit, torque_max, tau_ref",
            "0.00, 0.0, 10.0, 10.0, 1.0",
            "0.01, 0.1, 10.0, 10.0, -1.0",
        ],
    )
    summary_limit_only = inspect_joint_log_torque(limit_only_csv)
    assert summary_limit_only.status == "missing"
    assert summary_limit_only.log_format == "motor_state_csv"
    assert summary_limit_only.joints_audited == ("0",)
    assert summary_limit_only.joints_missing_torque == ("0",)

    # (b2) Generic CSV with pos_0, torque_0, torque_limit -> present with ("0",)
    with_limit_csv = _write_csv(
        tmp_path / "generic_with_limit.csv",
        [
            "timestamp, pos_0, torque_0, torque_limit",
            "0.00, 0.0, 2.0, 10.0",
            "0.01, 0.1, -2.0, 10.0",
        ],
    )
    summary_with_limit = inspect_joint_log_torque(with_limit_csv)
    assert summary_with_limit.status == "present"
    assert summary_with_limit.log_format == "motor_state_csv"
    assert summary_with_limit.joints_audited == ("0",)
    assert summary_with_limit.joints_missing_torque == ()

    # (c) Metadata / non-position columns must not invent phantom joints.
    for filename, header in (
        ("err_col.csv", "timestamp, pos_0, torque_0, pos_0_error"),
        ("mode_col.csv", "timestamp, q_0, torque_0, joint_mode"),
        ("cmd_col.csv", "timestamp, pos_0, torque_0, pos_0_cmd"),
    ):
        csv_path = _write_csv(
            tmp_path / filename,
            [header, "0.00, 0.0, 2.0, 1.0", "0.01, 0.1, -2.0, 1.0"],
        )
        summary = inspect_joint_log_torque(csv_path)
        assert summary.status == "present", filename
        assert summary.log_format == "motor_state_csv", filename
        assert summary.joints_audited == ("0",), filename
        assert summary.joints_missing_torque == (), filename

    # (d) Mixed FormaMech position header + generic torque header matches joint.
    for filename, header in (
        ("mixed_prefix.csv", "time_s, q_j1_rad, torque_j1"),
        ("mixed_suffix.csv", "time_s, q_j1_rad, j1_torque"),
        ("mixed_tau.csv", "time_s, q_j1_rad, tau_j1"),
        ("mixed_effort.csv", "time_s, q_j1_rad, effort_j1"),
    ):
        mixed_csv = _write_csv(
            tmp_path / filename,
            [header, "0.00, 0.0, 2.0", "0.01, 0.1, -2.0"],
        )
        summary_mixed = inspect_joint_log_torque(mixed_csv)
        assert summary_mixed.status == "present", filename
        assert summary_mixed.log_format == "formamech_joint_log", filename
        assert summary_mixed.joints_audited == ("j1",), filename
        assert summary_mixed.joints_missing_torque == (), filename

    # (e) Mixed-type joint keys do not raise TypeError in sorting.
    mixed_keys_motions: dict[str, dict[str, Any]] = {
        "m": {
            "share_of_the_run_inside": {"j1": 1.0, 123: 1.0},
            "widest_band": {"j1": 10.0, 123: 10.0},
        }
    }
    with pytest.raises(ObservationError):
        audit_band_identifiability(motions=mixed_keys_motions)
