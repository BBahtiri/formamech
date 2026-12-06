"""Automated pytest gate for Phase 2 Core Technical Leap (W2.5)."""

from __future__ import annotations

from pathlib import Path

from benchmarks.phase_suites.phase_2.run_phase2_gate import run_phase2_gate


def test_phase2_core_technical_leap_gate_passes(tmp_path: Path) -> None:
    report, json_path, md_path = run_phase2_gate(tmp_path / "phase2_out")
    assert report.all_checks_passed is True
    assert report.gate_passed is True
    assert len(report.validation_checks) == 6
    assert len(report.showcase_artifacts) >= 4
    assert json_path.is_file()
    assert md_path.is_file()
    assert (tmp_path / "phase2_out" / "index.html").is_file()
    assert (tmp_path / "phase2_out" / "turn_the_precision_dial.html").is_file()
    assert (tmp_path / "phase2_out" / "camera_to_digital_twin.html").is_file()
