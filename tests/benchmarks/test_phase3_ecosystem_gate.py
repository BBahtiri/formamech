"""End-to-end test for FormaMech 2.0 Phase 3 Ecosystem Standard Gate (W3.5)."""

from __future__ import annotations

from pathlib import Path

from benchmarks.phase_suites.phase_3.run_phase3_gate import run_phase3_gate


def test_phase3_ecosystem_standard_gate_passes_all_checks(tmp_path: Path) -> None:
    report, detail = run_phase3_gate(output_dir=tmp_path / "phase3_out")
    assert report.gate_passed is True
    assert len(report.validation_checks) == 6
    assert all(c.passed for c in report.validation_checks)
    assert detail["c99_fmi3_efmi"]["zero_heap_verified"] is True
    assert detail["hocbf_contact"]["shielded_violations"] == 0
    assert detail["formahub_crown"]["hub_pull_verified_count"] == 6
    assert detail["formahub_crown"]["crown_enclosure_100pct"] is True
    assert (tmp_path / "phase3_out" / "index.html").exists()
    assert (tmp_path / "phase3_out" / "soft_robot_safety_shield.html").exists()
    assert (tmp_path / "phase3_out" / "formahub_explorer.html").exists()
