"""Automated pytest gate for Phase 1 Wedge & Viral Proof (W1.4)."""

from __future__ import annotations

from pathlib import Path

from benchmarks.phase_suites.phase_1.run_phase1_gate import run_phase1_gate


def test_phase1_wedge_and_viral_proof_gate_passes(tmp_path: Path) -> None:
    report, json_path, md_path = run_phase1_gate(tmp_path / "phase1_out")
    assert report.all_checks_passed is True
    assert report.gate_passed is True
    assert len(report.validation_checks) == 6
    assert len(report.showcase_artifacts) >= 7
    assert json_path.is_file()
    assert md_path.is_file()
    assert (tmp_path / "phase1_out" / "index.html").is_file()
    assert (tmp_path / "phase1_out" / "showcases" / "mounting_lug_3d.fmb").is_file()
    assert (tmp_path / "phase1_out" / "showcases" / "sum4re_crane_beam.fmb").is_file()
    assert (tmp_path / "phase1_out" / "showcases" / "sbr_6hole_dic.fmb").is_file()
