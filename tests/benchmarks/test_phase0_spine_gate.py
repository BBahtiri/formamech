"""End-to-end test executing the Phase 0 Open-Data Validation & Showcase Gate (W0.6)."""

from __future__ import annotations

from pathlib import Path

from benchmarks.phase_suites.phase_0.run_phase0_spine import run_phase0_spine_gate
from piginot.benchmarks.showcase_pack import verify_showcase_pack_document


def test_phase0_open_data_validation_and_showcase_gate(tmp_path: Path) -> None:
    report = run_phase0_spine_gate(tmp_path / "phase0_out")
    assert report.gate_passed is True
    assert report.all_checks_passed is True
    assert len(report.validation_checks) == 6
    assert len(report.showcase_artifacts) >= 4

    ok, errors = verify_showcase_pack_document(report.document())
    assert ok is True
    assert errors == ()
    assert (tmp_path / "phase0_out" / "index.html").is_file()
    assert (tmp_path / "phase0_out" / "phase0-architectural-spine_summary.md").is_file()
