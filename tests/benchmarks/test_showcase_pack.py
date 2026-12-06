"""Unit tests for the ADR-207 Dual-Purpose ShowcasePack & extended dataset registry (W0.5)."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from piginot.benchmarks.external_data import DATASET_REGISTRY, LicenseTier
from piginot.benchmarks.showcase_pack import (
    SHOWCASE_PACK_SCHEMA,
    ShowcaseArtifactRecord,
    ShowcasePackReport,
    ShowcasePhase,
    ValidationCheckResult,
    validate_dataset_license_policy,
    verify_showcase_pack_document,
)


def test_extended_dataset_registry_contains_tier_a_formamech2_corpora() -> None:
    expected_tier_a = (
        "sum4re-crane-beam-fos",
        "carpiuc-mortar-fracture",
        "cnrs-sbr-6hole-dic",
        "ippt-pan-polymer-dic",
        "softfrac-biaxial-elastomers",
        "cadgenbench",
        "nist-ambench",
        "matr-attia-clo",
    )
    for key in expected_tier_a:
        assert key in DATASET_REGISTRY
        assert DATASET_REGISTRY[key].license_tier is LicenseTier.TIER_A_COMMERCIAL_CLEAN


def test_license_policy_enforces_tier_a_and_blocks_tier_c_or_sharealike_weights() -> (
    None
):
    specs = validate_dataset_license_policy(
        ("sum4re-crane-beam-fos", "nist-ambench"), for_shipped_weights=True
    )
    assert len(specs) == 2

    with pytest.raises(PermissionError, match="Tier C"):
        validate_dataset_license_policy(("simjeb",))

    with pytest.raises(PermissionError, match="Tier B ShareAlike"):
        validate_dataset_license_policy(("euclid-dic",), for_shipped_weights=True)

    with pytest.raises(KeyError):
        validate_dataset_license_policy(("not-registered-dataset",))


def test_showcase_pack_report_round_trip_and_tamper_detection(tmp_path: Path) -> None:
    card_path = tmp_path / "card.html"
    card_path.write_text("<html><body>Passport</body></html>", encoding="utf-8")

    datasets = validate_dataset_license_policy(
        ("sum4re-crane-beam-fos", "nist-ambench", "matr-attia-clo")
    )
    report = ShowcasePackReport(
        pack_id="phase0-spine",
        phase=ShowcasePhase.PHASE_0,
        layers_covered=("L0", "L1", "L4", "L5"),
        title="Phase 0 Architectural Spine Showcase",
        datasets=datasets,
        validation_checks=(
            ValidationCheckResult(
                check_id="fmb_v2_roundtrip",
                description="Deterministic .fmb v2.0 archive & OCI layout verification",
                passed=True,
                metric_name="mutant_detection_rate",
                metric_value=1.0,
                threshold="== 1.0",
                epistemic_scope="artifact_integrity",
            ),
        ),
        showcase_artifacts=(
            ShowcaseArtifactRecord.from_file(
                artifact_id="passport-card",
                kind="html_card",
                file_path=card_path,
                root_dir=tmp_path,
                title="60-Second Tamper-Proof Passport Card",
                how_to_view="Open card.html in any browser and click Simulate 1-Byte Tamper.",
            ),
        ),
    )

    assert report.gate_passed is True
    json_path, md_path = report.write_summary(tmp_path / "out")
    assert json_path.is_file()
    assert md_path.is_file()

    doc = report.document()
    assert doc["schema"] == SHOWCASE_PACK_SCHEMA
    ok, errs = verify_showcase_pack_document(doc)
    assert ok is True and errs == ()

    tampered = copy.deepcopy(doc)
    tampered["validation_checks"][0]["metric_value"] = 0.5
    ok_bad, errs_bad = verify_showcase_pack_document(tampered)
    assert ok_bad is False
    assert any("receipt_sha256 mismatch" in e for e in errs_bad)
