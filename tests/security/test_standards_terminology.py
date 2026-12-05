"""Compliance tests for draft SAE ARP6983 / EUROCAE ED-324 terminology & legacy aliases."""

from __future__ import annotations

import re
from pathlib import Path

from piginot.bounds.conformal_3d import (
    ARP6983_ED324_ASSESSMENT_SCHEMA,
    ARP6983_ED324_STANDARD_STATUS,
    AS6983_ASSESSMENT_SCHEMA,
    Conformal3DCalibrator,
    Conformal3DDevSample,
    Conformal3DQoiCalibration,
    verify_arp6983_ed324_holdout_coverage,
    verify_as6983_holdout_coverage,
)
from piginot.qualify.external import VVUQ70_NON_CERTIFICATION_STATEMENT

ROOT = Path(__file__).resolve().parents[2]


def test_user_facing_docs_cite_draft_arp6983_ed324_never_finalized_as6983() -> None:
    targets = [
        ROOT / "README.md",
        ROOT / "CITATION.cff",
        *sorted((ROOT / "docs").glob("*.md")),
    ]
    forbidden = re.compile(r"\b(?:SAE\s+)?AS6983\b")
    offenders: list[str] = []
    for path in targets:
        text = path.read_text(encoding="utf-8")
        if forbidden.search(text):
            offenders.append(path.relative_to(ROOT).as_posix())
    assert not offenders, f"Found deprecated 'AS6983' label in docs: {offenders}"


def test_arp6983_schema_emits_draft_metadata_and_reads_legacy_as6983_json() -> None:
    assert "ARP6983" in VVUQ70_NON_CERTIFICATION_STATEMENT
    assert "ED-324" in VVUQ70_NON_CERTIFICATION_STATEMENT
    assert verify_arp6983_ed324_holdout_coverage is verify_as6983_holdout_coverage

    dev = [
        Conformal3DDevSample(
            case_id=f"d{i}",
            predicted_qois={"vm": 10.0 + i * 0.1},
            true_qois={"vm": 10.2 + i * 0.1},
        )
        for i in range(25)
    ]
    rec = Conformal3DCalibrator.fit("bhash", dev, qoi_units={"vm": "MPa"}, alpha=0.1)
    assess = rec.evaluate({"vm": 11.0}).document()
    assert assess["schema"] == ARP6983_ED324_ASSESSMENT_SCHEMA
    assert assess["legacy_schema_alias"] == AS6983_ASSESSMENT_SCHEMA
    assert assess["standard_status"] == ARP6983_ED324_STANDARD_STATUS

    # Legacy serialized JSON with only `as6983_upper_quantile` must still round-trip
    qoi_doc = rec.qoi_calibrations["vm"].document()
    assert "arp6983_ed324_upper_quantile" in qoi_doc
    legacy_doc = {
        k: v for k, v in qoi_doc.items() if k != "arp6983_ed324_upper_quantile"
    }
    reloaded = Conformal3DQoiCalibration.from_document(legacy_doc)
    assert (
        reloaded.as6983_upper_quantile
        == rec.qoi_calibrations["vm"].as6983_upper_quantile
    )
