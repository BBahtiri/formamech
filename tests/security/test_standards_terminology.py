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


# Files a user or reviewer reads first: docs, the README and Workbench display text.
_USER_FACING = (
    "README.md",
    "AGENTS.md",
    "CITATION.cff",
    "src/piginot/ui/workbench_3d/showcase_panel.py",
    "src/piginot/governance/plm_dossier.py",
)
_DRAFT_STANDARD = re.compile(r"ARP ?6983|ED-?324", re.IGNORECASE)
# A draft standard can inform a bound, but nothing can pass, comply with or be
# certified against it. "non-certified" is the one allowed form.
_DRAFT_STANDARD_CLAIM = re.compile(
    r"\bPASS(?:ED)?\b|\baligned\b|\bcompliant\b|(?<!non-)\bcertified\b",
    re.IGNORECASE,
)
_ANNEX_IV = re.compile(r"Annex IV", re.IGNORECASE)
# The Annex IV export is a documentation template, never a compliance verdict.
_ANNEX_IV_CLAIM = re.compile(
    r"\bcompliant\b|compliance (?:export|dossier|package)|sign-?off dossier"
    r"|(?<!not a )\bcertification\b|\bcertified\b",
    re.IGNORECASE,
)
_WINDOW = 40


def _user_facing_files() -> list[Path]:
    return [ROOT / name for name in _USER_FACING] + sorted((ROOT / "docs").glob("*.md"))


def _claims_near(standard: re.Pattern[str], claim: re.Pattern[str]) -> list[str]:
    offenders: list[str] = []
    for path in _user_facing_files():
        text = path.read_text(encoding="utf-8")
        for match in standard.finditer(text):
            start = max(0, match.start() - _WINDOW)
            window = text[start : match.end() + _WINDOW]
            found = claim.search(window)
            if found:
                line = text.count("\n", 0, match.start()) + 1
                rel = path.relative_to(ROOT).as_posix()
                offenders.append(f"{rel}:{line}: {found.group()!r} in {window!r}")
    return offenders


def test_draft_arp6983_ed324_is_never_reported_as_passed_or_complied_with() -> None:
    offenders = _claims_near(_DRAFT_STANDARD, _DRAFT_STANDARD_CLAIM)
    assert not offenders, (
        "ARP6983 / ED-324 is an unpublished draft: report the coverage number, "
        "not a PASS / aligned / certified verdict against it:\n" + "\n".join(offenders)
    )


def test_annex_iv_export_is_described_as_a_template_not_compliance() -> None:
    offenders = _claims_near(_ANNEX_IV, _ANNEX_IV_CLAIM)
    assert not offenders, (
        "The EU AI Act Annex IV export is a documentation template; do not call it "
        "a compliance export, sign-off dossier or certification:\n"
        + "\n".join(offenders)
    )


def test_readme_track_table_uses_track_ids_not_future_versions() -> None:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    future = re.findall(r"`v0\.[5-9]`", text)
    assert not future, f"README labels tracks with future version numbers: {future}"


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
