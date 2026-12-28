"""Whether error bands still hold, counted on later solves."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from piginot.bounds.rechecks import (
    BAND_CHECKS_FILE,
    BandChecks,
    BandStatus,
    CaseSource,
    CheckedCase,
    cases_to_confirm,
    evidence_of_fewer_outside,
    evidence_of_more_outside,
)

BANDS = {"peak_mpa": 0.02, "moved_mm": 0.01}


def _case(peak: float | None, moved: float = 0.0, asked: str = "") -> CheckedCase:
    return CheckedCase(
        CaseSource.ASKED if asked else CaseSource.RANGE,
        {"scale": 1.0},
        {"peak_mpa": peak, "moved_mm": moved},
        "test",
        asked,
    )


def _checks(*cases: CheckedCase, coverage: float = 0.9) -> BandChecks:
    return BandChecks("a" * 64, coverage, BANDS, cases)


@pytest.mark.parametrize("alpha", [0.05, 0.1, 0.4])
@pytest.mark.parametrize("n", [0, 1, 7, 60])
def test_a_bet_against_a_true_promise_is_worth_one_on_average(
    n: int, alpha: float
) -> None:
    for bet in (evidence_of_more_outside, evidence_of_fewer_outside):
        mean = sum(
            math.comb(n, x) * alpha**x * (1.0 - alpha) ** (n - x) * bet(x, n, alpha)
            for x in range(n + 1)
        )
        assert mean == pytest.approx(1.0, rel=1.0e-9)


def test_the_bet_by_hand() -> None:
    # One case, outside: the mean of p / 0.1 over p from 0.1 to 1.
    assert evidence_of_more_outside(1, 1, 0.1) == pytest.approx(5.5)
    # One case, inside: the mean of (1 - p) / 0.9 over p from 0 to 0.1.
    assert evidence_of_fewer_outside(0, 1, 0.1) == pytest.approx(0.95 / 0.9)
    assert evidence_of_more_outside(2000, 2000, 0.1) > 1.0e300
    with pytest.raises(ValueError, match="more cases"):
        evidence_of_more_outside(3, 2, 0.1)


def test_looking_after_every_case_rarely_breaks_bands_that_hold() -> None:
    rng = np.random.default_rng(0)
    table = [
        [evidence_of_more_outside(x, n, 0.1) for x in range(n + 1)] for n in range(81)
    ]
    ever = 0
    for _ in range(1000):
        out = np.cumsum(rng.random(80) < 0.1)
        ever += any(table[i + 1][x] >= 20.0 for i, x in enumerate(out))
    assert ever / 1000 <= 0.05


def test_how_many_more_would_confirm() -> None:
    assert cases_to_confirm(0, 0, 0.1) == 43
    assert cases_to_confirm(0, 10, 0.1) == 33
    assert cases_to_confirm(0, 43, 0.1) == 0
    assert cases_to_confirm(1, 10, 0.1) == 65 - 9
    assert evidence_of_fewer_outside(0, 42, 0.1) < 20.0


def test_from_no_check_to_confirmed() -> None:
    assert _checks().status is BandStatus.NOT_CHECKED
    few = _checks(*[_case(0.01)] * 5)
    assert few.status is BandStatus.NOTHING_AGAINST
    assert few.more_to_confirm == 38
    # Loads that were asked say nothing about the range.
    assert _checks(*[_case(0.01, asked="k")] * 43).more_to_confirm == 43
    assert _checks(*[_case(0.01)] * 43).status is BandStatus.CONFIRMED


def test_misses_count_band_by_band_and_break_only_what_they_must() -> None:
    # Two of two could still be chance, with four counts that are looked at.
    assert _checks(*[_case(0.03)] * 2).status is BandStatus.NOTHING_AGAINST
    broken = _checks(*[_case(0.03)] * 3)
    assert broken.status is BandStatus.BROKEN
    assert broken.broken == (("peak_mpa", CaseSource.RANGE),)
    rows = {row["band"]: row for row in broken.by_band()}
    assert rows["peak_mpa"]["broken"] and not rows["moved_mm"]["broken"]
    assert rows["peak_mpa"]["largest_gap"] == 0.03
    assert rows["peak_mpa"]["outside"] == {"range": 3, "asked": 0}
    # A miss of either kind is counted once per case.
    both = _checks(_case(0.03, 0.02), _case(0.0, 0.0), _case(0.03, asked="k"))
    assert both.summary()["outside"] == {"range": 1, "asked": 1}
    # A band as wide as the gap still holds it.
    assert _checks(_case(0.02, 0.01)).summary()["outside"]["range"] == 0


def test_an_answer_without_a_solution_is_outside() -> None:
    checks = _checks(*[_case(None)] * 3)
    assert checks.broken == (("peak_mpa", CaseSource.RANGE),)
    assert checks.by_band()[0]["largest_gap"] is None


def test_the_record_goes_on_and_is_not_changed_by_hand(tmp_path: Path) -> None:
    assert BandChecks.load(tmp_path) is None
    same = {"bands_sha256": "a" * 64, "coverage": 0.9, "half_widths": BANDS}
    checks = BandChecks.go_on(tmp_path, **same).with_case(_case(0.01))  # type: ignore[arg-type]
    path = checks.save(tmp_path)
    assert path.name == BAND_CHECKS_FILE and BandChecks.load(tmp_path) == checks
    assert BandChecks.go_on(tmp_path, **same) == checks  # type: ignore[arg-type]

    other = BandChecks.go_on(
        tmp_path, bands_sha256="b" * 64, coverage=0.8, half_widths=BANDS
    )
    assert other.cases == () and other.earlier[0]["bands_sha256"] == "a" * 64
    assert other.earlier[0]["checked"] == {"range": 1, "asked": 0}

    doc = json.loads(path.read_text("utf-8"))
    doc["cases"] = []
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="hash"):
        BandChecks.load(tmp_path)
    with pytest.raises(ValueError, match="version"):
        BandChecks.from_document({**doc, "schema": "other"})


def test_a_case_needs_a_gap_for_every_band() -> None:
    with pytest.raises(ValueError, match="every band"):
        _checks(CheckedCase(CaseSource.RANGE, {}, {"peak_mpa": 0.0}, "test"))
    with pytest.raises(ValueError, match="no bands"):
        BandChecks("a" * 64, 0.9, {})
