"""Whether error bands still hold, counted on solves that were made after they were measured.

A band says that at least a stated share of cases lies within it. That was measured once.
Later solves can show that it is no longer true: the solver was changed, or the calibration
was one of the few that promise too much. Here the later cases are counted, those outside
of a band among them, and weighed against the promise.

The weight is an e-value: what a bet against the promise is worth after the cases seen so
far, when it started at one. While the promise is true it passes ``n`` with a probability of
at most ``1 / n``, however often one looks and whenever one stops (Ville's inequality; Ramdas
et al., Statistical Science 38, 2023). A p-value for a fixed number of cases would not allow
to check again and again.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Final

from piginot.bounds.conformal import _alpha, _count, _log_beta
from piginot.contracts import canonical_json_bytes

BAND_CHECKS_SCHEMA: Final = "formamech.band-checks-v1"
BAND_CHECKS_FILE: Final = "band_checks.json"
#: How often bands that hold may be called broken, or the other way round, over all checks.
MISTAKES: Final = 0.05


def _binomial(ks: Iterable[int], n: int, p: float) -> float:
    """``P(X in ks)`` for the count of ``n`` cases that each happen with ``p``."""
    of = math.lgamma(n + 1)
    return math.fsum(
        math.exp(
            of
            - math.lgamma(k + 1)
            - math.lgamma(n - k + 1)
            + k * math.log(p)
            + (n - k) * math.log1p(-p)
        )
        for k in ks
    )


def _bet(outside: int, checked: int, alpha: float) -> tuple[int, int, float, float]:
    alpha = _alpha(alpha)
    checked = _count(checked, "checked", minimum=0)
    outside = _count(outside, "outside", minimum=0)
    if outside > checked:
        raise ValueError("no more cases can be outside than were checked")
    inside = checked - outside
    log = _log_beta(outside + 1, inside + 1)
    log -= outside * math.log(alpha) + inside * math.log(1.0 - alpha)
    # A thousand misses in a row would be more than a float holds.
    return outside, checked, alpha, math.exp(min(log, 700.0))


def evidence_of_more_outside(outside: int, checked: int, alpha: float) -> float:
    """What the cases say for a share outside above ``alpha``. An e-value.

    The likelihood of the counts, averaged over every share above ``alpha`` alike, over the
    one at ``alpha``.
    """
    x, n, a, ratio = _bet(outside, checked, alpha)
    return ratio * _binomial(range(x + 1), n + 1, a) / (1.0 - a)


def evidence_of_fewer_outside(outside: int, checked: int, alpha: float) -> float:
    """What the cases say for a share outside below ``alpha``. An e-value."""
    x, n, a, ratio = _bet(outside, checked, alpha)
    return ratio * _binomial(range(x + 1, n + 2), n + 1, a) / a


def cases_to_confirm(outside: int, checked: int, alpha: float) -> int:
    """How many more cases, all within the band, would confirm it anew."""

    def enough(more: int) -> bool:
        found = evidence_of_fewer_outside(outside, checked + more, alpha)
        return found >= 1.0 / MISTAKES

    if enough(0):
        return 0
    low, high = 0, 16
    while not enough(high):
        low, high = high, 2 * high
    while high - low > 1:
        middle = (low + high) // 2
        low, high = (low, middle) if enough(middle) else (middle, high)
    return high


class CaseSource(StrEnum):
    """Where a checked case comes from. The two are counted apart."""

    #: Drawn evenly from the range the bands were measured for: what they promise.
    RANGE = "range"
    #: Drawn from what the model was asked and answered: what they are used for.
    ASKED = "asked"


class BandStatus(StrEnum):
    #: No case since the bands were measured.
    NOT_CHECKED = "NOT_CHECKED"
    #: Too few cases to say it anew, and nothing against the bands.
    NOTHING_AGAINST = "NOTHING_AGAINST"
    #: The later cases alone confirm the promise of every band.
    CONFIRMED = "CONFIRMED"
    #: More cases outside of a band than its promise allows.
    BROKEN = "BROKEN"


@dataclass(frozen=True, slots=True)
class CheckedCase:
    """One case that was solved after the bands were measured."""

    source: CaseSource
    #: What was solved, so that it can be solved again.
    case: Mapping[str, Any]
    #: How far the answer was off in each band, as the band counts it. ``None`` where there
    #: is no number, which counts as outside.
    gaps: Mapping[str, float | None]
    #: Version of the software that solved it.
    solved_with: str
    #: Tells an asked case from the others.
    key: str = ""

    def document(self) -> dict[str, Any]:
        return {
            "source": self.source.value,
            "case": dict(self.case),
            "gaps": dict(self.gaps),
            "solved_with": self.solved_with,
            "key": self.key,
        }


@dataclass(frozen=True, slots=True)
class BandChecks:
    """Every case that was checked since a set of bands was measured."""

    bands_sha256: str
    coverage: float
    #: Half width of each band, in the unit of the gaps.
    half_widths: Mapping[str, float]
    cases: tuple[CheckedCase, ...] = ()
    #: How the checks of bands before these ended.
    earlier: tuple[Mapping[str, Any], ...] = ()

    def __post_init__(self) -> None:
        _alpha(1.0 - self.coverage)
        if not self.half_widths:
            raise ValueError("there are no bands to check")
        for one in self.cases:
            if set(one.gaps) != set(self.half_widths):
                raise ValueError("a checked case must have a gap for every band")

    @property
    def alpha(self) -> float:
        """The share of cases that may be outside of a band."""
        return round(1.0 - self.coverage, 12)

    def of(self, source: CaseSource) -> tuple[CheckedCase, ...]:
        return tuple(c for c in self.cases if c.source is source)

    def is_outside(self, case: CheckedCase, band: str) -> bool:
        gap = case.gaps[band]
        return gap is None or gap > self.half_widths[band]

    def outside(self, band: str, source: CaseSource) -> int:
        return sum(self.is_outside(c, band) for c in self.of(source))

    @property
    def broken(self) -> tuple[tuple[str, CaseSource], ...]:
        """The bands that no longer hold, and on which cases."""
        # Each band is looked at on two kinds of cases, and one mistake would be enough.
        needed = len(self.half_widths) * len(CaseSource) / MISTAKES
        return tuple(
            (band, source)
            for band in self.half_widths
            for source in CaseSource
            if evidence_of_more_outside(
                self.outside(band, source), len(self.of(source)), self.alpha
            )
            >= needed
        )

    @property
    def more_to_confirm(self) -> int:
        """Cases from the range, all within the bands, that would confirm every band anew."""
        drawn = len(self.of(CaseSource.RANGE))
        return max(
            cases_to_confirm(self.outside(band, CaseSource.RANGE), drawn, self.alpha)
            for band in self.half_widths
        )

    @property
    def status(self) -> BandStatus:
        if self.broken:
            return BandStatus.BROKEN
        if not self.cases:
            return BandStatus.NOT_CHECKED
        if self.more_to_confirm == 0:
            return BandStatus.CONFIRMED
        return BandStatus.NOTHING_AGAINST

    def with_case(self, case: CheckedCase) -> BandChecks:
        return dataclasses.replace(self, cases=(*self.cases, case))

    def first(self, count: int) -> BandChecks:
        """The checks as they were after ``count`` cases."""
        return dataclasses.replace(self, cases=self.cases[:count])

    def summary(self) -> dict[str, Any]:
        """The counts, for whoever reads an answer or a passport."""
        return {
            "bands_sha256": self.bands_sha256,
            "status": self.status.value,
            "coverage": self.coverage,
            "checked": {s.value: len(self.of(s)) for s in CaseSource},
            "outside": {
                s.value: sum(
                    any(self.is_outside(c, b) for b in self.half_widths)
                    for c in self.of(s)
                )
                for s in CaseSource
            },
            "more_to_confirm": self.more_to_confirm,
        }

    def by_band(self) -> list[dict[str, Any]]:
        broken = {band for band, _ in self.broken}
        found = []
        for band, half_width in self.half_widths.items():
            gaps = [c.gaps[band] for c in self.cases]
            found.append(
                {
                    "band": band,
                    "half_width": half_width,
                    "largest_gap": max(
                        (g for g in gaps if g is not None), default=None
                    ),
                    "outside": {s.value: self.outside(band, s) for s in CaseSource},
                    "broken": band in broken,
                }
            )
        return found

    def document(self) -> dict[str, Any]:
        doc = {
            "schema": BAND_CHECKS_SCHEMA,
            "bands_sha256": self.bands_sha256,
            "coverage": self.coverage,
            "half_widths": dict(self.half_widths),
            "cases": [c.document() for c in self.cases],
            "earlier": [dict(e) for e in self.earlier],
        }
        return {**doc, "checks_sha256": _sha256(doc)}

    @property
    def sha256(self) -> str:
        return str(self.document()["checks_sha256"])

    @classmethod
    def from_document(cls, doc: Mapping[str, Any]) -> BandChecks:
        """Refused when it was changed."""
        body = {k: v for k, v in doc.items() if k != "checks_sha256"}
        if doc.get("schema") != BAND_CHECKS_SCHEMA:
            raise ValueError("these are no band checks of this version")
        if doc.get("checks_sha256") != _sha256(body):
            raise ValueError("the band checks do not have the hash they give")
        return cls(
            bands_sha256=str(body["bands_sha256"]),
            coverage=float(body["coverage"]),
            half_widths={str(k): float(v) for k, v in body["half_widths"].items()},
            cases=tuple(
                CheckedCase(**{**c, "source": CaseSource(c["source"])})
                for c in body["cases"]
            ),
            earlier=tuple(body["earlier"]),
        )

    def save(self, folder: Path) -> Path:
        path = folder / BAND_CHECKS_FILE
        text = json.dumps(self.document(), indent=2, sort_keys=True, allow_nan=False)
        partial = path.with_suffix(".json.partial")
        partial.write_text(text + "\n", encoding="utf-8")
        partial.replace(path)
        return path

    @classmethod
    def load(cls, folder: Path) -> BandChecks | None:
        path = folder / BAND_CHECKS_FILE
        if not path.is_file():
            return None
        return cls.from_document(json.loads(path.read_text(encoding="utf-8")))

    @classmethod
    def go_on(
        cls,
        folder: Path,
        *,
        bands_sha256: str,
        coverage: float,
        half_widths: Mapping[str, float],
    ) -> BandChecks:
        """The checks of these bands so far. Those of bands before them become a line."""
        kept = cls.load(folder)
        if kept is not None and kept.bands_sha256 == bands_sha256:
            return kept
        earlier: tuple[Mapping[str, Any], ...] = ()
        if kept is not None:
            earlier = (*kept.earlier, kept.summary()) if kept.cases else kept.earlier
        return cls(bands_sha256, float(coverage), dict(half_widths), earlier=earlier)


def _sha256(doc: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json_bytes(doc)).hexdigest()


__all__ = (
    "BAND_CHECKS_FILE",
    "BAND_CHECKS_SCHEMA",
    "BandChecks",
    "BandStatus",
    "CaseSource",
    "CheckedCase",
    "cases_to_confirm",
    "evidence_of_fewer_outside",
    "evidence_of_more_outside",
)
