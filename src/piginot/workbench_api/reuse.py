"""Read-only cost curves for the revision reuse gate view.

Uses the same ``reuse_decision`` the ``governance.decide_reuse`` capability
uses, so the picture and the recorded decision can never disagree. It writes
nothing; recording a decision goes through the capability (and its ledger).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from piginot.verification.amortization import (
    ReuseCosts,
    RevisionKind,
    reuse_decision,
)

_MAX_POINTS = 120


def _geomspace(lo: float, hi: float, n: int) -> list[float]:
    if n < 2 or hi <= lo:
        return [lo]
    step = (math.log(hi) - math.log(lo)) / (n - 1)
    out = sorted({float(round(math.exp(math.log(lo) + i * step))) for i in range(n)})
    return [q for q in out if q >= 1.0]


def reuse_curves(
    costs: Mapping[str, Any],
    *,
    revision: str,
    expected_queries: float,
    max_queries: float = 100_000.0,
    points: int = 60,
) -> dict[str, Any]:
    """Total seconds per option over a query range, the winner per point, and
    the decision at ``expected_queries``."""
    reuse_costs = ReuseCosts(**{k: v for k, v in costs.items()})
    kind = RevisionKind(revision)
    n = max(2, min(int(points), _MAX_POINTS))
    queries = _geomspace(1.0, max(float(max_queries), 2.0), n)
    series: dict[str, list[float]] = {}
    winners: list[str] = []
    for q in queries:
        d = reuse_decision(reuse_costs, revision=kind, expected_queries=q)
        winners.append(d.option.value)
        for name, total in d.option_seconds.items():
            series.setdefault(name, []).append(float(total))
    decision = reuse_decision(
        reuse_costs, revision=kind, expected_queries=float(expected_queries)
    )
    return {
        "queries": queries,
        "series": series,
        "winner": winners,
        "decision": decision.document(),
    }
