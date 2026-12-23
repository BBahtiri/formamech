"""Measured costs from the harness ledger, used to prefill the reuse gate."""

from __future__ import annotations

import statistics
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from piginot.harness.convergence import is_solved_run

# Which ledger entries measure which cost. Matching is by capability name.
_ROLES: dict[str, Callable[[str, str], bool]] = {
    "fem_seconds": lambda name, cost: (
        name.startswith("fem.solve_") and cost == "SOLVER_ORACLE"
    ),
    "retrain_seconds": lambda name, cost: (
        cost == "TRAINING_JOB" and name.startswith("surrogate.train")
    ),
    "lora_adapt_seconds": lambda name, cost: name.startswith("surrogate.adapt"),
    "inference_seconds": lambda name, cost: name.startswith("surrogate.predict"),
}


def _is_pure_inference(entry: Mapping[str, Any]) -> bool:
    """Certified and exact predictions include a FEM solve, so they are not inference."""
    args = entry.get("arguments")
    mode = args.get("mode") if isinstance(args, Mapping) else None
    return mode in (None, "fast")


def measure_costs(
    entries: Iterable[Mapping[str, Any]],
    cost_class_of: Callable[[str], str],
) -> dict[str, dict[str, Any] | None]:
    """Median wall time per role from the ledger entries of real, solved runs."""
    samples: dict[str, list[tuple[float, str]]] = {role: [] for role in _ROLES}
    for entry in entries:
        if not is_solved_run(entry):
            continue
        name = str(entry.get("capability", ""))
        try:
            wall = float(entry.get("wall_time_s", 0.0))
        except (TypeError, ValueError):
            continue
        if wall <= 0.0:
            continue
        cost = cost_class_of(name)
        for role, matches in _ROLES.items():
            if role == "inference_seconds" and not _is_pure_inference(entry):
                continue
            if matches(name, cost):
                samples[role].append((wall, name))
    out: dict[str, dict[str, Any] | None] = {}
    for role, rows in samples.items():
        if not rows:
            out[role] = None
            continue
        out[role] = {
            "value": float(statistics.median(w for w, _ in rows)),
            "runs": len(rows),
            "capability": rows[-1][1],
        }
    return out
