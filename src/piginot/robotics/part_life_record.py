"""What a mounted part has been through: the record that adds up its runs.

One file beside the part (:data:`RECORD_FILE`) keeps an entry for every joint log that was counted
with :mod:`piginot.robotics.part_life_used`: which log, how often the robot did that run, the damage
of one run with its range, and where the range comes from. Damage adds up (Miner), so the sum over
the entries is what the part has used of its life, and the hours of the entries turn it into hours
that are left when the robot goes on like that.

The runs may wear the part at different places. The sum takes them as if they all wore the same one,
which is never too little; the least end of the range adds only those that do.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from typing import Any, Final

from piginot.robotics.part_health import PLANE_NORMALS
from piginot.robotics.part_life_used import (
    PartLoads,
    RunDamage,
    life_summary,
    run_range,
)

RECORD_SCHEMA: Final = "formamech.part-life-record-v1"
RECORD_FILE: Final = "part_life_used.json"
_MOST_DAMAGE: Final = 1.0e9
"""A part is broken at 1. This only keeps the numbers finite."""


def _sha(doc: object) -> str:
    from piginot.contracts.canonical import canonical_json_bytes

    return hashlib.sha256(canonical_json_bytes(doc)).hexdigest()


def range_causes(run: RunDamage, loads: PartLoads) -> list[dict[str, Any]]:
    """What takes the most damage of a run above the one counted, the largest first."""
    base = max(run.damage, 1.0e-300)
    reading = max(run.read_damage[1] / base, 1.0) * run.reading_factor
    reading = min(reading, _MOST_DAMAGE)
    causes = [
        ("slow_log", min(run.shock_factor, _MOST_DAMAGE)),
        ("noisy_log", reading),
        ("softer_mount", min(max(run.softer_mount_damage / base, 1.0), _MOST_DAMAGE)),
    ]
    return [
        {"what": what, "times": float(f"{times:.4g}")}
        for what, times in sorted(causes, key=lambda c: -c[1])
        if times > 1.0 + 1.0e-9
    ]


def run_entry(
    run: RunDamage,
    loads: PartLoads,
    *,
    log: Mapping[str, Any],
    times: float,
    payload: Mapping[str, Any] | None,
    how: Mapping[str, Any],
) -> dict[str, Any]:
    """One counted log. ``log`` says which one it is; ``how`` is what is needed to read it again."""
    least, most = run_range(run)
    return {
        "log": dict(log),
        "times": float(times),
        "payload": None if payload is None else dict(payload),
        "how": dict(how),
        "duration_s": round(loads.dt_s * (len(loads.coefficients) - 1), 6),
        "damage": min(run.damage, _MOST_DAMAGE),
        "damage_range": [min(least, _MOST_DAMAGE), min(most, _MOST_DAMAGE)],
        "range_from": range_causes(run, loads),
        "peak_mpa": round(run.peak_mpa, 6),
        "node": run.node,
        "plane": run.plane,
        "xyz_mm": [round(v, 4) for v in run.xyz_mm],
        "plane_normal": [round(float(v), 4) for v in PLANE_NORMALS[run.plane]],
        "largest_range_mpa": round(run.largest_range_mpa, 6),
        "cycles": run.cycles,
        "stress_jump_rel": round(run.stress_jump_rel, 6),
        "reading": {
            "sample_rate_hz": round(1.0 / loads.dt_s, 6),
            "enough_hz": round(run.enough_hz, 3),
            "imu": loads.uses_imu,
            "longest_window_s": round(loads.longest_window_s, 6),
            "noisy": list(loads.noisy),
            "not_logged": list(loads.not_logged),
        },
    }


def totals(
    entries: Sequence[Mapping[str, Any]],
    spread: Mapping[str, Any],
    allowable_mpa: float,
) -> dict[str, Any]:
    """What the entries used up together, and what is left.

    ``spread`` is :meth:`~piginot.robotics.part_life_used.LifeSpread.document`. A run over the
    allowable stress may have bent the part, which no sum of damage shows: the state is then
    ``inspect``.
    """
    hours = sum(e["times"] * e["duration_s"] for e in entries) / 3600.0
    damage = sum(e["times"] * e["damage"] for e in entries)
    most = sum(e["times"] * e["damage_range"][1] for e in entries)
    places: dict[tuple[int, int], float] = {}
    for e in entries:
        at = (e["node"], e["plane"])
        places[at] = places.get(at, 0.0) + e["times"] * e["damage_range"][0]
    shorter, longer = spread["eight_of_ten_within"]
    least = max(places.values(), default=0.0)
    life = life_summary(damage, least, most, hours, shorter=shorter, longer=longer)
    peak = max((float(e["peak_mpa"]) for e in entries), default=0.0)
    if peak > allowable_mpa and life["state"] != "replace":
        life["state"] = "inspect"
    return {
        **life,
        "peak_mpa": peak,
        "allowable_mpa": allowable_mpa,
        "shares": [
            round(e["times"] * e["damage"] / damage, 6) if damage > 0.0 else 0.0
            for e in entries
        ],
    }


def sealed(record: Mapping[str, Any]) -> dict[str, Any]:
    """The record with the hash over all that is in it."""
    doc = {k: v for k, v in record.items() if k != "record_sha256"}
    return {**doc, "record_sha256": _sha(doc)}


def intact(record: Mapping[str, Any]) -> bool:
    """Whether nobody changed the record after it was written."""
    return record.get("schema") == RECORD_SCHEMA and record.get(
        "record_sha256"
    ) == sealed(record).get("record_sha256")


def retired(record: Mapping[str, Any]) -> dict[str, Any]:
    """What is kept of a part that was replaced."""
    sums = record["life"]
    return {
        "mesh_sha256": record["part"]["mesh_sha256"],
        "runs": len(record["entries"]),
        "hours": sums["hours"],
        "used": sums["used"],
        "used_range": sums["used_range"],
        "record_sha256": record["record_sha256"],
    }


__all__ = (
    "RECORD_FILE",
    "RECORD_SCHEMA",
    "intact",
    "range_causes",
    "retired",
    "run_entry",
    "sealed",
    "totals",
)
