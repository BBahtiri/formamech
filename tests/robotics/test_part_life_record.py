"""The record of a part's runs: what adds up, what it says, and that nobody changed it."""

from __future__ import annotations

from typing import Any

import pytest

from piginot.robotics.part_life_record import intact, retired, sealed, totals
from piginot.robotics.part_life_used import MOST_HOURS

SPREAD = {"eight_of_ten_within": [0.25, 4.0]}


def _entry(damage: float, **other: Any) -> dict[str, Any]:
    return {
        "times": 1.0,
        "duration_s": 3600.0,
        "damage": damage,
        "damage_range": [0.5 * damage, 2.0 * damage],
        "node": 7,
        "plane": 0,
        "peak_mpa": 50.0,
        **other,
    }


def test_runs_add_up_and_the_hours_left_follow() -> None:
    life = totals([_entry(0.001, times=10.0), _entry(0.01)], SPREAD, 276.0)
    assert life["used"] == pytest.approx(0.02) and life["hours"] == 11.0
    assert life["shares"] == [0.5, 0.5]
    assert life["used_range"] == pytest.approx([0.01 / 4.0, 0.04 / 0.25])
    assert life["hours_left"] == pytest.approx(11.0 / 0.02 - 11.0)
    assert life["hours_left_range"] == pytest.approx(
        [11.0 / 0.16 - 11.0, 11.0 / 0.0025 - 11.0]
    )
    assert life["state"] == "fine"


def test_places_that_differ_do_not_add_up_at_the_least_end() -> None:
    here, there = _entry(0.01), _entry(0.01, node=8)
    same = totals([here, here], SPREAD, 276.0)["used_range"]
    apart = totals([here, there], SPREAD, 276.0)["used_range"]
    assert apart[0] == pytest.approx(0.5 * same[0]) and apart[1] == same[1]


def test_a_run_over_the_allowable_stress_asks_for_a_look_at_the_part() -> None:
    assert totals([_entry(1e-9, peak_mpa=300.0)], SPREAD, 276.0)["state"] == "inspect"
    assert totals([_entry(0.5, peak_mpa=300.0)], SPREAD, 276.0)["state"] == "replace"


def test_a_new_part_has_used_nothing() -> None:
    life = totals([], SPREAD, 276.0)
    assert (life["state"], life["used"], life["hours"]) == ("fine", 0.0, 0.0)
    assert life["hours_left_range"] == [MOST_HOURS, MOST_HOURS]


def test_a_changed_record_is_noticed() -> None:
    entry = _entry(0.01)
    record = sealed(
        {
            "schema": "formamech.part-life-record-v1",
            "part": {"mesh_sha256": "ab"},
            "entries": [entry],
            "life": totals([entry], SPREAD, 276.0),
        }
    )
    assert intact(record) and sealed(record) == record
    assert not intact({**record, "entries": []})
    assert not intact({**record, "schema": "other"})
    kept = retired(record)
    assert (kept["runs"], kept["used"], kept["mesh_sha256"]) == (1, 0.01, "ab")
