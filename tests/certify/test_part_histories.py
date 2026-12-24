"""What a saved fatigue life or breaking load proves, and when it proves nothing."""

from __future__ import annotations

import math
from typing import Any

import pytest

from piginot.certify.load_cycles import LoadCycles
from piginot.certify.part_histories import NoAnswer, history_receipt, solved_value

CYCLES = LoadCycles.of({"planned_cycles": 1.0e6}, "Structural steel S355")
BRIEF: dict[str, Any] = {
    "brief_sha256": "b" * 64,
    "material": {"name": "my alloy"},
    "load_cycles": CYCLES.document(),
}


def saved(findings: dict[str, Any], **changed: Any) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "design_brief_sha256": BRIEF["brief_sha256"],
        "findings": findings,
        "settings": {
            "load_factor": 1.0,
            "load_ratio": 0.0,
            "ultimate_tensile_mpa": CYCLES.curve.ultimate_tensile_mpa,
        },
        "wall_time_s": 3.0,
    }
    doc |= changed
    doc["receipt_sha256"] = history_receipt(doc)
    return doc | {"workspace_dir": "part", "states": [{"id": "last"}]}


def life(findings: dict[str, Any], **changed: Any) -> tuple[float, bool]:
    found = solved_value("cycles_to_break", saved(findings, **changed), BRIEF)
    return found.value, found.at_least


def test_a_solve_that_ended_early_proves_only_what_it_reached() -> None:
    assert life({"cycles_to_break": 4.0e5}) == (4.0e5, False)
    assert life({"never_breaks": True}) == (math.inf, False)
    reached = {"cycles_to_break": None, "cycles_until_crack": 2.0e5}
    assert life(reached | {"cycles_solved": 3.0e5}) == (3.0e5, True)
    assert life(reached | {"cycles_solved": None}) == (2.0e5, True)
    with pytest.raises(NoAnswer, match="before its first answer"):
        life({})


@pytest.mark.parametrize(
    ("changed", "why"),
    [
        ({"design_brief_sha256": "a" * 64}, "changed after"),
        ({"design_brief_sha256": None}, "another material"),
        ({"settings": {"load_factor": 0.5}}, "0.5 times the load"),
        ({"settings": {"load_ratio": -1.0}}, "other load cycles"),
        ({"settings": {"ultimate_tensile_mpa": 900.0}}, "another S-N curve"),
    ],
)
def test_the_life_counts_only_for_the_part_and_the_brief_as_they_are(
    changed: dict[str, Any], why: str
) -> None:
    with pytest.raises(NoAnswer, match=why) as caught:
        life({"never_breaks": True}, **changed)
    assert caught.value.solved_again_helps


def test_an_edited_result_and_a_missing_one_prove_nothing() -> None:
    doc = saved({"cycles_to_break": 4.0e5})
    doc["findings"]["cycles_to_break"] = 9.0e9
    with pytest.raises(NoAnswer, match="edited"):
        solved_value("cycles_to_break", doc, BRIEF)
    with pytest.raises(NoAnswer, match="edited"):
        solved_value("cycles_to_break", {"schema": "unreadable"}, BRIEF)
    with pytest.raises(NoAnswer, match="not solved yet"):
        solved_value("cycles_to_break", None, BRIEF)


def test_the_breaking_load_is_a_lower_bound_until_the_peak_is_passed() -> None:
    def breaks(**findings: Any) -> tuple[float, bool]:
        found = solved_value("breaking_load_factor", saved(findings), BRIEF)
        return found.value, found.at_least

    assert breaks(highest_load_factor=2.4, highest_load_known=True) == (2.4, False)
    assert breaks(highest_load_factor=2.4, highest_load_known=False) == (2.4, True)
    with pytest.raises(NoAnswer, match="before its first answer"):
        breaks(highest_load_factor=None)


def test_a_metal_that_yields_first_has_no_breaking_load_to_rely_on() -> None:
    steel = BRIEF | {"material": {"name": "Structural steel S355"}}
    torn = saved({"highest_load_factor": 9.0, "highest_load_known": True})
    for result, brief in (
        (None, steel),
        (torn, steel),
        (saved(torn["findings"], settings={"crack_model": "ductile"}), BRIEF),
    ):
        with pytest.raises(NoAnswer, match="not verified yet") as caught:
            solved_value("breaking_load_factor", result, brief)
        assert not caught.value.solved_again_helps
