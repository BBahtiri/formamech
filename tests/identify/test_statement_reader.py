"""The statement reader on the 40-statement set, and on phrasings it must not guess at."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from piginot.identify.statement import brief_matches, read_statement

DATA = json.loads(
    (Path(__file__).parent / "data" / "statements_v0.json").read_text(encoding="utf-8")
)
BAR: list[dict[str, Any]] = DATA["parts"]["bar"]
LUG: list[dict[str, Any]] = DATA["parts"]["lug"]


def _score(wording: str) -> tuple[int, int, list[str]]:
    exact = 0
    silent: list[str] = []
    for case in DATA["cases"]:
        doc = read_statement(case["wordings"][wording], DATA["parts"][case["part"]])
        ok = brief_matches(doc["proposed_brief"], case["expected"])
        exact += int(ok)
        if not ok and doc["status"] == "COMPLETE":
            silent.append(case["case_id"])
    return exact, len(DATA["cases"]), silent


@pytest.mark.parametrize("wording", ["a", "b"])
def test_statement_set_is_read_exactly(wording: str) -> None:
    exact, total, silent = _score(wording)
    # Gate G1: at least 90 % exact on the held-out wording, and never a wrong brief
    # reported as complete.
    assert exact / total >= 0.9, f"{exact}/{total}"
    assert silent == []


def test_every_value_shows_the_words_it_came_from() -> None:
    text = DATA["cases"][0]["wordings"]["a"]
    doc = read_statement(text, BAR)
    assert doc["status"] == "COMPLETE"
    for f in doc["findings"]:
        start, end = f["span"]
        assert text[start:end] == f["text"]
    fields = {f["field"] for f in doc["findings"]}
    assert {"clamped", "load", "material"} <= fields


@pytest.mark.parametrize(
    ("text", "status", "hint"),
    [
        (
            "The bracket is made of aluminium and holds a 3 kN load.",
            "INSUFFICIENT",
            "held",
        ),
        (
            "Clamped at the left end. 500 N at the right end. S355.",
            "INSUFFICIENT",
            "direction",
        ),
        (
            "Left end fixed; a 2 kN load at 30 degrees on the right end; S355.",
            "INSUFFICIENT",
            "angle",
        ),
        (
            "Left end fixed, 50 N·m torque on the right end, 6061-T6.",
            "INSUFFICIENT",
            "moment",
        ),
        (
            "Left face fixed. Right face: 10 kN/m distributed load down. S355.",
            "INSUFFICIENT",
            "per length",
        ),
        ("Left end clamped, 1 kN down at the right end.", "INSUFFICIENT", "made of"),
        (
            "Steel bracket clamped at the left, 2 kN down at the free end.",
            "NEEDS_CONFIRMATION",
            "S355",
        ),
        (
            "Left end fixed, right end 1,500 N down, S355",
            "NEEDS_CONFIRMATION",
            "thousands",
        ),
        (
            "Left end fixed, 200 N down at the right end and 300 N up, S355.",
            "NEEDS_CONFIRMATION",
            "added",
        ),
        (
            "S355 lug pinned at the left hole, 800 N to the right on the right hole.",
            "NEEDS_CONFIRMATION",
            "pin",
        ),
    ],
)
def test_it_asks_or_flags_instead_of_guessing(
    text: str, status: str, hint: str
) -> None:
    part = LUG if "hole" in text else BAR
    doc = read_statement(text, part)
    assert doc["status"] == status
    said = " ".join([*doc["questions"], *doc["assumptions"]])
    assert hint in said


def test_every_number_with_a_unit_is_used_or_reported() -> None:
    doc = read_statement("Left end fixed. 400 N. Right end 200 N down. S355.", BAR)
    assert doc["status"] != "COMPLETE"
    assert "400 N" in " ".join(doc["unused_quantities"]) or "400" in " ".join(
        doc["assumptions"]
    )


def test_stress_values_go_to_the_material_unless_called_a_pressure() -> None:
    doc = read_statement(
        "S355 steel (yield 355 MPa) bar with 2 MPa pressure on the top face, left end fixed.",
        BAR,
    )
    faces = {f["face_tag"]: f for f in doc["proposed_brief"]["faces"]}
    assert faces["face-0006"]["pressure_mpa"] == 2.0
    assert doc["proposed_brief"]["material"]["allowable_von_mises_mpa"] == 355.0


@pytest.mark.parametrize(
    ("words", "planned", "ratio"),
    [
        ("has to take 1 million load cycles", 1.0e6, None),
        ("2e6 cycles", 2.0e6, None),
        ("10^7 stress cycles, fully reversed", 1.0e7, -1.0),
        ("500,000 repetitions at a load ratio of 0.1", 5.0e5, 0.1),
        ("1.5 million cycles, R = -0.5", 1.5e6, -0.5),
        ("2 million cycles, with an inner radius R = 0.5 mm", 2.0e6, None),
        ("300k load cycles back and forth", 3.0e5, -1.0),
    ],
)
def test_how_often_the_load_comes_is_read(
    words: str, planned: float, ratio: float | None
) -> None:
    text = f"S355, left end fixed, 2 kN down at the right end, {words}."
    doc = read_statement(text, BAR)
    cycles = doc["proposed_brief"]["load_cycles"]
    assert cycles["planned_cycles"] == pytest.approx(planned)
    assert cycles.get("load_ratio") == ratio
    # Nothing said about the way back is an assumption, not a fact.
    assert ("between zero" in " ".join(doc["assumptions"])) == (ratio is None)
    for f in doc["findings"]:
        assert text[slice(*f["span"])] == f["text"]
    # The load itself is read as before.
    loads = [f for f in doc["proposed_brief"]["faces"] if f["role"] == "loaded"]
    assert [f["force_n"] for f in loads] == [[0.0, 0.0, -2000.0]]


def test_a_load_that_comes_once_states_no_cycles() -> None:
    doc = read_statement("S355, left end fixed, 3 times 500 N down at the right.", BAR)
    assert "load_cycles" not in doc["proposed_brief"]


def test_explicit_material_numbers() -> None:
    doc = read_statement(
        "Left end clamped, right end 500 N downward, E = 200 GPa, nu 0.29, yield 250 MPa, safety factor 1.8.",
        BAR,
    )
    assert doc["status"] == "COMPLETE"
    assert doc["proposed_brief"]["material"] == {
        "youngs_modulus_mpa": 200000.0,
        "poisson_ratio": 0.29,
        "allowable_von_mises_mpa": 250.0,
    }
    assert doc["proposed_brief"]["safety_factor_target"] == 1.8


def test_empty_or_huge_statements_are_refused() -> None:
    with pytest.raises(ValueError):
        read_statement("   ", BAR)
    with pytest.raises(ValueError):
        read_statement("x" * 20001, BAR)
