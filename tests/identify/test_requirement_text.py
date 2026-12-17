"""Reading requirement windows from words, and leaving the load case to the statement reader."""

from __future__ import annotations

import pytest

from piginot.identify.requirement_text import blank, read_requirements


def _reqs(text: str) -> dict[str, dict[str, object]]:
    return {r["qoi"]: r for r in read_requirements(text)["requirements"]}


@pytest.mark.parametrize(
    ("text", "lo", "hi"),
    [
        ("static stiffness 180-220 N/mm", 180.0, 220.0),
        ("stiffness between 180 and 220 N/mm", 180.0, 220.0),
        ("stiffness 180 to 220 N/mm", 180.0, 220.0),
        ("stiffness 200 ± 20 N/mm", 180.0, 220.0),
        ("stiffness at least 2 kN/mm", 2000.0, None),
        ("stiffness not below 100 N/mm", 100.0, None),
        ("stiffness at most 300 kN/m", None, 300.0),
    ],
)
def test_stiffness_windows(text: str, lo: float | None, hi: float | None) -> None:
    r = _reqs(text)["stiffness_n_per_mm"]
    assert r["min"] == (pytest.approx(lo) if lo is not None else None)
    assert r["max"] == (pytest.approx(hi) if hi is not None else None)


def test_displacement_and_mass_windows_with_units_and_negation() -> None:
    r = _reqs("It must not move more than 0.5 mm and weigh under 0.15 kg.")
    assert r["max_displacement_mm"]["max"] == pytest.approx(0.5)
    assert r["max_displacement_mm"]["min"] is None
    assert r["mass_g"]["max"] == pytest.approx(150.0)
    assert _reqs("deflection below 300 um")["max_displacement_mm"][
        "max"
    ] == pytest.approx(0.3)


def test_a_load_is_not_a_window() -> None:
    assert (
        read_requirements("carries 50 kg at the top, 2 kN down at the free end")[
            "requirements"
        ]
        == []
    )


def test_evidence_follows_the_words_and_the_strict_default_is_said() -> None:
    fe = read_requirements("stiffness 180-220 N/mm, FE-verified")
    assert fe["requirements"][0]["evidence"] == "FEM"
    assert fe["assumptions"] == []
    held = read_requirements("deflect at most 0.4 mm including the held-out loads")
    assert held["requirements"][0]["evidence"] == "FEM_HELD_OUT"
    cert = read_requirements(
        "stiffness at least 150 N/mm and deflect at most 1 mm, certified"
    )
    ev = {r["qoi"]: r["evidence"] for r in cert["requirements"]}
    assert ev == {
        "stiffness_n_per_mm": "CERTIFIED_BOUND",
        "max_displacement_mm": "FEM_HELD_OUT",
    }
    assert any("stiffness only" in a for a in cert["assumptions"])
    default = read_requirements("deflect at most 0.4 mm")
    assert default["requirements"][0]["evidence"] == "FEM_HELD_OUT"
    assert any("stricter" in a for a in default["assumptions"])
    assert (
        read_requirements("weigh under 150 g")["requirements"][0]["evidence"] == "FEM"
    )


def test_spans_point_into_the_original_words_and_blanking_keeps_offsets() -> None:
    text = "S355 bracket – stiffness 180–220 N/mm, 2 kN down at the right end"
    out = read_requirements(text)
    (a, b) = out["blank_spans"][0]
    assert text[a:b] == out["findings"][0]["text"]
    assert "180–220 N/mm" in out["findings"][0]["text"]
    blanked = blank(text, out["blank_spans"])
    assert len(blanked) == len(text)
    assert "N/mm" not in blanked and "2 kN down" in blanked
