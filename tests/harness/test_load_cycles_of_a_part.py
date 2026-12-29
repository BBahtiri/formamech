"""A load that comes again: stated once in the brief, and counted by every step after it."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from piginot.certify.load_cycles import LoadCycles
from piginot.geometry.mesh3d import make_brick_tet4_mesh
from piginot.harness import FormaMechAgentHarness, HarnessBudget
from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace

S355 = "Structural steel S355"
FACES = [
    {"face_tag": "face-0001", "role": "clamped"},
    {"face_tag": "face-0002", "role": "loaded", "force_n": [0, 0, -500]},
]
OFTEN = {"planned_cycles": 2.0e6, "load_ratio": -1.0}


def _brief(**more: Any) -> dict[str, Any]:
    return {
        "workspace_dir": "box",
        "faces": FACES,
        "material": {"preset": "steel-s355"},
        "safety_factor_target": 2.0,
        **more,
    }


def _ok(h: FormaMechAgentHarness, capability: str, **args: Any) -> dict[str, Any]:
    env = h.invoke(capability, {"workspace_dir": "box", **args})
    assert env.ok, env.error_message
    return dict(env.result)


@pytest.fixture(scope="module")
def box(tmp_path_factory: pytest.TempPathFactory) -> FormaMechAgentHarness:
    h = FormaMechAgentHarness(
        tmp_path_factory.mktemp("cycles"), budget=HarnessBudget(max_fem_solves=80)
    )
    _ok(h, "cad.generate_sample_3d", template="box", mesh_size_mm=8.0)
    return h


def test_the_brief_keeps_its_hash_without_load_cycles(
    box: FormaMechAgentHarness,
) -> None:
    once = _ok(box, "cad.set_design_brief_3d", **_brief())
    assert "load_cycles" not in once["brief"]
    often = _ok(box, "cad.set_design_brief_3d", **_brief(load_cycles=OFTEN))
    assert often["brief"]["load_cycles"]["planned_cycles"] == 2.0e6
    assert often["brief"]["brief_sha256"] != once["brief"]["brief_sha256"]


def test_a_material_without_fatigue_data_is_asked_for_it(
    box: FormaMechAgentHarness,
) -> None:
    resin = {
        "name": "my resin",
        "youngs_modulus_mpa": 3000.0,
        "poisson_ratio": 0.35,
        "allowable_von_mises_mpa": 40.0,
    }
    env = box.invoke(
        "cad.set_design_brief_3d", _brief(material=resin, load_cycles=OFTEN)
    )
    assert not env.ok and "no fatigue data" in str(env.error_message)


def test_the_check_compares_with_what_the_material_takes_for_all_cycles(
    box: FormaMechAgentHarness,
) -> None:
    def checked(**more: Any) -> dict[str, Any]:
        _ok(box, "cad.set_design_brief_3d", **_brief(**more))
        return _ok(
            box,
            "certify.check_part_3d",
            held_out=False,
            peak_check="never",
            sensitivities="never",
        )

    once, often = checked(), checked(load_cycles=OFTEN)
    limit = LoadCycles.of(OFTEN, S355).bearable_mpa
    assert limit < 355.0
    assert often["requirement"]["limit_mpa"] == pytest.approx(limit)
    assert "limit_mpa" not in once["requirement"]
    (first,), (again,) = once["scenarios"], often["scenarios"]
    assert again["safety_factor"] == pytest.approx(
        first["safety_factor"] * limit / 355.0
    )
    assert "cycles_until_crack" not in first
    assert again["cycles_until_crack"] > 2.0e6
    assert any("2 million load cycles" in r for r in often["reasons"])
    assert "S-N curve" in often["claim"]["scope"]


def test_a_life_from_an_estimated_curve_says_so(box: FormaMechAgentHarness) -> None:
    def warned(load_cycles: dict[str, Any] | None) -> list[str]:
        more = {} if load_cycles is None else {"load_cycles": load_cycles}
        _ok(box, "cad.set_design_brief_3d", **_brief(**more))
        checked = _ok(
            box,
            "certify.check_part_3d",
            held_out=False,
            peak_check="never",
            sensitivities="never",
        )
        return [w for w in checked["warnings"] if "from the tensile strength" in w]

    measured = {
        "ultimate_tensile_mpa": 500.0,
        "fatigue_strength_coeff_mpa": 900.0,
        "fatigue_strength_exp": -0.09,
    }
    # The curve of a preset material is an estimate, so it is said once.
    (said,) = warned(OFTEN)
    assert "not measured" in said and "factor of about 3" in said
    assert warned({**OFTEN, **measured}) == []
    assert warned(None) == []


def test_the_ranking_counts_cycles_and_an_adopted_part_keeps_them(
    box: FormaMechAgentHarness,
) -> None:
    _ok(box, "cad.set_design_brief_3d", **_brief(load_cycles=OFTEN))
    ranked = _ok(
        box,
        "design.rank_candidates_3d",
        families=[{"family": "parametric-holed-block", "count": 1}],
        mesh_size_mm=8.0,
        held_out=False,
        peak_check="never",
        rank_by="safety_factor",
    )
    lives = [c["cycles_until_crack"] for c in ranked["candidates"]]
    assert lives == sorted(lives, reverse=True)
    made = next(c for c in ranked["candidates"] if c["source"] == "family")
    adopted = _ok(box, "design.adopt_candidate_3d", candidate_id=made["candidate_id"])
    kept = Workbench3DWorkspace(box.workspace_root / adopted["workspace_dir"])
    from piginot.ui.workbench_3d.brief_3d import load_design_brief

    loaded = load_design_brief(kept)
    assert loaded is not None and loaded[0].load_cycles is not None
    assert loaded[0].load_cycles.as_stated() == OFTEN


def test_a_contract_on_the_life_asks_the_brief_how_often_first(
    box: FormaMechAgentHarness,
) -> None:
    _ok(box, "cad.set_design_brief_3d", **_brief())
    window = [{"qoi": "cycles_until_crack", "min": 1.0e6}]
    env = box.invoke(
        "cad.set_requirement_contract_3d",
        {"workspace_dir": "box", "requirements": window},
    )
    assert not env.ok and "how often the load comes" in str(env.error_message)


def test_words_state_the_cycles_and_the_contract_holds_them(
    box: FormaMechAgentHarness,
) -> None:
    _ok(box, "cad.set_design_brief_3d", **_brief())
    said = "Has to take 1 million load cycles, fully reversed. Mass at most 900 g."
    read = _ok(box, "cad.propose_brief_from_text", text=said)
    assert read["proposed_brief"]["load_cycles"] == {
        "planned_cycles": 1.0e6,
        "load_ratio": -1.0,
    }
    life = {r["qoi"]: r for r in read["proposed_contract"]["requirements"]}
    assert life["cycles_until_crack"]["min"] == 1.0e6
    assert box.invoke("cad.set_design_brief_3d", read["proposed_brief"]).ok
    # Said again without a number, the cycles of the brief stay.
    again = _ok(box, "cad.propose_brief_from_text", text="Aluminium 7075 instead.")
    assert again["proposed_brief"]["load_cycles"]["planned_cycles"] == 1.0e6


def test_words_about_an_unknown_material_leave_the_cycles_out_and_ask(
    box: FormaMechAgentHarness,
) -> None:
    read = _ok(
        box,
        "cad.propose_brief_from_text",
        text=(
            "E = 3 GPa, nu 0.35, allowable 40 MPa, left end clamped, 5 N down at the "
            "right end, 10000 cycles."
        ),
    )
    assert "load_cycles" not in read["draft_brief"]
    assert any("load cycles were left out" in q for q in read["questions"])


@pytest.fixture(scope="module")
def worn(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """A bar that breaks, with its cycles in the brief and nothing said in the call."""
    root: Path = tmp_path_factory.mktemp("worn")
    h = FormaMechAgentHarness(root, budget=HarnessBudget(max_fem_solves=20))
    Workbench3DWorkspace(h.workspace_root / "box").import_canonical_mesh(
        make_brick_tet4_mesh(40.0, 10.0, 10.0, 8, 2, 2), source="test"
    )
    out: dict[str, Any] = {"h": h}
    faces = [
        {"face_tag": "x_min", "role": "clamped"},
        {"face_tag": "x_max", "role": "loaded", "force_n": [0, 0, -500]},
    ]
    cycles = {"planned_cycles": 1.0e4, "load_ratio": 0.1}
    _ok(
        h,
        "cad.set_design_brief_3d",
        faces=faces,
        material={"preset": "aluminium-6061-t6"},
        load_cycles=cycles,
    )
    _ok(
        h,
        "cad.set_requirement_contract_3d",
        requirements=[{"qoi": "cycles_to_break", "min": 1.0e4}],
    )
    out["life"] = _ok(h, "multiphysics.solve_fatigue_life_3d", max_nodes=2_500)
    out["contract"] = _ok(h, "certify.evaluate_contract_3d")["evaluation"]
    return out


def test_the_fatigue_solve_takes_the_cycles_of_the_brief(worn: dict[str, Any]) -> None:
    settings = worn["life"]["settings"]
    assert settings["planned_cycles"] == 1.0e4
    assert settings["load_ratio"] == 0.1
    assert settings["sn_curve_source"].startswith("estimate: uniform material law")
    # The curve of the brief is an estimate, and the result says so here too.
    (said,) = [w for w in worn["life"]["warnings"] if "from the tensile strength" in w]
    assert "factor of about 4" in said
    assert "takes_planned_cycles" in worn["life"]["findings"]


def test_the_solved_life_judges_the_contract(worn: dict[str, Any]) -> None:
    (row,) = worn["contract"]["requirements"]
    found = worn["life"]["findings"]
    assert row["status"] in ("MET", "UNPROVEN", "VIOLATED")
    if found["cycles_to_break"] is not None:
        assert row["value"] == pytest.approx(found["cycles_to_break"])
        assert row["status"] == (
            "MET" if found["cycles_to_break"] >= 1.0e4 else "VIOLATED"
        )
    receipts = worn["contract"]["evidence"]["result_receipts"]
    assert receipts == {"fatigue_life": worn["life"]["receipt_sha256"]}
    # Another load needs another solve.
    h = worn["h"]
    env = h.invoke(
        "multiphysics.solve_fatigue_life_3d",
        {"workspace_dir": "box", "max_nodes": 2_500, "load_ratio": -1.0},
    )
    assert env.ok, env.error_message
    (row,) = _ok(h, "certify.evaluate_contract_3d")["evaluation"]["requirements"]
    assert row["status"] == "MISSING" and "other load cycles" in row["reason"]
