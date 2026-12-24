"""Candidate ranking and adoption through the agent harness: the path the CLI, MCP and Workbench use."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pytest

from piginot.certify.candidate_ranking import ranking_receipt
from piginot.harness import FormaMechAgentHarness, HarnessBudget
from piginot.harness.contracts import CostClass

BRIEF = {
    "workspace_dir": "box",
    "faces": [
        {"face_tag": "face-0001", "role": "clamped"},
        {"face_tag": "face-0002", "role": "loaded", "force_n": [0, 0, -500]},
    ],
    "material": {"preset": "steel-s355"},
    "safety_factor_target": 1.5,
}


def _harness(tmp_path: Path, solves: int = 60) -> FormaMechAgentHarness:
    h = FormaMechAgentHarness(
        tmp_path / "agent",
        budget=HarnessBudget(
            max_fem_solves=solves, max_dofs=200_000, max_training_epochs=10
        ),
    )
    env = h.invoke(
        "cad.generate_sample_3d",
        {"workspace_dir": "box", "template": "box", "mesh_size_mm": 8.0},
    )
    assert env.ok, env.error_message
    return h


def _with_brief(tmp_path: Path, solves: int = 60) -> FormaMechAgentHarness:
    h = _harness(tmp_path, solves)
    env = h.invoke("cad.set_design_brief_3d", BRIEF)
    assert env.ok, env.error_message
    return h


@pytest.fixture(scope="module")
def ranked(tmp_path_factory: pytest.TempPathFactory):  # type: ignore[no-untyped-def]
    h = _with_brief(tmp_path_factory.mktemp("rank"))
    lb = h.invoke(
        "cad.generate_sample_3d",
        {"workspace_dir": "bracket", "template": "l-bracket", "mesh_size_mm": 8.0},
    )
    assert lb.ok, lb.error_message
    env = h.invoke(
        "design.rank_candidates_3d",
        {
            "workspace_dir": "box",
            "families": [{"family": "parametric-holed-block", "count": 1}],
            "step_paths": ["bracket/geometry_3d/l-bracket.step"],
            "mesh_size_mm": 8.0,
            "held_out": False,
        },
    )
    assert env.ok, env.error_message
    return h, env


def test_capabilities_are_registered_with_honest_costs() -> None:
    from piginot.harness.catalog import build_default_registry
    from piginot.workbench_api.pages import page_for

    reg = build_default_registry()
    rank = reg.get("design.rank_candidates_3d")[0]
    assert rank.cost_class is CostClass.SOLVER_ORACLE
    assert "not an experimental validation" in rank.epistemic_scope.lower()
    adopt = reg.get("design.adopt_candidate_3d")[0]
    assert adopt.cost_class is CostClass.ZERO_SOLVE
    assert page_for("design.rank_candidates_3d") == "design"
    assert page_for("design.adopt_candidate_3d") == "design"


def test_ranking_checks_the_current_part_a_family_variant_and_a_step_file(
    ranked,  # type: ignore[no-untyped-def]
) -> None:
    h, env = ranked
    doc = env.result
    assert doc["schema"] == "formamech.candidate-ranking-3d-v1"
    rows = {c["candidate_id"]: c for c in doc["candidates"]}
    assert set(rows) == {"current", "holed-block-3d-s1-v000", "step-l-bracket"}
    assert {r["source"] for r in rows.values()} == {"current", "family", "step"}
    assert all(r["verdict"] == "PASS" for r in rows.values())
    assert [r["rank"] for r in doc["candidates"]] == [1, 2, 3]
    masses = [r["mass_g"] for r in doc["candidates"]]
    assert masses == sorted(masses)  # lightest first among the passing
    for r in rows.values():
        assert r["safety_factor"] > 1.5
        assert r["held_out_min_sf"] is None  # held-out loads were not asked for
        assert r["n_faces"] >= 6 and 0.0 < r["analytic_face_ratio"] <= 1.0
        assert r["receipt_sha256"]
        # The peak stress of a part that leads is followed onto finer meshes.
        followed = r["peak_status"] != "NOT_CHECKED"
        assert r["fem_solves"] > 2 if followed else r["fem_solves"] == 1
    assert doc["candidates"][0]["peak_status"] == "HOLDS"
    assert doc["summary"]["best_peak_status"] == "HOLDS"
    assert doc["held_out"] is False
    assert any("held-out loads were not run" in w for w in doc["warnings"])
    solves = sum(r["fem_solves"] for r in rows.values())
    assert doc["summary"]["fem_solves"] == solves
    assert doc["summary"]["certified_parts_per_solve"] == pytest.approx(3 / solves)
    assert doc["selectors"]["clamped_sides"] == ["x_min"]
    assert doc["selectors"]["loads"][0]["side"] == "x_max"
    assert env.receipt_sha256 == doc["receipt_sha256"]
    assert "design.adopt_candidate_3d" in env.allowed_next_actions


def test_files_are_written_and_the_receipt_recomputes(
    ranked,  # type: ignore[no-untyped-def]
) -> None:
    h, env = ranked
    root = h.workspace_root
    saved = json.loads((root / env.result["ranking_path"]).read_text())
    assert (
        ranking_receipt(saved)
        == saved["receipt_sha256"]
        == env.result["receipt_sha256"]
    )
    rows = list(
        csv.DictReader((root / env.result["csv_path"]).read_text().splitlines())
    )
    assert [r["candidate_id"] for r in rows] == [
        c["candidate_id"] for c in saved["candidates"]
    ]
    assert float(rows[0]["safety_factor"]) == pytest.approx(
        saved["candidates"][0]["safety_factor"]
    )
    # the STEP file of every variant stays in the project, so it can be taken up later
    family = next(c for c in saved["candidates"] if c["source"] == "family")
    assert (root / family["step_file"]).is_file()
    assert any(p.endswith("ranking.json") for p in env.artifact_paths)


def test_the_current_part_row_is_its_own_certified_check(
    ranked,  # type: ignore[no-untyped-def]
) -> None:
    h, env = ranked
    current = next(
        c for c in env.result["candidates"] if c["candidate_id"] == "current"
    )
    check = h.invoke(
        "certify.check_part_3d", {"workspace_dir": "box", "held_out": False}
    )
    assert check.ok, check.error_message
    nominal = check.result["scenarios"][0]
    assert current["safety_factor"] == pytest.approx(
        nominal["safety_factor"], rel=1e-12
    )
    assert current["peak_von_mises_mpa"] == pytest.approx(
        nominal["stress_for_sf_mpa"], rel=1e-12
    )


def test_adopting_a_candidate_gives_a_workspace_that_checks_to_the_ranked_number(
    ranked,  # type: ignore[no-untyped-def]
) -> None:
    h, env = ranked
    cid = "holed-block-3d-s1-v000"
    row = next(c for c in env.result["candidates"] if c["candidate_id"] == cid)
    adopted = h.invoke(
        "design.adopt_candidate_3d", {"workspace_dir": "box", "candidate_id": cid}
    )
    assert adopted.ok, adopted.error_message
    res: dict[str, Any] = adopted.result
    assert res["mesh_matches_ranking"] is True
    assert res["ranking_receipt_sha256"] == env.result["receipt_sha256"]
    assert len(res["clamped_faces"]) == 1 and len(res["loaded_faces"]) == 1
    assert "certify.check_part_3d" in adopted.allowed_next_actions

    brief = h.invoke("cad.list_faces_3d", {"workspace_dir": res["workspace_dir"]})
    assert brief.ok and brief.result["brief"]["status"] == "present"
    assert "s355" in brief.result["design_brief"]["material"]["name"].lower()

    check = h.invoke(
        "certify.check_part_3d",
        {
            "workspace_dir": res["workspace_dir"],
            "held_out": False,
            "peak_check": "never" if row["peak_status"] == "NOT_CHECKED" else "auto",
        },
    )
    assert check.ok, check.error_message
    assert check.result["verdict"] == "PASS"
    assert check.result["scenarios"][0]["safety_factor"] == pytest.approx(
        row["safety_factor"], rel=1e-9
    )


def test_adopt_refuses_what_it_cannot_stand_behind(
    ranked,  # type: ignore[no-untyped-def]
) -> None:
    h, env = ranked
    current = h.invoke(
        "design.adopt_candidate_3d", {"workspace_dir": "box", "candidate_id": "current"}
    )
    assert not current.ok and "already in the workspace" in (
        current.error_message or ""
    )
    unknown = h.invoke(
        "design.adopt_candidate_3d", {"workspace_dir": "box", "candidate_id": "nope"}
    )
    assert not unknown.ok and unknown.error_code == "INVALID_ARGUMENTS"
    assert "step-l-bracket" in (unknown.error_message or "")

    path = h.workspace_root / env.result["ranking_path"]
    original = path.read_text()
    doc = json.loads(original)
    doc["summary"]["certified_parts"] = 99
    path.write_text(json.dumps(doc))
    try:
        edited = h.invoke(
            "design.adopt_candidate_3d",
            {"workspace_dir": "box", "candidate_id": "step-l-bracket"},
        )
        assert not edited.ok
        assert "receipt does not match" in (edited.error_message or "")
    finally:
        path.write_text(original)


def test_a_brief_is_required(tmp_path: Path) -> None:
    h = _harness(tmp_path)
    env = h.invoke(
        "design.rank_candidates_3d",
        {"workspace_dir": "box", "families": [{"family": "parametric-holed-block"}]},
    )
    assert not env.ok and env.error_code == "RESOURCE_NOT_FOUND"
    assert "design brief" in (env.error_message or "")


def test_a_brief_on_a_curved_face_cannot_rank_other_parts_and_says_why(
    tmp_path: Path,
) -> None:
    h = _harness(tmp_path)
    env = h.invoke(
        "cad.generate_sample_3d",
        {"workspace_dir": "bracket", "template": "l-bracket", "mesh_size_mm": 8.0},
    )
    assert env.ok
    set_brief = h.invoke(
        "cad.set_design_brief_3d",
        {
            "workspace_dir": "bracket",
            "faces": [
                {"face_tag": "face-0001", "role": "clamped"},
                {"face_tag": "face-0007", "role": "loaded", "force_n": [0, 0, -100]},
            ],
            "material": {"preset": "steel-s355"},
        },
    )
    assert set_brief.ok, set_brief.error_message
    out = h.invoke(
        "design.rank_candidates_3d",
        {
            "workspace_dir": "bracket",
            "families": [{"family": "parametric-holed-block", "count": 1}],
            "mesh_size_mm": 8.0,
        },
    )
    assert not out.ok and out.error_code == "INVALID_ARGUMENTS"
    assert "side of the bounding box" in (out.error_message or "")
    assert h.fem_solves_used == 0


def test_asking_for_more_than_the_cap_is_refused_not_cut(tmp_path: Path) -> None:
    h = _with_brief(tmp_path)
    env = h.invoke(
        "design.rank_candidates_3d",
        {
            "workspace_dir": "box",
            "families": [{"family": "parametric-holed-block", "count": 6}],
            "max_candidates": 4,
        },
    )
    assert not env.ok and env.error_code == "INVALID_ARGUMENTS"
    assert "7 candidates requested" in (env.error_message or "")
    nothing = h.invoke(
        "design.rank_candidates_3d", {"workspace_dir": "box", "include_current": False}
    )
    assert not nothing.ok and "nothing to rank" in (nothing.error_message or "")


def test_a_budget_too_small_for_the_first_check_refuses_the_call(
    tmp_path: Path,
) -> None:
    h = _with_brief(tmp_path, solves=2)
    env = h.invoke(
        "design.rank_candidates_3d", {"workspace_dir": "box"}
    )  # 3 solves needed
    assert not env.ok and env.error_code == "BUDGET_OR_RESOURCE_LIMIT"


def test_when_the_budget_ends_midway_the_rest_are_skipped_and_the_run_still_reports(
    tmp_path: Path,
) -> None:
    h = _with_brief(tmp_path, solves=2)
    env = h.invoke(
        "design.rank_candidates_3d",
        {
            "workspace_dir": "box",
            "families": [{"family": "parametric-holed-block", "count": 2}],
            "mesh_size_mm": 8.0,
            "held_out": False,
        },
    )
    assert env.ok, env.error_message
    verdicts = [c["verdict"] for c in env.result["candidates"]]
    assert verdicts.count("PASS") == 2 and verdicts.count("SKIPPED") == 1
    skipped = next(c for c in env.result["candidates"] if c["verdict"] == "SKIPPED")
    assert skipped["rank"] is None and "budget" in skipped["reasons"][0].lower()
    assert env.result["summary"]["fem_solves"] == 2
    assert h.fem_solves_used == 2
