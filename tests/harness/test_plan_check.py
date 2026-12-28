"""The typed capability graph and the plan check (``discover.check_plan``, dry-run inputs)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from piginot.harness import FormaMechAgentHarness, HarnessBudget
from piginot.harness.artifacts import (
    BUILTIN_ARTIFACT_IO,
    KIND_INFO,
    ArtifactKind,
    apply_builtin_artifact_io,
    producers_of,
)
from piginot.harness.catalog import build_default_registry
from piginot.harness.registry import CapabilityRegistry
from tests.harness_helpers import register_undeclared


@pytest.fixture
def harness(tmp_path: Path) -> FormaMechAgentHarness:
    return FormaMechAgentHarness(tmp_path, budget=HarnessBudget(max_fem_solves=8))


def _plan(h: FormaMechAgentHarness, *steps: tuple[str, dict[str, Any]]) -> Any:
    env = h.invoke(
        "discover.check_plan",
        {"steps": [{"capability": c, "arguments": a} for c, a in steps]},
    )
    assert env.ok, env.error_message
    return env.result


def _need(report: Any, step: int, kind: str) -> dict[str, Any]:
    row = next(n for n in report["steps"][step - 1]["needs"] if n["kind"] == kind)
    assert isinstance(row, dict)
    return row


def test_every_declared_capability_exists_and_every_input_has_a_source() -> None:
    reg = build_default_registry()
    for name in BUILTIN_ARTIFACT_IO:
        spec, _ = reg.get(name)
        assert spec.needs is not None and spec.produces is not None, name
    for kind, info in KIND_INFO.items():
        # A kind is either made by some capability or a file the user supplies.
        assert producers_of(reg, kind) or info.workspace_file is None, kind


def test_a_declaration_for_an_unknown_capability_is_an_error() -> None:
    with pytest.raises(KeyError, match="unknown capability"):
        apply_builtin_artifact_io(CapabilityRegistry())


def test_describe_shows_needs_and_produces() -> None:
    doc = build_default_registry().describe("certify.check_part_3d")
    assert [n["kind"] for n in doc["artifacts"]["needs"]] == [
        "part_mesh",
        "design_brief",
        "loads_and_supports",
        "requirement_contract",
        "taught_solver",
        # What the credibility table of the check cites.
        "part_answers",
        "answer_checks",
        "sensor_twin",
        "part_life_record",
    ]
    # All but the first two are read when they are there and never block the call.
    assert [n.get("side_input", False) for n in doc["artifacts"]["needs"]] == [
        False,
        False,
        *[True] * 7,
    ]
    assert [p["kind"] for p in doc["artifacts"]["produces"]] == [
        "part_check",
        "credibility_passport",
    ]
    # Reading nothing is a declaration too; a plugin that says nothing has none.
    reg = build_default_registry()
    assert reg.describe("optimize.topology_simp_3d")["artifacts"] == {
        "needs": [],
        "produces": [],
    }
    assert reg.describe(register_undeclared(reg))["artifacts"] is None


def test_the_brief_to_closure_chain_is_ready_when_built_in_order(
    harness: FormaMechAgentHarness,
) -> None:
    report = _plan(
        harness,
        ("cad.generate_sample_3d", {"template": "box"}),
        ("cad.set_design_brief_3d", {"faces": [], "material": {}}),
        ("cad.set_requirement_contract_3d", {"requirements": []}),
        ("certify.check_part_3d", {}),
        ("certify.close_contract_3d", {}),
    )
    assert report["verdict"] == "READY", report["problems"]
    assert _need(report, 4, "design_brief") == {
        **_need(report, 4, "design_brief"),
        "status": "planned",
        "from_step": 2,
    }
    # Three loads, and the peak stress on three finer meshes.
    assert report["fem_solves_planned"] == 6
    assert report["steps"][3]["cumulative_fem_solves"] == 6
    # Nothing ran: no geometry was written and no solve was spent.
    assert not (harness.workspace_root / "study_3d").exists()
    assert harness.fem_solves_used == 0


def test_a_check_before_the_brief_is_blocked_with_the_fix(
    harness: FormaMechAgentHarness,
) -> None:
    report = _plan(
        harness,
        ("cad.generate_sample_3d", {"template": "box"}),
        ("certify.check_part_3d", {}),
    )
    assert report["verdict"] == "BLOCKED"
    row = _need(report, 2, "design_brief")
    assert row["status"] == "missing"
    assert "cad.set_design_brief_3d" in row["made_by"]
    assert any("add cad.set_design_brief_3d" in p for p in report["problems"])


def test_a_new_part_makes_the_old_brief_stale(harness: FormaMechAgentHarness) -> None:
    ws = harness.workspace_root / "study_3d"
    (ws / "geometry_3d").mkdir(parents=True)
    (ws / "geometry_3d" / "preview_3d.json").write_text("{}", encoding="utf-8")
    (ws / "design_brief_3d.json").write_text("{}", encoding="utf-8")
    report = _plan(
        harness,
        ("cad.generate_sample_3d", {"template": "box"}),
        ("certify.check_part_3d", {}),
    )
    row = _need(report, 2, "design_brief")
    assert row["status"] == "stale" and row["from_step"] == 1
    assert report["verdict"] == "BLOCKED"


def test_a_brief_set_on_other_geometry_is_stale_on_disk(
    harness: FormaMechAgentHarness,
) -> None:
    ws = harness.workspace_root / "study_3d"
    (ws / "geometry_3d").mkdir(parents=True)
    (ws / "geometry_3d" / "preview_3d.json").write_text(
        json.dumps({"geometry_id": "new"}), encoding="utf-8"
    )
    (ws / "design_brief_3d.json").write_text(
        json.dumps({"geometry_id": "old"}), encoding="utf-8"
    )
    report = _plan(harness, ("certify.check_part_3d", {}))
    assert _need(report, 1, "part_mesh")["status"] == "present"
    brief = _need(report, 1, "design_brief")
    assert brief["status"] == "stale"
    assert "another geometry" in brief["reason"]


def test_the_budget_is_checked_step_by_step(harness: FormaMechAgentHarness) -> None:
    steps = [("cad.generate_sample_3d", {"template": "box"})]
    steps.append(("cad.set_design_brief_3d", {"faces": [], "material": {}}))
    # 9 solves, 8 left
    steps += [("certify.check_part_3d", {"peak_check": "never"})] * 3
    report = _plan(harness, *steps)
    assert [s["budget_ok"] for s in report["steps"]] == [True, True, True, True, False]
    assert report["verdict"] == "BLOCKED" and not report["budget_ok"]
    assert "extend the budget" in report["problems"][-1]


def test_unknown_capability_and_bad_arguments_block(
    harness: FormaMechAgentHarness,
) -> None:
    report = _plan(
        harness,
        ("fem.not_a_thing", {}),
        ("cad.set_design_brief_3d", {"material": {}}),
    )
    assert [s["status"] for s in report["steps"]] == [
        "unknown_capability",
        "invalid_arguments",
    ]
    assert "faces" in report["steps"][1]["argument_error"]


def test_undeclared_steps_are_unchecked_not_ready(
    harness: FormaMechAgentHarness,
) -> None:
    report = _plan(harness, (register_undeclared(harness.registry), {}))
    assert report["verdict"] == "UNCHECKED"
    assert report["steps"][0]["status"] == "undeclared"


def test_a_trained_bundle_becomes_the_session_bundle(
    harness: FormaMechAgentHarness,
) -> None:
    report = _plan(
        harness,
        ("surrogate.predict_parametric_3d", {"parameters": {}}),
        ("surrogate.train_parametric_3d", {"output_dir": "my_bundle"}),
        ("surrogate.predict_parametric_3d", {"parameters": {}}),
        ("surrogate.red_team_3d", {"bundle_dir": "elsewhere"}),
    )
    assert _need(report, 1, "surrogate_bundle_3d")["status"] == "missing"
    planned = _need(report, 3, "surrogate_bundle_3d")
    assert planned["status"] == "planned"
    assert planned["path"] == "my_bundle/bundle.json"
    assert _need(report, 4, "surrogate_bundle_3d")["path"] == "elsewhere/bundle.json"


def test_conditional_and_optional_needs(harness: FormaMechAgentHarness) -> None:
    typed = _plan(harness, ("design.bushing_for_hysteresis", {}))
    assert typed["steps"][0]["needs"] == []
    own = _plan(
        harness, ("design.bushing_for_hysteresis", {"target_source": "project_twin"})
    )
    assert _need(own, 1, "bushing_twin")["status"] == "missing"
    bundled = _plan(harness, ("validate.calibrate_bushing_twin", {}))
    assert bundled["steps"][0]["needs"] == []
    with_csv = _plan(
        harness, ("validate.calibrate_bushing_twin", {"csv_path": "tests.csv"})
    )
    assert _need(with_csv, 1, "hysteresis_test")["status"] == "missing"


def test_a_path_outside_the_project_is_missing(
    harness: FormaMechAgentHarness,
) -> None:
    report = _plan(
        harness,
        ("cad.import_3d", {"step_path": "../../etc/part.step"}),
    )
    row = _need(report, 1, "cad_file")
    assert row["status"] == "missing" and "leaves the project" in row["reason"]


def test_dry_run_reports_its_inputs(harness: FormaMechAgentHarness) -> None:
    env = harness.invoke("certify.check_part_3d", {}, dry_run=True)
    assert env.ok
    inputs = env.result["inputs"]
    assert inputs["ready"] is False
    assert {n["kind"]: n["status"] for n in inputs["needs"]} == {
        "part_mesh": "missing",
        "design_brief": "missing",
    }
    # An undeclared capability's dry run carries no inputs block.
    env = harness.invoke(register_undeclared(harness.registry), {}, dry_run=True)
    assert env.ok and "inputs" not in env.result


def test_next_actions_add_what_the_outputs_make_ready(
    harness: FormaMechAgentHarness,
) -> None:
    from piginot.harness.contracts import CapabilitySpec

    reg = harness.registry
    spec, _ = reg.get("cad.set_design_brief_3d")
    nxt = harness._suggest_next(spec)
    # Curated first, then from the graph; nothing that needs a contract yet.
    assert nxt[0] == "certify.check_part_3d"
    assert "design.rank_candidates_3d" in nxt
    assert "certify.close_contract_3d" not in nxt
    assert len(nxt) <= 8
    undeclared, _ = reg.get(register_undeclared(reg))
    assert isinstance(undeclared, CapabilitySpec)
    assert harness._suggest_next(undeclared)


def test_every_kind_has_a_label() -> None:
    assert set(KIND_INFO) == set(ArtifactKind)
