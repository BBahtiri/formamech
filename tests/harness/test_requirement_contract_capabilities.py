"""Requirement contracts through the agent harness: the path the CLI, MCP and Workbench share."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from piginot.certify.requirement_contract import (
    OpenContractError,
    verify_closure_document,
)
from piginot.harness import FormaMechAgentHarness, HarnessBudget
from piginot.harness.contracts import CostClass

BRIEF = {
    "workspace_dir": "box",
    "faces": [
        {"face_tag": "face-0001", "role": "clamped"},
        {"face_tag": "face-0002", "role": "loaded", "force_n": [0, 0, -500]},
    ],
    "material": {"preset": "steel-s355"},
    "safety_factor_target": 2.0,
}


def _harness(tmp_path: Path) -> FormaMechAgentHarness:
    h = FormaMechAgentHarness(
        tmp_path / "agent",
        budget=HarnessBudget(
            max_fem_solves=40, max_dofs=200_000, max_training_epochs=10
        ),
    )
    env = h.invoke(
        "cad.generate_sample_3d",
        {
            "workspace_dir": "box",
            "template": "box",
            "mesh_size_mm": 7.0,
            "element_type": "tet4",
        },
    )
    assert env.ok, env.error_message
    assert h.invoke("cad.set_design_brief_3d", BRIEF).ok
    return h


def _contract(*reqs: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return {"workspace_dir": "box", "requirements": list(reqs), **extra}


@pytest.fixture(scope="module")
def flow(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Contract set, close refused, part checked, close refused again (certified stiffness unproven), then closed."""
    h = _harness(tmp_path_factory.mktemp("contract"))
    out: dict[str, Any] = {"h": h}
    strict = _contract(
        {"qoi": "max_displacement_mm", "max": 0.05, "evidence": "FEM_HELD_OUT"},
        {"qoi": "stiffness_n_per_mm", "min": 25000, "evidence": "CERTIFIED_BOUND"},
        {"qoi": "mass_g", "max": 200},
    )
    out["set"] = h.invoke("cad.set_requirement_contract_3d", strict)
    out["close_before_check"] = h.invoke(
        "certify.close_contract_3d", {"workspace_dir": "box"}
    )
    try:
        h.complete()
    except OpenContractError as exc:
        out["complete_refused"] = str(exc)
    out["check"] = h.invoke("certify.check_part_3d", {"workspace_dir": "box"})
    out["evaluate"] = h.invoke("certify.evaluate_contract_3d", {"workspace_dir": "box"})
    out["close_straddling"] = h.invoke(
        "certify.close_contract_3d", {"workspace_dir": "box"}
    )
    out["loosen_silently"] = h.invoke(
        "cad.set_requirement_contract_3d",
        _contract(
            {"qoi": "stiffness_n_per_mm", "min": 10000, "evidence": "CERTIFIED_BOUND"}
        ),
    )
    out["replace"] = h.invoke(
        "cad.set_requirement_contract_3d",
        _contract(
            {"qoi": "max_displacement_mm", "max": 0.05, "evidence": "FEM_HELD_OUT"},
            {"qoi": "stiffness_n_per_mm", "min": 10000, "evidence": "FEM_HELD_OUT"},
            {"qoi": "mass_g", "max": 200},
            replace=True,
            change_reason="the person accepted 10 kN/mm proven by FEM",
        ),
    )
    out["close"] = h.invoke("certify.close_contract_3d", {"workspace_dir": "box"})
    out["after_close"] = h.invoke(
        "certify.evaluate_contract_3d", {"workspace_dir": "box"}
    )
    out["complete"] = h.complete()
    return out


def test_capabilities_are_zero_solve_and_honest() -> None:
    from piginot.harness.catalog import build_default_registry

    reg = build_default_registry()
    for name in (
        "cad.set_requirement_contract_3d",
        "certify.evaluate_contract_3d",
        "certify.close_contract_3d",
    ):
        spec = reg.get(name)[0]
        assert spec.cost_class is CostClass.ZERO_SOLVE
        assert (
            "experimental" in spec.epistemic_scope.lower()
            or "proven" in spec.epistemic_scope.lower()
        )
    schema = reg.get("cad.set_requirement_contract_3d")[0].input_schema
    qois = schema["properties"]["requirements"]["items"]["properties"]["qoi"]["x-qois"]
    assert qois["stiffness_n_per_mm"]["unit"] == "N/mm"


def test_closing_without_a_check_is_refused_with_the_next_step(
    flow: dict[str, Any],
) -> None:
    assert flow["set"].ok, flow["set"].error_message
    assert flow["set"].result["evaluation"]["status"] == "OPEN"
    env = flow["close_before_check"]
    assert not env.ok
    assert env.error_code == "CONTRACT_NOT_SATISFIED"
    assert env.allowed_next_actions == ("certify.check_part_3d",)
    assert "no part check" in env.error_message


def test_the_session_cannot_complete_with_an_open_contract(
    flow: dict[str, Any],
) -> None:
    assert "still open" in flow["complete_refused"]


def test_a_check_reports_the_contract_and_a_straddling_interval_blocks_closure(
    flow: dict[str, Any],
) -> None:
    check = flow["check"]
    assert check.ok, check.error_message
    summary = check.result["contract"]
    assert summary["status"] == "OPEN"
    assert "certify.evaluate_contract_3d" in check.allowed_next_actions
    rows = {r["id"]: r for r in flow["evaluate"].result["evaluation"]["requirements"]}
    assert rows["displacement"]["status"] == "MET"
    assert rows["mass"]["status"] == "MET"
    k = rows["stiffness"]
    assert k["status"] == "UNPROVEN"
    refused = flow["close_straddling"]
    assert refused.error_code == "CONTRACT_NOT_SATISFIED"
    if k["interval"] is not None:
        # The certificate is a bound here, and its interval straddles the limit.
        lo, hi = k["interval"]
        assert lo < 25000 < hi
        assert "straddles" in refused.error_message
        assert "cad.import_3d" in refused.allowed_next_actions
    else:
        # The certificate is an estimate on this mesh: FEM evidence is the way on.
        assert "estimate, not a bound" in k["reason"]
        assert "cad.set_requirement_contract_3d" in refused.allowed_next_actions


def test_a_contract_is_not_loosened_silently(flow: dict[str, Any]) -> None:
    env = flow["loosen_silently"]
    assert not env.ok
    assert "change_reason" in env.error_message
    rep = flow["replace"].result["contract"]
    assert rep["revision"] == 2
    assert rep["supersedes"] == flow["set"].result["contract"]["contract_sha256"]
    assert rep["change_reason"] == "the person accepted 10 kN/mm proven by FEM"


def test_a_satisfied_contract_closes_with_a_verifiable_record(
    flow: dict[str, Any],
) -> None:
    env = flow["close"]
    assert env.ok, env.error_message
    doc = env.result["closure"]
    assert verify_closure_document(doc) == (True, ())
    assert doc["part_check_receipt_sha256"] == flow["check"].receipt_sha256
    assert env.receipt_sha256 == doc["closure_sha256"]
    h: FormaMechAgentHarness = flow["h"]
    saved = json.loads(
        (
            h.workspace_root / "box" / "certification_3d" / "contract_closure.json"
        ).read_text()
    )
    assert saved["closure_sha256"] == doc["closure_sha256"]
    after = flow["after_close"].result
    assert after["closure"]["current"] is True
    assert after["closure"]["closure_sha256"] == doc["closure_sha256"]
    assert flow["complete"].state.value == "COMPLETED"


def test_changing_the_load_reopens_the_contract(tmp_path: Path) -> None:
    h = _harness(tmp_path)
    assert h.invoke(
        "cad.set_requirement_contract_3d",
        _contract({"qoi": "max_displacement_mm", "max": 0.05, "evidence": "FEM"}),
    ).ok
    lighter = json.loads(json.dumps(BRIEF))
    lighter["faces"][1]["force_n"] = [0, 0, -50]
    assert h.invoke("cad.set_design_brief_3d", lighter).ok
    assert h.invoke(
        "certify.check_part_3d", {"workspace_dir": "box", "held_out": False}
    ).ok
    env = h.invoke("certify.close_contract_3d", {"workspace_dir": "box"})
    assert env.error_code == "CONTRACT_NOT_SATISFIED"
    assert "load case" in env.recovery_hint
    assert "cad.set_requirement_contract_3d" in env.allowed_next_actions


def test_a_contract_needs_a_brief_and_valid_windows(tmp_path: Path) -> None:
    h = FormaMechAgentHarness(tmp_path / "agent")
    assert h.invoke(
        "cad.generate_sample_3d",
        {
            "workspace_dir": "box",
            "template": "box",
            "mesh_size_mm": 9.0,
            "element_type": "tet4",
        },
    ).ok
    env = h.invoke(
        "cad.set_requirement_contract_3d", _contract({"qoi": "mass_g", "max": 1})
    )
    assert env.error_code == "RESOURCE_NOT_FOUND"
    assert h.invoke("cad.set_design_brief_3d", BRIEF).ok
    bad = h.invoke(
        "cad.set_requirement_contract_3d",
        _contract({"qoi": "mass_g", "max": 1, "evidence": "CERTIFIED_BOUND"}),
    )
    assert bad.error_code == "INVALID_ARGUMENTS"
    assert "cannot be proven" in bad.error_message


def test_words_become_a_proposed_contract_without_touching_the_load_case(
    tmp_path: Path,
) -> None:
    h = FormaMechAgentHarness(tmp_path / "agent")
    assert h.invoke(
        "cad.generate_sample_3d",
        {
            "workspace_dir": "box",
            "template": "box",
            "mesh_size_mm": 9.0,
            "element_type": "tet4",
        },
    ).ok
    env = h.invoke(
        "cad.propose_brief_from_text",
        {
            "workspace_dir": "box",
            "text": (
                "S355 box clamped at the left end, 500 N down at the right end, safety factor 2. "
                "Stiffness between 15000 and 25000 N/mm, certified; deflect at most 0.05 mm; weigh under 200 g."
            ),
        },
    )
    assert env.ok, env.error_message
    r = env.result
    assert r["status"] == "COMPLETE", (r["questions"], r["unused_quantities"])
    loads = [f for f in r["proposed_brief"]["faces"] if f["role"] == "loaded"]
    assert len(loads) == 1 and loads[0]["force_n"] == pytest.approx([0, 0, -500])
    reqs = {q["qoi"]: q for q in r["proposed_contract"]["requirements"]}
    assert reqs["stiffness_n_per_mm"] == {
        "id": "stiffness",
        "qoi": "stiffness_n_per_mm",
        "min": 15000.0,
        "max": 25000.0,
        "evidence": "CERTIFIED_BOUND",
    }
    assert reqs["max_displacement_mm"]["max"] == 0.05
    assert reqs["mass_g"]["max"] == 200.0
    assert reqs["safety_factor"]["min"] == 2.0
    assert any("stiffness" in f["text"].lower() for f in r["contract_findings"])
    assert "cad.set_requirement_contract_3d" in r["note"]


def test_the_project_scan_lists_the_contract_and_points_to_it(
    flow: dict[str, Any],
) -> None:
    from piginot.workbench_api.projects import ProjectStore

    h: FormaMechAgentHarness = flow["h"]
    scan = ProjectStore(h.workspace_root).describe()
    rows = scan["contracts"]
    assert rows and rows[0]["workspace"] == "box"
    assert rows[0]["revision"] == 2
    assert rows[0]["closed"] is True


def test_mcp_offers_a_prompt_for_contract_work(tmp_path: Path) -> None:
    from piginot.mcp_server import FormaMechMcpServer

    (tmp_path / "mcp").mkdir()
    mcp = FormaMechMcpServer(tmp_path / "mcp")
    assert "requirements-to-closed-task" in {p["name"] for p in mcp.list_prompts()}
    body = mcp.get_prompt(
        "requirements-to-closed-task", {"text": "stiffness at least 200 N/mm"}
    )
    text = body["messages"][0]["content"]["text"]
    assert "certify.close_contract_3d" in text and "Never loosen a window" in text


def test_a_hand_edited_contract_or_report_is_refused_not_trusted(
    tmp_path: Path,
) -> None:
    h = _harness(tmp_path)
    assert h.invoke(
        "cad.set_requirement_contract_3d", _contract({"qoi": "mass_g", "max": 200})
    ).ok
    path = h.workspace_root / "box" / "requirement_contract_3d.json"
    doc = json.loads(path.read_text())
    doc["requirements"][0]["max"] = 1.0e9
    path.write_text(json.dumps(doc))
    env = h.invoke("certify.evaluate_contract_3d", {"workspace_dir": "box"})
    assert (
        env.error_code == "INVALID_ARGUMENTS" and "edited outside" in env.error_message
    )
    again = h.invoke(
        "cad.set_requirement_contract_3d", _contract({"qoi": "mass_g", "max": 100})
    )
    assert not again.ok and "replace=true" in again.error_message
    fixed = h.invoke(
        "cad.set_requirement_contract_3d",
        _contract({"qoi": "mass_g", "max": 100}, replace=True, change_reason="restore"),
    )
    assert fixed.ok, fixed.error_message
    report = h.workspace_root / "box" / "certification_3d" / "part_check.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("{not json")
    rows = h.invoke("certify.evaluate_contract_3d", {"workspace_dir": "box"}).result
    assert "cannot be read" in rows["evaluation"]["requirements"][0]["reason"]
