"""Run #2 capabilities reachable through the agent harness, MCP server and tool export."""

from __future__ import annotations

from pathlib import Path

from piginot.harness import FormaMechAgentHarness, export_tool_schemas

COSTS = {
    "fem_seconds": 4.0,
    "inference_seconds": 0.01,
    "lora_adapt_seconds": 1.0,
    "retrain_seconds": 600.0,
    "recalibration_cases": 3,
}


def test_decide_reuse_via_harness(tmp_path: Path) -> None:
    h = FormaMechAgentHarness(tmp_path)
    few = h.invoke("governance.decide_reuse", {"costs": COSTS, "expected_queries": 3})
    assert few.ok and few.result is not None
    assert few.result["option"] == "fem_only"
    assert few.result["adapt_allowed"] is False
    many = h.invoke(
        "governance.decide_reuse", {"costs": COSTS, "expected_queries": 100000}
    )
    assert many.result is not None
    assert many.result["option"] == "retrain"


def test_decide_reuse_rejects_bad_input_with_recovery_hint(tmp_path: Path) -> None:
    h = FormaMechAgentHarness(tmp_path)
    env = h.invoke("governance.decide_reuse", {"costs": {"fem_seconds": 1}})
    assert env.ok is False
    assert env.error_code


def test_rollout_cbf_via_harness_returns_decision_and_trajectory(
    tmp_path: Path,
) -> None:
    h = FormaMechAgentHarness(tmp_path)
    env = h.invoke(
        "control.filter_rollout_cbf",
        {
            "scenario": "block_wall",
            "state": [0.6, 1.3],
            "u_nominal": 3.0,
            "simulate_steps": 40,
            "true_uncertainty": 1.1,
        },
    )
    assert env.ok and env.result is not None
    decision = env.result["decision"]
    assert decision["state"] == "CBF_MODIFIED"
    assert decision["u_safe"][0] < 3.0
    loop = env.result["closed_loop"]
    assert loop["violated"] is False
    assert len(loop["position"]) == 40
    assert env.receipt_sha256 or decision["receipt_sha256"]


def test_rollout_cbf_can_return_the_unfiltered_run_for_comparison(
    tmp_path: Path,
) -> None:
    h = FormaMechAgentHarness(tmp_path)
    args = {
        "scenario": "block_wall",
        "state": [0.2, 0.5],
        "u_nominal": 3.0,
        "simulate_steps": 80,
        "true_uncertainty": 1.0,
    }
    plain = h.invoke("control.filter_rollout_cbf", args)
    assert plain.ok and plain.result is not None
    assert "closed_loop_unfiltered" not in plain.result

    both = h.invoke("control.filter_rollout_cbf", {**args, "compare_unfiltered": True})
    assert (
        both.ok and both.result is not None
    )  # the NaN margin must not break the ledger
    safe, bare = both.result["closed_loop"], both.result["closed_loop_unfiltered"]
    assert safe["violated"] is False
    assert bare["violated"] is True and bare["max_position"] > bare["limit"]
    assert len(bare["position"]) == len(safe["position"]) == 80
    assert not any(bare["modified"]) and bare["u_applied"] == bare["u_nominal"]
    assert set(bare["rollout_margin"]) == {None}


def test_capabilities_are_discoverable_and_exported_for_llm_tools(
    tmp_path: Path,
) -> None:
    h = FormaMechAgentHarness(tmp_path)
    found = h.invoke("discover.capabilities", {"search": "rollout"})
    assert found.result is not None
    assert any(
        c["name"] == "control.filter_rollout_cbf" for c in found.result["capabilities"]
    )
    for provider in ("openai", "anthropic", "gemini", "mcp"):
        exported = export_tool_schemas(h.registry, provider=provider, mode="full")
        blob = str(exported)
        assert (
            "control.filter_rollout_cbf" in blob or "control_filter_rollout_cbf" in blob
        )
        assert "governance.decide_reuse" in blob or "governance_decide_reuse" in blob
