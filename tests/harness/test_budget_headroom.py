"""A spent session budget: what still works, and how a person grants more."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from piginot.cli import main as cli_main
from piginot.harness import (
    FormaMechAgentHarness,
    HarnessBudget,
    HarnessSessionState,
    build_default_registry,
)
from piginot.harness.contracts import CapabilityDomain, CapabilitySpec, CostClass
from piginot.harness.registry import CapabilityRegistry
from piginot.harness.session import HarnessContext


def _registry() -> CapabilityRegistry:
    """The default capabilities plus two cheap stand-ins with known costs."""
    reg = build_default_registry()

    def _solve(ctx: HarnessContext, _args: Mapping[str, Any]) -> Mapping[str, Any]:
        ctx.consume_fem_solves(1)
        return {"solved": True}

    def _predict(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        # Like surrogate.predict_parametric_3d: fast spends nothing, exact one solve.
        if args.get("mode") == "exact":
            ctx.consume_fem_solves(1)
        return {"mode": args.get("mode", "fast")}

    schema = {
        "type": "object",
        "properties": {"mode": {"type": "string", "enum": ["fast", "exact"]}},
        "additionalProperties": False,
    }
    reg.register(
        CapabilitySpec(
            name="test.solve",
            domain=CapabilityDomain.FEM,
            summary="One FEM solve.",
            description="Test stand-in.",
            input_schema={"type": "object", "additionalProperties": False},
            cost_class=CostClass.SOLVER_ORACLE,
            default_fem_solves=1,
        ),
        _solve,
    )
    reg.register(
        CapabilitySpec(
            name="test.predict",
            domain=CapabilityDomain.SURROGATE,
            summary="A surrogate prediction.",
            description="Test stand-in.",
            input_schema=schema,
            cost_class=CostClass.SURROGATE,
        ),
        _predict,
    )
    return reg


def _spent(ws: Path) -> FormaMechAgentHarness:
    h = FormaMechAgentHarness(
        ws, registry=_registry(), budget=HarnessBudget(max_fem_solves=1)
    )
    assert h.invoke("test.solve").ok
    over = h.invoke("test.solve")
    assert over.error_code == "BUDGET_OR_RESOURCE_LIMIT"
    assert "--max-fem-solves" in (over.recovery_hint or "")
    assert h.state is HarnessSessionState.BUDGET_EXHAUSTED
    return h


def test_a_spent_budget_still_allows_fast_surrogate_calls(tmp_path: Path) -> None:
    h = _spent(tmp_path / "ws")
    fast = h.invoke("test.predict", {"mode": "fast"})
    assert fast.ok, fast.error_code
    exact = h.invoke("test.predict", {"mode": "exact"})
    assert exact.error_code == "BUDGET_OR_RESOURCE_LIMIT"
    assert h.fem_solves_used == 1
    assert h.state is HarnessSessionState.BUDGET_EXHAUSTED


def test_granting_headroom_reopens_the_session_and_is_in_the_ledger(
    tmp_path: Path,
) -> None:
    h = _spent(tmp_path / "ws")
    assert h.grant_headroom(HarnessBudget(max_fem_solves=4), reason="test grant")
    assert h.state is HarnessSessionState.ACTIVE
    assert h.budget.max_fem_solves == 5  # 1 spent + 4 granted
    assert h.budget.max_dofs == HarnessBudget().max_dofs  # other limits unchanged
    assert h.invoke("test.solve").ok
    entry = next(
        e for e in h.read_ledger() if e["capability"] == "harness.extend_budget"
    )
    assert entry["arguments"]["reason"] == "test grant"
    assert entry["arguments"]["before"]["max_fem_solves"] == 1
    assert entry["arguments"]["after"]["max_fem_solves"] == 5
    assert h.verify_ledger() == (True, ())
    # Never lowers, and an allowance already there changes nothing.
    tiny = HarnessBudget(max_fem_solves=1, max_training_epochs=0, max_wall_time_s=1e-6)
    assert not h.grant_headroom(tiny, reason="smaller")
    assert h.budget.max_fem_solves == 5
    resumed = FormaMechAgentHarness.resume(tmp_path / "ws", registry=_registry())
    assert resumed.budget.max_fem_solves == 5


def test_the_workbench_grants_its_own_budget_to_a_spent_session(
    tmp_path: Path,
) -> None:
    pytest.importorskip("fastapi")
    from piginot.workbench_api.app import create_app

    ws = tmp_path / "ws"
    _spent(ws)
    create_app(ws, token=None, start_jobs=False, budget=HarnessBudget(max_fem_solves=8))
    session = json.loads((ws / ".formamech-agent" / "session.json").read_text("utf-8"))
    assert session["state"] == HarnessSessionState.ACTIVE.value
    assert session["budget"]["max_fem_solves"] == 9
    # Starting again with nothing new to grant writes nothing more.
    before = (ws / ".formamech-agent" / "ledger.jsonl").read_text("utf-8")
    session_doc = (ws / ".formamech-agent" / "session.json").read_text("utf-8")
    assert '"max_fem_solves":9' in session_doc.replace(" ", "")
    create_app(ws, token=None, start_jobs=False, budget=HarnessBudget(max_fem_solves=8))
    after = (ws / ".formamech-agent" / "ledger.jsonl").read_text("utf-8")
    assert after == before


def test_agent_invoke_extends_a_saved_session_only_when_asked(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ws = tmp_path / "ws"
    _spent(ws)
    args = ["agent", "invoke", "discover.capabilities", "--workspace", str(ws)]
    assert cli_main([*args, "--max-fem-solves", "6"]) == 0
    capsys.readouterr()
    session = json.loads((ws / ".formamech-agent" / "session.json").read_text("utf-8"))
    assert session["budget"]["max_fem_solves"] == 1  # a job's flag grants nothing
    assert cli_main([*args, "--max-fem-solves", "6", "--extend-budget"]) == 0
    session = json.loads((ws / ".formamech-agent" / "session.json").read_text("utf-8"))
    assert session["budget"]["max_fem_solves"] == 7
    assert session["state"] == HarnessSessionState.ACTIVE.value
