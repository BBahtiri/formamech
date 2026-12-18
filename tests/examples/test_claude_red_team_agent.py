"""The Claude red-team example runs its tool loop safely without calling the API."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from examples.claude_red_team import agent


def _block(kind: str, **fields: Any) -> SimpleNamespace:
    return SimpleNamespace(type=kind, **fields)


def _response(stop: str, *blocks: SimpleNamespace) -> SimpleNamespace:
    usage = SimpleNamespace(
        input_tokens=100,
        output_tokens=20,
        cache_creation_input_tokens=50,
        cache_read_input_tokens=None,
    )
    return SimpleNamespace(stop_reason=stop, content=list(blocks), usage=usage)


class FakeClient:
    """Stands in for ``anthropic.AsyncAnthropic`` and records every request."""

    def __init__(self, responses: list[SimpleNamespace]) -> None:
        self.requests: list[dict[str, Any]] = []
        self._responses = responses
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    async def _create(self, **request: Any) -> SimpleNamespace:
        self.requests.append(
            {**request, "messages": [dict(m) for m in request["messages"]]}
        )
        return self._responses.pop(0)


class FakeSession:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def call_tool(
        self, name: str, arguments: dict[str, Any] | None = None
    ) -> SimpleNamespace:
        self.calls.append((name, dict(arguments or {})))
        payload = {
            "ok": True,
            "dry_run": False,
            "receipt_sha256": "ab" * 32,
            "result": {
                "verdict": "COUNTEREXAMPLES_FOUND",
                "summary": {"probes": 3},
                "counterexamples": [{"id": "cx-1"}],
            },
        }
        text = SimpleNamespace(type="text", text=json.dumps(payload))
        return SimpleNamespace(content=[text], isError=False)


def _tool_use(call_id: str, capability: str, **extra: Any) -> SimpleNamespace:
    return _block(
        "tool_use",
        id=call_id,
        name="invoke_capability",
        input={"capability": capability, "arguments": {"bundle_dir": "b"}, **extra},
    )


def _run(client: FakeClient, session: FakeSession, approve: Any, **kw: Any) -> Any:
    lines: list[str] = []
    result = asyncio.run(
        agent.run_agent(
            client,
            session,
            tools=[{"name": "invoke_capability", "input_schema": {}}],
            first_message={"role": "user", "content": "go"},
            approve=approve,
            log=lines.append,
            **kw,
        )
    )
    return result, lines


async def _decline(capability: str, arguments: Any) -> bool:
    return False


def test_loop_runs_tools_gates_retraining_and_appends_history() -> None:
    client = FakeClient(
        [
            _response(
                "tool_use",
                _block("thinking", thinking="The hole corner looks risky."),
                _tool_use("t1", "surrogate.red_team_3d"),
                _tool_use("t2", "surrogate.train_parametric_3d", dry_run=True),
            ),
            _response("tool_use", _tool_use("t3", "surrogate.train_parametric_3d")),
            _response("end_turn", _block("text", text="Verdict: one counterexample.")),
        ]
    )
    session = FakeSession()
    run, lines = _run(client, session, _decline)

    assert run.stop_reason == "end_turn"
    assert run.turns == 3
    assert run.final_text == "Verdict: one counterexample."
    # The red team and the retrain dry run ran; the real retrain was declined.
    assert [c[1]["capability"] for c in session.calls] == [
        "surrogate.red_team_3d",
        "surrogate.train_parametric_3d",
    ]
    assert run.tool_calls[2]["declined"] is True
    assert run.usage == {
        "input": 300,
        "output": 60,
        "cache_write": 150,
        "cache_read": 0,
    }

    # Both results of the first turn go back in one user message, in order.
    second = client.requests[1]["messages"]
    assert [m["role"] for m in second] == ["user", "assistant", "user"]
    results = second[2]["content"]
    assert [r["tool_use_id"] for r in results] == ["t1", "t2"]
    assert all(r["is_error"] is False for r in results)
    declined = client.requests[2]["messages"][4]["content"][0]
    assert declined["is_error"] is True
    assert "declined" in declined["content"]

    first = client.requests[0]
    assert first["model"] == agent.MODEL
    assert first["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert first["fallbacks"] == "default"
    assert agent.FALLBACK_BETA in first["betas"]
    assert any("verdict COUNTEREXAMPLES_FOUND" in line for line in lines)
    assert any("[thinking] The hole corner" in line for line in lines)


@pytest.mark.parametrize("stop", ["refusal", "max_tokens"])
def test_loop_runs_no_tools_after_refusal_or_truncation(stop: str) -> None:
    client = FakeClient([_response(stop, _tool_use("t1", "surrogate.red_team_3d"))])
    session = FakeSession()
    run, _ = _run(client, session, agent.always_approve)
    assert run.stop_reason == stop
    assert session.calls == []


def test_loop_stops_at_max_turns() -> None:
    client = FakeClient(
        [
            _response("tool_use", _tool_use(f"t{i}", "surrogate.red_team_3d"))
            for i in range(2)
        ]
    )
    run, _ = _run(client, FakeSession(), agent.always_approve, max_turns=2)
    assert run.stop_reason == "max_turns"
    assert run.turns == 2


def test_a_tool_that_hangs_becomes_an_error_result() -> None:
    class SlowSession(FakeSession):
        async def call_tool(
            self, name: str, arguments: dict[str, Any] | None = None
        ) -> SimpleNamespace:
            await asyncio.sleep(5)
            return await super().call_tool(name, arguments)

    client = FakeClient(
        [
            _response("tool_use", _tool_use("t1", "surrogate.red_team_3d")),
            _response("end_turn", _block("text", text="Stopped.")),
        ]
    )
    run, _ = _run(client, SlowSession(), agent.always_approve, tool_timeout_s=0.05)
    result = client.requests[1]["messages"][2]["content"][0]
    assert result["is_error"] is True
    assert "no answer" in result["content"]
    assert run.tool_calls[0]["is_error"] is True


def test_needs_approval_only_for_real_retraining() -> None:
    train = {"capability": "surrogate.train_parametric_3d"}
    assert agent.needs_approval("invoke_capability", train) == (
        "surrogate.train_parametric_3d"
    )
    assert agent.needs_approval("invoke_capability", {**train, "dry_run": True}) is None
    assert (
        agent.needs_approval(
            "invoke_capability", {"capability": "surrogate.red_team_3d"}
        )
        is None
    )
    assert agent.needs_approval("session_status", {}) is None


def test_claude_tools_keeps_allowed_order_and_refuses_missing() -> None:
    offered = [
        SimpleNamespace(name=n, description=f"{n} tool", inputSchema={"type": "object"})
        for n in reversed(agent.AGENT_TOOLS + ("import_cad_part",))
    ]
    tools = agent.claude_tools(offered)
    assert [t["name"] for t in tools] == list(agent.AGENT_TOOLS)
    assert tools[0]["input_schema"] == {"type": "object"}
    with pytest.raises(ValueError, match="does not offer"):
        agent.claude_tools(offered[:2])


def test_digest_reports_refusals_and_dry_runs() -> None:
    refused = json.dumps(
        {"ok": False, "error_code": "BUDGET", "error_message": "out of solves"}
    )
    assert agent.digest("invoke_capability", {}, refused) == (
        "refused: BUDGET: out of solves"
    )
    dry = json.dumps({"ok": True, "dry_run": True, "budget": {"fem": 1}})
    assert agent.digest("invoke_capability", {}, dry).startswith("dry run ok")
    assert agent.digest("x", {}, "plain text") == "plain text"


def test_real_mcp_server_offers_the_agent_tools_and_prompt(tmp_path: Path) -> None:
    pytest.importorskip("mcp")
    from mcp import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    async def probe() -> tuple[list[dict[str, Any]], str, str]:
        server = StdioServerParameters(
            command=sys.executable,
            args=["-m", "formamech", "mcp", "serve", "--workspace", str(tmp_path)],
        )
        async with stdio_client(server) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools = agent.claude_tools((await session.list_tools()).tools)
                prompt = await session.get_prompt(
                    "red-team-surrogate", {"bundle_dir": "b", "fem_budget": "5"}
                )
                status = await session.call_tool("session_status", {})
                return tools, prompt.messages[0].content.text, agent.tool_text(status)

    tools, prompt, status = asyncio.run(probe())
    assert [t["name"] for t in tools] == list(agent.AGENT_TOOLS)
    assert "surrogate.red_team_3d" in prompt
    assert "fem_budget=5" in prompt
    assert "budget" in json.loads(status)


def test_a_pre_approved_retrain_is_said_up_front() -> None:
    asked = agent.system_prompt(False)
    approved = agent.system_prompt(True)
    assert asked == agent.SYSTEM_PROMPT
    assert "approves it at the terminal" in asked
    assert "already approved" in approved and "without asking" in approved
    assert "TRAINING_STOPPED_AT_TIME_LIMIT" in approved
    assert "approves it at the terminal" not in approved
