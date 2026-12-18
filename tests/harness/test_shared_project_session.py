"""One project, several clients: the Workbench, its jobs, an agent over MCP and the CLI share one session."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from piginot._filelock import open_lock_file, try_lock, unlock
from piginot.harness import FormaMechAgentHarness, HarnessBudget
from piginot.harness import session as session_mod
from piginot.mcp_server import FormaMechMcpServer
from piginot.workbench_api.runs import list_runs, origin_of, run_detail

CHEAP = "discover.capabilities"


def _ledger(root: Path) -> list[dict[str, Any]]:
    text = (root / ".formamech-agent" / "ledger.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def test_two_clients_interleave_on_one_chain_and_share_state(tmp_path: Path) -> None:
    wb = FormaMechAgentHarness(tmp_path, client={"kind": "workbench"})
    assert wb.invoke(CHEAP, {"domain": "cad"}).ok
    wb._state_kv["last_3d_workspace"] = "study_bushing"
    wb._persist_session()

    agent = FormaMechAgentHarness.open_project(
        tmp_path,
        budget=HarnessBudget(max_fem_solves=200),
        client={"kind": "mcp", "name": "claude-code"},
    )
    # It joins the project's session instead of starting a second one.
    assert agent.session_id == wb.session_id
    assert agent._state_kv["last_3d_workspace"] == "study_bushing"
    # A joined session keeps its own budget: only grant_headroom raises it.
    assert agent.budget.max_fem_solves == wb.budget.max_fem_solves

    assert agent.invoke(CHEAP, {"domain": "fem"}).ok
    agent._state_kv["last_bushing_design"] = "study_bushing/bushing_design/runs/x.json"
    agent._persist_session()
    # The Workbench's harness takes over what the agent appended, then continues the chain.
    assert wb.invoke(CHEAP, {"domain": "cad"}).ok
    assert wb._state_kv["last_bushing_design"].endswith("runs/x.json")
    assert wb.invocation_count == 3

    ok, errors = wb.verify_ledger()
    assert ok, errors
    entries = _ledger(tmp_path)
    assert [e["client"] for e in entries] == [
        {"kind": "workbench"},
        {"kind": "mcp", "name": "claude-code"},
        {"kind": "workbench"},
    ]
    assert [origin_of(e) for e in entries] == ["workbench", "agent", "workbench"]
    # A harness resumed from disk (the next Workbench job) still verifies the chain.
    assert FormaMechAgentHarness.resume(tmp_path).verify_ledger()[0]


def test_a_fresh_session_on_an_existing_project_does_not_fork_the_chain(
    tmp_path: Path,
) -> None:
    """What an MCP server did before it joined the project: start its own session."""
    first = FormaMechAgentHarness(tmp_path)
    assert first.invoke(CHEAP, {}).ok
    second = FormaMechAgentHarness(tmp_path)
    assert second.invoke(CHEAP, {}).ok
    assert first.invoke(CHEAP, {}).ok
    assert FormaMechAgentHarness(tmp_path, _persist_initial=False).verify_ledger() == (
        True,
        (),
    )


def test_results_are_kept_and_checked_against_the_ledger(tmp_path: Path) -> None:
    h = FormaMechAgentHarness(tmp_path, client={"kind": "mcp", "name": "claude-code"})
    env = h.invoke(CHEAP, {"domain": "cad"})
    assert env.ok
    assert h.invoke(CHEAP, {"domain": "cad"}, dry_run=True).ok
    assert not h.invoke("no.such_capability", {}).ok

    entries = h.read_ledger()
    sha = str(entries[0]["result_sha256"])
    stored = h.session_dir / "results" / f"{sha}.json"
    assert hashlib.sha256(stored.read_bytes()).hexdigest() == sha
    assert json.loads(stored.read_bytes()) == env.result
    assert "result_sha256" not in entries[1] and "result_sha256" not in entries[2]

    listed = list_runs(h.session_dir, entries)["runs"]
    # Dry runs and refusals are not runs with a result to show.
    assert [r["entry_sha256"] for r in listed] == [entries[0]["entry_sha256"]]
    assert listed[0]["origin"] == "agent" and listed[0]["result_available"]
    assert list_runs(h.session_dir, entries, origin="workbench")["runs"] == []
    assert list_runs(h.session_dir, entries, capability="other.cap")["runs"] == []

    detail = run_detail(h.session_dir, entries, str(entries[0]["entry_sha256"]))
    assert detail is not None
    assert detail["result_status"] == "verified" and detail["result"] == env.result
    assert run_detail(h.session_dir, entries, "0" * 64) is None

    stored.write_text('{"edited": true}', encoding="utf-8")
    changed = run_detail(h.session_dir, entries, str(entries[0]["entry_sha256"]))
    assert changed is not None
    assert changed["result_status"] == "changed" and changed["result"] is None
    stored.unlink()
    missing = run_detail(h.session_dir, entries, str(entries[0]["entry_sha256"]))
    assert missing is not None and missing["result_status"] == "missing"


def test_a_result_too_large_to_keep_is_not_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(session_mod, "MAX_STORED_RESULT_BYTES", 8)
    h = FormaMechAgentHarness(tmp_path)
    assert h.invoke(CHEAP, {}).ok
    entry = h.read_ledger()[0]
    assert "result_sha256" not in entry
    detail = run_detail(h.session_dir, [entry], str(entry["entry_sha256"]))
    assert detail is not None and detail["result_status"] == "not_kept"


def test_a_busy_session_refuses_without_touching_the_ledger(tmp_path: Path) -> None:
    h = FormaMechAgentHarness(tmp_path)
    assert h.invoke(CHEAP, {}).ok
    h.session_lock_timeout_s = 0.0
    with open_lock_file(h.lock_file) as other:  # another process running a call
        assert try_lock(other)
        try:
            env = h.invoke(CHEAP, {})
        finally:
            unlock(other)
    assert not env.ok and env.error_code == "SESSION_BUSY"
    assert "nothing was run" in (env.recovery_hint or "")
    assert len(h.read_ledger()) == 1
    assert h.invoke(CHEAP, {}).ok


def test_mcp_server_joins_the_project_and_records_its_client(tmp_path: Path) -> None:
    wb = FormaMechAgentHarness(tmp_path, client={"kind": "workbench"})
    assert wb.invoke(CHEAP, {}).ok

    server = FormaMechMcpServer(tmp_path, max_fem_solves=8)
    server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "clientInfo": {"name": "claude-code", "version": "2.1"},
            },
        }
    )
    resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "invoke_capability",
                "arguments": {"capability": CHEAP, "arguments": {}},
            },
        }
    )
    assert resp is not None and "error" not in resp
    assert server.harness.session_id == wb.session_id

    entries = _ledger(tmp_path)
    assert entries[-1]["client"] == {
        "kind": "mcp",
        "name": "claude-code",
        "version": "2.1",
    }
    assert FormaMechAgentHarness.resume(tmp_path).verify_ledger()[0]


def test_cli_joins_the_project_and_records_its_client(tmp_path: Path) -> None:
    from piginot.cli import main

    agent = FormaMechAgentHarness.open_project(
        tmp_path, client={"kind": "mcp", "name": "claude-code"}
    )
    assert agent.invoke(CHEAP, {}).ok
    out = tmp_path / "env.json"
    argv = [
        "agent",
        "invoke",
        CHEAP,
        "--workspace",
        str(tmp_path),
        "--output",
        str(out),
    ]
    assert main([*argv, "--client", "workbench"]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["session_id"] == agent.session_id
    assert main(argv) == 0
    clients = [e["client"]["kind"] for e in _ledger(tmp_path)]
    assert clients == ["mcp", "workbench", "cli"]
    assert FormaMechAgentHarness.resume(tmp_path).verify_ledger()[0]


def test_a_budget_grant_by_one_client_reaches_the_others(tmp_path: Path) -> None:
    wb = FormaMechAgentHarness(tmp_path, budget=HarnessBudget(max_fem_solves=4))
    assert wb.invoke(CHEAP, {}).ok
    agent = FormaMechAgentHarness.open_project(tmp_path, client={"kind": "mcp"})
    assert agent.budget.max_fem_solves == 4
    # The Workbench grants more (as on a restart) while the agent's server keeps running.
    assert wb.grant_headroom(HarnessBudget(max_fem_solves=10), reason="test")
    assert agent.invoke(CHEAP, {}).ok
    assert agent.budget.max_fem_solves == 10
    entries = _ledger(tmp_path)
    assert [e["capability"] for e in entries] == [CHEAP, "harness.extend_budget", CHEAP]
    assert FormaMechAgentHarness.resume(tmp_path).verify_ledger()[0]


def test_a_grant_waits_for_the_lock_and_gives_up_without_recording(
    tmp_path: Path,
) -> None:
    from piginot._filelock import LockTimeoutError

    h = FormaMechAgentHarness(tmp_path, budget=HarnessBudget(max_fem_solves=4))
    h.session_lock_timeout_s = 0.0
    with open_lock_file(h.lock_file) as other:
        assert try_lock(other)
        try:
            with pytest.raises(LockTimeoutError):
                h.grant_headroom(HarnessBudget(max_fem_solves=10), reason="test")
        finally:
            unlock(other)
    assert h.read_ledger() == [] and h.budget.max_fem_solves == 4
