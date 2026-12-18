"""One hash chain per project, whichever session or process writes to it."""

from __future__ import annotations

import json
import threading
from pathlib import Path

from piginot.harness import FormaMechAgentHarness
from piginot.harness.session import _sha256_doc

GENESIS = "0" * 64


def _entries(h: FormaMechAgentHarness) -> list[dict[str, object]]:
    return h.read_ledger()


def test_a_new_session_continues_the_projects_chain(tmp_path: Path) -> None:
    first = FormaMechAgentHarness(tmp_path)
    assert first.invoke("discover.capabilities", {"domain": "cad"}).ok
    assert first.invoke("discover.capabilities", {"domain": "fem"}).ok

    # A second session on the same project, as the MCP server starts one, not a resume.
    second = FormaMechAgentHarness(tmp_path)
    assert second.session_id != first.session_id
    assert second.invoke("discover.capabilities", {"domain": "cad"}).ok

    entries = _entries(second)
    assert len(entries) == 3
    assert entries[2]["session_id"] == second.session_id
    assert entries[2]["prev_sha256"] == entries[1]["entry_sha256"]
    ok, errors = second.verify_ledger()
    assert ok, errors
    assert second.ledger_restarts() == ()

    # The Workbench resumes the project afterwards; before the fix this refused.
    resumed = FormaMechAgentHarness.resume(tmp_path)
    assert resumed.invoke("discover.capabilities", {"domain": "fem"}).ok
    assert resumed.verify_ledger() == (True, ())


def test_two_live_writers_keep_one_chain(tmp_path: Path) -> None:
    """A Workbench and an MCP server open on one project, each with a stale position."""
    workbench = FormaMechAgentHarness(tmp_path)
    mcp = FormaMechAgentHarness(tmp_path)
    for _ in range(3):
        assert workbench.invoke("discover.capabilities", {"domain": "cad"}).ok
        assert mcp.invoke("discover.capabilities", {"domain": "fem"}).ok
    entries = _entries(mcp)
    assert len(entries) == 6
    assert [e["prev_sha256"] for e in entries[1:]] == [
        e["entry_sha256"] for e in entries[:-1]
    ]
    assert mcp.verify_ledger() == (True, ())


def test_concurrent_appends_are_serialised(tmp_path: Path) -> None:
    writers = [FormaMechAgentHarness(tmp_path) for _ in range(4)]
    per_writer = 15
    errors: list[BaseException] = []

    def run(h: FormaMechAgentHarness) -> None:
        try:
            for i in range(per_writer):
                # Every append runs under the project's session lock, as calls do.
                with h._session_locked():
                    h._append_ledger(
                        capability="test.append",
                        arguments={"i": i},
                        dry_run=False,
                        ok=True,
                        error_code=None,
                        receipt_sha256=None,
                        artifact_paths=(),
                        wall_time_s=0.0,
                    )
        except BaseException as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=run, args=(h,)) for h in writers]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert len(_entries(writers[0])) == len(writers) * per_writer
    assert writers[0].verify_ledger() == (True, ())


def _write_entry(ledger: Path, session_id: str, index: int, prev: str) -> str:
    body = {
        "schema": "formamech.harness-ledger-entry-v1",
        "session_id": session_id,
        "index": index,
        "timestamp_utc": "2026-12-16T00:00:00Z",
        "capability": "discover.capabilities",
        "arguments": {},
        "dry_run": False,
        "ok": True,
        "error_code": None,
        "receipt_sha256": None,
        "artifact_paths": [],
        "wall_time_s": 0.0,
        "prev_sha256": prev,
    }
    sha = _sha256_doc(body)
    with ledger.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({**body, "entry_sha256": sha}, sort_keys=True) + "\n")
    return sha


def test_a_project_written_by_an_older_formamech_still_opens(tmp_path: Path) -> None:
    h = FormaMechAgentHarness(tmp_path)
    ledger = h.ledger_file
    a1 = _write_entry(ledger, "fm-agent-a", 0, GENESIS)
    _write_entry(ledger, "fm-agent-a", 1, a1)
    # An older FormaMech started a second session with its own chain in the same file.
    _write_entry(ledger, "fm-agent-b", 0, GENESIS)

    assert h.verify_ledger() == (True, ())
    assert h.ledger_restarts() == (3,)
    resumed = FormaMechAgentHarness.resume(tmp_path)
    assert resumed.invoke("discover.capabilities", {"domain": "cad"}).ok
    entries = _entries(resumed)
    assert entries[-1]["prev_sha256"] == entries[-2]["entry_sha256"]
    assert resumed.verify_ledger() == (True, ())
    assert resumed.ledger_restarts() == (3,)


def test_a_restart_inside_one_session_is_still_tampering(tmp_path: Path) -> None:
    h = FormaMechAgentHarness(tmp_path)
    ledger = h.ledger_file
    a1 = _write_entry(ledger, "fm-agent-a", 0, GENESIS)
    _write_entry(ledger, "fm-agent-a", 1, a1)
    _write_entry(ledger, "fm-agent-a", 2, GENESIS)
    ok, errors = h.verify_ledger()
    assert not ok
    assert len(errors) == 1
    assert errors[0].startswith("line 3: prev_sha256 mismatch")
    assert h.ledger_restarts() == ()


def test_a_removed_entry_is_still_detected(tmp_path: Path) -> None:
    h = FormaMechAgentHarness(tmp_path)
    for domain in ("cad", "fem", "cad"):
        assert h.invoke("discover.capabilities", {"domain": domain}).ok
    lines = h.ledger_file.read_text(encoding="utf-8").splitlines()
    h.ledger_file.write_text("\n".join([lines[0], lines[2]]) + "\n", encoding="utf-8")
    ok, errors = h.verify_ledger()
    assert not ok
    assert any("line 2: prev_sha256 mismatch" in e for e in errors)


def test_governance_capability_reports_restarts(tmp_path: Path) -> None:
    h = FormaMechAgentHarness(tmp_path)
    _write_entry(h.ledger_file, "fm-agent-a", 0, GENESIS)
    _write_entry(h.ledger_file, "fm-agent-b", 0, GENESIS)
    env = h.invoke("governance.verify_session_ledger", {})
    assert env.ok
    result = env.document()["result"]
    assert result["verified"] is True
    assert result["chain_restarts"] == [2]
