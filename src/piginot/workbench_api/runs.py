"""Every run in a project, whoever made it, with its result.

A project is one session that several clients drive: the Workbench and its
jobs, an agent over MCP, the CLI and the Python SDK. Each appends to the same
hash-chained ledger, and the harness keeps each successful result under
``.formamech-agent/results/<sha256>.json`` with that hash on the ledger entry.
This module reads them back, so a page can show and act on a result an agent
produced exactly as it does one of its own.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

from piginot.harness.session import RESULTS_DIRNAME

RUNS_SCHEMA: Final = "formamech.workbench-runs-v1"
_SHA = re.compile(r"^[0-9a-f]{64}$")

#: How a ledger entry's ``client.kind`` reads to a person.
ORIGINS: Final[dict[str, str]] = {
    "mcp": "agent",
    "workbench": "workbench",
    "cli": "cli",
}


def origin_of(entry: Mapping[str, Any]) -> str:
    """``agent`` (over MCP), ``workbench``, ``cli``, or ``unrecorded`` for older entries."""
    client = entry.get("client")
    kind = client.get("kind") if isinstance(client, Mapping) else None
    return ORIGINS.get(str(kind), "unrecorded") if kind else "unrecorded"


def _result_path(session_dir: Path, sha: object) -> Path | None:
    if not isinstance(sha, str) or not _SHA.match(sha):
        return None
    return session_dir / RESULTS_DIRNAME / f"{sha}.json"


def run_summary(session_dir: Path, entry: Mapping[str, Any]) -> dict[str, Any]:
    """What a list of runs shows about one ledger entry, without its result."""
    client = entry.get("client")
    path = _result_path(session_dir, entry.get("result_sha256"))
    return {
        "entry_sha256": entry.get("entry_sha256"),
        "index": entry.get("index"),
        "timestamp_utc": entry.get("timestamp_utc"),
        "capability": entry.get("capability"),
        "session_id": entry.get("session_id"),
        "origin": origin_of(entry),
        "client": dict(client) if isinstance(client, Mapping) else None,
        "arguments": entry.get("arguments"),
        "receipt_sha256": entry.get("receipt_sha256"),
        "artifact_paths": list(entry.get("artifact_paths") or []),
        "wall_time_s": entry.get("wall_time_s"),
        "result_available": path is not None and path.is_file(),
    }


def list_runs(
    session_dir: Path,
    entries: Sequence[Mapping[str, Any]],
    *,
    capability: str | None = None,
    origin: str | None = None,
    limit: int = 50,
) -> dict[str, Any]:
    """Successful, real (not dry-run) runs, newest first."""
    runs: list[dict[str, Any]] = []
    for entry in reversed(entries):
        if not entry.get("ok") or entry.get("dry_run"):
            continue
        if capability and entry.get("capability") != capability:
            continue
        if origin and origin_of(entry) != origin:
            continue
        runs.append(run_summary(session_dir, entry))
        if len(runs) >= limit:
            break
    return {"schema": RUNS_SCHEMA, "runs": runs}


def run_detail(
    session_dir: Path, entries: Sequence[Mapping[str, Any]], entry_sha256: str
) -> dict[str, Any] | None:
    """One run with its result, or ``None`` when the ledger has no such entry.

    The result is returned only when the stored bytes hash to what the ledger
    entry recorded; otherwise ``result`` is ``None`` and ``result_status`` says why.
    """
    entry = next((e for e in entries if e.get("entry_sha256") == entry_sha256), None)
    if entry is None:
        return None
    doc = run_summary(session_dir, entry)
    path = _result_path(session_dir, entry.get("result_sha256"))
    result: Any = None
    if path is None:
        status = "not_kept"
    elif not path.is_file():
        status = "missing"
    else:
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != entry.get("result_sha256"):
            status = "changed"
        else:
            status = "verified"
            result = json.loads(payload)
    doc["result_status"] = status
    doc["result"] = result
    return doc
