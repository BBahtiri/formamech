"""One end-to-end run: the project folder, the calls on it, and what its numbers have to reach.

Every step goes through ``FormaMechAgentHarness``, as the Workbench, the CLI and MCP do.
"""

from __future__ import annotations

import json
import math
import shutil
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from piginot.harness import FormaMechAgentHarness, HarnessBudget

from . import data


def plain(value: Any) -> Any:
    """``value`` as JSON can hold it."""
    if isinstance(value, Mapping):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, float):
        return None if not math.isfinite(value) else float(f"{value:.6g}")
    if hasattr(value, "item"):
        return plain(value.item())
    return value


class Run:
    def __init__(
        self, flow: str, root: Path, *, real: bool, max_dofs: int = 400_000
    ) -> None:
        shutil.rmtree(root, ignore_errors=True)
        (root / "uploads").mkdir(parents=True)
        self.flow, self.root, self.real = flow, root, real
        self.harness = FormaMechAgentHarness(
            str(root),
            budget=HarnessBudget(
                max_fem_solves=5_000,
                max_dofs=max_dofs,
                max_call_wall_time_s=3_000.0,
                max_wall_time_s=100_000.0,
            ),
        )
        self.checks: list[dict[str, Any]] = []
        self.numbers: dict[str, Any] = {}
        self.calls: list[list[Any]] = []
        self.started = time.monotonic()

    def upload(self, source: Path, name: str | None = None) -> str:
        target = self.root / "uploads" / (name or source.name)
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.resolve() != target.resolve():
            shutil.copy(source, target)
        return str(target.relative_to(self.root))

    def call(self, capability: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        """The result of one capability. A refused or failed call ends the run."""
        start = time.monotonic()
        envelope = self.harness.invoke(capability, dict(arguments))
        seconds = round(time.monotonic() - start, 1)
        self.calls.append([capability, seconds, envelope.ok])
        print(
            f"  {capability} {'ok' if envelope.ok else envelope.error_code} {seconds} s",
            flush=True,
        )
        if not envelope.ok:
            raise RuntimeError(
                f"{capability}: {envelope.error_code}: {envelope.error_message}"
            )
        return dict(envelope.result or {})

    def attempt(
        self, capability: str, arguments: Mapping[str, Any]
    ) -> tuple[dict[str, Any] | None, str]:
        """The result of a call that may be refused, or ``None`` and why it was."""
        start = time.monotonic()
        envelope = self.harness.invoke(capability, dict(arguments))
        seconds = round(time.monotonic() - start, 1)
        self.calls.append([capability, seconds, envelope.ok])
        outcome = "ok" if envelope.ok else envelope.error_code
        print(f"  {capability} {outcome} {seconds} s", flush=True)
        if not envelope.ok:
            return None, f"{envelope.error_code}: {envelope.error_message}"
        return dict(envelope.result or {}), ""

    def refused(self, capability: str, arguments: Mapping[str, Any]) -> tuple[str, str]:
        """The error code and message of a call that has to be refused; ("", "") if it was not."""
        envelope = self.harness.invoke(capability, dict(arguments))
        self.calls.append([capability, 0.0, envelope.ok])
        if envelope.ok:
            return "", ""
        return str(envelope.error_code), str(envelope.error_message)

    def check(
        self, name: str, ok: bool, value: Any, limit: str, *, needs_real: bool = True
    ) -> None:
        """A limit that the run has to reach. ``needs_real``: it means nothing on a stand-in."""
        self.checks.append(
            {
                "name": name,
                "passed": bool(ok),
                "value": plain(value),
                "limit": limit,
                "needs_real": needs_real,
            }
        )
        print(
            f"  [{'ok' if ok else 'MISS'}] {name}: {plain(value)} (limit: {limit})",
            flush=True,
        )

    def document(self) -> dict[str, Any]:
        sources: dict[str, Any] = {}
        files: dict[str, str] = {}
        if self.real:
            pinned = data.lock()
            for file in data.FLOWS[self.flow]:
                source = data.SOURCES[file.source]
                sources[file.source] = {"licence": source.licence, "cite": source.cite}
                files[file.path] = pinned.get(file.path, "")
        return {
            "flow": self.flow,
            "real_data": self.real,
            "sources": sources,
            "files_sha256": files,
            "checks": self.checks,
            "numbers": plain(self.numbers),
            "calls": self.calls,
            "seconds": round(time.monotonic() - self.started),
        }

    def write(self, out: Path) -> None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.document(), indent=1) + "\n", encoding="utf-8")


def faces_with(faces: list[dict[str, Any]], role: str) -> tuple[int, float]:
    """How many faces have a role and their area together."""
    chosen = [f for f in faces if f.get("role") == role]
    return len(chosen), sum(float(f["area_mm2"]) for f in chosen)
