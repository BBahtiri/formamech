"""Watches which project files a capability call opens, and compares that with its ledger entry.

The trails of the provenance graph rest on ``used_files``: the files a run says it
read. A capability declares them (``piginot.harness.artifacts``), so a declaration
that leaves one out would go unnoticed and the trail would still be shown as
complete. ``tests/conftest.py`` runs every test under this guard: a call that opens a
project file it did not record fails the test that made it.

Seen are the files Python opens on the thread that runs the call. Files opened by
native code (gmsh, safetensors' ``safe_open``) or on a worker thread are not, so the
declarations are still written from the code, and this only catches what it can.
"""

from __future__ import annotations

import os
import sys
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

#: A project with more files than this is not watched.
_MAX_FILES = 20_000

_Stat = tuple[int, int, int]


def _stat(path: str) -> _Stat | None:
    try:
        s = os.stat(path)
    except OSError:
        return None
    return (s.st_ino, s.st_mtime_ns, s.st_size)


def _project_files(root: str) -> Iterator[str]:
    for folder, dirs, files in os.walk(root):
        # The session's own folder (.formamech-agent) is pinned by the ledger's hash chain.
        dirs[:] = [d for d in dirs if not d.startswith(".") and d != "node_modules"]
        for name in files:
            yield os.path.join(folder, name)


class _Watch:
    """One running call: the project as it was, and what was read of it since."""

    def __init__(self, harness: Any) -> None:
        self.harness = harness
        self.root = os.path.realpath(harness.workspace_root)
        self.before: dict[str, _Stat | None] = {}
        for n, path in enumerate(_project_files(self.root)):
            if n >= _MAX_FILES:
                self.before = {}
                break
            self.before[path] = _stat(path)
        self.read: dict[str, str] = {}

    def opened(self, raw: Any, mode: Any, flags: Any) -> None:
        if not self.before or not isinstance(raw, (str, bytes, os.PathLike)):
            return
        path = os.path.realpath(os.fsdecode(raw))
        known = self.before.get(path)
        if known is None or path in self.read or not _reads(mode, flags):
            return
        if path.startswith(_PACKAGE_ROOT) or _stat(path) != known:
            return  # FormaMech's own code, or a file this call wrote before reading it.
        site = _site()
        if site is not None:
            self.read[path] = site

    def unrecorded(self, used: list[dict[str, Any]]) -> list[str]:
        files = {str(r["path"]) for r in used}
        folders = tuple(f"{r['path']}/" for r in used if r.get("tree"))
        out = []
        for path, site in self.read.items():
            rel = Path(path).relative_to(self.root).as_posix()
            if rel not in files and not rel.startswith(folders or "\0"):
                out.append(f"{rel} (read at {site})")
        return out


def _reads(mode: Any, flags: Any) -> bool:
    if isinstance(mode, str):
        return "r" in mode or ("+" in mode and "w" not in mode and "x" not in mode)
    flags = int(flags or 0)
    return flags & (os.O_WRONLY | os.O_TRUNC) == 0


def _site() -> str | None:
    """Where FormaMech opened the file, or None when it only hashed it for the record."""
    frame: Any = sys._getframe(3)
    site = "outside FormaMech"
    while frame is not None:
        name = frame.f_code.co_filename.replace("\\", "/")
        if name.endswith("/harness/file_hashes.py"):
            return None
        if site == "outside FormaMech" and "/piginot/" in name:
            site = f"{name.rsplit('/piginot/', 1)[1]}:{frame.f_lineno}"
        frame = frame.f_back
    return site


_PACKAGE_ROOT = "\0"
_WATCHED: dict[int, _Watch] = {}  # thread that runs a call -> the call
_LOCAL = threading.local()  # the call a thread is making
_UNRECORDED: list[str] = []


def _on_event(event: str, args: tuple[Any, ...]) -> None:
    if event != "open" or not _WATCHED:
        return
    watch = _WATCHED.pop(threading.get_ident(), None)  # Not while looking into it.
    if watch is not None:
        try:
            watch.opened(*args)
        finally:
            _WATCHED[threading.get_ident()] = watch


def take_unrecorded() -> list[str]:
    """What the calls so far read without recording it; the list is empty afterwards."""
    found, _UNRECORDED[:] = list(_UNRECORDED), []
    return found


def install() -> None:
    """Watch every harness of this process from now on (once; an audit hook stays)."""
    global _PACKAGE_ROOT
    if _PACKAGE_ROOT != "\0":
        return
    import piginot
    from piginot.harness.circuit_breaker import AgentResourceCircuitBreaker
    from piginot.harness.session import FormaMechAgentHarness

    _PACKAGE_ROOT = os.path.realpath(Path(piginot.__file__).parent) + os.sep
    declared_files = FormaMechAgentHarness._declared_files
    execute_guarded = AgentResourceCircuitBreaker.execute_guarded
    append_ledger = FormaMechAgentHarness._append_ledger

    def watched_declared_files(self: Any, spec: Any, args: Any) -> Any:
        _LOCAL.watch = None if spec.needs is None else _Watch(self)
        return declared_files(self, spec, args)

    def watched_execute(self: Any, capability: str, fn: Callable[[], Any]) -> Any:
        watch = getattr(_LOCAL, "watch", None)
        if watch is None or watch.harness.circuit_breaker is not self:
            return execute_guarded(self, capability, fn)

        def run() -> Any:
            me = threading.get_ident()
            _WATCHED[me] = watch
            try:
                return fn()
            finally:
                _WATCHED.pop(me, None)

        try:
            return execute_guarded(self, capability, run)
        finally:
            _LOCAL.watch = watch  # A call made inside this one had its own.

    def watched_append(self: Any, **entry: Any) -> str:
        watch, _LOCAL.watch = getattr(_LOCAL, "watch", None), None
        if watch is not None and watch.harness is self and not entry["dry_run"]:
            _UNRECORDED.extend(
                f"{entry['capability']}: {line}"
                for line in watch.unrecorded(entry.get("used_files") or [])
            )
        return append_ledger(self, **entry)

    FormaMechAgentHarness._declared_files = watched_declared_files  # type: ignore[method-assign]
    AgentResourceCircuitBreaker.execute_guarded = watched_execute  # type: ignore[method-assign,assignment]
    FormaMechAgentHarness._append_ledger = watched_append  # type: ignore[method-assign]
    sys.addaudithook(_on_event)
