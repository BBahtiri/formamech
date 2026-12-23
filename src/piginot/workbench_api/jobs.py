"""Generic background jobs for any harness capability.

Runs ``formamech agent invoke`` in a child process so a long training or solver
run survives browser reloads and cannot block the API. Status, arguments, logs
and the result envelope are file-persisted under
``<root>/.formamech-workbench/jobs/<id>/`` so jobs also survive an API restart.

Jobs run one at a time per project. The harness session ledger is a hash chain,
so two processes appending at once would fork it; serial execution keeps the
chain valid. :meth:`JobStore.busy_job` lets the API refuse a synchronous
invocation while a job owns the session.
"""

from __future__ import annotations

import json
import os
import queue
import signal
import subprocess
import sys
import threading
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

from piginot.workbench_api.projects import META_DIR

JOB_SCHEMA: Final = "formamech.workbench-job-v2"
STATES: Final = ("PENDING", "RUNNING", "SUCCEEDED", "REFUSED", "FAILED", "CANCELLED")
TERMINAL: Final = frozenset({"SUCCEEDED", "REFUSED", "FAILED", "CANCELLED"})
_MAX_LOG_TAIL: Final = 64 * 1024
# Exit code of `agent invoke` for a solve that ran but did not converge.
_NOT_CONVERGED: Final = 3


def _utc_now() -> str:
    return datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


_REPLACE_ATTEMPTS: Final = 50
_READ_ATTEMPTS: Final = 20


def _atomic_write(path: Path, doc: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    # On Windows os.replace fails with WinError 5 while another handle (the API
    # polling job status) has the target open; retry briefly instead of failing.
    for attempt in range(_REPLACE_ATTEMPTS):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if os.name != "nt" or attempt == _REPLACE_ATTEMPTS - 1:
                raise
            time.sleep(0.02 * (attempt + 1) if attempt < 10 else 0.2)


def _read_json(path: Path) -> Any:
    """Read JSON, retrying briefly while a concurrent replace holds the file."""
    for attempt in range(_READ_ATTEMPTS):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (PermissionError, json.JSONDecodeError):
            if attempt == _READ_ATTEMPTS - 1:
                raise
            time.sleep(0.02 * (attempt + 1))
    raise AssertionError("unreachable")


class JobStore:
    """File-persisted serial job queue for one project root."""

    def __init__(
        self,
        root: Path | str,
        *,
        max_fem_solves: int = 32,
        max_dofs: int = 150_000,
        max_call_seconds: float = 600.0,
        autostart: bool = True,
    ) -> None:
        self.root = Path(root).resolve()
        self.jobs_dir = self.root / META_DIR / "jobs"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.max_fem_solves = int(max_fem_solves)
        self.max_dofs = int(max_dofs)
        self.max_call_seconds = float(max_call_seconds)
        self.generation = 0
        self._queue: queue.Queue[str] = queue.Queue()
        self._lock = threading.RLock()
        self._procs: dict[str, subprocess.Popen[bytes]] = {}
        self._cancelled: set[str] = set()
        self._worker: threading.Thread | None = None
        self._stop = threading.Event()
        self._recover()
        if autostart:
            self.start()

    # ---- lifecycle -------------------------------------------------------

    def start(self) -> None:
        with self._lock:
            if self._worker is not None and self._worker.is_alive():
                return
            self._stop.clear()
            self._worker = threading.Thread(
                target=self._run_loop, name="workbench-jobs", daemon=True
            )
            self._worker.start()

    def shutdown(self) -> None:
        self._stop.set()
        with self._lock:
            procs = list(self._procs.values())
        for proc in procs:
            self._terminate(proc)

    def _recover(self) -> None:
        """Mark jobs left RUNNING by a dead server as FAILED; requeue PENDING."""
        for job in self.list_jobs():
            if job["state"] == "RUNNING":
                job["state"] = "FAILED"
                job["error"] = "server restarted while the job was running"
                job["finished_at"] = _utc_now()
                self._write(job)
            elif job["state"] == "PENDING":
                self._queue.put(str(job["id"]))

    # ---- paths and persistence -------------------------------------------

    def _dir(self, job_id: str) -> Path:
        if not job_id or any(c not in "0123456789abcdef" for c in job_id):
            raise KeyError(job_id)
        return self.jobs_dir / job_id

    def _write(self, job: dict[str, Any]) -> None:
        _atomic_write(self._dir(str(job["id"])) / "job.json", job)

    def get(self, job_id: str) -> dict[str, Any]:
        path = self._dir(job_id) / "job.json"
        if not path.is_file():
            raise KeyError(job_id)
        doc = _read_json(path)
        if not isinstance(doc, dict):
            raise KeyError(job_id)
        return doc

    def list_jobs(self) -> list[dict[str, Any]]:
        jobs: list[dict[str, Any]] = []
        for path in sorted(self.jobs_dir.glob("*/job.json")):
            try:
                doc = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(doc, dict) and "id" in doc:
                jobs.append(doc)
        jobs.sort(key=lambda j: str(j.get("created_at", "")), reverse=True)
        return jobs

    def busy_job(self) -> str | None:
        """Return the id of the job that currently owns the harness session."""
        for job in self.list_jobs():
            if job["state"] == "RUNNING":
                return str(job["id"])
        return None

    # ---- submit / cancel ---------------------------------------------------

    def submit(
        self,
        capability: str,
        arguments: dict[str, Any],
        *,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        job_id = uuid.uuid4().hex[:16]
        directory = self._dir(job_id)
        directory.mkdir(parents=True, exist_ok=False)
        _atomic_write(directory / "args.json", arguments)
        job: dict[str, Any] = {
            "schema": JOB_SCHEMA,
            "id": job_id,
            "capability": capability,
            "dry_run": bool(dry_run),
            "state": "PENDING",
            "created_at": _utc_now(),
            "started_at": None,
            "finished_at": None,
            "exit_code": None,
            "error": None,
            "error_code": None,
            "ok": None,
        }
        self._write(job)
        self._queue.put(job_id)
        return job

    def cancel(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            job = self.get(job_id)
            if job["state"] in TERMINAL:
                return job
            self._cancelled.add(job_id)
            proc = self._procs.get(job_id)
            if proc is not None:
                self._terminate(proc)
            else:
                job["state"] = "CANCELLED"
                job["finished_at"] = _utc_now()
                self._write(job)
            return self.get(job_id)

    @staticmethod
    def _terminate(proc: subprocess.Popen[bytes]) -> None:
        if proc.poll() is not None:
            return
        try:
            if sys.platform == "win32":  # pragma: no cover - Windows
                proc.terminate()
            else:
                os.killpg(proc.pid, signal.SIGTERM)
        except (OSError, ProcessLookupError):
            pass

    # ---- logs and results --------------------------------------------------

    def log_tail(self, job_id: str, offset: int = 0) -> dict[str, Any]:
        """Return log text after ``offset`` (for polling or SSE streaming)."""
        path = self._dir(job_id) / "stderr.log"
        if not path.is_file():
            return {"text": "", "offset": 0}
        with path.open("rb") as handle:
            handle.seek(max(0, offset))
            data = handle.read(_MAX_LOG_TAIL)
            new_offset = handle.tell()
        return {"text": data.decode("utf-8", errors="replace"), "offset": new_offset}

    def arguments(self, job_id: str) -> dict[str, Any] | None:
        """What the job was submitted with."""
        return self._document(job_id, "args.json")

    def result(self, job_id: str) -> dict[str, Any] | None:
        return self._document(job_id, "result.json")

    def _document(self, job_id: str, name: str) -> dict[str, Any] | None:
        path = self._dir(job_id) / name
        if not path.is_file():
            return None
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return doc if isinstance(doc, dict) else None

    # ---- worker ------------------------------------------------------------

    def _run_loop(self) -> None:
        while not self._stop.is_set():
            try:
                job_id = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                self._run_one(job_id)
            except Exception as exc:  # keep the worker alive
                try:
                    job = self.get(job_id)
                    job["state"] = "FAILED"
                    job["error"] = f"{type(exc).__name__}: {exc}"
                    job["finished_at"] = _utc_now()
                    self._write(job)
                except KeyError:
                    pass

    def _run_one(self, job_id: str) -> None:
        job = self.get(job_id)
        if job["state"] != "PENDING":
            return
        directory = self._dir(job_id)
        argv = [
            sys.executable,
            "-c",
            "import sys; from piginot.cli import main; "
            "raise SystemExit(main(sys.argv[1:], prog='formamech'))",
            "agent",
            "invoke",
            str(job["capability"]),
            "--workspace",
            str(self.root),
            "--args-file",
            str(directory / "args.json"),
            "--output",
            str(directory / "result.json"),
            "--max-fem-solves",
            str(self.max_fem_solves),
            "--max-dofs",
            str(self.max_dofs),
            "--max-call-seconds",
            str(self.max_call_seconds),
            "--client",
            "workbench",
        ]
        if job.get("dry_run"):
            argv.append("--dry-run")
        job["state"] = "RUNNING"
        job["started_at"] = _utc_now()
        self._write(job)
        with (
            (directory / "stdout.log").open("wb") as out,
            (directory / "stderr.log").open("wb") as err,
        ):
            popen_kwargs: dict[str, Any] = {}
            if os.name == "posix":
                popen_kwargs["start_new_session"] = True
            proc = subprocess.Popen(  # noqa: S603 - fixed argv, no shell
                argv, stdout=out, stderr=err, cwd=str(self.root), **popen_kwargs
            )
            with self._lock:
                self._procs[job_id] = proc
            while proc.poll() is None:
                if self._stop.is_set():
                    self._terminate(proc)
                time.sleep(0.1)
        with self._lock:
            self._procs.pop(job_id, None)
            cancelled = job_id in self._cancelled
        code = proc.returncode
        job = self.get(job_id)
        job["exit_code"] = code
        job["finished_at"] = _utc_now()
        result = self.result(job_id)
        if cancelled:
            job["state"] = "CANCELLED"
        elif code == 0:
            job["state"] = "SUCCEEDED"
            job["ok"] = True
        elif code == _NOT_CONVERGED and result is not None and result.get("ok") is True:
            # It ran to its end and has a result to look at, which is not a solution.
            job["state"] = "SUCCEEDED"
            job["ok"] = True
            job["error_code"] = str(result.get("error_code"))
            job["error"] = str(result.get("error_message") or job["error_code"])
        elif result is not None and result.get("ok") is False:
            job["state"] = "REFUSED"
            job["ok"] = False
            job["error_code"] = result.get("error_code")
            job["error"] = str(result.get("error_message") or result.get("error_code"))
        else:
            job["state"] = "FAILED"
            job["ok"] = False
            tail = self.log_tail(job_id)["text"].strip().splitlines()
            job["error"] = tail[-1] if tail else f"exit code {code}"
        self._write(job)
        self.generation += 1
