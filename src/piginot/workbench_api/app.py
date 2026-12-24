"""FastAPI application serving the Workbench API and the built React app.

Requires the optional ``workbench`` extra (``pip install 'formamech[workbench]'``).
All behaviour that matters (validation, budgets, ledger, refusals) lives in the
harness; this module only exposes it over HTTP.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from piginot import __version__
from piginot._filelock import LockTimeoutError
from piginot.harness import FormaMechAgentHarness, HarnessBudget, HarnessSessionState
from piginot.harness.domains.banded_answers import checks_in_ledger
from piginot.workbench_api import doctor as doctor_mod
from piginot.workbench_api.jobs import TERMINAL, JobStore
from piginot.workbench_api.measurements import measure_costs
from piginot.workbench_api.pages import page_catalog, page_for
from piginot.workbench_api.projects import ProjectStore
from piginot.workbench_api.reuse import reuse_curves
from piginot.workbench_api.runs import list_runs, run_detail
from piginot.workbench_api.security import (
    MAX_UPLOAD_BYTES,
    PathEscapeError,
    resolve_inside,
    token_matches,
)
from piginot.workbench_api.validation_examples import EXAMPLE_KINDS, example_document

API_PREFIX = "/api/v1"
_UPLOAD_SUFFIXES = frozenset(
    {
        ".step",
        ".stp",
        ".stl",
        ".dxf",
        ".brep",
        ".json",
        ".zip",
        ".inp",
        ".cdb",
        ".bdf",
        ".k",
        ".npz",
        ".safetensors",
        ".vtu",
        ".xdmf",
        ".csv",
        ".fmb",
        ".urdf",
        ".xml",
    }
)
MAX_HASH_BYTES = 1 << 30
# How long a synchronous invocation waits while another client of the project runs a call.
SYNC_LOCK_TIMEOUT_S = 5.0
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


class InvokeRequest(BaseModel):
    arguments: dict[str, Any] = Field(default_factory=dict)
    dry_run: bool = False


class JobRequest(BaseModel):
    capability: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)
    dry_run: bool = False


class ReuseCurvesRequest(BaseModel):
    costs: dict[str, Any]
    revision: str = "parameter_shift"
    expected_queries: float = Field(default=500.0, gt=0)
    max_queries: float = Field(default=100_000.0, gt=1)


class PlanStep(BaseModel):
    capability: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)


class PlanRequest(BaseModel):
    steps: list[PlanStep] = Field(min_length=1, max_length=40)


class ProjectPatch(BaseModel):
    name: str = Field(min_length=1, max_length=120)


class MoreSolves(BaseModel):
    """What the person at the Workbench wants to have left of the session's limits."""

    fem_solves: int = Field(ge=1, le=2000)
    seconds: float = Field(default=1_800.0, gt=0, le=86_400.0)


class HarnessGate:
    """Single shared harness session for synchronous invocations.

    Reloads the persisted session after a job finished, because the job process
    appended to the same hash-chained ledger.
    """

    def __init__(self, root: Path, budget: HarnessBudget, jobs: JobStore) -> None:
        self.root = root
        self.budget = budget
        self.jobs = jobs
        self.lock = threading.RLock()
        self._harness: FormaMechAgentHarness | None = None
        self._generation = -1

    def get(self) -> FormaMechAgentHarness:
        with self.lock:
            stale = self._generation != self.jobs.generation
            if self._harness is None or stale:
                session = self.root / ".formamech-agent" / "session.json"
                client = {"kind": "workbench"}
                if session.is_file():
                    self._harness = FormaMechAgentHarness.resume(
                        self.root, client=client
                    )
                else:
                    self._harness = FormaMechAgentHarness(
                        self.root, budget=self.budget, client=client
                    )
                # A request thread waits only briefly while a job or an agent over
                # MCP runs a call; the caller gets SESSION_BUSY instead of a hang.
                self._harness.session_lock_timeout_s = SYNC_LOCK_TIMEOUT_S
                self._generation = self.jobs.generation
            return self._harness

    def grant_startup_budget(self) -> bool:
        """Give a resumed session this Workbench's own budget, once per start.

        A project can hold a session that another client (an MCP agent, the CLI)
        spent. The person who starts the Workbench with ``--max-fem-solves N`` means
        N solves for this Workbench, so a resumed session gets at least that much
        left on top of what it spent (never less than it had), and the grant is
        written to the ledger. Jobs resume the same session, so they see it too.
        """
        session = self.root / ".formamech-agent" / "session.json"
        if not session.is_file():
            return False
        with self.lock:
            try:
                harness = self.get()
            except ValueError:
                # A session that cannot be resumed (a tampered ledger) grants nothing;
                # the same error reaches the person on the first harness call.
                return False
            left = harness.budget.max_fem_solves - harness.fem_solves_used
            if (
                harness.state is not HarnessSessionState.BUDGET_EXHAUSTED
                and left >= self.budget.max_fem_solves
            ):
                # Enough left already; a start records nothing.
                return False
            try:
                return harness.grant_headroom(
                    self.budget,
                    reason=(
                        "Workbench started with --max-fem-solves "
                        f"{self.budget.max_fem_solves} on a resumed session"
                    ),
                )
            except LockTimeoutError:
                # Another client (an agent over MCP, a job) is running a call. The
                # Workbench starts anyway; a refused call's hint says how to grant more.
                return False

    def allow(self, more: MoreSolves) -> bool:
        """Make sure so many FEM solves, and so much time for them, are left.

        Asked for by the person at the Workbench, never by an agent over MCP. The
        ledger records it like every other grant.
        """
        with self.lock:
            return self.get().grant_headroom(
                HarnessBudget(
                    max_fem_solves=more.fem_solves,
                    max_training_epochs=0,
                    max_wall_time_s=more.seconds,
                ),
                reason=f"{more.fem_solves} FEM solves allowed in the Workbench",
            )


def _error(status: int, code: str, message: str) -> HTTPException:
    return HTTPException(status_code=status, detail={"error": code, "message": message})


def create_app(
    workspace_root: Path | str,
    *,
    token: str | None = None,
    static_dir: Path | str | None = None,
    allowed_hosts: tuple[str, ...] = ("127.0.0.1", "localhost", "[::1]"),
    budget: HarnessBudget | None = None,
    max_job_seconds: float = 600.0,
    start_jobs: bool = True,
) -> FastAPI:
    """Build the Workbench ASGI app for one project directory."""
    root = Path(workspace_root).resolve()
    project = ProjectStore(root)
    project.ensure()
    harness_budget = budget or HarnessBudget(max_fem_solves=32, max_dofs=150_000)
    jobs = JobStore(
        root,
        max_fem_solves=harness_budget.max_fem_solves,
        max_dofs=harness_budget.max_dofs,
        max_call_seconds=max_job_seconds,
        autostart=start_jobs,
    )
    gate = HarnessGate(root, harness_budget, jobs)
    gate.grant_startup_budget()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            jobs.shutdown()

    app = FastAPI(
        lifespan=lifespan,
        title="FormaMech Workbench API",
        version=__version__,
        docs_url=f"{API_PREFIX}/docs",
        openapi_url=f"{API_PREFIX}/openapi.json",
    )
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(allowed_hosts))
    app.state.jobs = jobs
    app.state.gate = gate
    app.state.project = project

    def require_token(request: Request) -> None:
        auth = request.headers.get("authorization", "")
        supplied = auth[7:] if auth.lower().startswith("bearer ") else None
        supplied = supplied or request.headers.get("x-formamech-token")
        if not token_matches(token, supplied):
            raise _error(401, "unauthorized", "missing or invalid session token")

    api = Depends(require_token)

    # ---- meta ------------------------------------------------------------

    @app.get(f"{API_PREFIX}/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "version": __version__}

    @app.get(f"{API_PREFIX}/pages", dependencies=[api])
    def pages() -> list[dict[str, str]]:
        return page_catalog()

    @app.get(f"{API_PREFIX}/doctor", dependencies=[api])
    def doctor() -> dict[str, Any]:
        return doctor_mod.run_checks()

    @app.get(f"{API_PREFIX}/reference-solvers", dependencies=[api])
    def reference_solvers() -> dict[str, Any]:
        """Solvers a claim can be stated against, which are usable, and the project's choice.

        Read-only and not ledgered, so the Validate page can show it on every visit.
        Choosing a solver goes through ``validate.select_reference_solver``, which is.
        """
        from piginot.reference_solvers import (
            IN_HOUSE_SOLVER_ID,
            detect_reference_solvers,
        )

        metadata = gate.get().snapshot().document().get("metadata", {})
        chosen = (
            metadata.get("reference_solver") if isinstance(metadata, dict) else None
        )
        return {
            "selected": chosen
            if isinstance(chosen, str) and chosen
            else IN_HOUSE_SOLVER_ID,
            "default": IN_HOUSE_SOLVER_ID,
            "solvers": list(detect_reference_solvers()),
        }

    # ---- capabilities ----------------------------------------------------

    def _summaries() -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for cap in gate.get().registry.list_capabilities():
            item = dict(cap)
            item["page"] = page_for(str(cap["name"]))
            out.append(item)
        return out

    @app.get(f"{API_PREFIX}/capabilities", dependencies=[api])
    def capabilities(
        page: str | None = None, search: str | None = None
    ) -> list[dict[str, Any]]:
        items = _summaries()
        if page:
            items = [c for c in items if c["page"] == page]
        if search:
            needle = search.lower()
            items = [
                c
                for c in items
                if needle in str(c["name"]).lower()
                or needle in str(c["summary"]).lower()
                or any(needle in str(t).lower() for t in c.get("tags", []))
            ]
        return items

    @app.get(f"{API_PREFIX}/capabilities/{{name}}", dependencies=[api])
    def capability(name: str) -> dict[str, Any]:
        registry = gate.get().registry
        if not registry.has(name):
            raise _error(404, "unknown_capability", name)
        doc = dict(registry.describe(name))
        doc["page"] = page_for(name)
        return doc

    @app.post(f"{API_PREFIX}/capabilities/{{name}}/invoke", dependencies=[api])
    def invoke(name: str, body: InvokeRequest) -> JSONResponse:
        busy = jobs.busy_job()
        if busy is not None:
            raise _error(
                409,
                "session_busy",
                f"job {busy} owns the harness session; wait for it or cancel it",
            )
        with gate.lock:
            harness = gate.get()
            if not harness.registry.has(name):
                raise _error(404, "unknown_capability", name)
            env = harness.invoke(name, body.arguments, dry_run=body.dry_run)
        return JSONResponse(env.document(), status_code=200 if env.ok else 422)

    # ---- jobs ------------------------------------------------------------

    @app.post(f"{API_PREFIX}/jobs", dependencies=[api], status_code=202)
    def submit_job(body: JobRequest) -> dict[str, Any]:
        if not gate.get().registry.has(body.capability):
            raise _error(404, "unknown_capability", body.capability)
        return jobs.submit(body.capability, body.arguments, dry_run=body.dry_run)

    @app.get(f"{API_PREFIX}/jobs", dependencies=[api])
    def list_jobs() -> list[dict[str, Any]]:
        return jobs.list_jobs()

    @app.get(f"{API_PREFIX}/jobs/{{job_id}}", dependencies=[api])
    def get_job(job_id: str) -> dict[str, Any]:
        try:
            job = jobs.get(job_id)
        except KeyError:
            raise _error(404, "unknown_job", job_id) from None
        job["result"] = jobs.result(job_id)
        # What the run was given, so a page can start it again with one thing changed.
        job["arguments"] = jobs.arguments(job_id)
        return job

    @app.post(f"{API_PREFIX}/jobs/{{job_id}}/cancel", dependencies=[api])
    def cancel_job(job_id: str) -> dict[str, Any]:
        try:
            return jobs.cancel(job_id)
        except KeyError:
            raise _error(404, "unknown_job", job_id) from None

    @app.get(f"{API_PREFIX}/jobs/{{job_id}}/events", dependencies=[api])
    def job_events(job_id: str) -> StreamingResponse:
        try:
            jobs.get(job_id)
        except KeyError:
            raise _error(404, "unknown_job", job_id) from None

        def stream() -> Iterator[str]:
            offset = 0
            last = ""
            deadline = time.monotonic() + 6 * 3600
            while time.monotonic() < deadline:
                job = jobs.get(job_id)
                snapshot = json.dumps(job, sort_keys=True)
                if snapshot != last:
                    last = snapshot
                    yield f"event: state\ndata: {snapshot}\n\n"
                log = jobs.log_tail(job_id, offset)
                if log["text"]:
                    offset = int(log["offset"])
                    yield f"event: log\ndata: {json.dumps(log['text'])}\n\n"
                if job["state"] in TERMINAL and not log["text"]:
                    yield "event: done\ndata: {}\n\n"
                    return
                time.sleep(0.4)

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    # ---- project, uploads, artifacts, ledger -------------------------------

    @app.get(f"{API_PREFIX}/project", dependencies=[api])
    def get_project() -> dict[str, Any]:
        return project.describe()

    @app.put(f"{API_PREFIX}/project", dependencies=[api])
    def patch_project(body: ProjectPatch) -> dict[str, Any]:
        try:
            project.rename(body.name)
        except ValueError as exc:
            raise _error(422, "invalid_name", str(exc)) from None
        return project.describe()

    @app.put(f"{API_PREFIX}/project/uploads/{{filename}}", dependencies=[api])
    async def upload(filename: str, request: Request) -> dict[str, Any]:
        clean = _SAFE_NAME.sub("_", Path(filename).name).strip("._")
        suffix = Path(clean).suffix.lower()
        if not clean or suffix not in _UPLOAD_SUFFIXES:
            raise _error(
                415, "unsupported_file", f"allowed types: {sorted(_UPLOAD_SUFFIXES)}"
            )
        declared = request.headers.get("content-length")
        if (
            declared is not None
            and declared.isdigit()
            and int(declared) > MAX_UPLOAD_BYTES
        ):
            raise _error(413, "too_large", f"limit is {MAX_UPLOAD_BYTES} bytes")
        target_dir = root / "uploads"
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / clean
        tmp = target.with_suffix(target.suffix + ".part")
        digest = hashlib.sha256()
        size = 0
        try:
            with tmp.open("wb") as handle:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > MAX_UPLOAD_BYTES:
                        raise _error(
                            413, "too_large", f"limit is {MAX_UPLOAD_BYTES} bytes"
                        )
                    digest.update(chunk)
                    handle.write(chunk)
            tmp.replace(target)
        finally:
            if tmp.exists():
                tmp.unlink()
        return {
            "path": target.relative_to(root).as_posix(),
            "bytes": size,
            "sha256": digest.hexdigest(),
        }

    @app.get(f"{API_PREFIX}/project/artifacts/{{path:path}}", dependencies=[api])
    def artifact(path: str) -> FileResponse:
        try:
            target = resolve_inside(root, path)
        except PathEscapeError:
            raise _error(403, "path_escape", "path leaves the project root") from None
        if not target.is_file():
            raise _error(404, "not_found", path)
        return FileResponse(target)

    @app.get(f"{API_PREFIX}/project/measurements", dependencies=[api])
    def measurements() -> dict[str, Any]:
        """Median measured costs per role, from this project's ledger."""
        harness = gate.get()
        registry = harness.registry

        def cost_class_of(name: str) -> str:
            if not registry.has(name):
                return ""
            return str(registry.describe(name).get("cost_class", ""))

        return measure_costs(harness.read_ledger(), cost_class_of)

    @app.get(f"{API_PREFIX}/examples/{{kind}}", dependencies=[api])
    def validation_example(kind: str) -> dict[str, Any]:
        """A small synthetic input file for a Validate tool, to show its layout."""
        try:
            return example_document(kind)
        except KeyError:
            raise _error(
                404, "unknown_example", f"kinds: {', '.join(EXAMPLE_KINDS)}"
            ) from None

    @app.get(f"{API_PREFIX}/project/files", dependencies=[api])
    def project_files(suffix: str = "", limit: int = 500) -> list[dict[str, Any]]:
        """Project files, optionally filtered by comma-separated suffixes."""
        return project.list_files(suffix.split(","), limit)

    @app.get(f"{API_PREFIX}/project/fields", dependencies=[api])
    def fields(path: str) -> dict[str, Any]:
        """Arrays of a result ``.npz`` as JSON for the 3D viewer."""
        try:
            target = resolve_inside(root, path)
        except PathEscapeError:
            raise _error(403, "path_escape", "path leaves the project root") from None
        if target.suffix.lower() != ".npz" or not target.is_file():
            raise _error(404, "not_found", path)
        import numpy as np

        out: dict[str, Any] = {}
        with np.load(target, allow_pickle=False) as data:
            for name in data.files:
                arr = np.asarray(data[name])
                if arr.dtype.kind not in "fiub" or arr.size > 2_000_000:
                    continue
                flat = arr.astype(float)
                out[name] = {
                    "shape": list(arr.shape),
                    "min": float(flat.min()) if flat.size else 0.0,
                    "max": float(flat.max()) if flat.size else 0.0,
                    "data": np.round(flat, 7).ravel().tolist(),
                }
        return {"path": path, "fields": out}

    @app.post(f"{API_PREFIX}/reuse/curves", dependencies=[api])
    def reuse_curves_endpoint(body: ReuseCurvesRequest) -> dict[str, Any]:
        try:
            return reuse_curves(
                body.costs,
                revision=body.revision,
                expected_queries=body.expected_queries,
                max_queries=body.max_queries,
            )
        except (TypeError, ValueError) as exc:
            raise _error(422, "invalid_costs", str(exc)) from None

    @app.post(f"{API_PREFIX}/plan/check", dependencies=[api])
    def plan_check(body: PlanRequest) -> dict[str, Any]:
        """Check a plan of capability calls against the project (``discover.check_plan``).

        Read-only and not ledgered, so a page can show it on every visit; an
        agent calls the capability, which is.
        """
        try:
            return gate.get().check_plan([s.model_dump() for s in body.steps])
        except (TypeError, ValueError) as exc:
            raise _error(422, "invalid_plan", str(exc)) from None

    @app.get(f"{API_PREFIX}/robot/status", dependencies=[api])
    def robot_status(robot: str | None = None) -> dict[str, Any]:
        """Where the project's robot stands (``robotics.robot_status``).

        Read-only and not ledgered, so the robot card can show it on every visit.
        """
        try:
            return gate.get().robot_status(robot or None)
        except PermissionError as exc:
            raise _error(403, "path_escape", str(exc)) from None
        except FileNotFoundError as exc:
            raise _error(404, "not_found", str(exc)) from None
        except ValueError as exc:
            raise _error(422, "invalid_robot", str(exc)) from None

    @app.get(f"{API_PREFIX}/ledger", dependencies=[api])
    def ledger(offset: int = 0, limit: int = 100, tail: bool = False) -> dict[str, Any]:
        """Ledger entries, oldest first. ``tail`` returns the newest ``limit``."""
        entries = gate.get().read_ledger()
        limit = max(1, min(int(limit), 500))
        start = max(0, len(entries) - limit) if tail else max(0, int(offset))
        return {
            "total": len(entries),
            "offset": start,
            "entries": entries[start : start + limit],
        }

    @app.get(f"{API_PREFIX}/ledger/lineage", dependencies=[api])
    def ledger_lineage() -> dict[str, Any]:
        """Where each project file came from, from both ledgers (PROV-O JSON-LD).

        Read-only and not ledgered, so the Ledger panel can show it on every
        visit; ``governance.export_lineage`` writes the same graph to the project.
        """
        from piginot.governance.lineage import build_lineage

        harness = gate.get()
        return build_lineage(
            harness.workspace_root,
            harness.read_ledger(),
            harness_chain=harness.verify_ledger(),
        )

    @app.get(f"{API_PREFIX}/runs", dependencies=[api])
    def runs(
        capability: str | None = None,
        origin: str | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        """Successful runs of the project from every client (Workbench, agent, CLI)."""
        harness = gate.get()
        return list_runs(
            harness.session_dir,
            harness.read_ledger(),
            capability=capability or None,
            origin=origin or None,
            limit=max(1, min(int(limit), 500)),
        )

    @app.get(f"{API_PREFIX}/runs/{{entry_sha256}}", dependencies=[api])
    def run(entry_sha256: str) -> dict[str, Any]:
        """One run with its result, if the stored result still matches the ledger."""
        harness = gate.get()
        doc = run_detail(harness.session_dir, harness.read_ledger(), entry_sha256)
        if doc is None:
            raise _error(404, "not_found", entry_sha256)
        return doc

    @app.get(f"{API_PREFIX}/project/sha256", dependencies=[api])
    def project_sha256(path: str) -> dict[str, Any]:
        """SHA-256 of a project file, for sign-offs that must name what they approve."""
        try:
            target = resolve_inside(root, path)
        except PathEscapeError:
            raise _error(403, "path_escape", "path leaves the project root") from None
        if not target.is_file():
            raise _error(404, "not_found", path)
        size = target.stat().st_size
        if size > MAX_HASH_BYTES:
            raise _error(413, "too_large", f"limit is {MAX_HASH_BYTES} bytes")
        digest = hashlib.sha256()
        with target.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        return {"path": path, "sha256": digest.hexdigest(), "bytes": size}

    @app.post(f"{API_PREFIX}/ledger/verify", dependencies=[api])
    def verify_ledger() -> dict[str, Any]:
        harness = gate.get()
        ok, errors = harness.verify_ledger()
        return {
            "ok": ok,
            "errors": list(errors),
            "restarts": list(harness.ledger_restarts()),
            "band_checks": checks_in_ledger(harness.read_ledger()),
        }

    @app.get(f"{API_PREFIX}/session", dependencies=[api])
    def session() -> dict[str, Any]:
        harness = gate.get()
        return {
            "session_id": harness.session_id,
            "snapshot": harness.snapshot().document(),
            "budget": harness.budget_status(),
            "busy_job": jobs.busy_job(),
        }

    @app.post(f"{API_PREFIX}/session/budget", dependencies=[api])
    def allow_solves(body: MoreSolves) -> dict[str, Any]:
        try:
            granted = gate.allow(body)
        except LockTimeoutError as exc:
            raise _error(
                409,
                "SESSION_BUSY",
                "A run is using this project. Allow more solves when it has ended.",
            ) from exc
        return {"granted": granted, "budget": gate.get().budget_status()}

    # ---- static app ------------------------------------------------------

    static = None if static_dir is None else Path(static_dir).resolve()
    if static is not None and (static / "index.html").is_file():
        index = static / "index.html"

        @app.get("/{full_path:path}", include_in_schema=False)
        def spa(full_path: str) -> FileResponse:
            if full_path.startswith("api/"):
                raise _error(404, "not_found", full_path)
            try:
                candidate = resolve_inside(static, full_path)
            except PathEscapeError:
                return FileResponse(index)
            if full_path and candidate.is_file():
                return FileResponse(candidate)
            return FileResponse(index)

    return app
