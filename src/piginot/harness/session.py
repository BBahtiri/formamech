"""Persistent, sandboxed, hash-chained AI-agent harness session runtime (V4-0)."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import threading
import time
import uuid
from collections.abc import Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from piginot._filelock import LockTimeoutError, exclusive_lock
from piginot.certify.requirement_contract import (
    ContractNotSatisfiedError,
    OpenContractError,
)
from piginot.contracts.canonical import canonical_json_bytes
from piginot.contracts.convergence import SolveNotConvergedError
from piginot.contracts.errors import UnitMismatchError, UnsupportedUnitError
from piginot.contracts.state_machine import (
    InvalidTransitionError,
    StateSnapshot,
)
from piginot.harness.circuit_breaker import (
    AgentResourceCircuitBreaker,
    BackendUnavailableError,
    BreakEvenNotMetError,
    CallResourceExhaustedError,
    EpistemicElevationError,
    MatrixConditioningAudit,
    MeshQualityAudit,
    PathologicalMeshError,
    writing_results,
)
from piginot.harness.contracts import (
    HARNESS_LEDGER_ENTRY_SCHEMA,
    HARNESS_SESSION_MACHINE,
    HARNESS_SESSION_SCHEMA,
    CapabilityDomain,
    CapabilitySpec,
    CostClass,
    HarnessBudget,
    HarnessEnvelope,
    HarnessSessionState,
)
from piginot.harness.convergence import unsolved_outcome, unsolved_refusal
from piginot.harness.file_hashes import changed_rows, hash_project_paths
from piginot.harness.registry import CapabilityRegistry, validate_json_schema_args
from piginot.harness.units import UNIT_MISMATCH_HINT, coerce_quantities
from piginot.mcp_server import (
    ProblemTooLargeError,
    ResourceLimitError,
    SandboxViolationError,
)
from piginot.reference_solvers import ReferenceSolverUnavailableError

if TYPE_CHECKING:
    from piginot.harness.artifacts import ArtifactKind
    from piginot.harness.robot_status import ProjectView

_GENESIS_SHA = "0" * 64


def _utc_now() -> str:
    return datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_doc(doc: object) -> str:
    return hashlib.sha256(canonical_json_bytes(doc)).hexdigest()


def _with_recorded(
    declared: Sequence[dict[str, Any]], recorded: Sequence[dict[str, Any]]
) -> list[dict[str, Any]]:
    """The declared inputs of a run, then those it reported while it ran."""
    named = {str(r["path"]) for r in declared}
    return [*declared, *(r for r in recorded if str(r["path"]) not in named)]


#: Where each successful result is kept, under the session directory.
RESULTS_DIRNAME = "results"
#: Results larger than this are not kept (the ledger entry then has no result hash).
MAX_STORED_RESULT_BYTES = 16 * 1024 * 1024
_SHA = re.compile(r"^[0-9a-f]{64}$")


def stored_result_path(session_dir: Path, sha: object) -> Path | None:
    """Where the result a ledger entry names is kept, or None when it names none."""
    if not isinstance(sha, str) or not _SHA.match(sha):
        return None
    return session_dir / RESULTS_DIRNAME / f"{sha}.json"


def read_stored_result(session_dir: Path, sha: object) -> tuple[str, Any]:
    """A kept result, only if its bytes still hash to what the ledger recorded.

    Returns ``(status, result)``: ``verified``, or ``not_kept``, ``missing`` or ``changed``
    with ``None``.
    """
    path = stored_result_path(session_dir, sha)
    if path is None:
        return "not_kept", None
    if not path.is_file():
        return "missing", None
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != sha:
        return "changed", None
    return "verified", json.loads(payload)


# Which install brings back a missing package, by its import name.
_INSTALL_HINTS: dict[str, str] = {
    "safetensors": "pip install 'formamech[ml]'",
    "torch": "pip install 'formamech[ml]'",
    "gmsh": "pip install 'formamech[cad-gpl]'",
    "build123d": "pip install 'formamech[cad-occ]'",
    "OCP": "pip install 'formamech[cad-occ]'",
    "skfem": "pip install 'formamech[fem]'",
    "onnx": "pip install 'formamech[export]'",
    "onnxruntime": "pip install 'formamech[export]'",
    "pyamg": "pip install 'formamech[scale]'",
    "pytetwild": "pip install 'formamech[cad-skin]'",
    "mcp": "pip install 'formamech[mcp]'",
    "mujoco": "pip install 'formamech[sim-mujoco]'",
    "numba": "pip install 'formamech[realtime]'",
}
_SYSTEM_LIBRARY = re.compile(
    r"\.so(\.\d+)*\b|\.dll\b|\.dylib\b|shared object", re.IGNORECASE
)


def _missing_dependency(exc: BaseException) -> str | None:
    """What is missing when a call failed for want of a package or a system library, else None.

    A missing dependency is not a problem with the arguments, so it must not be reported as one:
    the person would be sent to fix inputs that are fine.
    """
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, ModuleNotFoundError) and current.name:
            root = current.name.split(".")[0]
            hint = _INSTALL_HINTS.get(root)
            return f"The Python package `{root}` is not installed." + (
                f" Install it with: {hint}." if hint else ""
            )
        if isinstance(current, OSError) and _SYSTEM_LIBRARY.search(str(current)):
            detail = str(current)
            extra = (
                " On Debian or Ubuntu: apt install libglu1-mesa."
                if "libGLU" in detail
                else ""
            )
            return f"A system library is missing: {detail}.{extra}"
        if isinstance(current, ImportError):
            return f"An optional component failed to load: {current}."
        current = current.__cause__
    if getattr(exc, "rule", None) == "dependency":
        return str(exc).removeprefix("[dependency] ")
    return None


def _error_recovery(exc: Exception) -> tuple[str, str, tuple[str, ...]]:
    if isinstance(exc, BreakEvenNotMetError):
        return (
            "BREAK_EVEN_NOT_MET",
            "Exact FEM is cheaper for the expected query count; call the fem.* capability directly or raise expected_queries with evidence.",
            ("discover.capabilities", "governance.verify_session_ledger"),
        )
    if isinstance(exc, BackendUnavailableError):
        return (
            "BACKEND_UNAVAILABLE",
            "Install the optional backend named in the message, or choose a backend that is installed.",
            ("discover.describe", "discover.capabilities"),
        )
    external = sys.modules.get("piginot.fem.external_solvers")
    if isinstance(exc, ReferenceSolverUnavailableError) or (
        external is not None and isinstance(exc, external.OracleUnavailableError)
    ):
        # The first is the reference solver this project chose; the second a solver
        # that was run directly. Only loaded when an external solver was asked for, so
        # an instance can not exist without it. Either carries what to do about it.
        return (
            "BACKEND_UNAVAILABLE",
            f"{exc.recovery_hint} Or choose another reference solver "
            "(validate.list_reference_solvers shows which are ready).",
            ("validate.list_reference_solvers", "discover.backends"),
        )
    # After the backend-specific cases above, which carry their own install hint.
    missing = _missing_dependency(exc)
    if missing is not None:
        return (
            "MISSING_DEPENDENCY",
            f"{missing} This is an installation issue, not a problem with the arguments: "
            "`formamech doctor` (or Preflight in the Workbench) lists what is missing.",
            ("discover.backends",),
        )
    if isinstance(exc, ContractNotSatisfiedError):
        # The refusal names what is missing, so the agent gathers that evidence
        # instead of retrying the close or loosening the contract.
        return ("CONTRACT_NOT_SATISFIED", exc.recovery_hint, exc.next_actions)
    if isinstance(exc, EpistemicElevationError):
        return (
            "EPISTEMIC_ELEVATION_FORBIDDEN",
            "Remove ClaimLevel/ExperimentalValidationTier override keys; epistemic tiers are strictly solver-computed read-only outputs.",
            ("discover.describe", "governance.verify_session_ledger"),
        )
    if isinstance(exc, PathologicalMeshError):
        return (
            "PATHOLOGICAL_MESH_REFUSED",
            "Remesh or repair sliver/inverted elements (increase mesh size or check CAD geometry) before retrying FEM assembly.",
            ("cad.generate_sample_3d", "discover.workspace_tree"),
        )
    if isinstance(exc, CallResourceExhaustedError):
        return (
            "CALL_RESOURCE_LIMIT",
            "Reduce mesh DOFs/stiffness contrast or split workload within per-call wall-time and RSS ceilings.",
            ("discover.capabilities", "governance.verify_session_ledger"),
        )
    if isinstance(exc, SandboxViolationError):
        return (
            "SANDBOX_VIOLATION",
            "Use a relative path inside the configured workspace root.",
            ("discover.workspace_tree",),
        )
    if isinstance(exc, SolveNotConvergedError):
        return (exc.error_code, *unsolved_refusal(exc))
    if isinstance(exc, ProblemTooLargeError):
        return (
            "PROBLEM_TOO_LARGE",
            "The mesh has more unknowns than this session allows, so nothing was solved. "
            "Use a coarser mesh (a larger mesh_size_mm). The limit is set when a session "
            "starts: a new workspace opened with a larger --max-dofs allows more, if this "
            "machine has the memory for it.",
            ("cad.generate_sample_3d", "cad.import_3d", "discover.workspace_tree"),
        )
    if isinstance(exc, ResourceLimitError):
        return (
            "BUDGET_OR_RESOURCE_LIMIT",
            "The session budget (FEM solves, training epochs or wall time) is reached. "
            "Fast surrogate predictions and inspection still work. "
            "The person who runs the project can allow more FEM solves: with the button "
            "beside this message in the Workbench, by starting the Workbench with a larger "
            "--max-fem-solves (that many on top of what the session spent), or with "
            "`formamech agent invoke --extend-budget --max-fem-solves N`.",
            ("discover.capabilities", "governance.verify_session_ledger"),
        )
    progress = sys.modules.get("piginot.training.parametric_3d_progress")
    if progress is not None and isinstance(exc, progress.TrainingStoppedAtTimeLimit):
        done = exc.progress
        if "reference_total" in done:
            return (
                "TRAINING_STOPPED_AT_TIME_LIMIT",
                f"The time for one call ran out. {done['reference_done']} of "
                f"{done['reference_total']} load cases are solved and kept, and only "
                "those were charged. Call the same capability again with the same "
                "arguments: it goes on from there.",
                ("validate.check_outside_model_3d", "governance.verify_session_ledger"),
            )
        if "designs_to_break" in done:
            return (
                "TRAINING_STOPPED_AT_TIME_LIMIT",
                f"The time for one call ran out. {done['designs_solved']} of "
                f"{done['designs_total']} designs are solved, {done['epochs_done']} of "
                f"{done['epochs_total']} passes over them are done, and "
                f"{done['designs_broken']} of {done['designs_to_break']} designs are "
                "broken. All of it is kept. Call the same capability again with the same "
                "arguments: it goes on from there.",
                ("surrogate.teach_design_judge_3d", "governance.verify_session_ledger"),
            )
        if "held_out_total" in done:
            solved = done["anchors_done"] + done["held_out_done"]
            wanted = done["anchors_total"] + done["held_out_total"]
            return (
                "TRAINING_STOPPED_AT_TIME_LIMIT",
                f"The time for one call ran out. {solved} of {wanted} variations of the "
                "part are solved and kept, and only those were charged. Call the same "
                "capability again with the same arguments: it goes on from there.",
                ("surrogate.teach_solver_3d", "governance.verify_session_ledger"),
            )
        return (
            "TRAINING_STOPPED_AT_TIME_LIMIT",
            "Training stopped before the per-call time limit and kept its progress "
            f"({done.get('anchors_done', 0)} of {done.get('anchors_total', 0)} FEM "
            f"anchors, {done.get('epochs_done', 0)} of {done.get('epochs_total', 0)} "
            "epochs). Only the work that ran was charged. Call the same capability "
            "again with the same arguments: it continues where it stopped, solves no "
            "anchor twice and gives the bundle an uninterrupted run would give.",
            ("surrogate.train_parametric_3d", "governance.verify_session_ledger"),
        )
    edge = sys.modules.get("piginot.export.c99_edge_distill")
    if edge is not None and isinstance(exc, edge.C99ParityError):
        return (
            "C99_PARITY_FAILED",
            "The compiled C did not reproduce the distilled network, so no C was exported. "
            "Retry with precision 'double', or check the C compiler named in the message "
            "(a compiler with fast-math or non-IEEE defaults can cause this).",
            ("discover.backends", "discover.describe"),
        )
    bands = sys.modules.get("piginot.training.parametric_3d_bands")
    if bands is not None and isinstance(exc, bands.BandCalibrationError):
        return (
            "BANDS_NOT_CALIBRATED",
            "No error bands were written. If the surrogate refused too many designs, "
            "train it on more designs first; if an FEM solve failed, check the mesh "
            "and material with fem.solve_3d_solid. With too few designs for the "
            "coverage asked, raise design_count or lower coverage.",
            ("surrogate.train_parametric_3d", "surrogate.inspect_bundle"),
        )
    red_team_info = sys.modules.get("piginot.training.parametric_3d_bundle_info")
    if red_team_info is not None and isinstance(
        exc, red_team_info.RedTeamReportInvalid
    ):
        return (
            "RED_TEAM_REPORT_INVALID",
            "red_team.json beside the bundle failed its checks, so its fences are "
            "unknown and every prediction of this bundle reads NOT_VERIFIED. Restore "
            "the file, or move it out of the bundle folder on purpose, before "
            "searching or exporting again.",
            ("surrogate.inspect_bundle", "discover.workspace_tree"),
        )
    if isinstance(exc, InvalidTransitionError):
        return (
            "INVALID_STATE_TRANSITION",
            "Inspect allowed transitions via discover.state_machines before retrying.",
            ("discover.state_machines",),
        )
    if isinstance(exc, KeyError):
        return (
            "UNKNOWN_CAPABILITY",
            "Call discover.capabilities to list valid capability names.",
            ("discover.capabilities",),
        )
    if isinstance(exc, (FileNotFoundError, LookupError)):
        return (
            "RESOURCE_NOT_FOUND",
            "Check workspace files with discover.workspace_tree or generate/import required inputs first.",
            ("discover.workspace_tree", "cad.generate_sample_3d"),
        )
    if isinstance(exc, (UnitMismatchError, UnsupportedUnitError)):
        return ("UNIT_MISMATCH", UNIT_MISMATCH_HINT, ("discover.describe",))
    if isinstance(exc, (TypeError, ValueError)):
        return (
            "INVALID_ARGUMENTS",
            "Inspect input_schema via discover.describe and fix malformed parameter types or bounds.",
            ("discover.describe",),
        )
    return (
        type(exc).__name__.upper(),
        "Inspect the error message and workspace artifacts before retrying.",
        ("discover.workspace_tree",),
    )


# Next steps offered after a call: the curated ones, topped up from the graph.
_MAX_NEXT_ACTIONS = 8
_AFTER_PART_HISTORY = (
    "export.vtu_or_glb_3d",
    "fem.solve_3d_solid",
    "certify.check_part_3d",
)
# Of the time for one call. The rest is for reading the part and writing the result.
_SOLVE_TIME_SHARE = 0.85


class HarnessContext:
    """Sandboxed execution context supplied to every registered capability handler."""

    def __init__(self, harness: FormaMechAgentHarness) -> None:
        self._harness = harness
        self._emitted_artifacts: list[str] = []
        self._receipt_sha256: str | None = None
        self._resolved_arguments: dict[str, Any] = {}
        self._recorded_inputs: dict[str, dict[str, Any]] = {}
        self._started = time.perf_counter()

    @property
    def stop_at(self) -> float:
        """Reading of ``time.perf_counter()`` at which a long solve should end.

        It leaves the call enough time to write down what was solved by then.
        """
        return self._started + _SOLVE_TIME_SHARE * self._harness.seconds_per_call

    @property
    def workspace_root(self) -> Path:
        return self._harness.workspace_root

    @property
    def registry(self) -> CapabilityRegistry:
        return self._harness.registry

    @property
    def state_kv(self) -> dict[str, Any]:
        return self._harness._state_kv

    @property
    def harness(self) -> FormaMechAgentHarness:
        return self._harness

    def resolve_path(self, raw_path: str | Path) -> Path:
        return self._harness.resolve_path(raw_path)

    def relative_path(self, path: Path) -> str:
        return path.resolve().relative_to(self.workspace_root).as_posix()

    @property
    def max_dofs(self) -> int:
        return self._harness.budget.max_dofs

    def check_dofs(self, n_dofs: int) -> None:
        if n_dofs > self._harness.budget.max_dofs:
            raise ProblemTooLargeError(
                f"mesh requires {n_dofs} DOFs, exceeding max_dofs={self._harness.budget.max_dofs}"
            )

    def check_mesh_3d(self, mesh: Any) -> MeshQualityAudit:
        """Run pre-assembly CloakFEM 3D mesh pathology & aspect-ratio gate."""
        return self._harness.circuit_breaker.check_mesh_3d(mesh)

    def check_mesh_2d(self, mesh: Any) -> MeshQualityAudit:
        """Run pre-assembly CloakFEM 2D mesh pathology & aspect-ratio gate."""
        return self._harness.circuit_breaker.check_mesh_2d(mesh)

    def check_matrix(self, matrix: Any) -> MatrixConditioningAudit:
        """Run pre-solve Gershgorin conditioning & projected memory gate."""
        return self._harness.circuit_breaker.check_matrix(matrix)

    def writing_results(self) -> AbstractContextManager[None]:
        """Around the writing of a result's files: nothing is saved over a limit."""
        return writing_results()

    def record_resolved_argument(self, name: str, value: Any) -> None:
        """Note an argument the capability filled in from session state.

        The ledger keeps what the caller passed and, separately, what the capability
        resolved on its own (for example the reference solver chosen for the project),
        so an audit can tell which solver a result rests on without guessing.
        """
        self._resolved_arguments[str(name)] = value

    @property
    def resolved_arguments(self) -> dict[str, Any]:
        return dict(self._resolved_arguments)

    def require_fem_solves(self, count: int) -> None:
        """Refuse, without spending anything, when ``count`` solves no longer fit.

        For a capability that charges each solve as it runs (``consume_fem_solves``
        with 1) but must refuse up front a call whose most it may spend does not fit.
        """
        if count < 0:
            raise ValueError("FEM solve count must be nonnegative")
        used = self._harness.fem_solves_used
        cap = self._harness.budget.max_fem_solves
        if used + count > cap:
            if used >= cap:
                self._harness._mark_budget_exhausted(
                    f"FEM solve budget exhausted ({used}+{count} > {cap})"
                )
            raise ResourceLimitError(
                f"FEM solve budget exhausted: requested {count}, used {used}/{cap}"
            )

    def consume_fem_solves(self, count: int) -> None:
        self.require_fem_solves(count)
        self._harness.fem_solves_used += count

    def require_training_epochs(self, epochs: int) -> None:
        """Refuse, without spending anything, when ``epochs`` no longer fit."""
        if epochs < 0:
            raise ValueError("training epochs must be nonnegative")
        used = self._harness.training_epochs_used
        cap = self._harness.budget.max_training_epochs
        if used + epochs > cap:
            if used >= cap:
                self._harness._mark_budget_exhausted(
                    f"training epoch budget exhausted ({used}+{epochs} > {cap})"
                )
            raise ResourceLimitError(
                f"training epoch budget exhausted: requested {epochs}, used {used}/{cap}"
            )

    def consume_training_epochs(self, epochs: int) -> None:
        self.require_training_epochs(epochs)
        self._harness.training_epochs_used += epochs

    def record_input(self, path: Path | str, kind: ArtifactKind | None = None) -> str:
        """Note a project file the call reads that no argument or declaration names.

        For a file found while the call runs, such as the base bundle a retrained
        bundle's manifest points at. Call it before reading the file: the ledger
        entry keeps the hash of the bytes as they are now, with those of the files
        that belong to it.
        """
        from piginot.harness.artifacts import companion_files

        rel = self.relative_path(self.resolve_path(path))
        name = None if kind is None else kind.value
        new = [
            (p, k)
            for p, k in (
                (rel, name),
                *((c, None) for c in companion_files(self.workspace_root, rel, name)),
            )
            if p not in self._recorded_inputs
        ]
        for row in hash_project_paths(self.workspace_root, new):
            self._recorded_inputs[str(row["path"])] = row
        return rel

    @property
    def recorded_inputs(self) -> tuple[dict[str, Any], ...]:
        return tuple(self._recorded_inputs.values())

    def earlier_results(
        self, capability: str
    ) -> Iterator[tuple[Mapping[str, Any], Mapping[str, Any]]]:
        """The ledger entries of a capability with what each call gave, oldest first.

        Only of calls that went well, and whose result is still as the ledger recorded it.
        """
        for entry in self._harness.read_ledger():
            if entry["capability"] != capability or entry["dry_run"] or not entry["ok"]:
                continue
            result = self._harness._stored_result(entry.get("result_sha256"))
            if result is not None:
                yield entry, result

    def record_artifact(self, path: Path | str) -> str:
        resolved = self.resolve_path(path)
        rel = self.relative_path(resolved)
        if rel not in self._emitted_artifacts:
            self._emitted_artifacts.append(rel)
        if rel not in self._harness._artifacts:
            self._harness._artifacts.append(rel)
        return rel

    def set_receipt(self, sha256_hex: str) -> None:
        self._receipt_sha256 = str(sha256_hex)
        self._harness._last_receipt_sha256 = self._receipt_sha256

    @property
    def emitted_artifacts(self) -> tuple[str, ...]:
        return tuple(self._emitted_artifacts)

    @property
    def receipt_sha256(self) -> str | None:
        return self._receipt_sha256


class FormaMechAgentHarness:
    """Full-capability AI-agent harness with persistent resumable hash-chained ledger."""

    def __init__(
        self,
        workspace_root: Path | str,
        *,
        registry: CapabilityRegistry | None = None,
        budget: HarnessBudget | None = None,
        session_dir: Path | str | None = None,
        session_id: str | None = None,
        client: Mapping[str, str] | None = None,
        _persist_initial: bool = True,
    ) -> None:
        root = Path(workspace_root).resolve()
        if not root.exists():
            root.mkdir(parents=True, exist_ok=True)
        if not root.is_dir():
            raise ValueError(f"workspace_root must be a directory: {root}")
        self.workspace_root = root
        self.budget = HarnessBudget() if budget is None else budget
        self.circuit_breaker = AgentResourceCircuitBreaker(self.budget)
        if registry is None:
            from piginot.harness.catalog import build_default_registry

            self.registry = build_default_registry()
        else:
            self.registry = registry

        sdir = (
            root / ".formamech-agent"
            if session_dir is None
            else self.resolve_path(session_dir)
        )
        sdir.mkdir(parents=True, exist_ok=True)
        self.session_dir = sdir
        self.session_file = sdir / "session.json"
        self.ledger_file = sdir / "ledger.jsonl"
        # Every successful result, content-addressed, so any client of the project
        # (the Workbench, an agent over MCP, the CLI) can show what another one ran.
        self.results_dir = sdir / RESULTS_DIRNAME
        self.lock_file = sdir / "session.lock"
        # Who drives this harness, recorded on each ledger entry it appends.
        self.client: dict[str, str] | None = (
            None if client is None else {str(k): str(v) for k, v in client.items()}
        )
        # How long an invocation waits while another process of the same project
        # runs one. The default lets a queued job wait out one full call.
        self.session_lock_timeout_s: float = float(self.budget.max_call_wall_time_s)
        self._call_time_limit_s: float | None = None
        self._thread_lock = threading.RLock()
        self._lock_depth = 0

        self.session_id = session_id or f"fm-agent-{uuid.uuid4().hex[:12]}"
        self.state: HarnessSessionState = HarnessSessionState.INITIALIZED
        self.invocation_count: int = 0
        self.fem_solves_used: int = 0
        self.training_epochs_used: int = 0
        self.total_wall_time_s: float = 0.0
        self._prev_ledger_sha: str = _GENESIS_SHA
        self._artifacts: list[str] = []
        self._state_kv: dict[str, Any] = {}
        self._last_receipt_sha256: str | None = None
        if _persist_initial:
            self._persist_session()

    @classmethod
    def resume(
        cls,
        workspace_root: Path | str,
        *,
        session_dir: Path | str | None = None,
        registry: CapabilityRegistry | None = None,
        client: Mapping[str, str] | None = None,
    ) -> FormaMechAgentHarness:
        """Reload a persisted session after verifying its SHA-256 hash-chained ledger."""
        root = Path(workspace_root).resolve()
        sdir = (
            root / ".formamech-agent"
            if session_dir is None
            else (
                Path(session_dir).resolve()
                if Path(session_dir).is_absolute()
                else (root / session_dir).resolve()
            )
        )
        sfile = sdir / "session.json"
        if not sfile.is_file():
            raise FileNotFoundError(f"no saved harness session found at {sfile}")
        raw = json.loads(sfile.read_text(encoding="utf-8"))
        if raw.get("schema") != HARNESS_SESSION_SCHEMA:
            raise ValueError(f"unexpected session schema {raw.get('schema')!r}")

        harness = cls(
            root,
            registry=registry,
            budget=HarnessBudget.from_document(raw["budget"]),
            session_dir=sdir,
            session_id=str(raw["session_id"]),
            client=client,
            _persist_initial=False,
        )
        harness.state = HarnessSessionState(str(raw["state"]))
        harness.invocation_count = int(raw["invocation_count"])
        harness.fem_solves_used = int(raw["fem_solves_used"])
        harness.training_epochs_used = int(raw["training_epochs_used"])
        harness.total_wall_time_s = float(raw["total_wall_time_s"])
        harness._prev_ledger_sha = str(raw["last_ledger_sha256"])
        harness._artifacts = [str(p) for p in raw.get("artifacts", ())]
        harness._state_kv = dict(raw.get("state_kv", {}))
        harness._last_receipt_sha256 = raw.get("last_receipt_sha256")

        ok, errs = harness.verify_ledger()
        if not ok:
            raise ValueError(
                "cannot resume session with tampered ledger: " + "; ".join(errs)
            )
        if harness.state is HarnessSessionState.SUSPENDED:
            harness.state = HARNESS_SESSION_MACHINE.require_transition(
                harness.state, HarnessSessionState.ACTIVE, trigger="resume"
            ).to_state
        harness._persist_session()
        return harness

    @classmethod
    def open_project(
        cls,
        workspace_root: Path | str,
        *,
        budget: HarnessBudget | None = None,
        client: Mapping[str, str] | None = None,
        registry: CapabilityRegistry | None = None,
    ) -> FormaMechAgentHarness:
        """Join the project's session, or start it when the project has none.

        Every client of one project (the Workbench and its jobs, an agent over MCP,
        the CLI) should open it this way: they then append to one hash chain and
        see the same state (the last 3D workspace, the last design, the budget and
        what it spent), instead of a second session overwriting the first.
        ``budget`` applies only when the project has no session yet; a joined
        session keeps its own, which only :meth:`grant_headroom` raises.
        """
        root = Path(workspace_root).resolve()
        if (root / ".formamech-agent" / "session.json").is_file():
            return cls.resume(root, registry=registry, client=client)
        return cls(root, registry=registry, budget=budget, client=client)

    @property
    def seconds_per_call(self) -> float:
        """How long one call may take in this process."""
        if self._call_time_limit_s is None:
            return float(self.budget.max_call_wall_time_s)
        return self._call_time_limit_s

    def limit_calls_to(self, seconds: float) -> None:
        """Set how long one call may take in this process, whatever the session says.

        A job in the background can take longer than a call that someone waits for. The
        session keeps its own limit, which its other clients go by.
        """
        if not (math.isfinite(seconds) and seconds > 0.0):
            raise ValueError("the time for one call must be finite and positive")
        self._call_time_limit_s = float(seconds)
        self._guard_calls()

    def _guard_calls(self) -> None:
        self.circuit_breaker = AgentResourceCircuitBreaker(
            replace(self.budget, max_call_wall_time_s=self.seconds_per_call)
        )

    @contextmanager
    def _session_locked(self) -> Iterator[None]:
        """Hold the project's session lock and take over what others appended.

        Re-entrant within this harness. Raises :class:`LockTimeoutError` when
        another process holds the lock past :attr:`session_lock_timeout_s`.
        """
        with self._thread_lock:
            if self._lock_depth:
                yield
                return
            with exclusive_lock(self.lock_file, timeout_s=self.session_lock_timeout_s):
                self._lock_depth += 1
                try:
                    self._sync_from_disk()
                    yield
                finally:
                    self._lock_depth -= 1

    def resolve_path(self, raw_path: str | Path) -> Path:
        if not isinstance(raw_path, (str, Path)) or not str(raw_path).strip():
            raise SandboxViolationError("path argument must be non-empty")
        cand = Path(raw_path)
        resolved = (
            cand.resolve()
            if cand.is_absolute()
            else (self.workspace_root / cand).resolve()
        )
        try:
            resolved.relative_to(self.workspace_root)
        except ValueError as exc:
            raise SandboxViolationError(
                f"path {str(raw_path)!r} escapes workspace root {str(self.workspace_root)!r}"
            ) from exc
        return resolved

    def budget_status(self) -> dict[str, Any]:
        return {
            "fem_solves_used": self.fem_solves_used,
            "fem_solves_remaining": max(
                0, self.budget.max_fem_solves - self.fem_solves_used
            ),
            "max_fem_solves": self.budget.max_fem_solves,
            "training_epochs_used": self.training_epochs_used,
            "training_epochs_remaining": max(
                0, self.budget.max_training_epochs - self.training_epochs_used
            ),
            "max_training_epochs": self.budget.max_training_epochs,
            "max_dofs": self.budget.max_dofs,
            "total_wall_time_s": round(self.total_wall_time_s, 4),
            "max_wall_time_s": float(self.budget.max_wall_time_s),
        }

    def snapshot(self) -> StateSnapshot[HarnessSessionState]:
        hints = {
            HarnessSessionState.INITIALIZED: "Call discover.capabilities or invoke any capability to begin.",
            HarnessSessionState.ACTIVE: "Session active; invoke capabilities or call suspend/complete.",
            HarnessSessionState.BUDGET_EXHAUSTED: (
                "Compute budget exhausted; inspection, governance and surrogate calls "
                "that need no FEM solve remain. Restart the Workbench with a larger "
                "--max-fem-solves to grant more."
            ),
            HarnessSessionState.SUSPENDED: "Session suspended; call FormaMechAgentHarness.resume() to continue.",
            HarnessSessionState.COMPLETED: "Session completed cleanly.",
            HarnessSessionState.ABORTED: "Session aborted.",
        }
        return HARNESS_SESSION_MACHINE.snapshot(
            self.state,
            recommended_hint=hints[self.state],
            metadata={
                "session_id": self.session_id,
                "invocation_count": self.invocation_count,
                "capability_count": len(self.registry),
                "artifact_count": len(self._artifacts),
                "last_receipt_sha256": self._last_receipt_sha256,
                "last_3d_workspace": self._state_kv.get("last_3d_workspace"),
                "active_material_artifact": self._state_kv.get(
                    "active_material_artifact"
                ),
                "active_material_model": self._state_kv.get("active_material_model"),
                "active_material_admitted": self._state_kv.get(
                    "active_material_admitted"
                ),
                "active_parametric_bundle_3d": self._state_kv.get(
                    "active_parametric_bundle_3d"
                ),
                "reference_solver": self._state_kv.get("reference_solver"),
                "open_contract": self._state_kv.get("open_contract"),
                **(
                    {"last_decision_contract": self._state_kv["last_decision_contract"]}
                    if "last_decision_contract" in self._state_kv
                    else {}
                ),
                **(
                    {"last_decision_report": self._state_kv["last_decision_report"]}
                    if "last_decision_report" in self._state_kv
                    else {}
                ),
                **self.budget_status(),
            },
        )

    def grant_headroom(self, allowance: HarnessBudget, *, reason: str) -> bool:
        """Raise the limits so at least ``allowance`` is left from what is spent now.

        The FEM solve, training epoch and wall-time limits become at least what the
        session has used plus the allowance; no limit is ever lowered, and the
        per-call and mesh limits stay as they are. A session that was out of budget
        becomes active again. The grant is written to the ledger with its reason.
        Returns False when nothing had to change. Holds the session lock, like a
        call, and raises :class:`LockTimeoutError` when another client keeps it.
        """
        with self._session_locked():
            return self._grant_headroom_locked(allowance, reason=reason)

    def _grant_headroom_locked(self, allowance: HarnessBudget, *, reason: str) -> bool:
        new = replace(
            self.budget,
            max_fem_solves=max(
                self.budget.max_fem_solves,
                self.fem_solves_used + allowance.max_fem_solves,
            ),
            max_training_epochs=max(
                self.budget.max_training_epochs,
                self.training_epochs_used + allowance.max_training_epochs,
            ),
            max_wall_time_s=max(
                self.budget.max_wall_time_s,
                self.total_wall_time_s + allowance.max_wall_time_s,
            ),
        )
        if new == self.budget:
            return False
        before = self.budget.document()
        self.budget = new
        if self.state is HarnessSessionState.BUDGET_EXHAUSTED:
            self.state = HARNESS_SESSION_MACHINE.require_transition(
                self.state,
                HarnessSessionState.ACTIVE,
                trigger="extend_budget",
                reason=reason,
            ).to_state
        self.invocation_count += 1
        self._append_ledger(
            capability="harness.extend_budget",
            arguments={
                "reason": reason,
                "before": before,
                "after": new.document(),
            },
            dry_run=False,
            ok=True,
            error_code=None,
            receipt_sha256=None,
            artifact_paths=(),
            wall_time_s=0.0,
        )
        self._persist_session()
        return True

    def _mark_budget_exhausted(self, reason: str) -> None:
        if self.state is HarnessSessionState.ACTIVE:
            self.state = HARNESS_SESSION_MACHINE.require_transition(
                self.state,
                HarnessSessionState.BUDGET_EXHAUSTED,
                trigger="exhaust_budget",
                reason=reason,
            ).to_state

    def suspend(self) -> StateSnapshot[HarnessSessionState]:
        self.state = HARNESS_SESSION_MACHINE.require_transition(
            self.state, HarnessSessionState.SUSPENDED, trigger="suspend"
        ).to_state
        self._persist_session()
        return self.snapshot()

    def complete(self) -> StateSnapshot[HarnessSessionState]:
        open_contract = self._state_kv.get("open_contract")
        if isinstance(open_contract, Mapping):
            # A task that started with a requirement contract ends with its closure, or
            # is aborted; it does not complete with the contract still open.
            raise OpenContractError(str(open_contract.get("workspace", ".")))
        self.state = HARNESS_SESSION_MACHINE.require_transition(
            self.state, HarnessSessionState.COMPLETED, trigger="complete"
        ).to_state
        self._persist_session()
        return self.snapshot()

    def abort(self, reason: str = "aborted") -> StateSnapshot[HarnessSessionState]:
        self.state = HARNESS_SESSION_MACHINE.require_transition(
            self.state, HarnessSessionState.ABORTED, trigger="abort", reason=reason
        ).to_state
        self._persist_session()
        return self.snapshot()

    def _persist_session(self) -> None:
        doc = {
            "schema": HARNESS_SESSION_SCHEMA,
            "session_id": self.session_id,
            "workspace_root": str(self.workspace_root),
            "state": self.state.value,
            "invocation_count": self.invocation_count,
            "fem_solves_used": self.fem_solves_used,
            "training_epochs_used": self.training_epochs_used,
            "total_wall_time_s": float(self.total_wall_time_s),
            "budget": self.budget.document(),
            "last_ledger_sha256": self._prev_ledger_sha,
            "artifacts": list(self._artifacts),
            "state_kv": dict(self._state_kv),
            "last_receipt_sha256": self._last_receipt_sha256,
        }
        self.session_file.write_bytes(canonical_json_bytes(doc) + b"\n")

    def _append_ledger(
        self,
        *,
        capability: str,
        arguments: Mapping[str, Any],
        dry_run: bool,
        ok: bool,
        error_code: str | None,
        receipt_sha256: str | None,
        artifact_paths: tuple[str, ...],
        wall_time_s: float,
        resolved_arguments: Mapping[str, Any] | None = None,
        result_sha256: str | None = None,
        used_files: list[dict[str, Any]] | None = None,
        generated_files: list[dict[str, Any]] | None = None,
        inputs_declared: bool | None = None,
    ) -> str:
        body = {
            "schema": HARNESS_LEDGER_ENTRY_SCHEMA,
            "session_id": self.session_id,
            "index": self.invocation_count,
            "timestamp_utc": _utc_now(),
            "capability": capability,
            "arguments": dict(arguments),
            "dry_run": dry_run,
            "ok": ok,
            "error_code": error_code,
            "receipt_sha256": receipt_sha256,
            "artifact_paths": list(artifact_paths),
            "wall_time_s": round(float(wall_time_s), 6),
            "prev_sha256": self._prev_ledger_sha,
        }
        if resolved_arguments:
            body["resolved_arguments"] = dict(resolved_arguments)
        if self.client:
            body["client"] = dict(self.client)
        if result_sha256:
            body["result_sha256"] = result_sha256
        # Additive: entries written before file hashes still verify unchanged.
        if used_files is not None:
            body["used_files"] = used_files
        if generated_files is not None:
            body["generated_files"] = generated_files
        # An empty ``used_files`` means "read nothing" only when this is true.
        if inputs_declared is not None:
            body["inputs_declared"] = inputs_declared
        entry_sha = _sha256_doc(body)
        record = {**body, "entry_sha256": entry_sha}
        with self.ledger_file.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
        self._prev_ledger_sha = entry_sha
        return entry_sha

    def verify_ledger(self) -> tuple[bool, tuple[str, ...]]:
        """Independently verify the SHA-256 hash chain of ``ledger.jsonl``.

        Every entry must name the hash of the entry before it. One exception keeps old
        projects readable: before entries were linked across sessions, a new session
        started its own chain in the same file. Such a restart (the genesis hash, at a
        change of ``session_id``) is accepted and listed by :meth:`ledger_restarts`.
        """
        errors, _restarts = self._check_ledger()
        return len(errors) == 0, errors

    def ledger_restarts(self) -> tuple[int, ...]:
        """Ledger lines where an older FormaMech started a new chain for a new session."""
        _errors, restarts = self._check_ledger()
        return restarts

    def _check_ledger(self) -> tuple[tuple[str, ...], tuple[int, ...]]:
        if not self.ledger_file.is_file():
            return (), ()
        errors: list[str] = []
        restarts: list[int] = []
        prev = _GENESIS_SHA
        prev_session: object = None
        lines = [
            ln
            for ln in self.ledger_file.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        for idx, line in enumerate(lines, start=1):
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"line {idx}: invalid JSON ({exc})")
                continue
            recorded_sha = rec.get("entry_sha256")
            linked = rec.get("prev_sha256") == prev
            if not linked:
                if (
                    idx > 1
                    and rec.get("prev_sha256") == _GENESIS_SHA
                    and rec.get("session_id") != prev_session
                ):
                    restarts.append(idx)
                else:
                    errors.append(
                        f"line {idx}: prev_sha256 mismatch (expected {prev[:12]}...)"
                    )
            body = {k: v for k, v in rec.items() if k != "entry_sha256"}
            expected = _sha256_doc(body)
            if recorded_sha != expected:
                errors.append(
                    f"line {idx}: entry_sha256 tampered (expected {expected[:12]}...)"
                )
            prev = str(recorded_sha or "")
            prev_session = rec.get("session_id")
        return tuple(errors), tuple(restarts)

    def read_ledger(self) -> list[dict[str, Any]]:
        if not self.ledger_file.is_file():
            return []
        return [
            json.loads(ln)
            for ln in self.ledger_file.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]

    def invoke(
        self,
        capability: str,
        arguments: Mapping[str, Any] | None = None,
        *,
        dry_run: bool = False,
    ) -> HarnessEnvelope:
        """Execute (or dry-run) any registered FormaMech capability safely.

        Holds the project's session lock for the call and first takes over what
        other processes of the project appended meanwhile, so several clients can
        share one session without forking its ledger.
        """
        try:
            with self._session_locked():
                return self._invoke_locked(capability, arguments, dry_run=dry_run)
        except LockTimeoutError as exc:
            return self._busy_envelope(capability, dry_run=dry_run, reason=str(exc))

    def _busy_envelope(
        self, capability: str, *, dry_run: bool, reason: str
    ) -> HarnessEnvelope:
        """Refuse without touching the ledger: another process owns the session."""
        return HarnessEnvelope(
            ok=False,
            capability=capability,
            session_id=self.session_id,
            invocation_index=self.invocation_count,
            dry_run=dry_run,
            result=None,
            error_code="SESSION_BUSY",
            error_message=(
                "another client of this project (the Workbench, a job, an agent over MCP "
                f"or the CLI) is running a capability: {reason}"
            ),
            recovery_hint=(
                "Wait for that call to finish and invoke again; nothing was run or recorded."
            ),
            allowed_next_actions=(capability, "session_status"),
            state_snapshot=self.snapshot(),
            budget=self.budget_status(),
            wall_time_s=0.0,
        )

    def _ledger_tail_sha(self) -> str | None:
        """The entry hash of the ledger's last line, read from the end of the file."""
        if not self.ledger_file.is_file():
            return None
        with self.ledger_file.open("rb") as fh:
            fh.seek(0, 2)
            size = fh.tell()
            chunk = 4096
            data = b""
            while size > 0:
                step = min(chunk, size)
                size -= step
                fh.seek(size)
                data = fh.read(step) + data
                lines = [ln for ln in data.splitlines() if ln.strip()]
                if len(lines) > 1 or (lines and size == 0):
                    try:
                        sha = json.loads(lines[-1]).get("entry_sha256")
                    except ValueError:
                        # A damaged last line: verify_ledger reports it; keep our chain.
                        return None
                    return str(sha) if sha else None
                chunk *= 2
        return None

    def _sync_from_disk(self) -> None:
        """Take over the session state another process of the project persisted.

        A no-op when this harness wrote the ledger's last entry. Otherwise the
        counters, artifacts and state (the last workspace, the last design) are
        reloaded, and the chain continues from the ledger's actual last entry.
        """
        tail = self._ledger_tail_sha()
        if tail is None or tail == self._prev_ledger_sha:
            return
        try:
            raw = json.loads(self.session_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            # No readable session file: the counters stay as they are, but the chain
            # still continues from the ledger's real last entry below.
            raw = None
        if isinstance(raw, dict):
            if raw.get("schema") == HARNESS_SESSION_SCHEMA:
                self.session_id = str(raw["session_id"])
                self.state = HarnessSessionState(str(raw["state"]))
                self.invocation_count = int(raw["invocation_count"])
                self.fem_solves_used = int(raw["fem_solves_used"])
                self.training_epochs_used = int(raw["training_epochs_used"])
                self.total_wall_time_s = float(raw["total_wall_time_s"])
                # The budget is the session's: a grant another client made counts here.
                self.budget = HarnessBudget.from_document(raw["budget"])
                self._guard_calls()
                self._artifacts = [str(p) for p in raw.get("artifacts", ())]
                self._state_kv = dict(raw.get("state_kv", {}))
                self._last_receipt_sha256 = raw.get("last_receipt_sha256")
        self._prev_ledger_sha = tail

    def _store_result(self, result: Mapping[str, Any]) -> str | None:
        """Keep a successful result where other clients of the project can read it.

        Content-addressed by the SHA-256 of the stored bytes, which the ledger
        entry records, so a reader can tell the file is the one this call made.
        Returns ``None`` (and stores nothing) for a result that is not plain JSON
        or larger than :data:`MAX_STORED_RESULT_BYTES`.
        """
        try:
            payload = json.dumps(result, sort_keys=True, allow_nan=False).encode(
                "utf-8"
            )
        except (TypeError, ValueError):
            return None
        if len(payload) > MAX_STORED_RESULT_BYTES:
            return None
        sha = hashlib.sha256(payload).hexdigest()
        self.results_dir.mkdir(parents=True, exist_ok=True)
        target = self.results_dir / f"{sha}.json"
        if not target.is_file():
            tmp = target.with_suffix(".json.partial")
            tmp.write_bytes(payload)
            tmp.replace(target)
        return sha

    def _invoke_locked(
        self,
        capability: str,
        arguments: Mapping[str, Any] | None = None,
        *,
        dry_run: bool = False,
    ) -> HarnessEnvelope:
        t0 = time.perf_counter()
        args = {} if arguments is None else dict(arguments)
        self.invocation_count += 1
        ctx = HarnessContext(self)

        spec: CapabilitySpec | None = None
        used_files: list[dict[str, Any]] | None = None
        declared_out: list[tuple[str, str | None]] = []
        outputs_before: dict[str, str | None] = {}
        try:
            spec, handler = self.registry.get(capability)
            if self.state in (
                HarnessSessionState.COMPLETED,
                HarnessSessionState.ABORTED,
                HarnessSessionState.SUSPENDED,
            ):
                HARNESS_SESSION_MACHINE.require_transition(
                    self.state, HarnessSessionState.ACTIVE, trigger="invoke"
                )
            # Inspection and surrogate calls spend no solve and no epoch, so they stay
            # open when the budget is spent. A surrogate call that needs FEM (a
            # certified or exact prediction) is still refused when it asks for it.
            spends_budget = spec.cost_class not in (
                CostClass.ZERO_SOLVE,
                CostClass.SURROGATE,
            )
            if self.state is HarnessSessionState.BUDGET_EXHAUSTED and spends_budget:
                raise ResourceLimitError(
                    f"session compute budget is exhausted; {capability!r} requires "
                    f"{spec.cost_class.value}"
                )
            if self.total_wall_time_s > self.budget.max_wall_time_s and spends_budget:
                self._mark_budget_exhausted("wall-time ceiling exceeded")
                raise ResourceLimitError(
                    f"session wall time {self.total_wall_time_s:.1f}s exceeded "
                    f"max_wall_time_s={self.budget.max_wall_time_s:.1f}s"
                )

            # A {"value", "unit"} quantity becomes a number in the argument's own
            # unit before any check reads it; a wrong dimension is refused here.
            args, conversions = coerce_quantities(
                spec.name, spec.input_schema, args, spec.argument_units()
            )
            if conversions:
                ctx.record_resolved_argument("unit_conversions", conversions)
            self.circuit_breaker.check_arguments(capability, args)
            reuse_gate = args.pop("reuse_gate", None)
            self.circuit_breaker.check_break_even(
                capability,
                is_training_job=spec.cost_class is CostClass.TRAINING_JOB,
                gate=reuse_gate,
            )
            validate_json_schema_args(spec.name, spec.input_schema, args)

            if self.state is HarnessSessionState.INITIALIZED:
                self.state = HARNESS_SESSION_MACHINE.require_transition(
                    self.state, HarnessSessionState.ACTIVE, trigger="invoke"
                ).to_state
            elif self.state is HarnessSessionState.ACTIVE:
                self.state = HARNESS_SESSION_MACHINE.require_transition(
                    self.state, HarnessSessionState.ACTIVE, trigger="invoke"
                ).to_state
            elif self.state is HarnessSessionState.BUDGET_EXHAUSTED:
                self.state = HARNESS_SESSION_MACHINE.require_transition(
                    self.state,
                    HarnessSessionState.BUDGET_EXHAUSTED,
                    trigger="invoke_free",
                ).to_state

            if dry_run:
                estimate, basis = self.estimate_fem_solves(spec, args, ctx=ctx)
                plan_doc: dict[str, Any] = {
                    "planned": True,
                    "capability": spec.full_descriptor(),
                    "validated_arguments": args,
                    "estimated_fem_solves": estimate,
                    "estimate_basis": basis,
                    "fem_solves_left": self.budget.max_fem_solves
                    - self.fem_solves_used,
                    "budget_ok": (
                        self.fem_solves_used + estimate <= self.budget.max_fem_solves
                    ),
                }
                if spec.dry_run_details is not None:
                    plan_doc["details"] = dict(spec.dry_run_details(ctx, args))
                from piginot.harness.plan import check_step

                # What the run will read, and whether it is there: a dry run that
                # passes while the brief is missing would only fail later.
                inputs = check_step(
                    self.registry,
                    spec,
                    args,
                    workspace_root=self.workspace_root,
                    session_state=self._state_kv,
                )
                if inputs is not None:
                    plan_doc["inputs"] = inputs
                dt = time.perf_counter() - t0
                entry_sha = self._append_ledger(
                    capability=capability,
                    arguments=args,
                    dry_run=True,
                    ok=True,
                    error_code=None,
                    receipt_sha256=None,
                    artifact_paths=(),
                    wall_time_s=dt,
                )
                self._persist_session()
                return HarnessEnvelope(
                    ok=True,
                    capability=capability,
                    session_id=self.session_id,
                    invocation_index=self.invocation_count,
                    dry_run=True,
                    result=plan_doc,
                    error_code=None,
                    error_message=None,
                    recovery_hint="Dry-run validated; re-invoke with dry_run=False to execute.",
                    allowed_next_actions=(capability,),
                    state_snapshot=self.snapshot(),
                    budget=self.budget_status(),
                    wall_time_s=dt,
                    ledger_entry_sha256=entry_sha,
                )

            declared_in, declared_out = self._declared_files(spec, args)
            used_files = hash_project_paths(self.workspace_root, declared_in)
            outputs_before = {
                str(r["path"]): r.get("sha256")
                for r in hash_project_paths(
                    self.workspace_root, self._with_companions(declared_out)
                )
            }
            result = dict(
                self.circuit_breaker.execute_guarded(
                    capability, lambda: handler(ctx, args)
                )
            )
            dt = time.perf_counter() - t0
            self.total_wall_time_s += dt
            receipt = ctx.receipt_sha256
            if receipt is None:
                for key in (
                    "receipt_sha256",
                    "result_hash",
                    "trust_receipt_sha256",
                    "report_hash",
                ):
                    val = result.get(key)
                    if isinstance(val, str) and val:
                        receipt = val
                        break
            # A nonlinear solve that did not converge still returns its last state, but
            # neither the envelope nor the ledger passes it on as a solution.
            unsolved = unsolved_outcome(spec, args, result)
            entry_sha = self._append_ledger(
                capability=capability,
                arguments=args,
                dry_run=False,
                ok=True,
                error_code=None if unsolved is None else unsolved.error_code,
                receipt_sha256=receipt,
                artifact_paths=ctx.emitted_artifacts,
                wall_time_s=dt,
                resolved_arguments=ctx.resolved_arguments,
                result_sha256=self._store_result(result),
                used_files=_with_recorded(used_files, ctx.recorded_inputs),
                generated_files=self._generated_files(
                    ctx.emitted_artifacts, declared_out, outputs_before
                ),
                inputs_declared=spec.needs is not None,
            )
            self._persist_session()
            return HarnessEnvelope(
                ok=True,
                capability=capability,
                session_id=self.session_id,
                invocation_index=self.invocation_count,
                dry_run=False,
                result=result,
                error_code=None if unsolved is None else unsolved.error_code,
                error_message=None if unsolved is None else unsolved.message,
                recovery_hint=(
                    "Capability succeeded."
                    if unsolved is None
                    else unsolved.recovery_hint
                ),
                allowed_next_actions=(
                    self._suggest_next(spec, args)
                    if unsolved is None
                    else unsolved.next_actions
                ),
                state_snapshot=self.snapshot(),
                budget=self.budget_status(),
                receipt_sha256=receipt,
                artifact_paths=ctx.emitted_artifacts,
                wall_time_s=dt,
                ledger_entry_sha256=entry_sha,
                suggested_arguments=(
                    None if unsolved is None else unsolved.suggested_arguments
                ),
            )

        except Exception as exc:
            dt = time.perf_counter() - t0
            self.total_wall_time_s += dt
            code, hint, next_actions = _error_recovery(exc)
            if code == "TRAINING_STOPPED_AT_TIME_LIMIT":
                # What ran out of time goes on when the same capability is called again.
                next_actions = (capability, *next_actions[1:])
            entry_sha = self._append_ledger(
                capability=capability,
                arguments=args,
                dry_run=dry_run,
                ok=False,
                error_code=code,
                receipt_sha256=None,
                artifact_paths=ctx.emitted_artifacts,
                wall_time_s=dt,
                resolved_arguments=ctx.resolved_arguments,
                used_files=(
                    None
                    if used_files is None
                    else _with_recorded(used_files, ctx.recorded_inputs)
                ),
                generated_files=(
                    None
                    if used_files is None
                    else self._generated_files(
                        ctx.emitted_artifacts, declared_out, outputs_before
                    )
                ),
                inputs_declared=(
                    None
                    if used_files is None or spec is None
                    else spec.needs is not None
                ),
            )
            self._persist_session()
            return HarnessEnvelope(
                ok=False,
                capability=capability,
                session_id=self.session_id,
                invocation_index=self.invocation_count,
                dry_run=dry_run,
                result=None,
                error_code=code,
                error_message=str(exc),
                recovery_hint=hint,
                allowed_next_actions=next_actions,
                state_snapshot=self.snapshot(),
                budget=self.budget_status(),
                artifact_paths=ctx.emitted_artifacts,
                wall_time_s=dt,
                ledger_entry_sha256=entry_sha,
            )

    def _declared_files(
        self, spec: CapabilitySpec, args: Mapping[str, Any]
    ) -> tuple[list[tuple[str, str | None]], list[tuple[str, str | None]]]:
        """Project paths a call reads and may write, from its declarations."""
        from piginot.harness.artifacts import companion_files
        from piginot.harness.plan import check_step

        report = check_step(
            self.registry,
            spec,
            args,
            workspace_root=self.workspace_root,
            session_state=self._state_kv,
        )
        if report is None:
            return [], []
        rows = [r for r in (*report["needs"], *report["also_reads"]) if r.get("path")]
        reads: list[tuple[str, str | None]] = [
            (str(r["path"]), str(r["kind"]))
            for r in rows
            if r.get("status") in ("present", "stale")
        ]
        # A part whose preview is gone still has its mesh, and the call reads that.
        reads += [
            (file, None)
            for r in rows
            if r.get("status") == "missing"
            for file in companion_files(self.workspace_root, r["path"], r["kind"])
        ]
        writes: list[tuple[str, str | None]] = [
            (str(r["path"]), str(r["kind"]))
            for r in report["produces"]
            if r.get("path")
        ]
        return self._with_companions(reads), writes

    def _with_companions(
        self, files: Sequence[tuple[str, str | None]]
    ) -> list[tuple[str, str | None]]:
        """``files`` and the files that belong to them (a mesh beside its preview)."""
        from piginot.harness.artifacts import companion_files

        named = {p for p, _ in files}
        extra = (
            c for p, k in files for c in companion_files(self.workspace_root, p, k)
        )
        return [*files, *((c, None) for c in dict.fromkeys(extra) if c not in named)]

    def _generated_files(
        self,
        emitted: Sequence[str],
        declared_out: Sequence[tuple[str, str | None]],
        before: Mapping[str, str | None],
    ) -> list[dict[str, Any]]:
        """Files the call wrote: those it recorded, and declared outputs that changed."""
        kinds = dict(declared_out)
        # Which files belong to an output is read again: the run may have changed it.
        written = self._with_companions(declared_out)
        rows = hash_project_paths(
            self.workspace_root,
            [*((p, kinds.get(p)) for p in emitted), *written],
        )
        recorded = set(emitted)
        changed = {str(r["path"]) for r in changed_rows(before, rows)}
        return [r for r in rows if r["path"] in recorded or r["path"] in changed]

    def estimate_fem_solves(
        self,
        spec: CapabilitySpec,
        args: Mapping[str, Any],
        *,
        ctx: HarnessContext | None = None,
    ) -> tuple[int, str]:
        """FEM solves a call with ``args`` will spend, and what the number rests on.

        The cost of these arguments, not a typical call: a dry run that says 0
        for a search that will spend 22 solves misleads whoever plans a budget on
        it. An estimate that cannot be made (its input file does not exist yet)
        falls back to the default and says why.
        """
        if spec.fem_solve_estimate is None:
            return spec.default_fem_solves, "default"
        if ctx is not None:
            return int(spec.fem_solve_estimate(ctx, args)), "arguments"
        try:
            return int(spec.fem_solve_estimate(HarnessContext(self), args)), "arguments"
        except Exception as exc:  # noqa: BLE001 - reported in the basis, never hidden
            return (
                spec.default_fem_solves,
                f"default (the estimate for these arguments failed: {exc})",
            )

    def check_plan(self, steps: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Check a plan of capability calls against the project; nothing runs."""
        from piginot.harness.plan import check_plan

        return check_plan(
            self.registry,
            steps,
            workspace_root=self.workspace_root,
            session_state=self._state_kv,
            fem_solves_left=self.budget.max_fem_solves - self.fem_solves_used,
            estimate=lambda spec, args: self.estimate_fem_solves(spec, args),
        )

    def robot_view(self) -> ProjectView:
        """What the state of a robot is read from: the project, its ledger and its results."""
        from piginot.harness.robot_status import ProjectView

        return ProjectView(
            root=self.workspace_root,
            registry=self.registry,
            session_state=self._state_kv,
            ledger=self.read_ledger(),
            stored_result=self._stored_result,
        )

    def _stored_result(self, sha: Any) -> Mapping[str, Any] | None:
        result = read_stored_result(self.session_dir, sha)[1]
        return result if isinstance(result, Mapping) else None

    def robot_status(self, robot: str | None = None) -> dict[str, Any]:
        """Where a robot of the project stands (``robotics.robot_status``); read-only."""
        from piginot.harness.robot_status import robot_status

        if robot:
            path = self.resolve_path(robot)
            robot = path.relative_to(self.workspace_root).as_posix()
        return robot_status(self.robot_view(), robot)

    def _suggest_next(
        self, spec: CapabilitySpec, args: Mapping[str, Any] | None = None
    ) -> tuple[str, ...]:
        """Curated next steps, then those the call's outputs make ready.

        After a robotics call the curated steps are the ones still open for this robot.
        """
        curated = self._curated_next(spec)
        if curated is _AFTER_PART_HISTORY and not (args or {}).get("workspace_dir"):
            curated = ()  # it ran on a test piece, so there is no part to go on with
        if spec.domain is CapabilityDomain.ROBOTICS:
            from piginot.harness.robot_status import MAX_NEXT_STEPS, open_steps

            curated = tuple(n for n in open_steps(self.robot_view()) if n != spec.name)
            curated = curated[:MAX_NEXT_STEPS]
        derived = [n for n in self._derived_next(spec) if n not in curated]
        merged = (*curated, *derived[: max(0, _MAX_NEXT_ACTIONS - len(curated))])
        return merged or ("discover.capabilities",)

    def _derived_next(self, spec: CapabilitySpec) -> tuple[str, ...]:
        """Capabilities that read what ``spec`` produced and need nothing else new.

        What ``spec`` read was there (it ran), so a consumer is ready when each of
        its needs is one of those or one of the outputs.
        """
        if not spec.produces:
            return ()
        from piginot.harness.artifacts import consumers_of

        made = frozenset(o.kind for o in spec.produces)
        have = made | frozenset(n.kind for n in (spec.needs or ()))
        return tuple(
            name
            for name, need in consumers_of(self.registry, made)
            if name != spec.name
            and all(
                n.kind in have or n.optional or n.side_input or n.when is not None
                for n in need
            )
        )

    @staticmethod
    def _curated_next(spec: CapabilitySpec) -> tuple[str, ...]:
        suggestions = {
            "cad.generate_sample_3d": (
                "cad.list_faces_3d",
                "cad.set_design_brief_3d",
                "cad.propose_brief_from_text",
                "validate.discover_neural_femu",
                "fem.solve_3d_solid",
                "multiphysics.solve_modal_3d",
                "multiphysics.solve_thermo_mechanical_3d",
            ),
            "cad.import_3d": (
                "cad.list_faces_3d",
                "cad.set_design_brief_3d",
                "cad.propose_brief_from_text",
                "validate.discover_neural_femu",
                "fem.solve_3d_solid",
                "multiphysics.solve_modal_3d",
            ),
            "cad.list_faces_3d": (
                "cad.set_design_brief_3d",
                "cad.propose_brief_from_text",
            ),
            "cad.propose_brief_from_text": (
                "cad.set_design_brief_3d",
                "cad.set_requirement_contract_3d",
                "cad.list_faces_3d",
            ),
            "cad.set_design_brief_3d": (
                "certify.check_part_3d",
                "cad.set_requirement_contract_3d",
                "fem.solve_3d_solid",
                "identify.simulate_sensor_readings_3d",
            ),
            "cad.set_requirement_contract_3d": (
                "certify.check_part_3d",
                "certify.evaluate_contract_3d",
            ),
            "certify.evaluate_contract_3d": (
                "certify.close_contract_3d",
                "certify.check_part_3d",
                "design.reshape_part_3d",
                "design.lighten_part_3d",
            ),
            "certify.close_contract_3d": (
                "certify.check_revision_3d",
                "governance.verify_session_ledger",
                "export.vtu_or_glb_3d",
            ),
            "certify.check_revision_3d": (
                "certify.evaluate_contract_3d",
                "cad.set_design_brief_3d",
                "design.reshape_part_3d",
                "export.vtu_or_glb_3d",
                "governance.verify_session_ledger",
            ),
            "identify.simulate_sensor_readings_3d": (
                "identify.reconstruct_from_sensors_3d",
            ),
            "identify.calibrate_sensor_twin_3d": (
                "identify.reconstruct_from_sensors_3d",
                "identify.replay_sensor_log_3d",
                "governance.credibility_table_3d",
            ),
            "identify.replay_sensor_log_3d": (
                "identify.reconstruct_from_sensors_3d",
                "identify.recommend_next_measurement_3d",
                "identify.calibrate_sensor_twin_3d",
                "governance.verify_session_ledger",
            ),
            "identify.reconstruct_from_sensors_3d": (
                "identify.recommend_next_measurement_3d",
                "identify.calibrate_sensor_twin_3d",
                "cad.set_design_brief_3d",
                "certify.check_part_3d",
                "export.vtu_or_glb_3d",
                "governance.verify_session_ledger",
            ),
            "identify.recommend_next_measurement_3d": (
                "identify.reconstruct_from_sensors_3d",
                "identify.calibrate_sensor_twin_3d",
                "certify.check_part_3d",
                "governance.verify_session_ledger",
            ),
            "identify.audit_band_identifiability": (
                "robotics.design_joint_excitation",
                "robotics.identify_joint_drives",
                "governance.verify_session_ledger",
            ),
            "governance.run_active_twin_benchmark": (
                "identify.recommend_next_measurement_3d",
                "governance.verify_session_ledger",
            ),
            "validate.inspect_as_built_specimen_3d": (
                "validate.get_specimen_twin_record",
                "certify.check_part_3d",
                "certify.hunt_worst_load_3d",
                "governance.run_as_built_benchmark",
                "governance.verify_session_ledger",
            ),
            "validate.get_specimen_twin_record": (
                "validate.inspect_as_built_specimen_3d",
                "governance.run_as_built_benchmark",
                "governance.verify_session_ledger",
            ),
            "governance.run_as_built_benchmark": (
                "validate.inspect_as_built_specimen_3d",
                "governance.verify_session_ledger",
            ),
            "certify.check_part_3d": (
                "certify.evaluate_contract_3d",
                "certify.close_contract_3d",
                "certify.hunt_worst_load_3d",
                "design.round_corners_3d",
                "design.reshape_part_3d",
                "design.lighten_part_3d",
                "design.rank_candidates_3d",
                "cad.set_design_brief_3d",
                "certify.check_revision_3d",
                "validate.inspect_as_built_specimen_3d",
                "export.vtu_or_glb_3d",
                "governance.verify_session_ledger",
            ),
            "certify.hunt_worst_load_3d": (
                "design.round_corners_3d",
                "design.reshape_part_3d",
                "certify.replay_regression_loads_3d",
                "certify.check_revision_3d",
                "validate.inspect_as_built_specimen_3d",
            ),
            "certify.replay_regression_loads_3d": (
                "design.reshape_part_3d",
                "certify.check_revision_3d",
                "governance.verify_session_ledger",
            ),
            "design.rank_candidates_3d": (
                "design.adopt_candidate_3d",
                "governance.verify_session_ledger",
            ),
            "design.lighten_part_3d": (
                "design.adopt_candidate_3d",
                "governance.verify_session_ledger",
            ),
            "design.reshape_part_3d": (
                "design.adopt_candidate_3d",
                "governance.verify_session_ledger",
            ),
            "design.round_corners_3d": (
                "certify.check_part_3d",
                "certify.replay_regression_loads_3d",
                "export.vtu_or_glb_3d",
            ),
            "design.adopt_candidate_3d": (
                "certify.check_part_3d",
                "fem.solve_3d_solid",
            ),
            "surrogate.teach_design_judge_3d": ("surrogate.judge_designs_3d",),
            "surrogate.judge_designs_3d": (
                "design.adopt_judged_design_3d",
                "design.set_decision_contract_3d",
                "multiphysics.solve_phase_field_fracture_3d",
            ),
            "design.set_decision_contract_3d": (
                "design.select_candidate_3d",
                "design.benchmark_selection_policies",
            ),
            "design.select_candidate_3d": (
                "design.adopt_judged_design_3d",
                "certify.check_part_3d",
                "governance.verify_session_ledger",
            ),
            "design.benchmark_selection_policies": (
                "design.set_decision_contract_3d",
                "governance.verify_session_ledger",
            ),
            "design.adopt_judged_design_3d": (
                "multiphysics.solve_phase_field_fracture_3d",
                "certify.check_part_3d",
            ),
            "validate.discover_neural_femu": (
                "materials.admit_neural_pann",
                "fem.solve_3d_solid",
                "surrogate.train_parametric_3d",
                "validate.experimental_vv10",
            ),
            "materials.admit_neural_pann": (
                "fem.solve_3d_solid",
                "surrogate.train_parametric_3d",
                "validate.experimental_vv10",
            ),
            "fem.solve_3d_solid": (
                "surrogate.teach_solver_3d",
                "surrogate.train_parametric_3d",
                "export.vtu_or_glb_3d",
                "governance.verify_session_ledger",
            ),
            "fem.solve_post_buckling_3d": (
                "export.vtu_or_glb_3d",
                "fem.solve_3d_solid",
                "certify.check_part_3d",
            ),
            "fem.solve_follower_pressure_3d": _AFTER_PART_HISTORY,
            "fem.solve_sdf_contact_3d": _AFTER_PART_HISTORY,
            "fem.solve_visco_hysteresis_3d": _AFTER_PART_HISTORY,
            "multiphysics.solve_stateful_j2_3d": _AFTER_PART_HISTORY,
            "multiphysics.solve_fatigue_life_3d": _AFTER_PART_HISTORY,
            "multiphysics.solve_transient_dynamics_3d": _AFTER_PART_HISTORY,
            "fem.solve_snap_3d": (
                "export.vtu_or_glb_3d",
                "governance.verify_session_ledger",
            ),
            "cad.parametric_3d_sample": ("surrogate.train_parametric_3d",),
            "validate.prepare_model_test_3d": ("validate.check_outside_model_3d",),
            "validate.check_outside_model_3d": (
                "validate.prepare_model_test_3d",
                "governance.verify_session_ledger",
            ),
            "surrogate.choose_method_3d": ("surrogate.predict_part_3d",),
            "surrogate.teach_solver_3d": (
                "surrogate.choose_method_3d",
                "surrogate.calibrate_part_3d",
                "fem.solve_3d_solid",
                "certify.check_part_3d",
                "design.rank_candidates_3d",
            ),
            "surrogate.calibrate_part_3d": ("surrogate.predict_part_3d",),
            "surrogate.predict_part_3d": (
                "certify.check_part_3d",
                "surrogate.recheck_bands_3d",
                "fem.solve_3d_solid",
            ),
            "surrogate.recheck_bands_3d": (
                "surrogate.predict_part_3d",
                "surrogate.calibrate_part_3d",
                "governance.credibility_table_3d",
            ),
            "governance.credibility_table_3d": (
                "governance.record_hitl_signoff",
                "governance.verify_credibility_passport",
            ),
            "multiphysics.solve_cyclic_self_heating_3d": (
                "surrogate.map_self_heating_3d",
                "governance.verify_session_ledger",
            ),
            "surrogate.map_self_heating_3d": ("surrogate.predict_self_heating_3d",),
            "surrogate.predict_self_heating_3d": (
                "multiphysics.solve_cyclic_self_heating_3d",
                "surrogate.recheck_bands_3d",
            ),
            "surrogate.train_parametric_3d": (
                "surrogate.predict_parametric_3d",
                "surrogate.qualify_parametric_3d",
                "surrogate.red_team_3d",
                "optimize.topology_simp_3d",
                "optimize.ffd_shape_3d",
            ),
            "surrogate.qualify_parametric_3d": (
                "surrogate.red_team_3d",
                "surrogate.check_discretization_3d",
                "export.fmu",
            ),
            "surrogate.red_team_3d": (
                "surrogate.train_parametric_3d",
                "surrogate.predict_parametric_3d",
                "surrogate.inspect_bundle",
                "export.fmu",
            ),
            "surrogate.predict_parametric_3d": (
                "validate.experimental_vv10",
                "governance.verify_session_ledger",
            ),
            "cad.generate_bushing_3d": (
                "validate.calibrate_bushing_twin",
                "design.bushing_for_hysteresis",
                "fem.solve_3d_solid",
                "multiphysics.solve_modal_3d",
            ),
            "validate.calibrate_bushing_twin": (
                "export.bushing_material",
                "design.bushing_for_hysteresis",
                "export.vtu_or_glb_3d",
                "governance.verify_session_ledger",
            ),
            "export.bushing_material": ("governance.verify_session_ledger",),
            "design.bushing_for_hysteresis": (
                "design.adopt_bushing_design",
                "governance.verify_session_ledger",
            ),
            "design.adopt_bushing_design": (
                "export.bushing_material",
                "fem.solve_3d_solid",
                "export.vtu_or_glb_3d",
            ),
        }
        return suggestions.get(spec.name, ())

    def replay_into(
        self,
        target_workspace: Path | str,
        *,
        skip_failed: bool = True,
    ) -> list[HarnessEnvelope]:
        """Deterministically replay this session's ledger into a fresh workspace."""
        ok, errs = self.verify_ledger()
        if not ok:
            raise ValueError("cannot replay tampered ledger: " + "; ".join(errs))
        replayer = FormaMechAgentHarness(
            target_workspace,
            registry=self.registry,
            budget=self.budget,
        )
        envelopes: list[HarnessEnvelope] = []
        for entry in self.read_ledger():
            if skip_failed and not entry.get("ok", False):
                continue
            envelopes.append(
                replayer.invoke(
                    str(entry["capability"]),
                    entry.get("arguments", {}),
                    dry_run=bool(entry.get("dry_run", False)),
                )
            )
        return envelopes


__all__ = (
    "FormaMechAgentHarness",
    "HarnessContext",
)
