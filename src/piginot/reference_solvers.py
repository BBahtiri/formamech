"""Reference solvers a verification claim can be stated against (3D).

"Agrees with the solver" is only as meaningful as the solver. By default FormaMech
checks a surrogate against its own finite-strain FEM, which is also the program that
shaped the surrogate. A team that already trusts CalculiX (or Abaqus, or DOLFINx)
wants the claim to name *that* program instead. This module is the one place that
knows which reference solvers exist, which of them can be used on this machine and
why not when one cannot, and how to turn a choice into the backend object the 3D
qualification and prediction code drives.

Only a solver *identifier* ever crosses an API boundary. The executable comes from
the machine (``PATH`` or one environment variable per solver), never from a request,
so naming a solver can not run an arbitrary program.

A solver is offered only when its adapter has been exercised against the real
program. An adapter that has not been is listed with the reason, so the person who
looks for it finds out why it is missing instead of getting a quiet failure.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import os
import re
import shutil
import subprocess
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Literal

if TYPE_CHECKING:
    # Imported lazily where used: this module is read when a command line is parsed
    # and when the Workbench lists solvers, and neither should load PyTorch to do it.
    from piginot.fem.backend_3d import FemRequest3D, FemResult3D
    from piginot.fem.external_solvers import CalculixOracleBackend

IN_HOUSE_SOLVER_ID: Final = "formamech-fem-3d"
CALCULIX_SOLVER_ID: Final = "calculix-ccx"
REFERENCE_SOLVER_SCHEMA: Final = "formamech.reference-solver-v1"

#: Environment variable that points at a solver executable that is not on ``PATH``.
CALCULIX_ENV_VAR: Final = "FORMAMECH_CCX"

#: Seconds one reference solve may take. Qualification runs as a background job, and a
#: solve that does not finish fails that holdout design instead of hanging the job.
DEFAULT_REFERENCE_TIMEOUT_S: Final = 600.0

_VERSION_PATTERN: Final = re.compile(r"[Vv]ersion\s+([0-9][0-9A-Za-z.\-]*)")

AdapterStatus = Literal["built-in", "verified", "unverified", "stub"]


@dataclass(frozen=True, slots=True)
class ReferenceSolverSpec:
    """Static facts about one reference solver."""

    solver_id: str
    label: str
    kind: Literal["in-house", "external"]
    #: Program name looked up on ``PATH``; ``None`` for the in-house solver.
    executable: str | None
    env_var: str | None
    adapter: AdapterStatus
    #: Whether a different code base produced the numbers than the one that trained
    #: the surrogate. Agreement with an independent program is the stronger statement.
    independent: bool
    license: str
    summary: str
    #: Why the solver can not be used even when it is installed (``None`` if it can).
    blocker: str | None
    how_to_enable: str


REFERENCE_SOLVERS: Final[tuple[ReferenceSolverSpec, ...]] = (
    ReferenceSolverSpec(
        solver_id=IN_HOUSE_SOLVER_ID,
        label="FormaMech finite-strain FEM",
        kind="in-house",
        executable=None,
        env_var=None,
        adapter="built-in",
        independent=False,
        license="MIT",
        summary=(
            "The solver built into FormaMech. Warm-started and fast. It is also the "
            "program that produced the surrogate's training physics, so agreement with "
            "it shows the surrogate reproduces its own solver."
        ),
        blocker=None,
        how_to_enable="Install PyTorch: pip install 'formamech[fem]'.",
    ),
    ReferenceSolverSpec(
        solver_id=CALCULIX_SOLVER_ID,
        label="CalculiX",
        kind="external",
        executable="ccx",
        env_var=CALCULIX_ENV_VAR,
        adapter="verified",
        independent=True,
        license="GPL-2.0-or-later (a separate program that FormaMech only runs)",
        summary=(
            "An independent open-source finite-element program. Each reference solve "
            "writes an input deck, runs ccx once and reads the displacement and stress "
            "back. It cannot be warm-started, so it is slower than the built-in solver."
        ),
        blocker=None,
        how_to_enable=(
            "Install CalculiX so that `ccx` is on PATH (Debian and Ubuntu: apt install "
            f"calculix-ccx), or set {CALCULIX_ENV_VAR} to the full path of ccx, then "
            "restart the Workbench."
        ),
    ),
    ReferenceSolverSpec(
        solver_id="abaqus-cli",
        label="Abaqus",
        kind="external",
        executable="abaqus",
        env_var=None,
        adapter="unverified",
        independent=True,
        license="Commercial, your own licence",
        summary=(
            "Abaqus Standard from your own licence. The input deck is shared with "
            "CalculiX, but results have to be read from Abaqus's own output database."
        ),
        blocker=(
            "The Abaqus adapter starts the job the way CalculiX is started and reads a "
            "CalculiX result file, which Abaqus does not write. It has not been run "
            "against a licensed Abaqus install, so it is not offered as a reference "
            "that claims could rest on."
        ),
        how_to_enable=(
            "Not available yet. It needs an adapter that runs `abaqus job=... input=...` "
            "and reads the .odb file, tested on a machine that has an Abaqus licence."
        ),
    ),
    ReferenceSolverSpec(
        solver_id="dolfinx-subprocess",
        label="DOLFINx",
        kind="external",
        executable="formamech-dolfinx-worker",
        env_var=None,
        adapter="stub",
        independent=True,
        license="LGPL-3.0-or-later (separate plugin, kept out of the MIT core)",
        summary=(
            "FEniCSx / DOLFINx run in an isolated environment through the "
            "formamech-dolfinx plugin."
        ),
        blocker=(
            "The 3D worker for the DOLFINx plugin has not been written yet: the plugin "
            "registers a backend, but its live assembly is not implemented."
        ),
        how_to_enable=(
            "Not available yet. The plugin in plugins/formamech-dolfinx needs a 3D "
            "finite-strain worker before it can serve as a reference."
        ),
    ),
    ReferenceSolverSpec(
        solver_id="pyansys-mapdl",
        label="Ansys MAPDL",
        kind="external",
        executable="ansys",
        env_var=None,
        adapter="stub",
        independent=True,
        license="Commercial, your own licence",
        summary="Ansys MAPDL through PyAnsys, from your own licence.",
        blocker="The PyAnsys adapter is a placeholder; it does not run a solve yet.",
        how_to_enable="Not available yet.",
    ),
)

REFERENCE_SOLVER_IDS: Final[tuple[str, ...]] = tuple(
    s.solver_id for s in REFERENCE_SOLVERS
)


class ReferenceSolverUnavailableError(RuntimeError):
    """The chosen reference solver can not be used here, and what to do about it."""

    def __init__(self, solver_id: str, reason: str) -> None:
        super().__init__(f"reference solver {solver_id!r} is not available: {reason}")
        self.solver_id = solver_id
        self.recovery_hint = reason


def reference_solver_spec(solver_id: str) -> ReferenceSolverSpec:
    """Return the spec for ``solver_id`` or raise ``ValueError`` naming the valid ids."""
    for spec in REFERENCE_SOLVERS:
        if spec.solver_id == solver_id:
            return spec
    raise ValueError(
        f"unknown reference solver {solver_id!r}; choose one of {list(REFERENCE_SOLVER_IDS)}"
    )


def _locate(
    spec: ReferenceSolverSpec, environ: Mapping[str, str]
) -> tuple[str | None, str | None]:
    """Find the executable of an external solver: ``(path, problem)``."""
    if spec.executable is None:
        return None, None
    if spec.env_var is not None:
        configured = environ.get(spec.env_var, "").strip()
        if configured:
            if os.path.isfile(configured):
                return configured, None
            return (
                None,
                f"{spec.env_var} points to {configured!r}, which is not a file.",
            )
    return shutil.which(spec.executable, path=environ.get("PATH")), None


def _probe_version(path: str, timeout_s: float = 5.0) -> str | None:
    """Ask a solver for its version (``ccx -v``); ``None`` when it does not say."""
    try:
        proc = subprocess.run(  # noqa: S603 - argv is a located solver plus a fixed flag
            [path, "-v"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
            stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    found = _VERSION_PATTERN.search(f"{proc.stdout}\n{proc.stderr}")
    return None if found is None else found.group(1)


def _in_house_available() -> bool:
    return importlib.util.find_spec("torch") is not None


def describe_reference_solver(
    spec: ReferenceSolverSpec,
    *,
    environ: Mapping[str, str] | None = None,
    probe_version: bool = True,
) -> dict[str, Any]:
    """Availability of one reference solver on this machine, ready to show a person.

    ``status`` is ``ready`` (can be selected), ``not_installed`` (the adapter is fine,
    the program is missing) or ``not_supported`` (there is no adapter that could be
    trusted yet). ``reason`` always says what to do or why not.
    """
    env = os.environ if environ is None else environ
    path: str | None = None
    version: str | None = None
    problem: str | None = None
    if spec.kind == "in-house":
        installed = _in_house_available()
    else:
        path, problem = _locate(spec, env)
        installed = path is not None
        if installed and probe_version and spec.blocker is None and path is not None:
            version = _probe_version(path)

    if spec.blocker is not None:
        status = "not_supported"
        reason: str | None = spec.blocker
        if installed:
            reason = f"Found at {path}, but: {spec.blocker}"
    elif not installed:
        status = "not_installed"
        reason = f"{problem + ' ' if problem else ''}{spec.how_to_enable}"
    else:
        status = "ready"
        reason = None

    return {
        "id": spec.solver_id,
        "label": spec.label,
        "kind": spec.kind,
        "status": status,
        "selectable": status == "ready",
        "installed": installed,
        "version": version,
        "executable_path": path,
        "independent_of_training_solver": spec.independent,
        "license": spec.license,
        "summary": spec.summary,
        "reason": reason,
        "how_to_enable": spec.how_to_enable,
        "adapter": spec.adapter,
    }


def detect_reference_solvers(
    *, environ: Mapping[str, str] | None = None, probe_versions: bool = True
) -> tuple[dict[str, Any], ...]:
    """Availability of every reference solver, built-in first."""
    return tuple(
        describe_reference_solver(spec, environ=environ, probe_version=probe_versions)
        for spec in REFERENCE_SOLVERS
    )


def in_house_reference_document() -> dict[str, Any]:
    """What a claim records when the built-in solver was the reference."""
    from piginot import __version__

    return {
        "schema": REFERENCE_SOLVER_SCHEMA,
        "id": IN_HOUSE_SOLVER_ID,
        "label": REFERENCE_SOLVERS[0].label,
        "kind": "in-house",
        "version": __version__,
        "independent_of_training_solver": False,
        "warm_start": True,
    }


class ExternalReferenceBackend:
    """An external solver behind the call the 3D engine makes on its in-house solver.

    The engine passes a warm start (the surrogate's prediction) and a preconditioning
    proposal. A program that is run once on an input deck has no use for either, so
    they are accepted and left unused; the result says so (``warm_start`` is false).
    A problem the deck can not express fails that solve with the reason instead of
    raising, so one unsupported design does not abort a whole qualification.
    """

    def __init__(self, oracle: CalculixOracleBackend, info: Mapping[str, Any]) -> None:
        self._oracle = oracle
        self.backend_name: str = oracle.backend_name
        self.info: dict[str, Any] = dict(info)

    def solve(
        self,
        request: FemRequest3D,
        *,
        initial_displacement: Any = None,
        snap_proposer: Any = None,
        snap_config: Any = None,
        **_unused: Any,
    ) -> FemResult3D:
        from piginot.fem.external_solvers import OracleUnavailableError

        del initial_displacement, snap_proposer, snap_config
        t0 = time.perf_counter()
        try:
            result = self._oracle.solve(request)
        except OracleUnavailableError as exc:
            raise ReferenceSolverUnavailableError(
                self.backend_name, exc.recovery_hint
            ) from exc
        except ValueError as exc:
            result = self._oracle._failed_result(
                request,
                t0=t0,
                reason=f"{self.backend_name} can not represent this problem: {exc}",
            )
        return dataclasses.replace(result, reference_solver=self.info)


@dataclass(frozen=True, slots=True)
class ResolvedReferenceSolver:
    """A reference solver chosen and checked usable, ready to drive a solve."""

    solver_id: str
    label: str
    #: Object with ``solve(request, ...)`` to pass as ``backend=``; ``None`` selects
    #: the in-house solver, which the engine builds itself.
    backend: ExternalReferenceBackend | None
    info: Mapping[str, Any]

    @property
    def is_in_house(self) -> bool:
        return self.backend is None

    def require_material_model(self, model: str) -> None:
        """Refuse, before any solve is spent, a material this solver can not express."""
        if self.backend is None:
            return
        from piginot.fem.external_solvers import deck_supports_material_model

        if not deck_supports_material_model(model):
            raise ValueError(
                f"reference solver {self.solver_id!r} can not reproduce material model "
                f"{model!r} (its input deck covers neo-Hookean and linear elastic). "
                f"Choose {IN_HOUSE_SOLVER_ID!r} for this bundle."
            )

    def document(self) -> dict[str, Any]:
        return dict(self.info)


def resolve_reference_solver(
    solver_id: str | None,
    *,
    environ: Mapping[str, str] | None = None,
    timeout_s: float = DEFAULT_REFERENCE_TIMEOUT_S,
) -> ResolvedReferenceSolver:
    """Turn a solver identifier into something that can run, or say why it can not.

    ``None`` or an empty string means the in-house solver. An unknown identifier is a
    ``ValueError``; a known solver that can not be used raises
    :class:`ReferenceSolverUnavailableError` carrying what to do about it.
    """
    wanted = IN_HOUSE_SOLVER_ID if not solver_id else str(solver_id)
    spec = reference_solver_spec(wanted)
    env = os.environ if environ is None else environ
    state = describe_reference_solver(spec, environ=env, probe_version=False)
    if state["status"] != "ready":
        raise ReferenceSolverUnavailableError(spec.solver_id, str(state["reason"]))
    if spec.kind == "in-house":
        return ResolvedReferenceSolver(
            solver_id=spec.solver_id,
            label=spec.label,
            backend=None,
            info=in_house_reference_document(),
        )
    from piginot.fem.external_solvers import (
        CalculixOracleBackend,
        ExternalSolverConfig,
    )

    path = str(state["executable_path"])
    version = _probe_version(path)
    info = {
        "schema": REFERENCE_SOLVER_SCHEMA,
        "id": spec.solver_id,
        "label": spec.label,
        "kind": "external",
        "version": version,
        "independent_of_training_solver": spec.independent,
        "warm_start": False,
    }
    oracle = CalculixOracleBackend(
        ExternalSolverConfig(executable=path, timeout_s=float(timeout_s))
    )
    return ResolvedReferenceSolver(
        solver_id=spec.solver_id,
        label=spec.label,
        backend=ExternalReferenceBackend(oracle, info),
        info=info,
    )


__all__ = (
    "CALCULIX_ENV_VAR",
    "CALCULIX_SOLVER_ID",
    "DEFAULT_REFERENCE_TIMEOUT_S",
    "IN_HOUSE_SOLVER_ID",
    "REFERENCE_SOLVERS",
    "REFERENCE_SOLVER_IDS",
    "REFERENCE_SOLVER_SCHEMA",
    "ExternalReferenceBackend",
    "ReferenceSolverSpec",
    "ReferenceSolverUnavailableError",
    "ResolvedReferenceSolver",
    "describe_reference_solver",
    "detect_reference_solvers",
    "in_house_reference_document",
    "reference_solver_spec",
    "resolve_reference_solver",
)
