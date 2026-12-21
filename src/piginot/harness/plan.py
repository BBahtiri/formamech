"""Check a plan of several capability calls before any of them runs.

An agent (or a person on a Workbench page) proposes steps such as "set the
brief, check the part, close the contract". :func:`check_plan` walks them in
order against the typed capability graph of :mod:`piginot.harness.artifacts`
and the files already in the project, and reports, without solving anything:

* whether every capability exists and its arguments pass its schema;
* for each input, whether it is ``present`` in the project, ``planned`` by an
  earlier step, ``stale`` (made for another geometry, or by a step before the
  plan replaced the part), or ``missing``, with the capabilities that make it;
* the FEM solves each step will spend and whether the session budget covers
  the plan up to that step;
* steps whose capability declares no inputs and outputs, which are reported as
  unchecked rather than assumed ready.

The verdict is ``READY``, ``BLOCKED`` (some step cannot run as planned) or
``UNCHECKED`` (nothing blocks, but some steps are undeclared). The same check of
one step is added to every dry run.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from piginot.harness.artifacts import (
    KIND_INFO,
    ArtifactKind,
    ArtifactNeed,
    ArtifactOutput,
    producers_of,
)
from piginot.harness.registry import validate_json_schema_args
from piginot.harness.units import coerce_quantities

if TYPE_CHECKING:
    from piginot.harness.contracts import CapabilitySpec
    from piginot.harness.registry import CapabilityRegistry

PLAN_SCHEMA: Final = "formamech.plan-check-v1"
MAX_PLAN_STEPS: Final = 40
DEFAULT_WORKSPACE: Final = "study_3d"
_LAST_WORKSPACE_KEY: Final = "last_3d_workspace"

#: How many FEM solves a step spends: (spec, arguments) -> (solves, basis).
SolveEstimator = Callable[["CapabilitySpec", Mapping[str, Any]], tuple[int, str]]


@dataclass
class _PlanState:
    """What the plan has made so far, as project-relative paths."""

    root: Path
    workspace: str
    session: dict[str, str]
    planned: dict[str, int] = field(default_factory=dict)
    stale: dict[str, int] = field(default_factory=dict)


def _rel(path: str) -> str:
    return Path(path.strip().replace("\\", "/")).as_posix().strip("/") or "."


def _join(workspace: str, name: str) -> str:
    return name if workspace in ("", ".") else f"{workspace}/{name}"


def _inside(root: Path, rel: str) -> bool:
    try:
        (root / rel).resolve().relative_to(root.resolve())
    except ValueError:
        return False
    return True


def _need_path(
    need: ArtifactNeed, args: Mapping[str, Any], state: _PlanState
) -> str | None:
    """Project-relative path the step will read for ``need``, or None if it has none."""
    info = KIND_INFO[need.kind]
    raw = None if need.path_arg is None else args.get(need.path_arg)
    if isinstance(raw, str) and raw.strip():
        base = _rel(raw)
        return _join(base, info.marker) if info.marker else base
    if info.workspace_file is not None:
        return _join(state.workspace, info.workspace_file)
    if info.session_key is not None:
        current = state.session.get(info.session_key)
        if current:
            return _join(_rel(current), info.marker) if info.marker else _rel(current)
    return None


def _output_path(out: ArtifactOutput, args: Mapping[str, Any], workspace: str) -> str:
    info = KIND_INFO[out.kind]
    raw = None if out.path_arg is None else args.get(out.path_arg)
    if isinstance(raw, str) and raw.strip():
        base = _rel(raw)
    elif out.default_path is not None:
        base = out.default_path
    elif info.workspace_file is not None:
        ws_raw = None if out.workspace_arg is None else args.get(out.workspace_arg)
        ws = _rel(ws_raw) if isinstance(ws_raw, str) and ws_raw.strip() else workspace
        return _join(ws, info.workspace_file)
    else:
        base = workspace
    return _join(base, info.marker) if info.marker else base


def _stale_on_disk(kind: ArtifactKind, root: Path, workspace: str) -> str | None:
    """Why an existing brief cannot be used as it is, or None when it can."""
    if kind is not ArtifactKind.DESIGN_BRIEF:
        return None
    from piginot.ui.workbench_3d.brief_3d import brief_status
    from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace

    try:
        status = brief_status(Workbench3DWorkspace(root / workspace))
    except (OSError, ValueError, KeyError) as exc:
        return f"the brief could not be read ({exc})"
    if status.get("status") == "stale":
        return "the brief was set on another geometry"
    if status.get("status") == "drifted":
        return "the face assignments changed after the brief was saved"
    return None


def _check_need(
    reg: CapabilityRegistry,
    need: ArtifactNeed,
    args: Mapping[str, Any],
    state: _PlanState,
) -> dict[str, Any]:
    info = KIND_INFO[need.kind]
    row: dict[str, Any] = {
        "kind": need.kind.value,
        "label": info.label,
        "made_by": producers_of(reg, need.kind),
    }
    path = _need_path(need, args, state)
    if path is None:
        row.update(
            status="missing",
            path=None,
            reason=(
                f"no {info.label} is named"
                + (f" (give {need.path_arg})" if need.path_arg else "")
                + " and none is current in the session"
            ),
        )
        return row
    row["path"] = path
    if not _inside(state.root, path):
        row.update(status="missing", reason="the path leaves the project folder")
        return row
    if path in state.planned:
        row.update(status="planned", from_step=state.planned[path])
        return row
    if path in state.stale:
        row.update(
            status="stale",
            from_step=state.stale[path],
            reason=(
                f"step {state.stale[path]} replaces the part, so the {info.label} "
                "made for the old geometry no longer fits"
            ),
        )
        return row
    if (state.root / path).exists():
        why = (
            _stale_on_disk(need.kind, state.root, state.workspace)
            if need.path_arg is None or not args.get(need.path_arg)
            else None
        )
        if why is not None:
            row.update(status="stale", reason=why)
        else:
            row["status"] = "present"
        return row
    row.update(status="missing", reason=f"no {info.label} at {path}")
    return row


def _step_workspace(args: Mapping[str, Any], state: _PlanState) -> str:
    raw = args.get("workspace_dir")
    return _rel(raw) if isinstance(raw, str) and raw.strip() else state.workspace


def _apply_outputs(
    outputs: Sequence[ArtifactOutput],
    args: Mapping[str, Any],
    state: _PlanState,
    index: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for out in outputs:
        path = _output_path(out, args, state.workspace)
        if out.kind is ArtifactKind.PART_MESH:
            # A new part makes everything set up for the old geometry stale.
            ws = path.rsplit("/geometry_3d/", 1)[0] if "/geometry_3d/" in path else "."
            for info in KIND_INFO.values():
                if info.follows_geometry and info.workspace_file is not None:
                    old = _join(ws, info.workspace_file)
                    if old in state.planned or (state.root / old).exists():
                        state.planned.pop(old, None)
                        state.stale[old] = index
        state.planned[path] = index
        state.stale.pop(path, None)
        info = KIND_INFO[out.kind]
        if info.session_key is not None:
            folder = path.rsplit("/", 1)[0] if info.marker else path
            state.session[info.session_key] = folder
        rows.append({"kind": out.kind.value, "label": info.label, "path": path})
    return rows


def check_plan(
    reg: CapabilityRegistry,
    steps: Sequence[Mapping[str, Any]],
    *,
    workspace_root: Path,
    session_state: Mapping[str, Any],
    fem_solves_left: int,
    estimate: SolveEstimator,
) -> dict[str, Any]:
    """Check ``steps`` (each ``{"capability", "arguments"}``) in order; nothing runs."""
    if not steps:
        raise ValueError("a plan needs at least one step")
    if len(steps) > MAX_PLAN_STEPS:
        raise ValueError(f"a plan has at most {MAX_PLAN_STEPS} steps")
    root = workspace_root.resolve()
    last_ws = session_state.get(_LAST_WORKSPACE_KEY)
    session = {
        str(k): str(v)
        for k, v in session_state.items()
        if isinstance(v, str) and k in {i.session_key for i in KIND_INFO.values()}
    }
    state = _PlanState(
        root=root,
        workspace=_rel(last_ws)
        if isinstance(last_ws, str) and last_ws
        else DEFAULT_WORKSPACE,
        session=session,
    )
    reports: list[dict[str, Any]] = []
    problems: list[str] = []
    used = 0
    blocked = False
    unchecked = False
    for index, step in enumerate(steps, start=1):
        name = step.get("capability") if isinstance(step, Mapping) else None
        raw_args = step.get("arguments", {}) if isinstance(step, Mapping) else None
        report: dict[str, Any] = {"step": index, "capability": name}
        reports.append(report)
        if not isinstance(name, str) or not reg.has(name):
            report["status"] = "unknown_capability"
            problems.append(
                f"step {index}: {name!r} is not a capability; call discover.capabilities"
            )
            blocked = True
            continue
        args: Mapping[str, Any] = raw_args if isinstance(raw_args, Mapping) else {}
        if not isinstance(raw_args, Mapping):
            report["status"] = "invalid_arguments"
            report["argument_error"] = "arguments must be a JSON object"
            problems.append(f"step {index} ({name}): arguments must be a JSON object")
            blocked = True
            continue
        spec, _ = reg.get(name)
        try:
            args, _conversions = coerce_quantities(
                name, spec.input_schema, args, spec.argument_units()
            )
            validate_json_schema_args(name, spec.input_schema, args)
        except (TypeError, ValueError) as exc:
            report["status"] = "invalid_arguments"
            report["argument_error"] = str(exc)
            problems.append(f"step {index} ({name}): {exc}")
            blocked = True
            continue
        state.workspace = _step_workspace(args, state)
        report["workspace_dir"] = state.workspace
        solves, basis = estimate(spec, args)
        used += solves
        report["estimated_fem_solves"] = solves
        report["estimate_basis"] = basis
        report["cumulative_fem_solves"] = used
        report["budget_ok"] = used <= fem_solves_left
        if not report["budget_ok"]:
            problems.append(
                f"step {index} ({name}): the plan has spent {used} FEM solves by here, "
                f"{fem_solves_left} are left; extend the budget or drop a step"
            )
            blocked = True
        if spec.needs is None and spec.produces is None:
            report["status"] = "undeclared"
            report["needs"] = []
            report["produces"] = []
            unchecked = True
            continue
        need_rows = [
            _check_need(reg, n, args, state)
            for n in (spec.needs or ())
            if n.applies(args)
        ]
        report["needs"] = need_rows
        missing = [r for r in need_rows if r["status"] in ("missing", "stale")]
        for row in missing:
            makers = [m for m in row["made_by"] if m != name]
            fix = (
                f"; add {' or '.join(makers[:3])} before it"
                if makers
                else "; supply the file"
            )
            problems.append(
                f"step {index} ({name}) needs a {row['label']}: {row.get('reason', row['status'])}{fix}"
            )
        if missing:
            blocked = True
        report["status"] = "blocked" if missing or not report["budget_ok"] else "ready"
        # Later steps default to this step's workspace, as the capabilities do.
        report["produces"] = _apply_outputs(spec.produces or (), args, state, index)

    verdict = "BLOCKED" if blocked else "UNCHECKED" if unchecked else "READY"
    return {
        "schema": PLAN_SCHEMA,
        "verdict": verdict,
        "steps": reports,
        "problems": problems,
        "fem_solves_planned": used,
        "fem_solves_left": fem_solves_left,
        "budget_ok": used <= fem_solves_left,
        "scope": (
            "Checks that each step's inputs exist or are made earlier in the plan, "
            "its arguments pass the schema and the FEM budget covers it. It does not "
            "run anything, so a step can still be refused for what only a run finds "
            "(a mesh the circuit breaker rejects, a solve that does not converge)."
        ),
    }


def check_step(
    reg: CapabilityRegistry,
    spec: CapabilitySpec,
    args: Mapping[str, Any],
    *,
    workspace_root: Path,
    session_state: Mapping[str, Any],
) -> dict[str, Any] | None:
    """The inputs block of a dry run: one step's needs, or None when undeclared."""
    if spec.needs is None and spec.produces is None:
        return None
    report = check_plan(
        reg,
        [{"capability": spec.name, "arguments": dict(args)}],
        workspace_root=workspace_root,
        session_state=session_state,
        fem_solves_left=1 << 30,
        estimate=lambda _s, _a: (0, "not counted"),
    )
    step = report["steps"][0]
    return {
        "ready": step.get("status") == "ready",
        "workspace_dir": step.get("workspace_dir"),
        "needs": step.get("needs", []),
        "produces": step.get("produces", []),
        "problems": report["problems"],
    }


__all__ = (
    "MAX_PLAN_STEPS",
    "PLAN_SCHEMA",
    "SolveEstimator",
    "check_plan",
    "check_step",
)
