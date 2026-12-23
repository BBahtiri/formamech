"""Check a plan of several capability calls before any of them runs.

An agent (or a person on a Workbench page) proposes steps such as "set the
brief, check the part, close the contract". :func:`check_plan` walks them in
order against the typed capability graph of :mod:`piginot.harness.artifacts`
and the files already in the project, and reports, without solving anything:

* whether every capability exists and its arguments pass its schema;
* for each input, whether it is ``present`` in the project, ``planned`` by an
  earlier step, ``stale`` (made for another geometry, or by a step before the
  plan replaced the part), or ``missing``, with the capabilities that make it;
* the files a step also reads when they are there (``also_reads``), which never
  block it;
* the FEM solves each step will spend and whether the session budget covers
  the plan up to that step;
* steps whose capability declares no inputs and outputs, which are reported as
  unchecked rather than assumed ready.

The verdict is ``READY``, ``BLOCKED`` (some step cannot run as planned) or
``UNCHECKED`` (nothing blocks, but some steps are undeclared). The same check of
one step is added to every dry run.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from piginot.harness.artifacts import (
    KIND_INFO,
    ArtifactKind,
    ArtifactNeed,
    ArtifactOutput,
    ProjectAt,
    beside_robot,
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
_ROBOT_KEY: Final = "last_robot"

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

    def robot(self, args: Mapping[str, Any]) -> str | None:
        """The robot a step works on: the one it names, or the project's current one."""
        raw = args.get("robot") or self.session.get(_ROBOT_KEY)
        return _rel(str(raw)) if raw else None

    def project(self, args: Mapping[str, Any]) -> ProjectAt:
        return ProjectAt(self.root, self.workspace, self.robot(args), self.session)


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
    robot = state.robot(args)
    if need.find is not None:
        found = need.find(args, state.project(args))
        return None if found is None else _rel(found)
    current = None if info.session_key is None else state.session.get(info.session_key)
    if current:
        return _join(_rel(current), info.marker) if info.marker else _rel(current)
    if info.workspace_file is not None:
        return _join(state.workspace, info.workspace_file)
    if info.project_file is not None:
        return info.project_file
    if info.session_key is not None:
        return None
    if info.beside_robot is not None and robot is not None:
        return beside_robot(robot, info.beside_robot)
    return None


def _output_path(
    out: ArtifactOutput, args: Mapping[str, Any], state: _PlanState
) -> str | None:
    """Project-relative path the step will write, or None if only the run can tell."""
    info = KIND_INFO[out.kind]
    raw = None if out.path_arg is None else args.get(out.path_arg)
    robot = state.robot(args)
    if isinstance(raw, str) and raw.strip():
        base = _rel(raw)
    elif out.find is not None:
        found = out.find(args, state.project(args))
        return None if found is None else _rel(found)
    elif out.default_path is not None:
        base = out.default_path
    elif info.project_file is not None:
        return info.project_file
    elif info.beside_robot is not None:
        return None if robot is None else beside_robot(robot, info.beside_robot)
    elif out.kind is ArtifactKind.ROBOT:
        return robot
    elif info.workspace_file is not None:
        return _join(state.workspace, info.workspace_file)
    else:
        base = state.workspace
    return _join(base, info.marker) if info.marker else base


#: Files made for one robot that say so in their JSON, and what the robot changed after. A
#: recorded run says it in the first line of its log.
_MADE_FOR_A_ROBOT: Final[Mapping[ArtifactKind, str]] = {
    ArtifactKind.ROBOT_GUARD: "this filter was tested",
    ArtifactKind.HUMANOID_CONTROLLER: "this stand or walk was tested",
}


def _made_for_another_robot(
    kind: ArtifactKind, root: Path, path: str, robot: str | None
) -> str | None:
    """Why a run or a tested controller does not fit the robot as it is now, or None if it does."""
    from piginot.identify.joint_drives import read_log_note

    if robot is None:
        return None
    try:
        with (root / path).open(encoding="utf-8") as file:
            note = (
                json.load(file)
                if kind in _MADE_FOR_A_ROBOT
                else read_log_note(file.readline())
            )
        now = json.loads((root / robot).read_text(encoding="utf-8")).get("model_sha256")
    except (OSError, ValueError, AttributeError):
        return None
    made_for = note.get("model_sha256")
    if made_for and now and made_for != now:
        done = _MADE_FOR_A_ROBOT.get(kind, "this run was recorded")
        return f"the robot changed after {done}"
    return None


def _stale_on_disk(
    kind: ArtifactKind, path: str, robot: str | None, state: _PlanState
) -> str | None:
    """Why an existing file cannot be used as it is, or None when it can."""
    root, workspace = state.root, state.workspace
    if kind is ArtifactKind.ROBOT_RUN or kind in _MADE_FOR_A_ROBOT:
        return _made_for_another_robot(kind, root, path, robot)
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
                f"step {state.stale[path]} changes the robot, so the {info.label} "
                "made before it no longer fits"
                if info.follows_robot
                else f"step {state.stale[path]} replaces the part, so the {info.label} "
                "made for the old geometry no longer fits"
            ),
        )
        return row
    if (state.root / path).exists():
        why = (
            _stale_on_disk(need.kind, path, state.robot(args), state)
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

    def outdate(old: str) -> None:
        if old in state.planned or (state.root / old).exists():
            state.planned.pop(old, None)
            state.stale[old] = index

    for out in outputs:
        if not out.applies(args):
            continue
        path = _output_path(out, args, state)
        if path is None:
            info = KIND_INFO[out.kind]
            rows.append({"kind": out.kind.value, "label": info.label, "path": None})
            continue
        if out.kind is ArtifactKind.PART_MESH:
            # A new part makes everything set up for the old geometry stale.
            ws = path.rsplit("/geometry_3d/", 1)[0] if "/geometry_3d/" in path else "."
            state.workspace = ws  # Later steps go on with the part just made.
            for info in KIND_INFO.values():
                if info.follows_geometry and info.workspace_file is not None:
                    outdate(_join(ws, info.workspace_file))
                elif info.follows_geometry and info.project_file is not None:
                    outdate(info.project_file)
        if out.kind is ArtifactKind.ROBOT:
            # A changed robot makes the runs recorded before the change stale.
            for info in KIND_INFO.values():
                if info.follows_robot and info.beside_robot is not None:
                    outdate(beside_robot(path, info.beside_robot))
        state.planned[path] = index
        state.stale.pop(path, None)
        info = KIND_INFO[out.kind]
        if info.session_key is not None and out.current:
            folder = path.rsplit("/", 1)[0] if info.marker else path
            state.session[info.session_key] = folder
        rows.append({"kind": out.kind.value, "label": info.label, "path": path})
    return rows


def _state_of(workspace_root: Path, session_state: Mapping[str, Any]) -> _PlanState:
    """The project as it is before the first step."""
    last_ws = session_state.get(_LAST_WORKSPACE_KEY)
    keys = {i.session_key for i in KIND_INFO.values()}
    return _PlanState(
        root=workspace_root.resolve(),
        workspace=_rel(last_ws)
        if isinstance(last_ws, str) and last_ws
        else DEFAULT_WORKSPACE,
        session={
            str(k): str(v)
            for k, v in session_state.items()
            if isinstance(v, str) and k in keys
        },
    )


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
    state = _state_of(workspace_root, session_state)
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
        need_rows: list[dict[str, Any]] = []
        side_rows: list[dict[str, Any]] = []
        for n in spec.needs or ():
            if not n.applies(args, state.project(args)):
                continue
            row = _check_need(reg, n, args, state)
            # A file the step can do without is only listed when it is there.
            if row["status"] == "missing" and (n.if_present or n.side_input):
                continue
            (side_rows if n.side_input else need_rows).append(row)
        report["needs"] = need_rows
        if side_rows:
            report["also_reads"] = side_rows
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


def files_looked_into(report: Mapping[str, Any]) -> list[str]:
    """The project files a plan check read to say whether they still fit.

    A brief is compared with the part and its loads, a run or a filter with the
    robot; the other files are only checked for being there, but the verdict holds
    for the ones that were.
    """
    out: dict[str, None] = {}
    for step in report["steps"]:
        for row in (*step.get("needs", ()), *step.get("also_reads", ())):
            path = row.get("path")
            if row["status"] not in ("present", "stale") or not path:
                continue
            out[str(path)] = None
            if row["kind"] == ArtifactKind.DESIGN_BRIEF.value:
                for kind in (ArtifactKind.PART_MESH, ArtifactKind.LOADS_AND_SUPPORTS):
                    name = KIND_INFO[kind].workspace_file
                    out[_join(str(step["workspace_dir"]), str(name))] = None
    return list(out)


def missing_inputs(
    reg: CapabilityRegistry,
    spec: CapabilitySpec,
    args: Mapping[str, Any],
    *,
    workspace_root: Path,
    session_state: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """The declared inputs a call with ``args`` would not find (or find out of date).

    ``args`` need not be complete: this asks only whether the files are there, for a page or an
    agent that offers the capability before anyone has filled in its arguments.
    """
    state = _state_of(workspace_root, session_state)
    rows = [
        _check_need(reg, n, args, state)
        for n in (spec.needs or ())
        if not (n.if_present or n.side_input) and n.applies(args, state.project(args))
    ]
    return [r for r in rows if r["status"] in ("missing", "stale")]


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
        "also_reads": step.get("also_reads", []),
        "produces": step.get("produces", []),
        "problems": report["problems"],
    }


__all__ = (
    "MAX_PLAN_STEPS",
    "PLAN_SCHEMA",
    "SolveEstimator",
    "check_plan",
    "check_step",
    "files_looked_into",
    "missing_inputs",
)
