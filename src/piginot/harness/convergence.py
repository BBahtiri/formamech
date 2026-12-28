"""What an agent is told when a result is not one to build on.

A capability that runs a nonlinear solve returns a ``convergence`` document (see
:mod:`piginot.contracts.convergence`). When that document says the equations were not
solved, the call still returns its result, with ``ok`` true, because the last state is
what the next attempt is planned from. The envelope and the ledger entry then carry an
``error_code``, and the envelope names the argument to change.

A capability declares the document in its output schema (:data:`NONLINEAR_SOLVE_OUTPUT`).
When one that declares it returns a result without it, the result is marked
``CONVERGENCE_NOT_REPORTED`` rather than passed on as a solution.

The optimisers report the same way when the design they found does not hold on a finer mesh
of its shape (``mesh_check``, :mod:`piginot.certify.finer_mesh`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from piginot.contracts.convergence import (
    CONVERGENCE_REPORT_SCHEMA,
    UNREPORTED_ERROR_CODE,
    SolveNotConvergedError,
    SolveStatus,
    StopCause,
)

if TYPE_CHECKING:
    from piginot.harness.contracts import CapabilitySpec

#: Output schema of a capability whose result is one nonlinear solve.
NONLINEAR_SOLVE_OUTPUT: Final[Mapping[str, Any]] = {
    "type": "object",
    "properties": {
        "converged": {
            "type": "boolean",
            "description": "False: the numbers are not a solution of the whole load.",
        },
        "convergence": {
            "type": "object",
            "description": (
                f"{CONVERGENCE_REPORT_SCHEMA}: how the solve ended (status, reason, "
                "error_code), last_converged_load_factor, and the residual history "
                "(1 or less is solved)."
            ),
        },
    },
    "required": ["converged", "convergence"],
}

# Arguments that give a stalled solve more room, and arguments that make each load
# increment smaller. A capability has at most one or two of them.
_ITERATION_ARGUMENTS: Final = ("staggered_iters", "max_newton_iters", "max_cycles")
_STEP_ARGUMENTS: Final = ("load_steps", "steps_per_cycle")
# Lists that are the load path itself.
_PATH_ARGUMENTS: Final = ("ux_sequence_mm", "load_history")
_RESUME_ARGUMENT: Final = "resume_from"
#: Name of the solver that raises the load until the part breaks.
CRACK_PATH: Final = "crack-path"
#: Result key of the file a stopped solve can be continued from.
RESUME_STATE_KEY: Final = "resume_state"


@dataclass(frozen=True, slots=True)
class UnsolvedOutcome:
    """The envelope fields of a result that is not a solution."""

    error_code: str
    message: str
    recovery_hint: str
    next_actions: tuple[str, ...]
    suggested_arguments: Mapping[str, Any] | None = None


def declares_nonlinear_solve(spec: CapabilitySpec) -> bool:
    return "convergence" in spec.output_schema.get("required", ())


def _arguments(spec: CapabilitySpec, args: Mapping[str, Any]) -> Mapping[str, Any]:
    """The arguments that this call can have: those of a part or those of a test piece."""
    from piginot.harness.domains.part_inputs import (
        PART_ARGUMENTS_KEY,
        TEST_PIECE_ARGUMENTS_KEY,
    )

    on_part = bool(args.get("workspace_dir"))
    others = TEST_PIECE_ARGUMENTS_KEY if on_part else PART_ARGUMENTS_KEY
    left_out = spec.input_schema.get(others, ())
    properties = spec.input_schema.get("properties", {})
    return {n: schema for n, schema in properties.items() if n not in left_out}


def _more(
    spec: CapabilitySpec, args: Mapping[str, Any], names: tuple[str, ...]
) -> dict[str, int]:
    """The first of ``names`` this call takes, doubled within its limit."""
    properties = _arguments(spec, args)
    for name in names:
        schema = properties.get(name)
        if schema is None:
            continue
        current = args.get(name, schema.get("default"))
        if current is None:
            continue
        doubled = min(2 * int(current), int(schema.get("maximum", 2 * int(current))))
        if doubled > int(current):
            return {name: doubled}
    return {}


def _next_actions(spec: CapabilitySpec) -> tuple[str, ...]:
    """The same call again, then the calls that give the part another mesh."""
    from piginot.harness.artifacts import ArtifactKind

    reads_part = any(n.kind is ArtifactKind.PART_MESH for n in spec.needs or ())
    remesh = ("cad.import_3d", "cad.generate_sample_3d") if reads_part else ()
    return (spec.name, *remesh, "discover.describe")


def _general_advice(spec: CapabilitySpec, args: Mapping[str, Any]) -> str:
    """What to change where doubling an argument is not the way, or was used up."""
    properties = _arguments(spec, args)
    path = next((n for n in _PATH_ARGUMENTS if n in properties), None)
    options = ["lower it" if path is not None else "lower the load"]
    if path is not None:
        options.insert(
            0, f"apply the load in smaller steps (add values between those of {path})"
        )
    if "nx" in properties or len(_next_actions(spec)) > 2:
        options.append("use a finer mesh with better-shaped elements")
    text = ", or ".join(options)
    return text[0].upper() + text[1:] + "."


def _faster(spec: CapabilitySpec, args: Mapping[str, Any]) -> str:
    """What to change where the time for one call ran out."""
    properties = _arguments(spec, args)
    options = ["lower max_nodes" if "max_nodes" in properties else "use a coarser mesh"]
    if "contact_mesh_size_mm" in properties:
        options.append("raise contact_mesh_size_mm")
    steps = next((n for n in _STEP_ARGUMENTS if n in properties), None)
    if steps is not None:
        options.append(f"ask for fewer {steps}")
    options.append("give each call more time (--max-call-seconds)")
    return f"{', '.join(options[:-1])}, or {options[-1]}.".capitalize()


def _how(suggested: Mapping[str, Any]) -> str:
    return " and ".join(f"{k}={v!r}" for k, v in suggested.items())


# What to change so that an optimised design can be checked, by what ended the check.
_UNHELD_ADVICE: Final = {
    "budget": (
        "Give the check more FEM solves, DOFs or time "
        "(--max-fem-solves, --max-dofs, --max-call-seconds)."
    ),
    "shape": (
        "Change the design so that the kept material is one piece on its supports and "
        "loads: a lower threshold_density or a higher volume_fraction."
    ),
    "solver": "A finer mesh of this shape could not be solved: read result.mesh_check.",
}


def _unheld_design(spec: CapabilitySpec, check: Mapping[str, Any]) -> UnsolvedOutcome:
    """An optimised design whose numbers do not hold on finer meshes of its shape."""
    status = str(check["status"])
    reason = str(check.get("reason") or "no reason given")
    suggested = dict(check.get("suggested_arguments") or {})
    if status == "EXCEEDS_LIMIT":
        code, message = "LIMIT_EXCEEDED_ON_FINER_MESH", "The design breaks its limit"
        advice = "Do not report this design as meeting the limit."
        if suggested:
            advice += f" Call it again with {_how(suggested)}."
    else:
        code, message = (
            ("STILL_CHANGES_ON_FINER_MESH", "The numbers have not settled")
            if status == "STILL_CHANGES"
            else ("NOT_CHECKED_ON_FINER_MESH", "The design was not checked")
        )
        advice = "The numbers are not verified. " + _UNHELD_ADVICE.get(
            str(check.get("stopped_by")), _UNHELD_ADVICE["solver"]
        )
    return UnsolvedOutcome(
        code,
        f"{message}: {reason}",
        advice,
        (spec.name, "discover.describe"),
        suggested or None,
    )


def unsolved_outcome(
    spec: CapabilitySpec, args: Mapping[str, Any], result: Mapping[str, Any]
) -> UnsolvedOutcome | None:
    """What to report beside ``result``, or ``None`` when it is a solution."""
    check = result.get("mesh_check")
    if isinstance(check, Mapping) and check.get("status") != "HOLDS":
        return _unheld_design(spec, check)
    report = result.get("convergence")
    if not isinstance(report, Mapping):
        if not declares_nonlinear_solve(spec):
            return None
        return UnsolvedOutcome(
            UNREPORTED_ERROR_CODE,
            f"{spec.name} did not report whether its solve converged",
            "Do not use these numbers as a solution: nothing shows that the equations "
            "were solved. This is a fault in the capability, not in the call.",
            ("discover.describe",),
        )
    if report.get("converged") is True:
        return None

    status = SolveStatus(str(report["status"]))
    stopped_by = StopCause(str(report["stopped_by"]))
    reason = str(report.get("reason") or "no reason given")
    reached = float(report.get("last_converged_load_factor") or 0.0)

    suggested: dict[str, Any] = {}
    if stopped_by is StopCause.MAX_ITER:
        suggested = _more(spec, args, (*_ITERATION_ARGUMENTS, *_STEP_ARGUMENTS))
    elif stopped_by is StopCause.DIVERGED:
        suggested = _more(spec, args, _STEP_ARGUMENTS)
    properties = _arguments(spec, args)
    state = result.get(RESUME_STATE_KEY)
    if suggested and isinstance(state, str) and _RESUME_ARGUMENT in properties:
        suggested[_RESUME_ARGUMENT] = state

    if status is SolveStatus.PARTIAL_LOAD_PATH and report.get("solver") == CRACK_PATH:
        # Its load has no end to be on the way to.
        usable = (
            f"The result is solved up to {reached:.3g} times the stated load and says "
            "nothing about more."
        )
    elif status is SolveStatus.PARTIAL_LOAD_PATH:
        usable = (
            f"The result is solved up to {reached:.1%} of the load path and says nothing "
            "about the rest."
        )
    else:
        usable = "The numbers are not a solution."
    if suggested:
        advice = f"Call it again with {_how(suggested)}."
        if _RESUME_ARGUMENT in suggested:
            advice += " It goes on from the last solved step."
    elif stopped_by is StopCause.LOAD_LIMITED:
        advice = (
            "More iterations will not help: apply less load, or change the supports or "
            "the shape."
        )
    elif stopped_by is StopCause.TIME_LIMIT:
        advice = _faster(spec, args)
    elif stopped_by is StopCause.REFUSED:
        advice = "Nothing was solved: correct what the reason names and call it again."
    else:
        advice = _general_advice(spec, args)
    return UnsolvedOutcome(
        str(report["error_code"]),
        f"The solve did not converge: {reason}",
        f"{usable} {advice}",
        _next_actions(spec),
        suggested or None,
    )


def unsolved_refusal(exc: SolveNotConvergedError) -> tuple[str, tuple[str, ...]]:
    """Hint and next steps where the capability can not go on without the solve."""
    reached = 0.0 if exc.report is None else exc.report.last_converged_load_factor
    got = f" (it was solved up to {reached:.1%} of the load)" if reached > 0.0 else ""
    return (
        f"A solve this call depends on did not converge{got}, so there is no result. "
        "Lower the load or the depth, apply it in more steps if the capability takes "
        "load_steps, or use a finer mesh.",
        ("discover.describe", "discover.capabilities"),
    )


def is_solved_run(entry: Mapping[str, Any]) -> bool:
    """A ledger entry of a real call that gave a usable result.

    A nonlinear solve that did not converge is kept with ``ok`` true and an
    ``error_code``; it must not stand as evidence of anything.
    """
    return bool(entry.get("ok")) and not (
        entry.get("dry_run") or entry.get("error_code")
    )


__all__ = (
    "NONLINEAR_SOLVE_OUTPUT",
    "RESUME_STATE_KEY",
    "UnsolvedOutcome",
    "declares_nonlinear_solve",
    "is_solved_run",
    "unsolved_outcome",
    "unsolved_refusal",
)
