"""Which solver a project's verification claims are stated against."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final

from piginot.harness.contracts import CapabilityDomain, CapabilitySpec, CostClass
from piginot.harness.registry import CapabilityRegistry
from piginot.harness.session import HarnessContext

#: Session key holding the project's chosen reference solver identifier.
REFERENCE_SOLVER_KEY: Final = "reference_solver"

_SCOPE: Final = (
    "Claims earned against a reference solver are numerical agreement with that "
    "solver's finite-element solution on unseen designs, never experimental validation."
)


def selected_reference_solver_id(ctx: HarnessContext) -> str:
    """The project's reference solver identifier (the in-house solver until one is chosen)."""
    from piginot.reference_solvers import IN_HOUSE_SOLVER_ID

    chosen = ctx.state_kv.get(REFERENCE_SOLVER_KEY)
    return str(chosen) if isinstance(chosen, str) and chosen else IN_HOUSE_SOLVER_ID


def resolve_for_call(ctx: HarnessContext, args: Mapping[str, Any]) -> Any:
    """Resolve the reference solver for one call and note it in the ledger.

    An explicit ``reference_solver`` argument wins; otherwise the project's choice
    applies. The resolved identifier is recorded on the ledger entry either way, so
    the audit trail names the solver even when the caller did not.
    """
    from piginot.reference_solvers import resolve_reference_solver

    raw = args.get(REFERENCE_SOLVER_KEY)
    solver_id = (
        str(raw) if isinstance(raw, str) and raw else selected_reference_solver_id(ctx)
    )
    resolved = resolve_reference_solver(solver_id)
    ctx.record_resolved_argument(REFERENCE_SOLVER_KEY, resolved.solver_id)
    return resolved


def register_capabilities(reg: CapabilityRegistry) -> None:
    from piginot.reference_solvers import REFERENCE_SOLVER_IDS

    def _list(ctx: HarnessContext, _args: Mapping[str, Any]) -> Mapping[str, Any]:
        from piginot.reference_solvers import (
            IN_HOUSE_SOLVER_ID,
            detect_reference_solvers,
        )

        return {
            "selected": selected_reference_solver_id(ctx),
            "default": IN_HOUSE_SOLVER_ID,
            "solvers": list(detect_reference_solvers()),
            "scope": _SCOPE,
        }

    reg.register(
        CapabilitySpec(
            name="validate.list_reference_solvers",
            domain=CapabilityDomain.INGEST_VALIDATE,
            summary="List the solvers a claim can be checked against and which are ready here.",
            description=(
                "Reports every reference solver (the built-in FEM, CalculiX, Abaqus, "
                "DOLFINx, Ansys), whether it is installed and usable on this machine, "
                "its version, and, when it is not, why and what to do. Also reports the "
                "project's current choice."
            ),
            input_schema={
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("validate", "reference", "solver", "calculix", "abaqus", "dolfinx"),
        ),
        _list,
    )

    def _select(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        from piginot.reference_solvers import (
            IN_HOUSE_SOLVER_ID,
            resolve_reference_solver,
        )

        previous = selected_reference_solver_id(ctx)
        # Resolving proves the solver can run now; an unusable one is refused with the
        # reason and the project's choice stays as it was.
        resolved = resolve_reference_solver(str(args["solver"]))
        ctx.state_kv[REFERENCE_SOLVER_KEY] = resolved.solver_id
        ctx.record_resolved_argument(REFERENCE_SOLVER_KEY, resolved.solver_id)
        return {
            "selected": resolved.solver_id,
            "previous": previous,
            "solver": resolved.document(),
            "applies_to": [
                "surrogate.qualify_parametric_3d",
                "surrogate.check_discretization_3d",
                "surrogate.red_team_3d",
                "surrogate.predict_parametric_3d (exact mode)",
            ],
            "earlier_claims": (
                "Qualifications earned before this keep naming the solver they were "
                "checked against. Qualify again to earn the claim against "
                f"{resolved.label}."
                if resolved.solver_id != previous
                else "No change."
            ),
            "scope": _SCOPE,
            "default": IN_HOUSE_SOLVER_ID,
        }

    reg.register(
        CapabilitySpec(
            name="validate.select_reference_solver",
            domain=CapabilityDomain.INGEST_VALIDATE,
            summary="Choose the solver this project's accuracy claims are stated against.",
            description=(
                "Sets the reference solver used by qualification and exact predictions "
                "unless a call names another. The choice is refused, and the previous "
                "one kept, when the solver is not installed or has no adapter that can "
                "be trusted. Every result and receipt records the solver it used."
            ),
            input_schema={
                "type": "object",
                "required": ["solver"],
                "properties": {
                    "solver": {"type": "string", "enum": list(REFERENCE_SOLVER_IDS)}
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("validate", "reference", "solver", "claim"),
        ),
        _select,
    )


__all__ = (
    "REFERENCE_SOLVER_KEY",
    "register_capabilities",
    "resolve_for_call",
    "selected_reference_solver_id",
)
