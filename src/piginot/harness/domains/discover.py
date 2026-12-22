"""Progressive discovery, workspace inspection, and FSM harness capabilities."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from piginot.contracts.state_machine import registered_state_machines
from piginot.harness.contracts import CapabilityDomain, CapabilitySpec, CostClass
from piginot.harness.registry import CapabilityRegistry
from piginot.harness.session import HarnessContext


def _register_discover_capabilities(reg: CapabilityRegistry) -> None:
    def _list_caps(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        items = ctx.registry.list_capabilities(
            domain=args.get("domain"),
            cost_class=args.get("cost_class"),
            search=args.get("search"),
        )
        return {
            "count": len(items),
            "domains": ctx.registry.domains_summary(),
            "capabilities": items,
        }

    reg.register(
        CapabilitySpec(
            name="discover.capabilities",
            domain=CapabilityDomain.DISCOVER,
            summary="List registered FormaMech capabilities filtered by domain, cost class, or keyword.",
            description=(
                "Progressive discovery entrypoint returning compact capability descriptors "
                "across all engineering domains without bloating agent context."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "domain": {
                        "type": "string",
                        "enum": [d.value for d in CapabilityDomain],
                    },
                    "cost_class": {
                        "type": "string",
                        "enum": [c.value for c in CostClass],
                    },
                    "search": {"type": "string"},
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("discovery", "schema"),
        ),
        _list_caps,
    )

    def _describe_cap(
        ctx: HarnessContext, args: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        return ctx.registry.describe(str(args["name"]))

    reg.register(
        CapabilitySpec(
            name="discover.describe",
            domain=CapabilityDomain.DISCOVER,
            summary="Return full JSON Schema and epistemic metadata for one capability.",
            description="Inspect exact parameter schemas, defaults, cost class, and preconditions.",
            input_schema={
                "type": "object",
                "required": ["name"],
                "properties": {"name": {"type": "string"}},
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("discovery", "schema"),
        ),
        _describe_cap,
    )

    def _list_machines(
        _ctx: HarnessContext, _args: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        all_specs = [spec.describe() for spec in registered_state_machines().values()]
        return {
            "count": len(all_specs),
            "machines": all_specs,
        }

    reg.register(
        CapabilitySpec(
            name="discover.state_machines",
            domain=CapabilityDomain.DISCOVER,
            summary="Inspect all registered FormaMech explicit finite state machines.",
            description="Returns formal transition tables and terminal states for every lifecycle.",
            input_schema={
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("fsm", "governance"),
        ),
        _list_machines,
    )

    def _workspace_tree(
        ctx: HarnessContext, args: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        sub = ctx.resolve_path(str(args.get("subdir", ".")))
        max_entries = int(args.get("max_entries", 120))
        files: list[dict[str, Any]] = []
        if sub.is_dir():
            for path in sorted(sub.rglob("*")):
                if len(files) >= max_entries:
                    break
                if ".git" in path.parts or "__pycache__" in path.parts:
                    continue
                if path.is_file():
                    files.append(
                        {
                            "path": ctx.relative_path(path),
                            "bytes": path.stat().st_size,
                        }
                    )
        return {
            "workspace_root": str(ctx.workspace_root),
            "file_count": len(files),
            "files": files,
        }

    reg.register(
        CapabilitySpec(
            name="discover.workspace_tree",
            domain=CapabilityDomain.DISCOVER,
            summary="List files inside the sandboxed agent workspace.",
            description="Returns relative paths and file sizes strictly inside workspace_root.",
            input_schema={
                "type": "object",
                "properties": {
                    "subdir": {"type": "string", "default": "."},
                    "max_entries": {"type": "integer", "minimum": 1, "maximum": 500},
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("workspace", "files"),
        ),
        _workspace_tree,
    )

    def _list_backends(
        _ctx: HarnessContext, _args: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        from piginot.cad.connectors import CadConnectorRegistry
        from piginot.fem.external_solvers import list_external_oracles
        from piginot.fem.linear_solvers import LinearSolverMethod, is_pyamg_available
        from piginot.fem.registry import available_backends

        return {
            "fem_backends": list(available_backends()),
            "external_oracles": list(list_external_oracles()),
            "cad_connectors": CadConnectorRegistry().list_connectors(),
            "linear_solvers": [m.value for m in LinearSolverMethod],
            "pyamg_available": is_pyamg_available(),
        }

    reg.register(
        CapabilitySpec(
            name="discover.backends",
            domain=CapabilityDomain.DISCOVER,
            summary="List installed 2D/3D FEM backends and sparse iterative linear solvers.",
            description="Reports discoverable entry-point FEM solvers and optional accelerator availability.",
            input_schema={
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("fem", "solvers"),
        ),
        _list_backends,
    )

    def _check_plan(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        report = ctx.harness.check_plan(list(args["steps"]))
        for rel in files_looked_into(report):
            ctx.record_input(rel)
        return report

    from piginot.harness.plan import MAX_PLAN_STEPS, files_looked_into

    reg.register(
        CapabilitySpec(
            name="discover.check_plan",
            domain=CapabilityDomain.DISCOVER,
            summary="Check a plan of several capability calls before running any: inputs, arguments, FEM budget.",
            description=(
                "Walks the steps in order and reports, for each, whether its arguments pass "
                "the schema, whether every input it reads (meshed part, design brief, "
                "requirement contract, part check, sensor readings, bushing twin, surrogate "
                "bundle and so on) is present in the project, made by an earlier step, "
                "stale (made for another geometry) or missing, with the capabilities that "
                "make it, and the FEM solves spent up to that step against the budget left. "
                "Verdict READY, BLOCKED or UNCHECKED (a step's capability declares no inputs "
                "and outputs). Solves nothing: call it before a chain such as set brief, "
                "check part, close contract to find what would fail before paying for it."
            ),
            input_schema={
                "type": "object",
                "required": ["steps"],
                "properties": {
                    "steps": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": MAX_PLAN_STEPS,
                        "items": {
                            "type": "object",
                            "required": ["capability"],
                            "properties": {
                                "capability": {"type": "string"},
                                "arguments": {"type": "object"},
                            },
                            "additionalProperties": False,
                        },
                        "description": "Capability calls in the order they will run.",
                    }
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("discovery", "plan", "preflight"),
            epistemic_scope=(
                "A check of inputs, arguments and budget only. A READY plan can still be "
                "refused at run time for what only a run finds, such as a mesh the "
                "circuit breaker rejects or a solve that does not converge."
            ),
        ),
        _check_plan,
    )


def register_capabilities(reg: CapabilityRegistry) -> None:
    """Register all discover capabilities into ``reg``."""
    _register_discover_capabilities(reg)


__all__ = ("register_capabilities",)
