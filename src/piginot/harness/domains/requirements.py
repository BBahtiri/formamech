"""Requirement contracts for a 3D part: state the windows, evaluate them, close the task.

``cad.set_requirement_contract_3d`` writes what the part must achieve beside its design
brief, ``certify.evaluate_contract_3d`` judges every window against the saved part
check, and ``certify.close_contract_3d`` closes the task only when the receipts prove
every window. The Workbench, the command line and an MCP agent use the same three.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from piginot.certify.part_histories import SOLVED_IN
from piginot.certify.requirement_contract import (
    CLOSURE_FILENAME,
    CONTRACT_FILENAME,
    QOIS,
    ContractError,
    Evidence,
    Requirement,
    RequirementContract,
    closure_document,
    evaluate_contract,
    load_case_digest,
    number_requirement_ids,
    qoi_catalog,
)
from piginot.contracts.canonical import canonical_json_bytes
from piginot.harness.artifacts import ArtifactKind
from piginot.harness.contracts import CapabilityDomain, CapabilitySpec, CostClass
from piginot.harness.domains.part_brief import _workspace
from piginot.harness.registry import CapabilityRegistry
from piginot.harness.session import HarnessContext

_REQUIREMENT_ITEM: dict[str, Any] = {
    "type": "object",
    "required": ["qoi"],
    "properties": {
        "id": {"type": "string", "pattern": "^[a-z0-9][a-z0-9_-]{0,47}$"},
        "qoi": {
            "type": "string",
            "enum": sorted(QOIS),
            # The Workbench reads labels, units and allowed evidence from here.
            "x-qois": {key: spec.document() for key, spec in QOIS.items()},
        },
        "min": {"type": "number"},
        "max": {"type": "number"},
        "evidence": {
            "type": "string",
            "enum": [e.value for e in Evidence],
            "default": Evidence.FEM_HELD_OUT.value,
        },
        "note": {"type": "string", "maxLength": 500},
    },
    "additionalProperties": False,
}


def contract_path(ws_root: Path) -> Path:
    return ws_root / CONTRACT_FILENAME


def load_contract(ws_root: Path) -> RequirementContract | None:
    """The workspace's contract, or ``None``; a contract edited by hand is refused."""
    path = contract_path(ws_root)
    if not path.is_file():
        return None
    return RequirementContract.from_document(
        json.loads(path.read_text(encoding="utf-8"))
    )


def _current_brief(ws: Any) -> dict[str, Any] | None:
    from piginot.ui.workbench_3d.brief_3d import load_design_brief

    loaded = load_design_brief(ws)
    return None if loaded is None else loaded[1]


def _report(
    ws: Any, ctx: HarnessContext, raw: object
) -> tuple[dict[str, Any] | None, str]:
    path = (
        ctx.resolve_path(str(raw))
        if isinstance(raw, str) and raw.strip()
        else ws.root / "certification_3d" / "part_check.json"
    )
    rel = (
        ctx.relative_path(path)
        if path.exists()
        else str(raw or "certification_3d/part_check.json")
    )
    if not path.is_file():
        return None, rel
    return _read_document(path), rel


def _read_document(path: Path) -> dict[str, Any]:
    """A saved result. One that cannot be read is reported as such, not as missing."""
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        doc = None
    return doc if isinstance(doc, dict) else {"schema": "unreadable"}


def evaluate_workspace(
    ctx: HarnessContext, ws: Any, report_path: object = None
) -> tuple[RequirementContract, dict[str, Any]] | None:
    """Evaluate the workspace's contract, or ``None`` when it has none."""
    contract = load_contract(ws.root)
    if contract is None:
        return None
    return contract, evaluate_against(
        ctx, ws, contract, _current_brief(ws), report_path
    )


def evaluate_against(
    ctx: HarnessContext,
    ws: Any,
    contract: RequirementContract,
    brief: dict[str, Any] | None,
    report_path: object = None,
) -> dict[str, Any]:
    """Judge ``contract`` against the brief, part check and solves of a workspace."""
    report, rel = _report(ws, ctx, report_path)
    # Only the solves that this contract asks about are read, and noted as read.
    asked = {r.qoi for r in contract.requirements}
    results = {}
    for name in sorted({s.result for qoi, s in SOLVED_IN.items() if qoi in asked}):
        path = ws.results_dir / f"{name}.json"
        if path.is_file():
            ctx.record_input(path, ArtifactKind(name))
            results[name] = _read_document(path)
    return evaluate_contract(
        contract, brief_doc=brief, report=report, report_path=rel, results=results
    )


def contract_summary(evaluation: Mapping[str, Any]) -> dict[str, Any]:
    """The short form a part check returns, so an agent sees the contract after a check."""
    return {
        "status": evaluation["status"],
        "counts": evaluation["counts"],
        "blocking_reason": evaluation["blocking_reason"],
        "requirements": [
            {k: r[k] for k in ("id", "status", "reason", "next_step")}
            for r in evaluation["requirements"]
        ],
        "next": "certify.close_contract_3d"
        if evaluation["status"] == "SATISFIED"
        else "certify.evaluate_contract_3d",
    }


def _register(reg: CapabilityRegistry) -> None:
    def _set(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        ws = _workspace(ctx, args)
        brief = _current_brief(ws)
        if brief is None:
            raise FileNotFoundError(
                "no design brief for the current part; call cad.set_design_brief_3d "
                "first, because a contract is written for a load case"
            )
        raw = args.get("requirements")
        if not isinstance(raw, list) or not raw:
            raise ContractError("requirements must list at least one window")
        if not all(isinstance(r, Mapping) for r in raw):
            raise ContractError("each requirement must be an object")
        reqs = tuple(Requirement.from_document(r) for r in number_requirement_ids(raw))
        if "load_cycles" not in brief and any(
            r.qoi == "cycles_until_crack" for r in reqs
        ):
            raise ContractError(
                "the brief does not say how often the load comes, so no check can count "
                "load cycles until a crack starts; call cad.set_design_brief_3d with "
                "load_cycles first"
            )
        replace = bool(args.get("replace", False))
        reason = str(args.get("change_reason", "")).strip()
        try:
            previous = load_contract(ws.root)
        except ContractError as exc:
            # A file edited by hand is not silently overwritten either: replacing it takes
            # the same explicit step and reason, which the ledger records with the call.
            if not replace or not reason:
                raise ContractError(
                    f"{exc} Pass replace=true and a change_reason to write a new contract."
                ) from exc
            previous = None
        candidate = RequirementContract(
            requirements=reqs,
            load_case_sha256=load_case_digest(brief),
            title=str(args.get("title", "")),
            statement=str(args.get("statement", "")),
        )
        if previous is not None:
            same = (
                previous.document()["requirements"]
                == candidate.document()["requirements"]
                and previous.load_case_sha256 == candidate.load_case_sha256
                and previous.title == candidate.title
            )
            if same:
                candidate = previous
            else:
                if not replace or not reason:
                    raise ContractError(
                        "this workspace already has a requirement contract (revision "
                        f"{previous.revision}). Replacing it needs replace=true and a "
                        "change_reason, and only the person may loosen a window; the "
                        "replacement is recorded with the contract it supersedes"
                    )
                candidate = RequirementContract(
                    requirements=reqs,
                    load_case_sha256=candidate.load_case_sha256,
                    title=candidate.title,
                    statement=candidate.statement,
                    revision=previous.revision + 1,
                    supersedes=previous.contract_sha256,
                    change_reason=reason,
                )
        path = contract_path(ws.root)
        path.write_bytes(canonical_json_bytes(candidate.signed_document()) + b"\n")
        rel_ws = ctx.relative_path(ws.root)
        ctx.state_kv["last_3d_workspace"] = rel_ws
        ctx.state_kv["open_contract"] = {
            "workspace": rel_ws,
            "contract_sha256": candidate.contract_sha256,
        }
        ctx.record_artifact(path)
        ctx.set_receipt(candidate.contract_sha256)
        evaluation = evaluate_against(ctx, ws, candidate, brief)
        return {
            "workspace_dir": rel_ws,
            "contract": candidate.signed_document(),
            "contract_path": ctx.relative_path(path),
            "evaluation": evaluation,
            "note": (
                "The contract is open. certify.check_part_3d produces the evidence, "
                "certify.evaluate_contract_3d shows what is still missing, and "
                "certify.close_contract_3d closes the task once every window is proven."
            ),
        }

    reg.register(
        CapabilitySpec(
            name="cad.set_requirement_contract_3d",
            domain=CapabilityDomain.CAD,
            summary="State what the 3D part must achieve: windows on stiffness, displacement, stress, safety factor, mass, fatigue life or breaking load, and the evidence each needs.",
            description=(
                "Writes requirement_contract_3d.json beside the design brief. Each "
                "requirement is a window (min, max or both) on one quantity: "
                "stiffness_n_per_mm, max_displacement_mm, peak_von_mises_mpa, "
                "safety_factor, mass_g, cycles_until_crack (load cycles until a crack "
                "starts, from the part check; the brief needs load_cycles), "
                "cycles_to_break (from multiphysics.solve_fatigue_life_3d) or "
                "breaking_load_factor (times the load of the brief, from "
                "multiphysics.solve_phase_field_fracture_3d), with the evidence that must prove it: FEM "
                "(exact solve under the briefed load), FEM_HELD_OUT (also the load "
                "turned up and turned) or CERTIFIED_BOUND (the whole Tier 1.25 interval, "
                "stiffness only). The contract is bound to the brief's load case, not to "
                "the shape, so the part can be redesigned against it. Replacing a "
                "contract needs replace=true and a change_reason and is recorded. "
                "Experimental validation cannot be requested here."
            ),
            input_schema={
                "type": "object",
                "required": ["requirements"],
                "properties": {
                    "workspace_dir": {"type": "string"},
                    "title": {"type": "string", "maxLength": 200},
                    "statement": {
                        "type": "string",
                        "maxLength": 4000,
                        "description": "The person's own words, kept with the contract.",
                    },
                    "requirements": {
                        "type": "array",
                        "items": _REQUIREMENT_ITEM,
                        "minItems": 1,
                        "maxItems": 24,
                    },
                    "replace": {"type": "boolean", "default": False},
                    "change_reason": {"type": "string", "maxLength": 500},
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("cad", "3d", "brief", "contract", "requirements"),
            epistemic_scope=(
                "A statement of what the part must achieve, not a result. Nothing is "
                "proven until certify.close_contract_3d accepts the receipts."
            ),
        ),
        _set,
    )

    def _evaluate(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        ws = _workspace(ctx, args)
        found = evaluate_workspace(ctx, ws, args.get("report_path"))
        if found is None:
            raise FileNotFoundError(
                "no requirement contract in this workspace; call "
                "cad.set_requirement_contract_3d first"
            )
        contract, evaluation = found
        ctx.state_kv["last_3d_workspace"] = ctx.relative_path(ws.root)
        ctx.set_receipt(str(evaluation["evaluation_sha256"]))
        closure = ws.root / "certification_3d" / CLOSURE_FILENAME
        closed: dict[str, Any] | None = None
        if closure.is_file():
            try:
                doc = json.loads(closure.read_text(encoding="utf-8"))
                closed = {
                    "closure_path": ctx.relative_path(closure),
                    "closure_sha256": doc.get("closure_sha256"),
                    "current": (doc.get("contract") or {}).get("contract_sha256")
                    == contract.contract_sha256
                    and doc.get("part_check_receipt_sha256")
                    == evaluation["evidence"]["part_check_receipt_sha256"]
                    and doc.get("result_receipts")
                    == evaluation["evidence"].get("result_receipts"),
                }
            except ValueError:
                closed = None
        return {
            "workspace_dir": ctx.relative_path(ws.root),
            "contract": contract.signed_document(),
            "evaluation": evaluation,
            "closure": closed,
            "qois": qoi_catalog(),
        }

    reg.register(
        CapabilitySpec(
            name="certify.evaluate_contract_3d",
            domain=CapabilityDomain.GOVERNANCE,
            summary="Judge every window of the requirement contract against the saved part check: met, violated, unproven or missing, and the next step.",
            description=(
                "Reads the contract, the current brief, the saved part check and, where a "
                "window needs them, the saved fatigue life and breaking load, "
                "recomputes their receipts, and returns per requirement MET, "
                "VIOLATED, UNPROVEN (a certified interval straddles a limit, or the "
                "evidence asked for does not exist on this mesh) or MISSING (no check, "
                "a stale check, or held-out loads not run), with the reason and the "
                "capability to call next. Solves nothing."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "workspace_dir": {"type": "string"},
                    "report_path": {
                        "type": "string",
                        "description": "Defaults to certification_3d/part_check.json in the workspace.",
                    },
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("certify", "3d", "contract", "requirements", "receipts"),
            epistemic_scope=(
                "A pure function of the contract, the brief and the part-check receipt. "
                "Numerical evidence only; never experimental validation."
            ),
        ),
        _evaluate,
    )

    def _close(ctx: HarnessContext, args: Mapping[str, Any]) -> Mapping[str, Any]:
        ws = _workspace(ctx, args)
        found = evaluate_workspace(ctx, ws, args.get("report_path"))
        if found is None:
            raise FileNotFoundError(
                "no requirement contract in this workspace; call "
                "cad.set_requirement_contract_3d first"
            )
        contract, evaluation = found
        doc = closure_document(contract, evaluation)  # refuses unless SATISFIED
        out = ws.root / "certification_3d"
        out.mkdir(parents=True, exist_ok=True)
        path = out / CLOSURE_FILENAME
        path.write_bytes(canonical_json_bytes(doc) + b"\n")
        ctx.record_artifact(path)
        ctx.set_receipt(str(doc["closure_sha256"]))
        rel_ws = ctx.relative_path(ws.root)
        open_contract = ctx.state_kv.get("open_contract")
        if (
            isinstance(open_contract, Mapping)
            and open_contract.get("workspace") == rel_ws
        ):
            ctx.state_kv.pop("open_contract", None)
        closed = list(ctx.state_kv.get("closed_contracts", []))
        closed.append({"workspace": rel_ws, "closure_sha256": doc["closure_sha256"]})
        ctx.state_kv["closed_contracts"] = closed
        return {
            "workspace_dir": rel_ws,
            "closure": doc,
            "closure_path": ctx.relative_path(path),
            "note": (
                "Closed on numerical evidence. The closure names the contract, the "
                "part-check receipt and the brief it rests on; a later change to any of "
                "them makes it an earlier record, not a current one."
            ),
        }

    reg.register(
        CapabilitySpec(
            name="certify.close_contract_3d",
            domain=CapabilityDomain.GOVERNANCE,
            summary="Close the task: refuses with CONTRACT_NOT_SATISFIED unless the receipts prove every window of the requirement contract.",
            description=(
                "Evaluates the contract as certify.evaluate_contract_3d does. When every "
                "requirement is MET under the load case the contract was written for, "
                "writes certification_3d/contract_closure.json, a hashed record of the "
                "contract, the part-check receipt and the result of every window, and "
                "marks the session's contract closed. Otherwise it refuses with "
                "CONTRACT_NOT_SATISFIED, naming what is missing and what to run next."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "workspace_dir": {"type": "string"},
                    "report_path": {"type": "string"},
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            idempotent=False,
            tags=("certify", "3d", "contract", "requirements", "close"),
            epistemic_scope=(
                "Closes on numerical evidence of the discrete FEM model only. Not an "
                "experimental validation and not a regulatory certificate."
            ),
        ),
        _close,
    )


def register_capabilities(reg: CapabilityRegistry) -> None:
    """Register the requirement-contract capabilities into ``reg``."""
    _register(reg)


__all__ = (
    "contract_summary",
    "evaluate_against",
    "evaluate_workspace",
    "load_contract",
    "register_capabilities",
)
