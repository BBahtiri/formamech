"""Pool-level decision contract, challenger selection, and benchmark harness capabilities.

Exposes three capabilities under :attr:`~piginot.harness.contracts.CapabilityDomain.OPTIMIZE`:

- ``design.set_decision_contract_3d`` — freeze a hashed ``decision_contract_3d.json``
  bound to the workspace load case (non-blocking for ``harness.complete()``).
- ``design.select_candidate_3d`` — run the sequential multi-fidelity challenger
  engine with strict dual provenance (``workspace_receipts`` vs ``external_table``)
  and atomic signed report persistence.
- ``design.benchmark_selection_policies`` — run the exact Study 5 replay and/or
  calibrated matched-wall-time multi-fidelity policy benchmark.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

from piginot.active.decision_engine import (
    ChallengerConfig,
    SelectionPolicy,
    TableScreeningOracle,
    TableVerificationOracle,
    run_decision_engine,
)
from piginot.benchmarks.decision_quality import (
    format_decision_benchmark_markdown,
    generate_calibrated_mf_pools,
    replay_study5_deepjeb,
    run_decision_quality_benchmark,
)
from piginot.certify.decision_contract import (
    DECISION_BENCHMARK_RELPATH,
    DECISION_CONTRACT_FILENAME,
    DECISION_QOIS,
    DECISION_REPORT_RELPATH,
    CandidateSpec,
    DecisionBudget,
    DecisionContract,
    DecisionContractError,
    DecisionObjective,
    DecisionRequirement,
    EvidenceSource,
    FidelityEstimate,
    FidelityTier,
    HighFidelityResult,
    ObjectiveSense,
    QoiInterval,
    number_decision_requirement_ids,
)
from piginot.certify.load_cycles import MOST_COUNTED
from piginot.certify.part_histories import NoAnswer, history_receipt, solved_value
from piginot.certify.requirement_contract import (
    load_case_digest,
    scenario_values,
    verify_part_check_receipt,
)
from piginot.harness.artifacts import ArtifactKind
from piginot.harness.contracts import CapabilityDomain, CapabilitySpec, CostClass
from piginot.harness.domains.part_brief import _workspace
from piginot.harness.registry import CapabilityRegistry
from piginot.harness.session import HarnessContext
from piginot.ui.workbench_3d.brief_3d import BRIEF_FILENAME, BriefError, DesignBrief3D

_PART_CHECK_SCHEMA: Final = "formamech.part-check-3d-v1"
_JUDGEMENTS_RELPATH: Final = Path("results_3d") / "design_judgements.json"
_PART_CHECK_QOIS: Final[tuple[str, ...]] = (
    "safety_factor",
    "peak_von_mises_mpa",
    "max_displacement_mm",
    "stiffness_n_per_mm",
    "cycles_until_crack",
)
_SELECTABLE_POLICIES: Final[tuple[str, ...]] = (
    SelectionPolicy.CHALLENGER_DISAGREEMENT.value,
    SelectionPolicy.TOP_K_MODEL.value,
    SelectionPolicy.TOP_K_MID_FIDELITY.value,
    SelectionPolicy.UCB_CONFORMAL.value,
    SelectionPolicy.RANDOM.value,
)
_DECISION_OBJECTIVES: Final[tuple[str, ...]] = (
    DecisionObjective.FIND_BEST.value,
    DecisionObjective.FIND_ANY_ABOVE_THRESHOLD.value,
    DecisionObjective.LIGHTEST_FEASIBLE.value,
)
_DEFAULT_WALL_BUDGETS_S: Final[tuple[float, ...]] = (520.0, 840.0)

_CANDIDATE_SCHEMA: Final[dict[str, Any]] = {
    "type": "object",
    "required": ["candidate_id"],
    "properties": {
        "candidate_id": {"type": "string"},
        "mass_g": {"type": "number", "exclusiveMinimum": 0.0},
        "volume_cm3": {"type": "number", "exclusiveMinimum": 0.0},
        "artifact_path": {"type": "string"},
        "metadata": {"type": "object"},
    },
    "additionalProperties": False,
}

_REQUIREMENT_SCHEMA: Final[dict[str, Any]] = {
    "type": "object",
    "required": ["qoi"],
    "properties": {
        "id": {"type": "string", "pattern": "^[a-z0-9][a-z0-9_-]{0,47}$"},
        "qoi": {"type": "string", "enum": sorted(DECISION_QOIS)},
        "min": {"type": "number"},
        "max": {"type": "number"},
        "note": {"type": "string", "maxLength": 500},
    },
    "additionalProperties": False,
}


def _write_json_atomic(path: Path, doc: Mapping[str, Any]) -> None:
    """Write ``doc`` as canonical UTF-8 JSON atomically via ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (
        json.dumps(doc, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _read_json_object(path: Path, label: str) -> dict[str, Any]:
    """Read and parse a JSON object from ``path``, failing closed."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DecisionContractError(f"{label} cannot be read as JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise DecisionContractError(f"{label} must be a JSON object")
    return raw


def _read_brief_doc(
    ws_root: Path,
    *,
    ctx: HarnessContext | None = None,
    record: bool = False,
) -> dict[str, Any] | None:
    """Read ``design_brief_3d.json`` directly without touching ``preview_3d.json``.

    Calling ``load_design_brief(ws)`` would also read ``geometry_3d/preview_3d.json``
    (which is not declared on decision capabilities and would silently return ``None``
    in lightweight verification workspaces without a mesh preview).
    """
    brief_path = ws_root / BRIEF_FILENAME
    if not brief_path.is_file():
        return None
    if record and ctx is not None:
        ctx.record_input(brief_path, ArtifactKind.DESIGN_BRIEF)
    return _read_json_object(brief_path, BRIEF_FILENAME)


def _finite_number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    num = float(value)
    return num if math.isfinite(num) else None


def _vector_norm_3(vec: object) -> float | None:
    if not isinstance(vec, Sequence) or isinstance(vec, (str, bytes)) or len(vec) != 3:
        return None
    comps: list[float] = []
    for item in vec:
        num = _finite_number(item)
        if num is None:
            return None
        comps.append(num)
    norm = math.sqrt(comps[0] * comps[0] + comps[1] * comps[1] + comps[2] * comps[2])
    return norm if norm > 0.0 else None


def _brief_resultant_force_n(brief_doc: Mapping[str, Any] | None) -> float | None:
    if brief_doc is None:
        return None
    raw_faces = brief_doc.get("faces")
    if not isinstance(raw_faces, Sequence) or isinstance(raw_faces, (str, bytes)):
        return None
    fx = fy = fz = 0.0
    saw_force = False
    for face in raw_faces:
        if not isinstance(face, Mapping) or face.get("role") != "loaded":
            continue
        raw_force = face.get("force_n")
        if raw_force is None:
            continue
        if (
            not isinstance(raw_force, Sequence)
            or isinstance(raw_force, (str, bytes))
            or len(raw_force) != 3
        ):
            continue
        cx = _finite_number(raw_force[0])
        cy = _finite_number(raw_force[1])
        cz = _finite_number(raw_force[2])
        if cx is None or cy is None or cz is None:
            continue
        fx += cx
        fy += cy
        fz += cz
        saw_force = True
    if not saw_force:
        return None
    norm = math.sqrt(fx * fx + fy * fy + fz * fz)
    return norm if norm > 0.0 else None


def _verify_history_receipt_or_raise(doc: Mapping[str, Any], filename: str) -> str:
    try:
        recorded = doc.get("receipt_sha256")
        valid = isinstance(recorded, str) and recorded == history_receipt(doc)
    except (TypeError, ValueError):
        valid = False
    if not valid:
        raise DecisionContractError(f"{filename} does not match its receipt")
    return str(doc["receipt_sha256"])


def _verify_brief_integrity(brief_doc: Mapping[str, Any], label: str) -> str:
    """Parse ``brief_doc`` and verify its ``brief_sha256`` matches its canonical content."""
    try:
        brief = DesignBrief3D.from_document(brief_doc)
    except (BriefError, TypeError, ValueError) as exc:
        raise DecisionContractError(f"{label} is invalid: {exc}") from exc
    recorded = brief_doc.get("brief_sha256")
    if not isinstance(recorded, str) or not recorded.strip():
        raise DecisionContractError(f"{label} is missing brief_sha256")
    expected = brief.brief_sha256
    if recorded != expected:
        raise DecisionContractError(f"{label} brief_sha256 does not match its contents")
    return recorded


def _receipt_targets(
    resolved: Path, target_label: str, workspace_root: Path
) -> tuple[Path, list[tuple[str, Path, ArtifactKind]]]:
    if resolved.is_dir():
        candidates = (
            (
                "part_check",
                resolved / "certification_3d" / "part_check.json",
                ArtifactKind.PART_CHECK,
            ),
            (
                "breaking_load",
                resolved / "results_3d" / "breaking_load.json",
                ArtifactKind.BREAKING_LOAD,
            ),
            (
                "fatigue_life",
                resolved / "results_3d" / "fatigue_life.json",
                ArtifactKind.FATIGUE_LIFE,
            ),
        )
        found = [
            (name, path, kind) for name, path, kind in candidates if path.is_file()
        ]
        if not found:
            raise DecisionContractError(
                f"no verification receipt files found under {target_label!r}"
            )
        return resolved, found

    if not resolved.is_file():
        raise DecisionContractError(
            f"verification path {target_label!r} does not exist"
        )
    by_name: dict[str, tuple[str, str, ArtifactKind]] = {
        "part_check.json": ("part_check", "certification_3d", ArtifactKind.PART_CHECK),
        "breaking_load.json": (
            "breaking_load",
            "results_3d",
            ArtifactKind.BREAKING_LOAD,
        ),
        "fatigue_life.json": ("fatigue_life", "results_3d", ArtifactKind.FATIGUE_LIFE),
    }
    entry = by_name.get(resolved.name)
    if entry is None:
        raise DecisionContractError(
            f"unsupported verification receipt file {resolved.name!r}; "
            "expected part_check.json, breaking_load.json, or fatigue_life.json"
        )
    kind_name, expected_parent, artifact_kind = entry
    ws_root_resolved = workspace_root.resolve()
    parent_resolved = resolved.parent.resolve()
    if (
        resolved.parent.name == expected_parent
        and parent_resolved != ws_root_resolved
        and resolved.parent.parent.resolve().is_relative_to(ws_root_resolved)
    ):
        cand_ws_root = resolved.parent.parent
    else:
        cand_ws_root = resolved.parent
    return cand_ws_root, [(kind_name, resolved, artifact_kind)]


def load_workspace_verification_receipt(
    ctx: HarnessContext,
    target: str | Path,
    *,
    candidate_id: str,
    expected_load_case_sha256: str | None = None,
) -> HighFidelityResult:
    """Load and cryptographically verify workspace receipt(s) for ``candidate_id``."""
    resolved = ctx.resolve_path(target)
    cand_ws_root, receipt_files = _receipt_targets(
        resolved, str(target), ctx.workspace_root
    )
    brief_doc = _read_brief_doc(cand_ws_root, ctx=ctx, record=True)

    if brief_doc is not None:
        _verify_brief_integrity(brief_doc, f"candidate {BRIEF_FILENAME}")

    if expected_load_case_sha256 is not None:
        if brief_doc is None:
            raise DecisionContractError(
                f"candidate {candidate_id!r} is missing {BRIEF_FILENAME} required "
                "to verify contract.load_case_sha256"
            )
        if load_case_digest(brief_doc) != expected_load_case_sha256:
            raise DecisionContractError(
                f"candidate {candidate_id!r} load case does not match "
                "contract.load_case_sha256"
            )

    qoi_values: dict[str, float] = {}
    primary_receipt_sha: str | None = None
    primary_path: Path | None = None
    wall_time = 0.0
    converged = True
    failure_reasons: list[str] = []

    for kind_name, path, artifact_kind in receipt_files:
        ctx.record_input(path, artifact_kind)
        doc = _read_json_object(path, path.name)
        wt = _finite_number(doc.get("wall_time_s"))
        if wt is not None and wt >= 0.0:
            wall_time += wt

        if kind_name == "part_check":
            if doc.get("schema") != _PART_CHECK_SCHEMA:
                raise DecisionContractError(
                    f"part_check.json has unexpected schema {doc.get('schema')!r}"
                )
            if not verify_part_check_receipt(doc):
                raise DecisionContractError(
                    "part_check.json does not match its receipt"
                )
            if brief_doc is not None:
                brief_sha = brief_doc.get("brief_sha256")
                if not isinstance(brief_sha, str) or not brief_sha.strip():
                    raise DecisionContractError(
                        f"candidate {BRIEF_FILENAME} is missing brief_sha256"
                    )
                prov = doc.get("provenance")
                part_brief_sha = (
                    prov.get("brief_sha256")
                    if isinstance(prov, Mapping)
                    else doc.get("brief_sha256")
                )
                if str(part_brief_sha or "") != brief_sha:
                    raise DecisionContractError(
                        "part_check.json provenance.brief_sha256 does not match "
                        f"candidate {BRIEF_FILENAME}"
                    )
                brief_geom_id = brief_doc.get("geometry_id")
                if isinstance(brief_geom_id, str) and brief_geom_id.strip():
                    part_info = doc.get("part")
                    part_mesh_id = (
                        part_info.get("mesh_id")
                        if isinstance(part_info, Mapping)
                        else None
                    )
                    if str(part_mesh_id or "") != brief_geom_id:
                        raise DecisionContractError(
                            "part_check.json part.mesh_id does not match "
                            f"candidate {BRIEF_FILENAME} geometry_id"
                        )
            if doc.get("verdict") == "REFUSED":
                raise DecisionContractError("part_check.json verdict is REFUSED")
            raw_scenarios = doc.get("scenarios")
            nominal_scenario: Mapping[str, Any] | None = None
            if isinstance(raw_scenarios, Sequence) and not isinstance(
                raw_scenarios, (str, bytes)
            ):
                for item in raw_scenarios:
                    if isinstance(item, Mapping) and item.get("name") == "nominal":
                        nominal_scenario = item
                        break
            if (
                nominal_scenario is None
                or nominal_scenario.get("converged") is not True
            ):
                converged = False
                failure_reasons.append(
                    "part_check.json nominal scenario is missing or did not converge"
                )
            for qoi in _PART_CHECK_QOIS:
                points = dict(scenario_values(qoi, doc))
                nominal = points.get("nominal")
                if nominal is not None:
                    if math.isfinite(nominal):
                        qoi_values[qoi] = nominal
                    elif (
                        qoi == "cycles_until_crack"
                        and math.isinf(nominal)
                        and nominal > 0.0
                    ):
                        qoi_values[qoi] = float(MOST_COUNTED)
            part_doc = doc.get("part")
            if isinstance(part_doc, Mapping):
                mass = _finite_number(part_doc.get("mass_g"))
                if mass is not None:
                    qoi_values["mass_g"] = mass
            receipt_sha = str(doc["receipt_sha256"])

        elif kind_name == "breaking_load":
            receipt_sha = _verify_history_receipt_or_raise(doc, "breaking_load.json")
            findings = doc.get("findings")
            findings_map: Mapping[str, Any] = (
                findings if isinstance(findings, Mapping) else {}
            )
            settings = doc.get("settings")
            settings_map: Mapping[str, Any] = (
                settings if isinstance(settings, Mapping) else {}
            )
            if brief_doc is not None:
                try:
                    solved = solved_value("breaking_load_factor", doc, brief_doc)
                except NoAnswer as exc:
                    raise DecisionContractError(str(exc)) from exc
                if not math.isfinite(solved.value):
                    raise DecisionContractError(
                        "breaking_load_factor from breaking_load.json must be finite"
                    )
                factor = solved.value
                qoi_values["breaking_load_factor"] = factor
                resultant_n = _brief_resultant_force_n(brief_doc)
                if resultant_n is not None:
                    qoi_values["breaking_load_n"] = factor * resultant_n
                else:
                    raw_bln = _finite_number(findings_map.get("breaking_load_n"))
                    if raw_bln is not None:
                        qoi_values["breaking_load_n"] = raw_bln
                if solved.at_least:
                    converged = False
                    failure_reasons.append(
                        "breaking_load solve ended before failure (lower bound only)"
                    )
            else:
                if settings_map.get("crack_model") == "ductile":
                    raise DecisionContractError(
                        "ductile breaking_load.json is unverified and cannot prove a decision"
                    )
                raw_factor = _finite_number(findings_map.get("highest_load_factor"))
                if raw_factor is None:
                    raise DecisionContractError(
                        "breaking_load.json lacks a finite highest_load_factor"
                    )
                qoi_values["breaking_load_factor"] = raw_factor
                raw_bln = _finite_number(findings_map.get("breaking_load_n"))
                if raw_bln is not None:
                    qoi_values["breaking_load_n"] = raw_bln
                if not bool(findings_map.get("highest_load_known", False)):
                    converged = False
                    failure_reasons.append(
                        "breaking_load solve ended before failure (lower bound only)"
                    )

        else:
            receipt_sha = _verify_history_receipt_or_raise(doc, "fatigue_life.json")
            findings = doc.get("findings")
            findings_map = findings if isinstance(findings, Mapping) else {}
            if brief_doc is not None:
                try:
                    solved = solved_value("cycles_to_break", doc, brief_doc)
                except NoAnswer as exc:
                    raise DecisionContractError(str(exc)) from exc
                if math.isfinite(solved.value):
                    qoi_values["cycles_to_break"] = solved.value
                elif (
                    math.isinf(solved.value)
                    and solved.value > 0.0
                    and bool(findings_map.get("never_breaks"))
                ):
                    qoi_values["cycles_to_break"] = float(MOST_COUNTED)
                if solved.at_least:
                    converged = False
                    failure_reasons.append(
                        "fatigue_life solve ended before failure (lower bound only)"
                    )
            else:
                settings = doc.get("settings")
                settings_map = settings if isinstance(settings, Mapping) else {}
                raw_factor = settings_map.get("load_factor", 1.0)
                factor_val = _finite_number(raw_factor)
                if factor_val is None or not math.isclose(factor_val, 1.0):
                    raise DecisionContractError(
                        f"fatigue_life.json load_factor must be 1.0, got {raw_factor!r}"
                    )
                if findings_map.get("never_breaks"):
                    qoi_values["cycles_to_break"] = float(MOST_COUNTED)
                else:
                    raw_cycles = _finite_number(findings_map.get("cycles_to_break"))
                    if raw_cycles is not None:
                        qoi_values["cycles_to_break"] = min(
                            raw_cycles, float(MOST_COUNTED)
                        )

        if primary_receipt_sha is None:
            primary_receipt_sha = receipt_sha
            primary_path = path

    if primary_receipt_sha is None or primary_path is None:
        raise DecisionContractError(
            f"no valid verification receipt found under {str(target)!r}"
        )
    if not qoi_values:
        converged = False
        failure_reasons.append("no finite QoI values extracted from receipt")

    return HighFidelityResult(
        candidate_id=candidate_id,
        qoi_values=qoi_values,
        converged=converged,
        elapsed_seconds=wall_time,
        receipt_sha256=primary_receipt_sha,
        evidence_source=EvidenceSource.WORKSPACE_RECEIPTS,
        artifact_path=ctx.relative_path(primary_path),
        failure_reason="; ".join(failure_reasons),
    )


def _load_decision_contract(ws_root: Path) -> DecisionContract | None:
    path = ws_root / DECISION_CONTRACT_FILENAME
    if not path.is_file():
        return None
    return DecisionContract.from_document(
        _read_json_object(path, DECISION_CONTRACT_FILENAME)
    )


def _parse_candidates_from_judgements(
    judgements_doc: Mapping[str, Any],
) -> tuple[CandidateSpec, ...]:
    raw_designs = judgements_doc.get("designs")
    if not isinstance(raw_designs, list) or not raw_designs:
        raise DecisionContractError("design_judgements.json has no designs list")
    specs: list[CandidateSpec] = []
    for item in raw_designs:
        if not isinstance(item, Mapping):
            raise DecisionContractError("each design judgement entry must be an object")
        name = item.get("name")
        if not isinstance(name, str) or not name.strip():
            raise DecisionContractError("design judgement entry lacks a name")
        vol = _finite_number(item.get("volume_cm3"))
        vol_pos = vol if vol is not None and vol > 0.0 else None
        raw_file = item.get("file")
        art = raw_file if isinstance(raw_file, str) and raw_file.strip() else None
        specs.append(
            CandidateSpec(candidate_id=name, volume_cm3=vol_pos, artifact_path=art)
        )
    return tuple(specs)


def _parse_candidates_arg(raw: object) -> tuple[CandidateSpec, ...]:
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)) or not raw:
        raise DecisionContractError("candidates must be a non-empty list")
    specs: list[CandidateSpec] = []
    for item in raw:
        if isinstance(item, str):
            specs.append(CandidateSpec(candidate_id=item))
        elif isinstance(item, Mapping):
            specs.append(CandidateSpec.from_document(item))
        else:
            raise DecisionContractError(
                "each candidate must be a string id or a candidate object"
            )
    return tuple(specs)


def _parse_requirements_arg(raw: object) -> tuple[DecisionRequirement, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raise DecisionContractError("requirements must be a list of objects")
    if not all(isinstance(r, Mapping) for r in raw):
        raise DecisionContractError("each requirement must be an object")
    numbered = number_decision_requirement_ids(raw)
    return tuple(DecisionRequirement.from_document(r) for r in numbered)


def _parse_unit_costs(raw: object) -> dict[FidelityTier, float]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise DecisionContractError("unit_costs_seconds must be an object")
    costs: dict[FidelityTier, float] = {}
    for key, val in raw.items():
        if not isinstance(key, str):
            raise DecisionContractError("unit_costs_seconds keys must be strings")
        try:
            tier = FidelityTier(key)
        except ValueError as exc:
            raise DecisionContractError(f"unknown FidelityTier {key!r}") from exc
        num = _finite_number(val)
        if num is None or num < 0.0:
            raise DecisionContractError(
                f"unit_costs_seconds[{key}] must be a non-negative finite number"
            )
        costs[tier] = num
    return costs


def _contracts_equal(a: DecisionContract, b: DecisionContract) -> bool:
    da = a.document()
    db = b.document()
    for ignored in ("revision", "supersedes", "change_reason"):
        da.pop(ignored, None)
        db.pop(ignored, None)
    return da == db


def _parse_model_estimates_from_judgements(
    doc: Mapping[str, Any], pool_ids: frozenset[str]
) -> dict[str, FidelityEstimate]:
    band_cov: float | None = None
    judge_doc = doc.get("judge")
    if isinstance(judge_doc, Mapping):
        band_doc = judge_doc.get("band")
        if isinstance(band_doc, Mapping):
            raw_cov = _finite_number(band_doc.get("coverage"))
            if raw_cov is not None and 0.0 < raw_cov <= 1.0:
                band_cov = raw_cov

    load_doc = doc.get("load")
    ref_n = (
        _vector_norm_3(load_doc.get("force_n"))
        if isinstance(load_doc, Mapping)
        else None
    )
    if ref_n is None:
        needed = _finite_number(doc.get("needed_load_n"))
        if needed is not None and needed > 0.0:
            ref_n = needed

    estimates: dict[str, FidelityEstimate] = {}
    raw_designs = doc.get("designs")
    if not isinstance(raw_designs, list):
        return estimates

    for entry in raw_designs:
        if not isinstance(entry, Mapping):
            continue
        cid = entry.get("name")
        if not isinstance(cid, str) or cid not in pool_ids:
            continue
        raw_doubts = entry.get("doubts")
        doubts = (
            tuple(str(d) for d in raw_doubts)
            if isinstance(raw_doubts, Sequence)
            and not isinstance(raw_doubts, (str, bytes))
            else ()
        )
        answered_by = entry.get("answered_by")
        breaks = entry.get("breaks_at_n")
        if answered_by == "model" and isinstance(breaks, Mapping):
            val = _finite_number(breaks.get("value"))
            if val is None:
                estimates[cid] = FidelityEstimate(
                    candidate_id=cid,
                    tier=FidelityTier.MODEL_SURROGATE,
                    qoi_estimates={},
                    trusted=False,
                    doubts=doubts or ("unjudged",),
                )
                continue
            low = _finite_number(breaks.get("lower"))
            high = _finite_number(breaks.get("upper"))
            qois: dict[str, QoiInterval] = {
                "breaking_load_n": QoiInterval(
                    value=val, low=low, high=high, marginal_coverage=band_cov
                )
            }
            if ref_n is not None and ref_n > 0.0:
                qois["breaking_load_factor"] = QoiInterval(
                    value=val / ref_n,
                    low=None if low is None else low / ref_n,
                    high=None if high is None else high / ref_n,
                    marginal_coverage=band_cov,
                )
            estimates[cid] = FidelityEstimate(
                candidate_id=cid,
                tier=FidelityTier.MODEL_SURROGATE,
                qoi_estimates=qois,
                trusted=True,
                doubts=doubts,
            )
        else:
            estimates[cid] = FidelityEstimate(
                candidate_id=cid,
                tier=FidelityTier.MODEL_SURROGATE,
                qoi_estimates={},
                trusted=False,
                doubts=doubts or ("unjudged",),
            )
    return estimates


def _load_estimates_arg(
    ctx: HarnessContext,
    *,
    inline: object,
    path_arg: object,
    expected_tier: FidelityTier,
    pool_ids: frozenset[str],
    label: str,
) -> dict[str, FidelityEstimate]:
    raw_items: list[Any] = []
    if path_arg is not None:
        if not isinstance(path_arg, str) or not path_arg.strip():
            raise DecisionContractError(f"{label}_path must be a non-empty string")
        est_path = ctx.resolve_path(path_arg)
        if not est_path.is_file():
            raise FileNotFoundError(f"{label}_path {path_arg!r} not found")
        ctx.record_input(est_path)
        try:
            parsed = json.loads(est_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise DecisionContractError(
                f"{label}_path cannot be read as JSON: {exc}"
            ) from exc
        if not isinstance(parsed, list):
            raise DecisionContractError(f"{label}_path must contain a JSON array")
        raw_items.extend(parsed)
    if inline is not None:
        if not isinstance(inline, Sequence) or isinstance(inline, (str, bytes)):
            raise DecisionContractError(f"{label} must be a list of estimate objects")
        raw_items.extend(inline)

    out: dict[str, FidelityEstimate] = {}
    for entry in raw_items:
        if not isinstance(entry, Mapping):
            raise DecisionContractError(f"each {label} entry must be an object")
        doc = dict(entry)
        doc.setdefault("tier", expected_tier.value)
        est = FidelityEstimate.from_document(doc)
        if est.tier is not expected_tier:
            raise DecisionContractError(
                f"{label} entry for {est.candidate_id!r} has tier {est.tier.value!r}, "
                f"expected {expected_tier.value!r}"
            )
        if est.candidate_id not in pool_ids:
            raise DecisionContractError(
                f"{label} entry references unknown candidate_id {est.candidate_id!r}"
            )
        out[est.candidate_id] = est
    return out


def _load_external_hf_results(
    ctx: HarnessContext,
    *,
    inline: object,
    path_arg: object,
    pool_ids: frozenset[str],
) -> dict[str, HighFidelityResult]:
    raw_items: list[Any] = []
    if path_arg is not None:
        if not isinstance(path_arg, str) or not path_arg.strip():
            raise DecisionContractError(
                "high_fidelity_results_path must be a non-empty string"
            )
        hf_path = ctx.resolve_path(path_arg)
        if not hf_path.is_file():
            raise FileNotFoundError(
                f"high_fidelity_results_path {path_arg!r} not found"
            )
        ctx.record_input(hf_path)
        try:
            parsed = json.loads(hf_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise DecisionContractError(
                f"high_fidelity_results_path cannot be read as JSON: {exc}"
            ) from exc
        if not isinstance(parsed, list):
            raise DecisionContractError(
                "high_fidelity_results_path must contain a JSON array"
            )
        raw_items.extend(parsed)
    if inline is not None:
        if not isinstance(inline, Sequence) or isinstance(inline, (str, bytes)):
            raise DecisionContractError(
                "high_fidelity_results must be a list of result objects"
            )
        raw_items.extend(inline)

    out: dict[str, HighFidelityResult] = {}
    for entry in raw_items:
        if not isinstance(entry, Mapping):
            raise DecisionContractError(
                "each high_fidelity_results entry must be an object"
            )
        # Anti-forgery: caller-supplied tables can NEVER claim WORKSPACE_RECEIPTS.
        clean = dict(entry)
        clean["evidence_source"] = EvidenceSource.EXTERNAL_TABLE.value
        res = HighFidelityResult.from_document(clean)
        if res.candidate_id not in pool_ids:
            raise DecisionContractError(
                f"high_fidelity_results entry references unknown candidate_id "
                f"{res.candidate_id!r}"
            )
        out[res.candidate_id] = res
    return out


def _format_study5_only_markdown(study5_doc: Mapping[str, Any]) -> str:
    lines: list[str] = [
        "# FormaMech Decision-Quality Benchmark Report (Study 5 Replay)",
        "",
        "> **Epistemic Status (ASME V&V 10):** Numerical verification only "
        "(`experimental_validation_tier = UNVALIDATED`).",
        "",
        "## Track 1 — Exact Study 5 Combinatorial Replay",
        "",
        f"- Summary file: `{study5_doc['summary_path']}` "
        f"({study5_doc['bracket_count']} brackets, "
        f"{study5_doc['within_band_count']}/{study5_doc['bracket_count']} inside marginal band)",
        f"- Solver winner: `{study5_doc['solver_winner_name']}` "
        f"({study5_doc['solver_winner_load_n']:,.1f} N, "
        f"model rank #{study5_doc['solver_winner_model_rank']})",
        f"- Model leader: `{study5_doc['model_leader_name']}` "
        f"(solver load {study5_doc['model_leader_solver_load_n']:,.1f} N)",
        f"- Per-bracket elastic predictions available: `{study5_doc['elastic_predictions_available']}`",
        f"- Replay SHA-256: `{study5_doc['replay_sha256']}`",
        f"- Disclosure: {study5_doc['note']}",
        "",
    ]
    return "\n".join(lines)


def _set_decision_contract(
    ctx: HarnessContext, args: Mapping[str, Any]
) -> Mapping[str, Any]:
    ws = _workspace(ctx, args)
    from_judgements = bool(args.get("from_judgements", False))
    raw_candidates = args.get("candidates")
    if from_judgements:
        if raw_candidates is not None:
            raise DecisionContractError(
                "pass either from_judgements=true or explicit candidates, not both"
            )
        j_path = ws.root / _JUDGEMENTS_RELPATH
        if not j_path.is_file():
            raise FileNotFoundError(
                "no design_judgements.json in this workspace; run "
                "surrogate.judge_designs_3d first"
            )
        candidates = _parse_candidates_from_judgements(
            _read_json_object(j_path, str(_JUDGEMENTS_RELPATH))
        )
    else:
        candidates = _parse_candidates_arg(raw_candidates)

    objective = DecisionObjective(str(args["objective"]))
    objective_qoi = str(args["objective_qoi"])
    raw_sense = args.get("objective_sense")
    objective_sense = None if raw_sense is None else ObjectiveSense(str(raw_sense))
    raw_screened = args.get("screened_qoi")
    screened_qoi = None if raw_screened is None else str(raw_screened)
    requirements = _parse_requirements_arg(args.get("requirements"))
    budget = DecisionBudget(
        max_high_fidelity_solves=args["max_high_fidelity_solves"],
        max_mid_fidelity_solves=args.get("max_mid_fidelity_solves"),
        max_screening_evals=args.get("max_screening_evals"),
        max_wall_seconds=args.get("max_wall_seconds"),
        max_physical_tests=args.get("max_physical_tests", 0),
        unit_costs_seconds=_parse_unit_costs(args.get("unit_costs_seconds")),
    )
    brief_doc = _read_brief_doc(ws.root)
    load_case_sha = load_case_digest(brief_doc) if brief_doc is not None else None
    title = str(args.get("title", ""))
    statement = str(args.get("statement", ""))
    replace_existing = bool(args.get("replace", False))
    change_reason = str(args.get("change_reason", "")).strip()

    try:
        previous = _load_decision_contract(ws.root)
    except DecisionContractError as exc:
        if not replace_existing or not change_reason:
            raise DecisionContractError(
                f"{exc}. Pass replace=true and a non-empty change_reason to replace it."
            ) from exc
        previous = None

    candidate = DecisionContract(
        candidates=candidates,
        objective=objective,
        objective_qoi=objective_qoi,
        budget=budget,
        requirements=requirements,
        objective_sense=objective_sense,
        screened_qoi=screened_qoi,
        load_case_sha256=load_case_sha,
        title=title,
        statement=statement,
    )
    if previous is not None:
        if _contracts_equal(previous, candidate):
            candidate = previous
        else:
            if not replace_existing or not change_reason:
                raise DecisionContractError(
                    f"this workspace already has a decision contract (revision "
                    f"{previous.revision}). Replacing it requires replace=true and a "
                    "non-empty change_reason."
                )
            candidate = DecisionContract(
                candidates=candidates,
                objective=objective,
                objective_qoi=objective_qoi,
                budget=budget,
                requirements=requirements,
                objective_sense=objective_sense,
                screened_qoi=screened_qoi,
                load_case_sha256=load_case_sha,
                title=title,
                statement=statement,
                revision=previous.revision + 1,
                supersedes=previous.contract_sha256,
                change_reason=change_reason,
            )

    path = ws.root / DECISION_CONTRACT_FILENAME
    signed = candidate.signed_document()
    _write_json_atomic(path, signed)
    rel_ws = ctx.relative_path(ws.root)
    rel_path = ctx.relative_path(path)
    ctx.state_kv["last_3d_workspace"] = rel_ws
    ctx.state_kv["last_decision_contract"] = {
        "workspace": rel_ws,
        "contract_path": rel_path,
        "contract_sha256": candidate.contract_sha256,
        "revision": candidate.revision,
    }
    ctx.record_artifact(path)
    ctx.set_receipt(candidate.contract_sha256)
    return {
        "workspace_dir": rel_ws,
        "contract": signed,
        "contract_path": rel_path,
        "candidate_count": len(candidate.candidates),
        "note": (
            "Decision contract saved (numerical verification only; does not block "
            "session completion). Call design.select_candidate_3d to rank candidates "
            "and record verified results."
        ),
    }


def _select_candidate(
    ctx: HarnessContext, args: Mapping[str, Any]
) -> Mapping[str, Any]:
    raw_policy = str(args.get("policy", SelectionPolicy.CHALLENGER_DISAGREEMENT.value))
    if raw_policy == SelectionPolicy.UNVERIFIED_SURROGATE.value:
        raise DecisionContractError(
            "unverified_surrogate is benchmark-only and refused by "
            "design.select_candidate_3d"
        )
    try:
        policy = SelectionPolicy(raw_policy)
    except ValueError as exc:
        raise DecisionContractError(
            f"unknown selection policy {raw_policy!r}; expected one of "
            f"{list(_SELECTABLE_POLICIES)}"
        ) from exc

    ws = _workspace(ctx, args)
    contract = _load_decision_contract(ws.root)
    if contract is None:
        raise FileNotFoundError(
            "no decision_contract_3d.json in this workspace; call "
            "design.set_decision_contract_3d first"
        )

    brief_doc = _read_brief_doc(ws.root)
    if contract.load_case_sha256 is not None:
        if brief_doc is None:
            raise DecisionContractError(
                "workspace design brief is missing for a load-case-bound decision "
                "contract; restore design_brief_3d.json or call "
                "design.set_decision_contract_3d with replace=true and a change_reason"
            )
        _verify_brief_integrity(brief_doc, f"workspace {BRIEF_FILENAME}")
        if load_case_digest(brief_doc) != contract.load_case_sha256:
            raise DecisionContractError(
                "workspace load case changed since the decision contract was frozen; "
                "call design.set_decision_contract_3d with replace=true and a "
                "change_reason"
            )

    pool_ids = frozenset(c.candidate_id for c in contract.candidates)

    if args.get("model_estimates") is not None:
        model_estimates = _load_estimates_arg(
            ctx,
            inline=args.get("model_estimates"),
            path_arg=None,
            expected_tier=FidelityTier.MODEL_SURROGATE,
            pool_ids=pool_ids,
            label="model_estimates",
        )
    else:
        j_path = ws.root / _JUDGEMENTS_RELPATH
        model_estimates = (
            _parse_model_estimates_from_judgements(
                _read_json_object(j_path, str(_JUDGEMENTS_RELPATH)), pool_ids
            )
            if j_path.is_file()
            else {}
        )

    mid_estimates = _load_estimates_arg(
        ctx,
        inline=args.get("mid_fidelity_estimates"),
        path_arg=args.get("mid_fidelity_estimates_path"),
        expected_tier=FidelityTier.MID_FIDELITY_FEM,
        pool_ids=pool_ids,
        label="mid_fidelity_estimates",
    )

    external_hf = _load_external_hf_results(
        ctx,
        inline=args.get("high_fidelity_results"),
        path_arg=args.get("high_fidelity_results_path"),
        pool_ids=pool_ids,
    )

    workspace_hf: dict[str, HighFidelityResult] = {}
    raw_ws_paths = args.get("workspace_verification_paths")
    if raw_ws_paths is not None:
        if not isinstance(raw_ws_paths, Mapping):
            raise DecisionContractError(
                "workspace_verification_paths must be a mapping of candidate_id -> path"
            )
        for cid, target_path in raw_ws_paths.items():
            if not isinstance(cid, str) or cid not in pool_ids:
                raise DecisionContractError(
                    f"workspace_verification_paths references unknown candidate_id {cid!r}"
                )
            if not isinstance(target_path, str) or not target_path.strip():
                raise DecisionContractError(
                    f"workspace_verification_paths[{cid!r}] must be a non-empty relative path"
                )
            workspace_hf[cid] = load_workspace_verification_receipt(
                ctx,
                target_path,
                candidate_id=cid,
                expected_load_case_sha256=contract.load_case_sha256,
            )

    # Verified workspace receipts take precedence over caller-supplied tables.
    merged_hf: dict[str, HighFidelityResult] = {**external_hf, **workspace_hf}

    prior_report: dict[str, Any] | None = None
    report_path = ws.root / DECISION_REPORT_RELPATH
    if bool(args.get("use_prior_report", True)) and report_path.is_file():
        try:
            loaded_prior = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            loaded_prior = None
        if isinstance(loaded_prior, dict):
            prior_report = loaded_prior

    model_oracle = (
        TableScreeningOracle(FidelityTier.MODEL_SURROGATE, model_estimates)
        if model_estimates
        else None
    )
    mid_oracle = (
        TableScreeningOracle(FidelityTier.MID_FIDELITY_FEM, mid_estimates)
        if mid_estimates
        else None
    )
    verify_oracle = TableVerificationOracle(merged_hf) if merged_hf else None

    config = ChallengerConfig(
        mid_fidelity_top_k=int(args.get("mid_fidelity_top_k", 10)),
        challenger_fraction=float(args.get("challenger_fraction", 1.0 / 3.0)),
        allow_unverified_policy=False,
    )
    report = run_decision_engine(
        contract,
        policy=policy,
        model_oracle=model_oracle,
        mid_oracle=mid_oracle,
        verify_oracle=verify_oracle,
        prior_report=prior_report,
        config=config,
        seed=int(args.get("seed", 0)),
    )
    doc = report.document()
    _write_json_atomic(report_path, doc)
    rel_ws = ctx.relative_path(ws.root)
    rel_report = ctx.relative_path(report_path)
    ctx.state_kv["last_3d_workspace"] = rel_ws
    ctx.state_kv["last_decision_report"] = {
        "workspace": rel_ws,
        "report_path": rel_report,
        "contract_sha256": doc["contract_sha256"],
        "status": doc["status"],
        "evidence_source": doc["evidence_source"],
        "best_verified_id": doc["best_verified_id"],
        "receipt_sha256": doc["receipt_sha256"],
    }
    ctx.record_artifact(report_path)
    ctx.set_receipt(str(doc["receipt_sha256"]))
    return {
        "workspace_dir": rel_ws,
        "report_path": rel_report,
        "status": doc["status"],
        "evidence_source": doc["evidence_source"],
        "best_verified_id": doc["best_verified_id"],
        "best_verified_value": doc["best_verified_value"],
        "recommended_next_verifications": doc["recommended_next_verifications"],
        "unresolved_alternatives": doc["unresolved_alternatives"],
        "budget_usage": doc["budget_usage"],
        "selection_audit": doc["selection_audit"],
        "report": doc,
    }


def _benchmark_selection_policies(
    ctx: HarnessContext, args: Mapping[str, Any]
) -> Mapping[str, Any]:
    ws = _workspace(ctx, args)
    mode = str(args.get("mode", "both"))
    objective = DecisionObjective(
        str(args.get("objective", DecisionObjective.FIND_BEST.value))
    )
    n_pools = int(args.get("n_pools", 20))
    pool_size = int(args.get("pool_size", 25))
    raw_budgets = args.get("wall_time_budgets_s")
    if raw_budgets is None:
        budgets = _DEFAULT_WALL_BUDGETS_S
    else:
        if (
            not isinstance(raw_budgets, Sequence)
            or isinstance(raw_budgets, (str, bytes))
            or not raw_budgets
        ):
            raise DecisionContractError(
                "wall_time_budgets_s must be a non-empty list of positive numbers"
            )
        parsed_budgets: list[float] = []
        for item in raw_budgets:
            val = _finite_number(item)
            if val is None or not val > 0.0:
                raise DecisionContractError(
                    "each wall_time_budgets_s entry must be strictly positive"
                )
            parsed_budgets.append(val)
        budgets = tuple(parsed_budgets)

    error_correlation = float(args.get("error_correlation", 0.25))
    outlier_rate = float(args.get("outlier_rate", 0.08))
    seed = int(args.get("seed", 0))

    study5_report = replay_study5_deepjeb() if mode in ("study5", "both") else None
    bench_report = None
    if mode in ("calibrated_mf", "both"):
        pools = generate_calibrated_mf_pools(
            n_pools=n_pools,
            pool_size=pool_size,
            objective=objective,
            error_correlation=error_correlation,
            outlier_rate=outlier_rate,
            seed=seed,
        )
        bench_report = run_decision_quality_benchmark(
            pools,
            wall_time_budgets_s=budgets,
            seed=seed,
        )

    study5_doc = None if study5_report is None else study5_report.document()
    bench_doc = None if bench_report is None else bench_report.document()
    if bench_report is not None:
        markdown = format_decision_benchmark_markdown(bench_report, study5_report)
        receipt_sha = bench_report.benchmark_sha256
    else:
        assert study5_report is not None and study5_doc is not None
        markdown = _format_study5_only_markdown(study5_doc)
        receipt_sha = study5_report.replay_sha256

    payload: dict[str, Any] = {
        "schema": "formamech.decision-benchmark-run-v1",
        "mode": mode,
        "study5": study5_doc,
        "benchmark": bench_doc,
        "markdown": markdown,
        "claim": {
            "numerical_only": True,
            "experimental_validation_tier": "UNVALIDATED",
        },
    }
    out_path = ws.root / DECISION_BENCHMARK_RELPATH
    _write_json_atomic(out_path, payload)
    rel_ws = ctx.relative_path(ws.root)
    rel_path = ctx.relative_path(out_path)
    ctx.record_artifact(out_path)
    ctx.set_receipt(receipt_sha)
    return {
        "workspace_dir": rel_ws,
        "benchmark_path": rel_path,
        "mode": mode,
        "study5": study5_doc,
        "benchmark": bench_doc,
        "markdown": markdown,
    }


def register_capabilities(reg: CapabilityRegistry) -> None:
    """Register v0.6 decision contract, challenger selection, and benchmark tools."""
    reg.register(
        CapabilitySpec(
            name="design.set_decision_contract_3d",
            domain=CapabilityDomain.OPTIMIZE,
            summary=(
                "Freeze a pool-level decision contract (objective, requirements, "
                "budgets, candidate pool) bound to the workspace load case."
            ),
            description=(
                "Writes decision_contract_3d.json with RFC 8785 SHA-256 hash and "
                "revision lineage. Supports from_judgements=true to populate the "
                "pool from results_3d/design_judgements.json. Replacing an existing "
                "contract requires replace=true and a non-empty change_reason. Does "
                "not block session completion."
            ),
            input_schema={
                "type": "object",
                "required": ["objective", "objective_qoi", "max_high_fidelity_solves"],
                "properties": {
                    "workspace_dir": {"type": "string"},
                    "from_judgements": {"type": "boolean", "default": False},
                    "candidates": {
                        "type": "array",
                        "items": {
                            "oneOf": [{"type": "string"}, _CANDIDATE_SCHEMA],
                        },
                        "minItems": 1,
                    },
                    "objective": {"type": "string", "enum": list(_DECISION_OBJECTIVES)},
                    "objective_qoi": {"type": "string", "enum": sorted(DECISION_QOIS)},
                    "objective_sense": {
                        "type": "string",
                        "enum": [e.value for e in ObjectiveSense],
                    },
                    "screened_qoi": {"type": "string", "enum": sorted(DECISION_QOIS)},
                    "requirements": {
                        "type": "array",
                        "items": _REQUIREMENT_SCHEMA,
                        "maxItems": 24,
                    },
                    "max_high_fidelity_solves": {"type": "integer", "minimum": 1},
                    "max_mid_fidelity_solves": {"type": "integer", "minimum": 0},
                    "max_screening_evals": {"type": "integer", "minimum": 0},
                    "max_wall_seconds": {"type": "number", "exclusiveMinimum": 0.0},
                    "max_physical_tests": {
                        "type": "integer",
                        "minimum": 0,
                        "default": 0,
                    },
                    "unit_costs_seconds": {"type": "object"},
                    "title": {"type": "string", "maxLength": 200},
                    "statement": {"type": "string", "maxLength": 4000},
                    "replace": {"type": "boolean", "default": False},
                    "change_reason": {"type": "string", "maxLength": 1000},
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("decision", "3d", "contract", "selection", "pool"),
            epistemic_scope=(
                "Pool-level numerical verification contract only; does not establish "
                "experimental validation (experimental_validation_tier=UNVALIDATED)."
            ),
        ),
        _set_decision_contract,
    )

    reg.register(
        CapabilitySpec(
            name="design.select_candidate_3d",
            domain=CapabilityDomain.OPTIMIZE,
            summary=(
                "Run multi-fidelity challenger selection and fail-closed status "
                "judgment over a frozen decision contract."
            ),
            description=(
                "Loads decision_contract_3d.json, checks load-case drift against "
                "design_brief_3d.json, ingests model estimates (from "
                "design_judgements.json or inline), mid-fidelity estimates, and "
                "verified workspace receipts or caller-supplied external tables "
                "(strictly separated by evidence_source). Refuses unverified_surrogate."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "workspace_dir": {"type": "string"},
                    "policy": {
                        "type": "string",
                        "enum": list(_SELECTABLE_POLICIES),
                        "default": SelectionPolicy.CHALLENGER_DISAGREEMENT.value,
                    },
                    "mid_fidelity_top_k": {
                        "type": "integer",
                        "minimum": 1,
                        "default": 10,
                    },
                    "challenger_fraction": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 1.0,
                        "default": 1.0 / 3.0,
                    },
                    "seed": {"type": "integer", "minimum": 0, "default": 0},
                    "use_prior_report": {"type": "boolean", "default": True},
                    "model_estimates": {"type": "array"},
                    "mid_fidelity_estimates": {"type": "array"},
                    "mid_fidelity_estimates_path": {"type": "string"},
                    "high_fidelity_results": {"type": "array"},
                    "high_fidelity_results_path": {"type": "string"},
                    "workspace_verification_paths": {"type": "object"},
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.SURROGATE,
            tags=("decision", "3d", "selection", "challenger", "receipts"),
            epistemic_scope=(
                "Numerical verification only (experimental_validation_tier=UNVALIDATED). "
                "Caller tables are stamped external_table; only verified workspace "
                "receipts earn workspace_receipts."
            ),
        ),
        _select_candidate,
    )

    reg.register(
        CapabilitySpec(
            name="design.benchmark_selection_policies",
            domain=CapabilityDomain.OPTIMIZE,
            summary=(
                "Benchmark selection policies using exact Study 5 combinatorial "
                "replay and/or calibrated matched-wall-time multi-fidelity pools."
            ),
            description=(
                "Runs replay_study5_deepjeb() and/or calibrated multi-fidelity "
                "policy sweeps, saves results_3d/decision_benchmark_3d.json, and "
                "returns a formatted Markdown report."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "workspace_dir": {"type": "string"},
                    "mode": {
                        "type": "string",
                        "enum": ["study5", "calibrated_mf", "both"],
                        "default": "both",
                    },
                    "objective": {
                        "type": "string",
                        "enum": list(_DECISION_OBJECTIVES),
                        "default": DecisionObjective.FIND_BEST.value,
                    },
                    "n_pools": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 500,
                        "default": 20,
                    },
                    "pool_size": {
                        "type": "integer",
                        "minimum": 5,
                        "maximum": 200,
                        "default": 25,
                    },
                    "wall_time_budgets_s": {
                        "type": "array",
                        "items": {"type": "number", "exclusiveMinimum": 0.0},
                        "minItems": 1,
                    },
                    "error_correlation": {
                        "type": "number",
                        "minimum": -0.99,
                        "maximum": 0.99,
                        "default": 0.25,
                    },
                    "outlier_rate": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 0.5,
                        "default": 0.08,
                    },
                    "seed": {"type": "integer", "minimum": 0, "default": 0},
                },
                "additionalProperties": False,
            },
            cost_class=CostClass.ZERO_SOLVE,
            tags=("decision", "benchmark", "study5", "challenger", "policy"),
            epistemic_scope=(
                "Numerical replay and calibrated simulation only "
                "(experimental_validation_tier=UNVALIDATED); never physical validation."
            ),
        ),
        _benchmark_selection_policies,
    )


__all__ = (
    "load_workspace_verification_receipt",
    "register_capabilities",
)
