"""Append-only Shadow Correction Buffer & ADR-204 Immutable Continual Loop (W2.3).

Strictly enforces ADR-204:
- A cryptographically signed ``.fmb`` v2.0 bundle is **never** mutated in place.
- ``L2`` adaptive corrections are recorded into an append-only, hash-chained
  shadow correction buffer on disk.
- Promoting an adapted surrogate / LoRA adapter must pass a frozen holdout
  regression gate (zero catastrophic forgetting) and mints a **new versioned
  ``.fmb`` v2.0 archive** linked to its parent bundle's SHA-256 digest.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Final

from piginot.bundle.fmb_v2 import (
    FMB_MANIFEST_NAME,
    FmbArtifactKind,
    verify_fmb,
    write_fmb_archive,
)
from piginot.contracts.canonical import canonical_json_bytes, strict_json_loads
from piginot.contracts.state_machine import (
    StateMachineSpec,
    TransitionSpec,
    register_state_machine,
)

SHADOW_ENTRY_SCHEMA: Final = "formamech.shadow-correction-entry-v1"
PROMOTION_GATE_SCHEMA: Final = "formamech.continual-promotion-gate-v1"


class ContinualLoopState(StrEnum):
    """Explicit lifecycle states of ADR-204 continual adaptation."""

    COLLECTING = "COLLECTING"
    CANDIDATE_FITTED = "CANDIDATE_FITTED"
    HOLDOUT_AUDITED = "HOLDOUT_AUDITED"
    PROMOTED_NEW_FMB = "PROMOTED_NEW_FMB"
    REJECTED_REGRESSION = "REJECTED_REGRESSION"


CONTINUAL_LOOP_MACHINE: Final[StateMachineSpec[ContinualLoopState]] = (
    register_state_machine(
        StateMachineSpec(
            machine_id="formamech.serving.continual_loop",
            description=(
                "ADR-204 immutable continual adaptation loop: append-only shadow "
                "buffer -> candidate adapter fit -> frozen holdout regression gate "
                "-> mint new versioned .fmb v2.0 archive (never mutate signed parent)."
            ),
            states=tuple(ContinualLoopState),
            initial_states=(ContinualLoopState.COLLECTING,),
            terminal_states=(
                ContinualLoopState.PROMOTED_NEW_FMB,
                ContinualLoopState.REJECTED_REGRESSION,
            ),
            transitions=(
                TransitionSpec(
                    ContinualLoopState.COLLECTING,
                    ContinualLoopState.CANDIDATE_FITTED,
                    "fit_candidate_adapter",
                    "Train candidate LoRA / residual adapter on buffered L1 corrections.",
                ),
                TransitionSpec(
                    ContinualLoopState.CANDIDATE_FITTED,
                    ContinualLoopState.HOLDOUT_AUDITED,
                    "audit_frozen_holdout",
                    "Evaluate candidate on frozen holdout regression set & new OOD cases.",
                ),
                TransitionSpec(
                    ContinualLoopState.HOLDOUT_AUDITED,
                    ContinualLoopState.PROMOTED_NEW_FMB,
                    "promote_new_bundle",
                    "Candidate improved OOD without holdout regression; mint new .fmb v2.0.",
                ),
                TransitionSpec(
                    ContinualLoopState.HOLDOUT_AUDITED,
                    ContinualLoopState.REJECTED_REGRESSION,
                    "reject_regression",
                    "Candidate regressed frozen holdout accuracy; retain parent .fmb unchanged.",
                ),
            ),
        )
    )
)


def _sha256_doc(doc: object) -> str:
    return hashlib.sha256(canonical_json_bytes(doc)).hexdigest()


@dataclass(frozen=True, slots=True)
class ShadowCorrectionEntry:
    """One append-only, hash-chained L1 correction record."""

    sequence_index: int
    created_utc: str
    parent_manifest_sha256: str
    request_digest: str
    l0_error_estimate: float
    l1_relative_residual: float
    correction_l2_norm: float
    previous_entry_sha256: str
    entry_sha256: str

    def document(self) -> dict[str, Any]:
        return {
            "schema": SHADOW_ENTRY_SCHEMA,
            "sequence_index": self.sequence_index,
            "created_utc": self.created_utc,
            "parent_manifest_sha256": self.parent_manifest_sha256,
            "request_digest": self.request_digest,
            "l0_error_estimate": float(self.l0_error_estimate),
            "l1_relative_residual": float(self.l1_relative_residual),
            "correction_l2_norm": float(self.correction_l2_norm),
            "previous_entry_sha256": self.previous_entry_sha256,
            "entry_sha256": self.entry_sha256,
        }


class ShadowCorrectionBuffer:
    """Append-only, tamper-evident JSONL shadow buffer for L2 continual learning."""

    def __init__(self, buffer_path: Path | str) -> None:
        self.path = Path(buffer_path)

    def entries(self) -> tuple[ShadowCorrectionEntry, ...]:
        if not self.path.is_file():
            return ()
        out: list[ShadowCorrectionEntry] = []
        for raw_line in self.path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            parsed_raw = strict_json_loads(line)
            if not isinstance(parsed_raw, dict):
                raise ValueError("corrupt shadow buffer line")
            parsed: dict[str, Any] = parsed_raw
            out.append(
                ShadowCorrectionEntry(
                    sequence_index=int(parsed["sequence_index"]),
                    created_utc=str(parsed["created_utc"]),
                    parent_manifest_sha256=str(parsed["parent_manifest_sha256"]),
                    request_digest=str(parsed["request_digest"]),
                    l0_error_estimate=float(parsed["l0_error_estimate"]),
                    l1_relative_residual=float(parsed["l1_relative_residual"]),
                    correction_l2_norm=float(parsed["correction_l2_norm"]),
                    previous_entry_sha256=str(parsed["previous_entry_sha256"]),
                    entry_sha256=str(parsed["entry_sha256"]),
                )
            )
        return tuple(out)

    def append(
        self,
        *,
        parent_manifest_sha256: str,
        request_digest: str,
        l0_error_estimate: float,
        l1_relative_residual: float,
        correction_l2_norm: float,
        created_utc: str | None = None,
    ) -> ShadowCorrectionEntry:
        existing = self.entries()
        seq = len(existing)
        prev_hash = existing[-1].entry_sha256 if existing else ("0" * 64)
        ts = created_utc or datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        body = {
            "schema": SHADOW_ENTRY_SCHEMA,
            "sequence_index": seq,
            "created_utc": ts,
            "parent_manifest_sha256": parent_manifest_sha256,
            "request_digest": request_digest,
            "l0_error_estimate": float(l0_error_estimate),
            "l1_relative_residual": float(l1_relative_residual),
            "correction_l2_norm": float(correction_l2_norm),
            "previous_entry_sha256": prev_hash,
        }
        digest = _sha256_doc(body)
        entry = ShadowCorrectionEntry(
            sequence_index=seq,
            created_utc=ts,
            parent_manifest_sha256=parent_manifest_sha256,
            request_digest=request_digest,
            l0_error_estimate=float(l0_error_estimate),
            l1_relative_residual=float(l1_relative_residual),
            correction_l2_norm=float(correction_l2_norm),
            previous_entry_sha256=prev_hash,
            entry_sha256=digest,
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry.document(), sort_keys=True) + "\n")
        return entry

    def verify_chain(self) -> tuple[bool, tuple[str, ...]]:
        """Verify cryptographic hash-chain integrity across every buffered record."""
        errs: list[str] = []
        expected_prev = "0" * 64
        for idx, e in enumerate(self.entries()):
            if e.sequence_index != idx:
                errs.append(f"entry {idx} has sequence_index={e.sequence_index}")
            if e.previous_entry_sha256 != expected_prev:
                errs.append(f"entry {idx} broke hash chain")
            doc = e.document()
            claimed = str(doc.pop("entry_sha256"))
            if _sha256_doc(doc) != claimed:
                errs.append(f"entry {idx} digest mismatch")
            expected_prev = claimed
        return len(errs) == 0, tuple(errs)


@dataclass(frozen=True, slots=True)
class ContinualPromotionResult:
    """Result of frozen-holdout regression gate & optional new .fmb minting."""

    state: ContinualLoopState
    promoted: bool
    parent_manifest_sha256: str
    new_archive_path: str | None
    new_manifest_sha256: str | None
    baseline_holdout_error: float
    candidate_holdout_error: float
    baseline_ood_error: float
    candidate_ood_error: float
    reason: str
    receipt_sha256: str

    def document(self) -> dict[str, Any]:
        return {
            "schema": PROMOTION_GATE_SCHEMA,
            "state": self.state.value,
            "promoted": self.promoted,
            "parent_manifest_sha256": self.parent_manifest_sha256,
            "new_archive_path": self.new_archive_path,
            "new_manifest_sha256": self.new_manifest_sha256,
            "baseline_holdout_error": float(self.baseline_holdout_error),
            "candidate_holdout_error": float(self.candidate_holdout_error),
            "baseline_ood_error": float(self.baseline_ood_error),
            "candidate_ood_error": float(self.candidate_ood_error),
            "reason": self.reason,
            "receipt_sha256": self.receipt_sha256,
        }


def evaluate_continual_promotion_gate(
    *,
    parent_fmb_path: Path | str,
    new_fmb_output_path: Path | str,
    adapter_payload: Mapping[str, bytes],
    baseline_holdout_error: float,
    candidate_holdout_error: float,
    baseline_ood_error: float,
    candidate_ood_error: float,
    new_version: str = "2.0.1",
    max_holdout_regression_ratio: float = 1.02,
    min_ood_improvement_ratio: float = 0.95,
    shadow_buffer_digest: str = "",
) -> ContinualPromotionResult:
    """Gate continual adapter promotion against frozen holdout & mint a new .fmb v2.0.

    Never mutates ``parent_fmb_path`` (refuses if output resolves to parent!).
    """
    parent_path = Path(parent_fmb_path).resolve()
    out_path = Path(new_fmb_output_path).resolve()
    if out_path == parent_path:
        raise ValueError(
            "ADR-204 violation: continual promotion must mint a NEW .fmb archive, "
            "never overwrite the signed parent bundle"
        )

    parent_manifest, parent_files = verify_fmb(parent_path)
    holdout_ok = float(candidate_holdout_error) <= float(
        baseline_holdout_error
    ) * float(max_holdout_regression_ratio)
    ood_improved = float(candidate_ood_error) <= float(baseline_ood_error) * float(
        min_ood_improvement_ratio
    )

    if not holdout_ok or not ood_improved:
        reason = "Rejected continual promotion: " + (
            f"frozen holdout regressed ({baseline_holdout_error:.4g} -> {candidate_holdout_error:.4g})"
            if not holdout_ok
            else f"insufficient OOD improvement ({baseline_ood_error:.4g} -> {candidate_ood_error:.4g})"
        )
        body = {
            "schema": PROMOTION_GATE_SCHEMA,
            "state": ContinualLoopState.REJECTED_REGRESSION.value,
            "promoted": False,
            "parent_manifest_sha256": parent_manifest.manifest_sha256,
            "baseline_holdout_error": float(baseline_holdout_error),
            "candidate_holdout_error": float(candidate_holdout_error),
            "baseline_ood_error": float(baseline_ood_error),
            "candidate_ood_error": float(candidate_ood_error),
            "reason": reason,
        }
        return ContinualPromotionResult(
            state=ContinualLoopState.REJECTED_REGRESSION,
            promoted=False,
            parent_manifest_sha256=parent_manifest.manifest_sha256,
            new_archive_path=None,
            new_manifest_sha256=None,
            baseline_holdout_error=float(baseline_holdout_error),
            candidate_holdout_error=float(candidate_holdout_error),
            baseline_ood_error=float(baseline_ood_error),
            candidate_ood_error=float(candidate_ood_error),
            reason=reason,
            receipt_sha256=_sha256_doc(body),
        )

    # Mint brand-new versioned .fmb v2.0 linking cryptographically to parent
    new_files: dict[str, bytes] = {
        k: v for k, v in parent_files.items() if k != FMB_MANIFEST_NAME
    }
    for rel, content in adapter_payload.items():
        new_files[rel] = content

    if out_path.exists():
        out_path.unlink()
    new_manifest = write_fmb_archive(
        out_path,
        new_files,
        name=parent_manifest.name,
        version=new_version,
        artifact_kind=FmbArtifactKind(parent_manifest.artifact_kind),
        created_utc=datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        claim_level=parent_manifest.claim_level,
        experimental_validation_tier=parent_manifest.experimental_validation_tier,
        identities={
            **dict(parent_manifest.identities),
            "parent_manifest_sha256": parent_manifest.manifest_sha256,
            "continual_shadow_digest": shadow_buffer_digest,
        },
    )
    verify_fmb(out_path)

    reason = (
        f"Promoted to new immutable .fmb v{new_version}: holdout preserved "
        f"({baseline_holdout_error:.4g} -> {candidate_holdout_error:.4g}) and "
        f"OOD error reduced ({baseline_ood_error:.4g} -> {candidate_ood_error:.4g})."
    )
    body_ok = {
        "schema": PROMOTION_GATE_SCHEMA,
        "state": ContinualLoopState.PROMOTED_NEW_FMB.value,
        "promoted": True,
        "parent_manifest_sha256": parent_manifest.manifest_sha256,
        "new_manifest_sha256": new_manifest.manifest_sha256,
        "baseline_holdout_error": float(baseline_holdout_error),
        "candidate_holdout_error": float(candidate_holdout_error),
        "baseline_ood_error": float(baseline_ood_error),
        "candidate_ood_error": float(candidate_ood_error),
        "reason": reason,
    }
    return ContinualPromotionResult(
        state=ContinualLoopState.PROMOTED_NEW_FMB,
        promoted=True,
        parent_manifest_sha256=parent_manifest.manifest_sha256,
        new_archive_path=str(out_path),
        new_manifest_sha256=new_manifest.manifest_sha256,
        baseline_holdout_error=float(baseline_holdout_error),
        candidate_holdout_error=float(candidate_holdout_error),
        baseline_ood_error=float(baseline_ood_error),
        candidate_ood_error=float(candidate_ood_error),
        reason=reason,
        receipt_sha256=_sha256_doc(body_ok),
    )


__all__ = (
    "CONTINUAL_LOOP_MACHINE",
    "PROMOTION_GATE_SCHEMA",
    "SHADOW_ENTRY_SCHEMA",
    "ContinualLoopState",
    "ContinualPromotionResult",
    "ShadowCorrectionBuffer",
    "ShadowCorrectionEntry",
    "evaluate_continual_promotion_gate",
)
