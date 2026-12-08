"""Fail-closed Continual Qualification Loop (CLPM) with atomic rollback (V4-5).

Closes the production feedback loop safely without catastrophic forgetting:

    OBSERVING -> COLLECTING_FALLBACKS -> REPLAY_CURATED -> ADAPTING
      -> SHADOW_QUALIFYING -> PROMOTED | ROLLED_BACK

Every cycle:

1. Verifies the SHA-256 hash chain of :class:`~piginot.serving.audit_ledger.SignedAuditLedger`,
2. Ingests live OOD / high-residual fallback cases and appends verified FEM
   solutions to :class:`~piginot.store.dataset_3d.ShardedMeshDataset3D` under
   ``DatasetSplit.TRAIN`` (enforcing zero leakage against frozen ``HOLDOUT``),
3. Curates a replay-protected adaptation batch mixing prior ``TRAIN`` + new
   fallback cases,
4. Produces an isolated shadow candidate checkpoint (never mutating the active
   production checkpoint in place),
5. Evaluates BOTH active and shadow candidates on the frozen blind ``HOLDOUT``
   suite AND the new fallback distribution,
6. Atomically promotes ONLY when zero holdout regression occurs; otherwise
   rolls back deterministically with an RFC 8785 audit receipt.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import shutil
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Final

import numpy as np

from piginot.contracts import canonical_json_bytes
from piginot.contracts.canonical import strict_json_loads
from piginot.contracts.state_machine import (
    StateMachineSpec,
    StateSnapshot,
    TransitionSpec,
    register_state_machine,
)
from piginot.governance.hitl_signoff import (
    HitlSignoffRecord,
    require_valid_hitl_signoff,
)
from piginot.serving.audit_ledger import AuditEventKind, SignedAuditLedger
from piginot.store.dataset_3d import (
    DatasetSplit,
    ShardedMeshDataset3D,
    ShardedRecord3D,
    SplitLeakageError,
)
from piginot.verification.amortization import (
    ReuseCosts,
    ReuseDecision,
    ReuseOption,
    RevisionKind,
    reuse_decision,
)

CONTINUAL_LOOP_SCHEMA: Final = "formamech.continual-clpm-v1"


class ContinualLoopState(StrEnum):
    """Explicit fail-closed lifecycle state machine for continual qualification."""

    OBSERVING = "OBSERVING"
    COLLECTING_FALLBACKS = "COLLECTING_FALLBACKS"
    REPLAY_CURATED = "REPLAY_CURATED"
    ADAPTING = "ADAPTING"
    SHADOW_QUALIFYING = "SHADOW_QUALIFYING"
    PROMOTED = "PROMOTED"
    ROLLED_BACK = "ROLLED_BACK"


_CYCLE_ID_RE: Final = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")

CONTINUAL_LOOP_MACHINE: Final[StateMachineSpec[ContinualLoopState]] = (
    register_state_machine(
        StateMachineSpec(
            machine_id="formamech.training.continual_clpm",
            description=(
                "Fail-closed continual qualification loop (CLPM): "
                "OBSERVING -> COLLECTING_FALLBACKS -> REPLAY_CURATED -> ADAPTING -> "
                "SHADOW_QUALIFYING -> PROMOTED | ROLLED_BACK."
            ),
            states=tuple(ContinualLoopState),
            initial_states=(ContinualLoopState.OBSERVING,),
            terminal_states=(
                ContinualLoopState.PROMOTED,
                ContinualLoopState.ROLLED_BACK,
            ),
            transitions=(
                TransitionSpec(
                    ContinualLoopState.OBSERVING,
                    ContinualLoopState.COLLECTING_FALLBACKS,
                    "collect_fallbacks",
                    "Ingest verified fallback/OOD events from SignedAuditLedger.",
                ),
                TransitionSpec(
                    ContinualLoopState.COLLECTING_FALLBACKS,
                    ContinualLoopState.REPLAY_CURATED,
                    "curate_replay",
                    "Merge solved fallbacks with replay-protected TRAIN buffer.",
                ),
                TransitionSpec(
                    ContinualLoopState.COLLECTING_FALLBACKS,
                    ContinualLoopState.ROLLED_BACK,
                    "abort_no_fallbacks",
                    "No eligible fallback cases or ledger integrity failed.",
                ),
                TransitionSpec(
                    ContinualLoopState.REPLAY_CURATED,
                    ContinualLoopState.ADAPTING,
                    "start_shadow_adapt",
                    "Adapt isolated shadow checkpoint on curated replay batch.",
                ),
                TransitionSpec(
                    ContinualLoopState.REPLAY_CURATED,
                    ContinualLoopState.ROLLED_BACK,
                    "abort_replay",
                    "Aborted before shadow adaptation.",
                ),
                TransitionSpec(
                    ContinualLoopState.ADAPTING,
                    ContinualLoopState.SHADOW_QUALIFYING,
                    "evaluate_shadow",
                    "Evaluate shadow candidate on frozen blind HOLDOUT + fallback cases.",
                ),
                TransitionSpec(
                    ContinualLoopState.ADAPTING,
                    ContinualLoopState.ROLLED_BACK,
                    "abort_adaptation",
                    "Shadow adapter failed or produced an invalid checkpoint directory.",
                ),
                TransitionSpec(
                    ContinualLoopState.SHADOW_QUALIFYING,
                    ContinualLoopState.PROMOTED,
                    "promote_shadow",
                    "Zero holdout regression confirmed; atomically promote shadow checkpoint.",
                ),
                TransitionSpec(
                    ContinualLoopState.SHADOW_QUALIFYING,
                    ContinualLoopState.ROLLED_BACK,
                    "rollback_regression",
                    "Holdout regression or insufficient improvement detected; roll back.",
                ),
            ),
        )
    )
)


@dataclass(frozen=True, slots=True)
class ContinualQualificationConfig:
    """Policy gates governing shadow adaptation and atomic promotion."""

    min_fallbacks_to_trigger: int = 1
    max_holdout_regression_tol: float = 1.0e-6
    max_allowed_holdout_error: float = 0.25
    require_fallback_improvement: bool = True
    replay_max_records: int = 64
    require_hitl_signoff: bool = False
    reuse_costs: ReuseCosts | None = None
    expected_queries: float | None = None
    revision: RevisionKind = RevisionKind.PARAMETER_SHIFT

    def __post_init__(self) -> None:
        if (
            type(self.min_fallbacks_to_trigger) is not int
            or self.min_fallbacks_to_trigger < 1
        ):
            raise ValueError("min_fallbacks_to_trigger must be an integer >= 1")
        if (
            not math.isfinite(self.max_holdout_regression_tol)
            or self.max_holdout_regression_tol < 0.0
        ):
            raise ValueError("max_holdout_regression_tol must be finite and >= 0")
        if (
            not math.isfinite(self.max_allowed_holdout_error)
            or self.max_allowed_holdout_error <= 0.0
        ):
            raise ValueError("max_allowed_holdout_error must be finite and > 0")
        if type(self.replay_max_records) is not int or self.replay_max_records < 1:
            raise ValueError("replay_max_records must be an integer >= 1")
        if (self.reuse_costs is None) != (self.expected_queries is None):
            raise ValueError(
                "reuse_costs and expected_queries must be set together (break-even gate)"
            )


def _safe_metric_json(val: float) -> float | None:
    fv = float(val)
    return fv if math.isfinite(fv) else None


@dataclass(frozen=True, slots=True)
class ShadowEvaluationMetrics:
    """Side-by-side active vs shadow metrics on frozen blind HOLDOUT & new fallbacks."""

    holdout_count: int
    fallback_count: int
    holdout_error_active: float
    holdout_error_shadow: float
    fallback_error_active: float
    fallback_error_shadow: float
    holdout_regressed: bool
    improved_on_fallbacks: bool

    def document(self) -> dict[str, Any]:
        return {
            "holdout_count": self.holdout_count,
            "fallback_count": self.fallback_count,
            "holdout_error_active": _safe_metric_json(self.holdout_error_active),
            "holdout_error_shadow": _safe_metric_json(self.holdout_error_shadow),
            "fallback_error_active": _safe_metric_json(self.fallback_error_active),
            "fallback_error_shadow": _safe_metric_json(self.fallback_error_shadow),
            "holdout_regressed": self.holdout_regressed,
            "improved_on_fallbacks": self.improved_on_fallbacks,
        }


@dataclass(frozen=True, slots=True)
class ContinualCycleResult:
    """Auditable outcome of one continual qualification cycle."""

    cycle_id: str
    state: ContinualLoopState
    state_history: tuple[StateSnapshot[ContinualLoopState], ...]
    promoted: bool
    ingested_fallback_count: int
    replay_record_count: int
    shadow_metrics: ShadowEvaluationMetrics | None
    active_checkpoint_dir: str
    shadow_checkpoint_dir: str | None
    receipt_sha256: str
    reason: str
    wall_time_s: float
    reuse_decision: ReuseDecision | None = None

    def document(self) -> dict[str, Any]:
        doc = self._base_document()
        if self.reuse_decision is not None:
            doc["reuse_decision"] = self.reuse_decision.document()
        return doc

    def _base_document(self) -> dict[str, Any]:
        return {
            "schema": CONTINUAL_LOOP_SCHEMA,
            "cycle_id": self.cycle_id,
            "state": self.state.value,
            "promoted": self.promoted,
            "ingested_fallback_count": self.ingested_fallback_count,
            "replay_record_count": self.replay_record_count,
            "shadow_metrics": (
                None if self.shadow_metrics is None else self.shadow_metrics.document()
            ),
            "active_checkpoint_dir": self.active_checkpoint_dir,
            "shadow_checkpoint_dir": self.shadow_checkpoint_dir,
            "receipt_sha256": self.receipt_sha256,
            "reason": self.reason,
            "wall_time_s": float(self.wall_time_s),
        }


ShadowAdapterFn = Callable[[Path, Path, Sequence[ShardedRecord3D]], Mapping[str, Any]]
ShadowEvaluatorFn = Callable[[Path, Sequence[ShardedRecord3D]], float]


def _default_copy_adapter(
    active_dir: Path, shadow_dir: Path, replay_records: Sequence[ShardedRecord3D]
) -> dict[str, Any]:
    """Safe default shadow builder cloning active checkpoint and writing adaptation metadata."""
    if shadow_dir.exists():
        shutil.rmtree(shadow_dir)
    shutil.copytree(active_dir, shadow_dir)
    meta = {
        "adapted_from": str(active_dir),
        "replay_record_ids": [r.record_id for r in replay_records],
        "replay_count": len(replay_records),
    }
    (shadow_dir / "continual-adapt.json").write_bytes(canonical_json_bytes(meta))
    return meta


class ContinualQualificationLoop:
    """Fail-closed continual learning orchestrator with frozen holdout gating."""

    def __init__(
        self,
        *,
        active_checkpoint_dir: Path | str,
        audit_ledger: SignedAuditLedger,
        dataset: ShardedMeshDataset3D,
        workdir: Path | str,
        config: ContinualQualificationConfig | None = None,
    ) -> None:
        self.active_checkpoint_dir = Path(active_checkpoint_dir).resolve()
        if not self.active_checkpoint_dir.is_dir():
            raise FileNotFoundError(
                f"active checkpoint dir does not exist: {self.active_checkpoint_dir}"
            )
        self.audit_ledger = audit_ledger
        self.dataset = dataset
        self.workdir = Path(workdir).resolve()
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.pointer_path = self.workdir / "active-checkpoint.json"
        self.config = ContinualQualificationConfig() if config is None else config
        self._cycle_reuse: ReuseDecision | None = None
        if not self.pointer_path.is_file():
            self._write_pointer(self.active_checkpoint_dir, cycle_id="bootstrap")

    def _write_pointer(self, ckpt_dir: Path, *, cycle_id: str) -> None:
        tmp = self.pointer_path.with_suffix(".json.tmp")
        payload = canonical_json_bytes(
            {
                "schema": CONTINUAL_LOOP_SCHEMA,
                "active_checkpoint_dir": str(ckpt_dir.resolve()),
                "cycle_id": cycle_id,
            }
        )
        with tmp.open("wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, self.pointer_path)

    def current_active_checkpoint(self) -> Path:
        doc = strict_json_loads(self.pointer_path.read_text(encoding="utf-8"))
        if not isinstance(doc, dict):
            raise ValueError("corrupted active-checkpoint.json pointer")
        raw_dir = doc.get("active_checkpoint_dir")
        if not isinstance(raw_dir, str):
            raise ValueError("corrupted active-checkpoint.json pointer")
        return Path(raw_dir).resolve()

    def status_summary(self) -> dict[str, Any]:
        ledger_valid, _ = self.audit_ledger.verify_chain()
        return {
            "schema": CONTINUAL_LOOP_SCHEMA,
            "active_checkpoint_dir": str(self.current_active_checkpoint()),
            "dataset": self.dataset.summary(),
            "ledger_chain_valid": ledger_valid,
            "ledger_fallback_count": len(self.audit_ledger.query_fallbacks()),
        }

    def run_cycle(
        self,
        cycle_id: str,
        *,
        solved_fallbacks: Sequence[ShardedRecord3D],
        evaluator: ShadowEvaluatorFn,
        adapter: ShadowAdapterFn | None = None,
        hitl_signoff: HitlSignoffRecord | None = None,
    ) -> ContinualCycleResult:
        """Execute one full OBSERVING -> ... -> PROMOTED | ROLLED_BACK cycle."""
        if not isinstance(cycle_id, str) or not _CYCLE_ID_RE.match(cycle_id):
            raise ValueError(
                f"invalid cycle_id {cycle_id!r}; must match {_CYCLE_ID_RE.pattern!r}"
            )
        t0 = time.perf_counter()
        self._cycle_reuse = None
        state = ContinualLoopState.OBSERVING
        hist: list[StateSnapshot[ContinualLoopState]] = [
            CONTINUAL_LOOP_MACHINE.snapshot(state)
        ]

        # 1) Verify SignedAuditLedger integrity and inspect fallback backlog
        CONTINUAL_LOOP_MACHINE.require_transition(
            state, ContinualLoopState.COLLECTING_FALLBACKS
        )
        state = ContinualLoopState.COLLECTING_FALLBACKS
        hist.append(CONTINUAL_LOOP_MACHINE.snapshot(state))

        active_dir = self.current_active_checkpoint()
        ledger_valid, _ = self.audit_ledger.verify_chain()

        if not ledger_valid:
            return self._rollback(
                cycle_id=cycle_id,
                state=state,
                hist=hist,
                active_dir=active_dir,
                shadow_dir=None,
                ingested=0,
                replay_count=0,
                metrics=None,
                reason="SignedAuditLedger chain integrity verification failed",
                t0=t0,
                log_to_ledger=False,
            )

        ledger_fallbacks = self.audit_ledger.query_fallbacks()
        if (
            len(ledger_fallbacks) < self.config.min_fallbacks_to_trigger
            or len(solved_fallbacks) < self.config.min_fallbacks_to_trigger
        ):
            return self._rollback(
                cycle_id=cycle_id,
                state=state,
                hist=hist,
                active_dir=active_dir,
                shadow_dir=None,
                ingested=0,
                replay_count=0,
                metrics=None,
                reason=(
                    f"insufficient fallback events ({len(ledger_fallbacks)} logged, "
                    f"{len(solved_fallbacks)} solved; min={self.config.min_fallbacks_to_trigger})"
                ),
                t0=t0,
            )

        # Ensure all ingested fallback records are strictly marked TRAIN (never HOLDOUT)
        for rec in solved_fallbacks:
            if rec.split is not DatasetSplit.TRAIN:
                raise ValueError(
                    "solved fallback records ingested by continual loop must belong to TRAIN"
                )

        # Verify dataset integrity & zero split leakage BEFORE mutating dataset on disk
        self.dataset.verify_integrity()
        self.dataset.check_split_leakage(solved_fallbacks)

        holdout_records = list(self.dataset.iter_records(split=DatasetSplit.HOLDOUT))
        if not holdout_records:
            return self._rollback(
                cycle_id=cycle_id,
                state=state,
                hist=hist,
                active_dir=active_dir,
                shadow_dir=None,
                ingested=0,
                replay_count=0,
                metrics=None,
                reason="cannot qualify shadow without frozen blind HOLDOUT records",
                t0=t0,
            )

        # Preserve historical prior-TRAIN replay fraction so fallback bursts cannot evict history
        prior_train = list(self.dataset.iter_records(split=DatasetSplit.TRAIN))
        max_r = self.config.replay_max_records
        if len(prior_train) + len(solved_fallbacks) <= max_r:
            replay_batch = [*prior_train, *solved_fallbacks]
        else:
            prior_quota = min(len(prior_train), max(1, max_r // 2))
            fb_quota = max_r - prior_quota
            replay_batch = [
                *prior_train[-prior_quota:],
                *list(solved_fallbacks)[-fb_quota:],
            ]

        CONTINUAL_LOOP_MACHINE.require_transition(
            state, ContinualLoopState.REPLAY_CURATED
        )
        state = ContinualLoopState.REPLAY_CURATED
        hist.append(CONTINUAL_LOOP_MACHINE.snapshot(state))

        shadow_dir = (self.workdir / f"shadow-{cycle_id}").resolve()
        if not shadow_dir.is_relative_to(self.workdir) or shadow_dir == active_dir:
            raise ValueError(f"invalid shadow checkpoint directory: {shadow_dir}")
        if shadow_dir.exists():
            raise FileExistsError(
                f"shadow checkpoint directory already exists for cycle_id {cycle_id!r}: {shadow_dir}"
            )

        # 2b) Break-even revision gate: refuse to adapt when exact FEM is cheaper
        decision: ReuseDecision | None = None
        if (
            self.config.reuse_costs is not None
            and self.config.expected_queries is not None
        ):
            decision = reuse_decision(
                self.config.reuse_costs,
                revision=self.config.revision,
                expected_queries=self.config.expected_queries,
            )
            self._cycle_reuse = decision
            if decision.option is not ReuseOption.RETRAIN:
                return self._rollback(
                    cycle_id=cycle_id,
                    state=state,
                    hist=hist,
                    active_dir=active_dir,
                    shadow_dir=None,
                    ingested=0,
                    replay_count=len(replay_batch),
                    metrics=None,
                    reason=f"BREAK_EVEN_NOT_MET: {decision.reason}",
                    t0=t0,
                    reuse=decision,
                )

        # 3) Adapt isolated shadow checkpoint (active checkpoint stays untouched!)
        CONTINUAL_LOOP_MACHINE.require_transition(state, ContinualLoopState.ADAPTING)
        state = ContinualLoopState.ADAPTING
        hist.append(CONTINUAL_LOOP_MACHINE.snapshot(state))

        adapt_fn = _default_copy_adapter if adapter is None else adapter
        try:
            adapt_fn(active_dir, shadow_dir, replay_batch)
            if not shadow_dir.is_dir():
                raise RuntimeError("adapter did not create shadow checkpoint directory")
        except Exception as exc:
            return self._rollback(
                cycle_id=cycle_id,
                state=state,
                hist=hist,
                active_dir=active_dir,
                shadow_dir=shadow_dir,
                ingested=0,
                replay_count=len(replay_batch),
                metrics=None,
                reason=f"ROLLED BACK: shadow adaptation failed ({exc})",
                t0=t0,
            )

        # 4) Shadow qualification on frozen blind HOLDOUT + new fallbacks
        CONTINUAL_LOOP_MACHINE.require_transition(
            state, ContinualLoopState.SHADOW_QUALIFYING
        )
        state = ContinualLoopState.SHADOW_QUALIFYING
        hist.append(CONTINUAL_LOOP_MACHINE.snapshot(state))

        try:
            h_active = float(evaluator(active_dir, holdout_records))
            h_shadow = float(evaluator(shadow_dir, holdout_records))
            f_active = float(evaluator(active_dir, solved_fallbacks))
            f_shadow = float(evaluator(shadow_dir, solved_fallbacks))
        except Exception as exc:
            return self._rollback(
                cycle_id=cycle_id,
                state=state,
                hist=hist,
                active_dir=active_dir,
                shadow_dir=shadow_dir,
                ingested=0,
                replay_count=len(replay_batch),
                metrics=None,
                reason=f"ROLLED BACK: shadow evaluation raised error ({exc})",
                t0=t0,
            )

        metrics_valid = all(
            math.isfinite(v) and v >= 0.0
            for v in (h_active, h_shadow, f_active, f_shadow)
        )
        holdout_regressed = (
            (not metrics_valid)
            or (h_shadow > h_active + self.config.max_holdout_regression_tol)
            or (h_shadow > self.config.max_allowed_holdout_error)
        )
        improved_fb = metrics_valid and (f_shadow < f_active - 1.0e-12)
        metrics = ShadowEvaluationMetrics(
            holdout_count=len(holdout_records),
            fallback_count=len(solved_fallbacks),
            holdout_error_active=h_active,
            holdout_error_shadow=h_shadow,
            fallback_error_active=f_active,
            fallback_error_shadow=f_shadow,
            holdout_regressed=holdout_regressed,
            improved_on_fallbacks=improved_fb,
        )

        # 5) Fail-closed atomic promotion OR rollback
        if not metrics_valid:
            return self._rollback(
                cycle_id=cycle_id,
                state=state,
                hist=hist,
                active_dir=active_dir,
                shadow_dir=shadow_dir,
                ingested=0,
                replay_count=len(replay_batch),
                metrics=metrics,
                reason=(
                    "ROLLED BACK: non-finite or negative shadow evaluator metrics "
                    f"(h_active={h_active}, h_shadow={h_shadow}, "
                    f"f_active={f_active}, f_shadow={f_shadow})"
                ),
                t0=t0,
            )

        if holdout_regressed:
            return self._rollback(
                cycle_id=cycle_id,
                state=state,
                hist=hist,
                active_dir=active_dir,
                shadow_dir=shadow_dir,
                ingested=0,
                replay_count=len(replay_batch),
                metrics=metrics,
                reason=(
                    f"ROLLED BACK: frozen HOLDOUT regression detected "
                    f"(shadow={h_shadow:.4g} > active={h_active:.4g} + tol)"
                ),
                t0=t0,
            )

        if self.config.require_fallback_improvement and not improved_fb:
            return self._rollback(
                cycle_id=cycle_id,
                state=state,
                hist=hist,
                active_dir=active_dir,
                shadow_dir=shadow_dir,
                ingested=0,
                replay_count=len(replay_batch),
                metrics=metrics,
                reason=(
                    f"ROLLED BACK: shadow did not improve on new fallbacks "
                    f"(shadow={f_shadow:.4g} >= active={f_active:.4g})"
                ),
                t0=t0,
            )

        # Optional Veteran-Engineer HITL Signoff Gate (V5-4) before promotion
        if self.config.require_hitl_signoff:
            require_valid_hitl_signoff(hitl_signoff)

        # Commit solved fallbacks to dataset & compute receipt BEFORE atomic pointer flip
        try:
            self.dataset.append_records(solved_fallbacks)
            self.dataset.verify_integrity()
        except SplitLeakageError:
            raise
        except Exception as exc:
            return self._rollback(
                cycle_id=cycle_id,
                state=state,
                hist=hist,
                active_dir=active_dir,
                shadow_dir=shadow_dir,
                ingested=0,
                replay_count=len(replay_batch),
                metrics=metrics,
                reason=f"ROLLED BACK: dataset commit failed before promotion ({exc})",
                t0=t0,
            )

        receipt = hashlib.sha256(
            canonical_json_bytes(
                {
                    "schema": CONTINUAL_LOOP_SCHEMA,
                    "cycle_id": cycle_id,
                    "state": ContinualLoopState.PROMOTED.value,
                    "promoted": True,
                    "active_checkpoint_dir": str(shadow_dir),
                    "metrics": metrics.document(),
                }
            )
        ).hexdigest()

        # Atomic promotion!
        CONTINUAL_LOOP_MACHINE.require_transition(state, ContinualLoopState.PROMOTED)
        state = ContinualLoopState.PROMOTED
        hist.append(CONTINUAL_LOOP_MACHINE.snapshot(state))
        self._write_pointer(shadow_dir, cycle_id=cycle_id)

        reason = (
            f"PROMOTED shadow {shadow_dir.name}: fallback error {f_active:.4g} -> {f_shadow:.4g}, "
            f"frozen HOLDOUT {h_active:.4g} -> {h_shadow:.4g}"
        )
        self.audit_ledger.append(
            event_kind=AuditEventKind.VERIFY_RECEIPT,
            bundle_name=shadow_dir.name,
            mode="continual-clpm",
            verdict="PROMOTED",
            inputs={"cycle_id": cycle_id},
            trust_receipt_sha256=receipt,
            metadata={"shadow_checkpoint": str(shadow_dir)},
        )
        return ContinualCycleResult(
            cycle_id=cycle_id,
            state=state,
            state_history=tuple(hist),
            promoted=True,
            ingested_fallback_count=len(solved_fallbacks),
            replay_record_count=len(replay_batch),
            shadow_metrics=metrics,
            active_checkpoint_dir=str(shadow_dir),
            shadow_checkpoint_dir=str(shadow_dir),
            receipt_sha256=receipt,
            reason=reason,
            wall_time_s=time.perf_counter() - t0,
            reuse_decision=decision,
        )

    def _rollback(
        self,
        *,
        cycle_id: str,
        state: ContinualLoopState,
        hist: list[StateSnapshot[ContinualLoopState]],
        active_dir: Path,
        shadow_dir: Path | None,
        ingested: int,
        replay_count: int,
        metrics: ShadowEvaluationMetrics | None,
        reason: str,
        t0: float,
        log_to_ledger: bool = True,
        reuse: ReuseDecision | None = None,
    ) -> ContinualCycleResult:
        if reuse is None:
            reuse = self._cycle_reuse
        # Clean up rejected shadow checkpoint directory so failed runs leave no debris
        if (
            shadow_dir is not None
            and shadow_dir.exists()
            and shadow_dir != active_dir
            and shadow_dir.resolve().is_relative_to(self.workdir)
        ):
            shutil.rmtree(shadow_dir, ignore_errors=True)
        CONTINUAL_LOOP_MACHINE.require_transition(state, ContinualLoopState.ROLLED_BACK)
        state = ContinualLoopState.ROLLED_BACK
        hist.append(CONTINUAL_LOOP_MACHINE.snapshot(state))
        receipt = hashlib.sha256(
            canonical_json_bytes(
                {
                    "schema": CONTINUAL_LOOP_SCHEMA,
                    "cycle_id": cycle_id,
                    "state": state.value,
                    "promoted": False,
                    "active_checkpoint_dir": str(active_dir),
                    "reason": reason,
                    **({} if reuse is None else {"reuse_decision": reuse.document()}),
                }
            )
        ).hexdigest()
        if log_to_ledger:
            # Record rollback as VERIFY_RECEIPT (never OOD_REFUSED, which would inflate query_fallbacks)
            self.audit_ledger.append(
                event_kind=AuditEventKind.VERIFY_RECEIPT,
                bundle_name=active_dir.name,
                mode="continual-clpm",
                verdict="ROLLED_BACK",
                inputs={"cycle_id": cycle_id},
                trust_receipt_sha256=receipt,
                metadata={"reason": reason},
            )
        return ContinualCycleResult(
            cycle_id=cycle_id,
            state=state,
            state_history=tuple(hist),
            promoted=False,
            ingested_fallback_count=ingested,
            replay_record_count=replay_count,
            shadow_metrics=metrics,
            active_checkpoint_dir=str(active_dir),
            shadow_checkpoint_dir=None if shadow_dir is None else str(shadow_dir),
            receipt_sha256=receipt,
            reason=reason,
            wall_time_s=time.perf_counter() - t0,
            reuse_decision=reuse,
        )


def load_solved_fallbacks_json(path: Path | str) -> tuple[ShardedRecord3D, ...]:
    """Load solved ``TRAIN`` fallback :class:`ShardedRecord3D` entries from JSON."""
    raw = strict_json_loads(Path(path).read_text(encoding="utf-8"))
    items: Sequence[Any]
    if isinstance(raw, Mapping):
        raw_records = raw.get("records")
        if not isinstance(raw_records, list):
            raise ValueError(
                "solved fallbacks JSON must be a list of records or {'records': [...]}"
            )
        items = raw_records
    elif isinstance(raw, list):
        items = raw
    else:
        raise ValueError(
            "solved fallbacks JSON must be a list of records or {'records': [...]}"
        )
    records: list[ShardedRecord3D] = []
    for idx, item in enumerate(items):
        if not isinstance(item, Mapping):
            raise ValueError(f"fallback record {idx} must be a JSON object")
        split_val = DatasetSplit(str(item.get("split", DatasetSplit.TRAIN.value)))
        meta_raw = item.get("metadata") or {}
        if not isinstance(meta_raw, Mapping):
            raise ValueError(f"fallback record {idx} metadata must be a JSON object")
        params_raw = item.get("parameters", [])
        if not isinstance(params_raw, Sequence) or isinstance(params_raw, str):
            raise ValueError(f"fallback record {idx} parameters must be a JSON list")
        params_list: list[float] = []
        for p_idx, v in enumerate(params_raw):
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError(
                    f"fallback record {idx} parameter {p_idx} must be a finite number"
                )
            params_list.append(float(v))
        records.append(
            ShardedRecord3D(
                record_id=str(item["record_id"]),
                mesh_id=str(item["mesh_id"]),
                split=split_val,
                parameters=tuple(params_list),
                nodes_mm=np.asarray(item["nodes_mm"], dtype=np.float64),
                cells=np.asarray(item["cells"], dtype=np.int64),
                displacement_mm=np.asarray(item["displacement_mm"], dtype=np.float64),
                metadata=dict(meta_raw),
            )
        )
    return tuple(records)


def run_continual_cycle_from_spec(
    *,
    cycle_id: str,
    active_checkpoint_dir: Path | str,
    ledger_path: Path | str,
    dataset_dir: Path | str,
    workdir: Path | str,
    shadow_evaluation: Mapping[str, Any],
    fallback_dataset_dir: Path | str | None = None,
    solved_fallbacks_path: Path | str | None = None,
    shadow_candidate_dir: Path | str | None = None,
    hitl_signoff_path: Path | str | None = None,
    config: ContinualQualificationConfig | None = None,
) -> ContinualCycleResult:
    """Run one governed CLPM cycle from persisted workspace artifacts (CLI / MCP / Harness)."""
    if (fallback_dataset_dir is None) == (solved_fallbacks_path is None):
        raise ValueError(
            "provide exactly one of fallback_dataset_dir or solved_fallbacks_path"
        )
    for key in (
        "holdout_error_active",
        "holdout_error_shadow",
        "fallback_error_active",
        "fallback_error_shadow",
    ):
        if key not in shadow_evaluation:
            raise ValueError(f"shadow_evaluation missing required metric {key!r}")

    if fallback_dataset_dir is not None:
        staging_ds = ShardedMeshDataset3D(fallback_dataset_dir)
        staging_ds.verify_integrity()
        solved_fallbacks: tuple[ShardedRecord3D, ...] = tuple(staging_ds.iter_records())
    else:
        assert solved_fallbacks_path is not None
        solved_fallbacks = load_solved_fallbacks_json(solved_fallbacks_path)

    hitl_record: HitlSignoffRecord | None = None
    if hitl_signoff_path is not None:
        raw_sig = strict_json_loads(Path(hitl_signoff_path).read_text(encoding="utf-8"))
        if not isinstance(raw_sig, Mapping):
            raise ValueError("HITL signoff file must contain a JSON object")
        hitl_record = HitlSignoffRecord.from_document(raw_sig)

    candidate_path: Path | None = None
    if shadow_candidate_dir is not None:
        candidate_path = Path(shadow_candidate_dir).resolve()
        if not candidate_path.is_dir():
            raise FileNotFoundError(
                f"shadow_candidate_dir does not exist: {candidate_path}"
            )

    def _candidate_adapter(
        active_dir: Path,
        shadow_dir: Path,
        replay_records: Sequence[ShardedRecord3D],
    ) -> dict[str, Any]:
        src = active_dir if candidate_path is None else candidate_path
        if shadow_dir.exists():
            shutil.rmtree(shadow_dir)
        shutil.copytree(src, shadow_dir)
        meta = {
            "adapted_from": str(active_dir),
            "candidate_source": str(src),
            "replay_record_ids": [r.record_id for r in replay_records],
            "replay_count": len(replay_records),
        }
        (shadow_dir / "continual-adapt.json").write_bytes(canonical_json_bytes(meta))
        return meta

    h_active = float(shadow_evaluation["holdout_error_active"])
    h_shadow = float(shadow_evaluation["holdout_error_shadow"])
    f_active = float(shadow_evaluation["fallback_error_active"])
    f_shadow = float(shadow_evaluation["fallback_error_shadow"])

    wd = Path(workdir).resolve()
    expected_shadow = (wd / f"shadow-{cycle_id}").resolve()

    def _spec_evaluator(ckpt_dir: Path, records: Sequence[ShardedRecord3D]) -> float:
        is_shadow = ckpt_dir.resolve() == expected_shadow
        is_holdout = bool(records) and records[0].split is DatasetSplit.HOLDOUT
        if is_holdout:
            return h_shadow if is_shadow else h_active
        return f_shadow if is_shadow else f_active

    ledger = SignedAuditLedger(ledger_path)
    dataset = ShardedMeshDataset3D(dataset_dir)
    loop = ContinualQualificationLoop(
        active_checkpoint_dir=active_checkpoint_dir,
        audit_ledger=ledger,
        dataset=dataset,
        workdir=wd,
        config=config,
    )
    return loop.run_cycle(
        cycle_id,
        solved_fallbacks=solved_fallbacks,
        evaluator=_spec_evaluator,
        adapter=_candidate_adapter,
        hitl_signoff=hitl_record,
    )


__all__ = (
    "CONTINUAL_LOOP_MACHINE",
    "CONTINUAL_LOOP_SCHEMA",
    "ContinualCycleResult",
    "ContinualLoopState",
    "ContinualQualificationConfig",
    "ContinualQualificationLoop",
    "ShadowEvaluationMetrics",
    "load_solved_fallbacks_json",
    "run_continual_cycle_from_spec",
)
