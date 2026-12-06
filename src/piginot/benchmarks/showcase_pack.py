"""Dual-Purpose Open-Data Validation & ShowcasePack contract (W0.5, ADR-207).

Enforces that every FormaMech 2.0 architectural layer (L0-L5) and execution
phase (Phase 0-Phase 3) exits through a reproducible, license-audited
``ShowcasePack`` delivering BOTH:

1. **Rigorous Open-Data Validation:** Quantitative pass/fail gates grounded in
   verified open-source datasets (experimental preferred) with strict ASME V&V 10
   epistemic discipline.
2. **Intuitive End-User Showcase:** Self-contained visual/interactive artifacts
   (HTML Credibility Cards, WebGPU scenes, comparison plots, or agent replays)
   enabling engineers to inspect the innovation in under 30 seconds.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Final

from piginot.benchmarks.external_data import (
    DATASET_REGISTRY,
    ExternalDatasetSpec,
    LicenseTier,
)
from piginot.contracts.canonical import canonical_json_bytes

SHOWCASE_PACK_SCHEMA: Final = "formamech.showcase-pack-report-v1"


class ShowcasePhase(StrEnum):
    """FormaMech 2.0 phased execution gates."""

    PHASE_0 = "phase_0"
    PHASE_1 = "phase_1"
    PHASE_2 = "phase_2"
    PHASE_3 = "phase_3"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_dataset_license_policy(
    dataset_ids: Sequence[str],
    *,
    allow_tier_b_eval: bool = True,
    allow_noncommercial: bool = False,
    for_shipped_weights: bool = False,
) -> tuple[ExternalDatasetSpec, ...]:
    """Resolve and audit ``dataset_ids`` against FormaMech's pure-MIT license firewall."""
    if not dataset_ids:
        raise ValueError(
            "ShowcasePack requires at least one registered open-source dataset"
        )
    resolved: list[ExternalDatasetSpec] = []
    for ds_id in dataset_ids:
        if ds_id not in DATASET_REGISTRY:
            raise KeyError(
                f"unregistered dataset {ds_id!r}; register it in piginot.benchmarks.external_data first"
            )
        spec = DATASET_REGISTRY[ds_id]
        if spec.license_tier is LicenseTier.TIER_C_NONCOMMERCIAL_OPT_IN:
            if for_shipped_weights or not allow_noncommercial:
                raise PermissionError(
                    f"dataset {ds_id!r} is Tier C ({spec.license_name}) and refused by default"
                )
        if spec.license_tier is LicenseTier.TIER_B_EVAL_ONLY_SHAREALIKE:
            if for_shipped_weights:
                raise PermissionError(
                    f"dataset {ds_id!r} is Tier B ShareAlike ({spec.license_name}) and cannot train shipped weights"
                )
            if not allow_tier_b_eval:
                raise PermissionError(
                    f"dataset {ds_id!r} is Tier B ({spec.license_name}) and disallowed by caller policy"
                )
        resolved.append(spec)
    return tuple(resolved)


@dataclass(frozen=True, slots=True)
class ValidationCheckResult:
    """One quantitative open-data validation gate check inside a ShowcasePack."""

    check_id: str
    description: str
    passed: bool
    metric_name: str
    metric_value: float | str | bool
    threshold: str
    epistemic_scope: str

    def document(self) -> dict[str, Any]:
        return {
            "check_id": self.check_id,
            "description": self.description,
            "passed": self.passed,
            "metric_name": self.metric_name,
            "metric_value": self.metric_value,
            "threshold": self.threshold,
            "epistemic_scope": self.epistemic_scope,
        }


@dataclass(frozen=True, slots=True)
class ShowcaseArtifactRecord:
    """One verifiable end-user showcase deliverable emitted by a ShowcasePack."""

    artifact_id: str
    kind: str
    relative_path: str
    sha256: str
    bytes: int
    title: str
    how_to_view: str

    @classmethod
    def from_file(
        cls,
        *,
        artifact_id: str,
        kind: str,
        file_path: Path,
        root_dir: Path,
        title: str,
        how_to_view: str,
    ) -> ShowcaseArtifactRecord:
        resolved = file_path.resolve()
        rel = resolved.relative_to(root_dir.resolve()).as_posix()
        return cls(
            artifact_id=artifact_id,
            kind=kind,
            relative_path=rel,
            sha256=_sha256_file(resolved),
            bytes=resolved.stat().st_size,
            title=title,
            how_to_view=how_to_view,
        )

    def document(self) -> dict[str, Any]:
        return {
            "artifact_id": self.artifact_id,
            "kind": self.kind,
            "relative_path": self.relative_path,
            "sha256": self.sha256,
            "bytes": self.bytes,
            "title": self.title,
            "how_to_view": self.how_to_view,
        }


@dataclass(frozen=True, slots=True)
class ShowcasePackReport:
    """Canonical RFC 8785 report binding Validation Gate + End-User Showcase outputs."""

    pack_id: str
    phase: ShowcasePhase
    layers_covered: tuple[str, ...]
    title: str
    datasets: tuple[ExternalDatasetSpec, ...]
    validation_checks: tuple[ValidationCheckResult, ...]
    showcase_artifacts: tuple[ShowcaseArtifactRecord, ...]
    created_utc: str = field(
        default_factory=lambda: datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    )
    notes: tuple[str, ...] = ()

    @property
    def all_checks_passed(self) -> bool:
        return bool(self.validation_checks) and all(
            c.passed for c in self.validation_checks
        )

    @property
    def gate_passed(self) -> bool:
        return self.all_checks_passed and bool(self.showcase_artifacts)

    def unsigned_document(self) -> dict[str, Any]:
        return {
            "schema": SHOWCASE_PACK_SCHEMA,
            "pack_id": self.pack_id,
            "phase": self.phase.value,
            "layers_covered": list(self.layers_covered),
            "title": self.title,
            "created_utc": self.created_utc,
            "all_checks_passed": self.all_checks_passed,
            "showcase_artifact_count": len(self.showcase_artifacts),
            "gate_passed": self.gate_passed,
            "datasets": [d.document() for d in self.datasets],
            "validation_checks": [c.document() for c in self.validation_checks],
            "showcase_artifacts": [a.document() for a in self.showcase_artifacts],
            "notes": list(self.notes),
        }

    @property
    def receipt_sha256(self) -> str:
        return _sha256_bytes(canonical_json_bytes(self.unsigned_document()))

    def document(self) -> dict[str, Any]:
        doc = self.unsigned_document()
        doc["receipt_sha256"] = self.receipt_sha256
        return doc

    def write_summary(self, output_dir: Path | str) -> tuple[Path, Path]:
        """Write canonical JSON report + human-readable Markdown summary."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        doc = self.document()
        json_path = out / f"{self.pack_id}_report.json"
        json_path.write_bytes(canonical_json_bytes(doc) + b"\n")

        lines = [
            f"# {self.title}",
            "",
            f"- **Pack ID:** `{self.pack_id}` (`{self.phase.value}`)",
            f"- **Layers Covered:** `{', '.join(self.layers_covered)}`",
            f"- **Dual-Purpose Gate Status:** `{'PASS' if self.gate_passed else 'FAIL'}`",
            f"- **RFC 8785 Receipt SHA-256:** `{self.receipt_sha256}`",
            "",
            "## Open-Source Datasets Audited",
            "| Dataset | License | Tier | Source |",
            "| :--- | :--- | :--- | :--- |",
        ]
        for ds in self.datasets:
            lines.append(
                f"| {ds.title} | `{ds.license_name}` | `{ds.license_tier.value}` | {ds.url} |"
            )
        lines.extend(
            [
                "",
                "## Purpose 1 — Validation Gate Checks",
                "| Check | Status | Metric | Threshold | Epistemic Scope |",
                "| :--- | :---: | :--- | :--- | :--- |",
            ]
        )
        for chk in self.validation_checks:
            status = "PASS" if chk.passed else "FAIL"
            lines.append(
                f"| `{chk.check_id}` ({chk.description}) | **{status}** | "
                f"`{chk.metric_name}={chk.metric_value}` | `{chk.threshold}` | `{chk.epistemic_scope}` |"
            )
        lines.extend(
            [
                "",
                "## Purpose 2 — End-User Showcase Deliverables",
                "| Artifact | Kind | Path | How to Inspect |",
                "| :--- | :--- | :--- | :--- |",
            ]
        )
        for art in self.showcase_artifacts:
            lines.append(
                f"| **{art.title}** | `{art.kind}` | `{art.relative_path}` | {art.how_to_view} |"
            )
        md_path = out / f"{self.pack_id}_summary.md"
        md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return json_path, md_path


def verify_showcase_pack_document(
    document: Mapping[str, Any],
) -> tuple[bool, tuple[str, ...]]:
    """Verify RFC 8785 receipt hash and dual-purpose gate consistency fail-closed."""
    errors: list[str] = []
    if document.get("schema") != SHOWCASE_PACK_SCHEMA:
        errors.append(f"unexpected ShowcasePack schema {document.get('schema')!r}")
    recorded = document.get("receipt_sha256")
    if not isinstance(recorded, str) or len(recorded) != 64:
        errors.append("missing or invalid 64-hex receipt_sha256")
    else:
        unsigned = {k: v for k, v in document.items() if k != "receipt_sha256"}
        computed = _sha256_bytes(canonical_json_bytes(unsigned))
        if computed != recorded:
            errors.append(
                f"receipt_sha256 mismatch (tampered): expected {computed}, got {recorded}"
            )
    checks = document.get("validation_checks")
    artifacts = document.get("showcase_artifacts")
    if not isinstance(checks, list) or not checks:
        errors.append("ShowcasePack requires at least one validation check")
    if not isinstance(artifacts, list) or not artifacts:
        errors.append("ShowcasePack requires at least one end-user showcase artifact")
    return (not errors, tuple(errors))


__all__ = (
    "SHOWCASE_PACK_SCHEMA",
    "ShowcaseArtifactRecord",
    "ShowcasePackReport",
    "ShowcasePhase",
    "ValidationCheckResult",
    "validate_dataset_license_policy",
    "verify_showcase_pack_document",
)
