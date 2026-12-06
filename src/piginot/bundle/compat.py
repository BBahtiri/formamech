"""Backward-compatible bundle loader bridging ``piginot-bundle-v1`` & ``.fmb`` v2.0.

Allows CLI tools, ``formamech-verify``, MCP servers, and downstream runtimes to
inspect and verify legacy ``v0.1–v0.3`` bundles (``piginot-bundle-v1`` and
``foundation-checkpoint-v1``) alongside universal ``formamech-bundle-v2``
directories, single-file ``.fmb`` archives, and OCI image layouts without ever
modifying shipped ``v0.1`` bytes or byte-frozen modules.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Any, Final

from piginot.bundle.fmb_v2 import (
    FMB_MANIFEST_NAME,
    FMB_PASSPORT_PATH,
    FmbArtifactKind,
    FmbIntegrityError,
    FmbManifestV2,
    FmbReasonCode,
    verify_fmb,
    write_fmb_archive,
    write_fmb_directory,
)
from piginot.bundle.manifest import MANIFEST_NAME, verify_bundle
from piginot.contracts.canonical import canonical_json_bytes, strict_json_loads
from piginot.contracts.state_machine import ALLOWED_CLAIM_LEVELS

UNIFIED_BUNDLE_SUMMARY_SCHEMA: Final = "formamech.unified-bundle-summary-v1"
FOUNDATION_MANIFEST_NAME: Final = "foundation_manifest.json"


class BundleFormatVersion(StrEnum):
    """Detected bundle container format version."""

    PIGINOT_V1 = "piginot-bundle-v1"
    FMB_V2_DIRECTORY = "formamech-bundle-v2-dir"
    FMB_V2_ARCHIVE = "formamech-bundle-v2-archive"
    FMB_V2_OCI = "formamech-bundle-v2-oci"
    FOUNDATION_3D_V1 = "formamech-foundation-checkpoint-v1"


@dataclass(frozen=True, slots=True)
class UnifiedBundleSummary:
    """Normalized metadata summary returned across all supported bundle formats."""

    format_version: BundleFormatVersion
    path: str
    name: str
    artifact_kind: str
    claim_level: str
    experimental_validation_tier: str
    manifest_sha256: str
    file_count: int
    total_bytes: int
    has_passport: bool
    has_onnx: bool
    identities: Mapping[str, str]

    def document(self) -> dict[str, Any]:
        return {
            "schema": UNIFIED_BUNDLE_SUMMARY_SCHEMA,
            "format_version": self.format_version.value,
            "path": self.path,
            "name": self.name,
            "artifact_kind": self.artifact_kind,
            "claim_level": self.claim_level,
            "experimental_validation_tier": self.experimental_validation_tier,
            "manifest_sha256": self.manifest_sha256,
            "file_count": self.file_count,
            "total_bytes": self.total_bytes,
            "has_passport": self.has_passport,
            "has_onnx": self.has_onnx,
            "identities": dict(sorted(self.identities.items())),
        }


def detect_bundle_format(path: Path | str) -> BundleFormatVersion:
    """Detect whether ``path`` is a v1 bundle, v2 ``.fmb`` (dir/archive/OCI), or 3D checkpoint."""
    target = Path(path)
    if target.is_file():
        return BundleFormatVersion.FMB_V2_ARCHIVE
    if target.is_dir():
        if (target / "oci-layout").is_file() and (target / "index.json").is_file():
            return BundleFormatVersion.FMB_V2_OCI
        if (target / FMB_MANIFEST_NAME).is_file():
            return BundleFormatVersion.FMB_V2_DIRECTORY
        if (target / MANIFEST_NAME).is_file():
            return BundleFormatVersion.PIGINOT_V1
        if (target / FOUNDATION_MANIFEST_NAME).is_file():
            return BundleFormatVersion.FOUNDATION_3D_V1
    raise FmbIntegrityError(
        (FmbReasonCode.MANIFEST_MISSING,),
        f"cannot detect FormaMech bundle format at {target}",
    )


def _verify_legacy_foundation_3d(
    directory: Path,
) -> tuple[UnifiedBundleSummary, dict[str, bytes]]:
    mpath = directory / FOUNDATION_MANIFEST_NAME
    raw_manifest = mpath.read_bytes()
    parsed = strict_json_loads(raw_manifest)
    if (
        not isinstance(parsed, dict)
        or parsed.get("schema") != "formamech.foundation-checkpoint-v1"
    ):
        raise FmbIntegrityError(
            (FmbReasonCode.MANIFEST_INVALID,),
            f"invalid legacy foundation checkpoint manifest: {mpath}",
        )
    claim_level = str(parsed.get("claim_level", "NOT_VERIFIED"))
    if claim_level not in ALLOWED_CLAIM_LEVELS:
        raise FmbIntegrityError(
            (FmbReasonCode.CLAIM_LEVEL_INVALID,),
            f"illegal claim_level {claim_level!r}",
        )
    wpath = directory / "weights.safetensors"
    if not wpath.is_file():
        raise FmbIntegrityError((FmbReasonCode.FILE_MISSING,), "weights.safetensors")
    w_bytes = wpath.read_bytes()
    if hashlib.sha256(w_bytes).hexdigest() != str(parsed.get("weights_sha256", "")):
        raise FmbIntegrityError(
            (FmbReasonCode.FILE_HASH_MISMATCH,), "weights.safetensors"
        )
    contents: dict[str, bytes] = {
        FOUNDATION_MANIFEST_NAME: raw_manifest,
        "weights.safetensors": w_bytes,
    }
    ood_sha = parsed.get("ood_detector_sha256")
    if ood_sha is not None:
        ood_path = directory / "ood_detector.json"
        if not ood_path.is_file():
            raise FmbIntegrityError((FmbReasonCode.FILE_MISSING,), "ood_detector.json")
        ood_bytes = ood_path.read_bytes()
        if hashlib.sha256(ood_bytes).hexdigest() != str(ood_sha):
            raise FmbIntegrityError(
                (FmbReasonCode.FILE_HASH_MISMATCH,), "ood_detector.json"
            )
        contents["ood_detector.json"] = ood_bytes

    manifest_sha = hashlib.sha256(canonical_json_bytes(parsed)).hexdigest()
    summary = UnifiedBundleSummary(
        format_version=BundleFormatVersion.FOUNDATION_3D_V1,
        path=str(directory),
        name=str(parsed.get("checkpoint_id", directory.name)),
        artifact_kind=FmbArtifactKind.OPERATOR_3D.value,
        claim_level=claim_level,
        experimental_validation_tier="UNVALIDATED",
        manifest_sha256=manifest_sha,
        file_count=len(contents),
        total_bytes=sum(len(v) for v in contents.values()),
        has_passport=False,
        has_onnx=False,
        identities=MappingProxyType(
            {
                "architecture_id": str(parsed.get("architecture_id", "")),
                "weights_sha256": str(parsed.get("weights_sha256", "")),
            }
        ),
    )
    return summary, contents


def verify_any_bundle(
    path: Path | str,
) -> tuple[UnifiedBundleSummary, dict[str, bytes]]:
    """Verify any supported FormaMech v1 or v2 bundle container fail-closed."""
    target = Path(path)
    fmt = detect_bundle_format(target)
    if fmt is BundleFormatVersion.PIGINOT_V1:
        v1_manifest, contents = verify_bundle(target)
        summary = UnifiedBundleSummary(
            format_version=fmt,
            path=str(target),
            name=v1_manifest.name,
            artifact_kind=FmbArtifactKind.OPERATOR_2D.value,
            claim_level=v1_manifest.claim_level,
            experimental_validation_tier="UNVALIDATED",
            manifest_sha256=v1_manifest.manifest_sha256,
            file_count=len(v1_manifest.files),
            total_bytes=sum(entry.bytes for entry in v1_manifest.files.values()),
            has_passport=False,
            has_onnx=any(p.endswith(".onnx") for p in v1_manifest.files),
            identities=v1_manifest.identities,
        )
        return summary, contents

    if fmt is BundleFormatVersion.FOUNDATION_3D_V1:
        return _verify_legacy_foundation_3d(target)

    v2_manifest, contents = verify_fmb(target)
    summary = UnifiedBundleSummary(
        format_version=fmt,
        path=str(target),
        name=v2_manifest.name,
        artifact_kind=v2_manifest.artifact_kind.value,
        claim_level=v2_manifest.claim_level,
        experimental_validation_tier=v2_manifest.experimental_validation_tier,
        manifest_sha256=v2_manifest.manifest_sha256,
        file_count=len(v2_manifest.files),
        total_bytes=sum(entry.bytes for entry in v2_manifest.files.values()),
        has_passport=FMB_PASSPORT_PATH in v2_manifest.files,
        has_onnx=any(p.endswith(".onnx") for p in v2_manifest.files),
        identities=v2_manifest.identities,
    )
    return summary, contents


def wrap_v1_as_fmb_v2(
    v1_bundle_dir: Path | str,
    destination: Path | str,
    *,
    archive: bool = True,
    version: str = "1.0.0",
    passport_bytes: bytes | None = None,
    created_utc: str | None = None,
) -> FmbManifestV2:
    """Non-destructively wrap a verified ``piginot-bundle-v1`` into ``.fmb`` v2.0.

    Preserves every byte of the source v1 bundle under ``legacy_v1/`` (including
    its original ``bundle.json``) and binds ``legacy_v1_manifest_sha256`` into
    the v2 manifest identities.
    """
    src = Path(v1_bundle_dir)
    v1_manifest, contents = verify_bundle(src)
    payloads: dict[str, bytes] = {
        f"legacy_v1/{MANIFEST_NAME}": (src / MANIFEST_NAME).read_bytes()
    }
    for rel, raw in contents.items():
        payloads[f"legacy_v1/{rel}"] = raw
    if passport_bytes is not None:
        payloads[FMB_PASSPORT_PATH] = passport_bytes

    identities = dict(v1_manifest.identities)
    identities["legacy_v1_manifest_sha256"] = v1_manifest.manifest_sha256
    identities["legacy_v1_format"] = v1_manifest.format

    stamp = created_utc or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    writer = write_fmb_archive if archive else write_fmb_directory
    return writer(
        destination,
        payloads,
        name=v1_manifest.name,
        version=version,
        artifact_kind=FmbArtifactKind.OPERATOR_2D,
        created_utc=stamp,
        claim_level=v1_manifest.claim_level,
        experimental_validation_tier="UNVALIDATED",
        identities=identities,
    )


__all__ = (
    "UNIFIED_BUNDLE_SUMMARY_SCHEMA",
    "BundleFormatVersion",
    "UnifiedBundleSummary",
    "detect_bundle_format",
    "verify_any_bundle",
    "wrap_v1_as_fmb_v2",
)
