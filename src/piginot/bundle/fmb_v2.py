"""Universal FormaMech Model Bundle v2.0 (``.fmb``) container & OCI layout (ADR-203).

Unifies 2D operators, 3D surface/CANTO operators, polyconvex neural materials
(``PANN``), stateful Generalized Standard Materials (``GSM``), LoRA adapters,
and Credibility Passports into one pure-MIT, deterministic, content-addressed
artifact container supporting three lossless physical encodings:

1. **Unpacked directory** containing ``fmb.manifest.json`` + hashed payload files.
2. **Single-file ``.fmb`` archive** (deterministic ZIP with fixed UTC timestamp,
   sorted entries, normalized permissions, and zip-slip / symlink refusal).
3. **OCI Image Layout v1.0.0** (``oci-layout``, ``index.json``, ``blobs/sha256/*``)
   for zero-ops distribution over OCI registries (GHCR, ORAS, Hugging Face).

Package isolation: strictly Python standard library + :mod:`piginot.contracts`
(zero NumPy, PyTorch, FEM, network, subprocess, or pickle imports; preserves all
S15 bundle anti-scope guarantees).
"""

from __future__ import annotations

import hashlib
import io
import os
import stat
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from enum import StrEnum
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any, Final

from piginot.contracts.canonical import canonical_json_bytes, strict_json_loads
from piginot.contracts.state_machine import ALLOWED_CLAIM_LEVELS

FMB_V2_FORMAT: Final = "formamech-bundle-v2"
FMB_MANIFEST_NAME: Final = "fmb.manifest.json"
FMB_PASSPORT_PATH: Final = "passport.jsonld"
FMB_FIXED_ZIP_TIME: Final[tuple[int, int, int, int, int, int]] = (2026, 1, 1, 0, 0, 0)

OCI_IMAGE_LAYOUT_VERSION: Final = "1.0.0"
OCI_INDEX_MEDIA_TYPE: Final = "application/vnd.oci.image.index.v1+json"
OCI_MANIFEST_MEDIA_TYPE: Final = "application/vnd.oci.image.manifest.v1+json"
FMB_OCI_CONFIG_MEDIA_TYPE: Final = "application/vnd.formamech.fmb.config.v2+json"
FMB_OCI_LAYER_MEDIA_TYPE: Final = "application/vnd.formamech.fmb.archive.v2+zip"

ALLOWED_EXPERIMENTAL_TIERS: Final[frozenset[str]] = frozenset(
    {
        "UNVALIDATED",
        "COUPON_CALIBRATED",
        "HOLDOUT_EXPERIMENTALLY_VALIDATED",
    }
)


class FmbArtifactKind(StrEnum):
    """Canonical artifact categories packaged inside ``.fmb`` v2.0 containers."""

    OPERATOR_2D = "OPERATOR_2D"
    OPERATOR_3D = "OPERATOR_3D"
    CANTO_NURBS_3D = "CANTO_NURBS_3D"
    MATERIAL_PANN = "MATERIAL_PANN"
    MATERIAL_GSM = "MATERIAL_GSM"
    LORA_ADAPTER = "LORA_ADAPTER"
    MULTIPHYSICS_3D = "MULTIPHYSICS_3D"
    ROBOTICS_TWIN = "ROBOTICS_TWIN"
    STUDY_DOSSIER = "STUDY_DOSSIER"


class FmbReasonCode(StrEnum):
    """Stable fail-closed refusal codes for ``.fmb`` v2.0 integrity verification."""

    MANIFEST_MISSING = "FMB_MANIFEST_MISSING"
    MANIFEST_INVALID = "FMB_MANIFEST_INVALID"
    MANIFEST_HASH_MISMATCH = "FMB_MANIFEST_HASH_MISMATCH"
    FILE_MISSING = "FMB_FILE_MISSING"
    FILE_HASH_MISMATCH = "FMB_FILE_HASH_MISMATCH"
    FILE_SIZE_MISMATCH = "FMB_FILE_SIZE_MISMATCH"
    UNLISTED_FILE = "FMB_UNLISTED_FILE"
    UNSAFE_PATH = "FMB_UNSAFE_PATH"
    ARCHIVE_INVALID = "FMB_ARCHIVE_INVALID"
    CLAIM_LEVEL_INVALID = "FMB_CLAIM_LEVEL_INVALID"
    EXPERIMENTAL_TIER_INVALID = "FMB_EXPERIMENTAL_TIER_INVALID"
    OCI_LAYOUT_INVALID = "FMB_OCI_LAYOUT_INVALID"


class FmbIntegrityError(ValueError):
    """Raised fail-closed whenever an ``.fmb`` container fails verification."""

    def __init__(self, reason_codes: tuple[FmbReasonCode, ...], detail: str) -> None:
        self.reason_codes = tuple(sorted(set(reason_codes)))
        super().__init__(
            f"{', '.join(code.value for code in self.reason_codes)}: {detail}"
        )


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _safe_relative_path(path: str) -> str:
    candidate = PurePosixPath(path)
    if (
        not path
        or "\\" in path
        or candidate.is_absolute()
        or any(part in ("", ".", "..") for part in candidate.parts)
        or str(candidate) != path
        or path == FMB_MANIFEST_NAME
    ):
        raise FmbIntegrityError((FmbReasonCode.UNSAFE_PATH,), path)
    return path


def _validate_claim_and_experimental_tiers(
    claim_level: str, experimental_validation_tier: str
) -> None:
    if claim_level not in ALLOWED_CLAIM_LEVELS:
        raise FmbIntegrityError(
            (FmbReasonCode.CLAIM_LEVEL_INVALID,),
            f"illegal claim_level {claim_level!r}; allowed: {sorted(ALLOWED_CLAIM_LEVELS)}",
        )
    if experimental_validation_tier not in ALLOWED_EXPERIMENTAL_TIERS:
        raise FmbIntegrityError(
            (FmbReasonCode.EXPERIMENTAL_TIER_INVALID,),
            f"illegal experimental_validation_tier {experimental_validation_tier!r}; "
            f"allowed: {sorted(ALLOWED_EXPERIMENTAL_TIERS)}",
        )


def _infer_media_type(rel_path: str) -> str:
    lower = rel_path.lower()
    if lower.endswith(".jsonld"):
        return "application/ld+json"
    if lower.endswith(".json"):
        return "application/json"
    if lower.endswith(".safetensors"):
        return "application/vnd.safetensors"
    if lower.endswith(".onnx"):
        return "application/vnd.onnx"
    if lower.endswith(".step") or lower.endswith(".stp"):
        return "model/step"
    if lower.endswith(".fmu"):
        return "application/vnd.fmi.fmu+zip"
    if lower.endswith(".c") or lower.endswith(".h"):
        return "text/x-c"
    if lower.endswith(".md"):
        return "text/markdown"
    if lower.endswith(".html"):
        return "text/html"
    if lower.endswith(".xml") or lower.endswith(".reqif"):
        return "application/xml"
    return "application/octet-stream"


@dataclass(frozen=True, slots=True)
class FmbFileEntry:
    """Verified inventory record for one payload file inside an ``.fmb`` container."""

    sha256: str
    bytes: int
    media_type: str = "application/octet-stream"


@dataclass(frozen=True, slots=True)
class FmbManifestV2:
    """Immutable canonical manifest of one FormaMech Model Bundle v2.0."""

    format: str
    name: str
    version: str
    artifact_kind: FmbArtifactKind
    created_utc: str
    claim_level: str
    experimental_validation_tier: str
    identities: Mapping[str, str]
    files: Mapping[str, FmbFileEntry]
    manifest_sha256: str = field(default="")

    def document(self) -> dict[str, Any]:
        """Return canonical JSON representation omitting ``manifest_sha256``."""
        return {
            "format": self.format,
            "name": self.name,
            "version": self.version,
            "artifact_kind": self.artifact_kind.value,
            "created_utc": self.created_utc,
            "claim_level": self.claim_level,
            "experimental_validation_tier": self.experimental_validation_tier,
            "identities": dict(sorted(self.identities.items())),
            "files": {
                path: {
                    "sha256": entry.sha256,
                    "bytes": entry.bytes,
                    "media_type": entry.media_type,
                }
                for path, entry in sorted(self.files.items())
            },
        }


def fmb_manifest_hash(manifest: FmbManifestV2) -> str:
    """Compute canonical RFC 8785 SHA-256 of ``manifest`` without ``manifest_sha256``."""
    return _sha256_bytes(canonical_json_bytes(manifest.document()))


def _build_manifest_and_payloads(
    files: Mapping[str, bytes],
    *,
    name: str,
    version: str,
    artifact_kind: FmbArtifactKind | str,
    created_utc: str,
    claim_level: str,
    experimental_validation_tier: str,
    identities: Mapping[str, str] | None,
    media_types: Mapping[str, str] | None,
) -> tuple[FmbManifestV2, dict[str, bytes], bytes]:
    if not isinstance(name, str) or not name.strip():
        raise FmbIntegrityError(
            (FmbReasonCode.MANIFEST_INVALID,), "name must be non-empty"
        )
    if not isinstance(version, str) or not version.strip():
        raise FmbIntegrityError(
            (FmbReasonCode.MANIFEST_INVALID,), "version must be non-empty"
        )
    if not isinstance(created_utc, str) or not created_utc.strip():
        raise FmbIntegrityError(
            (FmbReasonCode.MANIFEST_INVALID,), "created_utc must be non-empty"
        )
    try:
        kind = FmbArtifactKind(artifact_kind)
    except ValueError as exc:
        raise FmbIntegrityError(
            (FmbReasonCode.MANIFEST_INVALID,),
            f"unsupported artifact_kind {artifact_kind!r}",
        ) from exc
    _validate_claim_and_experimental_tiers(claim_level, experimental_validation_tier)

    clean_identities: dict[str, str] = {}
    if identities is not None:
        for k, v in identities.items():
            if not isinstance(k, str) or not isinstance(v, str):
                raise FmbIntegrityError(
                    (FmbReasonCode.MANIFEST_INVALID,),
                    "identities must map strings to strings",
                )
            clean_identities[k] = v

    mt_map = {} if media_types is None else dict(media_types)
    clean_files: dict[str, bytes] = {}
    entries: dict[str, FmbFileEntry] = {}
    for raw_path, payload in files.items():
        if not isinstance(payload, (bytes, bytearray)):
            raise FmbIntegrityError(
                (FmbReasonCode.MANIFEST_INVALID,),
                f"payload for {raw_path!r} must be bytes",
            )
        rel = _safe_relative_path(raw_path)
        raw_bytes = bytes(payload)
        clean_files[rel] = raw_bytes
        entries[rel] = FmbFileEntry(
            sha256=_sha256_bytes(raw_bytes),
            bytes=len(raw_bytes),
            media_type=str(mt_map.get(rel, _infer_media_type(rel))),
        )

    manifest = FmbManifestV2(
        format=FMB_V2_FORMAT,
        name=name,
        version=version,
        artifact_kind=kind,
        created_utc=created_utc,
        claim_level=claim_level,
        experimental_validation_tier=experimental_validation_tier,
        identities=MappingProxyType(clean_identities),
        files=MappingProxyType(entries),
    )
    digest = fmb_manifest_hash(manifest)
    signed_manifest = replace(manifest, manifest_sha256=digest)
    doc = signed_manifest.document()
    doc["manifest_sha256"] = digest
    manifest_bytes = canonical_json_bytes(doc)
    return signed_manifest, clean_files, manifest_bytes


def _parse_fmb_manifest(raw: bytes) -> FmbManifestV2:
    try:
        parsed_raw = strict_json_loads(raw)
        if not isinstance(parsed_raw, dict):
            raise ValueError("manifest must be a JSON object")
        parsed: dict[str, Any] = parsed_raw
        expected = {
            "format",
            "name",
            "version",
            "artifact_kind",
            "created_utc",
            "claim_level",
            "experimental_validation_tier",
            "identities",
            "files",
            "manifest_sha256",
        }
        if set(parsed) != expected:
            raise ValueError("manifest keys differ from formamech-bundle-v2 schema")
        if parsed["format"] != FMB_V2_FORMAT:
            raise ValueError(f"unsupported bundle format {parsed['format']!r}")
        for key in (
            "name",
            "version",
            "artifact_kind",
            "created_utc",
            "claim_level",
            "experimental_validation_tier",
            "manifest_sha256",
        ):
            if not isinstance(parsed[key], str) or not parsed[key].strip():
                raise ValueError(f"{key} must be non-empty string")
        kind = FmbArtifactKind(parsed["artifact_kind"])
        _validate_claim_and_experimental_tiers(
            parsed["claim_level"], parsed["experimental_validation_tier"]
        )
        identities = parsed["identities"]
        if not isinstance(identities, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in identities.items()
        ):
            raise ValueError("identities must map strings to strings")
        raw_files = parsed["files"]
        if not isinstance(raw_files, dict):
            raise ValueError("files must be a JSON object")
        entries: dict[str, FmbFileEntry] = {}
        for path, entry in raw_files.items():
            if not isinstance(entry, dict) or set(entry) != {
                "sha256",
                "bytes",
                "media_type",
            }:
                raise ValueError(f"file entry {path!r} is malformed")
            digest = entry["sha256"]
            size = entry["bytes"]
            mtype = entry["media_type"]
            if not isinstance(digest, str) or len(digest) != 64:
                raise ValueError(f"file entry {path!r} invalid sha256")
            if isinstance(size, bool) or not isinstance(size, int) or size < 0:
                raise ValueError(f"file entry {path!r} invalid byte size")
            if not isinstance(mtype, str) or not mtype.strip():
                raise ValueError(f"file entry {path!r} invalid media_type")
            entries[_safe_relative_path(path)] = FmbFileEntry(
                sha256=digest, bytes=size, media_type=mtype
            )
    except FmbIntegrityError:
        raise
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        raise FmbIntegrityError((FmbReasonCode.MANIFEST_INVALID,), str(exc)) from exc

    manifest = FmbManifestV2(
        format=parsed["format"],
        name=parsed["name"],
        version=parsed["version"],
        artifact_kind=kind,
        created_utc=parsed["created_utc"],
        claim_level=parsed["claim_level"],
        experimental_validation_tier=parsed["experimental_validation_tier"],
        identities=MappingProxyType(dict(identities)),
        files=MappingProxyType(entries),
        manifest_sha256=parsed["manifest_sha256"],
    )
    if fmb_manifest_hash(manifest) != manifest.manifest_sha256:
        raise FmbIntegrityError(
            (FmbReasonCode.MANIFEST_HASH_MISMATCH,), "manifest content changed"
        )
    canonical_doc = manifest.document()
    canonical_doc["manifest_sha256"] = manifest.manifest_sha256
    if canonical_json_bytes(canonical_doc) != raw:
        raise FmbIntegrityError(
            (FmbReasonCode.MANIFEST_HASH_MISMATCH,), "manifest is not canonical"
        )
    return manifest


def write_fmb_directory(
    directory: Path | str,
    files: Mapping[str, bytes],
    *,
    name: str,
    version: str = "1.0.0",
    artifact_kind: FmbArtifactKind | str = FmbArtifactKind.OPERATOR_3D,
    created_utc: str,
    claim_level: str = "NOT_VERIFIED",
    experimental_validation_tier: str = "UNVALIDATED",
    identities: Mapping[str, str] | None = None,
    media_types: Mapping[str, str] | None = None,
) -> FmbManifestV2:
    """Write a hash-closed ``.fmb`` v2.0 directory; refuses to overwrite existing path."""
    target_dir = Path(directory)
    if target_dir.exists():
        raise FileExistsError(f"fmb destination already exists: {target_dir}")
    manifest, clean_files, manifest_bytes = _build_manifest_and_payloads(
        files,
        name=name,
        version=version,
        artifact_kind=artifact_kind,
        created_utc=created_utc,
        claim_level=claim_level,
        experimental_validation_tier=experimental_validation_tier,
        identities=identities,
        media_types=media_types,
    )
    target_dir.mkdir(parents=True)
    for rel, payload in sorted(clean_files.items()):
        out = target_dir / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(payload)
    (target_dir / FMB_MANIFEST_NAME).write_bytes(manifest_bytes)
    return manifest


def build_deterministic_fmb_bytes(
    files: Mapping[str, bytes],
    *,
    name: str,
    version: str = "1.0.0",
    artifact_kind: FmbArtifactKind | str = FmbArtifactKind.OPERATOR_3D,
    created_utc: str,
    claim_level: str = "NOT_VERIFIED",
    experimental_validation_tier: str = "UNVALIDATED",
    identities: Mapping[str, str] | None = None,
    media_types: Mapping[str, str] | None = None,
) -> tuple[FmbManifestV2, bytes]:
    """Serialize a deterministic single-file ``.fmb`` ZIP archive in memory."""
    manifest, clean_files, manifest_bytes = _build_manifest_and_payloads(
        files,
        name=name,
        version=version,
        artifact_kind=artifact_kind,
        created_utc=created_utc,
        claim_level=claim_level,
        experimental_validation_tier=experimental_validation_tier,
        identities=identities,
        media_types=media_types,
    )
    buf = io.BytesIO()
    all_entries: list[tuple[str, bytes]] = [(FMB_MANIFEST_NAME, manifest_bytes)]
    all_entries.extend(sorted(clean_files.items()))
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for arcname, payload in all_entries:
            info = zipfile.ZipInfo(filename=arcname, date_time=FMB_FIXED_ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3  # Unix permissions for deterministic archives
            info.external_attr = (stat.S_IFREG | 0o644) << 16
            zf.writestr(info, payload)
    return manifest, buf.getvalue()


def write_fmb_archive(
    archive_path: Path | str,
    files: Mapping[str, bytes],
    *,
    name: str,
    version: str = "1.0.0",
    artifact_kind: FmbArtifactKind | str = FmbArtifactKind.OPERATOR_3D,
    created_utc: str,
    claim_level: str = "NOT_VERIFIED",
    experimental_validation_tier: str = "UNVALIDATED",
    identities: Mapping[str, str] | None = None,
    media_types: Mapping[str, str] | None = None,
) -> FmbManifestV2:
    """Write a deterministic single-file ``.fmb`` archive; refuses to overwrite."""
    out = Path(archive_path)
    if out.exists():
        raise FileExistsError(f"fmb archive already exists: {out}")
    manifest, raw_zip = build_deterministic_fmb_bytes(
        files,
        name=name,
        version=version,
        artifact_kind=artifact_kind,
        created_utc=created_utc,
        claim_level=claim_level,
        experimental_validation_tier=experimental_validation_tier,
        identities=identities,
        media_types=media_types,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(raw_zip)
    return manifest


def verify_fmb_directory(
    directory: Path | str,
) -> tuple[FmbManifestV2, dict[str, bytes]]:
    """Verify every byte of an unpacked ``.fmb`` v2.0 directory."""
    root = Path(directory)
    manifest_path = root / FMB_MANIFEST_NAME
    if not manifest_path.is_file() or manifest_path.is_symlink():
        raise FmbIntegrityError((FmbReasonCode.MANIFEST_MISSING,), str(manifest_path))
    manifest = _parse_fmb_manifest(manifest_path.read_bytes())

    reasons: list[FmbReasonCode] = []
    details: list[str] = []
    contents: dict[str, bytes] = {}
    for rel, entry in manifest.files.items():
        target = root / rel
        if not target.is_file() or target.is_symlink():
            reasons.append(FmbReasonCode.FILE_MISSING)
            details.append(rel)
            continue
        payload = target.read_bytes()
        if len(payload) != entry.bytes:
            reasons.append(FmbReasonCode.FILE_SIZE_MISMATCH)
            details.append(rel)
        if _sha256_bytes(payload) != entry.sha256:
            reasons.append(FmbReasonCode.FILE_HASH_MISMATCH)
            details.append(rel)
        contents[rel] = payload

    listed = set(manifest.files) | {FMB_MANIFEST_NAME}
    for walk_root, dirs, names in os.walk(root):
        for item in (*names, *dirs):
            full = Path(walk_root, item)
            rel = full.relative_to(root).as_posix()
            if full.is_symlink():
                reasons.append(FmbReasonCode.UNSAFE_PATH)
                details.append(rel)
            elif full.is_file() and rel not in listed:
                reasons.append(FmbReasonCode.UNLISTED_FILE)
                details.append(rel)

    if reasons:
        raise FmbIntegrityError(tuple(reasons), ", ".join(sorted(set(details))))
    return manifest, contents


def verify_fmb_archive_bytes(raw_zip: bytes) -> tuple[FmbManifestV2, dict[str, bytes]]:
    """Verify every byte of an in-memory ``.fmb`` ZIP archive."""
    try:
        zf = zipfile.ZipFile(io.BytesIO(raw_zip), mode="r")
    except zipfile.BadZipFile as exc:
        raise FmbIntegrityError((FmbReasonCode.ARCHIVE_INVALID,), str(exc)) from exc

    with zf:
        infos = zf.infolist()
        seen: set[str] = set()
        raw_map: dict[str, bytes] = {}
        reasons: list[FmbReasonCode] = []
        details: list[str] = []

        for info in infos:
            if info.is_dir():
                continue
            name = info.filename
            if name in seen:
                reasons.append(FmbReasonCode.ARCHIVE_INVALID)
                details.append(f"duplicate:{name}")
                continue
            seen.add(name)
            mode = (info.external_attr >> 16) & 0o170000
            if mode == stat.S_IFLNK:
                reasons.append(FmbReasonCode.UNSAFE_PATH)
                details.append(f"symlink:{name}")
                continue
            if name != FMB_MANIFEST_NAME:
                try:
                    _safe_relative_path(name)
                except FmbIntegrityError:
                    reasons.append(FmbReasonCode.UNSAFE_PATH)
                    details.append(name)
                    continue
            raw_map[name] = zf.read(info)

        if reasons:
            raise FmbIntegrityError(tuple(reasons), ", ".join(sorted(set(details))))
        if FMB_MANIFEST_NAME not in raw_map:
            raise FmbIntegrityError(
                (FmbReasonCode.MANIFEST_MISSING,), FMB_MANIFEST_NAME
            )

        manifest = _parse_fmb_manifest(raw_map[FMB_MANIFEST_NAME])
        contents: dict[str, bytes] = {}
        for rel, entry in manifest.files.items():
            if rel not in raw_map:
                reasons.append(FmbReasonCode.FILE_MISSING)
                details.append(rel)
                continue
            payload = raw_map[rel]
            if len(payload) != entry.bytes:
                reasons.append(FmbReasonCode.FILE_SIZE_MISMATCH)
                details.append(rel)
            if _sha256_bytes(payload) != entry.sha256:
                reasons.append(FmbReasonCode.FILE_HASH_MISMATCH)
                details.append(rel)
            contents[rel] = payload

        listed = set(manifest.files) | {FMB_MANIFEST_NAME}
        for name in sorted(raw_map):
            if name not in listed:
                reasons.append(FmbReasonCode.UNLISTED_FILE)
                details.append(name)

        if reasons:
            raise FmbIntegrityError(tuple(reasons), ", ".join(sorted(set(details))))
        return manifest, contents


def verify_fmb_archive(
    archive_path: Path | str,
) -> tuple[FmbManifestV2, dict[str, bytes]]:
    """Verify every byte of a single-file ``.fmb`` ZIP archive on disk."""
    path = Path(archive_path)
    if not path.is_file() or path.is_symlink():
        raise FmbIntegrityError((FmbReasonCode.ARCHIVE_INVALID,), str(path))
    return verify_fmb_archive_bytes(path.read_bytes())


def export_fmb_oci_layout(
    source_fmb: Path | str,
    oci_dir: Path | str,
    *,
    tag: str | None = None,
) -> dict[str, Any]:
    """Export a verified ``.fmb`` archive or directory into an OCI Image Layout v1.0.0."""
    out_dir = Path(oci_dir)
    if out_dir.exists():
        raise FileExistsError(f"OCI layout destination already exists: {out_dir}")
    src = Path(source_fmb)
    if src.is_dir():
        manifest, contents = verify_fmb_directory(src)
        _, layer_bytes = build_deterministic_fmb_bytes(
            contents,
            name=manifest.name,
            version=manifest.version,
            artifact_kind=manifest.artifact_kind,
            created_utc=manifest.created_utc,
            claim_level=manifest.claim_level,
            experimental_validation_tier=manifest.experimental_validation_tier,
            identities=manifest.identities,
            media_types={k: v.media_type for k, v in manifest.files.items()},
        )
    else:
        manifest, _ = verify_fmb_archive(src)
        layer_bytes = src.read_bytes()

    config_doc: dict[str, Any] = {
        "schema": FMB_V2_FORMAT,
        "name": manifest.name,
        "version": manifest.version,
        "artifact_kind": manifest.artifact_kind.value,
        "claim_level": manifest.claim_level,
        "experimental_validation_tier": manifest.experimental_validation_tier,
        "manifest_sha256": manifest.manifest_sha256,
    }
    config_bytes = canonical_json_bytes(config_doc)
    config_sha = _sha256_bytes(config_bytes)
    layer_sha = _sha256_bytes(layer_bytes)

    oci_manifest_doc: dict[str, Any] = {
        "schemaVersion": 2,
        "mediaType": OCI_MANIFEST_MEDIA_TYPE,
        "config": {
            "mediaType": FMB_OCI_CONFIG_MEDIA_TYPE,
            "digest": f"sha256:{config_sha}",
            "size": len(config_bytes),
        },
        "layers": [
            {
                "mediaType": FMB_OCI_LAYER_MEDIA_TYPE,
                "digest": f"sha256:{layer_sha}",
                "size": len(layer_bytes),
                "annotations": {
                    "org.opencontainers.image.title": f"{manifest.name}-{manifest.version}.fmb",
                },
            }
        ],
        "annotations": {
            "org.formamech.fmb.manifest_sha256": manifest.manifest_sha256,
            "org.formamech.claim_level": manifest.claim_level,
            "org.formamech.experimental_validation_tier": manifest.experimental_validation_tier,
        },
    }
    oci_manifest_bytes = canonical_json_bytes(oci_manifest_doc)
    oci_manifest_sha = _sha256_bytes(oci_manifest_bytes)

    ref_name = tag or f"{manifest.name}:{manifest.version}"
    index_doc: dict[str, Any] = {
        "schemaVersion": 2,
        "mediaType": OCI_INDEX_MEDIA_TYPE,
        "manifests": [
            {
                "mediaType": OCI_MANIFEST_MEDIA_TYPE,
                "digest": f"sha256:{oci_manifest_sha}",
                "size": len(oci_manifest_bytes),
                "annotations": {"org.opencontainers.image.ref.name": ref_name},
            }
        ],
    }

    blobs_dir = out_dir / "blobs" / "sha256"
    blobs_dir.mkdir(parents=True)
    (blobs_dir / config_sha).write_bytes(config_bytes)
    (blobs_dir / layer_sha).write_bytes(layer_bytes)
    (blobs_dir / oci_manifest_sha).write_bytes(oci_manifest_bytes)
    (out_dir / "oci-layout").write_bytes(
        canonical_json_bytes({"imageLayoutVersion": OCI_IMAGE_LAYOUT_VERSION})
    )
    (out_dir / "index.json").write_bytes(canonical_json_bytes(index_doc))
    return index_doc


def verify_fmb_oci_layout(
    oci_dir: Path | str,
) -> tuple[FmbManifestV2, dict[str, bytes]]:
    """Verify an OCI Image Layout v1.0.0 directory and its inner ``.fmb`` archive."""
    root = Path(oci_dir)
    layout_path = root / "oci-layout"
    index_path = root / "index.json"
    if not layout_path.is_file() or not index_path.is_file():
        raise FmbIntegrityError(
            (FmbReasonCode.OCI_LAYOUT_INVALID,),
            f"missing oci-layout/index.json in {root}",
        )
    try:
        layout_raw = strict_json_loads(layout_path.read_bytes())
        index_raw = strict_json_loads(index_path.read_bytes())
        if (
            not isinstance(layout_raw, dict)
            or layout_raw.get("imageLayoutVersion") != OCI_IMAGE_LAYOUT_VERSION
        ):
            raise ValueError("unsupported imageLayoutVersion")
        if not isinstance(index_raw, dict):
            raise ValueError("OCI index must be a JSON object")
        index_doc: dict[str, Any] = index_raw
        manifests_list = index_doc.get("manifests")
        if not isinstance(manifests_list, list) or not manifests_list:
            raise ValueError("OCI index missing manifests")
        desc = manifests_list[0]
        if not isinstance(desc, dict):
            raise ValueError("OCI manifest descriptor must be a JSON object")
        m_digest = str(desc["digest"])
        if not m_digest.startswith("sha256:"):
            raise ValueError("OCI manifest digest must use sha256")
        m_hex = m_digest.removeprefix("sha256:")
        m_blob = (root / "blobs" / "sha256" / m_hex).read_bytes()
        if _sha256_bytes(m_blob) != m_hex or len(m_blob) != int(desc["size"]):
            raise ValueError("OCI manifest blob digest/size mismatch")
        oci_manifest_raw = strict_json_loads(m_blob)
        if not isinstance(oci_manifest_raw, dict):
            raise ValueError("OCI manifest must be JSON object")
        oci_manifest: dict[str, Any] = oci_manifest_raw
        cfg_desc = oci_manifest["config"]
        cfg_hex = str(cfg_desc["digest"]).removeprefix("sha256:")
        cfg_blob = (root / "blobs" / "sha256" / cfg_hex).read_bytes()
        if _sha256_bytes(cfg_blob) != cfg_hex or len(cfg_blob) != int(cfg_desc["size"]):
            raise ValueError("OCI config blob digest/size mismatch")
        cfg_doc = strict_json_loads(cfg_blob)
        layer_desc = oci_manifest["layers"][0]
        layer_hex = str(layer_desc["digest"]).removeprefix("sha256:")
        layer_blob = (root / "blobs" / "sha256" / layer_hex).read_bytes()
        if _sha256_bytes(layer_blob) != layer_hex or len(layer_blob) != int(
            layer_desc["size"]
        ):
            raise ValueError("OCI layer blob digest/size mismatch")
    except FmbIntegrityError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise FmbIntegrityError((FmbReasonCode.OCI_LAYOUT_INVALID,), str(exc)) from exc

    manifest, contents = verify_fmb_archive_bytes(layer_blob)
    if (
        not isinstance(cfg_doc, dict)
        or cfg_doc.get("manifest_sha256") != manifest.manifest_sha256
    ):
        raise FmbIntegrityError(
            (FmbReasonCode.MANIFEST_HASH_MISMATCH,),
            "OCI config manifest_sha256 does not match inner .fmb archive",
        )
    return manifest, contents


def verify_fmb(path: Path | str) -> tuple[FmbManifestV2, dict[str, bytes]]:
    """Auto-detect and verify an ``.fmb`` directory, single-file archive, or OCI layout."""
    target = Path(path)
    if target.is_dir():
        if (target / "oci-layout").is_file() and (target / "index.json").is_file():
            return verify_fmb_oci_layout(target)
        return verify_fmb_directory(target)
    return verify_fmb_archive(target)


__all__ = (
    "ALLOWED_EXPERIMENTAL_TIERS",
    "FMB_MANIFEST_NAME",
    "FMB_OCI_CONFIG_MEDIA_TYPE",
    "FMB_OCI_LAYER_MEDIA_TYPE",
    "FMB_PASSPORT_PATH",
    "FMB_V2_FORMAT",
    "FmbArtifactKind",
    "FmbFileEntry",
    "FmbIntegrityError",
    "FmbManifestV2",
    "FmbReasonCode",
    "build_deterministic_fmb_bytes",
    "export_fmb_oci_layout",
    "fmb_manifest_hash",
    "verify_fmb",
    "verify_fmb_archive",
    "verify_fmb_archive_bytes",
    "verify_fmb_directory",
    "verify_fmb_oci_layout",
    "write_fmb_archive",
    "write_fmb_directory",
)
