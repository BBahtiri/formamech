"""OpenSSF Sigstore / DSSE bundle signing & tamper-proof provenance verification.

Lives outside ``piginot.bundle`` so ``piginot.bundle`` preserves its zero-network,
zero-subprocess S15 anti-scope isolation. Signature sidecars are stored adjacent
to immutable bundle directories (``<bundle_dir>.sigstore.json``) rather than
inside them so ``bundle.json`` hash-closure (``G15.manifest``) stays untouched.

Epistemic guardrail: Cryptographic signing attests **origin and byte integrity
only**—never physical accuracy, numerical verification, or regulatory sign-off.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import importlib
import importlib.util
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

from piginot.bundle.compat import verify_any_bundle
from piginot.contracts.canonical import canonical_json_bytes, strict_json_loads

BUNDLE_SIGNATURE_SCHEMA: Final = "formamech.bundle-sigstore-sidecar-v1"
DSSE_PAYLOAD_TYPE: Final = "application/vnd.in-toto+json"
ATTESTATION_SCOPE_STATEMENT: Final = "ORIGIN_AND_INTEGRITY_ONLY_NOT_PHYSICAL_ACCURACY"


class SignatureVerificationError(ValueError):
    """Raised fail-closed when a bundle signature is missing, invalid, or mismatched."""


def is_model_signing_available() -> bool:
    """Return True if optional Apache-2.0 ``model-signing`` package is importable."""
    return importlib.util.find_spec("model_signing") is not None


def default_signature_path(bundle_dir: Path | str) -> Path:
    """Return canonical adjacent signature sidecar path ``<bundle_dir>.sigstore.json``."""
    resolved = Path(bundle_dir).resolve()
    return resolved.parent / f"{resolved.name}.sigstore.json"


def _build_identity_digest() -> str | None:
    try:
        from piginot.compiler.provenance import load_implementation_identity

        ident = load_implementation_identity()
        return ident.package_sha256
    except Exception:  # noqa: BLE001
        return None


def _read_key_bytes(key_path: Path) -> bytes:
    raw = key_path.read_bytes()
    if not raw:
        raise ValueError(f"signing/verification key file is empty: {key_path}")
    return raw


@dataclass(frozen=True, slots=True)
class BundleSignatureReport:
    """Auditable outcome of one bundle provenance signature check."""

    verified: bool
    bundle_dir: str
    signature_path: str
    bundle_manifest_sha256: str | None
    signing_backend: str
    signer_identity: str | None
    identity_provider: str | None
    build_identity_sha256: str | None
    attestation_scope: str = ATTESTATION_SCOPE_STATEMENT
    errors: tuple[str, ...] = ()

    def document(self) -> dict[str, Any]:
        return {
            "schema": BUNDLE_SIGNATURE_SCHEMA,
            "verified": self.verified,
            "bundle_dir": self.bundle_dir,
            "signature_path": self.signature_path,
            "bundle_manifest_sha256": self.bundle_manifest_sha256,
            "signing_backend": self.signing_backend,
            "signer_identity": self.signer_identity,
            "identity_provider": self.identity_provider,
            "build_identity_sha256": self.build_identity_sha256,
            "attestation_scope": self.attestation_scope,
            "errors": list(self.errors),
        }


def sign_bundle_directory(
    bundle_dir: Path | str,
    output_sig_path: Path | str | None = None,
    *,
    key_path: Path | str | None = None,
    use_sigstore_oidc: bool = False,
    signer_identity: str | None = None,
    identity_provider: str | None = None,
) -> Path:
    """Verify ``bundle_dir`` integrity and emit an adjacent DSSE signature sidecar."""
    root = Path(bundle_dir).resolve()
    summary, contents = verify_any_bundle(root)
    sig_path = (
        default_signature_path(root)
        if output_sig_path is None
        else Path(output_sig_path).resolve()
    )
    if root.is_dir() and sig_path.is_relative_to(root):
        raise ValueError(
            "signature sidecar must reside outside the immutable bundle directory "
            f"(got {sig_path} inside {root})"
        )

    build_sha = _build_identity_digest()
    file_digests = {
        k: hashlib.sha256(v).hexdigest() for k, v in sorted(contents.items())
    }
    statement: dict[str, Any] = {
        "_type": "https://in-toto.io/Statement/v1",
        "subject": [
            {
                "name": summary.name,
                "digest": {"sha256": summary.manifest_sha256},
            }
        ],
        "predicateType": "https://formamech.dev/provenance/bundle/v1",
        "predicate": {
            "bundle_format": summary.format_version.value,
            "claim_level": summary.claim_level,
            "file_digests": file_digests,
            "build_identity_sha256": build_sha,
            "signed_utc": datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "signer_identity": signer_identity,
            "identity_provider": identity_provider,
            "attestation_scope": ATTESTATION_SCOPE_STATEMENT,
        },
    }
    payload_bytes = canonical_json_bytes(statement)
    payload_b64 = base64.b64encode(payload_bytes).decode("ascii")

    backend_used: str
    signatures: list[dict[str, str]] = []
    model_sig_sidecar: str | None = None

    if use_sigstore_oidc:
        if not is_model_signing_available():
            raise RuntimeError(
                "Sigstore OIDC signing requires `pip install formamech[trust-sign]` "
                "(Apache-2.0 `model-signing>=1.1.1`)."
            )
        ms = importlib.import_module("model_signing")
        ms_sig_path = sig_path.with_suffix(".model.sig")
        ms.signing.Config().use_sigstore_signer().sign(root, ms_sig_path)
        model_sig_sidecar = ms_sig_path.name
        backend_used = "openssf-model-signing-oidc"
        signatures.append(
            {
                "keyid": signer_identity or "sigstore-oidc",
                "sig": hashlib.sha256(ms_sig_path.read_bytes()).hexdigest(),
            }
        )
    else:
        if key_path is None:
            raise ValueError(
                "offline bundle signing requires `key_path` (or pass `use_sigstore_oidc=True`)"
            )
        key_bytes = _read_key_bytes(Path(key_path))
        key_id = hashlib.sha256(key_bytes).hexdigest()[:16]
        mac = hmac.new(key_bytes, payload_bytes, hashlib.sha256).hexdigest()
        backend_used = "dsse-hmac-sha256-offline"
        signatures.append({"keyid": key_id, "sig": mac})

    sidecar: dict[str, Any] = {
        "schema": BUNDLE_SIGNATURE_SCHEMA,
        "signing_backend": backend_used,
        "payloadType": DSSE_PAYLOAD_TYPE,
        "payload": payload_b64,
        "signatures": signatures,
        "model_sig_file": model_sig_sidecar,
        "attestation_scope": ATTESTATION_SCOPE_STATEMENT,
    }
    sig_path.parent.mkdir(parents=True, exist_ok=True)
    sig_path.write_bytes(canonical_json_bytes(sidecar) + b"\n")
    return sig_path


def verify_bundle_signature(
    bundle_dir: Path | str,
    signature_path: Path | str,
    *,
    identity: str | None = None,
    identity_provider: str | None = None,
    public_key_path: Path | str | None = None,
    raise_on_failure: bool = True,
) -> BundleSignatureReport:
    """Fail-closed verification of bundle manifest + cryptographic DSSE signature.

    Executes strictly **before** any ``safetensors`` deserialization.
    """
    root = Path(bundle_dir).resolve()
    sig_path = Path(signature_path).resolve()
    errors: list[str] = []

    manifest_sha: str | None = None
    expected_file_digests: dict[str, str] | None = None
    try:
        summary, contents = verify_any_bundle(root)
        manifest_sha = summary.manifest_sha256
        expected_file_digests = {
            k: hashlib.sha256(v).hexdigest() for k, v in sorted(contents.items())
        }
    except Exception as exc:  # noqa: BLE001
        errors.append(f"bundle integrity check failed: {exc}")

    if not sig_path.is_file():
        errors.append(f"signature sidecar missing: {sig_path}")
        report = BundleSignatureReport(
            verified=False,
            bundle_dir=str(root),
            signature_path=str(sig_path),
            bundle_manifest_sha256=manifest_sha,
            signing_backend="unknown",
            signer_identity=None,
            identity_provider=None,
            build_identity_sha256=None,
            errors=tuple(errors),
        )
        if raise_on_failure:
            raise SignatureVerificationError("; ".join(errors))
        return report

    try:
        raw_sidecar = strict_json_loads(sig_path.read_bytes())
    except Exception as exc:  # noqa: BLE001
        errors.append(f"signature sidecar unreadable JSON: {exc}")
        raw_sidecar = {}

    sidecar: dict[str, Any]
    if isinstance(raw_sidecar, dict):
        sidecar = dict(raw_sidecar)
        if sidecar.get("schema") != BUNDLE_SIGNATURE_SCHEMA:
            errors.append("unexpected or missing signature sidecar schema")
    else:
        errors.append("unexpected or missing signature sidecar schema")
        sidecar = {}

    backend = str(sidecar.get("signing_backend", "unknown"))
    payload_b64 = sidecar.get("payload")
    payload_bytes = b""
    statement: dict[str, Any] = {}
    if isinstance(payload_b64, str):
        try:
            payload_bytes = base64.b64decode(payload_b64.encode("ascii"), validate=True)
            parsed_stmt = json.loads(payload_bytes.decode("utf-8"))
            if isinstance(parsed_stmt, dict):
                statement = parsed_stmt
            else:
                errors.append("DSSE payload statement must be a JSON object")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"invalid DSSE base64/JSON payload: {exc}")
    else:
        errors.append("missing DSSE payload")

    predicate = statement.get("predicate", {}) if isinstance(statement, dict) else {}
    recorded_identity = (
        predicate.get("signer_identity") if isinstance(predicate, dict) else None
    )
    recorded_provider = (
        predicate.get("identity_provider") if isinstance(predicate, dict) else None
    )
    build_sha = (
        predicate.get("build_identity_sha256") if isinstance(predicate, dict) else None
    )

    # Check bundle manifest digest binding
    subjects = statement.get("subject", []) if isinstance(statement, dict) else []
    signed_sha = (
        subjects[0].get("digest", {}).get("sha256")
        if isinstance(subjects, list) and subjects and isinstance(subjects[0], dict)
        else None
    )
    if manifest_sha is not None and signed_sha != manifest_sha:
        errors.append(
            f"manifest_sha256 mismatch: bundle={manifest_sha}, signed={signed_sha}"
        )

    # Verify per-file digests recorded in predicate match current manifest
    if expected_file_digests is not None and isinstance(predicate, dict):
        signed_files = predicate.get("file_digests")
        if signed_files != expected_file_digests:
            errors.append("signed file_digests do not match verified bundle files")

    # Enforce pinned OIDC identity / provider whenever requested
    if identity is not None and recorded_identity != identity:
        errors.append(
            f"OIDC identity mismatch: expected {identity!r}, got {recorded_identity!r}"
        )
    if identity_provider is not None and recorded_provider != identity_provider:
        errors.append(
            f"OIDC identity_provider mismatch: expected {identity_provider!r}, "
            f"got {recorded_provider!r}"
        )

    # Verify cryptographic signature
    sigs = sidecar.get("signatures", [])
    if backend == "openssf-model-signing-oidc":
        if not identity or not identity_provider:
            errors.append(
                "Sigstore OIDC verification requires pinned --identity and --identity-provider"
            )
        elif not is_model_signing_available():
            errors.append(
                "OpenSSF Sigstore verification requires `pip install formamech[trust-sign]`"
            )
        else:
            ms_file = sidecar.get("model_sig_file")
            if not isinstance(ms_file, str):
                errors.append(
                    "missing model_sig_file reference for Sigstore OIDC bundle"
                )
            else:
                try:
                    ms = importlib.import_module("model_signing")
                    ms.verifying.Config().use_sigstore_verifier(
                        identity=identity, oidc_issuer=identity_provider
                    ).verify(root, sig_path.parent / ms_file)
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"OpenSSF Sigstore verification failed: {exc}")
    elif backend == "dsse-hmac-sha256-offline":
        if public_key_path is None:
            errors.append(
                "offline DSSE signature verification requires --public-key / key_path"
            )
        elif not isinstance(sigs, list) or not sigs or not isinstance(sigs[0], dict):
            errors.append("missing cryptographic signature entry")
        else:
            try:
                key_bytes = _read_key_bytes(Path(public_key_path))
                expected_mac = hmac.new(
                    key_bytes, payload_bytes, hashlib.sha256
                ).hexdigest()
                actual_mac = str(sigs[0].get("sig", ""))
                if not hmac.compare_digest(expected_mac, actual_mac):
                    errors.append("cryptographic DSSE signature mismatch (tampered)")
            except Exception as exc:  # noqa: BLE001
                errors.append(f"key verification failed: {exc}")
    else:
        errors.append(f"unsupported signing_backend {backend!r}")

    report = BundleSignatureReport(
        verified=not errors,
        bundle_dir=str(root),
        signature_path=str(sig_path),
        bundle_manifest_sha256=manifest_sha,
        signing_backend=backend,
        signer_identity=None if recorded_identity is None else str(recorded_identity),
        identity_provider=None if recorded_provider is None else str(recorded_provider),
        build_identity_sha256=None if build_sha is None else str(build_sha),
        errors=tuple(errors),
    )
    if errors and raise_on_failure:
        raise SignatureVerificationError("; ".join(errors))
    return report


__all__ = (
    "ATTESTATION_SCOPE_STATEMENT",
    "BUNDLE_SIGNATURE_SCHEMA",
    "BundleSignatureReport",
    "SignatureVerificationError",
    "default_signature_path",
    "is_model_signing_available",
    "sign_bundle_directory",
    "verify_bundle_signature",
)
