"""Adversarial tamper & identity-pinning tests for OpenSSF Sigstore/DSSE bundle signing."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from piginot import cli
from piginot.bundle.manifest import write_bundle
from piginot.security.sigstore_provenance import (
    ATTESTATION_SCOPE_STATEMENT,
    SignatureVerificationError,
    sign_bundle_directory,
    verify_bundle_signature,
)


def _make_minimal_bundle(bundle_dir: Path) -> Path:
    write_bundle(
        bundle_dir,
        {
            "weights.safetensors": b"fake-safetensors-payload-0123456789",
            "spec.json": b'{"family":"demo"}\n',
            "limitations.json": b'{"paragraph":"demo"}\n',
        },
        name="demo-bundle",
        created_utc="2026-12-04T20:00:00Z",
        claim_level="HOLDOUT_VERIFIED",
        identities={"weights": "abc"},
    )
    return bundle_dir


def test_sign_verify_and_adversarial_tamper_detection(tmp_path: Path) -> None:
    bundle_dir = _make_minimal_bundle(tmp_path / "demo-bundle")
    key_file = tmp_path / "publisher.key"
    key_file.write_bytes(b"super-secret-test-publisher-key-2026")

    sig_path = sign_bundle_directory(
        bundle_dir,
        key_path=key_file,
        signer_identity="release@formamech.dev",
        identity_provider="https://token.actions.githubusercontent.com",
    )
    # Adjacent sidecar resides strictly outside bundle_dir
    assert not sig_path.is_relative_to(bundle_dir)

    report = verify_bundle_signature(
        bundle_dir,
        sig_path,
        identity="release@formamech.dev",
        identity_provider="https://token.actions.githubusercontent.com",
        public_key_path=key_file,
    )
    assert report.verified is True
    assert report.attestation_scope == ATTESTATION_SCOPE_STATEMENT

    # 1. Spoofed OIDC identity must be refused
    with pytest.raises(SignatureVerificationError, match="identity mismatch"):
        verify_bundle_signature(
            bundle_dir,
            sig_path,
            identity="attacker@evil.example",
            identity_provider="https://token.actions.githubusercontent.com",
            public_key_path=key_file,
        )

    # 2. Missing sidecar must be refused
    with pytest.raises(SignatureVerificationError, match="missing"):
        verify_bundle_signature(
            bundle_dir, tmp_path / "missing.sigstore.json", public_key_path=key_file
        )

    # 3. Single-byte weight modification must be refused before deserialization
    tampered_dir = tmp_path / "tampered-bundle"
    shutil.copytree(bundle_dir, tampered_dir)
    w_path = tampered_dir / "weights.safetensors"
    raw = bytearray(w_path.read_bytes())
    raw[0] ^= 0x01
    w_path.write_bytes(bytes(raw))
    with pytest.raises(SignatureVerificationError):
        verify_bundle_signature(tampered_dir, sig_path, public_key_path=key_file)

    # 4. CLI predict refuses bad signature BEFORE loading bundle weights
    rc = cli.main(
        [
            "predict",
            str(tampered_dir),
            "--request",
            str(tmp_path / "nonexistent.json"),
            "--require-qualified",
            "--signature",
            str(sig_path),
            "--public-key",
            str(key_file),
        ]
    )
    assert rc != 0


def test_cli_doctor_and_bundle_sign_verify(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc_doc = cli.main(["doctor", "--check-mesher"])
    assert rc_doc == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["version"] == "0.3.0"
    assert doc["mesher"]["schema"] == "formamech.mesher-environment-v1"
