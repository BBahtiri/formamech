"""Unit tests for universal ``.fmb`` v2.0 container, OCI layout & v1 compat (W0.1)."""

from __future__ import annotations

import io
import stat
import zipfile
from pathlib import Path

import pytest

from piginot.bundle import (
    FMB_MANIFEST_NAME,
    FMB_V2_FORMAT,
    BundleFormatVersion,
    FmbArtifactKind,
    FmbIntegrityError,
    FmbReasonCode,
    build_deterministic_fmb_bytes,
    detect_bundle_format,
    export_fmb_oci_layout,
    verify_any_bundle,
    verify_fmb,
    verify_fmb_archive,
    verify_fmb_archive_bytes,
    verify_fmb_directory,
    verify_fmb_oci_layout,
    wrap_v1_as_fmb_v2,
    write_fmb_archive,
    write_fmb_directory,
)
from piginot.security.sigstore_provenance import (
    SignatureVerificationError,
    sign_bundle_directory,
    verify_bundle_signature,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_FILES: dict[str, bytes] = {
    "passport.jsonld": b'{"@context":"https://formamech.dev/passport/v1","ok":true}',
    "model/architecture.json": b'{"architecture_id":"surface-3d-v1"}',
    "model/weights.safetensors": b"\x00\x01\x02\x03safetensors-stub",
}


def test_fmb_v2_directory_and_archive_deterministic_round_trip(tmp_path: Path) -> None:
    dir_out = tmp_path / "lug_dir"
    fmb_a = tmp_path / "lug_a.fmb"
    fmb_b = tmp_path / "lug_b.fmb"

    m_dir = write_fmb_directory(
        dir_out,
        SAMPLE_FILES,
        name="mounting-lug-3d",
        version="2.0.0",
        artifact_kind=FmbArtifactKind.OPERATOR_3D,
        created_utc="2026-12-06T08:00:00Z",
        claim_level="HOLDOUT_VERIFIED",
        experimental_validation_tier="UNVALIDATED",
        identities={"geometry_sha256": "a" * 64},
    )
    m_arc_a = write_fmb_archive(
        fmb_a,
        SAMPLE_FILES,
        name="mounting-lug-3d",
        version="2.0.0",
        artifact_kind=FmbArtifactKind.OPERATOR_3D,
        created_utc="2026-12-06T08:00:00Z",
        claim_level="HOLDOUT_VERIFIED",
        experimental_validation_tier="UNVALIDATED",
        identities={"geometry_sha256": "a" * 64},
    )
    m_arc_b = write_fmb_archive(
        fmb_b,
        dict(reversed(list(SAMPLE_FILES.items()))),
        name="mounting-lug-3d",
        version="2.0.0",
        artifact_kind=FmbArtifactKind.OPERATOR_3D,
        created_utc="2026-12-06T08:00:00Z",
        claim_level="HOLDOUT_VERIFIED",
        experimental_validation_tier="UNVALIDATED",
        identities={"geometry_sha256": "a" * 64},
    )

    assert m_dir.format == FMB_V2_FORMAT
    assert m_dir.manifest_sha256 == m_arc_a.manifest_sha256 == m_arc_b.manifest_sha256
    # Deterministic ZIP archive must be bit-for-bit identical regardless of dict order.
    assert fmb_a.read_bytes() == fmb_b.read_bytes()

    v_dir_m, v_dir_files = verify_fmb(dir_out)
    v_arc_m, v_arc_files = verify_fmb(fmb_a)
    assert v_dir_m.manifest_sha256 == m_dir.manifest_sha256
    assert v_arc_m.manifest_sha256 == m_arc_a.manifest_sha256
    assert v_dir_files == SAMPLE_FILES
    assert v_arc_files == SAMPLE_FILES

    summary, _ = verify_any_bundle(fmb_a)
    assert summary.format_version is BundleFormatVersion.FMB_V2_ARCHIVE
    assert summary.has_passport is True
    assert summary.claim_level == "HOLDOUT_VERIFIED"
    assert summary.experimental_validation_tier == "UNVALIDATED"


def test_fmb_v2_oci_layout_round_trip_and_tamper_detection(tmp_path: Path) -> None:
    fmb_path = tmp_path / "beam.fmb"
    oci_dir = tmp_path / "oci_beam"
    manifest = write_fmb_archive(
        fmb_path,
        SAMPLE_FILES,
        name="sum4re-beam",
        version="1.0.0",
        artifact_kind=FmbArtifactKind.OPERATOR_3D,
        created_utc="2026-12-06T08:00:00Z",
        claim_level="HOLDOUT_VERIFIED",
        experimental_validation_tier="HOLDOUT_EXPERIMENTALLY_VALIDATED",
    )
    index_doc = export_fmb_oci_layout(fmb_path, oci_dir)
    assert index_doc["schemaVersion"] == 2
    assert detect_bundle_format(oci_dir) is BundleFormatVersion.FMB_V2_OCI

    verified_m, contents = verify_fmb_oci_layout(oci_dir)
    assert verified_m.manifest_sha256 == manifest.manifest_sha256
    assert contents == SAMPLE_FILES

    # Flip one byte inside the OCI layer blob and verify fail-closed rejection.
    blobs = list((oci_dir / "blobs" / "sha256").iterdir())
    largest_blob = max(blobs, key=lambda p: p.stat().st_size)
    raw = bytearray(largest_blob.read_bytes())
    raw[-1] ^= 0xFF
    largest_blob.write_bytes(bytes(raw))
    with pytest.raises(FmbIntegrityError) as exc_info:
        verify_fmb_oci_layout(oci_dir)
    assert FmbReasonCode.OCI_LAYOUT_INVALID in exc_info.value.reason_codes


def test_fmb_v2_refuses_tampering_unsafe_paths_and_illegal_tiers(
    tmp_path: Path,
) -> None:
    # Illegal claim level above byte-frozen HOLDOUT_VERIFIED ceiling.
    with pytest.raises(FmbIntegrityError) as exc_claim:
        build_deterministic_fmb_bytes(
            SAMPLE_FILES,
            name="bad",
            created_utc="2026-12-06T08:00:00Z",
            claim_level="REGULATORY_CERTIFIED",
        )
    assert FmbReasonCode.CLAIM_LEVEL_INVALID in exc_claim.value.reason_codes

    # Illegal experimental tier.
    with pytest.raises(FmbIntegrityError) as exc_exp:
        build_deterministic_fmb_bytes(
            SAMPLE_FILES,
            name="bad",
            created_utc="2026-12-06T08:00:00Z",
            experimental_validation_tier="FDA_APPROVED",
        )
    assert FmbReasonCode.EXPERIMENTAL_TIER_INVALID in exc_exp.value.reason_codes

    # Path traversal refused on creation.
    with pytest.raises(FmbIntegrityError) as exc_path:
        build_deterministic_fmb_bytes(
            {"../escape.txt": b"nope"},
            name="bad",
            created_utc="2026-12-06T08:00:00Z",
        )
    assert FmbReasonCode.UNSAFE_PATH in exc_path.value.reason_codes

    # Tampered file inside directory caught fail-closed.
    fmb_dir = tmp_path / "tamper_dir"
    write_fmb_directory(
        fmb_dir,
        SAMPLE_FILES,
        name="tamper-test",
        created_utc="2026-12-06T08:00:00Z",
    )
    (fmb_dir / "model" / "weights.safetensors").write_bytes(b"corrupted-bytes")
    with pytest.raises(FmbIntegrityError) as exc_tamper:
        verify_fmb_directory(fmb_dir)
    assert FmbReasonCode.FILE_HASH_MISMATCH in exc_tamper.value.reason_codes

    # Unlisted file in directory refused.
    (fmb_dir / "model" / "weights.safetensors").write_bytes(
        SAMPLE_FILES["model/weights.safetensors"]
    )
    (fmb_dir / "sneaky.txt").write_bytes(b"extra")
    with pytest.raises(FmbIntegrityError) as exc_extra:
        verify_fmb_directory(fmb_dir)
    assert FmbReasonCode.UNLISTED_FILE in exc_extra.value.reason_codes

    # Zip-slip & symlink inside crafted archive refused.
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("../evil.txt", b"x")
    with pytest.raises(FmbIntegrityError) as exc_slip:
        verify_fmb_archive_bytes(buf.getvalue())
    assert FmbReasonCode.UNSAFE_PATH in exc_slip.value.reason_codes

    buf_sym = io.BytesIO()
    with zipfile.ZipFile(buf_sym, "w") as zf:
        info = zipfile.ZipInfo("link.txt")
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(info, b"/etc/passwd")
    with pytest.raises(FmbIntegrityError) as exc_sym:
        verify_fmb_archive_bytes(buf_sym.getvalue())
    assert FmbReasonCode.UNSAFE_PATH in exc_sym.value.reason_codes

    # Non-existent archive fails closed.
    with pytest.raises(FmbIntegrityError):
        verify_fmb_archive(tmp_path / "missing.fmb")


def test_fmb_v2_dsse_signing_and_shipped_v1_compat(tmp_path: Path) -> None:
    key_path = tmp_path / "test.key"
    key_path.write_bytes(b"phase0-unit-test-hmac-secret-key-32b")

    fmb_path = tmp_path / "signed.fmb"
    write_fmb_archive(
        fmb_path,
        SAMPLE_FILES,
        name="signed-model",
        version="2.0.0",
        artifact_kind=FmbArtifactKind.MATERIAL_PANN,
        created_utc="2026-12-06T08:00:00Z",
    )
    sig_path = sign_bundle_directory(fmb_path, key_path=key_path)
    report = verify_bundle_signature(fmb_path, sig_path, public_key_path=key_path)
    assert report.verified is True

    # Mutate one byte inside signed .fmb -> signature verification must fail closed.
    raw = bytearray(fmb_path.read_bytes())
    raw[-5] ^= 0x01
    fmb_path.write_bytes(bytes(raw))
    with pytest.raises(SignatureVerificationError):
        verify_bundle_signature(fmb_path, sig_path, public_key_path=key_path)

    # Backward compatibility with shipped v0.1 piginot-bundle-v1 directory.
    shipped_v1 = REPO_ROOT / "bundles" / "notched-v1-cp-freeze"
    if shipped_v1.is_dir():
        summary_v1, _ = verify_any_bundle(shipped_v1)
        assert summary_v1.format_version is BundleFormatVersion.PIGINOT_V1
        wrapped = tmp_path / "notched-wrapped.fmb"
        wrapped_m = wrap_v1_as_fmb_v2(shipped_v1, wrapped, archive=True)
        assert (
            wrapped_m.identities["legacy_v1_manifest_sha256"]
            == summary_v1.manifest_sha256
        )
        wrapped_summary, wrapped_files = verify_any_bundle(wrapped)
        assert wrapped_summary.format_version is BundleFormatVersion.FMB_V2_ARCHIVE
        assert "legacy_v1/bundle.json" in wrapped_files
        assert FMB_MANIFEST_NAME not in wrapped_files
