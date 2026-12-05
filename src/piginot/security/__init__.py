"""Cryptographic bundle provenance & OpenSSF Sigstore signing (P1-C)."""

from piginot.security.sigstore_provenance import (
    ATTESTATION_SCOPE_STATEMENT,
    BUNDLE_SIGNATURE_SCHEMA,
    BundleSignatureReport,
    SignatureVerificationError,
    default_signature_path,
    is_model_signing_available,
    sign_bundle_directory,
    verify_bundle_signature,
)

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
