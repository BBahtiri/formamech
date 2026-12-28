"""Tests for the lazy top-level `formamech` API facade and `formamech-verify` CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from formamech import verify_cli


def test_top_level_import_stays_metadata_light() -> None:
    program = """
import sys
import formamech
import piginot
assert formamech.__version__ == piginot.__version__
assert 'qualify_external' in formamech.__all__
assert 'verify_receipt' in formamech.__all__
assert 'certify_hypercircle' in formamech.__all__
assert not any(
    n == p or n.startswith(p + '.')
    for n in sys.modules
    for p in ('torch', 'numpy', 'scipy', 'sympy', 'skfem', 'gmsh')
)
"""
    proc = subprocess.run(
        [sys.executable, "-c", program], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr


def test_verify_cli_help_and_receipt_verification(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc:
        verify_cli.main(["--help"])
    assert exc.value.code == 0
    assert "formamech-verify" in capsys.readouterr().out

    from piginot.certify.receipt import ArtifactDigests, TrustReceipt, VerificationTier

    receipt = TrustReceipt(
        mode="fast",
        serving_path="operator",
        claim_level="NOT_VERIFIED",
        verification_tier=VerificationTier.SURROGATE_UNCHECKED,
        artifact_digests=ArtifactDigests(),
        reason="smoke",
    )
    rpath = tmp_path / "receipt.json"
    rpath.write_text(json.dumps(receipt.document()), encoding="utf-8")

    rc = verify_cli.main(["receipt", str(rpath)])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["verified"] is True

    # Tamper detection
    tampered = receipt.document()
    tampered["reason"] = "tampered"
    tpath = tmp_path / "tampered.json"
    tpath.write_text(json.dumps(tampered), encoding="utf-8")
    rc_bad = verify_cli.main(["receipt", str(tpath)])
    assert rc_bad == 1
    out_bad = json.loads(capsys.readouterr().out)
    assert out_bad["verified"] is False


def test_public_facade_api_and_verify_cli_subcommands(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import numpy as np

    import formamech
    from formamech import api
    from piginot.certify.hypercircle import isotropic_compliance_voigt

    with pytest.raises(AttributeError):
        _ = formamech.__getattr__("does_not_exist")

    env = api.diagnose_environment()
    assert env["schema"] == "formamech.mesher-environment-v1"

    # Hypercircle API + formamech-verify hypercircle CLI roundtrip
    s_mat = isotropic_compliance_voigt(1000.0, 0.3, mode="plane_stress")
    bnd = api.certify_hypercircle(
        kind="elasticity",
        quad_weights=np.array([1.0, 1.0]),
        primal_stress_voigt=np.array([[10.0, 0.0, 0.0], [10.0, 0.0, 0.0]]),
        equilibrated_stress_voigt=np.array([[10.0, 0.0, 0.0], [10.0, 0.0, 0.0]]),
        compliance_matrix_voigt=s_mat,
        qoi_primal_value=0.1,
    )
    bpath = tmp_path / "bound.json"
    bpath.write_text(json.dumps(bnd.document()), encoding="utf-8")
    assert verify_cli.main(["hypercircle", str(bpath)]) == 0
    assert json.loads(capsys.readouterr().out)["verified"] is True

    # Unknown 3D backend guard
    with pytest.raises(ValueError, match="unknown 3D backend"):
        api.solve_3d(object(), backend="unknown-backend")

    # External qualification facade + verify-dossier CLI (valid + missing)
    from piginot.bundle.manifest import write_bundle
    from piginot.qualify.external import ExternalSurrogateMetadata
    from piginot.security.sigstore_provenance import sign_bundle_directory

    cal_ref = np.linspace(1.0, 10.0, 12, dtype=np.float64)
    ho_ref = np.linspace(1.5, 10.5, 12, dtype=np.float64)
    dossier = api.qualify_external(
        metadata=ExternalSurrogateMetadata(
            model_name="external-smoke",
            framework="numpy",
            qoi_name="disp_mm",
            unit="mm",
        ),
        y_cal_true=cal_ref,
        y_cal_pred=cal_ref + 0.01,
        r_cal=np.full_like(cal_ref, 0.01),
        y_holdout_true=ho_ref,
        y_holdout_pred=ho_ref + 0.01,
        r_holdout=np.full_like(ho_ref, 0.01),
    )
    dossier_path = tmp_path / "external_qualification_dossier.json"
    dossier_path.write_text(json.dumps(dossier.document()), encoding="utf-8")
    assert verify_cli.main(["verify-dossier", str(dossier_path)]) == 0
    assert json.loads(capsys.readouterr().out)["verified"] is True
    assert verify_cli.main(["verify-dossier", str(tmp_path / "missing.json")]) == 1
    assert json.loads(capsys.readouterr().out)["verified"] is False

    # Bundle + signature verify via facade and formamech-verify bundle CLI
    bdir = tmp_path / "signed_bundle"
    write_bundle(
        bdir,
        {"weights.safetensors": b"payload-bytes", "spec.json": b"{}\n"},
        name="facade-demo",
        created_utc="2026-12-06T00:00:00Z",
        claim_level="HOLDOUT_VERIFIED",
        identities={"weights": "abc"},
    )
    kfile = tmp_path / "key.bin"
    kfile.write_bytes(b"facade-signing-key")
    sig_path = sign_bundle_directory(
        bdir,
        key_path=kfile,
        signer_identity="ci@formamech.dev",
        identity_provider="https://token.actions.githubusercontent.com",
    )
    assert (
        verify_cli.main(
            [
                "bundle",
                str(bdir),
                "--signature",
                str(sig_path),
                "--identity",
                "ci@formamech.dev",
                "--identity-provider",
                "https://token.actions.githubusercontent.com",
                "--public-key",
                str(kfile),
            ]
        )
        == 0
    )
    out_bun = json.loads(capsys.readouterr().out)
    assert out_bun["verified"] is True and out_bun["signature_verified"] is True
    assert verify_cli.main(["bundle", str(tmp_path / "no_bundle")]) == 1
    assert json.loads(capsys.readouterr().out)["verified"] is False
