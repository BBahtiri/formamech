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
assert formamech.__version__ == '0.3.0'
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
