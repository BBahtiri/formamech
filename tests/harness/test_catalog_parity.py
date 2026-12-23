"""Regression tests for modularized harness domain catalog & lazy facades (W0.4)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from piginot.bundle import FMB_PASSPORT_PATH, FmbArtifactKind, write_fmb_archive
from piginot.certify.passport import (
    ContextOfUseSpec,
    CredibilityPassport,
    VerificationTier,
)
from piginot.harness import FormaMechAgentHarness, build_default_registry
from piginot.harness.catalog import DOMAIN_REGISTRARS
from piginot.validation.contracts import ExperimentalValidationTier

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_modular_catalog_preserves_legacy_capabilities_and_adds_spine_v2() -> None:
    catalog_lines = (
        (REPO_ROOT / "src" / "piginot" / "harness" / "catalog.py")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    assert len(catalog_lines) < 60
    assert len(DOMAIN_REGISTRARS) == 10

    reg = build_default_registry()
    names = {item["name"] for item in reg.list_capabilities()}
    # Original 56 capabilities + 2 new Phase 0 spine governance capabilities = 58
    assert len(names) >= 58
    for expected in (
        "discover.capabilities",
        "cad.generate_sample_3d",
        "fem.solve_3d_solid",
        "governance.verify_fmb_v2",
        "governance.verify_credibility_passport",
        "cad.generate_bushing_3d",
        "validate.calibrate_bushing_twin",
        "export.bushing_material",
    ):
        assert expected in names


def test_harness_executes_spine_v2_capabilities_in_sandbox(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    passport = CredibilityPassport(
        passport_id="harness-test-pp",
        artifact_name="lug-v2",
        artifact_version="2.0.0",
        context_of_use=ContextOfUseSpec(
            intended_use="Unit test",
            question_of_interest="Verify passport through harness",
            operational_envelope="Test envelope",
        ),
        numerical_claim_level="NOT_VERIFIED",
        verification_tier=VerificationTier.SURROGATE_ADMISSIBLE,
        experimental_validation_tier=ExperimentalValidationTier.UNVALIDATED,
        limitations=("Unit test fixture only.",),
    )
    fmb_path = ws / "lug.fmb"
    write_fmb_archive(
        fmb_path,
        {FMB_PASSPORT_PATH: passport.canonical_bytes()},
        name="lug-v2",
        version="2.0.0",
        artifact_kind=FmbArtifactKind.OPERATOR_3D,
        created_utc="2026-12-06T08:00:00Z",
    )

    harness = FormaMechAgentHarness(ws)
    env_fmb = harness.invoke("governance.verify_fmb_v2", {"bundle_path": "lug.fmb"})
    assert env_fmb.ok is True
    assert env_fmb.result is not None
    assert env_fmb.result["verified"] is True
    assert env_fmb.result["has_passport"] is True

    env_pp = harness.invoke(
        "governance.verify_credibility_passport", {"target_path": "lug.fmb"}
    )
    assert env_pp.ok is True
    assert env_pp.result is not None
    assert env_pp.result["verified"] is True
    assert env_pp.result["passport_sha256"] == passport.passport_sha256


def test_formamech_domains_facade_stays_zero_heavy_deps() -> None:
    program = """
import sys
import formamech
import formamech.domains as domains
assert len(domains.ALL_PLANES) == 9
assert 'verify_fmb' in domains.core.available_symbols()
assert 'CredibilityPassport' in domains.certify.available_symbols()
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
