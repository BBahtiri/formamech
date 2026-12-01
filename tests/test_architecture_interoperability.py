"""End-to-end architectural interoperability tests & G-INTEROP-1..5 verification."""

from __future__ import annotations

from pathlib import Path

import pytest

from piginot.bundle import BundleIntegrityError, load_bundle
from piginot.bundle.inference import NEURAL_MATERIAL_PATH
from piginot.materials import (
    MaterialArtifactKind,
    MaterialArtifactRef,
    PolyconvexNeuralConfig,
    PolyconvexNeuralMaterial,
    serialize_neural_material_bytes,
)
from piginot.serving import SnapMode, SolverAccelerationPolicy, resolve_snap_config
from piginot.validation.interop_gate import evaluate_interoperability_gate

ROOT = Path(__file__).resolve().parents[1]
NOTCHED_BUNDLE = ROOT / "bundles" / "notched-v1-cp-freeze"


def test_solver_acceleration_policy_modes() -> None:
    pol_auto = SolverAccelerationPolicy(snap_mode=SnapMode.AUTO)
    assert pol_auto.resolve_snap(has_proposer=True) is not None
    assert pol_auto.resolve_snap(has_proposer=False) is None

    assert resolve_snap_config("on", has_proposer=False) is not None
    assert resolve_snap_config("off", has_proposer=True) is None
    with pytest.raises(ValueError):
        resolve_snap_config("invalid-mode", has_proposer=True)


def test_non_pann_2d_bundle_refuses_unexpected_neural_material_file(
    tmp_path: Path,
) -> None:
    """G15 integrity: non-PANN 2D bundles still strictly enforce the 7-file BUNDLE_FILES set."""
    import shutil

    dst = tmp_path / "copied_notched"
    shutil.copytree(NOTCHED_BUNDLE, dst)
    pann = PolyconvexNeuralMaterial(PolyconvexNeuralConfig(hidden_dims=(4,), seed=0))
    nm_path = dst / NEURAL_MATERIAL_PATH
    nm_path.parent.mkdir(parents=True, exist_ok=True)
    nm_path.write_bytes(serialize_neural_material_bytes(pann))
    with pytest.raises(BundleIntegrityError):
        load_bundle(dst)


def test_stateful_neural_artifact_contract_rejects_missing_loader(
    tmp_path: Path,
) -> None:
    from piginot.materials import ensure_material_registered

    ref = MaterialArtifactRef(
        kind=MaterialArtifactKind.STATEFUL_NEURAL,
        model_name="stateful-cmame2024-v1",
        material_name="nanocomposite",
    )
    with pytest.raises(NotImplementedError):
        ensure_material_registered(ref, tmp_path)


def test_full_interoperability_gate_suite_g_interop_1_to_5(tmp_path: Path) -> None:
    """Execute the full fail-closed G-INTEROP-1..5 architectural verification suite."""
    report = evaluate_interoperability_gate(tmp_path / "interop_gate")
    failures = [c.document() for c in report.checks if not c.passed]
    assert report.passed, f"G-INTEROP failures: {failures}"
    assert len(report.checks) == 5
    assert len(report.report_sha256) == 64
