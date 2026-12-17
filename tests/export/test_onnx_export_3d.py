"""3D runtime export: the ``torch.export`` fallback is loadable, batch-dynamic and explained."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

from piginot.export.onnx_export import OnnxParityStatus
from piginot.export.onnx_export_3d import (
    FrozenSurface3DRuntimeModule,
    export_surface_3d_runtime,
)
from piginot.operators.surface_operator_3d import (
    Surface3DConfig,
    Surface3DEncoding,
    Surface3DEnergyOperator,
)


def _operator_and_inputs() -> tuple[
    Surface3DEnergyOperator, Surface3DEncoding, torch.Tensor, torch.Tensor
]:
    torch.manual_seed(5)
    op = Surface3DEnergyOperator(
        Surface3DConfig(
            parameter_dim=2, surface_feature_dim=6, hidden_dim=16, slice_count=4
        )
    )
    enc = op.encode_surface(
        torch.randn(1, 12, 3),
        torch.randn(1, 12, 3),
        torch.ones(1, 12),
        torch.randn(1, 12, 6),
    )
    return op, enc, torch.randn(1, 20, 3), torch.tensor([[0.5, -0.2]])


def test_torch_export_fallback_round_trips_with_dynamic_batch(tmp_path: Path) -> None:
    op, enc, qxyz, p_sample = _operator_and_inputs()

    rep = export_surface_3d_runtime(
        op,
        enc,
        qxyz,
        tmp_path / "op3d.pt",
        sample_parameters=p_sample,
        prefer_onnx=False,
    )

    assert rep.format_kind == "torch_export"
    assert rep.artifact_path == tmp_path / "op3d.pt2"
    assert rep.artifact_path.is_file()
    assert rep.parity_status is OnnxParityStatus.VERIFIED_PASS
    assert rep.fallback_reason == "ONNX not requested (prefer_onnx=False)"
    doc = rep.document()
    assert doc["format_kind"] == "torch_export"
    assert doc["fallback_reason"] == rep.fallback_reason

    # The saved program is usable on its own, for a batch size other than the sample's.
    loaded = torch.export.load(str(rep.artifact_path)).module()
    p_batch = torch.tensor([[0.1, 0.2], [-0.3, 0.4], [0.0, 0.0]])
    reference = FrozenSurface3DRuntimeModule(op, enc, qxyz).eval()
    with torch.no_grad():
        expected = reference(p_batch)
        actual = loaded(p_batch)
    assert actual.shape == (3, 20, 3)
    torch.testing.assert_close(actual, expected, rtol=1.0e-5, atol=1.0e-6)


def test_missing_onnx_runtime_is_recorded_not_silent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    op, enc, qxyz, p_sample = _operator_and_inputs()
    # A None entry makes ``import onnx`` raise ImportError, as when it is not installed.
    monkeypatch.setitem(sys.modules, "onnx", None)

    rep = export_surface_3d_runtime(
        op, enc, qxyz, tmp_path / "op3d.onnx", sample_parameters=p_sample
    )

    assert rep.format_kind == "torch_export"
    assert rep.artifact_path == tmp_path / "op3d.pt2"
    assert rep.fallback_reason is not None
    assert rep.fallback_reason.startswith("ONNX export unavailable:")
    assert "onnx" in rep.fallback_reason
    assert not (tmp_path / "op3d.onnx").exists()


def test_non_onnx_suffix_reason(tmp_path: Path) -> None:
    op, enc, qxyz, p_sample = _operator_and_inputs()

    rep = export_surface_3d_runtime(
        op, enc, qxyz, tmp_path / "op3d.bin", sample_parameters=p_sample
    )

    assert rep.format_kind == "torch_export"
    assert rep.fallback_reason == "output path suffix '.bin' is not '.onnx'"
