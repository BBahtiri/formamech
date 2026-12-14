"""Which GPU runtime the installed PyTorch drives (NVIDIA CUDA, AMD ROCm or none)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from piginot.fem import torch_sparse_solver as tss


def _fake_torch(
    monkeypatch: pytest.MonkeyPatch,
    *,
    hip: str | None,
    cuda: str | None,
    available: bool,
    name: str = "Fake GPU 0",
) -> None:
    fake = SimpleNamespace(
        version=SimpleNamespace(hip=hip, cuda=cuda),
        cuda=SimpleNamespace(
            is_available=lambda: available, get_device_name=lambda idx: name
        ),
    )
    monkeypatch.setattr(tss, "torch", fake)


def test_an_amd_build_with_a_device_reports_rocm_even_though_cuda_is_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_torch(
        monkeypatch, hip="6.3.0", cuda=None, available=True, name="AMD Instinct"
    )
    info = tss.describe_torch_accelerator()
    assert info["backend"] == "rocm"
    assert info["torch_build"] == "rocm"
    assert info["hip_version"] == "6.3.0" and info["cuda_version"] is None
    assert info["device_available"] is True
    assert info["device_name"] == "AMD Instinct"


def test_an_nvidia_build_with_a_device_reports_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_torch(monkeypatch, hip=None, cuda="12.8", available=True, name="NVIDIA L4")
    info = tss.describe_torch_accelerator()
    assert (info["backend"], info["torch_build"]) == ("cuda", "cuda")
    assert info["cuda_version"] == "12.8" and info["hip_version"] is None


def test_a_gpu_build_without_a_device_reports_none_but_keeps_the_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_torch(monkeypatch, hip="6.3.0", cuda=None, available=False)
    info = tss.describe_torch_accelerator()
    assert info["backend"] == "none"
    assert info["torch_build"] == "rocm"
    assert info["device_available"] is False and info["device_name"] is None


def test_a_cpu_only_build_reports_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_torch(monkeypatch, hip=None, cuda=None, available=False)
    info = tss.describe_torch_accelerator()
    assert (info["backend"], info["torch_build"]) == ("none", "cpu")


def test_a_driver_error_on_the_device_name_does_not_break_the_report(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(idx: int) -> str:
        raise RuntimeError("driver")

    fake = SimpleNamespace(
        version=SimpleNamespace(hip=None, cuda="12.8"),
        cuda=SimpleNamespace(is_available=lambda: True, get_device_name=boom),
    )
    monkeypatch.setattr(tss, "torch", fake)
    info = tss.describe_torch_accelerator()
    assert info["backend"] == "cuda" and info["device_name"] is None


def test_the_workbench_doctor_carries_the_accelerator() -> None:
    from piginot.workbench_api.doctor import run_checks

    doc = run_checks()
    assert set(doc["accelerator"]) == {
        "backend",
        "torch_build",
        "device_available",
        "device_name",
        "hip_version",
        "cuda_version",
    }
