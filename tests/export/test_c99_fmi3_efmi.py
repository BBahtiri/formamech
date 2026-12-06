"""Tests for W3.1 heap-free C99 edge runtime, native FMI 3.0, and eFMI exporters."""

from __future__ import annotations

import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

from piginot.export.c99_codegen import (
    audit_c99_heap_free,
    emit_c99_edge_runtime,
    extract_c99_spec_from_sequential,
    verify_c99_parity,
)
from piginot.export.efmi_export import EfmiTargetProfile, export_efmi_container
from piginot.export.fmi3_native import (
    NativeFmi3Config,
    NativeFmi3CosimRunner,
    export_native_fmi3_fmu,
)


def _make_sample_torch_mlp() -> nn.Sequential:
    torch.manual_seed(42)
    return nn.Sequential(
        nn.Linear(3, 12),
        nn.Tanh(),
        nn.Linear(12, 8),
        nn.Softplus(),
        nn.Linear(8, 2),
    ).double()


def test_c99_codegen_heap_free_and_pytorch_parity(tmp_path: Path) -> None:
    model = _make_sample_torch_mlp()
    mean = np.array([0.2, -0.1, 0.5], dtype=np.float64)
    std = np.array([1.5, 0.8, 2.0], dtype=np.float64)

    spec = extract_c99_spec_from_sequential(
        model,
        model_name="soft-arm-edge",
        input_names=("p1_kpa", "p2_kpa", "load_n"),
        output_names=("tip_strain_pct", "contact_force_n"),
        input_mean=mean,
        input_std=std,
        nfcp_quantile=0.25,
        nfcp_scale=np.array([0.1, 0.2], dtype=np.float64),
        ood_radius=4.5,
        hocbf_limit=5.0,
    )
    res = emit_c99_edge_runtime(spec, tmp_path / "c99", precision="double")
    assert res.zero_heap_verified is True
    assert res.header_path.exists() and res.source_path.exists()
    assert res.static_ram_bytes > 0 and res.flops_per_step > 0

    # Heap auditor catches forbidden dynamic allocation if injected
    ok_bad, viols = audit_c99_heap_free("void f() { void *p = malloc(16); free(p); }")
    assert ok_bad is False
    assert "forbidden_symbol:malloc" in viols

    # Exact PyTorch parity (< 1e-10 in double precision!)
    rng = np.random.default_rng(7)
    xs = rng.normal(0.0, 1.0, size=(20, 3))
    mean_t = torch.tensor(mean, dtype=torch.float64)
    std_t = torch.tensor(std, dtype=torch.float64)
    parity = verify_c99_parity(
        spec,
        res,
        xs,
        lambda x: model((x - mean_t) / std_t),
        tolerance=1.0e-6,
    )
    assert parity.passed is True
    assert parity.max_abs_error < 1.0e-10
    assert parity.max_jacobian_error < 1.0e-10


def test_native_fmi3_fmu_and_efmi_container(tmp_path: Path) -> None:
    model = _make_sample_torch_mlp()
    spec = extract_c99_spec_from_sequential(
        model,
        model_name="ctcr-safety-twin",
        input_names=("q1", "q2", "q3"),
        output_names=("tissue_stress_kpa", "tip_deflection_mm"),
        nfcp_quantile=0.15,
        ood_radius=2.5,
    )

    fmu_path = tmp_path / "ctcr_safety.fmu"
    fmu_res = export_native_fmi3_fmu(
        spec,
        fmu_path,
        config=NativeFmi3Config(
            model_name="ctcr-safety-twin",
            step_size_s=0.001,
            enable_clocks=True,
            enable_event_mode=True,
            enable_directional_derivatives=True,
        ),
    )
    assert fmu_res.fmu_path.exists()
    assert fmu_res.zero_heap_verified is True

    with zipfile.ZipFile(fmu_path, "r") as zf:
        names = set(zf.namelist())
        assert "modelDescription.xml" in names
        assert "sources/buildDescription.xml" in names
        assert "sources/fmi3_wrapper.c" in names
        assert "resources/fmi3_manifest.json" in names
        root = ET.fromstring(zf.read("modelDescription.xml").decode("utf-8"))
        assert root.attrib["fmiVersion"] == "3.0"
        cs = root.find("CoSimulation")
        assert cs is not None
        assert cs.attrib["hasEventMode"] == "true"
        assert cs.attrib["providesDirectionalDerivatives"] == "true"
        assert root.find(".//Clock") is not None
        assert root.find(".//Dimension") is not None

    # Co-simulation stepping + directional derivative vs central FD
    runner = NativeFmi3CosimRunner(spec, step_size_s=0.001)
    runner.enter_initialization_mode()
    runner.exit_initialization_mode()
    u0 = np.array([0.3, -0.4, 0.2], dtype=np.float64)
    step1 = runner.do_step(u_input=u0)
    assert step1.event_handling_needed is False
    seed = np.array([0.5, -0.2, 0.8], dtype=np.float64)
    dd = runner.get_directional_derivative(seed)

    eps = 1.0e-6
    yp = runner.do_step(u_input=u0 + eps * seed).y_output
    ym = runner.do_step(u_input=u0 - eps * seed).y_output
    fd = (yp - ym) / (2.0 * eps)
    assert float(np.max(np.abs(dd - fd))) < 1.0e-6

    # OOD input triggers FMI 3.0 Event Mode
    step_ood = runner.do_step(u_input=np.array([10.0, 0.0, 0.0], dtype=np.float64))
    assert step_ood.event_handling_needed is True
    runner.terminate()

    # eFMI Production Code Container with MCU RAM & 1 kHz timing budget
    efmi_res = export_efmi_container(
        spec,
        tmp_path / "efmi_pkg",
        profile=EfmiTargetProfile(
            target_mcu="arm-cortex-m7-fpu",
            clock_mhz=400.0,
            stack_budget_bytes=8192,
            cycle_budget_us=1000.0,
        ),
    )
    assert efmi_res.manifest_xml_path.exists()
    assert efmi_res.zero_heap_verified is True
    assert efmi_res.within_ram_budget is True
    assert efmi_res.within_timing_budget is True
    assert efmi_res.estimated_exec_us < 100.0
