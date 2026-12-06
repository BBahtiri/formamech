"""Tests for zero-install WebGPU .fmb v2.0 exporter and parity gate (W1.3)."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np

from piginot.bundle import (
    FMB_PASSPORT_PATH,
    FmbArtifactKind,
    verify_fmb,
    write_fmb_archive,
)
from piginot.certify.passport import (
    ContextOfUseSpec,
    CredibilityPassport,
    verify_credibility_passport_document,
)
from piginot.certify.receipt import VerificationTier
from piginot.contracts import canonical_json_bytes, strict_json_loads
from piginot.export.webgpu_export import (
    WEBGPU_PARITY_RELPATH,
    WEBGPU_SCENE_RELPATH,
    WebGpuParameterAxis,
    WebGpuSensorOverlay,
    build_webgpu_fmb_bundle,
    build_webgpu_scene_from_mesh3d,
    export_fmb_for_webgpu,
)
from piginot.geometry.mesh3d import make_brick_tet4_mesh
from piginot.mcp_server import FormaMechMcpServer
from piginot.validation.contracts import ExperimentalValidationTier


def test_build_and_verify_webgpu_fmb_bundle_with_sensors(tmp_path: Path) -> None:
    mesh = make_brick_tet4_mesh(lx=30.0, ly=10.0, lz=8.0, nx=3, ny=2, nz=2)
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    x_norm = nodes[:, 0] / 30.0
    base_d = np.column_stack(
        (0.08 * x_norm, -0.45 * (x_norm**2), np.zeros_like(x_norm))
    )
    base_vm = 60.0 * (1.0 - 0.7 * x_norm) + 4.0 * np.abs(nodes[:, 1] - 5.0)

    scene = build_webgpu_scene_from_mesh3d(
        mesh,
        scene_id="lug-webgpu-test",
        title="3D Structural Lug",
        subtitle="Real-time WebGPU NFCP verified twin",
        dataset_citation="Synthetic 3D test lug",
        base_displacement_mm=base_d,
        base_von_mises_mpa=base_vm,
        parameter_axes=(
            WebGpuParameterAxis(
                name="load_factor",
                label="Tip Load",
                unit="kN",
                min_value=1.0,
                max_value=5.0,
                default_value=2.5,
                step=0.1,
            ),
        ),
        mode_displacements_mm=(1.2 * base_d,),
        mode_von_mises_mpa=(1.2 * base_vm,),
        nfcp_radius_mpa=3.2,
        allowable_von_mises_mpa=150.0,
        sensor_overlays=(
            WebGpuSensorOverlay(
                sensor_id="SG-01",
                label="Root Gauge",
                position_mm=(3.0, 10.0, 4.0),
                measured_value=62.5,
                unit="MPa",
                uncertainty_plus_minus=2.0,
            ),
        ),
    )

    passport = CredibilityPassport(
        passport_id="webgpu-test-pp",
        artifact_name="lug-webgpu-test",
        artifact_version="2.0.0",
        context_of_use=ContextOfUseSpec(
            intended_use="Browser visualization and NFCP bound inspection.",
            question_of_interest="Does peak von Mises stay below 150 MPa?",
            operational_envelope="Tip load 1..5 kN.",
        ),
        numerical_claim_level="HOLDOUT_VERIFIED",
        verification_tier=VerificationTier.CONFORMAL_BOUNDED,
        experimental_validation_tier=ExperimentalValidationTier.UNVALIDATED,
        limitations=("Synthetic 3D test lug only; not physically validated.",),
        provenance_digests={"scene_id": "lug-webgpu-test"},
    )

    out_fmb = tmp_path / "lug_webgpu.fmb"
    res = build_webgpu_fmb_bundle(out_fmb, scene=scene, passport=passport)
    assert out_fmb.is_file()
    assert res["parity"]["passed"] is True
    assert res["parity"]["fp32_passed"] is True
    assert res["parity"]["fp16_passed"] is True
    assert res["vertex_count"] > 0 and res["triangle_count"] > 0

    verified_manifest, _ = verify_fmb(out_fmb)
    assert verified_manifest.manifest_sha256 == res["manifest_sha256"]

    with zipfile.ZipFile(out_fmb, "r") as zf:
        names = set(zf.namelist())
        assert {FMB_PASSPORT_PATH, WEBGPU_SCENE_RELPATH, WEBGPU_PARITY_RELPATH} <= names
        pp_doc = strict_json_loads(zf.read(FMB_PASSPORT_PATH).decode("utf-8"))
        assert isinstance(pp_doc, dict)
        ok_pp, errs_pp = verify_credibility_passport_document(pp_doc)
        assert ok_pp is True and errs_pp == ()


def test_export_fmb_for_webgpu_via_mcp_oracle_tool(tmp_path: Path) -> None:
    passport = CredibilityPassport(
        passport_id="mcp-webgpu-pp",
        artifact_name="mcp-twin",
        artifact_version="2.0.0",
        context_of_use=ContextOfUseSpec(
            intended_use="MCP oracle export check",
            question_of_interest="WebGPU twin parity",
            operational_envelope="Nominal load envelope",
        ),
        numerical_claim_level="NOT_VERIFIED",
        verification_tier=VerificationTier.DISCRETE_FEM_VERIFIED,
        experimental_validation_tier=ExperimentalValidationTier.UNVALIDATED,
        limitations=("Unit-test placeholder passport.",),
        provenance_digests={"source": "unit-test"},
    )
    src_fmb = tmp_path / "source.fmb"
    write_fmb_archive(
        src_fmb,
        {FMB_PASSPORT_PATH: canonical_json_bytes(passport.document())},
        name="mcp-twin",
        version="2.0.0",
        artifact_kind=FmbArtifactKind.OPERATOR_3D,
        created_utc="2026-12-06T00:00:00Z",
    )

    server = FormaMechMcpServer(tmp_path, profile="oracle")
    res = server.call_tool(
        "export_qualified_twin",
        {
            "bundle_path": "source.fmb",
            "output_path": "out_webgpu.fmb",
            "target": "webgpu",
        },
    )
    assert res["exported"] is True
    assert res["target"] == "webgpu"
    assert res["parity"]["passed"] is True
    m1, _ = verify_fmb(tmp_path / "out_webgpu.fmb")
    assert m1.manifest_sha256 == res["manifest_sha256"]

    # Direct idempotent re-export preserves scene
    re_out = tmp_path / "re_webgpu.fmb"
    res2 = export_fmb_for_webgpu(tmp_path / "out_webgpu.fmb", re_out)
    assert res2["parity"]["passed"] is True
    m2, _ = verify_fmb(re_out)
    assert m2.name == "mcp-twin"
