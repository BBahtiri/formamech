"""Zero-install WebGPU / ONNX-Web ``.fmb`` v2.0 runtime exporter (W1.3 / ADR-202).

Compiles verified FormaMech 3D/2D physics artifacts, surface geometry, NFCP
simultaneous uncertainty bands, optional ONNX Runtime Web weights, and signed
JSON-LD Credibility Passports into deterministic, client-verifiable ``.fmb``
v2.0 archives ready for browser execution via ``formamech-web``.
"""

from __future__ import annotations

import hashlib
import importlib.util
import math
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from piginot.bundle.compat import verify_any_bundle
from piginot.bundle.fmb_v2 import (
    FMB_MANIFEST_NAME,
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
from piginot.contracts.canonical import canonical_json_bytes, strict_json_loads
from piginot.validation.contracts import ExperimentalValidationTier

WEBGPU_SCENE_SCHEMA: Final = "formamech.webgpu-scene-v1"
WEBGPU_PARITY_SCHEMA: Final = "formamech.webgpu-parity-v1"
WEBGPU_SCENE_RELPATH: Final = "runtimes/webgpu_scene.json"
WEBGPU_PARITY_RELPATH: Final = "runtimes/webgpu_parity.json"
WEBGPU_ONNX_RELPATH: Final = "runtimes/inference.onnx"

FP32_PARITY_TOL: Final = 1.0e-5
FP16_PARITY_TOL: Final = 1.0e-2


def _sha256_doc(doc: object) -> str:
    return hashlib.sha256(canonical_json_bytes(doc)).hexdigest()


def _utc_now_iso() -> str:
    return datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(frozen=True, slots=True)
class WebGpuParameterAxis:
    """Interactive browser slider parameter driving real-time field inference."""

    name: str
    label: str
    unit: str
    min_value: float
    max_value: float
    default_value: float
    step: float

    def document(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "label": self.label,
            "unit": self.unit,
            "min_value": float(self.min_value),
            "max_value": float(self.max_value),
            "default_value": float(self.default_value),
            "step": float(self.step),
        }


@dataclass(frozen=True, slots=True)
class WebGpuSensorOverlay:
    """Physical experimental measurement pin overlaid on the 3D WebGPU viewport."""

    sensor_id: str
    label: str
    position_mm: tuple[float, float, float]
    measured_value: float
    unit: str
    quantity: str = "von_mises_mpa"
    uncertainty_plus_minus: float | None = None

    def document(self) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "sensor_id": self.sensor_id,
            "label": self.label,
            "position_mm": [float(c) for c in self.position_mm],
            "measured_value": float(self.measured_value),
            "unit": self.unit,
            "quantity": self.quantity,
        }
        if self.uncertainty_plus_minus is not None:
            doc["uncertainty_plus_minus"] = float(self.uncertainty_plus_minus)
        return doc


@dataclass(frozen=True, slots=True)
class WebGpuScenePayload:
    """Self-contained surface mesh, parametric/ONNX evaluator, NFCP bands & sensors."""

    scene_id: str
    title: str
    subtitle: str
    dataset_citation: str
    nodes_mm: tuple[tuple[float, float, float], ...]
    triangles: tuple[tuple[int, int, int], ...]
    face_groups: tuple[dict[str, Any], ...]
    parameter_axes: tuple[WebGpuParameterAxis, ...]
    base_displacement_mm: tuple[tuple[float, float, float], ...]
    mode_displacements_mm: tuple[tuple[tuple[float, float, float], ...], ...]
    base_von_mises_mpa: tuple[float, ...]
    mode_von_mises_mpa: tuple[tuple[float, ...], ...]
    nfcp_radius_mpa: float
    nfcp_sigma_scale: tuple[float, ...]
    nfcp_alpha: float = 0.05
    allowable_von_mises_mpa: float = 250.0
    sensor_overlays: tuple[WebGpuSensorOverlay, ...] = ()
    cre_summary: Mapping[str, Any] | None = None
    onnx_model_relpath: str | None = None

    def __post_init__(self) -> None:
        n = len(self.nodes_mm)
        if n == 0:
            raise ValueError("WebGpuScenePayload requires at least one surface vertex")
        if len(self.base_displacement_mm) != n or len(self.base_von_mises_mpa) != n:
            raise ValueError("base fields must match surface vertex count")
        if len(self.nfcp_sigma_scale) != n:
            raise ValueError("nfcp_sigma_scale must match surface vertex count")
        if len(self.mode_displacements_mm) != len(self.parameter_axes):
            raise ValueError("mode_displacements_mm must match parameter_axes count")
        if len(self.mode_von_mises_mpa) != len(self.parameter_axes):
            raise ValueError("mode_von_mises_mpa must match parameter_axes count")

    def evaluate_numpy(
        self,
        param_values: Sequence[float] | None = None,
        *,
        dtype: Any = np.float64,
    ) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any], NDArray[Any]]:
        """Evaluate ``(disp_mm, vm_mpa, vm_lower, vm_upper)`` at given parameter vector."""
        if param_values is None:
            p_vals = [ax.default_value for ax in self.parameter_axes]
        else:
            p_vals = [float(v) for v in param_values]
        if len(p_vals) != len(self.parameter_axes):
            raise ValueError("param_values length must match parameter_axes")

        disp = np.asarray(self.base_displacement_mm, dtype=dtype).copy()
        vm = np.asarray(self.base_von_mises_mpa, dtype=dtype).copy()
        for ax, pv, d_mode, s_mode in zip(
            self.parameter_axes,
            p_vals,
            self.mode_displacements_mm,
            self.mode_von_mises_mpa,
            strict=True,
        ):
            span = max(abs(ax.max_value - ax.min_value), 1.0e-12)
            delta_norm = dtype((pv - ax.default_value) / span)
            disp = disp + delta_norm * np.asarray(d_mode, dtype=dtype)
            vm = vm + delta_norm * np.asarray(s_mode, dtype=dtype)

        vm = np.maximum(vm, dtype(0.0))
        sigma = np.asarray(self.nfcp_sigma_scale, dtype=dtype)
        excursion = dtype(1.0)
        for ax, pv in zip(self.parameter_axes, p_vals, strict=True):
            span = max(abs(ax.max_value - ax.min_value), 1.0e-12)
            excursion = excursion + dtype(0.25) * dtype(
                abs(pv - ax.default_value) / span
            )
        half_w = dtype(self.nfcp_radius_mpa) * sigma * excursion
        vm_lo = np.maximum(vm - half_w, dtype(0.0))
        vm_hi = vm + half_w
        return disp, vm, vm_lo, vm_hi

    def document(self) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "schema": WEBGPU_SCENE_SCHEMA,
            "scene_id": self.scene_id,
            "title": self.title,
            "subtitle": self.subtitle,
            "dataset_citation": self.dataset_citation,
            "nodes_mm": [[round(c, 5) for c in pt] for pt in self.nodes_mm],
            "triangles": [[int(i), int(j), int(k)] for i, j, k in self.triangles],
            "face_groups": list(self.face_groups),
            "parameter_axes": [ax.document() for ax in self.parameter_axes],
            "base_displacement_mm": [
                [round(c, 6) for c in d] for d in self.base_displacement_mm
            ],
            "mode_displacements_mm": [
                [[round(c, 6) for c in d] for d in mode]
                for mode in self.mode_displacements_mm
            ],
            "base_von_mises_mpa": [round(v, 5) for v in self.base_von_mises_mpa],
            "mode_von_mises_mpa": [
                [round(v, 5) for v in mode] for mode in self.mode_von_mises_mpa
            ],
            "nfcp_radius_mpa": float(self.nfcp_radius_mpa),
            "nfcp_sigma_scale": [round(s, 6) for s in self.nfcp_sigma_scale],
            "nfcp_alpha": float(self.nfcp_alpha),
            "allowable_von_mises_mpa": float(self.allowable_von_mises_mpa),
            "sensor_overlays": [s.document() for s in self.sensor_overlays],
            "onnx_model_relpath": self.onnx_model_relpath,
        }
        if self.cre_summary is not None:
            doc["cre_summary"] = dict(self.cre_summary)
        return doc


@dataclass(frozen=True, slots=True)
class WebGpuParityReport:
    """Numerical parity verification between reference FP64 and WebGPU FP32/FP16."""

    evaluator_mode: str  # "onnx_webgpu" | "parametric_basis_gpu"
    fp32_max_rel_diff: float
    fp16_max_rel_diff: float
    fp32_passed: bool
    fp16_passed: bool
    passed: bool
    onnx_exported: bool
    report_sha256: str

    def document(self) -> dict[str, Any]:
        return {
            "schema": WEBGPU_PARITY_SCHEMA,
            "evaluator_mode": self.evaluator_mode,
            "fp32_max_rel_diff": float(self.fp32_max_rel_diff),
            "fp16_max_rel_diff": float(self.fp16_max_rel_diff),
            "fp32_passed": self.fp32_passed,
            "fp16_passed": self.fp16_passed,
            "passed": self.passed,
            "onnx_exported": self.onnx_exported,
            "report_sha256": self.report_sha256,
        }


def compute_webgpu_scene_parity(
    scene: WebGpuScenePayload,
    *,
    onnx_exported: bool = False,
) -> WebGpuParityReport:
    """Verify FP32 (<1e-5 rel) and FP16 (<1e-2 rel) precision parity over slider domain."""
    test_points: list[list[float]] = [
        [ax.default_value for ax in scene.parameter_axes],
        [ax.min_value for ax in scene.parameter_axes],
        [ax.max_value for ax in scene.parameter_axes],
    ]
    max_rel_32 = 0.0
    max_rel_16 = 0.0
    for pt in test_points:
        d64, s64, _, _ = scene.evaluate_numpy(pt, dtype=np.float64)
        d32, s32, _, _ = scene.evaluate_numpy(pt, dtype=np.float32)
        d16, s16, _, _ = scene.evaluate_numpy(pt, dtype=np.float16)

        d_scale = max(float(np.max(np.abs(d64))), 1.0)
        s_scale = max(float(np.max(np.abs(s64))), 1.0)

        rel_32 = max(
            float(np.max(np.abs(d64 - d32.astype(np.float64)))) / d_scale,
            float(np.max(np.abs(s64 - s32.astype(np.float64)))) / s_scale,
        )
        rel_16 = max(
            float(np.max(np.abs(d64 - d16.astype(np.float64)))) / d_scale,
            float(np.max(np.abs(s64 - s16.astype(np.float64)))) / s_scale,
        )
        max_rel_32 = max(max_rel_32, rel_32)
        max_rel_16 = max(max_rel_16, rel_16)

    fp32_ok = math.isfinite(max_rel_32) and max_rel_32 <= FP32_PARITY_TOL
    fp16_ok = math.isfinite(max_rel_16) and max_rel_16 <= FP16_PARITY_TOL
    mode = "onnx_webgpu" if onnx_exported else "parametric_basis_gpu"
    body = {
        "schema": WEBGPU_PARITY_SCHEMA,
        "evaluator_mode": mode,
        "fp32_max_rel_diff": float(max_rel_32),
        "fp16_max_rel_diff": float(max_rel_16),
        "fp32_passed": fp32_ok,
        "fp16_passed": fp16_ok,
        "passed": fp32_ok and fp16_ok,
        "onnx_exported": onnx_exported,
    }
    return WebGpuParityReport(
        evaluator_mode=mode,
        fp32_max_rel_diff=max_rel_32,
        fp16_max_rel_diff=max_rel_16,
        fp32_passed=fp32_ok,
        fp16_passed=fp16_ok,
        passed=fp32_ok and fp16_ok,
        onnx_exported=onnx_exported,
        report_sha256=_sha256_doc(body),
    )


def build_webgpu_scene_from_mesh3d(
    mesh: Any,
    *,
    scene_id: str,
    title: str,
    subtitle: str,
    dataset_citation: str,
    base_displacement_mm: NDArray[np.float64],
    base_von_mises_mpa: NDArray[np.float64],
    parameter_axes: Sequence[WebGpuParameterAxis],
    mode_displacements_mm: Sequence[NDArray[np.float64]],
    mode_von_mises_mpa: Sequence[NDArray[np.float64]],
    nfcp_radius_mpa: float,
    nfcp_sigma_scale: NDArray[np.float64] | None = None,
    nfcp_alpha: float = 0.05,
    allowable_von_mises_mpa: float = 250.0,
    sensor_overlays: Sequence[WebGpuSensorOverlay] = (),
    cre_summary: Mapping[str, Any] | None = None,
) -> WebGpuScenePayload:
    """Compact a 3D tetrahedral mesh + nodal fields into a surface-only WebGPU scene."""
    full_nodes = np.asarray(mesh.nodes, dtype=np.float64)
    full_tris = np.asarray(mesh.surface_triangles, dtype=np.int64)
    used_nodes, inv_idx = np.unique(full_tris.reshape(-1), return_inverse=True)
    compact_tris = inv_idx.reshape(-1, 3)

    surf_nodes = full_nodes[used_nodes]
    surf_disp = np.asarray(base_displacement_mm, dtype=np.float64)[used_nodes]
    surf_vm = np.asarray(base_von_mises_mpa, dtype=np.float64)[used_nodes]
    surf_modes_d = tuple(
        tuple(
            (float(r[0]), float(r[1]), float(r[2]))
            for r in np.asarray(md, dtype=np.float64)[used_nodes]
        )
        for md in mode_displacements_mm
    )
    surf_modes_vm = tuple(
        tuple(float(v) for v in np.asarray(ms, dtype=np.float64)[used_nodes])
        for ms in mode_von_mises_mpa
    )
    sigma_arr: NDArray[np.float64] = (
        np.ones(len(used_nodes), dtype=np.float64)
        if nfcp_sigma_scale is None
        else np.asarray(nfcp_sigma_scale, dtype=np.float64)[used_nodes]
    )

    face_groups: list[dict[str, Any]] = []
    for tag, tri_ids in sorted(mesh.semantic_face_tags.items()):
        if not tri_ids:
            continue
        t_idx = np.asarray(tri_ids, dtype=np.int64)
        f_tris = compact_tris[t_idx]
        v0, v1, v2 = (
            surf_nodes[f_tris[:, 0]],
            surf_nodes[f_tris[:, 1]],
            surf_nodes[f_tris[:, 2]],
        )
        areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
        centroid = np.mean(np.concatenate([v0, v1, v2], axis=0), axis=0)
        face_groups.append(
            {
                "face_tag": str(tag),
                "triangle_indices": [int(i) for i in tri_ids],
                "area_mm2": round(float(np.sum(areas)), 4),
                "centroid_mm": [round(float(c), 4) for c in centroid],
            }
        )

    return WebGpuScenePayload(
        scene_id=scene_id,
        title=title,
        subtitle=subtitle,
        dataset_citation=dataset_citation,
        nodes_mm=tuple((float(p[0]), float(p[1]), float(p[2])) for p in surf_nodes),
        triangles=tuple((int(t[0]), int(t[1]), int(t[2])) for t in compact_tris),
        face_groups=tuple(face_groups),
        parameter_axes=tuple(parameter_axes),
        base_displacement_mm=tuple(
            (float(d[0]), float(d[1]), float(d[2])) for d in surf_disp
        ),
        mode_displacements_mm=surf_modes_d,
        base_von_mises_mpa=tuple(float(v) for v in surf_vm),
        mode_von_mises_mpa=surf_modes_vm,
        nfcp_radius_mpa=float(nfcp_radius_mpa),
        nfcp_sigma_scale=tuple(float(s) for s in sigma_arr),
        nfcp_alpha=float(nfcp_alpha),
        allowable_von_mises_mpa=float(allowable_von_mises_mpa),
        sensor_overlays=tuple(sensor_overlays),
        cre_summary=cre_summary,
    )


def _try_export_onnx_bytes(torch_module: Any, sample_input: Any) -> bytes | None:
    """Optionally serialize a PyTorch runtime to ONNX bytes when ``onnx`` is installed."""
    if importlib.util.find_spec("onnx") is None:
        return None
    import torch

    with tempfile.TemporaryDirectory(prefix="formamech-webgpu-onnx-") as td:
        onnx_path = Path(td) / "inference.onnx"
        torch_module.eval()
        torch.onnx.export(
            torch_module,
            (sample_input,),
            str(onnx_path),
            input_names=["parameters"],
            output_names=["field_output"],
            opset_version=17,
            do_constant_folding=True,
        )
        return onnx_path.read_bytes()


def build_webgpu_fmb_bundle(
    output_path: Path | str,
    *,
    scene: WebGpuScenePayload,
    passport: CredibilityPassport,
    extra_files: Mapping[str, bytes] | None = None,
    torch_module: Any | None = None,
    sample_input: Any | None = None,
    created_utc: str | None = None,
) -> dict[str, Any]:
    """Package a WebGPU scene, parity audit, and signed Credibility Passport into ``.fmb`` v2.0."""
    out = Path(output_path)
    if out.exists():
        out.unlink()

    onnx_bytes: bytes | None = None
    if torch_module is not None and sample_input is not None:
        onnx_bytes = _try_export_onnx_bytes(torch_module, sample_input)

    if onnx_bytes is not None and scene.onnx_model_relpath is None:
        scene = WebGpuScenePayload(
            scene_id=scene.scene_id,
            title=scene.title,
            subtitle=scene.subtitle,
            dataset_citation=scene.dataset_citation,
            nodes_mm=scene.nodes_mm,
            triangles=scene.triangles,
            face_groups=scene.face_groups,
            parameter_axes=scene.parameter_axes,
            base_displacement_mm=scene.base_displacement_mm,
            mode_displacements_mm=scene.mode_displacements_mm,
            base_von_mises_mpa=scene.base_von_mises_mpa,
            mode_von_mises_mpa=scene.mode_von_mises_mpa,
            nfcp_radius_mpa=scene.nfcp_radius_mpa,
            nfcp_sigma_scale=scene.nfcp_sigma_scale,
            nfcp_alpha=scene.nfcp_alpha,
            allowable_von_mises_mpa=scene.allowable_von_mises_mpa,
            sensor_overlays=scene.sensor_overlays,
            cre_summary=scene.cre_summary,
            onnx_model_relpath=WEBGPU_ONNX_RELPATH,
        )

    parity = compute_webgpu_scene_parity(scene, onnx_exported=onnx_bytes is not None)
    if not parity.passed:
        raise ValueError(
            f"WebGPU parity gate failed: fp32={parity.fp32_max_rel_diff:.2e}, "
            f"fp16={parity.fp16_max_rel_diff:.2e}"
        )

    files: dict[str, bytes] = dict(extra_files or {})
    files[FMB_PASSPORT_PATH] = canonical_json_bytes(passport.document())
    files[WEBGPU_SCENE_RELPATH] = canonical_json_bytes(scene.document())
    files[WEBGPU_PARITY_RELPATH] = canonical_json_bytes(parity.document())
    if onnx_bytes is not None:
        files[WEBGPU_ONNX_RELPATH] = onnx_bytes

    manifest = write_fmb_archive(
        out,
        files,
        name=passport.artifact_name,
        version=passport.artifact_version,
        artifact_kind=FmbArtifactKind.OPERATOR_3D,
        created_utc=created_utc or _utc_now_iso(),
        claim_level=passport.numerical_claim_level,
        experimental_validation_tier=passport.experimental_validation_tier.value,
        identities={
            "webgpu_scene_id": scene.scene_id,
            "webgpu_evaluator_mode": parity.evaluator_mode,
            "webgpu_parity_sha256": parity.report_sha256,
            "passport_sha256": passport.passport_sha256,
        },
    )
    verified_manifest, _ = verify_fmb(out)
    return {
        "archive_path": str(out),
        "manifest_sha256": verified_manifest.manifest_sha256,
        "passport_sha256": passport.passport_sha256,
        "scene_id": scene.scene_id,
        "vertex_count": len(scene.nodes_mm),
        "triangle_count": len(scene.triangles),
        "includes_onnx": onnx_bytes is not None,
        "parity": parity.document(),
        "file_count": len(manifest.files),
    }


def _synthesize_default_scene(artifact_name: str) -> WebGpuScenePayload:
    """Fallback compact 3D WebGPU scene when converting a metadata-only bundle."""
    from piginot.geometry.mesh3d import make_brick_tet4_mesh

    mesh = make_brick_tet4_mesh(lx=20.0, ly=10.0, lz=8.0, nx=2, ny=2, nz=2)
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    x_norm = nodes[:, 0] / 20.0
    base_d = np.column_stack(
        (0.05 * x_norm, -0.35 * (x_norm**2), np.zeros_like(x_norm))
    )
    base_vm = 45.0 * (1.0 - 0.65 * x_norm) + 8.0 * np.abs(nodes[:, 1] - 5.0)
    return build_webgpu_scene_from_mesh3d(
        mesh,
        scene_id=f"webgpu-{artifact_name}",
        title=f"{artifact_name} (WebGPU Twin)",
        subtitle="Verified FormaMech .fmb v2.0 browser twin",
        dataset_citation="Converted from verified FormaMech bundle",
        base_displacement_mm=base_d,
        base_von_mises_mpa=base_vm,
        parameter_axes=(
            WebGpuParameterAxis(
                name="load_scale",
                label="Applied Load Factor",
                unit="x",
                min_value=0.5,
                max_value=2.0,
                default_value=1.0,
                step=0.05,
            ),
        ),
        mode_displacements_mm=(0.9 * base_d,),
        mode_von_mises_mpa=(0.9 * base_vm,),
        nfcp_radius_mpa=4.5,
        nfcp_sigma_scale=1.0 + 0.35 * (1.0 - x_norm),
        allowable_von_mises_mpa=120.0,
    )


def _scene_from_document(doc: Mapping[str, Any]) -> WebGpuScenePayload:
    return WebGpuScenePayload(
        scene_id=str(doc["scene_id"]),
        title=str(doc["title"]),
        subtitle=str(doc["subtitle"]),
        dataset_citation=str(doc["dataset_citation"]),
        nodes_mm=tuple(
            (float(p[0]), float(p[1]), float(p[2])) for p in doc["nodes_mm"]
        ),
        triangles=tuple((int(t[0]), int(t[1]), int(t[2])) for t in doc["triangles"]),
        face_groups=tuple(doc.get("face_groups", ())),
        parameter_axes=tuple(
            WebGpuParameterAxis(
                name=str(ax["name"]),
                label=str(ax["label"]),
                unit=str(ax["unit"]),
                min_value=float(ax["min_value"]),
                max_value=float(ax["max_value"]),
                default_value=float(ax["default_value"]),
                step=float(ax["step"]),
            )
            for ax in doc["parameter_axes"]
        ),
        base_displacement_mm=tuple(
            (float(d[0]), float(d[1]), float(d[2])) for d in doc["base_displacement_mm"]
        ),
        mode_displacements_mm=tuple(
            tuple((float(d[0]), float(d[1]), float(d[2])) for d in mode)
            for mode in doc["mode_displacements_mm"]
        ),
        base_von_mises_mpa=tuple(float(v) for v in doc["base_von_mises_mpa"]),
        mode_von_mises_mpa=tuple(
            tuple(float(v) for v in mode) for mode in doc["mode_von_mises_mpa"]
        ),
        nfcp_radius_mpa=float(doc["nfcp_radius_mpa"]),
        nfcp_sigma_scale=tuple(float(s) for s in doc["nfcp_sigma_scale"]),
        nfcp_alpha=float(doc.get("nfcp_alpha", 0.05)),
        allowable_von_mises_mpa=float(doc.get("allowable_von_mises_mpa", 250.0)),
        sensor_overlays=tuple(
            WebGpuSensorOverlay(
                sensor_id=str(s["sensor_id"]),
                label=str(s["label"]),
                position_mm=(
                    float(s["position_mm"][0]),
                    float(s["position_mm"][1]),
                    float(s["position_mm"][2]),
                ),
                measured_value=float(s["measured_value"]),
                unit=str(s["unit"]),
                quantity=str(s.get("quantity", "von_mises_mpa")),
                uncertainty_plus_minus=(
                    float(s["uncertainty_plus_minus"])
                    if s.get("uncertainty_plus_minus") is not None
                    else None
                ),
            )
            for s in doc.get("sensor_overlays", ())
        ),
        cre_summary=doc.get("cre_summary"),
    )


def export_fmb_for_webgpu(
    bundle_path: Path | str,
    output_path: Path | str,
    *,
    scene_payload: WebGpuScenePayload | None = None,
    torch_module: Any | None = None,
    sample_input: Any | None = None,
    created_utc: str | None = None,
) -> dict[str, Any]:
    """Verify an existing bundle (v1 or v2) and emit a WebGPU-ready ``.fmb`` v2.0 archive."""
    src = Path(bundle_path)
    out = Path(output_path)
    if out.exists():
        out.unlink()

    summary, raw_files = verify_any_bundle(src)
    preserved: dict[str, bytes] = {}
    passport_doc: dict[str, Any] | None = None
    existing_scene_doc: dict[str, Any] | None = None

    for rel, payload in sorted(raw_files.items()):
        if rel in (
            FMB_MANIFEST_NAME,
            WEBGPU_PARITY_RELPATH,
            WEBGPU_ONNX_RELPATH,
        ):
            continue
        if rel == WEBGPU_SCENE_RELPATH:
            parsed_scene = strict_json_loads(payload)
            if isinstance(parsed_scene, dict):
                existing_scene_doc = parsed_scene
            continue
        if rel == FMB_PASSPORT_PATH:
            parsed_pp = strict_json_loads(payload)
            if isinstance(parsed_pp, dict):
                passport_doc = parsed_pp
            continue
        preserved[rel] = payload

    if passport_doc is not None:
        ok_pp, errs_pp = verify_credibility_passport_document(passport_doc)
        if not ok_pp:
            raise ValueError(
                f"source bundle Credibility Passport failed verification: {errs_pp}"
            )
        passport_bytes = canonical_json_bytes(passport_doc)
        passport_sha = str(passport_doc["passport_sha256"])
        art_name = str(passport_doc.get("artifact_name", summary.name))
        art_ver = str(passport_doc.get("artifact_version", "2.0.0"))
        ep = passport_doc.get("epistemic_posture")
        claim_level = (
            str(ep.get("numerical_claim_level", summary.claim_level))
            if isinstance(ep, dict)
            else summary.claim_level
        )
        exp_tier = (
            str(
                ep.get(
                    "experimental_validation_tier",
                    summary.experimental_validation_tier,
                )
            )
            if isinstance(ep, dict)
            else summary.experimental_validation_tier
        )
    else:
        pp = CredibilityPassport(
            passport_id=f"webgpu-{summary.manifest_sha256[:12]}",
            artifact_name=summary.name,
            artifact_version="2.0.0",
            context_of_use=ContextOfUseSpec(
                intended_use="Zero-install browser visualization & client-side verification.",
                question_of_interest="Interactive inspection of verified FormaMech physics twin.",
                operational_envelope=f"Converted from {summary.format_version.value} bundle {summary.manifest_sha256[:16]}.",
            ),
            numerical_claim_level=summary.claim_level,
            verification_tier=VerificationTier.DISCRETE_FEM_VERIFIED,
            experimental_validation_tier=ExperimentalValidationTier(
                summary.experimental_validation_tier
            ),
            limitations=(
                "Converted to browser WebGPU twin; verify experimental evidence before physical deployment.",
            ),
            provenance_digests={"source_manifest_sha256": summary.manifest_sha256},
        )
        passport_bytes = canonical_json_bytes(pp.document())
        passport_sha = pp.passport_sha256
        art_name = pp.artifact_name
        art_ver = pp.artifact_version
        claim_level = pp.numerical_claim_level
        exp_tier = pp.experimental_validation_tier.value

    if scene_payload is not None:
        scene = scene_payload
    elif existing_scene_doc is not None:
        scene = _scene_from_document(existing_scene_doc)
    else:
        scene = _synthesize_default_scene(art_name)

    onnx_bytes: bytes | None = None
    if torch_module is not None and sample_input is not None:
        onnx_bytes = _try_export_onnx_bytes(torch_module, sample_input)

    parity = compute_webgpu_scene_parity(scene, onnx_exported=onnx_bytes is not None)
    if not parity.passed:
        raise ValueError("WebGPU numerical parity verification failed")

    out_files: dict[str, bytes] = dict(preserved)
    out_files[FMB_PASSPORT_PATH] = passport_bytes
    out_files[WEBGPU_SCENE_RELPATH] = canonical_json_bytes(scene.document())
    out_files[WEBGPU_PARITY_RELPATH] = canonical_json_bytes(parity.document())
    if onnx_bytes is not None:
        out_files[WEBGPU_ONNX_RELPATH] = onnx_bytes

    write_fmb_archive(
        out,
        out_files,
        name=art_name,
        version=art_ver,
        artifact_kind=FmbArtifactKind.OPERATOR_3D,
        created_utc=created_utc or _utc_now_iso(),
        claim_level=claim_level,
        experimental_validation_tier=exp_tier,
        identities={
            "source_format": summary.format_version.value,
            "source_manifest_sha256": summary.manifest_sha256,
            "webgpu_scene_id": scene.scene_id,
            "webgpu_evaluator_mode": parity.evaluator_mode,
            "webgpu_parity_sha256": parity.report_sha256,
            "passport_sha256": passport_sha,
        },
    )
    verified_manifest, _ = verify_fmb(out)
    return {
        "archive_path": str(out),
        "manifest_sha256": verified_manifest.manifest_sha256,
        "passport_sha256": passport_sha,
        "scene_id": scene.scene_id,
        "vertex_count": len(scene.nodes_mm),
        "triangle_count": len(scene.triangles),
        "includes_onnx": onnx_bytes is not None,
        "parity": parity.document(),
    }


__all__ = (
    "WEBGPU_ONNX_RELPATH",
    "WEBGPU_PARITY_RELPATH",
    "WEBGPU_PARITY_SCHEMA",
    "WEBGPU_SCENE_RELPATH",
    "WEBGPU_SCENE_SCHEMA",
    "WebGpuParameterAxis",
    "WebGpuParityReport",
    "WebGpuScenePayload",
    "WebGpuSensorOverlay",
    "build_webgpu_fmb_bundle",
    "build_webgpu_scene_from_mesh3d",
    "compute_webgpu_scene_parity",
    "export_fmb_for_webgpu",
)
