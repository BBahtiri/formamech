"""eFMI (FMI for Embedded Systems) Production Code Container exporter (W3.1).

Packages a deterministic, heap-free C99 FormaMech runtime alongside its static
RAM/stack budget certificate, worst-case FLOPs timing estimate for a target
MCU/ECU, and SIL/PIL behavioral reference test vectors into an eFMI container
directory or ``.fmu``/``.zip`` bundle.
"""

from __future__ import annotations

import hashlib
import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from piginot.contracts.canonical import canonical_json_bytes
from piginot.export.c99_codegen import (
    C99NetworkSpec,
    _safe_c_prefix,
    emit_c99_edge_runtime,
    evaluate_c99_spec_reference,
)

FloatArray = NDArray[np.float64]
EFMI_CONTAINER_SCHEMA: Final = "formamech.efmi-production-v1"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True, slots=True)
class EfmiTargetProfile:
    """Target embedded microcontroller / ECU hardware budget profile."""

    target_mcu: str = "arm-cortex-m7-fpu"
    clock_mhz: float = 400.0
    flops_per_cycle: float = 0.5  # conservative scalar FPU throughput
    stack_budget_bytes: int = 8192
    cycle_budget_us: float = 1000.0  # 1 kHz hard real-time deadline


@dataclass(frozen=True, slots=True)
class EfmiContainerResult:
    """Auditable eFMI Production Code Container packaging summary."""

    container_dir: Path
    manifest_xml_path: Path
    production_c_path: Path
    production_h_path: Path
    behavioral_vectors_path: Path
    target_mcu: str
    static_ram_bytes: int
    estimated_exec_us: float
    within_ram_budget: bool
    within_timing_budget: bool
    zero_heap_verified: bool
    receipt_sha256: str

    def document(self) -> dict[str, Any]:
        return {
            "schema": EFMI_CONTAINER_SCHEMA,
            "container_dir": str(self.container_dir),
            "manifest_xml_path": str(self.manifest_xml_path),
            "production_c_path": str(self.production_c_path),
            "production_h_path": str(self.production_h_path),
            "behavioral_vectors_path": str(self.behavioral_vectors_path),
            "target_mcu": self.target_mcu,
            "static_ram_bytes": self.static_ram_bytes,
            "estimated_exec_us": float(self.estimated_exec_us),
            "within_ram_budget": self.within_ram_budget,
            "within_timing_budget": self.within_timing_budget,
            "zero_heap_verified": self.zero_heap_verified,
            "receipt_sha256": self.receipt_sha256,
        }


def _render_efmi_manifest_xml(
    model_id: str,
    profile: EfmiTargetProfile,
    static_ram_bytes: int,
    estimated_exec_us: float,
    c99_sha256: str,
) -> str:
    root = ET.Element(
        "efmiManifest",
        {
            "efmiVersion": "1.0.0",
            "generator": "FormaMech 2.0 eFMI Production Code Exporter",
            "modelIdentifier": model_id,
        },
    )
    prod = ET.SubElement(
        root,
        "ProductionCode",
        {
            "id": f"{model_id}_c99_prod",
            "targetArchitecture": profile.target_mcu,
            "language": "C99",
            "heapAllocations": "0",
            "staticRamBytes": str(static_ram_bytes),
            "estimatedExecutionMicroseconds": f"{estimated_exec_us:.4f}",
            "sourceSha256": c99_sha256,
        },
    )
    ET.SubElement(
        prod, "File", {"path": f"ProductionCode/{model_id}.h", "role": "header"}
    )
    ET.SubElement(
        prod, "File", {"path": f"ProductionCode/{model_id}.c", "role": "source"}
    )
    beh = ET.SubElement(root, "BehavioralModel", {"id": f"{model_id}_sil_reference"})
    ET.SubElement(
        beh,
        "File",
        {"path": "BehavioralModel/reference_vectors.json", "role": "test_vectors"},
    )
    ET.indent(root, space="  ")
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(
        root, encoding="unicode"
    )


def export_efmi_container(
    spec: C99NetworkSpec,
    output_dir: Path | str,
    *,
    profile: EfmiTargetProfile | None = None,
    precision: str = "double",
    reference_inputs: FloatArray | None = None,
) -> EfmiContainerResult:
    """Export an eFMI Production Code Container with SIL/PIL reference vectors."""
    prof = profile or EfmiTargetProfile()
    out_dir = Path(output_dir)
    prod_dir = out_dir / "ProductionCode"
    beh_dir = out_dir / "BehavioralModel"
    prod_dir.mkdir(parents=True, exist_ok=True)
    beh_dir.mkdir(parents=True, exist_ok=True)

    model_id = _safe_c_prefix(spec.model_name)
    codegen = emit_c99_edge_runtime(
        spec, prod_dir, model_prefix=model_id, precision=precision
    )

    flops_per_us = prof.clock_mhz * prof.flops_per_cycle  # MFLOPS == FLOPs / us
    estimated_exec_us = float(codegen.flops_per_step) / max(flops_per_us, 1.0e-6)
    within_ram = codegen.static_ram_bytes <= prof.stack_budget_bytes
    within_time = estimated_exec_us <= prof.cycle_budget_us

    # Deterministic SIL/PIL behavioral reference vectors
    rng = np.random.default_rng(101)
    test_x = (
        rng.normal(0.0, 0.5, size=(12, spec.in_dim))
        if reference_inputs is None
        else np.asarray(reference_inputs, dtype=np.float64)
    )
    if test_x.ndim == 1:
        test_x = test_x[None, :]

    vectors: list[dict[str, Any]] = []
    for idx, x_row in enumerate(test_x):
        y, y_up, _, ood = evaluate_c99_spec_reference(spec, x_row, precision=precision)
        vectors.append(
            {
                "case_index": idx,
                "x": [float(v) for v in x_row],
                "y": [float(v) for v in y],
                "y_upper_nfcp": [float(v) for v in y_up],
                "ood_distance": float(ood),
            }
        )

    beh_path = beh_dir / "reference_vectors.json"
    beh_path.write_text(
        json.dumps(
            {
                "model_identifier": model_id,
                "precision": precision,
                "vectors": vectors,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    manifest_xml = _render_efmi_manifest_xml(
        model_id,
        prof,
        codegen.static_ram_bytes,
        estimated_exec_us,
        codegen.source_sha256,
    )
    manifest_xml_path = out_dir / "manifest.xml"
    manifest_xml_path.write_text(manifest_xml, encoding="utf-8")

    receipt_body = {
        "schema": EFMI_CONTAINER_SCHEMA,
        "model_identifier": model_id,
        "target_mcu": prof.target_mcu,
        "static_ram_bytes": codegen.static_ram_bytes,
        "estimated_exec_us": round(estimated_exec_us, 6),
        "within_ram_budget": within_ram,
        "within_timing_budget": within_time,
        "zero_heap_verified": codegen.zero_heap_verified,
        "c99_source_sha256": codegen.source_sha256,
    }
    receipt_sha = _sha256_bytes(canonical_json_bytes(receipt_body))
    receipt_body["receipt_sha256"] = receipt_sha
    (out_dir / "efmi_receipt.json").write_text(
        json.dumps(receipt_body, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    return EfmiContainerResult(
        container_dir=out_dir,
        manifest_xml_path=manifest_xml_path,
        production_c_path=codegen.source_path,
        production_h_path=codegen.header_path,
        behavioral_vectors_path=beh_path,
        target_mcu=prof.target_mcu,
        static_ram_bytes=codegen.static_ram_bytes,
        estimated_exec_us=estimated_exec_us,
        within_ram_budget=within_ram,
        within_timing_budget=within_time,
        zero_heap_verified=codegen.zero_heap_verified,
        receipt_sha256=receipt_sha,
    )


__all__ = (
    "EFMI_CONTAINER_SCHEMA",
    "EfmiContainerResult",
    "EfmiTargetProfile",
    "export_efmi_container",
)
