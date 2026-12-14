"""Inspection and qualification sidecar for ``formamech.parametric-3d-bundle-v1``.

The 3D bundle is a directory (``bundle.json`` plus weights) written by
:func:`piginot.training.parametric_3d_engine.save_parametric_3d_bundle`. Its
manifest hashes the weights, so it cannot be altered silently, but it is written
at training time and so always carries ``NOT_VERIFIED``: a claim has to be
earned afterwards against held-out solves.

That earned claim lives next to the bundle in ``qualification.json`` (the
report from :func:`qualify_parametric_3d_bundle`, which names the bundle it
belongs to by content hash). The sidecar is not part of the bundle manifest, so
qualifying never changes the bundle's own hashes, and a sidecar copied to a
different bundle is ignored because the hashes disagree.

A second sidecar, ``discretization_check.json``, holds the mesh-size sensitivity
report from :func:`piginot.training.parametric_3d_discretization.check_parametric_3d_discretization`
under the same rule: it names its bundle by content hash, lives outside the
bundle manifest and is ignored when the hashes disagree. It adds evidence about
remeshing and never changes the claim level granted by qualification.

Scope: numerical agreement with the discrete FEM model on unseen designs, never
experimental validation.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Final

from piginot.contracts import canonical_json_bytes

PARAMETRIC_3D_MANIFEST_NAME: Final = "bundle.json"
QUALIFICATION_NAME: Final = "qualification.json"
DISCRETIZATION_NAME: Final = "discretization_check.json"
NOT_VERIFIED: Final = "NOT_VERIFIED"

SCOPE_NOTE: Final = (
    "Numerical agreement with the discrete finite-element model on unseen designs "
    "inside the parameter envelope; not experimental validation."
)


def is_parametric_3d_bundle(path: Path | str) -> bool:
    """True when ``path`` is a directory holding a parametric 3D bundle manifest."""
    from piginot.training.parametric_3d_engine import PARAMETRIC_3D_BUNDLE_SCHEMA

    manifest = Path(path) / PARAMETRIC_3D_MANIFEST_NAME
    if not manifest.is_file():
        return False
    try:
        doc = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(doc, dict) and doc.get("schema") == PARAMETRIC_3D_BUNDLE_SCHEMA


def write_qualification(bundle_dir: Path | str, document: dict[str, Any]) -> Path:
    """Store a qualification report beside the bundle it names."""
    out = Path(bundle_dir) / QUALIFICATION_NAME
    out.write_bytes(canonical_json_bytes(document) + b"\n")
    return out


def read_qualification(
    bundle_dir: Path | str, *, bundle_hash: str
) -> tuple[dict[str, Any] | None, str | None]:
    """The sidecar report for this bundle, or ``(None, why)`` when none applies."""
    from piginot.training.parametric_3d_engine import (
        PARAMETRIC_3D_QUALIFICATION_SCHEMA,
    )

    path = Path(bundle_dir) / QUALIFICATION_NAME
    if not path.is_file():
        return None, "no qualification report"
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return None, f"qualification report unreadable: {exc}"
    if (
        not isinstance(doc, dict)
        or doc.get("schema") != PARAMETRIC_3D_QUALIFICATION_SCHEMA
    ):
        return None, "qualification report has an unexpected schema"
    if doc.get("bundle_hash") != bundle_hash:
        return None, "qualification report belongs to a different bundle"
    return doc, None


def write_discretization_check(
    bundle_dir: Path | str, document: dict[str, Any]
) -> Path:
    """Store a discretization check report beside the bundle it names."""
    out = Path(bundle_dir) / DISCRETIZATION_NAME
    out.write_bytes(canonical_json_bytes(document) + b"\n")
    return out


def read_discretization_check(
    bundle_dir: Path | str, *, bundle_hash: str
) -> tuple[dict[str, Any] | None, str | None]:
    """The discretization report for this bundle, or ``(None, why)`` when none applies."""
    from piginot.training.parametric_3d_discretization import (
        PARAMETRIC_3D_DISCRETIZATION_SCHEMA,
    )

    path = Path(bundle_dir) / DISCRETIZATION_NAME
    if not path.is_file():
        return None, "no discretization check"
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return None, f"discretization check unreadable: {exc}"
    if (
        not isinstance(doc, dict)
        or doc.get("schema") != PARAMETRIC_3D_DISCRETIZATION_SCHEMA
    ):
        return None, "discretization check has an unexpected schema"
    if doc.get("bundle_hash") != bundle_hash:
        return None, "discretization check belongs to a different bundle"
    return doc, None


def discretization_summary(report: dict[str, Any] | None) -> dict[str, Any] | None:
    """The few fields of a discretization report worth showing next to a claim."""
    if report is None:
        return None
    summary = report.get("summary")
    summary = summary if isinstance(summary, dict) else {}
    return {
        "verdict": report.get("verdict"),
        "passed": bool(report.get("passed")),
        "spec_mesh_size_mm": report.get("spec_mesh_size_mm"),
        "tested_mesh_sizes_mm": summary.get("tested_mesh_sizes_mm"),
        "design_count": summary.get("design_count"),
        "worst_surrogate_error": summary.get("worst_surrogate_error"),
        "worst_surrogate_spread": summary.get("worst_surrogate_spread"),
        "worst_reference_drift_at_spec_mesh": summary.get(
            "worst_reference_drift_at_spec_mesh"
        ),
        "findings": report.get("findings"),
        "sha256": hashlib.sha256(canonical_json_bytes(report)).hexdigest(),
    }


def verified_claim_level(qualification: dict[str, Any] | None) -> str:
    """The claim a qualification report grants; ``NOT_VERIFIED`` unless it passed."""
    if qualification is None or qualification.get("passed") is not True:
        return NOT_VERIFIED
    return str(qualification.get("granted_claim_level", NOT_VERIFIED))


def inspect_parametric_3d_bundle(bundle_dir: Path | str) -> dict[str, Any]:
    """Verify the bundle's digests, then say what it serves and what it has earned."""
    from piginot.training.parametric_3d_engine import load_parametric_3d_bundle

    root = Path(bundle_dir).resolve()
    bundle = load_parametric_3d_bundle(root)  # raises on any digest mismatch
    raw = json.loads((root / PARAMETRIC_3D_MANIFEST_NAME).read_text(encoding="utf-8"))
    qualification, qualification_note = read_qualification(
        root, bundle_hash=bundle.bundle_hash
    )
    verified = verified_claim_level(qualification)
    discretization, discretization_note = read_discretization_check(
        root, bundle_hash=bundle.bundle_hash
    )

    files: dict[str, dict[str, Any]] = {}
    for name in sorted(p.name for p in root.iterdir() if p.is_file()):
        data = (root / name).read_bytes()
        files[name] = {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}

    spec = bundle.spec
    return {
        "format": str(raw["schema"]),
        "name": spec.name,
        "template": spec.template_name,
        "bundle_hash": bundle.bundle_hash,
        "manifest_sha256": str(raw["manifest_sha256"]),
        "integrity": "verified",
        "claim_level": verified,
        "trained_claim_level": bundle.claim_level,
        "qualification": None
        if qualification is None
        else {
            "passed": bool(qualification.get("passed")),
            "granted_claim_level": str(qualification.get("granted_claim_level")),
            "holdout_count": qualification.get("holdout_count"),
            "ood_probe_count": qualification.get("ood_probe_count"),
            "ood_refusal_rate": qualification.get("ood_refusal_rate"),
            "mean_displacement_rel_l2": qualification.get("mean_displacement_rel_l2"),
            "max_displacement_rel_l2": qualification.get("max_displacement_rel_l2"),
            "mean_error_limit": qualification.get("mean_error_limit"),
            "reason": qualification.get("reason"),
            "sha256": hashlib.sha256(canonical_json_bytes(qualification)).hexdigest(),
        },
        "qualification_note": qualification_note,
        "discretization": discretization_summary(discretization),
        "discretization_note": discretization_note,
        "envelope": {
            "parameters": [
                {
                    "name": p.name,
                    "lower": float(p.lower),
                    "upper": float(p.upper),
                    "initial": float(p.initial),
                    "unit": str(p.unit),
                }
                for p in spec.parameters
            ],
            "fixed_constants": {
                k: float(v) for k, v in dict(spec.fixed_constants).items()
            },
            "mesh_size_mm": float(spec.mesh_size_mm),
        },
        "model": {
            "material_model": bundle.physics.material_model,
            "training_mode": bundle.training_mode,
            "train_count": bundle.train_count,
            "dtype": str(raw.get("dtype")),
            "final_loss": bundle.loss_history[-1] if bundle.loss_history else None,
            "qois": [
                "max_displacement_mm",
                "peak_von_mises_mpa",
                "compliance_n_mm",
                "volume_mm3",
                "min_det_f",
            ],
            "embedded_neural_material": "neural_material_file" in raw,
        },
        "files": files,
        "scope": SCOPE_NOTE,
    }


__all__ = (
    "DISCRETIZATION_NAME",
    "NOT_VERIFIED",
    "PARAMETRIC_3D_MANIFEST_NAME",
    "QUALIFICATION_NAME",
    "SCOPE_NOTE",
    "discretization_summary",
    "inspect_parametric_3d_bundle",
    "is_parametric_3d_bundle",
    "read_discretization_check",
    "read_qualification",
    "verified_claim_level",
    "write_discretization_check",
    "write_qualification",
)
