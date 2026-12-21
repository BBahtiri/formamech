"""Clean, lazy-loading public Python API facade for FormaMech.

All heavy numerical, FEM, CAD, and ML submodules are resolved lazily inside
each facade function so ``import formamech`` stays strictly metadata-light and
never loads ``torch``, ``numpy``, ``scipy``, or ``skfem`` eagerly.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


def qualify_external(*args: Any, **kwargs: Any) -> Any:
    """Qualify any external surrogate (PyTorch, PhysicsNeMo, Crashtral, NumPy) with PI-CP."""
    from piginot.qualify.external import qualify_external_surrogate

    return qualify_external_surrogate(*args, **kwargs)


def verify_receipt(document: Mapping[str, Any]) -> tuple[bool, tuple[str, ...]]:
    """Verify RFC 8785 digest, claim ceiling, and epistemic tier consistency of a Trust Receipt."""
    from piginot.certify.receipt import verify_receipt_document

    return verify_receipt_document(document)


def certify_hypercircle(*args: Any, **kwargs: Any) -> Any:
    """Evaluate Tier 1.25 deterministic Prager-Synge + ball-arithmetic PDE error bounds."""
    from piginot.certify.hypercircle import certify_hypercircle as _certify

    return _certify(*args, **kwargs)


def solve_3d(request: Any, *, backend: str = "torch-fem-3d", **kwargs: Any) -> Any:
    """Solve a 3D finite-strain nonlinear mechanics request via a registered FormaMech backend."""
    from piginot.fem.backend_3d import ScikitFemBackend3D, TorchFemBackend3D

    if backend == "scikit-fem-3d":
        return ScikitFemBackend3D().solve(request, **kwargs)
    if backend in ("torch-fem-3d", "torch-sla-3d"):
        if backend == "torch-sla-3d":
            from piginot.fem.gpu_assembly_3d import TorchGpuFemBackend3D

            return TorchGpuFemBackend3D().solve(request, **kwargs)
        return TorchFemBackend3D().solve(request, **kwargs)
    raise ValueError(
        f"unknown 3D backend {backend!r}; expected 'torch-fem-3d', 'torch-sla-3d', or 'scikit-fem-3d'"
    )


def discover_material(*args: Any, **kwargs: Any) -> Any:
    """Discover a polyconvex neural constitutive law (PANN) via hyperreduced FEMU."""
    from piginot.validation.femu_hyperreduced import discover_neural_material_femu

    return discover_neural_material_femu(*args, **kwargs)


def diagnose_environment(executable: str | None = None) -> dict[str, Any]:
    """Inspect mesher isolation, GPU availability, and optional package posture."""
    from piginot.cad.subprocess_gmsh import diagnose_mesher_environment

    return diagnose_mesher_environment(executable).document()


def serve_mcp(
    workspace_root: Path | str,
    *,
    max_dofs: int = 150_000,
    max_fem_solves: int = 32,
) -> int:
    """Launch FormaMech's sandboxed MCP stdio server (2026-07-28, legacy revisions negotiated)."""
    from piginot.cli import main as _cli_main

    return _cli_main(
        [
            "mcp",
            "serve",
            "--workspace",
            str(workspace_root),
            "--max-dofs",
            str(max_dofs),
            "--max-fem-solves",
            str(max_fem_solves),
        ],
        prog="formamech",
    )


def verify_external_dossier(path: Path | str) -> dict[str, Any]:
    """Verify RFC 8785 SHA-256 tamper integrity of a saved external qualification dossier."""
    from piginot.qualify.external import load_external_dossier

    return dict(load_external_dossier(Path(path)))


def verify_bundle(
    bundle_dir: Path | str,
    *,
    signature_path: Path | str | None = None,
    identity: str | None = None,
    identity_provider: str | None = None,
    public_key_path: Path | str | None = None,
) -> dict[str, Any]:
    """Verify v1 or ``.fmb`` v2 bundle integrity and optional Sigstore/key signature."""
    from piginot.bundle import verify_any_bundle

    summary, _ = verify_any_bundle(Path(bundle_dir))
    result: dict[str, Any] = {
        "bundle": str(bundle_dir),
        "format_version": summary.format_version.value,
        "artifact_kind": summary.artifact_kind,
        "manifest_verified": True,
        "manifest_sha256": summary.manifest_sha256,
        "claim_level": summary.claim_level,
        "experimental_validation_tier": summary.experimental_validation_tier,
        "has_passport": summary.has_passport,
        "signature_verified": None,
    }
    if signature_path is not None:
        from piginot.security.sigstore_provenance import verify_bundle_signature

        sig_report = verify_bundle_signature(
            Path(bundle_dir),
            Path(signature_path),
            identity=identity,
            identity_provider=identity_provider,
            public_key_path=None if public_key_path is None else Path(public_key_path),
        )
        result["signature_verified"] = sig_report.verified
        result["signature_report"] = sig_report.document()
    return result


def verify_passport(path: Path | str) -> dict[str, Any]:
    """Load and verify a JSON-LD Credibility Passport from a file or ``.fmb`` bundle."""
    from piginot.certify.passport import (
        load_passport_from_path,
        verify_credibility_passport_document,
    )

    doc = load_passport_from_path(Path(path))
    ok, errors = verify_credibility_passport_document(doc)
    return {
        "verified": ok,
        "errors": list(errors),
        "passport_id": doc.get("passport_id"),
        "artifact_name": doc.get("artifact_name"),
        "passport_sha256": doc.get("passport_sha256"),
        "epistemic_posture": doc.get("epistemic_posture"),
        "context_of_use": doc.get("context_of_use"),
        "passport": doc,
    }


__all__: Sequence[str] = (
    "certify_hypercircle",
    "diagnose_environment",
    "discover_material",
    "qualify_external",
    "serve_mcp",
    "solve_3d",
    "verify_bundle",
    "verify_external_dossier",
    "verify_passport",
    "verify_receipt",
)
