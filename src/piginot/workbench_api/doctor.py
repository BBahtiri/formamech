"""Preflight checks shown in the Workbench instead of opaque import errors."""

from __future__ import annotations

import importlib.util
from typing import Any, Final

_CHECKS: Final[tuple[dict[str, str], ...]] = (
    {
        "id": "gmsh",
        "module": "gmsh",
        "label": "Gmsh mesher (2D meshing and sample parts)",
        "fix": "pip install 'formamech[cad-gpl]'  (Linux may also need libGLU: apt install libglu1-mesa)",
        "license": "GPL-2.0-or-later (outside the pure-MIT set)",
    },
    {
        "id": "build123d",
        "module": "build123d",
        "label": "OpenCASCADE CAD kernel (STEP import and synthesis)",
        "fix": "pip install 'formamech[cad-occ]'",
        "license": "Apache-2.0",
    },
    {
        "id": "torch",
        "module": "torch",
        "label": "PyTorch (training, surrogates, torch-fem)",
        "fix": "pip install 'formamech[ml]'",
        "license": "BSD-3-Clause",
    },
    {
        "id": "skfem",
        "module": "skfem",
        "label": "scikit-fem (reference FEM)",
        "fix": "pip install 'formamech[fem]'",
        "license": "BSD-3-Clause",
    },
    {
        "id": "onnxruntime",
        "module": "onnxruntime",
        "label": "ONNX export and runtime",
        "fix": "pip install 'formamech[export]'",
        "license": "MIT",
    },
    {
        "id": "pyamg",
        "module": "pyamg",
        "label": "Algebraic multigrid (large meshes)",
        "fix": "pip install 'formamech[scale]'",
        "license": "MIT",
    },
)


def run_checks() -> dict[str, Any]:
    """Return one entry per optional dependency plus GPU and mesher posture."""
    results: list[dict[str, Any]] = []
    for spec in _CHECKS:
        try:
            present = importlib.util.find_spec(spec["module"]) is not None
        except (ImportError, ValueError):
            present = False
        results.append(
            {
                "id": spec["id"],
                "label": spec["label"],
                "ok": present,
                "fix": None if present else spec["fix"],
                "license": spec["license"],
            }
        )
    gpu: bool | None
    accelerator: dict[str, Any] | None
    try:
        import torch

        from piginot.fem.torch_sparse_solver import describe_torch_accelerator

        gpu = bool(torch.cuda.is_available())
        accelerator = describe_torch_accelerator()
    except ImportError:
        gpu = None
        accelerator = None
    mesher: dict[str, Any] | None
    try:
        from piginot.cad.subprocess_gmsh import diagnose_mesher_environment

        mesher = diagnose_mesher_environment(None).document()
    except Exception as exc:  # report, never crash the page
        mesher = {"error": f"{type(exc).__name__}: {exc}"}
    from piginot.reference_solvers import detect_reference_solvers

    return {
        "checks": results,
        "all_ok": all(bool(r["ok"]) for r in results),
        "cuda_available": gpu,
        "accelerator": accelerator,
        "mesher": mesher,
        # Optional, so they never count against ``all_ok``: they are choices for the
        # Validate page, which is where a person picks one.
        "reference_solvers": list(detect_reference_solvers()),
    }
