"""FormaMech: fail-closed Physics-AI, certified neural operators, and nonlinear FEM.

Exposes a clean lazy top-level API facade without eagerly importing numerical
libraries (``numpy``, ``torch``, ``scipy``, ``skfem``) while retaining full
identity-preserving ``formamech.*`` <-> ``piginot.*`` module compatibility.
"""

from __future__ import annotations

from typing import Any

from formamech._compat import install as _install
from piginot import __version__

_install()

_FACADE_EXPORTS = frozenset(
    {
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
    }
)


def __getattr__(name: str) -> Any:
    if name in _FACADE_EXPORTS:
        from formamech import api as _api

        value = getattr(_api, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = (
    "__version__",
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
