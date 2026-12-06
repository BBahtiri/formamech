"""Federated FormaHub Registry, OCI/HF puller, and CLI (W3.3, ADR-206).

Zero custom backend infrastructure: a versioned Git metadata catalog
(``formahub-index.json``) referencing signed ``.fmb`` v2.0 archives hosted on
OCI registries, Hugging Face Hub, or local mirrors, verified locally via
RFC 8785 digests, optional Sigstore DSSE envelopes, and Tier-A license gates.
"""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "PullResult": ("piginot.hub.oci_hf", "PullResult"),
    "pull_hub_entry": ("piginot.hub.oci_hf", "pull_hub_entry"),
    "FORMAHUB_INDEX_SCHEMA": ("piginot.hub.registry", "FORMAHUB_INDEX_SCHEMA"),
    "FormaHubEntry": ("piginot.hub.registry", "FormaHubEntry"),
    "FormaHubIndex": ("piginot.hub.registry", "FormaHubIndex"),
    "FormaHubVerificationReport": (
        "piginot.hub.registry",
        "FormaHubVerificationReport",
    ),
    "load_hub_index": ("piginot.hub.registry", "load_hub_index"),
    "publish_fmb_to_hub_index": ("piginot.hub.registry", "publish_fmb_to_hub_index"),
    "render_formahub_explorer_html": (
        "piginot.hub.registry",
        "render_formahub_explorer_html",
    ),
    "save_hub_index": ("piginot.hub.registry", "save_hub_index"),
    "search_hub_index": ("piginot.hub.registry", "search_hub_index"),
    "verify_hub_entry_artifact": ("piginot.hub.registry", "verify_hub_entry_artifact"),
}


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_path, attr = target
    mod = importlib.import_module(mod_path)
    value = getattr(mod, attr)
    globals()[name] = value
    return value


__all__ = (
    "FORMAHUB_INDEX_SCHEMA",
    "FormaHubEntry",
    "FormaHubIndex",
    "FormaHubVerificationReport",
    "PullResult",
    "load_hub_index",
    "publish_fmb_to_hub_index",
    "pull_hub_entry",
    "render_formahub_explorer_html",
    "save_hub_index",
    "search_hub_index",
    "verify_hub_entry_artifact",
)
