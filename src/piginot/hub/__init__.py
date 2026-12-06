"""Federated FormaHub Registry, OCI/HF puller, and CLI (W3.3, ADR-206).

Zero custom backend infrastructure: a versioned Git metadata catalog
(``formahub-index.json``) referencing signed ``.fmb`` v2.0 archives hosted on
OCI registries, Hugging Face Hub, or local mirrors, verified locally via
RFC 8785 digests, optional Sigstore DSSE envelopes, and Tier-A license gates.
"""

from __future__ import annotations

from piginot.hub.oci_hf import PullResult, pull_hub_entry
from piginot.hub.registry import (
    FORMAHUB_INDEX_SCHEMA,
    FormaHubEntry,
    FormaHubIndex,
    FormaHubVerificationReport,
    load_hub_index,
    publish_fmb_to_hub_index,
    render_formahub_explorer_html,
    save_hub_index,
    search_hub_index,
    verify_hub_entry_artifact,
)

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
