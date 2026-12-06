"""CLI subcommand handlers for ``formamech hub search|pull|verify|publish`` (W3.3)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _emit_json(doc: Any) -> None:
    print(json.dumps(doc, indent=2, sort_keys=True))


def register_hub_subparser(subparsers: Any) -> None:
    """Mount ``hub`` subcommands onto the FormaMech root CLI parser."""
    hub = subparsers.add_parser(
        "hub",
        help="Federated FormaHub registry commands (search, pull, verify, publish, explorer)",
    )
    hub_cmds = hub.add_subparsers(dest="hub_command", required=True)

    p_search = hub_cmds.add_parser(
        "search", help="search entries in a formahub-index.json"
    )
    p_search.add_argument("--index", type=Path, required=True)
    p_search.add_argument("--query", type=str, default=None)
    p_search.add_argument("--domain", type=str, default=None)
    p_search.add_argument("--kind", type=str, default=None)
    p_search.set_defaults(handler=handle_hub_search)

    p_pull = hub_cmds.add_parser(
        "pull", help="pull and verify a .fmb entry from FormaHub"
    )
    p_pull.add_argument("entry_id", type=str)
    p_pull.add_argument("--index", type=Path, required=True)
    p_pull.add_argument(
        "--cache-dir", type=Path, default=Path(".formamech-runs/hub-cache")
    )
    p_pull.add_argument("--allow-network", action="store_true")
    p_pull.set_defaults(handler=handle_hub_pull)

    p_verify = hub_cmds.add_parser(
        "verify", help="verify a local .fmb against FormaHub index"
    )
    p_verify.add_argument("entry_id", type=str)
    p_verify.add_argument("fmb_path", type=Path)
    p_verify.add_argument("--index", type=Path, required=True)
    p_verify.set_defaults(handler=handle_hub_verify)

    p_pub = hub_cmds.add_parser(
        "publish", help="publish a verified Tier-A .fmb into formahub-index.json"
    )
    p_pub.add_argument("fmb_path", type=Path)
    p_pub.add_argument("--index", type=Path, required=True)
    p_pub.add_argument("--entry-id", type=str, required=True)
    p_pub.add_argument("--title", type=str, required=True)
    p_pub.add_argument("--domain", type=str, required=True)
    p_pub.add_argument(
        "--datasets", type=str, required=True, help="Comma-separated Tier-A dataset IDs"
    )
    p_pub.add_argument("--oci-ref", type=str, default=None)
    p_pub.add_argument("--hf-url", type=str, default=None)
    p_pub.add_argument("--summary", type=str, default="")
    p_pub.set_defaults(handler=handle_hub_publish)

    p_exp = hub_cmds.add_parser(
        "render-explorer", help="render static HTML FormaHub Explorer"
    )
    p_exp.add_argument("--index", type=Path, required=True)
    p_exp.add_argument("--output", type=Path, required=True)
    p_exp.add_argument("--webgpu-url", type=str, default="http://127.0.0.1:4173/")
    p_exp.set_defaults(handler=handle_hub_render_explorer)


def handle_hub_search(args: argparse.Namespace) -> int:
    from piginot.hub.registry import load_hub_index, search_hub_index

    idx = load_hub_index(args.index)
    hits = search_hub_index(
        idx, query=args.query, domain=args.domain, artifact_kind=args.kind
    )
    _emit_json({"count": len(hits), "entries": [e.document() for e in hits]})
    return 0


def handle_hub_pull(args: argparse.Namespace) -> int:
    from piginot.hub.oci_hf import pull_hub_entry
    from piginot.hub.registry import load_hub_index

    idx = load_hub_index(args.index)
    try:
        res = pull_hub_entry(
            idx, args.entry_id, args.cache_dir, allow_network=bool(args.allow_network)
        )
    except Exception as exc:  # noqa: BLE001
        _emit_json({"ok": False, "error": str(exc)})
        return 2
    _emit_json(
        {
            "ok": True,
            "local_path": str(res.local_path),
            "source_uri": res.source_uri,
            "verification": res.verification.document(),
        }
    )
    return 0


def handle_hub_verify(args: argparse.Namespace) -> int:
    from piginot.hub.registry import load_hub_index, verify_hub_entry_artifact

    idx = load_hub_index(args.index)
    matches = [e for e in idx.entries if e.entry_id == args.entry_id]
    if not matches:
        _emit_json({"passed": False, "error": f"entry {args.entry_id!r} not found"})
        return 2
    rep = verify_hub_entry_artifact(matches[0], args.fmb_path)
    _emit_json(rep.document())
    return 0 if rep.passed else 2


def handle_hub_publish(args: argparse.Namespace) -> int:
    from piginot.hub.registry import publish_fmb_to_hub_index

    ds_ids = [s.strip() for s in str(args.datasets).split(",") if s.strip()]
    try:
        entry = publish_fmb_to_hub_index(
            args.fmb_path,
            args.index,
            entry_id=args.entry_id,
            title=args.title,
            domain=args.domain,
            dataset_ids=ds_ids,
            oci_ref=args.oci_ref,
            hf_url=args.hf_url,
            summary=args.summary,
        )
    except Exception as exc:  # noqa: BLE001
        _emit_json({"published": False, "error": str(exc)})
        return 2
    _emit_json({"published": True, "entry": entry.document()})
    return 0


def handle_hub_render_explorer(args: argparse.Namespace) -> int:
    from piginot.hub.registry import load_hub_index, render_formahub_explorer_html

    idx = load_hub_index(args.index)
    html_text = render_formahub_explorer_html(idx, webgpu_base_url=args.webgpu_url)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html_text, encoding="utf-8")
    _emit_json({"rendered": True, "output": str(out), "entries": len(idx.entries)})
    return 0


__all__ = (
    "handle_hub_publish",
    "handle_hub_pull",
    "handle_hub_render_explorer",
    "handle_hub_search",
    "handle_hub_verify",
    "register_hub_subparser",
)
