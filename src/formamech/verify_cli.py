"""Lightweight ``formamech-verify`` CLI entrypoint for model-agnostic Physics-AI auditing.

Works with ``pip install formamech[verify-lite]`` (pure MIT + NumPy + RFC 8785;
zero CAD, Gmsh, Streamlit, or heavy FEM dependencies required) so teams running
NVIDIA PhysicsNeMo, NeuralOperator, Transolver, or external foundation models
can audit predictions, verify Trust Receipts, and check Sigstore bundle
signatures in one command.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from piginot import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="formamech-verify",
        description=(
            "Lightweight pure-MIT verification CLI for external Physics-AI "
            "surrogates, RFC 8785 Trust Receipts, and signed FormaMech bundles."
        ),
    )
    parser.add_argument(
        "--version", action="version", version=f"formamech-verify {__version__}"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    ext = sub.add_parser(
        "external",
        help="qualify external surrogate predictions via PI-CP & 6-layer epistemic dossier",
    )
    ext.add_argument("input_json", type=Path, help="external qualification input JSON")
    ext.add_argument(
        "--output", type=Path, required=True, help="output dossier directory"
    )

    vext = sub.add_parser(
        "verify-dossier",
        help="verify RFC 8785 tamper integrity of an external qualification dossier",
    )
    vext.add_argument("dossier_json", type=Path, help="saved dossier JSON path")

    rec = sub.add_parser(
        "receipt",
        help="verify RFC 8785 SHA-256 digest and epistemic consistency of a Trust Receipt",
    )
    rec.add_argument("receipt_json", type=Path, help="Trust Receipt JSON path")

    bun = sub.add_parser(
        "bundle",
        help="verify bundle manifest integrity and optional OpenSSF Sigstore signature",
    )
    bun.add_argument("bundle_dir", type=Path, help="bundle directory")
    bun.add_argument(
        "--signature", type=Path, default=None, help="adjacent signature sidecar"
    )
    bun.add_argument(
        "--identity", type=str, default=None, help="pinned OIDC signer identity"
    )
    bun.add_argument(
        "--identity-provider",
        type=str,
        default=None,
        help="pinned OIDC issuer URL",
    )
    bun.add_argument(
        "--public-key", type=Path, default=None, help="PEM/hex verification key"
    )

    hc = sub.add_parser(
        "hypercircle",
        help="audit a Tier 1.25 deterministic Prager-Synge bound JSON receipt",
    )
    hc.add_argument(
        "bound_json", type=Path, help="deterministic_pde_bound_v1 JSON path"
    )

    pp = sub.add_parser(
        "passport",
        help="verify a JSON-LD Credibility Passport (or .fmb bundle) and optionally render HTML/Markdown",
    )
    pp.add_argument(
        "target", type=Path, help="passport.jsonld file or .fmb v2 bundle path"
    )
    pp.add_argument(
        "--html",
        type=Path,
        default=None,
        help="write interactive browser-verifiable HTML Credibility Card to path",
    )
    pp.add_argument(
        "--markdown",
        type=Path,
        default=None,
        help="write ASME V&V 10/40 Markdown Credibility Dossier to path",
    )

    return parser


def _print_json(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True))


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "external":
        from piginot.cli import main as _piginot_main

        return _piginot_main(
            ["qualify", "external", str(args.input_json), "--output", str(args.output)],
            prog="formamech",
        )

    if args.command == "verify-dossier":
        from formamech.api import verify_external_dossier

        try:
            report = verify_external_dossier(args.dossier_json)
        except Exception as exc:  # noqa: BLE001
            _print_json({"verified": False, "error": str(exc)})
            return 1
        _print_json({"verified": True, "dossier": report})
        return 0

    if args.command == "receipt":
        from formamech.api import verify_receipt

        raw = json.loads(Path(args.receipt_json).read_text(encoding="utf-8"))
        ok, errors = verify_receipt(raw)
        _print_json({"verified": ok, "errors": list(errors)})
        return 0 if ok else 1

    if args.command == "bundle":
        from formamech.api import verify_bundle

        try:
            res = verify_bundle(
                args.bundle_dir,
                signature_path=args.signature,
                identity=args.identity,
                identity_provider=args.identity_provider,
                public_key_path=args.public_key,
            )
        except Exception as exc:  # noqa: BLE001
            _print_json({"verified": False, "error": str(exc)})
            return 1
        passed = bool(res["manifest_verified"]) and (
            res["signature_verified"] in (None, True)
        )
        _print_json({"verified": passed, **res})
        return 0 if passed else 1

    if args.command == "hypercircle":
        from piginot.certify.hypercircle import verify_deterministic_bound_document

        raw = json.loads(Path(args.bound_json).read_text(encoding="utf-8"))
        ok, errors = verify_deterministic_bound_document(raw)
        _print_json({"verified": ok, "errors": list(errors)})
        return 0 if ok else 1

    if args.command == "passport":
        from formamech.api import verify_passport
        from piginot.certify.passport import (
            render_passport_html,
            render_passport_markdown,
        )

        try:
            res = verify_passport(args.target)
        except Exception as exc:  # noqa: BLE001
            _print_json({"verified": False, "error": str(exc)})
            return 1
        doc = res["passport"]
        rendered: dict[str, str] = {}
        if args.html is not None:
            out_html = Path(args.html)
            out_html.parent.mkdir(parents=True, exist_ok=True)
            out_html.write_text(render_passport_html(doc), encoding="utf-8")
            rendered["html_path"] = str(out_html)
        if args.markdown is not None:
            out_md = Path(args.markdown)
            out_md.parent.mkdir(parents=True, exist_ok=True)
            out_md.write_text(render_passport_markdown(doc), encoding="utf-8")
            rendered["markdown_path"] = str(out_md)
        summary_out = {k: v for k, v in res.items() if k != "passport"}
        summary_out.update(rendered)
        _print_json(summary_out)
        return 0 if bool(res["verified"]) else 1

    parser.print_help(sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
