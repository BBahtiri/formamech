"""CLI runner for the FormaMech Showcase Demo Suite.

Usage::

    python -m examples.showcase_demos --demo all --output .formamech-runs/showcase-demos
    python -m examples.showcase_demos --demo fail-closed --output .formamech-runs/showcase-demos
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from examples.showcase_demos import (
    DEMO_RUNNERS,
    d3_renderer_available,
    render_showcase_d3_visuals,
    run_showcase_demo,
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m examples.showcase_demos",
        description="Run FormaMech CPU showcase demos (fail-closed funnel, MCP agent to STEP, SNAP FEM, ASME V&V 10).",
    )
    parser.add_argument(
        "--demo",
        choices=("all", *DEMO_RUNNERS.keys()),
        default="all",
        help="Which showcase demo to run (default: all).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(".formamech-runs/showcase-demos"),
        help="Output root directory (default: .formamech-runs/showcase-demos).",
    )
    parser.add_argument(
        "--no-gif",
        action="store_true",
        help="Skip animated GIF assembly for faster smoke runs.",
    )
    parser.add_argument(
        "--renderer",
        choices=("auto", "d3", "matplotlib"),
        default="auto",
        help=(
            "Visual renderer for final PNGs and GIFs: 'd3' uses D3.js + custom SVG + "
            "Playwright (2x Retina), 'matplotlib' uses pure-Python Matplotlib, and "
            "'auto' prefers D3.js when available (default: auto)."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Deterministic random seed.",
    )
    args = parser.parse_args(argv)

    use_d3 = args.renderer == "d3" or (
        args.renderer == "auto" and d3_renderer_available()
    )
    if args.renderer == "d3" and not d3_renderer_available():
        raise SystemExit(
            "Error: --renderer d3 requested, but Node.js / Playwright / D3.js were not found "
            "under .formamech-runs/d3_renderer/node_modules. Use --renderer matplotlib or install them."
        )

    selected = list(DEMO_RUNNERS.keys()) if args.demo == "all" else [str(args.demo)]
    out_root = Path(args.output)
    out_root.mkdir(parents=True, exist_ok=True)

    results: dict[str, Any] = {}
    all_ok = True
    for name in selected:
        sub_dir = out_root / name
        print(f"[FormaMech Showcase] Running '{name}' -> {sub_dir} ...")
        res = run_showcase_demo(
            name,
            sub_dir,
            render_gif=(not args.no_gif and not use_d3),
            seed=int(args.seed),
        )
        ok = bool(res.get("all_gates_passed", False))
        all_ok = all_ok and ok
        results[name] = {
            "all_gates_passed": ok,
            "wall_seconds": res.get("wall_seconds"),
            "artifacts": dict(res.get("artifacts", {})),
        }
        print(
            f"[FormaMech Showcase] '{name}': "
            f"{'PASS' if ok else 'FAIL'} ({res.get('wall_seconds', 0.0):.2f} s)"
        )

    renderer_used = "matplotlib"
    if use_d3:
        print(
            "[FormaMech Showcase] Rendering 2x Retina D3.js + custom SVG + Playwright visuals ..."
        )
        d3_outputs = render_showcase_d3_visuals(
            out_root, demos=selected, render_gif=not args.no_gif
        )
        renderer_used = "d3-svg-playwright"
        for name, d3_arts in d3_outputs.items():
            results[name]["artifacts"].update(d3_arts)
        print("[FormaMech Showcase] D3.js + custom SVG + Playwright visuals complete.")

    manifest = {
        "renderer": renderer_used,
        "demos": results,
        "all_gates_passed": all_ok,
    }
    (out_root / "showcase_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return 0 if all_ok else 3


if __name__ == "__main__":
    raise SystemExit(main())
