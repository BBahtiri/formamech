"""Python bridge for the D3.js + custom SVG + Playwright showcase renderer.

Invokes ``examples/showcase_demos/render_d3_showcase.mjs`` to render 2x Retina
4-panel PNG figures (1560x920 @ 2x -> 3120x1840) and dark-mode SVG animation
frames (880x490) from live JSON demo summaries, then assembles compact
256-color adaptive-palette animated GIFs via Pillow.

Usage::

    python -m examples.showcase_demos.render_d3 --run-root .formamech-runs/showcase-demos
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
RENDER_SCRIPT = Path(__file__).resolve().with_name("render_d3_showcase.mjs")


@dataclass(frozen=True)
class D3DemoSpec:
    """Output file layout and GIF timing for one showcase demo."""

    summary_rel: str
    figure_rel: str
    gif_rel: str
    frames_rel: str
    duration_ms: int
    end_hold_ms: int


DEMO_D3_SPECS: dict[str, D3DemoSpec] = {
    "fail-closed": D3DemoSpec(
        summary_rel="fail-closed/fail_closed_summary.json",
        figure_rel="fail-closed/fail_closed_4panel.png",
        gif_rel="fail-closed/fail_closed_funnel.gif",
        frames_rel="fail-closed/d3_frames",
        duration_ms=170,
        end_hold_ms=1600,
    ),
    "agent-step": D3DemoSpec(
        summary_rel="agent-step/agent_workflow_summary.json",
        figure_rel="agent-step/agent_pipeline_4panel.png",
        gif_rel="agent-step/agent_mcp_replay.gif",
        frames_rel="agent-step/d3_frames",
        duration_ms=1100,
        end_hold_ms=2200,
    ),
    "snap-fem": D3DemoSpec(
        summary_rel="snap-fem/snap_benchmark_summary.json",
        figure_rel="snap-fem/snap_zero_approx_4panel.png",
        gif_rel="snap-fem/snap_convergence_race.gif",
        frames_rel="snap-fem/d3_frames",
        duration_ms=130,
        end_hold_ms=1800,
    ),
    "vv10-roi": D3DemoSpec(
        summary_rel="vv10-roi/vv10_roi_summary.json",
        figure_rel="vv10-roi/epistemic_vv10_roi_4panel.png",
        gif_rel="vv10-roi/epistemic_vv10_roi_live.gif",
        frames_rel="vv10-roi/d3_frames",
        duration_ms=145,
        end_hold_ms=1800,
    ),
}


def d3_renderer_available(repo_root: Path | None = None) -> bool:
    """Return True when Node.js, Playwright, and D3.js are ready for SVG rendering."""
    root = REPO_ROOT if repo_root is None else Path(repo_root)
    if shutil.which("node") is None:
        return False
    if not RENDER_SCRIPT.is_file():
        return False
    nm = root / ".formamech-runs" / "d3_renderer" / "node_modules"
    return (nm / "playwright").exists() and (nm / "d3" / "dist" / "d3.min.js").is_file()


def assemble_gif_from_frames(
    frame_dir: Path,
    out_gif: Path,
    *,
    duration_ms: int,
    end_hold_ms: int,
) -> Path:
    """Assemble Playwright PNG frames into a compact 256-color adaptive GIF."""
    pngs = sorted(frame_dir.glob("frame_*.png"))
    if not pngs:
        raise FileNotFoundError(f"No PNG frames found in {frame_dir}")
    frames: list[Image.Image] = []
    for fp in pngs:
        with Image.open(fp) as im:
            rgb = im.convert("RGB")
            pal = rgb.convert("P", palette=Image.Palette.ADAPTIVE, colors=256)
            frames.append(pal)
    durations = [duration_ms] * max(len(frames) - 1, 0) + [end_hold_ms]
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        out_gif,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
        disposal=2,
    )
    return out_gif


def render_showcase_d3_visuals(
    run_root: Path,
    *,
    demos: Sequence[str] | None = None,
    render_gif: bool = True,
    keep_frames: bool = False,
) -> dict[str, dict[str, str]]:
    """Render D3.js + custom SVG + Playwright PNGs and GIFs for showcase demos."""
    if not d3_renderer_available():
        raise RuntimeError(
            "D3.js + Playwright renderer is unavailable. Ensure Node.js is on PATH and "
            "install 'd3' + 'playwright' into .formamech-runs/d3_renderer "
            "(or pass --renderer matplotlib)."
        )

    selected = list(DEMO_D3_SPECS.keys()) if demos is None else [str(d) for d in demos]
    unknown = [d for d in selected if d not in DEMO_D3_SPECS]
    if unknown:
        raise ValueError(
            f"Unknown showcase demo(s) for D3 rendering: {unknown}; "
            f"expected subset of {sorted(DEMO_D3_SPECS)}"
        )

    root = Path(run_root)
    node_exe = shutil.which("node")
    assert node_exe is not None

    cmd = [
        node_exe,
        str(RENDER_SCRIPT),
        "--run-root",
        str(root.resolve()),
        "--demo",
        ",".join(selected),
    ]
    if not render_gif:
        cmd.append("--no-gif")

    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"D3+SVG Playwright renderer failed (exit {proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

    outputs: dict[str, dict[str, str]] = {}
    for name in selected:
        spec = DEMO_D3_SPECS[name]
        fig_path = root / spec.figure_rel
        if not fig_path.is_file():
            raise FileNotFoundError(
                f"Expected D3 figure PNG was not produced: {fig_path}"
            )
        demo_out: dict[str, str] = {"figure_png": str(fig_path)}

        if render_gif:
            frames_dir = root / spec.frames_rel
            gif_path = root / spec.gif_rel
            assemble_gif_from_frames(
                frames_dir,
                gif_path,
                duration_ms=spec.duration_ms,
                end_hold_ms=spec.end_hold_ms,
            )
            demo_out["animation_gif"] = str(gif_path)
            if not keep_frames:
                shutil.rmtree(frames_dir, ignore_errors=True)

        summary_path = root / spec.summary_rel
        if summary_path.is_file():
            summary: dict[str, Any] = json.loads(
                summary_path.read_text(encoding="utf-8")
            )
            summary["renderer"] = "d3-svg-playwright"
            arts = dict(summary.get("artifacts", {}))
            arts["figure_png"] = str(fig_path)
            if "animation_gif" in demo_out:
                arts["animation_gif"] = demo_out["animation_gif"]
            summary["artifacts"] = arts
            summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        outputs[name] = demo_out

    return outputs


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m examples.showcase_demos.render_d3",
        description="Render FormaMech Showcase Demo Suite figures and GIFs via D3.js + custom SVG + Playwright.",
    )
    parser.add_argument(
        "--run-root",
        type=Path,
        default=Path(".formamech-runs/showcase-demos"),
        help="Showcase output directory containing live summary JSONs.",
    )
    parser.add_argument(
        "--demo",
        choices=("all", *DEMO_D3_SPECS.keys()),
        default="all",
        help="Demo(s) to render (default: all).",
    )
    parser.add_argument(
        "--no-gif",
        action="store_true",
        help="Render only 2x Retina 4-panel PNGs without animated GIFs.",
    )
    parser.add_argument(
        "--keep-frames",
        action="store_true",
        help="Keep raw PNG animation frames under <demo>/d3_frames/ for visual audit.",
    )
    args = parser.parse_args(argv)
    selected = list(DEMO_D3_SPECS.keys()) if args.demo == "all" else [str(args.demo)]
    outputs = render_showcase_d3_visuals(
        args.run_root,
        demos=selected,
        render_gif=not args.no_gif,
        keep_frames=bool(args.keep_frames),
    )
    for name, arts in outputs.items():
        fig_kb = Path(arts["figure_png"]).stat().st_size / 1024.0
        msg = f"[D3+SVG] {name}: PNG={fig_kb:.1f} KB"
        if "animation_gif" in arts:
            gif_kb = Path(arts["animation_gif"]).stat().st_size / 1024.0
            msg += f", GIF={gif_kb:.1f} KB"
        print(msg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
