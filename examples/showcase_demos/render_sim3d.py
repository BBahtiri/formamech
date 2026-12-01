"""Python orchestrator for FormaMech Real 3D WebGL PBR Simulation GIFs.

Solves live 3D FEM / Multiphysics / SIMP Topology Optimization / Modal Analysis
simulations on CPU (via ``sim3d_data.py``), renders studio-lit Three.js WebGL PBR
frames with a minimal D3/SVG HUD via headless Chromium Playwright
(``render_sim3d_webgl.mjs``), and assembles compact 256-color adaptive-palette
animated GIFs via Pillow.

Usage::

    python -m examples.showcase_demos.render_sim3d --out-dir .formamech-runs/showcase-demos/sim3d
    python -m examples.showcase_demos.render_sim3d --skip-solve --keep-frames
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from examples.showcase_demos.sim3d_data import SIM3D_NAMES, generate_all_sim3d_data

REPO_ROOT = Path(__file__).resolve().parents[2]
WEBGL_SCRIPT = Path(__file__).resolve().with_name("render_sim3d_webgl.mjs")


@dataclass(frozen=True)
class Sim3DOutputSpec:
    """Output filenames and GIF timing for one real 3D simulation showcase."""

    json_name: str
    frames_dir: str
    gif_name: str
    poster_name: str
    duration_ms: int


SIM3D_SPECS: dict[str, Sim3DOutputSpec] = {
    "neural-operator": Sim3DOutputSpec(
        json_name="sim3d_neural_operator.json",
        frames_dir="frames_neural_op",
        gif_name="sim3d_neural_operator_live.gif",
        poster_name="sim3d_neural_operator_poster.png",
        duration_ms=105,
    ),
    "lbracket-bending": Sim3DOutputSpec(
        json_name="sim3d_lbracket_bending.json",
        frames_dir="frames_lbracket",
        gif_name="sim3d_lbracket_bending.gif",
        poster_name="sim3d_lbracket_bending_poster.png",
        duration_ms=90,
    ),
    "topology-carving": Sim3DOutputSpec(
        json_name="sim3d_topology_carving.json",
        frames_dir="frames_topology",
        gif_name="sim3d_topology_carving.gif",
        poster_name="sim3d_topology_carving_poster.png",
        duration_ms=115,
    ),
    "thermo-warp": Sim3DOutputSpec(
        json_name="sim3d_thermo_warp.json",
        frames_dir="frames_thermo",
        gif_name="sim3d_thermo_warp.gif",
        poster_name="sim3d_thermo_warp_poster.png",
        duration_ms=100,
    ),
    "modal-lug": Sim3DOutputSpec(
        json_name="sim3d_modal_lug.json",
        frames_dir="frames_modal",
        gif_name="sim3d_modal_lug.gif",
        poster_name="sim3d_modal_lug_poster.png",
        duration_ms=95,
    ),
}


def sim3d_webgl_available(repo_root: Path | None = None) -> bool:
    """Return True when Node.js, Playwright, D3.js, and Three.js are locally ready."""
    root = REPO_ROOT if repo_root is None else Path(repo_root)
    if shutil.which("node") is None or not WEBGL_SCRIPT.is_file():
        return False
    nm = root / ".formamech-runs" / "d3_renderer" / "node_modules"
    has_pw_d3 = (nm / "playwright").exists() and (
        nm / "d3" / "dist" / "d3.min.js"
    ).is_file()
    has_three = (
        root
        / "frontend"
        / "viewer-3d"
        / "node_modules"
        / "three"
        / "build"
        / "three.module.js"
    ).is_file() or (nm / "three" / "build" / "three.module.js").is_file()
    return has_pw_d3 and has_three


def assemble_sim3d_gif(frame_dir: Path, out_gif: Path, *, duration_ms: int) -> Path:
    """Assemble rendered 3D WebGL PNG frames into a clean, compact adaptive GIF."""
    pngs = sorted(frame_dir.glob("frame_*.png"))
    if not pngs:
        raise FileNotFoundError(f"No PNG frames found in {frame_dir}")
    frames: list[Image.Image] = []
    for fp in pngs:
        with Image.open(fp) as im:
            rgb = im.convert("RGB")
            pal = rgb.quantize(
                colors=192,
                method=Image.Quantize.FASTOCTREE,
                dither=Image.Dither.NONE,
            )
            frames.append(pal)
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        out_gif,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
        disposal=2,
    )
    return out_gif


def render_sim3d_gifs(
    out_dir: Path,
    *,
    sims: Sequence[str] | None = None,
    solve_if_missing: bool = True,
    force_solve: bool = False,
    frames: int = 36,
    keep_frames: bool = False,
) -> dict[str, dict[str, str]]:
    """Solve (if needed) and render real 3D WebGL PBR simulation GIFs + poster PNGs."""
    if not sim3d_webgl_available():
        raise RuntimeError(
            "Three.js + Playwright WebGL renderer is unavailable. Ensure Node.js, "
            "Playwright, D3.js (.formamech-runs/d3_renderer), and Three.js "
            "(frontend/viewer-3d/node_modules/three) are present."
        )

    selected = list(SIM3D_NAMES) if sims is None else [str(s) for s in sims]
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)

    to_solve = [
        name
        for name in selected
        if force_solve
        or (solve_if_missing and not (root / SIM3D_SPECS[name].json_name).is_file())
    ]
    if to_solve:
        generate_all_sim3d_data(root, sims=to_solve)

    node_exe = shutil.which("node")
    assert node_exe is not None
    cmd = [
        node_exe,
        str(WEBGL_SCRIPT),
        "--sim-dir",
        str(root.resolve()),
        "--sim",
        ",".join(selected),
        "--frames",
        str(int(frames)),
    ]
    proc = subprocess.run(
        cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, check=False
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"3D WebGL renderer failed (exit {proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

    outputs: dict[str, dict[str, str]] = {}
    for name in selected:
        spec = SIM3D_SPECS[name]
        fdir = root / spec.frames_dir
        gif_path = root / spec.gif_name
        poster_path = root / spec.poster_name
        assemble_sim3d_gif(fdir, gif_path, duration_ms=spec.duration_ms)
        if not keep_frames:
            shutil.rmtree(fdir, ignore_errors=True)
        outputs[name] = {
            "gif": str(gif_path),
            "poster_png": str(poster_path),
            "json": str(root / spec.json_name),
        }
    return outputs


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m examples.showcase_demos.render_sim3d",
        description="Render FormaMech Real 3D Simulation Showcase GIFs via Three.js WebGL + Playwright.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(".formamech-runs/showcase-demos/sim3d"),
        help="Output directory for 3D simulation JSONs, frames, posters, and GIFs.",
    )
    parser.add_argument(
        "--sim",
        choices=("all", *SIM3D_NAMES),
        default="all",
        help="Which 3D simulation to render (default: all).",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=36,
        help="Animation frame count per GIF (default: 36; multiple of 3 for modal loop).",
    )
    parser.add_argument(
        "--force-solve",
        action="store_true",
        help="Re-run 3D FEM solvers even if JSON data already exists.",
    )
    parser.add_argument(
        "--keep-frames",
        action="store_true",
        help="Keep raw PNG frames for visual audit.",
    )
    args = parser.parse_args(argv)
    selected = list(SIM3D_NAMES) if args.sim == "all" else [str(args.sim)]
    outs = render_sim3d_gifs(
        args.out_dir,
        sims=selected,
        force_solve=bool(args.force_solve),
        frames=int(args.frames),
        keep_frames=bool(args.keep_frames),
    )
    for name, arts in outs.items():
        gif_kb = Path(arts["gif"]).stat().st_size / 1024.0
        poster_kb = Path(arts["poster_png"]).stat().st_size / 1024.0
        print(f"[3D WebGL] {name}: GIF={gif_kb:.1f} KB, Poster={poster_kb:.1f} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
