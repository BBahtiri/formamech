"""Assemble Playwright-rendered D3.js + custom SVG frames into the Track 4 unified 3-Act GIF."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
FRAMES_ROOT = REPO_ROOT / ".formamech-runs" / "validation" / "gif_frames_track4"
ASSETS_DIR = REPO_ROOT / "docs" / "assets" / "validation"


def build_unified_three_act_gif(
    act_dirs: tuple[Path, Path, Path],
    out_gif: Path,
    *,
    frame_ms: int = 115,
    hold_ms: int = 580,
    fade_frames: int = 3,
    fade_ms: int = 70,
) -> None:
    """Stitch Act 1 (STATEFUL_NEURAL) -> Act 2 (3D IPC) -> Act 3 (Newton/Warp DLPack)."""
    acts_rgb: list[list[Image.Image]] = []
    for adir in act_dirs:
        pngs = sorted(adir.glob("frame_*.png"))
        if not pngs:
            raise FileNotFoundError(f"No PNG frames found in {adir}")
        acts_rgb.append([Image.open(fp).convert("RGB") for fp in pngs])

    seq_rgb: list[Image.Image] = []
    durations: list[int] = []

    n_acts = len(acts_rgb)
    for a_idx, frames in enumerate(acts_rgb):
        for i, im in enumerate(frames):
            seq_rgb.append(im)
            durations.append(hold_ms if i == len(frames) - 1 else frame_ms)
        nxt = acts_rgb[(a_idx + 1) % n_acts]
        for k in range(1, fade_frames + 1):
            alpha = k / float(fade_frames + 1)
            seq_rgb.append(Image.blend(frames[-1], nxt[0], alpha))
            durations.append(fade_ms)

    pal_frames = [
        im.convert("P", palette=Image.Palette.ADAPTIVE, colors=256) for im in seq_rgb
    ]
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    pal_frames[0].save(
        out_gif,
        save_all=True,
        append_images=pal_frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
        disposal=2,
    )
    total_s = sum(durations) / 1000.0
    print(
        f"Built {out_gif.name}: {len(pal_frames)} frames ({total_s:.1f}s loop), "
        f"{out_gif.stat().st_size / 1024.0:.1f} KB"
    )


def main() -> None:
    build_unified_three_act_gif(
        (
            FRAMES_ROOT / "act1_stateful",
            FRAMES_ROOT / "act2_ipc",
            FRAMES_ROOT / "act3_newton",
        ),
        ASSETS_DIR / "track4_stateful_ipc_newton_unified.gif",
    )


if __name__ == "__main__":
    main()
