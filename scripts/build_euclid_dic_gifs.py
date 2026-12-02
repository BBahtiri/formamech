"""Assemble Playwright-rendered D3.js + custom SVG frames into Track-2 animated GIFs."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
FRAMES_ROOT = REPO_ROOT / ".formamech-runs" / "validation" / "gif_frames_euclid"
ASSETS_DIR = REPO_ROOT / "docs" / "assets" / "validation"

GIF_SPECS: tuple[tuple[str, str, int], ...] = (
    ("euclid_pann_live", "euclid_dic_pann_live.gif", 125),
    ("anr12_real_rubber_live", "anr12_real_rubber_6hole_live.gif", 130),
)


def build_gif(frame_dir: Path, out_gif: Path, duration_ms: int) -> None:
    pngs = sorted(frame_dir.glob("frame_*.png"))
    if not pngs:
        raise FileNotFoundError(f"No PNG frames found in {frame_dir}")
    frames: list[Image.Image] = []
    for fp in pngs:
        with Image.open(fp) as im:
            rgb = im.convert("RGB")
            pal = rgb.convert("P", palette=Image.Palette.ADAPTIVE, colors=256)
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
    print(
        f"Built {out_gif.name}: {len(frames)} frames, {out_gif.stat().st_size / 1024.0:.1f} KB"
    )


def build_combined_two_act_gif(
    act1_dir: Path,
    act2_dir: Path,
    out_gif: Path,
    *,
    act1_ms: int = 120,
    act2_ms: int = 125,
    hold_ms: int = 480,
    fade_frames: int = 4,
    fade_ms: int = 75,
) -> None:
    """Stitch Act 1 (EUCLID) + Act 2 (Real 6-Hole SBR) with smooth crossfades."""
    p1 = sorted(act1_dir.glob("frame_*.png"))
    p2 = sorted(act2_dir.glob("frame_*.png"))
    if not p1 or not p2:
        raise FileNotFoundError(
            f"Combined frames missing in {act1_dir} ({len(p1)}) or {act2_dir} ({len(p2)})"
        )
    rgb1 = [Image.open(fp).convert("RGB") for fp in p1]
    rgb2 = [Image.open(fp).convert("RGB") for fp in p2]

    seq_rgb: list[Image.Image] = []
    durations: list[int] = []

    # Act 1
    for i, im in enumerate(rgb1):
        seq_rgb.append(im)
        durations.append(hold_ms if i == len(rgb1) - 1 else act1_ms)

    # Smooth crossfade Act 1 -> Act 2
    for k in range(1, fade_frames + 1):
        alpha = k / float(fade_frames + 1)
        seq_rgb.append(Image.blend(rgb1[-1], rgb2[0], alpha))
        durations.append(fade_ms)

    # Act 2
    for i, im in enumerate(rgb2):
        seq_rgb.append(im)
        durations.append(hold_ms if i == len(rgb2) - 1 else act2_ms)

    # Smooth crossfade Act 2 -> Act 1 for seamless loop
    for k in range(1, fade_frames + 1):
        alpha = k / float(fade_frames + 1)
        seq_rgb.append(Image.blend(rgb2[-1], rgb1[0], alpha))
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
    for folder, gif_name, dur in GIF_SPECS:
        build_gif(FRAMES_ROOT / folder, ASSETS_DIR / gif_name, dur)
    build_combined_two_act_gif(
        FRAMES_ROOT / "combined_act1_euclid",
        FRAMES_ROOT / "combined_act2_rubber",
        ASSETS_DIR / "euclid_and_real_rubber_dic_combined.gif",
    )


if __name__ == "__main__":
    main()
