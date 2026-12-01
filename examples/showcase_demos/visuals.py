"""Shared publication-grade plotting and animated GIF helpers for FormaMech showcase demos."""

from __future__ import annotations

import io
import os
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image

PALETTE: dict[str, str] = {
    "navy": "#1B365D",
    "teal": "#008080",
    "amber": "#D97706",
    "crimson": "#DC2626",
    "emerald": "#059669",
    "slate": "#475569",
    "purple": "#7C3AED",
    "light_bg": "#F8FAFC",
    "border": "#CBD5E1",
    "ink": "#0F172A",
}


def save_figure_png(fig: Figure, path: Path, *, dpi: int = 180) -> Path:
    """Render a Matplotlib Figure deterministically to PNG."""
    path.parent.mkdir(parents=True, exist_ok=True)
    FigureCanvasAgg(fig)
    fig.savefig(path, dpi=dpi, facecolor=fig.get_facecolor())
    return path


def figure_to_pil(fig: Figure, *, dpi: int = 120) -> Image.Image:
    """Rasterize a Matplotlib Figure to an in-memory RGB Pillow image."""
    FigureCanvasAgg(fig)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor=fig.get_facecolor())
    buf.seek(0)
    with Image.open(buf) as im:
        return im.convert("RGB")


def save_animated_gif(
    frames: Sequence[Image.Image],
    out_path: Path,
    *,
    duration_ms: int = 900,
    end_hold_ms: int = 1800,
) -> Path:
    """Assemble RGB Pillow frames into a compact adaptive-palette animated GIF."""
    if not frames:
        raise ValueError("frames must be non-empty")
    quantized = [
        im.convert("RGB").convert("P", palette=Image.Palette.ADAPTIVE, colors=256)
        for im in frames
    ]
    durations = [duration_ms] * len(quantized)
    durations[-1] = end_hold_ms
    out_path.parent.mkdir(parents=True, exist_ok=True)
    quantized[0].save(
        out_path,
        save_all=True,
        append_images=quantized[1:],
        duration=durations,
        loop=0,
        optimize=True,
        disposal=2,
    )
    return out_path


@contextmanager
def preserve_process_path() -> Iterator[None]:
    """Re-sync native process PATH after OpenCASCADE/Gmsh calls on Windows."""
    saved_path = os.environ.get("PATH")
    try:
        yield
    finally:
        if saved_path is not None:
            os.environ["PATH"] = saved_path


def style_axis(ax: Any, *, grid_axis: str = "y") -> None:
    """Apply clean editorial axis framing consistent across all showcase plots."""
    ax.set_facecolor(PALETTE["light_bg"])
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(PALETTE["border"])
        ax.spines[spine].set_linewidth(0.9)
    if grid_axis:
        ax.grid(True, axis=grid_axis, linestyle="--", alpha=0.45, color="#94A3B8")
    ax.set_axisbelow(True)
