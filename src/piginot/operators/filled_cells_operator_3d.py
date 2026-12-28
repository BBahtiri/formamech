"""A neural operator from the shape of a part to a field inside it, on cells.

It reads how much of each cell of a grid the part fills
(:mod:`piginot.geometry.filled_cells_3d`) and gives values for each cell, such as the stress
under a few loads. So one network takes every part of a family, also those whose shapes no
set of parameters describes. The part is seen at three sizes of cells. At the coarsest one,
Fourier layers join places that are far apart, as a load on one end makes stress at the
other. Convolutions between them see what is near.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final, cast

import torch
from torch import nn

FILLED_CELLS_OPERATOR_ID: Final = "formamech-filled-cells-operator-3d-v1"

#: Cells of the grid along each edge of a cell of the finest level, and of these levels.
_FOLD: Final = 2
_LEVELS: Final = 4
_GROUPS: Final = 4
#: The box is made this much longer for the Fourier layers, so that its ends do not meet.
_PADDED: Final = 1.5


@dataclass(frozen=True, slots=True)
class FilledCellsConfig:
    """Shape of a :class:`FilledCellsOperator3D`."""

    cells: tuple[int, int, int]
    outputs: int
    channels: tuple[int, int, int] = (32, 64, 128)
    blocks: tuple[int, int, int] = (2, 2, 4)
    modes: tuple[int, int, int] = (4, 6, 3)

    def __post_init__(self) -> None:
        if min(self.cells) < 1 or any(n % _FOLD for n in self.cells):
            raise ValueError("the grid needs an even number of cells along each axis")
        if self.outputs < 1 or min(self.blocks) < 1 or min(self.modes) < 1:
            raise ValueError("outputs, blocks and modes start at 1")
        if any(c < _GROUPS or c % _GROUPS for c in self.channels):
            raise ValueError(f"channels are multiples of {_GROUPS}")
        for n, m in zip(self.coarsest, self.modes, strict=True):
            if m > _padded(n) // 2:
                raise ValueError("more modes than the coarsest cells can show")

    @classmethod
    def fitting(
        cls,
        cells: tuple[int, int, int],
        outputs: int,
        channels: tuple[int, int, int] = (32, 64, 128),
    ) -> FilledCellsConfig:
        """With as many of the usual modes as the grid can show."""
        x, y, z = (
            min(m, _padded(math.ceil(n / _FOLD / _LEVELS)) // 2)
            for n, m in zip(cells, (4, 6, 3), strict=True)
        )
        return cls(cells, outputs, channels, modes=(x, y, z))

    @property
    def coarsest(self) -> tuple[int, int, int]:
        """Cells of the coarsest level."""
        x, y, z = (math.ceil(n / _FOLD / _LEVELS) for n in self.cells)
        return x, y, z

    def document(self) -> dict[str, Any]:
        return {
            "cells": list(self.cells),
            "outputs": self.outputs,
            "channels": list(self.channels),
            "blocks": list(self.blocks),
            "modes": list(self.modes),
        }

    @classmethod
    def from_document(cls, doc: Mapping[str, Any]) -> FilledCellsConfig:
        def three(name: str) -> tuple[int, int, int]:
            a, b, c = (int(v) for v in doc[name])
            return a, b, c

        return cls(
            three("cells"),
            int(doc["outputs"]),
            three("channels"),
            three("blocks"),
            three("modes"),
        )


def _padded(n: int) -> int:
    return max(int(n * _PADDED) // 2 * 2, 2)


class _FourierLayer(nn.Module):
    """Joins all cells of each channel through its longest waves."""

    def __init__(self, channels: int, modes: tuple[int, int, int]) -> None:
        super().__init__()
        self.modes = modes
        a, b, c = modes
        self.weight = nn.Parameter(0.3 * torch.randn(channels, 2 * a, 2 * b, c, 2))
        self.mix = nn.Conv3d(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # There is no Fourier transform in half precision.
        with torch.autocast(x.device.type, enabled=False):
            nx, ny, nz = x.shape[2:]
            size = [_padded(n) for n in (nx, ny, nz)]
            waves = torch.fft.rfftn(x.float(), s=size, dim=(2, 3, 4), norm="ortho")
            a, b, c = self.modes
            i, j = (
                torch.cat((torch.arange(m), torch.arange(n - m, n))).to(x.device)
                for m, n in ((a, size[0]), (b, size[1]))
            )
            kept = torch.zeros_like(waves)
            w = self.weight.float()
            gain = torch.complex(w[..., 0].contiguous(), w[..., 1].contiguous())
            here = (slice(None), slice(None), i[:, None], j[None], slice(None, c))
            kept[here] = waves[here] * gain
            y = torch.fft.irfftn(kept, s=size, dim=(2, 3, 4), norm="ortho")
        return cast(torch.Tensor, self.mix(y[:, :, :nx, :ny, :nz]))


class _Block(nn.Module):
    def __init__(self, channels: int, modes: tuple[int, int, int] | None) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(_GROUPS, channels)
        self.first = nn.Conv3d(channels, channels, 3, padding=1)
        self.second = nn.Conv3d(channels, channels, 3, padding=1)
        self.fourier = None if modes is None else _FourierLayer(channels, modes)
        nn.init.zeros_(self.second.weight)
        assert self.second.bias is not None
        nn.init.zeros_(self.second.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.norm(x)
        y = self.first(z)
        if self.fourier is not None:
            y = y + self.fourier(z)
        return cast(torch.Tensor, x + self.second(nn.functional.gelu(y)))


def _blocks(
    count: int, channels: int, modes: tuple[int, int, int] | None = None
) -> nn.Sequential:
    return nn.Sequential(*(_Block(channels, modes) for _ in range(count)))


class FilledCellsOperator3D(nn.Module):
    """From the filled share of cells (b, nx, ny, nz) to values (b, outputs, nx, ny, nz)."""

    def __init__(self, config: FilledCellsConfig) -> None:
        super().__init__()
        self.config = config
        fine, middle, coarse = config.channels
        many = _FOLD**3
        self.enter = nn.Conv3d(many + 3, fine, 3, padding=1)
        self.fine_down = _blocks(config.blocks[0], fine)
        self.to_middle = nn.Conv3d(fine, middle, 2, 2)
        self.middle_down = _blocks(config.blocks[1], middle)
        self.to_coarse = nn.Conv3d(middle, coarse, 2, 2)
        self.coarse = _blocks(config.blocks[2], coarse, config.modes)
        self.from_coarse = nn.ConvTranspose3d(coarse, middle, 2, 2)
        self.middle_up = _blocks(config.blocks[1], middle)
        self.from_middle = nn.ConvTranspose3d(middle, fine, 2, 2)
        self.fine_up = _blocks(config.blocks[0], fine)
        self.leave = nn.Conv3d(fine, many * config.outputs, 1)

    def forward(self, share: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The values, and what the network makes of the shape as (b, coarse channels)."""
        if share.shape[1:] != self.config.cells:
            raise ValueError(
                f"the network reads a grid of {self.config.cells} cells, "
                f"not {tuple(share.shape[1:])}"
            )
        b = len(share)
        nx, ny, nz = (n // _FOLD for n in self.config.cells)
        x = share.reshape(b, nx, _FOLD, ny, _FOLD, nz, _FOLD)
        x = x.permute(0, 2, 4, 6, 1, 3, 5).reshape(b, _FOLD**3, nx, ny, nz)
        places = torch.stack(
            torch.meshgrid(
                *(torch.linspace(-1, 1, n, device=x.device) for n in (nx, ny, nz)),
                indexing="ij",
            )
        ).to(x.dtype)
        x = torch.cat((x, places[None].expand(b, -1, -1, -1, -1)), dim=1)
        ends = [side for n in (nz, ny, nx) for side in (0, -n % _LEVELS)]
        x = nn.functional.pad(x, ends).to(memory_format=torch.channels_last_3d)
        fine = self.fine_down(self.enter(x))
        middle = self.middle_down(self.to_middle(fine))
        coarse = self.coarse(self.to_coarse(middle))
        middle = self.middle_up(middle + self.from_coarse(coarse))
        fine = self.fine_up(fine + self.from_middle(middle))
        y = self.leave(fine)[:, :, :nx, :ny, :nz].float()
        out = self.config.outputs
        y = y.reshape(b, out, _FOLD, _FOLD, _FOLD, nx, ny, nz)
        y = y.permute(0, 1, 5, 2, 6, 3, 7, 4)
        return y.reshape(b, out, *self.config.cells), coarse.float().mean(dim=(2, 3, 4))


__all__ = (
    "FILLED_CELLS_OPERATOR_ID",
    "FilledCellsConfig",
    "FilledCellsOperator3D",
)
