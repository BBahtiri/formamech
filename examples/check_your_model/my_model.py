"""A surrogate that knows nothing about FormaMech: plain PyTorch and NumPy.

It stands for the model you already have. It reads a test folder, learns from the solved
practice loads and writes its answers for the test loads to an .npz file::

    python my_model.py <test folder> <predictions.npz>

To check your own model instead, keep only the last lines: save ``case_id`` with
``displacement_mm`` (cases, nodes, 3), ``von_mises_mpa`` (cases, nodes), or both.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch


def features(
    data: np.lib.npyio.NpzFile, nodes: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """One row per node and load: where the node is, and what is pulling on the part."""
    loads = torch.tensor(data["face_traction_mpa"], dtype=torch.float32).flatten(1)
    loads = loads / scale
    cases, count = len(loads), len(nodes)
    return torch.cat(
        [
            nodes.expand(cases, count, 3),
            loads[:, None, :].expand(cases, count, loads.shape[1]),
        ],
        dim=-1,
    )


def main(test_folder: str, output: str) -> None:
    torch.manual_seed(0)
    folder = Path(test_folder)
    practice = np.load(folder / "practice.npz")
    test = np.load(folder / "cases.npz")

    xyz = torch.tensor(test["nodes_mm"], dtype=torch.float32)
    nodes = (
        2.0 * (xyz - xyz.min(0).values) / (xyz.max(0).values - xyz.min(0).values) - 1
    )
    # Zero where the part is held, so that the model never moves a support.
    held = torch.tensor(test["held"].any(axis=1))
    reach = torch.cdist(xyz, xyz[held]).min(dim=1).values
    reach = (reach / reach.max())[:, None]

    loads = torch.tensor(practice["face_traction_mpa"], dtype=torch.float32)
    scale = loads.abs().max()
    moved = torch.tensor(practice["displacement_mm"], dtype=torch.float32)
    size = moved.abs().max()
    stress = torch.tensor(practice["von_mises_mpa"], dtype=torch.float32)
    highest = stress.max()

    model = torch.nn.Sequential(
        torch.nn.Linear(3 + loads[0].numel(), 96),
        torch.nn.SiLU(),
        torch.nn.Linear(96, 96),
        torch.nn.SiLU(),
        torch.nn.Linear(96, 96),
        torch.nn.SiLU(),
        torch.nn.Linear(96, 4),
    )
    inputs = features(practice, nodes, scale).reshape(-1, 3 + loads[0].numel())
    wanted = torch.cat([moved / size, (stress / highest)[..., None]], -1).reshape(-1, 4)
    near = reach.expand(len(moved), len(nodes), 1).reshape(-1, 1)

    def answers(rows: torch.Tensor, near: torch.Tensor) -> torch.Tensor:
        # Three displacements, which vanish at the supports, and the von Mises stress.
        out = model(rows)
        return torch.cat([near * out[..., :3], out[..., 3:]], -1)

    steps = 4000
    optimiser = torch.optim.Adam(model.parameters(), lr=4e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, steps)
    for _ in range(steps):
        batch = torch.randint(len(inputs), (2048,))
        loss = ((answers(inputs[batch], near[batch]) - wanted[batch]) ** 2).mean()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        schedule.step()

    with torch.no_grad():
        answer = torch.stack(
            [answers(rows, reach) for rows in features(test, nodes, scale)]
        )
    np.savez(
        output,
        case_id=test["case_id"],
        displacement_mm=(answer[..., :3] * size).numpy(),
        von_mises_mpa=(answer[..., 3] * highest).clamp(min=0.0).numpy(),
    )


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
