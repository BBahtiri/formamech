"""Teach a judge of designs (:mod:`piginot.serving.design_judge_3d`) from elastic solves.

A lesson is one part of the family with its elastic stress under the loads of the family,
from any solver. The operator learns the whole field, and above all the size and the place
of the highest stress, as that is what decides when and where a brittle part breaks. Parts
held back from the lessons say when to believe it.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Final

import numpy as np
import torch
from numpy.typing import NDArray
from safetensors import safe_open
from safetensors.torch import save_file

from piginot.operators.filled_cells_operator_3d import (
    FilledCellsConfig,
    FilledCellsOperator3D,
)
from piginot.serving.design_judge_3d import (
    DesignCells,
    DesignFamily,
    ShapeRange,
    clear,
    look,
)
from piginot.training.parametric_3d_progress import pack_state, unpack_state

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

#: At most this many points are looked at in one ball.
_IN_A_BALL: Final = 128
#: How sharply the loss looks for the highest stress.
_SHARP: Final = 12.0
#: Of the later loads, against the first, which is the one that breaks the part.
_OTHER_LOADS: Final = 0.25


@dataclass(frozen=True, slots=True, eq=False)
class DesignLesson:
    """A part of the family and the stress in it."""

    name: str
    design: DesignCells
    #: Averaged von Mises stress over the tensile strength (loads, cells). It is negative
    #: where the material is pressed together more than it is pulled.
    stress: NDArray[np.float32]

    def save(self, folder: Path) -> Path:
        folder.mkdir(parents=True, exist_ok=True)
        path, fresh = folder / f"{self.name}.npz", folder / f".{self.name}.new.npz"
        np.savez_compressed(
            fresh,
            share=np.round(255.0 * self.design.share).astype(np.uint8),
            cells=self.design.cells.astype(np.int32),
            from_holes_mm=self.design.from_holes_mm.astype(np.float32),
            stress=self.stress.astype(np.float16),
        )
        os.replace(fresh, path)
        return path

    @classmethod
    def load(cls, path: Path) -> DesignLesson:
        with np.load(path) as data:
            return cls(
                path.stem,
                DesignCells(
                    data["share"] / 255.0,
                    data["cells"].astype(np.int64),
                    data["from_holes_mm"].astype(np.float64),
                ),
                data["stress"].astype(np.float32),
            )


def mean_in_balls(
    points: FloatArray,
    weights: FloatArray,
    values: FloatArray,
    places: FloatArray,
    radius_mm: float,
) -> FloatArray:
    """Weighted mean (places, columns) of values at points, over a ball around each place.

    Where no point is in the ball, the nearest one counts.
    """
    from scipy.spatial import cKDTree  # type: ignore[import-untyped]

    tree = cKDTree(points)
    many = min(_IN_A_BALL, len(points))
    away, which = tree.query(places, k=many, distance_upper_bound=radius_mm)
    away, which = away.reshape(len(places), many), which.reshape(len(places), many)
    there = np.isfinite(away)
    weight = np.where(there, weights[np.where(there, which, 0)], 0.0)
    whole = weight.sum(axis=1)
    alone = ~(whole > 0.0)
    out = np.einsum("pk,pkc->pc", weight, values[np.where(there, which, 0)])
    out /= np.where(alone, 1.0, whole)[:, None]
    if np.any(alone):
        out[alone] = values[tree.query(places[alone])[1]]
    return np.asarray(out, dtype=np.float64)


def averaged_over_balls(
    nodes: FloatArray,
    cells: IntArray,
    values: FloatArray,
    places: FloatArray,
    radius_mm: float,
) -> FloatArray:
    """:func:`mean_in_balls` of nodal values (nodes, columns), over whole tetrahedra.

    ``cells``: tetrahedra, of which the first four nodes are the corners.
    """
    corners = nodes[cells[:, :4]]
    volume = np.abs(np.linalg.det(corners[:, 1:] - corners[:, :1])) / 6.0
    inside = np.asarray(values)[cells[:, :4]].mean(axis=1)
    return mean_in_balls(corners.mean(axis=1), volume, inside, places, radius_mm)


@dataclass(frozen=True, slots=True)
class JudgeTraining:
    """How the operator is taught."""

    passes: int = 30
    batch: int = 4
    rate: float = 2.0e-3
    weight_decay: float = 0.02
    #: Weight of the size and of the place of the highest stress, beside the field.
    highest: float = 0.5
    place: float = 0.1
    channels: tuple[int, int, int] = (32, 64, 128)
    #: bfloat16 inside the operator: several times faster on graphics cards and on
    #: processors made for it, and slower on others.
    half_precision: bool = False
    seed: int = 0


@dataclass(slots=True)
class PassReport:
    """What one pass over the lessons came to, on the parts held back from them."""

    number: int
    seconds: float
    loss: float
    #: Of the highest averaged stress: median and 90 % of the relative errors.
    median_error: float = math.nan
    most_errors: float = math.nan
    #: Share of the parts with the highest stress within 10 mm of the right place.
    place_right: float = math.nan


@dataclass(slots=True, eq=False)
class TaughtOperator:
    """The operator after its lessons."""

    network: FilledCellsOperator3D
    shapes: ShapeRange
    passes: list[PassReport] = field(default_factory=list)


def losses(
    values: torch.Tensor, lessons: Sequence[DesignLesson], family: DesignFamily
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Of the field, of the size of the highest stress and of its place.

    ``values``: of the operator (lessons, loads, nx, ny, nz).
    """
    of_field, of_size, of_place = [], [], []
    for out, lesson in zip(values, lessons, strict=True):
        design = lesson.design
        cells = torch.from_numpy(design.cells).to(out.device)
        share = design.share.reshape(-1)[design.cells].astype(np.float32)
        weight = torch.from_numpy(share).to(out.device)
        free = torch.from_numpy(clear(family, design)).to(out.device)
        found = out.reshape(len(out), -1)[:, cells]
        right = torch.from_numpy(lesson.stress).to(out.device)
        size = ((right**2 * weight).sum(1) / weight.sum()).sqrt().clamp(min=1.0e-3)
        off = torch.nn.functional.smooth_l1_loss(
            found / size[:, None], right / size[:, None], reduction="none"
        )
        top = right[0][free].max().clamp(min=1.0e-3)
        # High stress counts up to four times.
        matters = 1.0 + 3.0 * right[0].clamp(min=0.0) / top
        loads = torch.full((len(out), 1), _OTHER_LOADS, device=out.device)
        loads[0] = 1.0
        of_field.append((off * weight * matters * loads).sum() / weight.sum())
        sharp = _SHARP / top
        a, b = sharp * found[0][free], sharp * right[0][free]
        highest = (torch.logsumexp(a, 0) / sharp).clamp(min=0.05)
        of_size.append((highest / (torch.logsumexp(b, 0) / sharp)).log().abs())
        likely = torch.softmax(b, 0)
        gap = torch.log_softmax(b, 0) - torch.log_softmax(a, 0)
        of_place.append((likely * gap).sum())
    return (
        torch.stack(of_field).mean(),
        torch.stack(of_size).mean(),
        torch.stack(of_place).mean(),
    )


def _shares(lessons: Sequence[DesignLesson], device: torch.device) -> torch.Tensor:
    grids = np.stack([x.design.share for x in lessons]).astype(np.float32)
    return torch.from_numpy(grids).to(device)


def _batches(
    count: int, size: int, order: np.random.Generator
) -> Iterator[NDArray[np.intp]]:
    mixed = order.permutation(count)
    for start in range(0, count, size):
        yield mixed[start : start + size]


def teach_operator(
    family: DesignFamily,
    lessons: Sequence[DesignLesson],
    held_back: Sequence[DesignLesson],
    training: JudgeTraining | None = None,
    *,
    device: str = "cpu",
    keep_at: Path | None = None,
    on_pass: Callable[[PassReport], None] | None = None,
) -> TaughtOperator:
    """Teach the operator the stress in the parts of a family.

    ``keep_at``: a file for the state after each pass. When it is there already, the
    teaching goes on from it.
    """
    training = training or JudgeTraining()
    if len(lessons) < 2 or not held_back:
        raise ValueError("teaching takes lessons, and parts held back from them")
    if {x.name for x in lessons} & {x.name for x in held_back}:
        raise ValueError("a part is a lesson or held back, not both")
    where = torch.device(device)
    torch.manual_seed(training.seed)
    config = FilledCellsConfig.fitting(
        family.grid.cells, len(family.loads), training.channels
    )
    network = FilledCellsOperator3D(config)
    network.to(where)
    network.to(memory_format=torch.channels_last_3d)
    steps = math.ceil(len(lessons) / training.batch) * training.passes
    learner = torch.optim.AdamW(
        network.parameters(), lr=training.rate, weight_decay=training.weight_decay
    )
    pace = torch.optim.lr_scheduler.OneCycleLR(
        learner, training.rate, total_steps=max(steps, 2), pct_start=0.1
    )
    # What is kept is the running mean of the weights.
    mean = {k: v.detach().clone() for k, v in network.state_dict().items()}
    judged = FilledCellsOperator3D(config).to(where)
    reports: list[PassReport] = []
    step = 0
    if keep_at is not None and keep_at.is_file():
        kept = _kept(keep_at)
        network.load_state_dict(kept["network"])
        learner.load_state_dict(kept["learner"])
        pace.load_state_dict(kept["pace"])
        mean = {k: v.to(where) for k, v in kept["mean"].items()}
        step = int(kept["step"])
        reports = [PassReport(**r) for r in kept["reports"]]
    for number in range(len(reports), training.passes):
        began, total, count = time.perf_counter(), 0.0, 0
        order = np.random.default_rng((training.seed, number))
        # First the field, then more and more its highest place.
        later = min(1.0, number / 3.0)
        network.train()
        for which in _batches(len(lessons), training.batch, order):
            batch = [lessons[int(k)] for k in which]
            with torch.autocast(
                where.type, torch.bfloat16, enabled=training.half_precision
            ):
                values, _ = network(_shares(batch, where))
            a, b, c = losses(values, batch, family)
            loss = a + later * (training.highest * b + training.place * c)
            learner.zero_grad()
            loss.backward()  # type: ignore[no-untyped-call]
            torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0)
            learner.step()
            pace.step()
            step += 1
            total, count = total + float(loss.detach()), count + 1
            stays = min(0.995, step / (step + 20.0))
            with torch.no_grad():
                for name, now in network.state_dict().items():
                    mean[name].lerp_(now, 1.0 - stays)
        if not math.isfinite(total):
            raise FloatingPointError(f"the loss is not finite in pass {number + 1}")
        judged.load_state_dict(mean)
        report = PassReport(number + 1, time.perf_counter() - began, total / count)
        _judge(judged, family, held_back, report)
        reports.append(report)
        if keep_at is not None:
            _keep(keep_at, network, learner, pace, mean, step, reports)
        if on_pass is not None:
            on_pass(report)
    judged.load_state_dict(mean)
    network = judged.cpu().eval()
    _, seen = look(network, [x.design for x in lessons])
    _, unseen = look(network, [x.design for x in held_back])
    return TaughtOperator(network, ShapeRange.of(seen, unseen), reports)


def _judge(
    network: FilledCellsOperator3D,
    family: DesignFamily,
    held_back: Sequence[DesignLesson],
    report: PassReport,
) -> None:
    sizes, right = [], []
    for lesson in held_back:
        values, _ = look(network, [lesson.design])
        free = clear(family, lesson.design)
        at = family.grid.middles(lesson.design.cells[free])
        found, there = values[0][0][free], lesson.stress[0][free]
        sizes.append(abs(float(found.max()) / float(there.max()) - 1.0))
        off = at[int(np.argmax(found))] - at[int(np.argmax(there))]
        right.append(float(np.linalg.norm(off)) <= 10.0)
    report.median_error = float(np.median(sizes))
    report.most_errors = float(np.quantile(sizes, 0.9))
    report.place_right = float(np.mean(right))


def _keep(
    path: Path,
    network: FilledCellsOperator3D,
    learner: torch.optim.Optimizer,
    pace: torch.optim.lr_scheduler.OneCycleLR,
    mean: dict[str, torch.Tensor],
    step: int,
    reports: Sequence[PassReport],
) -> None:
    """Numbers and names only, in one file, so that opening it runs nothing."""
    tensors: dict[str, torch.Tensor] = {}
    state = {
        "network": network.state_dict(),
        "learner": learner.state_dict(),
        "pace": pace.state_dict(),
        "mean": mean,
        "step": step,
        "reports": [asdict(r) for r in reports],
    }
    rest = json.dumps(pack_state("state", state, tensors))
    flat = {k: v.detach().cpu().contiguous() for k, v in tensors.items()}
    fresh = path.with_name(f".{path.name}.new")
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(flat, str(fresh), metadata={"rest": rest})
    os.replace(fresh, path)


def _kept(path: Path) -> dict[str, Any]:
    with safe_open(str(path), framework="pt") as file:
        rest = json.loads(file.metadata()["rest"])
        tensors = {name: file.get_tensor(name) for name in file.keys()}
    state: dict[str, Any] = unpack_state(rest, tensors)
    return state


__all__ = (
    "DesignLesson",
    "JudgeTraining",
    "PassReport",
    "TaughtOperator",
    "averaged_over_balls",
    "losses",
    "mean_in_balls",
    "teach_operator",
)
