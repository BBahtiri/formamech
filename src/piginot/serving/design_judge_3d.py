"""Where a brittle part breaks and at which load, from its shape alone, without a solve.

A judge belongs to a family of parts that are held and loaded at the same holes and differ
in everything else, such as the brackets that topology optimisation makes for one engine.
A neural operator (:mod:`piginot.operators.filled_cells_operator_3d`) has learned the
elastic stress in such parts, averaged over a small ball. A brittle part breaks about where
that average is highest, once it reaches a multiple of the tensile strength (the theory of
critical distances). The multiple and the error band come from parts of the family that the
phase-field solver broke and the operator had not seen.

A judgement is there to rank many designs and to tell the solver where to look
(``starts_near_mm`` of :func:`piginot.stateful.part_fracture_3d.break_part`). It is no
result of a solve. It counts only for a part that has its holes where the family has them,
and a shape like those that were learned.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import torch
from numpy.typing import NDArray

from piginot.bounds.conformal import confident_bound
from piginot.cad.skin_3d import Skin3D, spread_over
from piginot.contracts import canonical_json_bytes
from piginot.geometry.filled_cells_3d import CellGrid, filled_share
from piginot.operators.filled_cells_operator_3d import (
    FILLED_CELLS_OPERATOR_ID,
    FilledCellsConfig,
    FilledCellsOperator3D,
)
from piginot.serving.part_answers_3d import Check

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
Vector = tuple[float, float, float]

DESIGN_JUDGE_3D_SCHEMA: Final = "formamech.design-judge-3d-v1"
JUDGE_FILE: Final = "judge.json"
_WEIGHTS: Final = "network.safetensors"

#: A triangle is on the wall of a hole when it is this close to it, as a share of the radius.
_ON_WALL: Final = 0.08
#: A hole is there when its wall goes around this much of the circle.
_AROUND: Final = 0.7
#: Distance between the points that stand for the wall of a hole (mm).
_WALL_SPACING: Final = 0.7
#: A cell belongs to the part when this much of it is filled.
_FILLED: Final = 0.05
#: Of the lines through a skin, this many may not close.
_NOT_CLOSED: Final = 0.02
#: Places that lie closer than this (mm) are one place.
_APART_MM: Final = 12.0
_PLACES: Final = 3
#: A material counts as the one that was learned within these limits. The strength is free:
#: the breaking load follows it when the length of the process zone stays the same.
_SAME_ZONE: Final = 0.1
_SAME_POISSON: Final = 0.05


class OtherFamilyError(ValueError):
    """The part is not one of the family that the judge has learned."""


@dataclass(frozen=True, slots=True)
class FamilyHole:
    """A round hole that every part of the family has at the same place."""

    name: str
    axis: Vector
    through_mm: Vector
    radius_mm: float
    loaded: bool = False

    def from_axis(self, points: FloatArray) -> FloatArray:
        """Vectors (n, 3) from the axis straight out to each point."""
        way = np.asarray(self.axis) / np.linalg.norm(self.axis)
        away = points - np.asarray(self.through_mm)
        return np.asarray(away - np.outer(away @ way, way))

    def wall(self, skin: Skin3D) -> IntArray:
        """The triangles of its wall."""
        away = np.linalg.norm(self.from_axis(skin.vertices), axis=1)
        near = np.abs(away - self.radius_mm) < _ON_WALL * self.radius_mm
        on = np.flatnonzero(np.all(near[skin.triangles], axis=1))
        part = Skin3D(skin.vertices, skin.triangles[on])
        out = self.from_axis(part.middles)
        return np.asarray(on[np.sum(out * part.normals, axis=1) < 0.0])

    def is_in(self, skin: Skin3D, wall: IntArray) -> bool:
        """Its wall goes around most of the circle."""
        if not len(wall):
            return False
        out = self.from_axis(skin.middles[wall])
        way = np.asarray(self.axis) / np.linalg.norm(self.axis)
        first = np.eye(3)[int(np.argmin(np.abs(way)))]
        first = np.cross(way, first)
        first /= np.linalg.norm(first)
        angle = np.arctan2(out @ np.cross(way, first), out @ first)
        # Each triangle stands for the arc that it spans.
        corners = self.from_axis(skin.vertices[skin.triangles[wall]].reshape(-1, 3))
        around = np.arctan2(corners @ np.cross(way, first), corners @ first)
        turn = around.reshape(-1, 3) - angle[:, None]
        turn = (turn + math.pi) % (2.0 * math.pi) - math.pi
        bins = np.linspace(-math.pi, math.pi, 73)[:-1]
        met = np.zeros(len(bins), dtype=bool)
        for start, end in zip(
            angle + turn.min(axis=1), angle + turn.max(axis=1), strict=True
        ):
            met |= (bins - start) % (2.0 * math.pi) <= end - start + 1.0e-9
        return bool(np.mean(met) >= _AROUND)


@dataclass(frozen=True, slots=True)
class FamilyLoad:
    """A load on the loaded holes, as their total."""

    name: str
    force_n: Vector = (0.0, 0.0, 0.0)
    moment_n_mm: Vector = (0.0, 0.0, 0.0)


@dataclass(frozen=True, slots=True)
class BrittleLaw:
    """The material that the solver broke the calibration parts with."""

    youngs_modulus_mpa: float
    poisson_ratio: float
    toughness_n_per_mm: float
    tensile_strength_mpa: float

    @property
    def zone_mm(self) -> float:
        """Length of the zone in which a crack forms, E G / f^2."""
        return (
            self.youngs_modulus_mpa
            * self.toughness_n_per_mm
            / self.tensile_strength_mpa**2
        )

    def why_not(self, other: BrittleLaw) -> str:
        """Why the breaking load of ``other`` does not follow from this one's, or nothing."""
        if abs(other.zone_mm / self.zone_mm - 1.0) > _SAME_ZONE:
            return (
                f"its crack forms over {other.zone_mm:.3g} mm (E G / f²), and that of the "
                f"judge's material over {self.zone_mm:.3g} mm"
            )
        if abs(other.poisson_ratio - self.poisson_ratio) > _SAME_POISSON:
            return (
                f"its Poisson's ratio is {other.poisson_ratio:.3g}, and that of the "
                f"judge's material {self.poisson_ratio:.3g}"
            )
        return ""


@dataclass(frozen=True, slots=True)
class DesignFamily:
    """What all parts of the family share, and how they are read."""

    name: str
    grid: CellGrid
    holes: tuple[FamilyHole, ...]
    #: The loads that the operator knows. The first is the one that breaks the part.
    loads: tuple[FamilyLoad, ...]
    law: BrittleLaw
    #: Radius of the ball over which the stress is averaged.
    ball_mm: float
    #: No crack comes nearer to the wall of a hole than this: the bolt presses there.
    intact_within_mm: float

    def __post_init__(self) -> None:
        if not any(h.loaded for h in self.holes) or all(h.loaded for h in self.holes):
            raise ValueError("a family is held at some holes and loaded at others")
        if not self.loads:
            raise ValueError("a family needs a load")

    @property
    def clear_of_holes_mm(self) -> float:
        """Cells are judged whose middles are farther from the walls of the holes."""
        return self.intact_within_mm + 0.25 * self.grid.cell_mm

    def document(self) -> dict[str, Any]:
        doc = dataclasses.asdict(self)
        doc["grid"] = self.grid.document()
        return doc

    @classmethod
    def from_document(cls, doc: Mapping[str, Any]) -> DesignFamily:
        return cls(
            name=str(doc["name"]),
            grid=CellGrid.from_document(doc["grid"]),
            holes=tuple(
                FamilyHole(
                    str(h["name"]),
                    _vector(h["axis"]),
                    _vector(h["through_mm"]),
                    float(h["radius_mm"]),
                    bool(h["loaded"]),
                )
                for h in doc["holes"]
            ),
            loads=tuple(
                FamilyLoad(
                    str(c["name"]), _vector(c["force_n"]), _vector(c["moment_n_mm"])
                )
                for c in doc["loads"]
            ),
            law=BrittleLaw(**doc["law"]),
            ball_mm=float(doc["ball_mm"]),
            intact_within_mm=float(doc["intact_within_mm"]),
        )

    def read(self, skin: Skin3D) -> DesignCells:
        """The part as the operator sees it. Raises when it is not of this family."""
        from scipy.spatial import cKDTree  # type: ignore[import-untyped]

        if not self.grid.holds(skin.vertices):
            low, high = np.asarray(self.grid.corner_mm), self.grid.top_mm
            raise OtherFamilyError(
                "it reaches out of the space that the family fills, from "
                f"{_place(low)} to {_place(high)} mm"
            )
        walls: list[FloatArray] = []
        for hole in self.holes:
            wall = hole.wall(skin)
            if not hole.is_in(skin, wall):
                raise OtherFamilyError(
                    f"it has no hole of {2.0 * hole.radius_mm:.4g} mm diameter at "
                    f"{_place(hole.through_mm)} mm ({hole.name})"
                )
            triangles = skin.triangles[wall]
            spread, _ = spread_over(Skin3D(skin.vertices, triangles), _WALL_SPACING)
            walls.extend((skin.vertices[np.unique(triangles)], spread))
        share, not_closed = filled_share(skin.vertices, skin.triangles, self.grid)
        if not_closed > _NOT_CLOSED:
            raise OtherFamilyError(
                f"its skin has gaps: {not_closed:.0%} of the lines through it do not "
                "come out again"
            )
        share = np.round(255.0 * share) / 255.0
        cells = np.flatnonzero(share.reshape(-1) > _FILLED)
        tree = cKDTree(np.vstack(walls))
        away, _ = tree.query(self.grid.middles(cells), workers=-1)
        return DesignCells(share, cells, np.asarray(away, dtype=np.float64))


@dataclass(frozen=True, slots=True, eq=False)
class DesignCells:
    """A part on the grid of its family."""

    share: FloatArray  # (nx, ny, nz)
    cells: IntArray  # flat numbers of the cells that belong to the part
    from_holes_mm: FloatArray  # of each of them


def _vector(values: Sequence[float]) -> Vector:
    x, y, z = (float(v) for v in values)
    return x, y, z


def _place(point: Sequence[float] | FloatArray) -> str:
    return "(" + ", ".join(f"{float(v):.4g}" for v in point) + ")"


@dataclass(frozen=True, slots=True)
class LikelyBreak:
    """A place where the part may break."""

    at_mm: Vector
    #: The averaged stress there over the highest one.
    share: float


@dataclass(frozen=True, slots=True, eq=False)
class Judgement:
    """What the judge says about one part."""

    checks: tuple[Check, ...]
    #: Times the load of the family at which it breaks, and the ends of the error band.
    load_factor: float | None = None
    low: float | None = None
    high: float | None = None
    places: tuple[LikelyBreak, ...] = ()
    cells: DesignCells | None = None
    #: Averaged stress (MPa) of each cell under the breaking load of the family, times one.
    stress_mpa: FloatArray | None = None

    @property
    def trusted(self) -> bool:
        return self.load_factor is not None and all(c.passed for c in self.checks)

    @property
    def doubts(self) -> tuple[str, ...]:
        return tuple(c.because for c in self.checks if not c.passed)


@dataclass(frozen=True, slots=True, eq=False)
class ShapeRange:
    """How far the operator's picture of a shape may be from those that it learned."""

    mean: FloatArray  # (channels,)
    axes: FloatArray  # (kept, channels), so that each is 1 in the root mean square
    limit: float

    @classmethod
    def of(
        cls, learned: FloatArray, unseen: FloatArray, *, kept: int = 16
    ) -> ShapeRange:
        """From the pictures of the lessons, and of parts held back from them."""
        mean = learned.mean(axis=0)
        _, size, ways = np.linalg.svd(learned - mean, full_matrices=False)
        kept = min(kept, int(np.sum(size > 1.0e-6 * size[0])))
        axes = ways[:kept] * math.sqrt(len(learned)) / size[:kept, None]
        far = cls(mean, axes, math.inf).distance(unseen)
        return cls(mean, axes, 1.25 * float(np.max(far)))

    def distance(self, pictures: FloatArray) -> FloatArray:
        out = (pictures - self.mean) @ self.axes.T
        return np.asarray(np.sqrt(np.mean(out**2, axis=-1)))


@dataclass(frozen=True, slots=True)
class BrokenDesign:
    """A part that the operator had not seen and the solver broke."""

    name: str
    load_factor: float
    at_mm: Vector


@dataclass(frozen=True, slots=True)
class JudgeBand:
    """How the judge's loads compare with the solver's."""

    #: Averaged stress at the break over the tensile strength.
    stress_factor: float
    #: ln(high / judged) and ln(judged / low).
    log_width: float
    coverage: float
    confidence: float
    designs: int
    median_error: float
    #: Share of them that broke within 10 mm of the first place, and of one of the places.
    first_place_right: float
    one_place_right: float

    @classmethod
    def of(
        cls,
        broken: Sequence[BrokenDesign],
        highest: Sequence[float],
        places: Sequence[Sequence[LikelyBreak]],
        *,
        coverage: float = 0.9,
        confidence: float = 0.9,
        near_mm: float = 10.0,
    ) -> JudgeBand:
        """``highest``: averaged stress over the strength, under the load of the family."""
        if not min(highest) > 0.0:
            raise ValueError("the operator sees no tension in a part that broke")
        logs = np.log([b.load_factor * h for b, h in zip(broken, highest, strict=True)])
        # The factor for each comes from the others, so that no part judges itself.
        gaps = [
            abs(float(v - np.median(np.delete(logs, i)))) for i, v in enumerate(logs)
        ]
        bound = confident_bound(gaps, 1.0 - coverage, confidence)
        off = [
            [math.dist(p.at_mm, b.at_mm) for p in there]
            for b, there in zip(broken, places, strict=True)
        ]
        return cls(
            stress_factor=float(np.exp(np.median(logs))),
            log_width=bound.bound,
            coverage=coverage,
            confidence=confidence,
            designs=len(logs),
            median_error=float(np.median(np.expm1(gaps))),
            first_place_right=float(np.mean([d[0] <= near_mm for d in off])),
            one_place_right=float(np.mean([min(d) <= near_mm for d in off])),
        )


@dataclass(frozen=True, slots=True, eq=False)
class DesignJudge3D:
    """The operator with the family it belongs to and how far it can be trusted."""

    family: DesignFamily
    network: FilledCellsOperator3D
    shapes: ShapeRange
    band: JudgeBand
    #: Where the lessons come from, how many there were, and the licence of the data.
    about: Mapping[str, Any]

    def judge(
        self,
        skin: Skin3D,
        *,
        law: BrittleLaw | None = None,
    ) -> Judgement:
        """Where and when the part breaks under the first load of the family.

        ``law``: its material, when that is not the one of the family.
        """
        law = law or self.family.law
        other = self.family.law.why_not(law)
        checks = [Check("material", not other, other)]
        try:
            cells = self.family.read(skin)
            free = clear(self.family, cells)
        except OtherFamilyError as exc:
            return Judgement((*checks, Check("family", False, str(exc))))
        checks.append(Check("family", True))
        values, picture = look(self.network, [cells])
        far = float(self.shapes.distance(picture)[0])
        checks.append(
            Check(
                "shape",
                far <= self.shapes.limit,
                "its shape is unlike those that were learned",
                far,
                self.shapes.limit,
            )
        )
        stress = values[0][0]
        highest = float(np.max(stress[free]))
        checks.append(
            Check("pulled", highest > 0.0, "nothing in it is pulled apart by the load")
        )
        if other or not highest > 0.0:
            return Judgement(tuple(checks), cells=cells)
        places = likely_breaks(self.family, cells, stress)
        strength = law.tensile_strength_mpa / self.family.law.tensile_strength_mpa
        factor = strength * self.band.stress_factor / highest
        wide = math.exp(self.band.log_width)
        return Judgement(
            checks=tuple(checks),
            load_factor=factor,
            low=factor / wide,
            high=factor * wide,
            places=places,
            cells=cells,
            stress_mpa=stress * self.family.law.tensile_strength_mpa,
        )

    # -- keeping it --------------------------------------------------------------------

    def _tensors(self) -> dict[str, torch.Tensor]:
        kept = {
            f"network.{k}": v.detach().cpu().contiguous()
            for k, v in self.network.state_dict().items()
        }
        kept["shapes.mean"] = torch.from_numpy(self.shapes.mean.copy())
        kept["shapes.axes"] = torch.from_numpy(self.shapes.axes.copy())
        return kept

    def document(self) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "schema": DESIGN_JUDGE_3D_SCHEMA,
            "operator": FILLED_CELLS_OPERATOR_ID,
            "family": self.family.document(),
            "network": self.network.config.document(),
            "shape_limit": self.shapes.limit,
            "band": dataclasses.asdict(self.band),
            "about": dict(self.about),
            "weights_sha256": _sha256(self._tensors()),
        }
        doc["judge_sha256"] = hashlib.sha256(canonical_json_bytes(doc)).hexdigest()
        return doc

    @property
    def sha256(self) -> str:
        return str(self.document()["judge_sha256"])

    def save(self, folder: Path) -> Path:
        """Write the judge into a folder. The path of its description."""
        from safetensors.torch import save_file

        folder.mkdir(parents=True, exist_ok=True)
        fresh = folder / f".fresh-{_WEIGHTS}"
        save_file(self._tensors(), fresh)
        os.replace(fresh, folder / _WEIGHTS)
        about = folder / JUDGE_FILE
        text = json.dumps(self.document(), indent=2, sort_keys=True, allow_nan=False)
        about.write_text(text + "\n", encoding="utf-8")
        return about

    @classmethod
    def load(cls, folder: Path) -> DesignJudge3D | None:
        """The judge kept in ``folder``, or ``None``. Refused when it was changed."""
        from safetensors.torch import load_file

        about, weights = folder / JUDGE_FILE, folder / _WEIGHTS
        if not about.is_file() or not weights.is_file():
            return None
        doc = json.loads(about.read_text(encoding="utf-8"))
        if doc.get("schema") != DESIGN_JUDGE_3D_SCHEMA:
            raise ValueError(f"{about.name} is no design judge of this version")
        tensors = load_file(weights)
        network = FilledCellsOperator3D(FilledCellsConfig.from_document(doc["network"]))
        network.load_state_dict(
            {
                k.removeprefix("network."): v
                for k, v in tensors.items()
                if k.startswith("network.")
            }
        )
        judge = cls(
            family=DesignFamily.from_document(doc["family"]),
            network=network.eval(),
            shapes=ShapeRange(
                tensors["shapes.mean"].double().numpy(),
                tensors["shapes.axes"].double().numpy(),
                float(doc["shape_limit"]),
            ),
            band=JudgeBand(**doc["band"]),
            about=doc["about"],
        )
        if judge.sha256 != doc.get("judge_sha256"):
            raise ValueError("the design judge does not have the hash it gives")
        return judge


def _sha256(tensors: Mapping[str, torch.Tensor]) -> str:
    """Of the names and the numbers, whatever the file looks like."""
    found = hashlib.sha256()
    for name in sorted(tensors):
        found.update(f"{name} {tuple(tensors[name].shape)}".encode())
        found.update(tensors[name].numpy().tobytes())
    return found.hexdigest()


def look(
    network: FilledCellsOperator3D, designs: Sequence[DesignCells]
) -> tuple[list[FloatArray], FloatArray]:
    """The operator's values (loads, cells) for each part, and its pictures of the shapes."""
    network.eval()
    values, pictures = [], []
    with torch.no_grad():
        for cells in designs:
            share = torch.from_numpy(cells.share.astype(np.float32))[None]
            out, picture = network(share)
            flat = out[0].reshape(len(out[0]), -1).numpy()
            values.append(np.asarray(flat[:, cells.cells], dtype=np.float64))
            pictures.append(picture[0].double().numpy())
    return values, np.stack(pictures)


def clear(family: DesignFamily, cells: DesignCells) -> NDArray[np.bool_]:
    """The cells that are judged."""
    free = cells.from_holes_mm > family.clear_of_holes_mm
    if not np.any(free):
        raise OtherFamilyError("nothing of it lies clear of the holes")
    return np.asarray(free)


def likely_breaks(
    family: DesignFamily, cells: DesignCells, stress: FloatArray
) -> tuple[LikelyBreak, ...]:
    """The places with the highest stress that lie apart, the highest first."""
    free = clear(family, cells)
    at = family.grid.middles(cells.cells[free])
    left = stress[free].copy()
    highest = float(left.max())
    found: list[LikelyBreak] = []
    while len(found) < _PLACES:
        best = int(np.argmax(left))
        if not left[best] > 0.0:
            break
        found.append(LikelyBreak(_vector(at[best]), float(left[best]) / highest))
        left[np.linalg.norm(at - at[best], axis=1) < _APART_MM] = -math.inf
    return tuple(found)


__all__ = (
    "DESIGN_JUDGE_3D_SCHEMA",
    "JUDGE_FILE",
    "BrittleLaw",
    "BrokenDesign",
    "DesignCells",
    "DesignFamily",
    "DesignJudge3D",
    "FamilyHole",
    "FamilyLoad",
    "JudgeBand",
    "Judgement",
    "LikelyBreak",
    "OtherFamilyError",
    "ShapeRange",
    "clear",
    "likely_breaks",
    "look",
)
