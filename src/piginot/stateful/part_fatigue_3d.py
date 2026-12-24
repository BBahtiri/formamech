"""How many load cycles a part takes until it breaks, and how its crack grows meanwhile.

:func:`fatigue_part` is to repeated loads what
:func:`~piginot.stateful.part_fracture_3d.break_part` is to a single one. What is known of the
material decides how it counts.

With a measured **growth law** the life has three stages:

1. until a crack starts at the most stressed place, by the S-N curve. A part that has a crack
   begins with the next one,
2. while the crack is small beside the part
   (:mod:`~piginot.stateful.crack_first_stages_3d`),
3. on its way through the part until that breaks, followed with a phase field
   (:class:`~piginot.stateful.crack_fatigue_path_3d.GrowthPath3D`).

With an **S-N curve alone** only the first stage is given, and it says so. The curve can be
made to say how a crack grows as well
(:class:`~piginot.stateful.crack_fatigue_path_3d.FatiguePath3D`), but that holds for brittle
materials only: in a tough metal the crack is hundreds of times faster than that.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from piginot.fem.backend_3d import DirichletBC3D, TractionBC3D
from piginot.geometry.mesh3d import CanonicalMesh3D
from piginot.stateful.crack_fatigue import GrowthLaw
from piginot.stateful.crack_fatigue_path_3d import GrowthPath3D
from piginot.stateful.crack_first_stages_3d import HotSpot, SmallCrack, WholeStress
from piginot.stateful.crack_growth_3d import CrackGrowthConfig, CrackPath3D
from piginot.stateful.crack_mesh_3d import (
    ELEMENTS_TO_LENGTH,
    CrackSetup,
    FlatCrack,
    choose_length,
    fine_ahead,
    fine_where_it_starts,
)
from piginot.stateful.crack_models import BrittleMaterial, CrackModel
from piginot.stateful.fatigue_fracture import FatigueMaterialSpec, evaluate_fatigue_life
from piginot.stateful.load_history_3d import HistoryPoint
from piginot.stateful.part_fracture_3d import (
    CrackBegins,
    CrackStart,
    PathRecord,
    Shot,
    faces_at,
    section_mm2,
)
from piginot.stateful.part_histories_3d import PartHistory

FloatArray = NDArray[np.float64]

#: Steps of a path. Each takes the crack on by a part of its length scale.
_MOST_STEPS: Final = 500
#: Radius of a crack that has just started: what an engineer calls a crack.
STARTING_CRACK_MM: Final = 1.0
#: Length scales in the radius of a crack that the mesh can follow.
_TO_FOLLOW: Final = 2.0
#: Share of the section to follow a crack through. A part that takes its load many times
#: still does so with little of the section left.
_SHARE_TO_FOLLOW: Final = 1.0
#: Longest length scale, beside the size of the section that the crack goes through.
_LONGEST: Final = 1.0 / 3.0
#: Points of the curve while the crack is small.
_WHILE_SMALL: Final = 12
#: Largest difference between the elements at the most stressed place, over its stress.
_RESOLVED: Final = 0.2


#: Nodes that the mesh may grow to, over those at the start: enough for a crack that goes
#: through most of a wall before the part breaks.
MESH_GROWS: Final = 3


@dataclass(frozen=True, slots=True)
class LoadCycles:
    """The same load again and again."""

    #: Highest load of each, as a multiple of the loads of the part.
    load_factor: float = 1.0
    #: Lowest load over the highest.
    load_ratio: float = 0.0

    def __post_init__(self) -> None:
        if not (math.isfinite(self.load_factor) and self.load_factor > 0.0):
            raise ValueError("load_factor must be finite and positive")
        if not -1.0 <= self.load_ratio < 1.0:
            raise ValueError(
                "load_ratio must lie in [-1, 1): where the load pushes harder than it "
                "pulls, turn the loads of the part around"
            )


class _LifeSetup(CrackSetup):
    """That of a part whose crack is followed through it."""

    __slots__ = ()

    @property
    def most_nodes(self) -> int:
        return MESH_GROWS * self.max_nodes


@dataclass(frozen=True, slots=True)
class _Loaded:
    """The part and its load cycles."""

    mesh: CanonicalMesh3D
    material: BrittleMaterial
    cycles: LoadCycles
    supports: Sequence[DirichletBC3D]
    loads: Sequence[TractionBC3D]
    intact_faces: Sequence[str]
    max_nodes: int
    intact_within_mm: float | None = None

    def setup(self, length_scale_mm: float) -> CrackSetup:
        return _LifeSetup(
            self.material.law(length_scale_mm),
            self.supports,
            self.loads,
            self.intact_faces,
            self.max_nodes,
            intact_within_mm=self.intact_within_mm,
        )

    def uncracked(self) -> CrackSetup:
        """For the part before it cracks: small elements beside its size."""
        corners = np.asarray(self.mesh.nodes, dtype=np.float64)
        cells = np.asarray(self.mesh.cells, dtype=np.int64)[:, :4]
        edges = corners[cells][:, 1:] - corners[cells][:, :1]
        size = (float(np.sum(np.abs(np.linalg.det(edges)))) / 6.0) ** (1.0 / 3.0)
        return replace(self.setup(0.1 * size), max_nodes=self.max_nodes // 3)

    def whole(self, crack: FlatCrack | None) -> WholeStress:
        """Its stress without a crack, on small elements where one starts or is."""
        setup = self.uncracked()
        if crack is not None:
            return WholeStress.of(
                fine_where_it_starts(self.mesh, setup, crack).mesh, setup
            )
        # The edge of a face that is held has no true stress in the model.
        held = {
            t for bc in self.supports if len(bc.components) > 1 for t in bc.face_tags
        }
        setup = replace(setup, untrue_edges=sorted(held))
        return WholeStress.of(fine_where_it_starts(self.mesh, setup, None).mesh, setup)

    def affordable_mm(self, crack: FlatCrack | None) -> float:
        """Length scale with which a crack through the part can be followed.

        Where the nodes do not allow one that is small beside the part, they end before the
        crack does, and the part takes more cycles than were counted.
        """
        area = section_mm2(
            self.mesh,
            self.material,
            self.supports,
            self.loads,
            self.intact_faces,
            crack,
            self.max_nodes,
            self.intact_within_mm,
        )
        whatever = replace(self.material, tensile_strength_mpa=None)
        chosen = choose_length(whatever, area, self.max_nodes, share=_SHARE_TO_FOLLOW)
        return min(chosen.length_scale_mm, _LONGEST * math.sqrt(area))


@dataclass(slots=True)
class _Life:
    """What is known of the life before the mesh follows the crack."""

    warnings: list[str] = field(default_factory=list)
    hot: HotSpot | None = None
    faces: tuple[str, ...] = ()
    #: Load cycles until there is a crack. None where the part has one.
    until_crack: float | None = None
    #: The crack at the end of these stages, and its area.
    crack: FlatCrack | None = None
    area_mm2: float = 0.0
    #: Its stress intensity at the start, at the highest load.
    intensity: float | None = None
    #: Load cycles at the end of these stages.
    cycles: float = 0.0
    #: Load cycles and crack area at points on the way.
    curve: list[tuple[float, float]] = field(default_factory=list)


def fatigue_part(
    mesh: CanonicalMesh3D,
    material: BrittleMaterial,
    cycles: LoadCycles,
    *,
    dirichlet_bcs: Sequence[DirichletBC3D],
    traction_bcs: Sequence[TractionBC3D],
    growth: GrowthLaw | None = None,
    sn_curve: FatigueMaterialSpec | None = None,
    crack: FlatCrack | None = None,
    starting_crack_mm: float = STARTING_CRACK_MM,
    intact_faces: Sequence[str] = (),
    intact_within_mm: float | None = None,
    length_scale_mm: float | None = None,
    max_nodes: int = 12_000,
    follow_until: float = 0.8,
    stop_at: float | None = None,
) -> PartHistory:
    """Load a part again and again until it breaks, and follow the crack.

    ``growth``: how fast a long crack grows in the material. ``sn_curve``: how many cycles a
    smooth bar takes. A part without a ``crack`` needs the curve. ``starting_crack_mm``:
    radius of the crack that is there once the S-N curve says so. ``follow_until``: once the
    part breaks, its crack is followed until the part carries this share of the load. The
    other arguments are those of ``break_part``.
    """
    t0 = time.perf_counter()
    if not traction_bcs:
        raise ValueError("the part has no load that could break it")
    if not (math.isfinite(starting_crack_mm) and starting_crack_mm > 0.0):
        raise ValueError("starting_crack_mm must be finite and positive")
    if growth is None and sn_curve is None:
        raise ValueError("give the growth law of the material, its S-N curve, or both")
    if crack is None and sn_curve is None:
        raise ValueError(
            "a growth law says how a crack grows, not when one starts: give the crack "
            "that the part has, or the largest one that an inspection may miss, or an S-N "
            "curve"
        )
    if crack is not None and growth is None:
        raise ValueError(
            "an S-N curve says when a crack starts, not how it grows: give the crack "
            "growth law of the material (Paris) for a part that has a crack"
        )
    # Of the models here the one that stays whole away from the crack, and whose crack
    # does not carry any stress when it is open.
    material = replace(material, model=CrackModel.AT1)
    part = _Loaded(
        mesh,
        material,
        cycles,
        dirichlet_bcs,
        traction_bcs,
        intact_faces,
        max_nodes,
        intact_within_mm,
    )
    life = _Life(crack=crack)
    whole = part.whole(crack)
    if crack is None:
        assert sn_curve is not None
        life = _until_a_crack_starts(part, whole, sn_curve, starting_crack_mm)
    if growth is None:
        return _without_growth(part, life, t0)
    length = length_scale_mm or part.affordable_mm(life.crack)
    _while_small(life, part, whole, growth, _TO_FOLLOW * length)
    setup = part.setup(length)
    start = CrackStart.of(
        mesh, fine_where_it_starts(mesh, setup, life.crack), setup, life.crack
    )
    assert start.cracked is not None
    path = GrowthPath3D(
        start.body,
        growth,
        CrackGrowthConfig(
            follow_until=follow_until, max_steps=_MOST_STEPS, stop_at=stop_at
        ),
        load_factor=cycles.load_factor,
        load_ratio=cycles.load_ratio,
        cracked=start.cracked,
    )
    never = math.isinf(life.cycles)
    life.warnings.extend(start.warnings)
    record = PathRecord(path)
    shots: list[Shot] = []
    begins = CrackBegins()
    if never:
        shots = _at_the_full_load(record, cycles)
    else:
        shots, begins = _follow(record, setup)
    if path.ended_early is not None:
        life.warnings.append(
            f"The crack was not followed to the end: {path.ended_early}. The part takes "
            "more cycles than were counted."
        )
    count: FloatArray = np.zeros(len(record.points))
    if not never:
        count = life.cycles + path.cycles()
        never = bool(np.any(np.isinf(count)))
        # Where the crack stands still for good, the last cycles that it took.
        count = np.minimum(count, np.max(count[np.isfinite(count)], initial=0.0))
    points = [
        _at(p, n, life.area_mm2 + p.peak_state["crack_area_mm2"])
        for p, n in zip(record.points, count, strict=True)
    ]
    before = [_at(points[0], n, a) for n, a in life.curve] if points else []
    record.points = [*before, *points]
    shots = [replace(s, point_index=s.point_index + len(before)) for s in shots]
    return start.history(
        record,
        shots,
        _of_the_start(life, cycles, begins, never=never)
        | _of_the_growth(path, life, points, never=never),
        life.warnings,
        time.perf_counter() - t0,
    )


def _without_growth(part: _Loaded, life: _Life, t0: float) -> PartHistory:
    """The answer where nothing is known of how a crack grows: until there is one."""
    never = math.isinf(life.cycles)
    if not never:
        life.warnings.append(
            "These are the load cycles until a crack starts, not until the part breaks: "
            "how fast a crack grows in this material is not known. Give its crack growth "
            "law (Paris) for the rest of the life."
        )
    setup = part.uncracked()
    start = CrackStart.of(
        part.mesh, fine_where_it_starts(part.mesh, setup, None), setup, None
    )
    life.warnings.extend(start.warnings)
    record = PathRecord(CrackPath3D(start.body))
    shots = _at_the_full_load(record, part.cycles)
    record.points = [_at(p, 0.0, 0.0) for p in record.points]
    return start.history(
        record,
        shots,
        _of_the_start(life, part.cycles, CrackBegins(), never=never),
        life.warnings,
        time.perf_counter() - t0,
    )


def _until_a_crack_starts(
    part: _Loaded, whole: WholeStress, sn_curve: FatigueMaterialSpec, radius_mm: float
) -> _Life:
    """The first stage: load cycles by the S-N curve at the most stressed place."""
    hot = whole.most_stressed()
    highest = part.cycles.load_factor * hot.stress_mpa
    cycles = evaluate_fatigue_life(
        [highest, part.cycles.load_ratio * highest], sn_curve, repeating_block=True
    ).blocks_to_failure
    life = _Life(
        hot=hot,
        faces=faces_at(whole.mesh, np.asarray(hot.at_mm), radius_mm),
        until_crack=cycles,
        crack=FlatCrack(hot.at_mm, hot.normal, radius_mm),
        cycles=cycles,
    )
    if hot.jump > _RESOLVED:
        life.warnings.append(
            f"The stress at the most stressed place differs by {hot.jump:.0%} between the "
            "elements that meet there, as at a sharp inner corner. The cycles until a "
            "crack starts are a rough number then. The rounded corner of the real "
            "part, or more nodes, makes them a true one."
        )
    there = part.cycles.load_factor * whole.highest_where_intact_mpa
    if there > highest:
        life.warnings.append(
            f"The stress is higher still ({there:.3g} MPa) at the edge of a face that is "
            "held, or that stays intact. A support in the model does not give way at all, "
            "so that is not the stress of the real part. The count is for the most "
            f"stressed place away from there ({highest:.3g} MPa)."
        )
    return life


def _while_small(
    life: _Life,
    part: _Loaded,
    whole: WholeStress,
    growth: GrowthLaw,
    until_mm: float,
) -> None:
    """The second stage: the crack is round, flat and small beside the part."""
    assert life.crack is not None
    small = SmallCrack.of(whole, life.crack)
    if life.until_crack is not None and math.isfinite(life.cycles):
        life.curve = [(0.0, 0.0), (life.cycles, 0.0)]
    first = life.crack.radius_mm
    last = small.stays_small_until(until_mm)
    if not last > first:  # the mesh follows it from the start
        life.area_mm2 = whole.area_mm2(life.crack)
        return
    radii = np.geomspace(first, last, _WHILE_SMALL)
    at = np.asarray([small.at(float(r)) for r in radii])
    intensity, areas = part.cycles.load_factor * at[:, 0], at[:, 1]
    life.intensity, life.area_mm2 = float(intensity[0]), float(areas[0])
    if math.isinf(life.cycles):
        return
    speed = growth.growth_mm(intensity, part.cycles.load_ratio)
    if not speed[0] > 0.0:
        life.cycles = math.inf
        return
    modulus = part.material.youngs_modulus_mpa / (1.0 - part.material.poisson_ratio**2)
    critical = math.sqrt(modulus * part.material.toughness_n_per_mm / 1000.0)
    for i in range(1, len(radii)):
        if intensity[i] >= critical or not speed[i] > 0.0:
            break  # a single load is enough from here on, or none is
        life.curve.append((life.cycles, life.area_mm2))
        # Between the two radii the growth in a cycle is a power of the radius.
        ratio = math.log(radii[i] / radii[i - 1])
        power = 1.0 - math.log(speed[i] / speed[i - 1]) / ratio
        steps = math.expm1(power * ratio) / power if abs(power) > 1.0e-9 else ratio
        life.cycles += float(radii[i - 1] / speed[i - 1]) * steps
        life.crack = replace(life.crack, radius_mm=float(radii[i]))
        life.area_mm2 = float(areas[i])


def _at(point: HistoryPoint, cycles: float, area_mm2: float) -> HistoryPoint:
    """The same point after this many cycles, with a crack this large."""
    more = {"crack_area_mm2": float(area_mm2), "cycles": float(cycles)}
    return replace(point, peak_state={**point.peak_state, **more})


def _at_the_full_load(record: PathRecord, cycles: LoadCycles) -> list[Shot]:
    """The part at the highest load, with its crack as it is."""
    path = record.path
    assert isinstance(path, CrackPath3D)
    if not path.rest_at(cycles.load_factor):
        return []
    record.add()
    return [record.shot("loaded", "At the full load")]


def _follow(record: PathRecord, setup: CrackSetup) -> tuple[list[Shot], CrackBegins]:
    """Take the path to its end, and keep the states worth looking at."""
    path = record.path
    assert isinstance(path, GrowthPath3D)
    begins = CrackBegins()
    starts: Shot | None = None
    before: Shot | None = None
    while not path.finished:
        fine, parents = fine_ahead(path, setup)
        if parents is not None:
            record.refined(parents)
        if not fine:
            path.stop_here(
                "it reached a place where the mesh is too coarse for it, and "
                f"{setup.most_nodes} nodes were not enough to make it finer"
            )
            break
        known = len(path.points)
        solved = path.advance()
        for _ in range(known, len(path.points)):
            # The cycles go to the full load as long as the part stands it.
            record.add(path.load_factor if path.holds else None)
        if not solved:
            break
        begins = begins.seen(path, setup)
        if starts is None and begins.at_mm is not None:
            starts = record.shot("crack_starts", "When the crack sets off")
        if path.holds:
            before = record.shot("before_breaking", "Before it breaks")
    if path.through and not path.broken and before is not None:
        before = replace(before, id="through", label="When it is through the wall")
    shots = [s for s in (starts, before) if s is not None]
    if record.points and (not shots or shots[-1].point_index != len(record.points)):
        shots.append(
            record.shot("broken", "While it breaks")
            if path.broken
            else record.shot("last", "At the last step solved")
        )
    return shots, begins


def _of_the_start(
    life: _Life, cycles: LoadCycles, begins: CrackBegins, *, never: bool
) -> dict[str, Any]:
    """Where and when the crack starts, by the names that a program looks for."""
    hot, until = life.hot, life.until_crack
    at = begins.at_mm if hot is None else hot.at_mm
    return {
        "never_breaks": never,
        "cycles_to_break": None,
        "cycles_until_through_wall": None,
        "cycles_solved": None,
        "cycles_until_crack": (
            until if until is not None and math.isfinite(until) else None
        ),
        "cycles_while_small": None,
        "stress_at_start_mpa": (
            None if hot is None else cycles.load_factor * hot.stress_mpa
        ),
        "crack_starts_at_mm": None if at is None else list(at),
        "crack_starts_across": None if hot is None else list(hot.normal),
        "crack_starts_at_faces": list(begins.faces if hot is None else life.faces),
        "crack_area_mm2": None,
        "crack_area_before_breaking_mm2": None,
        "stress_intensity_at_start_mpa_sqrt_m": life.intensity,
    }


def _of_the_growth(
    path: GrowthPath3D, life: _Life, points: Sequence[HistoryPoint], *, never: bool
) -> dict[str, Any]:
    """How the crack grew, by the names that a program looks for."""
    law = path.body.law
    out: dict[str, Any] = {
        "length_scale_mm": law.length_scale_mm,
        "open_damage": law.open_damage,
        "element_size_at_crack_mm": law.length_scale_mm / ELEMENTS_TO_LENGTH,
        "nodes": len(path.body.nodes),
    }
    if not points:
        return out
    if life.intensity is None:
        out["stress_intensity_at_start_mpa_sqrt_m"] = float(path.stress_intensity()[0])
    out["crack_area_mm2"] = points[-1].peak_state["crack_area_mm2"]
    if never:
        return out
    solved = points[-1].peak_state["cycles"]
    out["cycles_solved"] = solved
    out["cycles_while_small"] = life.cycles - (life.until_crack or 0.0)
    if path.broken:
        held = np.nonzero(path.critical_load_factors() >= path.load_factor)[0]
        out["cycles_to_break"] = solved
        out["crack_area_before_breaking_mm2"] = (
            points[held[-1]].peak_state["crack_area_mm2"]
            if len(held)
            else life.area_mm2
        )
    elif path.through:
        out["cycles_until_through_wall"] = solved
    return out


__all__ = ("MESH_GROWS", "STARTING_CRACK_MM", "LoadCycles", "fatigue_part")
