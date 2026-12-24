"""How far the flat faces of a part have to move so that it carries its loads with little mass.

Every step changes the CAD file, meshes it again and solves it, so what is compared is always a
part that can be made. Between the steps the stress is taken as a product of powers: a wall that
gets twice as thick carries a bending moment at a quarter of the stress, wherever it stands. The
powers come from moving one face at a time.

The mesh is coarse and the strains are small. Which part is good enough is up to the part check.
"""

from __future__ import annotations

import math
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from piginot.cad.part_edits import FaceMove, movable_faces, move_faces
from piginot.certify.part_check import face_areas_mm2
from piginot.fem.backend_3d import DirichletBC3D, TractionBC3D
from piginot.geometry.mesh3d import CanonicalMesh3D
from piginot.optimization.linear_part_3d import LinearPart
from piginot.optimization.pocket_layout_3d import cast_rays, faces_of

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

#: Faces that are looked at, the largest ones. Each one costs a solve or two in a round.
MOST_FACES = 12
#: Rays through a face that say how much is behind it and in front of it.
_RAYS = 600
#: A wall gets thinner by at most this share, and thicker by at most that one, so a bore
#: through it that is held or loaded can still be told by its place. Two walls that face each
#: other come closer by this share of the gap.
_THINNER, _THICKER = 0.45, 0.9
#: Power of the mean that stands for the highest stress.
_NORM = 10.0
#: How far a face is moved to see what that does, over its room.
_PROBE = 0.5
#: Moves are given in steps of this many mm.
_GRID_MM = 0.1
#: Times that the search goes on from the best part so far, and those in which every face is
#: moved on its own first.
_ROUNDS, _PROBED = 4, 2
#: Versions tried for each aim after that, and how far over its stress one may be.
_SETTLES, _ENOUGH = 4, 1.01
#: How far a step may go: by this in the logarithm of the thickness.
_REACH = 0.5


class NothingToMove(ValueError):
    """The part has no face that can be moved."""


@dataclass(frozen=True, slots=True)
class Room:
    """How far a flat face can go."""

    face: str
    normal: FloatArray
    area_mm2: float
    #: Thickness behind the face, where it is thinnest.
    behind_mm: float
    inwards_mm: float
    outwards_mm: float


@dataclass(frozen=True, slots=True)
class ShapedPart:
    """The moves for one aim."""

    #: Safety factor that was aimed at, over the one that is asked for.
    aim: float
    moves: tuple[FaceMove, ...]
    #: Volume over that of the part as it is.
    volume: float
    #: Share of what it may bear that the part bears, as far as the search can tell.
    used: float


@dataclass(frozen=True, slots=True)
class ReshapePlan:
    parts: tuple[ShapedPart, ...]
    #: Share of what it may bear that the part bears as it is.
    used_now: float
    solves: int
    #: Versions that the CAD kernel could not make, or on which a support or load was not
    #: found again.
    refused: int


@dataclass(frozen=True, slots=True)
class LoadedPart:
    """What the search has to know of a version of the part to solve it."""

    mesh: CanonicalMesh3D
    dirichlet_bcs: Sequence[DirichletBC3D]
    #: Load cases, each with how many times its stress counts.
    load_cases: Sequence[tuple[float, Sequence[TractionBC3D]]]


@dataclass(frozen=True, slots=True)
class _Tried:
    moves: FloatArray
    volume: float
    #: The highest stress of the part, up to a factor that all of its versions share.
    stress: float


class _Search:
    """Solves versions of the part, each one once."""

    def __init__(
        self,
        step: Path,
        faces: Sequence[Room],
        load: Callable[[Path], LoadedPart],
        folder: Path,
        elastic: tuple[float, float],
        clock: Callable[[], float],
    ) -> None:
        self.step, self.faces, self.load, self.folder = step, faces, load, folder
        self.elastic, self.clock = elastic, clock
        self.known: dict[tuple[float, ...], _Tried | None] = {}
        self.solves, self.longest = 0, 0.0

    def at(self, moves: FloatArray) -> _Tried | None:
        """The part with its faces moved, or nothing when the CAD kernel cannot make it."""
        moves = np.round(np.round(moves / _GRID_MM) * _GRID_MM, 6) + 0.0
        key = tuple(float(m) for m in moves)
        if key not in self.known:
            begun = self.clock()
            self.known[key] = self._solve(moves)
            self.longest = max(self.longest, self.clock() - begun)
        return self.known[key]

    def towards(self, start: _Tried, moves: FloatArray) -> _Tried | None:
        """As far as the part can be made on the way from one version to another."""
        for share in (1.0, 0.7, 0.4):
            tried = self.at(start.moves + share * (moves - start.moves))
            if tried is not None:
                return tried
        return None

    def _solve(self, moves: FloatArray) -> _Tried | None:
        wanted = moves_of(self.faces, moves)
        if wanted:
            path = self.folder / "tried.step"
            try:
                move_faces(self.step, path, wanted)
                part = self.load(path)
            except ValueError:  # it cannot be made, or a support is not where it was
                return None
        else:
            part = self.load(self.step)
        self.solves += 1
        solver = LinearPart(
            part.mesh,
            youngs_modulus_mpa=self.elastic[0],
            poisson_ratio=self.elastic[1],
            dirichlet_bcs=part.dirichlet_bcs,
            load_cases=[case for _, case in part.load_cases],
        )
        counted = _away_from_edges(part)
        solved = zip(part.load_cases, solver.displacements(), strict=True)
        stress = np.stack([w * solver.von_mises(u)[counted] for (w, _), u in solved])
        highest = float(np.max(stress))
        mean = float(np.sum(solver.weights[counted] * (stress / highest) ** _NORM))
        return _Tried(
            moves, float(np.sum(solver.volume)), highest * mean ** (1.0 / _NORM)
        )


def moves_of(faces: Sequence[Room], moves: FloatArray) -> list[FaceMove]:
    return [
        FaceMove(face.face, float(by))
        for face, by in zip(faces, moves, strict=True)
        if by != 0.0
    ]


def _away_from_edges(part: LoadedPart) -> NDArray[np.bool_]:
    """Elements that do not touch the edge of a support or a load.

    The stress there has no highest value, and the part check leaves it out as well.
    """
    held = {t for bc in part.dirichlet_bcs for t in bc.face_tags}
    held |= {t for _, case in part.load_cases for bc in case for t in bc.face_tags}
    triangles = np.asarray(part.mesh.surface_triangles, dtype=np.int64)
    n = len(part.mesh.nodes)
    on, off = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    for tag, ids in part.mesh.semantic_face_tags.items():
        nodes = np.unique(triangles[np.asarray(ids, dtype=np.int64)])
        (on if tag in held else off)[nodes] = True
    touches = np.any((on & off)[np.asarray(part.mesh.cells, dtype=np.int64)], axis=1)
    return np.asarray(touches if np.all(touches) else ~touches, dtype=np.bool_)


def rooms_of(
    step: Path,
    mesh: CanonicalMesh3D,
    *,
    keep: frozenset[str],
    keep_outside: bool,
    may_thin: bool = True,
    max_move_mm: float | None,
) -> tuple[tuple[Room, ...], dict[str, str]]:
    """How far every flat face can go, and why the others cannot."""
    normals = movable_faces(step)
    names, face_of, _, _ = faces_of(mesh)
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    triangles = np.asarray(mesh.surface_triangles, dtype=np.int64)
    areas = face_areas_mm2(mesh)
    may = set(normals) - keep
    out: list[Room] = []
    left_out: dict[str, str] = {}
    for k, name in enumerate(names):
        if name in keep:
            left_out[name] = "it is held, loaded or to be kept"
            continue
        if name not in normals:
            left_out[name] = "it is not flat, or ends in a round or a slope"
            continue
        n = normals[name]
        # Turned so that the face looks along z.
        side = np.eye(3)[int(np.argmin(np.abs(n)))]
        a = np.cross(side, n)
        a /= np.linalg.norm(a)
        turned = nodes @ np.stack([a, np.cross(n, a), n], axis=1)
        rays = cast_rays(turned, triangles, 2, math.sqrt(areas[name] / _RAYS), face_of)
        here = np.flatnonzero(rays.face_out == k)
        if len(here) == 0:
            left_out[name] = "it is too small"
            continue
        behind = float(np.min(rays.high[here] - rays.low[here]))
        after = here[here + 1 < len(rays.cell)] + 1
        again = rays.cell[after] == rays.cell[after - 1]
        ahead = rays.low[after[again]] - rays.high[after[again] - 1]
        # The wall behind the face may get thinner from its other side as well.
        both = (
            0.5 if names[int(np.bincount(rays.face_in[here]).argmax())] in may else 1.0
        )
        inwards, outwards = both * _THINNER * behind, both * _THICKER * behind
        if len(ahead):
            outwards = min(outwards, 0.5 * _THINNER * float(np.min(ahead)))
        if max_move_mm is not None:
            inwards, outwards = min(inwards, max_move_mm), min(outwards, max_move_mm)
        level = float(turned[triangles[face_of == k][0, 0], 2])
        if keep_outside and level >= float(np.max(turned[:, 2])) - 1e-6:
            outwards = 0.0
        if not may_thin:
            inwards = 0.0
        if inwards <= 0.0 and outwards <= 0.0:
            left_out[name] = "it has no room to move as you asked for it"
            continue
        out.append(Room(name, n, float(areas[name]), behind, inwards, outwards))
    out.sort(key=lambda f: -f.area_mm2)
    for face in out[MOST_FACES:]:
        left_out[face.face] = f"only the {MOST_FACES} largest faces are looked at"
    return tuple(out[:MOST_FACES]), left_out


@dataclass(slots=True)
class _Model:
    """What moves do to a version of the part, for others that are not too far from it."""

    at: _Tried
    #: Thickness behind every face of the part as it is.
    behind: FloatArray
    #: Power with which the stress goes by the thickness, and volume for every mm.
    power: FloatArray
    area: FloatArray

    def grown(self, moves: FloatArray) -> FloatArray:
        return np.asarray(np.log1p(moves / self.behind), dtype=np.float64)

    def stress(self, moves: FloatArray) -> float:
        more = self.grown(moves) - self.grown(self.at.moves)
        return self.at.stress * math.exp(float(self.power @ more))

    def learn(self, tried: _Tried) -> float:
        """Makes the powers fit another version. Returns by how much they were off."""
        way = self.grown(tried.moves) - self.grown(self.at.moves)
        off = math.log(tried.stress / self.stress(tried.moves))
        self.power = self.power + off * way / float(way @ way)
        return off

    def lightest(self, stress: float, low: FloatArray, high: FloatArray) -> FloatArray:
        """The moves with the least volume at a stress, or the least stress there is.

        At the lightest version every face that is not at one of its ends gives the same
        relief for the volume that it costs. So there is one price to look for.
        """
        worth = np.maximum(-self.power, 0.0) / np.maximum(self.area, 1e-9)

        def bought(price: float) -> FloatArray:
            moves = np.clip(price * worth - self.behind, low, high)
            return np.asarray(moves, dtype=np.float64)

        cheap, dear = 0.0, 1.0
        while self.stress(bought(dear)) > stress:
            if np.all((bought(dear) >= high) | (worth <= 0.0)):
                return bought(dear)
            dear *= 2.0
        for _ in range(60):
            price = 0.5 * (cheap + dear)
            if self.stress(bought(price)) > stress:
                cheap = price
            else:
                dear = price
        return bought(dear)


def reshape(
    step: Path,
    faces: Sequence[Room],
    *,
    load: Callable[[Path], LoadedPart],
    youngs_modulus_mpa: float,
    poisson_ratio: float,
    may_bear_mpa: float,
    used_now: float | None,
    aims: Sequence[float],
    deadline: float = math.inf,
    clock: Callable[[], float] = time.monotonic,
) -> ReshapePlan:
    """The lightest moves with which the part bears its loads, one version for each aim.

    ``load`` meshes a STEP file and puts the supports and loads of the part on it.
    ``may_bear_mpa``: the stress that the part may have, under load cases that count as they
    say. ``used_now``: the share of it that the part has today, when a check has said so. The
    search then only has to find by how much a move changes the stress.
    """
    if not faces:
        raise NothingToMove("no flat face of this part has room to move")
    with tempfile.TemporaryDirectory(prefix="formamech-reshape-") as folder:
        elastic = (youngs_modulus_mpa, poisson_ratio)
        search = _Search(step, faces, load, Path(folder), elastic, clock)
        start = search.at(np.zeros(len(faces)))
        assert start is not None  # only a version with moved faces can fail to be made
        may = may_bear_mpa if used_now is None else start.stress / used_now
        goals = [may / aim for aim in sorted(aims)]
        return _look_around(search, start, goals, sorted(aims), may, deadline)


def _look_around(
    search: _Search,
    start: _Tried,
    goals: Sequence[float],
    aims: Sequence[float],
    may: float,
    deadline: float,
) -> ReshapePlan:
    faces = search.faces
    low = np.array([-f.inwards_mm for f in faces])
    high = np.array([f.outwards_mm for f in faces])
    behind = np.array([f.behind_mm for f in faces])
    model = _Model(start, behind, np.zeros(len(faces)), np.zeros(len(faces)))

    def out_of_time() -> bool:
        return search.clock() + 1.5 * search.longest > deadline

    reach = _REACH
    for turn in range(_ROUNDS):
        if turn < _PROBED:
            _probe(search, model, low, high, model.at.stress > goals[0], out_of_time)
        if out_of_time():
            break
        here = model.grown(model.at.moves)
        near = behind * np.expm1(here - reach), behind * np.expm1(here + reach)
        wanted = model.lightest(
            goals[0], np.maximum(low, near[0]), np.minimum(high, near[1])
        )
        tried = search.towards(model.at, wanted)
        if tried is None:
            break
        if tried is model.at:
            break
        if abs(model.learn(tried)) > 0.25:
            reach *= 0.5
        model.at = tried
    parts: list[ShapedPart] = []
    for aim, goal in zip(aims, goals, strict=True):
        ask = 0.99 * goal
        for _ in range(_SETTLES):
            if out_of_time():
                break
            tried = search.towards(model.at, model.lightest(ask, low, high))
            if tried is None or 0.95 * goal <= tried.stress <= _ENOUGH * goal:
                break
            if tried is model.at:
                ask *= 0.98  # the moves come in steps, so a small change can get lost
                continue
            model.learn(tried)
            model.at = tried
        best = _best(search, goal, may)
        if best.stress > _ENOUGH * goal and parts:
            break  # the stronger versions are out of reach as well
        parts.append(
            ShapedPart(
                aim=aim,
                moves=tuple(moves_of(faces, best.moves)),
                volume=best.volume / start.volume,
                used=best.stress / may,
            )
        )
    refused = sum(tried is None for tried in search.known.values())
    return ReshapePlan(tuple(parts), start.stress / may, search.solves, refused)


def _best(search: _Search, goal: float, may: float) -> _Tried:
    """The lightest version that was tried and is good enough, else about the strongest.

    One that stays within the stress the part ``may`` have comes before a lighter one that
    does not.
    """
    tried = [t for t in search.known.values() if t is not None]
    least = min(t.stress for t in tried)
    enough = _ENOUGH * goal
    if least > enough:
        enough = min(1.03 * least, may) if least <= may else 1.03 * least
    return min((t for t in tried if t.stress <= enough), key=lambda t: t.volume)


def _probe(
    search: _Search,
    model: _Model,
    low: FloatArray,
    high: FloatArray,
    stronger: bool,
    out_of_time: Callable[[], bool],
) -> None:
    """Moves one face at a time, and writes down what that does."""
    at = model.at
    for k in range(len(low)):
        ends = (high[k], low[k]) if stronger else (low[k], high[k])
        for end in ends:
            by = _PROBE * float(end - at.moves[k])
            if abs(by) < 2.0 * _GRID_MM:
                continue
            if out_of_time():
                return
            moves = at.moves.copy()
            moves[k] += by
            tried = search.at(moves)
            if tried is not None:
                grown = model.grown(tried.moves)[k] - model.grown(at.moves)[k]
                model.power[k] = math.log(tried.stress / at.stress) / grown
                by = float(tried.moves[k] - at.moves[k])
                model.area[k] = (tried.volume - at.volume) / by
                break
        else:
            # It cannot be moved from here in any way that would tell something.
            low[k] = high[k] = at.moves[k]


__all__ = (
    "LoadedPart",
    "NothingToMove",
    "ReshapePlan",
    "Room",
    "ShapedPart",
    "moves_of",
    "reshape",
    "rooms_of",
)
