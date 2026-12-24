"""Changes to the CAD file of a part: the result is a STEP file with exact faces.

Each function reads the one solid of a STEP file, changes it in the CAD kernel and writes a
new file. The faces that were not changed stay the exact planes and cylinders they were.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from piginot.cad.importing_3d import _gmsh_module, named_faces, solid_of_step

FloatArray = NDArray[np.float64]

#: Radii of DIN 250 up to 50 mm, so a corner gets one that there is a tool for.
STANDARD_RADII_MM: Final = (
    *(0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.6, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0),
    *(8.0, 10.0, 12.0, 16.0, 20.0, 25.0, 32.0, 40.0, 50.0),
)


class CadEditError(ValueError):
    """A change that the CAD kernel cannot make to this part."""


def standard_radius_mm(at_least: float) -> float:
    """The smallest radius of DIN 250 that is not below a value."""
    if not math.isfinite(at_least) or at_least <= 0.0:
        raise ValueError("a radius must be finite and positive")
    return next((r for r in STANDARD_RADII_MM if r >= at_least - 1e-9), at_least)


@dataclass(frozen=True, slots=True)
class CornerRadius:
    """A radius for the edge between two faces of the part."""

    faces: tuple[str, str]
    radius_mm: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.radius_mm) or self.radius_mm <= 0.0:
            raise ValueError("a corner radius must be finite and positive")
        if self.faces[0] == self.faces[1]:
            raise ValueError("a corner lies between two different faces")


@dataclass(frozen=True, slots=True)
class Pocket:
    """A pocket through a wall: everywhere a cutter gets whose middle stays in a polygon.

    ``path`` holds the corners of that polygon in the plane across the axis, anticlockwise:
    one for a round hole, two for a slot. The coordinates are those of the two axes that
    follow ``axis``, so (y, z) for x, (z, x) for y and (x, y) for z.
    """

    axis: int
    path: FloatArray
    radius_mm: float
    low_mm: float
    high_mm: float

    def __post_init__(self) -> None:
        if self.axis not in (0, 1, 2) or np.ndim(self.path) != 2 or not len(self.path):
            raise ValueError("a pocket needs an axis and at least one point")
        if not self.radius_mm > 0.0 or not self.high_mm > self.low_mm:
            raise ValueError("a pocket needs a radius and a depth")

    def outline(self) -> list[tuple[FloatArray, FloatArray, FloatArray | None]]:
        """Its sides and corners in order: start, end, and the middle if it is an arc."""
        r, n = self.radius_mm, len(self.path)
        ways = np.roll(self.path, -1, axis=0) - self.path if n > 1 else np.eye(1, 2)
        ways = ways / np.linalg.norm(ways, axis=1)[:, None]
        outward = np.stack([ways[:, 1], -ways[:, 0]], axis=1)
        corners: list[list[FloatArray]] = []
        for i, (at, turn) in enumerate(
            zip(self.path, turns_of(self.path), strict=True)
        ):
            before = outward[i - 1]
            if turn <= 1e-9:  # bends inwards: the two sides meet there
                share = (before + outward[i]) / (1.0 + float(before @ outward[i]))
                corners.append([at + r * share])
                continue
            pieces = max(int(math.ceil(turn / (0.6 * math.pi))), 1)
            angles = math.atan2(before[1], before[0]) + turn * np.linspace(
                0.0, 1.0, pieces + 1
            )
            corners.append(
                [at + r * np.array([math.cos(t), math.sin(t)]) for t in angles]
            )
        out: list[tuple[FloatArray, FloatArray, FloatArray | None]] = []
        for i, corner in enumerate(corners):
            out += [(a, b, self.path[i]) for a, b in pairwise(corner)]
            if n > 1:
                out.append((corner[-1], corners[(i + 1) % n][0], None))
        return out

    @property
    def area_mm2(self) -> float:
        """Area across the axis."""
        x, y = self.path[:, 0], self.path[:, 1]
        inner = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
        way = np.roll(self.path, -1, axis=0) - self.path
        around = float(np.sum(np.linalg.norm(way, axis=1)))
        area = inner + self.radius_mm * around + math.pi * self.radius_mm**2
        for turn in turns_of(self.path):
            if turn < 0.0:  # the sides meet before they are that far out
                area -= self.radius_mm**2 * (math.tan(-turn / 2.0) + turn / 2.0)
        return area

    @property
    def volume_mm3(self) -> float:
        return self.area_mm2 * (self.high_mm - self.low_mm)


def turns_of(path: FloatArray) -> FloatArray:
    """By which angle a polygon turns at every corner. Negative where it bends inwards."""
    if len(path) < 3:
        return np.full(len(path), 2.0 * math.pi / max(len(path), 1))
    into = path - np.roll(path, 1, axis=0)
    out = np.roll(path, -1, axis=0) - path
    cross = into[:, 0] * out[:, 1] - into[:, 1] * out[:, 0]
    return np.asarray(np.arctan2(cross, np.sum(into * out, axis=1)), dtype=np.float64)


@contextmanager
def _solid(step: Path) -> Iterator[tuple[Any, int, dict[str, int]]]:
    """The mesher with the solid of a STEP file, its tag, and those of its faces by name."""
    if not step.is_file():
        raise FileNotFoundError(f"STEP file not found: {step.name}")
    gmsh = _gmsh_module()
    gmsh.initialize([], readConfigFiles=False, interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("formamech-part-edit")
        solid, faces = solid_of_step(gmsh, step)
        yield gmsh, solid, {name: tag for tag, name, _, _ in named_faces(gmsh, faces)}
    finally:
        gmsh.finalize()


def _write(
    gmsh: Any, solids: Sequence[tuple[int, int]], out: Path, *, below: float = math.inf
) -> float:
    """Writes the changed solid and returns its volume in mm³, which has to be below one."""
    gmsh.model.occ.synchronize()
    solid = [tag for dim, tag in solids if dim == 3]
    if len(solid) != 1:
        raise CadEditError(
            f"the change cuts the part into {len(solid)} pieces"
            if solid
            else "the change leaves nothing of the part"
        )
    volume = float(gmsh.model.occ.getMass(3, solid[0]))
    if not math.isfinite(volume) or volume <= 0.0:
        raise CadEditError("the changed part has no volume")
    if volume >= below * (1.0 - 1e-9):
        raise CadEditError("the change takes nothing of the part")
    out.parent.mkdir(parents=True, exist_ok=True)
    gmsh.write(str(out))
    return volume


def round_corners(
    step: Path,
    out: Path,
    corners: Sequence[CornerRadius],
    *,
    along: Sequence[FloatArray] | None = None,
) -> tuple[float, float]:
    """Gives edges of the part a radius. Returns the volume before and after, in mm³.

    ``along`` holds points on each corner, ``(n, 3)`` in mm. Two faces can meet at more than
    one edge, and then only the edges that pass one of these points are rounded.
    """
    if not corners:
        raise ValueError("name at least one corner")
    with _solid(step) as (gmsh, solid, faces):
        before = float(gmsh.model.occ.getMass(3, solid))
        edges: dict[int, float] = {}
        for k, corner in enumerate(corners):
            a, b = corner.faces
            for name in (a, b):
                if name not in faces:
                    raise CadEditError(f"the part has no face {name}")
            both = _edges_of(gmsh, faces[a]) & _edges_of(gmsh, faces[b])
            if along is not None:
                both = {e for e in both if _passes(gmsh, e, along[k])}
            if not both:
                raise CadEditError(f"{a} and {b} do not meet at a sharp edge")
            for edge in both:
                edges[edge] = max(corner.radius_mm, edges.get(edge, 0.0))
        order = sorted(edges)
        try:
            made = gmsh.model.occ.fillet([solid], order, [edges[e] for e in order])
        except Exception as exc:  # the CAD kernel says no more than that it failed
            named = ", ".join(
                f"{c.radius_mm:g} mm between {c.faces[0]} and {c.faces[1]}"
                for c in corners
            )
            raise CadEditError(
                f"there is no room for this radius: {named}. Try a smaller one, or "
                "draw it in your CAD tool"
            ) from exc
        return before, _write(gmsh, made, out)


def cut_pockets(
    step: Path, out: Path, pockets: Sequence[Pocket]
) -> tuple[float, float]:
    """Cuts pockets into the part. Returns the volume before and after, in mm³."""
    if not pockets:
        raise ValueError("name at least one pocket")
    with _solid(step) as (gmsh, solid, _):
        occ = gmsh.model.occ
        before = float(occ.getMass(3, solid))
        tools = [_tool(occ, pocket) for pocket in pockets]
        try:
            left, _ = occ.cut([(3, solid)], tools)
        except Exception as exc:  # the CAD kernel says no more than that it failed
            raise CadEditError("the pockets could not be cut into this part") from exc
        return before, _write(gmsh, left, out, below=before)


def _tool(occ: Any, pocket: Pocket) -> tuple[int, int]:
    """The solid that a pocket takes away, a little longer than the wall is thick."""
    beyond = 0.02 * (pocket.high_mm - pocket.low_mm)
    low, high = pocket.low_mm - beyond, pocket.high_mm + beyond

    def point(at: FloatArray) -> int:
        place = np.roll([float(at[0]), float(at[1]), low], pocket.axis - 2)
        return int(occ.addPoint(*(float(c) for c in place)))

    outline = pocket.outline()
    corners = [point(start) for start, _, _ in outline]
    curves = []
    for k, (_, _, middle) in enumerate(outline):
        ends = corners[k], corners[(k + 1) % len(corners)]
        curves.append(
            occ.addLine(*ends)
            if middle is None
            else occ.addCircleArc(ends[0], point(middle), ends[1])
        )
    face = occ.addPlaneSurface([occ.addCurveLoop(curves)])
    way = np.roll([0.0, 0.0, high - low], pocket.axis - 2)
    made = occ.extrude([(2, face)], *(float(c) for c in way))
    return next((dim, tag) for dim, tag in made if dim == 3)


def _edges_of(gmsh: Any, face: int) -> set[int]:
    found = gmsh.model.getBoundary([(2, face)], oriented=False)
    return {abs(int(tag)) for dim, tag in found if dim == 1}


def _passes(gmsh: Any, edge: int, points: FloatArray) -> bool:
    """Whether an edge goes through one of the points."""
    low, high = gmsh.model.getParametrizationBounds(1, edge)
    at = np.linspace(float(low[0]), float(high[0]), 65)
    line = np.asarray(gmsh.model.getValue(1, edge, at.tolist())).reshape(-1, 3)
    length = float(np.sum(np.linalg.norm(np.diff(line, axis=0), axis=1)))
    start, way = line[:-1], np.diff(line, axis=0)
    away = points[:, None] - start[None]
    share = np.sum(away * way, axis=2) / np.maximum(np.sum(way**2, axis=1), 1e-300)
    foot = np.clip(share, 0.0, 1.0)[:, :, None] * way
    return bool(np.min(np.linalg.norm(away - foot, axis=2)) <= 0.01 * length)


__all__ = (
    "STANDARD_RADII_MM",
    "CadEditError",
    "CornerRadius",
    "Pocket",
    "cut_pockets",
    "round_corners",
    "standard_radius_mm",
    "turns_of",
)
