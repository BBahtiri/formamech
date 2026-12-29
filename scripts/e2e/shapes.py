"""Test specimens built from their published dimensions, as STEP files (gmsh, OpenCASCADE)."""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any


def _step(path: Path, build: Callable[[Any], None]) -> Path:
    import gmsh

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        build(gmsh.model.occ)
        gmsh.model.occ.synchronize()
        gmsh.write(str(path))
    finally:
        gmsh.finalize()
    return path


def bar(path: Path, length: float, width: float, height: float) -> Path:
    """A smooth prismatic test bar along x."""
    return _step(
        path,
        lambda occ: occ.addBox(
            -length / 2, -width / 2, -height / 2, length, width, height
        ),
    )


def double_notched(
    path: Path,
    *,
    radius: float,
    opening_deg: float,
    depth: float = 5.0,
    gross: float = 18.0,
    width: float = 8.0,
    length: float = 60.0,
) -> Path:
    """A flat bar along x with the same V notch with a rounded root on both sides."""

    def build(occ: Any) -> None:
        body = occ.addBox(-length / 2, -width / 2, -gross / 2, length, width, gross)
        half = math.radians(opening_deg / 2.0)
        tools = []
        for side in (1.0, -1.0):
            centre = gross / 2 - depth + radius
            tangent = [
                (s * radius * math.cos(half), centre - radius * math.sin(half))
                for s in (-1, 1)
            ]
            top = gross / 2 + 1.0
            out = (top - tangent[1][1]) * math.tan(half)
            profile = [
                (tangent[0][0] - out, top),
                tangent[0],
                (0.0, centre - radius),
                tangent[1],
                (tangent[1][0] + out, top),
            ]
            points = [occ.addPoint(x, -width, side * z) for x, z in profile]
            middle = occ.addPoint(0.0, -width, side * centre)
            edges = [
                occ.addLine(points[0], points[1]),
                occ.addCircleArc(points[1], middle, points[2]),
                occ.addCircleArc(points[2], middle, points[3]),
                occ.addLine(points[3], points[4]),
                occ.addLine(points[4], points[0]),
            ]
            face = occ.addPlaneSurface([occ.addCurveLoop(edges)])
            swept = occ.extrude([(2, face)], 0.0, 2.0 * width, 0.0)
            tools += [entity for entity in swept if entity[0] == 3]
        occ.cut([(3, body)], tools)

    return _step(path, build)


def lug(
    path: Path, *, hole: float, outer: float, length: float, thickness: float
) -> Path:
    """A round-ended lug along x, its pin hole at the origin, the hole in two halves."""

    def build(occ: Any) -> None:
        body = occ.addBox(-length, -outer, 0.0, length, 2 * outer, thickness)
        end = occ.addCylinder(0.0, 0.0, 0.0, 0.0, 0.0, thickness, outer)
        solid, _ = occ.fuse([(3, body)], [(3, end)])
        # Two half drills, so that the half that the pin presses on is a face of its own.
        halves = []
        for start in (-math.pi / 2, math.pi / 2):
            half = occ.addCylinder(
                0.0, 0.0, -1.0, 0.0, 0.0, thickness + 2.0, hole, angle=math.pi
            )
            occ.rotate([(3, half)], 0, 0, 0, 0, 0, 1, start)
            halves.append((3, half))
        occ.cut(solid, halves)

    return _step(path, build)


def notched_beam(
    path: Path,
    *,
    length: float = 280.0,
    height: float = 70.0,
    width: float = 70.0,
    notch: float = 35.0,
    notch_width: float = 2.0,
    span: float = 250.0,
    pad: float = 10.0,
) -> Path:
    """A three-point bending beam along x with a notch from below; y is up.

    The strips under the two supports and under the load are faces of their own.
    """

    def build(occ: Any) -> None:
        points = [
            (-length / 2, -height / 2),
            (-span / 2 - pad / 2, -height / 2),
            (-span / 2 + pad / 2, -height / 2),
            (-notch_width / 2, -height / 2),
            (0.0, -height / 2 + notch),
            (notch_width / 2, -height / 2),
            (span / 2 - pad / 2, -height / 2),
            (span / 2 + pad / 2, -height / 2),
            (length / 2, -height / 2),
            (length / 2, height / 2),
            (pad / 2, height / 2),
            (-pad / 2, height / 2),
            (-length / 2, height / 2),
        ]
        tags = [occ.addPoint(x, y, 0.0) for x, y in points]
        lines = [
            occ.addLine(tags[i], tags[(i + 1) % len(tags)]) for i in range(len(tags))
        ]
        face = occ.addPlaneSurface([occ.addCurveLoop(lines)])
        occ.extrude([(2, face)], 0.0, 0.0, width)

    return _step(path, build)
