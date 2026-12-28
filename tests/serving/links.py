"""A small family of parts: links with an eye at each end and a waist between them."""

from __future__ import annotations

import functools
import itertools
import math

import numpy as np
from numpy.typing import NDArray

from piginot.cad.skin_3d import Skin3D
from piginot.geometry.filled_cells_3d import CellGrid
from piginot.geometry.mesh3d import CanonicalMesh3D, CellType3D
from piginot.serving.design_judge_3d import (
    BrittleLaw,
    BrokenDesign,
    DesignFamily,
    DesignJudge3D,
    FamilyHole,
    FamilyLoad,
    JudgeBand,
    clear,
    likely_breaks,
    look,
)
from piginot.training.design_judge_3d import (
    DesignLesson,
    JudgeTraining,
    teach_operator,
)

FloatArray = NDArray[np.float64]

HALF, HOLE, APART, THICK = 8.0, 4.0, 48.0, 8.0
FORCE = 10_000.0

FAMILY = DesignFamily(
    name="links",
    grid=CellGrid((-10.0, -10.0, -2.0), (34, 10, 6), 2.0),
    holes=(
        FamilyHole("held", (0.0, 0.0, 1.0), (0.0, 0.0, 0.0), HOLE),
        FamilyHole("pulled", (0.0, 0.0, 1.0), (APART, 0.0, 0.0), HOLE, loaded=True),
    ),
    loads=(FamilyLoad("pull", (FORCE, 0.0, 0.0)), FamilyLoad("push", (-FORCE, 0, 0))),
    law=BrittleLaw(110_000.0, 0.26, 1.9, 250.0),
    ball_mm=2.0,
    intact_within_mm=4.5,
)


def width(x: FloatArray, waist: float, at: float) -> FloatArray:
    """Half the width of a link between its eyes, which is ``waist`` at ``x = at``."""
    return np.asarray(HALF - (HALF - waist) * np.exp(-(((x - at) / 5.0) ** 2)))


def _around_a_square() -> FloatArray:
    """Points around an end, against the clock, from its lower right corner and back."""
    side = np.linspace(-HALF, HALF, 9)
    around = np.concatenate(
        [
            np.column_stack((np.full(8, HALF), side[:-1])),
            np.column_stack((side[:0:-1], np.full(8, HALF))),
            np.column_stack((np.full(8, -HALF), side[:0:-1])),
            np.column_stack((side[:-1], np.full(8, -HALF))),
        ]
    )
    return np.vstack((around, around[:1]))


def link(waist: float = 4.0, at: float = 24.0, *, hole: float = HOLE) -> FloatArray:
    """Triangles (m, 3, 3) around a link, without gaps."""
    side = np.linspace(-HALF, HALF, 9)
    around = _around_a_square()
    angle = np.arctan2(around[:, 1], around[:, 0])
    circle = hole * np.column_stack((np.cos(angle), np.sin(angle)))
    out: list[FloatArray] = []

    def quads(a: FloatArray, b: FloatArray, c: FloatArray, d: FloatArray) -> None:
        out.extend((np.stack((a, b, c), axis=1), np.stack((a, c, d), axis=1)))

    def flat(a: FloatArray, b: FloatArray) -> None:
        """Top and bottom between two rows of points, ``b`` to the right of ``a``."""
        for z, turned in ((THICK, False), (0.0, True)):
            p, q = (np.column_stack((r, np.full(len(r), z))) for r in (a, b))
            corners = (p[:-1], q[:-1], q[1:], p[1:])
            quads(*(corners[::-1] if turned else corners))

    def upright(a: FloatArray) -> None:
        """A wall over a row of points, facing to its right."""
        low, top = (np.column_stack((a, np.full(len(a), z))) for z in (0.0, THICK))
        quads(low[:-1], low[1:], top[1:], top[:-1])

    for middle, open_side in ((0.0, slice(0, 9)), (APART, slice(16, 25))):
        move = np.array((middle, 0.0))
        flat(circle + move, around + move)
        upright((circle + move)[::-1])
        for k in range(4):
            row = slice(8 * k, 8 * k + 9)
            if row != open_side:
                upright((around + move)[row])
    x = np.linspace(HALF, APART - HALF, 17)
    y = width(x, waist, at)
    y[0] = y[-1] = HALF
    rows = [
        np.column_stack((np.full(9, u), v / HALF * side))
        for u, v in zip(x, y, strict=True)
    ]
    for a, b in itertools.pairwise(rows):
        flat(a, b)
    upright(np.stack([r[0] for r in rows]))
    upright(np.stack([r[-1] for r in rows])[::-1])
    return np.concatenate(out)


def link_skin(waist: float = 4.0, at: float = 24.0, *, hole: float = HOLE) -> Skin3D:
    return Skin3D.of(link(waist, at, hole=hole))


def nominal_stress(places: FloatArray, waist: float, at: float) -> FloatArray:
    """Force over section, between the eyes (MPa)."""
    x = np.clip(places[:, 0], HALF, APART - HALF)
    return np.asarray(FORCE / (2.0 * width(x, waist, at) * THICK))


def volume(waist: float, at: float) -> float:
    x = np.linspace(HALF, APART - HALF, 17)
    y = width(x, waist, at)
    y[0] = y[-1] = HALF
    angle = np.arctan2(*np.meshgrid(np.linspace(-1, 1, 9)[:-1], 1.0))
    hole = (
        4.0
        * 0.5
        * HOLE**2
        * float(np.sum(np.sin(np.diff(np.append(angle, math.pi / 4)))))
    )
    return THICK * (
        2.0 * (4.0 * HALF**2 - hole) + float(np.sum((y[1:] + y[:-1]) * np.diff(x)))
    )


@functools.cache
def taught_links() -> tuple[DesignJudge3D, tuple[DesignLesson, ...]]:
    """A judge that has learned 48 links from their nominal stress, and its lessons."""
    order = np.random.default_rng(7)
    lessons, broken = [], []
    for i in range(80):
        waist, at = order.uniform(2.0, 5.5), order.uniform(16.0, 32.0)
        design = FAMILY.read(link_skin(waist, at))
        stress = nominal_stress(FAMILY.grid.middles(design.cells), waist, at)
        stress /= FAMILY.law.tensile_strength_mpa
        lessons.append(
            DesignLesson(f"link{i}", design, np.stack((stress, -stress)).astype("f4"))
        )
        broken.append(BrokenDesign(f"link{i}", 1.0 / stress.max(), (at, 0.0, 4.0)))
    taught = teach_operator(
        FAMILY,
        lessons[:48],
        lessons[48:],
        JudgeTraining(passes=12, channels=(8, 8, 8), rate=1.0e-2),
    )
    values, _ = look(taught.network, [x.design for x in lessons[48:]])
    held = [
        (v[0][clear(FAMILY, x.design)].max(), likely_breaks(FAMILY, x.design, v[0]))
        for v, x in zip(values, lessons[48:], strict=True)
    ]
    band = JudgeBand.of(broken[48:], [h for h, _ in held], [p for _, p in held])
    about = {"lessons": 48, "source": "nominal stress of links"}
    return DesignJudge3D(FAMILY, taught.network, taught.shapes, band, about), tuple(
        lessons
    )


def link_mesh(waist: float = 4.0, at: float = 24.0, layers: int = 4) -> CanonicalMesh3D:
    """The same link, filled with tetrahedra. Its holes are the faces of the family."""
    side = np.linspace(-HALF, HALF, 9)
    around = _around_a_square()[:-1]
    angle = np.arctan2(around[:, 1], around[:, 0])
    circle = HOLE * np.column_stack((np.cos(angle), np.sin(angle)))
    flat: list[FloatArray] = []  # the corners (4, 2) of quads, against the clock
    for middle in (0.0, APART):
        rings = [circle + t * (around - circle) for t in (0.0, 0.4, 1.0)]
        for a, b in itertools.pairwise(rings):
            quads = (a, b, np.roll(b, -1, axis=0), np.roll(a, -1, axis=0))
            flat.extend(np.stack(quads, axis=1) + (middle, 0.0))
    x = np.linspace(HALF, APART - HALF, 17)
    y = width(x, waist, at)
    y[0] = y[-1] = HALF
    rows = [
        np.column_stack((np.full(9, u), v / HALF * side))
        for u, v in zip(x, y, strict=True)
    ]
    for a, b in itertools.pairwise(rows):
        flat.extend(np.stack((a[:-1], b[:-1], b[1:], a[1:]), axis=1))
    points, number = np.unique(
        np.round(np.concatenate(flat), 9), axis=0, return_inverse=True
    )
    quads = number.reshape(-1, 4)
    many = len(points)
    nodes = np.vstack(
        [
            np.column_stack((points, np.full(many, THICK * k / layers)))
            for k in range(layers + 1)
        ]
    )
    cells = []
    for k in range(layers):
        for quad in quads:
            # Cut each quad at its lowest number, and each prism by its numbers.
            q = np.roll(quad, -int(np.argmin(quad)))
            for triangle in ((q[0], q[1], q[2]), (q[0], q[2], q[3])):
                a, b, c = sorted(int(v) + k * many for v in triangle)
                a1, b1, c1 = a + many, b + many, c + many
                cells += [(a, b, c, c1), (a, b, b1, c1), (a, a1, b1, c1)]
    tets = np.array(cells)
    p = nodes[tets]
    turned = np.linalg.det(p[:, 1:] - p[:, :1]) < 0.0
    tets[turned] = tets[turned][:, [0, 2, 1, 3]]
    sides = tets[:, [[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]]].reshape(-1, 3)
    _, first, count = np.unique(
        np.sort(sides, axis=1), axis=0, return_index=True, return_counts=True
    )
    skin = sides[np.sort(first[count == 1])]
    tags = {h.name: h.wall(Skin3D(nodes, skin)).tolist() for h in FAMILY.holes}
    named = set(itertools.chain(*tags.values()))
    tags["rest"] = [i for i in range(len(skin)) if i not in named]
    return CanonicalMesh3D(
        nodes=tuple(map(tuple, nodes.tolist())),
        cells=tuple(map(tuple, tets.tolist())),
        cell_type=CellType3D.TET4,
        surface_triangles=tuple(map(tuple, skin.tolist())),
        semantic_face_tags={k: tuple(v) for k, v in tags.items()},
        metadata={"kind": "link"},
    )
