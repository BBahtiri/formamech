"""Which pockets a part gets, and that they are where it needs the least material."""

from __future__ import annotations

import math

import numpy as np
import pytest

pytest.importorskip("gmsh")

from piginot.cad.importing_3d import import_cad_3d  # noqa: E402
from piginot.certify.part_check import face_areas_mm2  # noqa: E402
from piginot.fem.backend_3d import DirichletBC3D, TractionBC3D  # noqa: E402
from piginot.geometry.mesh3d import CanonicalMesh3D  # noqa: E402
from piginot.optimization.lighten_3d import (  # noqa: E402
    LightenPlan,
    NothingToRemove,
    _Design,
    lighten,
)
from piginot.optimization.linear_part_3d import LinearPart  # noqa: E402
from piginot.optimization.pocket_layout_3d import Wall, walls_of  # noqa: E402
from tests.plate_step import (  # noqa: E402
    HOLES,
    LENGTH,
    THICKNESS,
    WIDTH,
    write_plate,
)

RIM, CUTTER = 5.0, 4.0
SCREWS, BORE = ("face-0008", "face-0009"), "face-0007"


@pytest.fixture(scope="module")
def plate(tmp_path_factory: pytest.TempPathFactory) -> CanonicalMesh3D:
    step = write_plate(tmp_path_factory.mktemp("lighten") / "plate.step")
    return import_cad_3d(step, mesh_size_mm=9.0).mesh


def _walls(mesh: CanonicalMesh3D, keep: tuple[str, ...] = ()) -> tuple[Wall, ...]:
    return walls_of(mesh, axes=(0, 1, 2), keep=keep, min_wall_mm=RIM, radius_mm=CUTTER)


def _held_and_loaded(
    mesh: CanonicalMesh3D,
) -> tuple[list[DirichletBC3D], list[TractionBC3D]]:
    pull = -2000.0 / face_areas_mm2(mesh)[BORE]
    return (
        [DirichletBC3D("held", SCREWS, ("x", "y", "z"), (0.0, 0.0, 0.0))],
        [TractionBC3D("load", (BORE,), (0.0, pull, 0.0))],
    )


def _plan(
    mesh: CanonicalMesh3D, reductions: tuple[float, ...], deadline: float = math.inf
) -> LightenPlan:
    held, loads = _held_and_loaded(mesh)
    return lighten(
        mesh,
        _walls(mesh, (*SCREWS, BORE)),
        youngs_modulus_mpa=70_000.0,
        poisson_ratio=0.33,
        dirichlet_bcs=held,
        load_cases=[loads],
        reductions=reductions,
        min_wall_mm=RIM,
        radius_mm=CUTTER,
        element_mm=9.0,
        deadline=deadline,
    )


def test_the_flat_wall_of_a_plate_is_found_with_a_rim_around_its_holes(
    plate: CanonicalMesh3D,
) -> None:
    (wall,) = _walls(plate)
    assert wall.axis == 2
    assert wall.thickness_mm == pytest.approx(THICKNESS)
    volume = LENGTH * WIDTH * THICKNESS - sum(
        math.pi * r**2 * THICKNESS for _, _, r in HOLES
    )
    assert float(np.sum(wall.cell_volume_mm3)) == pytest.approx(volume, rel=5e-3)
    u, v = np.nonzero(wall.free)
    x = wall.origin_mm[0] + u * wall.pitch_mm
    y = wall.origin_mm[1] + v * wall.pitch_mm
    slack = 0.5 * wall.pitch_mm
    assert min(x.min(), y.min(), LENGTH - x.max(), WIDTH - y.max()) >= RIM - slack
    for cx, cy, r in HOLES:
        assert np.min(np.hypot(x - cx, y - cy)) >= r + RIM - slack - 0.3


def test_a_face_that_has_to_stay_and_a_narrow_wall_get_no_pocket(
    plate: CanonicalMesh3D,
) -> None:
    (wall,) = _walls(plate)
    assert _walls(plate, (wall.faces[0],)) == ()
    assert walls_of(plate, axes=(0, 1), keep=(), min_wall_mm=5, radius_mm=4) == ()
    assert walls_of(plate, axes=(2,), keep=(), min_wall_mm=25, radius_mm=4) == ()


def test_the_search_goes_by_the_change_of_stiffness(plate: CanonicalMesh3D) -> None:
    held, loads = _held_and_loaded(plate)
    part = LinearPart(
        plate,
        youngs_modulus_mpa=70_000.0,
        poisson_ratio=0.33,
        dirichlet_bcs=held,
        load_cases=[loads],
    )
    rng = np.random.default_rng(3)
    scale = rng.uniform(0.4, 1.0, len(plate.cells))
    way = rng.uniform(-1.0, 1.0, len(plate.cells))
    _, each = part.compliance(scale)
    more, _ = part.compliance(scale + 1e-3 * way)
    less, _ = part.compliance(scale - 1e-3 * way)
    assert (more - less) / 2e-3 == pytest.approx(-float(each @ way), rel=1e-3)


def test_pockets_take_what_was_asked_and_leave_the_rims(plate: CanonicalMesh3D) -> None:
    plan = _plan(plate, (0.15, 0.3))
    assert plan.not_reached == ()
    for asked, part in zip((0.15, 0.3), plan.parts, strict=True):
        assert part.asked == asked
        assert part.removed == pytest.approx(asked, rel=0.1)
        for pocket in part.pockets:
            edge = np.array([end for _, end, _ in pocket.outline()])
            assert pocket.radius_mm == CUTTER
            assert np.min(edge) >= RIM - 1.0
            assert np.max(edge[:, 0]) <= LENGTH - RIM + 1.0
            assert np.max(edge[:, 1]) <= WIDTH - RIM + 1.0
            for cx, cy, r in HOLES:
                gap = np.min(np.hypot(edge[:, 0] - cx, edge[:, 1] - cy)) - r
                assert gap >= RIM - 1.0
    # What goes first is what carries the least: 30% of the mass is not 10% of the stiffness.
    first, second = plan.parts
    assert 1.0 < first.softer < second.softer < 1.1


def test_a_plate_that_is_bent_keeps_its_edges(plate: CanonicalMesh3D) -> None:
    """In its plane a beam carries by its upper and lower edge, so its middle goes first."""
    (part,) = _plan(plate, (0.15,)).parts
    middle = sum(p.volume_mm3 * float(np.mean(p.path[:, 1])) for p in part.pockets)
    away = sum(
        p.volume_mm3 * float(np.mean(np.abs(p.path[:, 1] - WIDTH / 2)))
        for p in part.pockets
    )
    taken = sum(p.volume_mm3 for p in part.pockets)
    assert middle / taken == pytest.approx(WIDTH / 2, abs=6.0)
    assert away / taken < WIDTH / 4


def test_a_search_without_time_says_what_it_did_not_reach(
    plate: CanonicalMesh3D,
) -> None:
    plan = _plan(plate, (0.1, 0.2), deadline=0.0)
    assert plan.parts == () and plan.not_reached == (0.1, 0.2)
    assert 0.3 < plan.removable < 0.8


def test_walls_without_an_element_in_them_are_refused(plate: CanonicalMesh3D) -> None:
    with pytest.raises(NothingToRemove):
        _Design(plate, (), np.ones(len(plate.cells)), 5.0)
