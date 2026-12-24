"""Pockets that a cutter makes, and what they take from the CAD file."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("gmsh")

from piginot.cad.importing_3d import import_cad_3d  # noqa: E402
from piginot.cad.part_edits import (  # noqa: E402
    CadEditError,
    Pocket,
    cut_pockets,
    standard_radius_mm,
)
from tests.plate_step import (  # noqa: E402
    HOLES,
    LENGTH,
    THICKNESS,
    WIDTH,
    write_plate,
)

PLATE = LENGTH * WIDTH * THICKNESS - sum(
    math.pi * r**2 * THICKNESS for _, _, r in HOLES
)


@pytest.fixture(scope="module")
def plate(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return write_plate(tmp_path_factory.mktemp("cad") / "plate.step")


def _through(*path: tuple[float, float], radius_mm: float = 4.0) -> Pocket:
    return Pocket(2, np.array(path), radius_mm, 0.0, THICKNESS)


def test_the_area_of_a_pocket_is_that_of_the_way_of_the_cutter() -> None:
    hole, disc = _through((50.0, 30.0)), math.pi * 4.0**2
    assert hole.area_mm2 == pytest.approx(disc)
    slot = _through((40.0, 30.0), (60.0, 30.0))
    assert slot.area_mm2 == pytest.approx(disc + 20.0 * 8.0)
    # Straight sides around it, and a quarter of a disc at every corner.
    room = _through((40.0, 20.0), (60.0, 20.0), (60.0, 40.0), (40.0, 40.0))
    assert room.area_mm2 == pytest.approx(disc + 20.0**2 + 4 * 20.0 * 4.0)
    assert len([side for side in room.outline() if side[2] is None]) == 4


@pytest.mark.parametrize(
    "path",
    [
        [(50.0, 30.0)],
        [(40.0, 30.0), (60.0, 24.0)],
        # Around a corner: one side bends inwards.
        [(35, 15), (80, 15), (80, 26), (48, 26), (48, 44), (35, 44)],
    ],
)
def test_the_cad_file_loses_what_the_pocket_says(
    plate: Path, tmp_path: Path, path: list[tuple[float, float]]
) -> None:
    pocket = _through(*path)
    out = tmp_path / "lighter.step"
    before, after = cut_pockets(plate, out, [pocket])
    assert before == pytest.approx(PLATE, rel=1e-6)
    assert before - after == pytest.approx(pocket.volume_mm3, rel=1e-6)
    # The new faces are planes and cylinders of the radius of the cutter.
    made = import_cad_3d(out, mesh_size_mm=20.0)
    assert {f.kind for f in made.faces} == {"planar", "cylindrical"}


@pytest.mark.parametrize("axis", [0, 1])
def test_a_pocket_can_go_along_any_axis(plate: Path, tmp_path: Path, axis: int) -> None:
    # Through the edge of the plate: (y, z) for x, (z, x) for y.
    middle = (30.0, 4.0) if axis == 0 else (4.0, 60.0)
    long = LENGTH if axis == 0 else WIDTH
    pocket = Pocket(axis, np.array([middle]), 2.0, 0.0, long)
    before, after = cut_pockets(plate, tmp_path / "bored.step", [pocket])
    met = 16.0 if axis == 0 else 0.0  # the bore is in its way along x
    assert before - after == pytest.approx(math.pi * 4.0 * (long - met), rel=1e-2)


def test_a_part_stays_in_one_piece_and_gets_lighter(
    plate: Path, tmp_path: Path
) -> None:
    out = tmp_path / "no.step"
    with pytest.raises(CadEditError, match="2 pieces"):
        cut_pockets(plate, out, [_through((60.0, -5.0), (60.0, 65.0))])
    with pytest.raises(CadEditError, match="nothing"):
        cut_pockets(plate, out, [_through((60.0, 100.0))])
    with pytest.raises(ValueError, match="at least one"):
        cut_pockets(plate, out, [])
    assert not out.exists()


def test_a_cutter_radius_is_one_of_din_250() -> None:
    assert [standard_radius_mm(r) for r in (0.05, 2.5, 3.1, 70.0)] == [0.2, 2.5, 4, 70]
    with pytest.raises(ValueError):
        standard_radius_mm(0.0)
    with pytest.raises(ValueError):
        Pocket(3, np.zeros((1, 2)), 1.0, 0.0, 1.0)
    with pytest.raises(ValueError):
        Pocket(2, np.zeros((1, 2)), 1.0, 1.0, 1.0)
