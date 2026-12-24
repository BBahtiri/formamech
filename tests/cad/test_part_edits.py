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
    CornerRadius,
    FaceMove,
    Pocket,
    cut_pockets,
    movable_faces,
    move_faces,
    round_corners,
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


def _facing(step: Path, *normal: float) -> str:
    """The face that looks in a direction, by its name in the file."""
    (name,) = [n for n, at in movable_faces(step).items() if at @ normal > 0.99]
    return name


def test_flat_faces_can_move_and_round_ones_cannot(plate: Path) -> None:
    flat = movable_faces(plate)
    assert len(flat) == 6
    looks = np.stack(list(flat.values()))
    np.testing.assert_allclose(np.abs(looks).sum(axis=1), 1.0, atol=1e-9)
    np.testing.assert_allclose(looks.sum(axis=0), 0.0, atol=1e-9)
    kinds = {f.name: f.kind for f in import_cad_3d(plate, mesh_size_mm=20.0).faces}
    assert {kinds[name] for name in flat} == {"planar"}


@pytest.mark.parametrize("by", [2.5, -1.5])
def test_a_moved_face_takes_the_holes_with_it(
    plate: Path, tmp_path: Path, by: float
) -> None:
    out = tmp_path / "moved.step"
    before, after = move_faces(plate, out, [FaceMove(_facing(plate, 0, 0, 1), by)])
    assert before == pytest.approx(PLATE, rel=1e-6)
    assert after == pytest.approx(PLATE * (THICKNESS + by) / THICKNESS, rel=1e-6)
    was = import_cad_3d(plate, mesh_size_mm=20.0).faces
    made = import_cad_3d(out, mesh_size_mm=20.0).faces
    assert sorted(f.kind for f in made) == sorted(f.kind for f in was)


def test_faces_move_together(plate: Path, tmp_path: Path) -> None:
    out = tmp_path / "moved.step"
    top, bottom = _facing(plate, 0, 0, 1), _facing(plate, 0, 0, -1)
    end = _facing(plate, 1, 0, 0)
    moves = [FaceMove(top, -1.0), FaceMove(bottom, 2.0), FaceMove(end, 5.0)]
    _, after = move_faces(plate, out, moves)
    area = PLATE / THICKNESS + 5.0 * WIDTH
    assert after == pytest.approx(area * (THICKNESS + 1.0), rel=1e-6)
    # What is written can be moved again.
    assert movable_faces(out).keys() == movable_faces(plate).keys()


def test_a_face_that_ends_in_a_round_stays(tmp_path: Path) -> None:
    from piginot.cad.importing_3d import generate_3d_box_step

    sharp = generate_3d_box_step(tmp_path / "sharp.step", lx=40.0, ly=20.0, lz=10.0)
    top, end = _facing(sharp, 0, 0, 1), _facing(sharp, 1, 0, 0)
    out = tmp_path / "round.step"
    round_corners(sharp, out, [CornerRadius((top, end), 2.0)])
    looks = np.stack(list(movable_faces(out).values()))
    # All but the two faces at the round.
    assert sorted(np.round(n).tolist() for n in looks) == [
        [-1, 0, 0],
        [0, -1, 0],
        [0, 0, -1],
        [0, 1, 0],
    ]


def test_a_move_that_changes_what_the_part_is_is_refused(
    plate: Path, tmp_path: Path
) -> None:
    out = tmp_path / "no.step"
    end, flat = _facing(plate, 1, 0, 0), movable_faces(plate)
    kinds = {f.name: f.kind for f in import_cad_3d(plate, mesh_size_mm=20.0).faces}
    bore = next(n for n, kind in kinds.items() if kind == "cylindrical")
    with pytest.raises(CadEditError, match="has no face face-0044"):
        move_faces(plate, out, [FaceMove("face-0044", 1.0)])
    with pytest.raises(CadEditError, match="is not flat"):
        move_faces(plate, out, [FaceMove(bore, 1.0)])
    # The end of the plate cuts into the bore, which is then open.
    with pytest.raises(CadEditError, match=f"moving {end} by -10 mm"):
        move_faces(plate, out, [FaceMove(end, -10.0)])
    with pytest.raises(CadEditError):
        move_faces(plate, out, [FaceMove(n, -THICKNESS) for n in flat])
    with pytest.raises(ValueError, match="at least one"):
        move_faces(plate, out, [])
    for by in (0.0, math.nan):
        with pytest.raises(ValueError, match="finite distance"):
            FaceMove(end, by)
    assert not out.exists()
