"""How far the flat faces of a part go, against what a beam in bending asks for."""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

pytest.importorskip("gmsh")

from piginot.cad.importing_3d import generate_3d_box_step, import_cad_3d  # noqa: E402
from piginot.cad.part_edits import FaceMove, movable_faces  # noqa: E402
from piginot.certify.candidate_ranking import setup_from_roles  # noqa: E402
from piginot.certify.same_place import faces_at_same_place  # noqa: E402
from piginot.optimization.reshape_3d import (  # noqa: E402
    MOST_FACES,
    LoadedPart,
    NothingToMove,
    ReshapePlan,
    _best,
    reshape,
    rooms_of,
)
from tests.plate_step import write_plate  # noqa: E402

LENGTH, WIDTH, HEIGHT = 60.0, 12.0, 10.0


class Beam:
    """Held at one end and bent down by a force at the other."""

    def __init__(self, folder: Path) -> None:
        self.step = folder / "beam.step"
        generate_3d_box_step(self.step, lx=LENGTH, ly=WIDTH, lz=HEIGHT)
        self.mesh = import_cad_3d(self.step, mesh_size_mm=5.0).mesh
        self.face = {
            tuple(np.round(n).astype(int).tolist()): name
            for name, n in movable_faces(self.step).items()
        }
        self.held, self.end = self.face[(-1, 0, 0)], self.face[(1, 0, 0)]
        self.keep = frozenset({self.held, self.end})

    def load(self, step: Path) -> LoadedPart:
        mesh = import_cad_3d(step, mesh_size_mm=5.0).mesh
        there = faces_at_same_place(self.mesh, [self.held, self.end], mesh)
        setup = setup_from_roles(
            mesh,
            [
                {"face_tag": there[self.held][0], "role": "clamped"},
                {
                    "face_tag": there[self.end][0],
                    "role": "loaded",
                    "force_n": [0.0, 0.0, -100.0],
                },
            ],
        )
        return LoadedPart(mesh, setup.dirichlet_bcs, [(1.0, setup.traction_bcs)])

    def rooms(self, **more: Any) -> Any:
        wanted = {"keep": self.keep, "keep_outside": False, "max_move_mm": None, **more}
        return rooms_of(self.step, self.mesh, **wanted)

    def plan(self, used_now: float | None, *aims: float, **more: Any) -> ReshapePlan:
        rooms, _ = self.rooms()
        given: dict[str, Any] = {
            "load": self.load,
            "youngs_modulus_mpa": 70_000.0,
            "poisson_ratio": 0.3,
            "may_bear_mpa": 100.0,
            **more,
        }
        return reshape(self.step, rooms, used_now=used_now, aims=aims, **given)

    def size(self, moves: tuple[FaceMove, ...]) -> tuple[float, float]:
        by = {m.face: m.by_mm for m in moves}
        wide = WIDTH + sum(by.get(self.face[(0, s, 0)], 0.0) for s in (-1, 1))
        return wide, HEIGHT + sum(by.get(self.face[(0, 0, s)], 0.0) for s in (-1, 1))


@pytest.fixture(scope="module")
def beam(tmp_path_factory: pytest.TempPathFactory) -> Beam:
    return Beam(tmp_path_factory.mktemp("beam"))


def test_every_face_gets_the_room_that_its_wall_has(beam: Beam) -> None:
    rooms, left_out = beam.rooms()
    assert set(left_out) == beam.keep
    assert {r.face for r in rooms} == set(beam.face.values()) - beam.keep
    for room in rooms:
        across = WIDTH if abs(room.normal[1]) > 0.5 else HEIGHT
        # Both sides of the wall may move, so each has half of the room.
        assert room.behind_mm == pytest.approx(across)
        assert room.inwards_mm == pytest.approx(0.225 * across)
        assert room.outwards_mm == pytest.approx(0.45 * across)
    assert [r.area_mm2 for r in rooms] == sorted(r.area_mm2 for r in rooms)[::-1]


def test_what_the_person_says_takes_room_away(beam: Beam) -> None:
    top = beam.face[(0, 0, 1)]
    alone, left_out = beam.rooms(keep=beam.keep | {beam.face[(0, 0, -1)]})
    assert next(r for r in alone if r.face == top).inwards_mm == pytest.approx(4.5)
    assert left_out[beam.face[(0, 0, -1)]] == "it is held, loaded or to be kept"
    assert {r.inwards_mm for r in beam.rooms(may_thin=False)[0]} == {0.0}
    assert {r.outwards_mm for r in beam.rooms(keep_outside=True)[0]} == {0.0}
    short = beam.rooms(max_move_mm=1.0)[0]
    assert {(r.inwards_mm, r.outwards_mm) for r in short} == {(1.0, 1.0)}
    none, why = beam.rooms(keep_outside=True, may_thin=False)
    assert none == () and why[top] == "it has no room to move as you asked for it"


def test_a_wall_stays_whole_around_a_hole_and_only_the_largest_faces_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    step = write_plate(tmp_path / "plate.step")
    mesh = import_cad_3d(step, mesh_size_mm=12.0).mesh
    ask: dict[str, Any] = {
        "keep": frozenset(),
        "keep_outside": False,
        "max_move_mm": None,
    }
    rooms, left_out = rooms_of(step, mesh, **ask)
    assert len(rooms) == 6 <= MOST_FACES
    assert set(left_out.values()) == {"it is not flat, or ends in a round or a slope"}
    end = next(r for r in rooms if r.normal[0] > 0.5)
    assert end.behind_mm == pytest.approx(7.0, abs=0.3)  # to the bore
    monkeypatch.setattr("piginot.optimization.reshape_3d.MOST_FACES", 2)
    largest, left_out = rooms_of(step, mesh, **ask)
    assert {abs(r.normal[2]) for r in largest} == {1.0}
    assert left_out[end.face] == "only the 2 largest faces are looked at"


@pytest.mark.parametrize("used", [1.0, 1.5])
def test_a_bent_beam_gets_narrow_and_high(beam: Beam, used: float) -> None:
    # The stress goes with 1 / (width height^2), so the width goes to its least and the
    # height makes up for it.
    plan = beam.plan(used, 1.0)
    (part,) = plan.parts
    wide, high = beam.size(part.moves)
    assert wide == pytest.approx(0.55 * WIDTH, abs=0.11)
    assert high == pytest.approx(HEIGHT * math.sqrt(used * WIDTH / wide), rel=0.06)
    assert part.volume == pytest.approx(wide * high / (WIDTH * HEIGHT), rel=1e-3)
    assert 0.93 <= part.used <= 1.01
    assert plan.used_now == pytest.approx(used) and plan.solves <= 20


def test_each_aim_gets_a_version_until_the_faces_have_no_more_room(beam: Beam) -> None:
    plan = beam.plan(1.0, 1.0, 1.5, 9.0)
    assert [p.aim for p in plan.parts] == [1.0, 1.5]
    light, strong = plan.parts
    assert light.volume < strong.volume and strong.used * 1.5 <= 1.01
    # Nothing is good enough, so the strongest one is told, and what it reaches.
    plan = beam.plan(20.0, 1.0)
    (most,) = plan.parts
    wide, high = beam.size(most.moves)
    assert most.used > 2.0
    # The support grows with the beam, and past twice its size it is no longer the same.
    assert plan.refused > 0 and 1.7 < wide * high / (WIDTH * HEIGHT) <= 2.0


@pytest.mark.parametrize(
    ("goal", "picked"),
    [
        (100.0, 99.0),  # good enough, and the lightest of those
        (90.0, 97.0),  # out of reach: about the strongest
    ],
)
def test_the_version_is_the_lightest_that_is_good_enough(
    goal: float, picked: float
) -> None:
    search = _tried({97.0: 12.0, 96.0: 13.0, 99.0: 11.0, 104.0: 10.0})
    assert _best(search, goal, may=105.0).stress == picked


def test_a_version_within_the_limit_comes_before_a_lighter_one_that_is_not() -> None:
    search = _tried({192.1: 69.0, 194.3: 68.2, 202.1: 65.3})
    assert _best(search, 184.3, may=193.5).stress == 192.1
    # With nothing within the limit, a little more stress is fine for less weight.
    assert _best(search, 180.0, may=190.0).stress == 194.3


def _tried(volume_by_stress: dict[float, float]) -> Any:
    versions = [
        SimpleNamespace(stress=stress, volume=volume)
        for stress, volume in volume_by_stress.items()
    ]
    # One that could not be made is kept as None.
    return SimpleNamespace(known=dict(enumerate([*versions, None])))


def test_without_a_check_the_stress_of_the_search_counts(beam: Beam) -> None:
    plan = beam.plan(None, 1.0, deadline=0.0, clock=lambda: 0.0)
    bending = 6.0 * 100.0 * LENGTH / (WIDTH * HEIGHT**2)
    # The support holds the beam across as well, which adds to it.
    assert bending < 100.0 * plan.used_now < 1.6 * bending


def test_the_search_ends_in_time_with_what_it_has(beam: Beam) -> None:
    now = [0.0]

    def slow(step: Path) -> LoadedPart:
        now[0] += 10.0
        return beam.load(step)

    clock: Callable[[], float] = lambda: now[0]  # noqa: E731
    plan = beam.plan(1.0, 1.0, load=slow, deadline=45.0, clock=clock)
    assert plan.solves <= 4 and now[0] <= 45.0
    assert plan.parts[0].used <= 1.01


def test_a_version_on_which_the_support_is_gone_is_left_out(beam: Beam) -> None:
    def picky(step: Path) -> LoadedPart:
        part = beam.load(step)
        if np.ptp([n[2] for n in part.mesh.nodes]) > 1.05 * HEIGHT:
            raise ValueError("a support is gone")
        return part

    plan = beam.plan(1.5, 1.0, load=picky)
    assert plan.refused > 0
    assert beam.size(plan.parts[0].moves)[1] <= 1.05 * HEIGHT
    with pytest.raises(NothingToMove, match="no flat face"):
        reshape(
            beam.step,
            (),
            load=beam.load,
            youngs_modulus_mpa=1.0,
            poisson_ratio=0.3,
            may_bear_mpa=1.0,
            used_now=None,
            aims=(1.0,),
        )
