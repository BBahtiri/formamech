"""A crack before the mesh can follow it: where it starts, and while it is small."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from piginot.fem.backend_3d import DirichletBC3D, TractionBC3D
from piginot.geometry.mesh3d import make_brick_tet4_mesh, make_brick_tet10_mesh
from piginot.stateful.crack_first_stages_3d import SmallCrack, WholeStress
from piginot.stateful.crack_mesh_3d import CrackSetup, FlatCrack, fine_where_it_starts
from piginot.stateful.crack_models import BrittleMaterial, CrackModel

ALUMINIUM = BrittleMaterial(70_000.0, 0.33, 10.0, model=CrackModel.AT1)
RADIUS = 2.0
BLOCK = make_brick_tet4_mesh(20.0, 20.0, 40.0, 4, 4, 8)


def _pulled(crack: FlatCrack) -> SmallCrack:
    """A crack in a block under an even pull of 1 MPa."""
    setup = CrackSetup(
        ALUMINIUM.law(2.0),
        [
            DirichletBC3D(axis, (f"{axis}_min",), (axis,), (0.0,))
            for axis in ("x", "y", "z")
        ],
        [TractionBC3D("pull", ("z_max",), (0.0, 0.0, 1.0))],
        (),
        3_000,
    )
    # The stress is the same everywhere, so any mesh has it right.
    return SmallCrack.of(WholeStress.of(BLOCK, setup), crack)


@pytest.mark.parametrize(
    ("center", "share", "raised", "meets_a_face_at"),
    [
        ((10.0, 10.0, 20.0), 1.0, 1.0, 10.0),
        ((20.0, 10.0, 20.0), 0.5, 1.065, 10.0),
        ((20.0, 20.0, 20.0), 0.25, 1.08, 20.0),
    ],
    ids=["inside", "at a face", "at an edge"],
)
def test_a_round_crack_has_the_stress_intensity_of_the_handbook(
    center: tuple[float, float, float],
    share: float,
    raised: float,
    meets_a_face_at: float,
) -> None:
    small = _pulled(FlatCrack(center, (0.0, 0.0, 1.0), RADIUS))
    intensity, area = small.at(RADIUS)
    # Sneddon: K = 2 sigma sqrt(a / pi), with a in metres.
    exact = raised * 2.0 * math.sqrt(RADIUS / math.pi / 1000.0)
    whole = math.pi * RADIUS**2
    assert area == pytest.approx(share * whole, rel=0.02)
    assert small.section_mm2 == pytest.approx(400.0)
    left = 1.0 - share * whole / 400.0
    assert intensity == pytest.approx(exact / left, rel=0.01)
    assert small.whole.area_mm2(small.crack) == pytest.approx(share * whole, rel=0.02)
    round_until = small.stays_small_until(30.0)
    assert 0.8 * meets_a_face_at < round_until < 1.3 * meets_a_face_at
    assert small.stays_small_until(5.0) == pytest.approx(5.0)
    assert small.stays_small_until(1.0) == RADIUS


def _newman_raju(radius: float, thick: float, bends: float) -> float:
    """At the surface, for a half round crack in a plate as wide as it is thick.

    For 1 MPa there, of which the share ``bends`` is bending (NASA TM-85793, 1984).
    """
    deep = radius / thick
    shape = 1.04 + 0.2017 * deep**2 - 0.1061 * deep**4
    width = 1.0 / math.sqrt(math.cos(math.pi * deep * math.sqrt(deep)))
    at_surface = 1.1 + 0.35 * deep**2
    even = 2.0 * math.sqrt(radius / math.pi / 1000.0)
    return even * shape * width * at_surface * (1.0 - bends * 0.45 * deep)


def test_a_larger_crack_leaves_less_of_the_section() -> None:
    small = _pulled(FlatCrack((20.0, 10.0, 20.0), (0.0, 0.0, 1.0), RADIUS))
    for radius in (2.0, 4.0, 6.0, 8.0):
        handbook = _newman_raju(radius, 20.0, 0.0)
        assert small.at(radius)[0] == pytest.approx(handbook, rel=0.08)
    assert replace(small, section_mm2=1.0).at(RADIUS)[0] == math.inf


def test_a_crack_in_a_bent_bar_counts_where_its_front_is_pulled_the_hardest() -> None:
    bar = make_brick_tet4_mesh(40.0, 10.0, 10.0, 8, 2, 2)
    crack = FlatCrack((16.0, 5.0, 10.0), (1.0, 0.0, 0.0), 1.5)
    setup = CrackSetup(
        ALUMINIUM.law(1.5),
        [DirichletBC3D("x_min", ("x_min",), ("x", "y", "z"), (0.0, 0.0, 0.0))],
        # 1 MPa of bending stress at the crack.
        [
            TractionBC3D(
                "push", ("x_max",), (0.0, 0.0, -100.0 / 6.0 * 10.0 / 24.0 / 100)
            )
        ],
        (),
        4_000,
    )
    fine = fine_where_it_starts(bar, setup, crack).mesh
    small = SmallCrack.of(WholeStress.of(fine, setup), crack)
    for radius in (0.5, 1.5, 3.0, 4.5):
        handbook = _newman_raju(radius, 10.0, 1.0)
        assert small.at(radius)[0] == pytest.approx(handbook, rel=0.08)
    # Then its front meets the sides of the bar.
    assert 4.0 < small.stays_small_until(8.0) < 5.5


def test_a_crack_beside_the_part_is_refused() -> None:
    small = _pulled(FlatCrack((10.0, 10.0, 20.0), (0.0, 0.0, 1.0), RADIUS))
    beside = replace(small, crack=replace(small.crack, center_mm=(50.0, 10.0, 20.0)))
    with pytest.raises(ValueError, match="does not cut the part"):
        beside.stays_small_until(5.0)
    assert small.whole.area_mm2(beside.crack) == 0.0


def test_a_bent_bar_is_pulled_the_hardest_at_its_support() -> None:
    bar = make_brick_tet10_mesh(60.0, 10.0, 12.0, 12, 2, 2)
    held = DirichletBC3D("x_min", ("x_min",), ("x", "y", "z"), (0.0, 0.0, 0.0))
    down = TractionBC3D("push", ("x_max",), (0.0, 0.0, -1.0))
    nominal = 6.0 * (10.0 * 12.0) * 60.0 / (10.0 * 12.0**2)
    law = ALUMINIUM.law(2.0)
    free, kept = (
        WholeStress.of(
            fine_where_it_starts(
                bar, setup := CrackSetup(law, [held], [down], faces, 1_500), None
            ).mesh,
            setup,
        )
        for faces in ((), ("x_min",))
    )
    hot = free.most_stressed()
    assert hot.at_mm[0] == 0.0 and hot.at_mm[2] == 12.0
    assert hot.stress_mpa > nominal  # the support does not let it get thinner
    assert free.highest_where_intact_mpa == 0.0
    # A crack across the pull, away from the face that stays whole.
    away = kept.most_stressed()
    assert away.at_mm[0] >= law.length_scale_mm and away.at_mm[2] == 12.0
    assert abs(away.normal[0]) > 0.98
    assert away.stress_mpa == pytest.approx(
        nominal * (1.0 - away.at_mm[0] / 60.0), rel=0.05
    )
    assert away.jump < 0.2
    assert kept.highest_where_intact_mpa == pytest.approx(hot.stress_mpa, rel=0.3)


def test_a_part_that_is_only_pushed_has_no_place_for_a_crack() -> None:
    setup = CrackSetup(
        ALUMINIUM.law(4.0),
        [DirichletBC3D("z", ("z_min",), ("x", "y", "z"), (0.0, 0.0, 0.0))],
        [TractionBC3D("push", ("z_max",), (0.0, 0.0, -1.0))],
        (),
        2_000,
    )
    whole = WholeStress.of(BLOCK, setup)
    still = WholeStress(
        whole.mesh,
        -np.broadcast_to(np.eye(3), whole.stress.shape).copy(),
        whole.of_cells,
        whole.intact,
        whole.find,
    )
    with pytest.raises(ValueError, match="no load on this part opens a crack"):
        still.most_stressed()
