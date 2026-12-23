"""A crack under load cycles: by an S-N curve, by a growth law, and cycle by cycle."""

from __future__ import annotations

import math

import numpy as np
import pytest

from piginot.fem.backend_3d import DirichletBC3D, TractionBC3D
from piginot.geometry.mesh3d import CanonicalMesh3D, make_brick_tet4_mesh
from piginot.geometry.refinement_3d import refine_with_parents
from piginot.stateful.crack_fatigue import FatigueLaw, GrowthLaw
from piginot.stateful.crack_fatigue_path_3d import (
    MESH_COST,
    FatiguePath3D,
    GrowthPath3D,
    crack_front,
    cycle_by_cycle,
)
from piginot.stateful.crack_growth_3d import (
    CrackGrowthConfig,
    CrackingBody3D,
    CrackPath3D,
)
from piginot.stateful.crack_models import CrackLaw, CrackModel

LAW = CrackLaw(30_000.0, 0.2, 0.12, 2.0, CrackModel.AT1)
PLATE = make_brick_tet4_mesh(20.0, 20.0, 2.0, 20, 20, 1)
POINTS = np.asarray(PLATE.nodes)
#: From one side to 8 mm deep, and a second layer of nodes: open between them.
SLIT = np.where((np.abs(POINTS[:, 1] - 10.0) < 0.6) & (POINTS[:, 0] < 8.1), 1.0, 0.0)


def _held(face: str, axes: str = "xyz", y: float = 0.0) -> DirichletBC3D:
    values = tuple(y if axis == "y" else 0.0 for axis in axes)
    return DirichletBC3D(face, (face,), tuple(axes), values)


def _plate(mesh: CanonicalMesh3D = PLATE) -> CrackingBody3D:
    """Pulled apart by 1 MPa at a load factor of 1."""
    return CrackingBody3D(
        mesh,
        LAW,
        dirichlet_bcs=[_held("y_min")],
        traction_bcs=[TractionBC3D("pull", ("y_max",), (0.0, 1.0, 0.0))],
    )


@pytest.fixture(scope="module")
def alone() -> CrackPath3D:
    """The way of the crack in a single load."""
    path = CrackPath3D(_plate(), CrackGrowthConfig(follow_until=0.6), cracked=SLIT)
    while not path.finished and path.advance():
        pass
    assert path.report().converged
    return path


@pytest.fixture(scope="module")
def critical(alone: CrackPath3D) -> float:
    """Load factor that takes the crack on at once."""
    peak = alone.peak
    assert peak is not None
    return peak.load_factor


# -- by a growth law ----------------------------------------------------------------------

#: A thin plate with four elements to the length scale.
THIN, SIDE, SIZE, DEPTH = 0.3, 12.0, 0.3, 4.8
SHEET = make_brick_tet4_mesh(SIDE, SIDE, THIN, 40, 40, 1)
AT = np.asarray(SHEET.nodes)
FINE = CrackLaw(30_000.0, 0.2, 0.12, 1.2, CrackModel.AT1)
CUT = np.where(
    (np.abs(AT[:, 1] - SIDE / 2 - SIZE / 2) < 0.6 * SIZE) & (AT[:, 0] < DEPTH + 0.01),
    1.0,
    0.0,
)


def _sheet() -> CrackingBody3D:
    return CrackingBody3D(
        SHEET,
        FINE,
        dirichlet_bcs=[_held("y_min")],
        traction_bcs=[TractionBC3D("pull", ("y_max",), (0.0, 1.0, 0.0))],
        direct_up_to=70_000,
    )


@pytest.fixture(scope="module")
def grown() -> GrowthPath3D:
    # About 0.4 of what takes the crack on at once.
    path = GrowthPath3D(
        _sheet(),
        GrowthLaw(1.0e-4, 3.0),
        CrackGrowthConfig(follow_until=0.8),
        cracked=CUT,
        load_factor=1.7,
    )
    assert path.forming and path.holds and not path.finished
    while not path.finished and path.advance():
        pass
    return path


def test_the_cycles_are_the_way_over_the_speed(grown: GrowthPath3D) -> None:
    assert grown.report().converged and grown.broken and not grown.holds
    loads = np.asarray([p.load_factor for p in grown.points])
    # The crack is longer each time. In the first of these steps it still takes its shape.
    formed = np.nonzero(np.diff(loads) < 0.0)[0][1:] + 1
    intensity, cycles = grown.stress_intensity(), grown.cycles()
    k_ic = math.sqrt(
        MESH_COST * 0.12 / 1000.0 * 30_000.0 / (1.0 - 0.2**2)
    )  # MPa sqrt(m)
    np.testing.assert_allclose(intensity[formed], k_ic * 1.7 / loads[formed])
    # Growth over the growth in a cycle, with the mean of both ends of a step.
    slow = formed[1:][loads[formed[1:]] > 1.7]
    assert len(slow) >= 2
    ahead = np.diff([p.crack_area_mm2 for p in grown.points])[slow - 1] / THIN
    a_cycle = 2.0e-4 / (intensity[slow] ** -3 + intensity[slow - 1] ** -3)
    counted = cycles[slow[-1]] - cycles[slow[0] - 1]
    assert counted == pytest.approx(np.sum(ahead / a_cycle), rel=0.1)
    # No more cycles once the full load is too much.
    assert np.all(np.diff(cycles) >= 0.0) and cycles[-1] == cycles[-2]


def test_the_cycles_follow_the_law_and_the_crack_does_not(grown: GrowthPath3D) -> None:
    before, law = grown.cycles(), grown.growth
    try:
        grown.growth = GrowthLaw(2.0e-4, 3.0)
        np.testing.assert_allclose(grown.cycles(), 0.5 * before)
        grown.growth, grown.load_ratio = GrowthLaw(1.0e-4, 3.0, walker=1.0), 0.5
        np.testing.assert_allclose(grown.cycles(), 8.0 * before)
        grown.growth = GrowthLaw(1.0e-4, 3.0, threshold=50.0)
        assert math.isinf(grown.cycles()[0])
    finally:
        grown.growth, grown.load_ratio = law, 0.0


def test_a_load_that_is_too_much_takes_no_cycles(critical: float) -> None:
    path = GrowthPath3D(
        _plate(),
        GrowthLaw(1.0e-4, 3.0),
        CrackGrowthConfig(follow_until=0.8),
        cracked=SLIT,
        load_factor=1.5 * critical,
    )
    while not path.finished and path.advance():
        pass
    assert path.broken and not np.any(path.cycles())


def test_only_the_crack_that_is_there_grows(critical: float) -> None:
    path = GrowthPath3D(
        _plate(), GrowthLaw(1.0e-4, 3.0), cracked=SLIT, load_factor=0.5 * critical
    )
    assert path.advance() and path.advance()
    far = np.linalg.norm(POINTS[:, :2] - (18.0, 10.0), axis=1) < 1.5
    assert np.all(path.body.intact[far]) and not np.any(path.damage[far])
    assert not np.any(path.body.intact[SLIT > 0.0])


def _frame() -> CanonicalMesh3D:
    """A block with a slot in its middle that leaves two legs beside it."""
    block = make_brick_tet4_mesh(16.0, 8.0, 2.0, 32, 16, 4)
    cells = np.asarray(block.cells)
    middle = np.asarray(block.nodes)[cells].mean(axis=1)
    slot = (np.abs(middle[:, 0] - 7.0) < 1.0) & (np.abs(middle[:, 1] - 4.0) < 0.5)
    used, cells = np.unique(cells[~slot], return_inverse=True)
    cells = cells.reshape(-1, 4)
    nodes = np.asarray(block.nodes)[used]
    sides = cells[:, [[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]]].reshape(-1, 3)
    _, first, count = np.unique(
        np.sort(sides, axis=1), axis=0, return_index=True, return_counts=True
    )
    outer = sides[first[count == 1]]
    y = nodes[outer][:, :, 1]
    return CanonicalMesh3D(
        nodes=tuple(map(tuple, nodes.tolist())),
        cells=tuple(map(tuple, cells.tolist())),
        cell_type=block.cell_type,
        surface_triangles=tuple(map(tuple, outer.tolist())),
        semantic_face_tags={
            "y_min": tuple(np.nonzero(np.all(y == 0.0, axis=1))[0].tolist()),
            "y_max": tuple(np.nonzero(np.all(y == 8.0, axis=1))[0].tolist()),
        },
    )


def test_a_crack_ends_once_it_is_through_its_leg_and_the_other_one_carries() -> None:
    # Both faces stay flat, so what one leg lets go of does not bend the other one.
    body = CrackingBody3D(
        _frame(), LAW, dirichlet_bcs=[_held("y_min"), _held("y_max", y=1.0e-3)]
    )
    x, y = body.nodes[:, 0], body.nodes[:, 1]
    path = GrowthPath3D(
        body,
        GrowthLaw(1.0e-4, 3.0),
        CrackGrowthConfig(follow_until=0.8),
        cracked=np.where((np.abs(y - 4.25) < 0.3) & (x < 2.1), 1.0, 0.0),
        load_factor=0.1,
    )
    while not path.finished and path.advance():
        pass
    assert path.through and path.finished and not path.broken and path.holds
    # From one side to the slot, and nothing on the other side of that.
    cracked = path.damage >= body.law.open_damage
    assert np.max(x[cracked]) == pytest.approx(6.0, abs=0.6)
    assert path.report().converged


def test_the_front_of_a_slit_is_as_long_as_the_plate_is_thick() -> None:
    path = CrackPath3D(_plate(), cracked=SLIT)
    ahead = np.maximum(1.0 - np.abs(POINTS[:, 0] - 8.0) / 3.0, 0.0)
    front = crack_front(path.body, path.damage, ahead)
    assert front.length_mm == pytest.approx(2.0, rel=0.15)
    assert front.share == pytest.approx(1.0, abs=0.1)
    assert front.moved_mm == front.length_mm * front.share
    # Where one side of it stands still, the other one is most of what moves.
    half = crack_front(path.body, path.damage, ahead * (POINTS[:, 2] > 1.0))
    assert 0.5 < half.share < 0.9
    with pytest.raises(ValueError, match="nothing is open"):
        crack_front(path.body, np.zeros(len(POINTS)), ahead)


@pytest.mark.parametrize(
    ("how", "said"),
    [
        ({"load_factor": 0.0}, "load_factor"),
        ({"cracked": np.zeros(len(POINTS))}, "needs a crack to start from"),
    ],
)
def test_what_a_growth_path_needs(how: dict[str, object], said: str) -> None:
    with pytest.raises(ValueError, match=said):
        GrowthPath3D(
            _plate(),
            GrowthLaw(1.0e-4, 3.0),
            **{"cracked": SLIT, **how},  # type: ignore[arg-type]
        )


# -- by the wear of the toughness ----------------------------------------------------------


def test_an_even_bar_breaks_at_the_cycle_worked_out_by_hand() -> None:
    bar = make_brick_tet4_mesh(20.0, 2.0, 2.0, 40, 2, 2)
    away = np.abs(np.asarray(bar.nodes)[:, 0] - 10.0) > 6.0
    law = CrackLaw(30_000.0, 0.0, 0.12, 4.0, CrackModel.AT1)
    body = CrackingBody3D(
        bar,
        law,
        dirichlet_bcs=[_held(f"{axis}_min", axis) for axis in "xyz"],
        traction_bcs=[TractionBC3D("pull", ("x_max",), (1.0, 0.0, 0.0))],
        intact=away,
    )
    wear = FatigueLaw(exponent=2.0, capacity=100.0, load_ratio=-1.0)
    stress = 0.6 * law.strength_mpa
    path = FatiguePath3D(
        body, wear, CrackGrowthConfig(follow_until=0.8), load_factor=stress
    )
    while not path.finished and path.advance():
        pass
    assert path.report().converged and path.broken
    # Once the damage starts it goes on by itself.
    assert path.cycles == pytest.approx(wear.cycles_of_bar(stress, law), rel=0.001)
    assert path.points[0].cycles == 0.0 and path.points[0].load_factor == stress


def test_steps_of_many_cycles_lead_where_single_ones_do(critical: float) -> None:
    wear = FatigueLaw(exponent=1.0, capacity=4.0, load_ratio=-1.0)
    count = 60
    path = FatiguePath3D(
        _plate(),
        wear,
        CrackGrowthConfig(follow_until=0.8),
        cracked=SLIT,
        load_factor=0.6 * critical,
        max_cycles=count,
    )
    while not path.finished and path.advance():
        pass
    steps = np.asarray([(p.cycles, p.crack_area_mm2) for p in path.points])
    single = cycle_by_cycle(
        _plate(), wear, count, cracked=SLIT, load_factor=0.6 * critical
    )
    known = np.isfinite(single)
    assert single[known][-1] > 1.5
    # The number of cycles to every size that the crack had.
    after = np.arange(1, count + 1)[known]
    in_steps = np.interp(single[known], steps[:, 1], steps[:, 0])
    assert np.max(np.abs(in_steps - after)) < 1.5


def test_the_cycles_end_with_the_one_that_breaks_the_part(critical: float) -> None:
    wear = FatigueLaw(exponent=1.0, capacity=0.02, load_ratio=-1.0)
    areas = cycle_by_cycle(_plate(), wear, 6, cracked=SLIT, load_factor=0.95 * critical)
    assert np.isfinite(areas[0]) or np.isnan(areas).all()
    broken = np.isnan(areas) | (areas > 20.0)
    assert np.any(broken)


def test_a_small_load_never_wears_the_part() -> None:
    wear = FatigueLaw(2.0, 10.0, load_ratio=-1.0, endurance_mpa=5.0)
    path = FatiguePath3D(_plate(), wear, load_factor=1.5)
    assert not path.advance()
    assert path.endless and path.finished
    assert [p.cycles for p in path.points] == [0.0]
    with pytest.raises(ValueError, match="load_factor"):
        FatiguePath3D(_plate(), wear, load_factor=-1.0)


def test_the_wear_moves_to_a_finer_mesh(critical: float) -> None:
    wear = FatigueLaw(exponent=1.0, capacity=60.0, load_ratio=-1.0)
    path = FatiguePath3D(_plate(), wear, cracked=SLIT, load_factor=0.4 * critical)
    for _ in range(2):
        assert path.advance()
    before = path.points[-1]
    finer, parents = refine_with_parents(
        PLATE,
        lambda at: np.where(np.abs(at[:, 1] - 10.0) < 2.0, 0.9, np.inf),
        max_nodes=5_000,
    )
    body = _plate(finer)
    most = path.wear.max()
    path.move_to(body, parents)
    assert len(path.wear) == len(finer.nodes) and path.wear.max() == most
    assert body.toughness_left.min() == pytest.approx(wear.toughness_left(most)[0])
    assert path.advance()
    assert path.points[-1].cycles > before.cycles
