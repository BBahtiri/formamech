"""Where a crack needs small elements, how long its length scale is, and whose node is whose."""

from __future__ import annotations

import math

import numpy as np
import pytest

from piginot.certify.part_check import neo_hookean_material_spec
from piginot.fem.backend_3d import DirichletBC3D, TractionBC3D, face_node_indices_3d
from piginot.geometry.mesh3d import (
    CanonicalMesh3D,
    CellType3D,
    make_brick_tet4_mesh,
    make_brick_tet10_mesh,
)
from piginot.geometry.refinement_3d import longest_edges, refine_tetrahedra
from piginot.stateful.crack_mesh_3d import (
    CrackSetup,
    FlatCrack,
    OwnNumbers,
    choose_length,
    corner_mesh,
    cross_section_mm2,
    fine_along_the_crack,
    fine_where_it_starts,
    opening_density,
    section_to_break_mm2,
    stands_on_two,
    whole_part,
)
from piginot.stateful.crack_models import BrittleMaterial, CrackLaw, CrackModel
from piginot.stateful.crack_rubber import CrackedRubber
from piginot.stateful.part_tearing_3d import TearSetup

BAR = make_brick_tet4_mesh(60.0, 12.0, 8.0, 15, 3, 2)
CLAMPED = DirichletBC3D("held", ("x_min",), ("x", "y", "z"), (0.0, 0.0, 0.0))
SIDEWAYS = TractionBC3D("push", ("x_max",), (0.0, 0.0, -1.0))
CONCRETE = BrittleMaterial(30_000.0, 0.2, 0.12, 3.0)


def _arrays(mesh: CanonicalMesh3D) -> tuple[np.ndarray, np.ndarray]:
    return np.asarray(mesh.nodes, dtype=np.float64), np.asarray(mesh.cells)


def _setup(
    mesh: CanonicalMesh3D, length: float, max_nodes: int, intact: tuple[str, ...] = ()
) -> CrackSetup:
    return CrackSetup(CONCRETE.law(length), [CLAMPED], [SIDEWAYS], intact, max_nodes)


def test_flat_cuts_have_their_exact_area() -> None:
    nodes, cells = _arrays(BAR)
    middle = np.asarray((31.0, 6.0, 4.0))
    area, crossed = cross_section_mm2(nodes, cells, middle, np.asarray((1.0, 0.0, 0.0)))
    assert area == pytest.approx(12.0 * 8.0, rel=1.0e-9)
    assert 0 < crossed.sum() < len(cells)
    slanted = np.asarray((1.0, 1.0, 0.0)) / math.sqrt(2.0)
    area, _ = cross_section_mm2(nodes, cells, middle, slanted)
    assert area == pytest.approx(math.sqrt(2.0) * 12.0 * 8.0, rel=1.0e-3)
    far = np.asarray((-50.0, 0.0, 0.0))
    area, crossed = cross_section_mm2(nodes, cells, far, np.asarray((1.0, 0.0, 0.0)))
    assert area == 0.0 and not crossed.any()


def test_the_section_to_break_parts_loads_from_supports() -> None:
    nodes, cells = _arrays(BAR)
    held = np.asarray(face_node_indices_3d(BAR, ("x_min",)))
    loaded = np.asarray(face_node_indices_3d(BAR, ("x_max",)))
    near_a_corner = np.asarray((30.0, 1.0, 1.0))
    # A cut across the corner of the bar would be smaller, but the bar would hold.
    area = section_to_break_mm2(nodes, cells, near_a_corner, held, loaded)
    assert area == pytest.approx(12.0 * 8.0, rel=1.0e-6)


def test_a_load_on_the_cut_does_not_hide_the_section_of_a_beam_on_two_supports() -> (
    None
):
    """Three-point bending: the load sits on the very section that breaks."""
    nodes, cells = _arrays(BAR)
    x, y = nodes[:, 0], nodes[:, 1]
    held = np.nonzero((y == 0.0) & ((x <= 4.0) | (x >= 56.0)))[0]
    pressed = np.nonzero((y == 12.0) & (np.abs(x - 30.0) <= 4.0))[0]
    middle = np.asarray((30.0, 1.0, 4.0))
    area = section_to_break_mm2(nodes, cells, middle, held, pressed)
    assert area == pytest.approx(12.0 * 8.0, rel=1.0e-6)
    # With the load beside the cut, the same section parts the two supports.
    beside = np.nonzero((y == 12.0) & (np.abs(x - 44.0) <= 4.0))[0]
    area = section_to_break_mm2(nodes, cells, middle, held, beside)
    assert area == pytest.approx(12.0 * 8.0, rel=1.0e-6)


def test_cutting_one_support_of_four_loose_does_not_break_a_part() -> None:
    nodes, cells = _arrays(BAR)
    x, y = nodes[:, 0], nodes[:, 1]
    on = [(x <= 4.0), (abs(x - 20.0) <= 2.0), (abs(x - 40.0) <= 2.0), (x >= 56.0)]
    held = np.nonzero((y == 0.0) & np.any(on, axis=0))[0]
    pressed = np.nonzero((y == 12.0) & (np.abs(x - 30.0) <= 4.0))[0]
    near_the_first = np.asarray((8.0, 1.0, 4.0))
    area = section_to_break_mm2(nodes, cells, near_the_first, held, pressed)
    assert area > 2.0 * 12.0 * 8.0


def test_the_length_scale_is_small_beside_the_section_or_what_the_mesh_allows() -> None:
    roomy = choose_length(CONCRETE, 100.0**2, 1_000_000)
    assert roomy.length_scale_mm == pytest.approx(100.0 / 8.0)
    assert roomy.material is CONCRETE and not roomy.warnings
    # Four times the nodes for half the length: the crack is a surface.
    coarse = choose_length(CONCRETE, 100.0**2, 4_000)
    finer = choose_length(CONCRETE, 100.0**2, 16_000)
    assert coarse.length_scale_mm == pytest.approx(2.0 * finer.length_scale_mm)
    tiny = choose_length(CONCRETE, 100.0**2, 1_000)
    assert "Allow more nodes" in tiny.warnings[0]


def test_a_crack_that_is_wide_for_its_section_is_warned_about() -> None:
    beam = choose_length(CONCRETE, 35.0 * 70.0, 12_000, on_two=True)
    assert "can come out too high" in beam.warnings[0]
    assert not choose_length(CONCRETE, 35.0 * 70.0, 40_000, on_two=True).warnings
    # Held in one place, the same length is within bounds.
    assert not choose_length(CONCRETE, 35.0 * 70.0, 12_000).warnings


def test_a_part_stands_on_two_supports_when_it_is_held_in_two_places() -> None:
    held = DirichletBC3D("held", ("x_min", "x_max"), ("x", "y", "z"), (0.0, 0.0, 0.0))
    assert stands_on_two(BAR, [held])
    assert not stands_on_two(BAR, [CLAMPED])
    # Faces that meet are one place.
    corner = DirichletBC3D("held", ("x_min", "y_min"), ("x",), (0.0,))
    assert not stands_on_two(BAR, [corner])


def test_a_very_brittle_material_is_followed_with_less_strength_and_says_so() -> None:
    glass = BrittleMaterial(70_000.0, 0.22, 0.01, 60.0)
    chosen = choose_length(glass, 30.0**2, 10_000)
    assert chosen.material.tensile_strength_mpa is not None
    assert chosen.material.tensile_strength_mpa < 60.0
    chosen.material.law(chosen.length_scale_mm)  # is one that the law takes
    assert "so brittle" in chosen.warnings[0]
    # With a crack that is there, the toughness decides and nothing is lost.
    assert not choose_length(glass, 30.0**2, 100_000, crack_depth_mm=20.0).warnings
    small = choose_length(glass, 30.0**2, 10_000, crack_depth_mm=0.5)
    assert "small beside" in small.warnings[0]


def test_a_brittle_model_has_the_length_that_gives_its_strength() -> None:
    material = BrittleMaterial(30_000.0, 0.2, 0.12, 3.0, model=CrackModel.AT2)
    chosen = choose_length(material, 300.0**2, 1_000_000)
    assert chosen.length_scale_mm == pytest.approx(material.fitting_length_mm)
    assert "cohesive model" in choose_length(material, 50.0**2, 1_000_000).warnings[0]


def test_a_given_crack_is_cut_into_the_mesh() -> None:
    nodes, cells = _arrays(BAR)
    crack = FlatCrack((31.0, 0.0, 4.0), (2.0, 0.0, 0.0), 5.0)
    height, beyond = crack.distances(np.asarray([(32.0, 0.0, 4.0), (31.0, 7.0, 4.0)]))
    np.testing.assert_allclose(height, [1.0, 0.0])
    np.testing.assert_allclose(beyond, [-5.0, 2.0])
    marked = nodes[crack.cracked(nodes, cells, 1.0) == 1.0]
    assert len(marked) and np.all(np.abs(marked[:, 0] - 31.0) <= 4.0)
    assert not np.any(
        FlatCrack((99.0, 0.0, 0.0), (1.0, 0.0, 0.0), 5.0).cracked(nodes, cells, 1.0)
    )
    with pytest.raises(ValueError, match="radius"):
        FlatCrack((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.0)
    with pytest.raises(ValueError, match="normal"):
        FlatCrack((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 1.0)


def test_the_broken_nodes_end_before_the_crack_as_the_damage_fades_ahead_of_them() -> (
    None
):
    nodes, cells = _arrays(make_brick_tet4_mesh(4.0, 20.0, 1.0, 5, 40, 1))
    # The edge of a large disc is a straight cut, 6 mm deep.
    cut = FlatCrack((2.1, -194.0, 0.5), (1.0, 0.0, 0.0), 200.0)

    def deepest(tip_ahead: float) -> float:
        broken = cut.cracked(nodes, cells, 1.0, tip_ahead) == 1.0
        return float(np.max(nodes[broken, 1]))

    assert deepest(0.0) == pytest.approx(6.0, abs=0.5)
    assert deepest(1.0) == pytest.approx(5.0, abs=0.5)
    # A part of the cut that is there always stays.
    assert deepest(50.0) == pytest.approx(1.2, abs=0.5)


def test_a_crack_is_as_deep_as_it_reaches_into_the_part() -> None:
    nodes, cells = _arrays(BAR)
    x = (1.0, 0.0, 0.0)
    # In the part, at its side, the edge of a large disc, and beside the part.
    for center, radius, depth in (
        ((31.0, 6.0, 4.0), 2.0, 2.0),
        ((31.0, 0.0, 4.0), 3.0, 3.0),
        ((31.0, -195.0, 4.0), 200.0, 5.0),
        ((31.0, -20.0, 4.0), 10.0, 0.0),
        ((99.0, 6.0, 4.0), 10.0, 0.0),
    ):
        crack = FlatCrack(center, x, radius)
        assert crack.depth_mm(nodes, cells) == pytest.approx(depth, abs=0.01)


def test_the_mesh_is_fine_along_a_cut_and_left_as_it_is_elsewhere() -> None:
    own = make_brick_tet10_mesh(30.0, 16.0, 2.0, 6, 3, 1)
    cut = FlatCrack((15.0, -195.0, 1.0), (1.0, 0.0, 0.0), 200.0)
    law = CrackLaw(3.0, 0.45, 4.0, 1.5, CrackModel.AT1)
    rubber = CrackedRubber(neo_hookean_material_spec(3.0, 0.45))
    setup = TearSetup(law, (), (), (), 5_000, rubber)
    start = fine_along_the_crack(own, setup, cut, tip_ahead=2.0)
    centers, longest = longest_edges(start.mesh)
    height, beyond = cut.distances(centers)
    # From where the broken nodes end to well ahead of the cut.
    front = (np.abs(height) < 1.0) & (beyond > -3.0) & (beyond < 1.0)
    assert np.any(front) and np.all(longest[front] <= 1.05 * setup.longest_edge_mm)
    far = np.abs(height) > 12.0
    assert np.any(far) and np.max(longest[far]) > 5.0
    assert start.mesh.cell_type is CellType3D.TET4


@pytest.mark.parametrize("quadratic", [False, True])
def test_a_field_comes_back_to_the_nodes_of_the_part(quadratic: bool) -> None:
    make = make_brick_tet10_mesh if quadratic else make_brick_tet4_mesh
    own = make(30.0, 12.0, 8.0, 5, 2, 2)
    fine = refine_tetrahedra(
        own, lambda at: np.maximum(1.5, np.abs(at[:, 0] - 10.0)), max_nodes=50_000
    )
    linear, number = corner_mesh(fine)
    assert len(number) == len(fine.nodes)
    numbers = OwnNumbers(own, number, linear)
    at = np.asarray(linear.nodes)

    def field(points: np.ndarray) -> np.ndarray:
        return points @ np.asarray((1.0, -2.0, 0.5)) + 3.0

    values = numbers.of(field(at))
    nodes = np.asarray(numbers.mesh.nodes)
    np.testing.assert_allclose(nodes[: len(own.nodes)], np.asarray(own.nodes))
    np.testing.assert_allclose(values, field(nodes), atol=1.0e-12)
    corners = nodes[np.asarray(numbers.mesh.cells)]
    volume = np.linalg.det(corners[:, 1:] - corners[:, :1]).sum() / 6.0
    assert volume == pytest.approx(30.0 * 12.0 * 8.0)


@pytest.mark.parametrize("quadratic", [False, True])
def test_the_mesh_gets_fine_where_the_bar_is_bent_most(quadratic: bool) -> None:
    make = make_brick_tet10_mesh if quadratic else make_brick_tet4_mesh
    mesh = make(60.0, 12.0, 8.0, 6, 2, 1)
    setup = _setup(mesh, 4.0, 20_000)
    start = fine_where_it_starts(mesh, setup, None)
    assert len(start.mesh.nodes) < 20_000
    # Linear elements bend too little, so all of the bar is made finer than it came.
    assert 0.9 < start.elastic_share < 1.0
    body = setup.body(start.mesh)
    density = opening_density(body, whole_part(body)[0])
    hottest = body.nodes[np.argmax(density)]
    assert hottest[0] < 4.0
    centers, longest = longest_edges(start.mesh)
    near = np.linalg.norm(centers - hottest, axis=1) < setup.law.length_scale_mm
    assert np.max(longest[near]) <= 1.05 * setup.longest_edge_mm
    assert np.max(longest[centers[:, 0] > 30.0]) > 1.5 * setup.longest_edge_mm


def test_the_mesh_stays_coarse_at_a_face_that_stays_intact() -> None:
    mesh = make_brick_tet4_mesh(60.0, 12.0, 8.0, 12, 2, 2)
    setup = _setup(mesh, 4.0, 6_000, ("x_min",))
    body = setup.body(mesh)
    at_root = np.asarray(mesh.nodes)[:, 0] <= 4.0
    np.testing.assert_array_equal(body.intact, at_root)


def test_a_part_that_can_move_freely_is_refused() -> None:
    loose = DirichletBC3D("held", ("x_min",), ("x",), (0.0,))
    setup = CrackSetup(CONCRETE.law(4.0), [loose], [SIDEWAYS], (), 6_000)
    with pytest.raises(ValueError, match="supports hold it"):
        fine_where_it_starts(BAR, setup, None)
