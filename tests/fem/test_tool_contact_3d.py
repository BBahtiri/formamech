"""A rigid tool against a part: where it touches, what it does, and Hertz."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pytest

from piginot.certify.part_check import neo_hookean_material_spec
from piginot.fem.backend_3d import DirichletBC3D
from piginot.fem.tool_contact_3d import RigidTool3D, ToolContact3D, ToolShape
from piginot.geometry.assembly_3d import merge_3d_parts
from piginot.geometry.mesh3d import (
    CanonicalMesh3D,
    make_brick_tet4_mesh,
    make_brick_tet10_mesh,
)
from piginot.stateful.constitutive import StatelessHyperelasticModel
from piginot.stateful.load_history_3d import LoadHistory3D
from piginot.stateful.pressing_3d import expected_contact, refined_for_tool
from tests.geometry.shapes_3d import moved

DOWN = (0.0, 0.0, -1.0)
E_MPA, NU = 1000.0, 0.3
E_STAR = E_MPA / (1.0 - NU**2)


def _free(mesh: CanonicalMesh3D) -> list[str]:
    return [t for t in mesh.semantic_face_tags if t != "z_min"]


def _tool(shape: ToolShape, aim: Sequence[float], **more: float) -> RigidTool3D:
    return RigidTool3D(shape, (aim[0], aim[1], aim[2]), DOWN, **more)  # type: ignore[arg-type]


@pytest.mark.parametrize("shape", list(ToolShape))
def test_travel_counts_from_the_first_touch(shape: ToolShape) -> None:
    mesh = make_brick_tet10_mesh(20.0, 20.0, 10.0, 4, 4, 2)
    tool = _tool(shape, (10.0, 10.0, 10.0), radius_mm=4.0)
    contact = ToolContact3D(mesh, tool, _free(mesh), stiffness_mpa=E_MPA)
    rest = np.zeros(3 * len(mesh.nodes))
    before = contact.forces(rest, -0.01)
    assert before.press_force_n == 0.0
    assert contact.touching_area_mm2(before) == 0.0
    pressed = contact.forces(rest, 0.3)
    assert pressed.press_force_n > 0.0
    # Pushed along the travel, and not sideways: the tool stands on the middle.
    np.testing.assert_allclose(
        pressed.total_force_n / pressed.press_force_n, DOWN, atol=0.02
    )


def test_small_ball_touches_between_the_nodes_of_large_elements() -> None:
    mesh = make_brick_tet10_mesh(20.0, 20.0, 10.0, 2, 2, 1)
    tool = _tool(ToolShape.BALL, (8.1, 6.3, 10.0), radius_mm=0.4)
    contact = ToolContact3D(mesh, tool, _free(mesh), stiffness_mpa=E_MPA)
    np.testing.assert_allclose(contact.start_mm, (8.1, 6.3, 10.4), atol=1.0e-4)
    assert not contact.on_edge


def test_ball_that_comes_past_a_nearer_side_still_finds_the_face() -> None:
    # A wall beside the way of the ball, whose own top may not be touched.
    wall = moved(
        make_brick_tet10_mesh(4.0, 20.0, 30.0, 1, 2, 3),
        lambda p: p - np.array([5.0, 0.0, 0.0]),
    )
    spec = neo_hookean_material_spec(E_MPA, NU)
    mesh = merge_3d_parts(
        [
            ("plate", make_brick_tet10_mesh(20.0, 20.0, 5.0, 2, 2, 1), spec),
            ("wall", wall, spec),
        ]
    ).mesh
    free = [
        t for t in mesh.semantic_face_tags if t not in ("plate:z_min", "wall:z_max")
    ]
    tool = _tool(ToolShape.BALL, (8.0, 9.0, 5.0), radius_mm=2.0)
    contact = ToolContact3D(mesh, tool, free, stiffness_mpa=E_MPA)
    np.testing.assert_allclose(contact.start_mm, (8.0, 9.0, 7.0), atol=1.0e-4)


def test_leaning_ball_is_next_to_the_face_and_not_ahead_of_itself() -> None:
    mesh = make_brick_tet10_mesh(20.0, 20.0, 10.0, 2, 2, 1)
    tool = RigidTool3D(
        ToolShape.BALL, (9.0, 10.0, 10.0), (1.0, 0.0, -1.0), radius_mm=2.0
    )
    contact = ToolContact3D(mesh, tool, _free(mesh), stiffness_mpa=E_MPA)
    assert not contact.on_edge
    # Its centre is on the line through the aim, 2 mm above the face.
    np.testing.assert_allclose(contact.start_mm, (7.0, 10.0, 12.0), atol=1.0e-4)
    beside = contact.beside_contact_mm(np.array([[7.0, 10.0, 10.0]]), 0.1, 0.4)
    assert beside[0] == 0.0


def test_ball_on_an_edge_has_no_contact_by_formula() -> None:
    mesh = make_brick_tet10_mesh(20.0, 20.0, 10.0, 4, 4, 2)
    # Aimed 2.4 mm beside the part, so it leans 37 degrees over the edge.
    tool = _tool(ToolShape.BALL, (22.4, 9.0, 10.0), radius_mm=4.0)
    contact = ToolContact3D(mesh, tool, _free(mesh), stiffness_mpa=E_MPA)
    assert contact.on_edge
    assert contact.start_mm[2] == pytest.approx(10.0 + 3.2, abs=1.0e-4)
    expected = expected_contact(contact, E_MPA, force_n=100.0)
    assert expected.pressure_mpa is None
    # Small elements go to the edge it touches.
    beside = contact.beside_contact_mm(
        np.array([[20.0, 9.0, 10.0], [14.0, 9.0, 10.0]]), 0.1, 0.4
    )
    assert beside[0] == 0.0 and beside[1] > 2.0


@pytest.mark.parametrize("shape", list(ToolShape))
def test_force_and_stiffness_are_the_slopes_of_the_energy(shape: ToolShape) -> None:
    mesh = make_brick_tet10_mesh(20.0, 20.0, 10.0, 3, 3, 1)
    tool = _tool(shape, (9.0, 11.0, 10.0), radius_mm=6.0)
    contact = ToolContact3D(mesh, tool, _free(mesh), stiffness_mpa=E_MPA)
    rng = np.random.default_rng(3)
    u = 1.0e-3 * rng.standard_normal(3 * len(mesh.nodes))
    way = rng.standard_normal(u.size)
    here = contact.forces(u, 0.4)
    h = 1.0e-6
    plus, minus = contact.forces(u + h * way, 0.4), contact.forces(u - h * way, 0.4)
    slope = (plus.energy_n_mm - minus.energy_n_mm) / (2.0 * h)
    assert slope == pytest.approx(-float(here.force @ way), rel=1.0e-5)
    np.testing.assert_allclose(
        (plus.force - minus.force) / (2.0 * h),
        -(here.stiffness @ way),
        atol=2.0e-3 * float(np.max(np.abs(here.stiffness @ way))),
    )


@pytest.mark.parametrize("depth_mm", [0.05, 0.1, 0.2])
def test_ball_on_a_block_agrees_with_hertz(depth_mm: float) -> None:
    """Within 5% of the closed form, on a part's ordinary mesh refined under the ball."""
    radius = 20.0
    coarse = make_brick_tet10_mesh(60.0, 60.0, 60.0, 6, 6, 6)
    tool = _tool(ToolShape.BALL, (29.3, 31.1, 60.0), radius_mm=radius)
    probe = ToolContact3D(coarse, tool, _free(coarse), stiffness_mpa=E_MPA)
    mesh = refined_for_tool(
        coarse, probe, expected_contact(probe, E_MPA, depth_mm=depth_mm)
    )
    contact = ToolContact3D(mesh, tool, _free(mesh), stiffness_mpa=E_MPA)
    history = LoadHistory3D(
        mesh,
        StatelessHyperelasticModel(neo_hookean_material_spec(E_MPA, NU)),
        dirichlet_bcs=(DirichletBC3D("c", ("z_min",), ("x", "y", "z"), (0.0,) * 3),),
        tool=contact,
    )
    assert history.advance(1.0, 0.0, depth_mm)
    point = history.points[-1]
    hertz = 4.0 / 3.0 * E_STAR * math.sqrt(radius) * depth_mm**1.5
    assert point.tool_force_n == pytest.approx(hertz, rel=0.05)
    assert point.contact_area_mm2 == pytest.approx(
        math.pi * radius * depth_mm, rel=0.15
    )
    assert history.elements_across_contact > 3.0


def test_flat_punch_agrees_with_the_closed_form() -> None:
    """Force of a rigid flat punch on a half space: 2 a E* times the depth."""
    coarse = make_brick_tet10_mesh(60.0, 60.0, 60.0, 5, 5, 5)
    tool = _tool(
        ToolShape.ROUND_PUNCH, (30.0, 30.0, 60.0), radius_mm=5.0, edge_radius_mm=0.1
    )
    probe = ToolContact3D(coarse, tool, _free(coarse), stiffness_mpa=E_MPA)
    mesh = refined_for_tool(
        coarse, probe, expected_contact(probe, E_MPA, depth_mm=0.05), size_mm=1.5
    )
    history = LoadHistory3D(
        mesh,
        StatelessHyperelasticModel(neo_hookean_material_spec(E_MPA, NU)),
        dirichlet_bcs=(DirichletBC3D("c", ("z_min",), ("x", "y", "z"), (0.0,) * 3),),
        tool=ToolContact3D(mesh, tool, _free(mesh), stiffness_mpa=E_MPA),
    )
    assert history.advance(1.0, 0.0, 0.05)
    # The block is no half space: its base, 12 radii below, makes it a little stiffer.
    closed_form = 2.0 * 5.0 * E_STAR * 0.05
    assert history.tool_force_n == pytest.approx(closed_form, rel=0.08)


def test_distance_from_the_contact_of_a_curved_tool() -> None:
    mesh = make_brick_tet4_mesh(20.0, 20.0, 10.0, 2, 2, 1)
    points = np.array([[10.0, 10.0, 10.0], [13.0, 10.0, 10.0], [10.0, 10.0, 6.0]])
    ball = ToolContact3D(
        mesh, _tool(ToolShape.BALL, (10.0, 10.0, 10.0)), _free(mesh), stiffness_mpa=1.0
    )
    np.testing.assert_allclose(
        ball.beside_contact_mm(points, 0.1, 1.0), [0.0, 2.0, 3.0], atol=1.0e-5
    )
    # The roller lies along x, so a point farther along it is still under it.
    roller = ToolContact3D(
        mesh,
        _tool(ToolShape.ROLLER, (10.0, 10.0, 10.0)),
        _free(mesh),
        stiffness_mpa=1.0,
    )
    assert roller.length_along_axis_mm == pytest.approx(20.0)
    np.testing.assert_allclose(
        roller.beside_contact_mm(points, 0.1, 1.0), [0.0, 0.0, 3.0], atol=0.01
    )


def test_width_of_a_contact_in_elements() -> None:
    mesh = make_brick_tet4_mesh(20.0, 20.0, 10.0, 10, 10, 2)
    contact = ToolContact3D(
        mesh,
        _tool(ToolShape.BLOCK, (10.0, 10.0, 10.0), size_mm=(16.0, 8.0)),  # type: ignore[arg-type]
        _free(mesh),
        stiffness_mpa=E_MPA,
    )
    rest = np.zeros(3 * len(mesh.nodes))
    assert contact.elements_across(contact.forces(rest, -1.0)) == 0.0
    # 8 mm of it, on elements of 2 mm.
    assert contact.elements_across(contact.forces(rest, 0.1)) == pytest.approx(
        4.0, abs=0.8
    )


@pytest.mark.parametrize(
    ("more", "message"),
    [
        ({"radius_mm": 0.0}, "radius_mm"),
        ({"direction": (0.0, 0.0, 0.0)}, "direction"),
        ({"shape": ToolShape.ROUND_PUNCH, "edge_radius_mm": 9.0}, "edge_radius_mm"),
        ({"shape": ToolShape.BLOCK, "edge_radius_mm": 6.0}, "edge_radius_mm"),
        ({"size_mm": (0.0, 1.0)}, "size_mm"),
        ({"aim_mm": (math.nan, 0.0, 0.0)}, "aim_mm"),
    ],
)
def test_tools_that_make_no_sense_are_refused(
    more: dict[str, object], message: str
) -> None:
    given: dict[str, object] = {
        "shape": ToolShape.BALL,
        "aim_mm": (0.0, 0.0, 0.0),
        "direction": DOWN,
        **more,
    }
    with pytest.raises(ValueError, match=message):
        RigidTool3D(**given)  # type: ignore[arg-type]


def test_roller_axis_must_lie_across_its_travel() -> None:
    mesh = make_brick_tet4_mesh(20.0, 20.0, 10.0)
    tool = RigidTool3D(
        ToolShape.ROLLER, (10.0, 10.0, 10.0), DOWN, along=(0.0, 0.0, 1.0)
    )
    with pytest.raises(ValueError, match="axis"):
        ToolContact3D(mesh, tool, _free(mesh), stiffness_mpa=1.0)


def test_tool_that_misses_the_part_is_refused() -> None:
    mesh = make_brick_tet4_mesh(20.0, 20.0, 10.0)
    tool = _tool(ToolShape.BALL, (200.0, 10.0, 10.0), radius_mm=2.0)
    with pytest.raises(ValueError, match="part"):
        ToolContact3D(mesh, tool, _free(mesh), stiffness_mpa=1.0)
