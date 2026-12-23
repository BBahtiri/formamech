"""The questions asked of a part, below the agent tools: contact estimates and refusals."""

from __future__ import annotations

import math

import pytest

from piginot.certify.part_check import neo_hookean_material_spec
from piginot.fem.backend_3d import DirichletBC3D, TractionBC3D
from piginot.fem.tool_contact_3d import RigidTool3D, ToolContact3D, ToolShape
from piginot.geometry.mesh3d import make_brick_tet10_mesh
from piginot.stateful.constitutive import StatelessHyperelasticModel
from piginot.stateful.j2_advanced import FiniteStrainJ2Config
from piginot.stateful.load_history_3d import LoadHistoryConfig
from piginot.stateful.part_histories_3d import (
    cycle_rubber,
    hit,
    load_past_yield,
)
from piginot.stateful.pressing_3d import (
    expected_contact,
    press_tool,
    refined_for_tool,
)
from piginot.stateful.rubber import SofteningRubber

MESH = make_brick_tet10_mesh(40.0, 20.0, 10.0, 4, 2, 1)
BASE = DirichletBC3D("base", ("z_min",), ("x", "y", "z"), (0.0, 0.0, 0.0))
FREE = [t for t in MESH.semantic_face_tags if t != "z_min"]
SOFT = neo_hookean_material_spec(100.0, 0.3)
PUSH = TractionBC3D("push", ("z_max",), (0.0, 0.0, -0.5))
STEEL = FiniteStrainJ2Config(
    youngs_modulus_mpa=210_000.0, poisson_ratio=0.3, yield_stress_mpa=355.0
)


def _contact(shape: ToolShape) -> ToolContact3D:
    tool = RigidTool3D(shape, (20.0, 10.0, 10.0), (0.0, 0.0, -1.0), radius_mm=5.0)
    return ToolContact3D(MESH, tool, FREE, stiffness_mpa=210_000.0)


def test_estimate_of_a_ball_is_hertz_and_then_the_hardness() -> None:
    ball = _contact(ToolShape.BALL)
    elastic = expected_contact(ball, 210_000.0, force_n=100.0)
    # Hertz: a^3 = 3 F R / (4 E), depth a^2 / R.
    half = (0.75 * 100.0 * 5.0 / 210_000.0) ** (1.0 / 3.0)
    assert elastic.half_width_mm == pytest.approx(half)
    assert elastic.depth_mm == pytest.approx(half**2 / 5.0)
    assert elastic.pressure_mpa == pytest.approx(100.0 / (math.pi * half**2))
    # Steel can not hold that pressure: it flows until it is three times the yield stress.
    flowing = expected_contact(ball, 210_000.0, force_n=3000.0, yield_stress_mpa=355.0)
    assert flowing.pressure_mpa == pytest.approx(3.0 * 355.0)
    assert flowing.depth_mm > expected_contact(ball, 210_000.0, force_n=3000.0).depth_mm
    at_depth = expected_contact(ball, 210_000.0, depth_mm=0.05)
    assert at_depth.half_width_mm == pytest.approx(0.5)
    assert at_depth.pressure_mpa is None


def test_estimate_of_a_roller_counts_its_length() -> None:
    roller = _contact(ToolShape.ROLLER)  # along x: 40 mm
    line = expected_contact(roller, 210_000.0, force_n=4000.0)
    half = math.sqrt(4.0 * 100.0 * 5.0 / (math.pi * 210_000.0))
    assert line.half_width_mm == pytest.approx(half)
    assert line.pressure_mpa == pytest.approx(100.0 / (2.0 * half))
    again = expected_contact(roller, 210_000.0, depth_mm=line.depth_mm)
    assert again.half_width_mm == pytest.approx(half)


@pytest.mark.parametrize(
    ("shape", "end_mm2"),
    [
        (ToolShape.ROUND_PUNCH, math.pi * 25.0),
        (ToolShape.BLOCK, 100.0),
        (ToolShape.PLATE, None),
    ],
)
def test_estimate_of_a_flat_tool(shape: ToolShape, end_mm2: float | None) -> None:
    made = expected_contact(_contact(shape), 210_000.0, force_n=1000.0)
    assert made.depth_mm > 0.0
    if end_mm2 is None:
        assert made.pressure_mpa is None
    else:
        assert made.pressure_mpa == pytest.approx(1000.0 / end_mm2)


def test_estimate_needs_a_force_or_a_depth() -> None:
    with pytest.raises(ValueError, match="depth_mm"):
        expected_contact(_contact(ToolShape.BALL), 1.0)


def test_mesh_is_only_refined_for_a_contact_smaller_than_the_part() -> None:
    plate = _contact(ToolShape.PLATE)
    assert (
        refined_for_tool(MESH, plate, expected_contact(plate, 1.0, depth_mm=0.1))
        is MESH
    )
    ball = _contact(ToolShape.BALL)
    fine = refined_for_tool(MESH, ball, expected_contact(ball, 1.0, depth_mm=0.2))
    assert len(fine.nodes) > 2 * len(MESH.nodes)
    # Too few nodes allowed: the elements get larger, and the limit holds.
    few = refined_for_tool(
        MESH, ball, expected_contact(ball, 1.0, depth_mm=1.0e-3), max_nodes=1_500
    )
    assert len(MESH.nodes) < len(few.nodes) <= 1_500
    with pytest.raises(ValueError, match="size_mm"):
        refined_for_tool(
            MESH, ball, expected_contact(ball, 1.0, depth_mm=0.2), size_mm=0.0
        )


@pytest.mark.parametrize("shape", [ToolShape.PLATE, ToolShape.BALL])
def test_tool_stops_at_the_force_asked_for(shape: ToolShape) -> None:
    done = press_tool(
        MESH,
        StatelessHyperelasticModel(SOFT),
        _contact(shape).tool,
        dirichlet_bcs=(BASE,),
        contact_faces=FREE,
        stiffness_mpa=100.0,
        force_n=200.0,
        load_steps=3,
        lift_off=False,
    )
    assert done.converged
    assert done.findings["tool_force_n"] == pytest.approx(200.0, rel=0.011)
    assert done.findings["dent_mm"] is None
    # Steps that fell short were kept, those that went too far were not.
    forces = [p.tool_force_n for p in done.result.points]
    assert forces == sorted(forces)


def test_questions_that_make_no_sense_are_refused() -> None:
    law = StatelessHyperelasticModel(SOFT)
    tool = _contact(ToolShape.BALL).tool

    def press(**more: float) -> None:
        press_tool(
            MESH,
            law,
            tool,
            dirichlet_bcs=(BASE,),
            contact_faces=FREE,
            stiffness_mpa=100.0,
            **more,  # type: ignore[arg-type]
        )

    with pytest.raises(ValueError, match="either"):
        press()
    with pytest.raises(ValueError, match="either"):
        press(depth_mm=1.0, force_n=1.0)
    with pytest.raises(ValueError, match="positive"):
        press(depth_mm=-1.0)
    held = {"dirichlet_bcs": (BASE,), "traction_bcs": (PUSH,)}
    with pytest.raises(ValueError, match="load_factor"):
        load_past_yield(MESH, STEEL, load_factor=0.0, **held)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cycles"):
        cycle_rubber(MESH, SofteningRubber(SOFT), cycles=0, **held)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cycle_time_s"):
        cycle_rubber(MESH, SofteningRubber(SOFT), cycle_time_s=0.0, **held)  # type: ignore[arg-type]
    blow = {**held, "density_t_per_mm3": 1.0e-9}
    with pytest.raises(ValueError, match="first_frequency_hz"):
        hit(MESH, SOFT, first_frequency_hz=0.0, **blow)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="damping_ratio"):
        hit(MESH, SOFT, first_frequency_hz=1.0, damping_ratio=1.0, **blow)  # type: ignore[arg-type]


def test_a_tool_pushes_a_strip_that_bends_far() -> None:
    # Free at one end, the strip gives way by a hundred times the depth of the contact.
    held = DirichletBC3D("wall", ("x_min",), ("x", "y", "z"), (0.0, 0.0, 0.0))
    strip = make_brick_tet10_mesh(60.0, 20.0, 8.0, 8, 3, 1)
    done = press_tool(
        strip,
        StatelessHyperelasticModel(neo_hookean_material_spec(3.0, 0.45)),
        RigidTool3D(ToolShape.BALL, (30.0, 10.0, 8.0), (0.0, 0.0, -1.0), radius_mm=5.0),
        dirichlet_bcs=(held,),
        contact_faces=[t for t in strip.semantic_face_tags if t != "x_min"],
        stiffness_mpa=3.0,
        force_n=3.6,
        load_steps=5,
        lift_off=False,
    )
    assert done.converged
    assert done.findings["tool_force_n"] == pytest.approx(3.6, rel=0.011)
    # Bending alone, for small movements: F a^3 / (3 E I). It gets stiffer from there.
    small = 3.6 * 30.0**3 / (3.0 * 3.0 * 20.0 * 8.0**3 / 12.0)
    assert 0.8 * small < done.findings["tool_travel_mm"] < 1.3 * small
    report = done.result.convergence
    assert sum(r.cutbacks for r in report.increments) == 0
    assert report.total_iterations < 80
    shares = [r.load_factor for r in report.increments]
    assert shares == sorted(shares)
    assert shares[-1] == 1.0


def test_a_solve_cut_short_says_how_far_the_tool_got() -> None:
    tool = _contact(ToolShape.BALL).tool
    late = press_tool(
        MESH,
        StatelessHyperelasticModel(SOFT),
        tool,
        dirichlet_bcs=(BASE,),
        contact_faces=FREE,
        stiffness_mpa=100.0,
        force_n=4000.0,
        load_steps=4,
        lift_off=False,
        config=LoadHistoryConfig(max_iterations=3, max_halvings=1),
    )
    report = late.result.convergence
    assert not report.converged
    share = late.findings["tool_force_n"] / 4000.0
    assert report.last_converged_load_factor == pytest.approx(share)
    assert "of tool travel, where the tool presses with" in report.reason
