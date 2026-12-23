"""A part pressed into another: how it is aimed, what is expected, and what comes out."""

from __future__ import annotations

import math

import numpy as np
import pytest

from piginot.certify.part_check import neo_hookean_material_spec
from piginot.fem.backend_3d import DirichletBC3D
from piginot.fem.part_contact_3d import Approach
from piginot.fem.surface_facets_3d import SurfaceFacets3D
from piginot.fem.tool_contact_3d import RigidTool3D, ToolContact3D, ToolShape
from piginot.geometry.mesh3d import (
    CanonicalMesh3D,
    elevate_to_tet10,
    make_brick_tet10_mesh,
)
from piginot.geometry.round_faces_3d import with_round_faces
from piginot.stateful.constitutive import ConstitutiveModel, StatelessHyperelasticModel
from piginot.stateful.j2_advanced import FiniteStrainJ2Config, FiniteStrainJ2Plasticity
from piginot.stateful.load_history_3d import LoadHistoryConfig
from piginot.stateful.pressing_3d import (
    PressedBody,
    aimed_at,
    bring_together,
    expected_between,
    expected_contact,
    press_parts,
    press_tool,
    refined_for_tool,
)
from tests.geometry.shapes_3d import dome, pin

DOWN = (0.0, 0.0, -1.0)


def _body(
    mesh: CanonicalMesh3D,
    held: str,
    modulus: float,
    ratio: float,
    yield_stress: float | None = None,
) -> PressedBody:
    spec = neo_hookean_material_spec(modulus, ratio)
    law: ConstitutiveModel = StatelessHyperelasticModel(spec)
    if yield_stress is not None:
        law = FiniteStrainJ2Plasticity(
            FiniteStrainJ2Config(
                youngs_modulus_mpa=modulus,
                poisson_ratio=ratio,
                yield_stress_mpa=yield_stress,
                linear_hardening_mpa=0.01 * modulus,
            )
        )
    support = DirichletBC3D("held", (held,), ("x", "y", "z"), (0.0, 0.0, 0.0))
    return PressedBody(mesh, spec, law, (held,), (support,), modulus, yield_stress)


def _dome_above(radius: float, n: int = 4) -> CanonicalMesh3D:
    """10 mm wide and 6 mm high, over the middle of a block of 24 by 24 mm."""
    mesh = with_round_faces(elevate_to_tet10(dome(radius, 10.0, 6.0, n)))
    return aimed_at(mesh, ["z_min"], (12.0, 12.0, 30.0), DOWN)[0]


@pytest.mark.parametrize(
    ("held", "angle", "reach"),
    [("z_min", 180.0, 4.0), ("z_max", 0.0, 4.0), ("x_min", 90.0, 10.0)],
)
def test_held_faces_end_up_behind(held: str, angle: float, reach: float) -> None:
    block = make_brick_tet10_mesh(10.0, 6.0, 4.0, 2, 2, 2)
    turned, by = aimed_at(block, [held], (50.0, 40.0, 20.0), (0.0, 0.0, -3.0))
    assert by == pytest.approx(angle)
    nodes = np.asarray(turned.nodes)
    back = np.unique(SurfaceFacets3D.on_faces(turned, [held]).nodes)
    np.testing.assert_allclose(nodes[back, 2], 20.0, atol=1.0e-9)
    np.testing.assert_allclose(nodes[back].mean(axis=0)[:2], (50.0, 40.0), atol=1.0e-9)
    assert float(np.min(nodes[:, 2])) == pytest.approx(20.0 - reach)
    # A turn, not a mirror: the elements keep their volume and their sense.
    before, after = (np.asarray(m.nodes) for m in (block, turned))
    np.testing.assert_allclose(
        np.linalg.norm(after - after[0], axis=1),
        np.linalg.norm(before - before[0], axis=1),
        atol=1.0e-9,
    )
    cell = np.asarray(turned.cells)[0, :4]
    volume = [np.linalg.det(x[cell[1:]] - x[cell[0]]) for x in (before, after)]
    assert volume[1] == pytest.approx(volume[0])


def test_part_held_all_around_is_not_turned() -> None:
    round_ = elevate_to_tet10(pin(5.0, 8.0, 3))
    sides = ["x_min", "x_max", "y_min", "y_max"]
    _, by = aimed_at(round_, sides, (0.0, 0.0, 0.0), (1.0, 2.0, 0.0))
    assert by == 0.0


def test_expected_contact_of_two_parts() -> None:
    low = make_brick_tet10_mesh(24.0, 24.0, 10.0, 3, 3, 2)
    radius = 40.0
    surfaces = [
        (
            np.asarray(m.nodes, dtype=np.float64),
            SurfaceFacets3D.on_faces(m, list(m.semantic_face_tags)).nodes,
        )
        for m in (low, _dome_above(radius, 6))
    ]
    approach = Approach(surfaces[0], surfaces[1], DOWN)
    stiffness, force = 500.0, 30.0
    found = expected_between(approach, stiffness, force_n=force)
    half = (0.75 * force * radius / stiffness) ** (1.0 / 3.0)
    assert found.half_width_mm == pytest.approx(half, rel=0.1)
    assert found.depth_mm == pytest.approx(half**2 / radius, rel=0.1)
    assert found.pressure_mpa == pytest.approx(force / (math.pi * half**2), rel=0.15)
    # The other way round, from the depth.
    again = expected_between(approach, stiffness, depth_mm=found.depth_mm)
    assert again.half_width_mm == pytest.approx(half, rel=0.1)
    # A soft metal flows until its pressure is about three times its yield stress.
    flows = expected_between(approach, stiffness, force_n=force, yield_stress_mpa=1.0)
    assert flows.pressure_mpa == pytest.approx(3.0, rel=0.15)
    assert flows.half_width_mm > found.half_width_mm


def test_stiff_dome_leaves_a_dent_in_the_softer_metal_only() -> None:
    low = _body(
        make_brick_tet10_mesh(24.0, 24.0, 10.0, 3, 3, 2), "z_min", 210_000.0, 0.3, 235.0
    )
    top = _body(_dome_above(20.0), "z_min", 210_000.0, 0.3, 2_000.0)
    pair = bring_together(low, top, DOWN, force_n=1500.0, max_nodes=4_000)
    assert pair.yield_stress_mpa == 235.0
    pressed = press_parts(
        pair,
        force_n=1500.0,
        load_steps=3,
        config=LoadHistoryConfig(relative_tolerance=1.0e-3),
    )
    assert pressed.converged
    found = pressed.findings
    assert found["tool_force_n"] == pytest.approx(1500.0, rel=0.011)
    assert found["largest_plastic_strain"] > 0.002
    assert found["dent_mm"] > 1.0e-4
    assert found["other_part_largest_plastic_strain"] == 0.0
    assert found["other_part_dent_mm"] < 0.02 * found["dent_mm"]
    # Between first yield below the surface (1.6) and full flow (3), hardening on top.
    assert 1.1 * 235.0 < found["mean_contact_pressure_mpa"] < 3.6 * 235.0
    assert [s.id for s in pressed.states] == ["pressed", "lifted"]
    assert [s.label for s in pressed.states] == [
        "Other part pressed in",
        "Other part lifted",
    ]


def test_soft_dome_flattens_on_a_hard_block() -> None:
    low = _body(
        make_brick_tet10_mesh(24.0, 24.0, 10.0, 3, 3, 2), "z_min", 70_000.0, 0.33
    )
    top = _body(_dome_above(20.0), "z_min", 5.0, 0.45)
    pressed = press_parts(
        bring_together(low, top, DOWN, depth_mm=0.4, max_nodes=3_000),
        depth_mm=0.4,
        load_steps=2,
        lift_off=False,
        config=LoadHistoryConfig(relative_tolerance=1.0e-4),
    )
    assert pressed.converged
    found = pressed.findings
    # Hertz for a rigid flat face, with a dome that is not much higher than the contact.
    force = 4.0 / 3.0 * 5.0 / (1.0 - 0.45**2) * math.sqrt(20.0) * 0.4**1.5
    assert force < found["tool_force_n"] < 1.5 * force
    shown = pressed.states[-1].fields
    moves = np.linalg.norm(shown.displacement_mm, axis=1)
    held = np.asarray(pressed.mesh.nodes)[:, 2] > 15.9
    np.testing.assert_allclose(moves[held], 0.4, atol=1.0e-9)


class _UnguidedMetal(FiniteStrainJ2Plasticity):
    guided_update = None  # type: ignore[assignment]


def test_guided_iteration_gets_a_ball_into_metal_in_fewer_solves() -> None:
    """The finer the mesh below the ball, the more so: half of them on a bracket."""
    modulus, stress, force = 210_000.0, 355.0, 1500.0
    block = make_brick_tet10_mesh(6.0, 6.0, 4.0, 2, 2, 2)
    ball = RigidTool3D(ToolShape.BALL, (3.03, 3.01, 4.0), DOWN, radius_mm=4.0)
    contact = ToolContact3D(block, ball, ["z_max"], stiffness_mpa=modulus)
    expected = expected_contact(
        contact, modulus, force_n=force, yield_stress_mpa=stress
    )
    fine = refined_for_tool(
        block, contact, expected, size_mm=expected.half_width_mm / 3.0, max_nodes=3_000
    )
    metal = FiniteStrainJ2Config(modulus, 0.3, stress, 0.01 * modulus)
    done = [
        press_tool(
            fine,
            law(metal),
            ball,
            dirichlet_bcs=(
                DirichletBC3D("held", ("z_min",), ("x", "y", "z"), (0.0, 0.0, 0.0)),
            ),
            contact_faces=["z_max"],
            stiffness_mpa=modulus,
            force_n=force,
            yield_stress_mpa=stress,
            load_steps=1,
            lift_off=False,
        )
        for law in (FiniteStrainJ2Plasticity, _UnguidedMetal)
    ]
    guided, plain = done
    assert guided.converged and plain.converged
    count = [d.result.convergence.total_iterations for d in done]
    assert count[0] < 0.85 * count[1]
    # Another way to the same place.
    for name in ("tool_force_n", "tool_travel_mm", "largest_plastic_strain"):
        assert guided.findings[name] == pytest.approx(plain.findings[name], rel=1.0e-5)
