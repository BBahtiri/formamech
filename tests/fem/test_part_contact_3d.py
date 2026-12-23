"""Two parts that both deform: where they meet, what they do to each other, and Hertz."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from piginot.certify.part_check import neo_hookean_material_spec
from piginot.fem.backend_3d import DirichletBC3D
from piginot.fem.part_contact_3d import Approach, PartContact3D, parts_overlap
from piginot.fem.surface_facets_3d import SurfaceFacets3D
from piginot.fem.tool_contact_3d import ToolMissesPartError
from piginot.geometry.assembly_3d import merge_3d_parts
from piginot.geometry.mesh3d import (
    CanonicalMesh3D,
    elevate_to_tet10,
    make_brick_tet4_mesh,
    make_brick_tet10_mesh,
)
from piginot.geometry.round_faces_3d import with_round_faces
from piginot.stateful.constitutive import StatelessHyperelasticModel
from piginot.stateful.load_history_3d import LoadHistoryConfig
from piginot.stateful.pressing_3d import (
    PressedBody,
    aimed_at,
    bring_together,
    press_parts,
)
from tests.geometry.shapes_3d import dome, moved

DOWN = (0.0, 0.0, -1.0)
E_MPA, NU = 1000.0, 0.3
SPEC = neo_hookean_material_spec(E_MPA, NU)


def _shifted(mesh: CanonicalMesh3D, *by: float) -> CanonicalMesh3D:
    return moved(mesh, lambda p: p + np.asarray(by))


def _round_dome(radius: float, width: float, height: float, n: int) -> CanonicalMesh3D:
    return with_round_faces(elevate_to_tet10(dome(radius, width, height, n)))


def _surface(mesh: CanonicalMesh3D) -> tuple[np.ndarray, np.ndarray]:
    facets = SurfaceFacets3D.on_faces(mesh, list(mesh.semantic_face_tags)).nodes
    return np.asarray(mesh.nodes, dtype=np.float64), facets


# -- before anything is solved ---------------------------------------------------------------


def test_way_and_size_of_the_contact_of_a_dome() -> None:
    low = make_brick_tet10_mesh(20.0, 20.0, 8.0, 3, 3, 2)
    radius = 15.0
    top, turned = aimed_at(
        _round_dome(radius, 10.0, 6.0, 6), ["z_min"], (9.0, 11.0, 40.0), DOWN
    )
    assert turned == pytest.approx(180.0)
    approach = Approach(_surface(low), _surface(top), DOWN)
    # Its back is at 40 mm and it is 6 mm high.
    assert approach.way_mm == pytest.approx(40.0 - 6.0 - 8.0, abs=1.0e-3)
    for depth in (0.02, 0.1):
        zone = approach.zone(depth)
        area = math.pi * (2.0 * radius * depth - depth**2)
        assert zone.area_mm2 == pytest.approx(area, rel=0.07)
        assert zone.half_width_mm == pytest.approx(math.sqrt(area / math.pi), rel=0.05)
        np.testing.assert_allclose(
            zone.points.mean(axis=0), (9.0, 11.0, 8.0), atol=0.03
        )


def test_part_that_passes_the_other_is_refused() -> None:
    low = make_brick_tet10_mesh(20.0, 20.0, 8.0, 2, 2, 1)
    beside = _shifted(make_brick_tet10_mesh(5.0, 5.0, 5.0, 1, 1, 1), 21.0, 0.0, 10.0)
    with pytest.raises(ToolMissesPartError, match="without touching"):
        Approach(_surface(low), _surface(beside), DOWN)
    # Behind it, only a part that comes from outside meets it.
    below = _shifted(beside, -15.0, 0.0, -30.0)
    assert Approach(_surface(low), _surface(below), DOWN).way_mm < 0.0
    with pytest.raises(ToolMissesPartError):
        Approach(_surface(low), _surface(below), DOWN, ahead_only=True)


@pytest.mark.parametrize(
    ("shift", "overlap"),
    [
        ((0.0, 0.0, 4.0), False),
        ((0.0, 0.0, 3.9), True),
        ((10.0, 0.0, 0.0), False),
        ((3.0, 2.0, 2.0), True),
        ((0.0, 0.0, 0.0), True),
        ((9.5, 5.5, 3.5), True),
        ((0.0, 0.0, -4.1), False),
    ],
)
def test_overlap(shift: tuple[float, float, float], overlap: bool) -> None:
    block = make_brick_tet4_mesh(10.0, 6.0, 4.0, 2, 2, 2)
    assert parts_overlap(block, _shifted(block, *shift)) is overlap


# -- forces ----------------------------------------------------------------------------------


def _touching() -> tuple[PartContact3D, np.ndarray, int]:
    """A dome 0.3 mm deep in a block, both bent a little."""
    low = make_brick_tet10_mesh(12.0, 12.0, 6.0, 3, 3, 1)
    top, _ = aimed_at(_round_dome(10.0, 8.0, 5.0, 3), ["z_min"], (5.7, 6.4, 11.0), DOWN)
    both = merge_3d_parts([("low", low, SPEC), ("top", top, SPEC)]).mesh
    contact = PartContact3D(
        both,
        [f"low:{t}" for t in low.semantic_face_tags if t != "z_min"],
        [f"top:{t}" for t in top.semantic_face_tags if t != "z_min"],
        direction=DOWN,
        stiffness_mpa=E_MPA,
    )
    rng = np.random.default_rng(4)
    u = 2.0e-3 * rng.standard_normal((len(both.nodes), 3))
    u[len(low.nodes) :, 2] -= 0.3
    return contact, u.reshape(-1), len(low.nodes)


def test_contact_force_and_stiffness_are_the_slopes_of_the_energy() -> None:
    contact, u, _ = _touching()
    here = contact.forces(u, 0.0)
    assert here.press_force_n > 1.0
    way = np.random.default_rng(5).standard_normal(u.size)
    h = 1.0e-7
    plus, minus = contact.forces(u + h * way, 0.0), contact.forces(u - h * way, 0.0)
    slope = (plus.energy_n_mm - minus.energy_n_mm) / (2.0 * h)
    assert slope == pytest.approx(-float(here.force @ way), rel=1.0e-5)
    np.testing.assert_allclose(
        (plus.force - minus.force) / (2.0 * h),
        -(here.stiffness @ way),
        atol=2.0e-3 * float(np.max(np.abs(here.stiffness @ way))),
    )
    assert abs(here.stiffness - here.stiffness.T).max() < 1.0e-9 * E_MPA


def test_parts_push_each_other_equally() -> None:
    contact, u, n_low = _touching()
    forces = contact.forces(u, 0.0)
    nodal = forces.force.reshape(-1, 3)
    np.testing.assert_allclose(
        nodal[:n_low].sum(axis=0), -nodal[n_low:].sum(axis=0), atol=1.0e-9
    )
    assert -nodal[:n_low, 2].sum() == pytest.approx(forces.press_force_n)
    apart = u.copy().reshape(-1, 3)
    apart[n_low:, 2] += 1.0
    assert contact.forces(apart.reshape(-1), 0.0).press_force_n == 0.0


# -- solved ----------------------------------------------------------------------------------


def _body(mesh: CanonicalMesh3D, held: str, modulus: float = E_MPA) -> PressedBody:
    spec = neo_hookean_material_spec(modulus, NU)
    return PressedBody(
        mesh,
        spec,
        StatelessHyperelasticModel(spec),
        (held,),
        (DirichletBC3D("held", (held,), ("x", "y", "z"), (0.0, 0.0, 0.0)),),
        modulus,
    )


@pytest.mark.parametrize("depth_mm", [0.02, 0.05, 0.1])
def test_dome_on_a_block_agrees_with_hertz(depth_mm: float) -> None:
    """Both of the same soft material, meshed with flat facets of 5 mm at first."""
    radius = 60.0
    low = _body(make_brick_tet10_mesh(40.0, 40.0, 40.0, 4, 4, 4), "z_min")
    top, _ = aimed_at(
        _round_dome(radius, 30.0, 30.0, 6), ["z_min"], (19.0, 21.0, 80.0), DOWN
    )
    pair = bring_together(
        low, _body(top, "z_min"), DOWN, depth_mm=depth_mm, max_nodes=9_000
    )
    pressed = press_parts(
        pair,
        depth_mm=depth_mm,
        load_steps=1,
        lift_off=False,
        config=LoadHistoryConfig(relative_tolerance=1.0e-4),
    )
    assert pressed.converged
    force = pressed.findings["tool_force_n"]
    together = E_MPA / (2.0 * (1.0 - NU**2))
    # Two half spaces. The held backs make the parts a little stiffer than that, and their
    # free sides a little softer.
    hertz = 4.0 / 3.0 * together * math.sqrt(radius) * depth_mm**1.5
    assert force == pytest.approx(hertz, rel=0.05)
    half = (0.75 * force * radius / together) ** (1.0 / 3.0)
    assert pressed.findings["contact_resolved"] is True
    assert pressed.findings["contact_area_mm2"] == pytest.approx(
        math.pi * half**2, rel=0.15
    )
    assert pressed.findings["peak_contact_pressure_mpa"] == pytest.approx(
        1.5 * force / (math.pi * half**2), rel=0.15
    )


def test_block_on_block_has_an_even_pressure() -> None:
    low = _body(make_brick_tet10_mesh(10.0, 10.0, 6.0, 3, 3, 2), "z_min", 210_000.0)
    top = _body(
        _shifted(make_brick_tet10_mesh(10.0, 10.0, 5.0, 2, 2, 1), 0.0, 0.0, 9.0),
        "z_max",
        70_000.0,
    )
    pair = bring_together(low, top, DOWN, force_n=5000.0, ahead_only=True)
    assert pair.approach.way_mm == pytest.approx(3.0)
    pressed = press_parts(pair, force_n=5000.0, load_steps=2, lift_off=False)
    found = pressed.findings
    assert found["tool_force_n"] == pytest.approx(5000.0, rel=0.011)
    assert found["contact_area_mm2"] == pytest.approx(100.0, rel=1.0e-6)
    assert found["mean_contact_pressure_mpa"] == pytest.approx(50.0, rel=0.011)
    # Two springs in a row, a little stiffer because their held faces can not widen.
    give = 50.0 * (6.0 / 210_000.0 + 5.0 / 70_000.0)
    assert 0.75 * give < found["tool_travel_mm"] < 1.05 * give
    # The softer block is pressed together more, by the same force.
    fields = pressed.states[-1].fields.displacement_mm
    n_low = len(pair.first.mesh.nodes)
    nodes = np.asarray(pair.mesh.nodes)
    met = np.abs(nodes[:, 2] - 6.0) < 1.0e-6
    met[n_low:] = False
    sinks = -float(fields[met, 2].mean())
    assert 0.1 * found["tool_travel_mm"] < sinks < 0.4 * found["tool_travel_mm"]


def test_parts_that_overlap_are_not_pressed_from_there() -> None:
    low = _body(make_brick_tet10_mesh(10.0, 10.0, 6.0, 2, 2, 1), "z_min")
    top = replace(low, mesh=_shifted(low.mesh, 1.0, 1.0, 5.0), held_faces=("z_max",))
    with pytest.raises(ValueError, match="overlap"):
        bring_together(low, top, DOWN, depth_mm=0.1, ahead_only=True)
    # Brought in from outside they meet.
    pair = bring_together(low, top, DOWN, depth_mm=0.1, max_nodes=2_000)
    assert pair.approach.way_mm == pytest.approx(-1.0)
