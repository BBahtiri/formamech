"""Soft soles from FEM: the pad's force law, its use on the walk's and stand's floors, refusals.

The contact FEM runs for real here (4 solves of a small TET10 pad, about 15 s).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from piginot.robotics.floating_base import GroundContact
from piginot.robotics.humanoid_balance import (
    FreeRobot,
    drive_gains,
    free_robot,
    stand_run,
)
from piginot.robotics.impulse_contact import ImpulseContactPlant
from piginot.robotics.rigid_body import DTYPE
from piginot.robotics.robot_import import load_builtin_robot
from piginot.robotics.robot_model import RobotModel
from piginot.robotics.soft_sole import (
    SOLE_SCHEMA,
    SoleLaw,
    SolePad,
    sole_law,
    sole_pad_law,
    sole_patch_m,
)

GRAVITY = 9.80665
FOAM = SolePad(thickness_mm=8.0, youngs_modulus_mpa=0.5, poisson_ratio=0.45)


@pytest.fixture(scope="module")
def biped() -> RobotModel:
    return load_builtin_robot("demo_biped_12dof")


@pytest.fixture(scope="module")
def robot(biped: RobotModel) -> FreeRobot:
    return free_robot(biped)


@pytest.fixture(scope="module")
def foam(robot: FreeRobot) -> dict[str, object]:
    return sole_pad_law(
        FOAM, points=robot.points, feet=robot.feet, mass_kg=robot.free.total_mass_kg
    )


def test_the_law_and_its_inverse_agree() -> None:
    law = SoleLaw(1.0e5, 3.0e7, 100.0, 1.0e-3)
    for force in (0.0, 1.0, 50.0, 400.0):
        depth = law.depth_at(force)
        assert float(law.force(np.array(depth))) == pytest.approx(force, abs=1e-9)
    assert float(law.stiffness(np.array(2e-4))) == pytest.approx(
        1.0e5 + 2 * 3.0e7 * 2e-4
    )
    # A point above the floor carries nothing.
    assert float(law.force(np.array(-1e-3))) == 0.0


def test_each_sole_point_carries_a_patch_of_its_sole(robot: FreeRobot) -> None:
    patch_x, patch_y = sole_patch_m(robot.points, robot.feet)
    pts = np.array([c.point_m for c in robot.points if c.link == robot.feet[0]])
    span = pts[:, :2].max(0) - pts[:, :2].min(0)
    assert (patch_x, patch_y) == pytest.approx((span[0] / 2.0, span[1] / 2.0))


def test_the_fem_pad_law_is_stiffer_than_e_a_over_h_and_fits_the_cases(
    foam: dict[str, object], robot: FreeRobot
) -> None:
    doc = foam
    assert doc["schema"] == SOLE_SCHEMA
    cases = doc["fem"]["cases"]
    assert doc["fem"]["fem_solves"] == len(cases) == 4
    depths = [c["depth_mm"] for c in cases]
    forces = [c["force_n"] for c in cases]
    assert depths == pytest.approx([0.16, 0.4, 0.8, 1.6])
    assert all(b > a for a, b in zip(forces, forces[1:], strict=False))
    law = doc["law"]
    assert law["fit_max_error"] < 0.05
    # Confined by its bonded face, nearly incompressible rubber is stiffer than E A / h.
    assert 1.2 < doc["confinement_factor"] < 10.0
    # The sink under the whole weight on one foot meets the law.
    n_foot = doc["points_per_foot"]
    load = robot.free.total_mass_kg * GRAVITY / n_foot
    assert doc["one_foot_load_n"] == pytest.approx(load, rel=1e-6)
    d = doc["one_foot_sink_mm"]
    assert law["a_n_per_mm"] * d + law["b_n_per_mm2"] * d * d == pytest.approx(
        load, rel=1e-4
    )
    assert 0.0 < d < 0.2 * FOAM.thickness_mm
    assert "not a test of the real sole" in doc["scope"]
    assert len(doc["receipt_sha256"]) == 64


def test_a_pad_too_soft_for_the_robot_or_out_of_range_is_refused(
    robot: FreeRobot,
) -> None:
    with pytest.raises(ValueError, match="thickness_mm"):
        SolePad(thickness_mm=0.1).check()
    with pytest.raises(ValueError, match="past the 20%"):
        sole_pad_law(
            SolePad(thickness_mm=4.0, youngs_modulus_mpa=0.05),
            points=robot.points,
            feet=robot.feet,
            mass_kg=500.0,
        )


def test_a_law_for_other_feet_is_refused_and_the_damping_follows_the_mass(
    foam: dict[str, object], robot: FreeRobot
) -> None:
    law = sole_law(
        foam, points=robot.points, feet=robot.feet, mass_kg=robot.free.total_mass_kg
    )
    heavier = sole_law(
        foam,
        points=robot.points,
        feet=robot.feet,
        mass_kg=2.0 * robot.free.total_mass_kg,
    )
    assert heavier.damping_n_s_per_m > law.damping_n_s_per_m
    assert law.damping_n_s_per_m == pytest.approx(
        foam["law"]["damping_n_s_per_m"], rel=1e-5
    )
    with pytest.raises(ValueError, match="measured for the feet"):
        sole_law(foam, points=robot.points, feet=robot.feet[::-1], mass_kg=30.0)
    moved = [
        type(c)(c.link, (c.point_m[0] * 2.0, c.point_m[1], c.point_m[2]))
        for c in robot.points
    ]
    with pytest.raises(ValueError, match="other sole points"):
        sole_law(foam, points=moved, feet=robot.feet, mass_kg=30.0)


def test_on_soft_soles_the_floor_carries_the_robot_at_the_pads_sink(
    foam: dict[str, object], robot: FreeRobot
) -> None:
    law = sole_law(
        foam, points=robot.points, feet=robot.feet, mass_kg=robot.free.total_mass_kg
    )
    plant = ImpulseContactPlant(robot.tree, robot.points, GroundContact(), sole=law)
    kp, kd = drive_gains(robot.tree.n, "stiff_hold")
    q_ref = torch.as_tensor(robot.q0, dtype=DTYPE)
    q = q_ref.clone()
    qd = torch.zeros(robot.tree.n, dtype=DTYPE)
    tau = torch.zeros(robot.tree.n, dtype=DTYPE)
    for _ in range(400):
        q, qd, state = plant.step(q, qd, tau, 0.002, drive=(kp, kd, q_ref))
        assert np.all(state.forces_n[:, 2] >= 0.0)
    weight = robot.free.total_mass_kg * GRAVITY
    assert state.forces_n[:, 2].sum() == pytest.approx(weight, rel=0.02)
    # Each point sinks as far as the pad's law says for the load it carries.
    loads = state.forces_n[:, 2]
    sinks = -state.positions_m[:, 2]
    expected = np.array([law.depth_at(float(f)) for f in loads])
    np.testing.assert_allclose(sinks, expected, atol=0.1 * float(expected.max()))
    assert float(qd.abs().max()) < 0.05
    assert plant.peak_depth_m > 0.0


def test_the_stand_runs_on_the_soles_linearised_at_its_load(
    biped: RobotModel, foam: dict[str, object]
) -> None:
    doc = stand_run(biped, duration_s=0.3, compare_stiff_hold=False, sole=foam)
    assert doc["balance"]["stood"] is True
    sole = doc["floor"]["sole"]
    load = biped.total_mass_kg * GRAVITY / len(doc["contact_points"])
    assert sole["standing_load_n"] == pytest.approx(load, rel=1e-6)
    secant = load / (sole["standing_sink_mm"] / 1000.0)
    assert doc["floor"]["stiffness_n_per_m"] == pytest.approx(secant, rel=1e-4)
    assert sole["receipt_sha256"] == foam["receipt_sha256"]
    assert math.isfinite(doc["floor"]["damping_n_s_per_m"])
