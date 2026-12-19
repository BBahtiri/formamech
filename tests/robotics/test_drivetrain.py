"""Joint drive models: LuGre friction, transmission compliance, excitation and simulation."""

from __future__ import annotations

import math
import time

import numpy as np
import pytest

from piginot.robotics.drivetrain import (
    JointCompliance,
    JointDrive,
    LuGreFriction,
    SimulationOutOfTime,
    bare_model,
    critically_damped_bristles,
    design_excitation,
    drives_document,
    drives_from_document,
    example_drives,
    simulate_drives,
    tracking_controller,
    with_rigid_equivalents,
)
from piginot.robotics.robot_import import load_builtin_robot
from piginot.robotics.robot_runs import lock_joints_for_run


@pytest.fixture(scope="module")
def arm():  # type: ignore[no-untyped-def]
    return load_builtin_robot("demo_arm_6dof")


def test_lugre_steady_state_is_stribeck_plus_viscous() -> None:
    f = LuGreFriction(2.0, 2.6, 0.05, 0.5, 2.0e4, 0.0)
    v = np.array([-1.0, -0.05, 0.05, 1.0])
    g = 2.0 + 0.6 * np.exp(-((v / 0.05) ** 2))
    np.testing.assert_allclose(f.steady(v), np.sign(v) * g + 0.5 * v, rtol=1e-12)
    # Holding a speed, the bristle state settles to the steady friction.
    z = np.zeros(1)
    for _ in range(4000):
        z, force = f.step(z, np.array([0.3]), 1.0e-4)
    assert float(force[0]) == pytest.approx(float(f.steady(0.3)), rel=1e-6)


def test_lugre_refuses_static_below_coulomb() -> None:
    with pytest.raises(ValueError, match="static"):
        LuGreFriction(2.0, 1.0, 0.05, 0.5, 2.0e4)


def test_harmonic_drive_spring_is_continuous_and_odd() -> None:
    c = JointCompliance("harmonic_drive", (6700.0, 11000.0, 13000.0), (7.0, 25.0))
    d1, d2 = c.knee_deflections_rad
    assert d1 == pytest.approx(7.0 / 6700.0)
    assert d2 == pytest.approx(d1 + 18.0 / 11000.0)
    eps = 1e-12
    for d, t in ((d1, 7.0), (d2, 25.0)):
        lo, hi = c.spring(np.array([d - eps, d + eps]))
        assert lo == pytest.approx(t, abs=1e-6) and hi == pytest.approx(t, abs=1e-6)
    x = np.linspace(-0.004, 0.004, 41)
    np.testing.assert_allclose(c.spring(-x), -c.spring(x), atol=1e-12)
    # The slope in the last range is k3.
    a, b = c.spring(np.array([0.0035, 0.0036]))
    assert (b - a) / 1e-4 == pytest.approx(13000.0, rel=1e-9)


def test_two_stage_spring_and_stage_counts() -> None:
    c = JointCompliance("two_stage", (5000.0, 9000.0), (4.0,))
    assert c.knee_deflections_rad == pytest.approx((4.0 / 5000.0,))
    assert float(c.spring(np.array([0.002]))[0]) == pytest.approx(4.0 + 9000.0 * 0.0012)
    with pytest.raises(ValueError, match="2 stiffnesses and 1 knee torque"):
        JointCompliance("two_stage", (5000.0, 9000.0, 1.0), (4.0,))
    with pytest.raises(ValueError, match="rise"):
        JointCompliance("harmonic_drive", (1.0, 2.0, 3.0), (5.0, 4.0))
    with pytest.raises(ValueError, match="kind"):
        JointCompliance("cable", (1.0,))  # type: ignore[arg-type]


def test_backlash_passes_no_torque_inside_the_free_play() -> None:
    c = JointCompliance("linear", (1000.0,), damping_nms=5.0, backlash_rad=0.002)
    h = np.zeros(3)
    _, torque = c.step(
        np.array([0.0009, -0.0009, 0.0015]), np.array([1.0, 1.0, 0.0]), h, 1e-3
    )
    assert torque[0] == 0.0 and torque[1] == 0.0
    assert torque[2] == pytest.approx(1000.0 * 0.0005)


def test_hysteresis_state_stays_bounded_and_saturates() -> None:
    c = JointCompliance("linear", (1000.0,), hysteresis_nm=0.5, hysteresis_rad=1e-4)
    h = np.zeros(1)
    for _ in range(200):
        h, _ = c.step(np.array([0.001]), np.array([0.01]), h, 1e-3)
    assert 0.99 < float(h[0]) <= 1.0
    for _ in range(400):
        h, _ = c.step(np.array([0.001]), np.array([-0.01]), h, 1e-3)
    assert -1.0 <= float(h[0]) < -0.99


def test_drives_document_round_trip(arm) -> None:  # type: ignore[no-untyped-def]
    drives = example_drives(arm, ["shoulder_lift"])
    doc = drives_document(arm, drives)
    back = drives_from_document(doc)
    assert back == drives
    with pytest.raises(ValueError, match="schema"):
        drives_from_document({"schema": "other", "drives": []})


def test_example_drives_scale_with_the_effort_limit(arm) -> None:  # type: ignore[no-untyped-def]
    drives = {d.joint: d for d in example_drives(arm, ["shoulder_lift"])}
    lift = drives["shoulder_lift"]
    assert lift.compliance is not None and lift.gear_ratio == 100.0
    assert lift.compliance.stiffness_nm_per_rad == pytest.approx(
        (6750.0, 10950.0, 13050.0)
    )
    # The demo arm's joints have a damping of 0.5 and no friction: friction is 1 % of effort.
    assert drives["wrist_1"].friction.coulomb_nm == pytest.approx(0.3)
    assert drives["wrist_1"].friction.viscous_nms == pytest.approx(0.5)
    assert drives["wrist_1"].compliance is None
    assert drives["wrist_1"].friction.bristle_damping_nms == pytest.approx(
        critically_damped_bristles(3.0e3, 0.01)
    )
    with pytest.raises(ValueError, match="no moving joint"):
        example_drives(arm, ["knee"])


def test_rigid_equivalents_and_bare_model(arm) -> None:  # type: ignore[no-untyped-def]
    drive = JointDrive("elbow", 0.03, LuGreFriction(1.2, 1.5, 0.05, 0.7, 1e4))
    updated = with_rigid_equivalents(arm, [drive])
    elbow = next(j for j in updated.joints if j.name == "elbow")
    assert (elbow.armature, elbow.damping, elbow.friction) == (0.03, 0.7, 1.2)
    assert updated.model_sha256 != arm.model_sha256
    pan = next(j for j in updated.joints if j.name == "shoulder_pan")
    assert pan.damping == 0.5
    bare = bare_model(updated)
    assert all(j.armature == j.damping == j.friction == 0.0 for j in bare.joints)


def test_excitation_stays_inside_limits_and_unloads(arm) -> None:  # type: ignore[no-untyped-def]
    ex = design_excitation(arm, period_s=4.0, periods=1, unload=["shoulder_lift"])
    lo, hi = arm.joint_limits()
    assert np.all(ex.q_ref >= lo - 1e-12) and np.all(ex.q_ref <= hi + 1e-12)
    for k, j in enumerate(arm.moving_joints):
        assert np.max(np.abs(ex.qd_ref[:, k])) <= 0.5 * float(j.velocity_limit) + 1e-9
    # Fades in and out: starts and ends at rest at the centre.
    np.testing.assert_allclose(ex.q_ref[0], ex.centre, atol=1e-12)
    np.testing.assert_allclose(ex.qd_ref[[0, -1]], 0.0, atol=1e-9)
    # The shoulder points the arm up, where gravity hardly loads it.
    assert math.degrees(ex.centre[1]) == pytest.approx(88.0, abs=3.0)
    text = ex.csv_text(["rad"] * 6)
    assert text.splitlines()[0].startswith("time_s,q_ref_shoulder_pan_rad")
    with pytest.raises(ValueError, match="no moving joint"):
        design_excitation(arm, unload=["knee"])


def _one_joint(arm):  # type: ignore[no-untyped-def]
    model, _ = lock_joints_for_run(arm, free_joints=["wrist_3"])
    return model


def test_simulation_tracks_and_reports_the_transmitted_torque(arm) -> None:  # type: ignore[no-untyped-def]
    model = _one_joint(arm)
    drives = example_drives(model)
    ex = design_excitation(model, period_s=2.0, periods=1, ramp_s=0.5)
    ctl = tracking_controller(model, ex, drives=drives)
    run = simulate_drives(
        model, drives, ctl, q0=ex.q_ref[0], duration_s=float(ex.time_s[-1]), dt_s=0.002
    )
    assert run.q.shape == (ex.time_s.size, 1)
    assert np.max(np.abs(run.q - ex.q_ref)) < math.radians(2.0)
    # A rigid joint passes the drive torque.
    np.testing.assert_array_equal(run.tau_transmitted, run.tau_in)


def test_simulation_stops_at_its_deadline(arm) -> None:  # type: ignore[no-untyped-def]
    model = _one_joint(arm)
    drives = example_drives(model)
    ex = design_excitation(model, period_s=2.0, periods=1, ramp_s=0.5)
    ctl = tracking_controller(model, ex, drives=drives)
    with pytest.raises(SimulationOutOfTime, match="before its time ran out"):
        simulate_drives(
            model,
            drives,
            ctl,
            q0=ex.q_ref[0],
            duration_s=float(ex.time_s[-1]),
            dt_s=0.002,
            deadline=time.monotonic() - 1.0,
        )
