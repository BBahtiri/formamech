"""Sensors, state estimation and the ROS 2 bag, on the demo biped without a walk.

The walk itself is read by these sensors in ``test_humanoid_walk.py``; here the trajectories are
made by hand so each piece can be checked against a value known exactly.
"""

from __future__ import annotations

import math
import sqlite3
import struct
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
import torch

from piginot.robotics.floating_base import ContactPoint
from piginot.robotics.humanoid_balance import FreeRobot, free_robot
from piginot.robotics.rigid_body import DTYPE
from piginot.robotics.robot_import import load_builtin_robot
from piginot.robotics.ros2_bag import (
    Cdr,
    quaternion_xyzw,
    write_sensor_bag,
)
from piginot.robotics.state_estimation import (
    GRAVITY_M_S2,
    RunTrace,
    SensorReadings,
    SensorSpec,
    StateEstimate,
    body_rates,
    estimate_state,
    estimation_report,
    euler_rotation,
    sense_and_estimate,
    simulate_sensors,
)

QUIET = SensorSpec(
    gyro_noise_deg_s=0.0,
    gyro_bias_deg_s=0.0,
    accel_noise_m_s2=0.0,
    accel_bias_m_s2=0.0,
    ft_force_noise_n=0.0,
    ft_torque_noise_nm=0.0,
)


@pytest.fixture(scope="module")
def robot() -> FreeRobot:
    return free_robot(load_builtin_robot("demo_biped_12dof"))


def _standing(robot: FreeRobot, seconds: float, dt: float = 0.002) -> RunTrace:
    """The robot held still in its start pose, the floor carrying its weight evenly."""
    steps = round(seconds / dt)
    n = robot.tree.n
    points = robot.points
    weight = robot.free.total_mass_kg * GRAVITY_M_S2
    forces = np.zeros((len(points), 3))
    forces[:, 2] = weight / len(points)
    return RunTrace(
        time_s=dt * np.arange(1, steps + 1, dtype=np.float64),
        q=np.tile(robot.q0, (steps, 1)),
        qd=np.zeros((steps, n)),
        effort=np.zeros((steps, n)),
        forces_n=np.tile(forces, (steps, 1, 1)),
    )


def test_the_base_rotation_and_rates_match_the_free_base_joints(
    robot: FreeRobot,
) -> None:
    tree = robot.tree
    rng = np.random.default_rng(4)
    q = np.tile(robot.q0, (5, 1))
    q[:, 3:6] = rng.uniform(-0.6, 0.6, size=(5, 3))
    qd = np.zeros_like(q)
    qd[:, 3:6] = rng.uniform(-2.0, 2.0, size=(5, 3))
    pelvis = load_builtin_robot("demo_biped_12dof").base_link
    rot, _ = tree.link_poses(torch.as_tensor(q, dtype=DTYPE), (pelvis,))
    np.testing.assert_allclose(
        euler_rotation(q[:, 3], q[:, 4], q[:, 5]), rot[:, 0].numpy(), atol=1e-12
    )
    h = 1e-6
    r0 = euler_rotation(q[:, 3], q[:, 4], q[:, 5])
    q1 = q + h * qd
    r1 = euler_rotation(q1[:, 3], q1[:, 4], q1[:, 5])
    rel = np.einsum("tji,tjk->tik", r0, r1)
    w_fd = np.stack([rel[:, 2, 1], rel[:, 0, 2], rel[:, 1, 0]], axis=1) / h
    np.testing.assert_allclose(body_rates(q, qd), w_fd, atol=1e-5)


def test_a_robot_standing_still_reads_gravity_and_its_weight(robot: FreeRobot) -> None:
    trace = _standing(robot, 0.2)
    feet = robot.feet
    r = simulate_sensors(
        robot.tree, robot.points, feet, trace, q_start=robot.q0, spec=QUIET
    )
    up = euler_rotation(robot.q0[3], robot.q0[4], robot.q0[5]).T @ np.array([0, 0, 1.0])
    np.testing.assert_allclose(
        r.accel_m_s2, np.tile(GRAVITY_M_S2 * up, (len(r.time_s), 1)), atol=1e-9
    )
    np.testing.assert_allclose(r.gyro_rad_s, 0.0, atol=1e-12)
    weight = robot.free.total_mass_kg * GRAVITY_M_S2
    assert float(r.ft_force_n[0, :, 2].sum()) == pytest.approx(weight, rel=1e-3)
    assert r.true_foot_down.all()
    res = 2.0 * math.pi / 2**QUIET.encoder_bits
    np.testing.assert_allclose(r.joint_position / res, np.round(r.joint_position / res))
    assert float(np.max(np.abs(r.joint_position - robot.q0[6:]))) <= 0.5 * res + 1e-15
    np.testing.assert_allclose(r.joint_velocity, 0.0, atol=1e-12)


def test_the_estimator_holds_a_standing_robot_and_learns_the_gyro_bias(
    robot: FreeRobot,
) -> None:
    spec = SensorSpec(gyro_bias_deg_s=0.5, seed=2)
    trace = _standing(robot, 30.0)
    feet = robot.feet
    r = simulate_sensors(
        robot.tree, robot.points, feet, trace, q_start=robot.q0, spec=spec
    )
    est = estimate_state(
        robot.tree,
        feet,
        r,
        q_start=robot.q0,
        mass_kg=robot.free.total_mass_kg,
        spec=spec,
    )
    rep = estimation_report(r, est, spec=spec, feet=feet, imu_link="pelvis")
    assert rep["contact"]["agreement"] == 1.0
    # The bias tilts the estimate until the filter has learnt it (about bias / gain at first).
    assert rep["orientation"]["peak_tilt_error_deg"] < 1.5
    assert rep["series"]["tilt_error_deg"][-1] < 0.3
    # Leg odometry puts the base where the feet say; a tilt error swings it about the feet.
    leg_m = float(robot.q0[2])
    swing_mm = 1000.0 * leg_m * math.radians(rep["orientation"]["peak_tilt_error_deg"])
    assert rep["position"]["peak_error_mm"] < 1.2 * swing_mm + 2.0
    assert rep["position"]["final_error_mm"] < 8.0
    # Tilt is observed through gravity, so the roll and pitch bias are learnt; yaw is not.
    drawn = r.gyro_bias_rad_s
    body_up = euler_rotation(robot.q0[3], robot.q0[4], robot.q0[5])[2]
    perp = drawn - np.dot(drawn, body_up) * body_up
    learnt_perp = (
        est.gyro_bias_rad_s[-1] - np.dot(est.gyro_bias_rad_s[-1], body_up) * body_up
    )
    assert float(np.linalg.norm(learnt_perp - perp)) < 0.3 * float(np.linalg.norm(perp))
    yaw_drift = math.degrees(abs(float(np.dot(drawn, body_up)))) * 30.0
    assert rep["orientation"]["final_yaw_error_deg"] == pytest.approx(
        yaw_drift, rel=0.1
    )


def test_a_lifted_foot_is_seen_by_its_ankle_sensor(robot: FreeRobot) -> None:
    trace = _standing(robot, 0.4)
    feet = robot.feet
    lifted = [i for i, c in enumerate(robot.points) if c.link == feet[0]]
    forces = trace.forces_n.copy()
    forces[100:, lifted, :] = 0.0
    total = robot.free.total_mass_kg * GRAVITY_M_S2
    others = [i for i in range(len(robot.points)) if i not in lifted]
    forces[100:, others, 2] = total / len(others)
    trace = RunTrace(trace.time_s, trace.q, trace.qd, trace.effort, forces)
    r = simulate_sensors(robot.tree, robot.points, feet, trace, q_start=robot.q0)
    est = estimate_state(
        robot.tree, feet, r, q_start=robot.q0, mass_kg=robot.free.total_mass_kg
    )
    assert est.foot_down[:100].all()
    assert not est.foot_down[100:, 0].any() and est.foot_down[100:, 1].all()
    assert float(np.mean(est.foot_down == r.true_foot_down)) == 1.0


def test_settings_no_sensor_can_have_are_refused() -> None:
    with pytest.raises(ValueError, match="encoder_bits"):
        SensorSpec(encoder_bits=4).check()
    with pytest.raises(ValueError, match="gyro_noise_deg_s"):
        SensorSpec(gyro_noise_deg_s=-1.0).check()
    with pytest.raises(ValueError, match="contact_threshold_fraction"):
        SensorSpec(contact_threshold_fraction=1.5).check()
    with pytest.raises(ValueError, match="no steps"):
        RunTrace.collect([])


def test_quaternions_round_trip_through_rotations() -> None:
    rng = np.random.default_rng(1)
    for _ in range(20):
        yaw, pitch, roll = rng.uniform(-3.0, 3.0, 3)
        r = euler_rotation(np.array(yaw), np.array(pitch), np.array(roll))
        x, y, z, w = quaternion_xyzw(r)
        back = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ]
        )
        np.testing.assert_allclose(back, r, atol=1e-12)
        assert w >= 0.0


def test_cdr_aligns_each_field_from_the_start_of_the_payload() -> None:
    c = Cdr()
    c.header(1_500_000_000, "ab")
    c.f64(2.5)
    raw = c.bytes()
    assert raw[:4] == b"\x00\x01\x00\x00"
    sec, nsec, size = struct.unpack_from("<iII", raw, 4)
    assert (sec, nsec, size) == (1, 500_000_000, 3)
    assert raw[16:19] == b"ab\x00"
    # 15 payload bytes so far: the double starts at the next multiple of 8, payload byte 16.
    assert struct.unpack_from("<d", raw, 4 + 16)[0] == 2.5
    assert len(raw) == 4 + 24


def test_the_bag_holds_every_reading_and_reads_back(
    robot: FreeRobot, tmp_path: Path
) -> None:
    trace = _standing(robot, 0.05)
    feet = robot.feet
    samples = [
        (float(t), trace.q[k], trace.qd[k], trace.effort[k], trace.forces_n[k])
        for k, t in enumerate(trace.time_s)
    ]
    names = [j.name for j in robot.tree.model.moving_joints[6:]]
    bag = tmp_path / "demo.walk_bag"
    rep = sense_and_estimate(
        robot.tree,
        robot.points,
        feet,
        samples,
        q_start=robot.q0,
        mass_kg=robot.free.total_mass_kg,
        imu_link="pelvis",
        joint_names=names,
        bag_dir=bag,
    )
    info = rep["ros2_bag"]
    assert info["files"] == ["metadata.yaml", "demo.walk_bag_0.db3"]
    assert info["messages"] == 25 * (4 + len(feet))
    meta = (bag / "metadata.yaml").read_text(encoding="utf-8")
    assert "version: 5" in meta and "storage_identifier: sqlite3" in meta
    assert f"message_count: {info['messages']}" in meta
    with closing(sqlite3.connect(bag / "demo.walk_bag_0.db3")) as db:
        topics = dict(db.execute("SELECT name, type FROM topics").fetchall())
        assert topics["/imu/data"] == "sensor_msgs/msg/Imu"
        assert topics["/odometry/ground_truth"] == "nav_msgs/msg/Odometry"
        assert sum(1 for t in topics if t.startswith("/ft/")) == len(feet)
        (count,) = db.execute("SELECT count(*) FROM messages").fetchone()
        assert count == info["messages"]
        (blob,) = db.execute(
            "SELECT data FROM messages JOIN topics ON topics.id = topic_id "
            "WHERE name = '/imu/data' ORDER BY timestamp LIMIT 1"
        ).fetchone()
    # Imu: header (stamp 0.002 s, frame "pelvis\0" in 4 + 7 bytes), then 8-aligned doubles.
    sec, nsec, size = struct.unpack_from("<iII", blob, 4)
    assert (sec, nsec, size) == (0, 2_000_000, 7)
    doubles = struct.unpack_from("<37d", blob, 4 + 24)
    assert len(blob) == 4 + 24 + 37 * 8
    assert doubles[3] == 1.0 and doubles[4] == -1.0  # orientation unknown (REP 145)
    accel = np.array(doubles[25:28])
    assert float(np.linalg.norm(accel)) == pytest.approx(GRAVITY_M_S2, abs=0.2)

    # A second run replaces the bag; a file someone else put there is a refusal.
    sense_and_estimate(
        robot.tree,
        robot.points,
        feet,
        samples,
        q_start=robot.q0,
        mass_kg=robot.free.total_mass_kg,
        imu_link="pelvis",
        joint_names=names,
        bag_dir=bag,
    )
    (bag / "notes.txt").write_text("mine", encoding="utf-8")
    with pytest.raises(ValueError, match="notes.txt"):
        write_sensor_bag(
            bag,
            *_readings_and_estimate(robot, trace),
            joint_names=names,
            imu_link="pelvis",
            feet=feet,
            spec=SensorSpec(),
        )
    with pytest.raises(ValueError, match="joint_names"):
        write_sensor_bag(
            tmp_path / "other_bag",
            *_readings_and_estimate(robot, trace),
            joint_names=names[:-1],
            imu_link="pelvis",
            feet=feet,
            spec=SensorSpec(),
        )


def _readings_and_estimate(
    robot: FreeRobot, trace: RunTrace
) -> tuple[SensorReadings, StateEstimate]:
    r = simulate_sensors(robot.tree, robot.points, robot.feet, trace, q_start=robot.q0)
    est = estimate_state(
        robot.tree, robot.feet, r, q_start=robot.q0, mass_kg=robot.free.total_mass_kg
    )
    return r, est


def test_every_sole_point_of_a_foot_adds_to_its_ankle_reading(robot: FreeRobot) -> None:
    extra = ContactPoint(link=robot.feet[0], point_m=(0.0, 0.0, 0.0))
    points = (*robot.points, extra)
    trace = _standing(robot, 0.01)
    forces = np.concatenate([trace.forces_n, np.zeros((5, 1, 3))], axis=1)
    forces[:, -1, 2] = 10.0
    trace = RunTrace(trace.time_s, trace.q, trace.qd, trace.effort, forces)
    r = simulate_sensors(
        robot.tree, points, robot.feet, trace, q_start=robot.q0, spec=QUIET
    )
    weight = robot.free.total_mass_kg * GRAVITY_M_S2
    assert float(r.ft_force_n[0, :, 2].sum()) == pytest.approx(weight + 10.0, rel=1e-3)
