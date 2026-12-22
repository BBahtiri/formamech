"""Pose check, part mounting, reaching and MPC on an imported robot."""

from __future__ import annotations

import math

import numpy as np
import pytest

from piginot.robotics.robot_import import load_builtin_robot, parse_urdf
from piginot.robotics.robot_runs import (
    PART_LINK_NAME,
    mount_part,
    pose_report,
    reach_target,
    to_display,
    to_internal,
    track_with_mpc,
)
from tests.part_mesh_helpers import box_part_mesh
from tests.robotics.test_robot_import import BRANCH_URDF

# Tool low, elbow high: a pose above a table.
OVER_TABLE_LEFT = [-60.0, 45.0, -100.0, 0.0, -35.0, 0.0]
OVER_TABLE_RIGHT = [60.0, 45.0, -100.0, 0.0, -35.0, 0.0]


@pytest.fixture(scope="module")
def arm():  # type: ignore[no-untyped-def]
    return load_builtin_robot("demo_arm_6dof")


def test_joint_values_are_degrees_for_hinges_and_mm_for_sliders() -> None:
    model = parse_urdf(BRANCH_URDF)
    q = to_internal(model, [150.0, 90.0, -45.0])
    assert q[0] == pytest.approx(0.15) and q[1] == pytest.approx(math.pi / 2)
    assert to_display(model, q) == pytest.approx([150.0, 90.0, -45.0])
    with pytest.raises(ValueError, match="3 joints"):
        to_internal(model, [1.0, 2.0])


def test_the_pose_check_gives_reach_limits_torques_and_the_heaviest_payload(
    arm,
) -> None:  # type: ignore[no-untyped-def]
    home = pose_report(arm)
    # Stretched out along x at home: 750 mm upper and fore arm, 130 mm wrist, 50 mm tool.
    assert home["tool_position_mm"] == pytest.approx([880.0, 0.0, 360.0], abs=1e-6)
    dyn = home["dynamics"]
    assert dyn["available"] and dyn["within_effort_limits"]
    m_max = dyn["max_static_payload_kg"]
    assert m_max is not None and m_max > 0.0
    at_limit = pose_report(arm, payload_kg=m_max)["dynamics"]
    assert at_limit["worst_utilisation"] == pytest.approx(1.0, abs=1e-9)
    over = pose_report(arm, payload_kg=m_max * 1.1)["dynamics"]
    assert over["within_effort_limits"] is False
    assert all(row["inside_limits"] for row in home["limits"])
    assert home["position_rank"] == 3


def test_a_pose_outside_the_limits_is_reported_not_hidden(arm) -> None:  # type: ignore[no-untyped-def]
    report = pose_report(arm, joint_positions=[0.0, 120.0, 0.0, 0.0, 0.0, 0.0])
    assert report["limits"][1]["inside_limits"] is False


def test_a_robot_without_masses_still_gets_kinematics_and_says_why_no_torques() -> None:
    data = (
        b'<robot name="r"><link name="a"/><link name="b"/>'
        b'<joint name="j" type="revolute"><parent link="a"/><child link="b"/><origin xyz="0 0 0.1"/>'
        b'<axis xyz="0 1 0"/><limit lower="-1" upper="1" effort="1" velocity="1"/></joint></robot>'
    )
    report = pose_report(parse_urdf(data))
    assert report["tool_position_mm"] == pytest.approx([0.0, 0.0, 100.0])
    assert report["dynamics"]["available"] is False
    assert "no mass" in report["dynamics"]["reason"]


def test_a_mounted_part_carries_its_mass_and_moves_the_holding_torque(arm) -> None:  # type: ignore[no-untyped-def]
    from piginot.robotics.newton_scenarios import part_arrays_from_mesh

    nodes, tets, _ = part_arrays_from_mesh(
        box_part_mesh(nx=11, ny=6, nz=5, spacing_mm=10.0)
    )
    with_part, doc = mount_part(arm, nodes_mm=nodes, tets=tets, density_kg_m3=2700.0)
    assert doc["volume_mm3"] == pytest.approx(100.0 * 50.0 * 40.0)
    assert doc["mass_kg"] == pytest.approx(0.54)
    assert with_part.total_mass_kg == pytest.approx(arm.total_mass_kg + 0.54)
    assert (
        with_part.default_tool_link() == "tool_tip"
    )  # the part is a payload, not the tool
    again, _ = mount_part(with_part, nodes_mm=nodes, tets=tets, density_kg_m3=1240.0)
    assert sum(1 for lk in again.links if lk.name == PART_LINK_NAME) == 1
    before = pose_report(arm)["dynamics"]["holding_torques"][1]
    after = pose_report(with_part)["dynamics"]["holding_torques"][1]
    assert after > before


def test_the_arm_reaches_a_target_and_reports_an_unreachable_one(arm) -> None:  # type: ignore[no-untyped-def]
    run = reach_target(arm, target_mm=[400.0, 300.0, 300.0])
    assert run["reached"] and run["tip_error_mm"][-1] < 1.0
    lo, hi = arm.joint_limits()
    final = to_internal(arm, run["joint_positions"][-1])
    assert np.all(final >= lo - 1e-9) and np.all(final <= hi + 1e-9)
    far = reach_target(arm, target_mm=[3000.0, 0.0, 0.0], iterations=20)
    assert far["reached"] is False


def test_the_barrier_filter_keeps_the_arm_off_an_obstacle_the_plain_controller_hits(
    arm,
) -> None:  # type: ignore[no-untyped-def]
    plain = reach_target(arm, target_mm=[400.0, 300.0, 300.0])
    mid = plain["tip_mm"][len(plain["tip_mm"]) // 2]
    kwargs = {
        "target_mm": [400.0, 300.0, 300.0],
        "obstacle_center_mm": mid,
        "obstacle_radius_mm": 60.0,
        "iterations": 60,
    }
    unfiltered = reach_target(arm, safety_filter=False, **kwargs)  # type: ignore[arg-type]
    filtered = reach_target(arm, safety_filter=True, **kwargs)  # type: ignore[arg-type]
    assert unfiltered["collided"] is True
    assert filtered["collided"] is False
    assert "CBF_MODIFIED" in filtered["safety_state"]


def test_mpc_without_a_filter_tracks_the_target_when_the_payload_is_known(arm) -> None:  # type: ignore[no-untyped-def]
    run = track_with_mpc(
        arm,
        target_joint_positions=OVER_TABLE_RIGHT,
        start_joint_positions=OVER_TABLE_LEFT,
        payload_range_kg=(1.0, 1.0),
        safety_filter=False,
        steps=120,
    )
    loop = run["closed_loop"]
    assert max(abs(v) for v in loop["final_joint_error"]) < 3.0
    assert all(
        abs(u) <= lim + 1e-9
        for row in loop["torque_applied"]
        for u, lim in zip(row, run["effort_limits"], strict=True)
    )
    assert "unfiltered" not in run


def test_the_rollout_filter_keeps_an_unexpected_payload_off_the_table(arm) -> None:  # type: ignore[no-untyped-def]
    run = track_with_mpc(
        arm,
        target_joint_positions=OVER_TABLE_RIGHT,
        start_joint_positions=OVER_TABLE_LEFT,
        payload_range_kg=(0.0, 4.0),
        true_payload_kg=4.0,
        assumed_payload_kg=0.0,
        floor_z_mm=150.0,
        steps=80,
    )
    assert run["unfiltered"]["violated"] is True
    assert run["closed_loop"]["violated"] is False
    assert run["closed_loop"]["filter_modified_fraction"] > 0.0
    assert run["monitored_links"][0] == "forearm_link"


def test_the_fast_filter_keeps_every_payload_off_the_table_within_the_control_period(
    arm,  # type: ignore[no-untyped-def]
) -> None:
    run = track_with_mpc(
        arm,
        target_joint_positions=OVER_TABLE_RIGHT,
        start_joint_positions=[-60.0, 55.0, -80.0, 0.0, -35.0, 0.0],
        payload_range_kg=(0.0, 4.0),
        true_payload_kg=4.0,
        assumed_payload_kg=0.0,
        floor_z_mm=150.0,
        filter_type="fast",
    )
    filtered = run["closed_loop"]
    assert filtered["violated"] is False
    assert not any(filtered["velocity_limit_exceeded"])
    assert filtered["max_joint_error_final"] < 5.0
    assert [c["payload_kg"] for c in run["payload_checks"]] == [0.0]
    assert not any(c["violated"] for c in run["payload_checks"])
    assert sum(filtered["guard_status_share"].values()) == pytest.approx(1.0)
    assert run["guard"]["floor_z"] == 0.15
    # Long enough to arrive without being told how many steps that takes.
    assert run["move_time_s"] / run["dt_s"] < len(filtered["joint_positions"]) <= 400
    # The rollout filter needs hundreds of milliseconds for a step; allow a busy machine a lot.
    assert np.median(filtered["filter_time_ms"]) < 50.0


def test_the_fast_filter_takes_joint_limits_in_degrees(arm) -> None:  # type: ignore[no-untyped-def]
    run = track_with_mpc(
        arm,
        target_joint_positions=OVER_TABLE_RIGHT,
        start_joint_positions=OVER_TABLE_LEFT,
        floor_z_mm=50.0,
        filter_type="fast",
        velocity_limits=[90.0] * 6,
        acceleration_limits=[200.0] * 6,
        steps=12,
    )
    joint = run["guard"]["joints"][0]
    assert joint["max_velocity"] == pytest.approx(math.radians(90.0))
    assert joint["max_acceleration"] == pytest.approx(math.radians(200.0))
    with pytest.raises(ValueError, match="velocity_limits needs 6 positive"):
        track_with_mpc(
            arm,
            target_joint_positions=OVER_TABLE_RIGHT,
            floor_z_mm=50.0,
            filter_type="fast",
            velocity_limits=[90.0],
        )


def test_mpc_needs_effort_limits_and_a_reason_to_filter(arm) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValueError, match="floor_z_mm or keep_out_center_mm"):
        track_with_mpc(arm, target_joint_positions=OVER_TABLE_RIGHT, steps=5)
    from dataclasses import replace

    no_limits = replace(
        arm, joints=tuple(replace(j, effort_limit=None) for j in arm.joints)
    )
    with pytest.raises(ValueError, match="effort_limits"):
        track_with_mpc(
            no_limits,
            target_joint_positions=OVER_TABLE_RIGHT,
            safety_filter=False,
            steps=5,
        )
    ok = track_with_mpc(
        no_limits,
        target_joint_positions=OVER_TABLE_RIGHT,
        safety_filter=False,
        steps=5,
        effort_limits=[150, 150, 80, 30, 30, 15],
    )
    assert ok["effort_limits"] == [150, 150, 80, 30, 30, 15]
