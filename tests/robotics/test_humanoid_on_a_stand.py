"""A humanoid on a stand: pinning a floating base at import, and holding joints still for a run.

Published humanoid models (Unitree G1 and H1 in unitree_ros and MuJoCo Menagerie) carry a free or
floating pelvis joint, and the H1 URDF gives a fixed joint a zero axis. These tests use small
files with the same features, so they need no download.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from piginot.robotics.rigid_body import KinematicTree
from piginot.robotics.robot_import import (
    RobotImportError,
    load_builtin_robot,
    parse_robot,
)
from piginot.robotics.robot_runs import lock_joints_for_run

_MASS = '<inertial><mass value="{m}"/><inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial>'

FLOATING_URDF = f"""<robot name="biped">
  <link name="world"/>
  <link name="pelvis">{_MASS.format(m=5)}</link>
  <link name="thigh">{_MASS.format(m=2)}</link>
  <link name="logo">{_MASS.format(m=0.1)}</link>
  <joint name="float" type="floating"><parent link="world"/><child link="pelvis"/>
    <origin xyz="0 0 0.9"/></joint>
  <joint name="hip" type="revolute"><parent link="pelvis"/><child link="thigh"/>
    <origin xyz="0 0.1 -0.1"/><axis xyz="0 1 0"/><limit lower="-1.5" upper="1.5" effort="80" velocity="10"/></joint>
  <joint name="logo_joint" type="fixed"><parent link="pelvis"/><child link="logo"/>
    <origin xyz="0.1 0 0"/><axis xyz="0 0 0"/></joint>
</robot>""".encode()

FREE_MJCF = b"""<mujoco model="biped">
  <worldbody>
    <body name="pelvis" pos="0 0 0.79">
      <freejoint name="floating_base_joint"/>
      <inertial pos="0 0 0" mass="5" diaginertia="0.05 0.05 0.05"/>
      <body name="thigh" pos="0 0.1 -0.1">
        <joint name="hip" axis="0 1 0" range="-1.5 1.5"/>
        <inertial pos="0 0 -0.2" mass="2" diaginertia="0.02 0.02 0.01"/>
      </body>
    </body>
  </worldbody>
</mujoco>"""


FREE_JOINT_MJCF = FREE_MJCF.replace(
    b'<freejoint name="floating_base_joint"/>',
    b'<joint name="floating_base_joint" type="free"/>',
)


def test_a_fixed_joint_with_a_zero_axis_imports_because_its_axis_is_never_used() -> (
    None
):
    data = FLOATING_URDF.replace(
        b'<joint name="float" type="floating">', b'<joint name="float" type="fixed">'
    )
    model = parse_robot(data)
    assert [j.name for j in model.moving_joints] == ["hip"]
    assert {j.name: j.kind for j in model.joints}["logo_joint"] == "fixed"


def test_a_moving_joint_with_a_zero_axis_is_still_refused() -> None:
    data = FLOATING_URDF.replace(b'<axis xyz="0 1 0"/>', b'<axis xyz="0 0 0"/>')
    with pytest.raises(RobotImportError, match="zero vector"):
        parse_robot(data, fix_floating_base=True)


@pytest.mark.parametrize("data", [FLOATING_URDF, FREE_MJCF, FREE_JOINT_MJCF])
def test_a_floating_base_is_refused_unless_pinned_and_the_refusal_names_the_option(
    data: bytes,
) -> None:
    with pytest.raises(RobotImportError, match="fix_floating_base"):
        parse_robot(data)


@pytest.mark.parametrize("data", [FLOATING_URDF, FREE_MJCF, FREE_JOINT_MJCF])
def test_a_pinned_base_stays_where_the_file_puts_it_and_the_model_says_so(
    data: bytes,
) -> None:
    model = parse_robot(data, fix_floating_base=True)
    assert [j.name for j in model.moving_joints] == ["hip"]
    assert any("pinned" in w and "cannot fall or walk" in w for w in model.warnings)
    tree = KinematicTree(model)
    _, pos = tree.link_poses(np.zeros(1), ("pelvis",))
    height = 0.9 if data is FLOATING_URDF else 0.79
    assert not any(
        j.kind != "fixed" and j.name == "floating_base_joint" for j in model.joints
    )
    assert pos[0, 0].numpy() == pytest.approx([0.0, 0.0, height], abs=1e-12)
    assert not tree.massless_bodies()


def test_only_the_base_can_be_pinned() -> None:
    nested_urdf = FLOATING_URDF.replace(
        b'type="revolute"><parent link="pelvis"/><child link="thigh"/>',
        b'type="floating"><parent link="pelvis"/><child link="thigh"/>',
    )
    with pytest.raises(RobotImportError, match="root link"):
        parse_robot(nested_urdf, fix_floating_base=True)
    nested_mjcf = FREE_MJCF.replace(
        b'<joint name="hip" axis="0 1 0" range="-1.5 1.5"/>', b"<freejoint/>"
    )
    with pytest.raises(RobotImportError, match="inside the robot"):
        parse_robot(nested_mjcf, fix_floating_base=True)


def _locked_and_full(
    locks_deg: dict[str, float],
) -> tuple[KinematicTree, np.ndarray, KinematicTree, list[int]]:
    model = load_builtin_robot("demo_arm_6dof")
    names = [j.name for j in model.moving_joints]
    reduced, report = lock_joints_for_run(model, locks_deg)
    assert [r["joint"] for r in report] == [n for n in names if n in locks_deg]
    q_full = np.zeros(model.dof)
    for name, deg in locks_deg.items():
        q_full[names.index(name)] = math.radians(deg)
    keep = [i for i, n in enumerate(names) if n not in locks_deg]
    return KinematicTree(model), q_full, KinematicTree(reduced), keep


def test_a_locked_joint_leaves_kinematics_mass_matrix_and_gravity_of_the_rest_unchanged() -> (
    None
):
    model = load_builtin_robot("demo_arm_6dof")
    names = [j.name for j in model.moving_joints]
    locks = {names[1]: 35.0, names[3]: -20.0}
    full, q_full, reduced, keep = _locked_and_full(locks)
    rng = np.random.default_rng(3)
    for _ in range(4):
        q_free = rng.uniform(-0.6, 0.6, len(keep))
        q = q_full.copy()
        q[keep] = q_free
        tool = model.default_tool_link()
        _, p_full = full.link_poses(q, (tool,))
        _, p_red = reduced.link_poses(q_free, (tool,))
        assert np.abs(p_full.numpy() - p_red.numpy()).max() < 1e-12
        m_full = full.mass_matrix(q)[0].numpy()[np.ix_(keep, keep)]
        assert np.abs(m_full - reduced.mass_matrix(q_free)[0].numpy()).max() < 1e-12
        g_full = full.gravity_torques(q)[0].numpy()[keep]
        assert np.abs(g_full - reduced.gravity_torques(q_free)[0].numpy()).max() < 1e-12


def test_free_joints_hold_every_other_joint_at_home_or_at_its_locked_value() -> None:
    model = load_builtin_robot("demo_arm_6dof")
    names = [j.name for j in model.moving_joints]
    reduced, report = lock_joints_for_run(
        model, {names[0]: 10.0}, free_joints=[names[4], names[5]]
    )
    assert [j.name for j in reduced.moving_joints] == [names[4], names[5]]
    held = {r["joint"]: r["position"] for r in report}
    assert held[names[0]] == pytest.approx(10.0)
    assert set(held) == set(names[:4])
    assert reduced.model_sha256 != model.model_sha256


@pytest.mark.parametrize(
    ("locked", "free", "message"),
    [
        ({"nope": 0.0}, None, "not a moving joint"),
        ({"elbow": 1.0e4}, None, "outside its limits"),
        (None, ["elbow", "nope"], "does not move"),
        ({"elbow": 0.0}, ["elbow"], "both free and locked"),
        (None, [], "leave at least one joint free"),
    ],
)
def test_locks_that_cannot_be_honoured_are_refused(
    locked: dict[str, float] | None, free: list[str] | None, message: str
) -> None:
    model = load_builtin_robot("demo_arm_6dof")
    assert "elbow" in [j.name for j in model.moving_joints]
    with pytest.raises(ValueError, match=message):
        lock_joints_for_run(model, locked, free)


@pytest.mark.parametrize(
    ("robot", "pose_deg"),
    [
        ("demo_arm_6dof", [0.0, 45.0, -100.0, 0.0, -35.0, 0.0]),
        ("demo_biped_12dof", [0.0, 5.0, -25.0, 50.0, -25.0, -5.0] * 2),
    ],
)
@pytest.mark.parametrize("payload_kg", [0.0, 1.0, 4.0])
def test_the_filters_hold_settles_coupled_joints_at_every_payload(
    robot: str, pose_deg: list[float], payload_kg: float
) -> None:
    """Joints that push on each other settle together, light or loaded, without ringing up."""
    from piginot.robotics.rigid_body import semi_implicit_euler_step
    from piginot.robotics.robot_runs import (
        _payload_tree,
        hold_torque,
    )

    model = load_builtin_robot(robot)
    tree = _payload_tree(model, model.default_tool_link(), (0.0, 0.0, 0.0))
    n = model.dof
    rng = np.random.default_rng(3)
    q_hold = np.radians(pose_deg)
    q = q_hold[None, :] + rng.uniform(-0.05, 0.05, (4, n))
    qd = rng.uniform(-1.0, 1.0, (4, n))
    away = []
    for _ in range(150):
        tau = hold_torque(
            tree,
            q,
            qd,
            q_hold,
            0.01,
            limits=np.full(n, 1.0e6),
            lightest_kg=0.0,
            expected_kg=payload_kg,
        )
        q_t, qd_t = semi_implicit_euler_step(
            tree, q, qd, tau, 0.01, payload_kg=payload_kg
        )
        q, qd = q_t.numpy(), qd_t.numpy()
        away.append(float(np.abs(q - q_hold).max()))
    assert max(away) < 0.15
    assert max(away[-20:]) < 5.0e-3 and float(np.abs(qd).max()) < 1.0e-2
