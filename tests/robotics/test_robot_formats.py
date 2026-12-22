"""The corners of URDF and MJCF: geometry, orientations, inertia from shapes, malformed files."""

from __future__ import annotations

import math

import numpy as np
import pytest

from piginot.robotics.rigid_body import KinematicTree
from piginot.robotics.robot_import import RobotImportError, parse_mjcf, parse_urdf
from piginot.robotics.robot_model import (
    Joint,
    Link,
    RobotModel,
    Transform,
    axis_angle_matrix,
    matrix_to_rpy,
    quat_to_matrix,
    rpy_to_matrix,
    solid_inertia,
)

SHAPES_MJCF = b"""<mujoco model="shapes">
  <compiler angle="radian" eulerseq="XYZ"/>
  <worldbody>
    <body name="a" pos="0 0 0.1" quat="0.9238795 0 0.3826834 0">
      <joint name="ja" axis="0 0 1"/>
      <geom type="box" size="0.05 0.02 0.01" density="2000"/>
      <geom type="sphere" size="0.03" pos="0.1 0 0" density="1000"/>
      <body name="b" pos="0.2 0 0" axisangle="1 0 0 0.4">
        <joint name="jb" axis="0 1 0" range="-1 1"/>
        <geom type="cylinder" size="0.02 0.05" euler="0.1 0.2 0.3"/>
        <geom type="ellipsoid" size="0.03 0.02 0.01" pos="0 0.05 0"/>
        <body name="c" pos="0 0 0.1" xyaxes="0 1 0 -1 0 0">
          <joint name="jc" type="slide" axis="1 0 0" range="0 0.05"/>
          <geom type="capsule" fromto="0 0 0 0 0.1 0" size="0.01"/>
          <body name="d" pos="0 0.1 0" zaxis="1 1 0">
            <joint name="jd" axis="0 0 1" armature="0.01"/>
            <geom type="box" fromto="0 0 0 0 0 0.05" size="0.01 0.02"/>
            <geom type="cylinder" fromto="0 0 0 0 0 -0.05" size="0.01"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


def test_mjcf_shapes_and_orientations_give_the_masses_and_inertias_mujoco_computes() -> (
    None
):
    model = parse_mjcf(SHAPES_MJCF)
    assert [j.name for j in model.moving_joints] == ["ja", "jb", "jc", "jd"]
    box_mass = 2000 * 0.1 * 0.04 * 0.02
    sphere_mass = 1000 * 4 / 3 * math.pi * 0.03**3
    assert model.link("a").inertial.mass_kg == pytest.approx(box_mass + sphere_mass)
    mujoco = pytest.importorskip("mujoco")
    mm = mujoco.MjModel.from_xml_string(SHAPES_MJCF.decode())
    mm.opt.gravity[:] = (0.0, 0.0, -9.80665)
    d = mujoco.MjData(mm)
    tree = KinematicTree(model)
    q = np.array([0.3, -0.2, 0.02, 0.7])
    d.qpos[:] = q
    mujoco.mj_forward(mm, d)
    m_ref = np.zeros((4, 4))
    mujoco.mj_fullM(mm, d, m_ref)
    assert np.allclose(tree.mass_matrix(q)[0].numpy(), m_ref, atol=1e-10)
    for name in ("a", "b", "c", "d"):
        bid = mujoco.mj_name2id(mm, mujoco.mjtObj.mjOBJ_BODY, name)
        assert model.link(name).inertial.mass_kg == pytest.approx(
            mm.body_mass[bid], rel=1e-9
        )
        _, pos = tree.link_poses(q, (name,))
        assert np.allclose(pos[0, 0].numpy(), d.xpos[bid], atol=1e-12)


def test_urdf_geometry_of_every_kind_is_kept_for_drawing() -> None:
    data = b"""<robot name="g">
      <link name="base"><visual><geometry><box size="0.1 0.2 0.3"/></geometry></visual></link>
      <link name="l1">
        <inertial><mass value="1"/><inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial>
        <collision><origin xyz="0 0 0.05"/><geometry><cylinder radius="0.02" length="0.1"/></geometry></collision>
      </link>
      <link name="l2">
        <inertial><mass value="1"/><inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial>
        <visual><geometry><sphere radius="0.03"/></geometry></visual>
        <visual><geometry><mesh filename="package://arm/l2.stl" scale="0.001 0.001 0.001"/></geometry></visual>
      </link>
      <joint name="j1" type="revolute"><parent link="base"/><child link="l1"/><axis xyz="0 0 1"/>
        <limit lower="-1" upper="1" effort="1" velocity="1"/></joint>
      <joint name="j2" type="prismatic"><parent link="l1"/><child link="l2"/><axis xyz="0 0 2"/>
        <limit lower="0" upper="0.1" effort="1" velocity="1"/><dynamics damping="1" friction="0.5"/></joint>
      <transmission name="t"/>
    </robot>"""
    model = parse_urdf(data)
    kinds = {g.kind for lk in model.links for g in lk.geometry}
    assert {"box", "cylinder", "sphere", "mesh"} <= kinds
    assert next(j for j in model.joints if j.name == "j2").axis == pytest.approx(
        (0.0, 0.0, 1.0)
    )
    assert any("transmission" in w for w in model.warnings)
    slider = next(j for j in model.joints if j.name == "j2")
    assert (slider.damping, slider.friction) == (1.0, 0.5)


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b"<robot name='r'><link", "well-formed"),
        (
            b"<robot name='r'><link name='a'><inertial><mass value='x'/></inertial></link></robot>",
            "number",
        ),
        (
            b"<robot name='r'><link name='a'/><link name='b'/><joint name='j' type='revolute'>"
            b"<parent link='a'/><child link='b'/><axis xyz='0 0 0'/>"
            b"<limit lower='-1' upper='1' effort='1' velocity='1'/></joint></robot>",
            "zero",
        ),
        (
            b"<robot name='r'><link name='a'/><link name='b'/><joint name='j' type='revolute'>"
            b"<parent link='a'/><child link='b'/><origin xyz='0 0'/>"
            b"<limit lower='-1' upper='1' effort='1' velocity='1'/></joint></robot>",
            "3 numbers",
        ),
        (
            b"<mujoco><worldbody><body name='b'><joint type='ball'/></body></worldbody></mujoco>",
            "ball",
        ),
        (
            b"<mujoco><worldbody><body name='b'><joint axis='0 0 1'/><inertial mass='1'/>"
            b"</body></worldbody></mujoco>",
            "diaginertia or fullinertia",
        ),
        (
            b"<mujoco><worldbody><body name='b'><joint axis='0 0 1'/>"
            b"<geom type='box' size='0.1 0.1'/></body></worldbody></mujoco>",
            "three half-sizes",
        ),
        (
            b"<mujoco><compiler eulerseq='xy'/><worldbody><body name='b' euler='0 0 0'>"
            b"<joint axis='0 0 1'/><geom size='0.1'/></body></worldbody></mujoco>",
            "eulerseq",
        ),
        (b"<mujoco><worldbody><frame/></worldbody></mujoco>", "frame"),
    ],
)
def test_malformed_files_are_refused_with_what_is_wrong(
    data: bytes, message: str
) -> None:
    with pytest.raises(RobotImportError, match=f"(?i){message}"):
        if data.startswith(b"<mujoco"):
            parse_mjcf(data)
        else:
            parse_urdf(data)


def test_mjcf_full_inertia_and_tendons_are_read_and_warned() -> None:
    data = b"""<mujoco><worldbody><body name="b">
      <joint name="j" axis="0 0 1"/>
      <inertial pos="0.1 0 0" mass="2" fullinertia="0.02 0.03 0.04 0.001 0 0"/>
    </body></worldbody><tendon><fixed name="t"/></tendon><equality><joint joint1="j"/></equality></mujoco>"""
    model = parse_mjcf(data)
    inertial = model.link("b").inertial
    assert inertial.mass_kg == 2.0 and inertial.com_m == pytest.approx((0.1, 0.0, 0.0))
    assert np.asarray(inertial.inertia_kg_m2)[0, 1] == pytest.approx(0.001)
    assert any("tendon" in w for w in model.warnings)
    assert any("equality" in w for w in model.warnings)


def _link(name: str) -> Link:
    return Link(name)


def _joint(name: str, parent: str, child: str) -> Joint:
    return Joint(name, "revolute", parent, child, Transform(), lower=-1.0, upper=1.0)


@pytest.mark.parametrize(
    ("links", "joints", "message"),
    [
        (("a", "a"), (), "link names must be unique"),
        (("a", "b"), (("j", "a", "x"),), "unknown link"),
        (
            ("a", "b", "c"),
            (("j", "a", "b"), ("j", "b", "c")),
            "joint names must be unique",
        ),
        (("a", "b", "c"), (("j1", "a", "c"), ("j2", "b", "c")), "more than one parent"),
        (("a", "b"), (("j", "b", "a"),), "base link cannot be the child"),
        (("a", "b", "c"), (("j", "a", "b"),), "single tree"),
        (
            ("a", "b", "c"),
            (("j1", "b", "c"), ("j2", "c", "b")),
            "more than one parent|cycle",
        ),
    ],
)
def test_a_robot_that_is_not_one_tree_is_refused(
    links: tuple[str, ...], joints: tuple[tuple[str, str, str], ...], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        RobotModel(
            "r", "a", tuple(_link(n) for n in links), tuple(_joint(*j) for j in joints)
        )


def test_rotation_helpers_agree_with_each_other() -> None:
    rpy = (0.3, -0.5, 1.1)
    r = rpy_to_matrix(rpy)
    assert matrix_to_rpy(r) == pytest.approx(rpy)
    axis = np.array([1.0, 2.0, 3.0]) / math.sqrt(14.0)
    angle = 0.8
    half = 0.5 * angle
    quat = (math.cos(half), *(math.sin(half) * axis))
    assert np.allclose(quat_to_matrix(quat), axis_angle_matrix(axis, angle))
    with pytest.raises(ValueError):
        axis_angle_matrix((0.0, 0.0, 0.0), 1.0)


@pytest.mark.parametrize(
    ("kind", "size"),
    [
        ("sphere", (0.1,)),
        ("cylinder", (0.05, 0.2)),
        ("capsule", (0.05, 0.2)),
        ("ellipsoid", (0.1, 0.05, 0.02)),
    ],
)
def test_primitive_inertias_match_a_monte_carlo_integral(
    kind: str, size: tuple[float, ...]
) -> None:
    mass, inertia = solid_inertia(kind, size, mass_kg=1.0)  # type: ignore[arg-type]
    rng = np.random.default_rng(0)
    if kind == "sphere":
        half = (size[0],) * 3
    elif kind == "cylinder":
        half = (size[0], size[0], size[1] / 2)
    elif kind == "capsule":
        half = (size[0], size[0], size[1] / 2 + size[0])
    else:
        half = size
    pts = rng.uniform(-1.0, 1.0, size=(400_000, 3)) * np.asarray(half)
    x, y, z = pts.T
    if kind == "sphere":
        inside = x * x + y * y + z * z <= size[0] ** 2
    elif kind == "cylinder":
        inside = (x * x + y * y <= size[0] ** 2) & (np.abs(z) <= size[1] / 2)
    elif kind == "capsule":
        r, h = size
        zc = np.clip(z, -h / 2, h / 2)
        inside = x * x + y * y + (z - zc) ** 2 <= r * r
    else:
        a, b, c = size
        inside = (x / a) ** 2 + (y / b) ** 2 + (z / c) ** 2 <= 1.0
    p = pts[inside]
    mc = np.array(
        [
            np.mean(p[:, 1] ** 2 + p[:, 2] ** 2),
            np.mean(p[:, 0] ** 2 + p[:, 2] ** 2),
            np.mean(p[:, 0] ** 2 + p[:, 1] ** 2),
        ]
    )
    assert mass == 1.0
    assert np.allclose(np.diag(inertia), mc, rtol=0.02)
