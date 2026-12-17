"""URDF and MJCF import into FormaMech's robot model: what is read, what is refused, what is warned."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from piginot.robotics.robot_import import (
    RobotImportError,
    load_builtin_robot,
    parse_mjcf,
    parse_robot,
    parse_urdf,
    summary_document,
)
from piginot.robotics.robot_model import (
    Inertial,
    RobotModel,
    solid_inertia,
    tetra_mesh_mass_properties,
)

BRANCH_URDF = b"""<?xml version="1.0"?>
<robot name="branchy">
  <link name="base"><inertial><mass value="5"/><inertia ixx="0.1" iyy="0.1" izz="0.1" ixy="0" ixz="0" iyz="0"/></inertial></link>
  <link name="slider"><inertial><origin xyz="0 0 0.05" rpy="0.1 0.2 0.3"/><mass value="1.2"/>
    <inertia ixx="0.01" iyy="0.02" izz="0.015" ixy="0.001" ixz="0" iyz="0.0005"/></inertial></link>
  <link name="bracket"><inertial><mass value="0.3"/><inertia ixx="0.001" iyy="0.001" izz="0.001" ixy="0" ixz="0" iyz="0"/></inertial></link>
  <link name="finger_a"><inertial><origin xyz="0.02 0 0"/><mass value="0.2"/><inertia ixx="1e-4" iyy="1e-4" izz="1e-4" ixy="0" ixz="0" iyz="0"/></inertial></link>
  <link name="finger_b"><inertial><origin xyz="0.02 0 0"/><mass value="0.2"/><inertia ixx="1e-4" iyy="1e-4" izz="1e-4" ixy="0" ixz="0" iyz="0"/></inertial></link>
  <joint name="slide" type="prismatic"><parent link="base"/><child link="slider"/><origin xyz="0 0 0.1"/>
    <axis xyz="0 0 1"/><limit lower="0" upper="0.3" effort="200" velocity="0.5"/><dynamics damping="2"/></joint>
  <joint name="fix" type="fixed"><parent link="slider"/><child link="bracket"/><origin xyz="0.1 0 0" rpy="0 0 0.5"/></joint>
  <joint name="ja" type="revolute"><parent link="bracket"/><child link="finger_a"/><origin xyz="0 0.03 0"/>
    <axis xyz="1 1 0"/><limit lower="-1" upper="1" effort="5" velocity="2"/></joint>
  <joint name="jb" type="continuous"><parent link="bracket"/><child link="finger_b"/><origin xyz="0 -0.03 0"/>
    <axis xyz="0 0 1"/><mimic joint="ja"/></joint>
</robot>
"""

ARM_MJCF = b"""<mujoco model="mj_arm">
  <compiler angle="degree" autolimits="true"/>
  <default><joint damping="0.3"/><default class="link"><geom type="capsule" size="0.03" density="1500"/></default></default>
  <worldbody>
    <body name="upper" pos="0 0 0.2" childclass="link">
      <joint name="j1" type="hinge" axis="0 0 1" range="-170 170"/>
      <geom fromto="0 0 0 0.3 0 0"/>
      <body name="fore" pos="0.3 0 0" euler="0 0 30">
        <joint name="j2" axis="0 1 0" range="-90 90" actuatorfrcrange="-40 40"/>
        <joint name="j3" type="slide" axis="1 0 0" range="0 0.1"/>
        <inertial pos="0.1 0 0" mass="1.0" diaginertia="0.01 0.01 0.002"/>
      </body>
    </body>
  </worldbody>
  <actuator><motor joint="j1" gear="50" ctrlrange="-1 1"/></actuator>
</mujoco>
"""


def test_the_demo_arm_ships_with_formamech_and_has_six_joints() -> None:
    model = load_builtin_robot("demo_arm_6dof")
    assert model.dof == 6
    assert model.default_tool_link() == "tool_tip"
    assert model.total_mass_kg == pytest.approx(17.7, abs=0.1)
    assert all(j.effort_limit is not None for j in model.moving_joints)
    summary = summary_document(model)
    assert summary["dof"] == 6 and summary["format"] == "urdf"


def test_a_urdf_with_a_slider_a_fixed_bracket_and_two_fingers_is_read_completely() -> (
    None
):
    model = parse_urdf(BRANCH_URDF, source_path="branchy.urdf")
    assert [j.name for j in model.moving_joints] == ["slide", "ja", "jb"]
    assert model.joint_order[0].kind == "prismatic"
    ja = next(j for j in model.joints if j.name == "ja")
    assert np.allclose(ja.axis, np.array([1.0, 1.0, 0.0]) / math.sqrt(2.0))
    jb = next(j for j in model.joints if j.name == "jb")
    assert jb.kind == "continuous" and jb.lower is None
    assert any("mimic" in w for w in model.warnings)
    lo, hi = model.joint_limits()
    assert lo[0] == 0.0 and hi[0] == 0.3 and math.isinf(hi[2])
    assert model.source.sha256 and model.source.format == "urdf"


def test_the_saved_model_round_trips_and_refuses_a_tampered_hash() -> None:
    model = parse_urdf(BRANCH_URDF)
    doc = json.loads(json.dumps(model.document()))
    again = RobotModel.from_document(doc)
    assert again.model_sha256 == model.model_sha256
    doc["links"][1]["inertial"]["mass_kg"] = 99.0
    with pytest.raises(ValueError, match="changed after it was written"):
        RobotModel.from_document(doc)


def test_an_mjcf_arm_reads_defaults_degrees_two_joint_bodies_and_actuator_limits() -> (
    None
):
    model = parse_mjcf(ARM_MJCF)
    names = [j.name for j in model.moving_joints]
    assert names == ["j1", "j2", "j3"]
    j1, j2, j3 = model.moving_joints
    assert j1.lower == pytest.approx(math.radians(-170.0))
    assert j1.damping == pytest.approx(0.3)
    assert j1.effort_limit == pytest.approx(50.0)  # gear x ctrlrange
    assert j2.effort_limit == pytest.approx(40.0)
    assert j3.kind == "prismatic" and j3.upper == pytest.approx(0.1)
    upper = model.link("upper")
    assert upper.inertial.source == "geoms" and upper.inertial.mass_kg > 0.0
    assert model.base_link == "world"


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b'<!DOCTYPE r [<!ENTITY x "y">]><robot name="r"/>', "DOCTYPE"),
        (
            b'<robot name="r"><link name="a"/><link name="b"/>'
            b'<joint name="j" type="floating"><parent link="a"/><child link="b"/></joint></robot>',
            "floating",
        ),
        (b'<robot name="r"><link name="a"/><link name="b"/></robot>', "root"),
        (
            b'<mujoco><worldbody><body name="b"><freejoint/><geom size="0.1"/></body>'
            b"</worldbody></mujoco>",
            "free",
        ),
        (b'<mujoco><include file="other.xml"/><worldbody/></mujoco>', "include"),
        (b"<sdf/>", "SDF"),
    ],
)
def test_files_formamech_cannot_import_faithfully_are_refused_with_a_reason(
    data: bytes, message: str
) -> None:
    with pytest.raises(RobotImportError, match=f"(?i){message}"):
        parse_robot(data)


def test_a_mesh_only_mjcf_body_is_imported_without_mass_and_says_so() -> None:
    data = (
        b'<mujoco><asset><mesh name="m" file="m.stl"/></asset><worldbody>'
        b'<body name="b"><joint name="j" axis="0 0 1"/><geom type="mesh" mesh="m"/></body>'
        b"</worldbody></mujoco>"
    )
    model = parse_mjcf(data)
    assert model.link("b").inertial.source == "none"
    assert any("mass" in w.lower() for w in model.warnings)


def test_box_inertia_matches_the_textbook_and_a_tet_mesh_of_the_box_agrees() -> None:
    a, b, c, rho = 0.2, 0.1, 0.05, 2700.0
    box_mass, box_inertia = solid_inertia("box", (a, b, c), density_kg_m3=rho)
    m = rho * a * b * c
    assert box_mass == pytest.approx(m)
    assert np.allclose(
        np.diag(box_inertia),
        m / 12 * np.array([b * b + c * c, a * a + c * c, a * a + b * b]),
    )
    # Six tetrahedra filling the same box.
    corners = np.array(
        [[x, y, z] for z in (0.0, c) for y in (0.0, b) for x in (0.0, a)],
        dtype=np.float64,
    )
    tets = np.array(
        [
            [0, 1, 3, 7],
            [0, 1, 7, 5],
            [0, 5, 7, 4],
            [0, 3, 2, 7],
            [0, 2, 6, 7],
            [0, 6, 4, 7],
        ]
    )
    vol, mass, com, inertia = tetra_mesh_mass_properties(corners, tets, rho)
    assert vol == pytest.approx(a * b * c)
    assert mass == pytest.approx(m)
    assert np.allclose(com, [a / 2, b / 2, c / 2])
    assert np.allclose(inertia, box_inertia, atol=1e-12)


def test_an_inertia_that_breaks_the_triangle_inequality_is_refused() -> None:
    with pytest.raises(ValueError):
        Inertial(
            1.0, (0.0, 0.0, 0.0), ((1.0, 0, 0), (0, 0.1, 0), (0, 0, 0.1)), "explicit"
        )
