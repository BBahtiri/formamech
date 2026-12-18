"""URDF, MJCF and OpenUSD exports of a robot and its part, checked by reading them back."""

from __future__ import annotations

import math
import struct
from pathlib import Path

import numpy as np
import pytest

from piginot.fem.interface_stiffness_3d import interface_stiffness_6x6
from piginot.geometry.mesh3d import make_brick_tet10_mesh
from piginot.robotics.newton_scenarios import part_arrays_from_mesh
from piginot.robotics.rigid_body import KinematicTree
from piginot.robotics.robot_export import (
    PartSurface,
    boundary_stl,
    dynamics_round_trip,
    export_robot_files,
    quat_wxyz,
    spring_set,
    write_mjcf,
    write_urdf,
    write_usda,
)
from piginot.robotics.robot_import import load_builtin_robot, parse_mjcf, parse_urdf
from piginot.robotics.robot_model import (
    RobotModel,
    axis_angle_matrix,
    quat_to_matrix,
)
from piginot.robotics.robot_runs import (
    mount_part,
    part_compliance_from_stiffness,
    part_only_model,
)
from tests.robotics.test_robot_import import ARM_MJCF, BRANCH_URDF


def _finger(e_mod: float = 25.0) -> tuple[RobotModel, PartSurface]:
    """A compliant 60 x 12 x 8 mm finger hung on a fixed mount."""
    mesh = make_brick_tet10_mesh(60.0, 12.0, 8.0, 10, 2, 2)
    stiff = interface_stiffness_6x6(
        mesh,
        held_faces={"x_min": ("x", "y", "z")},
        interface_faces=("x_max",),
        youngs_modulus_mpa=e_mod,
        poisson_ratio=0.45,
    )
    compliance = part_compliance_from_stiffness(
        stiff.document(), stiffness_sha256="test"
    )
    nodes, tets, tris = part_arrays_from_mesh(mesh)
    model, _ = mount_part(
        part_only_model("finger"),
        nodes_mm=nodes,
        tets=tets,
        density_kg_m3=1200.0,
        parent_link="mount",
        compliance=compliance,
    )
    return model, PartSurface(nodes, tris)


@pytest.mark.parametrize(
    "model",
    [
        load_builtin_robot("demo_arm_6dof"),
        parse_urdf(BRANCH_URDF),
        parse_mjcf(ARM_MJCF),
    ],
    ids=["demo_arm", "branch_urdf", "arm_mjcf"],
)
def test_urdf_and_mjcf_carry_the_dynamics_to_round_off(model: RobotModel) -> None:
    urdf, _ = write_urdf(model)
    mjcf, _, springs = write_mjcf(model)
    assert springs is None
    for reread in (parse_urdf(urdf), parse_mjcf(mjcf)):
        check = dynamics_round_trip(model, reread)
        assert check["ok"]
        assert check["mass_matrix_max_rel_diff"] < 1e-10
        assert check["gravity_torque_max_rel_diff"] < 1e-10
        assert [j.name for j in reread.moving_joints] == [
            j.name for j in model.moving_joints
        ]
        for a, b in zip(model.moving_joints, reread.moving_joints, strict=True):
            assert a.lower == pytest.approx(b.lower)
            assert a.upper == pytest.approx(b.upper)


def test_mujoco_reads_the_mjcf_with_the_same_mass_matrix() -> None:
    mujoco = pytest.importorskip("mujoco")
    model = load_builtin_robot("demo_arm_6dof")
    mjcf, _, _ = write_mjcf(model)
    mm = mujoco.MjModel.from_xml_string(mjcf.decode("utf-8"))
    assert mm.nu == model.dof  # one motor per joint with an effort limit
    assert mm.opt.gravity[2] == pytest.approx(-9.80665)
    tree = KinematicTree(model)
    rng = np.random.default_rng(3)
    lo, hi = model.joint_limits()
    for _ in range(4):
        q = lo + (hi - lo) * rng.random(model.dof)
        data = mujoco.MjData(mm)
        data.qpos[:] = q
        mujoco.mj_forward(mm, data)
        full = np.zeros((mm.nv, mm.nv))
        mujoco.mj_fullM(mm, data, full)
        ours = tree.mass_matrix(q).detach().numpy().reshape(model.dof, model.dof)
        assert np.allclose(full, ours, rtol=1e-9, atol=1e-12)
        bias = data.qfrc_bias
        assert np.allclose(
            bias, tree.gravity_torques(q).detach().numpy().reshape(-1), atol=1e-9
        )


def test_a_compliant_part_sags_in_mujoco_exactly_as_its_springs_say() -> None:
    mujoco = pytest.importorskip("mujoco")
    model, surface = _finger()
    mjcf, notes, springs = write_mjcf(model, mesh_files={}, damping_ratio=0.3)
    assert springs is not None and not notes
    mm = mujoco.MjModel.from_xml_string(mjcf.decode("utf-8"))
    assert mm.opt.timestep == pytest.approx(springs.timestep_s)
    # Semi-implicit Euler is stable for omega dt < 2; the export keeps a factor of two.
    assert 2.0 * math.pi * springs.highest_frequency_hz * mm.opt.timestep <= 1.0 + 1e-12
    data = mujoco.MjData(mm)
    for _ in range(int(1.5 / mm.opt.timestep)):
        mujoco.mj_step(mm, data)
    assert np.max(np.abs(data.qvel)) < 1e-9
    part = model.link("formamech_part")
    compliance = model.mounted_parts[0].compliance
    assert compliance is not None
    force = np.array([0.0, 0.0, -9.80665 * part.inertial.mass_kg])
    moment = np.cross(
        np.asarray(part.inertial.com_m) - np.asarray(compliance.elastic_center_m), force
    )
    expected = np.concatenate(
        [
            np.asarray(compliance.translation_axes)
            @ force
            / compliance.translation_stiffness_n_per_m,
            np.asarray(compliance.rotation_axes)
            @ moment
            / compliance.rotation_stiffness_nm_per_rad,
        ]
    )
    assert np.allclose(data.qpos, expected, rtol=1e-6, atol=1e-12)
    assert np.max(np.abs(expected)) > 1e-5  # a soft finger visibly sags


def test_the_urdf_says_it_cannot_carry_the_springs_and_writes_a_fixed_mount() -> None:
    model, _ = _finger()
    urdf, notes = write_urdf(model)
    assert b'type="fixed"' in urdf
    assert any("no joint springs" in n for n in notes)
    check = dynamics_round_trip(model, parse_urdf(urdf))
    assert check["ok"] and check["mass_properties_max_rel_diff"] < 1e-10


def test_the_export_writes_every_format_with_hashes_and_the_part_mesh(
    tmp_path: Path,
) -> None:
    robot = load_builtin_robot("demo_arm_6dof")
    finger, surface = _finger(e_mod=2000.0)
    part = finger.mounted_parts[0]
    nodes, tets = surface.nodes_mm, None
    mesh = make_brick_tet10_mesh(60.0, 12.0, 8.0, 10, 2, 2)
    nodes, tets, _ = part_arrays_from_mesh(mesh)
    model, _ = mount_part(
        robot,
        nodes_mm=nodes,
        tets=tets,
        density_kg_m3=1200.0,
        compliance=part.compliance,
    )
    manifest = export_robot_files(model, tmp_path, part_surface=surface)
    paths = {f["format"]: tmp_path / f["path"] for f in manifest["files"]}
    assert set(paths) == {"stl", "urdf", "mjcf", "usd"}
    assert manifest["model_sha256"] == model.model_sha256
    assert manifest["checks"]["urdf"]["mass_matrix_max_rel_diff"] < 1e-10
    assert manifest["checks"]["mjcf"]["mass_matrix_max_rel_diff"] < 1e-10
    assert manifest["compliance"]["part_link"] == "formamech_part"
    stl = paths["stl"].read_bytes()
    (count,) = struct.unpack("<I", stl[80:84])
    assert count == len(surface.triangles) and len(stl) == 84 + 50 * count
    assert b"meshes/formamech_part.stl" in paths["urdf"].read_bytes()
    assert (tmp_path / "formamech_demo_arm.export.json").is_file()
    with pytest.raises(ValueError, match="formats"):
        export_robot_files(model, tmp_path, formats=("step",))


def test_the_usd_stage_has_physics_bodies_and_consistent_joints() -> None:
    usd = pytest.importorskip("pxr.Usd")
    usd_physics = pytest.importorskip("pxr.UsdPhysics")
    usd_geom = pytest.importorskip("pxr.UsdGeom")
    sdf = pytest.importorskip("pxr.Sdf")
    robot = load_builtin_robot("demo_arm_6dof")
    data, notes, summary = write_usda(robot)
    assert summary["bodies"] == 7  # the tool tip frame is merged into the flange body
    assert any("merged" in n for n in notes)
    layer = sdf.Layer.CreateAnonymous(".usda")
    assert layer.ImportFromString(data.decode("utf-8"))
    stage = usd.Stage.Open(layer)
    assert stage.GetDefaultPrim().HasAPI(usd_physics.ArticulationRootAPI)
    total = sum(
        usd_physics.MassAPI(p).GetMassAttr().Get()
        for p in stage.Traverse()
        if p.HasAPI(usd_physics.MassAPI)
    )
    assert total == pytest.approx(robot.total_mass_kg, rel=1e-6)
    cache = usd_geom.XformCache()
    by_name = {j.name: j for j in robot.joints}
    revolute = 0
    for prim in stage.Traverse():
        if not prim.IsA(usd_physics.Joint) or prim.GetName() == "world_fixed":
            continue
        joint = usd_physics.Joint(prim)
        frames = []
        for rel, pos, rot in (
            (joint.GetBody0Rel(), joint.GetLocalPos0Attr(), joint.GetLocalRot0Attr()),
            (joint.GetBody1Rel(), joint.GetLocalPos1Attr(), joint.GetLocalRot1Attr()),
        ):
            body = stage.GetPrimAtPath(rel.GetTargets()[0])
            world = cache.GetLocalToWorldTransform(body)
            q = rot.Get()
            r_local = quat_to_matrix([q.GetReal(), *q.GetImaginary()])
            r_body = np.array(world.ExtractRotationMatrix()).T
            frames.append((np.array(world.Transform(pos.Get())), r_body @ r_local))
        assert np.allclose(frames[0][0], frames[1][0], atol=1e-6)
        assert np.allclose(frames[0][1], frames[1][1], atol=1e-6)
        if prim.IsA(usd_physics.RevoluteJoint):
            revolute += 1
            src = by_name[prim.GetName()]
            rev = usd_physics.RevoluteJoint(prim)
            assert rev.GetLowerLimitAttr().Get() == pytest.approx(
                math.degrees(src.lower), rel=1e-6
            )
            # The joint's X axis in the world is the model's joint axis at the home pose.
            poses = {robot.base_link: np.eye(3)}
            for j in robot.joint_order:
                poses[j.child] = poses[j.parent] @ j.origin.r
            world_axis = poses[src.child] @ np.asarray(src.axis)
            assert np.allclose(frames[1][1][:, 0], world_axis, atol=1e-6)
    assert revolute == robot.dof


def test_a_compliant_part_becomes_a_six_axis_drive_in_usd(tmp_path: Path) -> None:
    usd = pytest.importorskip("pxr.Usd")
    usd_physics = pytest.importorskip("pxr.UsdPhysics")
    usd_geom = pytest.importorskip("pxr.UsdGeom")
    sdf = pytest.importorskip("pxr.Sdf")
    model, surface = _finger()
    manifest = export_robot_files(
        model, tmp_path, formats=("usd",), part_surface=surface
    )
    summary = manifest["checks"]["usd"]
    data = (tmp_path / "finger.usda").read_bytes()
    layer = sdf.Layer.CreateAnonymous(".usda")
    assert layer.ImportFromString(data.decode("utf-8"))
    stage = usd.Stage.Open(layer)
    joint = stage.GetPrimAtPath("/Robot/joints/formamech_part_mount")
    assert joint.GetTypeName() == "PhysicsJoint"
    springs = spring_set(
        model.mounted_parts[0].compliance,  # type: ignore[arg-type]
        model.link("formamech_part").inertial,
        0.05,
    )
    rot = usd_physics.DriveAPI(joint, "rotX").GetStiffnessAttr().Get()
    assert rot == pytest.approx(springs.hinge_k[0] * math.pi / 180.0, rel=1e-6)
    assert summary["part_drive_translation_offdiagonal_rel"] < 0.05
    mesh = [p for p in stage.Traverse() if p.GetTypeName() == "Mesh"]
    assert len(mesh) == 1
    assert len(usd_geom.Mesh(mesh[0]).GetFaceVertexCountsAttr().Get()) == len(
        surface.triangles
    )


def test_quaternions_and_stl_helpers() -> None:
    rng = np.random.default_rng(1)
    for _ in range(20):
        axis = rng.normal(size=3)
        r = axis_angle_matrix(
            axis / np.linalg.norm(axis), float(rng.uniform(-3.1, 3.1))
        )
        assert np.allclose(quat_to_matrix(quat_wxyz(r)), r, atol=1e-12)
    for r in (
        np.diag([1.0, -1.0, -1.0]),
        np.diag([-1.0, 1.0, -1.0]),
        np.diag([-1.0, -1.0, 1.0]),
    ):
        assert np.allclose(quat_to_matrix(quat_wxyz(r)), r, atol=1e-12)
    stl = boundary_stl(np.eye(3), np.array([[0, 1, 2]]), "tri")
    normal = struct.unpack("<3f", stl[84:96])
    assert np.allclose(normal, np.ones(3) / math.sqrt(3.0), atol=1e-6)
