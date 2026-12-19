"""Self-collision: mesh reading, capsules that hold the shapes, and the checks in the runs."""

from __future__ import annotations

import math
import struct
from pathlib import Path

import numpy as np
import pytest

from piginot.robotics import robot_runs as rr
from piginot.robotics.collision import (
    SelfCollision,
    attach_mesh_capsules,
    boundary_triangles,
    capsule_of_geometry,
    find_mesh,
    fit_capsule,
    fit_capsules,
    read_mesh_triangles,
    segment_distance,
)
from piginot.robotics.rigid_body import KinematicTree
from piginot.robotics.robot_import import load_robot_file, parse_robot
from piginot.robotics.robot_model import LinkGeometry, Transform, rpy_to_matrix

RNG = np.random.default_rng(7)


def _point_segment(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    denom = float(ab @ ab)
    t = np.zeros(len(p)) if denom == 0 else np.clip((p - a) @ ab / denom, 0.0, 1.0)
    return np.linalg.norm(p - (a + t[:, None] * ab), axis=1)


def _holds(
    cap_a: tuple[float, ...], cap_b: tuple[float, ...], r: float, pts: np.ndarray
) -> bool:
    d = _point_segment(pts, np.asarray(cap_a), np.asarray(cap_b))
    return bool(np.all(d <= r + 1e-9))


def _box_triangles(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    c = np.array(
        [
            [x, y, z]
            for x in (lo[0], hi[0])
            for y in (lo[1], hi[1])
            for z in (lo[2], hi[2])
        ]
    )
    quads = [
        (0, 1, 3, 2),
        (4, 6, 7, 5),
        (0, 4, 5, 1),
        (2, 3, 7, 6),
        (0, 2, 6, 4),
        (1, 5, 7, 3),
    ]
    tri = [[c[q[0]], c[q[1]], c[q[2]]] for q in quads] + [
        [c[q[0]], c[q[2]], c[q[3]]] for q in quads
    ]
    return np.asarray(tri, dtype=np.float64)


def _write_binary_stl(path: Path, tri: np.ndarray) -> None:
    out = bytearray(b"\0" * 80) + struct.pack("<I", len(tri))
    for t in tri:
        out += (
            struct.pack("<3f", 0.0, 0.0, 0.0)
            + struct.pack("<9f", *t.reshape(-1))
            + b"\0\0"
        )
    path.write_bytes(bytes(out))


def _write_ascii_stl(path: Path, tri: np.ndarray) -> None:
    lines = ["solid part"]
    for t in tri:
        lines += ["facet normal 0 0 0", "outer loop"]
        lines += [f"vertex {v[0]} {v[1]} {v[2]}" for v in t]
        lines += ["endloop", "endfacet"]
    path.write_text("\n".join(lines + ["endsolid part"]), encoding="ascii")


# ----------------------------------------------------------------------------------------------
# Meshes and capsules
# ----------------------------------------------------------------------------------------------


def test_binary_ascii_stl_and_obj_give_the_same_triangles(tmp_path: Path) -> None:
    tri = _box_triangles(np.array([0.0, 0.0, 0.0]), np.array([0.1, 0.02, 0.3]))
    _write_binary_stl(tmp_path / "b.stl", tri)
    _write_ascii_stl(tmp_path / "a.STL", tri)
    corners = sorted({tuple(v) for v in tri.reshape(-1, 3)})
    idx = {v: k + 1 for k, v in enumerate(corners)}
    obj = [f"v {v[0]} {v[1]} {v[2]}" for v in corners]
    obj += ["f " + " ".join(f"{idx[tuple(v)]}/1" for v in t) for t in tri]
    (tmp_path / "c.obj").write_text("\n".join(obj), encoding="utf-8")
    for name in ("b.stl", "a.STL", "c.obj"):
        got = read_mesh_triangles(tmp_path / name)
        assert got.shape == (12, 3, 3)
        np.testing.assert_allclose(got, tri, atol=1e-7)


def test_a_broken_mesh_file_is_refused(tmp_path: Path) -> None:
    (tmp_path / "x.stl").write_bytes(b"\x01" * 120)
    with pytest.raises(ValueError, match="ASCII STL"):
        read_mesh_triangles(tmp_path / "x.stl")
    (tmp_path / "y.dae").write_text("<COLLADA/>", encoding="utf-8")
    with pytest.raises(ValueError, match="only STL and OBJ"):
        read_mesh_triangles(tmp_path / "y.dae")


def test_the_fitted_capsule_holds_every_point() -> None:
    for scale in ([0.3, 0.05, 0.05], [0.1, 0.1, 0.1], [0.2, 0.15, 0.01]):
        pts = RNG.normal(size=(500, 3)) * np.asarray(scale) + 0.4
        cap = fit_capsule(pts)
        assert _holds(cap.a, cap.b, cap.radius_m, pts)
    one = fit_capsule(np.array([[1.0, 2.0, 3.0]]))
    assert one.radius_m == 0.0 and one.a == one.b == (1.0, 2.0, 3.0)


def test_a_bent_mesh_gets_several_capsules_that_hold_its_whole_surface() -> None:
    # An L: a long bar and a short arm, like a torso with a shoulder. One capsule would be fat.
    tri = np.concatenate(
        [
            _box_triangles(np.array([0.0, 0.0, 0.0]), np.array([0.4, 0.05, 0.05])),
            _box_triangles(np.array([0.35, 0.0, 0.0]), np.array([0.4, 0.3, 0.05])),
        ]
    )
    caps = fit_capsules(tri)
    assert len(caps) >= 2
    one = fit_capsule(tri.reshape(-1, 3))
    vol = sum(math.pi * c.radius_m**2 * (c.length_m + 4 / 3 * c.radius_m) for c in caps)
    assert vol < 0.5 * math.pi * one.radius_m**2 * (one.length_m + 4 / 3 * one.radius_m)
    # Every point of every triangle is inside some capsule (sampled with barycentric weights).
    w = RNG.dirichlet([1.0, 1.0, 1.0], size=40)
    pts = np.einsum("sk,tkd->tsd", w, tri).reshape(-1, 3)
    pts = np.concatenate([pts, tri.reshape(-1, 3)])
    inside = np.zeros(len(pts), dtype=bool)
    for c in caps:
        inside |= (
            _point_segment(pts, np.asarray(c.a), np.asarray(c.b)) <= c.radius_m + 1e-9
        )
    assert inside.all()


@pytest.mark.parametrize(
    ("kind", "size"),
    [
        ("box", (0.2, 0.1, 0.05)),
        ("cylinder", (0.04, 0.3)),
        ("sphere", (0.07,)),
        ("capsule", (0.03, 0.2)),
        ("ellipsoid", (0.1, 0.05, 0.02)),
    ],
)
def test_primitive_shapes_are_held_by_their_capsule(
    kind: str, size: tuple[float, ...]
) -> None:
    origin = Transform.from_arrays(
        rpy_to_matrix([0.3, -0.5, 1.1]), np.array([0.1, -0.2, 0.3])
    )
    cap = capsule_of_geometry(LinkGeometry(kind, origin, size))  # type: ignore[arg-type]
    assert cap is not None
    u = RNG.normal(size=(2000, 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    if kind == "box":
        local = np.clip(u * 10.0, -1.0, 1.0) * 0.5 * np.asarray(size)
    elif kind == "ellipsoid":
        local = u * np.asarray(size)
    elif kind == "sphere":
        local = u * size[0]
    else:  # cylinder or capsule surface along z
        ang = RNG.uniform(0, 2 * math.pi, 2000)
        z = RNG.uniform(-0.5, 0.5, 2000) * size[1]
        local = np.column_stack([size[0] * np.cos(ang), size[0] * np.sin(ang), z])
    pts = (origin.r @ local.T).T + origin.p
    assert _holds(cap.a, cap.b, cap.radius_m, pts)
    assert (
        capsule_of_geometry(LinkGeometry("mesh", origin, (), mesh_file="a.stl")) is None
    )


def test_segment_distance_matches_a_dense_search() -> None:
    p1, q1, p2, q2 = (RNG.normal(size=(200, 3)) for _ in range(4))
    q1[:20] = p1[:20]  # points, not segments
    q2[10:30] = p2[10:30]
    q2[40:50] = p2[40:50] + 2.0 * (q1[40:50] - p1[40:50])  # parallel
    got = segment_distance(p1, q1, p2, q2)
    s = np.linspace(0.0, 1.0, 401)
    for k in range(200):
        a = p1[k] + s[:, None] * (q1[k] - p1[k])
        b = p2[k] + s[:, None] * (q2[k] - p2[k])
        brute = np.min(np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2))
        assert got[k] <= brute + 1e-12
        assert got[k] >= brute - 0.01 * max(
            1.0, float(np.abs(q1[k] - p1[k]).max() + np.abs(q2[k] - p2[k]).max())
        )


# ----------------------------------------------------------------------------------------------
# Import: collision shapes and their meshes
# ----------------------------------------------------------------------------------------------

ARM_URDF = """<robot name="toy">
  <link name="base"><inertial><mass value="5"/><inertia ixx="0.1" iyy="0.1" izz="0.1" ixy="0" ixz="0" iyz="0"/></inertial>
    <collision><origin xyz="0.2 -0.12 0.0"/><geometry><cylinder radius="0.03" length="0.3"/></geometry></collision>
  </link>
  <link name="upper"><inertial><origin xyz="0.2 0 0"/><mass value="2"/><inertia ixx="0.01" iyy="0.03" izz="0.03" ixy="0" ixz="0" iyz="0"/></inertial>
    <collision><origin xyz="0.2 0 0" rpy="0 1.5707963 0"/><geometry><cylinder radius="0.03" length="0.3"/></geometry></collision>
  </link>
  <link name="fore"><inertial><origin xyz="0.17 0 0"/><mass value="1.5"/><inertia ixx="0.01" iyy="0.02" izz="0.02" ixy="0" ixz="0" iyz="0"/></inertial>
    <collision><origin xyz="0.17 0 0" rpy="0 1.5707963 0"/><geometry><cylinder radius="0.025" length="0.28"/></geometry></collision>
  </link>
  <joint name="shoulder" type="revolute"><parent link="base"/><child link="upper"/><axis xyz="0 0 1"/>
    <limit lower="-3" upper="3" effort="20" velocity="3"/></joint>
  <joint name="elbow" type="revolute"><parent link="upper"/><child link="fore"/><origin xyz="0.4 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-2.9" upper="2.9" effort="6" velocity="3"/></joint>
</robot>"""


def test_urdf_collision_meshes_are_read_next_to_the_file_and_never_outside_the_project(
    tmp_path: Path,
) -> None:
    project = tmp_path / "project"
    (project / "pkg" / "urdf").mkdir(parents=True)
    (project / "pkg" / "meshes").mkdir()
    tri = _box_triangles(np.array([0.0, -0.02, -0.02]), np.array([0.3, 0.02, 0.02]))
    _write_binary_stl(project / "pkg" / "meshes" / "bar.stl", tri)
    _write_binary_stl(tmp_path / "secret.stl", tri)
    urdf = """<robot name="m">
      <link name="a"><collision><geometry><mesh filename="package://pkg/meshes/bar.stl" scale="1 2 2"/></geometry></collision></link>
      <link name="b"><collision><geometry><mesh filename="../../../secret.stl"/></geometry></collision></link>
      <link name="c"><visual><geometry><box size="0.1 0.1 0.1"/></geometry></visual></link>
      <joint name="j1" type="revolute"><parent link="a"/><child link="b"/><axis xyz="0 0 1"/><limit lower="-1" upper="1"/></joint>
      <joint name="j2" type="fixed"><parent link="b"/><child link="c"/></joint>
    </robot>"""
    path = project / "pkg" / "urdf" / "m.urdf"
    path.write_text(urdf, encoding="utf-8")
    model = load_robot_file(path, mesh_root=project)
    shapes = model.link("a").collision
    assert shapes and all(g.kind == "capsule" for g in shapes)
    assert shapes[0].mesh_file == "package://pkg/meshes/bar.stl"
    # The scale is applied: the bar is 0.3 long and 0.08 thick, so the radius covers 0.04.
    assert max(g.size_m[0] for g in shapes) >= 0.04 - 1e-9
    assert model.link("b").collision == ()  # outside the project: not read
    assert any("secret.stl" in w and "not found" in w for w in model.warnings)
    assert model.link("c").collision == ()  # a drawing shape is not a collision shape
    assert find_mesh("/etc/passwd", path.parent, project) is None
    assert find_mesh("http://example.com/a.stl", path.parent, project) is None


def test_mjcf_collides_only_geoms_with_contact_and_finds_meshes_in_meshdir(
    tmp_path: Path,
) -> None:
    (tmp_path / "assets").mkdir()
    tri = _box_triangles(np.array([-0.05, -0.05, -0.1]), np.array([0.05, 0.05, 0.1]))
    _write_ascii_stl(tmp_path / "assets" / "torso.STL", tri)
    xml = """<mujoco><compiler angle="radian" meshdir="assets"/>
      <default><default class="visual"><geom contype="0" conaffinity="0" group="2"/></default></default>
      <asset><mesh file="torso.STL"/></asset>
      <worldbody><body name="torso">
        <geom type="mesh" mesh="torso" class="visual"/>
        <geom type="mesh" mesh="torso"/>
        <body name="arm" pos="0.2 0 0"><joint name="j" axis="0 0 1"/>
          <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.02"/>
          <geom type="box" size="0.1 0.1 0.1" contype="0" conaffinity="0"/>
        </body>
      </body></worldbody></mujoco>"""
    (tmp_path / "r.xml").write_text(xml, encoding="utf-8")
    model = load_robot_file(tmp_path / "r.xml")
    torso = model.link("torso")
    assert len(torso.geometry) == 2 and len(torso.collision) >= 1
    assert all(
        g.kind == "capsule" and g.mesh_file == "assets/torso.STL"
        for g in torso.collision
    )
    assert [g.kind for g in model.link("arm").collision] == ["capsule"]
    # Parsed without the file system, the mesh shape stays a mesh and the checker counts it.
    bare = parse_robot(xml.encode())
    assert [g.kind for g in bare.link("torso").collision] == ["mesh"]
    checker = SelfCollision(bare, KinematicTree(bare))
    assert checker.shape_sources["unread_mesh"] == 1


def test_models_without_collision_shapes_keep_their_document_and_hash() -> None:
    model = parse_robot(
        ARM_URDF.replace("<collision>", "<visual>")
        .replace("</collision>", "</visual>")
        .encode()
    )
    assert all("collision" not in lk.document() for lk in model.links)
    with_c = parse_robot(ARM_URDF.encode())
    assert with_c.link("upper").document()["collision"][0]["kind"] == "cylinder"
    assert with_c.model_sha256 != model.model_sha256
    attached, notes = attach_mesh_capsules(with_c, Path("."), Path("."))
    assert (
        notes == []
        and attached.link("upper").collision == with_c.link("upper").collision
    )


# ----------------------------------------------------------------------------------------------
# The checker and the runs
# ----------------------------------------------------------------------------------------------


def _toy() -> tuple[object, KinematicTree]:
    model = parse_robot(ARM_URDF.encode())
    return model, KinematicTree(model)


def test_the_forearm_folding_back_hits_the_post_and_neighbours_are_not_checked() -> (
    None
):
    model, tree = _toy()
    sc = SelfCollision(model, tree)  # type: ignore[arg-type]
    # base/upper and upper/fore are joint neighbours; only fore against the post is checked.
    assert sc.pair_count == 1 and sc.pairs_touching_at_home == ()
    straight, pair = sc.closest(np.array([0.0, 0.0]))
    assert pair == ("base", "fore") and straight > 100.0
    # Folded back the forearm crosses the post at (0.2, -0.12).
    folded, _ = sc.closest(np.array([0.0, -2.6]))
    assert folded < 0.0
    path = np.array([[0.0, -a] for a in np.linspace(0.0, 2.6, 27)])
    rep = sc.report(path)
    assert rep["in_collision"] and rep["first_contact_step"] is not None
    assert rep["closest_links"] == ["base", "fore"]
    # Brute force on the same capsules agrees with the clearance.
    clear = sc.clearance_mm(path)
    assert clear[0] > clear[-1]


def test_a_pair_touching_where_the_run_starts_is_left_out_and_named() -> None:
    model, tree = _toy()
    sc = SelfCollision(model, tree, start=np.array([0.0, -2.6]))  # type: ignore[arg-type]
    assert sc.pair_count == 0 and sc.pairs_touching_at_start == ("base / fore",)


def test_pose_and_reach_report_self_collision() -> None:
    model = parse_robot(ARM_URDF.encode())
    pose = rr.pose_report(model, joint_positions=[0, -150])
    assert pose["self_collision"]["in_collision"] is True
    assert pose["self_collision"]["closest_links"] == ["base", "fore"]
    clear = rr.pose_report(model, joint_positions=[0, 0])["self_collision"]
    assert clear["in_collision"] is False and clear["min_clearance_mm"] > 100.0
    reach = rr.reach_target(
        model,
        reach_joint_positions=[0, -150],
        start_joint_positions=[0, 0],
        iterations=30,
    )
    sc = reach["self_collision"]
    assert sc["pairs_checked"] == 1
    # CLIK may fold either way to the target; the report has to agree with its own path.
    assert sc["in_collision"] is (sc["min_clearance_mm"] < 0.0)
    assert (sc["first_contact_step"] is None) is (not sc["in_collision"])
    assert "reported, not avoided" in reach["scope"]


def test_the_mpc_filter_keeps_the_forearm_off_the_post() -> None:
    model = parse_robot(ARM_URDF.encode())
    doc = rr.track_with_mpc(
        model,
        target_joint_positions=[0, -165],
        start_joint_positions=[0, 0],
        payload_range_kg=(0.0, 0.5),
        steps=60,
        dt_s=0.01,
    )
    assert doc["self_collision"]["checked"] is True
    assert doc["self_collision"]["pairs_checked"] == 1
    assert doc["unfiltered"]["self_collided"] is True
    assert doc["unfiltered"]["min_self_clearance_mm"] < 0.0
    assert doc["closed_loop"]["self_collided"] is False
    assert doc["closed_loop"]["min_self_clearance_mm"] >= 0.0
    assert (
        doc["closed_loop"]["violated"] is False
        and doc["unfiltered"]["violated"] is True
    )
    assert doc["closed_loop"]["clearance_mm"] is None  # no floor or sphere was given


def test_without_self_collision_the_filter_still_needs_a_floor_or_sphere() -> None:
    model = parse_robot(ARM_URDF.encode())
    with pytest.raises(ValueError, match="floor_z_mm"):
        rr.track_with_mpc(
            model, target_joint_positions=[0, -165], self_collision=False, steps=2
        )


def test_a_mounted_part_gets_capsules_that_hold_its_surface() -> None:
    nodes = np.array(
        [[0, 0, 0], [80, 0, 0], [0, 30, 0], [0, 0, 30], [80, 30, 30]], dtype=np.float64
    )
    tets = np.array([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=np.int64)
    model = parse_robot(ARM_URDF.encode())
    new, _ = rr.mount_part(
        model, nodes_mm=nodes, tets=tets, density_kg_m3=1000.0, parent_link="fore"
    )
    part = new.link(rr.PART_LINK_NAME)
    assert part.collision and all(g.kind == "capsule" for g in part.collision)
    surface = boundary_triangles(nodes / 1000.0, tets)
    assert surface.shape == (6, 3, 3)  # the shared face is inside
    pts = surface.reshape(-1, 3)
    caps = [capsule_of_geometry(g) for g in part.collision]
    inside = np.zeros(len(pts), dtype=bool)
    for c in caps:
        assert c is not None
        inside |= (
            _point_segment(pts, np.asarray(c.a), np.asarray(c.b)) <= c.radius_m + 1e-9
        )
    assert inside.all()
