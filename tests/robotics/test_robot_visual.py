"""The robot's look for the Workbench 3D view: primitives in mm, meshes thinned in the link frame."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from piginot.robotics.robot_import import load_builtin_robot, load_robot_file
from piginot.robotics.robot_visual import (
    VISUAL_SCHEMA,
    index_triangles,
    thin_mesh,
    visual_document,
    with_part_mesh,
)
from tests.robotics.test_self_collision import _box_triangles, _write_binary_stl


def _sphere_triangles(n: int) -> np.ndarray:
    """A UV sphere of radius 1 with about 2 n^2 triangles, as separate corners."""
    th = np.linspace(0.0, np.pi, n + 1)
    ph = np.linspace(0.0, 2.0 * np.pi, 2 * n + 1)
    p = np.stack(
        [
            np.outer(np.sin(th), np.cos(ph)),
            np.outer(np.sin(th), np.sin(ph)),
            np.outer(np.cos(th), np.ones_like(ph)),
        ],
        axis=-1,
    )
    tri = []
    for i in range(n):
        for j in range(2 * n):
            a, b, c, d = p[i, j], p[i + 1, j], p[i + 1, j + 1], p[i, j + 1]
            tri += [[a, b, c], [a, c, d]]
    return np.asarray(tri, dtype=np.float64)


def test_shared_corners_merge_and_collapsed_or_repeated_triangles_go() -> None:
    a, b, c, d = (
        np.array(v, dtype=np.float64)
        for v in ([0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0])
    )
    tris = np.array([[a, b, c], [a, c, d], [a, a, b], [c, b, a]])
    verts, faces = index_triangles(tris, 1e-6)
    assert verts.shape == (4, 3) and faces.shape == (2, 3)
    merged = [verts[f] for f in faces]
    assert {tuple(map(tuple, np.round(m, 9))) for m in merged} == {
        tuple(map(tuple, t)) for t in ([a, b, c], [a, c, d])
    }


def test_a_fine_mesh_is_thinned_to_its_budget_and_keeps_its_size() -> None:
    sphere = _sphere_triangles(80)  # about 25k triangles
    verts, faces = thin_mesh(sphere * 50.0, 2000)
    assert 300 <= faces.shape[0] <= 2000
    radius = np.linalg.norm(verts, axis=1)
    assert radius.max() <= 50.0 + 1e-9 and radius.min() > 40.0
    # A mesh already under the budget keeps every triangle (exact duplicates merge).
    box = _box_triangles(np.zeros(3), np.ones(3))
    _, all_faces = thin_mesh(box, 1000)
    assert all_faces.shape[0] == 12


def test_the_demo_arm_is_drawn_from_its_primitives_in_mm() -> None:
    model = load_builtin_robot("demo_arm_6dof")
    doc = visual_document(model, None, None)
    assert doc["schema"] == VISUAL_SCHEMA and doc["triangles"] == 0
    base = doc["links"]["base_link"][0]
    assert base["kind"] == "cylinder" and base["source"] == "visual"
    assert base["size_mm"] == pytest.approx([80.0, 150.0])
    assert base["position_mm"] == pytest.approx([0.0, 0.0, 75.0])
    assert visual_document(model, None, None)["sha256"] == doc["sha256"]


URDF = """<robot name="meshy">
  <link name="base"><inertial><mass value="1"/><inertia ixx="1" iyy="1" izz="1" ixy="0" ixz="0" iyz="0"/></inertial>
    <visual><origin xyz="0 0 0.1"/><geometry><mesh filename="meshes/plate.stl" scale="0.001 0.001 0.001"/></geometry></visual>
  </link>
  <link name="arm"><inertial><mass value="1"/><inertia ixx="1" iyy="1" izz="1" ixy="0" ixz="0" iyz="0"/></inertial>
    <visual><geometry><mesh filename="meshes/missing.stl"/></geometry></visual>
    <collision><geometry><box size="0.1 0.02 0.02"/></geometry></collision>
  </link>
  <link name="tip"><collision><geometry><sphere radius="0.01"/></geometry></collision></link>
  <joint name="j1" type="revolute"><parent link="base"/><child link="arm"/><axis xyz="0 0 1"/>
    <limit lower="-1" upper="1" effort="10" velocity="1"/></joint>
  <joint name="fix" type="fixed"><parent link="arm"/><child link="tip"/><origin xyz="0.1 0 0"/></joint>
</robot>
"""


def test_meshes_beside_the_robot_file_are_placed_in_the_link_frame(
    tmp_path: Path,
) -> None:
    (tmp_path / "meshes").mkdir()
    # A 20 x 30 x 4 mm plate in millimetres, scaled to metres by the file, lifted 100 mm.
    _write_binary_stl(
        tmp_path / "meshes" / "plate.stl",
        _box_triangles(np.array([0.0, 0.0, 0.0]), np.array([20.0, 30.0, 4.0])),
    )
    urdf = tmp_path / "meshy.urdf"
    urdf.write_text(URDF, encoding="utf-8")
    model = load_robot_file(urdf)
    doc = visual_document(model, tmp_path, tmp_path)
    plate = doc["links"]["base"][0]
    verts = np.asarray(plate["vertices_mm"]).reshape(-1, 3)
    assert verts.min(axis=0) == pytest.approx([0.0, 0.0, 100.0])
    assert verts.max(axis=0) == pytest.approx([20.0, 30.0, 104.0])
    assert plate["source_triangles"] == 12 and len(plate["triangles"]) == 36
    # A drawing mesh that is not there is listed, and the link is drawn with its collision box.
    assert doc["missing_meshes"] == ["arm (meshes/missing.stl)"]
    arm = doc["links"]["arm"][0]
    assert arm["kind"] == "box" and arm["source"] == "collision"
    assert arm["size_mm"] == pytest.approx([100.0, 20.0, 20.0])
    # A link with only collision shapes is drawn with them.
    tip = doc["links"]["tip"][0]
    assert tip["kind"] == "sphere" and tip["size_mm"] == pytest.approx([10.0])


def test_a_mesh_outside_the_project_is_not_read(tmp_path: Path) -> None:
    project = tmp_path / "project"
    (tmp_path / "meshes").mkdir()
    _write_binary_stl(
        tmp_path / "meshes" / "plate.stl", _box_triangles(np.zeros(3), np.ones(3))
    )
    (project / "robot").mkdir(parents=True)
    urdf = project / "robot" / "meshy.urdf"
    urdf.write_text(URDF, encoding="utf-8")
    model = load_robot_file(urdf)
    # meshes/plate.stl one folder above the robot is outside the project: it is not followed.
    doc = visual_document(model, urdf.parent, project)
    assert "base" not in doc["links"]
    assert "base (meshes/plate.stl)" in doc["missing_meshes"]


def test_a_mounted_part_replaces_its_box_with_its_surface() -> None:
    model = load_builtin_robot("demo_arm_6dof")
    doc = visual_document(model, None, None)
    surface = _box_triangles(np.zeros(3), np.array([0.02, 0.03, 0.04]))
    out = with_part_mesh(doc, "formamech_part", surface, label="part")
    part = out["links"]["formamech_part"][0]
    assert part["source"] == "mounted part"
    assert np.asarray(part["vertices_mm"]).reshape(-1, 3).max(axis=0) == pytest.approx(
        [20.0, 30.0, 40.0]
    )
    assert out["sha256"] != doc["sha256"] and "formamech_part" not in doc["links"]
