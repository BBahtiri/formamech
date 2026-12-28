"""Bring your own robot through the harness: import, pose, mount a part, reach, MPC."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from piginot.harness import FormaMechAgentHarness, HarnessBudget
from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace
from piginot.workbench_api.pages import page_for
from tests.part_mesh_helpers import box_part_mesh, write_part_study
from tests.robotics.test_fingertip import dome
from tests.robotics.test_robot_import import ARM_MJCF, BRANCH_URDF

CAPABILITIES = (
    "robotics.import_robot",
    "robotics.robot_pose",
    "robotics.mount_part_on_robot",
    "control.robot_reach_clik",
    "control.robot_mpc_track",
)

FINGERTIP_FIXTURE = (
    Path(__file__).resolve().parents[2]
    / "frontend/workbench/src/__tests__/fingertipPad.fixture.json"
)
FINGERTIP_BRIEF: dict[str, Any] = {
    "workspace_dir": "study_3d",
    "faces": [
        {"face_tag": "z_min", "role": "clamped"},
        {"face_tag": "z_max", "role": "loaded", "force_n": [0, 0, -5]},
    ],
    "material": {
        "name": "Silicone",
        "youngs_modulus_mpa": 0.8,
        "poisson_ratio": 0.45,
        "density_g_per_cm3": 1.1,
        "allowable_von_mises_mpa": 5.0,
    },
}


def _harness(tmp_path: Path) -> FormaMechAgentHarness:
    return FormaMechAgentHarness(tmp_path, budget=HarnessBudget(max_fem_solves=8))


def _walk_harness(tmp_path: Path) -> FormaMechAgentHarness:
    # One humanoid walk takes about a minute on a free machine and can pass the default
    # 120 s per-call ceiling on a busy shared CI runner; these tests check the walk, not it.
    return FormaMechAgentHarness(
        tmp_path, budget=HarnessBudget(max_fem_solves=8, max_call_wall_time_s=600.0)
    )


def _ok(env: Any) -> dict[str, Any]:
    assert env.ok, env.document().get("error_message")
    assert env.result is not None
    return dict(env.result)


@pytest.mark.parametrize("name", CAPABILITIES)
def test_robot_capabilities_are_registered_and_belong_to_the_robotics_page(
    tmp_path: Path, name: str
) -> None:
    assert _harness(tmp_path).invoke("discover.describe", {"name": name}).ok
    assert page_for(name) == "robotics"


def test_an_imported_robot_is_saved_once_and_every_later_step_uses_it(
    tmp_path: Path,
) -> None:
    h = _harness(tmp_path)
    imported = _ok(h.invoke("robotics.import_robot", {"builtin": "demo_arm_6dof"}))
    rel = imported["robot_file"]
    assert rel == "robots/formamech_demo_arm.robot.json"
    saved = json.loads((tmp_path / rel).read_text())
    assert saved["model_sha256"] == imported["model_sha256"]
    assert imported["summary"]["dof"] == 6
    assert len(imported["home_drawing"]["segments"]) == 7
    view = imported["visual"]
    assert view["visual_file"] == "robots/formamech_demo_arm.visual.json"
    saved_view = json.loads((tmp_path / view["visual_file"]).read_text())
    assert saved_view["schema"] == "formamech.robot-visual-v1"
    assert saved_view["sha256"] == view["sha256"] and view["links_drawn"] == 7

    pose = _ok(h.invoke("robotics.robot_pose", {"payload_kg": 1.0}))
    assert pose["model_sha256"] == imported["model_sha256"]
    assert pose["robot_file"] == rel

    reach = _ok(h.invoke("control.robot_reach_clik", {"target_mm": [400, 300, 300]}))
    assert reach["reached"] and reach["model_sha256"] == imported["model_sha256"]


def test_a_project_urdf_and_mjcf_file_are_imported_from_the_project(
    tmp_path: Path,
) -> None:
    h = _harness(tmp_path)
    (tmp_path / "uploads").mkdir()
    (tmp_path / "uploads" / "branchy.urdf").write_bytes(BRANCH_URDF)
    (tmp_path / "uploads" / "arm.xml").write_bytes(ARM_MJCF)
    urdf = _ok(
        h.invoke("robotics.import_robot", {"robot_path": "uploads/branchy.urdf"})
    )
    assert urdf["summary"]["format"] == "urdf"
    assert any("mimic" in w for w in urdf["summary"]["warnings"])
    mjcf = _ok(
        h.invoke(
            "robotics.import_robot",
            {"robot_path": "uploads/arm.xml", "name": "my arm!"},
        )
    )
    assert mjcf["robot_file"] == "robots/my_arm.robot.json"
    assert mjcf["summary"]["format"] == "mjcf"


def test_import_refusals_say_what_to_do(tmp_path: Path) -> None:
    h = _harness(tmp_path)
    env = h.invoke("robotics.import_robot", {})
    assert not env.ok and "robot_path" in (env.error_message or "")
    env = h.invoke("robotics.import_robot", {"robot_path": "nope.urdf"})
    assert not env.ok and "upload it first" in (env.error_message or "")
    env = h.invoke("robotics.import_robot", {"robot_path": "../outside.urdf"})
    assert not env.ok
    env = h.invoke("robotics.robot_pose", {})
    assert not env.ok and "robotics.import_robot" in (env.error_message or "")


def test_the_meshed_part_is_mounted_with_its_mass_and_kept_in_the_robot_file(
    tmp_path: Path,
) -> None:
    h = _harness(tmp_path)
    write_part_study(tmp_path, box_part_mesh(nx=11, ny=6, nz=5, spacing_mm=10.0))
    _ok(h.invoke("robotics.import_robot", {"builtin": "demo_arm_6dof"}))
    env = h.invoke("robotics.mount_part_on_robot", {})
    # No density given and no design brief to take the material from.
    assert not env.ok and "density_kg_m3 is needed" in (env.error_message or "")
    mounted = _ok(h.invoke("robotics.mount_part_on_robot", {"density_kg_m3": 2700.0}))
    assert mounted["mass_kg"] == pytest.approx(0.54)
    assert mounted["mesh_sha256"]
    pose = _ok(h.invoke("robotics.robot_pose", {}))
    assert pose["drawing"]["mounted_parts"] == ["formamech_part"]
    assert pose["model_sha256"] == mounted["model_sha256"]
    # The 3D view file gets the part's own surface, in place of the box the model keeps for it.
    assert mounted["visual_file"] == "robots/formamech_demo_arm.visual.json"
    visual = json.loads((tmp_path / mounted["visual_file"]).read_text(encoding="utf-8"))
    part = visual["links"]["formamech_part"][0]
    assert part["source"] == "mounted part" and part["kind"] == "mesh"
    corners = [
        part["vertices_mm"][i : i + 3] for i in range(0, len(part["vertices_mm"]), 3)
    ]
    assert max(c[0] for c in corners) - min(c[0] for c in corners) == pytest.approx(
        100.0
    )
    assert "base_link" in visual["links"]
    assert set(pose["drawing"]["link_rotations"]) == set(pose["drawing"]["links"])


def test_mounting_without_a_meshed_part_points_to_the_geometry_page(
    tmp_path: Path,
) -> None:
    h = _harness(tmp_path)
    _ok(h.invoke("robotics.import_robot", {"builtin": "demo_arm_6dof"}))
    env = h.invoke("robotics.mount_part_on_robot", {"density_kg_m3": 2700.0})
    assert not env.ok
    assert env.error_code == "RESOURCE_NOT_FOUND"
    assert "Geometry page" in (env.error_message or "")


def test_mpc_runs_through_the_harness_with_the_filter_and_the_comparison(
    tmp_path: Path,
) -> None:
    h = _harness(tmp_path)
    _ok(h.invoke("robotics.import_robot", {"builtin": "demo_arm_6dof"}))
    run = _ok(
        h.invoke(
            "control.robot_mpc_track",
            {
                "target_joint_positions": [60, 45, -100, 0, -35, 0],
                "start_joint_positions": [-60, 45, -100, 0, -35, 0],
                "floor_z_mm": 150,
                "steps": 10,
            },
        )
    )
    assert len(run["closed_loop"]["joint_positions"]) == 10
    assert len(run["unfiltered"]["joint_positions"]) == 10
    assert run["receipt_sha256"]


def test_a_humanoid_with_a_floating_pelvis_is_imported_on_a_stand_and_runs_one_arm(
    tmp_path: Path,
) -> None:
    from tests.robotics.test_humanoid_on_a_stand import FREE_MJCF

    h = _harness(tmp_path)
    (tmp_path / "uploads").mkdir()
    (tmp_path / "uploads" / "biped.xml").write_bytes(FREE_MJCF)
    refused = h.invoke("robotics.import_robot", {"robot_path": "uploads/biped.xml"})
    assert not refused.ok and "fix_floating_base" in (refused.error_message or "")
    imported = _ok(
        h.invoke(
            "robotics.import_robot",
            {"robot_path": "uploads/biped.xml", "fix_floating_base": True},
        )
    )
    assert any("pinned" in w for w in imported["summary"]["warnings"])


def test_pose_reach_and_mpc_hold_locked_joints_and_say_which(tmp_path: Path) -> None:
    h = _harness(tmp_path)
    saved = _ok(h.invoke("robotics.import_robot", {"builtin": "demo_arm_6dof"}))
    free = ["shoulder_pan", "shoulder_lift", "elbow"]
    lock = {"wrist_1": -90.0}
    pose = _ok(
        h.invoke(
            "robotics.robot_pose",
            {
                "locked_joints": lock,
                "free_joints": free,
                "joint_positions": [0, 45, -100],
            },
        )
    )
    assert pose["joint_names"] == free
    held = {r["joint"]: r["position"] for r in pose["locked_joints"]}
    assert held == {"wrist_1": -90.0, "wrist_2": 0.0, "wrist_3": 0.0}
    assert pose["robot_file_model_sha256"] == saved["model_sha256"]
    assert pose["model_sha256"] != saved["model_sha256"]
    reach = _ok(
        h.invoke(
            "control.robot_reach_clik",
            {
                "free_joints": free,
                "reach_joint_positions": [20, 30, -80],
                "iterations": 20,
            },
        )
    )
    assert reach["joint_names"] == free and reach["locked_joints"]
    run = _ok(
        h.invoke(
            "control.robot_mpc_track",
            {
                "free_joints": free,
                "target_joint_positions": [60, 45, -100],
                "start_joint_positions": [-60, 45, -100],
                "floor_z_mm": 150,
                "steps": 5,
            },
        )
    )
    assert len(run["closed_loop"]["joint_positions"][0]) == 3
    wrong = h.invoke("robotics.robot_pose", {"free_joints": ["no_such_joint"]})
    assert not wrong.ok and "no_such_joint" in (wrong.error_message or "")


def test_collision_meshes_uploaded_with_the_robot_are_read_and_the_mpc_keeps_it_off_itself(
    tmp_path: Path,
) -> None:
    import numpy as np

    from tests.robotics.test_self_collision import (
        ARM_URDF,
        _box_triangles,
        _write_binary_stl,
    )

    h = _harness(tmp_path)
    up = tmp_path / "uploads" / "toy"
    (up / "meshes").mkdir(parents=True)
    # The post becomes a mesh beside the robot file; the arm keeps its primitive shapes.
    post = _box_triangles(np.array([0.17, -0.15, -0.15]), np.array([0.23, -0.09, 0.15]))
    _write_binary_stl(up / "meshes" / "post.stl", post)
    urdf = ARM_URDF.replace(
        '<collision><origin xyz="0.2 -0.12 0.0"/><geometry><cylinder radius="0.03" length="0.3"/></geometry></collision>',
        '<collision><geometry><mesh filename="meshes/post.stl"/></geometry></collision>',
    )
    assert "post.stl" in urdf
    (up / "toy.urdf").write_text(urdf, encoding="utf-8")
    imported = _ok(
        h.invoke("robotics.import_robot", {"robot_path": "uploads/toy/toy.urdf"})
    )
    assert imported["self_collision"]["pairs_checked"] == 1
    assert imported["self_collision"]["shape_sources"] == {
        "collision": 3,
        "unread_mesh": 0,
    }
    saved = json.loads((tmp_path / imported["robot_file"]).read_text(encoding="utf-8"))
    base = next(lk for lk in saved["links"] if lk["name"] == "base")
    assert base["collision"][0]["kind"] == "capsule"
    assert base["collision"][0]["mesh_file"] == "meshes/post.stl"
    # The 3D view draws the post from the mesh file itself, thinned only if it is large.
    view = json.loads((tmp_path / imported["visual"]["visual_file"]).read_text())
    assert imported["visual"]["missing_meshes"] == []
    assert any(sh["kind"] == "mesh" for sh in view["links"]["base"])
    pose = _ok(h.invoke("robotics.robot_pose", {"joint_positions": [0, -150]}))
    assert pose["self_collision"]["in_collision"] is True
    args = {
        "target_joint_positions": [0, -165],
        "start_joint_positions": [0, 0],
        "payload_range_kg": [0, 0.5],
        "steps": 60,
    }
    mpc = _ok(h.invoke("control.robot_mpc_track", args))
    assert mpc["self_collision"]["checked"] is True
    assert mpc["unfiltered"]["self_collided"] is True
    assert mpc["closed_loop"]["self_collided"] is False
    off = h.invoke(
        "control.robot_mpc_track", {**args, "self_collision": False, "steps": 5}
    )
    assert not off.ok and "floor_z_mm" in (off.error_message or "")


def test_a_grip_is_checked_on_the_saved_robot_and_the_pad_spends_fem_solves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import piginot.robotics.grasp as grasp

    h = _harness(tmp_path)
    _ok(h.invoke("robotics.import_robot", {"builtin": "demo_arm_6dof"}))
    assert page_for("robotics.robot_grasp_check") == "robotics"
    args: dict[str, Any] = {
        "robot": "robots/formamech_demo_arm.robot.json",
        "joint_positions": [0, 45, -100, 0, -35],
        "contacts": [
            {"link": "tool_tip", "point_mm": [0, 40, 0]},
            {"link": "tool_tip", "point_mm": [0, -40, 0]},
        ],
        "object_mass_kg": 0.5,
        "grasp_force_n": 20,
        "locked_joints": {"wrist_3": 0},
    }
    doc = _ok(h.invoke("robotics.robot_grasp_check", args))
    assert doc["holds"] and doc["robot_file"] == "robots/formamech_demo_arm.robot.json"
    assert [j["joint"] for j in doc["locked_joints"]] == ["wrist_3"]
    assert h.fem_solves_used == 0

    dry = h.invoke(
        "robotics.robot_grasp_check", {**args, "tactile": True}, dry_run=True
    )
    assert dry.ok and dry.document()["result"]["estimated_fem_solves"] == 11

    def fake_pad(**kwargs: Any) -> dict[str, Any]:
        return {
            "available": True,
            "fem_solves": 7,
            "youngs": kwargs["youngs_modulus_mpa"],
        }

    monkeypatch.setattr(grasp, "pad_slip_check", fake_pad)
    h2 = FormaMechAgentHarness(tmp_path, budget=HarnessBudget(max_fem_solves=20))
    pad = _ok(h2.invoke("robotics.robot_grasp_check", {**args, "tactile": True}))
    assert pad["tactile"]["material_source"] == "arguments" and h2.fem_solves_used == 7

    # The pad material from the design brief: refused with the way forward when there is none.
    env = h2.invoke(
        "robotics.robot_grasp_check",
        {**args, "tactile": True, "pad_from_design_brief": True},
    )
    assert not env.ok and "design brief" in str(env.document().get("error_message"))

    small = FormaMechAgentHarness(tmp_path, budget=HarnessBudget(max_fem_solves=4))
    refused = small.invoke("robotics.robot_grasp_check", {**args, "tactile": True})
    assert not refused.ok and refused.error_code is not None


def test_your_own_fingertip_is_measured_once_and_read_by_every_grasp_check(
    tmp_path: Path,
) -> None:
    Workbench3DWorkspace(tmp_path / "study_3d").import_canonical_mesh(
        dome(), source="fingertip"
    )
    h = FormaMechAgentHarness(tmp_path, budget=HarnessBudget(max_fem_solves=20))
    imported = _ok(h.invoke("robotics.import_robot", {"builtin": "demo_arm_6dof"}))
    assert "robotics.fingertip_pad" in imported["next_steps"]
    assert page_for("robotics.fingertip_pad") == "robotics"
    args: dict[str, Any] = {
        "joint_positions": [0, 45, -100, 0, -35, 0],
        "contacts": [
            {"link": "tool_tip", "point_mm": [0, 40, 0]},
            {"link": "tool_tip", "point_mm": [0, -40, 0]},
        ],
        "object_mass_kg": 0.5,
        "grasp_force_n": 10,
        "own_fingertip": True,
    }
    missing = h.invoke("robotics.robot_grasp_check", args)
    assert not missing.ok and "robotics.fingertip_pad" in (missing.error_message or "")
    # Without a brief it says so: which faces hold the pad and which one touches.
    no_brief = h.invoke("robotics.fingertip_pad", {})
    assert not no_brief.ok and "design brief" in (no_brief.error_message or "")

    _ok(h.invoke("cad.set_design_brief_3d", FINGERTIP_BRIEF))
    dry = h.invoke("robotics.fingertip_pad", {}, dry_run=True)
    assert dry.ok and dry.document()["result"]["estimated_fem_solves"] == 3
    pad = _ok(h.invoke("robotics.fingertip_pad", {"squeeze_force_n": 16}))
    assert pad["fingertip_file"] == "robots/formamech_demo_arm.fingertip.json"
    assert json.loads((tmp_path / pad["fingertip_file"]).read_text()) == {
        k: v for k, v in pad.items() if k != "robot_file"
    }
    assert pad["material"]["source"] == "design brief"
    assert pad["contact_faces"] == ["z_max"] and pad["bonded_faces"] == ["z_min"]
    assert h.fem_solves_used == 3

    grasp = _ok(h.invoke("robotics.robot_grasp_check", args))
    assert grasp["friction_mu"] == 0.6 and grasp["object"]["radius_mm"] == 30.0
    assert grasp["tactile"]["fingertip_receipt_sha256"] == pad["receipt_sha256"]
    assert grasp["tactile"]["pads_hold_from"]["grasp_force_n"] > 4.0
    assert h.fem_solves_used == 3
    steps = {s["capability"]: s for s in h.robot_status(None)["steps"]}
    assert "slips at" in str(steps["robotics.fingertip_pad"])
    assert "on your fingertips" in str(steps["robotics.robot_grasp_check"])

    # The Workbench views are tested on recorded results; regenerate them from the calls above
    # when a field changes, and update frontend/workbench/src/lib/robotics.ts.
    recorded = json.loads(FINGERTIP_FIXTURE.read_text(encoding="utf-8"))
    assert recorded["pad"].keys() == pad.keys()
    assert recorded["pad"]["levels"][0].keys() == pad["levels"][0].keys()
    assert recorded["grasp"].keys() == grasp.keys()
    assert recorded["grasp"]["tactile"].keys() == grasp["tactile"].keys()

    # A squeeze the pad cannot carry still counts the solve it took.
    soft = h.invoke("robotics.fingertip_pad", {"squeeze_force_n": 3000})
    assert not soft.ok
    assert "lower squeeze_force_n" in (soft.error_message or "")
    assert h.fem_solves_used == 4


def test_a_humanoid_stands_through_a_push_on_its_own_feet(tmp_path: Path) -> None:
    h = _harness(tmp_path)
    imported = _ok(h.invoke("robotics.import_robot", {"builtin": "demo_biped_12dof"}))
    assert "control.humanoid_stand" in imported["next_steps"]
    assert page_for("control.humanoid_stand") == "robotics"
    doc = _ok(
        h.invoke(
            "control.humanoid_stand",
            {
                "duration_s": 0.3,
                "push": {"force_n": [80, 0, 0], "start_s": 0.1, "duration_s": 0.05},
                "compare_stiff_hold": False,
            },
        )
    )
    assert doc["schema"] == "formamech.humanoid-stand-v1"
    assert doc["robot_file"] == "robots/formamech_demo_biped.robot.json"
    assert doc["balance"]["stood"] is True
    assert doc["push"]["link"] == "pelvis"
    assert doc["feet"] == ["left_ankle_roll_link", "right_ankle_roll_link"]
    assert "locked_joints" not in doc  # every joint of the biped is a leg joint
    assert h.fem_solves_used == 0

    # Holding a joint makes it part of the receipt, against the saved robot's hash.
    held = _ok(
        h.invoke(
            "control.humanoid_stand",
            {
                "duration_s": 0.1,
                "locked_joints": {"left_hip_yaw_joint": 0, "right_hip_yaw_joint": 0},
                "compare_stiff_hold": False,
            },
        )
    )
    assert [j["joint"] for j in held["locked_joints"]] == [
        "left_hip_yaw_joint",
        "right_hip_yaw_joint",
    ]
    assert len(held["joint_names"]) == 10
    assert held["robot_file_model_sha256"] == imported["model_sha256"]

    _ok(h.invoke("robotics.import_robot", {"builtin": "demo_arm_6dof"}))
    arm = h.invoke("control.humanoid_stand", {"duration_s": 0.1})
    assert not arm.ok and "feet" in (arm.error_message or "")


def test_a_humanoid_walks_its_steps_and_the_gait_is_checked_first(
    tmp_path: Path,
) -> None:
    h = _walk_harness(tmp_path)
    imported = _ok(h.invoke("robotics.import_robot", {"builtin": "demo_biped_12dof"}))
    assert "control.humanoid_walk" in imported["next_steps"]
    assert page_for("control.humanoid_walk") == "robotics"
    doc = _ok(h.invoke("control.humanoid_walk", {"steps": 2, "step_length_mm": 50}))
    assert doc["schema"] == "formamech.humanoid-walk-v1"
    assert doc["robot_file"] == "robots/formamech_demo_biped.robot.json"
    assert doc["walk"]["walked"] is True
    assert doc["walk"]["steps_completed"] == 2
    assert doc["walk"]["distance_m"] == pytest.approx(0.05, abs=0.005)
    assert doc["gait"]["step_length_mm"] == pytest.approx(50.0)
    assert doc["safety"]["gate_mm"] == pytest.approx(20.0)
    assert h.fem_solves_used == 0

    too_deep = h.invoke("control.humanoid_walk", {"steps": 2, "crouch_mm": 400})
    assert not too_deep.ok and "crouch" in (too_deep.error_message or "")
    assert too_deep.error_code is not None
    _ok(h.invoke("robotics.import_robot", {"builtin": "demo_arm_6dof"}))
    arm = h.invoke("control.humanoid_walk", {"steps": 2})
    assert not arm.ok and "feet" in (arm.error_message or "")


def test_soft_soles_are_measured_once_and_used_by_the_stand_and_the_walk(
    tmp_path: Path,
) -> None:
    h = _walk_harness(tmp_path)
    imported = _ok(h.invoke("robotics.import_robot", {"builtin": "demo_biped_12dof"}))
    assert "robotics.sole_pad" in imported["next_steps"]
    assert page_for("robotics.sole_pad") == "robotics"
    missing = h.invoke(
        "control.humanoid_stand", {"duration_s": 0.1, "soft_soles": True}
    )
    assert not missing.ok and "robotics.sole_pad" in (missing.error_message or "")

    sole = _ok(
        h.invoke("robotics.sole_pad", {"thickness_mm": 8, "youngs_modulus_mpa": 0.5})
    )
    assert sole["schema"] == "formamech.sole-pad-v1"
    assert sole["sole_file"] == "robots/formamech_demo_biped.sole.json"
    assert (tmp_path / sole["sole_file"]).is_file()
    assert sole["material_source"] == "arguments"
    assert h.fem_solves_used == 4

    stand = _ok(
        h.invoke(
            "control.humanoid_stand",
            {"duration_s": 0.1, "soft_soles": True, "compare_stiff_hold": False},
        )
    )
    assert stand["floor"]["sole"]["receipt_sha256"] == sole["receipt_sha256"]
    refused = h.invoke(
        "control.humanoid_walk",
        {"steps": 2, "sensors": True, "sensor_settings": {"encoder_bits": 4}},
    )
    assert not refused.ok
    walk = _ok(
        h.invoke(
            "control.humanoid_walk",
            {
                "steps": 2,
                "soft_soles": True,
                "sensors": True,
                "sensor_settings": {"seed": 3},
            },
        )
    )
    assert walk["walk"]["walked"] is True
    # The robot's own sensors read the walk; the bag is saved beside the robot.
    est = walk["state_estimate"]
    assert est["sensors"]["seed"] == 3
    assert est["position"]["peak_error_mm"] < 15.0
    bag = est["ros2_bag"]
    assert bag["path"] == "robots/formamech_demo_biped.walk_bag"
    for name in bag["files"]:
        assert (tmp_path / bag["path"] / name).is_file()
    assert walk["sole"]["receipt_sha256"] == sole["receipt_sha256"]
    assert (
        walk["floor"]["native"]["normal"]
        == "sole pad law from FEM, as a soft constraint"
    )
    assert h.fem_solves_used == 4  # stand and walk reuse the saved law


def test_the_soft_finger_self_check_writes_its_run_and_self_model_to_the_project(
    tmp_path: Path,
) -> None:
    name = "control.soft_finger_self_check"
    h = _harness(tmp_path)
    assert h.invoke("discover.describe", {"name": name}).ok
    assert page_for(name) == "robotics"
    env = h.invoke(
        name,
        {
            "drift": "cut",
            "severity": 0.3,
            "drift_start_s": 7,
            "duration_s": 18,
            "compare_unaware": False,
        },
    )
    doc = _ok(env)
    assert env.receipt_sha256 == doc["receipt_sha256"]
    run = json.loads((tmp_path / doc["run_file"]).read_text())
    assert run["receipt_sha256"] == doc["receipt_sha256"]
    state = json.loads((tmp_path / doc["self_model_file"]).read_text())
    assert state["claim_level"] == "NOT_VERIFIED"
    assert state["requalifications"] >= 1
    assert state["self_model"] == doc["aware"]["final_self_model"]
    assert set(env.artifact_paths) >= {doc["run_file"], doc["self_model_file"]}


def test_the_soft_finger_self_check_rejects_unknown_finger_fields(
    tmp_path: Path,
) -> None:
    env = _harness(tmp_path).invoke(
        "control.soft_finger_self_check", {"finger": {"youngs": 1.0}}
    )
    assert not env.ok


BRACKET_BRIEF: dict[str, Any] = {
    "workspace_dir": "study_3d",
    "faces": [
        {"face_tag": "x_min", "role": "clamped"},
        {"face_tag": "x_max", "role": "loaded", "force_n": [0, 0, -1]},
    ],
    "material": {"preset": "aluminium-6061-t6"},
    "safety_factor_target": 1.5,
}


def test_a_walk_checks_the_part_it_carries_from_its_mesh_and_brief(
    tmp_path: Path,
) -> None:
    from piginot.geometry.mesh3d import make_brick_tet4_mesh
    from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace

    ws = Workbench3DWorkspace(tmp_path / "study_3d")
    ws.import_canonical_mesh(
        make_brick_tet4_mesh(80.0, 10.0, 6.0, nx=16, ny=2, nz=2), source="bracket"
    )
    h = _walk_harness(tmp_path)
    _ok(h.invoke("robotics.import_robot", {"builtin": "demo_biped_12dof"}))
    unmounted = h.invoke("control.humanoid_walk", {"steps": 2, "part_health": True})
    assert not unmounted.ok and unmounted.error_code is not None
    assert "robotics.mount_part_on_robot" in (unmounted.error_message or "")

    _ok(
        h.invoke(
            "robotics.mount_part_on_robot",
            {"parent_link": "pelvis", "density_kg_m3": 2700.0},
        )
    )
    no_brief = h.invoke("control.humanoid_walk", {"steps": 2, "part_health": True})
    assert not no_brief.ok and "cad.set_design_brief_3d" in (
        no_brief.error_message or ""
    )
    assert h.fem_solves_used == 0

    _ok(h.invoke("cad.set_design_brief_3d", BRACKET_BRIEF))
    dry = h.invoke("control.humanoid_walk", {"part_health": True}, dry_run=True)
    assert dry.ok and dry.document()["result"]["estimated_fem_solves"] == 1
    doc = _ok(
        h.invoke(
            "control.humanoid_walk",
            {
                "steps": 2,
                "step_length_mm": 50,
                "payload": {
                    "link": "formamech_part",
                    "mass_kg": 0.5,
                    "offset_mm": [80, 5, 3],
                },
                "part_health": True,
                "part_health_settings": {"service_steps": 1.0e6},
            },
        )
    )
    assert doc["walk"]["walked"] is True
    health = doc["part_health"]
    assert health["schema"] == "formamech.part-health-v1"
    assert health["verdict"] == "PASS", health["reasons"]
    # The brief's material and safety factor: 6061-T6 at 276 MPa over 1.5.
    assert health["limits"]["stress_limit_mpa"] == pytest.approx(184.0)
    assert health["fatigue"]["service_steps"] == 1.0e6
    # The controller knows the limit, and has nothing to do for it in this walk.
    in_controller = health["gate"]["controller"]
    assert in_controller["limit_mpa"] == pytest.approx(184.0)
    assert in_controller["held_back_share"] == 0.0 and in_controller["without"] is None
    assert health["provenance"]["workspace_dir"] == "study_3d"
    assert health["provenance"]["mounted_on"] == "pelvis"
    assert 4.0 < health["peak"]["von_mises_mpa"] < 10.0
    assert h.fem_solves_used == 1

    # Remeshing the part after mounting it leaves the robot carrying the old part's mass.
    ws.import_canonical_mesh(
        make_brick_tet4_mesh(80.0, 10.0, 6.0, nx=8, ny=2, nz=2), source="bracket"
    )
    stale = h.invoke("control.humanoid_walk", {"steps": 2, "part_health": True})
    assert not stale.ok and "mount it again" in (stale.error_message or "")
