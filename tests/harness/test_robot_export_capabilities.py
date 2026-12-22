"""Part stiffness, compliant mount, robot export and ROS 2 package through the harness."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from piginot.geometry.mesh3d import make_brick_tet10_mesh
from piginot.harness import FormaMechAgentHarness, HarnessBudget
from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace
from piginot.workbench_api.pages import page_for

CAPABILITIES = (
    "robotics.part_interface_stiffness",
    "export.robot_model",
    "export.ros2_robot_safety_package",
)
BRIEF = {
    "workspace_dir": "study_3d",
    "faces": [
        {"face_tag": "x_min", "role": "clamped"},
        {"face_tag": "x_max", "role": "loaded", "force_n": [0, 0, -5]},
    ],
    "material": {
        "name": "TPU",
        "youngs_modulus_mpa": 25.0,
        "poisson_ratio": 0.45,
        "density_g_per_cm3": 1.2,
        "allowable_von_mises_mpa": 8.0,
    },
}


def _ok(env: Any) -> dict[str, Any]:
    assert env.ok, env.document().get("error_message")
    assert env.result is not None
    return dict(env.result)


def _project(tmp_path: Path, *, brief: bool = True) -> FormaMechAgentHarness:
    ws = Workbench3DWorkspace(tmp_path / "study_3d")
    ws.import_canonical_mesh(
        make_brick_tet10_mesh(60.0, 12.0, 8.0, 10, 2, 2), source="finger"
    )
    h = FormaMechAgentHarness(tmp_path, budget=HarnessBudget(max_fem_solves=8))
    if brief:
        _ok(h.invoke("cad.set_design_brief_3d", BRIEF))
    return h


@pytest.mark.parametrize("name", CAPABILITIES)
def test_the_capabilities_live_on_the_robotics_page(tmp_path: Path, name: str) -> None:
    assert page_for(name) == "robotics"
    h = FormaMechAgentHarness(tmp_path)
    assert h.invoke("discover.describe", {"name": name}).ok


def test_part_to_robot_to_simulators_and_ros2(tmp_path: Path) -> None:
    h = _project(tmp_path)
    stiff = _ok(h.invoke("robotics.part_interface_stiffness", {}))
    assert stiff["held_faces"] == {"x_min": ["x", "y", "z"]}
    assert stiff["interface_faces"] == ["x_max"]
    assert stiff["material"]["youngs_modulus_mpa"] == 25.0
    assert stiff["files"] == ["robots/part_stiffness.json"]
    assert stiff["receipt_sha256"]
    _ok(h.invoke("robotics.import_robot", {"builtin": "demo_arm_6dof"}))
    mounted = _ok(
        h.invoke(
            "robotics.mount_part_on_robot", {"density_kg_m3": 1200.0, "compliant": True}
        )
    )
    assert mounted["compliance"]["stiffness_sha256"] == stiff["receipt_sha256"]
    exported = _ok(h.invoke("export.robot_model", {}))
    assert exported["part_surface_exported"]
    assert exported["checks"]["mjcf"]["mass_matrix_max_rel_diff"] < 1e-10
    assert exported["compliance"]["part_link"] == "formamech_part"
    out = tmp_path / exported["output_dir"]
    assert (out / "formamech_demo_arm.xml").is_file()
    assert any(p.endswith(".usda") for p in exported["artifact_paths"])
    ros = _ok(h.invoke("export.ros2_robot_safety_package", {"control_rate_hz": 500.0}))
    assert ros["package"] == "formamech_demo_arm_safety"
    assert (tmp_path / "exports/ros2/formamech_demo_arm_safety/package.xml").is_file()


def test_the_node_runs_the_filter_the_run_tested(tmp_path: Path) -> None:
    h = FormaMechAgentHarness(tmp_path)
    _ok(h.invoke("robotics.import_robot", {"builtin": "demo_arm_6dof"}))
    guard = tmp_path / "robots/formamech_demo_arm.guard.json"
    swing = {
        "target_joint_positions": [-20, 45, -100, 0, -35, 0],
        "start_joint_positions": [-60, 45, -100, 0, -35, 0],
        "floor_z_mm": 100,
        "filter_type": "fast",
    }

    # Without a run there is no tested filter, and the node says so.
    plain = _ok(h.invoke("export.ros2_robot_safety_package", {}))
    assert plain["tested_in"] is None and plain["control_rate_hz"] == 100.0
    node = {s["capability"]: s for s in h.robot_status()["steps"]}[
        "export.ros2_robot_safety_package"
    ]
    assert node["detail"].startswith("a filter no run has tested")

    # A run with joints held still tests a filter that does not know those joints.
    held = _ok(
        h.invoke(
            "control.robot_mpc_track",
            {
                **{k: v[:5] if isinstance(v, list) else v for k, v in swing.items()},
                "locked_joints": {"wrist_3": 0.0},
                "steps": 5,
            },
        )
    )
    assert held["guard"]["file"] is None and not guard.exists()

    run = _ok(h.invoke("control.robot_mpc_track", {**swing, "dt_s": 0.02}))
    assert run["guard"]["file"] == "robots/formamech_demo_arm.guard.json"
    assert run["guard"]["clear"] is True and run["guard"]["rate_hz"] == 50.0
    # Nothing was in the way of this move, and the result does not hide it.
    assert run["guard"]["acted"] is False
    ros = _ok(h.invoke("export.ros2_robot_safety_package", {}))
    assert ros["control_rate_hz"] == 50.0
    assert ros["tested_in"]["closest_mm"] == pytest.approx(run["guard"]["closest_mm"])
    assert "clear of a floor at 100 mm" in ros["keeps"]
    shipped = tmp_path / "exports/ros2/formamech_demo_arm_safety/config/guard.json"
    assert json.loads(shipped.read_text()) == json.loads(guard.read_text())
    steps = {s["capability"]: s for s in h.robot_status()["steps"]}
    node = steps["export.ros2_robot_safety_package"]
    assert node["state"] == "done"
    assert node["detail"] == "the filter you tested, in exports/ros2"

    # Settings that would make it another filter are refused, not ignored.
    for args in ({"control_rate_hz": 200}, {"margin_fraction": 0.1}):
        env = h.invoke("export.ros2_robot_safety_package", args)
        assert env.error_code == "INVALID_ARGUMENTS"
        assert "would change the filter that was tested" in (env.error_message or "")
    own = _ok(
        h.invoke(
            "export.ros2_robot_safety_package",
            {
                "tested_filter": False,
                "control_rate_hz": 200,
                "velocity_limits": [45] * 6,
            },
        )
    )
    assert own["tested_in"] is None and own["control_rate_hz"] == 200.0
    assert own["joints"][0]["max_velocity"] == pytest.approx(0.785398, rel=1e-5)

    # A new test outdates the package that was made from the old one.
    _ok(h.invoke("export.ros2_robot_safety_package", {}))
    _ok(h.invoke("control.robot_mpc_track", {**swing, "floor_z_mm": 80}))
    steps = {s["capability"]: s for s in h.robot_status()["steps"]}
    assert steps["export.ros2_robot_safety_package"]["state"] == "out_of_date"


def test_a_filter_that_let_the_robot_touch_something_is_not_shipped(
    tmp_path: Path,
) -> None:
    h = FormaMechAgentHarness(tmp_path)
    _ok(h.invoke("robotics.import_robot", {"builtin": "demo_arm_6dof"}))
    swing = {
        "target_joint_positions": [-50, 45, -100, 0, -35, 0],
        "start_joint_positions": [-60, 45, -100, 0, -35, 0],
        "floor_z_mm": 100,
        "filter_type": "fast",
        "steps": 5,
    }
    _ok(h.invoke("control.robot_mpc_track", swing))
    guard = tmp_path / "robots/formamech_demo_arm.guard.json"
    doc = json.loads(guard.read_text())
    doc["tested_in"]["clear"] = False
    guard.write_text(json.dumps(doc))
    env = h.invoke("export.ros2_robot_safety_package", {})
    assert not env.ok
    assert "touched something in the run" in (env.error_message or "")

    # A robot that changed since needs a new test, and a plan says so before anything runs.
    guard.write_text(json.dumps({**doc, "model_sha256": "0" * 64}))
    env = h.invoke("export.ros2_robot_safety_package", {})
    assert "robot changed after its filter was tested" in (env.error_message or "")
    dry = h.invoke("export.ros2_robot_safety_package", {}, dry_run=True)
    assert dry.ok
    (need,) = [
        n for n in (dry.result or {})["inputs"]["needs"] if n["kind"] == "robot_guard"
    ]
    assert need["status"] == "stale"


def test_a_part_alone_is_exported_with_the_brief_density(tmp_path: Path) -> None:
    h = _project(tmp_path)
    _ok(h.invoke("robotics.part_interface_stiffness", {}))
    out = _ok(h.invoke("export.robot_model", {"part_only": True, "compliant": True}))
    manifest = json.loads(
        (tmp_path / out["output_dir"] / "formamech_part_model.export.json").read_text()
    )
    assert manifest["total_mass_kg"] == pytest.approx(60 * 12 * 8 * 1.2e-6)
    assert out["source"] == "part"
    assert out["compliance"] is not None


def test_the_mount_takes_the_density_of_the_brief_material(tmp_path: Path) -> None:
    h = _project(tmp_path)
    _ok(h.invoke("robotics.import_robot", {"builtin": "demo_arm_6dof"}))
    mounted = _ok(h.invoke("robotics.mount_part_on_robot", {}))
    assert mounted["density_kg_m3"] == pytest.approx(1200.0)
    assert mounted["mass_kg"] == pytest.approx(60 * 12 * 8 * 1.2e-6)


def test_refusals_say_what_to_do(tmp_path: Path) -> None:
    h = _project(tmp_path, brief=False)
    env = h.invoke("robotics.part_interface_stiffness", {})
    assert not env.ok and "brief" in str(env.error_message)
    env = h.invoke(
        "robotics.part_interface_stiffness",
        {"held_faces": ["x_min"], "interface_faces": ["x_max"]},
    )
    assert not env.ok and "youngs_modulus_mpa" in str(env.error_message)
    _ok(h.invoke("robotics.import_robot", {"builtin": "demo_arm_6dof"}))
    env = h.invoke(
        "robotics.mount_part_on_robot", {"density_kg_m3": 1200.0, "compliant": True}
    )
    assert not env.ok
    assert env.document()["error_code"] == "RESOURCE_NOT_FOUND"
    assert "part_interface_stiffness" in str(env.error_message)
    _ok(
        h.invoke(
            "robotics.part_interface_stiffness",
            {
                "held_faces": ["x_min"],
                "interface_faces": ["x_max"],
                "youngs_modulus_mpa": 25.0,
                "poisson_ratio": 0.45,
            },
        )
    )
    # The part is re-meshed: the saved stiffness no longer belongs to it.
    Workbench3DWorkspace(tmp_path / "study_3d").import_canonical_mesh(
        make_brick_tet10_mesh(50.0, 12.0, 8.0, 10, 2, 2), source="shorter finger"
    )
    env = h.invoke(
        "robotics.mount_part_on_robot", {"density_kg_m3": 1200.0, "compliant": True}
    )
    assert not env.ok and "another mesh" in str(env.error_message)
    env = h.invoke("export.robot_model", {"part_only": True})
    assert not env.ok and "density_kg_m3" in str(env.error_message)


def test_an_export_says_when_the_part_mesh_changed_since_mounting(
    tmp_path: Path,
) -> None:
    h = _project(tmp_path)
    _ok(h.invoke("robotics.import_robot", {"builtin": "demo_arm_6dof"}))
    _ok(h.invoke("robotics.mount_part_on_robot", {}))
    Workbench3DWorkspace(tmp_path / "study_3d").import_canonical_mesh(
        make_brick_tet10_mesh(50.0, 12.0, 8.0, 10, 2, 2), source="shorter finger"
    )
    out = _ok(h.invoke("export.robot_model", {"formats": ["mjcf"]}))
    assert not out["part_surface_exported"]
    assert any("bounding box" in n for n in out["notes"]["mjcf"])


FIXTURE = (
    Path(__file__).resolve().parents[2]
    / "frontend"
    / "workbench"
    / "src"
    / "__tests__"
    / "robotExports.fixture.json"
)
# Keyed by face, format or topic name rather than by schema.
_NAMED_KEYS = {
    "held_faces",
    "checks",
    "notes",
    "topics",
    "units",
    "material",
    "guard_status_share",
}


def _keys(doc: Any, prefix: str = "") -> set[str]:
    out: set[str] = set()
    if isinstance(doc, dict):
        for k, v in doc.items():
            out.add(prefix + k)
            if k not in _NAMED_KEYS:
                out |= _keys(v, prefix + k + ".")
    elif isinstance(doc, list) and doc and isinstance(doc[0], dict):
        out |= _keys(doc[0], prefix + "[].")
    return out


def test_the_frontend_fixture_has_the_fields_the_runs_return(tmp_path: Path) -> None:
    """The Workbench views are tested on ``robotExports.fixture.json``; keep it in step.

    If this fails after a change to a result, regenerate the fixture with the same calls and
    update the types in ``frontend/workbench/src/lib/robotExports.ts``.
    """
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    h = _project(tmp_path)
    current = {"stiffness": _ok(h.invoke("robotics.part_interface_stiffness", {}))}
    _ok(h.invoke("robotics.import_robot", {"builtin": "demo_arm_6dof"}))
    current["mount"] = _ok(
        h.invoke(
            "robotics.mount_part_on_robot", {"density_kg_m3": 1200.0, "compliant": True}
        )
    )
    current["export"] = _ok(h.invoke("export.robot_model", {}))
    current["flexible"] = _ok(h.invoke("robotics.reduce_flexible_part", {}))
    current["flexible_part"] = _ok(
        h.invoke("export.robot_model", {"flexible": True, "output_dir": "exports/flex"})
    )["flexible_part"]
    current["mpc"] = _ok(
        h.invoke(
            "control.robot_mpc_track",
            {
                "start_joint_positions": [-60, 45, -100, 0, -35, 0],
                "target_joint_positions": [60, 45, -100, 0, -35, 0],
                "payload_range_kg": [0, 4],
                "floor_z_mm": 150,
                "keep_out_center_mm": [560, 0, 120],
                "keep_out_radius_mm": 90,
                "filter_type": "fast",
                "steps": 6,
            },
        )
    )
    current["ros2"] = _ok(h.invoke("export.ros2_robot_safety_package", {}))
    for name, doc in current.items():
        assert _keys(fixture[name]) == _keys(doc), name
        assert fixture[name].get("schema") == doc.get("schema")
