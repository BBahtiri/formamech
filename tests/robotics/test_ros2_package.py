"""The generated ROS 2 package: valid Python that runs the tested filter from its own file."""

from __future__ import annotations

import json
import os
import py_compile
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from piginot.robotics import command_guard
from piginot.robotics.guard_setup import guard_document
from piginot.robotics.robot_import import load_builtin_robot
from piginot.robotics.ros2_package import (
    ROS2_PACKAGE_SCHEMA,
    generate_ros2_safety_package,
    guarded_things,
)

TESTED = {
    "capability": "control.robot_mpc_track",
    "payload_range_kg": [0.0, 2.0],
    "run_s": 1.8,
    "acted": True,
    "clear": True,
    "closest_mm": 12.5,
}


def _generate(
    tmp_path: Path, tested: bool = True, **given: Any
) -> tuple[dict[str, Any], Path, dict[str, Any]]:
    model = load_builtin_robot("demo_arm_6dof")
    guard = guard_document(model, **{"rate_hz": 250.0, "floor_z_mm": 50.0, **given})
    if tested:
        guard["tested_in"] = TESTED
    manifest = generate_ros2_safety_package(
        guard, tmp_path, package_name="demo_arm_safety", node_name="demo_arm_safety"
    )
    return manifest, tmp_path / "demo_arm_safety", guard


def test_every_generated_python_file_compiles(tmp_path: Path) -> None:
    manifest, root, _ = _generate(tmp_path)
    assert manifest["schema"] == ROS2_PACKAGE_SCHEMA
    py_files = sorted(root.rglob("*.py"))
    assert {p.name for p in py_files} >= {
        "setup.py",
        "safety_core.py",
        "safety_node.py",
        "safety.launch.py",
        "test_safety_core.py",
    }
    for path in py_files:
        py_compile.compile(str(path), doraise=True)
    xml = (root / "package.xml").read_text(encoding="utf-8")
    assert "<build_type>ament_python</build_type>" in xml
    assert "python3-numpy" in xml
    listed = {f["path"] for f in manifest["files"]}
    assert "demo_arm_safety/config/guard.json" in listed


def test_the_node_ships_the_tested_filter_and_its_file(tmp_path: Path) -> None:
    manifest, root, guard = _generate(tmp_path)
    core = (root / "demo_arm_safety" / "safety_core.py").read_text(encoding="utf-8")
    assert core == Path(command_guard.__file__).read_text(encoding="utf-8")
    shipped = json.loads((root / "config" / "guard.json").read_text(encoding="utf-8"))
    assert shipped["joints"] == json.loads(json.dumps(guard["joints"]))
    assert manifest["tested_in"] == TESTED
    assert "clear of a floor at 50 mm" in manifest["keeps"]
    assert "control.robot_mpc_track" in (root / "README.md").read_text(encoding="utf-8")


def test_a_filter_nobody_ran_says_so(tmp_path: Path) -> None:
    manifest, root, _ = _generate(tmp_path, tested=False)
    assert manifest["tested_in"] is None
    assert "was not run in simulation" in (root / "README.md").read_text(
        encoding="utf-8"
    )


def test_what_the_node_keeps_is_named() -> None:
    model = load_builtin_robot("demo_arm_6dof")
    doc = guard_document(
        model,
        rate_hz=100.0,
        keep_out_center_mm=[400.0, 0.0, 300.0],
        keep_out_radius_mm=80.0,
    )
    words = " / ".join(guarded_things(doc))
    assert "joint position, speed and acceleration limits" in words
    assert "80 mm" in words and "floor" not in words


@pytest.mark.parametrize(
    "surroundings",
    [
        {"floor_z_mm": None, "self_collision": False},
        {"floor_z_mm": 50.0, "keep_out_center_mm": [450.0, 100.0, 300.0]},
    ],
    ids=["limits only", "floor and sphere"],
)
def test_the_package_ships_tests_that_pass(
    tmp_path: Path, surroundings: dict[str, Any]
) -> None:
    """Run as a user would, with nothing of FormaMech on the path."""
    _, root, _ = _generate(tmp_path, **surroundings)
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "test"],
        cwd=root,
        env={**os.environ, "PYTHONPATH": str(root)},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 0, done.stdout[-2000:]


def test_refusals(tmp_path: Path) -> None:
    model = load_builtin_robot("demo_arm_6dof")
    guard = guard_document(model, rate_hz=100.0)
    with pytest.raises(ValueError, match="package_name"):
        generate_ros2_safety_package(
            guard, tmp_path, package_name="Bad-Name", node_name="n"
        )
    first = model.joints[0]
    no_velocity = replace(
        model, joints=(replace(first, velocity_limit=None), *model.joints[1:])
    )
    with pytest.raises(ValueError, match="velocity limit"):
        guard_document(no_velocity, rate_hz=100.0)
