"""The generated ROS 2 safety package: valid Python, a working guard, and its own tests pass."""

from __future__ import annotations

import importlib
import importlib.util
import math
import py_compile
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from piginot.robotics.robot_import import load_builtin_robot
from piginot.robotics.ros2_package import (
    ROS2_PACKAGE_SCHEMA,
    generate_ros2_safety_package,
)


def _generate(tmp_path: Path) -> tuple[dict[str, object], Path]:
    model = load_builtin_robot("demo_arm_6dof")
    manifest = generate_ros2_safety_package(
        model,
        tmp_path,
        package_name="demo_arm_safety",
        node_name="demo_arm_safety",
        control_rate_hz=250.0,
    )
    return manifest, tmp_path / "demo_arm_safety"


def test_every_generated_python_file_compiles(tmp_path: Path) -> None:
    manifest, root = _generate(tmp_path)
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
    yaml = (root / "config" / "limits.yaml").read_text(encoding="utf-8")
    assert "shoulder_pan" in yaml and "rate_hz: 250.0" in yaml


def test_the_generated_guard_keeps_the_demo_arm_inside_its_limits(
    tmp_path: Path,
) -> None:
    manifest, root = _generate(tmp_path)
    sys.path.insert(0, str(root))
    try:
        core = importlib.import_module("demo_arm_safety.safety_core")
        joints = manifest["joints"]
        assert isinstance(joints, list)
        cfg = core.GuardConfig(
            joint_names=[j["name"] for j in joints],
            lower=[j["lower"] for j in joints],
            upper=[j["upper"] for j in joints],
            max_velocity=[j["max_velocity"] for j in joints],
            rate_hz=250.0,
            margin=[j["margin"] for j in joints],
            command_timeout_s=0.02,
            state_timeout_s=0.02,
        )
        guard = core.JointLimitGuard(cfg)
        names = cfg.joint_names
        q = [0.0] * len(names)
        target = [10.0] * len(names)  # far beyond every limit
        t = 0.0
        out = None
        for _ in range(2000):
            guard.set_state(t, names, q)
            guard.set_command(t, target)
            out = guard.tick(t)
            for i, (a, b) in enumerate(zip(q, out.target, strict=True)):
                assert abs(b - a) <= cfg.max_velocity[i] / 250.0 + 1e-12
            q = out.target
            t += 1.0 / 250.0
        assert out is not None and out.status == core.STATUS_CLAMPED
        for x, hi, m in zip(q, cfg.upper, cfg.margin, strict=True):
            assert x == pytest.approx(hi - m)
        assert out.margin_fraction == pytest.approx(0.04)
        # Commands stop arriving: the guard holds the last safe target.
        held = guard.tick(t + 1.0)
        assert held.status in (core.STATUS_TIMEOUT, core.STATUS_STALE_STATE)
        assert held.target == q
    finally:
        sys.path.remove(str(root))
        for mod in [m for m in sys.modules if m.startswith("demo_arm_safety")]:
            del sys.modules[mod]


def test_the_package_ships_tests_that_pass(tmp_path: Path) -> None:
    _, root = _generate(tmp_path)
    sys.path.insert(0, str(root))
    try:
        spec = importlib.util.spec_from_file_location(
            "generated_guard_tests", root / "test" / "test_safety_core.py"
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.test_clamps_to_limits_and_rate()
        module.test_fails_closed()
    finally:
        sys.path.remove(str(root))
        for mod in [m for m in sys.modules if m.startswith("demo_arm_safety")]:
            del sys.modules[mod]


def test_refusals(tmp_path: Path) -> None:
    model = load_builtin_robot("demo_arm_6dof")
    with pytest.raises(ValueError, match="package_name"):
        generate_ros2_safety_package(
            model,
            tmp_path,
            package_name="Bad-Name",
            node_name="n",
            control_rate_hz=100.0,
        )
    with pytest.raises(ValueError, match="control_rate_hz"):
        generate_ros2_safety_package(
            model,
            tmp_path,
            package_name="ok_pkg",
            node_name="n",
            control_rate_hz=math.inf,
        )
    first = model.joints[0]
    no_velocity = replace(
        model, joints=(replace(first, velocity_limit=None), *model.joints[1:])
    )
    with pytest.raises(ValueError, match="velocity limit"):
        generate_ros2_safety_package(
            no_velocity,
            tmp_path,
            package_name="ok_pkg",
            node_name="n",
            control_rate_hz=100.0,
        )
