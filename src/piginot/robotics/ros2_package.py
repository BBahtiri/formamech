"""Generate a ROS 2 (``ament_python``) safety-node package for an imported robot.

The package is code, not an interface description: ``colcon build`` it in a ROS 2 Humble or Jazzy
workspace and ``ros2 launch <package> safety.launch.py`` runs a node that sits between a controller
and the robot driver. Each control tick it takes the controller's joint position targets and the
measured joint states and publishes targets that

* stay inside the joint limits of the FormaMech robot model, less a margin;
* move no faster than each joint's velocity limit allows in one tick;
* hold the last safe target (fail closed) when the command is malformed or not finite, when it
  stops arriving, or when joint states are missing or stale.

It also publishes the smallest remaining distance to a limit as a fraction of half the range, so a
supervisor can see how close the robot runs. The safety logic lives in ``safety_core.py``, which has
no ROS imports, and the package ships its own unit tests for it. The guard enforces kinematic
limits only: it is not a certified safety function, and the conformal contact barrier of a
surrogate bundle is a separate runtime.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Final

from piginot.contracts.canonical import canonical_json_bytes
from piginot.robotics.robot_model import RobotModel

ROS2_PACKAGE_SCHEMA: Final = "formamech.ros2-safety-package-v1"
_PKG_RE: Final = re.compile(r"^[a-z][a-z0-9_]{1,62}$")


SAFETY_CORE = '''"""Joint-limit, rate and watchdog guard. Pure Python: no ROS imports, unit-testable anywhere."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

STATUS_OK = "ok"
STATUS_CLAMPED = "clamped"
STATUS_WAITING = "waiting_for_state"
STATUS_STALE_STATE = "stale_joint_state"
STATUS_BAD_COMMAND = "rejected_command"
STATUS_TIMEOUT = "command_timeout"


@dataclass
class GuardConfig:
    joint_names: list[str]
    lower: list[float]  # rad or m; -inf for a continuous joint
    upper: list[float]
    max_velocity: list[float]  # rad/s or m/s
    rate_hz: float
    margin: list[float]  # rad or m kept clear of each limit
    command_timeout_s: float
    state_timeout_s: float

    def __post_init__(self) -> None:
        n = len(self.joint_names)
        for name in ("lower", "upper", "max_velocity", "margin"):
            if len(getattr(self, name)) != n:
                raise ValueError(f"{name} needs {n} values")
        if not (self.rate_hz > 0.0):
            raise ValueError("rate_hz must be positive")
        for v in self.max_velocity:
            if not (v > 0.0 and math.isfinite(v)):
                raise ValueError("every max_velocity must be positive and finite")


@dataclass
class GuardOutput:
    target: list[float]
    margin_fraction: float
    status: str


@dataclass
class JointLimitGuard:
    config: GuardConfig
    _safe: list[float] | None = field(default=None, init=False)
    _cmd: list[float] | None = field(default=None, init=False)
    _cmd_time: float = field(default=-math.inf, init=False)
    _state: list[float] | None = field(default=None, init=False)
    _state_time: float = field(default=-math.inf, init=False)

    def set_state(self, now_s: float, names: list[str], positions: list[float]) -> None:
        """Record measured positions (any joint order; extra joints are ignored)."""
        index = {n: i for i, n in enumerate(names)}
        try:
            values = [float(positions[index[n]]) for n in self.config.joint_names]
        except (KeyError, IndexError):
            return
        if all(math.isfinite(v) for v in values):
            self._state, self._state_time = values, now_s

    def set_command(self, now_s: float, values: list[float]) -> bool:
        """Record a target in the configured joint order; malformed targets are refused."""
        if len(values) != len(self.config.joint_names) or not all(
            math.isfinite(float(v)) for v in values
        ):
            self._cmd = None
            self._cmd_time = now_s
            return False
        self._cmd, self._cmd_time = [float(v) for v in values], now_s
        return True

    def _margin_fraction(self, target: list[float]) -> float:
        frac = 1.0
        c = self.config
        for x, lo, hi in zip(target, c.lower, c.upper):
            if math.isinf(lo) or math.isinf(hi) or hi <= lo:
                continue
            half = 0.5 * (hi - lo)
            frac = min(frac, max(0.0, min(x - lo, hi - x)) / half)
        return frac

    def tick(self, now_s: float) -> GuardOutput:
        c = self.config
        if self._state is None:
            return GuardOutput([], 0.0, STATUS_WAITING)
        if self._safe is None:
            self._safe = list(self._state)
        if now_s - self._state_time > c.state_timeout_s:
            return GuardOutput(list(self._safe), self._margin_fraction(self._safe), STATUS_STALE_STATE)
        if self._cmd is None:
            status = STATUS_BAD_COMMAND if self._cmd_time > -math.inf else STATUS_TIMEOUT
            return GuardOutput(list(self._safe), self._margin_fraction(self._safe), status)
        if now_s - self._cmd_time > c.command_timeout_s:
            return GuardOutput(list(self._safe), self._margin_fraction(self._safe), STATUS_TIMEOUT)
        dt = 1.0 / c.rate_hz
        out: list[float] = []
        clamped = False
        for i, x in enumerate(self._cmd):
            lo, hi = c.lower[i] + c.margin[i], c.upper[i] - c.margin[i]
            y = min(max(x, lo), hi)
            step = c.max_velocity[i] * dt
            prev = self._safe[i]
            y = min(max(y, prev - step), prev + step)
            clamped = clamped or abs(y - x) > 1e-12
            out.append(y)
        self._safe = out
        return GuardOutput(list(out), self._margin_fraction(out), STATUS_CLAMPED if clamped else STATUS_OK)
'''


SAFETY_NODE = '''"""ROS 2 node around the FormaMech joint-limit guard (generated by FormaMech)."""

from __future__ import annotations

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64, Float64MultiArray, String

from {pkg}.safety_core import GuardConfig, JointLimitGuard


class SafetyNode(Node):
    def __init__(self) -> None:
        super().__init__("{node}")
        p = self.declare_parameters(
            "",
            [
                ("joint_names", rclpy.Parameter.Type.STRING_ARRAY),
                ("lower", rclpy.Parameter.Type.DOUBLE_ARRAY),
                ("upper", rclpy.Parameter.Type.DOUBLE_ARRAY),
                ("max_velocity", rclpy.Parameter.Type.DOUBLE_ARRAY),
                ("margin", rclpy.Parameter.Type.DOUBLE_ARRAY),
                ("rate_hz", rclpy.Parameter.Type.DOUBLE),
                ("command_timeout_s", rclpy.Parameter.Type.DOUBLE),
                ("state_timeout_s", rclpy.Parameter.Type.DOUBLE),
                ("joint_state_topic", "/joint_states"),
                ("command_in_topic", "{cmd_in}"),
                ("command_out_topic", "{cmd_out}"),
                ("margin_topic", "{margin}"),
            ],
        )
        v = {{x.name: x.value for x in p}}
        self.guard = JointLimitGuard(
            GuardConfig(
                joint_names=list(v["joint_names"]),
                lower=[float(x) for x in v["lower"]],
                upper=[float(x) for x in v["upper"]],
                max_velocity=[float(x) for x in v["max_velocity"]],
                rate_hz=float(v["rate_hz"]),
                margin=[float(x) for x in v["margin"]],
                command_timeout_s=float(v["command_timeout_s"]),
                state_timeout_s=float(v["state_timeout_s"]),
            )
        )
        self.create_subscription(JointState, v["joint_state_topic"], self._on_state, 10)
        self.create_subscription(Float64MultiArray, v["command_in_topic"], self._on_cmd, 10)
        self.pub_cmd = self.create_publisher(Float64MultiArray, v["command_out_topic"], 10)
        self.pub_margin = self.create_publisher(Float64, v["margin_topic"], 10)
        self.pub_status = self.create_publisher(String, "~/status", 10)
        self.create_timer(1.0 / float(v["rate_hz"]), self._tick)

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_state(self, msg: JointState) -> None:
        self.guard.set_state(self._now(), list(msg.name), list(msg.position))

    def _on_cmd(self, msg: Float64MultiArray) -> None:
        self.guard.set_command(self._now(), list(msg.data))

    def _tick(self) -> None:
        out = self.guard.tick(self._now())
        self.pub_status.publish(String(data=out.status))
        if not out.target:
            return
        self.pub_cmd.publish(Float64MultiArray(data=out.target))
        self.pub_margin.publish(Float64(data=out.margin_fraction))


def main() -> None:
    rclpy.init()
    node = SafetyNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
'''


PACKAGE_TEST = '''"""Unit tests of the guard; run with pytest, no ROS needed."""

import math

from {pkg}.safety_core import (
    STATUS_BAD_COMMAND,
    STATUS_CLAMPED,
    STATUS_OK,
    STATUS_STALE_STATE,
    STATUS_TIMEOUT,
    GuardConfig,
    JointLimitGuard,
)


def _guard():
    return JointLimitGuard(
        GuardConfig(
            joint_names=["a", "b"],
            lower=[-1.0, -math.inf],
            upper=[1.0, math.inf],
            max_velocity=[1.0, 1.0],
            rate_hz=100.0,
            margin=[0.1, 0.0],
            command_timeout_s=0.1,
            state_timeout_s=0.1,
        )
    )


def test_clamps_to_limits_and_rate():
    g = _guard()
    g.set_state(0.0, ["b", "a"], [0.0, 0.0])
    g.set_command(0.0, [5.0, 0.005])
    out = g.tick(0.0)
    assert out.status == STATUS_CLAMPED
    assert abs(out.target[0] - 0.01) < 1e-12  # one tick at 1 rad/s and 100 Hz
    assert abs(out.target[1] - 0.005) < 1e-12
    for k in range(200):
        g.set_state(0.01 * k, ["a", "b"], out.target)
        g.set_command(0.01 * k, [5.0, 0.005])
        out = g.tick(0.01 * k)
    assert abs(out.target[0] - 0.9) < 1e-12  # upper limit less the margin


def test_fails_closed():
    g = _guard()
    g.set_state(0.0, ["a", "b"], [0.2, 0.0])
    assert g.tick(0.0).status == STATUS_TIMEOUT
    assert not g.set_command(0.0, [float("nan"), 0.0])
    assert g.tick(0.0).status == STATUS_BAD_COMMAND
    g.set_command(0.0, [0.2, 0.0])
    assert g.tick(0.0).status == STATUS_OK
    assert g.tick(0.5).status == STATUS_STALE_STATE
'''

PACKAGE_XML = """<?xml version="1.0"?>
<package format="3">
  <name>{pkg}</name>
  <version>0.1.0</version>
  <description>Joint-limit safety guard for {robot}, generated by FormaMech.</description>
  <maintainer email="maintainer@example.com">maintainer</maintainer>
  <license>MIT</license>
  <exec_depend>rclpy</exec_depend>
  <exec_depend>sensor_msgs</exec_depend>
  <exec_depend>std_msgs</exec_depend>
  <exec_depend>launch</exec_depend>
  <exec_depend>launch_ros</exec_depend>
  <test_depend>python3-pytest</test_depend>
  <export>
    <build_type>ament_python</build_type>
  </export>
</package>
"""

SETUP_PY = """from setuptools import setup

package_name = "{pkg}"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/config", ["config/limits.yaml"]),
        ("share/" + package_name + "/launch", ["launch/safety.launch.py"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    description="Joint-limit safety guard generated by FormaMech",
    license="MIT",
    tests_require=["pytest"],
    entry_points={{"console_scripts": ["safety_node = {pkg}.safety_node:main"]}},
)
"""

SETUP_CFG = """[develop]
script_dir=$base/lib/{pkg}
[install]
install_scripts=$base/lib/{pkg}
"""

LAUNCH = """import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    config = os.path.join(get_package_share_directory("{pkg}"), "config", "limits.yaml")
    return LaunchDescription(
        [Node(package="{pkg}", executable="safety_node", name="{node}", parameters=[config])]
    )
"""


def _yaml_list(values: list[Any]) -> str:
    return "[" + ", ".join(json.dumps(v) for v in values) + "]"


def generate_ros2_safety_package(
    model: RobotModel,
    output_dir: Path,
    *,
    package_name: str,
    node_name: str,
    control_rate_hz: float,
    margin_fraction: float = 0.02,
    command_timeout_s: float | None = None,
    state_timeout_s: float | None = None,
    command_in_topic: str = "/controller/nominal_cmd",
    command_out_topic: str = "/controller/safe_cmd",
    margin_topic: str = "/formamech/limit_margin",
) -> dict[str, Any]:
    """Write the package under ``output_dir / package_name`` and return its manifest."""
    if _PKG_RE.fullmatch(package_name) is None:
        raise ValueError(
            "package_name must be lower case letters, digits and '_' (ROS 2 package rules)"
        )
    if not (math.isfinite(control_rate_hz) and 1.0 <= control_rate_hz <= 10_000.0):
        raise ValueError("control_rate_hz must be between 1 and 10000")
    if not (0.0 <= margin_fraction < 0.5):
        raise ValueError("margin_fraction must be in [0, 0.5)")
    joints = model.moving_joints
    if not joints:
        raise ValueError("the robot has no moving joints to guard")
    missing = [j.name for j in joints if j.velocity_limit is None]
    if missing:
        raise ValueError(
            "the guard needs a velocity limit for every joint; the robot file has none for "
            + ", ".join(missing)
        )
    period = 1.0 / control_rate_hz
    cmd_timeout = command_timeout_s if command_timeout_s is not None else 5.0 * period
    st_timeout = state_timeout_s if state_timeout_s is not None else 5.0 * period
    lower: list[float] = []
    upper: list[float] = []
    margin: list[float] = []
    for j in joints:
        if j.kind == "continuous" or j.lower is None or j.upper is None:
            lower.append(-math.inf)
            upper.append(math.inf)
            margin.append(0.0)
        else:
            lower.append(float(j.lower))
            upper.append(float(j.upper))
            margin.append(margin_fraction * (float(j.upper) - float(j.lower)))
    root = output_dir / package_name
    pkg_dir = root / package_name
    for d in (
        pkg_dir,
        root / "resource",
        root / "config",
        root / "launch",
        root / "test",
    ):
        d.mkdir(parents=True, exist_ok=True)
    fmt = {
        "pkg": package_name,
        "node": node_name,
        "robot": model.name,
        "cmd_in": command_in_topic,
        "cmd_out": command_out_topic,
        "margin": margin_topic,
    }

    def yaml_float(v: float) -> str:
        return (
            ".inf" if v == math.inf else "-.inf" if v == -math.inf else repr(float(v))
        )

    limits_yaml = "\n".join(
        [
            f"# Generated by FormaMech from robot {model.name} (model {model.model_sha256}).",
            "# Positions in rad (revolute) or m (prismatic); velocities per second.",
            f"{node_name}:",
            "  ros__parameters:",
            f"    joint_names: {_yaml_list([j.name for j in joints])}",
            "    lower: [" + ", ".join(yaml_float(v) for v in lower) + "]",
            "    upper: [" + ", ".join(yaml_float(v) for v in upper) + "]",
            "    max_velocity: "
            + _yaml_list([float(j.velocity_limit or 0.0) for j in joints]),
            "    margin: [" + ", ".join(yaml_float(v) for v in margin) + "]",
            f"    rate_hz: {float(control_rate_hz)!r}",
            f"    command_timeout_s: {float(cmd_timeout)!r}",
            f"    state_timeout_s: {float(st_timeout)!r}",
            f"    command_in_topic: {json.dumps(command_in_topic)}",
            f"    command_out_topic: {json.dumps(command_out_topic)}",
            f"    margin_topic: {json.dumps(margin_topic)}",
            "",
        ]
    )
    readme = "\n".join(
        [
            f"# {package_name}",
            "",
            f"Joint-limit safety guard for `{model.name}`, generated by FormaMech from robot model "
            f"`{model.model_sha256[:12]}`.",
            "",
            "```bash",
            "colcon build --packages-select " + package_name,
            f"ros2 launch {package_name} safety.launch.py",
            "```",
            "",
            f"Send position targets in this joint order to `{command_in_topic}` "
            "(`std_msgs/Float64MultiArray`):",
            "",
            *[f"- `{j.name}`" for j in joints],
            "",
            f"Safe targets come out on `{command_out_topic}`, the smallest remaining distance to a "
            f"limit (fraction of half the range) on `{margin_topic}`, and the guard state on "
            "`~/status`. Without fresh joint states or commands the node holds the last safe "
            "target. It enforces kinematic limits only and is not a certified safety function.",
            "",
        ]
    )
    texts = {
        "package.xml": PACKAGE_XML.format(**fmt),
        "setup.py": SETUP_PY.format(**fmt),
        "setup.cfg": SETUP_CFG.format(**fmt),
        f"resource/{package_name}": "",
        f"{package_name}/__init__.py": "",
        f"{package_name}/safety_core.py": SAFETY_CORE,
        f"{package_name}/safety_node.py": SAFETY_NODE.format(**fmt),
        "config/limits.yaml": limits_yaml,
        "launch/safety.launch.py": LAUNCH.format(**fmt),
        "test/test_safety_core.py": PACKAGE_TEST.format(**fmt),
        "README.md": readme,
    }
    files: list[dict[str, str]] = []
    for rel, text in sorted(texts.items()):
        data = text.encode("utf-8")
        (root / rel).write_bytes(data)
        files.append(
            {
                "path": f"{package_name}/{rel}",
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        )
    manifest: dict[str, Any] = {
        "schema": ROS2_PACKAGE_SCHEMA,
        "package": package_name,
        "node_name": node_name,
        "robot": model.name,
        "model_sha256": model.model_sha256,
        "control_rate_hz": float(control_rate_hz),
        "joints": [
            {
                "name": j.name,
                "kind": j.kind,
                "lower": None if math.isinf(lo) else lo,
                "upper": None if math.isinf(hi) else hi,
                "max_velocity": float(j.velocity_limit or 0.0),
                "margin": m,
            }
            for j, lo, hi, m in zip(joints, lower, upper, margin, strict=True)
        ],
        "topics": {
            "joint_states_in": "/joint_states",
            "command_in": command_in_topic,
            "command_out": command_out_topic,
            "limit_margin": margin_topic,
        },
        "fail_closed_behavior": "hold_last_safe_target_on_bad_or_missing_command_or_stale_state",
        "files": files,
        "scope": (
            "Generated ROS 2 code that enforces the robot model's joint position and velocity "
            "limits with a watchdog. Not a certified safety function; it was not run on ROS here, "
            "only its guard logic was tested."
        ),
    }
    manifest["manifest_sha256"] = hashlib.sha256(
        canonical_json_bytes(manifest)
    ).hexdigest()
    (root / "formamech_manifest.json").write_bytes(canonical_json_bytes(manifest))
    return manifest


__all__ = ("ROS2_PACKAGE_SCHEMA", "generate_ros2_safety_package")
