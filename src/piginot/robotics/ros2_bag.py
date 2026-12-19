"""Write a run's sensor readings as a ROS 2 bag, so ROS tools can replay and plot them.

The bag is rosbag2's sqlite3 storage at metadata version 5, the format ROS 2 Humble writes and
every later release reads: a directory with ``metadata.yaml`` and one ``.db3`` file. Messages are
standard types serialised as CDR (little endian), so ``ros2 bag play``, Foxglove and PlotJuggler
open it without FormaMech:

* ``/imu/data`` (``sensor_msgs/msg/Imu``): gyro and accelerometer in the IMU link's frame. The
  orientation field is marked unknown (covariance ``-1``), as REP 145 asks of a raw IMU.
* ``/joint_states`` (``sensor_msgs/msg/JointState``): encoder positions and velocities, and the
  joint torque the drives applied.
* ``/ft/<foot>`` (``geometry_msgs/msg/WrenchStamped``): each ankle force/torque sensor.
* ``/odometry/estimate`` and ``/odometry/ground_truth`` (``nav_msgs/msg/Odometry``): the state
  estimator's base pose and twist and the simulation's true one, ``odom`` to the IMU link.

Time stamps are simulation time from 0. Only the standard library writes it (``sqlite3``).
"""

from __future__ import annotations

import math
import re
import sqlite3
import struct
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from piginot.robotics.state_estimation import (
        SensorReadings,
        SensorSpec,
        StateEstimate,
    )

FloatArray = NDArray[np.float64]

BAG_FORMAT: Final = "rosbag2 sqlite3, metadata version 5, for ROS 2 Humble and later"
ODOM_FRAME: Final = "odom"
_NS: Final = 1_000_000_000
_QOS: Final = (
    "- history: 3\n  depth: 0\n  reliability: 1\n  durability: 2\n"
    "  deadline:\n    sec: 2147483647\n    nsec: 4294967295\n"
    "  lifespan:\n    sec: 2147483647\n    nsec: 4294967295\n"
    "  liveliness: 1\n"
    "  liveliness_lease_duration:\n    sec: 2147483647\n    nsec: 4294967295\n"
    "  avoid_ros_namespace_conventions: false"
)
_SCHEMA_SQL: Final = """
CREATE TABLE schema(schema_version INTEGER PRIMARY KEY, ros_distro TEXT NOT NULL);
CREATE TABLE metadata(id INTEGER PRIMARY KEY, metadata_version INTEGER NOT NULL,
  metadata TEXT NOT NULL);
CREATE TABLE topics(id INTEGER PRIMARY KEY, name TEXT NOT NULL, type TEXT NOT NULL,
  serialization_format TEXT NOT NULL, offered_qos_profiles TEXT NOT NULL);
CREATE TABLE messages(id INTEGER PRIMARY KEY, topic_id INTEGER NOT NULL,
  timestamp INTEGER NOT NULL, data BLOB NOT NULL);
CREATE INDEX timestamp_idx ON messages (timestamp ASC);
INSERT INTO schema(schema_version, ros_distro) VALUES (3, 'humble');
"""


class Cdr:
    """A little-endian CDR (XCDR1) writer for ROS 2 messages."""

    def __init__(self) -> None:
        self.buf = bytearray(b"\x00\x01\x00\x00")

    def _align(self, n: int) -> None:
        pad = (-(len(self.buf) - 4)) % n
        self.buf.extend(b"\x00" * pad)

    def u32(self, value: int) -> None:
        self._align(4)
        self.buf.extend(struct.pack("<I", value))

    def i32(self, value: int) -> None:
        self._align(4)
        self.buf.extend(struct.pack("<i", value))

    def f64(self, *values: float) -> None:
        self._align(8)
        self.buf.extend(struct.pack(f"<{len(values)}d", *values))

    def string(self, text: str) -> None:
        raw = text.encode("utf-8") + b"\x00"
        self.u32(len(raw))
        self.buf.extend(raw)

    def f64_seq(self, values: Sequence[float]) -> None:
        self.u32(len(values))
        if values:
            self.f64(*values)

    def string_seq(self, texts: Sequence[str]) -> None:
        self.u32(len(texts))
        for text in texts:
            self.string(text)

    def header(self, stamp_ns: int, frame: str) -> None:
        self.i32(stamp_ns // _NS)
        self.u32(stamp_ns % _NS)
        self.string(frame)

    def bytes(self) -> bytes:
        return bytes(self.buf)


def quaternion_xyzw(r: FloatArray) -> tuple[float, float, float, float]:
    """The unit quaternion ``(x, y, z, w)`` of a rotation matrix, ``w >= 0``."""
    m = np.asarray(r, dtype=np.float64)
    tr = float(m[0, 0] + m[1, 1] + m[2, 2])
    if tr > 0.0:
        s = 2.0 * float(np.sqrt(tr + 1.0))
        w, x = 0.25 * s, (m[2, 1] - m[1, 2]) / s
        y, z = (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * float(np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]))
        w, x = (m[2, 1] - m[1, 2]) / s, 0.25 * s
        y, z = (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * float(np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]))
        w, x = (m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s
        y, z = 0.25 * s, (m[1, 2] + m[2, 1]) / s
    else:
        s = 2.0 * float(np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]))
        w, x = (m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s
        y, z = (m[1, 2] + m[2, 1]) / s, 0.25 * s
    q = np.array([x, y, z, w], dtype=np.float64)
    q = q / float(np.linalg.norm(q))
    if q[3] < 0.0:
        q = -q
    return float(q[0]), float(q[1]), float(q[2]), float(q[3])


def _diag(values: Sequence[float], size: int) -> list[float]:
    out = [0.0] * (size * size)
    for i, v in enumerate(values):
        out[i * size + i] = float(v)
    return out


def imu_message(
    stamp_ns: int,
    frame: str,
    gyro: FloatArray,
    accel: FloatArray,
    gyro_var: float,
    accel_var: float,
) -> bytes:
    """``sensor_msgs/msg/Imu`` without an orientation (REP 145: covariance ``-1``)."""
    c = Cdr()
    c.header(stamp_ns, frame)
    c.f64(0.0, 0.0, 0.0, 1.0)
    c.f64(-1.0, *([0.0] * 8))
    c.f64(*(float(v) for v in gyro))
    c.f64(*_diag([gyro_var] * 3, 3))
    c.f64(*(float(v) for v in accel))
    c.f64(*_diag([accel_var] * 3, 3))
    return c.bytes()


def joint_state_message(
    stamp_ns: int,
    names: Sequence[str],
    position: FloatArray,
    velocity: FloatArray,
    effort: FloatArray,
) -> bytes:
    """``sensor_msgs/msg/JointState``."""
    c = Cdr()
    c.header(stamp_ns, "")
    c.string_seq(list(names))
    c.f64_seq([float(v) for v in position])
    c.f64_seq([float(v) for v in velocity])
    c.f64_seq([float(v) for v in effort])
    return c.bytes()


def wrench_message(
    stamp_ns: int, frame: str, force: FloatArray, torque: FloatArray
) -> bytes:
    """``geometry_msgs/msg/WrenchStamped``."""
    c = Cdr()
    c.header(stamp_ns, frame)
    c.f64(*(float(v) for v in force))
    c.f64(*(float(v) for v in torque))
    return c.bytes()


def odometry_message(
    stamp_ns: int,
    child: str,
    position: FloatArray,
    rotation: FloatArray,
    velocity_world: FloatArray,
    rate_body: FloatArray,
) -> bytes:
    """``nav_msgs/msg/Odometry`` in ``odom``; the twist in the child frame, as REP 105 says."""
    c = Cdr()
    c.header(stamp_ns, ODOM_FRAME)
    c.string(child)
    c.f64(*(float(v) for v in position))
    c.f64(*quaternion_xyzw(rotation))
    c.f64(*([0.0] * 36))
    c.f64(*(float(v) for v in np.asarray(rotation).T @ np.asarray(velocity_world)))
    c.f64(*(float(v) for v in rate_body))
    c.f64(*([0.0] * 36))
    return c.bytes()


def _topic_part(name: str) -> str:
    part = re.sub(r"[^A-Za-z0-9_]", "_", name)
    return part if part and not part[0].isdigit() else f"f_{part}"


def _metadata(
    db_name: str,
    topics: Sequence[tuple[str, str, int]],
    start_ns: int,
    duration_ns: int,
) -> str:
    total = sum(n for _, _, n in topics)
    lines = [
        "rosbag2_bagfile_information:",
        "  version: 5",
        "  storage_identifier: sqlite3",
        "  duration:",
        f"    nanoseconds: {duration_ns}",
        "  starting_time:",
        f"    nanoseconds_since_epoch: {start_ns}",
        f"  message_count: {total}",
        "  topics_with_message_count:",
    ]
    qos = _QOS.replace("\n", "\\n")
    for name, kind, count in topics:
        lines += [
            "    - topic_metadata:",
            f"        name: {name}",
            f"        type: {kind}",
            "        serialization_format: cdr",
            f'        offered_qos_profiles: "{qos}"',
            f"      message_count: {count}",
        ]
    lines += [
        '  compression_format: ""',
        '  compression_mode: ""',
        "  relative_file_paths:",
        f"    - {db_name}",
        "  files:",
        f"    - path: {db_name}",
        "      starting_time:",
        f"        nanoseconds_since_epoch: {start_ns}",
        "      duration:",
        f"        nanoseconds: {duration_ns}",
        f"      message_count: {total}",
    ]
    return "\n".join(lines) + "\n"


def write_sensor_bag(
    bag_dir: Path,
    readings: SensorReadings,
    est: StateEstimate,
    *,
    joint_names: Sequence[str],
    imu_link: str,
    feet: Sequence[str],
    spec: SensorSpec,
    robot_name: str = "robot",
) -> dict[str, Any]:
    """Write ``readings`` and ``est`` to the bag directory ``bag_dir`` (module text).

    A bag this function wrote before in ``bag_dir`` is replaced; any other file there is a
    refusal, so nothing the user put in that directory is lost.
    """
    bag_dir = Path(bag_dir)
    db_name = f"{bag_dir.name}_0.db3"
    ours = {db_name, "metadata.yaml", f"{db_name}-journal"}
    if bag_dir.exists():
        if not bag_dir.is_dir():
            raise ValueError(f"{bag_dir.name} exists and is not a directory")
        foreign = sorted(p.name for p in bag_dir.iterdir() if p.name not in ours)
        if foreign:
            raise ValueError(
                f"{bag_dir.name} holds files a sensor bag did not write: {', '.join(foreign)}"
            )
        for name in ours:
            (bag_dir / name).unlink(missing_ok=True)
    bag_dir.mkdir(parents=True, exist_ok=True)
    joints = list(joint_names)
    if len(joints) != readings.joint_position.shape[1]:
        raise ValueError("joint_names must name each encoder")
    gyro_var = math.radians(spec.gyro_noise_deg_s) ** 2
    accel_var = spec.accel_noise_m_s2**2
    foot_topics = [f"/ft/{_topic_part(f)}" for f in feet]
    topics = [
        ("/imu/data", "sensor_msgs/msg/Imu"),
        ("/joint_states", "sensor_msgs/msg/JointState"),
        *[(t, "geometry_msgs/msg/WrenchStamped") for t in foot_topics],
        ("/odometry/estimate", "nav_msgs/msg/Odometry"),
        ("/odometry/ground_truth", "nav_msgs/msg/Odometry"),
    ]
    steps = readings.time_s.shape[0]
    stamps = [round(float(t) * _NS) for t in readings.time_s]
    est_rate = readings.gyro_rad_s - est.gyro_bias_rad_s
    conn = sqlite3.connect(bag_dir / db_name)
    try:
        conn.executescript(_SCHEMA_SQL)
        for i, (name, kind) in enumerate(topics, start=1):
            conn.execute(
                "INSERT INTO topics VALUES (?, ?, ?, ?, ?)",
                (i, name, kind, "cdr", _QOS),
            )
        rows: list[tuple[int, int, bytes]] = []
        for k in range(steps):
            ns = stamps[k]
            rows.append(
                (
                    1,
                    ns,
                    imu_message(
                        ns,
                        imu_link,
                        readings.gyro_rad_s[k],
                        readings.accel_m_s2[k],
                        gyro_var,
                        accel_var,
                    ),
                )
            )
            rows.append(
                (
                    2,
                    ns,
                    joint_state_message(
                        ns,
                        joints,
                        readings.joint_position[k],
                        readings.joint_velocity[k],
                        readings.joint_effort[k],
                    ),
                )
            )
            for f, foot in enumerate(feet):
                rows.append(
                    (
                        3 + f,
                        ns,
                        wrench_message(
                            ns,
                            foot,
                            readings.ft_force_n[k, f],
                            readings.ft_torque_nm[k, f],
                        ),
                    )
                )
            rows.append(
                (
                    3 + len(feet),
                    ns,
                    odometry_message(
                        ns,
                        imu_link,
                        est.base_position_m[k],
                        est.base_rotation[k],
                        est.base_velocity_m_s[k],
                        est_rate[k],
                    ),
                )
            )
            rows.append(
                (
                    4 + len(feet),
                    ns,
                    odometry_message(
                        ns,
                        imu_link,
                        readings.true_base_position_m[k],
                        readings.true_base_rotation[k],
                        readings.true_base_velocity_m_s[k],
                        readings.true_body_rate_rad_s[k],
                    ),
                )
            )
        conn.executemany(
            "INSERT INTO messages (topic_id, timestamp, data) VALUES (?, ?, ?)", rows
        )
        duration = stamps[-1] - stamps[0] if steps else 0
        counts = [(name, kind, steps) for name, kind in topics]
        meta = _metadata(db_name, counts, stamps[0] if steps else 0, duration)
        conn.execute(
            "INSERT INTO metadata (metadata_version, metadata) VALUES (?, ?)", (5, meta)
        )
        conn.commit()
    finally:
        conn.close()
    (bag_dir / "metadata.yaml").write_text(meta, encoding="utf-8")
    return {
        "format": BAG_FORMAT,
        "directory": bag_dir.name,
        "files": ["metadata.yaml", db_name],
        "robot": robot_name,
        "messages": steps * len(topics),
        "duration_s": round(duration / _NS, 6),
        "topics": [
            {"name": name, "type": kind, "messages": steps} for name, kind in topics
        ],
        "frames": {"world": ODOM_FRAME, "imu": imu_link, "feet": list(feet)},
    }


__all__ = (
    "BAG_FORMAT",
    "Cdr",
    "imu_message",
    "joint_state_message",
    "odometry_message",
    "quaternion_xyzw",
    "wrench_message",
    "write_sensor_bag",
)
