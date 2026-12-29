"""A walking robot from its model to C code and to the life of a part it carries.

The Unitree G1 (BeyondMimic dataset, CC-BY-4.0) gets the SO-101 mounting plate as a sensor mount on
its chest. The run walks it with the part's stress followed, exports the walking controller as C,
walks several walks that all differ, and counts what 277 s of the real robot's walking (joints and
IMU) did to the part.
"""

from __future__ import annotations

import csv
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import cad_part, shapes
from .report import Run

PERIOD_S = 0.002
_IMU = ("angular_velocity", "linear_acceleration")


@dataclass(frozen=True)
class Inputs:
    robot: Path | None  # URDF with its meshes beside it; None: the built-in biped
    part: Path
    mesh_size_mm: float
    clamped: Callable[[dict[str, Any]], bool]
    loaded: Callable[[dict[str, Any]], bool]
    link: str
    offset_mm: tuple[float, float, float]
    log: Path | None  # the real robot's rosbag; None: count the simulated walk
    walks: int


def real_inputs(files: dict[str, Path]) -> Inputs:
    plate = cad_part.real_inputs(files)
    return Inputs(
        robot=files["g1/robot/g1_29dof_rev_1_0.urdf"],
        part=plate.step,
        mesh_size_mm=plate.mesh_size_mm,
        clamped=plate.clamped,
        loaded=plate.loaded,
        link="torso_link",
        offset_mm=(120.0, 0.0, 250.0),
        log=files["g1/walk.mcap"],
        walks=8,
    )


def small_inputs(folder: Path) -> Inputs:
    """The built-in biped with a small bracket on its torso: the same steps without a download."""
    return Inputs(
        robot=None,
        part=shapes.bar(folder / "mount.step", 40.0, 20.0, 5.0),
        mesh_size_mm=2.5,
        clamped=lambda f: f["centroid_mm"][0] < -19.9,
        loaded=lambda f: f["centroid_mm"][0] > 19.9,
        link="torso",
        offset_mm=(80.0, 0.0, 100.0),
        log=None,
        walks=8,  # the fewest that robotics.part_life takes
    )


def joint_log(bag: Path, out: Path) -> dict[str, Any]:
    """The joints and the pelvis IMU of the recording, at even 2 ms steps, as a CSV.

    ``ros2_control`` publishes every hardware reading as one array, named by a second topic.
    Needs ``pip install mcap mcap-ros2-support``.
    """
    import numpy as np
    from mcap.reader import make_reader
    from mcap_ros2.decoder import DecoderFactory

    base = "/controller_manager/introspection_data/"
    names: dict[int, dict[str, int]] = {}
    wanted: list[str] = []
    joints: list[str] = []
    rows: list[list[float]] = []
    times: list[float] = []
    with bag.open("rb") as handle:
        reader = make_reader(handle, decoder_factories=[DecoderFactory()])
        topics = [base + "names", base + "values"]
        for _, channel, _, message in reader.iter_decoded_messages(topics=topics):
            if channel.topic.endswith("names"):
                names[message.names_version] = {
                    n: i for i, n in enumerate(message.names)
                }
                continue
            index = names.get(message.names_version)
            if index is None:
                continue
            if not wanted:
                joints = [
                    n.removeprefix("state_interface.").removesuffix("/position")
                    for n in index
                    if n.startswith("state_interface.")
                    and n.endswith("_joint/position")
                ]
                wanted = [f"state_interface.{j}/position" for j in joints] + [
                    f"state_interface.base_imu/{kind}.{axis}"
                    for kind in _IMU
                    for axis in "xyz"
                ]
            if all(w in index for w in wanted):
                rows.append([message.values[index[w]] for w in wanted])
                stamp = message.header.stamp
                times.append(stamp.sec + 1e-9 * stamp.nanosec)
    t = np.array(times) - times[0]
    values = np.array(rows)
    later = np.r_[True, np.diff(t) > 0]
    t, values = t[later], values[later]
    even = np.arange(0.0, t[-1], PERIOD_S)
    table = np.column_stack([np.interp(even, t, column) for column in values.T])
    header = (
        ["time_s"]
        + [f"q_{j}_rad" for j in joints]
        + [f"imu_gyro_{a}_rad_s" for a in "xyz"]
        + [f"imu_accel_{a}_m_s2" for a in "xyz"]
    )
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for time_s, row in zip(even, table, strict=True):
            writer.writerow([f"{time_s:.3f}", *(f"{v:.5f}" for v in row)])
    accel = np.linalg.norm(table[:, -3:], axis=1)
    return {
        "seconds": float(even[-1]),
        "rows": len(even),
        "joints": len(joints),
        "largest_acceleration_m_s2": float(accel.max()),
    }


def _robot(run: Run, inputs: Inputs) -> str:
    if inputs.robot is None:
        imported = run.call("robotics.import_robot", {"builtin": "demo_biped_12dof"})
    else:
        shutil.copytree(inputs.robot.parent, run.root / "uploads" / "robot")
        imported = run.call(
            "robotics.import_robot",
            {"robot_path": f"uploads/robot/{inputs.robot.name}"},
        )
    return str(imported["robot_file"])


def _part(run: Run, inputs: Inputs, robot: str) -> None:
    run.call(
        "cad.import_3d",
        {
            "step_path": run.upload(inputs.part),
            "workspace_dir": "part",
            "mesh_size_mm": inputs.mesh_size_mm,
        },
    )
    faces = run.call("cad.list_faces_3d", {"workspace_dir": "part"})["faces"]
    run.call(
        "cad.set_design_brief_3d",
        {
            "workspace_dir": "part",
            "faces": [
                {"face_tag": f["face_tag"], "role": "clamped"}
                for f in faces
                if inputs.clamped(f)
            ]
            + [
                {"face_tag": f["face_tag"], "role": "loaded", "pressure_mpa": 0.1}
                for f in faces
                if inputs.loaded(f)
            ],
            "material": {"preset": "aluminium-6061-t6"},
            "safety_factor_target": 2.0,
        },
    )
    run.call(
        "robotics.mount_part_on_robot",
        {
            "workspace_dir": "part",
            "robot": robot,
            "parent_link": inputs.link,
            "offset_mm": list(inputs.offset_mm),
        },
    )


def _walk_and_export(run: Run, robot: str) -> None:
    walk = run.call(
        "control.humanoid_walk",
        {"robot": robot, "steps": 4, "part_health": True, "payload": {"mass_kg": 0.5}},
    )
    health = walk["part_health"]
    run.numbers["walk"] = {
        "steps": walk["walk"]["steps_completed"],
        "part_verdict": health["verdict"],
        "part_peak_of_limit": health["peak"]["utilisation"],
    }
    run.check(
        "the part stays below its limit while the robot walks",
        walk["walk"]["walked"] and health["verdict"] == "PASS",
        run.numbers["walk"],
        "walked, and the part check passes",
        needs_real=False,
    )
    code = run.call("export.humanoid_controller_c99", {"robot": robot})
    checks = code["checks"]
    if not checks.get("compiled"):
        run.check(
            "the C code gives the commands of the simulation",
            False,
            checks.get("reason"),
            "compiled and replayed",
            needs_real=False,
        )
        return
    run.numbers["c_code"] = {
        "replay": checks["replay"],
        "steps": checks["native"]["steps_completed"],
        "largest_torque_difference_nm": checks["native"]["max_torque_difference_nm"],
    }
    run.check(
        "the C code gives the commands of the simulation",
        str(checks["replay"]).startswith("PASSED")
        and checks["native"]["passed"]
        and checks["native"]["max_torque_difference_nm"] < 1e-3,
        run.numbers["c_code"],
        "replay passes and torques differ by less than 0.001 N m",
        needs_real=False,
    )


def _many_walks(run: Run, inputs: Inputs, robot: str) -> None:
    life = run.call(
        "robotics.part_life",
        {"robot": robot, "walks": inputs.walks, "payload": {"mass_kg": 0.5}},
    )
    run.numbers["many_walks"] = {
        "verdict": life["verdict"],
        "walks_counted": life["walks_counted"],
        "walks_that_got_there": life["walks_that_got_there"],
        "walks_that_fell": life["walks_that_fell"],
        "steps_walked": life["steps_walked"],
        "steps_to_crack": life["life"]["steps_to_crack"],
        "reasons": life["reasons"],
    }
    run.check(
        "the part lasts its service steps over walks that all differ",
        life["verdict"] == "PASS",
        run.numbers["many_walks"],
        "the life over many walks passes",
        needs_real=False,
    )


def _from_the_log(run: Run, inputs: Inputs, robot: str) -> None:
    arguments: dict[str, Any] = {"robot": robot, "payload": {"mass_kg": 0.5}}
    if inputs.log is not None:
        run.numbers["log"] = joint_log(inputs.log, run.root / "uploads" / "walk.csv")
        arguments["log_path"] = "uploads/walk.csv"
    used = run.call("robotics.part_life_used", arguments)
    life = used["life"]
    run.numbers["life_used"] = {
        k: life[k] for k in ("state", "used", "used_range", "peak_mpa", "allowable_mpa")
    }
    run.check(
        "the part stays below its limit in the recorded walking",
        life["peak_mpa"] < life["allowable_mpa"],
        {"peak_mpa": life["peak_mpa"], "allowable_mpa": life["allowable_mpa"]},
        "peak below the allowable stress",
    )
    low, high = life["used_range"]
    run.check(
        "the life used by the log lies inside its range",
        low <= life["used"] <= high,
        run.numbers["life_used"],
        "low <= used <= high",
        needs_real=False,
    )


def run(run: Run, inputs: Inputs) -> None:
    robot = _robot(run, inputs)
    _part(run, inputs, robot)
    if inputs.log is not None:
        _from_the_log(run, inputs, robot)
    _walk_and_export(run, robot)
    if inputs.log is None:  # without a recording, the walk just simulated is counted
        _from_the_log(run, inputs, robot)
    _many_walks(run, inputs, robot)
    run.call("certify.check_part_3d", {"workspace_dir": "part"})
    table = run.call("governance.credibility_table_3d", {"workspace_dir": "part"})
    run.check(
        "the walk ends in the passport of the part",
        bool(table),
        sorted(table)[:6],
        "a credibility table for the part",
        needs_real=False,
    )
