"""A robot arm from its model to the evidence package, with the motions of a real one.

The SO-101 arm (TheRobotStudio model, Apache-2.0) carries its own mounting plate. The run moves it
with the plate's stress followed, asks how heavy and how fast it can work, counts what eight motions
recorded on a real SO-101 (SAGE, Apache-2.0) did to the plate, holds those motions against the band
in which the real robot should stay, and hands over the evidence package. A recorded UR5 run
(CC-BY-4.0) then has its joint drives identified from the motor currents.
"""

from __future__ import annotations

import csv
import json
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import cad_part, shapes
from .report import Run

JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)
UR5_JOINTS = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)
# Motor torque constants in N m/A and the gear ratio of the UR5: Raviola et al., Robotics 2021,
# 10(3), 83, Table 1.
UR5_TORQUE_CONSTANTS = (0.1350, 0.1361, 0.1355, 0.0957, 0.0865, 0.0893)
UR5_GEAR = 101
BAND_STEP_S = 0.02
TARGET = [40.0, 30.0, -20.0, 45.0, 20.0, 10.0]
START = [0.0, 0.0, 29.0, 0.0, 0.0, 29.0]


@dataclass(frozen=True)
class Inputs:
    robot: Path | None  # URDF with assets beside it; None: the built-in arm
    part: Path
    mesh_size_mm: float
    clamped: Callable[[dict[str, Any]], bool]
    loaded: Callable[[dict[str, Any]], bool]
    link: str
    offset_mm: tuple[float, float, float]
    motions: dict[str, tuple[Path, Path]]  # name: state_motor.csv, control.csv
    ur5_robot: Path | None
    ur5_log: Path | None


def real_inputs(files: dict[str, Path]) -> Inputs:
    plate = cad_part.real_inputs(files)
    motions = {
        path.parent.name: (path, path.with_name("control.csv"))
        for name, path in files.items()
        if name.startswith("sage/") and name.endswith("state_motor.csv")
    }
    return Inputs(
        robot=files["so101/so101_new_calib.urdf"],
        part=plate.step,
        mesh_size_mm=plate.mesh_size_mm,
        clamped=plate.clamped,
        loaded=plate.loaded,
        link="gripper_link",
        offset_mm=(0.0, 0.0, -60.0),
        motions=motions,
        ur5_robot=files["ur5/robot/urdf/ur5_robot.urdf"],
        ur5_log=files["ur5/t4_healthy.h5"],
    )


def small_inputs(folder: Path) -> Inputs:
    """The built-in arm with a small bracket and a smooth made-up motion."""
    import math

    state, control = folder / "state_motor.csv", folder / "control.csv"
    for path, lag in ((state, 0.05), (control, 0.0)):
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["type", "timestamp", "positions", "velocities", "torques"])
            for k in range(200):
                t = 0.02 * k
                angle = 0.4 * (1.0 - math.cos(1.5 * max(t - lag, 0.0)))
                zeros = json.dumps([0.0] * 6)
                writer.writerow(
                    ["ROW", 1e6 * t, json.dumps([angle] + [0.0] * 5), zeros, zeros]
                )
    return Inputs(
        robot=None,
        part=shapes.bar(folder / "mount.step", 40.0, 20.0, 5.0),
        mesh_size_mm=5.0,
        clamped=lambda f: f["centroid_mm"][0] < -19.9,
        loaded=lambda f: f["centroid_mm"][0] > 19.9,
        link="",
        offset_mm=(0.0, 0.0, 0.0),
        motions={"made_up": (state, control)},
        ur5_robot=None,
        ur5_log=None,
    )


def recorded(path: Path) -> tuple[Any, Any, Any]:
    """Time in seconds, joint positions in rad and, if there, torques of one SAGE file."""
    import numpy as np

    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    t = np.array([float(r["timestamp"]) for r in rows]) / 1e6
    q = np.array([json.loads(r["positions"]) for r in rows])
    tau = (
        np.array([json.loads(r["torques"]) for r in rows])
        if "torques" in rows[0]
        else None
    )
    return t, q, tau


def _write(
    path: Path, joints: tuple[str, ...], t: Any, q: Any, tau: Any = None
) -> None:
    header = ["time_s"] + [f"q_{j}_rad" for j in joints]
    if tau is not None:
        header += [f"tau_{j}_nm" for j in joints]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for k in range(len(t)):
            row = [f"{t[k]:.4f}", *(f"{v:.6f}" for v in q[k])]
            if tau is not None:
                row += [f"{v:.5f}" for v in tau[k]]
            writer.writerow(row)


def _even(state: Path, control: Path, step_s: float) -> tuple[Any, Any, Any, Any]:
    """A motion's time, command, measured positions and torques on one even clock."""
    import numpy as np

    ts, qs, tau = recorded(state)
    tc, qc, _ = recorded(control)
    start = max(ts[0], tc[0])
    t = np.arange(0.0, min(ts[-1], tc[-1]) - start, step_s)

    def on_clock(times: Any, values: Any) -> Any:
        return np.column_stack(
            [np.interp(t + start, times, column) for column in values.T]
        )

    return (
        t,
        on_clock(tc, qc),
        on_clock(ts, qs),
        None if tau is None else on_clock(ts, tau),
    )


def _robot_and_part(run: Run, inputs: Inputs) -> tuple[str, tuple[str, ...]]:
    if inputs.robot is None:
        imported = run.call("robotics.import_robot", {"builtin": "demo_arm_6dof"})
    else:
        shutil.copytree(inputs.robot.parent, run.root / "uploads" / "so101")
        imported = run.call(
            "robotics.import_robot",
            {"robot_path": f"uploads/so101/{inputs.robot.name}"},
        )
    robot = str(imported["robot_file"])
    saved = json.loads((run.root / robot).read_text(encoding="utf-8"))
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
    mount: dict[str, Any] = {
        "workspace_dir": "part",
        "robot": robot,
        "offset_mm": list(inputs.offset_mm),
    }
    if inputs.link:
        mount["parent_link"] = inputs.link
    run.call("robotics.mount_part_on_robot", mount)
    moving = [
        j["name"]
        for j in saved.get("joints", [])
        if j.get("kind", j.get("type")) != "fixed"
    ]
    return robot, tuple(moving) if inputs.robot is None else JOINTS


def _move_and_limits(
    run: Run, robot: str, joints: tuple[str, ...]
) -> list[dict[str, Any]]:
    move = {
        "robot": robot,
        "start_joint_positions": START[: len(joints)],
        "target_joint_positions": TARGET[: len(joints)],
    }
    tracked = run.call(
        "control.robot_mpc_track",
        move | {"filter_type": "fast", "part_health": True},
    )
    health = tracked["part_health"]
    run.check(
        "the part stays below its limit in the move",
        health["verdict"] == "PASS",
        {"verdict": health["verdict"], "of_limit": health["peak"]["utilisation"]},
        "the part check of the move passes",
        needs_real=False,
    )
    limits = run.call("robotics.working_limits", move | {"task": "move", "payloads": 4})
    run.numbers["limits"] = {
        k: limits["heaviest"][k] for k in ("payload_kg", "move_time_s", "stopped_by")
    }
    return [tracked, limits]


def _recorded_motions(
    run: Run, inputs: Inputs, robot: str, joints: tuple[str, ...]
) -> dict[str, Any]:
    """The life the plate used in each motion, and how each motion lies in the band."""
    import numpy as np

    peaks: dict[str, float] = {}
    bands: dict[str, Any] = {}
    used: dict[str, Any] = {}
    for name, (state, control) in sorted(inputs.motions.items()):
        t, command, measured, _ = _even(state, control, BAND_STEP_S)
        _write(run.root / "uploads" / f"{name}_measured.csv", joints, t, measured)
        _write(run.root / "uploads" / f"{name}_command.csv", joints, t, command)
        used = run.call(
            "robotics.part_life_used",
            {"robot": robot, "log_path": f"uploads/{name}_measured.csv"},
        )
        # The record adds the logs up; this motion's own peak is in its entry.
        peaks[name] = next(
            entry["peak_mpa"]
            for entry in used["entries"]
            if entry["log"]["file"] == f"uploads/{name}_measured.csv"
        )
        envelope = run.harness.invoke(
            "robotics.run_band",
            {
                "robot": robot,
                "run_path": f"uploads/{name}_command.csv",
                # A stand-in takes fewer than the default, to be done in seconds.
                **({} if run.real else {"robots": 40}),
                "check_part": False,
            },
        )
        run.calls.append(["robotics.run_band", 0.0, envelope.ok])
        print(
            f"  robotics.run_band {name} {'ok' if envelope.ok else envelope.error_code}",
            flush=True,
        )
        if not envelope.ok:
            bands[name] = {"no_band": str(envelope.error_message)}
            continue
        series = (envelope.result or {})["series"]
        at = np.array(series["time_s"])
        inside, offs, widths = {}, {}, {}
        for joint in series["joints"]:
            i = joints.index(joint["joint"])
            scale = 180.0 / np.pi if joint["unit"] == "deg" else 1000.0
            off = scale * (
                np.interp(at, t, measured[:, i]) - np.interp(at, t, command[:, i])
            )
            low, high = np.array(joint["off"]["low"]), np.array(joint["off"]["high"])
            inside[joint["joint"]] = round(
                float(np.mean((off >= low) & (off <= high))), 3
            )
            offs[joint["joint"]] = round(float(np.max(np.abs(off))), 2)
            widths[joint["joint"]] = round(float(np.max(high - low)), 2)
        # Degrees for a turning joint, millimetres for a sliding one.
        bands[name] = {
            "share_of_the_run_inside": inside,
            "largest_off_command": offs,
            "widest_band": widths,
        }
    life = used["life"]
    run.numbers["motions"] = {"peak_mpa": peaks, "band": bands}
    run.numbers["life_after_all_motions"] = {
        k: life[k] for k in ("state", "used", "used_range", "allowable_mpa")
    }
    run.check(
        "the part stays below its limit in every recorded motion",
        max(peaks.values()) < life["allowable_mpa"],
        {
            "largest_peak_mpa": max(peaks.values()),
            "allowable_mpa": life["allowable_mpa"],
        },
        "peak below the allowable stress in every motion",
    )
    outside = {
        name: band
        for name, band in bands.items()
        if "no_band" in band or min(band["share_of_the_run_inside"].values()) < 1.0
    }
    run.check(
        "recorded motions lie inside the stated band",
        not outside,
        {"motions_not_inside": sorted(outside), "of": len(bands)},
        "a band for every motion, and every joint inside it over the whole run",
    )
    return used


def _refuses_slow_log(
    run: Run, inputs: Inputs, robot: str, joints: tuple[str, ...]
) -> None:
    state, control = sorted(inputs.motions.items())[0][1]
    t, _, measured, tau = _even(state, control, 0.02)
    _write(run.root / "uploads" / "drive_50hz.csv", joints, t, measured, tau)
    code, message = run.refused(
        "robotics.identify_joint_drives",
        {"robot": robot, "log_path": "uploads/drive_50hz.csv"},
    )
    run.check(
        "a 50 Hz log is too slow to identify drives, and is refused",
        "100 Hz" in message,
        {"error": code, "message": message},
        "refused, naming the rate that is needed",
        needs_real=False,
    )


def _package(run: Run, robot: str, sources: dict[str, dict[str, Any]]) -> None:
    package = run.call(
        "export.robot_evidence_package",
        {"robot": robot, "intended_use": "Pick and place on a bench, a person nearby."},
    )
    shown = {
        c["capability"]: (c["run"] or {}).get("receipt_sha256")
        for c in package["checks"]
        if c["capability"] in sources
    }
    differ = [
        name
        for name, result in sources.items()
        if shown.get(name) != result["receipt_sha256"]
    ]
    run.check(
        "the package shows the results of the checks it rests on",
        not differ,
        {"differ": differ, "open_points": len(package["open_points"])},
        "each result in the package is that of the call that made it",
        needs_real=False,
    )


def _ur5(run: Run, urdf: Path, log: Path) -> None:
    import h5py
    import numpy as np

    shutil.copytree(urdf.parents[1], run.root / "uploads" / "ur5")
    # The recording's tool point: constant to 0.4 mm in the flange frame over the whole run.
    text = (run.root / "uploads" / "ur5" / "urdf" / urdf.name).read_text(
        encoding="utf-8"
    )
    tool = (
        '<link name="tcp"/><joint name="tcp_joint" type="fixed"><parent link="tool0"/>'
        '<child link="tcp"/><origin xyz="0.0005 0.0143 0.2645"/></joint></robot>'
    )
    (run.root / "uploads" / "ur5" / "urdf" / "ur5_tool.urdf").write_text(
        text.replace("</robot>", tool), encoding="utf-8"
    )
    robot = str(
        run.call(
            "robotics.import_robot",
            {"robot_path": "uploads/ur5/urdf/ur5_tool.urdf", "name": "ur5"},
        )["robot_file"]
    )
    with h5py.File(log) as data:
        t = data["timestamp"][:]
        cycle = data["cycle_number"][:]
        q = data["actual_q"][:].astype(float)
        current = data["actual_current"][:].astype(float)
    torque = current * np.array(UR5_TORQUE_CONSTANTS) * UR5_GEAR

    def cycles(name: str, first: int, last: int, even: bool) -> str:
        m = (cycle >= first) & (cycle <= last)
        at, qq, tau = t[m] - t[m][0], q[m], torque[m]
        if even:
            grid = np.arange(0.0, at[-1], 0.008)
            qq = np.column_stack([np.interp(grid, at, c) for c in qq.T])
            tau = np.column_stack([np.interp(grid, at, c) for c in tau.T])
            at = grid
        _write(run.root / "uploads" / name, UR5_JOINTS, at, qq, tau)
        return f"uploads/{name}"

    code, message = run.refused(
        "robotics.identify_joint_drives",
        {"robot": robot, "log_path": cycles("ur5_raw.csv", 1, 2, even=False)},
    )
    run.check(
        "a log with uneven time steps is refused",
        "evenly spaced" in message,
        {"error": code, "message": message},
        "refused, saying to resample",
    )
    fit = run.call(
        "robotics.identify_joint_drives",
        {
            "robot": robot,
            "log_path": cycles("ur5_fit.csv", 1, 10, even=True),
            "validation_log_path": cycles("ur5_check.csv", 11, 15, even=True),
            "payload_kg": 2.0,
            "tool_link": "tcp",
        },
    )
    report = fit["report"]
    applied = (fit.get("applied") or {}).get("joints", [])
    share = {
        j["joint"]: round(
            j["validation"]["rms_nm"] / j["validation"]["torque_rms_nm"], 3
        )
        for j in report["joints"]
        if j["joint"] in applied and j.get("validation")
    }
    run.numbers["ur5"] = {
        "verdict": report["verdict"],
        "written_to_the_robot": applied,
        "error_on_the_second_log_of_its_torque": share,
        "reasons": report["reasons"],
    }
    run.check(
        "the drives written to the UR5 predict a second log",
        bool(share) and max(share.values()) <= 0.25,
        share,
        "every identified joint within 25% of the torque's RMS",
    )
    bad = [r.split(":")[0] for r in report["reasons"] if "not physical" in r]
    run.check(
        "no drive that is not physical is written to the robot",
        not set(bad) & set(applied),
        {"not_physical": bad, "written": applied},
        "none of them written",
    )


def run(run: Run, inputs: Inputs) -> None:
    robot, joints = _robot_and_part(run, inputs)
    tracked, limits = _move_and_limits(run, robot, joints)
    used = _recorded_motions(run, inputs, robot, joints)
    _refuses_slow_log(run, inputs, robot, joints)
    _package(
        run,
        robot,
        {
            "control.robot_mpc_track": tracked,
            "robotics.working_limits": limits,
            "robotics.part_life_used": used,
        },
    )
    if inputs.ur5_robot is not None and inputs.ur5_log is not None:
        _ur5(run, inputs.ur5_robot, inputs.ur5_log)
