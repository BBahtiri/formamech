"""How well a joint log tells what a run did to the life of the part on the robot.

The demo biped walks with random gaits with a bracket on its pelvis or on its shin, and the demo arm
makes random moves with one on its tool. The simulation knows every load on the bracket, which gives
the damage that a perfect log would show. Then ``robotics.part_life_used``'s reader gets a log as a real
robot writes it, at 500, 250 and 100 samples a second: joint positions from encoders that count in
steps, and for the biped the gyro and the accelerometer of its base, averaged over each sample and
with their noise. At 500 Hz a second log has such an IMU on the part instead. Counts how often the
damage lies within the range
that the log's own report gives for the reading, without the scatter of the part's strength, which
no simulation can test. A few minutes.

    python -m scripts.verify_part_life_used --workers 4 \\
        --out docs/assets/validation/part_life_used_check.json
"""

from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import cache
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

from piginot.geometry.mesh3d import make_brick_tet4_mesh
from piginot.identify.joint_drives import JointLog, joint_log_csv, read_joint_log
from piginot.robotics.floating_base import free_base_model
from piginot.robotics.humanoid_balance import JointTrace, Payload
from piginot.robotics.humanoid_walk import GaitSpec, walk_run
from piginot.robotics.newton_scenarios import part_arrays_from_mesh
from piginot.robotics.part_health import (
    FatigueSpec,
    PartHealthModel,
    PartHealthSpec,
    PartMaterial,
    PartStressGate,
    build_part_health_model,
)
from piginot.robotics.part_life_used import (
    PartLoads,
    other_readings,
    part_loads,
    run_damage,
    run_range,
)
from piginot.robotics.rigid_body import KinematicTree
from piginot.robotics.robot_import import load_builtin_robot
from piginot.robotics.robot_model import RobotModel
from piginot.robotics.robot_runs import (
    PART_LINK_NAME,
    mount_part,
    to_internal,
    track_with_mpc,
)
from piginot.robotics.state_estimation import base_imu
from scripts.verify_part_limit_filter import DRIVE_INERTIA, HOME_DEG, SPREAD_DEG

ENCODER_STEP_RAD = 2.0 * math.pi / 2**16
GYRO_NOISE_RAD_S = math.radians(0.05)
ACCEL_NOISE_M_S2 = 0.03
PAYLOAD_KG = 0.5
FINER = 5
EVERY = (1, 2, 5)
"""Of the 500 samples a second that the simulation makes, the log has every one, two or five."""
OFFSET_M = (0.08, 0.005, 0.003)


@cache
def _setting(robot: str, link: str) -> tuple[RobotModel, PartHealthModel]:
    mesh = make_brick_tet4_mesh(80.0, 10.0, 6.0, nx=16, ny=2, nz=2)
    nodes, tets, _ = part_arrays_from_mesh(mesh)
    bare = load_builtin_robot(robot)
    if robot == "demo_arm_6dof":
        drives = iter(DRIVE_INERTIA)
        bare = replace(
            bare,
            joints=tuple(
                j if j.kind == "fixed" else replace(j, armature=next(drives))
                for j in bare.joints
            ),
        )
    model, _ = mount_part(
        bare,
        nodes_mm=nodes,
        tets=tets,
        density_kg_m3=2700.0,
        parent_link=link or None,
    )
    part = build_part_health_model(
        mesh,
        material=PartMaterial("Aluminium 6061-T6", 68_900.0, 0.33, 2700.0),
        spec=PartHealthSpec(
            allowable_von_mises_mpa=1000.0,  # the stress is what is of interest here
            safety_factor=1.0,
            fatigue=FatigueSpec.uniform_material_law(310.0, "aluminium"),
        ),
        mount_faces=("x_min",),
        tool_faces=("x_max",),
        payload_kg=PAYLOAD_KG,
        payload_point_mm=[1000.0 * v for v in OFFSET_M],
    )
    return model, part


def _log(
    model: RobotModel, time_s: Any, q: Any, imu: tuple[Any, Any] | None
) -> JointLog:
    names = [j.name for j in model.moving_joints]
    return read_joint_log(joint_log_csv(names, time_s, q, 0.0 * q, imu=imu))


def _compare(
    kind: str,
    seed: int,
    model: RobotModel,
    part: PartHealthModel,
    exact: PartLoads,
    time_s: Any,
    q: Any,
    imu: tuple[Any, Any] | None,
    own_imu: tuple[Any, Any],
) -> list[dict[str, Any]]:
    """The damage as each log tells it. ``own_imu`` is what an IMU on the part reads."""
    rng = np.random.default_rng(10_000 + seed)
    truth = run_damage(part, exact)
    seen = np.round(q / ENCODER_STEP_RAD) * ENCODER_STEP_RAD
    logs = [(k, None if imu is None else _noisy(imu, rng), None) for k in EVERY]
    rows = []
    for k, shown, imu_link in [*logs, (1, _noisy(own_imu, rng), PART_LINK_NAME)]:
        last = slice(k - 1, None, k)
        mean = None if shown is None else tuple(_mean_over(v, k) for v in shown)
        log = _log(model, time_s[last], seen[last], mean)
        read = part_loads(log, model, PART_LINK_NAME, imu_link=imu_link)
        others = other_readings(log, model, PART_LINK_NAME, imu_link=imu_link)
        told = run_damage(part, read, others)
        least, most = run_range(told)
        where = "" if imu_link is None else ", IMU on the part"
        rows.append(
            {
                "kind": f"{kind}, {log.sample_rate_hz:.0f} Hz{where}",
                "seed": seed,
                "window_ms": 1000.0 * read.longest_window_s,
                "peak_mpa": truth.peak_mpa,
                "peak_from_log_mpa": told.peak_mpa,
                "damage_from_log_over_true": told.damage / truth.damage,
                "least_over_true": least / truth.damage,
                "most_over_true": most / truth.damage,
                "within": bool(least <= truth.damage <= most),
            }
        )
    return rows


def _noisy(imu: tuple[Any, Any], rng: np.random.Generator) -> tuple[Any, Any]:
    return (
        imu[0] + rng.normal(scale=GYRO_NOISE_RAD_S, size=imu[0].shape),
        imu[1] + rng.normal(scale=ACCEL_NOISE_M_S2, size=imu[1].shape),
    )


def _on_the_part(model: RobotModel, dt: float, q: Any, qd: Any) -> tuple[Any, Any]:
    """What an IMU on the part reads, from the steps the simulation took."""
    push = np.diff(qd, axis=0, prepend=np.zeros((1, qd.shape[1]))) / dt
    turning, _, force = KinematicTree(model).link_motion(q, qd, push, PART_LINK_NAME)
    return turning.numpy(), force.numpy()


def _mean_over(values: Any, samples: int) -> Any:
    whole = len(values) // samples * samples
    return values[:whole].reshape(-1, samples, 3).mean(axis=1)


def one_walk(case: tuple[str, int]) -> list[dict[str, Any]]:
    link, seed = case
    model, part = _setting("demo_biped_12dof", link)
    rng = np.random.default_rng(seed)
    gait = GaitSpec(
        steps=4,
        step_length_m=round(float(rng.uniform(-0.08, 0.12)), 3),
        single_support_s=round(float(rng.uniform(0.4, 0.7)), 2),
        double_support_s=round(float(rng.uniform(0.1, 0.2)), 2),
    )
    trace: JointTrace = []
    gates: list[PartStressGate] = []
    made = PartStressGate.coefficients

    def seen(gate: PartStressGate) -> Any:
        gates.append(gate)
        return made(gate)

    with mock.patch.object(PartStressGate, "coefficients", seen):
        walk_run(
            model,
            gait=gait,
            payload=Payload(PART_LINK_NAME, PAYLOAD_KG, OFFSET_M),
            part_health=part,
            joint_trace=trace,
        )
    t, q, qd, _ = (np.array(column) for column in zip(*trace, strict=True))
    exact = PartLoads(float(t[1] - t[0]), made(gates[0]), 0.0, (), (), "base")
    return _compare(
        f"walk, part on {link}",
        seed,
        model,
        part,
        exact,
        t,
        q[:, 6:],
        base_imu(t, q, qd),
        _on_the_part(free_base_model(model), exact.dt_s, q, qd),
    )


def one_move(seed: int) -> list[dict[str, Any]]:
    model, part = _setting("demo_arm_6dof", "")
    rng = np.random.default_rng(seed)
    start, end = HOME_DEG + rng.uniform(-1.0, 1.0, (2, 6)) * SPREAD_DEG
    doc = track_with_mpc(
        model,
        start_joint_positions=start.tolist(),
        target_joint_positions=end.tolist(),
        tool_link=PART_LINK_NAME,
        payload_range_kg=(PAYLOAD_KG, PAYLOAD_KG),
        true_payload_kg=PAYLOAD_KG,
        payload_offset_mm=tuple(1000.0 * v for v in OFFSET_M),
        safety_filter=False,
    )
    path = doc["closed_loop"]["joint_positions"]
    q = np.array([to_internal(model, row) for row in path])
    # The simulation has an acceleration every 10 ms. The part check takes it as linear in between,
    # and so does this motion in steps of 2 ms, which a log at 500 Hz would show.
    coarse = float(doc["dt_s"])
    push = np.diff(q, 2, axis=0, prepend=q[:1]) / coarse**2
    dt = coarse / FINER
    at = np.arange(FINER * (len(push) - 1) + 1) / FINER
    fine = np.stack([np.interp(at, np.arange(len(push)), p) for p in push.T], axis=1)
    q = q[0] + dt**2 * np.cumsum(np.cumsum(fine, axis=0), axis=0)
    t = dt * np.arange(len(q))
    exact = part_loads(_log(model, t, q, None), model, PART_LINK_NAME, stepped=True)
    speed = np.diff(q, axis=0, prepend=q[:1]) / dt
    own = _on_the_part(model, dt, q, speed)
    return _compare("arm move", seed, model, part, exact, t, q, None, own)


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ratio = np.array([r["damage_from_log_over_true"] for r in rows])
    peak = np.array([r["peak_from_log_mpa"] / r["peak_mpa"] for r in rows])
    width = np.array([r["most_over_true"] / r["least_over_true"] for r in rows])
    return {
        "runs": len(rows),
        "true_damage_within_the_range": sum(r["within"] for r in rows),
        "true_damage_above_the_range": sum(r["most_over_true"] < 1.0 for r in rows),
        "damage_from_log_over_true": {
            "least": float(ratio.min()),
            "median": float(np.median(ratio)),
            "most": float(ratio.max()),
        },
        "peak_from_log_over_true": [float(peak.min()), float(peak.max())],
        "median_most_over_least_of_the_range": float(np.median(width)),
        "median_window_ms": float(np.median([r["window_ms"] for r in rows])),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    seeds = range(args.runs)
    walks = [(link, seed) for link in ("pelvis", "left_shin_link") for seed in seeds]
    with ProcessPoolExecutor(args.workers) as pool:
        found = [*pool.map(one_walk, walks), *pool.map(one_move, seeds)]
    rows = [row for run in found for row in run]
    report = {
        "schema": "formamech.part-life-used-check-v1",
        "encoder_step_rad": ENCODER_STEP_RAD,
        "gyro_noise_rad_s": GYRO_NOISE_RAD_S,
        "accelerometer_noise_m_s2": ACCEL_NOISE_M_S2,
        "carried_kg": PAYLOAD_KG,
        "kinds": {
            kind: _summary([r for r in rows if r["kind"] == kind])
            for kind in dict.fromkeys(r["kind"] for r in rows)
        },
        "scope": (
            "Logs written from FormaMech's own rigid-body simulation, with noise added: how "
            "well the reading works, not a test on a robot. The scatter of the part's strength "
            "is not in it."
        ),
        "rows": [
            {
                k: float(f"{v:.4g}") if isinstance(v, float) else v
                for k, v in row.items()
            }
            for row in rows
        ],
    }
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=1))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        lines = ",\n".join(json.dumps(row) for row in report.pop("rows"))
        text = json.dumps(report, indent=1)[:-2] + f',\n "rows": [\n{lines}\n ]\n}}\n'
        args.out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
