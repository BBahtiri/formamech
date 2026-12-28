"""Whether robots that FormaMech did not simulate stay in the band of ``robotics.run_band``.

Three questions, with MuJoCo as the real robot. Its friction, rotor inertia, masses, payload and
position control are drawn at random and hidden from FormaMech.

* The band: random moves of an arm. Of the hidden robots, as many as the band promises should stay
  within the distance from the path that it states, and within its torque band over the whole run.
* The log check: noisy logs of these robots should fit. When the payload is heavier than its range
  or one joint rubs harder, the log should not fit, and that cause should be the one that is named.
* The whole way of a user: a robot with friction that nobody stated. The band before the drives are
  fitted, a drive test and its fit, the band after it, and the log of the run held against it.

    python -m scripts.verify_run_band --workers 4 --out docs/assets/validation/run_band_check.json
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from numpy.typing import NDArray

from piginot.harness import FormaMechAgentHarness, HarnessBudget
from piginot.identify.joint_drives import joint_log_csv, read_joint_log
from piginot.robotics.drivetrain import (
    JointDrive,
    LuGreFriction,
    critically_damped_bristles,
    design_excitation,
    simulate_drives,
    tracking_controller,
)
from piginot.robotics.mujoco_replay import replay_mjcf
from piginot.robotics.rigid_body import KinematicTree
from piginot.robotics.robot_import import load_builtin_robot
from piginot.robotics.robot_model import RobotModel
from piginot.robotics.robot_runs import MM_PER_M, JointServo
from piginot.robotics.run_band import (
    PAYLOAD,
    PerJoint,
    PlannedRun,
    Robots,
    Spread,
    band_of,
    check_log,
    draw_robots,
    off_the_path,
)
from scripts.verify_part_limit_filter import DRIVE_INERTIA, HOME_DEG, SPREAD_DEG

FloatArray = NDArray[np.float64]

LEVEL = 0.9
HIDDEN = 10  # robots behind each band
SUBSTEPS = 4  # of MuJoCo for each tick of the position control
POINT_MM = (0.0, 0.0, 60.0)
ENCODER_RAD = 2.0e-5
TORQUE_NOISE = 0.005  # of the effort limit
MASS_SHARE, CENTRE_M = 0.05, 0.005


def _arm(friction: FloatArray, viscous: FloatArray, rotor: FloatArray) -> RobotModel:
    """The demo arm with these drives."""
    arm = load_builtin_robot("demo_arm_6dof")
    return _with_drives(arm, friction, viscous, rotor)


def _with_drives(
    model: RobotModel, friction: FloatArray, viscous: FloatArray, rotor: FloatArray
) -> RobotModel:
    values = {
        j.name: (float(f), float(d), float(a))
        for j, f, d, a in zip(
            model.moving_joints, friction, viscous, rotor, strict=True
        )
    }
    return replace(
        model,
        joints=tuple(
            replace(
                j,
                friction=values[j.name][0],
                damping=values[j.name][1],
                armature=values[j.name][2],
            )
            if j.name in values
            else j
            for j in model.joints
        ),
    )


def _with_masses(
    model: RobotModel, factor: FloatArray, centre_m: FloatArray
) -> RobotModel:
    """Each moving link with its mass times ``factor`` and its centre off by ``centre_m``."""
    moved = {j.child: i for i, j in enumerate(model.moving_joints)}

    def real(link: Any) -> Any:
        i = moved.get(link.name)
        if i is None or link.inertial is None:
            return link
        own, f = link.inertial, float(factor[i])
        x, y, z = np.asarray(own.com_m) + centre_m[i]
        return replace(
            link,
            inertial=replace(
                own,
                mass_kg=f * own.mass_kg,
                com_m=(float(x), float(y), float(z)),
                inertia_kg_m2=tuple(
                    tuple(f * v for v in row) for row in own.inertia_kg_m2
                ),
            ),
        )

    return replace(model, links=tuple(real(link) for link in model.links))


def in_mujoco(
    real: RobotModel,
    known: KinematicTree,
    path: FloatArray,
    dt_s: float,
    *,
    tool: str,
    payload_kg: float,
    expected_kg: float,
    limits: FloatArray,
    stiffness: float,
) -> tuple[FloatArray, FloatArray]:
    """Joint positions and torques at each tick, with MuJoCo as the robot ``real``."""
    xml = replay_mjcf(
        real,
        tool_link=tool,
        payload_kg=payload_kg,
        payload_offset_mm=POINT_MM,
        dt_s=dt_s / SUBSTEPS,
    )
    mm = mujoco.MjModel.from_xml_string(xml.decode("utf-8"))
    names = [mujoco.mj_id2name(mm, mujoco.mjtObj.mjOBJ_JOINT, k) for k in range(mm.nv)]
    if names != [j.name for j in real.moving_joints]:
        raise ValueError(f"MuJoCo read the joints {names}")
    data = mujoco.MjData(mm)
    data.qpos[:] = path[0]
    mujoco.mj_forward(mm, data)
    servo = JointServo(
        known,
        path[0],
        dt_s,
        limits=limits,
        lightest_kg=expected_kg,
        expected_kg=expected_kg,
        stiffness=stiffness,
    )
    held = known.gravity_torques(path[:1], payload_kg=expected_kg)[0].numpy()
    servo.taken_up = np.array(data.qfrc_bias) - held
    q, tau = np.zeros_like(path), np.zeros_like(path)
    for k in range(len(path)):
        q[k] = data.qpos
        tau[k] = servo.torque(
            path[min(k + 1, len(path) - 1)], q[k], np.array(data.qvel)
        )
        data.qfrc_applied[:] = tau[k]
        for _ in range(SUBSTEPS):
            mujoco.mj_step(mm, data)
    return q, tau


def _log(
    names: Sequence[str],
    dt_s: float,
    q: FloatArray,
    tau: FloatArray,
    limits: FloatArray,
    rng: np.random.Generator,
) -> str:
    return joint_log_csv(
        names,
        dt_s * np.arange(len(q)),
        q + rng.normal(0.0, ENCODER_RAD, q.shape),
        tau + rng.normal(0.0, 1.0, tau.shape) * TORQUE_NOISE * limits,
    )


def _smooth_move(
    rng: np.random.Generator, seconds: float
) -> tuple[FloatArray, FloatArray]:
    start, end = np.radians(HOME_DEG + rng.uniform(-1.0, 1.0, (2, 6)) * SPREAD_DEG)
    t = np.arange(0.0, seconds + 0.3, 0.01)
    s = np.clip(t / seconds, 0.0, 1.0)
    way = s**3 * (10.0 - 15.0 * s + 6.0 * s**2)
    return t, start + way[:, None] * (end - start)


def one_run(seed: int) -> dict[str, Any]:
    """The band of a random move, and what hidden robots and their logs do in it."""
    rng = np.random.default_rng(seed)
    limits = np.array(
        [
            float(j.effort_limit or 0.0)
            for j in load_builtin_robot("demo_arm_6dof").moving_joints
        ]
    )
    model = _arm(
        limits * rng.uniform(0.01, 0.08, 6),
        limits * rng.uniform(0.0, 0.03, 6),
        np.array(DRIVE_INERTIA),
    )
    joints = model.moving_joints
    names = [j.name for j in joints]
    tool = model.default_tool_link()
    kg = float(rng.uniform(0.0, 8.0))
    possible = (0.9 * kg, 1.1 * kg)
    tree = KinematicTree(
        model, payload_link=tool, payload_point_m=tuple(v / MM_PER_M for v in POINT_MM)
    )
    time_s, path = _smooth_move(rng, float(rng.uniform(1.2, 3.0)))
    spread = Spread(
        PerJoint.about([j.friction for j in joints], 0.3),
        PerJoint.about([j.damping for j in joints], 0.3),
        PerJoint.about([j.armature for j in joints], 0.1),
        MASS_SHARE,
        CENTRE_M,
        possible,
        0.5,
    )
    run = PlannedRun(
        tree=tree,
        tool=tool,
        point_m=tuple(v / MM_PER_M for v in POINT_MM),
        time_s=time_s,
        path=path,
        payload_kg=kg,
        limits=limits,
        speed_limits=np.full(6, math.inf),
        spread=spread,
    )
    band = band_of(run, count=200, level=LEVEL, seed=seed)
    said = band.document
    shown = np.rint(np.array(said["series"]["time_s"]) / band.dt_s).astype(int)
    low, high = (
        np.column_stack([j["torque"][k] for j in said["series"]["joints"]])
        for k in ("low", "high")
    )
    way = run.tool_at(band.path)
    hidden = draw_robots(model, spread, HIDDEN, rng)

    def driven(
        robots: Robots, k: int, payload_kg: float
    ) -> tuple[FloatArray, FloatArray]:
        real = _with_masses(
            _with_drives(model, robots.coulomb[k], robots.viscous[k], robots.rotor[k]),
            robots.mass_factor[k],
            robots.centre_m[k],
        )
        return in_mujoco(
            real,
            tree,
            band.path,
            band.dt_s,
            tool=tool,
            payload_kg=payload_kg,
            expected_kg=kg,
            limits=limits,
            stiffness=float(robots.servo[k]),
        )

    def judged(q: FloatArray, tau: FloatArray) -> dict[str, Any]:
        log = read_joint_log(_log(names, band.dt_s, q, tau, limits, rng))
        return check_log(band, log)

    rows = []
    for k in range(HIDDEN):
        q, tau = driven(hidden, k, float(hidden.payload_kg[k]))
        off = MM_PER_M * off_the_path(run.tool_at(q), way, round(0.3 / band.dt_s))
        log = judged(q, tau)
        row: dict[str, Any] = {
            "off_mm": float(off.max()),
            "within the distance": bool(off.max() <= said["tool"]["most_off_mm"]),
            "within the torque band": bool(
                ((tau[shown] >= low) & (tau[shown] <= high)).all()
            ),
            "log fits": log["fits"],
            "most_use": log["most_use"],
        }
        if k < 2:  # And with something that the band does not have.
            more = float(rng.uniform(0.5, 2.0))
            there = check = judged(*driven(hidden, k, possible[1] + more))
            row["heavier payload"] = {
                "more_kg": possible[1] + more - kg,
                "fits": there["fits"],
                "named": [(c["what"], c["joint"]) for c in there["explained_by"]],
                "found_kg": next(
                    (
                        c["more_kg"]
                        for c in check["explained_by"]
                        if c["what"] == PAYLOAD
                    ),
                    None,
                ),
            }
            j = int(rng.integers(0, 6))
            extra = float(rng.uniform(0.05, 0.2) * limits[j])
            coulomb = hidden.coulomb.copy()
            coulomb[k, j] = 1.3 * joints[j].friction + extra
            there = judged(
                *driven(
                    replace(hidden, coulomb=coulomb), k, float(hidden.payload_kg[k])
                )
            )
            moves = float(np.abs(np.diff(band.path[:, j])).max() / band.dt_s)
            row["joint that rubs"] = {
                "joint": names[j],
                "extra_of_effort_limit": extra / float(limits[j]),
                "top_speed_rad_s": moves,
                "fits": there["fits"],
                "named": [(c["what"], c["joint"]) for c in there["explained_by"]],
            }
        rows.append(row)
    return {
        "seed": seed,
        "payload_kg": kg,
        "duration_s": said["duration_s"],
        "most_off_mm": said["tool"]["most_off_mm"],
        "makes_it_wide": said["makes_it_wide"][0]["what"],
        "robots": rows,
    }


def one_user(seed: int) -> dict[str, Any]:
    """The way through the project: band, drive test, fit, band again, log of the real robot."""
    rng = np.random.default_rng(5000 + seed)
    nominal = load_builtin_robot("demo_arm_6dof")
    joints = nominal.moving_joints
    names = [j.name for j in joints]
    limits = np.array([float(j.effort_limit or 0.0) for j in joints])
    dry, viscous = (
        limits * rng.uniform(0.01, 0.08, 6),
        limits * rng.uniform(0.0, 0.03, 6),
    )
    rotor = np.array(DRIVE_INERTIA) * rng.uniform(0.7, 1.3, 6)
    heavy = _with_masses(
        nominal,
        1.0 + MASS_SHARE * rng.uniform(-1.0, 1.0, 6),
        CENTRE_M * rng.uniform(-1.0, 1.0, (6, 3)),
    )
    drives = [
        JointDrive(
            joint=n,
            rotor_inertia_kgm2=float(a),
            friction=LuGreFriction(
                coulomb_nm=float(f),
                static_nm=1.1 * float(f),
                stribeck_rad_s=0.05,
                viscous_nms=float(d),
                bristle_nm_per_rad=2.0e3 * float(f),
                bristle_damping_nms=critically_damped_bristles(
                    2.0e3 * float(f), float(a)
                ),
            ),
            compliance=None,
            gear_ratio=None,
        )
        for n, f, d, a in zip(names, dry, viscous, rotor, strict=True)
    ]
    test = design_excitation(nominal, period_s=8.0, periods=1, sample_rate_hz=500.0)
    done = simulate_drives(
        heavy,
        drives,
        tracking_controller(nominal, test, drives=drives),
        q0=test.q_ref[0],
        duration_s=float(test.time_s[-1]),
        dt_s=float(test.time_s[1] - test.time_s[0]),
    )
    real = _with_drives(heavy, dry, viscous, rotor)
    kg = float(rng.uniform(0.0, 6.0))
    actual = kg * float(rng.uniform(0.95, 1.05))
    servo = float(rng.uniform(0.5, 1.5))
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        harness = FormaMechAgentHarness(
            root, budget=HarnessBudget(max_call_wall_time_s=1200.0)
        )

        def call(name: str, args: Mapping[str, Any]) -> Mapping[str, Any]:
            answer = harness.invoke(name, dict(args))
            if not answer.ok or answer.result is None:
                raise RuntimeError(f"{name}: {answer.error_message}")
            return answer.result

        call("robotics.import_robot", {"builtin": "demo_arm_6dof"})
        time_s, path = _smooth_move(rng, 2.0)
        (root / "plan.csv").write_text(
            joint_log_csv(names, time_s, path, np.zeros_like(path)), encoding="utf-8"
        )
        planned = {
            "run_path": "plan.csv",
            "payload_kg": kg,
            "payload_offset_mm": list(POINT_MM),
        }
        before = call("robotics.run_band", planned)
        (root / "test.csv").write_text(
            _log(names, float(done.time_s[1]), done.q, done.tau_in, limits, rng),
            encoding="utf-8",
        )
        fit = call("robotics.identify_joint_drives", {"log_path": "test.csv"})
        after = call("robotics.run_band", planned)
        saved = json.loads(
            (root / str(after["robot_file"])).read_text(encoding="utf-8")
        )
        model = RobotModel.from_document(saved)
        tool = str(after["payload"]["link"])
        tree = KinematicTree(
            model,
            payload_link=tool,
            payload_point_m=tuple(v / MM_PER_M for v in POINT_MM),
        )
        dt = float(after["series"]["time_s"][1])
        steps = round(float(after["duration_s"]) / dt) + 1
        at = np.linspace(0.0, float(time_s[-1]), steps)
        sent = np.column_stack([np.interp(at, time_s, path[:, j]) for j in range(6)])
        q, tau = in_mujoco(
            real,
            tree,
            sent,
            dt,
            tool=tool,
            payload_kg=actual,
            expected_kg=kg,
            limits=limits,
            stiffness=servo,
        )
        (root / "real.csv").write_text(
            _log(names, dt, q, tau, limits, rng), encoding="utf-8"
        )
        log = call("robotics.run_band", {**planned, "log_path": "real.csv"})["log"]
    width = [
        float(
            np.mean(
                [
                    np.mean(np.subtract(j["torque"]["high"], j["torque"]["low"]))
                    for j in doc["series"]["joints"]
                ]
            )
        )
        for doc in (before, after)
    ]
    return {
        "seed": seed,
        "payload_kg": kg,
        "joints fitted": len(fit["report"]["identified_joints"]),
        "torque band after the fit over before": width[1] / width[0],
        "most_off_mm before": before["tool"]["most_off_mm"],
        "most_off_mm after": after["tool"]["most_off_mm"],
        "real robot off_mm": log["motion"]["most_off_mm"],
        "log fits": log["fits"],
        "most_use": log["most_use"],
        "named": [c["text"] for c in log["explained_by"]],
    }


def _share(rows: Sequence[bool]) -> dict[str, Any]:
    return {"of": len(rows), "yes": sum(rows), "share": round(sum(rows) / len(rows), 3)}


def summarise(
    runs: list[dict[str, Any]], users: list[dict[str, Any]]
) -> dict[str, Any]:
    robots = [r for run in runs for r in run["robots"]]
    heavier = [r["heavier payload"] for r in robots if "heavier payload" in r]
    # A joint that hardly turns says nothing about its friction.
    rubs = [
        r["joint that rubs"]
        for r in robots
        if "joint that rubs" in r and r["joint that rubs"]["top_speed_rad_s"] > 0.1
    ]
    found = [
        abs(h["found_kg"] - h["more_kg"]) for h in heavier if h["found_kg"] is not None
    ]
    return {
        "level": LEVEL,
        "band": {
            "runs": len(runs),
            "robots within the distance from the path": _share(
                [r["within the distance"] for r in robots]
            ),
            "robots within the torque band over the whole run": _share(
                [r["within the torque band"] for r in robots]
            ),
            "what makes it wide": dict(Counter(r["makes_it_wide"] for r in runs)),
        },
        "log": {
            "logs of such robots that fit": _share([r["log fits"] for r in robots]),
            "payload heavier than its range": {
                "found": _share([not h["fits"] for h in heavier]),
                "named first": _share(
                    [bool(h["named"]) and h["named"][0][0] == PAYLOAD for h in heavier]
                ),
                "median_error_kg": round(float(np.median(found)), 3) if found else None,
            },
            "one joint rubs harder": {
                "found": _share([not r["fits"] for r in rubs]),
                "that joint named first": _share(
                    [bool(r["named"]) and r["named"][0][1] == r["joint"] for r in rubs]
                ),
            },
        },
        "a user's way": {
            "robots": len(users),
            "logs that fit": _share([u["log fits"] for u in users]),
            "within the distance from the path after the fit": _share(
                [u["real robot off_mm"] <= u["most_off_mm after"] for u in users]
            ),
            "median torque band after the fit over before": round(
                float(
                    np.median(
                        [u["torque band after the fit over before"] for u in users]
                    )
                ),
                3,
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--runs", type=int, default=40)
    parser.add_argument("--users", type=int, default=16)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        runs = list(pool.map(one_run, range(args.runs)))
        users = list(pool.map(one_user, range(args.users)))
    doc = {
        "schema": "formamech.run-band-check-v1",
        "mujoco": mujoco.__version__,
        **summarise(runs, users),
        "rows": {"runs": runs, "users": users},
    }
    print(json.dumps({k: v for k, v in doc.items() if k != "rows"}, indent=1))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
