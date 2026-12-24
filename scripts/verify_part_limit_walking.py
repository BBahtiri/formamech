"""How well the balance controller keeps a carried part below its stress limit on a humanoid.

The demo biped carries a bracket on its pelvis with 0.5 kg on the bracket's free end. It walks with
random gaits and is pushed while it stands, as ``control.humanoid_walk`` and
``control.humanoid_stand`` do with ``part_health``: each run with the part's limit in the controller
and without it, and the walks also with steps that take longer when the bracket needs it. Counts the
runs that take the bracket over its limit and the runs in which the robot falls, and with
``--c-code`` lets the exported C code repeat every walk that got there. A few minutes with
``--workers 4``.

    python -m scripts.verify_part_limit_walking --workers 4 --c-code \\
        --out docs/assets/validation/part_limit_walking_check.json
"""

from __future__ import annotations

import argparse
import json
import tempfile
from concurrent.futures import ProcessPoolExecutor
from functools import cache, partial
from pathlib import Path
from typing import Any

import numpy as np

from piginot.geometry.mesh3d import make_brick_tet4_mesh
from piginot.robotics.controller_export import TestedMotion, export_controller
from piginot.robotics.humanoid_balance import Payload, Push, stand_run
from piginot.robotics.humanoid_walk import GaitSpec, set_up_walk, walk_run
from piginot.robotics.newton_scenarios import part_arrays_from_mesh
from piginot.robotics.part_bound import PartBound, build_part_bound
from piginot.robotics.part_health import (
    FatigueSpec,
    PartHealthModel,
    PartHealthSpec,
    PartMaterial,
    build_part_health_model,
)
from piginot.robotics.robot_import import load_builtin_robot
from piginot.robotics.robot_model import RobotModel
from piginot.robotics.robot_runs import PART_LINK_NAME, mount_part

LIMIT_MPA = 7.0
LOAD = Payload(PART_LINK_NAME, 0.5, (0.08, 0.005, 0.003))


@cache
def _setting() -> tuple[RobotModel, PartHealthModel, PartBound]:
    mesh = make_brick_tet4_mesh(80.0, 10.0, 6.0, nx=16, ny=2, nz=2)
    nodes, tets, _ = part_arrays_from_mesh(mesh)
    model, _ = mount_part(
        load_builtin_robot("demo_biped_12dof"),
        nodes_mm=nodes,
        tets=tets,
        density_kg_m3=2700.0,
        parent_link="pelvis",
    )
    part = build_part_health_model(
        mesh,
        material=PartMaterial("Aluminium 6061-T6", 68_900.0, 0.33, 2700.0),
        spec=PartHealthSpec(
            allowable_von_mises_mpa=1.5 * LIMIT_MPA,
            safety_factor=1.5,
            fatigue=FatigueSpec.uniform_material_law(310.0, "aluminium"),
            # Over its limit the part would stop the walk. Here the whole walk is of interest.
            stop_when_overstressed=False,
        ),
        mount_faces=("x_min",),
        tool_faces=("x_max",),
        payload_kg=LOAD.mass_kg,
    )
    return model, part, build_part_bound(part, PART_LINK_NAME)


def _row(
    kind: str, seed: int, doc: dict[str, Any], run: dict[str, Any]
) -> dict[str, Any]:
    health = doc["part_health"]
    kept = health["gate"]["controller"]
    without = kept["without"] or {}
    peak = health["gate"]["peak_utilisation"]
    done = run["walked"] if kind == "walk" else run["stood"]
    return {
        "kind": kind,
        "seed": seed,
        "at_rest": health["standing"]["at the start"],
        "peak": peak,
        "planned_peak": kept["planned_peak_utilisation"],
        # The run without the limit is only made when the limit changed the motion.
        "peak_without": without.get("peak_utilisation", peak),
        "completed": bool(done),
        "completed_without": bool(without.get("completed", done)),
        "fell": run["fell"] is not None,
        "held_back_share": kept["held_back_share"],
        "gave_way_share": kept["gave_way_share"],
        "peak_during": health["gate"]["peak_during"],
        "verdict": health["verdict"],
        "qp_not_converged_steps": run["qp"]["not_converged_steps"],
        "step_ms_mean": run["real_time"]["mean_step_ms"],
    }


def one_walk(seed: int, c_code: bool) -> dict[str, Any]:
    """Six steps with a random gait, forwards or backwards."""
    model, part, bound = _setting()
    rng = np.random.default_rng(seed)
    gait = GaitSpec(
        steps=6,
        step_length_m=round(float(rng.uniform(-0.08, 0.12)), 3),
        single_support_s=round(float(rng.uniform(0.4, 0.7)), 2),
        double_support_s=round(float(rng.uniform(0.1, 0.2)), 2),
    )
    walk = partial(walk_run, model, payload=LOAD, part_health=part)
    bare = walk(gait=gait)
    doc = walk(gait=gait, part_bound=bound, slow_down=True)
    row = _row("walk", seed, doc, doc["walk"])
    pace = doc["part_health"]["gate"]["pace"]
    row["peak_without"] = bare["part_health"]["gate"]["peak_utilisation"]
    row["completed_without"] = bool(bare["walk"]["walked"])
    row["peak_as_asked"] = pace["tried"][0]["peak_utilisation"] if pace else row["peak"]
    row["times_longer"] = (pace["times_longer"] if pace else 1.0) or None
    row["step_length_m"] = gait.step_length_m
    if c_code and row["completed"]:
        with tempfile.TemporaryDirectory() as folder:
            exported = export_controller(
                TestedMotion(
                    set_up_walk(
                        model,
                        gait=gait.slower(row["times_longer"] or 1.0),
                        payload=LOAD,
                    ),
                    dt_s=doc["walk"]["dt_s"],
                    part=bound,
                ),
                Path(folder),
                package="checked",
                model_sha256="0" * 64,
            )
        native = exported["checks"]["native"]
        row["c_code"] = {
            "passed": native["passed"],
            "max_torque_difference_nm": native["max_torque_difference_nm"],
            "peak_part_share": native["peak_part_share"],
        }
    return row


def one_push(seed: int) -> dict[str, Any]:
    """A push of 0.1 s on the pelvis from a random side while the robot stands."""
    model, part, bound = _setting()
    rng = np.random.default_rng(1000 + seed)
    force, angle = rng.uniform(40.0, 130.0), rng.uniform(0.0, 2.0 * np.pi)
    doc = stand_run(
        model,
        duration_s=2.0,
        push=Push(
            "pelvis",
            (float(force * np.cos(angle)), float(force * np.sin(angle)), 0.0),
            0.3,
            0.1,
        ),
        compare_stiff_hold=False,
        payload=LOAD,
        part_health=part,
        part_bound=bound,
    )
    row = _row("push", seed, doc, doc["balance"])
    row["push_n"] = float(force)
    return row


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "runs": len(rows),
        "over_the_limit_without": sum(r["peak_without"] > 1.0 for r in rows),
        "over_the_limit_with": sum(r["peak"] > 1.0 for r in rows),
        "worst_peak_without": max(r["peak_without"] for r in rows),
        "worst_peak_with": max(r["peak"] for r in rows),
        "completed_without": sum(r["completed_without"] for r in rows),
        "completed_with": sum(r["completed"] for r in rows),
        "falls_with": sum(r["fell"] for r in rows),
        "runs_the_limit_changed": sum(r["held_back_share"] > 0.0 for r in rows),
        "runs_it_gave_way_in": sum(r["gave_way_share"] > 0.0 for r in rows),
        "verdicts": {
            v: sum(r["verdict"] == v for r in rows) for v in ("PASS", "REFUSED", "FAIL")
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--walks", type=int, default=20)
    parser.add_argument("--pushes", type=int, default=20)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--c-code", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        walks = list(pool.map(partial(one_walk, c_code=args.c_code), range(args.walks)))
        pushes = list(pool.map(one_push, range(args.pushes)))
    c_runs = [r["c_code"] for r in walks if "c_code" in r]
    report = {
        "schema": "formamech.part-limit-walking-check-v1",
        "limit_mpa": LIMIT_MPA,
        "held_mpa": _setting()[2].held_mpa,
        "carried_kg": LOAD.mass_kg,
        "walks": {
            **_summary(walks),
            "over_the_limit_with_at_the_pace_asked": sum(
                r["peak_as_asked"] > 1.0 for r in walks
            ),
            "median_peak_the_controller_takes_off": float(
                np.median([r["peak_without"] - r["peak_as_asked"] for r in walks])
            ),
            "median_times_longer": float(
                np.median([r["times_longer"] or np.inf for r in walks])
            ),
            "most_times_longer": max(r["times_longer"] or np.inf for r in walks),
        },
        "pushes": _summary(pushes),
        "c_code": {
            "walks_repeated": len(c_runs),
            "passed": sum(c["passed"] for c in c_runs),
            "max_torque_difference_nm": max(
                c["max_torque_difference_nm"] for c in c_runs
            ),
            "worst_planned_peak": max(c["peak_part_share"] for c in c_runs),
        }
        if c_runs
        else None,
        "scope": (
            "Rigid-body simulation of the demo biped on FormaMech's floor and quasi-static "
            "linear-elastic FEM of the bracket: a numerical check, not a test on a robot."
        ),
        "rows": walks + pushes,
    }
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=1))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
