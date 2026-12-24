"""How well the fast filter keeps a carried part below its stress limit, over random moves.

Drives the six-joint demo arm, with a bracket on its tool and 0 to 2 kg on the bracket, through
random moves as ``control.robot_mpc_track`` does with ``filter_type fast`` and ``part_health``:
each move once with the filter and once without, and with the filter again at the lightest payload.
Counts how many moves take the bracket over its limit, and says how much longer the moves take.
A few minutes with ``--workers 4``.

    python -m scripts.verify_part_limit_filter --workers 4 \\
        --out docs/assets/validation/part_limit_filter_check.json
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

from piginot.fem.inertial_loads_3d import load_coefficients, von_mises
from piginot.geometry.mesh3d import make_brick_tet4_mesh
from piginot.robotics.newton_scenarios import part_arrays_from_mesh
from piginot.robotics.part_health import (
    FatigueSpec,
    PartHealthModel,
    PartHealthSpec,
    PartMaterial,
    build_part_health_models,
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

HEAVIEST_KG = 2.0
LIMIT_MPA = 30.0
#: Moves on which the weight alone takes the part above this share of its limit are drawn again:
#: no pace helps there.
MOST_AT_REST = 0.75
#: Rotor inertia of the drives behind their gears (kg m^2), which the demo arm's file leaves out.
#: Without it the simulated servo of a light wrist has to be so soft that it sags.
DRIVE_INERTIA = (0.8, 0.8, 0.4, 0.1, 0.1, 0.1)
HOME_DEG = np.array([0.0, 45.0, -100.0, 0.0, -35.0, 0.0])
SPREAD_DEG = np.array([90.0, 25.0, 30.0, 60.0, 40.0, 90.0])


@cache
def _setting() -> tuple[RobotModel, tuple[PartHealthModel, ...]]:
    mesh = make_brick_tet4_mesh(80.0, 10.0, 6.0, nx=16, ny=2, nz=2)
    nodes, tets, _ = part_arrays_from_mesh(mesh)
    arm = load_builtin_robot("demo_arm_6dof")
    drives = iter(DRIVE_INERTIA)
    model, _ = mount_part(
        replace(
            arm,
            joints=tuple(
                j if j.kind == "fixed" else replace(j, armature=next(drives))
                for j in arm.joints
            ),
        ),
        nodes_mm=nodes,
        tets=tets,
        density_kg_m3=2700.0,
    )
    parts = build_part_health_models(
        mesh,
        material=PartMaterial("Aluminium 6061-T6", 68_900.0, 0.33, 2700.0),
        spec=PartHealthSpec(
            allowable_von_mises_mpa=1.5 * LIMIT_MPA,
            safety_factor=1.5,
            fatigue=FatigueSpec.uniform_material_law(310.0, "aluminium"),
        ),
        mount_faces=("x_min",),
        tool_faces=("x_max",),
        payloads_kg=(0.0, HEAVIEST_KG),
    )
    return model, parts


def _at_rest(model: RobotModel, part: PartHealthModel, start: Any, end: Any) -> float:
    """The largest share of the limit on the way, for a robot that stands still there."""
    way = np.linspace(start, end, 41)
    q = np.stack([to_internal(model, pose) for pose in way])
    motion = KinematicTree(model).link_motion(q, 0.0 * q, 0.0 * q, PART_LINK_NAME)
    stress = part.basis.stress_at(load_coefficients(*(v.numpy() for v in motion)))
    return float(von_mises(stress[:, part.evaluated]).max()) / LIMIT_MPA


def one_move(seed: int) -> dict[str, Any]:
    """One random move with the heaviest payload, with and without the filter."""
    model, parts = _setting()
    rng = np.random.default_rng(seed)
    while True:
        start, end = HOME_DEG + rng.uniform(-1.0, 1.0, (2, 6)) * SPREAD_DEG
        at_rest = _at_rest(model, parts[-1], start, end)
        if at_rest <= MOST_AT_REST:
            break
    doc = track_with_mpc(
        model,
        start_joint_positions=start.tolist(),
        target_joint_positions=end.tolist(),
        tool_link=PART_LINK_NAME,
        payload_offset_mm=parts[-1].basis.payload_point_mm or (0.0, 0.0, 0.0),
        payload_range_kg=(0.0, HEAVIEST_KG),
        true_payload_kg=HEAVIEST_KG,
        filter_type="fast",
        part_health=parts,
    )
    loop, bare = doc["closed_loop"], doc["unfiltered"]
    health = doc["part_health"]
    checks = doc["payload_checks"]
    return {
        "seed": seed,
        "at_rest": at_rest,
        "peak": max(
            [loop["part_peak_utilisation"]]
            + [c["part_peak_utilisation"] for c in checks]
        ),
        "peak_without": bare["part_peak_utilisation"],
        "arrived": bool(loop["arrived"] and all(c["arrived"] for c in checks)),
        "overshoot_deg": max(loop["overshoot"]),
        "move_s": len(loop["joint_positions"]) * doc["dt_s"],
        "planned_s": health["gate"]["move_time_for_part_s"],
        "planned_without_s": doc["move_time_s"],
        "eased_share": health["gate"]["eased_share"],
        "softer_mount_changes": health["evidence"]["softer_mount_changes"],
        "verdict": health["verdict"],
        "touched_itself": bool(loop["self_collided"] or loop["violated"]),
        "filter_ms_median": float(np.median(loop["filter_time_ms"])),
        "filter_ms_max": loop["max_filter_ms"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--moves", type=int, default=40)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(one_move, range(args.moves)))
    over = [r for r in rows if r["peak_without"] > 1.0]
    report = {
        "schema": "formamech.part-limit-filter-check-v1",
        "limit_mpa": LIMIT_MPA,
        "heaviest_payload_kg": HEAVIEST_KG,
        "moves": len(rows),
        "over_the_limit_without_the_filter": len(over),
        "over_the_limit_with_the_filter": sum(r["peak"] > 1.0 for r in rows),
        "worst_peak_with": max(r["peak"] for r in rows),
        "worst_peak_without": max(r["peak_without"] for r in rows),
        "arrived": sum(r["arrived"] for r in rows),
        "worst_overshoot_deg": max(r["overshoot_deg"] for r in rows),
        "median_time_ratio": float(
            np.median([r["planned_s"] / r["planned_without_s"] for r in rows])
        ),
        "worst_time_ratio": max(r["planned_s"] / r["planned_without_s"] for r in rows),
        "moves_the_filter_eased": sum(r["eased_share"] > 0.0 for r in rows),
        "most_a_softer_mount_changes": max(
            abs(r["softer_mount_changes"]) for r in rows
        ),
        "verdicts": {
            v: sum(r["verdict"] == v for r in rows) for v in ("PASS", "REFUSED", "FAIL")
        },
        "scope": (
            "Rigid-body simulation of the demo arm with a simulated joint servo and quasi-static "
            "linear-elastic FEM of the bracket: a numerical check, not a test on a robot."
        ),
        "rows": rows,
    }
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=1))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
