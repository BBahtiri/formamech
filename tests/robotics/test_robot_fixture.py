"""The Workbench robot views are tested on real run outputs; keep that fixture in step with the runs.

If this fails after a change to a run's output, regenerate
``frontend/workbench/src/__tests__/robotResults.fixture.json`` with the same calls as below and
update the TypeScript types in ``frontend/workbench/src/lib/robotics.ts``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from piginot.robotics import robot_runs as rr
from piginot.robotics.grasp import grasp_check
from piginot.robotics.robot_import import load_builtin_robot, summary_document

FIXTURE = (
    Path(__file__).resolve().parents[2]
    / "frontend"
    / "workbench"
    / "src"
    / "__tests__"
    / "robotResults.fixture.json"
)


def _keys(doc: Any, prefix: str = "") -> set[str]:
    out: set[str] = set()
    if isinstance(doc, dict):
        for k, v in doc.items():
            out.add(prefix + k)
            if k not in {
                "links",
                "link_rotations",
                "inertia_sources",
            }:  # keyed by link name, not by schema
                out |= _keys(v, prefix + k + ".")
    elif isinstance(doc, list) and doc and isinstance(doc[0], dict):
        out |= _keys(doc[0], prefix + "[].")
    return out


def test_the_frontend_fixture_has_the_fields_the_runs_return() -> None:
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    model = load_builtin_robot("demo_arm_6dof")
    current = {
        "pose": rr.pose_report(
            model, joint_positions=[0, 45, -100, 0, -35, 0], payload_kg=2
        ),
        "reach": rr.reach_target(
            model,
            target_mm=[400, 300, 300],
            obstacle_center_mm=[475, 215, 308],
            obstacle_radius_mm=60,
            iterations=3,
        ),
        "mpc": rr.track_with_mpc(
            model,
            target_joint_positions=[60, 45, -100, 0, -35, 0],
            start_joint_positions=[-60, 45, -100, 0, -35, 0],
            floor_z_mm=150,
            steps=3,
            payload_range_kg=(0, 4),
            true_payload_kg=4,
            assumed_payload_kg=0,
        ),
        "grip": grasp_check(
            model,
            rr.to_internal(model, [0, 45, -100, 0, -35, 0]),
            contacts=[
                {"link": "tool_tip", "point_mm": [0, 40, 0]},
                {"link": "tool_tip", "point_mm": [0, -40, 0]},
            ],
            object_mass_kg=0.5,
            grasp_force_n=20,
            friction_mu=0.6,
            object_radius_mm=30,
            tactile=True,
            pad_youngs_modulus_mpa=2,
        ),
    }
    current["grip"]["tactile"]["material_source"] = "arguments"
    for name, doc in current.items():
        assert _keys(fixture[name]) == _keys(doc), name
    assert _keys(fixture["imp"]["summary"]) == _keys(summary_document(model))
