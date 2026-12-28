"""``robotics.working_limits`` in a project: what it takes from it, says, and hands on."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pytest

from piginot.geometry.mesh3d import make_brick_tet4_mesh
from piginot.harness import FormaMechAgentHarness, HarnessBudget
from piginot.harness.robot_status import _limits
from piginot.robotics.actuator_thermal import example_motors
from piginot.robotics.robot_import import load_builtin_robot
from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace
from piginot.workbench_api.pages import page_for

LIMITS = "robotics.working_limits"
TRACK = "control.robot_mpc_track"
START, TARGET = [-20, 45, -90, 0, 30, 0], [60, 30, -60, 0, 30, 0]


def _ok(env: Any) -> dict[str, Any]:
    assert env.ok, (env.error_code, env.error_message)
    doc: dict[str, Any] = env.result
    return doc


def _motors(robot: str) -> list[dict[str, Any]]:
    keep = ("copper_loss_w_per_nm2", "winding_j_per_k", "winding_housing_k_per_w")
    keep += ("housing_j_per_k", "housing_ambient_k_per_w", "max_winding_c")
    return [
        {"joints": [m.joint], **{k: getattr(m, k) for k in keep}}
        for m in example_motors(load_builtin_robot(robot))
    ]


def _step(h: FormaMechAgentHarness) -> Mapping[str, Any]:
    steps = h.robot_status()["steps"]
    found: Mapping[str, Any] = next(s for s in steps if s["capability"] == LIMITS)
    return found


@pytest.fixture(scope="module")
def arm(tmp_path_factory: pytest.TempPathFactory) -> FormaMechAgentHarness:
    """The demo arm with a thin bracket that carries the payload, before its first run."""
    budget = HarnessBudget(max_fem_solves=40, max_call_wall_time_s=600.0)
    h = FormaMechAgentHarness(tmp_path_factory.mktemp("limits"), budget=budget)
    Workbench3DWorkspace(h.workspace_root / "arm").import_canonical_mesh(
        make_brick_tet4_mesh(160.0, 14.0, 4.0, nx=16, ny=2, nz=2), source="bracket"
    )
    _ok(h.invoke("robotics.import_robot", {"builtin": "demo_arm_6dof"}))
    mount = {"workspace_dir": "arm", "density_kg_m3": 2700.0}
    _ok(h.invoke("robotics.mount_part_on_robot", mount))
    brief = {
        "workspace_dir": "arm",
        "faces": [
            {"face_tag": "x_min", "role": "clamped"},
            {"face_tag": "x_max", "role": "loaded", "force_n": [0, 0, -1]},
        ],
        "material": {"preset": "aluminium-6061-t6"},
        "safety_factor_target": 1.5,
    }
    _ok(h.invoke("cad.set_design_brief_3d", brief))
    return h


@pytest.fixture(scope="module")
def limits(arm: FormaMechAgentHarness) -> dict[str, Any]:
    """After one run, without a word about the move."""
    none = arm.invoke(LIMITS, {})
    assert not none.ok and TRACK in (none.error_message or "")
    run = {
        "start_joint_positions": START,
        "target_joint_positions": TARGET,
        "filter_type": "fast",
        "part_health": True,
        "payload_range_kg": [0, 2],
    }
    _ok(arm.invoke(TRACK, run))
    before = arm.fem_solves_used
    doc = _ok(arm.invoke(LIMITS, {}))
    assert arm.fem_solves_used == before + 1
    return doc


def test_it_takes_the_last_move_the_part_and_its_brief_from_the_project(
    limits: dict[str, Any],
) -> None:
    assert page_for(LIMITS) == "robotics"
    assert limits["task"] == "move" and limits["as_in_the_last_run"] is True
    assert limits["from_joint_positions"] == pytest.approx(START)
    assert limits["to_joint_positions"] == pytest.approx(TARGET)
    assert limits["payload_link"] == "formamech_part"
    assert limits["payload_offset_mm"] == pytest.approx([160.0, 7.0, 2.0])
    judged = {c["what"]: c["with"] for c in limits["checked"]}
    assert set(judged) == {"joint_torque", "joint_speed", "part"}
    assert judged["part"].startswith("184 MPa: 276 MPa over the safety factor 1.5")
    assert {c["what"]: c["capability"] for c in limits["not_checked"]} == {
        "motor_heat": "robotics.motor_heat",
        "grasp": "robotics.robot_grasp_check",
    }
    stops = [r["stopped_by"]["what"] for r in limits["limits"]]
    assert stops[0] == "joint_speed" and stops[-1] == "part"
    assert all(t["holds"] for t in limits["trials"])
    assert "certificate" in limits["scope"] and len(limits["receipt_sha256"]) == 64


def test_the_robot_card_shows_the_edge_and_the_run_at_it_can_be_looked_at(
    arm: FormaMechAgentHarness, limits: dict[str, Any]
) -> None:
    step = _step(arm)
    assert step["state"] == "done" and step["optional"]
    heaviest = limits["heaviest"]["payload_kg"]
    assert f"up to {heaviest:.4g}"[:9] in step["detail"]
    middle = limits["limits"][len(limits["limits"]) // 2]
    assert step["detail"].endswith(f"kg, then {middle['stopped_by']['text']}")
    look = limits["look_at"]
    run = _ok(arm.invoke(look["capability"], look["arguments"]))
    assert run["closed_loop"]["arrived"] if "arrived" in run["closed_loop"] else True
    assert run["part_health"]["peak"]["utilisation"] <= 1.0
    assert _step(arm)["state"] == "done", "looking at it leaves the result up to date"


def test_another_move_motors_and_a_grasp_are_judged_too(
    arm: FormaMechAgentHarness, limits: dict[str, Any]
) -> None:
    _ok(arm.invoke("robotics.motor_heat", {"motors": _motors("demo_arm_6dof")}))
    grasp = {
        "joint_positions": START,
        "contacts": [
            {"link": "tool_tip", "point_mm": [0.0, y, 0.0]} for y in (-20.0, 20.0)
        ],
        "object_mass_kg": 0.5,
        "grasp_force_n": 15.0,
        "friction_mu": 0.6,
    }
    _ok(arm.invoke("robotics.robot_grasp_check", grasp))
    doc = _ok(
        arm.invoke(
            LIMITS,
            {
                "task": "move",
                "start_joint_positions": START,
                "target_joint_positions": TARGET,
                "check_part": False,
                "tool_link": "tool_tip",
                "rest_s": 2.0,
                "payloads": 3,
            },
        )
    )
    assert doc["as_in_the_last_run"] is False and len(doc["limits"]) == 3
    judged = {c["what"]: c["with"] for c in doc["checked"]}
    assert "motor_heat" in judged
    assert judged["grasp"].startswith("the last grasp: 15 N on each contact")
    assert {"what": "part", "why": "you switched it off", "capability": None} in doc[
        "not_checked"
    ]
    assert doc["look_at"]["arguments"]["safety_filter"] is False
    assert doc["limits"][-1]["uses"].keys() == {
        "joint_speed",
        "joint_torque",
        "motor_heat",
        "grasp",
    }
    # Two fingers at 15 N hold 2 x 0.6 x 15 N, less the safety factor and what the swing takes.
    assert doc["heaviest"]["stopped_by"]["what"] == "grasp"
    assert doc["heaviest"]["payload_kg"] < 2 * 0.6 * 15.0 / 9.80665 / 1.5
    assert doc["receipt_sha256"] != limits["receipt_sha256"]


def test_what_does_not_fit_is_refused_with_a_reason(arm: FormaMechAgentHarness) -> None:
    move = {"start_joint_positions": START, "target_joint_positions": TARGET}
    for args, said in (
        ({**move, "effort_limits": [1.0]}, "effort_limits needs 6"),
        ({**move, "effort_limits": [0.01] * 6}, "not even slowly"),
        ({**move, "target_joint_positions": START}, "same start and target"),
        ({"task": "walk"}, "feet"),
    ):
        env = arm.invoke(LIMITS, args)
        assert not env.ok and said in (env.error_message or ""), env.error_message


def test_a_humanoid_is_walked_to_its_edge(tmp_path: Any) -> None:
    pytest.importorskip("mujoco")
    budget = HarnessBudget(max_fem_solves=5, max_call_wall_time_s=600.0)
    h = FormaMechAgentHarness(tmp_path, budget=budget)
    _ok(h.invoke("robotics.import_robot", {"builtin": "demo_biped_12dof"}))
    doc = _ok(
        h.invoke(
            LIMITS,
            {
                "payload_kg": 2.0,
                "payloads": 2,
                "steps": 2,
                "step_length_mm": [50, 1000],
            },
        )
    )
    assert doc["task"] == "walk" and h.fem_solves_used == 0
    assert [r["payload_kg"] for r in doc["limits"]] == [0.0, 2.0]
    for row in doc["limits"]:
        assert row["speed_mm_s"] < row["stopped_at_mm_s"]
        own = [w for w in doc["walks"] if w["payload_kg"] == row["payload_kg"]]
        assert row["speed_mm_s"] == max(w["speed_mm_s"] for w in own if w["holds"])
    judged = {c["what"]: c["with"] for c in doc["checked"]}
    assert doc["walked_in_mujoco"] is True and "MuJoCo" in judged["balance"]
    look = doc["look_at"]["arguments"]
    assert look["payload"]["mass_kg"] == 2.0 and "part_health" not in look
    run = _ok(h.invoke("control.humanoid_walk", look))
    assert run["walk"]["walked"] is True and run["mujoco"]["walked"] is True
    assert "mm/s with 2 kg" in _step(h)["detail"]
    once = {"payloads": 2, "payload_kg": 0, "steps": 2, "step_length_mm": [50, 60]}
    alone = _ok(h.invoke(LIMITS, {**once, "mujoco_check": False}))
    assert alone["walked_in_mujoco"] is False
    assert "MuJoCo" in next(
        c["why"] for c in alone["not_checked"] if c["what"] == "balance"
    )
    refused = h.invoke(LIMITS, {"task": "walk", "step_length_mm": [300, 100]})
    assert not refused.ok and "short step" in (refused.error_message or "")


def test_the_headline_says_when_the_task_cannot_be_done() -> None:
    row = {
        "payload_kg": 0.0,
        "speed_mm_s": None,
        "stopped_by": {"text": "the robot falls in step 1"},
    }
    held = {"task": "walk", "limits": [row], "heaviest": {"payload_kg": None}}
    assert _limits(held) == (False, "cannot do it: the robot falls in step 1")
