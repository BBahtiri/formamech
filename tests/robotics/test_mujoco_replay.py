"""The MuJoCo replay: FormaMech's robot runs agree with MuJoCo, and the check has teeth."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from piginot.robotics import robot_runs as rr
from piginot.robotics.mujoco_replay import replay_mjcf, replay_report, replay_torques
from piginot.robotics.robot_import import load_builtin_robot
from piginot.robotics.robot_model import Inertial

mujoco = pytest.importorskip("mujoco")


def _mpc(model, **kw):  # type: ignore[no-untyped-def]
    args = dict(
        target_joint_positions=[60, 45, -100, 0, -35, 0],
        start_joint_positions=[-60, 45, -100, 0, -35, 0],
        floor_z_mm=150,
        steps=25,
        payload_range_kg=(0, 4),
        true_payload_kg=4,
        assumed_payload_kg=0,
        payload_offset_mm=(0.0, 0.0, 40.0),
    )
    args.update(kw)
    return rr.track_with_mpc(model, **args)


def test_the_demo_arm_with_a_payload_runs_the_same_in_mujoco() -> None:
    model = load_builtin_robot("demo_arm_6dof")
    doc = _mpc(model, mujoco_check=True)
    rep = doc["mujoco_replay"]
    assert rep["schema"] == "formamech.robot-mujoco-replay-v1"
    assert set(rep["runs"]) == {"closed_loop", "unfiltered"}
    assert rep["agrees"] is True
    # Same integrator, same damping treatment, same payload: agreement to round-off.
    assert rep["max_tool_difference_mm"] < 1e-6
    for run in rep["runs"].values():
        assert run["steps"] == 25 and len(run["mujoco_joint_positions"]) == 25
        assert max(abs(v) for v in run["max_joint_difference"]) < 1e-6
    assert doc["receipt_sha256"]  # the replay is inside the receipt


def test_held_joints_replay_too() -> None:
    model, _ = rr.lock_joints_for_run(
        load_builtin_robot("demo_arm_6dof"),
        free_joints=["shoulder_pan", "shoulder_lift", "elbow"],
        locked_joints={"wrist_1": -90.0},
    )
    doc = _mpc(
        model,
        target_joint_positions=[60, 45, -100],
        start_joint_positions=[-60, 45, -100],
        mujoco_check=True,
        safety_filter=False,
    )
    assert doc["mujoco_replay"]["max_tool_difference_mm"] < 1e-6


def test_a_wrong_mass_in_the_file_shows_up_as_a_gap() -> None:
    model = load_builtin_robot("demo_arm_6dof")
    doc = _mpc(model, safety_filter=False)
    run = doc["closed_loop"]
    start = rr.to_internal(model, run["joint_positions"][0])
    ours = np.array([rr.to_internal(model, q) for q in run["joint_positions"]])
    link = model.link("forearm_link")
    heavier = replace(
        model,
        links=tuple(
            replace(
                lk,
                inertial=Inertial(
                    lk.inertial.mass_kg * 1.2,
                    lk.inertial.com_m,
                    lk.inertial.inertia_kg_m2,
                ),
            )
            if lk.name == link.name
            else lk
            for lk in model.links
        ),
    )
    theirs, _, _ = replay_torques(
        heavier,
        start_q=start,
        torques=np.asarray(run["torque_applied"]),
        tool_link=doc["tool_link"],
        payload_kg=4.0,
        payload_offset_mm=(0.0, 0.0, 40.0),
        dt_s=doc["dt_s"],
    )
    assert np.degrees(np.abs(theirs - ours).max()) > 0.5


def test_the_replay_file_switches_off_what_the_run_does_not_model() -> None:
    model = load_builtin_robot("demo_arm_6dof")
    xml = replay_mjcf(
        model,
        tool_link="tool_flange",
        payload_kg=2.0,
        payload_offset_mm=(0, 0, 0),
        dt_s=0.004,
    )
    root = ET.fromstring(xml)
    option = root.find("option")
    assert option is not None and option.get("timestep") == "0.004"
    assert option.get("integrator") == "Euler"
    flag = root.find("option/flag")
    assert flag is not None
    # Dry joint friction acts in the run, so it stays on.
    assert dict(flag.attrib) == {"contact": "disable", "limit": "disable"}
    payload = root.find(".//body[@name='formamech_payload']/inertial")
    assert payload is not None and float(payload.get("mass", "0")) == pytest.approx(2.0)


def test_without_mujoco_the_harness_says_which_extra_to_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from piginot.harness import FormaMechAgentHarness, HarnessBudget

    h = FormaMechAgentHarness(tmp_path, budget=HarnessBudget(max_fem_solves=8))
    assert h.invoke("robotics.import_robot", {"builtin": "demo_arm_6dof"}).ok
    monkeypatch.setitem(sys.modules, "mujoco", None)
    env = h.invoke(
        "control.robot_mpc_track",
        {
            "target_joint_positions": [10, 45, -100, 0, -35, 0],
            "start_joint_positions": [0, 45, -100, 0, -35, 0],
            "safety_filter": False,
            "steps": 5,
            "mujoco_check": True,
        },
    )
    assert not env.ok
    assert "sim-mujoco" in (env.error_message or "") + (env.recovery_hint or "")


def test_replay_report_lists_both_runs_and_its_scope() -> None:
    model = load_builtin_robot("demo_arm_6dof")
    doc = _mpc(model, steps=5)
    rep = replay_report(model, doc)
    assert rep["joint_units"] == ["deg"] * 6
    assert "not a check against the real robot" in rep["scope"]
