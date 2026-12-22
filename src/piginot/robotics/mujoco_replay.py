"""Replay a FormaMech robot run in MuJoCo, as an independent check of the dynamics.

The robot is written as MJCF by :func:`~piginot.robotics.robot_export.write_mjcf` (the same file
``export.robot_model`` hands on), with the run's payload added as a point mass at the tool. The
torques the run applied are replayed open loop in MuJoCo from the same start, with the same time
step and MuJoCo's semi-implicit Euler integrator, which treats joint damping implicitly as
FormaMech does. Contact and joint limits are switched off in MuJoCo because the FormaMech run has
neither. Dry joint friction acts in both: FormaMech solves it exactly, MuJoCo as a constraint that is
set here as hard as it allows. The result is how far the two joint paths drift apart.

Two simulators agreeing is numerical evidence that the dynamics are computed as the robot file
says. It says nothing about whether the file matches the real robot.

MuJoCo (Apache-2.0) is an optional dependency: ``pip install 'formamech[sim-mujoco]'``.
"""

from __future__ import annotations

import hashlib
import math
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from piginot.robotics.robot_model import Inertial, Joint, Link, RobotModel, Transform

FloatArray = NDArray[np.float64]

REPLAY_SCHEMA: Final = "formamech.robot-mujoco-replay-v1"
PAYLOAD_LINK: Final = "formamech_payload"
MM_PER_M: Final = 1000.0
# A point mass has no inertia; MuJoCo needs a positive one. This is 1e-12 kg m^2 at most, far
# below what the comparison resolves.
_POINT_INERTIA: Final = 1.0e-12


def with_payload(
    model: RobotModel, tool: str, payload_kg: float, offset_mm: Sequence[float]
) -> RobotModel:
    """``model`` with a point mass of ``payload_kg`` rigidly fixed to ``tool`` at ``offset_mm``."""
    if payload_kg <= 0.0:
        return model
    com = tuple(float(v) / MM_PER_M for v in offset_mm)
    inertia = (
        (_POINT_INERTIA, 0.0, 0.0),
        (0.0, _POINT_INERTIA, 0.0),
        (0.0, 0.0, _POINT_INERTIA),
    )
    link = Link(
        PAYLOAD_LINK, Inertial(float(payload_kg), (com[0], com[1], com[2]), inertia)
    )
    joint = Joint(f"{PAYLOAD_LINK}_fixed", "fixed", tool, PAYLOAD_LINK, Transform())
    return model.with_link(link, joint)


def replay_mjcf(
    model: RobotModel,
    *,
    tool_link: str,
    payload_kg: float,
    payload_offset_mm: Sequence[float],
    dt_s: float,
) -> bytes:
    """The MJCF the replay loads: the export plus payload, with what the run lacks switched off."""
    from piginot.robotics.robot_export import write_mjcf

    data, _, _ = write_mjcf(
        with_payload(model, tool_link, payload_kg, payload_offset_mm)
    )
    root = ET.fromstring(data)
    option = root.find("option")
    if option is None:  # pragma: no cover - write_mjcf always writes it
        option = ET.SubElement(root, "option")
    option.set("timestep", repr(float(dt_s)))
    option.set("integrator", "Euler")
    for flag in root.findall("option/flag"):
        option.remove(flag)
    flag = ET.SubElement(option, "flag", {"contact": "disable", "limit": "disable"})
    rubbing = [j for j in root.iter("joint") if j.get("frictionloss") is not None]
    if rubbing:
        # MuJoCo's friction is a slightly soft constraint: a held joint creeps by default. A
        # negative solref gives stiffness and damping directly, and a damping of 1/dt stops the
        # joint within the step; the no-slip pass then takes out what softness is left.
        for joint in rubbing:
            joint.set("solreffriction", f"-1 {-1.0 / float(dt_s)!r}")
            joint.set("solimpfriction", "0.9999 0.9999 0.001 0.5 2")
        option.set("noslip_iterations", "50")
        option.set("noslip_tolerance", "1e-12")
        # MuJoCo finds the friction force before it makes damping implicit, so the force would
        # not fit the step. Adding dt d to the armature is the same implicit damping, written
        # into the mass matrix where the friction solve sees it.
        flag.set("eulerdamp", "disable")
        for joint in root.iter("joint"):
            damping = float(joint.get("damping", "0"))
            armature = float(joint.get("armature", "0"))
            joint.set("armature", repr(armature + float(dt_s) * damping))
    return bytes(ET.tostring(root, encoding="utf-8", xml_declaration=True))


def replay_torques(
    model: RobotModel,
    *,
    start_q: FloatArray,
    torques: FloatArray,
    tool_link: str,
    payload_kg: float = 0.0,
    payload_offset_mm: Sequence[float] = (0.0, 0.0, 0.0),
    dt_s: float = 0.01,
) -> tuple[FloatArray, bytes, str]:
    """MuJoCo joint positions (internal units) before each of the torque steps: ``(T, n)``.

    Torques are applied as generalised forces, so the motors' control range does not clip them.
    Returns the path, the MJCF bytes and MuJoCo's version.
    """
    import mujoco  # type: ignore[import-untyped,import-not-found,unused-ignore]  # no stubs

    xml = replay_mjcf(
        model,
        tool_link=tool_link,
        payload_kg=payload_kg,
        payload_offset_mm=payload_offset_mm,
        dt_s=dt_s,
    )
    mm = mujoco.MjModel.from_xml_string(xml.decode("utf-8"))
    names = [
        mujoco.mj_id2name(mm, mujoco.mjtObj.mjOBJ_JOINT, k) for k in range(mm.njnt)
    ]
    moving = [j.name for j in model.moving_joints]
    if names != moving or mm.nv != len(moving):
        raise ValueError(
            "the MJCF MuJoCo read has joints "
            + ", ".join(str(n) for n in names)
            + "; the run moves "
            + ", ".join(moving)
        )
    data = mujoco.MjData(mm)
    data.qpos[:] = start_q
    data.qvel[:] = 0.0
    mujoco.mj_forward(mm, data)
    tau = np.asarray(torques, dtype=np.float64).reshape(-1, mm.nv)
    path = np.zeros((tau.shape[0], mm.nv))
    for k in range(tau.shape[0]):
        path[k] = data.qpos
        data.qfrc_applied[:] = tau[k]
        mujoco.mj_step(mm, data)
    return path, xml, str(mujoco.__version__)


def compare_mpc_run(
    model: RobotModel, run: Mapping[str, Any], mpc_doc: Mapping[str, Any]
) -> dict[str, Any]:
    """Replay one run of ``track_with_mpc`` (``closed_loop`` or ``unfiltered``) in MuJoCo."""
    from piginot.robotics.rigid_body import KinematicTree
    from piginot.robotics.robot_runs import to_display, to_internal

    ours = np.array([to_internal(model, q) for q in run["joint_positions"]])
    tool = str(mpc_doc["tool_link"])
    payload = float(mpc_doc["true_payload_kg"])
    offset = [float(v) for v in mpc_doc.get("payload_offset_mm", (0.0, 0.0, 0.0))]
    theirs, xml, version = replay_torques(
        model,
        start_q=ours[0],
        torques=np.asarray(run["torque_applied"], dtype=np.float64),
        tool_link=tool,
        payload_kg=payload,
        payload_offset_mm=offset,
        dt_s=float(mpc_doc["dt_s"]),
    )
    diff = np.abs(theirs - ours)
    per_joint = diff.max(axis=0)
    tree = KinematicTree(model)
    _, p_ours = tree.link_poses(ours, (tool,))
    _, p_theirs = tree.link_poses(theirs, (tool,))
    tool_gap = np.linalg.norm((p_ours - p_theirs).numpy()[:, 0, :], axis=1) * MM_PER_M
    shown = to_display(model, per_joint)
    return {
        "steps": int(ours.shape[0]),
        "max_joint_difference": shown,
        "worst_joint": model.moving_joints[int(np.argmax(np.abs(shown)))].name
        if shown
        else None,
        "max_joint_difference_any": float(max(abs(v) for v in shown)) if shown else 0.0,
        "tool_difference_mm": [float(v) for v in tool_gap],
        "max_tool_difference_mm": float(tool_gap.max()) if tool_gap.size else 0.0,
        "mujoco_joint_positions": [to_display(model, q) for q in theirs],
        "mjcf_sha256": hashlib.sha256(xml).hexdigest(),
        "mujoco_version": version,
    }


def replay_report(model: RobotModel, mpc_doc: Mapping[str, Any]) -> dict[str, Any]:
    """The MuJoCo check of an MPC result: each run replayed, and what was switched off."""
    runs = {
        name: compare_mpc_run(model, mpc_doc[name], mpc_doc)
        for name in ("closed_loop", "unfiltered")
        if name in mpc_doc
    }
    worst = max((r["max_tool_difference_mm"] for r in runs.values()), default=0.0)
    return {
        "schema": REPLAY_SCHEMA,
        "runs": runs,
        "max_tool_difference_mm": worst,
        "agrees": bool(math.isfinite(worst) and worst <= 1.0),
        "agreement_tolerance_mm": 1.0,
        "joint_units": [
            "mm" if j.kind == "prismatic" else "deg" for j in model.moving_joints
        ],
        "scope": (
            "The torques FormaMech applied, replayed open loop in MuJoCo from the same start "
            "with the same time step and semi-implicit Euler, the payload as a point mass at "
            "the tool, and contact and joint limits switched off as in the FormaMech run. Dry "
            "joint friction, where the robot has it, acts in both. Agreement is numerical "
            "evidence that both compute the robot file's dynamics the same way, not a check "
            "against the real robot. An open-loop replay "
            "amplifies tiny differences on an unstable motion, so the gap grows with time."
        ),
    }


__all__ = [
    "REPLAY_SCHEMA",
    "compare_mpc_run",
    "replay_mjcf",
    "replay_report",
    "replay_torques",
    "with_payload",
]
