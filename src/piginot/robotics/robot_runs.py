"""Runs on an imported robot: pose check, mounting a part, reaching a target, MPC behind the filter.

These are the robot-side counterparts of the controller runs on built-in plants
(:mod:`piginot.robotics.clik_runs`, :mod:`piginot.robotics.mpc_scenarios`). They reuse the same
controllers, :class:`~piginot.robotics.clik_3d.OperatorClikController`,
:class:`~piginot.robotics.mpc.CondensedQpMpcController` and
:class:`~piginot.robotics.rollout_cbf.RolloutCbfSafetyFilter`, with the robot's own kinematics and
rigid-body dynamics from :mod:`piginot.robotics.rigid_body` in place of a toy plant.

Units at this boundary follow the rest of FormaMech: positions in millimetres, joint positions in
degrees for revolute joints and millimetres for prismatic joints, torques in N m (forces in N for
prismatic joints), masses in kg.
"""

from __future__ import annotations

import hashlib
import math
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Final, Literal

import numpy as np
import torch
from numpy.typing import NDArray

from piginot.contracts.canonical import canonical_json_bytes
from piginot.robotics.collision import (
    SelfCollision,
    boundary_triangles,
    mesh_capsules,
)
from piginot.robotics.command_guard import (
    STATUS_FILTERED,
    STATUS_PART,
    STOPPED,
    CommandGuard,
    GuardConfig,
    PartStress,
    RobotGeometry,
)
from piginot.robotics.guard_setup import (
    PART_MARGIN_SHARE,
    guard_document,
    with_part_limit,
)
from piginot.robotics.joint_friction import (
    FrictionCompensator,
    friction_power,
    friction_summary,
)
from piginot.robotics.part_paced_move import PartPacedMove
from piginot.robotics.rigid_body import (
    DynamicsUnavailableError,
    KinematicTree,
    semi_implicit_euler_step,
)
from piginot.robotics.robot_model import (
    Inertial,
    Joint,
    Link,
    LinkGeometry,
    MountedPart,
    PartCompliance,
    RobotModel,
    Transform,
    _mat3,
    matrix_to_rpy,
    rpy_to_matrix,
    tetra_mesh_mass_properties,
)

if TYPE_CHECKING:
    from piginot.robotics.part_health import PartHealthModel, PartStressGate

FloatArray = NDArray[np.float64]
MM_PER_M: Final = 1000.0
_CONTINUOUS_RANGE_RAD: Final = 2.0 * math.pi
POSE_SCHEMA: Final = "formamech.robot-pose-v1"
REACH_SCHEMA: Final = "formamech.robot-reach-run-v1"
MPC_SCHEMA: Final = "formamech.robot-mpc-run-v1"
MOUNT_SCHEMA: Final = "formamech.robot-mounted-part-v1"
PART_LINK_NAME: Final = "formamech_part"
# Widest extra joint acceleration (rad/s^2, m/s^2 for sliders) a filter candidate may add beyond
# the requested torque and the brake: keeps a light wrist from being kicked by a random candidate.
_FILTER_ACCEL_BAND: Final = 20.0
# Steps the filter's rollouts go on after the time the joints need to brake.
_STOP_SETTLE_STEPS: Final = 5
# Longest rollout, in filter horizons: braking that takes longer is reported, not rolled out.
_LONGEST_ROLLOUT: Final = 4
# What the fast filter's statuses are in the terms of the other filters.
_GUARD_STATE: Final = {
    STATUS_FILTERED: "CBF_MODIFIED",
    STATUS_PART: "CBF_MODIFIED",
    **dict.fromkeys(STOPPED, "SAFE_HOLD_OOD"),
}
# Share of the joints' speed and acceleration limits a move for the fast filter is planned with:
# the rest is for getting around things and catching up.
_PACE: Final = 0.8
# Steps of a run when none are given: a fixed number, or long enough for the paced move.
_DEFAULT_STEPS: Final = 100
_LONGEST_RUN: Final = 400
_SETTLE_S: Final = 0.3
_PAYLOAD_CHECK_KEYS: Final = (
    "min_clearance_mm",
    "min_self_clearance_mm",
    "violated",
    "self_collided",
    "max_joint_error_final",
    "following_error",
    "part_peak_utilisation",
    "arrived",
)
# Longest run while the filter eases the move for the part it carries (more if the plan needs it),
# and how close to the target counts as there (rad, m).
_LONGEST_EASED_RUN: Final = 1000
_STALLED_S: Final = 0.3
_THERE_RAD: Final = 0.05
_THERE_M: Final = 0.01


def _sha(doc: object) -> str:
    return hashlib.sha256(canonical_json_bytes(doc)).hexdigest()


def joint_units(model: RobotModel) -> list[str]:
    return ["mm" if j.kind == "prismatic" else "deg" for j in model.moving_joints]


def to_internal(model: RobotModel, values: Sequence[float] | None) -> FloatArray:
    """Joint positions in degrees / millimetres to radians / metres (``None`` = home)."""
    if values is None:
        return model.home_configuration()
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    if v.size != model.dof:
        names = ", ".join(j.name for j in model.moving_joints)
        raise ValueError(
            f"the robot has {model.dof} joints ({names}); got {v.size} joint positions"
        )
    if not np.all(np.isfinite(v)):
        raise ValueError("joint positions must be finite")
    scale = np.array(
        [
            1.0 / MM_PER_M if j.kind == "prismatic" else math.pi / 180.0
            for j in model.moving_joints
        ]
    )
    return np.asarray(v * scale, dtype=np.float64)


def to_display(model: RobotModel, q: FloatArray) -> list[float]:
    scale = np.array(
        [
            MM_PER_M if j.kind == "prismatic" else 180.0 / math.pi
            for j in model.moving_joints
        ]
    )
    return [float(v) for v in np.asarray(q, dtype=np.float64).reshape(-1) * scale]


def speeds_to_internal(
    model: RobotModel, name: str, values: Sequence[float]
) -> FloatArray:
    """Joint speeds or accelerations in degrees / millimetres to radians / metres."""
    if len(values) != model.dof or not all(
        math.isfinite(float(v)) and float(v) > 0.0 for v in values
    ):
        raise ValueError(
            f"{name} needs {model.dof} positive values, one per moving joint (degrees, or "
            "millimetres for a slider)"
        )
    return to_internal(model, values)


def lock_joints_for_run(
    model: RobotModel,
    locked_joints: Mapping[str, float] | None = None,
    free_joints: Sequence[str] | None = None,
) -> tuple[RobotModel, list[dict[str, Any]]]:
    """Hold some joints still for one run; returns the reduced model and what was held.

    ``locked_joints`` maps joint names to positions in degrees (mm for sliders). With
    ``free_joints``, every other moving joint is held too: at its value in ``locked_joints`` when
    given, otherwise at its home position. The joint positions of the run then refer to the
    joints that still move, in joint order.
    """
    locked = dict(locked_joints or {})
    moving = {j.name: j for j in model.moving_joints}
    if free_joints is not None:
        unknown = [n for n in free_joints if n not in moving]
        if unknown:
            raise ValueError(
                f"free_joints names joints the robot does not move: {unknown[:5]}"
            )
        clash = sorted(set(free_joints) & set(locked))
        if clash:
            raise ValueError(f"joints both free and locked: {clash[:5]}")
        home = dict(
            zip(
                moving,
                to_display(model, model.home_configuration()),
                strict=True,
            )
        )
        for name in moving:
            if name not in free_joints and name not in locked:
                locked[name] = home[name]
    if not locked:
        return model, []
    values: dict[str, float] = {}
    report: list[dict[str, Any]] = []
    order = {name: k for k, name in enumerate(moving)}
    for name, shown in sorted(locked.items(), key=lambda kv: order.get(kv[0], -1)):
        joint = moving.get(name)
        if joint is None:
            raise ValueError(
                f"cannot lock {name!r}: it is not a moving joint of the robot"
            )
        unit = "mm" if joint.kind == "prismatic" else "deg"
        scale = 1.0 / MM_PER_M if unit == "mm" else math.pi / 180.0
        values[name] = float(shown) * scale
        report.append({"joint": name, "position": float(shown), "unit": unit})
    reduced = model.with_locked_joints(values)
    if reduced.dof == 0:
        raise ValueError("every joint is locked: leave at least one joint free")
    return reduced, report


def control_limits(model: RobotModel) -> tuple[FloatArray, FloatArray]:
    """Finite position limits for a controller (continuous joints get one turn either way)."""
    lo, hi = model.joint_limits()
    lo = np.where(np.isfinite(lo), lo, -_CONTINUOUS_RANGE_RAD)
    hi = np.where(np.isfinite(hi), hi, _CONTINUOUS_RANGE_RAD)
    return lo, hi


def limit_report(model: RobotModel, q: FloatArray) -> list[dict[str, Any]]:
    lo, hi = model.joint_limits()
    out = []
    disp = to_display(model, q)
    lo_d = to_display(model, np.where(np.isfinite(lo), lo, 0.0))
    hi_d = to_display(model, np.where(np.isfinite(hi), hi, 0.0))
    for k, j in enumerate(model.moving_joints):
        limited = math.isfinite(lo[k])
        inside = (not limited) or (lo[k] - 1e-9 <= q[k] <= hi[k] + 1e-9)
        out.append(
            {
                "joint": j.name,
                "position": disp[k],
                "unit": "mm" if j.kind == "prismatic" else "deg",
                "lower": lo_d[k] if limited else None,
                "upper": hi_d[k] if limited else None,
                "inside_limits": bool(inside),
            }
        )
    return out


def robot_drawing(
    model: RobotModel, tree: KinematicTree, q: FloatArray
) -> dict[str, Any]:
    """Link origins in mm, their rotations and the joint segments: a stick figure or a 3D view."""
    names = tuple(lk.name for lk in model.links)
    rot, pos = tree.link_poses(q, names)
    p = pos[0].numpy() * MM_PER_M
    r = rot[0].numpy()
    index = {n: i for i, n in enumerate(names)}
    segments = [
        {
            "from": j.parent,
            "to": j.child,
            "joint": j.name,
            "kind": j.kind,
            "a_mm": [float(v) for v in p[index[j.parent]]],
            "b_mm": [float(v) for v in p[index[j.child]]],
        }
        for j in model.joint_order
    ]
    return {
        "links": {n: [float(v) for v in p[i]] for n, i in index.items()},
        # World rotation of each link frame, row-major 3x3, for the 3D view.
        "link_rotations": {
            n: [round(float(v), 9) for v in r[i].reshape(-1)] for n, i in index.items()
        },
        "segments": segments,
        "mounted_parts": [mp.link for mp in model.mounted_parts],
    }


def _payload_tree(
    model: RobotModel, tool_link: str, offset_mm: Sequence[float]
) -> KinematicTree:
    off = tuple(float(v) / MM_PER_M for v in offset_mm)
    if len(off) != 3:
        raise ValueError("payload_offset_mm must have three numbers")
    return KinematicTree(
        model, payload_link=tool_link, payload_point_m=(off[0], off[1], off[2])
    )


def _max_static_payload(
    tau0: FloatArray, per_kg: FloatArray, limits: FloatArray
) -> float | None:
    """Largest extra mass (kg) at the payload point that keeps every |tau| within its limit."""
    best = math.inf
    for t0, a, lim in zip(tau0, per_kg, limits, strict=True):
        if not math.isfinite(lim):
            continue
        if abs(t0) > lim:
            return 0.0
        if a > 1e-12:
            best = min(best, (lim - t0) / a)
        elif a < -1e-12:
            best = min(best, (lim + t0) / -a)
    return None if not math.isfinite(best) else max(0.0, best)


def effective_mass_report(
    model: RobotModel,
    *,
    joint_positions: Sequence[float] | None,
    direction: Sequence[float],
    tool_link: str | None = None,
    point_offset_mm: Sequence[float] = (0.0, 0.0, 0.0),
    payload_kg: float = 0.0,
) -> dict[str, Any]:
    """The robot's effective mass at a point of the tool, moving along ``direction``.

    ``m_u = 1 / (u^T J M^-1 J^T u)`` with the linear Jacobian ``J`` of the point and the joint-space
    mass matrix ``M`` at the pose: the mass a person would feel if the robot hit them there with
    its joints free (brakes and controller stiffness are not counted). The mounted part is in the
    model's inertia; a payload adds a point mass at the point.
    """
    tool = tool_link or model.default_tool_link()
    model.link(tool)
    u = np.asarray(direction, dtype=np.float64)
    if u.shape != (3,) or not np.all(np.isfinite(u)) or float(np.linalg.norm(u)) <= 0.0:
        raise ValueError("direction must be three finite numbers, not all zero")
    u = u / float(np.linalg.norm(u))
    if payload_kg < 0.0 or not math.isfinite(payload_kg):
        raise ValueError("payload_kg must be finite and non-negative")
    q = to_internal(model, joint_positions)
    tree = _payload_tree(model, tool, point_offset_mm)
    tree.check_dynamics_ready()
    off = tuple(float(v) / MM_PER_M for v in point_offset_mm)
    _, jlin, _ = tree.point_jacobian(q, tool, (off[0], off[1], off[2]))
    m = tree.mass_matrix(q, payload_kg=payload_kg)[0].numpy()
    j = jlin[0].numpy()
    ju = j.T @ u
    if float(np.linalg.norm(ju)) <= 1e-9:
        raise ValueError(
            "the tool cannot move along this direction at this pose (the arm is singular "
            "there), so it has no effective mass along it"
        )
    inv_mass = float(ju @ np.linalg.solve(m, ju))
    return {
        "robot": model.name,
        "model_sha256": model.model_sha256,
        "tool_link": tool,
        "joint_positions": to_display(model, q),
        "joint_units": joint_units(model),
        "direction": [float(v) for v in u],
        "point_offset_mm": [float(v) for v in point_offset_mm],
        "payload_kg": float(payload_kg),
        "effective_mass_kg": 1.0 / inv_mass,
        "mounted_parts": [p.link for p in model.mounted_parts],
    }


def pose_report(
    model: RobotModel,
    *,
    joint_positions: Sequence[float] | None = None,
    tool_link: str | None = None,
    payload_kg: float = 0.0,
    payload_offset_mm: Sequence[float] = (0.0, 0.0, 0.0),
) -> dict[str, Any]:
    """Where the tool is, how well-conditioned the arm is, and the torques that hold it there."""
    tool = tool_link or model.default_tool_link()
    model.link(tool)
    if payload_kg < 0.0 or not math.isfinite(payload_kg):
        raise ValueError("payload_kg must be finite and non-negative")
    q = to_internal(model, joint_positions)
    tree = _payload_tree(model, tool, payload_offset_mm)
    rot, pos = tree.link_poses(q, (tool,))
    point, jlin, _ = tree.point_jacobian(q, tool)
    j_mm = jlin[0].numpy() * MM_PER_M
    sv = np.linalg.svd(j_mm, compute_uv=False) if model.dof else np.zeros(0)
    doc: dict[str, Any] = {
        "schema": POSE_SCHEMA,
        "robot": model.name,
        "model_sha256": model.model_sha256,
        "tool_link": tool,
        "joint_units": joint_units(model),
        "joint_positions": to_display(model, q),
        "limits": limit_report(model, q),
        "tool_position_mm": [float(v) for v in pos[0, 0].numpy() * MM_PER_M],
        "tool_rpy_deg": [math.degrees(v) for v in matrix_to_rpy(rot[0, 0].numpy())],
        "position_jacobian_singular_values_mm_per_unit": [float(v) for v in sv],
        "position_rank": int(
            np.sum(sv > 1e-6 * max(1.0, float(sv.max()) if sv.size else 1.0))
        ),
        "drawing": robot_drawing(model, tree, q),
        "payload_kg": float(payload_kg),
        "payload_offset_mm": [float(v) for v in payload_offset_mm],
        "self_collision": SelfCollision(model, tree).report(q[None, :]),
    }
    try:
        tree.check_dynamics_ready()
    except DynamicsUnavailableError as exc:
        doc["dynamics"] = {"available": False, "reason": str(exc)}
    else:
        tau = tree.gravity_torques(q, payload_kg=payload_kg)[0].numpy()
        tau0 = tree.gravity_torques(q, payload_kg=0.0)[0].numpy()
        per_kg = tree.gravity_torques(q, payload_kg=1.0)[0].numpy() - tau0
        limits = np.array(
            [
                math.inf if j.effort_limit is None else j.effort_limit
                for j in model.moving_joints
            ]
        )
        util = [
            None if not math.isfinite(lim) else float(abs(t) / lim)
            for t, lim in zip(tau, limits, strict=True)
        ]
        known = [u for u in util if u is not None]
        # To start a joint from rest the motor also has to break its dry friction loose.
        rub = tree.friction.numpy()
        starting = np.where(tau < 0.0, tau - rub, tau + rub)
        start_util = [
            float(abs(t) / lim)
            for t, lim in zip(starting, limits, strict=True)
            if math.isfinite(lim)
        ]
        doc["dynamics"] = {
            "available": True,
            "holding_torques": [float(v) for v in tau],
            "torque_units": [
                "N" if j.kind == "prismatic" else "N m" for j in model.moving_joints
            ],
            "effort_limits": [
                None if not math.isfinite(v) else float(v) for v in limits
            ],
            "utilisation": util,
            "worst_utilisation": max(known) if known else None,
            "within_effort_limits": all(u <= 1.0 for u in known) if known else None,
            "max_static_payload_kg": _max_static_payload(tau0, per_kg, limits),
            "joint_friction": [float(v) for v in rub],
            "starting_torques": [float(v) for v in starting],
            "can_start_moving": all(u <= 1.0 for u in start_util)
            if start_util
            else None,
            "max_moving_payload_kg": _max_static_payload(
                tau0, per_kg, np.maximum(limits - rub, 0.0)
            ),
            "scope": (
                "Static holding torques against gravity at this pose (no motion, no contact). "
                "The maximum payload is the point mass at the payload offset that keeps every "
                "joint within its effort limit while standing still. Holding torques leave the "
                "joints' dry friction out, which only helps to hold; the starting torques and the "
                "largest payload the arm can start to lift from rest add it."
            ),
        }
    doc["receipt_sha256"] = _sha(doc)
    return doc


# ----------------------------------------------------------------------------------------------
# Mounting a FormaMech part on a link
# ----------------------------------------------------------------------------------------------


def mount_part(
    model: RobotModel,
    *,
    nodes_mm: FloatArray,
    tets: NDArray[np.int64],
    density_kg_m3: float,
    parent_link: str | None = None,
    offset_mm: Sequence[float] = (0.0, 0.0, 0.0),
    rpy_deg: Sequence[float] = (0.0, 0.0, 0.0),
    mesh_sha256: str = "",
    workspace_dir: str = "",
    compliance: PartCompliance | None = None,
) -> tuple[RobotModel, dict[str, Any]]:
    """Fix a meshed part to ``parent_link`` (default: the tool link) and add its mass properties.

    The part's mesh coordinates are taken as given (mm) and placed with ``offset_mm`` and
    ``rpy_deg`` in the parent link frame. A part mounted earlier is replaced. ``compliance``
    records the part's elastic mount for exports; the dynamics here keep the part rigid.
    """
    parent = parent_link or model.default_tool_link()
    model.link(parent)
    if parent == PART_LINK_NAME:
        raise ValueError("mount the part on a robot link, not on the part itself")
    nodes_m = np.asarray(nodes_mm, dtype=np.float64) / MM_PER_M
    volume_m3, mass, com, inertia = tetra_mesh_mass_properties(
        nodes_m, tets, density_kg_m3
    )
    origin = Transform.from_arrays(
        rpy_to_matrix([math.radians(float(v)) for v in rpy_deg]),
        np.asarray(offset_mm, dtype=np.float64).reshape(3) / MM_PER_M,
    )
    lo, hi = nodes_m.min(axis=0), nodes_m.max(axis=0)
    box = LinkGeometry(
        "box",
        Transform.from_arrays(np.eye(3), 0.5 * (lo + hi)),
        tuple(float(v) for v in (hi - lo)),
    )
    inertial = Inertial(
        mass,
        (float(com[0]), float(com[1]), float(com[2])),
        _mat3(inertia, "part inertia"),
        "part",
    )
    record = MountedPart(
        link=PART_LINK_NAME,
        parent_link=parent,
        mesh_sha256=mesh_sha256,
        density_kg_m3=float(density_kg_m3),
        volume_mm3=volume_m3 * 1.0e9,
        mass_kg=mass,
        workspace_dir=workspace_dir,
        compliance=compliance,
    )
    # The part is a real solid, so the capsules that hold its surface are collision shapes: a
    # part carried by a humanoid's hand is kept off its torso like the hand itself.
    surface = boundary_triangles(nodes_m, tets)
    collision = mesh_capsules(
        LinkGeometry("mesh", Transform(), (1.0, 1.0, 1.0)), surface
    )
    new = model.with_link(
        Link(PART_LINK_NAME, inertial, (box,), collision),
        Joint(f"{PART_LINK_NAME}_mount", "fixed", parent, PART_LINK_NAME, origin),
        part=record,
    )
    doc: dict[str, Any] = {
        "schema": MOUNT_SCHEMA,
        **record.document(),
        "com_in_part_mm": [float(v) * MM_PER_M for v in com],
        "inertia_about_com_kg_mm2": [
            [float(v) * 1.0e6 for v in row] for row in inertia
        ],
        "offset_mm": [float(v) for v in offset_mm],
        "rpy_deg": [float(v) for v in rpy_deg],
        "bounding_box_mm": [float(v) * MM_PER_M for v in (hi - lo)],
        "robot_total_mass_kg": new.total_mass_kg,
        "scope": (
            "Rigid mass properties of the meshed part at a uniform density. The part is treated "
            "as rigid on the robot; its compliance is not part of the robot dynamics."
            + (
                " Its elastic mount (FEM interface stiffness as six springs at the elastic "
                "centre) is recorded for the URDF, MJCF and USD exports."
                if compliance is not None
                else ""
            )
        ),
    }
    doc["receipt_sha256"] = _sha(doc)
    return new, doc


MOUNT_LINK_NAME: Final = "mount"


def part_only_model(name: str) -> RobotModel:
    """A fixed, massless mount link to hang a part on, for exporting the part on its own."""
    return RobotModel(name, MOUNT_LINK_NAME, (Link(MOUNT_LINK_NAME),), ())


def part_compliance_from_stiffness(
    stiffness_doc: Mapping[str, Any], *, stiffness_sha256: str
) -> PartCompliance:
    """Convert an interface-stiffness document (mm, N) into the SI spring record of a mount."""
    model = stiffness_doc["spring_model"]
    center = np.asarray(stiffness_doc["elastic_center_mm"], dtype=np.float64) / MM_PER_M
    return PartCompliance(
        elastic_center_m=(float(center[0]), float(center[1]), float(center[2])),
        translation_axes=_mat3(model["translation_axes"], "translation_axes"),
        translation_stiffness_n_per_m=_vec3_tuple(
            [float(v) * MM_PER_M for v in model["translation_stiffness_n_per_mm"]]
        ),
        rotation_axes=_mat3(model["rotation_axes"], "rotation_axes"),
        rotation_stiffness_nm_per_rad=_vec3_tuple(
            [float(v) / MM_PER_M for v in model["rotation_stiffness_n_mm_per_rad"]]
        ),
        spring_model_error_rel=float(model["relative_error"]),
        stiffness_sha256=stiffness_sha256,
    )


def _vec3_tuple(values: Sequence[float]) -> tuple[float, float, float]:
    if len(values) != 3:
        raise ValueError("expected three values")
    return (float(values[0]), float(values[1]), float(values[2]))


# ----------------------------------------------------------------------------------------------
# Reaching a target with closed-loop inverse kinematics
# ----------------------------------------------------------------------------------------------


def _chain_points(
    model: RobotModel, tool: str, per_segment: int
) -> list[tuple[str, int, float]]:
    """Points along the base-to-tool chain: (link of the segment end, segment index, fraction)."""
    chain = model.chain_to(tool)
    pts: list[tuple[str, int, float]] = [(chain[0], -1, 1.0)]
    for i in range(1, len(chain)):
        for s in range(1, per_segment + 1):
            pts.append((chain[i], i, s / (per_segment + 1)))
        pts.append((chain[i], i, 1.0))
    return pts


def make_robot_shape_model(
    model: RobotModel,
    tree: KinematicTree,
    tool: str,
    *,
    points_per_segment: int = 3,
) -> tuple[Any, list[int]]:
    """Shape model for :class:`OperatorClikController`: chain points in mm and their Jacobians.

    Points between two link origins lie on the link that carries both, so their Jacobian is the
    same linear interpolation of the end Jacobians, which is exact.
    """
    chain = model.chain_to(tool)
    zero = (0.0, 0.0, 0.0)
    plan = _chain_points(model, tool, points_per_segment)
    origin_index = [i for i, (_, _, f) in enumerate(plan) if f == 1.0]

    def evaluate(q_act: FloatArray) -> tuple[FloatArray, FloatArray]:
        pos, jac = tree.points_jacobian(
            np.asarray(q_act, dtype=np.float64), tuple((n, zero) for n in chain)
        )
        p = pos[0].numpy() * MM_PER_M
        j = jac[0].numpy() * MM_PER_M
        out_p = np.zeros((len(plan), 3))
        out_j = np.zeros((len(plan), 3, model.dof))
        for idx, (_, seg, frac) in enumerate(plan):
            if seg < 0:
                out_p[idx], out_j[idx] = p[0], j[0]
            else:
                out_p[idx] = (1 - frac) * p[seg - 1] + frac * p[seg]
                out_j[idx] = (1 - frac) * j[seg - 1] + frac * j[seg]
        return out_p, out_j

    return evaluate, origin_index


def reach_target(
    model: RobotModel,
    *,
    target_mm: Sequence[float] | None = None,
    reach_joint_positions: Sequence[float] | None = None,
    start_joint_positions: Sequence[float] | None = None,
    tool_link: str | None = None,
    iterations: int = 40,
    tolerance_mm: float = 1.0,
    obstacle_center_mm: Sequence[float] | None = None,
    obstacle_radius_mm: float = 50.0,
    safety_filter: bool = True,
    safety_margin_mm: float = 5.0,
    max_clearance_loss_per_step: float = 0.5,
    max_step_deg: float = 8.0,
) -> dict[str, Any]:
    """Steer the tool to ``target_mm`` with damped least-squares CLIK inside the joint limits.

    With no target, aims at the tool position of ``reach_joint_positions`` (a pose the robot can
    reach). An optional sphere obstacle is kept clear of the whole chain by the nullspace and, with
    ``safety_filter``, by the adaptive conformal barrier filter used for the tendon arm.
    """
    from piginot.robotics.adaptive_cbf import (
        AdaptiveConformalBarrierSpec,
        AdaptiveConformalCbfFilter,
    )
    from piginot.robotics.clik_3d import (
        OperatorClikConfig,
        OperatorClikController,
        SphereObstacle3D,
    )

    if model.dof == 0:
        raise ValueError("the robot has no moving joints")
    if target_mm is not None and reach_joint_positions is not None:
        raise ValueError("give target_mm or reach_joint_positions, not both")
    if not 0.0 < max_clearance_loss_per_step <= 1.0:
        raise ValueError("max_clearance_loss_per_step must be in (0, 1]")
    tool = tool_link or model.default_tool_link()
    tree = KinematicTree(model)
    shape, origin_index = make_robot_shape_model(model, tree, tool)
    lo, hi = control_limits(model)
    q = np.clip(to_internal(model, start_joint_positions), lo, hi)
    if target_mm is not None:
        target = np.asarray(target_mm, dtype=np.float64).reshape(3)
        target_source = "position"
    else:
        if reach_joint_positions is None:
            # A pose the arm can certainly reach: each joint a little way from home.
            home = model.home_configuration()
            q_reach = np.clip(home + np.minimum(0.25 * (hi - lo), 0.6), lo, hi)
        else:
            q_reach = np.clip(to_internal(model, reach_joint_positions), lo, hi)
        target = shape(q_reach)[0][-1]
        target_source = "reachable_pose"

    pts0, jac0 = shape(q)
    col_norm = float(np.median(np.linalg.norm(jac0[-1], axis=0))) or 1.0
    obstacles: tuple[SphereObstacle3D, ...] = ()
    cbf: AdaptiveConformalCbfFilter | None = None
    if obstacle_center_mm is not None:
        c = [float(v) for v in obstacle_center_mm]
        obstacles = (
            SphereObstacle3D(
                name="obstacle",
                center_mm=(c[0], c[1], c[2]),
                radius_mm=float(obstacle_radius_mm),
                body_clearance_mm=float(safety_margin_mm),
            ),
        )
        if safety_filter:
            cbf = AdaptiveConformalCbfFilter(
                (
                    AdaptiveConformalBarrierSpec(
                        name="obstacle",
                        safety_limit=0.0,
                        base_margin=float(safety_margin_mm),
                    ),
                ),
                u_min=lo,
                u_max=hi,
                safe_hold_action=q,
                dt_s=float(max_clearance_loss_per_step) / 5.0,
            )
    ctrl = OperatorClikController(
        shape,
        u_min=lo,
        u_max=hi,
        config=OperatorClikConfig(
            gain_kp=0.6,
            damping_lambda=0.05 * col_norm,
            nullspace_gain=0.5,
            obstacle_influence_mm=max(30.0, 0.5 * float(obstacle_radius_mm)),
            obstacle_weight=0.5 / col_norm,
            max_step_norm=math.radians(float(max_step_deg)) * math.sqrt(model.dof),
        ),
    )
    clearance0 = (
        float(min(o.min_clearance_mm(pts0) for o in obstacles)) if obstacles else None
    )
    joints = [to_display(model, q)]
    tips = [[float(v) for v in pts0[-1]]]
    errors = [float(np.linalg.norm(target - pts0[-1]))]
    clearance: list[float | None] = [clearance0]
    states = ["initial"]
    step_ms: list[float] = []
    final = pts0
    for _ in range(int(iterations)):
        if cbf is not None:
            cbf.safe_hold = q.copy()
        out = ctrl.step(q, target, obstacles=obstacles, adaptive_cbf=cbf)
        q = np.asarray(out.q_next, dtype=np.float64)
        final = np.asarray(out.shape_points_mm)
        joints.append(to_display(model, q))
        tips.append([float(v) for v in out.tip_pos_mm])
        errors.append(float(out.tip_error_mm))
        clearance.append(
            float(out.min_obstacle_clearance_mm)
            if math.isfinite(out.min_obstacle_clearance_mm)
            else None
        )
        states.append(str(out.cbf_state.value))
        step_ms.append(float(out.step_time_ms))
        if errors[-1] <= float(tolerance_mm) * 0.25:
            break
    doc: dict[str, Any] = {
        "schema": REACH_SCHEMA,
        "robot": model.name,
        "model_sha256": model.model_sha256,
        "tool_link": tool,
        "joint_names": [j.name for j in model.moving_joints],
        "joint_units": joint_units(model),
        "target_mm": [float(v) for v in target],
        "target_source": target_source,
        "tip_error_mm": errors,
        "tip_mm": tips,
        "joint_positions": joints,
        "min_obstacle_clearance_mm": clearance,
        "safety_state": states,
        "initial_drawing": robot_drawing(model, tree, to_internal(model, joints[0])),
        "final_drawing": robot_drawing(model, tree, q),
        "chain_initial_mm": pts0[origin_index].tolist(),
        "chain_final_mm": final[origin_index].tolist(),
        "obstacle": (
            None
            if not obstacles
            else {
                "center_mm": list(obstacles[0].center_mm),
                "radius_mm": obstacles[0].radius_mm,
                "body_clearance_mm": obstacles[0].body_clearance_mm,
            }
        ),
        "safety_filter_active": cbf is not None,
        "tolerance_mm": float(tolerance_mm),
        "reached": errors[-1] <= float(tolerance_mm),
        "collided": bool(obstacles)
        and any(c is not None and c < 0.0 for c in clearance),
        # CLIK does not steer around the robot's own links; this says whether the path hits one.
        "self_collision": SelfCollision(
            model, tree, start=to_internal(model, joints[0])
        ).report(np.array([to_internal(model, jp) for jp in joints])),
        "at_joint_limit": [
            bool(abs(v - lo[k]) < 1e-9 or abs(v - hi[k]) < 1e-9)
            for k, v in enumerate(q)
        ],
        "mean_step_ms": float(sum(step_ms) / len(step_ms)) if step_ms else 0.0,
        "scope": (
            "Kinematic: the joints are moved as commanded, without dynamics or joint speed "
            "limits. Obstacle clearance is checked on the line through the link origins, not "
            "on the link shapes. Self-collision is checked between capsules that hold the "
            "links' collision shapes, and reported, not avoided."
        ),
    }
    doc["receipt_sha256"] = _sha(doc)
    return doc


# ----------------------------------------------------------------------------------------------
# Joint-space MPC behind the rollout safety filter
# ----------------------------------------------------------------------------------------------


# The filter's fallback hold, as shares of the mass matrix per step: of a joint's distance to the
# hold point, and of its speed, that one step's torque takes away. Together they settle a joint in
# a few steps without overshoot, and stay well inside the stable range of a torque that is held
# over the step (damping below 2, stiffness below 4 - 2 x damping).
_HOLD_STIFFNESS_SHARE: Final = 0.4
_HOLD_DAMPING_SHARE: Final = 0.9


def hold_torque(
    tree: KinematicTree,
    q: FloatArray,
    qd: FloatArray,
    hold_q: FloatArray,
    dt_s: float,
    *,
    limits: FloatArray,
    lightest_kg: float,
    expected_kg: float,
) -> FloatArray:
    """The torque ``(B, n)`` that holds the joints at ``hold_q`` from states ``(B, n)``.

    Gravity compensation for ``expected_kg`` at the tool plus a PD whose gains are shares of the
    mass matrix with ``lightest_kg``, inside ``limits``.
    """
    qt = torch.as_tensor(q, dtype=torch.float64)
    inertia = tree.mass_matrix(qt, payload_kg=lightest_kg).numpy()
    accel = (
        _HOLD_STIFFNESS_SHARE / dt_s**2 * (hold_q - q) - _HOLD_DAMPING_SHARE / dt_s * qd
    )
    gravity = tree.gravity_torques(qt, payload_kg=expected_kg).numpy()
    pull = np.einsum("bij,bj->bi", inertia, accel)
    return np.asarray(np.clip(gravity + pull, -limits, limits), dtype=np.float64)


class JointServo:
    """The position controller inside a robot: it follows the joint positions it is sent.

    It knows the robot and the payload it expects, so it feeds forward the torque that the sent
    motion needs, and corrects the rest with the gains of :func:`hold_torque`. What it does not
    know, the difference to the real payload and the joints' friction, shows as lag and sag.

    It can drive many robots at once, each with its own state ``(B, n)``, that are sent the same
    positions. ``stiffness`` then makes each robot's servo stiffer or softer than those gains.
    """

    def __init__(
        self,
        tree: KinematicTree,
        q: FloatArray,
        dt_s: float,
        *,
        limits: FloatArray,
        lightest_kg: float,
        expected_kg: float,
        stiffness: FloatArray | float = 1.0,
    ) -> None:
        self.tree, self.dt_s, self.limits = tree, dt_s, limits
        self.stiffness = stiffness
        self.lightest_kg, self.expected_kg = lightest_kg, expected_kg
        self.sent = np.array(q)
        self.speed = np.zeros_like(self.sent)
        self.taken_up = np.zeros_like(self.sent)

    def holds(self, q: FloatArray, payload_kg: float) -> None:
        """The robot has stood still in ``q``, and the servo makes up for the weight it did not know."""
        qt = torch.as_tensor(q[None, :], dtype=torch.float64)
        real, known = (
            self.tree.gravity_torques(qt, payload_kg=kg)[0].numpy()
            for kg in (payload_kg, self.expected_kg)
        )
        self.taken_up = real - known

    def torque(self, target: FloatArray, q: FloatArray, qd: FloatArray) -> FloatArray:
        """The torque for this tick, shaped like ``q``; ``target`` is where the joints should be
        after it."""
        speed = (target - self.sent) / self.dt_s
        gain = 1.0 / self.dt_s
        wanted = (speed - self.speed) * gain
        qt = torch.as_tensor(np.atleast_2d(q), dtype=torch.float64)
        qdt = torch.as_tensor(np.atleast_2d(qd), dtype=torch.float64)
        off = (_HOLD_STIFFNESS_SHARE * self.stiffness) * gain**2 * (
            self.sent - qt.numpy()
        ) + (_HOLD_DAMPING_SHARE * np.sqrt(self.stiffness)) * gain * (
            self.speed - qdt.numpy()
        )
        known = self.tree.mass_matrix(qt, payload_kg=self.expected_kg).numpy()
        light = (
            known
            if self.lightest_kg == self.expected_kg
            else self.tree.mass_matrix(qt, payload_kg=self.lightest_kg).numpy()
        )
        bias = self.tree.bias_forces(qt, qdt, payload_kg=self.expected_kg).numpy()
        damping = self.tree.damping.numpy() * speed
        self.sent, self.speed = np.array(target), speed
        pull = (light @ off[:, :, None])[..., 0]
        tau = self.taken_up + bias + damping + known @ wanted + pull
        return np.asarray(
            np.clip(tau, -self.limits, self.limits), dtype=np.float64
        ).reshape(np.shape(q))


def _steady_move(
    q0: FloatArray, q_ref: FloatArray, speed: FloatArray, accel: FloatArray, t_s: float
) -> tuple[FloatArray, float]:
    """Joint positions and speeds after ``t_s`` of a move, and how long the whole move takes.

    All joints start and end together: constant acceleration, constant speed and constant
    deceleration along the straight line in joint space, as fast as ``speed`` and ``accel`` allow.
    """
    way = q_ref - q0
    far = np.abs(way)
    if not np.any(far > 0.0):
        return np.concatenate([q_ref, np.zeros_like(q_ref)]), 0.0
    with np.errstate(divide="ignore"):
        v = float(np.min(np.where(far > 0.0, speed / far, math.inf)))
        a = float(np.min(np.where(far > 0.0, accel / far, math.inf)))
    v = min(v, math.sqrt(a))
    ramp = v / a
    end = 1.0 / v + ramp
    if t_s >= end:
        share, rate = 1.0, 0.0
    elif t_s < ramp:
        share, rate = 0.5 * a * t_s**2, a * t_s
    elif t_s < end - ramp:
        share, rate = v * (t_s - 0.5 * ramp), v
    else:
        share, rate = 1.0 - 0.5 * a * (end - t_s) ** 2, a * (end - t_s)
    return np.concatenate([q0 + share * way, rate * way]), end


def _carried_parts(
    model: RobotModel,
    parts: Sequence[PartHealthModel],
    tool: str,
    payloads_kg: Sequence[float],
) -> dict[float, PartHealthModel]:
    """The mounted part's stress model for each payload of the runs.

    A payload hangs on the part, on the faces its brief loads, only when the part is the tool;
    otherwise the part carries nothing but itself.
    """
    if not parts:
        return {}
    if not any(p.link == PART_LINK_NAME for p in model.mounted_parts):
        raise ValueError(
            "the part check needs a part on the robot: mount the meshed part with "
            "robotics.mount_part_on_robot first"
        )
    found: dict[float, PartHealthModel] = {}
    for kg in payloads_kg:
        carried = kg if tool == PART_LINK_NAME else 0.0
        match = next(
            (
                p
                for p in parts
                if math.isclose(1000.0 * p.basis.payload_t, carried, abs_tol=1.0e-9)
            ),
            None,
        )
        if match is None:
            raise ValueError(
                f"the part's stress model is missing for a carried mass of {carried:g} kg"
            )
        found[kg] = match
    return found


def _part_report(
    model: RobotModel,
    tree: KinematicTree,
    part: PartHealthModel,
    rides: PartStressGate,
    run: Mapping[str, Any],
    held: bool,
    q0: FloatArray,
    q_ref: FloatArray,
    times: Mapping[str, Any],
) -> dict[str, Any]:
    """The part-health report of an arm run: the run there and back is one cycle of its life."""
    from piginot.fem.inertial_loads_3d import load_coefficients, von_mises
    from piginot.robotics.part_health import part_health_report

    loop = run["closed_loop"]
    still = np.zeros((2, model.dof))
    omega, alpha, force = tree.link_motion(
        np.stack([q0, q_ref]), still, still, PART_LINK_NAME
    )
    at_rest = part.basis.stress_at(
        load_coefficients(omega.numpy(), alpha.numpy(), force.numpy())
    )[:, part.evaluated]
    share = von_mises(at_rest).max(axis=1) / part.spec.stress_limit_mpa
    eased = loop.get("guard_status_share", {}).get(STATUS_PART, 0.0)
    carried = run["guard"]["part"] if held else None
    remarks = []
    if carried is not None:
        keeps = carried["held_mpa"] / carried["limit_mpa"]
        for where, at in zip(("start", "target"), share, strict=True):
            if at > keeps:
                remarks.append(
                    f"Standing still at the {where} the part is at {100 * at:.0f}% of its limit, "
                    f"and the filter keeps it below {100 * keeps:.0f}%: "
                    + (
                        "it lets the robot move only where the stress does not grow."
                        if where == "start"
                        else "it stops the robot short of that pose."
                    )
                )
        joints_s, part_s = run["move_time_s"], times["move_time_for_part_s"]
        if part_s is None:
            remarks.append(
                "Somewhere on the straight way the part is over the stress the filter keeps even "
                "when it stands still, so the robot cannot get there this way at any pace."
            )
        elif part_s > 1.02 * joints_s:
            remarks.append(
                f"The part sets the pace: the move takes {part_s:.2f} s so that the part survives "
                f"it, and {joints_s:.2f} s if only the joints counted. The controller in this "
                "run planned it that way. One that does not know the part is held back by the "
                "filter instead, brakes too late and can go past its target."
            )
    return part_health_report(
        part,
        rides.coefficients(),
        rides.times_s,
        dt_s=float(run["dt_s"]),
        steps_completed=int(loop["arrived"]),
        counted="cycle",
        gate={
            "kind": "filter" if held else "none",
            "peak_utilisation": round(rides.peak_utilisation, 6),
            "unfiltered_peak_utilisation": None
            if "unfiltered" not in run
            else round(run["unfiltered"]["part_peak_utilisation"], 6),
            "held_mpa": None if carried is None else round(carried["held_mpa"], 6),
            "eased_share": round(eased, 6),
            **times,
            "nodes_watched": int(part.evaluated.sum())
            if carried is None
            else len(carried["nodes_mm"]),
            "steps_observed": len(rides.history),
        },
        other_runs={
            f"with a payload of {check['payload_kg']:g} kg": round(
                check["part_peak_utilisation"], 6
            )
            for check in run.get("payload_checks", ())
        },
        standing={
            "at the start": round(float(share[0]), 6),
            "at the target": round(float(share[1]), 6),
        },
        remarks=remarks,
    )


def track_with_mpc(
    model: RobotModel,
    *,
    target_joint_positions: Sequence[float],
    start_joint_positions: Sequence[float] | None = None,
    tool_link: str | None = None,
    payload_range_kg: tuple[float, float] = (0.0, 2.0),
    true_payload_kg: float | None = None,
    assumed_payload_kg: float | None = None,
    payload_offset_mm: Sequence[float] = (0.0, 0.0, 0.0),
    floor_z_mm: float | None = None,
    keep_out_center_mm: Sequence[float] | None = None,
    keep_out_radius_mm: float = 100.0,
    self_collision: bool = True,
    safety_filter: bool = True,
    filter_type: Literal["rollout", "fast"] = "rollout",
    safety_margin_mm: float = 5.0,
    steps: int | None = None,
    dt_s: float = 0.01,
    horizon: int = 12,
    filter_horizon: int = 25,
    effort_limits: Sequence[float] | None = None,
    velocity_limits: Sequence[float] | None = None,
    acceleration_limits: Sequence[float] | None = None,
    filter_band: float = 0.15,
    friction_compensation: bool = True,
    friction_range: tuple[float, float] = (0.7, 1.3),
    mujoco_check: bool = False,
    part_health: Sequence[PartHealthModel] = (),
    hold_part: bool = True,
    part_margin: float = PART_MARGIN_SHARE,
) -> dict[str, Any]:
    """Drive the robot to target joint positions with torque MPC, optionally behind the filter.

    The plant is the robot's rigid-body dynamics with the *true* payload at the tool. The MPC
    plans with the *assumed* payload (default: the middle of the range), adds gravity
    compensation for it, and linearises the dynamics by finite differences. With
    ``safety_filter`` on, each torque command passes the rollout safety filter, which rolls the
    robot forward under every payload in the range (low, middle, high) with a braking backup
    policy and keeps the monitored points above ``floor_z_mm`` and outside the keep-out sphere.
    With ``self_collision`` it also keeps the capsules around the robot's links apart (see
    :class:`~piginot.robotics.collision.SelfCollision`); they already hold the link shapes, so
    they only have to stay apart, without the safety margin.

    The joints' dry friction (from the robot file, or fitted from a log of its drives) acts in the
    plant. The MPC plans without it; with ``friction_compensation`` the torque that overcomes it
    in the planned direction is added to the command. The filter does not trust the friction
    values: it rolls every payload out at both ends of ``friction_range``, as shares of them.

    ``filter_type`` chooses the filter. ``"rollout"`` is the one above: it knows torques and
    payloads, and takes many times a control period. ``"fast"`` is the filter the generated ROS 2
    node runs (:mod:`piginot.robotics.command_guard`), in the place it has on a robot: the MPC's
    next joint positions pass it and a joint servo follows what it lets through. It does not know
    the payload, so the run is repeated with the lightest and the heaviest one. The result then
    holds the ``guard`` file that was tested. ``velocity_limits`` and ``acceleration_limits``
    (deg/s, deg/s^2; mm/s, mm/s^2 for sliders) are for this filter only; they default to the
    robot file and to what the effort limits allow with the heaviest payload.

    ``part_health`` is the stress model of the part mounted on the robot
    (:func:`~piginot.robotics.part_health.build_part_health_models`), for every payload the runs
    carry on it: the ends of the range and the true one when ``tool_link`` is the part, else for
    none. Its stress is then followed through every run, and with ``hold_part`` the fast filter
    keeps it below its limit, less the share ``part_margin`` of it. The controller then plans the
    fastest straight move that the part survives (:mod:`piginot.robotics.part_paced_move`), and the
    run goes on until the robot is there, because such a move takes longer.

    With ``mujoco_check`` both runs are replayed in MuJoCo (see
    :mod:`piginot.robotics.mujoco_replay`) and the result says how far the paths drift apart.
    """
    from piginot.robotics.cbf import CbfFilterResult
    from piginot.robotics.mpc import CondensedQpMpcConfig, CondensedQpMpcController
    from piginot.robotics.part_health import PartStressGate
    from piginot.robotics.rollout_cbf import (
        RolloutBarrierSpec,
        RolloutCbfSafetyFilter,
        make_stepwise_rollout,
    )
    from piginot.robotics.tree_state import TreeStateEvaluator

    n = model.dof
    if n == 0:
        raise ValueError("the robot has no moving joints")
    if filter_type not in ("rollout", "fast"):
        raise ValueError("filter_type must be 'rollout' or 'fast'")
    if not 0.0 < filter_band <= 1.0:
        raise ValueError(
            "filter_band must be in (0, 1]: a share of each joint's effort limit"
        )
    low, high = (float(v) for v in payload_range_kg)
    if not 0.0 <= low <= high:
        raise ValueError("payload_range_kg must be [low, high] with 0 <= low <= high")
    rub_low, rub_high = (float(v) for v in friction_range)
    if not (0.0 <= rub_low <= 1.0 <= rub_high and math.isfinite(rub_high)):
        raise ValueError(
            "friction_range must be [low, high] shares of the robot's joint friction with "
            "0 <= low <= 1 <= high"
        )
    true_m = 0.5 * (low + high) if true_payload_kg is None else float(true_payload_kg)
    assumed = (
        0.5 * (low + high) if assumed_payload_kg is None else float(assumed_payload_kg)
    )
    tool = tool_link or model.default_tool_link()
    tree = _payload_tree(model, tool, payload_offset_mm)
    tree.check_dynamics_ready()
    if effort_limits is not None:
        lim: FloatArray = np.asarray(effort_limits, dtype=np.float64).reshape(-1)
        if lim.size != n or np.any(lim <= 0):
            raise ValueError(f"effort_limits needs {n} positive values")
    else:
        missing = [j.name for j in model.moving_joints if j.effort_limit is None]
        if missing:
            raise ValueError(
                "the robot file gives no effort limit for "
                + ", ".join(missing)
                + "; pass effort_limits (N m, or N for prismatic joints) so the controller "
                "knows how much torque each joint has"
            )
        lim = np.array(
            [float(j.effort_limit or 0.0) for j in model.moving_joints],
            dtype=np.float64,
        )
    lo, hi = control_limits(model)
    q0 = np.clip(to_internal(model, start_joint_positions), lo, hi)
    q_ref = np.clip(to_internal(model, target_joint_positions), lo, hi)
    checker = SelfCollision(model, tree, start=q0) if self_collision else None
    if checker is not None and checker.pair_count == 0:
        checker = None
    parts = _carried_parts(model, part_health, tool, (low, high, true_m))
    holds_part = bool(parts) and hold_part and safety_filter and filter_type == "fast"
    if (
        not holds_part
        and floor_z_mm is None
        and keep_out_center_mm is None
        and checker is None
        and safety_filter
    ):
        raise ValueError(
            "the safety filter needs something to keep the robot from: give floor_z_mm or "
            "keep_out_center_mm, let the fast filter hold the part (part_health), or turn "
            "safety_filter off (the robot has no collision shapes for a self-collision check)"
        )
    # Monitor the chain links whose origin can move; a link origin on the first joint axis
    # never moves, so a floor or sphere constraint on it could never be met or broken.
    chain = model.chain_to(tool)
    zero3 = (0.0, 0.0, 0.0)
    _, jac_a = tree.points_jacobian(q0, tuple((name, zero3) for name in chain))
    _, jac_b = tree.points_jacobian(q_ref, tuple((name, zero3) for name in chain))
    moves = (
        jac_a[0].abs().amax(dim=(1, 2)) + jac_b[0].abs().amax(dim=(1, 2))
    ).numpy() > 1e-9
    monitored = tuple(name for name, mv in zip(chain, moves, strict=True) if mv)
    if not monitored:
        raise ValueError("no link on the chain to the tool moves; nothing to keep safe")
    keep_c = (
        None
        if keep_out_center_mm is None
        else np.asarray(keep_out_center_mm, dtype=np.float64)
    )

    def step_t(
        x: torch.Tensor,
        u: torch.Tensor,
        m: torch.Tensor | float,
        friction_scale: torch.Tensor | float = 1.0,
    ) -> torch.Tensor:
        q_next, qd_next = semi_implicit_euler_step(
            tree,
            x[:, :n],
            x[:, n:],
            u,
            dt_s,
            payload_kg=m,
            friction_scale=friction_scale,
        )
        return torch.cat([q_next, qd_next], dim=1)

    def gravity_assumed(q: torch.Tensor) -> torch.Tensor:
        return tree.gravity_torques(q, payload_kg=assumed)

    def environment_clearance(q_rows: FloatArray) -> FloatArray:
        """Smallest floor and keep-out clearance (mm) of the monitored points per row."""
        _, pos = tree.link_poses(
            torch.as_tensor(q_rows, dtype=torch.float64), monitored
        )
        p = pos.numpy() * MM_PER_M  # (N, P, 3)
        margins = [np.full(p.shape[0], math.inf)]
        if floor_z_mm is not None:
            margins.append((p[..., 2] - float(floor_z_mm)).min(axis=1))
        if keep_c is not None:
            dist = np.linalg.norm(p - keep_c[None, None, :], axis=2)
            margins.append((dist - float(keep_out_radius_mm)).min(axis=1))
        return np.asarray(np.min(np.stack(margins), axis=0), dtype=np.float64)

    def margin_of(states: FloatArray) -> FloatArray:
        """Smallest clearance (mm) per row and time: ``(B, T)``."""
        b, t_len, _ = states.shape
        q_rows = np.ascontiguousarray(states.reshape(b * t_len, 2 * n)[:, :n])
        margin = environment_clearance(q_rows)
        if checker is not None:
            # The filter keeps every margin above the safety margin; the capsules already hold
            # the links, so they only need to stay apart.
            margin = np.minimum(
                margin, checker.clearance_mm(q_rows) + float(safety_margin_mm)
            )
        return np.asarray(margin.reshape(b, t_len), dtype=np.float64)

    # Backup: hold the joints at the hold point with a stiff PD, compensating gravity for the
    # middle of the payload range, which is what the filter knows. A pure brake is not enough:
    # with the payload uncertain, a braked arm keeps sinking. The gains are shares of the mass
    # matrix, not one number per joint, so joints that push on each other settle together. They
    # use the lightest payload, because the torque is held over the step: a heavier arm only
    # settles more softly, while gains made for a heavier arm would make a light wrist ring up.
    mid_payload = 0.5 * (low + high)
    m_eff = 1.0 / np.diag(
        np.linalg.inv(tree.mass_matrix(q0, payload_kg=low)[0].numpy())
    )
    hold = {"q": q0.copy()}

    def backup_torque(x: FloatArray) -> FloatArray:
        q_now, qd_now = np.atleast_2d(x)[:, :n], np.atleast_2d(x)[:, n:]
        return hold_torque(
            tree,
            q_now,
            qd_now,
            hold["q"],
            dt_s,
            limits=lim,
            lightest_kg=low,
            expected_kg=mid_payload,
        )

    def step_np(x: FloatArray, u: FloatArray, d: FloatArray) -> FloatArray:
        out = step_t(
            torch.tensor(x, dtype=torch.float64),
            torch.tensor(u, dtype=torch.float64),
            torch.tensor(d[:, 0], dtype=torch.float64),
            torch.tensor(d[:, 1], dtype=torch.float64),
        )
        return np.asarray(out.numpy())

    payload_samples = (low, 0.5 * (low + high), high)
    friction_samples = (
        tuple(dict.fromkeys((rub_low, rub_high))) if tree.has_friction else (0.0,)
    )

    filt = None
    guard_doc: dict[str, Any] | None = None
    if safety_filter and filter_type == "fast":
        guard_doc = guard_document(
            model,
            rate_hz=1.0 / dt_s,
            tool_link=tool,
            start=q0,
            floor_z_mm=floor_z_mm,
            keep_out_center_mm=None if keep_c is None else [float(v) for v in keep_c],
            keep_out_radius_mm=float(keep_out_radius_mm),
            clearance_mm=float(safety_margin_mm),
            self_collision=checker is not None,
            payload_kg=high,
            effort_limits=[float(v) for v in lim],
            velocity_limits=None
            if velocity_limits is None
            else speeds_to_internal(model, "velocity_limits", velocity_limits),
            acceleration_limits=None
            if acceleration_limits is None
            else speeds_to_internal(model, "acceleration_limits", acceleration_limits),
        )
        if holds_part:
            ends = (
                [parts[low]] if parts[low] is parts[high] else [parts[low], parts[high]]
            )
            guard_doc = with_part_limit(
                guard_doc, model, ends, margin_share=part_margin
            )
    elif safety_filter:
        filt = RolloutCbfSafetyFilter(
            u_min=-lim,
            u_max=lim,
            backup_action=np.zeros(n),
            rollout_fn=make_stepwise_rollout(step_np, backup_torque),
            failure_fn=margin_of,
            disturbance_samples=np.array(
                [[p, f] for f in friction_samples for p in payload_samples]
            ),
            spec=RolloutBarrierSpec(
                horizon=int(filter_horizon),
                num_candidates=10,
                safety_margin=float(safety_margin_mm),
            ),
            dt_s=dt_s,
            # Change the torque least by what it does to the motion: a newton metre is little for
            # the shoulder and throws a light wrist about.
            control_scale=np.sqrt(m_eff),
        )

    def stop_point(x: FloatArray) -> FloatArray:
        """Where the joints come to rest when they brake now, inside their limits."""
        stop: FloatArray = np.clip(x[:n] + 0.5 * x[n:] * lin["stop_s"], lo, hi)
        return stop

    longest_rollout = _LONGEST_ROLLOUT * int(filter_horizon)

    def braking_steps() -> int:
        return math.ceil(float(np.max(lin["stop_s"])) / dt_s) + _STOP_SETTLE_STEPS

    def filtered_command(
        safety: RolloutCbfSafetyFilter, x: FloatArray, u_cmd: FloatArray
    ) -> CbfFilterResult:
        """Pass one torque command through the filter, with the hold at ``hold["q"]``."""
        backup = backup_torque(x)[0]
        # Search between the requested torque and the brake, plus a band around them, rather
        # than the whole torque box: a candidate drawn anywhere in the box kicks joints the
        # requested motion does not use and makes the torque chatter.
        band = np.minimum(filter_band * lim, _FILTER_ACCEL_BAND * m_eff)
        safety.u_min = np.maximum(-lim, np.minimum(u_cmd, backup) - band)
        safety.u_max = np.minimum(lim, np.maximum(u_cmd, backup) + band)
        safety.backup = backup
        # A rollout that ends while the robot still moves fast says nothing about where it
        # stops, so it lasts at least as long as each joint needs to brake with its own torque.
        rollout_steps = max(int(filter_horizon), braking_steps())
        safety.spec = replace(safety.spec, horizon=min(rollout_steps, longest_rollout))
        return safety.filter_action(x, u_cmd)

    # Linear model about the current state, refreshed every control tick (LTV MPC). Around
    # gravity compensation the arm behaves like ``M(q) qdd = du - C qd - D qd``; with the
    # implicit-damping step that gives the blocks below. The nominal next state is the true
    # nonlinear step from the current state.
    lin: dict[str, FloatArray] = {}

    def relinearize(x: FloatArray) -> None:
        xt = torch.tensor(x[None, :])
        g_a = gravity_assumed(xt[:, :n])
        f0 = step_t(xt, g_a, assumed, 0.0)[0].numpy()
        m_mat = tree.mass_matrix(xt[:, :n], payload_kg=assumed)[0].numpy()
        damp = tree.damping.numpy()
        inv = np.linalg.inv(m_mat + dt_s * np.diag(damp))
        # Time each joint needs to stop with the torque that gravity leaves it, at the heaviest
        # payload the filter knows of.
        heavy = tree.mass_matrix(xt[:, :n], payload_kg=high)[0].numpy()
        spare = np.maximum(lim - np.abs(g_a[0].numpy()), 0.1 * lim)
        stop_s = np.abs(x[n:]) * np.diag(heavy) / spare
        a_vv = inv @ m_mat
        a = np.eye(2 * n)
        a[:n, n:] = dt_s * a_vv
        a[n:, n:] = a_vv
        b = np.vstack([dt_s * dt_s * inv, dt_s * inv])
        lin.update(
            x0=np.asarray(x, dtype=np.float64),
            f0=f0,
            a=a,
            b=b,
            g=g_a[0].numpy(),
            stop_s=stop_s,
        )

    def linearize(
        x: FloatArray, du: FloatArray, _dt: float
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        a, b = lin["a"], lin["b"]
        return lin["f0"] + a @ (np.asarray(x) - lin["x0"]) + b @ np.asarray(du), a, b

    q_w = tuple([400.0] * n + [4.0] * n)
    ctrl = CondensedQpMpcController(
        CondensedQpMpcConfig(
            state_dim=2 * n,
            control_dim=n,
            horizon=int(horizon),
            dt_s=dt_s,
            q_weights=q_w,
            r_weights=tuple(1.0e-3 / max(1.0, float(v)) for v in lim),
            max_qp_iters=60,
            # A plan that spares the part is of no use when the controller strays from it.
            direct=holds_part,
        ),
        linearize,
    )
    x_ref = np.concatenate([q_ref, np.zeros(n)])
    # A robot that is sent positions gets a move its joints can follow, not a step.
    top_speed, top_accel = (
        _PACE * np.array([float(j[key]) for j in guard_doc["joints"]])
        if guard_doc is not None
        else np.ones(n)
        for key in ("max_velocity", "max_acceleration")
    )

    def reference(k: int) -> FloatArray:
        """The planned states of the next ``horizon`` steps: ``(horizon, 2 n)``."""
        times = dt_s * np.arange(k + 1, k + 1 + int(horizon))
        return np.stack(
            [_steady_move(q0, q_ref, top_speed, top_accel, t)[0] for t in times]
        )

    move_s = (
        None
        if guard_doc is None
        else _steady_move(q0, q_ref, top_speed, top_accel, 0.0)[1]
    )
    # Not cut short while the filter eases the move for the part, unless a length was asked for.
    until_there = steps is None and holds_part
    if steps is None:
        steps = (
            _DEFAULT_STEPS
            if move_s is None
            else min(_LONGEST_RUN, math.ceil((move_s + _SETTLE_S) / dt_s))
        )
    lo_d, hi_d = to_display(model, lo), to_display(model, hi)

    there = np.array(
        [_THERE_M if j.kind == "prismatic" else _THERE_RAD for j in model.moving_joints]
    )
    moving_state = TreeStateEvaluator(tree) if parts else None

    def part_move() -> PartPacedMove:
        """The fastest straight move that keeps the carried part below what the filter keeps."""
        config = GuardConfig.from_document(guard_doc or {})
        assert config.part is not None
        return PartPacedMove(
            q0,
            q_ref,
            top_speed,
            top_accel,
            PartStress(config, config.part, RobotGeometry(config)),
            config.part.held,
            swing_s=1.0
            / min(float(p.basis.load_frequencies_hz.min()) for p in parts.values()),
        )

    def servo_is_there(servo: JointServo) -> bool:
        return bool(
            np.all(np.abs(servo.sent - q_ref) <= 0.2 * there)
            and np.all(np.abs(servo.speed) <= 0.2 * there)
        )

    def servo_moves(servo: JointServo) -> bool:
        return bool(np.any(np.abs(servo.speed) > 0.01 * there))

    def run(
        filtered: bool, plant_kg: float = true_m
    ) -> tuple[dict[str, Any], PartStressGate | None]:
        guard = (
            CommandGuard(GuardConfig.from_document(guard_doc))
            if filtered and guard_doc is not None
            else None
        )
        servo = (
            None
            if guard_doc is None
            else JointServo(
                tree, q0, dt_s, limits=lim, lightest_kg=low, expected_kg=mid_payload
            )
        )
        guard_states: Counter[str] = Counter()
        rides = (
            PartStressGate(model=parts[plant_kg], tree=tree, link=PART_LINK_NAME)
            if parts
            else None
        )
        part_share: list[float] = []
        still_for = 0
        paced = part_move() if guard is not None and guard.part is not None else None
        following = np.zeros(n)
        ctrl.reset()
        x = np.concatenate([q0, np.zeros(n)])
        if rides is not None and moving_state is not None:
            # The part hangs still before the robot starts, so the start is a jolt for it too.
            rides.observe(0.0, moving_state(q0, x[n:]), x[n:])
            if servo is not None:
                servo.holds(q0, plant_kg)
        traj_q: list[list[float]] = []
        traj_u: list[list[float]] = []
        traj_un: list[list[float]] = []
        tool_path: list[list[float]] = []
        modified: list[bool] = []
        margin: list[float | None] = []
        state: list[str] = []
        solve_ms: list[float] = []
        filter_ms: list[float] = []
        max_speed = np.zeros(n)
        friction_loss = np.zeros(n)
        covers_braking = True
        compensator = (
            FrictionCompensator(tree.friction.numpy())
            if tree.has_friction and friction_compensation
            else None
        )
        longest = steps
        if until_there and paced is not None:
            enough = 1.5 * (paced.duration_s or 0.0) + _SETTLE_S
            longest = max(_LONGEST_EASED_RUN, steps, math.ceil(enough / dt_s))
        for k in range(longest):
            if servo is not None:
                still_for = 0 if servo_moves(servo) else still_for + 1
                if k >= steps and (
                    servo_is_there(servo) or still_for * dt_s >= _STALLED_S
                ):
                    break
            # A robot that is sent positions is planned from the last position sent: planning
            # from where the servo has got to would count its lag twice.
            x_plan = x if servo is None else np.concatenate([servo.sent, servo.speed])
            relinearize(x_plan)
            g_a = lin["g"]
            ctrl.u_min = -lim - g_a
            ctrl.u_max = lim - g_a
            mpc = ctrl.step(
                x_plan,
                x_ref
                if servo is None
                else reference(k)
                if paced is None
                else paced.ahead(servo.sent, int(horizon), dt_s),
            )
            u_plan = g_a + mpc.u_optimal
            if compensator is not None:
                planned = step_t(
                    torch.tensor(x[None, :]),
                    torch.tensor(u_plan[None, :]),
                    assumed,
                    0.0,
                )[0, n:].numpy()
                compensator.plan(x[n:], planned - x[n:], dt_s)
                u_plan = u_plan + compensator.torque(planned)
            u_cmd = np.clip(u_plan, -lim, lim)
            solve_ms.append(float(mpc.solve_time_ms))
            if servo is not None:
                # As on a robot: the plan's next joint positions go to the filter, and the joint
                # servo follows the target that comes out.
                goal = step_t(
                    torch.tensor(x_plan[None, :]),
                    torch.tensor((g_a + mpc.u_optimal)[None, :]),
                    assumed,
                    0.0,
                )[0, :n].numpy()
                if guard is not None:
                    tick = time.perf_counter()
                    guard.set_state(k * dt_s, guard.config.joint_names, x[:n])
                    guard.set_command(k * dt_s, goal)
                    let_through = guard.tick(k * dt_s)
                    filter_ms.append((time.perf_counter() - tick) * 1000.0)
                    goal = np.asarray(let_through.target, dtype=np.float64)
                    guard_states[let_through.status] += 1
                    state.append(_GUARD_STATE.get(let_through.status, "NOMINAL"))
                else:
                    state.append("UNFILTERED")
                u = servo.torque(goal, x[:n], x[n:])
                modified.append(state[-1] not in ("NOMINAL", "UNFILTERED"))
                margin.append(None)
            elif filtered and filt is not None:
                # The hold point stays where the filter last let the plan through, so a robot
                # that keeps needing the backup is pulled back there instead of creeping. It
                # moves to where the robot can stop now after a step that needed no change, or
                # when holding the old point no longer works. Either way a rollout must show
                # that the point is safe: the last step was verified for the old one, and a new
                # one that was never checked would throw that away.
                points = [hold["q"], stop_point(x)]
                if state and state[-1] == "NOMINAL":
                    points.reverse()
                covers_braking &= braking_steps() <= longest_rollout
                tries: list[tuple[CbfFilterResult, FloatArray]] = []
                for point in points:
                    hold["q"] = point
                    tries.append((filtered_command(filt, x, u_cmd), point))
                    if tries[-1][0].min_barrier >= safety_margin_mm:
                        break
                res, hold["q"] = max(tries, key=lambda t: t[0].min_barrier)
                u = res.u_safe
                modified.append(bool(res.modified))
                margin.append(float(res.min_barrier))
                state.append(res.state.value)
                filter_ms.append(float(res.filter_time_ms))
            else:
                u = u_cmd
                modified.append(False)
                margin.append(None)
                state.append("UNFILTERED")
            _, pos = tree.link_poses(x[:n], (tool,))
            tool_path.append([float(v) for v in pos[0, 0].numpy() * MM_PER_M])
            traj_q.append(to_display(model, x[:n]))
            traj_u.append([float(v) for v in u])
            traj_un.append([float(v) for v in u_cmd])
            before = x
            x = step_t(torch.tensor(x[None, :]), torch.tensor(u[None, :]), plant_kg)[
                0
            ].numpy()
            if rides is not None and moving_state is not None:
                part_share.append(
                    rides.observe(
                        (k + 1) * dt_s,
                        moving_state(before[:n], before[n:]),
                        (x[n:] - before[n:]) / dt_s,
                    )
                )
            if servo is not None:
                following = np.maximum(following, np.abs(x[:n] - servo.sent))
            max_speed = np.maximum(max_speed, np.abs(x[n:]))
            friction_loss += dt_s * friction_power(tree, x[n:])
            if not np.all(np.isfinite(x)):
                raise FloatingPointError("the simulation diverged; reduce dt_s")
        states_arr = np.array(
            [np.concatenate([to_internal(model, qd), np.zeros(n)]) for qd in traj_q]
        )
        clear = (
            environment_clearance(states_arr[:, :n])
            if (floor_z_mm is not None or keep_c is not None)
            else None
        )
        self_clear = (
            None if checker is None else checker.clearance_mm(states_arr[:, :n])
        )
        vel_lim = np.array(
            [
                math.inf if j.velocity_limit is None else j.velocity_limit
                for j in model.moving_joints
            ]
        )
        final_err = np.abs(x[:n] - q_ref)
        return {
            "joint_positions": traj_q,
            "torque_applied": traj_u,
            "torque_requested": traj_un,
            "tool_mm": tool_path,
            "modified": modified,
            "rollout_margin_mm": margin,
            "safety_state": state,
            "clearance_mm": None if clear is None else [float(v) for v in clear],
            "violated": bool(clear is not None and float(np.min(clear)) < 0.0)
            or bool(self_clear is not None and float(np.min(self_clear)) < 0.0),
            "min_clearance_mm": None if clear is None else float(np.min(clear)),
            "self_clearance_mm": None
            if self_clear is None
            else [float(v) for v in self_clear],
            "min_self_clearance_mm": None
            if self_clear is None
            else float(np.min(self_clear)),
            "self_collided": bool(
                self_clear is not None and float(np.min(self_clear)) < 0.0
            ),
            "final_joint_error": to_display(model, final_err),
            # The farthest each joint went past its target, on the way it was moving.
            "overshoot": to_display(
                model,
                np.maximum(
                    (np.sign(q_ref - q0) * (states_arr[:, :n] - q_ref)).max(axis=0), 0.0
                ),
            ),
            "max_joint_error_final": float(max(to_display(model, final_err), key=abs)),
            "solve_time_ms": solve_ms,
            "max_solve_ms": max(solve_ms),
            "filter_time_ms": filter_ms,
            "max_filter_ms": max(filter_ms) if filter_ms else None,
            "control_period_ms": dt_s * 1000.0,
            "within_control_period": max(solve_ms)
            + (max(filter_ms) if filter_ms else 0.0)
            <= dt_s * 1000.0,
            # False when a joint moved too fast to stop within the longest rollout.
            "filter_covers_braking": covers_braking if filter_ms else None,
            **(
                {}
                if servo is None
                else {
                    # How often the filter let the plan through, held it to a limit, bent it, or
                    # stopped the robot, and how far the joints were from the target they got.
                    "guard_status_share": {
                        name: count / len(traj_q)
                        for name, count in sorted(guard_states.items())
                    },
                    "following_error": to_display(model, following),
                }
            ),
            "filter_modified_fraction": sum(modified) / max(len(modified), 1),
            "max_joint_speed": [float(v) for v in max_speed],
            "friction_loss_j": [round(float(v), 6) for v in friction_loss],
            "left_joint_limits": [
                bool(np.any(np.array(traj_q)[:, k] < lo_d[k] - 1e-6))
                or bool(np.any(np.array(traj_q)[:, k] > hi_d[k] + 1e-6))
                for k in range(n)
            ],
            "velocity_limit_exceeded": [
                bool(math.isfinite(vl) and s > vl)
                for s, vl in zip(max_speed, vel_lim, strict=True)
            ],
            "final_drawing": robot_drawing(model, tree, x[:n]),
            **(
                {}
                if rides is None
                else {
                    # Stress in the carried part over its limit, at every step.
                    "part_utilisation": [round(v, 6) for v in part_share],
                    "part_peak_utilisation": rides.peak_utilisation,
                    # Where the joints were sent: a payload the servo does not know makes it sag.
                    "arrived": bool(
                        np.all(
                            np.abs((x[:n] if servo is None else servo.sent) - q_ref)
                            <= there
                        )
                    ),
                }
            ),
        }, rides

    t0 = time.perf_counter()
    closed_loop, rides = run(filtered=safety_filter)
    doc: dict[str, Any] = {
        "schema": MPC_SCHEMA,
        "robot": model.name,
        "model_sha256": model.model_sha256,
        "tool_link": tool,
        "joint_names": [j.name for j in model.moving_joints],
        "joint_units": joint_units(model),
        "torque_units": [
            "N" if j.kind == "prismatic" else "N m" for j in model.moving_joints
        ],
        "effort_limits": [float(v) for v in lim],
        "dt_s": dt_s,
        "horizon": int(horizon),
        "target_joint_positions": to_display(model, q_ref),
        "start_joint_positions": to_display(model, q0),
        "payload_range_kg": [low, high],
        "true_payload_kg": true_m,
        # The filter only rolls out payloads inside the range; outside it nothing is promised.
        "true_payload_inside_range": bool(low <= true_m <= high),
        "assumed_payload_kg": assumed,
        "payload_offset_mm": [float(v) for v in payload_offset_mm],
        "floor_z_mm": None if floor_z_mm is None else float(floor_z_mm),
        "keep_out": None
        if keep_c is None
        else {
            "center_mm": [float(v) for v in keep_c],
            "radius_mm": float(keep_out_radius_mm),
        },
        "monitored_links": list(monitored),
        "self_collision": {"checked": False}
        if checker is None
        else {"checked": True, **checker.summary()},
        "safety_margin_mm": float(safety_margin_mm),
        "filter_type": filter_type if safety_filter else None,
        "joint_friction": {
            **friction_summary(model),
            "compensated": bool(tree.has_friction and friction_compensation),
            # The filter only rolls out these shares of the friction.
            "filter_range": [rub_low, rub_high]
            if tree.has_friction and filt is not None
            else None,
        },
        "initial_drawing": robot_drawing(model, tree, q0),
        "closed_loop": closed_loop,
    }
    if safety_filter:
        # The same controller without the filter, so the filter's effect is visible.
        doc["unfiltered"] = run(filtered=False)[0]
    if guard_doc is not None:
        doc["guard"] = guard_doc
        # How long the move takes at the joints' own pace; a shorter run ends on the way.
        doc["move_time_s"] = move_s
        doc["payload_checks"] = [
            {
                "payload_kg": kg,
                **{key: again[key] for key in _PAYLOAD_CHECK_KEYS if key in again},
            }
            for kg in sorted({low, high} - {true_m})
            for again in (run(filtered=True, plant_kg=kg)[0],)
        ]
    if rides is not None:
        times = {"move_time_for_part_s": part_move().duration_s} if holds_part else {}
        doc["part_health"] = _part_report(
            model, tree, parts[true_m], rides, doc, holds_part, q0, q_ref, times
        )
    if mujoco_check:
        from piginot.robotics.mujoco_replay import replay_report

        doc["mujoco_replay"] = replay_report(model, doc)
    doc["wall_time_s"] = time.perf_counter() - t0
    doc["scope"] = (
        "Rigid-body simulation of the robot with the true payload at the tool, semi-implicit "
        "Euler at dt_s, viscous joint damping, "
        + (
            "the joints' dry (Coulomb) friction, no gearbox give, no contact. "
            if tree.has_friction
            else "no dry joint friction (the robot has none), no contact. "
        )
        + (
            ""
            if not safety_filter
            else "The filter bounds where the joints are sent; how closely the robot follows was "
            "simulated for the payloads shown, not for every value in the range. "
            if filter_type == "fast"
            else "The filter's guarantee holds for the "
            f"{len(payload_samples) * len(friction_samples)} payload "
            + ("and friction " if tree.has_friction else "")
            + "samples it rolls out, not for every value in the range. "
        )
        + "Floor and keep-out clearance "
        "is checked at the monitored link origins, not the link shapes; self-collision is "
        "checked between capsules that hold the links' "
        "collision shapes."
    )
    doc["receipt_sha256"] = _sha(doc)
    return doc


__all__ = (
    "PART_LINK_NAME",
    "control_limits",
    "joint_units",
    "make_robot_shape_model",
    "mount_part",
    "part_compliance_from_stiffness",
    "part_only_model",
    "pose_report",
    "reach_target",
    "robot_drawing",
    "to_display",
    "to_internal",
    "track_with_mpc",
)
