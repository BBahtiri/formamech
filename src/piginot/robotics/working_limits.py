"""How heavy and how fast can a robot make a move, and what stops it?

A move goes straight in joint space from one pose to another, softly (quintic in time: at rest and
without a jolt at both ends). The question is how long it has to take for each payload. Up to five
things need time, and each has its own fastest move:

* **joint speed**: the speed limits in the robot file;
* **joint torque**: inverse dynamics with the payload, plus the friction of the drives, against a
  share of the effort limits. The rest is for the controller;
* **motor heat**: the move there and back, over and over, until the windings settle
  (:mod:`piginot.robotics.actuator_thermal`);
* **the mounted part**: its peak stress with its own vibration (:mod:`piginot.robotics.part_health`)
  against the limit of its design brief;
* **the grasp**: the friction at each contact that holds the payload, while the hand is swung
  around.

The fastest move that all of them allow is the edge. For a walk, which has no straight way to be
planned, :mod:`piginot.robotics.walking_limits` finds it from simulated walks. :func:`fastest_moves` finds it for each payload,
and :func:`try_move` drives a move in closed loop, with the robot's own position control and the
torque limits, to see whether the edge holds there.

Not in it: obstacles, the floor, the robot's stand, cables, gearboxes that give way, and a payload
that shifts. Numerical results on the rigid-body model, not a rating of the robot.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Final

import numpy as np
import torch
from numpy.typing import NDArray

from piginot.contracts.canonical import canonical_json_bytes
from piginot.fem.inertial_loads_3d import load_coefficients
from piginot.robotics.actuator_thermal import (
    CycleMap,
    HeatCycle,
    MotorThermal,
    heat_cycle,
    held_torque_sq,
)
from piginot.robotics.drivetrain import LuGreFriction
from piginot.robotics.grasp import contact_forces, friction_ratios
from piginot.robotics.part_bound import any_motion, pick_nodes, scaled_deviator
from piginot.robotics.part_health import (
    SOFTER_MOUNT,
    STRESS_JUMP_TOLERANCE,
    VIBRATION_DAMPING,
    VIBRATION_TOLERANCE,
    PartHealthModel,
    felt_loads,
    stress_jump,
)
from piginot.robotics.part_life import PartWithPayload
from piginot.robotics.rigid_body import KinematicTree, semi_implicit_euler_step
from piginot.robotics.robot_model import RobotModel
from piginot.robotics.robot_runs import (
    MM_PER_M,
    PART_LINK_NAME,
    JointServo,
    to_display,
)

FloatArray = NDArray[np.float64]

JOINT_SPEED: Final = "joint_speed"
JOINT_TORQUE: Final = "joint_torque"
MOTOR_HEAT: Final = "motor_heat"
PART: Final = "part"
GRASP: Final = "grasp"
BALANCE: Final = "balance"
REACH: Final = "reach"

TORQUE_SHARE: Final = 0.9
"""The share of a joint's effort limit that a planned move may use: the rest is for control."""
SLOWEST: Final = 10.0
"""The slowest move that is looked at takes this many times as long as the fastest."""
WORKING_LIMITS_SCHEMA: Final = "formamech.working-limits-v1"
SCOPE: Final = (
    "Computed with the rigid-body model of the robot file, its limits, and linear FEM of the part. "
    "It does not look for obstacles, the floor or the robot's own links, and nothing here was "
    "measured on the robot. Not a rating of the robot and not a safety certificate."
)
_WHY: Final = {
    JOINT_SPEED: "{by} is at its top speed",
    JOINT_TORQUE: "{by} runs out of torque",
    MOTOR_HEAT: "the motor of {by} gets too hot",
    PART: "the part reaches its stress limit at {by}",
    GRASP: "the payload slips at {by}",
    BALANCE: "the robot {by}",
    REACH: "the legs do not reach that far",
}
_SAMPLES: Final = 161
_SCAN: Final = 25
_MOST_KG: Final = 1.0e4
_LONGEST_S: Final = 60.0
_SHORTEST_S: Final = 0.02
_FASTER: Final = 4.0
"""How many times faster than the empty robot's edge each check is followed, to show what is next."""
_TOLERANCE: Final = 0.002


@dataclass(frozen=True, slots=True)
class Use:
    """How much of a limit a move uses, 1 being all of it, and which joint, contact or place does."""

    share: float
    by: str = ""


Check = Callable[[float, float], Use]
"""``(payload in kg, seconds the move takes)`` to the share of the limit that it uses."""


def _soft(samples: int = _SAMPLES) -> tuple[FloatArray, FloatArray, FloatArray]:
    """How far a soft move is, its speed and its acceleration, over a duration of one."""
    s = np.linspace(0.0, 1.0, samples)
    way = s**3 * (10.0 - 15.0 * s + 6.0 * s**2)
    speed = 30.0 * s**2 * (1.0 - s) ** 2
    push = 60.0 * s * (1.0 - 3.0 * s + 2.0 * s**2)
    return way, speed, push


@dataclass(frozen=True, eq=False)
class Move:
    """A soft straight move of the joints, with what it needs from the joints for any payload."""

    tree: KinematicTree  # the payload hangs at its payload point
    start: FloatArray
    end: FloatArray
    tool: str
    point_m: tuple[float, float, float]
    q: FloatArray = field(init=False)
    rate: FloatArray = field(init=False)  # joint speeds of a move of one second
    push: FloatArray = field(init=False)  # joint accelerations of a move of one second
    weight: tuple[FloatArray, FloatArray] = field(init=False)  # no payload, per kg
    inertia: tuple[FloatArray, FloatArray] = field(init=False)  # for one second

    def __post_init__(self) -> None:
        way = self.end - self.start
        if not np.any(np.abs(way) > 1.0e-9):
            raise ValueError(
                "the move has the same start and target: give another target"
            )
        along, speed, push = _soft()
        q = self.start + along[:, None] * way
        rate, accel = speed[:, None] * way, push[:, None] * way
        still = np.zeros_like(q)
        held, moved = (
            [
                self.tree.inverse_dynamics(q, v, a, payload_kg=kg).numpy()
                for kg in (0.0, 1.0)
            ]
            for v, a in ((still, still), (rate, accel))
        )
        # The torque is a straight line in the payload, and all but the weight goes with 1 / T^2.
        weight = (held[0], held[1] - held[0])
        inertia = (moved[0] - held[0], moved[1] - held[1] - (moved[0] - held[0]))
        for name, value in (
            ("q", q),
            ("rate", rate),
            ("push", accel),
            ("weight", weight),
            ("inertia", inertia),
        ):
            object.__setattr__(self, name, value)

    def link_torque(self, payload_kg: float, time_s: float) -> FloatArray:
        """What the links and the payload need from the joints, without friction ``(T, n)``."""
        need = [a + payload_kg * b for a, b in (self.weight, self.inertia)]
        return np.asarray(need[0] + need[1] / time_s**2)

    def tool_speed(self) -> float:
        """The highest speed of the payload's place (m/s) in a move of one second."""
        _, jac, _ = self.tree.point_jacobian(self.q, self.tool, self.point_m)
        v = np.einsum("tij,tj->ti", jac.numpy(), self.rate)
        return float(np.linalg.norm(v, axis=1).max())

    def link_motion(self, link: str, time_s: float) -> tuple[FloatArray, ...]:
        """``omega``, ``alpha`` and ``a - g`` of a link in its own axes over the move."""
        motion = self.tree.link_motion(
            self.q, self.rate / time_s, self.push / time_s**2, link
        )
        return tuple(v.numpy() for v in motion)


@dataclass(frozen=True, eq=False)
class Motors:
    """The motors that have thermal values, and how warm they may get."""

    motors: tuple[MotorThermal, ...]
    ambient_c: float = 25.0
    margin_k: float = 10.0

    def __post_init__(self) -> None:
        if bool(np.any(self._room() <= 0.0)):
            raise ValueError(
                "a motor's limit less the margin is not above the ambient temperature: check the "
                "motors, margin_k and ambient_c"
            )

    @property
    def joints(self) -> tuple[str, ...]:
        return tuple(m.joint for m in self.motors)

    def _room(self) -> FloatArray:
        return np.array(
            [m.max_winding_c - self.margin_k - self.ambient_c for m in self.motors]
        )

    def use(self, cycle: HeatCycle) -> Use:
        """The hottest winding of ``cycle`` once it has repeated for ever, above the ambient."""
        # A torque far beyond what the motor can take melts it in one cycle, past what counts.
        with np.errstate(over="ignore", invalid="ignore"):
            maps = CycleMap.of(
                cycle,
                np.array([m.copper_loss_w_per_nm2 for m in self.motors]),
                np.array([m.thermal for m in self.motors], dtype=np.float64),
                self.ambient_c,
            )
        burnt = ~np.all(np.isfinite(maps.cumulative), axis=(0, 2, 3))
        if bool(burnt.any()):
            return Use(math.inf, self.joints[int(np.argmax(burnt))])
        share = (maps.peak(maps.steady_start()) - self.ambient_c) / self._room()
        k = int(np.argmax(share))
        return Use(float(share[k]), self.joints[k])


def with_friction(
    model: RobotModel, friction: Mapping[str, LuGreFriction]
) -> RobotModel:
    """The robot with the friction of its drives, as it is known, in its joints."""
    joints = tuple(
        replace(
            j,
            friction=float(friction[j.name].coulomb_nm),
            damping=float(friction[j.name].viscous_nms),
        )
        if j.name in friction
        else j
        for j in model.joints
    )
    return model if joints == model.joints else replace(model, joints=joints)


# ---- the five checks ----------------------------------------------------------------------------


def joint_speed_check(
    move: Move, names: Sequence[str], limits: Sequence[float | None]
) -> tuple[Check | None, list[str]]:
    """Against the speed limits, and the joints that move without one."""
    top = np.abs(move.rate).max(axis=0)
    known = np.array([math.inf if v is None else float(v) for v in limits])
    share = top / known
    k = int(np.argmax(share))
    without = [
        n for n, v, t in zip(names, limits, top, strict=True) if v is None and t > 1e-9
    ]
    if share[k] <= 0.0:
        return None, without
    return (lambda _kg, time_s: Use(float(share[k]) / time_s, names[k])), without


@dataclass(frozen=True, eq=False)
class Drives:
    """The torque of the motors over a move: the links, the payload and the drives' friction."""

    move: Move
    names: tuple[str, ...]
    friction: tuple[LuGreFriction, ...]

    def over(
        self, payload_kg: float, time_s: float
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """``(motor torque, friction, joint speed)``, each ``(T, n)``."""
        speed = self.move.rate / time_s
        rubs = np.column_stack(
            [f.steady(speed[:, k]) for k, f in enumerate(self.friction)]
        )
        rubs[np.abs(speed) < 1.0e-12] = 0.0
        return self.move.link_torque(payload_kg, time_s) + rubs, rubs, speed

    def torque_check(self, limits: FloatArray, share: float = TORQUE_SHARE) -> Check:
        def check(payload_kg: float, time_s: float) -> Use:
            used = np.abs(self.over(payload_kg, time_s)[0]).max(axis=0) / (
                share * limits
            )
            k = int(np.argmax(used))
            return Use(float(used[k]), self.names[k])

        return check

    def heat_check(self, motors: Motors, *, rest_s: float) -> Check:
        """The windings once the move there and back repeats for ever, resting at the far end."""
        judged = [self.names.index(n) for n in motors.joints]

        def check(payload_kg: float, time_s: float) -> Use:
            torque, rubs, speed = (a[:, judged] for a in self.over(payload_kg, time_s))
            t = time_s * np.linspace(0.0, 1.0, len(torque))
            cycle = heat_cycle(
                motors.joints,
                t,
                torque,
                rubs,
                speed,
                playback="there_and_back",
                bin_s=time_s / 20.0,
            )
            held = held_torque_sq(t, torque, last_s=0.0)
            return motors.use(cycle.with_rest(rest_s, held))

        return check


@dataclass(frozen=True, eq=False)
class PartOnTool:
    """The mounted part under any load. The payload hangs on it when it is the tool."""

    part: PartWithPayload
    carries: bool

    def at(self, payload_kg: float) -> PartHealthModel:
        return self.part.at(payload_kg if self.carries else 0.0)

    def peak(
        self,
        payload_kg: float,
        loads: FloatArray,
        dt_s: float,
        *,
        frequency_share: float = 1.0,
        damping: float = VIBRATION_DAMPING,
    ) -> tuple[float, int, FloatArray]:
        """The peak stress (MPa), its node and the felt loads there."""
        model = self.at(payload_kg)
        felt, _ = felt_loads(
            loads,
            dt_s,
            frequency_share * model.basis.load_frequencies_hz,
            damping=damping,
        )
        nodes = self.nodes(model)
        field = np.tensordot(felt, scaled_deviator(model.basis.stress[:, nodes]), 1)
        size = np.linalg.norm(field, axis=2)
        frame, k = np.unravel_index(int(np.argmax(size)), size.shape)
        return float(size[frame, k]), int(nodes[k]), felt[frame]

    def nodes(self, model: PartHealthModel) -> NDArray[np.int64]:
        """Where the peak can sit, the same for every payload."""
        found: NDArray[np.int64] | None = self.__dict__.get("_nodes")
        if found is None:
            inside = np.flatnonzero(model.evaluated)
            kept: set[int] = set()
            for end in (self.part.solved[0], self.part.solved[-1]):
                near, _ = pick_nodes(
                    scaled_deviator(end.basis.stress[:, inside]), any_motion
                )
                kept |= set(near)
            found = inside[sorted(kept)]
            object.__setattr__(self, "_nodes", found)
        return found


@dataclass(frozen=True, eq=False)
class CarriedPart(PartOnTool):
    """The mounted part over a move."""

    move: Move

    def loads(self, time_s: float) -> FloatArray:
        w, a, f = self.move.link_motion(PART_LINK_NAME, time_s)
        return load_coefficients(w, a, f)

    def check(self, payload_kg: float, time_s: float) -> Use:
        dt = time_s / (_SAMPLES - 1)
        peak, node, _ = self.peak(payload_kg, self.loads(time_s), dt)
        x, y, z = self.part.heavy.mesh.nodes[node]
        limit = self.part.heavy.spec.stress_limit_mpa
        return Use(peak / limit, f"({x:.0f}, {y:.0f}, {z:.0f}) mm")

    def evidence(self, payload_kg: float, time_s: float) -> dict[str, Any]:
        """Whether the stress at the hotspot of a move can be trusted."""
        loads, dt = self.loads(time_s), time_s / (_SAMPLES - 1)
        peak, node, at = self.peak(payload_kg, loads, dt)
        softer, _, _ = self.peak(
            payload_kg,
            loads,
            dt,
            frequency_share=SOFTER_MOUNT,
            damping=0.5 * VIBRATION_DAMPING,
        )
        jump, _ = stress_jump(self.at(payload_kg), node, at)
        return {
            "stress_jump_rel": round(jump, 6),
            "resolved": jump <= STRESS_JUMP_TOLERANCE,
            "on_a_softer_mount": round(softer / peak, 6),
        }


@dataclass(frozen=True, eq=False)
class Grasp:
    """Contacts that hold the payload by friction and move with the tool."""

    link: str
    names: tuple[str, ...]
    normals: FloatArray  # inward, in the axes of the link (K, 3)
    centre_m: FloatArray  # of the payload, in the link
    force_n: float
    friction_mu: float
    safety_factor: float

    def check(self, move: Move) -> Check:
        def use(payload_kg: float, time_s: float) -> Use:
            w, a, f = move.link_motion(self.link, time_s)
            at = np.broadcast_to(self.centre_m, w.shape)
            force = f + np.cross(a, at) + np.cross(w, np.cross(w, at))
            worst, by = 0.0, 0
            for row in payload_kg * force:
                _, _, ratio = friction_ratios(
                    self.normals,
                    contact_forces(self.normals, self.force_n, row),
                    self.friction_mu,
                )
                k = int(np.argmax(ratio))
                if ratio[k] > worst:
                    worst, by = float(ratio[k]), k
            return Use(self.safety_factor * worst, self.names[by])

        return use


def grasp_on(
    move: Move,
    contacts: Sequence[Mapping[str, Any]],
    *,
    grasp_force_n: float,
    friction_mu: float,
    safety_factor: float,
    at: FloatArray | None = None,
    centre_mm: Sequence[float] | None = None,
) -> Grasp:
    """The grasp of :func:`~piginot.robotics.grasp.grasp_check` as the tool carries it around.

    ``at`` is the pose the grasp was checked in, and ``centre_mm`` the middle of the object there.
    """
    tree = move.tree
    if len(contacts) < 2:
        raise ValueError("a grasp needs at least two contacts")
    poses = (move.start if at is None else at, move.start, move.end)
    placed = []
    for q in poses:
        rot, pos = tree.link_poses(q[None, :], (move.tool,))
        r, p = rot[0, 0].numpy(), pos[0, 0].numpy()
        rows = []
        for c in contacts:
            x, y, z = (float(v) / MM_PER_M for v in c.get("point_mm", (0.0, 0.0, 0.0)))
            where, _, _ = tree.point_jacobian(q, str(c["link"]), (x, y, z))
            rows.append(r.T @ (where[0].numpy() - p))
        placed.append(np.stack(rows))
        if len(placed) == 1:
            centre = placed[0].mean(axis=0)
            if centre_mm is not None:
                centre = r.T @ (np.asarray(centre_mm, dtype=np.float64) / MM_PER_M - p)
    if max(float(np.abs(placed[0] - there).max()) for there in placed[1:]) > 5.0e-4:
        raise ValueError(
            "the contacts of the grasp do not stay in place on the tool: a joint between them "
            "turns in this move, or the hand is open"
        )
    inward = centre - placed[0]
    far = np.linalg.norm(inward, axis=1)
    if far.min() < 1.0e-3:
        raise ValueError("a contact of the grasp sits in the middle of the payload")
    return Grasp(
        link=move.tool,
        names=tuple(f"contact {k + 1}" for k in range(len(contacts))),
        normals=inward / far[:, None],
        centre_m=centre,
        force_n=float(grasp_force_n),
        friction_mu=float(friction_mu),
        safety_factor=float(safety_factor),
    )


# ---- the edge -----------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Edge:
    """The fastest move that a check allows, and what stops anything faster."""

    time_s: float | None  # None: not even the slowest move that was looked at
    by: str
    reached: bool  # whether it stops the robot at all within the speeds looked at


def fastest_move(
    check: Check, payload_kg: float, *, slowest_s: float, fastest_s: float
) -> Edge:
    """The shortest time that ``check`` allows, from the slowest move on without a gap."""
    times = np.geomspace(slowest_s, fastest_s, _SCAN)
    ok = None
    for t in times:
        use = check(payload_kg, float(t))
        if use.share > 1.0:
            break
        ok, by = float(t), use.by
    else:
        return Edge(float(fastest_s), by, False)
    if ok is None:
        return Edge(None, use.by, True)
    fails, by = float(t), use.by
    while ok - fails > _TOLERANCE * ok:
        mid = 0.5 * (ok + fails)
        use = check(payload_kg, mid)
        if use.share > 1.0:
            fails, by = mid, use.by
        else:
            ok = mid
    return Edge(ok, by, True)


def heaviest_payload(
    check: Check, *, slowest_s: float, most_kg: float = _MOST_KG
) -> float | None:
    """The heaviest payload that ``check`` allows in the slowest move; ``None``: more than counted."""
    if check(0.0, slowest_s).share > 1.0:
        return 0.0
    low, high = 0.0, min(1.0, most_kg)
    while check(high, slowest_s).share <= 1.0:
        if high >= most_kg:
            return None
        low, high = high, min(2.0 * high, most_kg)
    while high - low > 1.0e-3 * high:
        mid = 0.5 * (low + high)
        low, high = (mid, high) if check(mid, slowest_s).share <= 1.0 else (low, mid)
    return low


def fastest_moves(
    checks: Mapping[str, Check],
    payloads_kg: Sequence[float],
    *,
    slowest_s: float,
    fastest_s: float,
) -> list[dict[str, Any]]:
    """For each payload the fastest move of every check, and the first of them to say no."""
    rows = []
    for kg in payloads_kg:
        edges = {
            name: fastest_move(check, kg, slowest_s=slowest_s, fastest_s=fastest_s)
            for name, check in checks.items()
        }
        stops = {n: e for n, e in edges.items() if e.reached}
        first = max(
            stops,
            key=lambda n: math.inf if stops[n].time_s is None else stops[n].time_s or 0,
            default=None,
        )
        rows.append(
            {
                "payload_kg": float(kg),
                "move_time_s": fastest_s if first is None else edges[first].time_s,
                "stopped_by": None
                if first is None
                else {"what": first, "by": edges[first].by},
                "each": {
                    n: {"move_time_s": e.time_s, "by": e.by, "reached": e.reached}
                    for n, e in edges.items()
                },
            }
        )
    return rows


# ---- the edge in closed loop --------------------------------------------------------------------


def try_move(
    model: RobotModel,
    move: Move,
    payload_kg: float,
    time_s: float,
    *,
    limits: FloatArray,
    part: PartOnTool | None = None,
) -> dict[str, Any]:
    """Drive the move with the robot's position control against its limits and its friction.

    The servo knows the payload and not the friction. ``holds``: no joint ran into its effort limit,
    the tool stayed within a centimetre of its way, and the part below its stress limit.
    """
    tree = move.tree
    dt = float(np.clip(time_s / 400.0, 0.0005, 0.004))
    moving = math.ceil(time_s / dt)
    steps = moving + math.ceil(0.1 / dt)
    s = np.minimum(np.arange(1, steps + 1) / moving, 1.0)
    way = s**3 * (10.0 - 15.0 * s + 6.0 * s**2)
    path = move.start + way[:, None] * (move.end - move.start)
    q, qd = move.start.copy(), np.zeros(model.dof)
    servo = JointServo(
        tree, q, dt, limits=limits, lightest_kg=payload_kg, expected_kg=payload_kg
    )
    done_q, done_qd, used = [q], [qd], np.zeros(model.dof)
    for target in path:
        tau = servo.torque(target, q, qd)
        used = np.maximum(used, np.abs(tau) / limits)
        nq, nqd = semi_implicit_euler_step(
            tree,
            torch.as_tensor(q[None, :]),
            torch.as_tensor(qd[None, :]),
            torch.as_tensor(tau[None, :]),
            dt,
            payload_kg=payload_kg,
        )
        q, qd = nq[0].numpy(), nqd[0].numpy()
        done_q.append(q)
        done_qd.append(qd)
    took, planned = np.stack(done_q), np.vstack([move.start, path])
    off = 1000.0 * np.linalg.norm(
        tree.point_jacobian(took, move.tool, move.point_m)[0].numpy()
        - tree.point_jacobian(planned, move.tool, move.point_m)[0].numpy(),
        axis=1,
    )
    k = int(np.argmax(used))
    doc: dict[str, Any] = {
        "payload_kg": float(payload_kg),
        "move_time_s": float(time_s),
        "peak_torque_share": round(float(used[k]), 4),
        "busiest_joint": model.moving_joints[k].name,
        "tool_off_mm": round(float(off.max()), 3),
    }
    holds = used[k] < 1.0 and off.max() <= 10.0
    if part is not None:
        speed = np.stack(done_qd)
        push = np.diff(speed, axis=0, prepend=speed[:1]) / dt
        w, a, f = tree.link_motion(took, speed, push, PART_LINK_NAME)
        loads = load_coefficients(w.numpy(), a.numpy(), f.numpy())
        peak, _, _ = part.peak(payload_kg, loads, dt)
        share = peak / part.part.heavy.spec.stress_limit_mpa
        doc["part_stress_share"] = round(share, 4)
        holds = holds and share <= 1.0
    doc["holds"] = bool(holds)
    return doc


# ---- the report ---------------------------------------------------------------------------------


def why(what: str, by: str) -> dict[str, str]:
    """What stops the robot, for a report."""
    return {"what": what, "by": by, "text": _WHY.get(what, "{by}").format(by=by)}


def seal(doc: dict[str, Any]) -> dict[str, Any]:
    doc.pop("receipt_sha256", None)
    doc["receipt_sha256"] = hashlib.sha256(canonical_json_bytes(doc)).hexdigest()
    return doc


def shares(uses: Mapping[str, Use]) -> dict[str, dict[str, Any]]:
    """The share of each limit for a report, ``None`` where it is beyond counting."""
    return {
        n: {"share": round(u.share, 4) if math.isfinite(u.share) else None, "by": u.by}
        for n, u in uses.items()
    }


def _part_warnings(
    part: CarriedPart, rows: Sequence[Mapping[str, Any]]
) -> tuple[dict[str, Any] | None, list[str]]:
    """Whether the stress behind the edge can be trusted, where the part gets nearest its limit."""
    judged = [r for r in rows if r["move_time_s"] is not None]
    if not judged:
        return None, []
    row = max(judged, key=lambda r: float(r["uses"][PART]["share"] or 0.0))
    kg, time_s = float(row["payload_kg"]), float(row["move_time_s"])
    found = {"payload_kg": kg, **part.evidence(kg, time_s)}
    said = []
    share = float(row["uses"][PART]["share"] or 0.0)
    unsure = share * (1.0 + float(found["stress_jump_rel"])) > 1.0
    if not found["resolved"] and unsure:
        said.append(
            f"the stress at the part's hotspot is not resolved: the elements that meet there "
            f"differ by up to {100.0 * found['stress_jump_rel']:.0f}% (limit "
            f"{100.0 * STRESS_JUMP_TOLERANCE:.0f}%). Refine the mesh there, or round a sharp "
            "corner, before you rely on where the part stops the robot"
        )
    softer = share * float(found["on_a_softer_mount"])
    if softer > 1.0 + VIBRATION_TOLERANCE:
        said.append(
            f"with {kg:.3g} kg the part rings: on a mount that is "
            f"{100.0 * (1.0 - SOFTER_MOUNT):.0f}% softer in frequency, with half the damping, it "
            f"would go to {100.0 * softer:.0f}% of its stress limit in the fastest move. Stiffen "
            "the part, or stay slower than the edge"
        )
    return found, said


def move_limits(
    model: RobotModel,
    move: Move,
    checks: Mapping[str, Check],
    *,
    limits: FloatArray,
    part_for: Callable[[float], CarriedPart] | None = None,
    most_kg: float | None = None,
    points: int = 9,
    trials: int = 3,
) -> dict[str, Any]:
    """How fast ``move`` can go for each payload, what stops it, and whether the edge holds.

    ``checks`` are all but the part, which ``part_for`` solves once the heaviest payload is known.
    ``most_kg`` is the heaviest payload to look at; without it, the heaviest that the robot can take
    along the way in slow motion.
    """
    if not checks:
        raise ValueError("nothing to check this move against: the robot has no limits")
    alone = [
        fastest_move(c, 0.0, slowest_s=_LONGEST_S, fastest_s=_SHORTEST_S)
        for c in checks.values()
    ]
    if any(e.time_s is None for e in alone):
        by = next(
            why(n, e.by)["text"]
            for n, e in zip(checks, alone, strict=True)
            if e.time_s is None
        )
        raise ValueError(
            f"the robot cannot make this move at all, not even slowly and without a payload: {by}"
        )
    first = max(e.time_s or 0.0 for e in alone)
    slowest = min(SLOWEST * first, _LONGEST_S)
    fastest = first / _FASTER

    all_checks = dict(checks)
    tops = {
        n: heaviest_payload(c, slowest_s=slowest, most_kg=most_kg or _MOST_KG)
        for n, c in checks.items()
    }
    known = [v for v in tops.values() if v is not None]
    if not known and most_kg is None:
        raise ValueError(
            "nothing limits the payload of this move: give payload_kg, the heaviest to look at"
        )
    top = min([*known, *([] if most_kg is None else [most_kg])])
    top = math.floor(1.0e4 * top) / 1.0e4  # as shown, so that the part is solved for it
    part = None if part_for is None else part_for(top)
    if part is not None:
        all_checks[PART] = part.check
        tops[PART] = heaviest_payload(part.check, slowest_s=slowest, most_kg=top)
        if tops[PART] is not None:
            top = min(top, math.floor(1.0e4 * (tops[PART] or 0.0)) / 1.0e4)
    holds_back = next(
        (n for n, v in tops.items() if v is not None and v <= top + 1.0e-3), None
    )
    steps = np.linspace(0.0, 1.0, points)
    if holds_back is not None:
        # The edge falls off just below the heaviest payload, so more of them are looked at there.
        steps = np.sin(0.5 * math.pi * steps)
    payloads = [0.0] if top <= 0.0 else (top * steps).tolist()

    c = 1000.0 * move.tool_speed()
    rows: list[dict[str, Any]] = []
    for row in fastest_moves(
        all_checks, payloads, slowest_s=slowest, fastest_s=fastest
    ):
        t, by = row["move_time_s"], row["stopped_by"]
        uses = {
            n: check(row["payload_kg"], t or slowest) for n, check in all_checks.items()
        }
        rows.append(
            {
                "payload_kg": round(row["payload_kg"], 4),
                "move_time_s": None if t is None else round(t, 4),
                "tool_speed_mm_s": None if t is None else round(c / t, 2),
                "stopped_by": None if by is None else why(by["what"], by["by"]),
                "uses": shares(uses),
                "each": [
                    {
                        "what": n,
                        "by": e["by"],
                        "reached": e["reached"],
                        "move_time_s": None
                        if e["move_time_s"] is None
                        else round(e["move_time_s"], 4),
                        "tool_speed_mm_s": None
                        if e["move_time_s"] is None
                        else round(c / e["move_time_s"], 2),
                    }
                    for n, e in row["each"].items()
                ],
            }
        )

    # The slow end of the edge says little about a servo, and takes long to drive.
    quick = [r for r in rows if r["move_time_s"] and r["move_time_s"] <= 4.0 * first]
    picked = np.unique(np.linspace(0, len(quick) - 1, min(trials, len(quick))).round())
    tried = []
    for k in picked.astype(int).tolist():
        r = quick[k]
        # The shown time is rounded; the edge itself is within a fraction of a percent of it.
        tried.append(
            try_move(
                model, move, r["payload_kg"], r["move_time_s"], limits=limits, part=part
            )
        )
    evidence, warnings = (None, []) if part is None else _part_warnings(part, rows)
    for t in tried:
        if not t["holds"]:
            warnings.append(
                f"driven in closed loop with {t['payload_kg']:.3g} kg in {t['move_time_s']:.3g} s, "
                f"the robot did not hold the edge ({_trial(t)}): stay slower there"
            )
    return {
        "schema": WORKING_LIMITS_SCHEMA,
        "task": "move",
        "robot": model.name,
        "joint_names": [j.name for j in model.moving_joints],
        "from_joint_positions": to_display(model, move.start),
        "to_joint_positions": to_display(model, move.end),
        "payload_link": move.tool,
        "payload_offset_mm": [round(1000.0 * v, 4) for v in move.point_m],
        "limits": rows,
        "heaviest": {
            "payload_kg": round(top, 4),
            "asked_kg": most_kg,
            "stopped_by": None
            if holds_back is None
            else why(holds_back, all_checks[holds_back](top, slowest).by),
            "move_time_s": round(slowest, 4),
        },
        "slowest_move_s": round(slowest, 4),
        "fastest_move_s": round(fastest, 4),
        "trials": tried,
        "part_evidence": evidence,
        "warnings": warnings,
        "claim_level": "numerical result of the robot and part models",
        "scope": SCOPE,
    }


def _trial(t: Mapping[str, Any]) -> str:
    said = [
        f"{t['busiest_joint']} at {100.0 * t['peak_torque_share']:.0f}% of its torque",
        f"{t['tool_off_mm']:.1f} mm off its way",
    ]
    if "part_stress_share" in t:
        said.append(f"the part at {100.0 * t['part_stress_share']:.0f}% of its limit")
    return ", ".join(said)


__all__ = (
    "BALANCE",
    "GRASP",
    "JOINT_SPEED",
    "JOINT_TORQUE",
    "MOTOR_HEAT",
    "PART",
    "REACH",
    "SCOPE",
    "SLOWEST",
    "TORQUE_SHARE",
    "WORKING_LIMITS_SCHEMA",
    "CarriedPart",
    "Check",
    "Drives",
    "Edge",
    "Grasp",
    "Motors",
    "Move",
    "Use",
    "fastest_move",
    "fastest_moves",
    "grasp_on",
    "heaviest_payload",
    "joint_speed_check",
    "move_limits",
    "seal",
    "shares",
    "try_move",
    "why",
    "with_friction",
)
