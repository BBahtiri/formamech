"""Joint drive trains: rotor inertia, LuGre friction, and a compliant transmission.

What sits between a motor and a link decides much of how a real robot differs from its rigid
model. Per joint, a :class:`JointDrive` holds

* the rotor inertia reflected to the joint (gear ratio squared times the motor's inertia);
* :class:`LuGreFriction`: Coulomb, static (Stribeck) and viscous friction with the bristle
  (presliding) dynamics of Canudas de Wit et al. (1995);
* optionally a :class:`JointCompliance` between the motor and the link: a linear spring (a
  series-elastic actuator) or the three-segment stiffness of a harmonic drive's catalogue, each
  with backlash (free play), damping and a Dahl-type hysteresis loop.

Every quantity is on the joint side of the gear: angles in rad and torques in N m, or m and N
for a slider. A joint without compliance is rigid: the motor and the link move together and the
rotor inertia adds to the link's.

:func:`simulate_drives` runs the robot's rigid-body dynamics (item 1's
:class:`~piginot.robotics.rigid_body.KinematicTree`) with the drives, so a log of a real robot
can be compared with, or fitted to, the same model. :func:`design_excitation` writes a periodic
multi-sine excitation inside the joint limits for that log.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Final, Literal

import numpy as np
from numpy.typing import NDArray

from piginot.robotics.robot_model import RobotModel

FloatArray = NDArray[np.float64]
ComplianceKind = Literal["linear", "two_stage", "harmonic_drive"]
COMPLIANCE_KINDS: Final = ("linear", "two_stage", "harmonic_drive")
_STAGES: Final = {"linear": 1, "two_stage": 2, "harmonic_drive": 3}
DRIVES_SCHEMA: Final = "formamech.joint-drives-v1"


def _finite(value: float, label: str, *, positive: bool = False) -> float:
    v = float(value)
    if not math.isfinite(v) or v < 0.0 or (positive and v == 0.0):
        raise ValueError(
            f"{label} must be {'positive' if positive else 'zero or positive'} and finite"
        )
    return v


@dataclass(frozen=True, slots=True)
class LuGreFriction:
    """LuGre friction: ``F = s0 z + s1 dz/dt + s2 v``, ``dz/dt = v - s0 |v| z / g(v)``.

    ``g(v) = Fc + (Fs - Fc) exp(-(v / vs)^2)`` is the steady friction without the viscous part.
    In steady sliding ``F = g(v) sign(v) + s2 v``; near a reversal the bristles deflect like a
    spring of stiffness ``s0`` before the joint slides.
    """

    coulomb_nm: float
    static_nm: float
    stribeck_rad_s: float
    viscous_nms: float
    bristle_nm_per_rad: float
    bristle_damping_nms: float = 0.0

    def __post_init__(self) -> None:
        _finite(self.coulomb_nm, "coulomb_nm")
        _finite(self.static_nm, "static_nm")
        _finite(self.stribeck_rad_s, "stribeck_rad_s", positive=True)
        _finite(self.viscous_nms, "viscous_nms")
        _finite(self.bristle_nm_per_rad, "bristle_nm_per_rad", positive=True)
        _finite(self.bristle_damping_nms, "bristle_damping_nms")
        if self.static_nm < self.coulomb_nm:
            raise ValueError("static_nm must be at least coulomb_nm")

    def g(self, v: FloatArray | float) -> FloatArray:
        va = np.asarray(v, dtype=np.float64)
        return np.asarray(
            self.coulomb_nm
            + (self.static_nm - self.coulomb_nm)
            * np.exp(-((va / self.stribeck_rad_s) ** 2)),
            dtype=np.float64,
        )

    def steady(self, v: FloatArray | float) -> FloatArray:
        """Friction in steady sliding at velocity ``v``."""
        va = np.asarray(v, dtype=np.float64)
        return np.asarray(
            self.g(va) * np.sign(va) + self.viscous_nms * va, dtype=np.float64
        )

    def step(
        self, z: FloatArray, v: FloatArray, dt_s: float
    ) -> tuple[FloatArray, FloatArray]:
        """Advance the bristle state over ``dt_s`` at velocity ``v``; return ``(z, F)``.

        The decay term is taken at the new state, so the step is stable for any ``dt_s``.
        """
        gv = np.maximum(self.g(v), 1.0e-12)
        z_new = (z + dt_s * v) / (1.0 + dt_s * self.bristle_nm_per_rad * np.abs(v) / gv)
        zdot = (z_new - z) / dt_s
        force = (
            self.bristle_nm_per_rad * z_new
            + self.bristle_damping_nms * zdot
            + self.viscous_nms * v
        )
        return np.asarray(z_new, dtype=np.float64), np.asarray(force, dtype=np.float64)

    def document(self) -> dict[str, float]:
        return {
            "coulomb_nm": self.coulomb_nm,
            "static_nm": self.static_nm,
            "stribeck_rad_s": self.stribeck_rad_s,
            "viscous_nms": self.viscous_nms,
            "bristle_nm_per_rad": self.bristle_nm_per_rad,
            "bristle_damping_nms": self.bristle_damping_nms,
        }

    @staticmethod
    def from_document(doc: Mapping[str, Any]) -> LuGreFriction:
        return LuGreFriction(
            coulomb_nm=float(doc["coulomb_nm"]),
            static_nm=float(doc["static_nm"]),
            stribeck_rad_s=float(doc["stribeck_rad_s"]),
            viscous_nms=float(doc["viscous_nms"]),
            bristle_nm_per_rad=float(doc["bristle_nm_per_rad"]),
            bristle_damping_nms=float(doc.get("bristle_damping_nms", 0.0)),
        )


def critically_damped_bristles(bristle_nm_per_rad: float, inertia_kgm2: float) -> float:
    """The bristle damping that damps presliding critically on ``inertia_kgm2``."""
    return 2.0 * math.sqrt(max(bristle_nm_per_rad, 0.0) * max(inertia_kgm2, 0.0))


@dataclass(frozen=True, slots=True)
class JointCompliance:
    """The transmission between motor and link, as torque against deflection ``motor - link``.

    ``linear``: one stiffness (a series-elastic actuator's spring). ``harmonic_drive``: the
    catalogue's three stiffnesses ``k1, k2, k3`` that change at the torques ``T1, T2``.
    ``two_stage``: two stiffnesses that change at one torque (what a log shows of a harmonic
    drive that never reaches its last range, or a spring that stiffens once).
    ``backlash_rad`` is the total free play: no torque passes while the deflection lies within
    half of it either way. ``hysteresis_nm`` is half the height of the hysteresis loop, reached
    over a deflection of about ``hysteresis_rad`` after each reversal (a Dahl element).
    """

    kind: ComplianceKind
    stiffness_nm_per_rad: tuple[float, ...]
    knee_torques_nm: tuple[float, ...] = ()
    damping_nms: float = 0.0
    backlash_rad: float = 0.0
    hysteresis_nm: float = 0.0
    hysteresis_rad: float = 1.0e-3

    def __post_init__(self) -> None:
        if self.kind not in COMPLIANCE_KINDS:
            raise ValueError(f"compliance kind must be one of {COMPLIANCE_KINDS}")
        k = tuple(
            _finite(v, "stiffness_nm_per_rad", positive=True)
            for v in self.stiffness_nm_per_rad
        )
        t = tuple(
            _finite(v, "knee_torques_nm", positive=True) for v in self.knee_torques_nm
        )
        stages = _STAGES[self.kind]
        if len(k) != stages or len(t) != stages - 1:
            raise ValueError(
                f"a {self.kind.replace('_', ' ')} compliance has {stages} "
                f"stiffness{'es' if stages > 1 else ''} and {stages - 1} knee torque"
                f"{'' if stages == 2 else 's'}"
            )
        if any(b <= a for a, b in zip(t, t[1:], strict=False)):
            raise ValueError("the knee torques must rise: T1 < T2")
        object.__setattr__(self, "stiffness_nm_per_rad", k)
        object.__setattr__(self, "knee_torques_nm", t)
        _finite(self.damping_nms, "damping_nms")
        _finite(self.backlash_rad, "backlash_rad")
        _finite(self.hysteresis_nm, "hysteresis_nm")
        _finite(self.hysteresis_rad, "hysteresis_rad", positive=True)

    @property
    def knee_deflections_rad(self) -> tuple[float, ...]:
        """Deflections (beyond the free play) at the knee torques."""
        out: list[float] = []
        d = 0.0
        t_prev = 0.0
        for k, t in zip(self.stiffness_nm_per_rad, self.knee_torques_nm, strict=False):
            d += (t - t_prev) / k
            out.append(d)
            t_prev = t
        return tuple(out)

    @property
    def initial_stiffness_nm_per_rad(self) -> float:
        return self.stiffness_nm_per_rad[0]

    @property
    def final_stiffness_nm_per_rad(self) -> float:
        return self.stiffness_nm_per_rad[-1]

    def engaged(self, delta: FloatArray) -> FloatArray:
        """Deflection beyond the free play, with its sign."""
        d = np.asarray(delta, dtype=np.float64)
        half = 0.5 * self.backlash_rad
        return np.asarray(
            np.sign(d) * np.maximum(np.abs(d) - half, 0.0), dtype=np.float64
        )

    def spring(self, delta: FloatArray) -> FloatArray:
        """Elastic torque at deflection ``delta`` (an odd function)."""
        x = self.engaged(delta)
        a = np.abs(x)
        ks = self.stiffness_nm_per_rad
        mag = ks[0] * a
        for i, (d, t) in enumerate(
            zip(self.knee_deflections_rad, self.knee_torques_nm, strict=True)
        ):
            mag = np.where(a > d, t + ks[i + 1] * (a - d), mag)
        return np.asarray(np.sign(x) * mag, dtype=np.float64)

    def step(
        self, delta: FloatArray, delta_dot: FloatArray, h: FloatArray, dt_s: float
    ) -> tuple[FloatArray, FloatArray]:
        """Advance the hysteresis state ``h`` (in [-1, 1]); return ``(h, torque)``."""
        step = np.asarray(delta_dot, dtype=np.float64) * dt_s
        r = step / self.hysteresis_rad
        h_new = (h + r) / (1.0 + np.abs(r))
        contact = np.abs(np.asarray(delta)) > 0.5 * self.backlash_rad
        torque = self.spring(delta) + np.where(
            contact, self.damping_nms * delta_dot + self.hysteresis_nm * h_new, 0.0
        )
        return np.asarray(h_new, dtype=np.float64), np.asarray(torque, dtype=np.float64)

    def document(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "stiffness_nm_per_rad": list(self.stiffness_nm_per_rad),
            "knee_torques_nm": list(self.knee_torques_nm),
            "damping_nms": self.damping_nms,
            "backlash_rad": self.backlash_rad,
            "hysteresis_nm": self.hysteresis_nm,
            "hysteresis_rad": self.hysteresis_rad,
        }

    @staticmethod
    def from_document(doc: Mapping[str, Any]) -> JointCompliance:
        kind = str(doc["kind"])
        if kind not in COMPLIANCE_KINDS:
            raise ValueError(f"compliance kind must be one of {COMPLIANCE_KINDS}")
        return JointCompliance(
            kind=kind,  # type: ignore[arg-type]  # checked against COMPLIANCE_KINDS above
            stiffness_nm_per_rad=tuple(float(v) for v in doc["stiffness_nm_per_rad"]),
            knee_torques_nm=tuple(float(v) for v in doc.get("knee_torques_nm", ())),
            damping_nms=float(doc.get("damping_nms", 0.0)),
            backlash_rad=float(doc.get("backlash_rad", 0.0)),
            hysteresis_nm=float(doc.get("hysteresis_nm", 0.0)),
            hysteresis_rad=float(doc.get("hysteresis_rad", 1.0e-3)),
        )


@dataclass(frozen=True, slots=True)
class JointDrive:
    """The drive of one joint, all on the joint side of the gear."""

    joint: str
    rotor_inertia_kgm2: float
    friction: LuGreFriction
    compliance: JointCompliance | None = None
    gear_ratio: float | None = None

    def __post_init__(self) -> None:
        if not self.joint.strip():
            raise ValueError("a drive needs the name of its joint")
        _finite(self.rotor_inertia_kgm2, "rotor_inertia_kgm2")
        if self.compliance is not None and self.rotor_inertia_kgm2 <= 0.0:
            raise ValueError(
                f"joint {self.joint!r}: a compliant drive needs a positive rotor inertia"
            )
        if self.gear_ratio is not None:
            _finite(self.gear_ratio, "gear_ratio", positive=True)

    def document(self) -> dict[str, Any]:
        motor = (
            None
            if not self.gear_ratio
            else self.rotor_inertia_kgm2 / (self.gear_ratio * self.gear_ratio)
        )
        return {
            "joint": self.joint,
            "rotor_inertia_kgm2": self.rotor_inertia_kgm2,
            "gear_ratio": self.gear_ratio,
            "motor_side_inertia_kgm2": motor,
            "friction": self.friction.document(),
            "compliance": None
            if self.compliance is None
            else self.compliance.document(),
        }

    @staticmethod
    def from_document(doc: Mapping[str, Any]) -> JointDrive:
        comp = doc.get("compliance")
        ratio = doc.get("gear_ratio")
        return JointDrive(
            joint=str(doc["joint"]),
            rotor_inertia_kgm2=float(doc["rotor_inertia_kgm2"]),
            friction=LuGreFriction.from_document(doc["friction"]),
            compliance=None if comp is None else JointCompliance.from_document(comp),
            gear_ratio=None if ratio is None else float(ratio),
        )


def drives_document(robot: RobotModel, drives: Sequence[JointDrive]) -> dict[str, Any]:
    return {
        "schema": DRIVES_SCHEMA,
        "robot": robot.name,
        "drives": [d.document() for d in drives],
    }


def drives_from_document(doc: Mapping[str, Any]) -> list[JointDrive]:
    if doc.get("schema") != DRIVES_SCHEMA:
        raise ValueError(
            f"expected schema {DRIVES_SCHEMA!r}, got {doc.get('schema')!r}"
        )
    return [JointDrive.from_document(d) for d in doc["drives"]]


def ordered_drives(
    robot: RobotModel, drives: Sequence[JointDrive]
) -> list[JointDrive | None]:
    """The drives in the robot's joint order, ``None`` for a joint without one."""
    names = [j.name for j in robot.moving_joints]
    by = {d.joint: d for d in drives}
    unknown = sorted(set(by) - set(names))
    if unknown:
        raise ValueError(
            f"drives for joints the robot does not have: {', '.join(unknown)}; its joints are "
            + ", ".join(names)
        )
    if len(by) != len(drives):
        raise ValueError("each joint may have one drive")
    return [by.get(n) for n in names]


def bare_model(robot: RobotModel) -> RobotModel:
    """The robot without joint armature, damping or friction: the drives carry those."""
    return replace(
        robot,
        joints=tuple(
            replace(j, armature=0.0, damping=0.0, friction=0.0) for j in robot.joints
        ),
    )


def with_rigid_equivalents(
    robot: RobotModel, drives: Sequence[JointDrive]
) -> RobotModel:
    """The robot with each drive's rotor inertia as armature, viscous friction as damping and
    Coulomb friction as friction, the parts of a drive URDF, MJCF and the rigid-body dynamics
    hold. Joints without a drive keep their values."""
    by = {d.joint: d for d in drives}
    joints = []
    for j in robot.joints:
        d = by.get(j.name)
        if d is None:
            joints.append(j)
            continue
        joints.append(
            replace(
                j,
                armature=d.rotor_inertia_kgm2,
                damping=d.friction.viscous_nms,
                friction=d.friction.coulomb_nm,
            )
        )
    return replace(robot, joints=tuple(joints))


# --- simulation -----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DriveRun:
    """What :func:`simulate_drives` returns, sampled at the control rate."""

    time_s: FloatArray
    q: FloatArray  # link positions (T, n)
    qd: FloatArray
    motor: FloatArray  # motor positions on the joint side; equal to q for rigid joints
    tau_in: FloatArray  # torque the drive applies before friction (T, n)
    tau_transmitted: (
        FloatArray  # compliant joints: the transmission's torque on the link
    )
    # at each sample; rigid joints: the drive torque (T, n)


Controller = Callable[
    [float, FloatArray, FloatArray, FloatArray, FloatArray], FloatArray
]


def stable_substeps(
    drives: Sequence[JointDrive | None], link_inertia: FloatArray, dt_s: float
) -> int:
    """Sub-steps per control step that keep the stiffest spring (transmission or bristles)
    resolved: a fifth of a radian of its period per sub-step."""
    omega = 0.0
    for k, d in enumerate(drives):
        if d is None:
            continue
        m_link = max(float(link_inertia[k]), 1.0e-9)
        b = d.rotor_inertia_kgm2
        if d.compliance is not None:
            kk = max(d.compliance.stiffness_nm_per_rad)
            omega = max(omega, math.sqrt(kk * (1.0 / b + 1.0 / m_link)))
            inertia = b
        else:
            inertia = b + m_link
        omega = max(
            omega, math.sqrt(d.friction.bristle_nm_per_rad / max(inertia, 1.0e-9))
        )
    if omega == 0.0:
        return 1
    return max(1, math.ceil(dt_s * omega / 0.2))


@dataclass(frozen=True, slots=True)
class _FrictionArrays:
    """The friction of every joint as arrays, for a vectorised step (zero where none)."""

    fc: FloatArray
    fs: FloatArray
    vs: FloatArray
    s0: FloatArray
    s1: FloatArray
    s2: FloatArray
    on: FloatArray

    @staticmethod
    def of(order: Sequence[JointDrive | None]) -> _FrictionArrays:
        def col(get: Callable[[LuGreFriction], float], default: float) -> FloatArray:
            return np.array([default if d is None else get(d.friction) for d in order])

        return _FrictionArrays(
            fc=col(lambda f: f.coulomb_nm, 0.0),
            fs=col(lambda f: f.static_nm, 0.0),
            vs=col(lambda f: f.stribeck_rad_s, 1.0),
            s0=col(lambda f: f.bristle_nm_per_rad, 1.0),
            s1=col(lambda f: f.bristle_damping_nms, 0.0),
            s2=col(lambda f: f.viscous_nms, 0.0),
            on=np.array([0.0 if d is None else 1.0 for d in order]),
        )

    def step(
        self, z: FloatArray, v: FloatArray, dt: float
    ) -> tuple[FloatArray, FloatArray]:
        g = np.maximum(
            self.fc + (self.fs - self.fc) * np.exp(-((v / self.vs) ** 2)), 1e-12
        )
        z_new = (z + dt * v) / (1.0 + dt * self.s0 * np.abs(v) / g)
        f = self.s0 * z_new + self.s1 * (z_new - z) / dt + self.s2 * v
        return z_new, f * self.on


@dataclass(frozen=True, slots=True)
class _ComplianceArrays:
    """The transmissions of every joint as arrays (a stiff linear spring where rigid; unused)."""

    k1: FloatArray
    k2: FloatArray
    k3: FloatArray
    d1: FloatArray
    d2: FloatArray
    t1: FloatArray
    t2: FloatArray
    damping: FloatArray
    half_play: FloatArray
    th: FloatArray
    dh: FloatArray

    @staticmethod
    def of(order: Sequence[JointDrive | None]) -> _ComplianceArrays:
        rows = []
        for d in order:
            c = None if d is None else d.compliance
            if c is None:
                rows.append(
                    (1.0, 1.0, 1.0, np.inf, np.inf, np.inf, np.inf, 0.0, 0.0, 0.0, 1.0)
                )
            elif c.kind == "linear":
                k = c.stiffness_nm_per_rad[0]
                rows.append(
                    (
                        k,
                        k,
                        k,
                        np.inf,
                        np.inf,
                        np.inf,
                        np.inf,
                        c.damping_nms,
                        0.5 * c.backlash_rad,
                        c.hysteresis_nm,
                        c.hysteresis_rad,
                    )
                )
            else:
                # A two-stage spring is a harmonic drive whose last knee never comes.
                k1, k2, k3 = (*c.stiffness_nm_per_rad, c.stiffness_nm_per_rad[-1])[:3]
                t1, t2 = (*c.knee_torques_nm, np.inf)[:2]
                d1, d2 = (*c.knee_deflections_rad, np.inf)[:2]
                rows.append(
                    (
                        k1,
                        k2,
                        k3,
                        d1,
                        d2,
                        t1,
                        t2,
                        c.damping_nms,
                        0.5 * c.backlash_rad,
                        c.hysteresis_nm,
                        c.hysteresis_rad,
                    )
                )
        a = np.asarray(rows, dtype=np.float64).reshape(len(order), 11)
        return _ComplianceArrays(*(a[:, i].copy() for i in range(11)))

    def step(
        self, delta: FloatArray, delta_dot: FloatArray, h: FloatArray, dt: float
    ) -> tuple[FloatArray, FloatArray]:
        r = delta_dot * dt / self.dh
        h_new = (h + r) / (1.0 + np.abs(r))
        x = np.maximum(np.abs(delta) - self.half_play, 0.0)
        with np.errstate(invalid="ignore"):
            mag = np.where(
                x <= self.d1,
                self.k1 * x,
                np.where(
                    x <= self.d2,
                    self.t1 + self.k2 * (x - self.d1),
                    self.t2 + self.k3 * (x - self.d2),
                ),
            )
        contact = np.abs(delta) > self.half_play
        torque = np.sign(delta) * mag + np.where(
            contact, self.damping * delta_dot + self.th * h_new, 0.0
        )
        return h_new, torque


class SimulationOutOfTime(RuntimeError):
    """A drive simulation that would not finish before its deadline."""


def example_drives(
    robot: RobotModel, harmonic_drive_joints: Sequence[str] = ()
) -> list[JointDrive]:
    """A made-up drive per moving joint, to try the identification without hardware.

    Each joint keeps its own armature, damping and friction where the robot file has them;
    otherwise the rotor inertia is 0.01 kg m^2, the Coulomb friction 1 % of the effort limit
    (1 N m without one) and the viscous friction half of that per rad/s. The joints named get
    a harmonic drive whose stiffness scales with the effort limit (k1, k2, k3 = 45, 73, 87 times
    it per rad, knees at 5 % and 17 % of it) and a gear ratio of 100. These are not any real
    drive's values; they exist so the identification has a known answer to find.
    """
    names = [j.name for j in robot.moving_joints]
    unknown = sorted(set(harmonic_drive_joints) - set(names))
    if unknown:
        raise ValueError(f"the robot has no moving joint {', '.join(unknown)}")
    out: list[JointDrive] = []
    for j in robot.moving_joints:
        effort = (
            j.effort_limit if j.effort_limit and math.isfinite(j.effort_limit) else None
        )
        fc = j.friction if j.friction > 0.0 else (0.01 * effort if effort else 1.0)
        visc = j.damping if j.damping > 0.0 else 0.5 * fc
        rotor = j.armature if j.armature > 0.0 else 0.01
        compliance = None
        ratio = None
        if j.name in harmonic_drive_joints:
            e = effort or 100.0
            compliance = JointCompliance(
                "harmonic_drive",
                (45.0 * e, 73.0 * e, 87.0 * e),
                (0.05 * e, 0.17 * e),
                damping_nms=0.013 * e,
            )
            ratio = 100.0
            rotor = max(rotor, 0.2)
        s0 = 1.0e4 * fc
        friction = LuGreFriction(
            coulomb_nm=fc,
            static_nm=1.3 * fc,
            stribeck_rad_s=0.05,
            viscous_nms=visc,
            bristle_nm_per_rad=s0,
            bristle_damping_nms=critically_damped_bristles(s0, rotor),
        )
        out.append(JointDrive(j.name, rotor, friction, compliance, gear_ratio=ratio))
    return out


def simulate_drives(
    robot: RobotModel,
    drives: Sequence[JointDrive],
    controller: Controller,
    *,
    q0: FloatArray,
    duration_s: float,
    dt_s: float,
    payload_kg: float = 0.0,
    tool_link: str | None = None,
    max_substeps: int = 400,
    deadline: float | None = None,
) -> DriveRun:
    """Run the robot with its drives under ``controller(t, q, qd, motor, motor_d) -> tau_in``.

    The link side is the rigid-body dynamics of the robot without its joint armature, damping
    and friction (the drives hold those); the mass matrix and the bias forces are taken at each
    control step and held over its sub-steps, which resolve the transmission springs and the
    bristles. Joints without a drive are driven directly by ``tau_in``.

    ``deadline`` (a ``time.monotonic()`` value) stops the run with :class:`SimulationOutOfTime`
    once it passes, rather than returning a run cut short.
    """
    import time

    import torch

    from piginot.robotics.rigid_body import KinematicTree

    if not math.isfinite(dt_s) or dt_s <= 0.0:
        raise ValueError("dt_s must be positive")
    if not math.isfinite(duration_s) or duration_s <= 0.0:
        raise ValueError("duration_s must be positive")
    order = ordered_drives(robot, drives)
    bare = bare_model(robot)
    tree = KinematicTree(bare, payload_link=tool_link or robot.default_tool_link())
    tree.check_dynamics_ready()
    n = tree.n
    q: FloatArray = np.asarray(q0, dtype=np.float64).reshape(n).copy()
    qd: FloatArray = np.zeros(n)
    motor: FloatArray = q.copy()
    motor_d: FloatArray = np.zeros(n)
    z: FloatArray = np.zeros(n)
    h: FloatArray = np.zeros(n)
    rotor = np.array([0.0 if d is None else d.rotor_inertia_kgm2 for d in order])
    compliant = np.array([d is not None and d.compliance is not None for d in order])
    rigid = ~compliant
    steps = int(round(duration_s / dt_s))
    out_q = np.zeros((steps + 1, n))
    out_qd = np.zeros_like(out_q)
    out_m = np.zeros_like(out_q)
    out_tau = np.zeros_like(out_q)
    out_tj = np.zeros_like(out_q)
    out_q[0], out_m[0] = q, motor
    payload = torch.tensor([payload_kg], dtype=torch.float64)

    fric = _FrictionArrays.of(order)
    comp = _ComplianceArrays.of(order)

    for i in range(steps):
        if deadline is not None and i % 50 == 0 and time.monotonic() > deadline:
            raise SimulationOutOfTime(
                f"the simulation reached {i * dt_s:.1f} s of {duration_s:.1f} s before its "
                "time ran out"
            )
        t_now = i * dt_s
        tau_in = np.asarray(
            controller(t_now, q, qd, motor, motor_d), dtype=np.float64
        ).reshape(n)
        with torch.no_grad():
            qt = torch.from_numpy(q)[None]
            qdt = torch.from_numpy(qd)[None]
            m_mat = tree.mass_matrix(qt, payload_kg=payload)[0].numpy()
            bias = tree.bias_forces(qt, qdt, payload_kg=payload)[0].numpy()
        lhs = m_mat + np.diag(np.where(rigid, rotor, 0.0))
        chol = np.linalg.cholesky(lhs)
        n_sub = min(max_substeps, stable_substeps(order, np.diag(m_mat), dt_s))
        dt = dt_s / n_sub
        # The transmitted torque at the sample itself (the hysteresis state is not advanced).
        _, tj_now = comp.step(motor - q, motor_d - qd, h, 0.0)
        out_tj[i] = np.where(compliant, tj_now, np.nan)
        for _ in range(n_sub):
            # Friction acts on the motor side: on the joint itself when it is rigid.
            v_fric = np.where(rigid, qd, motor_d)
            z, f_fric = fric.step(z, v_fric, dt)
            h, tj_c = comp.step(motor - q, motor_d - qd, h, dt)
            tj = np.where(compliant, tj_c, tau_in - f_fric)
            rhs = tj - bias
            qdd = np.linalg.solve(chol.T, np.linalg.solve(chol, rhs))
            with np.errstate(divide="ignore", invalid="ignore"):
                mdd = np.where(
                    compliant,
                    (tau_in - f_fric - tj_c) / np.where(rotor > 0, rotor, 1.0),
                    qdd,
                )
            qd = qd + dt * qdd
            motor_d = np.where(compliant, motor_d + dt * mdd, qd)
            q = q + dt * qd
            motor = np.where(compliant, motor + dt * motor_d, q)
        if not (np.all(np.isfinite(q)) and np.all(np.isfinite(motor))):
            raise FloatingPointError(
                f"the drive simulation diverged at t = {t_now:.3f} s; check the drive values"
            )
        out_q[i + 1], out_qd[i + 1], out_m[i + 1] = q, qd, motor
        out_tau[i] = tau_in
    out_tau[-1] = out_tau[-2]
    _, tj_end = comp.step(motor - q, motor_d - qd, h, 0.0)
    out_tj[-1] = np.where(compliant, tj_end, np.nan)
    # A rigid joint passes the drive's torque less friction; recorded as the drive torque.
    transmitted = np.asarray(
        np.where(compliant[None, :], out_tj, out_tau), dtype=np.float64
    )
    return DriveRun(
        time_s=np.arange(steps + 1) * dt_s,
        q=out_q,
        qd=out_qd,
        motor=out_m,
        tau_in=out_tau,
        tau_transmitted=transmitted,
    )


# --- excitation -------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Excitation:
    """Reference joint positions (rad or m) at ``sample_rate_hz``, one column per joint."""

    joints: tuple[str, ...]
    time_s: FloatArray
    q_ref: FloatArray
    qd_ref: FloatArray
    centre: FloatArray
    amplitude: FloatArray
    period_s: float
    harmonics: tuple[int, ...]

    def csv_text(self, units: Sequence[str]) -> str:
        header = ["time_s"] + [
            f"q_ref_{j}_{'m' if u == 'mm' else 'rad'}"
            for j, u in zip(self.joints, units, strict=True)
        ]
        rows = [",".join(header)]
        for k, t in enumerate(self.time_s):
            rows.append(",".join([f"{t:.6f}"] + [f"{v:.9g}" for v in self.q_ref[k]]))
        return "\n".join(rows) + "\n"


def design_excitation(
    robot: RobotModel,
    *,
    centre: FloatArray | None = None,
    amplitude_fraction: float = 0.3,
    max_velocity_fraction: float = 0.5,
    period_s: float = 10.0,
    periods: int = 2,
    harmonics: Sequence[int] = (1, 2, 3, 5, 7, 9),
    sample_rate_hz: float = 500.0,
    ramp_s: float = 1.0,
    unload: Sequence[str] = (),
    tool_link: str | None = None,
) -> Excitation:
    """A periodic multi-sine per joint (Schroeder phases, so its peak stays low) around
    ``centre`` (default: the middle of each joint's range, or home), inside the joint limits
    and below a share of each velocity limit. Joints get the harmonics in turn shifted by one,
    so no two joints share their frequency content. It fades in and out over ``ramp_s``.

    Each joint named in ``unload`` is centred instead where gravity hardly loads it (the
    other joints at their centre), so its transmission's torque crosses zero during the run:
    that is where free play and the softest stiffness range of a harmonic drive show.
    """
    if not 0.0 < amplitude_fraction <= 0.5:
        raise ValueError("amplitude_fraction must lie in (0, 0.5]")
    if not 0.0 < max_velocity_fraction <= 1.0:
        raise ValueError("max_velocity_fraction must lie in (0, 1]")
    if period_s <= 0.0 or periods < 1 or sample_rate_hz < 50.0:
        raise ValueError(
            "period_s must be positive, periods at least 1, sample_rate_hz at least 50"
        )
    if not harmonics or min(harmonics) < 1:
        raise ValueError("harmonics must be positive whole numbers")
    moving = robot.moving_joints
    n = len(moving)
    if n == 0:
        raise ValueError("the robot has no moving joints")
    lo, hi = robot.joint_limits()
    home = robot.home_configuration()
    c: FloatArray = np.zeros(n)
    amp: FloatArray = np.zeros(n)
    for k, j in enumerate(moving):
        lo_k, hi_k = float(lo[k]), float(hi[k])
        bounded = math.isfinite(lo_k) and math.isfinite(hi_k)
        span = (
            (hi_k - lo_k)
            if bounded
            else (2.0 * math.pi if j.kind != "prismatic" else 0.2)
        )
        c[k] = 0.5 * (lo_k + hi_k) if bounded else float(home[k])
        amp[k] = amplitude_fraction * span
    if centre is not None:
        c = np.asarray(centre, dtype=np.float64).reshape(n)
        for k in range(n):
            if math.isfinite(float(lo[k])):
                amp[k] = min(amp[k], c[k] - float(lo[k]))
            if math.isfinite(float(hi[k])):
                amp[k] = min(amp[k], float(hi[k]) - c[k])
        if np.any(amp <= 0.0):
            raise ValueError(
                "the centre of the excitation must lie inside the joint limits"
            )
    names = [j.name for j in moving]
    unknown = sorted(set(unload) - set(names))
    if unknown:
        raise ValueError(f"the robot has no moving joint {', '.join(unknown)}")
    if unload:
        c, amp = _unloaded_centre(
            robot, c, amp, [names.index(u) for u in unload], tool_link
        )
    duration = period_s * periods + 2.0 * ramp_s
    t = np.arange(int(round(duration * sample_rate_hz)) + 1) / sample_rate_hz
    ramp = max(ramp_s, 1e-9)
    rising = t < duration - t
    frac = np.minimum(t, duration - t) / ramp
    inside = frac < 1.0
    frac = np.clip(frac, 0.0, 1.0)
    window = 0.5 - 0.5 * np.cos(np.pi * frac)
    # Its exact rate, so the reference starts and ends at rest.
    dwin = np.where(
        inside,
        0.5 * np.pi * np.sin(np.pi * frac) * np.where(rising, 1.0, -1.0) / ramp,
        0.0,
    )
    w0 = 2.0 * math.pi / period_s
    q_ref = np.zeros((t.size, n))
    qd_ref = np.zeros_like(q_ref)
    hs = tuple(int(v) for v in harmonics)
    for k, j in enumerate(moving):
        mine = [h_ + k for h_ in hs]
        m = len(mine)
        phases = [-math.pi * i * (i + 1) / m for i in range(m)]
        shape = np.zeros_like(t)
        dshape = np.zeros_like(t)
        for hk, ph in zip(mine, phases, strict=True):
            shape += np.sin(hk * w0 * (t - ramp_s) + ph)
            dshape += hk * w0 * np.cos(hk * w0 * (t - ramp_s) + ph)
        peak = float(np.max(np.abs(shape)))
        a = amp[k] / peak
        vmax = (
            j.velocity_limit or (math.pi if j.kind != "prismatic" else 0.5)
        ) * max_velocity_fraction
        dpeak = float(np.max(np.abs(dshape))) * a
        if dpeak > vmax:
            a *= vmax / dpeak
        amp[k] = a * peak
        q_ref[:, k] = c[k] + a * window * shape
        qd_ref[:, k] = a * (window * dshape + dwin * shape)
    return Excitation(
        joints=tuple(j.name for j in moving),
        time_s=t,
        q_ref=q_ref,
        qd_ref=qd_ref,
        centre=c,
        amplitude=amp,
        period_s=float(period_s),
        harmonics=hs,
    )


def _unloaded_centre(
    robot: RobotModel,
    centre: NDArray[np.float64],
    amp: NDArray[np.float64],
    joints: Sequence[int],
    tool_link: str | None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Move each listed joint's centre to where its gravity torque is smallest across its
    range (scanned with the other joints held), and keep its amplitude inside the limits."""
    import torch

    from piginot.robotics.rigid_body import KinematicTree

    tree = KinematicTree(robot, payload_link=tool_link or robot.default_tool_link())
    lo, hi = robot.joint_limits()
    c = centre.copy()
    a = amp.copy()
    for k in joints:
        span_lo = float(lo[k]) if math.isfinite(float(lo[k])) else c[k] - math.pi
        span_hi = float(hi[k]) if math.isfinite(float(hi[k])) else c[k] + math.pi
        # Stay a fifth of the amplitude inside the limits so the run still moves.
        margin = 0.2 * a[k]
        grid = np.linspace(span_lo + margin, span_hi - margin, 121)
        qs = np.repeat(c[None, :], grid.size, axis=0)
        qs[:, k] = grid
        with torch.no_grad():
            g = tree.gravity_torques(torch.from_numpy(qs)).numpy()[:, k]
        c[k] = float(grid[int(np.argmin(np.abs(g)))])
        room = min(c[k] - span_lo, span_hi - c[k])
        a[k] = min(a[k], room)
    return c, a


def tracking_controller(
    robot: RobotModel,
    excitation: Excitation,
    *,
    drives: Sequence[JointDrive] = (),
    bandwidth_hz: float = 8.0,
    tool_link: str | None = None,
) -> Controller:
    """What a robot's own position controller does on an identification run: gravity along the
    reference path and the reference acceleration times each joint's inertia (link and rotor)
    as feed-forward, plus PID on the motor-side position. Gains from the bandwidth and the inertia
    at the centre of the excitation."""
    import torch

    from piginot.robotics.rigid_body import KinematicTree

    tree = KinematicTree(robot, payload_link=tool_link or robot.default_tool_link())
    with torch.no_grad():
        m0 = tree.mass_matrix(torch.from_numpy(excitation.centre)[None])[0].numpy()
    order = ordered_drives(robot, drives)
    rotor = np.array([0.0 if d is None else d.rotor_inertia_kgm2 for d in order])
    inertia = np.diag(m0) + rotor
    wn = 2.0 * math.pi * bandwidth_hz
    kp = inertia * wn * wn
    kd = 2.0 * inertia * wn
    # A torque held over one sample: keep each loop stable on the inertia the motor feels
    # first (its rotor alone behind a compliant transmission).
    t_ref = excitation.time_s
    dt_c = float(t_ref[1] - t_ref[0])
    compliant = np.array([d is not None and d.compliance is not None for d in order])
    # A rigid joint feels the inertia left when the other joints give way, 1 / (M^-1)_kk,
    # which coupling makes smaller than M_kk; take its least value along the path.
    pick = np.unique(np.linspace(0, excitation.q_ref.shape[0] - 1, 24).astype(int))
    with torch.no_grad():
        m_path = tree.mass_matrix(torch.from_numpy(excitation.q_ref[pick])).numpy()
    m_path = m_path + np.diag(rotor)[None]
    apparent = np.min(
        1.0 / np.diagonal(np.linalg.inv(m_path), axis1=-2, axis2=-1), axis=0
    )
    felt = np.where(compliant, rotor, apparent)
    kd = np.minimum(kd, 0.5 * felt / dt_c)
    kp = np.minimum(kp, 0.25 * felt / (dt_c * dt_c))
    ki = kp * wn / 4.0
    qdd_ref = np.gradient(excitation.qd_ref, t_ref, axis=0)
    # Gravity along the reference path, all at once (a feed-forward on the desired path).
    with torch.no_grad():
        g_ref = tree.gravity_torques(torch.from_numpy(excitation.q_ref)).numpy()
    last_t = [0.0]
    integral = np.zeros(len(order))

    def control(
        t: float, q: FloatArray, qd: FloatArray, motor: FloatArray, motor_d: FloatArray
    ) -> FloatArray:
        k = int(np.clip(np.searchsorted(t_ref, t), 0, t_ref.size - 1))
        g = g_ref[k]
        e = excitation.q_ref[k] - motor
        ed = excitation.qd_ref[k] - motor_d
        dt = max(t - last_t[0], 0.0)
        last_t[0] = t
        integral[:] += e * dt
        tau = g + inertia * qdd_ref[k] + kp * e + kd * ed + ki * integral
        return np.asarray(tau, dtype=np.float64)

    return control


__all__ = (
    "COMPLIANCE_KINDS",
    "SimulationOutOfTime",
    "example_drives",
    "DRIVES_SCHEMA",
    "DriveRun",
    "Excitation",
    "JointCompliance",
    "JointDrive",
    "LuGreFriction",
    "bare_model",
    "critically_damped_bristles",
    "design_excitation",
    "drives_document",
    "drives_from_document",
    "ordered_drives",
    "simulate_drives",
    "stable_substeps",
    "tracking_controller",
    "with_rigid_equivalents",
)
