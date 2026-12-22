"""Actuator thermal twin: how hot each joint's motor gets when the robot repeats a run.

A joint that is strong enough for a motion can still be too weak to keep repeating it: the copper
loss of its motor grows with the square of the torque, and the winding fails or the drive shuts
down when it gets too hot. Per joint, a :class:`MotorThermal` holds a two-node network, the form
motor datasheets use:

* the **winding** (heat capacity ``C_w``) takes the copper loss ``k tau^2 (1 + a (T_w - 25))``,
  where ``tau`` is the drive torque on the joint side, ``k = R / (N K_t)^2`` comes from the
  winding resistance, the torque constant and the gear ratio, and ``a`` is copper's 0.39 % per K;
* the **housing** with the gearbox (``C_h``) takes the friction loss of the joint, from the
  friction fitted by :mod:`piginot.identify.joint_drives` or the robot file's own;
* heat flows from the winding to the housing through ``R_wh`` and on to the air through ``R_ha``.

One run of the robot (a :class:`HeatCycle`) is repeated, with an optional rest in between. The
network is linear in the two temperatures even with the copper term, so a whole cycle is one
affine map of the temperatures at its start, built from exact steps (matrix exponentials). The
map gives the temperatures after any number of cycles, the temperature the joint settles at, and
whether it settles at all: with enough torque the rising resistance feeds itself and the winding
runs away.

:func:`motor_heat_report` turns that into the answer a user needs: does every motor stay below its
limit, which one gives up first and when, and how long a rest makes the cycle sustainable. The
verdict is fail-closed: motors with made-up example values, motors without thermal values and a
limit inside the fit's own spread are ``REFUSED``, not passed.

Not modelled: heat passed from one joint to the next through the links, iron losses, the gearbox's
load-dependent losses, the magnets' weakening with temperature, and changing air flow. A fit to a
log (:mod:`piginot.identify.motor_thermal`) absorbs part of them for motions like the logged one.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Final, Literal

import numpy as np
from numpy.typing import NDArray

from piginot.robotics.drivetrain import (
    JointDrive,
    LuGreFriction,
    critically_damped_bristles,
    ordered_drives,
)
from piginot.robotics.robot_model import RobotModel

FloatArray = NDArray[np.float64]
MotorSource = Literal["example", "datasheet", "fitted", "fitted_simulated"]
FrictionInTorque = Literal["all", "viscous", "none"]
Playback = Literal["repeat", "there_and_back"]
Verdict = Literal["PASS", "FAIL", "REFUSED"]

MOTORS_SCHEMA: Final = "formamech.actuator-thermal-v1"
MOTOR_HEAT_SCHEMA: Final = "formamech.motor-heat-v1"
MOTOR_SOURCES: Final = ("example", "datasheet", "fitted", "fitted_simulated")
FRICTION_IN_TORQUE: Final = ("all", "viscous", "none")
FRICTION_IN_SIMULATED_TORQUE: Final[FrictionInTorque] = "all"
"""The friction a torque recorded from FormaMech's own simulations works against: the damping and
the Coulomb friction of the robot file both act in them, so the heat check adds nothing. Logs
written before Coulomb friction acted there say "viscous" and keep that meaning."""
THERMAL_NAMES: Final = (
    "winding_j_per_k",
    "winding_housing_k_per_w",
    "housing_j_per_k",
    "housing_ambient_k_per_w",
)
COPPER_ALPHA_PER_K: Final = 0.0039
"""Rise of copper's resistance per kelvin, from its value at 25 C (the datasheets' convention)."""
REFERENCE_C: Final = 25.0
DEFAULT_MAX_WINDING_C: Final = 120.0
STANDSTILL_RAD_S: Final = 1.0e-3
"""Below this speed a joint counts as standing still: it has no friction loss."""
MAX_CYCLES: Final = 20_000
CHART_POINTS: Final = 240
_Z90: Final = 1.645


def _positive(value: float, label: str) -> float:
    v = float(value)
    if not (math.isfinite(v) and v > 0.0):
        raise ValueError(f"{label} must be positive and finite")
    return v


def copper_loss_w_per_nm2(
    winding_resistance_ohm: float, torque_constant_nm_per_a: float, gear_ratio: float
) -> float:
    """Copper loss at 25 C per squared joint torque, ``R / (N K_t)^2``, W/(N m)^2."""
    r = _positive(winding_resistance_ohm, "winding_resistance_ohm")
    kt = _positive(torque_constant_nm_per_a, "torque_constant_nm_per_a")
    n = _positive(gear_ratio, "gear_ratio")
    return r / (n * kt) ** 2


@dataclass(frozen=True, slots=True)
class MotorThermal:
    """The motor of one joint: its copper loss, its two-node thermal network and its limit.

    The four thermal values may be missing (``None``) until a datasheet or a fit gives them.
    ``log_covariance`` is the fit's covariance of the logarithms of the four, in the order of
    :data:`THERMAL_NAMES`; ``hottest_logged_c`` is how warm the winding got in the fitted log.
    """

    joint: str
    copper_loss_w_per_nm2: float
    max_winding_c: float = DEFAULT_MAX_WINDING_C
    winding_j_per_k: float | None = None
    winding_housing_k_per_w: float | None = None
    housing_j_per_k: float | None = None
    housing_ambient_k_per_w: float | None = None
    source: MotorSource = "datasheet"
    winding_resistance_ohm: float | None = None
    torque_constant_nm_per_a: float | None = None
    gear_ratio: float | None = None
    log_covariance: tuple[tuple[float, ...], ...] | None = None
    hottest_logged_c: float | None = None
    fit_receipt_sha256: str | None = None

    def __post_init__(self) -> None:
        if not self.joint.strip():
            raise ValueError("a motor needs the name of its joint")
        _positive(self.copper_loss_w_per_nm2, "copper_loss_w_per_nm2")
        if not math.isfinite(self.max_winding_c):
            raise ValueError("max_winding_c must be finite")
        for name in THERMAL_NAMES:
            v = getattr(self, name)
            if v is not None:
                _positive(v, name)
        if self.source not in MOTOR_SOURCES:
            raise ValueError(f"source must be one of {', '.join(MOTOR_SOURCES)}")
        if self.log_covariance is not None:
            cov = np.asarray(self.log_covariance, dtype=np.float64)
            if cov.shape != (4, 4) or not np.all(np.isfinite(cov)):
                raise ValueError("log_covariance must be a finite 4 x 4 matrix")

    @property
    def thermal(self) -> tuple[float, float, float, float] | None:
        """``(C_w, R_wh, C_h, R_ha)``, or ``None`` while one of them is missing."""
        c_w, r_wh = self.winding_j_per_k, self.winding_housing_k_per_w
        c_h, r_ha = self.housing_j_per_k, self.housing_ambient_k_per_w
        if c_w is None or r_wh is None or c_h is None or r_ha is None:
            return None
        return (c_w, r_wh, c_h, r_ha)

    @property
    def made_up(self) -> bool:
        """Whether any of it comes from example values rather than a datasheet or a real log."""
        return self.source in ("example", "fitted_simulated")

    def document(self) -> dict[str, Any]:
        return {
            "joint": self.joint,
            "source": self.source,
            "copper_loss_w_per_nm2": self.copper_loss_w_per_nm2,
            "winding_resistance_ohm": self.winding_resistance_ohm,
            "torque_constant_nm_per_a": self.torque_constant_nm_per_a,
            "gear_ratio": self.gear_ratio,
            **{name: getattr(self, name) for name in THERMAL_NAMES},
            "max_winding_c": self.max_winding_c,
            "log_covariance": None
            if self.log_covariance is None
            else [list(r) for r in self.log_covariance],
            "hottest_logged_c": self.hottest_logged_c,
            "fit_receipt_sha256": self.fit_receipt_sha256,
        }

    @staticmethod
    def from_document(doc: Mapping[str, Any]) -> MotorThermal:
        def opt(key: str) -> float | None:
            return None if doc.get(key) is None else float(doc[key])

        cov = doc.get("log_covariance")
        source = str(doc["source"])
        if source not in MOTOR_SOURCES:
            raise ValueError(f"source must be one of {', '.join(MOTOR_SOURCES)}")
        return MotorThermal(
            joint=str(doc["joint"]),
            copper_loss_w_per_nm2=float(doc["copper_loss_w_per_nm2"]),
            max_winding_c=float(doc["max_winding_c"]),
            winding_j_per_k=opt("winding_j_per_k"),
            winding_housing_k_per_w=opt("winding_housing_k_per_w"),
            housing_j_per_k=opt("housing_j_per_k"),
            housing_ambient_k_per_w=opt("housing_ambient_k_per_w"),
            source=source,  # type: ignore[arg-type]
            winding_resistance_ohm=opt("winding_resistance_ohm"),
            torque_constant_nm_per_a=opt("torque_constant_nm_per_a"),
            gear_ratio=opt("gear_ratio"),
            log_covariance=None
            if cov is None
            else tuple(tuple(float(v) for v in r) for r in cov),
            hottest_logged_c=opt("hottest_logged_c"),
            fit_receipt_sha256=None
            if doc.get("fit_receipt_sha256") is None
            else str(doc["fit_receipt_sha256"]),
        )


def motors_document(robot: str, motors: Sequence[MotorThermal]) -> dict[str, Any]:
    return {
        "schema": MOTORS_SCHEMA,
        "robot": robot,
        "motors": [m.document() for m in motors],
    }


def motors_from_document(doc: Mapping[str, Any]) -> list[MotorThermal]:
    if doc.get("schema") != MOTORS_SCHEMA:
        raise ValueError(
            f"expected schema {MOTORS_SCHEMA!r}, got {doc.get('schema')!r}"
        )
    return [MotorThermal.from_document(m) for m in doc["motors"]]


def datasheet_motor(joint: str, values: Mapping[str, Any]) -> MotorThermal:
    """A joint's motor from datasheet values.

    The copper loss comes from the winding resistance, torque constant and gear ratio, or is given
    directly as ``copper_loss_w_per_nm2`` (the electrical power that holds a torque at standstill,
    over the torque squared). The heat capacities may be given as such or as the thermal time
    constants datasheets list: ``winding_time_constant_s = C_w R_wh`` and
    ``housing_time_constant_s = C_h R_ha``.
    """
    electrical = ("winding_resistance_ohm", "torque_constant_nm_per_a", "gear_ratio")
    given = [k for k in electrical if values.get(k) is not None]
    direct = values.get("copper_loss_w_per_nm2")
    if direct is None and len(given) < 3:
        missing = ", ".join(k for k in electrical if k not in given)
        raise ValueError(
            f"the motor of joint {joint!r} needs its copper loss: give {missing} as well, or "
            "copper_loss_w_per_nm2 (the electrical power that holds a torque still, over the "
            "torque squared)"
        )
    if direct is not None and len(given) == 3:
        raise ValueError(
            f"the motor of joint {joint!r} has its copper loss twice: give either "
            "copper_loss_w_per_nm2 or the winding resistance, torque constant and gear ratio"
        )
    loss = (
        _positive(direct, "copper_loss_w_per_nm2")
        if direct is not None
        else copper_loss_w_per_nm2(*(float(values[k]) for k in electrical))
    )

    def capacity(name: str, tau_name: str, resistance_name: str) -> float | None:
        c, tau = values.get(name), values.get(tau_name)
        if c is not None and tau is not None:
            raise ValueError(
                f"the motor of joint {joint!r}: give {name} or {tau_name}, not both"
            )
        if tau is None:
            return None if c is None else float(c)
        r = values.get(resistance_name)
        if r is None:
            raise ValueError(
                f"the motor of joint {joint!r}: {tau_name} needs {resistance_name} as well"
            )
        return _positive(tau, tau_name) / _positive(r, resistance_name)

    def opt(key: str) -> float | None:
        return None if values.get(key) is None else float(values[key])

    return MotorThermal(
        joint=joint,
        copper_loss_w_per_nm2=loss,
        max_winding_c=float(values.get("max_winding_c", DEFAULT_MAX_WINDING_C)),
        winding_j_per_k=capacity(
            "winding_j_per_k", "winding_time_constant_s", "winding_housing_k_per_w"
        ),
        winding_housing_k_per_w=opt("winding_housing_k_per_w"),
        housing_j_per_k=capacity(
            "housing_j_per_k", "housing_time_constant_s", "housing_ambient_k_per_w"
        ),
        housing_ambient_k_per_w=opt("housing_ambient_k_per_w"),
        source="datasheet",
        winding_resistance_ohm=opt("winding_resistance_ohm"),
        torque_constant_nm_per_a=opt("torque_constant_nm_per_a"),
        gear_ratio=opt("gear_ratio"),
    )


def example_motors(robot: RobotModel) -> list[MotorThermal]:
    """A made-up motor per moving joint, to try the heat check without a datasheet.

    Each can hold a third of its joint's effort limit (100 N m without one) for ever in 25 C air
    with its winding at 120 C. The thermal values scale with the effort limit from a 100 N m
    joint with a winding of 60 J/K behind 0.5 K/W and a housing of 900 J/K behind 1.5 K/W: heat
    capacity in proportion, resistance with the power -2/3 (surface against volume). These are no
    real motor's values.
    """
    out: list[MotorThermal] = []
    for j in robot.moving_joints:
        effort = (
            float(j.effort_limit)
            if j.effort_limit and math.isfinite(j.effort_limit)
            else 100.0
        )
        size = effort / 100.0
        r_wh, r_ha = 0.5 * size ** (-2.0 / 3.0), 1.5 * size ** (-2.0 / 3.0)
        rise = DEFAULT_MAX_WINDING_C - REFERENCE_C
        hot = 1.0 + COPPER_ALPHA_PER_K * rise
        loss = rise / ((r_wh + r_ha) * hot * (effort / 3.0) ** 2)
        out.append(
            MotorThermal(
                joint=j.name,
                copper_loss_w_per_nm2=loss,
                winding_j_per_k=60.0 * size,
                winding_housing_k_per_w=r_wh,
                housing_j_per_k=900.0 * size,
                housing_ambient_k_per_w=r_ha,
                source="example",
            )
        )
    return out


# --- the heat of a run ------------------------------------------------------------------------


def joint_frictions(
    robot: RobotModel, drives: Sequence[JointDrive] = ()
) -> dict[str, tuple[LuGreFriction, str]]:
    """Each moving joint's friction and where it is from: the fitted drive, or the robot file."""
    out: dict[str, tuple[LuGreFriction, str]] = {}
    for j, d in zip(robot.moving_joints, ordered_drives(robot, drives), strict=True):
        if d is not None:
            out[j.name] = (d.friction, "fitted drive")
            continue
        stiffness = 1.0e4 * max(j.friction, 1.0e-3)
        out[j.name] = (
            LuGreFriction(
                coulomb_nm=j.friction,
                static_nm=j.friction,
                stribeck_rad_s=0.05,
                viscous_nms=j.damping,
                bristle_nm_per_rad=stiffness,
                bristle_damping_nms=critically_damped_bristles(stiffness, j.armature),
            ),
            "robot file" if j.friction > 0.0 or j.damping > 0.0 else "none",
        )
    return out


@dataclass(frozen=True, slots=True)
class HeatCycle:
    """The heat sources of one run, averaged over bins: squared motor torque and friction loss."""

    joints: tuple[str, ...]
    dt_s: FloatArray  # (m,)
    torque_sq: FloatArray  # (m, n), (N m)^2, or N^2 for a slider
    friction_w: FloatArray  # (m, n)
    playback: Playback = "repeat"

    @property
    def duration_s(self) -> float:
        return float(self.dt_s.sum())

    def rms_torque(self) -> FloatArray:
        w = self.dt_s[:, None]
        return np.asarray(
            np.sqrt((self.torque_sq * w).sum(axis=0) / self.duration_s),
            dtype=np.float64,
        )

    def with_rest(self, rest_s: float, held_sq: FloatArray) -> HeatCycle:
        """The cycle with a rest at standstill where the run ends, holding these squared torques.

        A run played there and back rests at its far end, before it goes back.
        """
        if rest_s <= 0.0:
            return self
        at = self.dt_s.size
        if self.playback == "there_and_back":
            at //= 2
        return replace(
            self,
            dt_s=np.insert(self.dt_s, at, float(rest_s)),
            torque_sq=np.insert(self.torque_sq, at, held_sq, axis=0),
            friction_w=np.insert(self.friction_w, at, 0.0, axis=0),
        )


def joint_speed(
    time_s: FloatArray, q: FloatArray, *, span_s: float = 0.04
) -> FloatArray:
    """Joint speeds from logged positions ``(T, n)``, over ``span_s`` so that noise stays out."""
    from scipy.signal import savgol_filter  # type: ignore[import-untyped]

    dt = float(np.median(np.diff(time_s)))
    window = int(round(span_s / dt)) | 1
    if window < 5 or time_s.size < window:
        return np.asarray(np.gradient(q, time_s, axis=0), dtype=np.float64)
    return np.asarray(
        savgol_filter(q, window, 2, deriv=1, delta=dt, axis=0), dtype=np.float64
    )


def held_torque_sq(
    time_s: FloatArray, tau_motor: FloatArray, *, last_s: float = 0.1
) -> FloatArray:
    """The squared torque that holds the pose a run ends in, from its last tenth of a second."""
    tail = time_s >= float(time_s[-1]) - last_s
    return np.asarray(np.mean(tau_motor[tail], axis=0) ** 2, dtype=np.float64)


def motor_torque(
    tau: FloatArray,
    speed: FloatArray,
    frictions: Sequence[LuGreFriction],
    friction_in_torque: FrictionInTorque,
) -> tuple[FloatArray, FloatArray]:
    """The torque the motors make and the joints' friction, from a run's recorded torque.

    A measured drive torque, and one from FormaMech's own runs, includes all friction the motor
    works against. Another simulation may leave out Coulomb friction, or all of it; that part is
    added. Returns ``(motor torque, friction torque)``, both ``(T, n)``.
    """
    if friction_in_torque not in FRICTION_IN_TORQUE:
        raise ValueError(
            f"friction_in_torque must be one of {', '.join(FRICTION_IN_TORQUE)}"
        )
    slides = np.abs(speed) > STANDSTILL_RAD_S
    friction = np.zeros_like(speed)
    viscous = np.zeros_like(speed)
    for k, f in enumerate(frictions):
        friction[:, k] = np.where(slides[:, k], f.steady(speed[:, k]), 0.0)
        viscous[:, k] = f.viscous_nms * speed[:, k]
    if friction_in_torque == "all":
        return np.asarray(tau, dtype=np.float64), friction
    missing = friction if friction_in_torque == "none" else friction - viscous
    return np.asarray(tau + np.where(slides, missing, 0.0)), friction


def _bin_means(time_s: FloatArray, values: FloatArray, edges: FloatArray) -> FloatArray:
    """Time averages of ``values`` (piecewise linear in time) between the edges."""
    dt = np.diff(time_s)[:, None]
    area = np.vstack(
        [
            np.zeros((1, values.shape[1])),
            np.cumsum(0.5 * dt * (values[1:] + values[:-1]), axis=0),
        ]
    )
    at = np.column_stack(
        [np.interp(edges, time_s, area[:, k]) for k in range(values.shape[1])]
    )
    return np.asarray(np.diff(at, axis=0) / np.diff(edges)[:, None], dtype=np.float64)


def heat_cycle(
    joints: Sequence[str],
    time_s: FloatArray,
    tau_motor: FloatArray,
    friction: FloatArray,
    speed: FloatArray,
    *,
    playback: Playback = "repeat",
    bin_s: float = 0.05,
) -> HeatCycle:
    """The heat sources of a run, for repeating it.

    ``there_and_back`` plays the run and then plays it backwards, which brings the robot back to
    the start: at the same pose and acceleration the links need the same torque, and only the
    friction changes sign with the speed.
    """
    t = np.asarray(time_s, dtype=np.float64)
    if t.size < 2:
        raise ValueError("a run needs at least two samples")
    duration = float(t[-1] - t[0])
    bins = max(1, min(2000, int(math.ceil(duration / bin_s))))
    edges = np.linspace(t[0], t[-1], bins + 1)
    loss = np.abs(friction * speed)
    sq = _bin_means(t, tau_motor**2, edges)
    fr = _bin_means(t, loss, edges)
    if playback == "there_and_back":
        back = _bin_means(t, (tau_motor - 2.0 * friction) ** 2, edges)
        sq, fr = np.vstack([sq, back[::-1]]), np.vstack([fr, fr[::-1]])
    dt = np.full(sq.shape[0], duration / bins)
    return HeatCycle(tuple(joints), dt, np.maximum(sq, 0.0), fr, playback)


# --- the network ------------------------------------------------------------------------------


def expm_batch(m: FloatArray) -> FloatArray:
    """Matrix exponentials of a stack of small matrices (scaled Taylor series, squared back)."""
    norm = float(np.max(np.sum(np.abs(m), axis=-1), initial=0.0))
    squarings = max(0, int(math.ceil(math.log2(norm / 0.25)))) if norm > 0.25 else 0
    a = m / 2.0**squarings
    eye = np.broadcast_to(np.eye(m.shape[-1]), m.shape)
    out = eye + a
    term = a
    for k in range(2, 11):
        term = term @ a / k
        out = out + term
    for _ in range(squarings):
        out = out @ out
    return np.asarray(out, dtype=np.float64)


def step_maps(
    dt_s: FloatArray,
    torque_sq: FloatArray,
    friction_w: FloatArray,
    loss: FloatArray,
    theta: FloatArray,
    ambient_c: float,
    ambient_offset_k: FloatArray | None = None,
) -> FloatArray:
    """Exact affine steps of the network, as ``(..., 3, 3)`` matrices on ``(y_w, y_h, 1)``.

    ``y`` are the temperatures above ``ambient_c``. ``theta`` holds ``(C_w, R_wh, C_h, R_ha)`` in
    its last axis; the sources and ``loss`` broadcast against its other axes, and
    ``ambient_offset_k`` is how far the air is from ``ambient_c`` during each step.
    """
    c_w, r_wh, c_h, r_ha = (theta[..., i] for i in range(4))
    heat = loss * torque_sq
    shape = np.broadcast_shapes(heat.shape, c_w.shape, dt_s.shape)
    m = np.zeros((*shape, 3, 3))
    offset = 0.0 if ambient_offset_k is None else ambient_offset_k
    m[..., 0, 0] = (heat * COPPER_ALPHA_PER_K - 1.0 / r_wh) / c_w
    m[..., 0, 1] = 1.0 / (r_wh * c_w)
    m[..., 0, 2] = heat * (1.0 + COPPER_ALPHA_PER_K * (ambient_c - REFERENCE_C)) / c_w
    m[..., 1, 0] = 1.0 / (r_wh * c_h)
    m[..., 1, 1] = -(1.0 / r_wh + 1.0 / r_ha) / c_h
    m[..., 1, 2] = (friction_w + offset / r_ha) / c_h
    return expm_batch(m * dt_s[..., None, None])


@dataclass(frozen=True, slots=True)
class CycleMap:
    """One cycle as an affine map: temperatures at the end of each bin from those at its start."""

    cumulative: FloatArray  # (m, n, 3, 3)
    times_s: FloatArray  # (m,) end of each bin
    ambient_c: float

    @staticmethod
    def of(
        cycle: HeatCycle, loss: FloatArray, theta: FloatArray, ambient_c: float
    ) -> CycleMap:
        steps = step_maps(
            cycle.dt_s[:, None],
            cycle.torque_sq,
            cycle.friction_w,
            loss[None, :],
            theta[None, :, :],
            ambient_c,
        )
        out = np.empty_like(steps)
        out[0] = steps[0]
        for i in range(1, steps.shape[0]):
            out[i] = steps[i] @ out[i - 1]
        return CycleMap(out, np.cumsum(cycle.dt_s), float(ambient_c))

    @property
    def duration_s(self) -> float:
        return float(self.times_s[-1])

    def settles(self) -> NDArray[np.bool_]:
        """Per joint, whether repeating the cycle for ever ends at a finite temperature."""
        a = self.cumulative[-1][:, :2, :2]
        rho = np.max(np.abs(np.linalg.eigvals(a)), axis=-1)
        return np.asarray(rho < 1.0 - 1.0e-12)

    def slowest_time_constant_s(self) -> FloatArray:
        """Per joint, the time constant it approaches its final temperature with (inf: never)."""
        a = self.cumulative[-1][:, :2, :2]
        rho = np.max(np.abs(np.linalg.eigvals(a)), axis=-1)
        with np.errstate(divide="ignore"):
            tau = np.where(rho < 1.0 - 1.0e-12, -self.duration_s / np.log(rho), np.inf)
        return np.asarray(tau, dtype=np.float64)

    def steady_start(self) -> FloatArray:
        """``(n, 3)`` state at the start of a cycle once it repeats itself (inf: never)."""
        g = self.cumulative[-1]
        ok = self.settles()
        out = np.full((g.shape[0], 3), np.inf)
        out[:, 2] = 1.0
        if bool(ok.any()):
            lhs = np.eye(2)[None] - g[ok][:, :2, :2]
            out[ok, :2] = np.linalg.solve(lhs, g[ok][:, :2, 2][..., None])[..., 0]
        return out

    def within(self, start: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Winding and housing temperatures (C) at the end of each bin, ``(m, n)`` each."""
        y = np.einsum("mnij,nj->mni", self.cumulative[:, :, :2, :], start)
        return y[..., 0] + self.ambient_c, y[..., 1] + self.ambient_c

    def peak(self, start: FloatArray) -> FloatArray:
        """Hottest winding (C) over one cycle from ``start``, per joint, its start included."""
        ok = np.all(np.isfinite(start), axis=1)
        out = np.full(start.shape[0], np.inf)
        if bool(ok.any()):
            y = np.einsum("mnj,nj->mn", self.cumulative[:, ok, 0, :], start[ok])
            out[ok] = np.maximum(y.max(axis=0), start[ok, 0]) + self.ambient_c
        return out


@dataclass(frozen=True, slots=True)
class Forecast:
    """The temperatures of a repeated cycle over the time asked."""

    horizon_s: float
    cycles: int
    peak_c: FloatArray  # (n,) hottest winding within the horizon
    time_to_limit_s: (
        FloatArray  # (n,) nan when the limit is not reached within the horizon
    )
    steady_peak_c: (
        FloatArray  # (n,) hottest winding once settled; inf when it runs away
    )
    chart_time_s: FloatArray
    chart_winding_c: FloatArray  # (T, n): the hottest point of each cycle
    chart_housing_c: FloatArray  # (T, n): at the end of each cycle


def forecast(
    cycle: HeatCycle,
    loss: FloatArray,
    theta: FloatArray,
    *,
    ambient_c: float,
    start_c: FloatArray,
    limit_c: FloatArray,
    duration_s: float | None = None,
) -> Forecast:
    """Repeat ``cycle`` from ``start_c`` (``(n, 2)``: winding, housing) and follow the windings.

    Without ``duration_s`` the horizon is ten of the slowest time constants, by when a joint that
    settles is within 0.01 % of its final temperature. A temperature above 1000 C stops the count:
    the motor is long gone.
    """
    cm = CycleMap.of(cycle, loss, theta, ambient_c)
    period = cm.duration_s
    steady = cm.peak(cm.steady_start())
    n = len(cycle.joints)
    if duration_s is None:
        tau = cm.slowest_time_constant_s()
        bare = theta[:, 3] * (theta[:, 0] + theta[:, 2]) + theta[:, 1] * theta[:, 0]
        horizon = 10.0 * float(np.max(np.where(np.isfinite(tau), tau, bare)))
    else:
        horizon = float(duration_s)
    cycles = max(1, int(math.ceil(horizon / period - 1.0e-9)))
    # A short cycle repeated for days: follow every group-th cycle, whose map is a power.
    group = max(1, int(math.ceil(cycles / MAX_CYCLES)))
    jump = np.linalg.matrix_power(cm.cumulative[-1], group)
    x = np.column_stack([np.asarray(start_c) - ambient_c, np.ones(n)])
    winding_rows = cm.cumulative[:, :, 0, :]
    peak = np.asarray(start_c, dtype=np.float64)[:, 0].copy()
    hit = np.where(peak >= limit_c, 0.0, np.nan)
    count = int(math.ceil(cycles / group))
    every = max(1, -(-count // CHART_POINTS))
    times, wind, house = [0.0], [peak.copy()], [np.asarray(start_c)[:, 1].copy()]
    ends = cm.times_s
    for c in range(count):
        t0 = c * group * period
        y = np.einsum("mnj,nj->mn", winding_rows, x) + ambient_c
        inside = t0 + ends <= horizon * (1.0 + 1.0e-9)
        if not bool(inside.any()):
            inside[0] = True
        seen = y[inside]
        top = seen.max(axis=0)
        peak = np.maximum(peak, top)
        new = np.isnan(hit) & (top >= limit_c)
        for k in np.flatnonzero(new):
            i = int(np.argmax(seen[:, k] >= limit_c[k]))
            before = float(seen[i - 1, k]) if i else float(x[k, 0] + ambient_c)
            t_before = float(ends[i - 1]) if i else 0.0
            share = (limit_c[k] - before) / max(float(seen[i, k]) - before, 1.0e-12)
            hit[k] = (
                t0
                + t_before
                + float(np.clip(share, 0.0, 1.0)) * (float(ends[i]) - t_before)
            )
        x = np.einsum("nij,nj->ni", jump, x)
        if c % every == 0 or c == count - 1:
            times.append(min(t0 + period, horizon))
            wind.append(top)
            house.append(x[:, 1] + ambient_c)
        if bool(np.any(x[:, 0] > 1000.0)):
            break
    return Forecast(
        horizon_s=horizon,
        cycles=cycles,
        peak_c=peak,
        time_to_limit_s=hit,
        steady_peak_c=steady,
        chart_time_s=np.asarray(times),
        chart_winding_c=np.asarray(wind),
        chart_housing_c=np.asarray(house),
    )


def continuous_torque(
    loss: FloatArray,
    theta: FloatArray,
    limit_c: FloatArray,
    ambient_c: float,
    friction_w: FloatArray,
) -> FloatArray:
    """The torque each joint can hold for ever with its winding at the limit (0: none at all)."""
    hot = loss * (1.0 + COPPER_ALPHA_PER_K * (limit_c - REFERENCE_C))
    room = limit_c - ambient_c - friction_w * theta[:, 3]
    return np.asarray(
        np.sqrt(np.maximum(room, 0.0) / (hot * (theta[:, 1] + theta[:, 3]))),
        dtype=np.float64,
    )


def _spread_theta(
    cycle: HeatCycle,
    loss: FloatArray,
    theta: FloatArray,
    covariances: Sequence[FloatArray | None],
    ambient_c: float,
    start_c: FloatArray,
    duration_s: float | None,
) -> tuple[FloatArray, FloatArray] | None:
    """The thermal values at the cool and the hot end of the fit's 90 % spread.

    Per fitted joint, the values are moved along the direction in which the hottest temperature
    asked for changes fastest for its likelihood, to 1.645 standard deviations of it (the
    first-order reliability point). ``None`` when no joint has a covariance.
    """
    if all(c is None for c in covariances):
        return None

    def hottest(th: FloatArray) -> FloatArray:
        cm = CycleMap.of(cycle, loss, th, ambient_c)
        if duration_s is None:
            out = cm.peak(cm.steady_start())
        else:
            reps = max(1, int(math.ceil(duration_s / cm.duration_s - 1.0e-9)))
            x = np.column_stack([start_c - ambient_c, np.ones(th.shape[0])])
            g = np.linalg.matrix_power(cm.cumulative[-1], reps - 1)
            out = cm.peak(np.einsum("nij,nj->ni", g, x))
        # A joint that runs away has no final temperature; its spread is taken from the total
        # resistance, which decides how early it gets there.
        return np.where(np.isfinite(out), out, 1.0e3 * (th[:, 1] + th[:, 3]))

    h = 1.0e-3
    grad = np.zeros_like(theta)
    for i in range(4):
        up, down = theta.copy(), theta.copy()
        up[:, i] *= math.exp(h)
        down[:, i] *= math.exp(-h)
        grad[:, i] = (hottest(up) - hottest(down)) / (2.0 * h)
    cool, hot = theta.copy(), theta.copy()
    for k, cov in enumerate(covariances):
        if cov is None:
            continue
        along = cov @ grad[k]
        sd = math.sqrt(max(float(grad[k] @ along), 0.0))
        if sd <= 0.0:
            continue
        shift = np.clip(_Z90 * along / sd, -3.0, 3.0)
        hot[k] = theta[k] * np.exp(shift)
        cool[k] = theta[k] * np.exp(-shift)
    return cool, hot


def rest_for_steady(
    cycle: HeatCycle,
    held_sq: FloatArray,
    loss: FloatArray,
    theta: FloatArray,
    limit_c: FloatArray,
    ambient_c: float,
    *,
    max_rest_s: float,
) -> float | None:
    """The shortest rest in each cycle that keeps every winding below its limit for ever, s.

    ``None`` when even ``max_rest_s`` is not enough (the pose held in the rest, or a single
    cycle, already heats a motor past its limit).
    """

    def holds(rest: float) -> bool:
        cm = CycleMap.of(cycle.with_rest(rest, held_sq), loss, theta, ambient_c)
        return bool(np.all(cm.peak(cm.steady_start()) < limit_c))

    if holds(0.0):
        return 0.0
    if not holds(max_rest_s):
        return None
    lo, hi = 0.0, float(max_rest_s)
    while hi - lo > max(0.01 * hi, 0.05):
        mid = 0.5 * (lo + hi)
        if holds(mid):
            hi = mid
        else:
            lo = mid
    return hi


# --- the answer -------------------------------------------------------------------------------


def _finite(v: float, digits: int = 3) -> float | None:
    return round(float(v), digits) if math.isfinite(v) else None


def _minutes(seconds: float) -> str:
    if seconds < 120.0:
        return f"{seconds:.0f} s"
    if seconds < 7200.0:
        return f"{seconds / 60.0:.0f} min"
    return f"{seconds / 3600.0:.1f} h"


@dataclass(frozen=True, slots=True)
class HeatQuestion:
    """What the robot is asked to do: repeat the run, for how long, in what air, from where."""

    duration_s: float | None = None  # None: for ever
    ambient_c: float = 25.0
    margin_k: float = 10.0
    rest_s: float = 0.0
    rest_holds_pose: bool = False
    start_c: Mapping[str, tuple[float, float]] | None = None  # winding, housing

    def __post_init__(self) -> None:
        if self.duration_s is not None:
            _positive(self.duration_s, "the duration")
        if not (math.isfinite(self.ambient_c) and -60.0 <= self.ambient_c <= 100.0):
            raise ValueError("ambient_c must be between -60 and 100")
        if not (math.isfinite(self.margin_k) and self.margin_k >= 0.0):
            raise ValueError("the margin must be zero or positive")
        if not (math.isfinite(self.rest_s) and self.rest_s >= 0.0):
            raise ValueError("rest_s must be zero or positive")


def motor_heat_report(
    cycle: HeatCycle,
    motors: Mapping[str, MotorThermal],
    question: HeatQuestion,
    *,
    held_sq: FloatArray,
    torque_units: Sequence[str],
    friction_sources: Mapping[str, str],
) -> dict[str, Any]:
    """Can every motor keep repeating the run? Which one gives up first, when, and what helps."""
    names = list(cycle.joints)
    judged = [k for k, j in enumerate(names) if (m := motors.get(j)) and m.thermal]
    missing = [j for k, j in enumerate(names) if k not in judged]
    failed: list[str] = []
    refused: list[str] = []
    warnings: list[str] = []
    if missing:
        refused.append(
            f"no thermal values for {', '.join(missing)}: give them from the motor's datasheet, "
            "or fit them to a warm-up log with robotics.identify_motor_thermal"
        )
    rest_torque = held_sq if question.rest_holds_pose else 0.0 * held_sq
    full = cycle.with_rest(question.rest_s, rest_torque)
    rows: list[dict[str, Any]] = [
        {
            "joint": j,
            "torque_unit": torque_units[k],
            "rms_torque": round(float(full.rms_torque()[k]), 6),
            "friction_source": friction_sources.get(j, "none"),
            "motor_source": motors[j].source if j in motors else None,
            "judged": k in judged,
        }
        for k, j in enumerate(names)
    ]
    doc: dict[str, Any] = {
        "schema": MOTOR_HEAT_SCHEMA,
        "joint_names": names,
        "asked": {
            "duration_s": question.duration_s,
            "ambient_c": question.ambient_c,
            "margin_k": question.margin_k,
            "rest_s": question.rest_s,
            "rest_holds_pose": question.rest_holds_pose,
        },
        "cycle": {
            "run_s": round(cycle.duration_s, 6),
            "cycle_s": round(full.duration_s, 6),
            "playback": cycle.playback,
        },
    }
    first: dict[str, Any] | None = None
    rest: dict[str, Any] | None = None
    series: dict[str, Any] | None = None
    if judged:
        sub = HeatCycle(
            tuple(names[k] for k in judged),
            full.dt_s,
            full.torque_sq[:, judged],
            full.friction_w[:, judged],
            full.playback,
        )
        used = [motors[names[k]] for k in judged]
        loss = np.array([m.copper_loss_w_per_nm2 for m in used])
        theta = np.array([m.thermal for m in used], dtype=np.float64)
        limit = np.array([m.max_winding_c - question.margin_k for m in used])
        if bool(np.any(limit <= question.ambient_c)):
            raise ValueError(
                "a motor's limit less the margin is not above the ambient temperature: check "
                "max_winding_c, the margin and ambient_c"
            )
        given = question.start_c or {}
        unknown = sorted(set(given) - set(names))
        if unknown:
            raise ValueError(
                f"start temperatures for joints not in the run: {', '.join(unknown)}"
            )
        start = np.array(
            [
                given.get(m.joint, (question.ambient_c, question.ambient_c))
                for m in used
            ],
            dtype=np.float64,
        )
        out = forecast(
            sub,
            loss,
            theta,
            ambient_c=question.ambient_c,
            start_c=start,
            limit_c=limit,
            duration_s=question.duration_s,
        )
        spread = _spread_theta(
            sub,
            loss,
            theta,
            [
                None if m.log_covariance is None else np.asarray(m.log_covariance)
                for m in used
            ],
            question.ambient_c,
            start,
            question.duration_s,
        )
        ends = (
            None
            if spread is None
            else [
                forecast(
                    sub,
                    loss,
                    th,
                    ambient_c=question.ambient_c,
                    start_c=start,
                    limit_c=limit,
                    duration_s=question.duration_s,
                )
                for th in spread
            ]
        )
        weight = sub.dt_s / sub.duration_s
        friction_mean = np.asarray(weight @ sub.friction_w)
        cont = continuous_torque(loss, theta, limit, question.ambient_c, friction_mean)
        rms = sub.rms_torque()
        for i, k in enumerate(judged):
            m = used[i]
            for_ever = question.duration_s is None
            peak = float(out.steady_peak_c[i] if for_ever else out.peak_c[i])
            peak = max(peak, float(start[i, 0]))
            t_hit = float(out.time_to_limit_s[i])
            band = None
            t_band = None
            if ends is not None and m.log_covariance is not None:
                tops = [e.steady_peak_c[i] if for_ever else e.peak_c[i] for e in ends]
                band = [_finite(float(v), 2) for v in tops]
                t_band = [_finite(float(e.time_to_limit_s[i]), 1) for e in ends][::-1]
            over = peak >= limit[i]
            state = "over" if over else "within"
            if (
                not over
                and band is not None
                and (band[1] is None or band[1] >= limit[i])
            ):
                state = "too_close"
                refused.append(
                    f"{m.joint}: the winding stays at {peak:.0f} C, but within the spread of "
                    f"its fitted thermal values it may pass {limit[i]:.0f} C; log a longer or "
                    "hotter run to fix them"
                )
            if over:
                runs_away = not math.isfinite(out.steady_peak_c[i])
                failed.append(
                    f"{m.joint}: the winding reaches {limit[i]:.0f} C "
                    + (
                        f"after {_minutes(t_hit)}"
                        if math.isfinite(t_hit)
                        else "in the long run"
                    )
                    + (
                        ", and would never settle: its resistance rises with the heat faster "
                        "than the housing cools it"
                        if runs_away
                        else f"; it would settle at {out.steady_peak_c[i]:.0f} C"
                    )
                )
            if (
                m.hottest_logged_c is not None
                and max(min(peak, limit[i]), 0.0) > m.hottest_logged_c + 20.0
            ):
                warnings.append(
                    f"{m.joint}: its thermal values were fitted up to a winding of "
                    f"{m.hottest_logged_c:.0f} C; what is said beyond that is extrapolated"
                )
            rows[k] |= {
                "state": state,
                "limit_c": round(float(limit[i]), 3),
                "max_winding_c": m.max_winding_c,
                "start_winding_c": round(float(start[i, 0]), 3),
                "peak_winding_c": _finite(peak, 2),
                "peak_winding_band_c": band,
                "steady_winding_c": _finite(float(out.steady_peak_c[i]), 2),
                "time_to_limit_s": _finite(t_hit, 1),
                "time_to_limit_band_s": t_band,
                "continuous_torque": round(float(cont[i]), 6),
                "thermal_load": _finite(float(rms[i] / cont[i]), 4)
                if cont[i] > 0
                else None,
                "copper_w": round(float(loss[i] * rms[i] ** 2), 4),
                "friction_w": round(float(friction_mean[i]), 4),
            }
        times = out.time_to_limit_s
        chart = out
        if bool(np.any(np.isfinite(times))):
            i = int(np.nanargmin(times))
            first = {
                "joint": used[i].joint,
                "time_s": round(float(times[i]), 1),
                "cycles": round(float(times[i]) / full.duration_s, 2),
            }
            # What comes long after a motor is over its limit is of no use on a chart.
            until = max(2.5 * float(times[i]), 20.0 * full.duration_s)
            if until < out.horizon_s:
                chart = forecast(
                    sub,
                    loss,
                    theta,
                    ambient_c=question.ambient_c,
                    start_c=start,
                    limit_c=limit,
                    duration_s=until,
                )
        run_only = HeatCycle(
            sub.joints,
            cycle.dt_s,
            cycle.torque_sq[:, judged],
            cycle.friction_w[:, judged],
            cycle.playback,
        )
        if bool(np.any(out.steady_peak_c >= limit)):
            slow = float(np.max(theta[:, 3] * (theta[:, 0] + theta[:, 2])))
            value = rest_for_steady(
                run_only,
                rest_torque[judged],
                loss,
                theta,
                limit,
                question.ambient_c,
                max_rest_s=max(20.0 * cycle.duration_s, slow),
            )
            rest = {
                # Rounded up: a shorter rest was not shown to be enough.
                "rest_s": None if value is None else math.ceil(100.0 * value) / 100.0,
                "holds_pose": question.rest_holds_pose,
                "note": (
                    "no rest makes it sustainable: one run, or the pose held in the rest, "
                    "already heats a motor past its limit"
                    if value is None
                    else "the shortest rest in each cycle that keeps every motor below its "
                    "limit for as long as you like"
                ),
            }
        hottest_joint = int(
            np.argmax(
                (np.minimum(out.steady_peak_c, 1.0e6) - question.ambient_c)
                / (limit - question.ambient_c)
            )
        )
        doc["hottest_joint"] = used[hottest_joint].joint
        series = {
            "time_s": [round(float(v), 3) for v in chart.chart_time_s],
            "joints": list(sub.joints),
            "winding_c": [
                [round(float(v), 3) for v in chart.chart_winding_c[:, i]]
                for i in range(len(judged))
            ],
            "housing_c": [
                [round(float(v), 3) for v in chart.chart_housing_c[:, i]]
                for i in range(len(judged))
            ],
            "limit_c": [round(float(v), 3) for v in limit],
            "what": "the hottest winding temperature in each cycle, and the housing at its end"
            + (
                "; it ends some time after the first motor passes its limit"
                if chart is not out
                else ""
            ),
        }
        made_up = [m.joint for m in used if m.made_up]
        if made_up:
            refused.append(
                "the motor values of "
                + ("every joint" if len(made_up) == len(names) else ", ".join(made_up))
                + " are made-up examples (or fitted to a simulated log), so this shows how the "
                "check works and says nothing about your motors: give the datasheet's values"
            )
        bare = [m.joint for m in used if m.source == "datasheet"]
        if bare:
            warnings.append(
                f"{', '.join(bare)}: datasheet thermal values hold for the bare motor on its "
                "test flange; built into a robot it cools better or worse. Fit them to a "
                "warm-up log (robotics.identify_motor_thermal) before relying on a close result"
            )
    no_friction = [j for j in names if friction_sources.get(j, "none") == "none"]
    if no_friction:
        warnings.append(
            f"no friction is known for {', '.join(no_friction)}, so its heat is left out: fit "
            "the drives (robotics.identify_joint_drives) to include it"
        )
    if question.rest_s > 0.0 and not question.rest_holds_pose:
        warnings.append(
            "the rest counts as torque-free: the joints are held by brakes or the robot is "
            "parked. A robot that holds its pose on its motors keeps heating (rest_holds_pose)"
        )
    if failed and any(motors[names[k]].made_up for k in judged):
        # A made-up motor's failure is no more about the user's robot than its pass.
        real = [r for r in failed if not motors[r.split(":", 1)[0]].made_up]
        refused = [r for r in failed if r not in real] + refused
        failed = real
    verdict: Verdict = "FAIL" if failed else "REFUSED" if refused else "PASS"
    doc |= {
        "verdict": verdict,
        "reasons": failed + refused,
        "warnings": warnings,
        "first_over": first,
        "rest_needed": rest,
        "joints": rows,
        "series": series,
        "claim_level": "model estimate",
        "scope": (
            "A two-node thermal network per motor (winding and housing) driven by the copper "
            "loss of the run's torques and the joints' friction, with the run repeated. Heat "
            "passed between joints through the links, iron losses, load-dependent gear losses "
            "and changing air flow are not modelled. An estimate from the motor values given, "
            "not a measurement and not a substitute for the drive's own over-temperature "
            "protection."
        ),
    }
    return doc


__all__ = (
    "COPPER_ALPHA_PER_K",
    "DEFAULT_MAX_WINDING_C",
    "FRICTION_IN_SIMULATED_TORQUE",
    "FRICTION_IN_TORQUE",
    "MOTORS_SCHEMA",
    "MOTOR_HEAT_SCHEMA",
    "THERMAL_NAMES",
    "CycleMap",
    "Forecast",
    "HeatCycle",
    "HeatQuestion",
    "MotorThermal",
    "continuous_torque",
    "copper_loss_w_per_nm2",
    "datasheet_motor",
    "example_motors",
    "expm_batch",
    "forecast",
    "heat_cycle",
    "held_torque_sq",
    "joint_frictions",
    "joint_speed",
    "motor_heat_report",
    "motor_torque",
    "motors_document",
    "motors_from_document",
    "rest_for_steady",
    "step_maps",
)
