"""What a humanoid's own sensors see during a run, and how well it could know where it is from them.

A simulated run knows the robot's true state. A real robot does not: it has an IMU in the pelvis,
an encoder on each joint and, on many humanoids, a six-axis force/torque sensor at each ankle.
:func:`simulate_sensors` turns the true trajectory of a run into those readings:

* **IMU** at the base link's origin, in the base frame: the gyro reads the body angular velocity,
  the accelerometer the specific force ``R^T (a - g)``. Both add white noise and a constant bias
  (a random direction of the given size, from ``seed``).
* **Joint encoders**: each joint position rounded to the encoder's resolution (``2 pi / 2^bits``
  for a revolute joint, ``encoder_linear_resolution_um`` for a prismatic one). The velocity is the
  difference of two readings, low-pass filtered, as a drive computes it.
* **Ankle force/torque**: the floor's push on each foot, summed over its sole points, as force
  and moment about the foot link's origin in the foot frame, plus white noise. The sensor sees the
  floor only, not the inertia of the foot below it.

:func:`estimate_state` then estimates the base pose and velocity from those readings alone, the
way a humanoid's onboard estimator would:

* **Orientation**: a complementary filter on the rotation (Mahony): the gyro integrated, its tilt
  pulled toward the gravity the accelerometer reads when the acceleration is small, and the gyro
  bias learnt from that pull. Heading has no reference: it drifts with the gyro bias left over.
* **Position and velocity**: a Kalman filter driven by the accelerometer, corrected by leg
  odometry. A foot counts as on the floor when its ankle sensor reads more than a fraction of the
  robot's weight. When a foot lands, the filter notes where it is; while it stays down, the
  encoders and the estimated orientation say where the base must be relative to it.

The estimator starts from the run's known start pose, at rest. It is an observer: the controller
of the run reads the true state, so the walk is the same with or without it, and the report says
how far the estimate drifted from the truth over that walk.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Final

import numpy as np
import torch
from numpy.typing import NDArray

from piginot.robotics.floating_base import ContactPoint
from piginot.robotics.rigid_body import DTYPE, STANDARD_GRAVITY_M_S2, KinematicTree

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]

GRAVITY_M_S2: Final = -float(STANDARD_GRAVITY_M_S2[2])
MM_PER_M: Final = 1000.0
_UP: Final = np.array([0.0, 0.0, 1.0])
_G_VEC: Final = np.array([0.0, 0.0, -GRAVITY_M_S2])


@dataclass(frozen=True, slots=True)
class SensorSpec:
    """The robot's sensors and the estimator's settings, with the units in each name.

    The defaults are of the order of a MEMS IMU, 14-bit joint encoders and a small six-axis
    force/torque sensor; they describe no particular part.
    """

    gyro_noise_deg_s: float = 0.1
    gyro_bias_deg_s: float = 0.2
    accel_noise_m_s2: float = 0.02
    accel_bias_m_s2: float = 0.05
    encoder_bits: int = 14
    encoder_linear_resolution_um: float = 1.0
    velocity_filter_hz: float = 50.0
    ft_force_noise_n: float = 1.0
    ft_torque_noise_nm: float = 0.05
    contact_threshold_fraction: float = 0.1
    attitude_gain_1_s: float = 0.1
    bias_gain_1_s2: float = 0.05
    accel_process_noise_m_s2: float = 0.5
    leg_odometry_noise_mm: float = 2.0
    seed: int = 0

    def check(self) -> None:
        """Refuse settings no sensor or filter can have."""
        for name in (
            "gyro_noise_deg_s",
            "gyro_bias_deg_s",
            "accel_noise_m_s2",
            "accel_bias_m_s2",
            "ft_force_noise_n",
            "ft_torque_noise_nm",
            "bias_gain_1_s2",
        ):
            value = float(getattr(self, name))
            if not (math.isfinite(value) and value >= 0.0):
                raise ValueError(f"{name} must be a finite number >= 0")
        for name in (
            "encoder_linear_resolution_um",
            "velocity_filter_hz",
            "attitude_gain_1_s",
            "accel_process_noise_m_s2",
            "leg_odometry_noise_mm",
        ):
            value = float(getattr(self, name))
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"{name} must be a finite number > 0")
        if not (8 <= int(self.encoder_bits) <= 24):
            raise ValueError("encoder_bits must be in [8, 24]")
        if not (0.0 < self.contact_threshold_fraction < 1.0):
            raise ValueError("contact_threshold_fraction must be in (0, 1)")


@dataclass(frozen=True, slots=True)
class RunTrace:
    """The true trajectory of a run at every control step, for the sensors to read.

    ``q`` and ``qd`` are the free robot's coordinates (base position, yaw, pitch, roll, then
    the joints); ``effort`` the joint torque the drives applied; ``forces_n`` the floor's force
    on each contact point in the world frame.
    """

    time_s: FloatArray  # (T,)
    q: FloatArray  # (T, n)
    qd: FloatArray  # (T, n)
    effort: FloatArray  # (T, n)
    forces_n: FloatArray  # (T, P, 3)

    @staticmethod
    def collect(
        samples: Sequence[tuple[float, FloatArray, FloatArray, FloatArray, FloatArray]],
    ) -> RunTrace:
        """Stack the per-step samples ``(t, q, qd, effort, forces)`` a run recorded."""
        if not samples:
            raise ValueError("the run recorded no steps for the sensors")
        return RunTrace(
            time_s=np.array([s[0] for s in samples], dtype=np.float64),
            q=np.stack([s[1] for s in samples]).astype(np.float64),
            qd=np.stack([s[2] for s in samples]).astype(np.float64),
            effort=np.stack([s[3] for s in samples]).astype(np.float64),
            forces_n=np.stack([s[4] for s in samples]).astype(np.float64),
        )


@dataclass(frozen=True, slots=True)
class SensorReadings:
    """What the sensors read at each step, and the truth they are compared with."""

    time_s: FloatArray  # (T,)
    gyro_rad_s: FloatArray  # (T, 3) base frame
    accel_m_s2: FloatArray  # (T, 3) base frame, specific force
    joint_position: FloatArray  # (T, J) rad or m, quantised
    joint_velocity: FloatArray  # (T, J) rad/s or m/s, filtered difference
    joint_effort: FloatArray  # (T, J) N m or N, as applied
    ft_force_n: FloatArray  # (T, F, 3) foot frame
    ft_torque_nm: FloatArray  # (T, F, 3) foot frame
    gyro_bias_rad_s: FloatArray  # (3,)
    accel_bias_m_s2: FloatArray  # (3,)
    true_base_position_m: FloatArray  # (T, 3)
    true_base_rotation: FloatArray  # (T, 3, 3)
    true_base_velocity_m_s: FloatArray  # (T, 3)
    true_body_rate_rad_s: FloatArray  # (T, 3) base frame
    true_foot_down: BoolArray  # (T, F)


@dataclass(slots=True)
class StateEstimate:
    """The estimator's output at each step."""

    base_position_m: FloatArray
    base_velocity_m_s: FloatArray
    base_rotation: FloatArray
    gyro_bias_rad_s: FloatArray
    foot_down: BoolArray
    contact_threshold_n: float
    extras: dict[str, Any] = field(default_factory=dict)


def euler_rotation(yaw: FloatArray, pitch: FloatArray, roll: FloatArray) -> FloatArray:
    """``Rz(yaw) Ry(pitch) Rx(roll)`` for arrays of angles: the free base's rotation."""
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cr, sr = np.cos(roll), np.sin(roll)
    out = np.empty((*np.shape(yaw), 3, 3), dtype=np.float64)
    out[..., 0, 0] = cy * cp
    out[..., 0, 1] = cy * sp * sr - sy * cr
    out[..., 0, 2] = cy * sp * cr + sy * sr
    out[..., 1, 0] = sy * cp
    out[..., 1, 1] = sy * sp * sr + cy * cr
    out[..., 1, 2] = sy * sp * cr - cy * sr
    out[..., 2, 0] = -sp
    out[..., 2, 1] = cp * sr
    out[..., 2, 2] = cp * cr
    return out


def body_rates(q: FloatArray, qd: FloatArray) -> FloatArray:
    """Body-frame angular velocity of the base from its yaw, pitch and roll rates."""
    pitch, roll = q[..., 4], q[..., 5]
    dyaw, dpitch, droll = qd[..., 3], qd[..., 4], qd[..., 5]
    return np.stack(
        [
            droll - np.sin(pitch) * dyaw,
            np.cos(roll) * dpitch + np.sin(roll) * np.cos(pitch) * dyaw,
            -np.sin(roll) * dpitch + np.cos(roll) * np.cos(pitch) * dyaw,
        ],
        axis=-1,
    )


def _random_bias(rng: np.random.Generator, size: float) -> FloatArray:
    direction = rng.normal(size=3)
    norm = float(np.linalg.norm(direction))
    return np.zeros(3) if norm == 0.0 else size * direction / norm


def _joint_resolution(tree: KinematicTree, spec: SensorSpec) -> FloatArray:
    joints = tree.model.moving_joints[6:]
    return np.array(
        [
            spec.encoder_linear_resolution_um * 1e-6
            if j.kind == "prismatic"
            else 2.0 * math.pi / float(2**spec.encoder_bits)
            for j in joints
        ],
        dtype=np.float64,
    )


def base_imu(
    time_s: FloatArray, q: FloatArray, qd: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """What an IMU without noise at the base link's origin reads over a run, in the base's axes.

    The angular velocity (rad/s), and the acceleration over the step up to each sample less gravity
    (m/s^2), from the free tree's coordinates and rates ``(T, 6 + joints)``. The run starts from rest
    at time zero; a sample at that time is the rest itself.
    """
    dt = np.diff(np.concatenate([[0.0], time_s]))
    if dt[0] < 0.0 or np.any(dt[1:] <= 0.0):
        raise ValueError("the trace's times must increase from 0")
    rot = euler_rotation(q[:, 3], q[:, 4], q[:, 5])
    change = np.diff(qd[:, :3], axis=0, prepend=np.zeros((1, 3)))
    acceleration = change / np.where(dt > 0.0, dt, 1.0)[:, None]
    specific: FloatArray = np.einsum("tji,tj->ti", rot, acceleration - _G_VEC)
    return body_rates(q, qd), specific


def simulate_sensors(
    tree: KinematicTree,
    points: Sequence[ContactPoint],
    feet: Sequence[str],
    trace: RunTrace,
    *,
    q_start: FloatArray,
    spec: SensorSpec = SensorSpec(),  # noqa: B008 - frozen, never mutated
) -> SensorReadings:
    """The IMU, encoder and ankle force/torque readings of ``trace`` (see the module text)."""
    spec.check()
    rng = np.random.default_rng(spec.seed)
    t = trace.time_s
    steps = t.shape[0]
    q, qd = trace.q, trace.qd
    rates, specific = base_imu(t, q, qd)
    dt = np.diff(np.concatenate([[0.0], t]))
    rot = euler_rotation(q[:, 3], q[:, 4], q[:, 5])
    vel = qd[:, :3]
    gyro_bias = _random_bias(rng, math.radians(spec.gyro_bias_deg_s))
    accel_bias = _random_bias(rng, spec.accel_bias_m_s2)
    gyro = (
        rates
        + gyro_bias
        + rng.normal(scale=math.radians(spec.gyro_noise_deg_s), size=(steps, 3))
    )
    accel = (
        specific + accel_bias + rng.normal(scale=spec.accel_noise_m_s2, size=(steps, 3))
    )

    res = _joint_resolution(tree, spec)
    joints = np.round(q[:, 6:] / res) * res
    start = np.round(np.asarray(q_start, dtype=np.float64)[6:] / res) * res
    raw = np.diff(np.vstack([start[None, :], joints]), axis=0) / dt[:, None]
    alpha = 1.0 - np.exp(-2.0 * math.pi * spec.velocity_filter_hz * dt)
    jvel = np.empty_like(raw)
    level = np.zeros(raw.shape[1])
    for k in range(steps):
        level = level + alpha[k] * (raw[k] - level)
        jvel[k] = level

    feet_t = tuple(feet)
    links = tuple(sorted({c.link for c in points} | set(feet_t)))
    qt = torch.as_tensor(q, dtype=DTYPE)
    with torch.no_grad():
        link_r, link_p = tree.link_poses(qt, links)
    link_r_np, link_p_np = link_r.numpy(), link_p.numpy()
    index = {name: i for i, name in enumerate(links)}
    ft_f = np.zeros((steps, len(feet_t), 3))
    ft_m = np.zeros((steps, len(feet_t), 3))
    down = np.zeros((steps, len(feet_t)), dtype=bool)
    for f, foot in enumerate(feet_t):
        fr, fp = link_r_np[:, index[foot]], link_p_np[:, index[foot]]
        force = np.zeros((steps, 3))
        moment = np.zeros((steps, 3))
        for i, c in enumerate(points):
            if c.link != foot:
                continue
            lr, lp = link_r_np[:, index[c.link]], link_p_np[:, index[c.link]]
            at = lp + np.einsum("tij,j->ti", lr, np.asarray(c.point_m))
            fi = trace.forces_n[:, i, :]
            force += fi
            moment += np.cross(at - fp, fi)
        ft_f[:, f] = np.einsum("tji,tj->ti", fr, force)
        ft_m[:, f] = np.einsum("tji,tj->ti", fr, moment)
        down[:, f] = force[:, 2] > 0.0
    ft_f += rng.normal(scale=spec.ft_force_noise_n, size=ft_f.shape)
    ft_m += rng.normal(scale=spec.ft_torque_noise_nm, size=ft_m.shape)
    return SensorReadings(
        time_s=t.copy(),
        gyro_rad_s=gyro,
        accel_m_s2=accel,
        joint_position=joints,
        joint_velocity=jvel,
        joint_effort=trace.effort[:, 6:].copy(),
        ft_force_n=ft_f,
        ft_torque_nm=ft_m,
        gyro_bias_rad_s=gyro_bias,
        accel_bias_m_s2=accel_bias,
        true_base_position_m=q[:, :3].copy(),
        true_base_rotation=rot,
        true_base_velocity_m_s=vel.copy(),
        true_body_rate_rad_s=rates,
        true_foot_down=down,
    )


def _skew(w: FloatArray) -> FloatArray:
    return np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])


def _exp_so3(w: FloatArray) -> FloatArray:
    angle = float(np.linalg.norm(w))
    k = _skew(w)
    if angle < 1e-12:
        return np.eye(3) + k
    return (
        np.eye(3)
        + math.sin(angle) / angle * k
        + (1.0 - math.cos(angle)) / angle**2 * (k @ k)
    )


def _orthonormal(r: FloatArray) -> FloatArray:
    u, _, vt = np.linalg.svd(r)
    out: FloatArray = u @ vt
    return out


def foot_offsets_in_base(
    tree: KinematicTree, feet: Sequence[str], joint_position: FloatArray
) -> FloatArray:
    """Each foot link's origin in the base frame, from joint readings alone: ``(T, F, 3)``."""
    steps = joint_position.shape[0]
    q = np.zeros((steps, tree.n), dtype=np.float64)
    q[:, 6:] = joint_position
    with torch.no_grad():
        _, pos = tree.link_poses(torch.as_tensor(q, dtype=DTYPE), tuple(feet))
    out: FloatArray = pos.numpy().copy()
    return out


def estimate_state(
    tree: KinematicTree,
    feet: Sequence[str],
    readings: SensorReadings,
    *,
    q_start: FloatArray,
    mass_kg: float,
    spec: SensorSpec = SensorSpec(),  # noqa: B008 - frozen, never mutated
) -> StateEstimate:
    """Estimate base orientation, position and velocity from ``readings`` (module text)."""
    spec.check()
    t = readings.time_s
    steps = t.shape[0]
    dt = np.diff(np.concatenate([[0.0], t]))
    q0 = np.asarray(q_start, dtype=np.float64)
    rot = euler_rotation(q0[3], q0[4], q0[5])
    p: FloatArray = q0[:3].copy()
    v: FloatArray = np.zeros(3)
    cov = np.diag([1e-8] * 3 + [1e-8] * 3)
    bias: FloatArray = np.zeros(3)
    r_feet = foot_offsets_in_base(tree, feet, readings.joint_position)
    threshold = spec.contact_threshold_fraction * mass_kg * GRAVITY_M_S2
    release = 0.5 * threshold
    nf = len(feet)
    q_start_feet = foot_offsets_in_base(tree, feet, q0[None, 6:])[0]
    anchors = [p + rot @ q_start_feet[f] for f in range(nf)]
    was_down: BoolArray = np.ones(nf, dtype=bool)
    out_p = np.zeros((steps, 3))
    out_v = np.zeros((steps, 3))
    out_r = np.zeros((steps, 3, 3))
    out_b = np.zeros((steps, 3))
    out_down = np.zeros((steps, nf), dtype=bool)
    sigma_a = spec.accel_process_noise_m_s2
    meas_var = (spec.leg_odometry_noise_mm / MM_PER_M) ** 2
    gated = 0
    for k in range(steps):
        h = float(dt[k])
        gyro = readings.gyro_rad_s[k]
        acc = readings.accel_m_s2[k]
        norm = float(np.linalg.norm(acc))
        err: FloatArray = np.zeros(3)
        if norm > 0.0 and abs(norm - GRAVITY_M_S2) < 0.25 * GRAVITY_M_S2:
            err = np.asarray(np.cross(acc / norm, rot.T @ _UP), dtype=np.float64)
        else:
            gated += 1
        bias = bias - spec.bias_gain_1_s2 * err * h
        omega = gyro - bias + spec.attitude_gain_1_s * err
        rot = _orthonormal(rot @ _exp_so3(omega * h))

        a_world = rot @ acc + _G_VEC
        p = p + v * h + 0.5 * a_world * h * h
        v = v + a_world * h
        f_mat = np.eye(6)
        f_mat[:3, 3:] = h * np.eye(3)
        g_mat = np.vstack([0.5 * h * h * np.eye(3), h * np.eye(3)])
        cov = f_mat @ cov @ f_mat.T + sigma_a**2 * (g_mat @ g_mat.T)

        fz = readings.ft_force_n[k, :, 2]
        down = np.where(was_down, fz > release, fz > threshold)
        for f in range(nf):
            if down[f] and not was_down[f]:
                anchors[f] = p + rot @ r_feet[k, f]
        was_down = down
        if bool(down.any()):
            z = np.mean(
                [anchors[f] - rot @ r_feet[k, f] for f in range(nf) if down[f]], axis=0
            )
            h_mat = np.hstack([np.eye(3), np.zeros((3, 3))])
            s_mat = h_mat @ cov @ h_mat.T + meas_var * np.eye(3)
            gain = cov @ h_mat.T @ np.linalg.inv(s_mat)
            x = np.concatenate([p, v]) + gain @ (z - p)
            p, v = x[:3], x[3:]
            cov = (np.eye(6) - gain @ h_mat) @ cov
        out_p[k], out_v[k], out_r[k], out_b[k] = p, v, rot, bias
        out_down[k] = down
    return StateEstimate(
        base_position_m=out_p,
        base_velocity_m_s=out_v,
        base_rotation=out_r,
        gyro_bias_rad_s=out_b,
        foot_down=out_down,
        contact_threshold_n=threshold,
        extras={"accelerometer_gated_steps": gated},
    )


def _heading(r: FloatArray) -> FloatArray:
    return np.arctan2(r[..., 1, 0], r[..., 0, 0])


def _wrap(a: FloatArray) -> FloatArray:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def estimation_report(
    readings: SensorReadings,
    est: StateEstimate,
    *,
    spec: SensorSpec,
    feet: Sequence[str],
    imu_link: str,
    record_every: int = 10,
) -> dict[str, Any]:
    """How far the estimate drifted from the truth: the JSON a run carries."""
    t = readings.time_s
    true_p = readings.true_base_position_m
    err_p = np.linalg.norm(est.base_position_m - true_p, axis=1)
    err_v = np.linalg.norm(
        est.base_velocity_m_s - readings.true_base_velocity_m_s, axis=1
    )
    up_true = readings.true_base_rotation[:, 2, :]
    up_est = est.base_rotation[:, 2, :]
    tilt = np.degrees(
        np.arccos(np.clip(np.einsum("ti,ti->t", up_true, up_est), -1.0, 1.0))
    )
    yaw = np.degrees(
        np.abs(
            _wrap(_heading(est.base_rotation) - _heading(readings.true_base_rotation))
        )
    )
    agree = est.foot_down == readings.true_foot_down
    travel_true = float(np.linalg.norm(true_p[-1, :2] - true_p[0, :2]))
    travel_est = float(np.linalg.norm(est.base_position_m[-1, :2] - true_p[0, :2]))
    rate = 1.0 / float(np.mean(np.diff(np.concatenate([[0.0], t]))))
    idx = list(range(0, t.shape[0], max(1, record_every)))
    if idx[-1] != t.shape[0] - 1:
        idx.append(t.shape[0] - 1)

    def mm(a: FloatArray) -> list[list[float]]:
        return [[round(MM_PER_M * float(x), 3) for x in row] for row in a[idx]]

    return {
        "scope": (
            "An observer on simulated sensor readings: the run's controller reads the true "
            "state, so the motion is the same with or without it. The sensors are ideal apart "
            "from the noise, bias and resolution listed; no delays, dropouts, temperature drift "
            "or sensor dynamics. The estimate starts at the known start pose, at rest."
        ),
        "sensors": {**asdict(spec), "rate_hz": round(rate, 3)},
        "imu_link": imu_link,
        "ft_links": list(feet),
        "drawn_bias": {
            "gyro_deg_s": [
                round(math.degrees(float(b)), 5) for b in readings.gyro_bias_rad_s
            ],
            "accel_m_s2": [round(float(b), 5) for b in readings.accel_bias_m_s2],
        },
        "orientation": {
            "peak_tilt_error_deg": round(float(tilt.max()), 4),
            "rms_tilt_error_deg": round(float(np.sqrt(np.mean(tilt**2))), 4),
            "final_yaw_error_deg": round(float(yaw[-1]), 4),
            "learnt_gyro_bias_deg_s": [
                round(math.degrees(float(b)), 5) for b in est.gyro_bias_rad_s[-1]
            ],
        },
        "position": {
            "peak_error_mm": round(MM_PER_M * float(err_p.max()), 3),
            "final_error_mm": round(MM_PER_M * float(err_p[-1]), 3),
            "final_error_xy_mm": round(
                MM_PER_M
                * float(np.linalg.norm(est.base_position_m[-1, :2] - true_p[-1, :2])),
                3,
            ),
            "final_error_z_mm": round(
                MM_PER_M * float(est.base_position_m[-1, 2] - true_p[-1, 2]), 3
            ),
            "true_travel_mm": round(MM_PER_M * travel_true, 3),
            "estimated_travel_mm": round(MM_PER_M * travel_est, 3),
        },
        "velocity": {
            "rms_error_mm_s": round(MM_PER_M * float(np.sqrt(np.mean(err_v**2))), 3),
            "peak_error_mm_s": round(MM_PER_M * float(err_v.max()), 3),
        },
        "contact": {
            "threshold_n": round(est.contact_threshold_n, 3),
            "agreement": round(float(agree.mean()), 4),
            "per_foot_agreement": [round(float(x), 4) for x in agree.mean(axis=0)],
        },
        "accelerometer_gated_steps": int(
            est.extras.get("accelerometer_gated_steps", 0)
        ),
        "steps": int(t.shape[0]),
        "series": {
            "time_s": [round(float(t[i]), 4) for i in idx],
            "true_base_mm": mm(true_p),
            "estimated_base_mm": mm(est.base_position_m),
            "tilt_error_deg": [round(float(tilt[i]), 4) for i in idx],
            "position_error_mm": [round(MM_PER_M * float(err_p[i]), 3) for i in idx],
            "foot_force_n": [
                [round(float(x), 2) for x in readings.ft_force_n[i, :, 2]] for i in idx
            ],
            "foot_down": [[bool(x) for x in est.foot_down[i]] for i in idx],
        },
    }


def sense_and_estimate(
    tree: KinematicTree,
    points: Sequence[ContactPoint],
    feet: Sequence[str],
    samples: Sequence[tuple[float, FloatArray, FloatArray, FloatArray, FloatArray]],
    *,
    q_start: FloatArray,
    mass_kg: float,
    imu_link: str,
    joint_names: Sequence[str],
    spec: SensorSpec = SensorSpec(),  # noqa: B008 - frozen, never mutated
    bag_dir: Path | None = None,
    robot_name: str = "robot",
) -> dict[str, Any]:
    """Read a run's sensors, estimate its state and report the error; write a ROS 2 bag too.

    ``bag_dir`` (a new directory) gets a rosbag2 of the readings, the estimate and the truth
    (:func:`piginot.robotics.ros2_bag.write_sensor_bag`); the report then names its topics.
    """
    trace = RunTrace.collect(samples)
    readings = simulate_sensors(tree, points, feet, trace, q_start=q_start, spec=spec)
    est = estimate_state(
        tree, feet, readings, q_start=q_start, mass_kg=mass_kg, spec=spec
    )
    report = estimation_report(readings, est, spec=spec, feet=feet, imu_link=imu_link)
    report["ros2_bag"] = None
    if bag_dir is not None:
        from piginot.robotics.ros2_bag import write_sensor_bag

        report["ros2_bag"] = write_sensor_bag(
            bag_dir,
            readings,
            est,
            joint_names=joint_names,
            imu_link=imu_link,
            feet=feet,
            spec=spec,
            robot_name=robot_name,
        )
    return report


__all__ = (
    "RunTrace",
    "SensorReadings",
    "SensorSpec",
    "StateEstimate",
    "body_rates",
    "estimate_state",
    "estimation_report",
    "euler_rotation",
    "foot_offsets_in_base",
    "sense_and_estimate",
    "simulate_sensors",
    "base_imu",
)
