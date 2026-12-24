"""Joint drives from an excitation log: rotor inertia, friction and transmission compliance.

The log is a CSV of one run of the robot (an excitation from
:func:`piginot.robotics.drivetrain.design_excitation`, or any rich enough motion):

* ``time_s``;
* per joint ``q_<joint>_<unit>``: the link-side position (``rad``, ``deg``, ``m`` or ``mm``);
* per joint ``tau_<joint>_<unit>``: the torque the drive applies before friction, on the joint
  side of the gear (``nm``, or ``n`` for a slider): the motor current times the torque
  constant times the gear ratio, as most robot controllers log it;
* optionally per joint ``motor_<joint>_<unit>``: the motor-side position divided by the gear
  ratio. Only with it can the transmission's compliance be told apart from the link's motion;
* optionally ``winding_<joint>_c`` and ``housing_<joint>_c``, the motor's temperatures, and
  ``ambient_c``, the air's: :mod:`piginot.identify.motor_thermal` fits the motors' thermal values
  to them. The drive fit leaves them alone;
* optionally the base's IMU, as ``imu_gyro_x_rad_s`` (or ``_deg_s``), ``_y_``, ``_z_`` and
  ``imu_accel_x_m_s2`` (or ``_g``), ``_y_``, ``_z_``, in the axes of the link it sits on: what it
  reads standing still is gravity, pointing up. A robot on legs needs it to know what a part on it
  felt (:mod:`piginot.robotics.part_life_used`).

A log FormaMech writes for a simulated run starts with a comment line that says where it is from and
which friction its torque leaves out (:data:`LOG_NOTE_PREFIX`); a measured log needs none.

Velocities and accelerations come from Savitzky-Golay derivatives. The link-side torque is the
robot's rigid-body inverse dynamics (the project robot without joint armature, damping and
friction) along the measured motion; without a robot (a drive on a test bench), it is zero and
the rotor inertia includes the load.

Per joint, what is left after the link's own dynamics, ``tau - tau_link``, is fitted on the motor
side to inertia plus friction, and with a motor encoder the link-side torque to the
transmission's torque against deflection. Each part has candidate models, from few unknowns to
many (viscous and Coulomb, then Stribeck; a linear spring, a two-stage spring, then a harmonic
drive's three stiffnesses, with or without backlash and hysteresis). A transmission model is not
chosen when the log does not load each of its stiffness ranges (or, with backlash, both torque
signs) or when it is not physical. They are compared on contiguous fifths of
the log they did not see, and among those that predict the held-out fifths equally well, the one
with the fewest unknowns wins, as in :mod:`piginot.identify.sensor_twin`. The spread of each
value comes from the linear least-squares covariance, widened for the correlation of the
residual in time, plus how far the value moves at half the smoothing window and, for the rotor
inertia, a stated share of the inertia the links put on the joint (an error in the robot's
masses moves it one for one).

The verdict is ``IDENTIFIED`` only when the run excites the joint (enough speed and reversals),
the values are physical and fixed by the data, and the held-out misfit is close to the fit;
otherwise ``AMBIGUOUS`` or ``REFUSED`` with the reasons. The bristle stiffness of the LuGre
model is fitted when the log resolves the presliding motion near reversals, and otherwise set
by a stated assumption.
"""

from __future__ import annotations

import csv
import hashlib
import itertools
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from piginot.identify.contracts import (
    IDENTIFICATION_REPORT_SCHEMA,
    OBSERVATION_SCHEMA,
    IdentificationVerdict,
    ObservationError,
    identification_receipt,
)

FloatArray = NDArray[np.float64]
JOINT_DRIVES_KIND: Final = "joint_drives"
JOINT_LOG_KIND: Final = "joint_log"
_POSITION_UNITS: Final = {"rad": 1.0, "deg": math.pi / 180.0, "m": 1.0, "mm": 1.0e-3}
_TORQUE_UNITS: Final = {"nm": 1.0, "n": 1.0}
_TEMPERATURE_UNITS: Final = {"c": 1.0}
_COLUMN = re.compile(r"^(q|tau|motor|winding|housing)_(.+)_([a-z]+)$")
_IMU_COLUMN = re.compile(r"^imu_(gyro|accel)_([xyz])_(rad_s|deg_s|m_s2|g)$")
_IMU_UNITS: Final[dict[str, dict[str, float]]] = {
    "gyro": {"rad_s": 1.0, "deg_s": math.pi / 180.0},
    "accel": {"m_s2": 1.0, "g": 9.80665},
}
AMBIENT_COLUMN: Final = "ambient_c"
MOST_LOG_VALUES: Final = 60_000_000
LOG_NOTE_PREFIX: Final = "# formamech.joint-log-v1 "
EPISTEMIC_SCOPE: Final = (
    "Drive values fitted to one logged run of the robot (calibration on measured data, not a "
    "validation): they reproduce that run within the misfit shown. How well they predict "
    "another motion is shown only by a validation log. The link-side torque comes from the "
    "robot's rigid-body model, so errors in its masses show up in the fitted drive values."
)


@dataclass(frozen=True, slots=True)
class JointLog:
    """One logged run: time, and per joint link position, drive torque, optional motor side."""

    joints: tuple[str, ...]
    time_s: FloatArray
    q: FloatArray  # (T, n), rad or m
    tau: FloatArray  # (T, n), N m or N
    motor: Mapping[str, FloatArray] = field(default_factory=dict)
    csv_sha256: str = ""
    source: Mapping[str, Any] = field(default_factory=dict)
    winding_c: Mapping[str, FloatArray] = field(default_factory=dict)
    housing_c: Mapping[str, FloatArray] = field(default_factory=dict)
    ambient_c: FloatArray | None = None
    note: Mapping[str, Any] = field(default_factory=dict)
    gyro_rad_s: FloatArray | None = None  # (T, 3), the base IMU's, in its own axes
    accel_m_s2: FloatArray | None = None  # (T, 3), acceleration minus gravity

    @property
    def sample_rate_hz(self) -> float:
        return float((self.time_s.size - 1) / (self.time_s[-1] - self.time_s[0]))

    @property
    def duration_s(self) -> float:
        return float(self.time_s[-1] - self.time_s[0])

    def document(self) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "schema": OBSERVATION_SCHEMA,
            "kind": JOINT_LOG_KIND,
            "csv_sha256": self.csv_sha256,
            "joints": list(self.joints),
            "samples": int(self.time_s.size),
            "sample_rate_hz": self.sample_rate_hz,
            "duration_s": self.duration_s,
            "motor_encoders": sorted(self.motor),
            "source": dict(self.source),
        }
        if self.winding_c or self.housing_c:
            doc["temperatures"] = {
                "winding": sorted(self.winding_c),
                "housing": sorted(self.housing_c),
                "ambient": self.ambient_c is not None,
            }
        if self.gyro_rad_s is not None:
            doc["imu"] = True
        return doc


def read_log_note(text: str) -> dict[str, Any]:
    """What a log FormaMech wrote says about itself in its first line, if anything."""
    first = text.split("\n", 1)[0].strip()
    if not first.startswith(LOG_NOTE_PREFIX.strip()):
        return {}
    try:
        note = json.loads(first[len(LOG_NOTE_PREFIX.strip()) :])
    except ValueError as exc:
        raise ObservationError(f"the log's first line cannot be read: {exc}") from exc
    if not isinstance(note, dict):
        raise ObservationError("the log's first line must hold a JSON object")
    return note


def _log_table(text: str) -> tuple[list[str], FloatArray]:
    """The header and the numbers of a log, without its comment lines."""
    lines = [
        line
        for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if len(lines) < 3:
        raise ObservationError("the log has no data rows")
    header = [h.strip() for h in next(csv.reader([lines[0]]))]
    if header[0] != "time_s":
        raise ObservationError("the first column of the log must be time_s")
    if (len(lines) - 1) * len(header) > MOST_LOG_VALUES:
        raise ObservationError(
            f"the log has {len(lines) - 1} rows of {len(header)} values, more than fit here: cut "
            "it into shorter logs"
        )
    if any(line.count(",") != len(header) - 1 for line in lines[1:]):
        raise ObservationError("every row needs a value in every column")
    try:
        data = np.loadtxt(lines[1:], delimiter=",", quotechar='"', ndmin=2)
    except ValueError as exc:
        raise ObservationError(
            f"the log has a value that is not a number: {exc}"
        ) from exc
    if not np.all(np.isfinite(data)):
        raise ObservationError("the log has values that are not finite")
    return header, np.asarray(data, dtype=np.float64)


def _imu_columns(imu: Mapping[tuple[str, str], tuple[int, float]]) -> None:
    """Refuse half an IMU."""
    missing = [
        f"imu_{what}_{axis}_{next(iter(units))}"
        for what, units in _IMU_UNITS.items()
        for axis in "xyz"
        if (what, axis) not in imu
    ]
    if imu and missing:
        raise ObservationError(f"the log's IMU lacks {', '.join(missing)}")


def read_joint_log(
    text: str,
    *,
    source: Mapping[str, Any] | None = None,
    needs_torque: bool = True,
) -> JointLog:
    """Parse a joint log CSV (see the module docstring for its columns).

    With ``needs_torque`` off, a joint without a ``tau_`` column is taken too, with a torque of zero.
    """
    header, data = _log_table(text)
    cols: dict[tuple[str, str], tuple[int, float]] = {}
    imu: dict[tuple[str, str], tuple[int, float]] = {}
    order: list[str] = []
    ambient: int | None = None
    for i, name in enumerate(header[1:], start=1):
        read = _IMU_COLUMN.match(name)
        if read is not None and read.group(3) in _IMU_UNITS[read.group(1)]:
            if (read.group(1), read.group(2)) in imu:
                raise ObservationError(f"column {name!r} appears twice")
            imu[(read.group(1), read.group(2))] = (
                i,
                _IMU_UNITS[read.group(1)][read.group(3)],
            )
            continue
        if name == AMBIENT_COLUMN:
            if ambient is not None:
                raise ObservationError(f"column {name!r} appears twice")
            ambient = i
            continue
        m = _COLUMN.match(name)
        if m is None:
            raise ObservationError(
                f"column {name!r}: expected q_<joint>_<unit>, tau_<joint>_<unit>, "
                "motor_<joint>_<unit>, winding_<joint>_c, housing_<joint>_c, ambient_c, "
                "imu_gyro_<x|y|z>_rad_s or imu_accel_<x|y|z>_m_s2"
            )
        what, joint, unit = m.group(1), m.group(2), m.group(3)
        units = (
            _TORQUE_UNITS
            if what == "tau"
            else _TEMPERATURE_UNITS
            if what in ("winding", "housing")
            else _POSITION_UNITS
        )
        if unit not in units:
            raise ObservationError(
                f"column {name!r}: unit {unit!r} is not one of {', '.join(sorted(units))}"
            )
        if (what, joint) in cols:
            raise ObservationError(f"column {name!r} appears twice")
        cols[(what, joint)] = (i, units[unit])
        if what == "q":
            order.append(joint)
    if not order:
        raise ObservationError("the log has no q_<joint>_<unit> columns")
    for joint in order:
        if needs_torque and ("tau", joint) not in cols:
            raise ObservationError(f"joint {joint!r} has a position but no tau_ column")
    _imu_columns(imu)
    extra = sorted({j for (w, j) in cols if j not in order})
    if extra:
        raise ObservationError(
            f"columns for {', '.join(extra)} have no q_ column for the same joint"
        )
    t = data[:, 0]
    dt = np.diff(t)
    if np.any(dt <= 0.0):
        raise ObservationError("time_s must increase from row to row")
    if float(np.max(np.abs(dt - np.median(dt)))) > 0.05 * float(np.median(dt)):
        raise ObservationError(
            "the samples must be evenly spaced in time (within 5 %); resample the log first"
        )

    def col(what: str, joint: str) -> FloatArray:
        i, scale = cols[(what, joint)]
        return np.asarray(data[:, i] * scale, dtype=np.float64)

    def axes(what: str) -> FloatArray | None:
        if not imu:
            return None
        return np.column_stack(
            [data[:, imu[(what, a)][0]] * imu[(what, a)][1] for a in "xyz"]
        )

    return JointLog(
        joints=tuple(order),
        time_s=t - t[0],
        q=np.column_stack([col("q", j) for j in order]),
        tau=np.column_stack(
            [col("tau", j) if ("tau", j) in cols else np.zeros(t.size) for j in order]
        ),
        motor={j: col("motor", j) for j in order if ("motor", j) in cols},
        csv_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        source=dict(source or {}),
        winding_c={j: col("winding", j) for j in order if ("winding", j) in cols},
        housing_c={j: col("housing", j) for j in order if ("housing", j) in cols},
        ambient_c=None if ambient is None else data[:, ambient].copy(),
        note=read_log_note(text),
        gyro_rad_s=axes("gyro"),
        accel_m_s2=axes("accel"),
    )


def joint_log_csv(
    joints: Sequence[str],
    time_s: FloatArray,
    q: FloatArray,
    tau: FloatArray,
    motor: Mapping[str, FloatArray] | None = None,
    *,
    kinds: Sequence[str] | None = None,
    winding_c: Mapping[str, FloatArray] | None = None,
    housing_c: Mapping[str, FloatArray] | None = None,
    ambient_c: FloatArray | None = None,
    note: Mapping[str, Any] | None = None,
    imu: tuple[FloatArray, FloatArray] | None = None,
) -> str:
    """Write a joint log in the format :func:`read_joint_log` reads (SI units, temperatures in C).

    ``imu`` is the base's gyro (rad/s) and accelerometer (m/s^2), each ``(T, 3)``.

    ``note`` is written as the log's first line: where a simulated run is from and which
    friction its torque leaves out.
    """
    pos = [
        "m" if (kinds and kinds[k] == "prismatic") else "rad"
        for k in range(len(joints))
    ]
    trq = ["n" if p == "m" else "nm" for p in pos]
    header = ["time_s"]
    header += [f"q_{j}_{u}" for j, u in zip(joints, pos, strict=True)]
    header += [f"tau_{j}_{u}" for j, u in zip(joints, trq, strict=True)]
    m = dict(motor or {})
    header += [f"motor_{j}_{u}" for j, u in zip(joints, pos, strict=True) if j in m]
    warm = [
        (f"{what}_{j}_c", dict(temps or {})[j])
        for what, temps in (("winding", winding_c), ("housing", housing_c))
        for j in joints
        if j in dict(temps or {})
    ]
    if ambient_c is not None:
        warm.append((AMBIENT_COLUMN, ambient_c))
    header += [name for name, _ in warm]
    if imu is not None:
        header += [f"imu_gyro_{a}_rad_s" for a in "xyz"]
        header += [f"imu_accel_{a}_m_s2" for a in "xyz"]
    lines = (
        []
        if note is None
        else [LOG_NOTE_PREFIX + json.dumps(dict(note), sort_keys=True)]
    )
    lines.append(",".join(header))
    for k, t in enumerate(time_s):
        vals = [f"{t:.6f}"]
        vals += [f"{v:.10g}" for v in q[k]]
        vals += [f"{v:.8g}" for v in tau[k]]
        vals += [f"{m[j][k]:.10g}" for j in joints if j in m]
        vals += [f"{column[k]:.6g}" for _, column in warm]
        if imu is not None:
            vals += [f"{v:.8g}" for v in (*imu[0][k], *imu[1][k])]
        lines.append(",".join(vals))
    return "\n".join(lines) + "\n"


# --- settings and helpers --------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DriveFitConfig:
    folds: int = 5
    equal_relative: float = (
        0.02  # held-out RMS within 2 % of the best counts as equally good
    )
    max_relative_std: float = (
        0.2  # a value with a larger spread is not fixed by the data
    )
    max_heldout_ratio: float = 1.5  # held-out RMS against fit RMS
    min_speed_rad_s: float = 0.05
    min_reversals: int = 4
    smoothing_s: float = 0.04
    assumed_presliding_rad: float = 1.0e-4
    # share of the inertia the links put on a joint that the robot model may be off by; the
    # rotor inertia's spread includes it, since an error there moves the rotor inertia one for one
    link_inertia_uncertainty: float = 0.01
    # each stiffness range of a transmission model, and each sign of its torque when the model
    # has free play, needs this share of the samples before the log can speak for it
    min_segment_share: float = 0.05

    def document(self) -> dict[str, Any]:
        return {
            "folds": self.folds,
            "equal_relative": self.equal_relative,
            "max_relative_std": self.max_relative_std,
            "max_heldout_ratio": self.max_heldout_ratio,
            "min_speed_rad_s": self.min_speed_rad_s,
            "min_reversals": self.min_reversals,
            "smoothing_s": self.smoothing_s,
            "assumed_presliding_rad": self.assumed_presliding_rad,
            "min_segment_share": self.min_segment_share,
            "link_inertia_uncertainty": self.link_inertia_uncertainty,
        }


def _derivatives(
    x: FloatArray, dt: float, window_s: float
) -> tuple[FloatArray, FloatArray, FloatArray]:
    from scipy.signal import savgol_filter  # type: ignore[import-untyped]

    w = max(7, int(round(window_s / dt)) | 1)
    w = min(w, (x.shape[0] // 2) * 2 - 1)
    pos = savgol_filter(x, w, 3, axis=0)
    vel = savgol_filter(x, w, 3, deriv=1, delta=dt, axis=0)
    acc = savgol_filter(x, w, 3, deriv=2, delta=dt, axis=0)
    return (
        np.asarray(pos, dtype=np.float64),
        np.asarray(vel, dtype=np.float64),
        np.asarray(acc, dtype=np.float64),
    )


def contiguous_folds(n: int, k: int) -> list[NDArray[np.bool_]]:
    edges = np.linspace(0, n, k + 1).astype(int)
    out: list[NDArray[np.bool_]] = []
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        mask = np.zeros(n, dtype=bool)
        mask[a:b] = True
        out.append(mask)
    return out


def correlation_inflation(residual: FloatArray) -> float:
    """``1 + 2 sum rho_k``: how many samples carry one sample's worth of independent noise."""
    r = residual - residual.mean()
    var = float(np.dot(r, r))
    if var <= 0.0:
        return 1.0
    total = 0.0
    for lag in range(1, min(2000, r.size // 4)):
        rho = float(np.dot(r[:-lag], r[lag:])) / var
        if rho < 0.05:
            break
        total += rho
    return 1.0 + 2.0 * total


@dataclass(frozen=True, slots=True)
class _Fit:
    name: str
    coef: FloatArray
    cov: FloatArray
    fit_rms: float
    heldout_rms: float
    n_params: int
    hyper: Mapping[str, float]
    predicted: FloatArray
    cond: float


def _fit_linear(
    name: str,
    a: FloatArray,
    y: FloatArray,
    folds: Sequence[NDArray[np.bool_]],
    hyper: Mapping[str, float],
    n_hyper: int,
) -> _Fit:
    scale = np.maximum(np.linalg.norm(a, axis=0), 1e-30)
    an = a / scale
    coef_n, *_ = np.linalg.lstsq(an, y, rcond=None)
    pred = an @ coef_n
    res = y - pred
    fit_rms = float(np.sqrt(np.mean(res * res)))
    errs = []
    for mask in folds:
        train = ~mask
        c, *_ = np.linalg.lstsq(an[train], y[train], rcond=None)
        e = y[mask] - an[mask] @ c
        errs.append(e)
    ho = np.concatenate(errs)
    heldout = float(np.sqrt(np.mean(ho * ho)))
    sv = np.linalg.svd(an, compute_uv=False)
    cond = float(sv[0] / max(sv[-1], 1e-300))
    dof = max(y.size - a.shape[1], 1)
    s2 = float(np.dot(res, res)) / dof * correlation_inflation(res)
    try:
        cov_n = s2 * np.linalg.inv(an.T @ an)
    except np.linalg.LinAlgError:
        cov_n = np.full((a.shape[1], a.shape[1]), np.inf)
    coef = coef_n / scale
    cov = cov_n / np.outer(scale, scale)
    return _Fit(
        name=name,
        coef=np.asarray(coef, dtype=np.float64),
        cov=np.asarray(cov, dtype=np.float64),
        fit_rms=fit_rms,
        heldout_rms=heldout,
        n_params=a.shape[1] + n_hyper,
        hyper=dict(hyper),
        predicted=np.asarray(pred, dtype=np.float64),
        cond=cond,
    )


def _choose(fits: Sequence[_Fit], cfg: DriveFitConfig) -> tuple[_Fit, list[_Fit]]:
    """The simplest fit among those that predict held-out data as well as the best; and the
    other fits with as few unknowns that are equally good (ties)."""
    best = min(f.heldout_rms for f in fits)
    good = [
        f for f in fits if f.heldout_rms <= best * (1.0 + cfg.equal_relative) + 1e-12
    ]
    fewest = min(f.n_params for f in good)
    simplest = sorted(
        (f for f in good if f.n_params == fewest), key=lambda f: f.heldout_rms
    )
    return simplest[0], simplest[1:]


def fitted_value(mean: float, var: float, unit: str) -> dict[str, Any]:
    """A fitted value with its spread; ``std`` and ``interval_90`` are ``None`` when the log
    does not bound it (a singular or non-finite covariance)."""
    if not (math.isfinite(var) and var >= 0.0):
        return {"value": float(mean), "std": None, "interval_90": None, "unit": unit}
    sd = math.sqrt(var)
    return {
        "value": float(mean),
        "std": sd,
        "interval_90": [float(mean - 1.645 * sd), float(mean + 1.645 * sd)],
        "unit": unit,
    }


def _candidate_row(f: _Fit, names: Sequence[str]) -> dict[str, Any]:
    return {
        "model": f.name,
        "unknowns": f.n_params,
        "fit_rms": f.fit_rms,
        "heldout_rms": f.heldout_rms,
        "coefficients": {n: float(c) for n, c in zip(names, f.coef, strict=False)},
        "settings": {k: float(v) for k, v in f.hyper.items()},
    }


# --- friction --------------------------------------------------------------------------------

_STRIBECK_GRID: Final = tuple(float(v) for v in np.geomspace(0.005, 0.5, 9))


def _fit_friction(
    acc: FloatArray,
    vel: FloatArray,
    y: FloatArray,
    folds: Sequence[NDArray[np.bool_]],
    v_min: float,
    cfg: DriveFitConfig,
) -> tuple[_Fit, list[_Fit], list[_Fit], NDArray[np.bool_]]:
    """Inertia and steady friction from the sliding samples (``|v| >= v_min``)."""
    on = np.abs(vel) >= v_min
    sub = [m[on] for m in folds]
    a0 = np.column_stack([acc[on], vel[on], np.sign(vel[on])])
    fits = [_fit_linear("viscous and Coulomb", a0, y[on], sub, {}, 0)]
    stribeck: list[_Fit] = []
    for vs in _STRIBECK_GRID:
        s = np.sign(vel[on]) * np.exp(-((vel[on] / vs) ** 2))
        a1 = np.column_stack([a0, s])
        stribeck.append(
            _fit_linear("Stribeck", a1, y[on], sub, {"stribeck_rad_s": vs}, 1)
        )
    fits.append(min(stribeck, key=lambda f: f.fit_rms))
    chosen, ties = _choose(fits, cfg)
    return chosen, ties, fits, on


def _lugre_misfit(
    vel: FloatArray,
    acc: FloatArray,
    y: FloatArray,
    dt: float,
    inertia: float,
    fc: float,
    fs: float,
    vs: float,
    viscous: float,
    sigma0: float,
) -> float:
    from piginot.robotics.drivetrain import LuGreFriction, critically_damped_bristles

    f = LuGreFriction(
        coulomb_nm=fc,
        static_nm=fs,
        stribeck_rad_s=vs,
        viscous_nms=viscous,
        bristle_nm_per_rad=sigma0,
        bristle_damping_nms=critically_damped_bristles(sigma0, inertia),
    )
    z: FloatArray = np.zeros(1)
    out = np.zeros_like(vel)
    for k in range(vel.size):
        z, force = f.step(z, vel[k : k + 1], dt)
        out[k] = float(force[0])
    res = y - inertia * acc - out
    return float(np.sqrt(np.mean(res * res)))


def _fit_bristles(
    vel: FloatArray,
    acc: FloatArray,
    y: FloatArray,
    dt: float,
    inertia: float,
    fc: float,
    fs: float,
    vs: float,
    viscous: float,
    cfg: DriveFitConfig,
) -> dict[str, Any]:
    """The bristle stiffness that best reproduces the torque through the reversals, when the
    log resolves it: the presliding displacement ``Fs / s0`` swept from 1 urad to 10 mrad."""
    peak = max(fs, 1e-9)
    grid = np.geomspace(1.0e-6, 1.0e-2, 13)
    misfit = [
        _lugre_misfit(vel, acc, y, dt, inertia, fc, fs, vs, viscous, peak / d)
        for d in grid
    ]
    k = int(np.argmin(misfit))
    edge = min(misfit[0], misfit[-1])
    resolved = 0 < k < grid.size - 1 and misfit[k] <= 0.98 * edge
    presliding = float(grid[k]) if resolved else cfg.assumed_presliding_rad
    return {
        "resolved": bool(resolved),
        "presliding_rad": presliding,
        "bristle_nm_per_rad": peak / presliding,
        "misfit_by_presliding": [
            {"presliding_rad": float(d), "rms": float(m)}
            for d, m in zip(grid, misfit, strict=True)
        ],
        "note": (
            "fitted to the torque through the velocity reversals"
            if resolved
            else (
                "the log does not resolve the presliding motion near reversals (the misfit does "
                f"not change with it); assumed {cfg.assumed_presliding_rad:g} rad of presliding"
            )
        ),
    }


# --- compliance --------------------------------------------------------------------------------


def _dahl(delta: FloatArray, width: float) -> FloatArray:
    h = np.zeros_like(delta)
    state = 0.0
    for k in range(1, delta.size):
        r = (delta[k] - delta[k - 1]) / width
        state = (state + r) / (1.0 + abs(r))
        h[k] = state
    return h


def _compliance_design(
    delta: FloatArray,
    delta_dot: FloatArray,
    play: float,
    knees: tuple[float, ...],
    width: float,
) -> FloatArray:
    """Columns of the transmission torque, linear in the stiffnesses, damping and hysteresis
    once the free play, the knee deflections and the hysteresis width are set."""
    x = np.sign(delta) * np.maximum(np.abs(delta) - 0.5 * play, 0.0)
    contact = (np.abs(delta) > 0.5 * play).astype(np.float64)
    ax = np.abs(x)
    cols = [x, delta_dot * contact]
    cols += [np.sign(x) * np.maximum(ax - d, 0.0) for d in knees]
    if width > 0.0:
        cols.append(_dahl(delta, width) * contact)
    return np.column_stack(cols)


def _rms_of(a: FloatArray, y: FloatArray) -> float:
    scale = np.maximum(np.linalg.norm(a, axis=0), 1e-30)
    c, *_ = np.linalg.lstsq(a / scale, y, rcond=None)
    r = y - (a / scale) @ c
    return float(np.sqrt(np.mean(r * r)))


def _knees(f: _Fit) -> tuple[float, ...]:
    return tuple(
        float(f.hyper[key]) for key in ("knee_1_rad", "knee_2_rad") if key in f.hyper
    )


_STAGE_NAMES: Final = ("linear spring", "two-stage spring", "harmonic drive")


def _unphysical(f: _Fit) -> str | None:
    """Why a transmission fit is not physical, or ``None``: a stiffness that is not positive, or
    damping or hysteresis clearly below zero (they would put energy in; a fit gets them from
    a filter's lag, not from the drive)."""
    c, cov = f.coef, f.cov
    n_knees = len(_knees(f))
    stages = np.cumsum(np.concatenate(([c[0]], c[2 : 2 + n_knees])))
    if np.any(stages <= 0.0):
        return "a stiffness comes out zero or negative"

    def below_zero(i: int) -> bool:
        var = float(cov[i, i])
        sd = math.sqrt(var) if math.isfinite(var) and var >= 0.0 else 0.0
        return float(c[i]) < -2.0 * sd

    if below_zero(1):
        return "its damping comes out negative"
    if "hysteresis_rad" in f.hyper and below_zero(c.size - 1):
        return "its hysteresis comes out negative"
    return None


def _unsupported(f: _Fit, delta: FloatArray, cfg: DriveFitConfig) -> str | None:
    """Why the log cannot speak for a transmission model's structure, or ``None``: a stiffness
    range the drive is never loaded in, or free play while the torque never changes sign."""
    play = float(f.hyper.get("backlash_rad", 0.0))
    need = cfg.min_segment_share
    if play > 0.0:
        neg, pos = float(np.mean(delta < 0.0)), float(np.mean(delta > 0.0))
        if min(neg, pos) < need:
            return "the drive's torque hardly changes sign in the log, so free play cannot be seen"
    knees = _knees(f)
    if knees:
        x = np.maximum(np.abs(delta) - 0.5 * play, 0.0)
        edges = (0.0, *knees, math.inf)
        for lo, hi in zip(edges, edges[1:], strict=False):
            share = float(np.mean((x >= lo) & (x < hi)))
            where = (
                f"below {hi:.3g} rad of deflection"
                if lo == 0.0
                else f"above {lo:.3g} rad"
                if hi == math.inf
                else f"between {lo:.3g} and {hi:.3g} rad"
            )
            if share < need:
                return (
                    f"only {share:.1%} of the log loads the drive {where}, so the stiffness "
                    "there is not measured"
                )
    return None


def _fit_compliance(
    delta: FloatArray,
    delta_dot: FloatArray,
    y: FloatArray,
    folds: Sequence[NDArray[np.bool_]],
    cfg: DriveFitConfig,
) -> tuple[_Fit, list[_Fit], list[_Fit], dict[str, str], dict[str, str]]:
    """Each transmission model with its free play, knees and hysteresis width set by a coarse
    grid and then refined (Nelder-Mead on their logarithms); compared on held-out fifths. Only
    a model whose every stiffness range (and both torque signs, with free play) the log covers
    can be chosen; the others are returned with the reason."""
    from scipy.optimize import minimize  # type: ignore[import-untyped]

    span = float(np.percentile(np.abs(delta), 99.0))
    if span <= 0.0:
        raise ValueError("the transmission never deflects in this log")
    fits: list[_Fit] = []
    fr = (0.15, 0.3, 0.5, 0.7)
    for stages in (1, 2, 3):
        n_knees = stages - 1
        knee_grid: list[tuple[float, ...]] = [
            tuple(v * span for v in combo)
            for combo in itertools.combinations(fr, n_knees)
        ]
        for with_play in (False, True):
            for with_hyst in (False, True):
                plays = (
                    [f * span for f in (0.02, 0.05, 0.1, 0.2)] if with_play else [0.0]
                )
                widths = [f * span for f in (0.02, 0.05, 0.15)] if with_hyst else [0.0]
                start: tuple[float, tuple[float, ...], float] | None = None
                best = math.inf
                for play in plays:
                    for knees in knee_grid:
                        for width in widths:
                            a = _compliance_design(delta, delta_dot, play, knees, width)
                            r = _rms_of(a, y)
                            if r < best:
                                best, start = r, (play, knees, width)
                assert start is not None
                play0, knees0, width0 = start

                def unpack(
                    v: FloatArray,
                    _n: int = n_knees,
                    _p: bool = with_play,
                    _h: bool = with_hyst,
                ) -> tuple[float, tuple[float, ...], float]:
                    # Free play, then the knees as positive increments, then the width.
                    i = 0
                    play = 0.0
                    width = 0.0
                    if _p:
                        play = float(np.exp(v[i]))
                        i += 1
                    knees = tuple(np.cumsum(np.exp(v[i : i + _n])).tolist())
                    i += _n
                    if _h:
                        width = float(np.exp(v[i]))
                    return play, knees, width

                x0: list[float] = []
                if with_play:
                    x0.append(math.log(play0))
                x0 += np.log(np.diff((0.0, *knees0))).tolist()
                if with_hyst:
                    x0.append(math.log(width0))
                if x0:

                    def objective(v: FloatArray, _unpack: Any = unpack) -> float:
                        play, knees, width = _unpack(v)
                        if play >= span or (knees and knees[0] >= 2.0 * span):
                            return math.inf
                        a = _compliance_design(delta, delta_dot, play, knees, width)
                        return _rms_of(a, y)

                    res = minimize(
                        objective,
                        np.asarray(x0),
                        method="Nelder-Mead",
                        options={
                            "xatol": 0.02,
                            "fatol": 1e-6 * max(best, 1e-12),
                            "maxiter": 200,
                        },
                    )
                    play0, knees0, width0 = unpack(np.asarray(res.x))
                a = _compliance_design(delta, delta_dot, play0, knees0, width0)
                hyper: dict[str, float] = {"backlash_rad": play0}
                hyper |= {f"knee_{i + 1}_rad": d for i, d in enumerate(knees0)}
                if with_hyst:
                    hyper |= {"hysteresis_rad": width0}
                name = (
                    _STAGE_NAMES[n_knees]
                    + (" with backlash" if with_play else "")
                    + (" and hysteresis" if with_hyst else "")
                )
                n_hyper = int(with_play) + n_knees + int(with_hyst)
                fits.append(_fit_linear(name, a, y, folds, hyper, n_hyper))
    unsupported = {
        f.name: why for f in fits if (why := _unsupported(f, delta, cfg)) is not None
    }
    unphysical = {f.name: why for f in fits if (why := _unphysical(f)) is not None}
    allowed = [
        f for f in fits if f.name not in unsupported and f.name not in unphysical
    ]
    if not allowed:
        raise ValueError(
            "no transmission model fits the log physically: "
            + "; ".join(f"{n}: {w}" for n, w in sorted(unphysical.items()))
        )
    chosen, ties = _choose(allowed, cfg)
    return chosen, ties, fits, unsupported, unphysical


def _compliance_values(f: _Fit) -> tuple[dict[str, Any], Any]:
    """The report's view of a transmission fit, and the model (``None`` if not physical)."""
    from piginot.robotics.drivetrain import ComplianceKind, JointCompliance

    c, cov = f.coef, f.cov
    play = float(f.hyper.get("backlash_rad", 0.0))
    knees = _knees(f)
    hyst = "hysteresis_rad" in f.hyper
    damping = float(c[1])
    out: dict[str, Any] = {
        "model": f.name,
        "backlash_rad": play,
        "damping_nms": fitted_value(damping, cov[1, 1], "N m s/rad"),
    }
    th = float(c[-1]) if hyst else 0.0
    if hyst:
        out["hysteresis_nm"] = fitted_value(th, cov[-1, -1], "N m")
        out["hysteresis_rad"] = float(f.hyper["hysteresis_rad"])
    # Stage i's stiffness is the sum of the first column and the first i knee increments.
    idx = [0] + [2 + i for i in range(len(knees))]
    ks: list[float] = []
    stiff: list[dict[str, Any]] = []
    for i in range(len(idx)):
        w = np.zeros(c.size)
        w[idx[: i + 1]] = 1.0
        ks.append(float(w @ c))
        stiff.append(fitted_value(ks[-1], float(w @ cov @ w), "N m/rad"))
    torques: list[float] = []
    d_prev, t_prev = 0.0, 0.0
    for i, d in enumerate(knees):
        t_prev = t_prev + ks[i] * (d - d_prev)
        torques.append(t_prev)
        d_prev = d
    out["stiffness_nm_per_rad"] = stiff
    if knees:
        out["knee_torques_nm"] = torques
    kind: ComplianceKind = ("linear", "two_stage", "harmonic_drive")[len(knees)]
    physical = (
        min(ks) > 0.0
        and all(t > 0.0 for t in torques)
        and all(b > a for a, b in zip(torques, torques[1:], strict=False))
    )
    model = (
        JointCompliance(
            kind,
            tuple(ks),
            tuple(torques),
            damping_nms=max(damping, 0.0),
            backlash_rad=play,
            hysteresis_nm=max(th, 0.0),
            hysteresis_rad=float(f.hyper.get("hysteresis_rad", 1e-3)),
        )
        if physical
        else None
    )
    return out, model


# --- the identification ----------------------------------------------------------------------


def _reversals(vel: FloatArray, v_min: float) -> int:
    s = np.sign(vel[np.abs(vel) >= v_min])
    return int(np.count_nonzero(np.diff(s) != 0))


def _link_torque(
    robot: Any | None,
    log: JointLog,
    q: FloatArray,
    qd: FloatArray,
    qdd: FloatArray,
    payload_kg: float,
    tool_link: str | None,
) -> tuple[FloatArray, FloatArray]:
    """The torque the links need along the log (rigid-body model without the drives), and the
    mean inertia each joint moves (the mass matrix's diagonal over the log)."""
    if robot is None:
        return np.zeros_like(q), np.zeros(q.shape[1])
    import torch

    from piginot.robotics.drivetrain import bare_model
    from piginot.robotics.rigid_body import KinematicTree

    names = [j.name for j in robot.moving_joints]
    if sorted(names) != sorted(log.joints):
        missing = sorted(set(names) - set(log.joints))
        unknown = sorted(set(log.joints) - set(names))
        raise ObservationError(
            "the log must have every moving joint of the robot, for its dynamics"
            + (f"; missing {', '.join(missing)}" if missing else "")
            + (f"; not joints of the robot: {', '.join(unknown)}" if unknown else "")
        )
    idx = [log.joints.index(n) for n in names]
    tree = KinematicTree(
        bare_model(robot), payload_link=tool_link or robot.default_tool_link()
    )
    tree.check_dynamics_ready()
    with torch.no_grad():
        tau = tree.inverse_dynamics(
            torch.from_numpy(np.ascontiguousarray(q[:, idx])),
            torch.from_numpy(np.ascontiguousarray(qd[:, idx])),
            torch.from_numpy(np.ascontiguousarray(qdd[:, idx])),
            payload_kg=torch.full(
                (q.shape[0],), float(payload_kg), dtype=torch.float64
            ),
        ).numpy()
        pick = np.unique(np.linspace(0, q.shape[0] - 1, 64).astype(int))
        m = tree.mass_matrix(torch.from_numpy(np.ascontiguousarray(q[pick][:, idx])))
        diag = torch.diagonal(m, dim1=-2, dim2=-1).mean(dim=0).numpy()
    out = np.zeros_like(q)
    out[:, idx] = tau
    inertia = np.zeros(q.shape[1])
    inertia[idx] = diag
    return out, inertia


@dataclass(frozen=True, slots=True)
class _Prepared:
    t: FloatArray
    q: FloatArray
    qd: FloatArray
    qdd: FloatArray
    tau: FloatArray
    tau_link: FloatArray
    link_inertia: FloatArray
    motor: dict[str, tuple[FloatArray, FloatArray, FloatArray]]
    dt: float


def _prepare(
    log: JointLog,
    robot: Any | None,
    payload_kg: float,
    tool_link: str | None,
    cfg: DriveFitConfig,
) -> _Prepared:
    if log.sample_rate_hz < 100.0:
        raise ObservationError(
            f"the log is sampled at {log.sample_rate_hz:.0f} Hz; at least 100 Hz is needed"
        )
    if log.duration_s < 3.0:
        raise ObservationError(
            f"the log lasts {log.duration_s:.1f} s; at least 3 s is needed"
        )
    dt = float(np.median(np.diff(log.time_s)))
    # Every signal passes the same zero-phase smoothing, so the torque and the motion it
    # explains keep the same frequency content.
    qs, qd, qdd = _derivatives(log.q, dt, cfg.smoothing_s)
    taus, _, _ = _derivatives(log.tau, dt, cfg.smoothing_s)
    trim = max(7, int(round(cfg.smoothing_s / dt)))
    sl = slice(trim, log.time_s.size - trim)
    motor = {}
    for j, m in log.motor.items():
        mp, mv, ma = _derivatives(m[:, None], dt, cfg.smoothing_s)
        motor[j] = (mp[sl, 0], mv[sl, 0], ma[sl, 0])
    q, qd, qdd = qs[sl], qd[sl], qdd[sl]
    tau_link, link_inertia = _link_torque(robot, log, q, qd, qdd, payload_kg, tool_link)
    return _Prepared(
        t=log.time_s[sl],
        q=q,
        qd=qd,
        qdd=qdd,
        tau=taus[sl],
        tau_link=tau_link,
        link_inertia=link_inertia,
        motor=motor,
        dt=dt,
    )


def identify_joint_drives(
    log: JointLog,
    *,
    robot: Any | None = None,
    payload_kg: float = 0.0,
    tool_link: str | None = None,
    gear_ratios: Mapping[str, float] | None = None,
    joints: Sequence[str] | None = None,
    validation_log: JointLog | None = None,
    config: DriveFitConfig | None = None,
) -> dict[str, Any]:
    """Fit each joint's drive to the log; return a ``formamech.identification-report-v1``."""
    from piginot.robotics.drivetrain import (
        JointDrive,
        LuGreFriction,
        critically_damped_bristles,
    )

    cfg = DriveFitConfig() if config is None else config
    prep = _prepare(log, robot, payload_kg, tool_link, cfg)
    # The same fit at half the smoothing window: how far the values move is part of their
    # spread, since smoothing a friction that jumps at each reversal leaks into the inertia.
    half_cfg = replace(cfg, smoothing_s=0.5 * cfg.smoothing_s)
    prep_half = _prepare(log, robot, payload_kg, tool_link, half_cfg)
    folds_half = contiguous_folds(prep_half.t.size, cfg.folds)
    wanted = list(log.joints if joints is None else joints)
    unknown = sorted(set(wanted) - set(log.joints))
    if unknown:
        raise ObservationError(f"the log has no joint {', '.join(unknown)}")
    ratios = dict(gear_ratios or {})
    folds = contiguous_folds(prep.t.size, cfg.folds)
    val_prep = (
        None
        if validation_log is None
        else _prepare(validation_log, robot, payload_kg, tool_link, cfg)
    )
    rows: list[dict[str, Any]] = []
    drives: list[Any] = []
    for joint in wanted:
        k = log.joints.index(joint)
        reasons: list[str] = []
        warnings: list[str] = []
        has_motor = joint in prep.motor
        if has_motor:
            pos, vel, acc = prep.motor[joint]
        else:
            pos, vel, acc = prep.q[:, k], prep.qd[:, k], prep.qdd[:, k]
        y = prep.tau[:, k] - prep.tau_link[:, k]
        vmax = float(np.max(np.abs(vel)))
        v_min = max(0.02 * vmax, 2.0e-3)
        reversals = _reversals(vel, v_min)
        excitation = {
            "max_speed_rad_s": vmax,
            "reversals": reversals,
            "sliding_threshold_rad_s": v_min,
            "torque_range_nm": [
                float(prep.tau[:, k].min()),
                float(prep.tau[:, k].max()),
            ],
        }
        row: dict[str, Any] = {"joint": joint, "excitation": excitation}
        if vmax < cfg.min_speed_rad_s:
            reasons.append(
                f"the joint barely moves in the log (at most {vmax:.3g} rad/s); excite it faster"
            )
        if reversals < cfg.min_reversals:
            reasons.append(
                f"the joint reverses {reversals} times; at least {cfg.min_reversals} are needed "
                "to tell friction from inertia"
            )
        if reasons:
            row |= {"verdict": IdentificationVerdict.REFUSED.value, "reasons": reasons}
            rows.append(row)
            continue
        fric, ties, cands, sliding = _fit_friction(acc, vel, y, folds, v_min, cfg)
        if has_motor:
            _, vel_h, acc_h = prep_half.motor[joint]
        else:
            vel_h, acc_h = prep_half.qd[:, k], prep_half.qdd[:, k]
        y_h = prep_half.tau[:, k] - prep_half.tau_link[:, k]
        _, _, cands_h, _ = _fit_friction(acc_h, vel_h, y_h, folds_half, v_min, half_cfg)
        same = [c for c in cands_h if c.name == fric.name]
        shift = (
            np.zeros(fric.coef.size)
            if not same
            else min(same, key=lambda c: c.heldout_rms).coef - fric.coef
        )
        names = ["rotor_inertia", "viscous", "coulomb", "static_minus_coulomb"]
        b, visc, fc = (float(v) for v in fric.coef[:3])
        dfs = float(fric.coef[3]) if fric.coef.size > 3 else 0.0
        vs = float(fric.hyper.get("stribeck_rad_s", 0.05))
        cov = fric.cov.copy() + np.diag(shift * shift)
        model_var = (cfg.link_inertia_uncertainty * float(prep.link_inertia[k])) ** 2
        cov[0, 0] += model_var
        values = {
            "rotor_inertia_kgm2": fitted_value(b, cov[0, 0], "kg m^2"),
            "viscous_nms": fitted_value(visc, cov[1, 1], "N m s/rad"),
            "coulomb_nm": fitted_value(fc, cov[2, 2], "N m"),
            "static_nm": fitted_value(
                fc + dfs,
                cov[2, 2] + (cov[3, 3] + 2 * cov[2, 3] if fric.coef.size > 3 else 0.0),
                "N m",
            ),
            "stribeck_rad_s": vs if fric.coef.size > 3 else None,
        }
        sd_b, sd_fc = math.sqrt(max(cov[0, 0], 0.0)), math.sqrt(max(cov[2, 2], 0.0))
        if (
            b < -2.0 * sd_b
            or fc < -2.0 * sd_fc
            or visc < -2.0 * math.sqrt(max(cov[1, 1], 0))
        ):
            reasons.append(
                "the fit is not physical (a negative inertia or friction): the robot's masses, "
                "the torque's sign or its unit may be off"
            )
        heldout_ratio = fric.heldout_rms / max(fric.fit_rms, 1e-12)
        ambiguous: list[str] = []
        for label, mean, sd in (
            ("rotor inertia", b, sd_b),
            ("Coulomb friction", fc, sd_fc),
        ):
            if mean > 0.0 and sd > cfg.max_relative_std * mean:
                if (
                    label == "rotor inertia"
                    and model_var > float(fric.cov[0, 0]) + float(shift[0]) ** 2
                ):
                    ambiguous.append(
                        f"the rotor inertia ({mean:.3g} kg m^2) is small beside the "
                        f"{prep.link_inertia[k]:.3g} kg m^2 the links put on the joint, so "
                        f"an error of {cfg.link_inertia_uncertainty:.0%} in the robot's "
                        f"masses would move it by {sd / mean:.0%}; log a run with the "
                        "joint's link inertia small (the arm folded), or take the rotor "
                        "inertia from the motor's datasheet"
                    )
                else:
                    ambiguous.append(
                        f"the {label} is not fixed by the log (spread {sd / mean:.0%} of "
                        "its value)"
                    )
        # Viscous friction is judged by the torque it adds at the run's peak speed, so a joint
        # whose friction is all Coulomb is not held against a viscous value near zero.
        sd_visc = math.sqrt(max(cov[1, 1], 0.0))
        friction_scale = max(fc, 0.0) + abs(visc) * vmax
        if sd_visc * vmax > cfg.max_relative_std * max(friction_scale, 1e-12):
            ambiguous.append(
                f"the viscous friction is not fixed by the log (spread {sd_visc:.3g} "
                f"N m s/rad, {sd_visc * vmax / max(friction_scale, 1e-12):.0%} of the "
                "friction at the run's peak speed)"
            )
        if heldout_ratio > cfg.max_heldout_ratio:
            ambiguous.append(
                f"the friction model predicts held-out parts of the log {heldout_ratio:.1f} times "
                "worse than it fits them"
            )
        if ties:
            ambiguous.append(
                "equally simple friction models fit equally well: "
                + ", ".join(t.name for t in ties)
            )
        fs = fc + max(dfs, 0.0)
        bristles = _fit_bristles(
            vel,
            acc,
            y,
            prep.dt,
            max(b, 1e-9),
            max(fc, 0.0),
            max(fs, max(fc, 0.0)),
            vs,
            max(visc, 0.0),
            cfg,
        )
        friction_doc = {
            "selected": fric.name,
            "candidates": [_candidate_row(c, names) for c in cands],
            "estimate": values,
            "bristles": bristles,
            "sliding_samples": int(sliding.sum()),
            "fit_rms_nm": fric.fit_rms,
            "heldout_rms_nm": fric.heldout_rms,
            "smoothing_check": {
                "smoothing_s": half_cfg.smoothing_s,
                "shift": {n: float(v) for n, v in zip(names, shift, strict=False)},
            },
        }
        row["friction"] = friction_doc
        compliance_model = None
        if has_motor:
            delta = pos - prep.q[:, k]
            ddot = vel - prep.qd[:, k]
            try:
                comp, cties, ccands, cunsup, cunphys = _fit_compliance(
                    delta, ddot, prep.tau_link[:, k], folds, cfg
                )
            except ValueError as exc:
                reasons.append(str(exc))
            else:
                cvals, compliance_model = _compliance_values(comp)
                if compliance_model is None:
                    reasons.append(
                        "the fitted transmission stiffness is not physical (not positive)"
                    )
                for k_fit in cvals["stiffness_nm_per_rad"]:
                    if k_fit["value"] > 0 and (
                        k_fit["std"] is None
                        or k_fit["std"] > cfg.max_relative_std * k_fit["value"]
                    ):
                        ambiguous.append(
                            "the transmission stiffness is not fixed by the log"
                        )
                        break
                better = [
                    c
                    for c in ccands
                    if c.name in cunsup
                    and c.name not in cunphys
                    and c.heldout_rms
                    < comp.heldout_rms / (1.0 + cfg.equal_relative) - 1e-12
                ]
                if better:
                    best_unsup = min(better, key=lambda c: c.heldout_rms)
                    ambiguous.append(
                        f"a {best_unsup.name} predicts the log better "
                        f"({best_unsup.heldout_rms:.3g} against {comp.heldout_rms:.3g} N m), "
                        f"but {cunsup[best_unsup.name]}; excite the joint around a pose where "
                        "gravity hardly loads it, so its torque crosses zero"
                    )
                if cties:
                    ambiguous.append(
                        "equally simple transmission models fit equally well: "
                        + ", ".join(t.name for t in cties)
                    )
                row["compliance"] = {
                    "selected": comp.name,
                    "candidates": [
                        _candidate_row(c, ["stiffness", "damping"])
                        | {
                            "not_supported_because": cunsup.get(c.name),
                            "not_physical_because": cunphys.get(c.name),
                        }
                        for c in ccands
                    ],
                    "estimate": cvals,
                    "fit_rms_nm": comp.fit_rms,
                    "heldout_rms_nm": comp.heldout_rms,
                    "deflection_range_rad": [float(delta.min()), float(delta.max())],
                    "torque_range_nm": [
                        float(prep.tau_link[:, k].min()),
                        float(prep.tau_link[:, k].max()),
                    ],
                }
        else:
            row["compliance"] = None
            warnings.append(
                "no motor-side position in the log: the joint is taken as rigid (its "
                "transmission's compliance cannot be told apart from the link's motion)"
            )
        verdict = (
            IdentificationVerdict.REFUSED
            if reasons
            else IdentificationVerdict.AMBIGUOUS
            if ambiguous
            else IdentificationVerdict.IDENTIFIED
        )
        row |= {
            "verdict": verdict.value,
            "reasons": reasons + ambiguous,
            "warnings": warnings,
            "gear_ratio": ratios.get(joint),
        }
        if verdict is not IdentificationVerdict.REFUSED:
            lugre = LuGreFriction(
                coulomb_nm=max(fc, 0.0),
                static_nm=max(fs, max(fc, 0.0)),
                stribeck_rad_s=vs,
                viscous_nms=max(visc, 0.0),
                bristle_nm_per_rad=float(bristles["bristle_nm_per_rad"]),
                bristle_damping_nms=critically_damped_bristles(
                    float(bristles["bristle_nm_per_rad"]), max(b, 0.0)
                ),
            )
            drive = JointDrive(
                joint=joint,
                rotor_inertia_kgm2=max(
                    b, 1e-9 if compliance_model is not None else 0.0
                ),
                friction=lugre,
                compliance=compliance_model,
                gear_ratio=ratios.get(joint),
            )
            row["drive"] = drive.document()
            if verdict is IdentificationVerdict.IDENTIFIED:
                drives.append(drive)
            if val_prep is not None:
                row["validation"] = _validate(val_prep, validation_log, joint, drive)  # type: ignore[arg-type]
        rows.append(row)
    verdicts = [r["verdict"] for r in rows]
    overall = (
        IdentificationVerdict.IDENTIFIED
        if all(v == "IDENTIFIED" for v in verdicts)
        else IdentificationVerdict.REFUSED
        if all(v == "REFUSED" for v in verdicts)
        else IdentificationVerdict.AMBIGUOUS
    )
    reasons_all = [f"{r['joint']}: {m}" for r in rows for m in r.get("reasons", [])]
    report: dict[str, Any] = {
        "schema": IDENTIFICATION_REPORT_SCHEMA,
        "kind": JOINT_DRIVES_KIND,
        "verdict": overall.value,
        "reasons": reasons_all,
        "observation": log.document(),
        "validation_observation": None
        if validation_log is None
        else validation_log.document(),
        "robot": None
        if robot is None
        else {"name": robot.name, "model_sha256": robot.model_sha256},
        "payload_kg": float(payload_kg),
        "settings": cfg.document(),
        "joints": rows,
        "identified_joints": [d.joint for d in drives],
        "epistemic_scope": EPISTEMIC_SCOPE,
        "experimental_validation": False,
    }
    report["receipt_sha256"] = identification_receipt(report)
    return report


def identified_drives(report: Mapping[str, Any]) -> list[Any]:
    """The drives of the joints the report identified (only those)."""
    from piginot.robotics.drivetrain import JointDrive

    return [
        JointDrive.from_document(r["drive"])
        for r in report["joints"]
        if r["verdict"] == IdentificationVerdict.IDENTIFIED.value and "drive" in r
    ]


def _validate(prep: _Prepared, log: JointLog, joint: str, drive: Any) -> dict[str, Any]:
    """How well the fitted drive predicts the torque of another run of the same joint."""
    k = log.joints.index(joint)
    if joint in prep.motor and drive.compliance is not None:
        _, vel, acc = prep.motor[joint]
    else:
        vel, acc = prep.qd[:, k], prep.qdd[:, k]
    y = prep.tau[:, k] - prep.tau_link[:, k]
    z: FloatArray = np.zeros(1)
    f = np.zeros_like(vel)
    for i in range(vel.size):
        z, force = drive.friction.step(z, vel[i : i + 1], prep.dt)
        f[i] = float(force[0])
    res = y - drive.rotor_inertia_kgm2 * acc - f
    rms = float(np.sqrt(np.mean(res * res)))
    out: dict[str, Any] = {
        "rms_nm": rms,
        "torque_rms_nm": float(np.sqrt(np.mean(prep.tau[:, k] ** 2))),
        "samples": int(vel.size),
        "transmission_rms_nm": None,
    }
    if joint in prep.motor and drive.compliance is not None:
        pos, mvel, _ = prep.motor[joint]
        delta = pos - prep.q[:, k]
        ddot = mvel - prep.qd[:, k]
        h: FloatArray = np.zeros(1)
        pred = np.zeros_like(delta)
        for i in range(delta.size):
            h, torque = drive.compliance.step(
                delta[i : i + 1], ddot[i : i + 1], h, prep.dt
            )
            pred[i] = float(torque[0])
        r = prep.tau_link[:, k] - pred
        out["transmission_rms_nm"] = float(np.sqrt(np.mean(r * r)))
    return out


__all__ = (
    "AMBIENT_COLUMN",
    "EPISTEMIC_SCOPE",
    "JOINT_DRIVES_KIND",
    "JOINT_LOG_KIND",
    "LOG_NOTE_PREFIX",
    "DriveFitConfig",
    "JointLog",
    "contiguous_folds",
    "correlation_inflation",
    "fitted_value",
    "identified_drives",
    "identify_joint_drives",
    "joint_log_csv",
    "read_joint_log",
    "read_log_note",
)
