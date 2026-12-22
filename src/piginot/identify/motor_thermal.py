"""Motor temperatures from a warm-up log: each joint's thermal network, fitted.

A datasheet gives a motor's thermal values on its test flange. Built into a robot the same motor
cools through the joint's housing, so the values that decide how long it can work are measured on
the robot: let it repeat a motion until it is warm, let it cool down, and log

* the joint log of :mod:`piginot.identify.joint_drives` (``time_s``, ``q_<joint>_<unit>``,
  ``tau_<joint>_<unit>``) at 5 Hz or faster, for ten minutes or more;
* ``winding_<joint>_c``, the winding temperature the drive reports, and ``housing_<joint>_c``
  where the motor's case is measured too;
* ``ambient_c``, the air, or its value as a number.

The copper loss per squared torque comes from the datasheet (winding resistance, torque constant
and gear ratio), the friction loss from the joint's fitted friction, so both heat sources are known
in watts and the log fixes the four thermal values of
:class:`~piginot.robotics.actuator_thermal.MotorThermal`: the heat capacities of winding and
housing and the two resistances. They are fitted by least squares on their logarithms, with the
temperatures at the start of the log as two more unknowns. Where only the housing is measured, the
log cannot see the winding: its capacity and its resistance to the housing are then taken from the
datasheet, and the fit gives the housing's two values.

The spread of each value comes from the least-squares covariance, widened for the correlation of
the residual in time, plus two terms for the heat, which is computed from sampled torques: how far
the value moves when every other sample of the log is left out, and 3 % of the heat itself, since a
log at a few samples per second can miss the peaks of a fast motion however long it runs. The
verdict is ``IDENTIFIED`` only when the motor warms enough, every fitted value is fixed within
20 %, and the model predicts held-out fifths of the log about as well as it fits the rest;
otherwise ``AMBIGUOUS`` or ``REFUSED`` with the reasons and what to log instead.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from piginot.identify.contracts import (
    IDENTIFICATION_REPORT_SCHEMA,
    IdentificationVerdict,
    ObservationError,
    identification_receipt,
)
from piginot.identify.joint_drives import (
    JointLog,
    contiguous_folds,
    correlation_inflation,
    fitted_value,
    joint_log_csv,
)
from piginot.robotics.actuator_thermal import (
    STANDSTILL_RAD_S,
    THERMAL_NAMES,
    HeatCycle,
    MotorThermal,
    joint_speed,
    step_maps,
)
from piginot.robotics.drivetrain import LuGreFriction

FloatArray = NDArray[np.float64]
MOTOR_THERMAL_KIND: Final = "motor_thermal"
THERMAL_UNITS: Final = ("J/K", "K/W", "J/K", "K/W")
PREVIEW_POINTS: Final = 240
EPISTEMIC_SCOPE: Final = (
    "Thermal values fitted to one logged warm-up of the robot (calibration on measured data, not "
    "a validation): they reproduce that log within the misfit shown. How well they predict "
    "another motion is shown only by a validation log. The copper loss comes from the datasheet's "
    "winding resistance and torque constant, so an error there moves every thermal value with it, "
    "while the temperatures predicted for similar motions hardly change."
)


@dataclass(frozen=True, slots=True)
class ThermalFitConfig:
    folds: int = 5
    max_relative_std: float = 0.2
    max_heldout_ratio: float = 2.0
    heldout_floor_k: float = 0.5  # a held-out misfit below this is good enough
    min_rise_k: float = 8.0
    min_sample_rate_hz: float = 5.0
    min_duration_s: float = 600.0
    max_bins: int = 1200
    # share of a motor's heat that the sampled torques may miss: more heat than computed means
    # larger capacities and smaller resistances, one for one
    heat_uncertainty: float = 0.03

    def document(self) -> dict[str, Any]:
        return {
            "folds": self.folds,
            "max_relative_std": self.max_relative_std,
            "max_heldout_ratio": self.max_heldout_ratio,
            "heldout_floor_k": self.heldout_floor_k,
            "min_rise_k": self.min_rise_k,
            "min_sample_rate_hz": self.min_sample_rate_hz,
            "min_duration_s": self.min_duration_s,
            "max_bins": self.max_bins,
            "heat_uncertainty": self.heat_uncertainty,
        }


@dataclass(frozen=True, slots=True)
class _Binned:
    """One joint's log averaged over bins."""

    t_mid: FloatArray
    dt: FloatArray
    torque_sq: FloatArray
    friction_w: FloatArray
    ambient_c: float
    ambient_offset: FloatArray
    winding: FloatArray | None
    housing: FloatArray | None


def _bin_edges(n: int, dt: float, max_bins: int) -> NDArray[np.int64]:
    """Sample indices that cut the log into bins of at least one second."""
    per = max(1, int(math.ceil(1.0 / dt)), int(math.ceil(n / max_bins)))
    return np.asarray(np.arange(0, n + 1, per), dtype=np.int64)


def _friction_power(
    time_s: FloatArray, q: FloatArray, friction: LuGreFriction
) -> FloatArray:
    """Friction loss (W) of one joint at each sample of its logged positions.

    A log at a few samples per second misses the peaks of a fast motion's speed, so between slow
    samples the position is a cubic spline, and the loss is averaged along it.
    """

    def loss(speed: FloatArray) -> FloatArray:
        f = np.where(np.abs(speed) > STANDSTILL_RAD_S, friction.steady(speed), 0.0)
        return np.asarray(np.abs(f * speed), dtype=np.float64)

    dt = float(np.median(np.diff(time_s)))
    if dt < 0.02:
        return loss(joint_speed(time_s, q[:, None])[:, 0])
    from scipy.interpolate import CubicSpline  # type: ignore[import-untyped]

    inside = time_s[:-1, None] + np.diff(time_s)[:, None] * np.array(
        [0.125, 0.375, 0.625, 0.875]
    )
    mean = loss(np.asarray(CubicSpline(time_s, q)(inside, 1))).mean(axis=1)
    return np.append(mean, mean[-1])


def _binned(
    log: JointLog,
    joint: str,
    friction: LuGreFriction,
    ambient_c: float | None,
    cfg: ThermalFitConfig,
    *,
    stride: int = 1,
) -> _Binned:
    """The heat sources and temperatures of one joint, from every ``stride``-th sample."""
    k = log.joints.index(joint)
    time_s = log.time_s[::stride]
    dt = float(np.median(np.diff(time_s)))
    edges = _bin_edges(time_s.size, dt, cfg.max_bins)

    def mean(x: FloatArray) -> FloatArray:
        total = np.add.reduceat(x[: edges[-1]], edges[:-1])
        return np.asarray(total / np.diff(edges), dtype=np.float64)

    air = None if log.ambient_c is None else log.ambient_c[::stride]
    offset: FloatArray
    if air is None:
        if ambient_c is None:
            raise ObservationError(
                "the log has no ambient_c column: give the air temperature as ambient_c"
            )
        reference, offset = float(ambient_c), np.zeros(edges.size - 1)
    else:
        reference = float(np.mean(air))
        offset = mean(air) - reference
    width = np.diff(edges) * dt
    return _Binned(
        t_mid=mean(time_s),
        dt=width,
        torque_sq=mean(log.tau[::stride, k] ** 2),
        friction_w=mean(_friction_power(time_s, log.q[::stride, k], friction)),
        ambient_c=reference,
        ambient_offset=offset,
        winding=mean(log.winding_c[joint][::stride])
        if joint in log.winding_c
        else None,
        housing=mean(log.housing_c[joint][::stride])
        if joint in log.housing_c
        else None,
    )


def simulate_network(
    data: _Binned, loss: float, theta: FloatArray, start: FloatArray
) -> FloatArray:
    """Bin-averaged ``(P, m, 2)`` winding and housing temperatures (C) for ``P`` value sets.

    ``theta`` is ``(P, 4)`` and ``start`` ``(P, 2)``, the temperatures (C) at the start.
    """
    maps = step_maps(
        data.dt[None, :],
        data.torque_sq[None, :],
        data.friction_w[None, :],
        np.asarray(loss),
        theta[:, None, :],
        data.ambient_c,
        data.ambient_offset[None, :],
    )
    p, m = theta.shape[0], data.dt.size
    x: FloatArray = np.ones((p, 3, 1))
    x[:, :2, 0] = start - data.ambient_c
    ends = np.empty((p, m + 1, 2))
    ends[:, 0] = x[:, :2, 0]
    for i in range(m):
        x = maps[:, i] @ x
        ends[:, i + 1] = x[:, :2, 0]
    return np.asarray(
        0.5 * (ends[:, 1:] + ends[:, :-1]) + data.ambient_c, dtype=np.float64
    )


@dataclass(frozen=True, slots=True)
class _Problem:
    """Which of the unknowns are free, and the measured temperatures they must reproduce."""

    data: _Binned
    loss: float
    free: tuple[int, ...]  # indices into theta
    fixed: FloatArray  # (4,) values used where not free

    def measured(self) -> FloatArray:
        parts = [v for v in (self.data.winding, self.data.housing) if v is not None]
        return np.concatenate(parts)

    def predict(self, x: FloatArray) -> FloatArray:
        """``(P, r)`` predicted readings for ``(P, len(free) + 2)`` unknowns."""
        theta = np.tile(self.fixed, (x.shape[0], 1))
        theta[:, list(self.free)] = np.exp(x[:, : len(self.free)])
        both = simulate_network(self.data, self.loss, theta, x[:, len(self.free) :])
        parts = []
        if self.data.winding is not None:
            parts.append(both[:, :, 0])
        if self.data.housing is not None:
            parts.append(both[:, :, 1])
        return np.concatenate(parts, axis=1)


@dataclass(frozen=True, slots=True)
class _Solution:
    x: FloatArray
    jac: FloatArray
    residual: FloatArray


_LOG_BOUNDS: Final = (
    (math.log(1.0e-2), math.log(1.0e5)),  # C_w, J/K
    (math.log(1.0e-4), math.log(1.0e3)),  # R_wh, K/W
    (math.log(1.0e-1), math.log(1.0e7)),  # C_h, J/K
    (math.log(1.0e-4), math.log(1.0e3)),  # R_ha, K/W
)


def _first_guess(problem: _Problem) -> FloatArray:
    """The best of a grid of time constants, each scaled so its rise fits the log."""
    data = problem.data
    y = problem.measured()
    x0 = np.array(
        [
            float((data.winding if data.winding is not None else y)[0]),
            float((data.housing if data.housing is not None else y)[0]),
        ]
    )
    thetas = []
    span = float(data.dt.sum())
    for t_w, t_h, share in itertools.product(
        (10.0, 40.0, 160.0),
        (0.1 * span, 0.3 * span, 1.0 * span, 3.0 * span),
        (0.1, 0.3, 0.6),
    ):
        r_wh, r_ha = share, 1.0 - share
        thetas.append((t_w / r_wh, r_wh, t_h / r_ha, r_ha))
    grid = np.array(thetas)
    grid = grid[grid[:, 2] > 2.0 * grid[:, 0]]
    if len(problem.free) == 2:
        # Only the housing is seen: the winding's two values are given.
        resistances = np.geomspace(0.02, 20.0, 12)
        times = np.geomspace(0.05, 5.0, 8) * span
        grid = np.array(
            [
                (problem.fixed[0], problem.fixed[1], t / r, r)
                for r, t in itertools.product(resistances, times)
            ]
        )
    x = np.column_stack(
        [np.log(grid[:, list(problem.free)]), np.tile(x0, (grid.shape[0], 1))]
    )
    if len(problem.free) == 4:
        # With the time constants held, the rise is close to proportional to the resistances.
        base = y - data.ambient_c
        for _ in range(3):
            rise = problem.predict(x) - data.ambient_c
            scale = np.clip(
                (rise @ base) / np.maximum(np.sum(rise * rise, axis=1), 1.0e-12),
                0.05,
                20.0,
            )
            x[:, 0] -= np.log(scale)
            x[:, 1] += np.log(scale)
            x[:, 2] -= np.log(scale)
            x[:, 3] += np.log(scale)
    misfit = np.sum((problem.predict(x) - y) ** 2, axis=1)
    return np.asarray(x[int(np.argmin(misfit))], dtype=np.float64)


def _solve(
    problem: _Problem,
    guess: FloatArray,
    keep: NDArray[np.bool_] | None = None,
    *,
    hold_start: bool = False,
) -> _Solution:
    """Least squares from ``guess`` on the readings in ``keep``.

    ``hold_start`` keeps the two starting temperatures at the guess.
    """
    from scipy.optimize import least_squares  # type: ignore[import-untyped]

    y = problem.measured()
    mask = np.ones(y.size, dtype=bool) if keep is None else keep
    n = len(problem.free)
    h = np.concatenate([np.full(n, 1.0e-4), np.full(2, 1.0e-2)])

    def residual(x: FloatArray) -> FloatArray:
        return np.asarray((problem.predict(x[None])[0] - y)[mask], dtype=np.float64)

    def jacobian(x: FloatArray) -> FloatArray:
        plus, minus = x[None] + np.diag(h), x[None] - np.diag(h)
        both = problem.predict(np.vstack([plus, minus]))
        diff = (both[: x.size] - both[x.size :]) / (2.0 * h[:, None])
        return np.asarray(diff.T[mask], dtype=np.float64)

    lo = np.array([_LOG_BOUNDS[i][0] for i in problem.free] + [-100.0, -100.0])
    hi = np.array([_LOG_BOUNDS[i][1] for i in problem.free] + [400.0, 400.0])
    x0 = np.clip(guess, lo + 1.0e-6, hi - 1.0e-6)
    m = n if hold_start else x0.size

    def whole(x: FloatArray) -> FloatArray:
        return np.concatenate([x, x0[m:]])

    res = least_squares(
        lambda x: residual(whole(x)),
        x0[:m],
        jac=lambda x: jacobian(whole(x))[:, :m],
        bounds=(lo[:m], hi[:m]),
        x_scale="jac",
        max_nfev=60,
    )
    return _Solution(
        whole(np.asarray(res.x, dtype=np.float64)),
        np.asarray(res.jac, dtype=np.float64),
        np.asarray(res.fun, dtype=np.float64),
    )


def _heldout_rms(problem: _Problem, full: _Solution, cfg: ThermalFitConfig) -> float:
    """RMS on each fifth of the log from the thermal values fitted to the other four.

    The starting temperatures stay those of the whole log: without its first fifth nothing says
    how warm the winding was.
    """
    bins = problem.data.dt.size
    channels = problem.measured().size // bins
    y = problem.measured()
    errors = []
    for fold in contiguous_folds(bins, cfg.folds):
        out = np.tile(fold, channels)
        sol = _solve(problem, full.x, ~out, hold_start=True)
        errors.append((problem.predict(sol.x[None])[0] - y)[out])
    e = np.concatenate(errors)
    return float(np.sqrt(np.mean(e * e)))


def _preview(data: _Binned, model: FloatArray) -> dict[str, Any]:
    n = data.t_mid.size
    idx = np.unique(np.linspace(0, n - 1, min(PREVIEW_POINTS, n)).astype(int))

    def pick(x: FloatArray | None) -> list[float] | None:
        return None if x is None else [round(float(v), 3) for v in x[idx]]

    return {
        "time_s": [round(float(v), 3) for v in data.t_mid[idx]],
        "winding_measured_c": pick(data.winding),
        "housing_measured_c": pick(data.housing),
        "winding_model_c": pick(model[:, 0]),
        "housing_model_c": pick(model[:, 1]),
    }


def _validate(
    log: JointLog,
    joint: str,
    friction: LuGreFriction,
    motor: MotorThermal,
    ambient_c: float | None,
    cfg: ThermalFitConfig,
) -> dict[str, Any]:
    """How well the fitted motor predicts another log.

    The temperatures at that log's start are taken from its first tenth (the winding and housing
    do not start equally warm); the misfit is on the rest.
    """
    data = _binned(log, joint, friction, ambient_c, cfg)
    if data.winding is None and data.housing is None:
        return {"rms_k": None, "note": "the validation log has no temperature of it"}
    assert motor.thermal is not None
    theta = np.asarray(motor.thermal, dtype=np.float64)[None]
    problem = _Problem(data, motor.copper_loss_w_per_nm2, (), theta[0])
    y = problem.measured()
    bins = data.dt.size
    head = np.arange(bins) < max(3, bins // 10)
    channels = y.size // bins
    use = np.tile(head, channels)
    # The prediction is linear in the two starting temperatures.
    base = np.full((1, 2), data.ambient_c)
    p0 = problem.predict(base)[0]
    cols = np.column_stack(
        [problem.predict(base + np.eye(2)[i][None])[0] - p0 for i in range(2)]
    )
    start, *_ = np.linalg.lstsq(cols[use], (y - p0)[use], rcond=1.0e-6)
    error = (p0 + cols @ start - y)[~use]
    return {
        "rms_k": round(float(np.sqrt(np.mean(error * error))), 4),
        "max_error_k": round(float(np.max(np.abs(error))), 4),
        "samples": int(error.size),
        "note": "temperatures at the start from the log's first tenth, misfit on the rest",
    }


def identify_motor_thermal(
    log: JointLog,
    motors: Mapping[str, MotorThermal],
    frictions: Mapping[str, LuGreFriction],
    *,
    ambient_c: float | None = None,
    joints: Sequence[str] | None = None,
    validation_log: JointLog | None = None,
    simulated: bool = False,
    config: ThermalFitConfig | None = None,
) -> tuple[dict[str, Any], list[MotorThermal]]:
    """Fit each logged motor's thermal values; ``(report, motors of the identified joints)``.

    ``motors`` must hold each joint's copper loss (and, where only the housing is measured, the
    winding's heat capacity and its resistance to the housing). ``simulated`` marks a log that
    FormaMech simulated, whose fit says nothing about a real motor.
    """
    cfg = ThermalFitConfig() if config is None else config
    if log.sample_rate_hz < cfg.min_sample_rate_hz:
        raise ObservationError(
            f"the log is sampled at {log.sample_rate_hz:.2g} Hz; at least "
            f"{cfg.min_sample_rate_hz:g} Hz is needed to see the squared torque of a motion"
        )
    if log.duration_s < cfg.min_duration_s:
        raise ObservationError(
            f"the log lasts {log.duration_s / 60.0:.1f} min; a motor's housing takes many "
            f"minutes to warm: log at least {cfg.min_duration_s / 60.0:g} min"
        )
    warm = [j for j in log.joints if j in log.winding_c or j in log.housing_c]
    if not warm:
        raise ObservationError(
            "the log has no temperatures: add winding_<joint>_c (the winding temperature the "
            "drive reports) or housing_<joint>_c columns"
        )
    wanted = list(warm if joints is None else joints)
    unknown = sorted(set(wanted) - set(log.joints))
    if unknown:
        raise ObservationError(f"the log has no joint {', '.join(unknown)}")
    rows: list[dict[str, Any]] = []
    fitted: list[MotorThermal] = []
    for joint in wanted:
        row, motor = _identify_one(
            log, joint, motors.get(joint), frictions[joint], ambient_c, cfg
        )
        if motor is not None:
            motor = replace(motor, source="fitted_simulated" if simulated else "fitted")
            if validation_log is not None and joint in validation_log.joints:
                row["validation"] = _validate(
                    validation_log, joint, frictions[joint], motor, ambient_c, cfg
                )
            if row["verdict"] == IdentificationVerdict.IDENTIFIED.value:
                fitted.append(motor)
        rows.append(row)
    verdicts = [r["verdict"] for r in rows]
    overall = (
        IdentificationVerdict.IDENTIFIED
        if all(v == "IDENTIFIED" for v in verdicts)
        else IdentificationVerdict.REFUSED
        if all(v == "REFUSED" for v in verdicts)
        else IdentificationVerdict.AMBIGUOUS
    )
    report: dict[str, Any] = {
        "schema": IDENTIFICATION_REPORT_SCHEMA,
        "kind": MOTOR_THERMAL_KIND,
        "verdict": overall.value,
        "reasons": [f"{r['joint']}: {m}" for r in rows for m in r["reasons"]],
        "observation": log.document(),
        "validation_observation": None
        if validation_log is None
        else validation_log.document(),
        "ambient_c": ambient_c,
        "settings": cfg.document(),
        "joints": rows,
        "identified_joints": [m.joint for m in fitted],
        "simulated_log": simulated,
        "epistemic_scope": EPISTEMIC_SCOPE,
        "experimental_validation": False,
    }
    report["receipt_sha256"] = identification_receipt(report)
    receipt = str(report["receipt_sha256"])
    return report, [replace(m, fit_receipt_sha256=receipt) for m in fitted]


def _identify_one(
    log: JointLog,
    joint: str,
    motor: MotorThermal | None,
    friction: LuGreFriction,
    ambient_c: float | None,
    cfg: ThermalFitConfig,
) -> tuple[dict[str, Any], MotorThermal | None]:
    refused = IdentificationVerdict.REFUSED.value
    sees = [
        w
        for w, m in (("winding", log.winding_c), ("housing", log.housing_c))
        if joint in m
    ]
    row: dict[str, Any] = {"joint": joint, "measured": sees, "reasons": []}
    reasons: list[str] = row["reasons"]
    if not sees:
        reasons.append("the log has no temperature of this motor")
    if motor is None:
        reasons.append(
            "no copper loss for this motor: give its winding resistance, torque constant and "
            "gear ratio (motors)"
        )
    if reasons or motor is None:
        return row | {"verdict": refused}, None
    data = _binned(log, joint, friction, ambient_c, cfg)
    first = data.winding if data.winding is not None else data.housing
    assert first is not None
    rise = float(np.max(first) - np.min(first))
    copper = motor.copper_loss_w_per_nm2 * float(
        np.average(data.torque_sq, weights=data.dt)
    )
    row["log"] = {
        "rise_k": round(rise, 3),
        "hottest_c": round(float(np.max(first)), 3),
        "rms_torque": round(
            float(np.sqrt(np.average(data.torque_sq, weights=data.dt))), 5
        ),
        "mean_copper_w": round(copper, 5),
        "mean_friction_w": round(
            float(np.average(data.friction_w, weights=data.dt)), 5
        ),
    }
    if rise < cfg.min_rise_k:
        reasons.append(
            f"the motor's temperature changes by only {rise:.1f} K in the log; at least "
            f"{cfg.min_rise_k:g} K is needed: work the joint harder or longer"
        )
        return row | {"verdict": refused}, None
    fixed = np.ones(4)
    free: tuple[int, ...] = (0, 1, 2, 3)
    if data.winding is None:
        c_w, r_wh = motor.winding_j_per_k, motor.winding_housing_k_per_w
        if c_w is None or r_wh is None:
            reasons.append(
                "only the housing is measured, so the log cannot see how much hotter the winding "
                "is: give winding_housing_k_per_w and winding_j_per_k (or "
                "winding_time_constant_s) from the datasheet, or log the winding temperature"
            )
            return row | {"verdict": refused}, None
        fixed[0], fixed[1] = c_w, r_wh
        free = (2, 3)
    problem = _Problem(data, motor.copper_loss_w_per_nm2, free, fixed)
    sol = _solve(problem, _first_guess(problem))
    n = len(free)
    theta = fixed.copy()
    theta[list(free)] = np.exp(sol.x[:n])
    dof = max(sol.residual.size - sol.x.size, 1)
    bins = data.dt.size
    channels = sol.residual.size // bins
    inflation = max(
        correlation_inflation(sol.residual[c * bins : (c + 1) * bins])
        for c in range(channels)
    )
    s2 = float(sol.residual @ sol.residual) / dof * inflation
    try:
        cov = s2 * np.linalg.inv(sol.jac.T @ sol.jac)
    except np.linalg.LinAlgError:
        cov = np.full((sol.x.size, sol.x.size), np.inf)
    # The heat comes from sampled torques. How far the values move when every other sample is left
    # out is part of their spread, and so is the share of the heat no sample caught.
    half = _Problem(
        _binned(log, joint, friction, ambient_c, cfg, stride=2),
        motor.copper_loss_w_per_nm2,
        free,
        fixed,
    )
    shift = _solve(half, sol.x).x - sol.x
    scale = np.zeros(sol.x.size)
    scale[:n] = [cfg.heat_uncertainty * (1.0 if i in (0, 2) else -1.0) for i in free]
    cov = cov + np.outer(scale, scale)
    rel = np.sqrt(np.maximum(np.diag(cov)[:n], 0.0))
    cov = cov + np.outer(shift, shift)
    sampled = float(np.max(np.abs(shift[:n])))
    fit_rms = float(np.sqrt(np.mean(sol.residual**2)))
    heldout = _heldout_rms(problem, sol, cfg)
    ambiguous: list[str] = []
    weak = [i for i, r in zip(free, rel, strict=True) if not r <= cfg.max_relative_std]
    at_bound = [
        i
        for i, v in zip(free, sol.x[:n], strict=True)
        if v < _LOG_BOUNDS[i][0] + 0.01 or v > _LOG_BOUNDS[i][1] - 0.01
    ]
    if set(weak) & {2, 3} or set(at_bound) & {2, 3}:
        slow = theta[2] * theta[3]
        ambiguous.append(
            "how the housing warms and cools is not fixed by the log (it lasts "
            f"{float(data.dt.sum()) / 60.0:.0f} min, the housing's time constant comes out at "
            f"{slow / 60.0:.0f} min): log until the temperature levels off, and the cool-down "
            "after it"
        )
    if set(weak) & {0, 1} or set(at_bound) & {0, 1}:
        ambiguous.append(
            "how much hotter the winding runs than the housing is not fixed by the log: let the "
            "torque step between hard work and rest, so the winding's own fast rise shows"
        )
    if not sampled <= cfg.max_relative_std:
        ambiguous.append(
            f"leaving out every other sample moves the values by up to {100.0 * sampled:.0f} %: "
            f"the torque changes faster than the log's {log.sample_rate_hz:.0f} Hz can follow, "
            "so log faster"
        )
    if heldout > max(cfg.max_heldout_ratio * fit_rms, cfg.heldout_floor_k):
        ambiguous.append(
            f"the model predicts held-out parts of the log to {heldout:.2f} K but fits them to "
            f"{fit_rms:.2f} K: something the model leaves out changes during the log (another "
            "joint's heat, a fan, a moving air temperature)"
        )
    reasons += ambiguous
    full_cov = np.zeros((4, 4))
    full_cov[np.ix_(free, free)] = cov[:n, :n]
    usable = bool(np.all(np.isfinite(full_cov)))
    model = simulate_network(
        data, motor.copper_loss_w_per_nm2, theta[None], sol.x[None, n:]
    )[0]
    row |= {
        "verdict": (
            IdentificationVerdict.AMBIGUOUS
            if ambiguous
            else IdentificationVerdict.IDENTIFIED
        ).value,
        "estimate": {
            name: fitted_value(
                float(theta[i]), float(full_cov[i, i]) * float(theta[i]) ** 2, unit
            )
            | {"fitted": i in free}
            for i, (name, unit) in enumerate(
                zip(THERMAL_NAMES, THERMAL_UNITS, strict=True)
            )
        },
        "winding_time_constant_s": round(float(theta[0] * theta[1]), 3),
        "housing_time_constant_s": round(float(theta[2] * theta[3]), 3),
        "start_c": [round(float(v), 3) for v in sol.x[n:]],
        "half_rate_shift": {
            THERMAL_NAMES[i]: round(float(v), 6)
            for i, v in zip(free, shift[:n], strict=True)
        },
        "fit_rms_k": round(fit_rms, 5),
        "heldout_rms_k": round(heldout, 5),
        "hottest_winding_c": round(float(np.max(model[:, 0])), 3),
        "preview": _preview(data, model),
        "validation": None,
    }
    if not usable:
        return row, None
    return row, replace(
        motor,
        winding_j_per_k=float(theta[0]),
        winding_housing_k_per_w=float(theta[1]),
        housing_j_per_k=float(theta[2]),
        housing_ambient_k_per_w=float(theta[3]),
        log_covariance=tuple(tuple(float(v) for v in r) for r in full_cov),
        hottest_logged_c=float(np.max(model[:, 0])),
    )


# --- a log to try it on -----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class WarmUpPlan:
    """A warm-up and cool-down: repeat the run with pauses, then stand still."""

    work_s: float = 2400.0
    cool_s: float = 1200.0
    block_s: float = (
        240.0  # work this long, then pause: the steps that show the winding
    )
    pause_s: float = 60.0
    sample_rate_hz: float = 10.0
    noise_k: float = 0.3
    resolution_k: float = 0.1
    torque_noise: float = 0.05
    # The logger's clock is not locked to the robot's: without this, a run that lasts a whole
    # number of samples would be read at the same few of its steps every time.
    clock_drift: float = 2.0e-4
    measure: tuple[str, ...] = ("winding",)
    seed: int = 0


def simulate_warm_up(
    cycle: HeatCycle,
    run_time_s: FloatArray,
    run_q: FloatArray,
    run_tau: FloatArray,
    run_friction: FloatArray,
    motors: Sequence[MotorThermal],
    plan: WarmUpPlan,
    *,
    ambient_c: float,
    kinds: Sequence[str],
    note: Mapping[str, Any],
) -> tuple[str, FloatArray, FloatArray]:
    """The log a warm-up of the robot would give with these motors.

    The run is played there and back (so the joints move without a jump), in blocks with pauses at
    standstill and no torque, and then the robot rests. Returns the CSV and the true winding
    temperatures over time, ``(times, (T, n))``. The heat between two samples is the cycle's own,
    not the sampled torque's, as on a real robot.
    """
    if cycle.playback != "there_and_back":
        raise ValueError("a warm-up is simulated with the run played there and back")
    n = len(motors)
    h = 1.0 / plan.sample_rate_hz
    steps = int(round((plan.work_s + plan.cool_s) / h))
    t = np.arange(steps + 1) * h
    period = plan.block_s + plan.pause_s
    # Where in the there-and-back cycle the robot is: it stops at the start of a cycle.
    cycles_per_block = max(1, int(plan.block_s // cycle.duration_s))
    busy_s = cycles_per_block * cycle.duration_s
    in_block = np.mod(t, period)
    working = (in_block < busy_s) & (t < plan.work_s)
    phase = np.where(
        working, np.mod(in_block * (1.0 + plan.clock_drift), cycle.duration_s), 0.0
    )
    half = 0.5 * cycle.duration_s
    back = phase > half
    at = run_time_s[0] + np.where(back, cycle.duration_s - phase, phase)
    q = np.column_stack([np.interp(at, run_time_s, run_q[:, k]) for k in range(n)])
    # A controller's torque jumps from step to step: the log reads the value of the nearest step
    # (a value between two steps would hide part of the heat).
    nearest = np.clip(
        np.searchsorted(0.5 * (run_time_s[1:] + run_time_s[:-1]), at),
        0,
        run_time_s.size - 1,
    )
    tau, fric = run_tau[nearest], run_friction[nearest]
    tau = np.where(back[:, None], tau - 2.0 * fric, tau) * working[:, None]
    # The heat of each sample interval, from the cycle's running integral.
    ends = np.concatenate([[0.0], np.cumsum(cycle.dt_s)])

    def interval_mean(values: FloatArray) -> FloatArray:
        area = np.vstack(
            [np.zeros((1, n)), np.cumsum(values * cycle.dt_s[:, None], axis=0)]
        )
        block_part = np.minimum(in_block, busy_s)
        blocks = np.floor(t / period)
        worked = np.where(
            t < plan.work_s,
            blocks * busy_s + block_part,
            _worked_by(plan.work_s, period, busy_s),
        )
        turns, rest = np.divmod(worked, cycle.duration_s)
        total = turns[:, None] * area[-1][None] + np.column_stack(
            [np.interp(rest, ends, area[:, k]) for k in range(n)]
        )
        return np.asarray(np.diff(total, axis=0) / h, dtype=np.float64)

    maps = step_maps(
        np.full((steps, 1), h),
        np.maximum(interval_mean(cycle.torque_sq), 0.0),
        np.maximum(interval_mean(cycle.friction_w), 0.0),
        np.array([[m.copper_loss_w_per_nm2 for m in motors]]),
        np.array([m.thermal for m in motors], dtype=np.float64)[None],
        ambient_c,
    )
    y = np.zeros((steps + 1, n, 2))
    x = np.zeros((n, 3, 1))
    x[:, 2, 0] = 1.0
    for i in range(steps):
        x = maps[i] @ x
        y[i + 1] = x[:, :2, 0]
    truth = y + ambient_c
    rng = np.random.default_rng(plan.seed)

    def read(values: FloatArray) -> FloatArray:
        noisy = values + rng.normal(0.0, plan.noise_k, values.shape)
        if plan.resolution_k > 0.0:
            noisy = np.round(noisy / plan.resolution_k) * plan.resolution_k
        return np.asarray(noisy, dtype=np.float64)

    names = [m.joint for m in motors]
    temps = {
        what: {j: read(truth[:, k, i]) for k, j in enumerate(names)}
        for i, what in enumerate(("winding", "housing"))
        if what in plan.measure
    }
    air = read(np.full(t.size, ambient_c))
    text = joint_log_csv(
        names,
        t,
        q,
        tau + rng.normal(0.0, plan.torque_noise, tau.shape),
        kinds=kinds,
        winding_c=temps.get("winding"),
        housing_c=temps.get("housing"),
        ambient_c=air,
        note=note,
    )
    return text, t, np.asarray(truth[:, :, 0], dtype=np.float64)


def _worked_by(until_s: float, period: float, busy_s: float) -> float:
    blocks, rest = divmod(until_s, period)
    return blocks * busy_s + min(rest, busy_s)


__all__ = (
    "EPISTEMIC_SCOPE",
    "MOTOR_THERMAL_KIND",
    "ThermalFitConfig",
    "WarmUpPlan",
    "identify_motor_thermal",
    "simulate_network",
    "simulate_warm_up",
)
