"""Proprioceptive material self-awareness for a soft actuator.

A soft finger softens in service: one overstretch leaves Mullins damage, a cut removes material,
and the elastomer ages. A controller that keeps using the stiffness it was commissioned with then
pushes the finger further than it thinks, and a safety filter built on that model guards the wrong
limit. This module lets the robot notice that from its own sensors, stop, measure itself again and
re-qualify its safety filter before it carries on.

**Self-model.** The robot describes its finger in one bending coordinate ``q`` (tip deflection, mm)
as a port-Hamiltonian system with the actuator force ``u`` (N) as input and the tip speed
``y = dq/dt`` as the power-conjugate output::

    H(q, p) = p^2 / (2 m) + W(q),   W(q) = k1 q^2 / 2 + k3 q^4 / 4
    dq/dt = dH/dp,                   dp/dt = -dW/dq - c dq/dt + u

so the energy balance is ``dH/dt = u y - D`` with dissipation ``D = c y^2 >= 0``. The robot fits
``(k1, k3, c)`` from a short excitation by impulse balance over windows (no differentiated
acceleration) under the bounds ``k1 > 0, k3 >= 0, c >= 0``: the fitted model is passive by
construction.

**Drift detection.** Over each window of a few control steps the robot computes the energy-balance
residual of its self-model from measured ``q, dq/dt`` and the command::

    r_w = [H(t_b) - H(t_a)] - integral (u y - c y^2) dt

A wrong stiffness is a wrong conservative potential, so its residual changes sign with the
direction of motion and cancels over a closed cycle; a wrong damping always has the same sign.
The residual is therefore split into an elastic statistic ``sign(dq) r_w / E_w`` and a dissipative
statistic ``r_w / E_w`` (``E_w`` the energy put in during the window). Each is standardized by its
spread in the first windows after commissioning and fed to a two-sided Page CUSUM. The largest
CUSUM value is also handed to the adaptive conformal safety filter as its out-of-distribution
distance, so margins widen while evidence of drift builds and the filter holds the finger safe
when the CUSUM crosses its threshold.

**Response.** On an alarm the finger is released (``u = 0``), then excited with a bounded
multi-sine that stays below the deflection the finger has already reached (so the probe cannot
add Mullins damage) and below a fraction of the limit, assuming the finger may have lost up to
``max_softening`` of its stiffness. The self-model is re-fitted on the first part of the
excitation, and the rest calibrates the split-conformal margin of a fresh safety filter. The run
carries on only if that re-qualification passes; otherwise the finger stays out of service.

**The plant stands in for hardware.** The finger the robot drives is simulated with what the
self-model leaves out: a Maxwell arm (stress relaxation) and Ogden-Roxburgh Mullins softening on
the lumped strain energy (the law :mod:`piginot.fem.visco_hysteresis_3d` uses per quadrature
point), plus sensor noise. The built-in finger is illustrative, not a measured actuator, and a
re-identified state is ``NOT_VERIFIED``: the safety margin is a statistical (conformal) one, not a
formal guarantee.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Any, Final, Literal

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import lsq_linear  # type: ignore[import-untyped]
from scipy.special import erf  # type: ignore[import-untyped]

from piginot.contracts.canonical import canonical_json_bytes
from piginot.contracts.state_machine import (
    StateMachineSpec,
    TransitionSpec,
    register_state_machine,
)
from piginot.robotics.adaptive_cbf import (
    AdaptiveConformalBarrierSpec,
    AdaptiveConformalCbfFilter,
)
from piginot.robotics.cbf import ControlSafetyState

FloatArray = NDArray[np.float64]
MATERIAL_AWARENESS_SCHEMA: Final = "formamech.soft-material-awareness-v1"
SELF_MODEL_SCHEMA: Final = "formamech.soft-actuator-self-model-v1"
# kg * mm/s^2 -> N and kg * mm^2/s^2 -> N mm
_KG_MM: Final = 1.0e-3
_BARRIER: Final = "deflection_mm"
DriftKind = Literal["none", "overload", "cut", "ageing"]
DRIFT_KINDS: Final[tuple[str, ...]] = ("none", "overload", "cut", "ageing")


def _sha(doc: object) -> str:
    return hashlib.sha256(canonical_json_bytes(doc)).hexdigest()


def _r(x: float, digits: int = 6) -> float:
    return float(round(float(x), digits))


def _rn(x: float, digits: int = 6) -> float | None:
    """Rounded value, or ``None`` when it is not finite (receipts hash finite JSON only)."""
    return _r(x, digits) if math.isfinite(float(x)) else None


class AwarenessState(StrEnum):
    """Where the self-aware finger is in its watch, stop, measure, re-qualify cycle."""

    COMMISSIONING = "COMMISSIONING"
    BASELINING = "BASELINING"
    MONITORING = "MONITORING"
    SAFE_HOLD = "SAFE_HOLD"
    EXCITING = "EXCITING"
    REQUALIFIED = "REQUALIFIED"
    OUT_OF_SERVICE = "OUT_OF_SERVICE"


AWARENESS_MACHINE: Final[StateMachineSpec[AwarenessState]] = register_state_machine(
    StateMachineSpec(
        machine_id="formamech.robotics.material_self_awareness",
        description=(
            "Soft actuator that watches its own energy balance: COMMISSIONING -> BASELINING -> "
            "MONITORING; on drift SAFE_HOLD -> EXCITING -> REQUALIFIED -> BASELINING, or "
            "OUT_OF_SERVICE when the re-fit does not re-qualify."
        ),
        states=tuple(AwarenessState),
        initial_states=(AwarenessState.COMMISSIONING,),
        terminal_states=(AwarenessState.OUT_OF_SERVICE,),
        transitions=(
            TransitionSpec(
                AwarenessState.COMMISSIONING,
                AwarenessState.BASELINING,
                "commissioned",
                "Self-model fitted and safety filter qualified on the commissioning excitation.",
            ),
            TransitionSpec(
                AwarenessState.COMMISSIONING,
                AwarenessState.OUT_OF_SERVICE,
                "commissioning_failed",
                "The commissioning fit or its conformal calibration did not qualify.",
            ),
            TransitionSpec(
                AwarenessState.BASELINING,
                AwarenessState.MONITORING,
                "baseline_ready",
                "Spread of the energy-balance residual in normal work recorded; CUSUM armed.",
            ),
            TransitionSpec(
                AwarenessState.MONITORING,
                AwarenessState.SAFE_HOLD,
                "drift_alarm",
                "Energy-balance CUSUM crossed its threshold.",
                guard_summary="max CUSUM >= h",
            ),
            TransitionSpec(
                AwarenessState.BASELINING,
                AwarenessState.SAFE_HOLD,
                "filter_hold",
                "The safety filter could not keep the deflection limit and held the finger.",
            ),
            TransitionSpec(
                AwarenessState.SAFE_HOLD,
                AwarenessState.EXCITING,
                "at_rest",
                "Finger released and at rest; bounded excitation starts.",
            ),
            TransitionSpec(
                AwarenessState.EXCITING,
                AwarenessState.REQUALIFIED,
                "requalify_pass",
                "Re-fit admissible, held-out fit good, conformal margin calibrated.",
            ),
            TransitionSpec(
                AwarenessState.EXCITING,
                AwarenessState.SAFE_HOLD,
                "requalify_retry",
                "Re-fit did not re-qualify; rest and measure again while attempts remain.",
            ),
            TransitionSpec(
                AwarenessState.EXCITING,
                AwarenessState.OUT_OF_SERVICE,
                "requalify_fail",
                "Re-fit not admissible or not good enough to re-qualify the safety filter.",
            ),
            TransitionSpec(
                AwarenessState.REQUALIFIED,
                AwarenessState.BASELINING,
                "resume",
                "Work resumes with the re-fitted self-model and the re-qualified filter.",
            ),
        ),
    )
)


# --------------------------------------------------------------------------------------------
# Plant: the simulated finger that stands in for hardware
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SoftFingerPlant:
    """Lumped soft finger (N, mm, s, kg) with what the self-model leaves out.

    ``F = eta(W, W_max) (k1 q + k3 q^3) + c dq/dt + s_M`` where ``s_M`` is a Maxwell arm
    (``ds/dt = k_M dq/dt - s / tau``) and ``eta`` the Ogden-Roxburgh softening on the lumped strain
    energy ``W = k1 q^2/2 + k3 q^4/4``: ``eta = 1 - erf((W_max - W) / (m + beta W_max)) / r``.
    """

    mass_kg: float = 0.02
    k1_n_per_mm: float = 0.5
    k3_n_per_mm3: float = 0.002
    damping_n_s_per_mm: float = 0.004
    maxwell_k_n_per_mm: float = 0.12
    maxwell_tau_s: float = 0.3
    mullins_r: float = 4.0
    mullins_m_n_mm: float = 40.0
    mullins_beta: float = 0.1

    def __post_init__(self) -> None:
        for name in (
            "mass_kg",
            "k1_n_per_mm",
            "maxwell_tau_s",
            "mullins_m_n_mm",
        ):
            v = float(getattr(self, name))
            if not (math.isfinite(v) and v > 0.0):
                raise ValueError(f"{name} must be positive")
        for name in (
            "k3_n_per_mm3",
            "damping_n_s_per_mm",
            "maxwell_k_n_per_mm",
            "mullins_beta",
        ):
            v = float(getattr(self, name))
            if not (math.isfinite(v) and v >= 0.0):
                raise ValueError(f"{name} must be non-negative")
        if not (math.isfinite(self.mullins_r) and self.mullins_r > 1.0):
            raise ValueError("mullins_r must be > 1 (the softening is at most 1 - 1/r)")

    def energy(self, q: float) -> float:
        return 0.5 * self.k1_n_per_mm * q * q + 0.25 * self.k3_n_per_mm3 * q**4

    def primary_force(self, q: float) -> float:
        return self.k1_n_per_mm * q + self.k3_n_per_mm3 * q**3

    def mullins_eta(self, q: float, w_max: float) -> float:
        w = self.energy(q)
        denom = self.mullins_m_n_mm + self.mullins_beta * w_max
        arg = max(w_max - w, 0.0) / denom
        return float(1.0 - float(erf(arg)) / self.mullins_r)

    def document(self) -> dict[str, Any]:
        return {
            "mass_kg": self.mass_kg,
            "k1_n_per_mm": self.k1_n_per_mm,
            "k3_n_per_mm3": self.k3_n_per_mm3,
            "damping_n_s_per_mm": self.damping_n_s_per_mm,
            "maxwell_k_n_per_mm": self.maxwell_k_n_per_mm,
            "maxwell_tau_s": self.maxwell_tau_s,
            "mullins_r": self.mullins_r,
            "mullins_m_n_mm": self.mullins_m_n_mm,
            "mullins_beta": self.mullins_beta,
        }


@dataclass(frozen=True, slots=True)
class DriftEvent:
    """What happens to the finger during the run.

    * ``overload``: an external push of ``severity`` N for ``duration_s`` (a jam) overstretches
      the finger, which leaves Mullins damage below the new maximum strain energy;
    * ``cut``: the stiffness drops by the fraction ``severity`` at ``start_s``;
    * ``ageing``: stiffness falls and damping rises by the fraction ``severity`` over ``duration_s``;
    * ``none``: a healthy finger, which shows how often the watch raises a false alarm.
    """

    kind: DriftKind = "overload"
    start_s: float = 9.0
    duration_s: float = 0.3
    severity: float = 28.0

    def __post_init__(self) -> None:
        if self.kind not in DRIFT_KINDS:
            raise ValueError(f"drift kind must be one of {', '.join(DRIFT_KINDS)}")
        if not (math.isfinite(self.start_s) and self.start_s >= 0.0):
            raise ValueError("start_s must be non-negative")
        if not (math.isfinite(self.duration_s) and self.duration_s > 0.0):
            raise ValueError("duration_s must be positive")
        if not math.isfinite(self.severity) or self.severity < 0.0:
            raise ValueError("severity must be non-negative")
        if self.kind in ("cut", "ageing") and self.severity >= 0.95:
            raise ValueError(
                "a cut or ageing severity is a stiffness fraction below 0.95"
            )

    def document(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "start_s": self.start_s,
            "duration_s": self.duration_s,
            "severity": self.severity,
        }

    def external_force(self, t: float) -> float:
        if self.kind != "overload":
            return 0.0
        if not (self.start_s <= t < self.start_s + self.duration_s):
            return 0.0
        phase = (t - self.start_s) / self.duration_s
        return float(self.severity * math.sin(math.pi * phase))

    def scales(self, t: float) -> tuple[float, float]:
        """Stiffness and damping multipliers of the finger at time ``t``."""
        if self.kind == "cut" and t >= self.start_s:
            return 1.0 - self.severity, 1.0
        if self.kind == "ageing" and t >= self.start_s:
            frac = min(1.0, (t - self.start_s) / self.duration_s)
            return 1.0 - self.severity * frac, 1.0 + self.severity * frac
        return 1.0, 1.0

    def excluded_window(self) -> tuple[float, float] | None:
        """Time the finger is pushed by something the controller does not command."""
        if self.kind != "overload":
            return None
        return self.start_s, self.start_s + self.duration_s + 0.2


@dataclass(slots=True)
class _PlantState:
    q: float = 0.0
    v: float = 0.0
    s_maxwell: float = 0.0
    w_max: float = 0.0


def _plant_step(
    plant: SoftFingerPlant,
    st: _PlantState,
    u: float,
    f_ext: float,
    k_scale: float,
    c_scale: float,
    dt: float,
    substeps: int,
) -> None:
    h = dt / substeps
    for _ in range(substeps):
        eta = plant.mullins_eta(st.q, st.w_max)
        f_el = k_scale * eta * plant.primary_force(st.q)
        f_d = c_scale * plant.damping_n_s_per_mm * st.v
        acc = (u + f_ext - f_el - f_d - st.s_maxwell) / (plant.mass_kg * _KG_MM)
        st.v += h * acc
        q_new = st.q + h * st.v
        decay = math.exp(-h / plant.maxwell_tau_s)
        st.s_maxwell = st.s_maxwell * decay + plant.maxwell_k_n_per_mm * (
            q_new - st.q
        ) * (plant.maxwell_tau_s / h) * (1.0 - decay)
        st.q = q_new
        st.w_max = max(st.w_max, plant.energy(st.q))


# --------------------------------------------------------------------------------------------
# Self-model: the robot's port-Hamiltonian description of its finger
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SoftActuatorSelfModel:
    """The robot's passive port-Hamiltonian model of its finger (N, mm, s, kg)."""

    mass_kg: float
    k1_n_per_mm: float
    k3_n_per_mm3: float
    damping_n_s_per_mm: float
    k1_std: float = 0.0
    k3_std: float = 0.0
    damping_std: float = 0.0
    heldout_r2: float = float("nan")
    windows_fitted: int = 0
    damping_at_passivity_bound: bool = False

    def elastic_force(self, q: float) -> float:
        return self.k1_n_per_mm * q + self.k3_n_per_mm3 * q**3

    def potential(self, q: float) -> float:
        return 0.5 * self.k1_n_per_mm * q * q + 0.25 * self.k3_n_per_mm3 * q**4

    def hamiltonian(self, q: float, v: float) -> float:
        return 0.5 * self.mass_kg * _KG_MM * v * v + self.potential(q)

    def deflection_for_force(self, force_n: float) -> float:
        """Static deflection under ``force_n`` (the elastic force is monotone)."""
        if force_n <= 0.0:
            return 0.0
        lo, hi = 0.0, max(1.0, force_n / self.k1_n_per_mm)
        while self.elastic_force(hi) < force_n:
            hi *= 2.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if self.elastic_force(mid) < force_n:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def rollout_max(
        self, q: float, v: float, controls: Sequence[float] | FloatArray, dt: float
    ) -> tuple[float, float, float]:
        """Return ``(q_end, v_end, max q)`` after applying ``controls`` one per period ``dt``."""
        m = self.mass_kg * _KG_MM
        h = 0.5 * dt
        q_max = q
        for u_raw in controls:
            u = float(u_raw)
            for _ in range(2):
                acc = (u - self.elastic_force(q) - self.damping_n_s_per_mm * v) / m
                v += h * acc
                q += h * v
            q_max = max(q_max, q)
        return q, v, q_max

    def document(self) -> dict[str, Any]:
        return {
            "schema": SELF_MODEL_SCHEMA,
            "mass_kg": _r(self.mass_kg),
            "k1_n_per_mm": _r(self.k1_n_per_mm),
            "k3_n_per_mm3": _r(self.k3_n_per_mm3, 8),
            "damping_n_s_per_mm": _r(self.damping_n_s_per_mm, 8),
            "k1_std": _rn(self.k1_std, 8),
            "k3_std": _rn(self.k3_std, 10),
            "damping_std": _rn(self.damping_std, 10),
            "heldout_r2": _rn(self.heldout_r2),
            "windows_fitted": self.windows_fitted,
            "damping_at_passivity_bound": self.damping_at_passivity_bound,
            "passive": self.k1_n_per_mm > 0.0
            and self.k3_n_per_mm3 >= 0.0
            and self.damping_n_s_per_mm >= 0.0,
        }


def _impulse_rows(
    q: FloatArray, v: FloatArray, u: FloatArray, dt: float, mass_kg: float, window: int
) -> tuple[FloatArray, FloatArray]:
    """Rows of ``[int q, int q^3, dq] . (k1, k3, c) = int u - m dv`` over disjoint windows."""
    rows: list[list[float]] = []
    rhs: list[float] = []
    n = q.size
    for a in range(0, n - window, window):
        b = a + window
        seg_q = q[a : b + 1]
        seg_u = u[a:b]
        iq = float(np.trapezoid(seg_q, dx=dt))
        iq3 = float(np.trapezoid(seg_q**3, dx=dt))
        rows.append([iq, iq3, float(q[b] - q[a])])
        rhs.append(float(np.sum(seg_u) * dt - mass_kg * _KG_MM * (v[b] - v[a])))
    return np.asarray(rows, dtype=np.float64), np.asarray(rhs, dtype=np.float64)


def identify_self_model(
    q: FloatArray,
    v: FloatArray,
    u: FloatArray,
    *,
    dt: float,
    mass_kg: float,
    window: int = 8,
    heldout_fraction: float = 0.25,
) -> SoftActuatorSelfModel:
    """Fit ``(k1, k3, c)`` by bounded least squares on the windowed impulse balance.

    ``u[i]`` is the force applied from sample ``i`` to ``i + 1``. The bounds ``k1 > 0, k3 >= 0,
    c >= 0`` make the fitted model passive. The last ``heldout_fraction`` of the windows is kept
    out of the fit and scores it (``heldout_r2``).
    """
    a_all, b_all = _impulse_rows(q, v, u, dt, mass_kg, window)
    n_rows = a_all.shape[0]
    if n_rows < 8:
        raise ValueError("the excitation is too short to identify the finger")
    n_fit = max(4, int(round(n_rows * (1.0 - heldout_fraction))))
    a_fit, b_fit = a_all[:n_fit], b_all[:n_fit]
    scale = np.maximum(np.max(np.abs(a_fit), axis=0), 1.0e-12)
    res = lsq_linear(
        a_fit / scale,
        b_fit,
        bounds=(np.array([1.0e-6, 0.0, 0.0]), np.array([np.inf, np.inf, np.inf])),
        method="bvls",
    )
    theta = np.asarray(res.x, dtype=np.float64) / scale
    resid = b_fit - a_fit @ theta
    dof = max(1, n_fit - 3)
    sigma2 = float(resid @ resid) / dof
    try:
        cov = sigma2 * np.linalg.inv(a_fit.T @ a_fit)
        std = np.sqrt(np.maximum(np.diag(cov), 0.0))
    except np.linalg.LinAlgError:
        std = np.full(3, np.nan)
    a_ho, b_ho = a_all[n_fit:], b_all[n_fit:]
    r2 = float("nan")
    if a_ho.shape[0] >= 2:
        ss_res = float(np.sum((b_ho - a_ho @ theta) ** 2))
        ss_tot = float(np.sum((b_ho - np.mean(b_ho)) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else float("nan")
    return SoftActuatorSelfModel(
        mass_kg=mass_kg,
        k1_n_per_mm=float(theta[0]),
        k3_n_per_mm3=float(theta[1]),
        damping_n_s_per_mm=float(theta[2]),
        k1_std=float(std[0]),
        k3_std=float(std[1]),
        damping_std=float(std[2]),
        heldout_r2=r2,
        windows_fitted=n_fit,
        damping_at_passivity_bound=bool(theta[2] <= 1.0e-12),
    )


# --------------------------------------------------------------------------------------------
# Energy-balance watch
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DriftWatchConfig:
    """Energy-balance residual windows and the CUSUM on them."""

    window_steps: int = 10
    baseline_windows: int = 108
    cusum_k: float = 1.0
    cusum_h: float = 10.0

    def __post_init__(self) -> None:
        if self.window_steps < 2:
            raise ValueError("window_steps must be >= 2")
        if self.baseline_windows < 10:
            raise ValueError("baseline_windows must be >= 10")
        if not (math.isfinite(self.cusum_k) and self.cusum_k > 0.0):
            raise ValueError("cusum_k must be positive")
        if not (math.isfinite(self.cusum_h) and self.cusum_h > 0.0):
            raise ValueError("cusum_h must be positive")


@dataclass(slots=True)
class EnergyBalanceWatch:
    """Windowed energy-balance residual of the self-model with two-sided CUSUMs."""

    model: SoftActuatorSelfModel
    config: DriftWatchConfig
    dt: float
    energy_floor_n_mm: float
    _buf_q: list[float] = field(default_factory=list)
    _buf_v: list[float] = field(default_factory=list)
    _buf_u: list[float] = field(default_factory=list)
    _base: list[tuple[float, float, float]] = field(default_factory=list)
    motion_threshold_mm: float = 0.05
    _mu: list[tuple[float, float]] = field(default_factory=lambda: [(0.0, 0.0)] * 3)
    _sd: list[tuple[float, float]] = field(default_factory=lambda: [(1.0, 1.0)] * 3)
    armed: bool = False
    s_pos: list[float] = field(default_factory=lambda: [0.0, 0.0])
    s_neg: list[float] = field(default_factory=lambda: [0.0, 0.0])
    last_elastic: float = 0.0
    last_dissipative: float = 0.0

    @property
    def statistic(self) -> float:
        return float(max(*self.s_pos, *self.s_neg)) if self.armed else 0.0

    def reset(self, model: SoftActuatorSelfModel) -> None:
        self.model = model
        self._buf_q.clear()
        self._buf_v.clear()
        self._buf_u.clear()
        self._base.clear()
        self.armed = False
        self.s_pos = [0.0, 0.0]
        self.s_neg = [0.0, 0.0]

    def push(self, q: float, v: float, u: float) -> bool:
        """Add one control step (state at its start, command over it); True when a window closes."""
        self._buf_q.append(q)
        self._buf_v.append(v)
        self._buf_u.append(u)
        if len(self._buf_q) <= self.config.window_steps:
            return False
        qa = np.asarray(self._buf_q, dtype=np.float64)
        va = np.asarray(self._buf_v, dtype=np.float64)
        ua = np.asarray(self._buf_u[:-1], dtype=np.float64)
        m = self.model
        dh = m.hamiltonian(float(qa[-1]), float(va[-1])) - m.hamiltonian(
            float(qa[0]), float(va[0])
        )
        # power in over each step: command times the mean speed of the step
        v_mid = 0.5 * (va[:-1] + va[1:])
        supplied = float(np.sum(ua * v_mid) * self.dt)
        dissipated = float(np.sum(m.damping_n_s_per_mm * v_mid * v_mid) * self.dt)
        residual = dh - (supplied - dissipated)
        throughput = (
            float(np.sum(np.abs(ua * v_mid)) * self.dt) + self.energy_floor_n_mm
        )
        dq = float(qa[-1] - qa[0])
        direction = float(np.sign(dq))
        # loading, unloading and holding windows have their own baseline: the parts of the
        # finger the self-model leaves out (relaxation, Mullins) show up differently in each
        cls = (
            0
            if dq > self.motion_threshold_mm
            else (1 if dq < -self.motion_threshold_mm else 2)
        )
        z_el = direction * residual / throughput
        z_d = residual / throughput
        self.last_elastic, self.last_dissipative = z_el, z_d
        # windows share their end point with the next one
        del self._buf_q[:-1]
        del self._buf_v[:-1]
        del self._buf_u[:-1]
        if not self.armed:
            self._base.append((float(cls), z_el, z_d))
            if len(self._base) >= self.config.baseline_windows:
                arr = np.asarray(self._base, dtype=np.float64)
                for c in range(3):
                    sel = arr[arr[:, 0] == c, 1:]
                    if sel.shape[0] >= 3:
                        mean = np.mean(sel, axis=0)
                        sd = np.maximum(np.std(sel, axis=0, ddof=1), 1.0e-3)
                    else:
                        mean = np.mean(arr[:, 1:], axis=0)
                        sd = np.maximum(np.std(arr[:, 1:], axis=0, ddof=1), 1.0e-3)
                    self._mu[c] = (float(mean[0]), float(mean[1]))
                    self._sd[c] = (float(sd[0]), float(sd[1]))
                self.armed = True
            return True
        k = self.config.cusum_k
        for i, z in enumerate((z_el, z_d)):
            zs = (z - self._mu[cls][i]) / self._sd[cls][i]
            self.s_pos[i] = max(0.0, self.s_pos[i] + zs - k)
            self.s_neg[i] = max(0.0, self.s_neg[i] - zs - k)
        return True

    @property
    def alarm(self) -> bool:
        return self.armed and self.statistic >= self.config.cusum_h

    def alarm_channel(self) -> str:
        names = ("elastic (stiffness)", "dissipative (damping)")
        vals = [max(self.s_pos[i], self.s_neg[i]) for i in range(2)]
        return names[int(np.argmax(vals))]


# --------------------------------------------------------------------------------------------
# Closed loop
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class AwarenessRunConfig:
    """Task, limits, sensors and the response protocol of one run (N, mm, s)."""

    duration_s: float = 24.0
    control_dt_s: float = 0.005
    deflection_limit_mm: float = 20.0
    grasp_deflection_mm: float = 15.0
    grasp_period_s: float = 1.8
    max_force_n: float = 40.0
    feedback_gain_fraction: float = 0.3
    prediction_horizon_steps: int = 8
    alpha: float = 0.05
    excitation_s: float = 4.0
    excitation_fraction: float = 0.75
    max_softening: float = 0.5
    min_heldout_r2: float = 0.9
    requalification_attempts: int = 2
    sensor_noise_mm: float = 0.005
    speed_noise_mm_s: float = 0.5
    force_noise_n: float = 0.02
    seed: int = 0
    watch: DriftWatchConfig = DriftWatchConfig()

    def __post_init__(self) -> None:
        if not (math.isfinite(self.duration_s) and 4.0 <= self.duration_s <= 120.0):
            raise ValueError("duration_s must be between 4 and 120")
        if not (
            math.isfinite(self.control_dt_s) and 0.0005 <= self.control_dt_s <= 0.02
        ):
            raise ValueError("control_dt_s must be between 0.5 and 20 ms")
        if not (
            self.deflection_limit_mm > 0.0 and math.isfinite(self.deflection_limit_mm)
        ):
            raise ValueError("deflection_limit_mm must be positive")
        if not (0.0 < self.grasp_deflection_mm < self.deflection_limit_mm):
            raise ValueError("grasp_deflection_mm must be positive and below the limit")
        if not (0.6 <= self.grasp_period_s <= 20.0):
            raise ValueError("grasp_period_s must be between 0.6 and 20 s")
        if not (0.0 < self.alpha < 0.5):
            raise ValueError("alpha must lie in (0, 0.5)")
        if not (1.0 <= self.excitation_s <= 20.0):
            raise ValueError("excitation_s must be between 1 and 20 s")
        if not (0.2 <= self.excitation_fraction <= 0.95):
            raise ValueError("excitation_fraction must be between 0.2 and 0.95")
        if not (0.0 <= self.max_softening < 0.95):
            raise ValueError("max_softening must be in [0, 0.95)")
        if not (1 <= self.requalification_attempts <= 5):
            raise ValueError("requalification_attempts must be between 1 and 5")
        if self.prediction_horizon_steps < 1:
            raise ValueError("prediction_horizon_steps must be >= 1")
        for name in ("sensor_noise_mm", "speed_noise_mm_s", "force_noise_n"):
            v = float(getattr(self, name))
            if not (math.isfinite(v) and v >= 0.0):
                raise ValueError(f"{name} must be non-negative")


def grasp_reference(t: float, cfg: AwarenessRunConfig) -> tuple[float, float, float]:
    """Repeated grasp: close, hold, open, rest, as smooth cosine ramps. Returns (q, dq, ddq)."""
    per = cfg.grasp_period_s
    ramp = 0.22 * per
    hold = 0.33 * per
    a = cfg.grasp_deflection_mm
    tau = t % per
    if tau < ramp:
        ph = math.pi * tau / ramp
        w = math.pi / ramp
        return (
            0.5 * a * (1 - math.cos(ph)),
            0.5 * a * w * math.sin(ph),
            0.5 * a * w * w * math.cos(ph),
        )
    if tau < ramp + hold:
        return a, 0.0, 0.0
    if tau < 2 * ramp + hold:
        ph = math.pi * (tau - ramp - hold) / ramp
        w = math.pi / ramp
        return (
            0.5 * a * (1 + math.cos(ph)),
            -0.5 * a * w * math.sin(ph),
            -0.5 * a * w * w * math.cos(ph),
        )
    return 0.0, 0.0, 0.0


_EXCITATION_HZ: Final = (0.35, 0.9, 1.7, 3.1, 5.3)


def _excitation_profile(
    n: int,
    dt: float,
    model: SoftActuatorSelfModel,
    q_cap: float,
    cfg: AwarenessRunConfig,
) -> FloatArray:
    """Bounded multi-sine force whose static deflection stays below ``q_cap``.

    The bound assumes the finger may be up to ``max_softening`` softer than its current model.
    """
    soft = replace(
        model,
        k1_n_per_mm=model.k1_n_per_mm * (1.0 - cfg.max_softening),
        k3_n_per_mm3=model.k3_n_per_mm3 * (1.0 - cfg.max_softening),
    )
    f_cap = soft.elastic_force(q_cap)
    t = np.arange(n, dtype=np.float64) * dt
    phases = np.linspace(0.0, 2.0 * math.pi, len(_EXCITATION_HZ), endpoint=False)
    sig = np.zeros(n, dtype=np.float64)
    for f, ph in zip(_EXCITATION_HZ, phases, strict=True):
        sig += np.sin(2.0 * math.pi * f * t + ph * ph)
    sig = (sig - sig.min()) / max(float(np.ptp(sig)), 1.0e-12)
    # fade in and out so the finger starts and ends at rest
    ramp = np.minimum(1.0, np.minimum(t, t[-1] - t) / 0.3)
    return np.asarray(0.9 * f_cap * sig * ramp, dtype=np.float64)


def conformal_margin(scores: Sequence[float], alpha: float) -> float | None:
    """Split-conformal upper quantile ``ceil((n+1)(1-alpha))``-th smallest score, or None."""
    arr = np.sort(np.asarray(scores, dtype=np.float64))
    n = arr.size
    rank = math.ceil((n + 1) * (1.0 - alpha))
    if n == 0 or rank > n:
        return None
    return float(max(0.0, arr[rank - 1]))


def _prediction_scores(
    model: SoftActuatorSelfModel,
    q: FloatArray,
    v: FloatArray,
    u: FloatArray,
    dt: float,
    horizon: int,
    stride: int,
) -> list[float]:
    """H-step deflection prediction errors (observed minus predicted) of ``model``."""
    out: list[float] = []
    for a in range(0, q.size - horizon - 1, stride):
        q_end, _, _ = model.rollout_max(
            float(q[a]), float(v[a]), u[a : a + horizon], dt
        )
        out.append(float(q[a + horizon] - q_end))
    return out


@dataclass(slots=True)
class _Requalification:
    passed: bool
    model: SoftActuatorSelfModel
    margin_mm: float | None
    calibration_points: int
    reasons: list[str]
    reachable_deflection_mm: float

    def document(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "self_model": self.model.document(),
            "conformal_margin_mm": None
            if self.margin_mm is None
            else _r(self.margin_mm),
            "calibration_points": self.calibration_points,
            "reasons": list(self.reasons),
            "reachable_deflection_mm": _r(self.reachable_deflection_mm),
            "claim_level": "NOT_VERIFIED",
        }


def _qualify(
    q: FloatArray,
    v: FloatArray,
    u: FloatArray,
    cfg: AwarenessRunConfig,
    mass_kg: float,
) -> _Requalification:
    """Fit on the first 60 % of an excitation, calibrate the conformal margin on the rest."""
    dt = cfg.control_dt_s
    split = int(0.6 * q.size)
    model = identify_self_model(
        q[: split + 1], v[: split + 1], u[:split], dt=dt, mass_kg=mass_kg
    )
    h = cfg.prediction_horizon_steps
    scores = _prediction_scores(
        model, q[split:], v[split:], u[split:], dt, h, max(1, h // 2)
    )
    margin = conformal_margin(scores, cfg.alpha)
    reasons: list[str] = []
    if not (model.k1_n_per_mm > 0.0 and model.k3_n_per_mm3 >= 0.0):
        reasons.append("the fitted stiffness is not positive")
    if not (math.isfinite(model.heldout_r2) and model.heldout_r2 >= cfg.min_heldout_r2):
        reasons.append(
            f"held-out fit R^2 {model.heldout_r2:.3f} is below {cfg.min_heldout_r2:.2f}"
        )
    if margin is None:
        reasons.append(
            f"{len(scores)} calibration points are too few for a {1 - cfg.alpha:.0%} margin"
        )
    reach = cfg.deflection_limit_mm - (margin or 0.0)
    if reach < cfg.grasp_deflection_mm:
        reasons.append(
            f"the conformal margin leaves {max(reach, 0.0):.1f} mm, less than the "
            f"{cfg.grasp_deflection_mm:g} mm grasp"
        )
    return _Requalification(
        passed=not reasons,
        model=model,
        margin_mm=margin,
        calibration_points=len(scores),
        reasons=reasons,
        reachable_deflection_mm=max(0.0, reach),
    )


def _make_filter(
    margin_mm: float, cfg: AwarenessRunConfig
) -> AdaptiveConformalCbfFilter:
    h = cfg.watch.cusum_h
    return AdaptiveConformalCbfFilter(
        (
            AdaptiveConformalBarrierSpec(
                name=_BARRIER,
                safety_limit=cfg.deflection_limit_mm,
                base_margin=margin_mm,
                alpha_target=cfg.alpha,
                # decay 0: the predicted worst deflection over the horizon must stay inside
                gamma_cbf=1.0 / cfg.control_dt_s,
                min_margin=0.0,
                window_size=60,
            ),
        ),
        u_min=np.array([0.0]),
        u_max=np.array([cfg.max_force_n]),
        safe_hold_action=np.array([0.0]),
        soft_ood_threshold=0.5 * h,
        hard_ood_threshold=h,
        ood_margin_gain=1.0,
        dt_s=cfg.control_dt_s,
    )


@dataclass(slots=True)
class _Trace:
    t: list[float] = field(default_factory=list)
    q_true: list[float] = field(default_factory=list)
    q_ref: list[float] = field(default_factory=list)
    u_nom: list[float] = field(default_factory=list)
    u: list[float] = field(default_factory=list)
    margin: list[float] = field(default_factory=list)
    cusum: list[float] = field(default_factory=list)
    residual_el: list[float] = field(default_factory=list)
    residual_d: list[float] = field(default_factory=list)
    stiffness_true: list[float] = field(default_factory=list)
    stiffness_model: list[float] = field(default_factory=list)
    mode: list[str] = field(default_factory=list)


def _secant(force: float, q: float) -> float:
    return force / q if q > 0.0 else float("nan")


def simulate_arm(
    *,
    aware: bool,
    plant: SoftFingerPlant,
    drift: DriftEvent,
    cfg: AwarenessRunConfig,
    commissioning: _Requalification,
    commissioning_state: _PlantState,
    q_max_seen0: float,
    record_every: int,
) -> dict[str, Any]:
    """Run the grasp task with or without the self-awareness loop from the commissioned state."""
    dt = cfg.control_dt_s
    rng = np.random.default_rng(cfg.seed + 1)
    st = _PlantState(
        commissioning_state.q,
        commissioning_state.v,
        commissioning_state.s_maxwell,
        commissioning_state.w_max,
    )
    model = commissioning.model
    margin0 = float(commissioning.margin_mm or 0.0)
    filt = _make_filter(margin0, cfg)
    watch = EnergyBalanceWatch(
        model=model,
        config=cfg.watch,
        dt=dt,
        energy_floor_n_mm=0.02 * model.potential(cfg.grasp_deflection_mm),
    )
    state = AwarenessState.BASELINING
    q_working_ref = cfg.grasp_deflection_mm
    events: list[dict[str, Any]] = []
    trace = _Trace()
    n_steps = int(round(cfg.duration_s / dt))
    hz = cfg.prediction_horizon_steps
    hist_x: list[tuple[float, float]] = []
    hist_u: list[float] = []
    hold_started = 0.0
    exc_profile: FloatArray | None = None
    exc_i = 0
    exc_q: list[float] = []
    exc_v: list[float] = []
    exc_u: list[float] = []
    task_clock = 0.0
    excluded = drift.excluded_window()
    violation_steps = 0
    max_q_counted = 0.0
    track_err: list[float] = []
    hold_steps = 0
    requalifications: list[dict[str, Any]] = []
    q_max_seen = q_max_seen0
    alarm_time: float | None = None
    attempts = 0
    filter_release_steps = 0
    peak_cusum_before_drift = 0.0
    filter_states: dict[str, int] = {}

    for k in range(n_steps):
        t = k * dt
        q_meas = st.q + float(rng.normal(0.0, cfg.sensor_noise_mm))
        v_meas = st.v + float(rng.normal(0.0, cfg.speed_noise_mm_s))
        q_max_seen = max(q_max_seen, q_meas)
        margin_now = float("nan")
        u_nom = 0.0
        if state in (AwarenessState.BASELINING, AwarenessState.MONITORING):
            qr, vr, ar = grasp_reference(task_clock, cfg)
            kp = cfg.feedback_gain_fraction * model.k1_n_per_mm
            kd = 2.0 * math.sqrt(kp * model.mass_kg * _KG_MM) + 0.0
            u_nom = (
                model.elastic_force(qr)
                + model.damping_n_s_per_mm * vr
                + model.mass_kg * _KG_MM * ar
                + kp * (qr - q_meas)
                + kd * (vr - v_meas)
            )
            ood = watch.statistic if aware else 0.0

            def _current(
                x: FloatArray, _ood: float = ood
            ) -> tuple[dict[str, float], float]:
                return {_BARRIER: float(x[0])}, _ood

            def _predict(
                x: FloatArray,
                u_vec: FloatArray,
                _m: SoftActuatorSelfModel = model,
                _ood: float = ood,
            ) -> tuple[dict[str, float], float]:
                _, _, qm = _m.rollout_max(
                    float(x[0]), float(x[1]), [float(u_vec[0])] * hz, dt
                )
                return {_BARRIER: qm}, _ood

            res = filt.filter_action(
                np.array([q_meas, v_meas]),
                np.array([u_nom]),
                eval_current_qois=_current,
                predict_next_qois=_predict,
            )
            filter_states[res.state.value] = filter_states.get(res.state.value, 0) + 1
            if res.state is ControlSafetyState.SAFE_HOLD_OOD:
                filter_release_steps += 1
            if drift.kind == "none" or t < drift.start_s:
                peak_cusum_before_drift = max(peak_cusum_before_drift, watch.statistic)
            u_cmd = float(res.u_safe[0])
            margin_now = float(res.adaptive_margins.get(_BARRIER, float("nan")))
            if (
                aware
                and res.state is ControlSafetyState.SAFE_HOLD_OOD
                and (watch.alarm or state is AwarenessState.BASELINING)
            ):
                trigger = "drift_alarm" if watch.alarm else "filter_hold"
                alarm_time = t if alarm_time is None else alarm_time
                events.append(
                    {
                        "t_s": _r(t, 4),
                        "kind": trigger,
                        "detail": (
                            f"energy-balance CUSUM {watch.statistic:.1f} crossed {cfg.watch.cusum_h:g} "
                            f"on the {watch.alarm_channel()} channel; finger released"
                            if watch.alarm
                            else "the safety filter could not keep the limit; finger released"
                        ),
                    }
                )
                state = AwarenessState.SAFE_HOLD
                hold_started = t
                u_cmd = 0.0
            if state in (AwarenessState.BASELINING, AwarenessState.MONITORING):
                task_clock += dt
                track_err.append(q_meas - qr)
        elif state is AwarenessState.SAFE_HOLD:
            u_cmd = 0.0
            hold_steps += 1
            at_rest = abs(v_meas) < 2.0 and q_meas < 0.5
            rest_needed = 0.0 if attempts == 0 else 1.0
            if (
                at_rest and t - hold_started >= rest_needed
            ) or t - hold_started > 1.0 + rest_needed:
                state = AwarenessState.EXCITING
                cap = min(cfg.excitation_fraction * cfg.deflection_limit_mm, q_max_seen)
                n_exc = int(round(cfg.excitation_s / dt))
                exc_profile = _excitation_profile(n_exc, dt, model, cap, cfg)
                exc_i = 0
                exc_q, exc_v, exc_u = [], [], []
                events.append(
                    {
                        "t_s": _r(t, 4),
                        "kind": "excite",
                        "detail": (
                            f"bounded {cfg.excitation_s:g} s excitation, kept below {cap:.1f} mm "
                            f"(at most the {q_max_seen:.1f} mm the finger has already reached)"
                        ),
                    }
                )
        if state is AwarenessState.EXCITING:
            assert exc_profile is not None
            hold_steps += 1
            cap_guard = min(
                cfg.excitation_fraction * cfg.deflection_limit_mm, q_max_seen
            )
            u_cmd = float(exc_profile[exc_i]) if q_meas <= cap_guard else 0.0
            exc_q.append(q_meas)
            exc_v.append(v_meas)
            exc_u.append(u_cmd)
            exc_i += 1
            if exc_i >= exc_profile.size:
                exc_q.append(q_meas)
                exc_v.append(v_meas)
                rq = _qualify(
                    np.asarray(exc_q),
                    np.asarray(exc_v),
                    np.asarray(exc_u),
                    cfg,
                    plant.mass_kg,
                )
                rq_doc = rq.document()
                rq_doc["t_s"] = _r(t, 4)
                f_old = model.elastic_force(q_working_ref)
                f_new = rq.model.elastic_force(q_working_ref)
                rq_doc["stiffness_change_at_grasp"] = _r(f_new / f_old - 1.0)
                rq_doc["damping_change"] = (
                    _rn(rq.model.damping_n_s_per_mm / model.damping_n_s_per_mm - 1.0)
                    if model.damping_n_s_per_mm > 0
                    else None
                )
                requalifications.append(rq_doc)
                if rq.passed:
                    model = rq.model
                    filt = _make_filter(float(rq.margin_mm or 0.0), cfg)
                    watch.reset(model)
                    watch.energy_floor_n_mm = 0.02 * model.potential(
                        cfg.grasp_deflection_mm
                    )
                    events.append(
                        {
                            "t_s": _r(t, 4),
                            "kind": "requalified",
                            "detail": (
                                f"re-fitted: stiffness at the grasp {100 * (f_new / f_old - 1):+.0f} %, "
                                f"new conformal margin {float(rq.margin_mm or 0.0):.2f} mm; "
                                "claim reset to NOT_VERIFIED"
                            ),
                        }
                    )
                    state = AwarenessState.BASELINING
                    attempts = 0
                elif attempts + 1 < cfg.requalification_attempts:
                    attempts += 1
                    events.append(
                        {
                            "t_s": _r(t, 4),
                            "kind": "requalify_failed",
                            "detail": "; ".join(rq.reasons)
                            + "; resting and measuring again",
                        }
                    )
                    state = AwarenessState.SAFE_HOLD
                    hold_started = t
                else:
                    events.append(
                        {
                            "t_s": _r(t, 4),
                            "kind": "out_of_service",
                            "detail": "; ".join(rq.reasons),
                        }
                    )
                    state = AwarenessState.OUT_OF_SERVICE
        elif state is AwarenessState.OUT_OF_SERVICE:
            u_cmd = 0.0
            hold_steps += 1

        # the unaware arm computes the same residual for comparison but never acts on it
        was_armed = watch.armed
        if state in (AwarenessState.BASELINING, AwarenessState.MONITORING):
            watch.push(q_meas, v_meas, u_cmd)
            if watch.armed and not was_armed:
                state = AwarenessState.MONITORING
                events.append(
                    {
                        "t_s": _r(t, 4),
                        "kind": "armed",
                        "detail": "energy-balance baseline recorded; drift watch armed"
                        if aware
                        else "energy-balance baseline recorded (watch not acted on)",
                    }
                )

        # lagged conformal update on the H-step prediction under the commands actually applied
        if state in (AwarenessState.BASELINING, AwarenessState.MONITORING):
            hist_x.append((q_meas, v_meas))
            hist_u.append(u_cmd)
            if len(hist_x) > hz:
                q0, v0 = hist_x[-hz - 1]
                q_pred, _, _ = model.rollout_max(q0, v0, hist_u[-hz - 1 : -1], dt)
                filt.update_online(
                    np.array([q0, v0]), {_BARRIER: q_pred}, {_BARRIER: q_meas}
                )
                del hist_x[: -hz - 1]
                del hist_u[: -hz - 1]
        else:
            hist_x.clear()
            hist_u.clear()

        u_applied = u_cmd + float(rng.normal(0.0, cfg.force_noise_n))
        k_scale, c_scale = drift.scales(t)
        _plant_step(
            plant,
            st,
            max(0.0, u_applied),
            drift.external_force(t),
            k_scale,
            c_scale,
            dt,
            substeps=5,
        )
        in_excluded = excluded is not None and excluded[0] <= t < excluded[1]
        if not in_excluded:
            max_q_counted = max(max_q_counted, st.q)
            if st.q > cfg.deflection_limit_mm:
                violation_steps += 1

        if k % record_every == 0:
            eta = plant.mullins_eta(q_working_ref * 0.999, st.w_max)
            trace.t.append(_r(t, 4))
            trace.q_true.append(_r(st.q, 4))
            trace.q_ref.append(
                _r(grasp_reference(task_clock, cfg)[0], 4)
                if state in (AwarenessState.BASELINING, AwarenessState.MONITORING)
                else 0.0
            )
            trace.u_nom.append(_r(u_nom, 4))
            trace.u.append(_r(u_cmd, 4))
            trace.margin.append(_r(margin_now, 4) if math.isfinite(margin_now) else 0.0)
            trace.cusum.append(_r(watch.statistic, 3))
            trace.residual_el.append(_r(watch.last_elastic, 5))
            trace.residual_d.append(_r(watch.last_dissipative, 5))
            trace.stiffness_true.append(
                _r(
                    _secant(
                        k_scale * eta * plant.primary_force(q_working_ref),
                        q_working_ref,
                    ),
                    5,
                )
            )
            trace.stiffness_model.append(
                _r(_secant(model.elastic_force(q_working_ref), q_working_ref), 5)
            )
            trace.mode.append(state.value)

    err = np.asarray(track_err, dtype=np.float64)
    drift_start = drift.start_s if drift.kind != "none" else None
    false_alarms = sum(
        1
        for e in events
        if e["kind"] in ("drift_alarm", "filter_hold")
        and (drift_start is None or float(e["t_s"]) < drift_start)
    )
    first_alarm_after = next(
        (
            float(e["t_s"])
            for e in events
            if e["kind"] in ("drift_alarm", "filter_hold")
            and drift_start is not None
            and float(e["t_s"]) >= drift_start
        ),
        None,
    )
    return {
        "aware": aware,
        "final_state": state.value,
        "events": events,
        "requalifications": requalifications,
        "final_self_model": model.document(),
        "metrics": {
            "limit_exceeded_s": _r(violation_steps * dt, 4),
            "max_deflection_mm": _r(max_q_counted, 4),
            "overshoot_mm": _r(max(0.0, max_q_counted - cfg.deflection_limit_mm), 4),
            "tracking_rms_mm": _r(
                float(np.sqrt(np.mean(err * err))) if err.size else 0.0, 4
            ),
            "out_of_work_s": _r(hold_steps * dt, 4),
            "filter_released_s": _r(filter_release_steps * dt, 4),
            "peak_cusum_before_drift": _r(peak_cusum_before_drift, 3),
            "false_alarms": false_alarms,
            "detection_delay_s": None
            if first_alarm_after is None or drift_start is None
            else _r(first_alarm_after - drift_start, 4),
            "filter_states": dict(sorted(filter_states.items())),
        },
        "trace": {
            "t_s": trace.t,
            "deflection_mm": trace.q_true,
            "reference_mm": trace.q_ref,
            "force_requested_n": trace.u_nom,
            "force_applied_n": trace.u,
            "margin_mm": trace.margin,
            "cusum": trace.cusum,
            "residual_elastic": trace.residual_el,
            "residual_dissipative": trace.residual_d,
            "true_stiffness_n_per_mm": trace.stiffness_true,
            "model_stiffness_n_per_mm": trace.stiffness_model,
            "mode": trace.mode,
        },
    }


def commission(
    plant: SoftFingerPlant, cfg: AwarenessRunConfig
) -> tuple[_Requalification, _PlantState, dict[str, Any]]:
    """Precondition the finger with a few grasps, then fit and qualify its first self-model.

    Preconditioning removes the first-cycle Mullins softening, as a commissioning engineer would.
    The commissioning excitation uses a stiffness guess from the plant's primary curve, which is
    what a data sheet gives.
    """
    dt = cfg.control_dt_s
    rng = np.random.default_rng(cfg.seed)
    st = _PlantState()
    guess = SoftActuatorSelfModel(
        mass_kg=plant.mass_kg,
        k1_n_per_mm=plant.k1_n_per_mm,
        k3_n_per_mm3=plant.k3_n_per_mm3,
        damping_n_s_per_mm=plant.damping_n_s_per_mm,
    )
    # three slow preconditioning grasps to the working deflection
    n_pre = int(round(3.0 * cfg.grasp_period_s / dt))
    for k in range(n_pre):
        qr, _, _ = grasp_reference(k * dt, cfg)
        _plant_step(plant, st, guess.elastic_force(qr), 0.0, 1.0, 1.0, dt, substeps=5)
    n_exc = int(round(cfg.excitation_s / dt))
    cap = cfg.grasp_deflection_mm
    profile = _excitation_profile(n_exc, dt, guess, cap, cfg)
    # excite with the guess at full stiffness: commissioning knows the finger is intact
    profile = profile / max(1.0 - cfg.max_softening, 1.0e-6)
    profile = np.minimum(profile, 0.95 * guess.elastic_force(cap))
    qs: list[float] = []
    vs: list[float] = []
    us: list[float] = []
    for k in range(n_exc):
        qs.append(st.q + float(rng.normal(0.0, cfg.sensor_noise_mm)))
        vs.append(st.v + float(rng.normal(0.0, cfg.speed_noise_mm_s)))
        u = float(profile[k])
        us.append(u)
        _plant_step(
            plant,
            st,
            max(0.0, u + float(rng.normal(0.0, cfg.force_noise_n))),
            0.0,
            1.0,
            1.0,
            dt,
            substeps=5,
        )
    qs.append(st.q + float(rng.normal(0.0, cfg.sensor_noise_mm)))
    vs.append(st.v + float(rng.normal(0.0, cfg.speed_noise_mm_s)))
    rq = _qualify(np.asarray(qs), np.asarray(vs), np.asarray(us), cfg, plant.mass_kg)
    info = {
        "preconditioning_grasps": 3,
        "excitation_s": cfg.excitation_s,
        "excitation_peak_n": _r(float(np.max(profile))),
        "excitation_peak_deflection_mm": _r(float(np.max(qs))),
    }
    return rq, st, info


def run_material_awareness(
    *,
    plant: SoftFingerPlant | None = None,
    drift: DriftEvent | None = None,
    config: AwarenessRunConfig | None = None,
    compare_unaware: bool = True,
    max_points: int = 1200,
) -> dict[str, Any]:
    """Commission the finger, then run the grasp task with the self-awareness loop.

    With ``compare_unaware`` the same task, finger and drift are also run with the commissioned
    self-model and the adaptive conformal filter alone (the filter adapts its margin from its
    own prediction misses but the model is never re-fitted).
    """
    plant = plant or SoftFingerPlant()
    drift = drift or DriftEvent()
    cfg = config or AwarenessRunConfig()
    if drift.start_s >= cfg.duration_s:
        raise ValueError("the drift starts after the run ends")
    rq0, st0, info = commission(plant, cfg)
    n_steps = int(round(cfg.duration_s / cfg.control_dt_s))
    record_every = max(1, math.ceil(n_steps / max_points))
    doc: dict[str, Any] = {
        "schema": MATERIAL_AWARENESS_SCHEMA,
        "units": {"deflection": "mm", "force": "N", "time": "s", "energy": "N mm"},
        "plant": plant.document(),
        "drift": drift.document(),
        "config": {
            "duration_s": cfg.duration_s,
            "control_dt_s": cfg.control_dt_s,
            "deflection_limit_mm": cfg.deflection_limit_mm,
            "grasp_deflection_mm": cfg.grasp_deflection_mm,
            "grasp_period_s": cfg.grasp_period_s,
            "max_force_n": cfg.max_force_n,
            "alpha": cfg.alpha,
            "excitation_s": cfg.excitation_s,
            "max_softening": cfg.max_softening,
            "min_heldout_r2": cfg.min_heldout_r2,
            "requalification_attempts": cfg.requalification_attempts,
            "seed": cfg.seed,
            "watch": {
                "window_s": _r(cfg.watch.window_steps * cfg.control_dt_s, 5),
                "baseline_windows": cfg.watch.baseline_windows,
                "cusum_k": cfg.watch.cusum_k,
                "cusum_h": cfg.watch.cusum_h,
            },
        },
        "commissioning": {**rq0.document(), **info},
        "state_machine": AWARENESS_MACHINE.machine_id,
        "claim_level": "NOT_VERIFIED",
        "scope": (
            "Simulated soft finger (one bending coordinate) standing in for hardware. The plant has "
            "a Maxwell arm and Ogden-Roxburgh Mullins softening the self-model does not; the safety "
            "margin is split-conformal and adaptive, a statistical bound, not a formal guarantee. "
            "Not a safety case for a real actuator."
        ),
    }
    if not rq0.passed:
        doc["final_state"] = AwarenessState.OUT_OF_SERVICE.value
        doc["refusal"] = "commissioning did not qualify: " + "; ".join(rq0.reasons)
        doc["receipt_sha256"] = _sha(doc)
        return doc
    q_seen = max(cfg.grasp_deflection_mm, float(info["excitation_peak_deflection_mm"]))
    doc["aware"] = simulate_arm(
        aware=True,
        plant=plant,
        drift=drift,
        cfg=cfg,
        commissioning=rq0,
        commissioning_state=st0,
        q_max_seen0=q_seen,
        record_every=record_every,
    )
    if compare_unaware:
        doc["unaware"] = simulate_arm(
            aware=False,
            plant=plant,
            drift=drift,
            cfg=cfg,
            commissioning=rq0,
            commissioning_state=st0,
            q_max_seen0=q_seen,
            record_every=record_every,
        )
    doc["final_state"] = doc["aware"]["final_state"]
    doc["receipt_sha256"] = _sha(doc)
    return doc


__all__ = (
    "AWARENESS_MACHINE",
    "DRIFT_KINDS",
    "MATERIAL_AWARENESS_SCHEMA",
    "SELF_MODEL_SCHEMA",
    "AwarenessRunConfig",
    "AwarenessState",
    "DriftEvent",
    "DriftWatchConfig",
    "EnergyBalanceWatch",
    "SoftActuatorSelfModel",
    "SoftFingerPlant",
    "commission",
    "conformal_margin",
    "grasp_reference",
    "identify_self_model",
    "run_material_awareness",
)
