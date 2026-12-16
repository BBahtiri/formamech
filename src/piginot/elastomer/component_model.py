"""Generalised Berg model of a rubber component: spring, Maxwell arms and slip elements.

The force between the two sleeves of a bushing (or the two plates of a mount) is modelled as

    F = k_e u + sum_i q_i + sum_j r_j

* ``k_e u``: the equilibrium spring;
* ``q_i``: Maxwell arms (spring ``k_i`` in series with a dashpot, relaxation time ``tau_i``),
  ``dq_i/dt + q_i / tau_i = k_i du/dt``. They give the frequency dependence;
* ``r_j``: Jenkins slip elements (spring ``k_j`` in series with a Coulomb slider that slips at
  ``|r_j| = k_j d_j``). A set of them with spread slip displacements ``d_j`` (an Iwan or Masing
  model) gives the rate-independent amplitude dependence of filled rubber: stiffness falls and
  the loop widens as the amplitude grows (the Payne effect at component level).

This is the structure of Berg's bushing model (Berg 1998, elastic + viscous + friction) with
distributed rather than single elements. For harmonic displacement ``u = A cos(w t)`` the first
harmonic of the force is ``Re(K*(A, w) A exp(i w t))`` with the describing function

    K* = k_e + sum_i k_i (i w tau_i) / (1 + i w tau_i) + sum_j k_j H(A / d_j)

where ``H`` is the exact first-harmonic gain of an elastic-perfectly-slipping element:
``H = 1`` for ``A <= d`` and otherwise ``H' = (theta - sin(2 theta)/2) / pi`` with
``cos(theta) = 1 - 2 d / A`` and ``H'' = 4 d (A - d) / (pi A^2)`` (the dissipated work of one
cycle is ``4 k d (A - d)``). Because ``K*`` is linear in the non-negative weights ``k``, the fit
to measured stiffness and loss angle is a non-negative least-squares problem on fixed grids of
relaxation times and slip displacements.

:func:`simulate_force` integrates the same model in time (exact exponential update of the
Maxwell arms for piecewise linear displacement, return mapping of the sliders), so the loops it
draws and the describing function agree; the tests check that.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import nnls  # type: ignore[import-untyped]

FloatArray = NDArray[np.float64]
COMPONENT_MODEL_SCHEMA: Final = "formamech.elastomer-component-model-v1"

DEFAULT_RELAXATION_TIMES_S: Final = tuple(float(v) for v in np.logspace(-4.0, 0.0, 9))


def default_slip_grid(max_amplitude_mm: float, n: int = 10) -> tuple[float, ...]:
    """Slip displacements from a tenth of the smallest test amplitude up to the largest one.

    Elements that never slip in the data are indistinguishable from the equilibrium spring, so
    the grid stops at the largest amplitude the model is calibrated on.
    """
    if not (math.isfinite(max_amplitude_mm) and max_amplitude_mm > 0.0):
        raise ValueError("max_amplitude_mm must be positive")
    lo = max_amplitude_mm / 75.0
    return tuple(float(v) for v in np.geomspace(lo, max_amplitude_mm, n))


def slip_describing_function(amplitude: float, slip: float) -> complex:
    """First-harmonic gain ``H(A/d)`` of a unit-stiffness Jenkins element."""
    if amplitude <= slip:
        return complex(1.0, 0.0)
    theta = math.acos(1.0 - 2.0 * slip / amplitude)
    real = (theta - 0.5 * math.sin(2.0 * theta)) / math.pi
    imag = 4.0 * slip * (amplitude - slip) / (math.pi * amplitude * amplitude)
    return complex(real, imag)


def maxwell_gain(omega: float, tau: float) -> complex:
    """``(i w tau) / (1 + i w tau)`` of a unit-stiffness Maxwell arm."""
    x = omega * tau
    return complex(x * x, x) / (1.0 + x * x)


@dataclass(frozen=True, slots=True)
class ComponentModel:
    """Identified spring, Maxwell arms and slip elements of one rubber component (N, mm, s)."""

    equilibrium_stiffness_n_per_mm: float
    maxwell_stiffness_n_per_mm: tuple[float, ...]
    relaxation_times_s: tuple[float, ...]
    slip_stiffness_n_per_mm: tuple[float, ...]
    slip_displacements_mm: tuple[float, ...]
    notes: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if len(self.maxwell_stiffness_n_per_mm) != len(self.relaxation_times_s):
            raise ValueError("one relaxation time per Maxwell arm")
        if len(self.slip_stiffness_n_per_mm) != len(self.slip_displacements_mm):
            raise ValueError("one slip displacement per slip element")
        vals = (
            (self.equilibrium_stiffness_n_per_mm,)
            + self.maxwell_stiffness_n_per_mm
            + self.slip_stiffness_n_per_mm
        )
        if any(not math.isfinite(v) or v < 0.0 for v in vals):
            raise ValueError("stiffnesses must be finite and non-negative")
        if any(not math.isfinite(v) or v <= 0.0 for v in self.relaxation_times_s):
            raise ValueError("relaxation times must be positive")
        if any(not math.isfinite(v) or v <= 0.0 for v in self.slip_displacements_mm):
            raise ValueError("slip displacements must be positive")

    # ------------------------------------------------------------------ frequency domain

    def complex_stiffness(self, amplitude_mm: float, frequency_hz: float) -> complex:
        """First-harmonic complex stiffness ``K*(A, f)`` in N/mm."""
        omega = 2.0 * math.pi * frequency_hz
        k = complex(self.equilibrium_stiffness_n_per_mm, 0.0)
        for ki, tau in zip(
            self.maxwell_stiffness_n_per_mm, self.relaxation_times_s, strict=True
        ):
            k += ki * maxwell_gain(omega, tau)
        for kj, d in zip(
            self.slip_stiffness_n_per_mm, self.slip_displacements_mm, strict=True
        ):
            k += kj * slip_describing_function(amplitude_mm, d)
        return k

    def dynamic_stiffness(self, amplitude_mm: float, frequency_hz: float) -> float:
        return abs(self.complex_stiffness(amplitude_mm, frequency_hz))

    def loss_angle_deg(self, amplitude_mm: float, frequency_hz: float) -> float:
        k = self.complex_stiffness(amplitude_mm, frequency_hz)
        return math.degrees(math.atan2(k.imag, k.real))

    def dissipated_energy_per_cycle_mj(
        self, amplitude_mm: float, frequency_hz: float
    ) -> float:
        """``pi A^2 K''`` in N mm = mJ (first harmonic, exact for the linear arms and sliders)."""
        k = self.complex_stiffness(amplitude_mm, frequency_hz)
        return math.pi * amplitude_mm * amplitude_mm * k.imag

    def linear_viscoelastic_part(self) -> ComponentModel:
        """The model without its slip elements (what a linear viscoelastic material can carry)."""
        return ComponentModel(
            equilibrium_stiffness_n_per_mm=self.equilibrium_stiffness_n_per_mm,
            maxwell_stiffness_n_per_mm=self.maxwell_stiffness_n_per_mm,
            relaxation_times_s=self.relaxation_times_s,
            slip_stiffness_n_per_mm=(),
            slip_displacements_mm=(),
        )

    # ------------------------------------------------------------------ time domain

    def simulate_force(
        self, times_s: FloatArray, displacement_mm: FloatArray
    ) -> FloatArray:
        """Force history for a displacement history, from rest (all internal forces zero)."""
        t = np.asarray(times_s, dtype=np.float64)
        u = np.asarray(displacement_mm, dtype=np.float64)
        if t.shape != u.shape or t.ndim != 1 or t.size < 2:
            raise ValueError(
                "times and displacements must be 1D arrays of the same length >= 2"
            )
        k_m = np.asarray(self.maxwell_stiffness_n_per_mm, dtype=np.float64)
        tau = np.asarray(self.relaxation_times_s, dtype=np.float64)
        k_s = np.asarray(self.slip_stiffness_n_per_mm, dtype=np.float64)
        cap = k_s * np.asarray(self.slip_displacements_mm, dtype=np.float64)
        q = np.zeros_like(k_m)
        r = np.zeros_like(k_s)
        force = np.empty_like(u)
        force[0] = self.equilibrium_stiffness_n_per_mm * u[0]
        for n in range(1, u.size):
            h = float(t[n] - t[n - 1])
            if h <= 0.0:
                raise ValueError("times must increase")
            du = float(u[n] - u[n - 1])
            decay = np.exp(-h / tau)
            q = decay * q + k_m * tau * (1.0 - decay) * (du / h)
            r = np.clip(r + k_s * du, -cap, cap)
            force[n] = self.equilibrium_stiffness_n_per_mm * u[n] + float(
                q.sum() + r.sum()
            )
        return force

    def steady_loop(
        self,
        amplitude_mm: float,
        frequency_hz: float,
        *,
        cycles: int = 4,
        steps_per_cycle: int = 400,
    ) -> tuple[FloatArray, FloatArray]:
        """Displacement and force over the last of ``cycles`` harmonic cycles (``u = A sin``)."""
        n = cycles * steps_per_cycle + 1
        t = np.linspace(0.0, cycles / frequency_hz, n, dtype=np.float64)
        u = np.asarray(
            amplitude_mm * np.sin(2.0 * math.pi * frequency_hz * t), dtype=np.float64
        )
        f = self.simulate_force(t, u)
        last = slice(n - steps_per_cycle - 1, n)
        return u[last], f[last]

    def document(self) -> dict[str, Any]:
        return {
            "schema": COMPONENT_MODEL_SCHEMA,
            "equilibrium_stiffness_n_per_mm": self.equilibrium_stiffness_n_per_mm,
            "maxwell_stiffness_n_per_mm": list(self.maxwell_stiffness_n_per_mm),
            "relaxation_times_s": list(self.relaxation_times_s),
            "slip_stiffness_n_per_mm": list(self.slip_stiffness_n_per_mm),
            "slip_displacements_mm": list(self.slip_displacements_mm),
            "notes": dict(self.notes),
        }

    @classmethod
    def from_document(cls, doc: dict[str, Any]) -> ComponentModel:
        if doc.get("schema") != COMPONENT_MODEL_SCHEMA:
            raise ValueError("not an elastomer component model document")
        return cls(
            equilibrium_stiffness_n_per_mm=float(doc["equilibrium_stiffness_n_per_mm"]),
            maxwell_stiffness_n_per_mm=tuple(
                float(v) for v in doc["maxwell_stiffness_n_per_mm"]
            ),
            relaxation_times_s=tuple(float(v) for v in doc["relaxation_times_s"]),
            slip_stiffness_n_per_mm=tuple(
                float(v) for v in doc["slip_stiffness_n_per_mm"]
            ),
            slip_displacements_mm=tuple(float(v) for v in doc["slip_displacements_mm"]),
            notes=dict(doc.get("notes", {})),
        )


@dataclass(frozen=True, slots=True)
class ComplexStiffnessSample:
    """One measured (or simulated) point: amplitude, frequency and complex stiffness."""

    amplitude_mm: float
    frequency_hz: float
    stiffness: complex


@dataclass(frozen=True, slots=True)
class FitTolerances:
    """Residuals are scaled by these so that both are in units of the accuracy asked for."""

    stiffness_rel: float = 0.05
    loss_factor_rel: float = 0.10

    def __post_init__(self) -> None:
        if not (self.stiffness_rel > 0.0 and self.loss_factor_rel > 0.0):
            raise ValueError("tolerances must be positive")


def _basis_row(
    amplitude: float, frequency: float, taus: Sequence[float], slips: Sequence[float]
) -> NDArray[np.complex128]:
    omega = 2.0 * math.pi * frequency
    row = [complex(1.0, 0.0)]
    row.extend(maxwell_gain(omega, tau) for tau in taus)
    row.extend(slip_describing_function(amplitude, d) for d in slips)
    return np.asarray(row, dtype=np.complex128)


def fit_component_model(
    samples: Sequence[ComplexStiffnessSample],
    *,
    relaxation_times_s: Sequence[float] = DEFAULT_RELAXATION_TIMES_S,
    slip_displacements_mm: Sequence[float] | None = None,
    tolerances: FitTolerances | None = None,
    ridge: float = 1.0e-4,
) -> ComponentModel:
    """Non-negative least squares for the weights of spring, Maxwell arms and slip elements.

    Each sample contributes two residuals: the in-phase stiffness error relative to
    ``stiffness_rel |K|`` and the quadrature (loss) stiffness error relative to
    ``loss_factor_rel K''``, so a residual of 1 is "at the tolerance". A small ridge on the
    weights (relative to the typical stiffness) picks a smooth solution among the many that fit
    equally well when relaxation times or slip displacements are close.
    """
    if len(samples) < 3:
        raise ValueError("at least 3 samples are needed")
    tol = FitTolerances() if tolerances is None else tolerances
    amps = [s.amplitude_mm for s in samples]
    slips = (
        default_slip_grid(max(amps))
        if slip_displacements_mm is None
        else tuple(slip_displacements_mm)
    )
    taus = tuple(float(v) for v in relaxation_times_s)
    basis = np.stack(
        [_basis_row(s.amplitude_mm, s.frequency_hz, taus, slips) for s in samples]
    )
    meas = np.asarray([s.stiffness for s in samples], dtype=np.complex128)
    if np.any(meas.real <= 0.0) or np.any(meas.imag <= 0.0):
        raise ValueError(
            "measured stiffness must have positive in-phase and loss parts"
        )
    s_re = tol.stiffness_rel * np.abs(meas)
    s_im = tol.loss_factor_rel * meas.imag
    a = np.vstack([basis.real / s_re[:, None], basis.imag / s_im[:, None]])
    b = np.concatenate([meas.real / s_re, meas.imag / s_im])
    k_typ = float(np.median(np.abs(meas)))
    n_w = basis.shape[1]
    if ridge > 0.0:
        a = np.vstack([a, math.sqrt(ridge * len(samples)) * np.eye(n_w) / k_typ])
        b = np.concatenate([b, np.zeros(n_w)])
    weights, _ = nnls(a, b, maxiter=50 * n_w)
    n_tau = len(taus)
    return ComponentModel(
        equilibrium_stiffness_n_per_mm=float(weights[0]),
        maxwell_stiffness_n_per_mm=tuple(float(v) for v in weights[1 : 1 + n_tau]),
        relaxation_times_s=taus,
        slip_stiffness_n_per_mm=tuple(float(v) for v in weights[1 + n_tau :]),
        slip_displacements_mm=slips,
        notes={
            "fit": "non-negative least squares, residuals scaled by the tolerances",
            "stiffness_tolerance_rel": tol.stiffness_rel,
            "loss_factor_tolerance_rel": tol.loss_factor_rel,
            "ridge": ridge,
            "n_samples": len(samples),
        },
    )


def fit_linear_viscoelastic(
    frequencies_hz: Sequence[float],
    stiffness: Sequence[complex],
    *,
    relaxation_times_s: Sequence[float] = DEFAULT_RELAXATION_TIMES_S,
    tolerances: FitTolerances | None = None,
    ridge: float = 1.0e-4,
) -> ComponentModel:
    """Spring plus Maxwell arms only, fitted to a frequency response at one amplitude.

    Used to turn the amplitude-dependent component model into an amplitude-matched linear
    viscoelastic law that a finite-element material card can carry.
    """
    samples = [
        ComplexStiffnessSample(1.0, float(f), complex(k))
        for f, k in zip(frequencies_hz, stiffness, strict=True)
    ]
    return fit_component_model(
        samples,
        relaxation_times_s=relaxation_times_s,
        slip_displacements_mm=(),
        tolerances=tolerances,
        ridge=ridge,
    )


__all__ = (
    "COMPONENT_MODEL_SCHEMA",
    "DEFAULT_RELAXATION_TIMES_S",
    "ComplexStiffnessSample",
    "ComponentModel",
    "FitTolerances",
    "default_slip_grid",
    "fit_component_model",
    "fit_linear_viscoelastic",
    "maxwell_gain",
    "slip_describing_function",
)
