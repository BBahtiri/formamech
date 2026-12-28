"""Hybrid bushing twin: the generalised Berg model plus a bounded, smooth data correction.

The physics core (:class:`~piginot.elastomer.component_model.ComponentModel`) carries the
response and is what the time-domain loops, the dissipated energy and the exported material are
built on. On the Paderborn bushings it leaves systematic errors of a few per cent: the measured
loss angle barely changes with amplitude while the stiffness falls by a quarter between 0.04 and
0.3 mm, which slip elements alone cannot reproduce together with the frequency slope.

The correction multiplies the dynamic stiffness and the loss factor of the physics core by
``exp(c(ln A, ln f))``, with ``c`` a low-order tensor polynomial fitted by ridge regression to
the training residuals. It is a describing-function correction: it acts on the first-harmonic
quantities the tests measure, not on the time-domain force. Two guards keep it honest:

* it is only evaluated inside the box of amplitudes and frequencies it was fitted on (plus
  ``RANGE_ALLOWANCE_REL`` at each bound); outside, the physics core answers alone,
  :meth:`BushingTwin.check_range` says so and the flagship reports the point as extrapolated;
* each factor is capped (``cap_rel``, 25 % by default), and its size on the training data is
  reported, so a correction that does most of the work is visible.

This mirrors the "hybrid" class of the physics-based / hybrid / data-driven comparison that the
dataset's authors published (Schütte et al., Multibody System Dynamics, 2026).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from piginot.elastomer.component_model import (
    ComplexStiffnessSample,
    ComponentModel,
    FitTolerances,
    fit_component_model,
)

FloatArray = NDArray[np.float64]
TWIN_SCHEMA: Final = "formamech.bushing-twin-v1"
# The calibrated box is built from measured amplitudes and frequencies, which sit slightly off
# the nominal settings a user asks for. This much beyond each bound still counts as inside.
RANGE_ALLOWANCE_REL: Final = 0.02


@dataclass(frozen=True, slots=True)
class ResidualCorrection:
    """``exp(c(x, y))`` factors on |K| and on the loss factor, ``x = ln A``, ``y = ln f``."""

    degree_amplitude: int
    degree_frequency: int
    x_center: float
    y_center: float
    stiffness_coef: tuple[float, ...]
    loss_coef: tuple[float, ...]
    cap_rel: float = 0.25

    def _features(self, amplitude_mm: float, frequency_hz: float) -> FloatArray:
        x = math.log(amplitude_mm) - self.x_center
        y = math.log(frequency_hz) - self.y_center
        return np.asarray(
            [
                x**i * y**j
                for i in range(self.degree_amplitude + 1)
                for j in range(self.degree_frequency + 1)
            ],
            dtype=np.float64,
        )

    def factors(self, amplitude_mm: float, frequency_hz: float) -> tuple[float, float]:
        phi = self._features(amplitude_mm, frequency_hz)
        lim = math.log1p(self.cap_rel)
        ck = float(np.clip(phi @ np.asarray(self.stiffness_coef), -lim, lim))
        cl = float(np.clip(phi @ np.asarray(self.loss_coef), -lim, lim))
        return math.exp(ck), math.exp(cl)

    def document(self) -> dict[str, Any]:
        return {
            "degree_amplitude": self.degree_amplitude,
            "degree_frequency": self.degree_frequency,
            "x_center": self.x_center,
            "y_center": self.y_center,
            "stiffness_coef": list(self.stiffness_coef),
            "loss_coef": list(self.loss_coef),
            "cap_rel": self.cap_rel,
        }

    @classmethod
    def from_document(cls, doc: dict[str, Any]) -> ResidualCorrection:
        return cls(
            degree_amplitude=int(doc["degree_amplitude"]),
            degree_frequency=int(doc["degree_frequency"]),
            x_center=float(doc["x_center"]),
            y_center=float(doc["y_center"]),
            stiffness_coef=tuple(float(v) for v in doc["stiffness_coef"]),
            loss_coef=tuple(float(v) for v in doc["loss_coef"]),
            cap_rel=float(doc.get("cap_rel", 0.25)),
        )


@dataclass(frozen=True, slots=True)
class CalibratedRange:
    amplitude_mm: tuple[float, float]
    frequency_hz: tuple[float, float]

    def contains(
        self,
        amplitude_mm: float,
        frequency_hz: float,
        *,
        slack: float = RANGE_ALLOWANCE_REL,
    ) -> bool:
        a0, a1 = self.amplitude_mm
        f0, f1 = self.frequency_hz
        return a0 * (1.0 - slack) <= amplitude_mm <= a1 * (1.0 + slack) and f0 * (
            1.0 - slack
        ) <= frequency_hz <= f1 * (1.0 + slack)


@dataclass(frozen=True, slots=True)
class BushingTwin:
    """Physics core, optional correction, and the range both were calibrated on."""

    physics: ComponentModel
    correction: ResidualCorrection | None
    calibrated: CalibratedRange
    info: dict[str, Any] = field(default_factory=dict)

    def check_range(self, amplitude_mm: float, frequency_hz: float) -> bool:
        return self.calibrated.contains(amplitude_mm, frequency_hz)

    def complex_stiffness(
        self, amplitude_mm: float, frequency_hz: float, *, physics_only: bool = False
    ) -> complex:
        """``K' + iK''``. The data correction applies only where :meth:`check_range` holds."""
        k = self.physics.complex_stiffness(amplitude_mm, frequency_hz)
        if (
            physics_only
            or self.correction is None
            or not self.check_range(amplitude_mm, frequency_hz)
        ):
            return k
        fk, fl = self.correction.factors(amplitude_mm, frequency_hz)
        mag = abs(k) * fk
        loss = (k.imag / k.real) * fl if k.real > 0.0 else 0.0
        ang = math.atan(loss)
        return complex(mag * math.cos(ang), mag * math.sin(ang))

    def dynamic_stiffness(self, amplitude_mm: float, frequency_hz: float) -> float:
        return abs(self.complex_stiffness(amplitude_mm, frequency_hz))

    def loss_factor(self, amplitude_mm: float, frequency_hz: float) -> float:
        k = self.complex_stiffness(amplitude_mm, frequency_hz)
        return k.imag / k.real

    def dissipated_power_mw(self, amplitude_mm: float, frequency_hz: float) -> float:
        """Mean heat power ``pi A^2 K'' f`` in N mm/s = mW."""
        k = self.complex_stiffness(amplitude_mm, frequency_hz)
        return math.pi * amplitude_mm * amplitude_mm * k.imag * frequency_hz

    def document(self) -> dict[str, Any]:
        return {
            "schema": TWIN_SCHEMA,
            "physics": self.physics.document(),
            "correction": None
            if self.correction is None
            else self.correction.document(),
            "calibrated_range": {
                "amplitude_mm": list(self.calibrated.amplitude_mm),
                "frequency_hz": list(self.calibrated.frequency_hz),
            },
            "info": dict(self.info),
        }

    @classmethod
    def from_document(cls, doc: dict[str, Any]) -> BushingTwin:
        if doc.get("schema") != TWIN_SCHEMA:
            raise ValueError("not a bushing twin document")
        rng = doc["calibrated_range"]
        corr = doc.get("correction")
        return cls(
            physics=ComponentModel.from_document(doc["physics"]),
            correction=None if corr is None else ResidualCorrection.from_document(corr),
            calibrated=CalibratedRange(
                amplitude_mm=(
                    float(rng["amplitude_mm"][0]),
                    float(rng["amplitude_mm"][1]),
                ),
                frequency_hz=(
                    float(rng["frequency_hz"][0]),
                    float(rng["frequency_hz"][1]),
                ),
            ),
            info=dict(doc.get("info", {})),
        )


def _fit_correction(
    physics: ComponentModel,
    samples: Sequence[ComplexStiffnessSample],
    *,
    degree_amplitude: int,
    degree_frequency: int,
    ridge: float,
    cap_rel: float,
) -> tuple[ResidualCorrection, dict[str, float]]:
    xs = np.log([s.amplitude_mm for s in samples])
    ys = np.log([s.frequency_hz for s in samples])
    xc, yc = float(np.mean(xs)), float(np.mean(ys))
    feats = np.column_stack(
        [
            (xs - xc) ** i * (ys - yc) ** j
            for i in range(degree_amplitude + 1)
            for j in range(degree_frequency + 1)
        ]
    )
    pred = np.asarray(
        [physics.complex_stiffness(s.amplitude_mm, s.frequency_hz) for s in samples]
    )
    meas = np.asarray([s.stiffness for s in samples])
    r_k = np.log(np.abs(meas) / np.abs(pred))
    r_l = np.log((meas.imag / meas.real) / (pred.imag / pred.real))
    gram = feats.T @ feats + ridge * len(samples) * np.eye(feats.shape[1])
    ck = np.linalg.solve(gram, feats.T @ r_k)
    cl = np.linalg.solve(gram, feats.T @ r_l)
    corr = ResidualCorrection(
        degree_amplitude=degree_amplitude,
        degree_frequency=degree_frequency,
        x_center=xc,
        y_center=yc,
        stiffness_coef=tuple(float(v) for v in ck),
        loss_coef=tuple(float(v) for v in cl),
        cap_rel=cap_rel,
    )
    fk = np.abs(np.expm1(feats @ ck))
    fl = np.abs(np.expm1(feats @ cl))
    return corr, {
        "stiffness_correction_max_rel": float(fk.max()),
        "stiffness_correction_mean_rel": float(fk.mean()),
        "loss_correction_max_rel": float(fl.max()),
        "loss_correction_mean_rel": float(fl.mean()),
    }


def fit_bushing_twin(
    samples: Sequence[ComplexStiffnessSample],
    *,
    hybrid: bool = True,
    tolerances: FitTolerances | None = None,
    degree_amplitude: int = 2,
    degree_frequency: int = 3,
    ridge: float = 1.0e-3,
    cap_rel: float = 0.25,
) -> BushingTwin:
    """Fit the physics core, then (if ``hybrid``) the correction on its residuals."""
    physics = fit_component_model(samples, tolerances=tolerances)
    amps = [s.amplitude_mm for s in samples]
    freqs = [s.frequency_hz for s in samples]
    rng = CalibratedRange((min(amps), max(amps)), (min(freqs), max(freqs)))
    if not hybrid:
        return BushingTwin(physics, None, rng, {"hybrid": False})
    n_amp = len({round(a, 3) for a in amps})
    n_freq = len({round(f) for f in freqs})
    da = max(0, min(degree_amplitude, n_amp - 2))
    df = max(0, min(degree_frequency, n_freq - 2))
    corr, stats = _fit_correction(
        physics,
        samples,
        degree_amplitude=da,
        degree_frequency=df,
        ridge=ridge,
        cap_rel=cap_rel,
    )
    return BushingTwin(physics, corr, rng, {"hybrid": True, **stats})


__all__ = (
    "RANGE_ALLOWANCE_REL",
    "TWIN_SCHEMA",
    "BushingTwin",
    "CalibratedRange",
    "ResidualCorrection",
    "fit_bushing_twin",
)
