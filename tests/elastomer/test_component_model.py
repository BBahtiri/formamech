"""The bushing component model: describing function, time domain, fit."""

from __future__ import annotations

import math

import numpy as np
import pytest

from piginot.elastomer.component_model import (
    ComplexStiffnessSample,
    ComponentModel,
    fit_component_model,
    slip_describing_function,
)


def _model() -> ComponentModel:
    return ComponentModel(
        equilibrium_stiffness_n_per_mm=15000.0,
        maxwell_stiffness_n_per_mm=(3000.0, 2000.0),
        relaxation_times_s=(1.0e-3, 1.0e-2),
        slip_stiffness_n_per_mm=(6000.0, 3000.0),
        slip_displacements_mm=(0.02, 0.1),
    )


def test_slip_describing_function_limits() -> None:
    # Below the slip displacement the slider is a spring; far above it carries almost nothing.
    assert slip_describing_function(0.01, 0.02) == pytest.approx(1.0 + 0.0j)
    big = slip_describing_function(100.0, 0.02)
    assert abs(big) < 0.01
    assert big.imag > 0.0


@pytest.mark.parametrize(("amplitude", "frequency"), [(0.05, 5.0), (0.2, 40.0)])
def test_describing_function_matches_time_domain(
    amplitude: float, frequency: float
) -> None:
    m = _model()
    u, f = m.steady_loop(amplitude, frequency, cycles=6, steps_per_cycle=2000)
    # First harmonic of the last cycle, with u = A sin(wt).
    n = 2000
    phase = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    fu = np.asarray(f[:n])  # the last cycle, closed: drop the repeated end point
    k_re = 2.0 * float(np.mean(fu * np.sin(phase))) / amplitude
    k_im = 2.0 * float(np.mean(fu * np.cos(phase))) / amplitude
    k = m.complex_stiffness(amplitude, frequency)
    assert k_re == pytest.approx(k.real, rel=1e-3)
    assert k_im == pytest.approx(k.imag, rel=1e-3)


def test_fit_recovers_a_known_model() -> None:
    m = _model()
    samples = [
        ComplexStiffnessSample(a, f, m.complex_stiffness(a, f))
        for a in (0.04, 0.06, 0.1, 0.16, 0.25)
        for f in (2.0, 5.0, 10.0, 20.0, 50.0, 100.0)
    ]
    fit = fit_component_model(samples, slip_displacements_mm=m.slip_displacements_mm)
    for s in samples:
        k = fit.complex_stiffness(s.amplitude_mm, s.frequency_hz)
        assert abs(k) == pytest.approx(abs(s.stiffness), rel=0.01)
        assert k.imag / k.real == pytest.approx(
            s.stiffness.imag / s.stiffness.real, rel=0.03
        )


def test_document_round_trip() -> None:
    m = _model()
    back = ComponentModel.from_document(m.document())
    assert back.complex_stiffness(0.1, 20.0) == pytest.approx(
        m.complex_stiffness(0.1, 20.0)
    )


def test_rejects_negative_stiffness() -> None:
    with pytest.raises(ValueError):
        ComponentModel(-1.0, (), (), (), ())
