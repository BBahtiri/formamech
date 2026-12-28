"""The data correction of the bushing twin applies only inside the calibrated range."""

from __future__ import annotations

import json
import math

import pytest

from piginot.elastomer.component_model import ComponentModel
from piginot.elastomer.twin import BushingTwin, CalibratedRange, ResidualCorrection

PHYSICS = ComponentModel(
    equilibrium_stiffness_n_per_mm=14000.0,
    maxwell_stiffness_n_per_mm=(2500.0, 1500.0),
    relaxation_times_s=(3.0e-3, 3.0e-2),
    slip_stiffness_n_per_mm=(5000.0,),
    slip_displacements_mm=(0.05,),
)
RANGE = CalibratedRange(amplitude_mm=(0.05, 0.30), frequency_hz=(2.0, 100.0))
# A constant correction large enough to see: +10 % on |K|, +20 % on the loss factor.
TWIN = BushingTwin(
    PHYSICS,
    ResidualCorrection(
        degree_amplitude=0,
        degree_frequency=0,
        x_center=0.0,
        y_center=0.0,
        stiffness_coef=(math.log(1.1),),
        loss_coef=(math.log(1.2),),
    ),
    RANGE,
)


def _reloaded() -> BushingTwin:
    return BushingTwin.from_document(json.loads(json.dumps(TWIN.document())))


def _corrected(twin: BushingTwin, amplitude: float, frequency: float) -> bool:
    k = twin.complex_stiffness(amplitude, frequency)
    physics = twin.complex_stiffness(amplitude, frequency, physics_only=True)
    if k == physics:
        return False
    assert abs(k) == pytest.approx(1.1 * abs(physics))
    return True


# Each of the four bounds: inside it, inside the 2 % allowance beyond it, and just past it.
BOUNDS = [
    ("lowest amplitude", (0.051, 20.0), (0.05 * 0.981, 20.0), (0.05 * 0.979, 20.0)),
    ("highest amplitude", (0.299, 20.0), (0.30 * 1.019, 20.0), (0.30 * 1.021, 20.0)),
    ("lowest frequency", (0.1, 2.05), (0.1, 2.0 * 0.981), (0.1, 2.0 * 0.979)),
    ("highest frequency", (0.1, 99.0), (0.1, 100.0 * 1.019), (0.1, 100.0 * 1.021)),
]


@pytest.mark.parametrize("name,inside,allowance,outside", BOUNDS)
@pytest.mark.parametrize("reload", [False, True], ids=["fitted", "reloaded"])
def test_correction_stops_past_each_bound(
    name: str,
    inside: tuple[float, float],
    allowance: tuple[float, float],
    outside: tuple[float, float],
    reload: bool,
) -> None:
    twin = _reloaded() if reload else TWIN
    assert _corrected(twin, *inside), name
    assert _corrected(twin, *allowance), name
    assert not _corrected(twin, *outside), name
    assert twin.check_range(*allowance) and not twin.check_range(*outside), name


def test_derived_quantities_fall_back_outside_the_range() -> None:
    a, f = 0.5, 20.0
    k = PHYSICS.complex_stiffness(a, f)
    assert TWIN.dynamic_stiffness(a, f) == abs(k)
    assert TWIN.loss_factor(a, f) == k.imag / k.real
    assert TWIN.dissipated_power_mw(a, f) == math.pi * a * a * k.imag * f
