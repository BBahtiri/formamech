"""Measuring how far a model's answers are from the solver, on the part's own mesh."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from piginot.bounds import NoFiniteBound
from piginot.fem.backend_3d import FemRequest3D, FemResult3D, TorchFemBackend3D
from piginot.fem.part_family_3d import PartFamily
from piginot.serving.part_model_3d import PartModel3D
from piginot.training.parametric_3d_progress import (
    TrainingControl,
    TrainingStoppedAtTimeLimit,
)
from piginot.training.part_model_3d import (
    calibrate_part_model,
    calibration_solves_kept,
    solves_to_calibrate,
    train_part_model,
)
from tests.rubber_bar_helpers import bar_mesh, bar_request

_PUSH = (0.0, 0.0, -0.04)


@pytest.fixture(scope="module")
def model() -> PartModel3D:
    return train_part_model(bar_request(_PUSH), family=PartFamily(), held_out=1)


def test_on_a_finer_mesh_it_first_learns_what_that_mesh_adds(
    model: PartModel3D,
) -> None:
    fine = bar_request(_PUSH, mesh=bar_mesh(counts=(12, 3, 3)))
    base = model.with_taught_loads(fine)
    closer, tests = solves_to_calibrate(model, base, coverage=0.8, confidence=0.8)
    assert closer == 8 and tests == 8
    own, bands, report = calibrate_part_model(model, base, coverage=0.8, confidence=0.8)
    assert (report["closer_solves"], report["test_solves"]) == (8, 8)
    assert len(report["gaps"]) == 8 == bands.test_loads
    assert own.sha256 == bands.model_sha256 != model.sha256
    # Without that lesson the coarse mesh's own error stays in the answers.
    _, coarse, _ = calibrate_part_model(
        model, base, coverage=0.8, confidence=0.8, closer=0
    )
    for name in bands.quantities:
        assert bands.quantities[name] < 0.5 * coarse.quantities[name]
    # The largest gap of so few tests is the band.
    gaps = [g["max_displacement_mm"] for g in report["gaps"]]
    assert bands.quantities["max_displacement_mm"] == max(gaps)


def test_on_the_mesh_it_was_taught_on_it_is_only_tested(model: PartModel3D) -> None:
    base = bar_request(_PUSH)
    assert solves_to_calibrate(model, base, coverage=0.9, confidence=0.95) == (0, 29)


def test_too_few_tests_and_a_part_that_gives_way_are_refused(
    model: PartModel3D,
) -> None:
    base = bar_request(_PUSH)
    with pytest.raises(NoFiniteBound, match="takes 29"):
        calibrate_part_model(model, base, tests=10)

    class GivesWay(TorchFemBackend3D):
        def solve(self, request: FemRequest3D, **kwargs: Any) -> FemResult3D:
            once = dataclasses.replace(request, max_newton_iterations=1)
            return super().solve(once, **kwargs)

    with pytest.raises(ValueError, match="smaller loads"):
        calibrate_part_model(model, base, solver=GivesWay())


def test_it_stops_before_the_time_is_over_and_goes_on_from_there(
    model: PartModel3D, tmp_path: Path
) -> None:
    base = bar_request(_PUSH)
    asked: dict[str, Any] = {"coverage": 0.7, "confidence": 0.7, "closer": 8}
    whole, bands, _ = calibrate_part_model(model, base, tests=6, **asked)

    class Clock(TrainingControl):
        left = 10

        def room_for_a_solve(self) -> bool:
            self.left -= 1
            return self.left >= 0

    charged: list[int] = []
    with pytest.raises(TrainingStoppedAtTimeLimit) as stopped:
        calibrate_part_model(
            model,
            base,
            tests=6,
            control=Clock(store_root=tmp_path, charge_solve=charged.append),
            **asked,
        )
    done = stopped.value.progress
    assert (done["anchors_done"], done["held_out_done"]) == (8, 2)
    kept: dict[str, Any] = {"closer": 8, "tests": 6, "seed": 0, "store_root": tmp_path}
    assert calibration_solves_kept(model, base, **kept) == 10 == sum(charged)
    again, same, _ = calibrate_part_model(
        model,
        base,
        tests=6,
        control=TrainingControl(store_root=tmp_path, charge_solve=charged.append),
        **asked,
    )
    assert sum(charged) == 14
    assert calibration_solves_kept(model, base, **kept) == 0
    for name, band in bands.quantities.items():
        assert same.quantities[name] == pytest.approx(band, rel=1.0e-3)
    np.testing.assert_allclose(
        again.predict(base).displacement_mm,
        whole.predict(base).displacement_mm,
        atol=1.0e-6,
    )
