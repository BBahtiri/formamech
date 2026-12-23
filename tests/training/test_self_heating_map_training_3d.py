"""Runs of a heating map: which are made, which are kept, and when there is no map."""

from __future__ import annotations

import dataclasses
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from piginot.fem.self_heating_3d import (
    CyclicLoadSpec,
    SelfHeatingThermal,
    solve_cyclic_self_heating_3d,
)
from piginot.serving.self_heating_map_3d import HeatingRange, HeatingRun
from piginot.stateful.viscoelastic import GeneralizedMaxwellConfig, MaxwellBranch
from piginot.training.parametric_3d_progress import (
    TrainingControl,
    TrainingStoppedAtTimeLimit,
)
from piginot.training.self_heating_map_3d import HeatingStudy, make_heating_map
from tests.rubber_bar_helpers import bar_mesh

LAW = GeneralizedMaxwellConfig(
    equilibrium_modulus_mpa=3.0,
    poisson_ratio=0.4,
    branches=(MaxwellBranch(1.0, 0.5),),
    activation_temperature_k=0.0,
    reference_temperature_k=293.15,
)


def _study(**changes: Any) -> HeatingStudy:
    # A single short cycle: what matters here is which runs are made.
    given: dict[str, Any] = {
        "mesh": bar_mesh(),
        "law": LAW,
        "load": CyclicLoadSpec(cycles=1, steps_per_cycle=4),
        "thermal": SelfHeatingThermal(),
        "within": HeatingRange(0.02, 0.1, 0.3, 3.0),
        "learned": 8,
        "tests": 5,
    }
    return HeatingStudy(**{**given, **changes})


@pytest.fixture(scope="module")
def made() -> tuple[Any, dict[str, Any]]:
    return make_heating_map(_study(), {"cycles": 1}, coverage=0.5)


def test_the_map_is_close_to_the_solver(made: tuple[Any, dict[str, Any]]) -> None:
    heating, report = made
    study = _study()
    assert (report["learned_runs"], report["test_runs"]) == (8, 5)
    assert (heating.learned_runs, heating.test_runs) == (8, 5)
    # Its heat adds up as in the solver, where it does to rounding.
    assert heating.out_of_balance < 0.05
    true = HeatingRun.of(
        solve_cyclic_self_heating_3d(
            study.mesh,
            study.law,
            dataclasses.replace(study.load, peak_strain=0.05, frequency_hz=1.0),
            study.thermal,
        )
    )
    assert heating.out_of_balance_of(true) < 1.0e-9
    said = heating.predict(0.05, 1.0)
    for name, value in true.quantities.items():
        assert said.quantities[name] == pytest.approx(value, rel=0.05), name


def test_a_call_that_runs_out_of_time_goes_on_later(
    made: tuple[Any, dict[str, Any]], tmp_path: Path
) -> None:
    study = _study()
    charged: list[int] = []

    class OutOfTime(TrainingControl):
        def room_for_a_solve(self) -> bool:
            return len(charged) < 6

    with pytest.raises(TrainingStoppedAtTimeLimit, match="6 of 13 runs") as stopped:
        make_heating_map(
            study,
            {"cycles": 1},
            coverage=0.5,
            control=OutOfTime(charge_solve=charged.append, store_root=tmp_path),
        )
    assert stopped.value.progress["anchors_done"] == 6
    assert len(study.kept(tmp_path)) == 6
    assert _study(seed=1).kept(tmp_path) == []
    more: list[int] = []
    heating, _ = make_heating_map(
        study,
        {"cycles": 1},
        coverage=0.5,
        control=TrainingControl(
            deadline=time.monotonic() + 600.0,
            charge_solve=more.append,
            store_root=tmp_path,
        ),
    )
    assert len(more) == 7
    # The same map as in one go, and nothing left behind.
    assert heating.sha256 == made[0].sha256
    assert study.kept(tmp_path) == []


def test_a_run_without_a_solution_ends_it() -> None:
    def gives_way(*_: Any, **__: Any) -> Any:
        return SimpleNamespace(
            converged=False, convergence=SimpleNamespace(reason="it folded")
        )

    with pytest.raises(ValueError, match=r"no solution \(it folded\)"):
        make_heating_map(_study(), {}, coverage=0.5, solve=gives_way)


def test_too_few_tests_for_the_confidence() -> None:
    with pytest.raises(ValueError, match="29"):
        make_heating_map(_study(tests=10), {})


@pytest.mark.parametrize(
    ("changes", "why"),
    [
        ({"learned": 7}, "at least 8 runs"),
        (
            {"thermal": SelfHeatingThermal(ambient_temperature_k=280.0)},
            "temperature of its surroundings",
        ),
        ({"thermal": SelfHeatingThermal(heat_fraction=0.0)}, "No heat|no heat"),
        ({"within": HeatingRange(0.1, 0.5)}, "peak_strain"),
    ],
)
def test_what_has_no_map(changes: dict[str, Any], why: str) -> None:
    with pytest.raises(ValueError, match=why):
        _study(**changes)


def test_the_tests_are_drawn_from_the_whole_range() -> None:
    places = _study(tests=500).places()
    assert places.shape == (508, 2)
    assert places[:4].tolist() == [[0, 0], [1, 0], [0, 1], [1, 1]]
    assert np.mean(places[8:], axis=0) == pytest.approx([0.5, 0.5], abs=0.05)
