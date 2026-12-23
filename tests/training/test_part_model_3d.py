"""Teaching the solver a part: the family, the model, and what it saves."""

from __future__ import annotations

import dataclasses
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from piginot.fem.backend_3d import (
    DirichletBC3D,
    FemRequest3D,
    FemResult3D,
    TorchFemBackend3D,
    TractionBC3D,
)
from piginot.fem.part_family_3d import PartFamily, PartMembers
from piginot.geometry.mesh3d import make_brick_tet10_mesh
from piginot.serving.part_model_3d import OtherPartError, PartModel3D
from piginot.serving.trained_start_3d import TrainedStartSolver
from piginot.training.parametric_3d_progress import (
    TrainingControl,
    TrainingStoppedAtTimeLimit,
)
from piginot.training.part_model_3d import (
    recommended_solves,
    solves_kept,
    train_part_model,
)
from tests.rubber_bar_helpers import bar_mesh, bar_request, rubber

_PUSH = (0.0, 0.0, -0.04)


@pytest.fixture(scope="module")
def model() -> PartModel3D:
    """Taught by 40 solves of the bar in changing proportions, tried on 25 others."""
    return train_part_model(
        bar_request(_PUSH), family=PartFamily(proportions=0.1), solves=40, held_out=25
    )


# -- what is promised of it --------------------------------------------------------------


def test_solves_it_has_not_seen_take_half_the_iterations_and_end_the_same(
    model: PartModel3D,
) -> None:
    training = model.training
    held_out = training["held_out"]
    assert len(held_out) == 25 and training["convergence_lost"] == 0
    assert all(t["cold_converged"] and t["trained_converged"] for t in held_out)
    assert training["largest_difference"] < 1.0e-8
    assert (
        training["median_cold_iterations"]
        >= 2.0 * training["median_trained_iterations"]
    )
    # Not only in the middle: no single solve is slower for it.
    assert all(t["trained_iterations"] <= t["cold_iterations"] for t in held_out)
    assert training["median_prediction_error"] < 0.03


def test_it_serves_a_finer_mesh_than_it_was_taught_on() -> None:
    size = (40.0, 10.0, 10.0)
    coarse = bar_request(_PUSH, mesh=make_brick_tet10_mesh(*size, 4, 1, 1))
    model = train_part_model(coarse, held_out=1)
    fine = bar_request(_PUSH, mesh=make_brick_tet10_mesh(*size, 9, 2, 2))
    cold = TorchFemBackend3D().solve(fine)
    warm = TrainedStartSolver(TorchFemBackend3D(), model).solve(fine)
    assert warm.start is not None and warm.start["from"] == "trained_model"
    assert warm.start["model_sha256"] == model.sha256
    assert warm.start["outside_training"] == []
    assert warm.start["median_cold_iterations"] > 0
    assert 2 * warm.total_newton_iterations <= cold.total_newton_iterations
    there = np.asarray(cold.nodal_displacement)
    apart = np.linalg.norm(warm.nodal_displacement - there) / np.linalg.norm(there)
    assert apart < 1.0e-8


def test_a_softer_material_is_a_larger_load(model: PartModel3D) -> None:
    soft = bar_request((0.0, 0.0, -0.02), material=rubber(1.5))
    same = model.predict(bar_request(_PUSH))
    np.testing.assert_allclose(
        model.predict(soft).displacement_mm, same.displacement_mm, atol=1.0e-9
    )


# -- where it does not apply -------------------------------------------------------------


@pytest.mark.parametrize(
    ("request_", "said"),
    [
        (bar_request((0.0, 0.0, -0.2)), "loads of 5 times those"),
        (bar_request((0.0, 0.0, 0.04)), "the direction of the loads"),
        (bar_request(_PUSH, mesh=bar_mesh((60.0, 10.0, 10.0))), "the proportions"),
    ],
)
def test_what_is_outside_its_training_is_named(
    model: PartModel3D, request_: FemRequest3D, said: str
) -> None:
    predicted = model.predict(request_)
    assert len(predicted.outside) == 1 and said in predicted.outside[0]
    inside = model.predict(bar_request(_PUSH))
    assert inside.outside == () and inside.expected_error < predicted.expected_error


def test_a_reversed_load_still_gets_its_solution(model: PartModel3D) -> None:
    up = bar_request((0.0, 0.0, 0.04))
    cold = TorchFemBackend3D().solve(up)
    result = TrainedStartSolver(TorchFemBackend3D(), model).solve(up)
    assert result.converged and result.start is not None
    np.testing.assert_allclose(
        result.nodal_displacement, cold.nodal_displacement, atol=1.0e-6
    )


@pytest.mark.parametrize(
    ("request_", "said"),
    [
        (bar_request(_PUSH, loaded="z_max"), "loads in other places"),
        (bar_request(_PUSH, held="z_min"), "supports in other places"),
        (
            dataclasses.replace(
                bar_request(_PUSH),
                traction_bcs=(
                    TractionBC3D("a", ("x_max",), _PUSH),
                    TractionBC3D("b", ("z_max",), _PUSH),
                ),
            ),
            "1 loads, and here are 2",
        ),
    ],
)
def test_another_setup_is_refused_and_solved_without_it(
    model: PartModel3D, request_: FemRequest3D, said: str
) -> None:
    with pytest.raises(OtherPartError, match=said):
        model.predict(request_)
    result = TrainedStartSolver(TorchFemBackend3D(), model).solve(request_)
    assert result.converged and result.start is not None
    assert result.start["from"] == "undeformed_part"
    assert said in result.start["model_does_not_fit"]


def test_the_last_solution_wins_where_it_is_closer(model: PartModel3D) -> None:
    here = bar_request(_PUSH)
    solver = TrainedStartSolver(TorchFemBackend3D(), model)
    first = solver.solve(here)
    again = solver.solve(here, initial_displacement=first.nodal_displacement)
    assert again.start is not None and again.start["from"] == "earlier_solution"
    assert again.start["not_used"] == ["trained_model"]
    assert again.total_newton_iterations == 1


def test_a_call_that_asks_for_snap_gets_snap(model: PartModel3D) -> None:
    from piginot.serving.snap import SnapSolverConfig

    result = TrainedStartSolver(TorchFemBackend3D(), model).solve(
        bar_request(_PUSH), snap_config=SnapSolverConfig()
    )
    assert result.snap_stats is not None and result.start is None


# -- the family --------------------------------------------------------------------------


def test_members_stay_within_the_family() -> None:
    base = bar_request(_PUSH)
    family = PartFamily(load_from=0.5, load_to=2.0, turn_deg=20.0, proportions=0.1)
    members = PartMembers(base, family)
    assert members.numbers == 6
    sizes, turns, stretches = [], [], []
    for i, place in enumerate(members.places(60)):
        member = members.member(place, f"m{i}")
        push = np.asarray(member.traction_bcs[0].traction_mpa)
        size = float(np.linalg.norm(push))
        sizes.append(size / 0.04)
        turns.append(np.degrees(np.arccos(np.dot(push, _PUSH) / size / 0.04)))
        stretches.append(np.max(member.mesh.nodes, axis=0) / (40.0, 10.0, 10.0))
    assert 0.5 <= min(sizes) < 0.6 and 1.9 < max(sizes) <= 2.0
    assert 20.0 < max(turns) < 20.0 * np.sqrt(2.0) + 0.1
    assert 0.9 <= np.min(stretches) < 0.92 and 1.08 < np.max(stretches) <= 1.1


def test_two_loads_shift_against_each_other_and_one_load_on_two_faces_does_not() -> (
    None
):
    def pushed(second: tuple[float, float, float]) -> FemRequest3D:
        return dataclasses.replace(
            bar_request(_PUSH),
            traction_bcs=(
                TractionBC3D("a", ("x_max",), _PUSH),
                TractionBC3D("b", ("z_max",), second),
            ),
        )

    family = PartFamily(turn_deg=0.0)
    assert PartMembers(pushed(_PUSH), family).numbers == 1
    two = PartMembers(pushed((0.0, 0.0, -0.01)), family)
    assert two.numbers == 2
    shares = []
    for place in two.places(30):
        a, b = two.member(place, "m").traction_bcs
        shares.append(b.traction_mpa[2] / a.traction_mpa[2] / 0.25)
    assert 0.75 <= min(shares) < 0.8 and 1.2 < max(shares) <= 1.25


def test_a_forced_movement_is_taught_like_a_load() -> None:
    held = DirichletBC3D("held", ("x_min",), ("x", "y", "z"), (0.0, 0.0, 0.0))
    moved = DirichletBC3D("moved", ("x_max",), ("z",), (-12.0,))
    base = dataclasses.replace(
        bar_request(), traction_bcs=(), dirichlet_bcs=(held, moved)
    )
    training = train_part_model(base, solves=8, held_out=3).training
    assert training["free_numbers"] == 1 and training["convergence_lost"] == 0
    assert (
        training["median_trained_iterations"]
        <= 0.5 * training["median_cold_iterations"]
    )
    assert training["largest_difference"] < 1.0e-8


@pytest.mark.parametrize(
    "wrong",
    [
        {"load_from": 0.0},
        {"load_from": 2.0},
        {"turn_deg": 60.0},
        {"shift": 1.0},
        {"proportions": 0.5},
    ],
)
def test_a_family_that_makes_no_sense_is_refused(wrong: dict[str, float]) -> None:
    with pytest.raises(ValueError, match=next(iter(wrong))):
        PartFamily(**wrong)


def test_too_few_solves_or_nothing_to_test_on_is_refused() -> None:
    with pytest.raises(ValueError, match="7 solves are the least"):
        train_part_model(bar_request(_PUSH), solves=5)
    with pytest.raises(ValueError, match="held_out"):
        train_part_model(bar_request(_PUSH), held_out=0)
    unloaded = dataclasses.replace(bar_request(), traction_bcs=())
    with pytest.raises(ValueError, match="nothing loads or moves"):
        train_part_model(unloaded)
    assert (recommended_solves(3), recommended_solves(6)) == (16, 30)


# -- how it is taught --------------------------------------------------------------------


class _Failing:
    """The solver, which gives up on every load above a limit."""

    backend_name = "torch-fem-3d"

    def __init__(self, limit_mpa: float) -> None:
        self._limit = limit_mpa

    def solve(self, request: FemRequest3D, **kwargs: Any) -> FemResult3D:
        result = TorchFemBackend3D().solve(request, **kwargs)
        push = float(np.linalg.norm(request.traction_bcs[0].traction_mpa))
        return dataclasses.replace(result, converged=push <= self._limit)


def test_members_without_a_solution_are_left_out_and_counted() -> None:
    model = train_part_model(
        bar_request(_PUSH), solves=16, held_out=2, solver=_Failing(0.055)
    )
    assert model.training["failed_solves"] > 0
    assert model.training["solves"] + model.training["failed_solves"] == 16


def test_a_part_that_gives_way_under_most_loads_is_given_up() -> None:
    with pytest.raises(ValueError, match="smaller loads"):
        train_part_model(bar_request(_PUSH), solves=16, solver=_Failing(0.02))


def test_it_stops_before_the_time_is_over_and_goes_on_from_there(
    tmp_path: Path,
) -> None:
    base = bar_request(_PUSH)
    asked: dict[str, Any] = {
        "family": PartFamily(),
        "solves": 12,
        "held_out": 2,
        "seed": 3,
    }
    whole = train_part_model(base, **asked)

    class Clock(TrainingControl):
        def __init__(self, room_for: int, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.left = room_for

        def room_for_a_solve(self) -> bool:
            self.left -= 1
            return self.left >= 0

    charged: list[int] = []
    for room_for, expected in ((7, (7, 0)), (6, (12, 1))):
        with pytest.raises(TrainingStoppedAtTimeLimit) as stopped:
            train_part_model(
                base,
                control=Clock(
                    room_for, store_root=tmp_path, charge_solve=charged.append
                ),
                **asked,
            )
        done = stopped.value.progress
        assert (done["anchors_done"], done["held_out_done"]) == expected
        assert sum(charged) == solves_kept(base, store_root=tmp_path, **asked)
    model = train_part_model(
        base,
        control=TrainingControl(store_root=tmp_path, charge_solve=charged.append),
        **asked,
    )
    assert sum(charged) == 12 + 2 * 2
    assert model.training["solves"] == 12 and len(model.training["held_out"]) == 2
    here = model.predict(base).displacement_mm
    np.testing.assert_allclose(here, whole.predict(base).displacement_mm, atol=1.0e-6)
    # What was kept has served its purpose.
    assert solves_kept(base, store_root=tmp_path, **asked) == 0


def test_a_deadline_that_has_passed_solves_nothing() -> None:
    with pytest.raises(TrainingStoppedAtTimeLimit, match="0 of 20 members"):
        train_part_model(
            bar_request(_PUSH), control=TrainingControl(deadline=time.monotonic() - 1.0)
        )


# -- on disk -----------------------------------------------------------------------------


def test_it_is_kept_with_its_report_and_a_changed_one_is_refused(
    model: PartModel3D, tmp_path: Path
) -> None:
    assert PartModel3D.load(tmp_path / "none") is None
    weights, report = model.save(tmp_path / "kept")
    again = PartModel3D.load(tmp_path / "kept")
    assert again is not None and again.sha256 == model.sha256
    here = bar_request(_PUSH)
    np.testing.assert_array_equal(
        again.predict(here).displacement_mm, model.predict(here).displacement_mm
    )
    doc = json.loads(report.read_text("utf-8"))
    assert doc["model_sha256"] == model.sha256
    assert (
        doc["training"]["median_trained_iterations"]
        == (model.training["median_trained_iterations"])
    )
    with np.load(weights) as data:
        arrays = {k: np.asarray(data[k]) for k in data.files}
    arrays["regression_mean"] = arrays["regression_mean"] * 1.01
    np.savez(weights, **arrays)
    with pytest.raises(ValueError, match="hash"):
        PartModel3D.load(tmp_path / "kept")
