"""The cheapest way to answer many loads that is still accurate enough."""

from __future__ import annotations

import pytest

from piginot.verification.method_choice import (
    MethodCandidate,
    choose_method,
    error_within,
    pick_model,
    worth_measuring,
)


def _candidates(
    rom_band: float = 0.01, interp_band: float = 0.2
) -> list[MethodCandidate]:
    return [
        MethodCandidate("fem", seconds_per_load=10.0),
        MethodCandidate("accelerated_fem", seconds_per_load=4.0),
        MethodCandidate("interpolation", seconds_per_load=0.01, band=interp_band),
        MethodCandidate("reduced_order_model", seconds_per_load=0.02, band=rom_band),
    ]


def test_the_cheapest_method_within_tolerance_is_chosen() -> None:
    choice = choose_method(
        _candidates(), tolerance=0.05, expected_loads=1000, measurement_seconds=500.0
    )
    assert choice.chosen == "reduced_order_model"
    rows = {r["method"]: r for r in choice.rows}
    assert rows["interpolation"]["admissible"] is False
    assert "±20 %" in rows["interpolation"]["why_not"]
    assert rows["fem"]["total_seconds"] == pytest.approx(10_000.0)
    assert rows["reduced_order_model"]["total_seconds"] == pytest.approx(20.0)
    # 500 s of measuring, 9.98 s saved for every load.
    assert choice.break_even_loads == pytest.approx(500.0 / 9.98)


def test_interpolation_wins_when_it_is_accurate_and_cheaper() -> None:
    choice = choose_method(
        _candidates(interp_band=0.01), tolerance=0.05, expected_loads=100
    )
    assert choice.chosen == "interpolation"


def test_without_a_method_that_is_accurate_enough_the_solver_answers() -> None:
    choice = choose_method(
        _candidates(rom_band=0.02), tolerance=0.001, expected_loads=1000
    )
    # Accelerated FEM is the solver too, only faster.
    assert choice.chosen == "accelerated_fem"
    assert choice.break_even_loads is None


def test_loads_that_the_solver_still_takes_are_paid_for() -> None:
    choice = choose_method(
        [
            MethodCandidate("fem", seconds_per_load=10.0),
            MethodCandidate(
                "reduced_order_model",
                seconds_per_load=0.02,
                band=0.01,
                fallback_rate=0.5,
            ),
            MethodCandidate("accelerated_fem", seconds_per_load=4.0),
        ],
        tolerance=0.05,
        expected_loads=10,
        fallback_seconds=10.0,
    )
    assert choice.chosen == "accelerated_fem"


def test_an_unavailable_method_is_listed_with_its_reason() -> None:
    choice = choose_method(
        [
            MethodCandidate("fem", seconds_per_load=10.0),
            MethodCandidate("neural_operator", unavailable="it learns shapes"),
        ],
        tolerance=0.05,
        expected_loads=5,
    )
    assert choice.chosen == "fem"
    row = choice.rows[1]
    assert (row["admissible"], row["why_not"], row["total_seconds"]) == (
        False,
        "it learns shapes",
        None,
    )


def test_the_solver_wins_a_tie() -> None:
    choice = choose_method(
        [
            MethodCandidate("interpolation", seconds_per_load=1.0, band=0.01),
            MethodCandidate("fem", seconds_per_load=1.0),
        ],
        tolerance=0.05,
        expected_loads=5,
    )
    assert choice.chosen == "fem"


@pytest.mark.parametrize(
    "bad",
    [
        {"tolerance": 0.0},
        {"tolerance": float("nan")},
        {"expected_loads": 0},
    ],
)
def test_bad_questions_are_refused(bad: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        choose_method(_candidates(), **{"tolerance": 0.05, "expected_loads": 10, **bad})


def test_measuring_is_only_worth_it_for_enough_loads() -> None:
    assert not worth_measuring(52, solves_to_measure=52)
    assert worth_measuring(53, solves_to_measure=52)
    # With a warm start a load costs less, so more loads are needed.
    assert not worth_measuring(100, solves_to_measure=52, solve_share=0.4)
    assert worth_measuring(200, solves_to_measure=52, solve_share=0.4)


def test_the_error_that_the_asked_share_of_loads_stays_within() -> None:
    errors = [0.01] * 15 + [0.5]
    assert error_within(errors, 0.9) == 0.01
    assert error_within(errors, 0.99) == 0.5
    assert error_within([0.3, 0.1, 0.2], 0.5) == 0.2


@pytest.mark.parametrize(
    ("errors", "seconds", "picked"),
    [
        # Both close enough: the cheaper one.
        ((0.03, 0.01), (0.01, 0.02), "interpolation"),
        # Only one is close enough, though it is slower.
        ((0.08, 0.01), (0.01, 0.02), "reduced_order_model"),
        # About as fast: the closer one.
        ((0.03, 0.01), (0.0100, 0.0104), "reduced_order_model"),
        # Neither is close enough: the closest, which new loads still get to judge.
        ((0.2, 0.1), (0.01, 0.02), "reduced_order_model"),
    ],
)
def test_the_model_to_test_is_picked_from_what_it_learned_from(
    errors: tuple[float, float], seconds: tuple[float, float], picked: str
) -> None:
    names = ("interpolation", "reduced_order_model")
    assert (
        pick_model(
            dict(zip(names, errors, strict=True)),
            dict(zip(names, seconds, strict=True)),
            tolerance=0.05,
        )
        == picked
    )


def test_of_methods_that_cost_about_the_same_the_closer_one_is_chosen() -> None:
    # Two models answer in the same time, give or take the noise of a timer.
    choice = choose_method(
        [
            MethodCandidate("fem", seconds_per_load=10.0),
            MethodCandidate("interpolation", seconds_per_load=0.0100, band=0.03),
            MethodCandidate("reduced_order_model", seconds_per_load=0.0104, band=0.01),
        ],
        tolerance=0.05,
        expected_loads=1000,
    )
    assert choice.chosen == "reduced_order_model"


def test_measuring_pays_off_against_what_would_be_done_without_it() -> None:
    choice = choose_method(
        _candidates(),
        tolerance=0.05,
        expected_loads=1000,
        measurement_seconds=500.0,
        baseline_seconds=4.0,
    )
    assert choice.break_even_loads == pytest.approx(500.0 / 3.98)
