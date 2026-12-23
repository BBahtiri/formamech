"""A field learned as a smooth function of a few numbers."""

from __future__ import annotations

import numpy as np
import pytest

from piginot.serving.field_regression import FieldRegression


def _field(x: np.ndarray) -> np.ndarray:
    """Three shapes over 60 places, whose amounts bend with the two inputs."""
    s = np.linspace(0.0, 1.0, 60)
    a, b = x
    return (
        2.0
        + (a + 0.3 * a * a) * np.sin(3.0 * s)
        + np.cos(1.5 * b) * s
        + 0.2 * a * b * s**2
    )


@pytest.fixture(scope="module")
def learned() -> tuple[FieldRegression, np.ndarray]:
    x = np.random.default_rng(1).uniform(-1.0, 1.0, (24, 2))
    return FieldRegression.fit(x, np.stack([_field(v) for v in x])), x


def _error(model: FieldRegression, x: np.ndarray) -> float:
    return float(np.linalg.norm(model(x) - _field(x)) / np.linalg.norm(_field(x)))


def test_it_predicts_inputs_it_has_not_seen(
    learned: tuple[FieldRegression, np.ndarray],
) -> None:
    model, _ = learned
    fresh = np.random.default_rng(2).uniform(-0.9, 0.9, (30, 2))
    assert np.median([_error(model, x) for x in fresh]) < 1.0e-3
    # Three shapes carry everything, whatever the number of places.
    assert model.shapes.shape == (3, 60)


def test_it_knows_how_far_off_it_is(
    learned: tuple[FieldRegression, np.ndarray],
) -> None:
    model, seen = learned
    fresh = np.random.default_rng(3).uniform(-0.9, 0.9, (40, 2))
    expected = np.array([model.expected_error(x) for x in fresh])
    errors = np.array([_error(model, x) for x in fresh])
    assert np.mean(errors < 3.0 * expected) > 0.9
    # Surest where it has an example, and unsure far away from all of them.
    here = model.expected_error(seen[0])
    away = model.expected_error(np.array([4.0, 4.0]))
    assert here < np.median(expected) < 0.1 * away
    assert np.median(model.left_one_out()) == pytest.approx(
        np.median(expected), rel=5.0
    )


def test_it_survives_being_taken_apart(
    learned: tuple[FieldRegression, np.ndarray],
) -> None:
    model, _ = learned
    again = FieldRegression.from_arrays(model.arrays())
    x = np.array([0.2, -0.4])
    np.testing.assert_array_equal(again(x), model(x))


def test_too_few_examples_are_refused() -> None:
    x = np.eye(2, 3)
    with pytest.raises(ValueError, match="2 examples are too few to learn from 3"):
        FieldRegression.fit(x, np.ones((2, 5)))
