"""A field between solved examples: through every one of them, with a linear trend."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from piginot.fem.backend_3d import TorchFemBackend3D
from piginot.fem.part_family_3d import PartFamily, PartMembers
from piginot.serving.field_regression import FieldInterpolation
from piginot.serving.part_model_3d import PartModel3D
from tests.rubber_bar_helpers import bar_request

_BASE = bar_request((0.0, 0.0, -0.04))


def _examples(n: int = 12) -> tuple[np.ndarray, np.ndarray]:
    x = np.random.default_rng(0).uniform(-1.0, 1.0, (n, 2))
    fields = np.stack([np.sin(x[:, 0]), x[:, 1] ** 2, x[:, 0] * x[:, 1]], axis=1)
    return x, fields


def test_it_passes_through_every_example() -> None:
    x, fields = _examples()
    between = FieldInterpolation.fit(x, fields)
    for at, seen in zip(x, fields, strict=True):
        assert between(at) == pytest.approx(seen, abs=1.0e-8)


def test_a_linear_response_is_exact_everywhere() -> None:
    x, _ = _examples()
    slopes = np.array([[2.0, -1.0, 0.5], [0.0, 3.0, 1.0]])
    between = FieldInterpolation.fit(x, x @ slopes + 7.0)
    at = np.array([0.9, -0.95])
    assert between(at) == pytest.approx(at @ slopes + 7.0, abs=1.0e-8)
    assert between.expected_error(at) == pytest.approx(0.0, abs=1.0e-8)


def test_how_far_off_it_is_likely_to_be_is_found_by_leaving_one_out() -> None:
    x, fields = _examples()
    errors = FieldInterpolation.fit(x, fields).left_one_out()
    assert errors.shape == (len(x),)
    assert np.all(errors > 0.0)
    assert FieldInterpolation.fit(x, fields).expected_error(x[0]) == pytest.approx(
        float(np.median(errors))
    )


def test_it_is_the_same_after_it_was_written_down() -> None:
    x, fields = _examples()
    between = FieldInterpolation.fit(x, fields)
    again = FieldInterpolation.from_arrays(between.arrays())
    assert set(between.arrays()) == {"inputs", "fields"}
    assert again(x[3] * 0.5) == pytest.approx(between(x[3] * 0.5))


def test_too_few_examples_are_refused() -> None:
    with pytest.raises(ValueError, match="too few"):
        FieldInterpolation.fit(np.zeros((3, 2)), np.zeros((3, 4)))


def test_a_part_model_can_interpolate_and_is_read_back_as_such(tmp_path: Path) -> None:
    family = PartFamily()
    members = PartMembers(_BASE, family)
    requests = [members.member(p, f"m{i}") for i, p in enumerate(members.places(10))]
    solver = TorchFemBackend3D()
    moved = [np.asarray(solver.solve(r).nodal_displacement) for r in requests]

    model = PartModel3D.fit(_BASE, requests, moved, field_model=FieldInterpolation)

    assert isinstance(model.regression, FieldInterpolation)
    # It goes through what it was given.
    assert model.predict(requests[0]).displacement_mm == pytest.approx(
        moved[0].reshape(-1, 3), abs=1.0e-9
    )
    model.save(tmp_path)
    again = PartModel3D.load(tmp_path)
    assert again is not None and isinstance(again.regression, FieldInterpolation)
    assert again.sha256 == model.sha256
