"""Where a static solve starts, and that a bad start costs little and changes nothing."""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import numpy as np
import pytest

from piginot.fem.backend_3d import (
    DirichletBC3D,
    FemRequest3D,
    FemResult3D,
    TorchFemBackend3D,
)
from piginot.fem.loaded_part_3d import LoadedPart3D
from piginot.fem.starting_guess_3d import (
    Start,
    solve_from_best_start,
)
from tests.rubber_bar_helpers import bar_request


class _Counted:
    """The solver, noting how each solve was started."""

    backend_name = "torch-fem-3d"

    def __init__(self) -> None:
        self.calls: list[tuple[FemRequest3D, bool]] = []

    def solve(self, request: FemRequest3D, **kwargs: Any) -> FemResult3D:
        self.calls.append((request, kwargs.get("initial_displacement") is not None))
        return TorchFemBackend3D().solve(request, **kwargs)


@pytest.fixture(scope="module")
def request_() -> FemRequest3D:
    return bar_request()


@pytest.fixture(scope="module")
def cold(request_: FemRequest3D) -> FemResult3D:
    return TorchFemBackend3D().solve(request_)


def _off(field: np.ndarray, by: float) -> np.ndarray:
    """The field with a smooth error of this size relative to it."""
    x = field[:, :1] * 0.0 + np.linspace(0.0, 1.0, len(field))[:, None]
    wrong = np.sin(5.0 * x) * np.array([[0.3, 0.5, 1.0]])
    return np.asarray(
        field + by * np.linalg.norm(field) / np.linalg.norm(wrong) * wrong
    )


def test_the_energy_is_lowest_at_the_solution(
    request_: FemRequest3D, cold: FemResult3D
) -> None:
    part = LoadedPart3D(request_)
    there = np.asarray(cold.nodal_displacement)
    lowest = part.energy(there)
    assert lowest == pytest.approx(
        cold.total_strain_energy_n_mm - cold.external_work_n_mm, rel=1.0e-9
    )
    assert lowest < part.energy(0.99 * there) < part.energy(0.0 * there) == 0.0
    # Folded over itself, or no number at all, is no state of the part.
    assert part.energy(-3.0 * np.asarray(request_.mesh.nodes)) == math.inf
    assert part.energy(there * math.nan) == math.inf


def test_a_close_start_saves_iterations_and_gives_the_same_solution(
    request_: FemRequest3D, cold: FemResult3D
) -> None:
    there = np.asarray(cold.nodal_displacement)
    warm = solve_from_best_start(
        TorchFemBackend3D(),
        request_,
        [Start("far", 0.5 * there), Start("near", 0.98 * there)],
        notes={"told": 1},
    )
    assert warm.converged and warm.start is not None
    assert warm.start["from"] == "near" and warm.start["not_used"] == ["far"]
    assert warm.start["told"] == 1 and 0.9 < warm.start["energy_share"] < 1.0
    assert 2 * warm.total_newton_iterations <= cold.total_newton_iterations
    apart = np.linalg.norm(warm.nodal_displacement - there) / np.linalg.norm(there)
    assert apart < 1.0e-8
    assert warm.summary_document()["start"] == warm.start
    # Where it started is no part of the result.
    assert "start" not in cold.summary_document()


def test_a_start_with_more_energy_than_at_rest_needs_someone_to_vouch_for_it(
    request_: FemRequest3D, cold: FemResult3D
) -> None:
    there = np.asarray(cold.nodal_displacement)
    rough = _off(there, 0.05)
    assert LoadedPart3D(request_).energy(rough) > 0.0
    solver = _Counted()
    ignored = solve_from_best_start(solver, request_, [Start("guess", rough)])
    assert ignored.start is not None and ignored.start["from"] == "undeformed_part"
    assert ignored.start["not_used"] == ["guess"]
    assert ignored.start["repeated_from_undeformed_part"] is False
    assert [warm for _, warm in solver.calls] == [False]

    trusted = solve_from_best_start(
        TorchFemBackend3D(), request_, [Start("guess", rough, expected_error=0.05)]
    )
    assert trusted.start is not None and trusted.start["from"] == "guess"
    assert trusted.total_newton_iterations < cold.total_newton_iterations
    doubted = solve_from_best_start(
        TorchFemBackend3D(), request_, [Start("guess", rough, expected_error=0.5)]
    )
    assert doubted.start is not None and doubted.start["from"] == "undeformed_part"


def test_a_start_that_fails_is_given_up_early_and_costs_no_solution(
    request_: FemRequest3D, cold: FemResult3D
) -> None:
    class Stubborn(_Counted):
        def solve(self, request: FemRequest3D, **kwargs: Any) -> FemResult3D:
            result = super().solve(request, **kwargs)
            if kwargs.get("initial_displacement") is None:
                return result
            return dataclasses.replace(result, converged=False)

    solver = Stubborn()
    result = solve_from_best_start(
        solver, request_, [Start("guess", 0.9 * np.asarray(cold.nodal_displacement))]
    )
    assert result.converged and result.start is not None
    assert result.start["from"] == "undeformed_part"
    assert result.start["not_used"] == ["guess"]
    assert result.start["repeated_from_undeformed_part"] is True
    lost = result.start["iterations_lost"]
    assert 0 < lost <= 12
    assert result.total_newton_iterations == cold.total_newton_iterations + lost
    np.testing.assert_array_equal(result.nodal_displacement, cold.nodal_displacement)
    first, second = (request for request, _ in solver.calls)
    assert first.max_newton_iterations == 12
    assert second == request_


def test_held_nodes_are_put_where_their_support_moves_them() -> None:
    held = DirichletBC3D("held", ("x_min",), ("x", "y", "z"), (0.0, 0.0, 0.0))
    moved = DirichletBC3D("moved", ("x_max",), ("z",), (-3.0,))
    request = dataclasses.replace(
        bar_request(), traction_bcs=(), dirichlet_bcs=(held, moved)
    )
    placed = LoadedPart3D(request).on_supports(np.ones((81, 3)))
    x = np.asarray(request.mesh.nodes)[:, 0]
    assert np.all(placed[x == 0.0] == 0.0)
    assert np.all(placed[x == 40.0] == (1.0, 1.0, -3.0))
    assert np.all(placed[(x > 0.0) & (x < 40.0)] == 1.0)
    cold = TorchFemBackend3D().solve(request)
    warm = solve_from_best_start(
        TorchFemBackend3D(),
        request,
        [Start("guess", 0.97 * np.asarray(cold.nodal_displacement), 0.03)],
    )
    assert warm.start is not None and warm.start["from"] == "guess"
    np.testing.assert_allclose(
        warm.nodal_displacement, cold.nodal_displacement, atol=1.0e-7
    )
