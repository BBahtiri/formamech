"""A load step that fails is made smaller, and what was solved until then is kept."""

from __future__ import annotations

import numpy as np
import pytest

from piginot.contracts.convergence import SolveStatus, StopCause
from piginot.contracts.units import CanonicalQuantity, Unit
from piginot.fem.backend_3d import (
    DirichletBC3D,
    FemRequest3D,
    FemResult3D,
    TorchFemBackend3D,
)
from piginot.fem.load_stepping import LoadStepper
from piginot.geometry import make_brick_tet4_mesh
from piginot.physics import MaterialSpec


def _press(depth_mm: float, *, load_steps: int = 1) -> FemResult3D:
    """Press a 4 mm bar between two held faces."""
    return TorchFemBackend3D().solve(
        FemRequest3D(
            request_id="press",
            mesh=make_brick_tet4_mesh(4.0, 2.0, 2.0, nx=2, ny=1, nz=1),
            material=MaterialSpec(
                name="soft",
                model="compressible_neo_hookean",
                properties={
                    "elastic_modulus": CanonicalQuantity(2.0, Unit.MPA),
                    "poisson_ratio": CanonicalQuantity(0.3, Unit.ONE),
                },
            ),
            dirichlet_bcs=(
                DirichletBC3D("clamp", ("x_min",), ("x", "y", "z"), (0.0, 0.0, 0.0)),
                DirichletBC3D(
                    "press", ("x_max",), ("x", "y", "z"), (-depth_mm, 0.0, 0.0)
                ),
            ),
            load_steps=load_steps,
            solver_tolerance=1.0e-9,
        )
    )


def test_without_a_failure_the_steps_are_the_ones_asked_for() -> None:
    stepper = LoadStepper(7)
    taken = []
    while not stepper.done:
        taken.append(stepper.next_factor())
        stepper.accept(taken[-1])
    assert taken == [i / 7 for i in range(1, 8)]


def test_a_failed_step_is_halved_and_grows_back() -> None:
    stepper = LoadStepper(2)
    assert stepper.next_factor() == 0.5
    assert stepper.halve() and stepper.halve()
    taken = []
    while not stepper.done:
        taken.append(stepper.next_factor())
        stepper.accept(taken[-1])
    # The first step after a failure is repeated once before the step doubles.
    assert taken == [0.125, 0.25, 0.5, 1.0]
    assert not stepper.reduced


def test_the_planned_loads_are_visited_after_a_failure_too() -> None:
    stepper = LoadStepper(3)
    taken = [stepper.next_factor()]
    stepper.accept(taken[-1])
    assert stepper.halve() and stepper.halve()
    while not stepper.done:
        taken.append(stepper.next_factor())
        stepper.accept(taken[-1])
    assert {1 / 3, 2 / 3, 1.0} <= set(taken)
    assert taken == sorted(set(taken))


def test_the_step_does_not_shrink_for_ever() -> None:
    stepper = LoadStepper(1, max_halvings=3)
    assert [stepper.halve() for _ in range(5)] == [True, True, True, False, False]
    assert stepper.step == 0.125
    with pytest.raises(ValueError, match="at least one step"):
        LoadStepper(0)


def test_a_load_too_large_for_one_step_is_solved_in_smaller_ones() -> None:
    once = _press(3.9)
    report = once.convergence
    assert report is not None
    assert once.converged
    assert report.status is SolveStatus.CONVERGED_WITH_CUTBACKS
    # The same state as with small steps from the start.
    planned = _press(3.9, load_steps=16)
    assert planned.convergence is not None
    assert planned.convergence.status is SolveStatus.CONVERGED
    np.testing.assert_allclose(
        once.nodal_displacement, planned.nodal_displacement, atol=1.0e-7
    )


def test_an_impossible_load_gives_the_last_state_that_was_solved() -> None:
    result = _press(6.0)  # the bar is only 4 mm long
    report = result.convergence
    assert report is not None
    assert not result.converged
    assert report.status is SolveStatus.PARTIAL_LOAD_PATH
    assert report.stopped_by is StopCause.DIVERGED
    assert "load steps down to 0.0312 failed too" in report.reason

    reached = report.last_converged_load_factor
    assert 0.5 < reached < 4.0 / 6.0
    alone = _press(6.0 * reached, load_steps=16)
    assert alone.converged
    np.testing.assert_allclose(
        result.nodal_displacement, alone.nodal_displacement, atol=1.0e-7
    )
    assert result.reactions_n["press"][0] == pytest.approx(
        alone.reactions_n["press"][0], rel=1.0e-6
    )
    assert result.min_det_f == pytest.approx(alone.min_det_f, rel=1.0e-5)


def test_a_warm_start_is_not_split_into_steps() -> None:
    """Its starting point is a guess for the full load, not a solved state."""
    mesh = make_brick_tet4_mesh(4.0, 2.0, 2.0, nx=2, ny=1, nz=1)
    folded = np.zeros((len(mesh.nodes), 3))
    folded[:, 0] = -2.0 * np.asarray(mesh.nodes)[:, 0]
    request = FemRequest3D(
        request_id="warm",
        mesh=mesh,
        material=MaterialSpec(
            name="soft",
            model="compressible_neo_hookean",
            properties={
                "elastic_modulus": CanonicalQuantity(2.0, Unit.MPA),
                "poisson_ratio": CanonicalQuantity(0.3, Unit.ONE),
            },
        ),
        dirichlet_bcs=(
            DirichletBC3D("clamp", ("x_min",), ("x", "y", "z"), (0.0, 0.0, 0.0)),
        ),
    )
    result = TorchFemBackend3D().solve(request, initial_displacement=folded)
    report = result.convergence
    assert report is not None
    assert report.status is SolveStatus.DIVERGED
    assert [i.cutbacks for i in report.increments] == [0]
    assert np.all(result.nodal_displacement == 0.0)
