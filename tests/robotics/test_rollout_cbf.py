"""Derivative-free rollout CBF safety filter (Run #2 Feature 3)."""

from __future__ import annotations

import numpy as np
import pytest

from piginot.robotics import CbfFilterResult, ControlSafetyState
from piginot.robotics.rollout_cbf import (
    RolloutBarrierSpec,
    RolloutCbfSafetyFilter,
    make_stepwise_rollout,
    solve_interpolation_qp,
)

DT = 0.05
WALL = 1.0


def _step(x: np.ndarray, u: np.ndarray, d: np.ndarray) -> np.ndarray:
    """1D block of unknown mass d[:, 0] driven toward a wall at x = 1."""
    v = x[:, 1:2] + DT * u / d[:, 0:1]
    return np.hstack([x[:, 0:1] + DT * v, v])


def _stick_slip_step(x: np.ndarray, u: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Non-smooth contact: Coulomb stick-slip friction plus a hard wall bounce."""
    mu = d[:, 0:1]
    v = x[:, 1:2]
    force = u - np.where(np.abs(v) < 1e-3, np.clip(u, -mu, mu), mu * np.sign(v))
    v_new = v + DT * force
    p_new = x[:, 0:1] + DT * v_new
    hit = p_new > WALL
    return np.hstack([np.where(hit, WALL, p_new), np.where(hit, -0.2 * v_new, v_new)])


def _make(step=_step, mass=(0.8, 1.2), n=8, **spec_kw) -> RolloutCbfSafetyFilter:
    backup = lambda x: np.full((x.shape[0], 1), -3.0)  # noqa: E731
    return RolloutCbfSafetyFilter(
        u_min=np.array([-3.0]),
        u_max=np.array([3.0]),
        backup_action=np.array([-3.0]),
        rollout_fn=make_stepwise_rollout(step, backup),
        failure_fn=lambda s: WALL - s[..., 0],
        disturbance_samples=np.linspace(*mass, n)[:, None],
        spec=RolloutBarrierSpec(horizon=30, num_candidates=16, **spec_kw),
    )


def test_nominal_passes_when_safe() -> None:
    res = _make().filter_action(np.array([0.2, 0.5]), np.array([3.0]))
    assert isinstance(res, CbfFilterResult)
    assert res.state is ControlSafetyState.NOMINAL
    assert not res.modified
    assert res.u_safe[0] == pytest.approx(3.0)


def test_unrecoverable_state_fails_closed_to_backup() -> None:
    res = _make().filter_action(np.array([0.9, 2.5]), np.array([3.0]))
    assert res.state is ControlSafetyState.SAFE_HOLD_OOD
    assert res.u_safe[0] == pytest.approx(-3.0)


def test_filter_modifies_a_control_that_would_cross_the_wall() -> None:
    f = _make()
    x = np.array([0.6, 1.3])
    nominal = np.array([3.0])
    assert f.barrier_values(x, nominal[None, :])[0] < 0.0  # unfiltered is unsafe
    res = f.filter_action(x, nominal)
    assert res.state is ControlSafetyState.CBF_MODIFIED
    assert res.u_safe[0] < nominal[0]
    # the emitted control is itself verified by an independent rollout
    assert f.barrier_values(x, res.u_safe[None, :])[0] >= 0.0


@pytest.mark.parametrize(
    ("step", "margin", "limit"),
    [(_step, 0.0, WALL), (_stick_slip_step, 0.02, WALL - 0.01)],
)
def test_zero_violations_over_50_seeded_trials(step, margin, limit) -> None:  # type: ignore[no-untyped-def]
    """Closed loop with unknown mass/friction: filtered runs never reach the limit.

    The stick-slip plant clamps position at the wall, so "violation" there means
    entering the 0.02-wide contact band that the safety margin keeps free.
    """
    rng = np.random.default_rng(7)
    filt = _make(step=step, mass=(0.8, 1.2), safety_margin=margin)
    violations = unfiltered = 0
    for _ in range(50):
        x = np.array([rng.uniform(0.0, 0.4), rng.uniform(0.0, 1.0)])
        truth = np.array([[rng.uniform(0.8, 1.2)]])
        xf, xu = x.copy(), x.copy()
        for _t in range(60):
            u_nom = np.array([3.0])
            u = filt.filter_action(xf, u_nom).u_safe
            xf = step(xf[None, :], u[None, :], truth)[0]
            xu = step(xu[None, :], u_nom[None, :], truth)[0]
            violations += int(xf[0] > limit)
            unfiltered += int(xu[0] > limit)
    assert violations == 0
    assert unfiltered > 0  # the scenario is genuinely unsafe without the filter


def test_deterministic_receipt() -> None:
    a = _make().filter_action(np.array([0.6, 1.3]), np.array([3.0]))
    b = _make().filter_action(np.array([0.6, 1.3]), np.array([3.0]))
    assert np.array_equal(a.u_safe, b.u_safe)


def test_interpolation_qp_matches_simplex_and_slack_logic() -> None:
    cands = np.array([[0.0], [1.0], [2.0]])
    values = np.array([1.0, 0.5, -1.0])
    lam, slack = solve_interpolation_qp(
        cands, values, np.array([2.0]), margin=0.0, slack_penalty=1e4, iterations=400
    )
    assert lam.sum() == pytest.approx(1.0)
    assert (lam >= -1e-12).all()
    assert float(values @ lam) >= -1e-3
    assert slack == pytest.approx(max(0.0, -float(values @ lam)))


@pytest.mark.parametrize(
    "kw", [{"horizon": 0}, {"num_candidates": 2}, {"slack_penalty": -1.0}]
)
def test_spec_validation(kw: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        RolloutBarrierSpec(**kw)  # type: ignore[arg-type]


def _diverging_step(x: np.ndarray, u: np.ndarray, d: np.ndarray) -> np.ndarray:
    """The block of ``_step``, except that a push above 2.5 makes the simulation blow up."""
    out = _step(x, u, d)
    return np.where(u > 2.5, np.nan, out)


def test_a_diverged_rollout_counts_as_unsafe_and_the_filter_still_answers() -> None:
    filt = _make(step=_diverging_step)
    vals = filt.barrier_values(np.array([0.2, 0.5]), np.array([[3.0], [0.0]]))
    assert vals[0] == -np.inf
    assert np.isfinite(vals[1])
    res = filt.filter_action(np.array([0.2, 0.5]), np.array([3.0]))
    assert res.state is ControlSafetyState.CBF_MODIFIED
    assert np.isfinite(res.u_safe).all() and res.u_safe[0] <= 2.5


def test_when_every_rollout_diverges_the_filter_fails_closed_to_backup() -> None:
    def nan_step(x: np.ndarray, u: np.ndarray, d: np.ndarray) -> np.ndarray:
        return np.full_like(x, np.nan)

    res = _make(step=nan_step).filter_action(np.array([0.2, 0.5]), np.array([3.0]))
    assert res.state is ControlSafetyState.SAFE_HOLD_OOD
    assert res.u_safe[0] == pytest.approx(-3.0)
    assert "diverged" in res.reason


def test_a_diverged_rollout_is_not_stepped_on_and_does_not_stop_the_others() -> None:
    def step(x: np.ndarray, u: np.ndarray, d: np.ndarray) -> np.ndarray:
        if not np.isfinite(x).all():
            raise ValueError("the simulator was handed a state that is not finite")
        out = _step(x, u, d)
        out[np.abs(u[:, 0]) > 2.9] = np.inf  # full torque breaks this one
        return out

    rollout = make_stepwise_rollout(step, lambda x: np.zeros((x.shape[0], 1)))
    states = rollout(np.array([0.2, 0.0]), np.array([[3.0], [1.0]]), np.ones((2, 1)), 6)
    assert states.shape == (2, 7, 2)
    assert not np.isfinite(states[0, 1:]).any() and np.isfinite(states[1]).all()


def test_the_control_scale_decides_which_control_gives_way() -> None:
    """Two pushes add up and must stay under a limit; the cheaper one is taken back."""

    def make(scale: np.ndarray | None) -> RolloutCbfSafetyFilter:
        return RolloutCbfSafetyFilter(
            u_min=np.zeros(2),
            u_max=np.ones(2),
            backup_action=np.zeros(2),
            rollout_fn=make_stepwise_rollout(
                lambda x, u, d: u.sum(axis=1, keepdims=True),
                lambda x: np.zeros((x.shape[0], 2)),
            ),
            failure_fn=lambda s: 1.5 - s[..., 0],
            disturbance_samples=np.zeros((1, 1)),
            spec=RolloutBarrierSpec(horizon=1, num_candidates=60, qp_iterations=4000),
            control_scale=scale,
        )

    def given_up(scale: np.ndarray | None) -> np.ndarray:
        res = make(scale).filter_action(np.zeros(1), np.ones(2))
        assert res.state is ControlSafetyState.CBF_MODIFIED
        assert res.u_safe.sum() <= 1.5 + 1e-9
        return np.asarray(1.0 - res.u_safe)

    even = given_up(None)
    assert even[0] == pytest.approx(even[1], abs=0.1)
    first_is_cheap = given_up(np.array([10.0, 1.0]))
    assert first_is_cheap[0] > 4.0 * first_is_cheap[1]
    with pytest.raises(ValueError, match="control_scale"):
        make(np.array([1.0, 0.0]))
