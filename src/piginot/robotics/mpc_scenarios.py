"""Condensed QP-MPC on the built-in contact scenarios, with or without the safety filter.

The rollout safety filter in :mod:`piginot.robotics.rollout_cbf_scenarios` is usually shown with a
constant command, which hides the point of a filter: it sits between a real controller and the
plant. Here the command comes from :class:`~piginot.robotics.mpc.CondensedQpMpcController`, which
plans over a horizon with a model that is deliberately only approximately right (it assumes a
nominal mass or friction, while the plant has the true one), and the filter then decides whether
that command is safe for every value the unknown could take.

The controller linearises the scenario's own step function by finite differences, so the same code
works for the smooth block and for the non-smooth stick-slip plant, and for any step function a
future scenario brings.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from piginot.robotics.mpc import (
    CondensedQpMpcConfig,
    CondensedQpMpcController,
    LinearizeFn,
)
from piginot.robotics.rollout_cbf_scenarios import (
    DT_S,
    SCENARIOS,
    U_LIMIT,
    WALL_MM,
    build_scenario_filter,
)

FloatArray = NDArray[np.float64]


def finite_difference_linearizer(
    name: str,
    assumed_uncertainty: float,
    eps: float = 1.0e-4,
    eps_u: float = U_LIMIT,
) -> LinearizeFn:
    """Linearise a scenario's step function around ``(x, u)`` for an assumed uncertain value.

    The state derivatives use a small step. The control sensitivity is a secant over a large
    step (the control range by default) on purpose: with static friction a small step lands
    inside the stick zone, where the command appears to do nothing, and the controller would
    never push hard enough to break away.
    """
    step = SCENARIOS[name].step
    d = np.array([[assumed_uncertainty]], dtype=np.float64)

    def linearize(
        x: FloatArray, u: FloatArray, _dt: float
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        x0 = np.asarray(x, dtype=np.float64).reshape(2)
        u0 = np.asarray(u, dtype=np.float64).reshape(1)
        f0 = step(x0[None, :], u0[None, :], d)[0]
        a = np.zeros((2, 2), dtype=np.float64)
        for j in range(2):
            xp = x0.copy()
            xp[j] += eps
            a[:, j] = (step(xp[None, :], u0[None, :], d)[0] - f0) / eps
        b = ((step(x0[None, :], (u0 + eps_u)[None, :], d)[0] - f0) / eps_u).reshape(
            2, 1
        )
        return f0.astype(np.float64), a, b

    return linearize


def simulate_mpc_closed_loop(
    name: str,
    *,
    x0: tuple[float, float],
    true_uncertainty: float,
    target_position: float,
    steps: int = 60,
    horizon: int = 12,
    filtered: bool = True,
    assumed_uncertainty: float | None = None,
    uncertainty_range: tuple[float, float] = (0.8, 1.2),
    seed: int = 0,
) -> dict[str, Any]:
    """Drive the plant with MPC commands, optionally passed through the rollout safety filter.

    ``assumed_uncertainty`` is what the controller believes (default: the middle of the range),
    ``true_uncertainty`` is what the plant actually has. The returned keys extend those of
    :func:`~piginot.robotics.rollout_cbf_scenarios.simulate_closed_loop`, so the same chart code
    can draw both.
    """
    if name not in SCENARIOS:
        raise ValueError(f"unknown scenario {name!r}; choose from {sorted(SCENARIOS)}")
    sc = SCENARIOS[name]
    assumed = (
        0.5 * (uncertainty_range[0] + uncertainty_range[1])
        if assumed_uncertainty is None
        else float(assumed_uncertainty)
    )
    ctrl = CondensedQpMpcController(
        CondensedQpMpcConfig(
            state_dim=2,
            control_dim=1,
            horizon=int(horizon),
            dt_s=DT_S,
            q_weights=(60.0, 1.0),
            r_weights=(0.02,),
            u_min=(-U_LIMIT,),
            u_max=(U_LIMIT,),
        ),
        finite_difference_linearizer(name, assumed),
    )
    filt = build_scenario_filter(name, uncertainty_range=uncertainty_range, seed=seed)
    truth = np.array([[true_uncertainty]], dtype=np.float64)
    x = np.array([x0], dtype=np.float64)
    x_ref = np.array([float(target_position), 0.0], dtype=np.float64)

    pos: list[float] = []
    vel: list[float] = []
    applied: list[float] = []
    commanded: list[float] = []
    modified: list[bool] = []
    margin: list[float] = []
    solve_ms: list[float] = []
    converged = 0
    for _ in range(int(steps)):
        mpc = ctrl.step(x[0], x_ref)
        u_cmd = mpc.u_optimal.reshape(1).astype(np.float64)
        solve_ms.append(float(mpc.solve_time_ms))
        converged += int(mpc.converged)
        if filtered:
            res = filt.filter_action(x[0], u_cmd)
            u = res.u_safe
            modified.append(bool(res.modified))
            margin.append(float(res.min_barrier))
        else:
            u = u_cmd
            modified.append(False)
            margin.append(float("nan"))
        pos.append(float(x[0, 0]))
        vel.append(float(x[0, 1]))
        applied.append(float(u[0]))
        commanded.append(float(u_cmd[0]))
        x = sc.step(x, u[None, :], truth)

    limit = WALL_MM - sc.contact_band
    final_error = abs(pos[-1] - float(target_position))
    budget_ms = DT_S * 1000.0
    return {
        "scenario": name,
        "dt_s": DT_S,
        "wall": WALL_MM,
        "limit": limit,
        "position": pos,
        "velocity": vel,
        "u_applied": applied,
        "u_nominal": commanded,
        "modified": modified,
        "rollout_margin": margin,
        "violated": any(p > limit for p in pos),
        "max_position": max(pos),
        "target_position": float(target_position),
        "final_error": final_error,
        "assumed_uncertainty": assumed,
        "true_uncertainty": float(true_uncertainty),
        "horizon": int(horizon),
        "solve_time_ms": solve_ms,
        "max_solve_ms": max(solve_ms),
        "mean_solve_ms": float(sum(solve_ms) / len(solve_ms)),
        "control_period_ms": budget_ms,
        "within_control_period": max(solve_ms) <= budget_ms,
        "qp_converged_fraction": converged / max(int(steps), 1),
        "filter_modified_fraction": (sum(modified) / max(len(modified), 1)),
        "target_inside_limit": math.isfinite(target_position)
        and float(target_position) <= limit,
    }


__all__ = ("finite_difference_linearizer", "simulate_mpc_closed_loop")
