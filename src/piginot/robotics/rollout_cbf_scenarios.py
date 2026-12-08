"""Ready-made contact scenarios for the rollout CBF filter (shared by MCP, CLI, UI).

Two 1-D plants push a block toward a rigid wall at ``x = 1`` with an unknown
mass or friction coefficient. They exist so that agents, the Workbench and the
showcase can exercise :class:`~piginot.robotics.rollout_cbf.RolloutCbfSafetyFilter`
without writing a simulator callback. Real use passes your own ``rollout_fn``
(for example a Newton/Warp step through
:func:`piginot.robotics.rollout_cbf.make_stepwise_rollout`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from piginot.robotics.rollout_cbf import (
    RolloutBarrierSpec,
    RolloutCbfSafetyFilter,
    make_stepwise_rollout,
)

FloatArray = NDArray[np.float64]

WALL_MM = 1.0
DT_S = 0.05
U_LIMIT = 3.0


def block_wall_step(x: FloatArray, u: FloatArray, d: FloatArray) -> FloatArray:
    """Smooth plant: force ``u`` on a block of unknown mass ``d[:, 0]``."""
    v = x[:, 1:2] + DT_S * u / d[:, 0:1]
    return np.hstack([x[:, 0:1] + DT_S * v, v])


def stick_slip_step(x: FloatArray, u: FloatArray, d: FloatArray) -> FloatArray:
    """Non-smooth plant: Coulomb stick-slip friction ``d[:, 0]`` and a lossy wall."""
    mu = d[:, 0:1]
    v = x[:, 1:2]
    friction = np.where(np.abs(v) < 1.0e-3, np.clip(u, -mu, mu), mu * np.sign(v))
    v_new = v + DT_S * (u - friction)
    p_new = x[:, 0:1] + DT_S * v_new
    hit = p_new > WALL_MM
    return np.hstack(
        [np.where(hit, WALL_MM, p_new), np.where(hit, -0.2 * v_new, v_new)]
    )


@dataclass(frozen=True, slots=True)
class Scenario:
    name: str
    step: Any
    safety_margin: float
    contact_band: float
    uncertainty_label: str


SCENARIOS: Mapping[str, Scenario] = {
    "block_wall": Scenario("block_wall", block_wall_step, 0.0, 0.0, "mass"),
    "stick_slip_wall": Scenario(
        "stick_slip_wall", stick_slip_step, 0.02, 0.01, "friction coefficient"
    ),
}


def build_scenario_filter(
    name: str,
    *,
    uncertainty_range: tuple[float, float] = (0.8, 1.2),
    num_samples: int = 8,
    horizon: int = 30,
    num_candidates: int = 16,
    seed: int = 0,
) -> RolloutCbfSafetyFilter:
    """Return a configured filter for one named scenario."""
    if name not in SCENARIOS:
        raise ValueError(f"unknown scenario {name!r}; choose from {sorted(SCENARIOS)}")
    sc = SCENARIOS[name]
    backup = np.array([-U_LIMIT])
    return RolloutCbfSafetyFilter(
        u_min=np.array([-U_LIMIT]),
        u_max=np.array([U_LIMIT]),
        backup_action=backup,
        rollout_fn=make_stepwise_rollout(
            sc.step, lambda x: np.full((x.shape[0], 1), -U_LIMIT)
        ),
        failure_fn=lambda s: WALL_MM - s[..., 0],
        disturbance_samples=np.linspace(
            uncertainty_range[0], uncertainty_range[1], num_samples, dtype=np.float64
        )[:, None],
        spec=RolloutBarrierSpec(
            horizon=horizon,
            num_candidates=num_candidates,
            safety_margin=sc.safety_margin,
            seed=seed,
        ),
        dt_s=DT_S,
    )


def simulate_closed_loop(
    name: str,
    *,
    x0: tuple[float, float],
    true_uncertainty: float,
    steps: int = 60,
    u_nominal: float = U_LIMIT,
    filtered: bool = True,
    uncertainty_range: tuple[float, float] = (0.8, 1.2),
    seed: int = 0,
) -> dict[str, Any]:
    """Run one closed loop and return trajectories for plotting and receipts."""
    sc = SCENARIOS[name]
    filt = build_scenario_filter(name, uncertainty_range=uncertainty_range, seed=seed)
    truth = np.array([[true_uncertainty]], dtype=np.float64)
    x = np.array([x0], dtype=np.float64)
    pos, vel, ctrl, nom, modified, margin = [], [], [], [], [], []
    for _ in range(steps):
        u_n = np.array([u_nominal], dtype=np.float64)
        if filtered:
            res = filt.filter_action(x[0], u_n)
            u = res.u_safe
            modified.append(bool(res.modified))
            margin.append(float(res.min_barrier))
        else:
            u = u_n
            modified.append(False)
            margin.append(float("nan"))
        pos.append(float(x[0, 0]))
        vel.append(float(x[0, 1]))
        ctrl.append(float(u[0]))
        nom.append(float(u_nominal))
        x = sc.step(x, u[None, :], truth)
    limit = WALL_MM - sc.contact_band
    return {
        "scenario": name,
        "dt_s": DT_S,
        "wall": WALL_MM,
        "limit": limit,
        "position": pos,
        "velocity": vel,
        "u_applied": ctrl,
        "u_nominal": nom,
        "modified": modified,
        "rollout_margin": margin,
        "violated": any(p > limit for p in pos),
        "max_position": max(pos),
    }


__all__ = (
    "SCENARIOS",
    "Scenario",
    "block_wall_step",
    "build_scenario_filter",
    "simulate_closed_loop",
    "stick_slip_step",
)
