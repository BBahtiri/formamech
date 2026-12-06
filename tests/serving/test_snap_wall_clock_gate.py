"""Wall-clock EMA gate & bounded worst-case overhead tests for SNAP (P2-C)."""

from __future__ import annotations

import time

import numpy as np
import pytest

from piginot.fem import ScikitFemBackend
from piginot.serving.snap import (
    OperatorTargetProposer,
    ResidualAffineProposer,
    SnapSolverConfig,
    SnapSolverState,
    snap_solve_2d,
)
from piginot.serving.snap_gate import _conservative_2d_request


def test_snap_wall_clock_config_validation() -> None:
    cfg = SnapSolverConfig()
    doc = cfg.document()
    assert doc["enable_wall_clock_gate"] is True
    assert doc["wall_clock_ema_alpha"] == 0.4
    assert doc["wall_clock_min_efficiency_ratio"] == 0.5
    assert doc["wall_clock_warmup_cycles"] == 1

    with pytest.raises(ValueError, match="wall_clock_ema_alpha"):
        SnapSolverConfig(wall_clock_ema_alpha=0.0)
    with pytest.raises(ValueError, match="wall_clock_ema_alpha"):
        SnapSolverConfig(wall_clock_ema_alpha=1.5)
    with pytest.raises(ValueError, match="wall_clock_min_efficiency_ratio"):
        SnapSolverConfig(wall_clock_min_efficiency_ratio=-0.1)
    with pytest.raises(ValueError, match="wall_clock_warmup_cycles"):
        SnapSolverConfig(wall_clock_warmup_cycles=0)


def test_snap_wall_clock_gate_triggers_cooldown_on_slow_weak_proposer() -> None:
    backend = ScikitFemBackend()
    req = _conservative_2d_request(pull_mm=1.8)
    cold = backend.solve_many((req,))[0]
    assert cold.success and cold.result is not None
    lin = backend.linearize(req)
    u_exact = lin.vector(np.asarray(cold.result.displacement, dtype=np.float64))
    u0 = lin.with_exact_dirichlet(np.zeros(lin.dof_count, dtype=np.float64))

    # A slow proposer that takes 45ms and only nudges 1% toward the solution:
    # accepted by Armijo (descent direction!), so rejection-count cooldown would
    # NEVER fire—only the wall-clock efficiency EMA gate can stop it!
    def _slow_weak_proposer(
        u: np.ndarray, _r: np.ndarray, _lf: float, _it: int
    ) -> np.ndarray:
        time.sleep(0.045)
        return 0.01 * (u_exact - u)

    proposer = ResidualAffineProposer(_slow_weak_proposer, proposer_id="slow-weak-v1")

    u_gated, _, rep_gated = snap_solve_2d(
        lin,
        u0,
        proposer=proposer,
        config=SnapSolverConfig(
            max_cycles=20,
            solver_tolerance=1.0e-10,
            max_consecutive_rejections=10,
            max_neural_proposals=10,
            enable_wall_clock_gate=True,
            wall_clock_warmup_cycles=1,
            wall_clock_min_efficiency_ratio=0.5,
        ),
    )
    assert rep_gated.converged is True
    assert rep_gated.state is SnapSolverState.CONVERGED
    assert rep_gated.wall_clock_cooldown_triggered is True
    assert rep_gated.cooldown_triggered is True
    assert rep_gated.neural_proposals_attempted == 1
    assert rep_gated.neural_efficiency_ema is not None
    assert rep_gated.classical_efficiency_ema is not None
    assert rep_gated.neural_efficiency_ema < 0.5 * rep_gated.classical_efficiency_ema
    assert np.linalg.norm(u_gated - u_exact) < 1.0e-9

    # Compare against ungated run: ungated keeps calling the slow proposer repeatedly
    _, _, rep_ungated = snap_solve_2d(
        lin,
        u0,
        proposer=proposer,
        config=SnapSolverConfig(
            max_cycles=20,
            solver_tolerance=1.0e-10,
            max_consecutive_rejections=10,
            max_neural_proposals=10,
            enable_wall_clock_gate=False,
        ),
    )
    assert rep_ungated.converged is True
    assert rep_ungated.wall_clock_cooldown_triggered is False
    assert rep_ungated.neural_proposals_attempted > rep_gated.neural_proposals_attempted
    assert rep_gated.neural_proposal_seconds < rep_ungated.neural_proposal_seconds


def test_snap_wall_clock_gate_allows_fast_accurate_proposer() -> None:
    backend = ScikitFemBackend()
    req = _conservative_2d_request(pull_mm=1.5)
    cold = backend.solve_many((req,))[0]
    assert cold.success and cold.result is not None
    lin = backend.linearize(req)
    u_exact = lin.vector(np.asarray(cold.result.displacement, dtype=np.float64))
    u0 = lin.with_exact_dirichlet(np.zeros(lin.dof_count, dtype=np.float64))

    proposer = OperatorTargetProposer(target=0.95 * u_exact, proposer_id="fast-good-v1")
    u_sol, _, rep = snap_solve_2d(
        lin,
        u0,
        proposer=proposer,
        config=SnapSolverConfig(
            max_cycles=20,
            solver_tolerance=1.0e-10,
            enable_wall_clock_gate=True,
        ),
    )
    assert rep.converged is True
    assert rep.neural_proposals_accepted >= 1
    assert rep.wall_clock_cooldown_triggered is False
    assert np.linalg.norm(u_sol - u_exact) < 1.0e-9
    doc = rep.document()
    assert doc["wall_clock_cooldown_triggered"] is False
    assert len(rep.report_sha256) == 64


def test_snap_config_validation_and_acceleration_policy_resolution() -> None:
    import pytest

    from piginot.serving.snap import (
        SnapMode,
        SolverAccelerationPolicy,
        resolve_snap_config,
    )

    # Validation guards on SnapSolverConfig
    for bad_kwargs in (
        {"max_neural_backtracks": 0},
        {"max_classical_backtracks": 0},
        {"max_consecutive_rejections": 0},
        {"max_neural_proposals": -1},
        {"neural_frequency": 0},
        {"stop_neural_below_residual": -1.0},
        {"max_residual_growth_factor": 0.5},
        {"admissibility_homotopy_steps": -1},
        {"wall_clock_ema_alpha": 0.0},
        {"wall_clock_min_efficiency_ratio": -0.1},
    ):
        with pytest.raises(ValueError):
            SnapSolverConfig(**bad_kwargs)  # type: ignore[arg-type]

    # SolverAccelerationPolicy & resolve_snap_config branches
    pol_auto = SolverAccelerationPolicy(snap_mode="auto", spectral_repair=True)  # type: ignore[arg-type]
    assert pol_auto.resolve_snap(has_proposer=True) is not None
    assert pol_auto.resolve_snap(has_proposer=False) is None
    assert resolve_snap_config(pol_auto, has_proposer=True) is not None
    assert resolve_snap_config(SnapMode.OFF, has_proposer=True) is None
    assert resolve_snap_config("on", has_proposer=False) is not None
    with pytest.raises(TypeError):
        SolverAccelerationPolicy(snap_config="bad")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        SolverAccelerationPolicy(spectral_repair="yes")  # type: ignore[arg-type]
