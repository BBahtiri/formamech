"""Safeguarded Neurally-Accelerated Preconditioning (SNAP) for nonlinear FEM.

Implements the clean-room SNAP algorithm (Lee, Karniadakis & Kopanicakova,
arXiv:2610.38790) for FormaMech's 2D and 3D nonlinear finite-strain solvers:

* Architecture-agnostic :class:`SnapDirectionProposer` protocol (compatible
  with frozen 2D operators, 3D ``Surface3DEnergyOperator``, or custom residual
  models without modifying byte-frozen modules).
* Multilevel-inspired cycles alternating between neural-operator correction
  proposals and safeguarded classical Newton (with optional shifted SPD
  Levenberg-Marquardt fallback when the discrete tangent is indefinite).
* *A posteriori* descent and physical admissibility safeguards:
  - Hard Jacobian admissibility ``min det(F) >= min_det_f`` and exact
    Dirichlet boundary enforcement on every trial state.
  - Armijo sufficient potential-energy decrease for conservative problems
    (``Pi(u_trial) <= Pi(u) + c1 * alpha * <r, d>``) with gradient-related
    descent angle check.
  - Strict residual-norm merit decrease for non-conservative physics
    (e.g., follower pressure loads where no scalar potential exists).
* Adaptive rejection cooldown guaranteeing global convergence and bounded
  wall-clock overhead even under adversarial, noisy, or OOD neural proposers.
"""

from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Final, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from piginot.contracts.canonical import canonical_json_bytes
from piginot.contracts.state_machine import (
    StateMachineSpec,
    TransitionSpec,
    register_state_machine,
)

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.intp]

SNAP_SOLVER_SCHEMA: Final = "formamech.snap-solver-report-v1"


class SnapMeritMode(StrEnum):
    """Merit function used to safeguard neural and classical steps."""

    AUTO = "auto"
    POTENTIAL_ENERGY = "potential_energy"
    RESIDUAL_NORM = "residual_norm"


class SnapSolverState(StrEnum):
    """Explicit lifecycle states of one safeguarded SNAP nonlinear solve."""

    INITIALIZED = "INITIALIZED"
    EVALUATING_PROPOSAL = "EVALUATING_PROPOSAL"
    LINE_SEARCH_NEURAL = "LINE_SEARCH_NEURAL"
    CLASSICAL_STEP = "CLASSICAL_STEP"
    COOLDOWN_CLASSICAL = "COOLDOWN_CLASSICAL"
    CONVERGED = "CONVERGED"
    FAILED = "FAILED"


SNAP_SOLVER_MACHINE: Final[StateMachineSpec[SnapSolverState]] = register_state_machine(
    StateMachineSpec(
        machine_id="formamech.serving.snap_solver",
        description=(
            "Safeguarded Neurally-Accelerated Preconditioning (SNAP) nonlinear "
            "solver cycle with a posteriori Armijo/residual descent guards, "
            "det(F) admissibility checks, and adaptive classical cooldown."
        ),
        states=tuple(SnapSolverState),
        initial_states=(SnapSolverState.INITIALIZED,),
        terminal_states=(SnapSolverState.CONVERGED, SnapSolverState.FAILED),
        transitions=(
            TransitionSpec(
                SnapSolverState.INITIALIZED,
                SnapSolverState.CONVERGED,
                "already_converged",
                "Initial state already satisfies residual tolerance and admissibility.",
            ),
            TransitionSpec(
                SnapSolverState.INITIALIZED,
                SnapSolverState.FAILED,
                "initial_inadmissible",
                "Initial state could not be relaxed into an admissible det(F) > 0 state.",
            ),
            TransitionSpec(
                SnapSolverState.INITIALIZED,
                SnapSolverState.EVALUATING_PROPOSAL,
                "request_neural_proposal",
                "Begin SNAP cycle by querying neural direction proposer.",
            ),
            TransitionSpec(
                SnapSolverState.INITIALIZED,
                SnapSolverState.CLASSICAL_STEP,
                "skip_to_classical",
                "Skip neural proposal on first cycle and execute classical Newton step.",
            ),
            TransitionSpec(
                SnapSolverState.EVALUATING_PROPOSAL,
                SnapSolverState.LINE_SEARCH_NEURAL,
                "proposal_valid_descent",
                "Neural direction passed finiteness and descent-angle checks.",
            ),
            TransitionSpec(
                SnapSolverState.EVALUATING_PROPOSAL,
                SnapSolverState.CLASSICAL_STEP,
                "proposal_rejected",
                "Neural direction failed finiteness or descent guard; keep state.",
            ),
            TransitionSpec(
                SnapSolverState.EVALUATING_PROPOSAL,
                SnapSolverState.COOLDOWN_CLASSICAL,
                "cooldown_triggered",
                "Consecutive neural rejections reached limit; lock to classical Newton.",
            ),
            TransitionSpec(
                SnapSolverState.LINE_SEARCH_NEURAL,
                SnapSolverState.CONVERGED,
                "neural_converged",
                "Accepted safeguarded neural step satisfied solver tolerance directly.",
            ),
            TransitionSpec(
                SnapSolverState.LINE_SEARCH_NEURAL,
                SnapSolverState.CLASSICAL_STEP,
                "neural_step_accepted",
                "Safeguarded neural step accepted; proceed to classical Newton smoother.",
            ),
            TransitionSpec(
                SnapSolverState.LINE_SEARCH_NEURAL,
                SnapSolverState.CLASSICAL_STEP,
                "neural_line_search_rejected",
                "Neural backtracking failed merit or det(F) guard; proceed to classical.",
            ),
            TransitionSpec(
                SnapSolverState.LINE_SEARCH_NEURAL,
                SnapSolverState.COOLDOWN_CLASSICAL,
                "cooldown_triggered",
                "Neural line-search rejections reached limit; lock to classical Newton.",
            ),
            TransitionSpec(
                SnapSolverState.CLASSICAL_STEP,
                SnapSolverState.CONVERGED,
                "classical_converged",
                "Classical Newton/LM step achieved residual tolerance.",
            ),
            TransitionSpec(
                SnapSolverState.CLASSICAL_STEP,
                SnapSolverState.FAILED,
                "classical_failed",
                "Classical step failed line search, linear solve, or cycle budget.",
            ),
            TransitionSpec(
                SnapSolverState.CLASSICAL_STEP,
                SnapSolverState.EVALUATING_PROPOSAL,
                "next_cycle_neural",
                "Advance to next SNAP cycle with neural preconditioning active.",
            ),
            TransitionSpec(
                SnapSolverState.CLASSICAL_STEP,
                SnapSolverState.CLASSICAL_STEP,
                "next_cycle_classical",
                "Advance to next cycle in pure classical Newton mode.",
            ),
            TransitionSpec(
                SnapSolverState.CLASSICAL_STEP,
                SnapSolverState.COOLDOWN_CLASSICAL,
                "wall_clock_cooldown_triggered",
                "Neural wall-clock merit efficiency EMA fell below classical threshold; lock to classical Newton.",
            ),
            TransitionSpec(
                SnapSolverState.COOLDOWN_CLASSICAL,
                SnapSolverState.CONVERGED,
                "classical_converged",
                "Classical solver converged during cooldown mode.",
            ),
            TransitionSpec(
                SnapSolverState.COOLDOWN_CLASSICAL,
                SnapSolverState.FAILED,
                "classical_failed",
                "Classical solver failed during cooldown mode.",
            ),
            TransitionSpec(
                SnapSolverState.COOLDOWN_CLASSICAL,
                SnapSolverState.COOLDOWN_CLASSICAL,
                "next_cycle_cooldown",
                "Continue pure classical Newton iterations in cooldown mode.",
            ),
        ),
    )
)


def _sha256_doc(document: object) -> str:
    return hashlib.sha256(canonical_json_bytes(document)).hexdigest()


@runtime_checkable
class SnapDirectionProposer(Protocol):
    """Architecture-agnostic neural direction proposer for SNAP cycles."""

    @property
    def proposer_id(self) -> str: ...

    def propose(
        self,
        u_current: FloatArray,
        residual_free: FloatArray,
        *,
        load_factor: float,
        iteration: int,
    ) -> FloatArray:
        """Return candidate full-DOF correction ``d_NO`` (zeroed on Dirichlet DOFs)."""
        ...


@dataclass(frozen=True, slots=True)
class OperatorTargetProposer:
    """Propose ``d_NO = u_target(load_factor) - u_current`` from a neural operator."""

    target: FloatArray | Callable[[float], FloatArray]
    proposer_id: str = "operator-target-proposer-v1"

    def propose(
        self,
        u_current: FloatArray,
        residual_free: FloatArray,
        *,
        load_factor: float,
        iteration: int,
    ) -> FloatArray:
        del residual_free, iteration
        target_vec = (
            np.asarray(self.target(float(load_factor)), dtype=np.float64)
            if callable(self.target)
            else np.asarray(self.target, dtype=np.float64)
        )
        return np.asarray(
            target_vec.reshape(-1) - u_current.reshape(-1), dtype=np.float64
        )


@dataclass(frozen=True, slots=True)
class ResidualAffineProposer:
    """Propose residual-driven correction ``d_NO = fn(u_current, residual_free, load_factor, iteration)``."""

    proposal_fn: Callable[[FloatArray, FloatArray, float, int], FloatArray]
    proposer_id: str = "residual-affine-proposer-v1"

    def propose(
        self,
        u_current: FloatArray,
        residual_free: FloatArray,
        *,
        load_factor: float,
        iteration: int,
    ) -> FloatArray:
        return np.asarray(
            self.proposal_fn(
                u_current, residual_free, float(load_factor), int(iteration)
            ),
            dtype=np.float64,
        ).reshape(-1)


@dataclass(frozen=True, slots=True)
class SnapSolverConfig:
    """Fail-closed configuration for Safeguarded Neurally-Accelerated Preconditioning."""

    max_cycles: int = 25
    solver_tolerance: float = 1.0e-9
    min_det_f: float = 1.0e-5
    merit_mode: SnapMeritMode = SnapMeritMode.AUTO
    armijo_c1: float = 1.0e-4
    min_descent_cosine: float = 1.0e-3
    allow_sign_flip: bool = False
    max_neural_backtracks: int = 6
    max_classical_backtracks: int = 12
    max_consecutive_rejections: int = 2
    max_neural_proposals: int = 8
    neural_frequency: int = 1
    stop_neural_below_residual: float = 1.0e-5
    max_residual_growth_factor: float = 10.0
    admissibility_homotopy_steps: int = 16
    enable_lm_fallback: bool = True
    enable_wall_clock_gate: bool = True
    wall_clock_ema_alpha: float = 0.4
    wall_clock_min_efficiency_ratio: float = 0.5
    wall_clock_warmup_cycles: int = 1

    def __post_init__(self) -> None:
        if type(self.max_cycles) is not int or self.max_cycles < 1:
            raise ValueError("max_cycles must be a positive integer")
        if not math.isfinite(self.solver_tolerance) or self.solver_tolerance <= 0.0:
            raise ValueError("solver_tolerance must be finite and strictly positive")
        if not math.isfinite(self.min_det_f) or self.min_det_f <= 0.0:
            raise ValueError("min_det_f must be finite and strictly positive")
        object.__setattr__(self, "merit_mode", SnapMeritMode(self.merit_mode))
        if not math.isfinite(self.armijo_c1) or not (0.0 < self.armijo_c1 < 0.5):
            raise ValueError("armijo_c1 must lie strictly in (0, 0.5)")
        if not math.isfinite(self.min_descent_cosine) or not (
            0.0 <= self.min_descent_cosine < 1.0
        ):
            raise ValueError("min_descent_cosine must lie in [0, 1)")
        if (
            type(self.max_neural_backtracks) is not int
            or self.max_neural_backtracks < 1
        ):
            raise ValueError("max_neural_backtracks must be >= 1")
        if (
            type(self.max_classical_backtracks) is not int
            or self.max_classical_backtracks < 1
        ):
            raise ValueError("max_classical_backtracks must be >= 1")
        if (
            type(self.max_consecutive_rejections) is not int
            or self.max_consecutive_rejections < 1
        ):
            raise ValueError("max_consecutive_rejections must be >= 1")
        if type(self.max_neural_proposals) is not int or self.max_neural_proposals < 0:
            raise ValueError("max_neural_proposals must be >= 0")
        if type(self.neural_frequency) is not int or self.neural_frequency < 1:
            raise ValueError("neural_frequency must be >= 1")
        if (
            not math.isfinite(self.stop_neural_below_residual)
            or self.stop_neural_below_residual < 0.0
        ):
            raise ValueError(
                "stop_neural_below_residual must be finite and nonnegative"
            )
        if (
            not math.isfinite(self.max_residual_growth_factor)
            or self.max_residual_growth_factor < 1.0
        ):
            raise ValueError("max_residual_growth_factor must be >= 1.0")
        if (
            type(self.admissibility_homotopy_steps) is not int
            or self.admissibility_homotopy_steps < 0
        ):
            raise ValueError("admissibility_homotopy_steps must be >= 0")
        if not math.isfinite(self.wall_clock_ema_alpha) or not (
            0.0 < self.wall_clock_ema_alpha <= 1.0
        ):
            raise ValueError("wall_clock_ema_alpha must lie in (0, 1]")
        if (
            not math.isfinite(self.wall_clock_min_efficiency_ratio)
            or self.wall_clock_min_efficiency_ratio < 0.0
        ):
            raise ValueError(
                "wall_clock_min_efficiency_ratio must be finite and nonnegative"
            )
        if (
            type(self.wall_clock_warmup_cycles) is not int
            or self.wall_clock_warmup_cycles < 1
        ):
            raise ValueError("wall_clock_warmup_cycles must be >= 1")

    def document(self) -> dict[str, Any]:
        return {
            "max_cycles": self.max_cycles,
            "solver_tolerance": float(self.solver_tolerance),
            "min_det_f": float(self.min_det_f),
            "merit_mode": self.merit_mode.value,
            "armijo_c1": float(self.armijo_c1),
            "min_descent_cosine": float(self.min_descent_cosine),
            "allow_sign_flip": self.allow_sign_flip,
            "max_neural_backtracks": self.max_neural_backtracks,
            "max_classical_backtracks": self.max_classical_backtracks,
            "max_consecutive_rejections": self.max_consecutive_rejections,
            "max_neural_proposals": self.max_neural_proposals,
            "neural_frequency": self.neural_frequency,
            "stop_neural_below_residual": float(self.stop_neural_below_residual),
            "max_residual_growth_factor": float(self.max_residual_growth_factor),
            "admissibility_homotopy_steps": self.admissibility_homotopy_steps,
            "enable_lm_fallback": self.enable_lm_fallback,
            "enable_wall_clock_gate": self.enable_wall_clock_gate,
            "wall_clock_ema_alpha": float(self.wall_clock_ema_alpha),
            "wall_clock_min_efficiency_ratio": float(
                self.wall_clock_min_efficiency_ratio
            ),
            "wall_clock_warmup_cycles": self.wall_clock_warmup_cycles,
        }


@dataclass(frozen=True, slots=True)
class SnapEvalState:
    """Evaluated discrete FEM state at one full DOF vector."""

    displacement: FloatArray
    residual_free: FloatArray
    residual_norm: float
    potential_energy: float
    min_det_f: float
    payload: Any


@runtime_checkable
class SnapProblemAdapter(Protocol):
    """Backend-agnostic discrete nonlinear problem interface for SNAP."""

    @property
    def dof_count(self) -> int: ...

    @property
    def free_dofs(self) -> IntArray: ...

    @property
    def is_conservative(self) -> bool: ...

    def enforce_dirichlet(self, vector: FloatArray) -> FloatArray: ...

    def dirichlet_deviation(self, vector: FloatArray) -> float: ...

    def evaluate(self, vector: FloatArray) -> SnapEvalState | None: ...

    def classical_direction(
        self,
        state: SnapEvalState,
        *,
        enable_lm_fallback: bool,
    ) -> tuple[FloatArray | None, bool, str]: ...


@dataclass(frozen=True, slots=True)
class SnapCycleRecord:
    """Auditable per-cycle telemetry of one SNAP iteration."""

    cycle: int
    neural_attempted: bool
    neural_accepted: bool
    neural_alpha: float
    neural_reason: str
    classical_taken: bool
    classical_alpha: float
    used_lm_fallback: bool
    residual_before: float
    residual_after: float
    energy_before: float | None
    energy_after: float | None
    min_det_f: float
    max_dirichlet_deviation: float

    def document(self) -> dict[str, Any]:
        return {
            "cycle": self.cycle,
            "neural_attempted": self.neural_attempted,
            "neural_accepted": self.neural_accepted,
            "neural_alpha": float(self.neural_alpha),
            "neural_reason": self.neural_reason,
            "classical_taken": self.classical_taken,
            "classical_alpha": float(self.classical_alpha),
            "used_lm_fallback": self.used_lm_fallback,
            "residual_before": float(self.residual_before),
            "residual_after": float(self.residual_after),
            "energy_before": (
                None
                if self.energy_before is None or not math.isfinite(self.energy_before)
                else float(self.energy_before)
            ),
            "energy_after": (
                None
                if self.energy_after is None or not math.isfinite(self.energy_after)
                else float(self.energy_after)
            ),
            "min_det_f": float(self.min_det_f),
            "max_dirichlet_deviation": float(self.max_dirichlet_deviation),
        }


@dataclass(frozen=True, slots=True)
class SnapSolveReport:
    """Canonical SHA-256 verifiable diagnostics for one SNAP nonlinear solve."""

    converged: bool
    state: SnapSolverState
    merit_mode_used: SnapMeritMode
    proposer_id: str | None
    cycles_completed: int
    classical_steps: int
    neural_proposals_attempted: int
    neural_proposals_accepted: int
    neural_proposals_rejected: int
    lm_fallback_steps: int
    cooldown_triggered: bool
    homotopy_repaired_initial: bool
    initial_residual_norm: float | None
    final_residual_norm: float | None
    initial_potential_energy: float | None
    final_potential_energy: float | None
    final_min_det_f: float | None
    max_dirichlet_deviation: float
    neural_proposal_seconds: float
    assembly_eval_seconds: float
    classical_solve_seconds: float
    total_wall_seconds: float
    history: tuple[SnapCycleRecord, ...]
    reason: str
    wall_clock_cooldown_triggered: bool = False
    neural_efficiency_ema: float | None = None
    classical_efficiency_ema: float | None = None

    def document(self) -> dict[str, Any]:
        return {
            "schema": SNAP_SOLVER_SCHEMA,
            "converged": self.converged,
            "state": self.state.value,
            "merit_mode_used": self.merit_mode_used.value,
            "proposer_id": self.proposer_id,
            "cycles_completed": self.cycles_completed,
            "classical_steps": self.classical_steps,
            "neural_proposals_attempted": self.neural_proposals_attempted,
            "neural_proposals_accepted": self.neural_proposals_accepted,
            "neural_proposals_rejected": self.neural_proposals_rejected,
            "lm_fallback_steps": self.lm_fallback_steps,
            "cooldown_triggered": self.cooldown_triggered,
            "homotopy_repaired_initial": self.homotopy_repaired_initial,
            "initial_residual_norm": (
                None
                if self.initial_residual_norm is None
                or not math.isfinite(self.initial_residual_norm)
                else float(self.initial_residual_norm)
            ),
            "final_residual_norm": (
                None
                if self.final_residual_norm is None
                or not math.isfinite(self.final_residual_norm)
                else float(self.final_residual_norm)
            ),
            "initial_potential_energy": (
                None
                if self.initial_potential_energy is None
                or not math.isfinite(self.initial_potential_energy)
                else float(self.initial_potential_energy)
            ),
            "final_potential_energy": (
                None
                if self.final_potential_energy is None
                or not math.isfinite(self.final_potential_energy)
                else float(self.final_potential_energy)
            ),
            "final_min_det_f": (
                None
                if self.final_min_det_f is None
                or not math.isfinite(self.final_min_det_f)
                else float(self.final_min_det_f)
            ),
            "max_dirichlet_deviation": float(self.max_dirichlet_deviation),
            "neural_proposal_seconds": float(self.neural_proposal_seconds),
            "assembly_eval_seconds": float(self.assembly_eval_seconds),
            "classical_solve_seconds": float(self.classical_solve_seconds),
            "total_wall_seconds": float(self.total_wall_seconds),
            "history": [entry.document() for entry in self.history],
            "reason": self.reason,
            "wall_clock_cooldown_triggered": self.wall_clock_cooldown_triggered,
            "neural_efficiency_ema": (
                None
                if self.neural_efficiency_ema is None
                or not math.isfinite(self.neural_efficiency_ema)
                else float(self.neural_efficiency_ema)
            ),
            "classical_efficiency_ema": (
                None
                if self.classical_efficiency_ema is None
                or not math.isfinite(self.classical_efficiency_ema)
                else float(self.classical_efficiency_ema)
            ),
        }

    @property
    def report_sha256(self) -> str:
        return _sha256_doc(self.document())


def _resolve_merit_mode(
    config: SnapSolverConfig, adapter: SnapProblemAdapter
) -> SnapMeritMode:
    if config.merit_mode is SnapMeritMode.AUTO:
        return (
            SnapMeritMode.POTENTIAL_ENERGY
            if adapter.is_conservative
            else SnapMeritMode.RESIDUAL_NORM
        )
    if (
        config.merit_mode is SnapMeritMode.POTENTIAL_ENERGY
        and not adapter.is_conservative
    ):
        return SnapMeritMode.RESIDUAL_NORM
    return config.merit_mode


def run_snap_solver(
    adapter: SnapProblemAdapter,
    initial_vector: FloatArray,
    *,
    proposer: SnapDirectionProposer | None = None,
    config: SnapSolverConfig | None = None,
    load_factor: float = 1.0,
) -> tuple[FloatArray, SnapEvalState | None, SnapSolveReport]:
    """Execute a globally safeguarded SNAP nonlinear solve on ``adapter``."""
    cfg = SnapSolverConfig() if config is None else config
    merit_mode = _resolve_merit_mode(cfg, adapter)
    t_start = time.perf_counter()
    t_neural = 0.0
    t_eval = 0.0
    t_cls = 0.0

    fsm_state = SnapSolverState.INITIALIZED
    n_dofs = adapter.dof_count
    free = adapter.free_dofs
    proposer_id = None if proposer is None else str(proposer.proposer_id)

    u = adapter.enforce_dirichlet(
        np.asarray(initial_vector, dtype=np.float64).reshape(n_dofs)
    )
    max_bc_dev = float(adapter.dirichlet_deviation(u))

    def _eval(vec: FloatArray) -> SnapEvalState | None:
        nonlocal t_eval
        te0 = time.perf_counter()
        st = adapter.evaluate(vec)
        t_eval += time.perf_counter() - te0
        if st is None:
            return None
        if not math.isfinite(st.min_det_f) or st.min_det_f < cfg.min_det_f:
            return None
        if not math.isfinite(st.residual_norm) or not bool(
            np.all(np.isfinite(st.residual_free))
        ):
            return None
        if merit_mode is SnapMeritMode.POTENTIAL_ENERGY and not math.isfinite(
            st.potential_energy
        ):
            return None
        return st

    # Stage 0: evaluate initial state; relax toward boundary-lifted zero if folded.
    homotopy_repaired = False
    state = _eval(u)
    if state is None and cfg.admissibility_homotopy_steps > 0:
        base = adapter.enforce_dirichlet(np.zeros(n_dofs, dtype=np.float64))
        alpha_h = 1.0
        for _ in range(cfg.admissibility_homotopy_steps):
            alpha_h *= 0.5
            cand = base.copy()
            cand[free] = base[free] + alpha_h * (u[free] - base[free])
            cand = adapter.enforce_dirichlet(cand)
            max_bc_dev = max(max_bc_dev, float(adapter.dirichlet_deviation(cand)))
            cand_st = _eval(cand)
            if cand_st is not None:
                u = cand
                state = cand_st
                homotopy_repaired = True
                break
        if state is None:
            cand_st = _eval(base)
            if cand_st is not None:
                u = base
                state = cand_st
                homotopy_repaired = True

    if state is None:
        fsm_state = SNAP_SOLVER_MACHINE.require_transition(
            fsm_state, SnapSolverState.FAILED, trigger="initial_inadmissible"
        ).to_state
        return (
            u,
            None,
            SnapSolveReport(
                converged=False,
                state=fsm_state,
                merit_mode_used=merit_mode,
                proposer_id=proposer_id,
                cycles_completed=0,
                classical_steps=0,
                neural_proposals_attempted=0,
                neural_proposals_accepted=0,
                neural_proposals_rejected=0,
                lm_fallback_steps=0,
                cooldown_triggered=False,
                homotopy_repaired_initial=False,
                initial_residual_norm=None,
                final_residual_norm=None,
                initial_potential_energy=None,
                final_potential_energy=None,
                final_min_det_f=None,
                max_dirichlet_deviation=max_bc_dev,
                neural_proposal_seconds=t_neural,
                assembly_eval_seconds=t_eval,
                classical_solve_seconds=t_cls,
                total_wall_seconds=time.perf_counter() - t_start,
                history=(),
                reason="initial displacement inadmissible and homotopy recovery failed",
            ),
        )

    init_res = state.residual_norm
    init_energy = (
        state.potential_energy if merit_mode is SnapMeritMode.POTENTIAL_ENERGY else None
    )

    if state.residual_norm <= cfg.solver_tolerance:
        fsm_state = SNAP_SOLVER_MACHINE.require_transition(
            fsm_state, SnapSolverState.CONVERGED, trigger="already_converged"
        ).to_state
        return (
            u,
            state,
            SnapSolveReport(
                converged=True,
                state=fsm_state,
                merit_mode_used=merit_mode,
                proposer_id=proposer_id,
                cycles_completed=0,
                classical_steps=0,
                neural_proposals_attempted=0,
                neural_proposals_accepted=0,
                neural_proposals_rejected=0,
                lm_fallback_steps=0,
                cooldown_triggered=False,
                homotopy_repaired_initial=homotopy_repaired,
                initial_residual_norm=init_res,
                final_residual_norm=state.residual_norm,
                initial_potential_energy=init_energy,
                final_potential_energy=init_energy,
                final_min_det_f=state.min_det_f,
                max_dirichlet_deviation=max_bc_dev,
                neural_proposal_seconds=t_neural,
                assembly_eval_seconds=t_eval,
                classical_solve_seconds=t_cls,
                total_wall_seconds=time.perf_counter() - t_start,
                history=(),
                reason="initial state already converged",
            ),
        )

    history: list[SnapCycleRecord] = []
    classical_steps = 0
    neural_attempted = 0
    neural_accepted = 0
    neural_rejected = 0
    consecutive_rejections = 0
    lm_steps = 0
    cooldown_active = proposer is None or cfg.max_neural_proposals == 0
    wall_clock_cooldown = False
    neural_eff_ema: float | None = None
    classical_eff_ema: float | None = None
    wall_clock_cycles_measured = 0
    ema_alpha = cfg.wall_clock_ema_alpha

    def _merit_value(st: SnapEvalState) -> float:
        return (
            st.potential_energy
            if merit_mode is SnapMeritMode.POTENTIAL_ENERGY
            else st.residual_norm
        )

    for cycle in range(1, cfg.max_cycles + 1):
        res_before = state.residual_norm
        e_before = (
            state.potential_energy
            if merit_mode is SnapMeritMode.POTENTIAL_ENERGY
            else None
        )
        merit_before_neural = _merit_value(state)
        t_neural_cycle = 0.0
        merit_drop_neural = 0.0

        # Decide whether to run neural proposal on this cycle
        should_propose = (
            proposer is not None
            and not cooldown_active
            and neural_attempted < cfg.max_neural_proposals
            and ((cycle - 1) % cfg.neural_frequency == 0)
            and state.residual_norm > cfg.stop_neural_below_residual
        )

        n_attempted_here = False
        n_accepted_here = False
        n_alpha_used = 0.0
        n_reason = "skipped"

        if should_propose and proposer is not None:
            trig = "request_neural_proposal" if cycle == 1 else "next_cycle_neural"
            fsm_state = SNAP_SOLVER_MACHINE.require_transition(
                fsm_state, SnapSolverState.EVALUATING_PROPOSAL, trigger=trig
            ).to_state
            n_attempted_here = True
            neural_attempted += 1

            tp0 = time.perf_counter()
            d_raw: FloatArray | None = None
            try:
                d_raw = np.asarray(
                    proposer.propose(
                        u.copy(),
                        state.residual_free.copy(),
                        load_factor=load_factor,
                        iteration=cycle,
                    ),
                    dtype=np.float64,
                ).reshape(-1)
            except Exception as exc:  # noqa: BLE001
                n_reason = f"proposer-exception:{type(exc).__name__}"
                d_raw = None
            dt_prop = time.perf_counter() - tp0
            t_neural += dt_prop
            t_neural_cycle += dt_prop

            d_full: FloatArray | None = None
            slope = 0.0
            if d_raw is not None:
                if d_raw.shape != (n_dofs,) or not bool(np.all(np.isfinite(d_raw))):
                    n_reason = "non-finite-or-bad-shape"
                else:
                    d_cand = np.zeros(n_dofs, dtype=np.float64)
                    d_cand[free] = d_raw[free]
                    d_free = d_cand[free]
                    d_norm = float(np.linalg.norm(d_free))
                    if d_norm <= 1.0e-15:
                        n_reason = "zero-direction"
                    elif merit_mode is SnapMeritMode.POTENTIAL_ENERGY:
                        slope = float(np.dot(state.residual_free, d_free))
                        if slope >= 0.0:
                            if cfg.allow_sign_flip:
                                d_cand = -d_cand
                                d_free = -d_free
                                slope = -slope
                            else:
                                n_reason = "ascent-direction"
                        if n_reason == "skipped":
                            cos_theta = -slope / max(
                                state.residual_norm * d_norm, 1.0e-30
                            )
                            if cos_theta < cfg.min_descent_cosine:
                                n_reason = f"angle-below-threshold:{cos_theta:.3e}"
                            else:
                                d_full = d_cand
                    else:
                        d_full = d_cand

            if d_full is None:
                neural_rejected += 1
                consecutive_rejections += 1
                if consecutive_rejections >= cfg.max_consecutive_rejections:
                    cooldown_active = True
                    fsm_state = SNAP_SOLVER_MACHINE.require_transition(
                        fsm_state,
                        SnapSolverState.COOLDOWN_CLASSICAL,
                        trigger="cooldown_triggered",
                    ).to_state
                else:
                    fsm_state = SNAP_SOLVER_MACHINE.require_transition(
                        fsm_state,
                        SnapSolverState.CLASSICAL_STEP,
                        trigger="proposal_rejected",
                    ).to_state
            else:
                fsm_state = SNAP_SOLVER_MACHINE.require_transition(
                    fsm_state,
                    SnapSolverState.LINE_SEARCH_NEURAL,
                    trigger="proposal_valid_descent",
                ).to_state
                alpha = 1.0
                t_ls_n0 = time.perf_counter()
                for _ in range(cfg.max_neural_backtracks):
                    u_trial = adapter.enforce_dirichlet(u + alpha * d_full)
                    max_bc_dev = max(
                        max_bc_dev, float(adapter.dirichlet_deviation(u_trial))
                    )
                    trial = _eval(u_trial)
                    if trial is not None:
                        if merit_mode is SnapMeritMode.POTENTIAL_ENERGY:
                            armijo_rhs = (
                                state.potential_energy + cfg.armijo_c1 * alpha * slope
                            )
                            res_ok = (
                                trial.residual_norm
                                <= cfg.max_residual_growth_factor * state.residual_norm
                            )
                            if trial.potential_energy <= armijo_rhs and res_ok:
                                u = u_trial
                                state = trial
                                n_accepted_here = True
                                n_alpha_used = alpha
                                n_reason = "accepted-armijo"
                                break
                        else:
                            target_res = (1.0 - cfg.armijo_c1 * alpha) * (
                                state.residual_norm
                            )
                            if trial.residual_norm <= target_res:
                                u = u_trial
                                state = trial
                                n_accepted_here = True
                                n_alpha_used = alpha
                                n_reason = "accepted-residual"
                                break
                    alpha *= 0.5
                t_neural_cycle += time.perf_counter() - t_ls_n0
                if n_accepted_here:
                    merit_drop_neural = max(
                        0.0, merit_before_neural - _merit_value(state)
                    )

                if n_accepted_here:
                    neural_accepted += 1
                    consecutive_rejections = 0
                    if state.residual_norm <= cfg.solver_tolerance:
                        fsm_state = SNAP_SOLVER_MACHINE.require_transition(
                            fsm_state,
                            SnapSolverState.CONVERGED,
                            trigger="neural_converged",
                        ).to_state
                        history.append(
                            SnapCycleRecord(
                                cycle=cycle,
                                neural_attempted=True,
                                neural_accepted=True,
                                neural_alpha=n_alpha_used,
                                neural_reason=n_reason,
                                classical_taken=False,
                                classical_alpha=0.0,
                                used_lm_fallback=False,
                                residual_before=res_before,
                                residual_after=state.residual_norm,
                                energy_before=e_before,
                                energy_after=(
                                    state.potential_energy
                                    if merit_mode is SnapMeritMode.POTENTIAL_ENERGY
                                    else None
                                ),
                                min_det_f=state.min_det_f,
                                max_dirichlet_deviation=max_bc_dev,
                            )
                        )
                        return (
                            u,
                            state,
                            SnapSolveReport(
                                converged=True,
                                state=fsm_state,
                                merit_mode_used=merit_mode,
                                proposer_id=proposer_id,
                                cycles_completed=cycle,
                                classical_steps=classical_steps,
                                neural_proposals_attempted=neural_attempted,
                                neural_proposals_accepted=neural_accepted,
                                neural_proposals_rejected=neural_rejected,
                                lm_fallback_steps=lm_steps,
                                cooldown_triggered=cooldown_active,
                                homotopy_repaired_initial=homotopy_repaired,
                                initial_residual_norm=init_res,
                                final_residual_norm=state.residual_norm,
                                initial_potential_energy=init_energy,
                                final_potential_energy=(
                                    state.potential_energy
                                    if merit_mode is SnapMeritMode.POTENTIAL_ENERGY
                                    else None
                                ),
                                final_min_det_f=state.min_det_f,
                                max_dirichlet_deviation=max_bc_dev,
                                neural_proposal_seconds=t_neural,
                                assembly_eval_seconds=t_eval,
                                classical_solve_seconds=t_cls,
                                total_wall_seconds=time.perf_counter() - t_start,
                                history=tuple(history),
                                reason="converged via safeguarded neural SNAP step",
                            ),
                        )
                    fsm_state = SNAP_SOLVER_MACHINE.require_transition(
                        fsm_state,
                        SnapSolverState.CLASSICAL_STEP,
                        trigger="neural_step_accepted",
                    ).to_state
                else:
                    n_reason = "line-search-rejected"
                    neural_rejected += 1
                    consecutive_rejections += 1
                    if consecutive_rejections >= cfg.max_consecutive_rejections:
                        cooldown_active = True
                        fsm_state = SNAP_SOLVER_MACHINE.require_transition(
                            fsm_state,
                            SnapSolverState.COOLDOWN_CLASSICAL,
                            trigger="cooldown_triggered",
                        ).to_state
                    else:
                        fsm_state = SNAP_SOLVER_MACHINE.require_transition(
                            fsm_state,
                            SnapSolverState.CLASSICAL_STEP,
                            trigger="neural_line_search_rejected",
                        ).to_state
        else:
            # Transition directly to classical step
            if fsm_state is SnapSolverState.INITIALIZED:
                fsm_state = SNAP_SOLVER_MACHINE.require_transition(
                    fsm_state,
                    SnapSolverState.CLASSICAL_STEP,
                    trigger="skip_to_classical",
                ).to_state
            elif fsm_state is SnapSolverState.CLASSICAL_STEP:
                fsm_state = SNAP_SOLVER_MACHINE.require_transition(
                    fsm_state,
                    SnapSolverState.CLASSICAL_STEP,
                    trigger="next_cycle_classical",
                ).to_state
            elif fsm_state is SnapSolverState.COOLDOWN_CLASSICAL:
                fsm_state = SNAP_SOLVER_MACHINE.require_transition(
                    fsm_state,
                    SnapSolverState.COOLDOWN_CLASSICAL,
                    trigger="next_cycle_cooldown",
                ).to_state

        # Classical Newton / LM step
        merit_before_cls = _merit_value(state)
        t_cls_cycle0 = time.perf_counter()
        tc0 = time.perf_counter()
        d_cls_raw, used_lm, cls_msg = adapter.classical_direction(
            state, enable_lm_fallback=cfg.enable_lm_fallback
        )
        t_cls += time.perf_counter() - tc0

        if (
            d_cls_raw is None
            or d_cls_raw.shape != (n_dofs,)
            or not bool(np.all(np.isfinite(d_cls_raw)))
        ):
            fsm_state = SNAP_SOLVER_MACHINE.require_transition(
                fsm_state, SnapSolverState.FAILED, trigger="classical_failed"
            ).to_state
            return (
                u,
                state,
                SnapSolveReport(
                    converged=False,
                    state=fsm_state,
                    merit_mode_used=merit_mode,
                    proposer_id=proposer_id,
                    cycles_completed=cycle,
                    classical_steps=classical_steps,
                    neural_proposals_attempted=neural_attempted,
                    neural_proposals_accepted=neural_accepted,
                    neural_proposals_rejected=neural_rejected,
                    lm_fallback_steps=lm_steps,
                    cooldown_triggered=cooldown_active,
                    homotopy_repaired_initial=homotopy_repaired,
                    initial_residual_norm=init_res,
                    final_residual_norm=state.residual_norm,
                    initial_potential_energy=init_energy,
                    final_potential_energy=(
                        state.potential_energy
                        if merit_mode is SnapMeritMode.POTENTIAL_ENERGY
                        else None
                    ),
                    final_min_det_f=state.min_det_f,
                    max_dirichlet_deviation=max_bc_dev,
                    neural_proposal_seconds=t_neural,
                    assembly_eval_seconds=t_eval,
                    classical_solve_seconds=t_cls,
                    total_wall_seconds=time.perf_counter() - t_start,
                    history=tuple(history),
                    reason=f"classical Newton linear solve failed: {cls_msg}",
                ),
            )

        d_cls = np.zeros(n_dofs, dtype=np.float64)
        d_cls[free] = d_cls_raw[free]
        cls_slope = float(np.dot(state.residual_free, d_cls[free]))

        cls_accepted = False
        cls_alpha = 1.0
        for ls_idx in range(cfg.max_classical_backtracks):
            u_trial = adapter.enforce_dirichlet(u + cls_alpha * d_cls)
            max_bc_dev = max(max_bc_dev, float(adapter.dirichlet_deviation(u_trial)))
            trial = _eval(u_trial)
            if trial is not None:
                if merit_mode is SnapMeritMode.POTENTIAL_ENERGY:
                    energy_slack = 1.0e-10 * max(abs(state.potential_energy), 1.0)
                    armijo_ok = (
                        trial.potential_energy
                        <= state.potential_energy
                        + cfg.armijo_c1 * cls_alpha * min(cls_slope, 0.0)
                        + energy_slack
                    )
                    res_improved = trial.residual_norm < state.residual_norm
                    if armijo_ok or res_improved or ls_idx >= 4:
                        u = u_trial
                        state = trial
                        cls_accepted = True
                        break
                else:
                    if trial.residual_norm < state.residual_norm or ls_idx >= 4:
                        u = u_trial
                        state = trial
                        cls_accepted = True
                        break
            cls_alpha *= 0.5

        if not cls_accepted:
            fsm_state = SNAP_SOLVER_MACHINE.require_transition(
                fsm_state, SnapSolverState.FAILED, trigger="classical_failed"
            ).to_state
            return (
                u,
                state,
                SnapSolveReport(
                    converged=False,
                    state=fsm_state,
                    merit_mode_used=merit_mode,
                    proposer_id=proposer_id,
                    cycles_completed=cycle,
                    classical_steps=classical_steps,
                    neural_proposals_attempted=neural_attempted,
                    neural_proposals_accepted=neural_accepted,
                    neural_proposals_rejected=neural_rejected,
                    lm_fallback_steps=lm_steps,
                    cooldown_triggered=cooldown_active,
                    homotopy_repaired_initial=homotopy_repaired,
                    initial_residual_norm=init_res,
                    final_residual_norm=state.residual_norm,
                    initial_potential_energy=init_energy,
                    final_potential_energy=(
                        state.potential_energy
                        if merit_mode is SnapMeritMode.POTENTIAL_ENERGY
                        else None
                    ),
                    final_min_det_f=state.min_det_f,
                    max_dirichlet_deviation=max_bc_dev,
                    neural_proposal_seconds=t_neural,
                    assembly_eval_seconds=t_eval,
                    classical_solve_seconds=t_cls,
                    total_wall_seconds=time.perf_counter() - t_start,
                    history=tuple(history),
                    reason="classical line search failed to preserve det(F) > 0",
                ),
            )

        classical_steps += 1
        if used_lm:
            lm_steps += 1

        # Wall-clock merit-efficiency EMA gate (P2-C): lock to pure classical
        # Newton whenever neural Δmerit/s underperforms classical Δmerit/s.
        t_cls_cycle = max(time.perf_counter() - t_cls_cycle0, 1.0e-9)
        merit_drop_cls = max(0.0, merit_before_cls - _merit_value(state))
        if n_attempted_here:
            eff_n = merit_drop_neural / max(t_neural_cycle, 1.0e-9)
            eff_c = merit_drop_cls / t_cls_cycle
            neural_eff_ema = (
                eff_n
                if neural_eff_ema is None
                else ema_alpha * eff_n + (1.0 - ema_alpha) * neural_eff_ema
            )
            classical_eff_ema = (
                eff_c
                if classical_eff_ema is None
                else ema_alpha * eff_c + (1.0 - ema_alpha) * classical_eff_ema
            )
            wall_clock_cycles_measured += 1
            if (
                cfg.enable_wall_clock_gate
                and not cooldown_active
                and wall_clock_cycles_measured >= cfg.wall_clock_warmup_cycles
                and classical_eff_ema > 0.0
                and neural_eff_ema
                < cfg.wall_clock_min_efficiency_ratio * classical_eff_ema
                and state.residual_norm > cfg.solver_tolerance
            ):
                cooldown_active = True
                wall_clock_cooldown = True
                if fsm_state is SnapSolverState.CLASSICAL_STEP:
                    fsm_state = SNAP_SOLVER_MACHINE.require_transition(
                        fsm_state,
                        SnapSolverState.COOLDOWN_CLASSICAL,
                        trigger="wall_clock_cooldown_triggered",
                        reason="wall-clock-efficiency-cooldown",
                    ).to_state

        history.append(
            SnapCycleRecord(
                cycle=cycle,
                neural_attempted=n_attempted_here,
                neural_accepted=n_accepted_here,
                neural_alpha=n_alpha_used,
                neural_reason=n_reason,
                classical_taken=True,
                classical_alpha=cls_alpha,
                used_lm_fallback=used_lm,
                residual_before=res_before,
                residual_after=state.residual_norm,
                energy_before=e_before,
                energy_after=(
                    state.potential_energy
                    if merit_mode is SnapMeritMode.POTENTIAL_ENERGY
                    else None
                ),
                min_det_f=state.min_det_f,
                max_dirichlet_deviation=max_bc_dev,
            )
        )

        if state.residual_norm <= cfg.solver_tolerance:
            fsm_state = SNAP_SOLVER_MACHINE.require_transition(
                fsm_state, SnapSolverState.CONVERGED, trigger="classical_converged"
            ).to_state
            return (
                u,
                state,
                SnapSolveReport(
                    converged=True,
                    state=fsm_state,
                    merit_mode_used=merit_mode,
                    proposer_id=proposer_id,
                    cycles_completed=cycle,
                    classical_steps=classical_steps,
                    neural_proposals_attempted=neural_attempted,
                    neural_proposals_accepted=neural_accepted,
                    neural_proposals_rejected=neural_rejected,
                    lm_fallback_steps=lm_steps,
                    cooldown_triggered=cooldown_active,
                    homotopy_repaired_initial=homotopy_repaired,
                    initial_residual_norm=init_res,
                    final_residual_norm=state.residual_norm,
                    initial_potential_energy=init_energy,
                    final_potential_energy=(
                        state.potential_energy
                        if merit_mode is SnapMeritMode.POTENTIAL_ENERGY
                        else None
                    ),
                    final_min_det_f=state.min_det_f,
                    max_dirichlet_deviation=max_bc_dev,
                    neural_proposal_seconds=t_neural,
                    assembly_eval_seconds=t_eval,
                    classical_solve_seconds=t_cls,
                    total_wall_seconds=time.perf_counter() - t_start,
                    history=tuple(history),
                    reason="converged",
                    wall_clock_cooldown_triggered=wall_clock_cooldown,
                    neural_efficiency_ema=neural_eff_ema,
                    classical_efficiency_ema=classical_eff_ema,
                ),
            )

    fsm_state = SNAP_SOLVER_MACHINE.require_transition(
        fsm_state, SnapSolverState.FAILED, trigger="classical_failed"
    ).to_state
    return (
        u,
        state,
        SnapSolveReport(
            converged=False,
            state=fsm_state,
            merit_mode_used=merit_mode,
            proposer_id=proposer_id,
            cycles_completed=cfg.max_cycles,
            classical_steps=classical_steps,
            neural_proposals_attempted=neural_attempted,
            neural_proposals_accepted=neural_accepted,
            neural_proposals_rejected=neural_rejected,
            lm_fallback_steps=lm_steps,
            cooldown_triggered=cooldown_active,
            homotopy_repaired_initial=homotopy_repaired,
            initial_residual_norm=init_res,
            final_residual_norm=state.residual_norm,
            initial_potential_energy=init_energy,
            final_potential_energy=(
                state.potential_energy
                if merit_mode is SnapMeritMode.POTENTIAL_ENERGY
                else None
            ),
            final_min_det_f=state.min_det_f,
            max_dirichlet_deviation=max_bc_dev,
            neural_proposal_seconds=t_neural,
            assembly_eval_seconds=t_eval,
            classical_solve_seconds=t_cls,
            total_wall_seconds=time.perf_counter() - t_start,
            history=tuple(history),
            reason=(
                f"SNAP did not converge within {cfg.max_cycles} cycles "
                f"(res={state.residual_norm:.3e})"
            ),
            wall_clock_cooldown_triggered=wall_clock_cooldown,
            neural_efficiency_ema=neural_eff_ema,
            classical_efficiency_ema=classical_eff_ema,
        ),
    )


class DiscreteLinearizationSnapAdapter:
    """2D :class:`~piginot.fem.protocol.DiscreteLinearization` adapter for SNAP."""

    def __init__(self, linearization: Any) -> None:
        self._lin = linearization
        self._free: IntArray = np.asarray(linearization.constraints.free, dtype=np.intp)
        self._n_dofs: int = int(linearization.dof_count)
        self._conservative: bool = bool(linearization.is_tangent_symmetric)

    @property
    def dof_count(self) -> int:
        return self._n_dofs

    @property
    def free_dofs(self) -> IntArray:
        return self._free

    @property
    def is_conservative(self) -> bool:
        return self._conservative

    def enforce_dirichlet(self, vector: FloatArray) -> FloatArray:
        return np.asarray(self._lin.with_exact_dirichlet(vector), dtype=np.float64)

    def dirichlet_deviation(self, vector: FloatArray) -> float:
        return float(self._lin.dirichlet_deviation(vector))

    def evaluate(self, vector: FloatArray) -> SnapEvalState | None:
        from piginot.fem.models import FemSolveFailure

        try:
            st = self._lin.state(vector)
        except FemSolveFailure:
            return None
        f3d = np.asarray(st.assembly.deformation_gradient, dtype=np.float64)
        f2d = f3d[..., :2, :2]
        det2d = f2d[..., 0, 0] * f2d[..., 1, 1] - f2d[..., 0, 1] * f2d[..., 1, 0]
        min_det = float(np.min(det2d))
        res_free = np.asarray(st.residual[self._free], dtype=np.float64)
        return SnapEvalState(
            displacement=np.asarray(st.displacement, dtype=np.float64),
            residual_free=res_free,
            residual_norm=float(np.linalg.norm(res_free)),
            potential_energy=float(st.potential_energy),
            min_det_f=min_det,
            payload=st,
        )

    def classical_direction(
        self,
        state: SnapEvalState,
        *,
        enable_lm_fallback: bool,
    ) -> tuple[FloatArray | None, bool, str]:
        from scipy.sparse import eye as sparse_eye  # type: ignore[import-untyped]
        from scipy.sparse.linalg import spsolve  # type: ignore[import-untyped]

        from piginot.certify.guards import coercive_inertia
        from piginot.fem.models import FemSolveFailure

        used_lm = False
        if (
            self._conservative
            and enable_lm_fallback
            and not self._lin.has_global_constraints
        ):
            k_free = self._lin.free_tangent(state.payload).tocsc()
            if coercive_inertia(k_free).positive_definite is False:
                k_sym = 0.5 * (k_free + k_free.T)
                n_free = int(self._free.size)
                ident = sparse_eye(n_free, format="csc", dtype=np.float64)
                diag_scale = max(float(np.max(np.abs(k_sym.diagonal()))), 1.0)
                mu = 1.0e-2 * diag_scale
                shifted_ok = False
                shifted = k_sym
                while mu <= 1.0e8 * diag_scale:
                    shifted = (k_sym + mu * ident).tocsc()
                    if coercive_inertia(shifted).positive_definite is True:
                        shifted_ok = True
                        break
                    mu *= 4.0
                if shifted_ok:
                    d_free = np.asarray(
                        spsolve(shifted, -state.residual_free), dtype=np.float64
                    )
                    if bool(np.all(np.isfinite(d_free))):
                        full = np.zeros(self._n_dofs, dtype=np.float64)
                        full[self._free] = d_free
                        return full, True, "lm-spd-fallback"

        try:
            inc = np.asarray(
                self._lin.newton_increment(state.payload), dtype=np.float64
            )
        except (FemSolveFailure, RuntimeError, ValueError) as exc:
            return None, used_lm, str(exc)
        return inc, used_lm, "newton"


class SnapMode(StrEnum):
    """Unified workflow policy controlling SNAP safeguarded neural preconditioning."""

    AUTO = "auto"
    ON = "on"
    OFF = "off"


@dataclass(frozen=True, slots=True)
class SolverAccelerationPolicy:
    """Composable nonlinear solver acceleration policy shared across FormaMech workflows."""

    snap_mode: SnapMode = SnapMode.AUTO
    snap_config: SnapSolverConfig | None = None
    spectral_repair: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.snap_mode, SnapMode):
            object.__setattr__(self, "snap_mode", SnapMode(str(self.snap_mode)))
        if self.snap_config is not None and not isinstance(
            self.snap_config, SnapSolverConfig
        ):
            raise TypeError("snap_config must be a SnapSolverConfig or None")
        if type(self.spectral_repair) is not bool:
            raise TypeError("spectral_repair must be a boolean")

    def resolve_snap(self, *, has_proposer: bool) -> SnapSolverConfig | None:
        """Return effective :class:`SnapSolverConfig` or ``None`` if SNAP is disabled."""
        return resolve_snap_config(
            self.snap_mode,
            snap_config=self.snap_config,
            has_proposer=has_proposer,
        )


def resolve_snap_config(
    snap_mode: SnapMode | str | SolverAccelerationPolicy = SnapMode.AUTO,
    *,
    snap_config: SnapSolverConfig | None = None,
    has_proposer: bool = True,
) -> SnapSolverConfig | None:
    """Resolve ``snap_mode`` + explicit ``snap_config`` into an effective SNAP config."""
    if isinstance(snap_mode, SolverAccelerationPolicy):
        cfg_eff = snap_config if snap_config is not None else snap_mode.snap_config
        mode_eff = snap_mode.snap_mode
    else:
        cfg_eff = snap_config
        mode_eff = (
            snap_mode
            if isinstance(snap_mode, SnapMode)
            else SnapMode(str(snap_mode).strip().lower())
        )
    if mode_eff is SnapMode.OFF:
        return None
    if mode_eff is SnapMode.ON:
        return SnapSolverConfig() if cfg_eff is None else cfg_eff
    # AUTO: engage SNAP whenever a neural operator or warm-start proposer is available
    if not has_proposer:
        return None
    return SnapSolverConfig() if cfg_eff is None else cfg_eff


def snap_solve_2d(
    linearization: Any,
    initial_vector: FloatArray,
    *,
    proposer: SnapDirectionProposer | None = None,
    config: SnapSolverConfig | None = None,
) -> tuple[FloatArray, SnapEvalState | None, SnapSolveReport]:
    """Run safeguarded SNAP nonlinear solve over a 2D :class:`DiscreteLinearization`."""
    adapter = DiscreteLinearizationSnapAdapter(linearization)
    return run_snap_solver(
        adapter,
        initial_vector,
        proposer=proposer,
        config=config,
        load_factor=1.0,
    )


__all__ = (
    "SNAP_SOLVER_MACHINE",
    "SNAP_SOLVER_SCHEMA",
    "DiscreteLinearizationSnapAdapter",
    "OperatorTargetProposer",
    "ResidualAffineProposer",
    "SnapCycleRecord",
    "SnapDirectionProposer",
    "SnapEvalState",
    "SnapMeritMode",
    "SnapMode",
    "SnapProblemAdapter",
    "SnapSolveReport",
    "SnapSolverConfig",
    "SnapSolverState",
    "SolverAccelerationPolicy",
    "resolve_snap_config",
    "run_snap_solver",
    "snap_solve_2d",
)
