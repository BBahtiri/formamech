"""Derivative-free rollout Control Barrier Function safety filter (Sim2CBF-style).

Existing FormaMech filters (:mod:`piginot.robotics.cbf`, ``adaptive_cbf``,
``hocbf``) need a gradient of the barrier or a control-affine model. At contact
transitions neither is reliable. This filter needs only **forward rollouts**:

1. Pick ``M`` candidate first controls (the nominal control, the backup action,
   points on the line between them, plus a seeded Latin-hypercube cloud in the
   actuator box).
2. For every candidate, roll the system forward ``H`` steps: candidate control
   first, then a *backup policy*, under ``N`` bounded disturbance / parameter
   samples (for example unknown payload mass).
3. The implicit barrier value of a candidate is the **worst case** of the
   failure margin ``h(x_t) >= 0`` over time and over all disturbance samples.
4. Solve a small convex interpolation program over the candidates: weights
   ``lambda`` on the simplex minimizing ``|U^T lambda - u_nominal|^2`` plus a
   slack penalty on ``v^T lambda >= margin``.
5. **Verify** the interpolated control with one more rollout. If the verified
   value is below the margin, fall back to the best verified candidate, and if
   none is admissible to the backup action (``SAFE_HOLD_OOD``).

Step 5 means the interpolation (a local linear approximation) can never
silently emit an unverified control. Guarantees are exactly those of the
sampled rollout: they hold for the disturbance samples given, not for the whole
bounded set. Draw the samples from calibrated bounds (e.g. ACP-CQR margins) to
inherit calibration; see ``docs/v7-robotics.md``.

This is an independent implementation of the idea described in Sim2CBF
(Knoedler et al., arXiv:2611.22954); it is not a port of the authors' code and
has not been checked against their reported numbers.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from piginot.robotics.cbf import CbfFilterResult, ControlSafetyState

FloatArray = NDArray[np.float64]

# (x0 (n,), u_first (B, m), disturbances (B, d), horizon H) -> states (B, H + 1, n)
RolloutFn = Callable[[FloatArray, FloatArray, FloatArray, int], FloatArray]
# states (B, H + 1, n) -> failure margin (B, H + 1); positive means safe
FailureFn = Callable[[FloatArray], FloatArray]


@dataclass(frozen=True, slots=True)
class RolloutBarrierSpec:
    """Configuration of the rollout barrier and the interpolation program."""

    horizon: int = 20
    num_candidates: int = 16
    safety_margin: float = 0.0
    slack_penalty: float = 1.0e4
    qp_iterations: int = 200
    seed: int = 0

    def __post_init__(self) -> None:
        if type(self.horizon) is not int or self.horizon < 1:
            raise ValueError("horizon must be an integer >= 1")
        if type(self.num_candidates) is not int or self.num_candidates < 3:
            raise ValueError("num_candidates must be an integer >= 3")
        if not math.isfinite(self.safety_margin):
            raise ValueError("safety_margin must be finite")
        if not math.isfinite(self.slack_penalty) or self.slack_penalty <= 0.0:
            raise ValueError("slack_penalty must be finite and positive")
        if type(self.qp_iterations) is not int or self.qp_iterations < 1:
            raise ValueError("qp_iterations must be an integer >= 1")


def make_stepwise_rollout(
    step_fn: Callable[[FloatArray, FloatArray, FloatArray], FloatArray],
    backup_policy: Callable[[FloatArray], FloatArray],
) -> RolloutFn:
    """Build a batched ``RolloutFn`` from a one-step simulator and a backup policy.

    ``step_fn(x (B, n), u (B, m), d (B, d)) -> x_next (B, n)`` and
    ``backup_policy(x (B, n)) -> u (B, m)`` are both vectorized over ``B``.
    The candidate control is applied at step 0 only, then the backup policy
    takes over, matching the implicit-barrier definition.
    """

    def rollout(
        x0: FloatArray, u_first: FloatArray, dist: FloatArray, horizon: int
    ) -> FloatArray:
        batch = u_first.shape[0]
        x = np.broadcast_to(np.asarray(x0, dtype=np.float64), (batch, x0.shape[-1]))
        x = np.array(x, dtype=np.float64)
        traj = [x]
        for t in range(horizon):
            # A rollout that diverged stays NaN (and counts as unsafe) without being stepped on:
            # one bad candidate must not stop the simulator for all the others.
            alive = np.isfinite(x).all(axis=1)
            after = np.full_like(x, np.nan)
            if alive.any():
                u = u_first[alive] if t == 0 else backup_policy(x[alive])
                after[alive] = step_fn(x[alive], u, dist[alive])
            x = after
            traj.append(x)
        return np.stack(traj, axis=1)

    return rollout


def _project_simplex(v: FloatArray) -> FloatArray:
    """Euclidean projection of ``v`` onto the probability simplex."""
    n = v.shape[0]
    u = np.sort(v)[::-1]
    css = np.cumsum(u)
    ks = np.arange(1, n + 1)
    cond = u - (css - 1.0) / ks > 0.0
    rho = int(ks[cond][-1])
    theta = (css[rho - 1] - 1.0) / rho
    return np.asarray(np.maximum(v - theta, 0.0), dtype=np.float64)


def solve_interpolation_qp(
    candidates: FloatArray,
    values: FloatArray,
    u_nominal: FloatArray,
    *,
    margin: float,
    slack_penalty: float,
    iterations: int,
) -> tuple[FloatArray, float]:
    """Solve ``min_lambda |U^T lambda - u_nom|^2 + rho * max(0, margin - v^T lambda)^2``.

    ``lambda`` lives on the simplex over the ``M`` candidates. The program is
    convex and smooth, so accelerated projected gradient converges; ``M`` is
    small, so this takes microseconds. Returns ``(lambda, slack)``.
    """
    m = candidates.shape[0]
    lam: FloatArray = np.full(m, 1.0 / m, dtype=np.float64)
    gram = candidates @ candidates.T
    lip = 2.0 * (
        float(np.linalg.eigvalsh(gram)[-1]) + slack_penalty * float(values @ values)
    )
    step = 1.0 / max(lip, 1.0e-12)
    y = lam.copy()
    t_k = 1.0
    target = candidates @ u_nominal
    for _ in range(iterations):
        slack = max(0.0, margin - float(values @ y))
        grad = 2.0 * (gram @ y - target) - 2.0 * slack_penalty * slack * values
        lam_next = _project_simplex(y - step * grad)
        t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_k * t_k))
        y = lam_next + ((t_k - 1.0) / t_next) * (lam_next - lam)
        lam = np.asarray(lam_next, dtype=np.float64)
        t_k = t_next
    return lam, max(0.0, margin - float(values @ lam))


class RolloutCbfSafetyFilter:
    """Derivative-free rollout CBF filter returning the standard ``CbfFilterResult``.

    ``control_scale`` (one positive value per control, default 1) sets what counts as a small
    change: the filter keeps ``(u - u_nominal) / control_scale`` small.
    """

    def __init__(
        self,
        *,
        u_min: FloatArray,
        u_max: FloatArray,
        backup_action: FloatArray,
        rollout_fn: RolloutFn,
        failure_fn: FailureFn,
        disturbance_samples: FloatArray,
        spec: RolloutBarrierSpec | None = None,
        dt_s: float = 0.01,
        control_scale: FloatArray | None = None,
    ) -> None:
        self.u_min = np.asarray(u_min, dtype=np.float64).reshape(-1)
        self.u_max = np.asarray(u_max, dtype=np.float64).reshape(-1)
        if self.u_min.shape != self.u_max.shape or np.any(self.u_min > self.u_max):
            raise ValueError("u_min/u_max must have equal shape with u_min <= u_max")
        self.backup = np.clip(
            np.asarray(backup_action, dtype=np.float64).reshape(-1),
            self.u_min,
            self.u_max,
        )
        dist = np.asarray(disturbance_samples, dtype=np.float64)
        if dist.ndim != 2 or dist.shape[0] < 1:
            raise ValueError("disturbance_samples must have shape (N, d) with N >= 1")
        self.disturbances = dist
        self.rollout_fn = rollout_fn
        self.failure_fn = failure_fn
        self.spec = RolloutBarrierSpec() if spec is None else spec
        self.dt_s = float(dt_s)
        self.control_scale: FloatArray = (
            np.ones_like(self.u_min)
            if control_scale is None
            else np.asarray(control_scale, dtype=np.float64).reshape(-1)
        )
        if self.control_scale.shape != self.u_min.shape or not np.all(
            np.isfinite(self.control_scale) & (self.control_scale > 0.0)
        ):
            raise ValueError("control_scale needs one positive value per control")

    # -- candidate generation -------------------------------------------------
    def _candidates(self, u_nom: FloatArray) -> FloatArray:
        m_total = self.spec.num_candidates
        m = u_nom.shape[0]
        fixed = [u_nom, self.backup]
        for frac in (0.25, 0.5, 0.75):
            fixed.append(
                np.clip(u_nom + frac * (self.backup - u_nom), self.u_min, self.u_max)
            )
        n_extra = max(0, m_total - len(fixed))
        if n_extra:
            # Seeded stratified draw: deterministic and import-free (real-time path).
            rng = np.random.default_rng(self.spec.seed)
            strata = (np.arange(n_extra)[:, None] + rng.random((n_extra, m))) / n_extra
            pts = np.stack([rng.permutation(strata[:, j]) for j in range(m)], axis=1)
            fixed.extend(list(self.u_min + pts * (self.u_max - self.u_min)))
        return np.unique(np.round(np.stack(fixed[:m_total]), 12), axis=0)

    # -- implicit barrier value ----------------------------------------------
    def barrier_values(self, x: FloatArray, controls: FloatArray) -> FloatArray:
        """Worst-case failure margin per control over time and disturbance samples."""
        n_ctrl = controls.shape[0]
        n_dist = self.disturbances.shape[0]
        u_rep = np.repeat(controls, n_dist, axis=0)
        d_rep = np.tile(self.disturbances, (n_ctrl, 1))
        states = self.rollout_fn(x, u_rep, d_rep, self.spec.horizon)
        h = np.asarray(self.failure_fn(states), dtype=np.float64)
        if h.shape[0] != u_rep.shape[0]:
            raise ValueError("failure_fn must return one row per rollout")
        # A rollout that diverged (NaN or inf state or margin) proves nothing about safety, so
        # it counts as a failure, never as a margin.
        h = np.where(np.isfinite(h), h, -np.inf)
        worst = h.reshape(h.shape[0], -1).min(axis=1)
        return np.asarray(worst.reshape(n_ctrl, n_dist).min(axis=1), dtype=np.float64)

    # -- public API -----------------------------------------------------------
    def filter_action(
        self, x_current: FloatArray, u_nominal: FloatArray
    ) -> CbfFilterResult:
        t0 = time.perf_counter()
        x = np.asarray(x_current, dtype=np.float64).reshape(-1)
        u_nom = np.clip(
            np.asarray(u_nominal, dtype=np.float64).reshape(-1), self.u_min, self.u_max
        )
        margin = self.spec.safety_margin
        cands = self._candidates(u_nom)
        # The nominal control rides along in the candidates' batch: one rollout, not two.
        rolled = self.barrier_values(x, np.concatenate([cands, u_nom[None, :]]))
        vals, nominal_value = rolled[:-1], float(rolled[-1])

        if nominal_value >= margin:
            return self._result(
                ControlSafetyState.NOMINAL,
                u_nom,
                u_nom,
                nominal_value,
                t0,
                "nominal control keeps worst-case rollout margin above threshold",
            )

        # Only candidates with a finite margin can enter the interpolation program; a diverged
        # rollout (margin -inf) has no gradient to offer, and it is unsafe anyway.
        finite = np.isfinite(vals)
        if not finite.any():
            backup_value = float(self.barrier_values(x, self.backup[None, :])[0])
            return self._result(
                ControlSafetyState.SAFE_HOLD_OOD,
                u_nom,
                self.backup,
                backup_value,
                t0,
                "every candidate rollout diverged; fail-closed to backup action",
            )
        lam_f, slack = solve_interpolation_qp(
            cands[finite] / self.control_scale,
            vals[finite],
            u_nom / self.control_scale,
            margin=margin,
            slack_penalty=self.spec.slack_penalty,
            iterations=self.spec.qp_iterations,
        )
        u_interp = np.clip(cands[finite].T @ lam_f, self.u_min, self.u_max)
        verified = float(self.barrier_values(x, u_interp[None, :])[0])
        if verified >= margin:
            return self._result(
                ControlSafetyState.CBF_MODIFIED,
                u_nom,
                u_interp,
                verified,
                t0,
                f"interpolated control verified by rollout (slack={slack:.3g})",
            )

        admissible = np.flatnonzero(vals >= margin)
        if admissible.size:
            dist_to_nom = np.linalg.norm(
                (cands[admissible] - u_nom) / self.control_scale, axis=1
            )
            best = int(admissible[int(np.argmin(dist_to_nom))])
            return self._result(
                ControlSafetyState.CBF_MODIFIED,
                u_nom,
                cands[best],
                float(vals[best]),
                t0,
                "interpolation failed verification; nearest verified candidate used",
            )

        backup_value = float(self.barrier_values(x, self.backup[None, :])[0])
        return self._result(
            ControlSafetyState.SAFE_HOLD_OOD,
            u_nom,
            self.backup,
            backup_value,
            t0,
            "no verified candidate; fail-closed to backup action",
        )

    def _result(
        self,
        state: ControlSafetyState,
        u_nom: FloatArray,
        u_safe: FloatArray,
        value: float,
        t0: float,
        reason: str,
    ) -> CbfFilterResult:
        return CbfFilterResult(
            state=state,
            u_nominal=u_nom,
            u_safe=np.asarray(u_safe, dtype=np.float64),
            barrier_values={"rollout_worst_case_margin": float(value)},
            min_barrier=float(value),
            ood_distance=0.0,
            modified=state is not ControlSafetyState.NOMINAL,
            filter_time_ms=(time.perf_counter() - t0) * 1.0e3,
            reason=reason,
        )


__all__ = (
    "FailureFn",
    "RolloutBarrierSpec",
    "RolloutCbfSafetyFilter",
    "RolloutFn",
    "make_stepwise_rollout",
    "solve_interpolation_qp",
)
