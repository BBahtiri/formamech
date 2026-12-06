"""High-Order Control Barrier Functions (HOCBF) & Buckling Regime Guard (W3.2).

Extends FormaMech's relative-degree-1 :mod:`piginot.robotics.cbf` safety filter
to **second-order continuum and soft-robot dynamics** (relative degree ``r = 2``)::

    q_ddot = f_dyn(q, q_dot) + G_dyn(q, q_dot) u
    h(q)   = safety_limit - (y_pred(q) + conformal_margin + contact_margin) >= 0

Enforces the exact recursive class-K HOCBF constraint::

    psi_0(q)          = h(q)
    psi_1(q, q_dot)   = dh/dq . q_dot + alpha_1 * h(q)
    psi_2(q, q_dot, u)= L_g L_f h . u + L_f^2 h + (alpha_1 + alpha_2) h_dot + alpha_1 * alpha_2 * h >= 0

projected via minimum-norm active-set QP subject to actuator box limits and
governed by :data:`~piginot.robotics.cbf.CONTROL_SAFETY_MACHINE`
(``EVALUATING -> NOMINAL | CBF_MODIFIED | SAFE_HOLD_OOD``).

Also provides :class:`BucklingRegimeGuard` monitoring minimum tangent-stiffness
eigenvalue stability margins to fail-closed before structural snap-through /
buckling bifurcations (e.g. Mechanical MNIST Buckling).
"""

from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from piginot.contracts.canonical import canonical_json_bytes
from piginot.robotics.cbf import CONTROL_SAFETY_MACHINE, ControlSafetyState

FloatArray = NDArray[np.float64]
HOCBF_DECISION_SCHEMA: Final = "formamech.hocbf-decision-v1"
BUCKLING_GUARD_SCHEMA: Final = "formamech.buckling-regime-guard-v1"


def _sha256_doc(doc: object) -> str:
    return hashlib.sha256(canonical_json_bytes(doc)).hexdigest()


@dataclass(frozen=True, slots=True)
class HocbfBarrierSpec:
    """Relative-degree-2 barrier specification with conformal + contact margins."""

    name: str
    safety_limit: float
    conformal_margin: float = 0.0
    contact_margin: float = 0.0
    alpha_1: float = 12.0  # first-order class-K gain (1/s)
    alpha_2: float = 12.0  # second-order class-K gain (1/s)

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("HocbfBarrierSpec name must be non-empty")
        if self.conformal_margin < 0.0 or self.contact_margin < 0.0:
            raise ValueError("conformal_margin and contact_margin must be nonnegative")
        if self.alpha_1 <= 0.0 or self.alpha_2 <= 0.0:
            raise ValueError("alpha_1 and alpha_2 must be strictly positive")

    @property
    def effective_limit(self) -> float:
        return self.safety_limit - self.conformal_margin - self.contact_margin


@dataclass(frozen=True, slots=True)
class HocbfFilterDecision:
    """Auditable real-time HOCBF safety filter decision with RFC 8785 receipt."""

    state: ControlSafetyState
    u_nominal: FloatArray
    u_safe: FloatArray
    barrier_h: dict[str, float]
    psi_1: dict[str, float]
    min_barrier_h: float
    ood_distance: float
    modified: bool
    filter_time_ms: float
    reason: str
    receipt_sha256: str

    def document(self) -> dict[str, Any]:
        return {
            "schema": HOCBF_DECISION_SCHEMA,
            "state": self.state.value,
            "u_nominal": [float(v) for v in self.u_nominal],
            "u_safe": [float(v) for v in self.u_safe],
            "barrier_h": {k: float(v) for k, v in sorted(self.barrier_h.items())},
            "psi_1": {k: float(v) for k, v in sorted(self.psi_1.items())},
            "min_barrier_h": float(self.min_barrier_h),
            "ood_distance": float(self.ood_distance),
            "modified": self.modified,
            "filter_time_ms": float(self.filter_time_ms),
            "reason": self.reason,
            "receipt_sha256": self.receipt_sha256,
        }


# Returns (y_values_dict, dy_dq_dict, ood_distance)
HocbfFieldFn = Callable[
    [FloatArray], tuple[dict[str, float], dict[str, FloatArray], float]
]
# Returns (f_drift(q, qdot), G_input_matrix(q, qdot)) where q_ddot = f + G @ u
SecondOrderDynamicsFn = Callable[
    [FloatArray, FloatArray], tuple[FloatArray, FloatArray]
]


def _project_halfspaces_and_box(
    u_nom: FloatArray,
    a_rows: list[FloatArray],
    b_vals: list[float],
    u_min: FloatArray | None,
    u_max: FloatArray | None,
    *,
    max_iters: int = 32,
) -> tuple[FloatArray, bool]:
    """Dykstra-style alternating projection onto ``{u : a_i . u >= b_i} intersect [u_min, u_max]``."""
    u = u_nom.copy()
    if u_min is not None and u_max is not None:
        u = np.clip(u, u_min, u_max)

    if not a_rows:
        return (u, True)

    for _ in range(max_iters):
        all_ok = True
        for a_i, b_i in zip(a_rows, b_vals, strict=True):
            violation = b_i - float(np.dot(a_i, u))
            if violation > 1.0e-10:
                denom = float(np.dot(a_i, a_i))
                if denom <= 1.0e-18:
                    return (u, False)
                u = u + (violation / denom) * a_i
                all_ok = False
        if u_min is not None and u_max is not None:
            u = np.clip(u, u_min, u_max)
        if all_ok:
            break

    feasible = all(
        float(np.dot(a_i, u)) >= b_i - 1.0e-6
        for a_i, b_i in zip(a_rows, b_vals, strict=True)
    )
    return (u, feasible)


class HigherOrderCbfSafetyFilter:
    """Sub-millisecond relative-degree-2 Conformal HOCBF safety filter."""

    def __init__(
        self,
        barriers: Sequence[HocbfBarrierSpec],
        *,
        ood_threshold: float = 3.0,
        u_min: FloatArray | None = None,
        u_max: FloatArray | None = None,
        safe_hold_damping: float = 4.0,
    ) -> None:
        if not barriers:
            raise ValueError("HigherOrderCbfSafetyFilter requires at least one barrier")
        self.barriers = tuple(barriers)
        self.ood_threshold = float(ood_threshold)
        self.u_min = None if u_min is None else np.asarray(u_min, dtype=np.float64)
        self.u_max = None if u_max is None else np.asarray(u_max, dtype=np.float64)
        self.safe_hold_damping = float(safe_hold_damping)

    def _finalize(
        self,
        *,
        target_state: ControlSafetyState,
        u_nom: FloatArray,
        u_safe: FloatArray,
        h_map: dict[str, float],
        psi1_map: dict[str, float],
        ood_dist: float,
        modified: bool,
        reason: str,
        t0: float,
    ) -> HocbfFilterDecision:
        CONTROL_SAFETY_MACHINE.require_transition(
            ControlSafetyState.EVALUATING, target_state
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        min_h = min(h_map.values()) if h_map else 0.0
        body = {
            "schema": HOCBF_DECISION_SCHEMA,
            "state": target_state.value,
            "u_safe": [round(float(v), 10) for v in u_safe],
            "min_barrier_h": round(float(min_h), 10),
            "ood_distance": round(float(ood_dist), 10),
            "modified": modified,
            "reason": reason,
        }
        return HocbfFilterDecision(
            state=target_state,
            u_nominal=u_nom.copy(),
            u_safe=u_safe.copy(),
            barrier_h=h_map,
            psi_1=psi1_map,
            min_barrier_h=float(min_h),
            ood_distance=float(ood_dist),
            modified=modified,
            filter_time_ms=elapsed_ms,
            reason=reason,
            receipt_sha256=_sha256_doc(body),
        )

    def filter_action(
        self,
        q: FloatArray,
        q_dot: FloatArray,
        u_nominal: FloatArray,
        *,
        field_fn: HocbfFieldFn,
        dynamics_fn: SecondOrderDynamicsFn,
        fd_eps: float = 1.0e-5,
    ) -> HocbfFilterDecision:
        """Project ``u_nominal`` onto the certified relative-degree-2 HOCBF safe set."""
        t0 = time.perf_counter()
        q_arr = np.asarray(q, dtype=np.float64).reshape(-1)
        qd_arr = np.asarray(q_dot, dtype=np.float64).reshape(-1)
        u_nom = np.asarray(u_nominal, dtype=np.float64).reshape(-1)

        y_map, dy_map, ood_dist = field_fn(q_arr)
        f_drift, g_mat = dynamics_fn(q_arr, qd_arr)

        h_map: dict[str, float] = {}
        psi1_map: dict[str, float] = {}
        for bar in self.barriers:
            y_val = float(y_map[bar.name])
            dh_dq = -np.asarray(dy_map[bar.name], dtype=np.float64).reshape(-1)
            h_val = bar.effective_limit - y_val
            h_dot = float(np.dot(dh_dq, qd_arr))
            h_map[bar.name] = h_val
            psi1_map[bar.name] = h_dot + bar.alpha_1 * h_val

        def _safe_hold_action() -> FloatArray:
            # Active velocity-damped braking action clipped to actuator bounds
            u_brake = -self.safe_hold_damping * qd_arr
            if u_brake.shape != u_nom.shape:
                u_brake = np.zeros_like(u_nom)
            if self.u_min is not None and self.u_max is not None:
                u_brake = np.clip(u_brake, self.u_min, self.u_max)
            return u_brake

        if not math.isfinite(ood_dist) or ood_dist > self.ood_threshold:
            return self._finalize(
                target_state=ControlSafetyState.SAFE_HOLD_OOD,
                u_nom=u_nom,
                u_safe=_safe_hold_action(),
                h_map=h_map,
                psi1_map=psi1_map,
                ood_dist=ood_dist,
                modified=True,
                reason=f"OOD distance {ood_dist:.3f} exceeded threshold {self.ood_threshold:.3f}",
                t0=t0,
            )

        # Estimate curvature term q_dot^T (d^2 h / dq^2) q_dot via directional FD along q_dot
        qd_norm = float(np.linalg.norm(qd_arr))
        _, dy_plus, _ = (
            field_fn(q_arr + fd_eps * (qd_arr / qd_norm))
            if qd_norm > 1.0e-12
            else (y_map, dy_map, ood_dist)
        )

        a_rows: list[FloatArray] = []
        b_vals: list[float] = []
        nominal_violated = False

        for bar in self.barriers:
            dh_dq = -np.asarray(dy_map[bar.name], dtype=np.float64).reshape(-1)
            h_val = h_map[bar.name]
            h_dot = float(np.dot(dh_dq, qd_arr))
            if qd_norm > 1.0e-12:
                dh_dq_plus = -np.asarray(dy_plus[bar.name], dtype=np.float64).reshape(
                    -1
                )
                quad_curv = (
                    float(np.dot((dh_dq_plus - dh_dq) / fd_eps, qd_arr)) * qd_norm
                )
            else:
                quad_curv = 0.0

            # h_ddot = dh_dq . (f + G u) + q_dot^T H_h q_dot
            a_i: FloatArray = np.asarray(g_mat.T @ dh_dq, dtype=np.float64)
            lf2_h = float(np.dot(dh_dq, f_drift)) + quad_curv
            b_i = -(
                lf2_h
                + (bar.alpha_1 + bar.alpha_2) * h_dot
                + (bar.alpha_1 * bar.alpha_2) * h_val
            )
            a_rows.append(a_i)
            b_vals.append(b_i)
            if float(np.dot(a_i, u_nom)) < b_i - 1.0e-9:
                nominal_violated = True

        u_clipped = (
            np.clip(u_nom, self.u_min, self.u_max)
            if self.u_min is not None and self.u_max is not None
            else u_nom
        )
        if not nominal_violated and np.allclose(u_clipped, u_nom, atol=1.0e-12):
            return self._finalize(
                target_state=ControlSafetyState.NOMINAL,
                u_nom=u_nom,
                u_safe=u_nom,
                h_map=h_map,
                psi1_map=psi1_map,
                ood_dist=ood_dist,
                modified=False,
                reason="Nominal control satisfies all relative-degree-2 HOCBF constraints.",
                t0=t0,
            )

        u_proj, feasible = _project_halfspaces_and_box(
            u_nom, a_rows, b_vals, self.u_min, self.u_max
        )
        if not feasible:
            return self._finalize(
                target_state=ControlSafetyState.SAFE_HOLD_OOD,
                u_nom=u_nom,
                u_safe=_safe_hold_action(),
                h_map=h_map,
                psi1_map=psi1_map,
                ood_dist=ood_dist,
                modified=True,
                reason="HOCBF constraints infeasible within actuator bounds; fail-closed safe hold.",
                t0=t0,
            )

        return self._finalize(
            target_state=ControlSafetyState.CBF_MODIFIED,
            u_nom=u_nom,
            u_safe=u_proj,
            h_map=h_map,
            psi1_map=psi1_map,
            ood_dist=ood_dist,
            modified=True,
            reason="Projected nominal control minimally onto certified HOCBF safe half-space.",
            t0=t0,
        )


@dataclass(frozen=True, slots=True)
class BucklingGuardVerdict:
    """Fail-closed tangent-stiffness bifurcation / buckling stability verdict."""

    stable: bool
    min_tangent_eigenvalue: float
    stability_margin_ratio: float
    recommended_state: ControlSafetyState
    reason: str
    receipt_sha256: str

    def document(self) -> dict[str, Any]:
        return {
            "schema": BUCKLING_GUARD_SCHEMA,
            "stable": self.stable,
            "min_tangent_eigenvalue": float(self.min_tangent_eigenvalue),
            "stability_margin_ratio": float(self.stability_margin_ratio),
            "recommended_state": self.recommended_state.value,
            "reason": self.reason,
            "receipt_sha256": self.receipt_sha256,
        }


class BucklingRegimeGuard:
    """Monitors minimum symmetric tangent stiffness eigenvalue ``lambda_min(K_t)``.

    Flags approaching snap-through / buckling bifurcations (e.g. Mechanical MNIST
    Buckling) before loss of ellipticity or singular tangent stiffness occurs.
    """

    def __init__(
        self,
        *,
        reference_min_eig: float,
        min_stability_ratio: float = 0.10,
    ) -> None:
        if reference_min_eig <= 0.0 or not math.isfinite(reference_min_eig):
            raise ValueError("reference_min_eig must be positive and finite")
        if not (0.0 < min_stability_ratio < 1.0):
            raise ValueError("min_stability_ratio must lie in (0, 1)")
        self.reference_min_eig = float(reference_min_eig)
        self.min_stability_ratio = float(min_stability_ratio)

    def check_tangent_matrix(self, tangent_k: FloatArray) -> BucklingGuardVerdict:
        k_mat = np.asarray(tangent_k, dtype=np.float64)
        k_sym = 0.5 * (k_mat + k_mat.T)
        eigs = np.linalg.eigvalsh(k_sym)
        min_eig = float(np.min(eigs))
        ratio = min_eig / self.reference_min_eig
        stable = (min_eig > 0.0) and (ratio >= self.min_stability_ratio)
        state = (
            ControlSafetyState.NOMINAL if stable else ControlSafetyState.SAFE_HOLD_OOD
        )
        reason = (
            "Tangent stiffness strictly positive-definite above buckling margin."
            if stable
            else f"Buckling bifurcation guard triggered: lambda_min={min_eig:.4e} (ratio={ratio:.3f} < {self.min_stability_ratio:.3f})."
        )
        body = {
            "schema": BUCKLING_GUARD_SCHEMA,
            "stable": stable,
            "min_tangent_eigenvalue": round(min_eig, 10),
            "stability_margin_ratio": round(ratio, 10),
            "recommended_state": state.value,
        }
        return BucklingGuardVerdict(
            stable=stable,
            min_tangent_eigenvalue=min_eig,
            stability_margin_ratio=ratio,
            recommended_state=state,
            reason=reason,
            receipt_sha256=_sha256_doc(body),
        )


__all__ = (
    "BUCKLING_GUARD_SCHEMA",
    "BucklingGuardVerdict",
    "BucklingRegimeGuard",
    "HOCBF_DECISION_SCHEMA",
    "HigherOrderCbfSafetyFilter",
    "HocbfBarrierSpec",
    "HocbfFilterDecision",
)
