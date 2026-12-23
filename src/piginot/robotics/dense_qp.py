"""A small dense convex QP solver for whole-body control: a few exact Newton steps per problem.

Solves ``min 0.5 x^T P x + q^T x  subject to  l <= A x <= u`` with ``P`` positive semidefinite.
Rows with ``l == u`` are equalities. The method is the proximal method of multipliers with a
semismooth Newton inner solver, as in QPALM (Hermans, Themelis and Patrinos, Math. Prog. Comp. 14,
2022) and ProxQP (Bambade et al., RSS 2022): for a guess ``y`` of the multipliers, ``x`` minimises

    0.5 x^T P x + q^T x + sum_i rho_i / 2 * dist(a_i^T x + y_i / rho_i, [l_i, u_i])^2,

which is smooth and piecewise quadratic, so Newton's method with an exact line search finds the
minimiser exactly once it knows which rows push. Then ``y`` moves to the forces those rows push
with. A controller solves nearly the same problem every step, and the rows that push at one step
are almost always those of the step before: started from there, one linear solve of the size of
``x`` is usually the whole work, and the answer is exact to rounding rather than to the tolerance
of a first-order method. NumPy's dense solve is enough, so no solver dependency is needed; with
:mod:`piginot.robotics.compiled` the whole solve runs compiled.

The result says whether it converged to the tolerances; a caller decides what to do when it did
not, and a controller reports how often that happened instead of hiding it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Final

import numpy as np
from numpy.typing import NDArray

from piginot.robotics.compiled import compiled

FloatArray = NDArray[np.float64]

_PENALTY: Final = 1.0e3
"""Penalty of a row against the mean curvature of ``P``, for a row of unit length."""
_PENALTY_STEP: Final = 10.0
_PENALTY_STEPS: Final = 4
"""How often, and by how much, the penalty may grow when the rows do not close fast enough."""
_CLOSING: Final = 0.1
"""The violation must fall below this fraction of itself per multiplier update."""
_SIGMA: Final = 1.0e-12
"""Proximal term against the mean curvature of ``P``, for a ``P`` that is only semidefinite."""


@dataclass(slots=True)
class QpResult:
    x: FloatArray
    y: FloatArray
    converged: bool
    iterations: int  # Newton steps, one linear solve each
    primal_residual: float
    dual_residual: float


@compiled
def _line_search(
    w: FloatArray,
    dw: FloatArray,
    lo: FloatArray,
    hi: FloatArray,
    rho_dw: FloatArray,
    slope: float,
    curvature: float,
) -> float:
    """The step in (0, 1] where the derivative of the piecewise quadratic along ``dx`` is zero.

    ``slope + t * curvature`` is the derivative of the smooth part at ``t`` and ``w + t dw`` the
    rows' positions; the derivative grows with ``t`` and is linear between the steps at which a
    row meets a bound.
    """
    moves = dw != 0.0
    at, by = w[moves], dw[moves]
    meets = np.concatenate(((lo[moves] - at) / by, (hi[moves] - at) / by))
    inside = np.sort(meets[(meets > 0.0) & (meets < 1.0)])
    t = np.concatenate((np.zeros(1), inside, np.ones(1)))
    rows = w + t.reshape(-1, 1) * dw
    past = rows - np.minimum(np.maximum(rows, lo), hi)
    grad = slope + t * curvature + past @ rho_dw
    k = min(max(int(np.searchsorted(grad, 0.0)), 1), t.size - 1)
    rise = float(grad[k] - grad[k - 1])
    if rise <= 0.0:
        return float(t[k])
    share = min(max(-float(grad[k - 1]) / rise, 0.0), 1.0)
    return float(t[k - 1] + share * (t[k] - t[k - 1]))


@compiled
def solve_qp(
    p: FloatArray,
    q: FloatArray,
    a: FloatArray,
    lo: FloatArray,
    hi: FloatArray,
    x: FloatArray,
    y: FloatArray,
    eps_abs: float,
    eps_rel: float,
    max_iter: int,
) -> tuple[FloatArray, FloatArray, bool, int, float, float]:
    """The method of the module's description, started from ``x`` and ``y``.

    Returns ``x``, ``y``, whether it converged, the Newton steps and the primal and dual residuals.
    """
    n, m = q.size, lo.size
    mean_curvature = max(float(np.trace(p)) / n, 1.0e-300)
    length2 = (a * a).sum(axis=1)
    length2[length2 == 0.0] = 1.0
    rho = _PENALTY * mean_curvature / length2
    base = p + _SIGMA * mean_curvature * np.eye(n)
    at = a.T.copy()
    ax, px = a @ x, p @ x
    q_size = float(np.abs(q).max())
    r_prim = r_dual = before = np.inf
    pushing = np.zeros(m, dtype=np.bool_)
    stepped = False
    kkt = base
    boosts = 0
    converged = False
    it = 0
    while True:
        w = ax + y / rho
        z = np.minimum(np.maximum(w, lo), hi)
        push = rho * (w - z)
        aty = at @ push
        grad = px + q + aty
        now = w != z
        same = stepped and bool((now == pushing).all())
        if same:
            # The rows that push are those the last step was made for, so it ended on the
            # minimiser for this y, to rounding.
            r_dual = float(np.abs(grad).max())
            size = max(q_size, float(np.abs(px).max()), float(np.abs(aty).max()))
            if r_dual <= eps_abs + eps_rel * size:
                r_prim = float(np.abs(ax - z).max()) if m else 0.0
                y = push
                size = float(np.abs(ax).max()) if m else 0.0
                if r_prim <= eps_abs + eps_rel * size:
                    converged = True
                    break
                if r_prim > _CLOSING * before and boosts < _PENALTY_STEPS:
                    rho = rho * _PENALTY_STEP
                    boosts += 1
                    same = False
                before = r_prim
                w = ax + y / rho
                z = np.minimum(np.maximum(w, lo), hi)
                push = rho * (w - z)
                grad = px + q + at @ push
                now = w != z
                same = same and bool((now == pushing).all())
        if it == max_iter:
            break
        it += 1
        if not same:
            rows = a[now]
            weighted = rows * rho[now].reshape(-1, 1)
            kkt = base + rows.T @ weighted
            pushing = now
            stepped = True
        dx = np.linalg.solve(kkt, -grad)
        dax, dpx = a @ dx, p @ dx
        slope, curvature = float(dx @ (px + q)), float(dx @ dpx)
        rho_dax = rho * dax
        ahead = w + dax
        past = ahead - np.minimum(np.maximum(ahead, lo), hi)
        # The derivative along dx at the start and at the end of a whole step.
        first = slope + float(rho_dax @ (w - z))
        last = slope + curvature + float(rho_dax @ past)
        t = 1.0
        if last > _CLOSING * abs(first):
            t = _line_search(w, dax, lo, hi, rho_dax, slope, curvature)
        x = x + t * dx
        ax = ax + t * dax
        px = px + t * dpx
    return x, y, converged, it, r_prim, r_dual


def _plain(values: FloatArray) -> FloatArray:
    """``values`` as the one kind of array the compiled solver is compiled for."""
    return np.ascontiguousarray(values, dtype=np.float64)


@dataclass(slots=True)
class DenseQp:
    """A reusable solver that keeps the last solution to start the next, similar problem from."""

    eps_abs: float = 1.0e-6
    eps_rel: float = 1.0e-9
    max_iter: int = 60
    _warm: tuple[FloatArray, FloatArray] | None = field(default=None, repr=False)

    def solve(
        self,
        p: FloatArray,
        q: FloatArray,
        a: FloatArray,
        lo: FloatArray,
        hi: FloatArray,
        *,
        start: tuple[FloatArray, FloatArray] | None = None,
    ) -> QpResult:
        """Solve one problem, from ``start`` (``x`` and ``y``) or else the last solution.

        ``y`` is positive where a row pushes from its upper bound and negative from its lower.
        """
        n, m = q.shape[0], lo.shape[0]
        if p.shape != (n, n) or a.shape != (m, n) or hi.shape != (m,):
            raise ValueError("inconsistent QP dimensions")
        if (lo > hi).any():
            raise ValueError("a lower bound is above its upper bound")
        warm = self._warm if start is None else start
        if warm is None or warm[0].shape != (n,) or warm[1].shape != (m,):
            warm = (np.zeros(n), np.zeros(m))
        x, y, converged, it, r_prim, r_dual = solve_qp(
            _plain(p),
            _plain(q),
            _plain(a),
            _plain(lo),
            _plain(hi),
            _plain(warm[0]),
            _plain(warm[1]),
            self.eps_abs,
            self.eps_rel,
            self.max_iter,
        )
        self._warm = (x, y)
        return QpResult(x.copy(), y.copy(), converged, it, r_prim, r_dual)

    def reset(self) -> None:
        self._warm = None


__all__ = ("DenseQp", "QpResult", "solve_qp")
