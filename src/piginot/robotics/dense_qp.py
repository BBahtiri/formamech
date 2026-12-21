"""A small dense convex QP solver (ADMM, the OSQP iteration) for whole-body control.

Solves ``min 0.5 x^T P x + q^T x  subject to  l <= A x <= u`` with ``P`` positive semidefinite.
Rows with ``l == u`` are equalities and get a stiffer penalty. The iteration is the one of OSQP
(Stellato et al., *OSQP: an operator splitting solver for quadratic programs*, Math. Prog. Comp.
2020): one Cholesky factorisation of ``P + sigma I + A^T diag(rho) A``, then cheap steps, with the
penalty rescaled from the residuals and the factorisation redone when it changes. A balance
controller solves one such problem of a few dozen variables per control step, warm-started from
the step before, so a dense solve in NumPy (with PyTorch's triangular solves on the factor) is
enough and no solver dependency is needed.

The result says whether it converged to the tolerances; a caller decides what to do when it did
not, and a controller reports how often that happened instead of hiding it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Final

import numpy as np
import torch
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

_EQ_SCALE: Final = 1.0e3
_SIGMA: Final = 1.0e-6
_ALPHA: Final = 1.6


@dataclass(slots=True)
class QpResult:
    x: FloatArray
    y: FloatArray
    converged: bool
    iterations: int
    primal_residual: float
    dual_residual: float


@dataclass(slots=True)
class DenseQp:
    """A reusable solver that keeps the last solution and penalty for the next, similar problem."""

    eps_abs: float = 1.0e-5
    eps_rel: float = 1.0e-5
    max_iter: int = 4000
    rho: float = 0.1
    _warm: tuple[FloatArray, FloatArray, FloatArray] | None = field(
        default=None, repr=False
    )

    def solve(
        self,
        p: FloatArray,
        q: FloatArray,
        a: FloatArray,
        lo: FloatArray,
        hi: FloatArray,
    ) -> QpResult:
        n, m = q.shape[0], lo.shape[0]
        if p.shape != (n, n) or a.shape != (m, n) or hi.shape != (m,):
            raise ValueError("inconsistent QP dimensions")
        if np.any(lo > hi):
            raise ValueError("a lower bound is above its upper bound")
        eq = np.isclose(lo, hi, rtol=0.0, atol=1e-12)
        if (
            self._warm is not None
            and self._warm[0].shape == (n,)
            and self._warm[1].shape == (m,)
        ):
            x, z, y = (v.copy() for v in self._warm)
            z = np.clip(z, lo, hi)
        else:
            x, z, y = np.zeros(n), np.clip(np.zeros(m), lo, hi), np.zeros(m)
        rho = self.rho

        def factor(r: float) -> tuple[torch.Tensor, FloatArray]:
            rv = np.where(eq, r * _EQ_SCALE, r)
            k = p + _SIGMA * np.eye(n) + a.T @ (rv[:, None] * a)
            chol_np = np.linalg.cholesky(np.ascontiguousarray(k, dtype=np.float64))
            # Held as a tensor for torch.cholesky_solve: two triangular solves per iteration,
            # where np.linalg.solve would factorise the triangle again (LU) each time.
            return torch.from_numpy(chol_np), rv

        chol, rv = factor(rho)
        converged = False
        r_prim = r_dual = math.inf
        it = 0
        for it in range(1, self.max_iter + 1):
            rhs = _SIGMA * x - q + a.T @ (rv * z - y)
            xt = torch.cholesky_solve(
                torch.from_numpy(np.ascontiguousarray(rhs))[:, None], chol
            )[:, 0].numpy()
            zt = a @ xt
            x = _ALPHA * xt + (1.0 - _ALPHA) * x
            z_rel = _ALPHA * zt + (1.0 - _ALPHA) * z
            # min(max(.)) is np.clip without its per-call overhead (lo <= hi is checked above).
            z_new = np.minimum(np.maximum(z_rel + y / rv, lo), hi)
            y = y + rv * (z_rel - z_new)
            z = z_new
            if it % 10 == 0 or it == self.max_iter:
                ax = a @ x
                px = p @ x
                aty = a.T @ y
                r_prim = float(np.max(np.abs(ax - z))) if m else 0.0
                r_dual = float(np.max(np.abs(px + q + aty)))
                tol_p = self.eps_abs + self.eps_rel * max(
                    float(np.max(np.abs(ax))) if m else 0.0,
                    float(np.max(np.abs(z))) if m else 0.0,
                )
                tol_d = self.eps_abs + self.eps_rel * max(
                    float(np.max(np.abs(px))),
                    float(np.max(np.abs(aty))),
                    float(np.max(np.abs(q))),
                )
                if r_prim <= tol_p and r_dual <= tol_d:
                    converged = True
                    break
                if it % 50 == 0 and r_prim > 0.0 and r_dual > 0.0:
                    # OSQP's rule: balance the two residuals, each relative to its own scale.
                    scale_p = max(
                        float(np.max(np.abs(ax))), float(np.max(np.abs(z))), 1e-12
                    )
                    scale_d = max(
                        float(np.max(np.abs(px))),
                        float(np.max(np.abs(aty))),
                        float(np.max(np.abs(q))),
                        1e-12,
                    )
                    new = rho * math.sqrt((r_prim / scale_p) / (r_dual / scale_d))
                    new = min(max(new, 1e-6), 1e6)
                    if new > 5.0 * rho or new < 0.2 * rho:
                        rho = new
                        chol, rv = factor(rho)
        self.rho = rho
        self._warm = (x.copy(), z.copy(), y.copy())
        return QpResult(x, y, converged, it, r_prim, r_dual)

    def reset(self) -> None:
        self._warm = None


__all__ = ("DenseQp", "QpResult")
