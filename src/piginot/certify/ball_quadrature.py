"""Directed-rounding IEEE-754 ball arithmetic & rigorous quadrature enclosure (P2-A).

Provides pure-MIT NumPy vectorized center-radius ball arithmetic (``BallArray``)
enclosing floating-point rounding and catastrophic cancellation via outward
IEEE-754 ``np.nextafter`` bounds and Higham summation error envelopes, plus an
optional dynamically imported ``python-flint`` (256-bit Arb) refinement mode
when installed by the user.

Zero FEM/Torch/SciPy dependencies so ``formamech[verify-lite]`` stays light.
"""

from __future__ import annotations

import importlib
import importlib.util
import math
from dataclasses import dataclass
from typing import Any, Final, Literal

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

# IEEE-754 binary64 unit roundoff u = 2^-53 and smallest positive subnormal eta = 2^-1074
_UNIT_ROUNDOFF: Final = float(np.finfo(np.float64).eps) * 0.5
_MIN_SUBNORMAL: Final = float(np.nextafter(0.0, 1.0))

ArithmeticMode = Literal["float64_directed_ball", "flint_arb_256"]


def is_flint_available() -> bool:
    """Return True if optional ``python-flint`` Arb ball-arithmetic library is installed."""
    return importlib.util.find_spec("flint") is not None


def _up(x: FloatArray | float) -> FloatArray:
    """Round array/scalar strictly upward by 1 ULP toward +inf."""
    arr = np.asarray(x, dtype=np.float64)
    return np.asarray(np.nextafter(arr, np.inf), dtype=np.float64)


def _down(x: FloatArray | float) -> FloatArray:
    """Round array/scalar strictly downward by 1 ULP toward -inf."""
    arr = np.asarray(x, dtype=np.float64)
    return np.asarray(np.nextafter(arr, -np.inf), dtype=np.float64)


@dataclass(frozen=True, slots=True)
class BallScalar:
    """Scalar interval enclosure ``[lower, upper]`` with verified rounding margin."""

    lower: float
    upper: float
    midpoint: float
    radius: float
    arithmetic_mode: ArithmeticMode = "float64_directed_ball"

    def __post_init__(self) -> None:
        if not (
            math.isfinite(self.lower)
            and math.isfinite(self.upper)
            and math.isfinite(self.midpoint)
            and math.isfinite(self.radius)
        ):
            raise ValueError("BallScalar endpoints must be finite")
        if self.lower > self.upper:
            raise ValueError(
                f"invalid BallScalar interval: lower={self.lower} > upper={self.upper}"
            )
        if self.radius < 0.0:
            raise ValueError("BallScalar radius must be nonnegative")

    def contains(self, value: float) -> bool:
        return self.lower <= float(value) <= self.upper

    def document(self) -> dict[str, Any]:
        return {
            "lower": float(self.lower),
            "upper": float(self.upper),
            "midpoint": float(self.midpoint),
            "radius": float(self.radius),
            "arithmetic_mode": self.arithmetic_mode,
        }


@dataclass(frozen=True, slots=True)
class BallArray:
    """Vectorized IEEE-754 outward-rounded center-radius ball array ``mid +/- rad``."""

    mid: FloatArray
    rad: FloatArray

    def __post_init__(self) -> None:
        m = np.asarray(self.mid, dtype=np.float64)
        r = np.asarray(self.rad, dtype=np.float64)
        if m.shape != r.shape:
            raise ValueError(f"BallArray mid shape {m.shape} != rad shape {r.shape}")
        if not (bool(np.all(np.isfinite(m))) and bool(np.all(np.isfinite(r)))):
            raise ValueError("BallArray values must be finite")
        if bool(np.any(r < 0.0)):
            raise ValueError("BallArray radii must be nonnegative")
        object.__setattr__(self, "mid", m)
        object.__setattr__(self, "rad", r)

    @classmethod
    def exact(cls, values: FloatArray | float) -> BallArray:
        """Wrap already-represented IEEE-754 float64 values with zero initial radius."""
        arr = np.asarray(values, dtype=np.float64)
        return cls(arr, np.zeros_like(arr, dtype=np.float64))

    @classmethod
    def from_bounds(
        cls, lower: FloatArray | float, upper: FloatArray | float
    ) -> BallArray:
        """Construct a guaranteed outward enclosure containing ``[lower, upper]``."""
        lo = np.asarray(lower, dtype=np.float64)
        hi = np.asarray(upper, dtype=np.float64)
        if bool(np.any(lo > hi)):
            raise ValueError("from_bounds requires lower <= upper everywhere")
        mid = 0.5 * (lo + hi)
        # Ensure mid - rad <= lo and hi <= mid + rad even after float64 rounding
        rad_hi = _up(hi - mid)
        rad_lo = _up(mid - lo)
        rad = np.maximum(np.maximum(rad_hi, rad_lo), 0.0)
        return cls(mid, rad)

    @property
    def lower(self) -> FloatArray:
        return _down(self.mid - self.rad)

    @property
    def upper(self) -> FloatArray:
        return _up(self.mid + self.rad)

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(int(s) for s in self.mid.shape)

    def __neg__(self) -> BallArray:
        return BallArray(-self.mid, self.rad.copy())

    def __add__(self, other: BallArray | FloatArray | float) -> BallArray:
        rhs = other if isinstance(other, BallArray) else BallArray.exact(other)
        mid = self.mid + rhs.mid
        round_err = _up(np.abs(mid) * _UNIT_ROUNDOFF + _MIN_SUBNORMAL)
        rad = _up(_up(self.rad + rhs.rad) + round_err)
        return BallArray(mid, rad)

    def __radd__(self, other: FloatArray | float) -> BallArray:
        return BallArray.exact(other).__add__(self)

    def __sub__(self, other: BallArray | FloatArray | float) -> BallArray:
        rhs = other if isinstance(other, BallArray) else BallArray.exact(other)
        return self.__add__(-rhs)

    def __rsub__(self, other: FloatArray | float) -> BallArray:
        return BallArray.exact(other).__sub__(self)

    def __mul__(self, other: BallArray | FloatArray | float) -> BallArray:
        rhs = other if isinstance(other, BallArray) else BallArray.exact(other)
        mid = self.mid * rhs.mid
        term1 = _up(np.abs(self.mid) * rhs.rad)
        term2 = _up(np.abs(rhs.mid) * self.rad)
        term3 = _up(self.rad * rhs.rad)
        round_err = _up(np.abs(mid) * _UNIT_ROUNDOFF + _MIN_SUBNORMAL)
        rad = _up(_up(_up(term1 + term2) + term3) + round_err)
        return BallArray(mid, rad)

    def __rmul__(self, other: FloatArray | float) -> BallArray:
        return BallArray.exact(other).__mul__(self)

    def __truediv__(self, other: BallArray | FloatArray | float) -> BallArray:
        rhs = other if isinstance(other, BallArray) else BallArray.exact(other)
        b_lo = rhs.lower
        b_hi = rhs.upper
        if bool(np.any((b_lo <= 0.0) & (b_hi >= 0.0))):
            raise ZeroDivisionError("BallArray division by an interval containing zero")
        a_lo = self.lower
        a_hi = self.upper
        corners = np.stack(
            (a_lo / b_lo, a_lo / b_hi, a_hi / b_lo, a_hi / b_hi),
            axis=0,
        )
        lo = _down(np.min(corners, axis=0))
        hi = _up(np.max(corners, axis=0))
        return BallArray.from_bounds(lo, hi)

    def sqrt(self) -> BallArray:
        """Rigorous outward square root enclosure for nonnegative ball arrays."""
        hi = self.upper
        if bool(np.any(hi < 0.0)):
            raise ValueError("BallArray.sqrt requires upper bound >= 0 everywhere")
        lo = np.maximum(self.lower, 0.0)
        sqrt_lo = np.where(lo > 0.0, _down(np.sqrt(lo)), 0.0)
        sqrt_hi = _up(np.sqrt(np.maximum(hi, 0.0)))
        return BallArray.from_bounds(sqrt_lo, sqrt_hi)

    def sum_scalar(self, *, use_flint: bool = False) -> BallScalar:
        """Sum all elements with rigorous Higham / Arb rounding enclosure."""
        flat_m = self.mid.reshape(-1)
        flat_r = self.rad.reshape(-1)
        n = int(flat_m.size)
        if n == 0:
            return BallScalar(0.0, 0.0, 0.0, 0.0)

        if use_flint and is_flint_available():
            flint = importlib.import_module("flint")
            flint.ctx.dps = 80  # ~265-bit Arb precision
            acc = flint.arb(0)
            for m_i, r_i in zip(flat_m.tolist(), flat_r.tolist(), strict=True):
                acc += flint.arb(m_i, r_i)
            lo_f = float(np.nextafter(float(acc.lower()), -np.inf))
            hi_f = float(np.nextafter(float(acc.upper()), np.inf))
            mid_f = float(acc.mid())
            rad_f = max(hi_f - mid_f, mid_f - lo_f, 0.0)
            return BallScalar(
                lower=lo_f,
                upper=hi_f,
                midpoint=mid_f,
                radius=rad_f,
                arithmetic_mode="flint_arb_256",
            )

        # Higham Theorem 3.1 + outward rounding: |fl(sum x_i) - sum x_i| <= gamma_n * sum(|x_i|)
        mid_sum = float(np.sum(flat_m, dtype=np.float64))
        abs_sum = float(np.sum(np.abs(flat_m), dtype=np.float64))
        rad_sum = float(np.sum(flat_r, dtype=np.float64))
        nu = float(n) * _UNIT_ROUNDOFF
        gamma_n = (nu / max(1.0 - nu, 0.5)) * 1.01  # conservative factor for binary64
        # Account for rounding when summing radii and abs_sum as well
        total_rad = float(
            _up(
                float(_up(rad_sum * (1.0 + gamma_n)))
                + float(_up(abs_sum * gamma_n))
                + float(_up(n * _MIN_SUBNORMAL))
            )
        )
        lo = float(_down(mid_sum - total_rad))
        hi = float(_up(mid_sum + total_rad))
        return BallScalar(
            lower=lo,
            upper=hi,
            midpoint=mid_sum,
            radius=max(hi - mid_sum, mid_sum - lo, total_rad),
            arithmetic_mode="float64_directed_ball",
        )


def ball_weighted_inner_product(
    weights: FloatArray | BallArray,
    a: FloatArray | BallArray,
    b: FloatArray | BallArray,
    *,
    use_flint: bool = False,
) -> BallScalar:
    """Compute rigorous ball enclosure of ``sum_i weights_i * a_i * b_i``."""
    wb = weights if isinstance(weights, BallArray) else BallArray.exact(weights)
    ab = a if isinstance(a, BallArray) else BallArray.exact(a)
    bb = b if isinstance(b, BallArray) else BallArray.exact(b)
    return (wb * (ab * bb)).sum_scalar(use_flint=use_flint)


__all__ = (
    "ArithmeticMode",
    "BallArray",
    "BallScalar",
    "ball_weighted_inner_product",
    "is_flint_available",
)
