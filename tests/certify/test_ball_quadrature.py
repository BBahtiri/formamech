"""Rigorous outward-rounding verification tests for BallArray & BallScalar (P2-A)."""

from __future__ import annotations

from decimal import Decimal, getcontext

import numpy as np
import pytest

from piginot.certify.ball_quadrature import (
    BallArray,
    ball_weighted_inner_product,
)


def test_ball_arithmetic_encloses_high_precision_catastrophic_cancellation() -> None:
    getcontext().prec = 60
    # Ill-conditioned alternating large-magnitude sum whose exact value is small
    vals = [1.0e12, 1.0, -1.0e12, 1.0 / 3.0, 1.0e-7, -1.0 / 3.0, 2.5e-8]
    # Use exact binary float representations converted to Decimal
    exact_bin = sum(Decimal.from_float(v) for v in vals)

    ball_sum = BallArray.exact(np.array(vals, dtype=np.float64)).sum_scalar()
    assert (
        Decimal.from_float(ball_sum.lower)
        <= exact_bin
        <= Decimal.from_float(ball_sum.upper)
    )
    assert ball_sum.radius > 0.0


def test_ball_operations_enclose_decimal_exact_integrals() -> None:
    getcontext().prec = 60
    rng = np.random.default_rng(42)
    w = rng.uniform(1.0e-6, 1.0e2, size=128)
    a = rng.normal(0.0, 10.0, size=128)
    b = rng.normal(0.0, 10.0, size=128)

    exact = sum(
        Decimal.from_float(float(wi))
        * Decimal.from_float(float(ai))
        * Decimal.from_float(float(bi))
        for wi, ai, bi in zip(w, a, b, strict=True)
    )
    res = ball_weighted_inner_product(w, a, b)
    assert Decimal.from_float(res.lower) <= exact <= Decimal.from_float(res.upper)


def test_ball_division_by_zero_enclosing_interval_raises() -> None:
    a = BallArray.exact(np.array([1.0]))
    zero_box = BallArray.from_bounds(np.array([-1.0e-9]), np.array([1.0e-9]))
    with pytest.raises(ZeroDivisionError):
        _ = a / zero_box


def test_ball_scalar_and_array_arithmetic_and_validation_guards() -> None:
    from piginot.certify.ball_quadrature import BallScalar, is_flint_available

    assert isinstance(is_flint_available(), bool)

    s = BallScalar(lower=1.0, upper=2.0, midpoint=1.5, radius=0.5)
    assert s.contains(1.5)
    assert not s.contains(2.5)
    assert s.document()["midpoint"] == 1.5

    with pytest.raises(ValueError, match="finite"):
        BallScalar(lower=float("nan"), upper=1.0, midpoint=0.5, radius=0.5)
    with pytest.raises(ValueError, match="invalid BallScalar"):
        BallScalar(lower=2.0, upper=1.0, midpoint=1.5, radius=0.5)
    with pytest.raises(ValueError, match="nonnegative"):
        BallScalar(lower=1.0, upper=2.0, midpoint=1.5, radius=-0.1)

    with pytest.raises(ValueError, match="shape"):
        BallArray(np.zeros(2), np.zeros(3))
    with pytest.raises(ValueError, match="finite"):
        BallArray(np.array([float("inf")]), np.array([0.0]))
    with pytest.raises(ValueError, match="nonnegative"):
        BallArray(np.array([1.0]), np.array([-1.0]))
    with pytest.raises(ValueError, match="lower <= upper"):
        BallArray.from_bounds(np.array([2.0]), np.array([1.0]))

    x = BallArray.exact(np.array([4.0, 9.0]))
    assert x.shape == (2,)
    r_add = 2.0 + x
    r_sub = 10.0 - x
    r_mul = 3.0 * x
    assert np.all(r_add.lower <= np.array([6.0, 11.0]))
    assert np.all(r_add.upper >= np.array([6.0, 11.0]))
    assert np.all(r_sub.lower <= np.array([6.0, 1.0]))
    assert np.all(r_sub.upper >= np.array([6.0, 1.0]))
    assert np.all(r_mul.lower <= np.array([12.0, 27.0]))
    assert np.all(r_mul.upper >= np.array([12.0, 27.0]))

    sq = x.sqrt()
    assert np.all(sq.lower <= np.array([2.0, 3.0]))
    assert np.all(sq.upper >= np.array([2.0, 3.0]))
    with pytest.raises(ValueError, match="upper bound >= 0"):
        BallArray.exact(np.array([-1.0])).sqrt()

    empty_sum = BallArray.exact(np.array([], dtype=np.float64)).sum_scalar()
    assert empty_sum.midpoint == 0.0 and empty_sum.radius == 0.0
