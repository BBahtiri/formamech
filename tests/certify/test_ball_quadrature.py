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
