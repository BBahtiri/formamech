"""A field on fixed nodes as a smooth function of a few numbers, learned from examples.

The examples are written in their own main shapes (proper orthogonal decomposition), of
which a dozen usually carry everything, and how much of each shape is there is found by
Gaussian process regression over the numbers. A few dozen examples are enough for that, it
is fitted in about a second on a laptop, and it knows how sure it is.

:class:`FieldInterpolation` is the plain alternative that it has to beat: it goes through every
example and has no shapes and no length scales to learn.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping
from dataclasses import dataclass, fields
from functools import cached_property
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import RBFInterpolator  # type: ignore[import-untyped]
from scipy.linalg import (  # type: ignore[import-untyped]
    cho_factor,
    cho_solve,
    solve_triangular,
)
from scipy.optimize import minimize  # type: ignore[import-untyped]

FloatArray = NDArray[np.float64]

#: Share of the variation between the examples that the main shapes leave out.
_LEFT_OUT: Final = 1.0e-7
_MOST_SHAPES: Final = 40
#: The length scales are found on this many examples, and then used with all of them.
_EXAMPLES_FOR_SCALES: Final = 150
#: Up to so many inputs, short and long scales are tried in every combination.
_TRIED_IN_EVERY_WAY: Final = 3


def _kernel(a: FloatArray, b: FloatArray, lengths: FloatArray) -> FloatArray:
    gap = (a[:, None, :] - b[None, :, :]) / lengths
    return np.asarray(np.exp(-0.5 * np.sum(gap * gap, axis=2)))


def _trend(x: FloatArray) -> FloatArray:
    return np.concatenate((np.ones((len(x), 1)), x), axis=1)


@dataclass(frozen=True, slots=True, eq=False)
class FieldRegression:
    """``field(x) = mean + (trend(x) @ slopes + kernel(x, inputs) @ weights) @ shapes``."""

    inputs: FloatArray  # (n, d)
    lengths: FloatArray  # (d,) how far along each input the field stays alike
    noise: FloatArray  # () share of the variance that is not smooth
    slopes: FloatArray  # (1 + d, r)
    weights: FloatArray  # (n, r)
    spread: FloatArray  # (r,) standard deviation of what the trend does not explain
    mean: FloatArray  # (m,)
    shapes: FloatArray  # (r, m), orthonormal

    @classmethod
    def fit(cls, inputs: FloatArray, fields_seen: FloatArray) -> FieldRegression:
        """Learn from ``n`` examples: inputs ``(n, d)`` about -1 to 1, fields ``(n, m)``."""
        x = np.asarray(inputs, dtype=np.float64)
        if len(x) < x.shape[1] + 3:
            raise ValueError(
                f"{len(x)} examples are too few to learn from {x.shape[1]} inputs"
            )
        mean = np.asarray(np.mean(fields_seen, axis=0))
        left, size, shapes = np.linalg.svd(fields_seen - mean, full_matrices=False)
        share = np.cumsum(size**2) / max(float(np.sum(size**2)), 1.0e-300)
        count = min(
            int(np.searchsorted(share, 1.0 - _LEFT_OUT)) + 1, _MOST_SHAPES, len(size)
        )
        amount = left[:, :count] * size[:count]
        scale = np.maximum(np.std(amount, axis=0), 1.0e-300)
        some = slice(0, _EXAMPLES_FOR_SCALES)
        lengths, noise = _likely_scales(x[some], (amount / scale)[some], scale**2)
        factor = cho_factor(_noisy(x, lengths, noise), lower=True)
        trend = _trend(x)
        slopes = _slopes(factor, trend, amount)
        rest = amount - trend @ slopes
        weights = np.asarray(cho_solve(factor, rest))
        spread = np.sqrt(np.maximum(np.mean(rest * weights, axis=0), 0.0))
        return cls(
            inputs=x,
            lengths=lengths,
            noise=np.asarray(noise),
            slopes=slopes,
            weights=weights,
            spread=spread,
            mean=mean,
            shapes=np.asarray(shapes[:count]),
        )

    def __call__(self, x: FloatArray) -> FloatArray:
        """The field for one set of inputs."""
        at = np.asarray(x, dtype=np.float64).reshape(1, -1)
        amount = _trend(at) @ self.slopes + (
            _kernel(at, self.inputs, self.lengths) @ self.weights
        )
        return np.asarray(self.mean + (amount @ self.shapes)[0])

    def expected_error(self, x: FloatArray) -> float:
        """How far off the field for ``x`` is likely to be, relative to its size."""
        at = np.asarray(x, dtype=np.float64).reshape(1, -1)
        near = _kernel(at, self.inputs, self.lengths)[0]
        k = _noisy(self.inputs, self.lengths, float(self.noise))
        trend = _trend(self.inputs)
        solved = np.linalg.solve(k, np.column_stack((near, trend)))
        gap = _trend(at)[0] - trend.T @ solved[:, 0]
        unsure = (
            1.0
            + float(self.noise)
            - near @ solved[:, 0]
            + gap @ np.linalg.solve(trend.T @ solved[:, 1:], gap)
        )
        # The trend was fitted to the same examples that the spread was taken from.
        n, terms = trend.shape
        off = math.sqrt(max(float(unsure), 0.0) * n / (n - terms)) * float(
            np.linalg.norm(self.spread)
        )
        return off / max(float(np.linalg.norm(self(x))), 1.0e-300)

    def left_one_out(self) -> FloatArray:
        """Relative error on each example when it is predicted from the others."""
        k = _noisy(self.inputs, self.lengths, float(self.noise))
        inverse = np.linalg.inv(k)
        trend = _trend(self.inputs)
        by_trend = inverse @ trend
        inner = inverse - by_trend @ np.linalg.solve(trend.T @ by_trend, by_trend.T)
        amount = trend @ self.slopes + k @ self.weights
        missed = np.linalg.norm(inner @ amount / np.diag(inner)[:, None], axis=1)
        size = np.linalg.norm(self.mean + amount @ self.shapes, axis=1)
        return np.asarray(missed / np.maximum(size, 1.0e-300))

    def arrays(self) -> dict[str, FloatArray]:
        """Everything it consists of, by name."""
        return {f.name: np.asarray(getattr(self, f.name)) for f in fields(self)}

    @classmethod
    def from_arrays(cls, arrays: Mapping[str, FloatArray]) -> FieldRegression:
        return cls(
            **{f.name: np.asarray(arrays[f.name], np.float64) for f in fields(cls)}
        )


@dataclass(frozen=True, eq=False)
class FieldInterpolation:
    """A thin-plate spline with a linear trend through every example.

    A part that responds linearly to its inputs is exact. It can stand wherever a
    :class:`FieldRegression` does.
    """

    inputs: FloatArray  # (n, d)
    fields: FloatArray  # (n, m)

    @classmethod
    def fit(cls, inputs: FloatArray, fields_seen: FloatArray) -> FieldInterpolation:
        x = np.asarray(inputs, dtype=np.float64)
        if len(x) < x.shape[1] + 3:
            raise ValueError(
                f"{len(x)} examples are too few to interpolate between in "
                f"{x.shape[1]} inputs"
            )
        return cls(inputs=x, fields=np.asarray(fields_seen, dtype=np.float64))

    def __call__(self, x: FloatArray) -> FloatArray:
        """The field for one set of inputs."""
        at = np.asarray(x, dtype=np.float64).reshape(1, -1)
        return np.asarray(self._spline(at)[0])

    def expected_error(self, x: FloatArray) -> float:
        """How far off a field is likely to be, relative to its size. The same everywhere."""
        return self._typical_error

    def left_one_out(self) -> FloatArray:
        """Relative error on each example when it is predicted from the others."""
        missed = []
        for i, seen in enumerate(self.fields):
            others = np.arange(len(self.fields)) != i
            said = _thin_plate(self.inputs[others], self.fields[others])(
                self.inputs[i : i + 1]
            )[0]
            size = max(float(np.linalg.norm(said)), 1.0e-300)
            missed.append(float(np.linalg.norm(said - seen)) / size)
        return np.asarray(missed)

    def arrays(self) -> dict[str, FloatArray]:
        """Everything it consists of, by name."""
        return {f.name: np.asarray(getattr(self, f.name)) for f in fields(self)}

    @classmethod
    def from_arrays(cls, arrays: Mapping[str, FloatArray]) -> FieldInterpolation:
        return cls(
            **{f.name: np.asarray(arrays[f.name], np.float64) for f in fields(cls)}
        )

    @cached_property
    def _spline(self) -> Any:
        return _thin_plate(self.inputs, self.fields)

    @cached_property
    def _typical_error(self) -> float:
        return float(np.median(self.left_one_out()))


def _thin_plate(x: FloatArray, values: FloatArray) -> Any:
    return RBFInterpolator(x, values, kernel="thin_plate_spline", degree=1)


def _noisy(x: FloatArray, lengths: FloatArray, noise: float) -> FloatArray:
    return _kernel(x, x, lengths) + (noise + 1.0e-12) * np.eye(len(x))


def _slopes(factor: object, trend: FloatArray, amount: FloatArray) -> FloatArray:
    lower = np.tril(factor[0])  # type: ignore[index]
    a = solve_triangular(lower, trend, lower=True)
    b = solve_triangular(lower, amount, lower=True)
    return np.asarray(np.linalg.lstsq(a, b, rcond=None)[0])


def _likely_scales(
    x: FloatArray, amount: FloatArray, importance: FloatArray
) -> tuple[FloatArray, float]:
    """Length scales and noise that make the examples most likely.

    One set for all shapes, each counting by how much it moves the field.
    """
    n, d = x.shape
    trend = _trend(x)
    share = importance / float(np.sum(importance))

    def unlikely(p: FloatArray) -> float:
        k = _noisy(x, np.exp(p[:-1]), math.exp(p[-1]))
        try:
            factor = cho_factor(k, lower=True)
        except np.linalg.LinAlgError:
            return 1.0e25
        rest = amount - trend @ _slopes(factor, trend, amount)
        variance = np.mean(rest * cho_solve(factor, rest), axis=0)
        return float(
            n * np.sum(share * np.log(np.maximum(variance, 1.0e-300)))
            + 2.0 * np.sum(np.log(np.diag(factor[0])))
        )

    bounds = [(math.log(0.1), math.log(50.0))] * d + [(math.log(1e-10), math.log(0.1))]
    # With few inputs one can be far smoother than another, and then a start with all
    # lengths alike may end beside the best one.
    starts = (
        itertools.product((0.7, 3.0), repeat=d)
        if d <= _TRIED_IN_EVERY_WAY
        else ((first,) * d for first in (0.7, 3.0))
    )
    found = [
        minimize(
            unlikely,
            np.append(np.log(first), math.log(1.0e-6)),
            method="L-BFGS-B",
            bounds=bounds,
        )
        for first in starts
    ]
    best = min(found, key=lambda r: float(r.fun)).x
    return np.asarray(np.exp(best[:-1])), math.exp(float(best[-1]))


__all__ = ("FieldInterpolation", "FieldRegression")
