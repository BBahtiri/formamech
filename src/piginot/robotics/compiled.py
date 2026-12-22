"""Compile the inner loops of a control step with Numba when it is installed, else run them as NumPy.

A control step does little arithmetic but many small array operations, and Python spends about a
microsecond on each. Compiled, the same functions leave most of a step's time free, so that even the
step with the most solver work, at a foot strike, stays inside its budget.

There is one source for both ways: a kernel is a plain function of arrays and numbers, written in
the part of NumPy that Numba (BSD-2-Clause) also compiles, and :func:`compiled` decides at import
which of the two it is. Results agree to rounding. Install it with ``pip install
'formamech[realtime]'``; set ``FORMAMECH_COMPILE=0`` to run without it. The first use on a computer
compiles for about half a minute and Numba keeps the outcome on disk for the next time.

Two rules keep that sound:

* Kernels take C-contiguous ``float64`` arrays only. Numba compiles once per kind of argument, and a
  second kind that turns up in the middle of a run would stop it for seconds.
* A kernel calls only kernels of its own file. Numba compiles again when the file of a function
  changed and does not look at the files it calls into, so it would go on running their old code.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Final, ParamSpec, TypeVar

P = ParamSpec("P")
R = TypeVar("R")

_numba: Any = None
if os.environ.get("FORMAMECH_COMPILE", "1") != "0":
    try:
        import numba as _numba  # type: ignore[import-untyped,import-not-found,unused-ignore]  # no stubs
    except ImportError:
        _numba = None

COMPILED: Final[bool] = _numba is not None
"""Whether the kernels of this process are compiled."""


if TYPE_CHECKING:

    def compiled(kernel: Callable[P, R]) -> Callable[P, R]: ...

else:

    def compiled(kernel):
        """``kernel``, compiled on its first call when Numba is there and unchanged otherwise."""
        if not COMPILED:
            return kernel
        try:
            return _numba.njit(cache=True)(kernel)
        except RuntimeError:
            # No folder that the compiled code could be kept in: compile once per process.
            return _numba.njit(kernel)


__all__ = ("COMPILED", "compiled")
