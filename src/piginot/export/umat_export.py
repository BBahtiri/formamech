"""Abaqus and CalculiX ``UMAT`` export of a polyconvex neural material (PANN).

A :class:`~piginot.materials.neural_polyconvex.PolyconvexNeuralMaterial` is a strain-energy
density ``W(I1, I2, J)`` built from a small input-convex network. This module writes that
network as a self-contained free-form Fortran 90 user material (``.f90``) for 3D solid
elements, so a material identified in FormaMech can be used in the solver of record:

* the weights are embedded as ``DATA`` statements (the non-negative effective weights,
  after the softplus reparameterisation, in float64), so ``PROPS`` carries nothing and the
  file is the material;
* the value, gradient and Hessian of ``W`` with respect to ``(I1, I2, J)`` come from one
  exact forward-mode pass through the network, so the first Piola stress and the first
  elasticity tensor are analytic, with no finite differences and no autograd at run time;
* for the ``abaqus`` target the stress returned in ``STRESS`` is the Cauchy stress
  ``sigma = P F^T / J`` in Abaqus Voigt order (11, 22, 33, 12, 13, 23), and ``DDSDDE`` is the
  Abaqus finite-strain Jacobian, the Jaumann rate of the Kirchhoff stress divided by ``J``,
  with engineering shear strains in the columns;
* for the ``calculix`` target both are expressed in the corotational frame, ``R^T sigma R``
  and the tangent rotated the same way, where ``F = R U``: see below;
* an inadmissible deformation (``J <= 0``) or a non-finite result asks the solver to cut the
  increment back through ``PNEWDT`` instead of returning a stress.

The numbers are in the units of the material: a material identified in MPa and mm is an
N-mm-MPa material, and the model's mesh must use the same system.

Why two targets: Abaqus stores the Cauchy stress of a solid element in the fixed global basis and
rotates it before the call, so a routine that computes ``sigma`` from ``DFGRD1`` returns the spatial
stress. CalculiX's nonlinear Abaqus adapter (``ABAQUSNL``, ``umat_abaqusnl.f``) instead hands the
routine the corotational Cauchy stress ``R^T sigma R`` and turns what comes back into a second
Piola-Kirchhoff stress with ``S = J U^-1 s' U^-T``, which its solver then pushes forward with
``F = R U``. A routine that returns the spatial stress is therefore rotated twice: the result is
right for a pure stretch (``R = I``) and wrong as soon as the deformation contains a rotation.
The ``calculix`` target rotates ``STRESS`` and ``DDSDDE`` back with ``R`` from a polar
decomposition of ``DFGRD1`` so that the two rotations cancel.

:func:`verify_umat_parity` compiles the generated file with ``gfortran`` and compares it
with the PyTorch material at random deformations. That is a material-point check of the
generated code. It is not a run inside Abaqus or CalculiX, and it is not an experimental
validation of the material (ASME V&V 10: numerical verification only). The ``calculix`` target
has been run in CalculiX separately, see ``scripts/verify_umat_calculix.py``.
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np
import torch
from numpy.typing import NDArray

from piginot.contracts.canonical import canonical_json_bytes
from piginot.materials.neural_polyconvex import PolyconvexNeuralMaterial

FloatArray = NDArray[np.float64]

UMAT_EXPORT_SCHEMA: Final = "formamech.umat-export-v1"
UMAT_ROUTINE: Final = "umat"
_HELPER_ROUTINE: Final = "fm_pann_derivs"
_POLAR_ROUTINE: Final = "fm_pann_polar"
#: ``abaqus``: spatial Cauchy stress (Abaqus convention). ``calculix``: corotational Cauchy stress
#: ``R^T sigma R``, the frame CalculiX's ``ABAQUSNL`` adapter expects.
UMAT_TARGETS: Final = ("abaqus", "calculix")
DEFAULT_TARGET: Final = "abaqus"
_NAME_RE: Final = re.compile(r"[^A-Za-z0-9_]")
_MAX_PER_LINE: Final = 4
SCOPE_NOTE: Final = (
    "Material-point agreement between the generated Fortran and the PyTorch material. "
    "Not a run inside Abaqus or CalculiX and not an experimental validation."
)

# Default tolerances of the material-point check. The stress is analytic in both codes, so
# it must agree to round-off. The tangent is compared with a central difference of the
# PyTorch Kirchhoff stress, whose own truncation error sets the floor.
DEFAULT_STRESS_TOLERANCE: Final = 1.0e-9
DEFAULT_TANGENT_TOLERANCE: Final = 1.0e-6
# The corotational output of the calculix target must not change when the whole body is rotated, F -> Q F.
DEFAULT_OBJECTIVITY_TOLERANCE: Final = 1.0e-9


def _d(value: float) -> str:
    """Fortran double-precision literal that round-trips the float64 ``value``."""
    if not math.isfinite(value):
        raise ValueError("cannot embed a non-finite weight in a UMAT")
    return f"{value:.17e}".replace("e", "d")


def _ident(name: str) -> str:
    """A Fortran-safe identifier stem from ``name``."""
    stem = _NAME_RE.sub("_", name).strip("_") or "pann"
    return stem if stem[0].isalpha() else f"m_{stem}"


def _data_columns(
    lines: list[str], array: str, matrix: Sequence[Sequence[float]]
) -> None:
    """``DATA`` statements that fill ``array(:, j)`` column by column (rows, columns)."""
    n_rows = len(matrix)
    n_cols = len(matrix[0]) if n_rows else 0
    for j in range(n_cols):
        _data_vector(lines, f"{array}(1:{n_rows},{j + 1})", [row[j] for row in matrix])


def _data_vector(lines: list[str], target: str, values: Sequence[float]) -> None:
    literals = [_d(float(v)) for v in values]
    chunks = [
        literals[k : k + _MAX_PER_LINE] for k in range(0, len(literals), _MAX_PER_LINE)
    ]
    lines.append(f"  data {target} / &")
    for idx, chunk in enumerate(chunks):
        tail = ", &" if idx < len(chunks) - 1 else " /"
        lines.append("    " + ", ".join(chunk) + tail)


def _weights(material: PolyconvexNeuralMaterial) -> dict[str, Any]:
    """Effective (non-negative) float64 weights and constants of ``material``."""
    cpu = torch.device("cpu")
    # The positive-weight helper is the one place the softplus reparameterisation is
    # applied, so using it keeps the export identical to the PyTorch forward pass.
    w0, wz, wx, w_out, wx_out, mu, kappa = material._positive_weights(device=cpu)
    y0, grad0 = material._icnn_origin_value_and_grad(w0, wz, wx, w_out, wx_out)
    basis = material.config.invariant_basis
    n0 = (
        0.0
        if basis == "isochoric_polyconvex"
        else float(2.0 * grad0[0].detach() + 4.0 * grad0[1].detach())
    )
    return {
        "w0": w0.detach().numpy().astype(np.float64),
        "b0": material.b0.detach().cpu().numpy().astype(np.float64),
        "wz": [t.detach().numpy().astype(np.float64) for t in wz],
        "wx": [t.detach().numpy().astype(np.float64) for t in wx],
        "bh": [
            p.detach().cpu().numpy().astype(np.float64) for p in material.hidden_biases
        ],
        "w_out": w_out.detach().numpy().astype(np.float64),
        "wx_out": wx_out.detach().numpy().astype(np.float64),
        "mu": float(mu.detach()),
        "kappa": float(kappa.detach()),
        "y0": float(y0.detach()),
        "n0": n0,
        "beta": float(material.config.softplus_beta),
    }


def _feature_map(basis: str) -> list[str]:
    """Fortran that fills ``x``, ``dx`` and ``d2x`` (derivatives w.r.t. ``s = (I1, I2, J)``)
    and, for the isochoric basis, ``ib1``/``dib1``/``d2ib1`` used by the energy terms."""
    if basis == "coupled":
        return [
            "  x(1) = s(1) - 3.0_dp",
            "  dx(1,1) = 1.0_dp",
            "  x(2) = s(2) - 3.0_dp",
            "  dx(2,2) = 1.0_dp",
            "  x(3) = s(3) + 1.0_dp / s(3) - 2.0_dp",
            "  dx(3,3) = 1.0_dp - 1.0_dp / s(3)**2",
            "  d2x(3,3,3) = 2.0_dp / s(3)**3",
        ]
    return [
        "  jm23 = s(3)**(-2.0_dp / 3.0_dp)",
        "  jm53 = s(3)**(-5.0_dp / 3.0_dp)",
        "  jm83 = s(3)**(-8.0_dp / 3.0_dp)",
        "  jm43 = s(3)**(-4.0_dp / 3.0_dp)",
        "  jm73 = s(3)**(-7.0_dp / 3.0_dp)",
        "  jm103 = s(3)**(-10.0_dp / 3.0_dp)",
        "  ib1 = s(1) * jm23",
        "  dib1(1) = jm23",
        "  dib1(3) = -2.0_dp / 3.0_dp * s(1) * jm53",
        "  d2ib1(1,3) = -2.0_dp / 3.0_dp * jm53",
        "  d2ib1(3,1) = d2ib1(1,3)",
        "  d2ib1(3,3) = 10.0_dp / 9.0_dp * s(1) * jm83",
        "  ib2 = max(s(2) * jm43, 1.0d-12)",
        "  dib2(2) = jm43",
        "  dib2(3) = -4.0_dp / 3.0_dp * s(2) * jm73",
        "  d2ib2(2,3) = -4.0_dp / 3.0_dp * jm73",
        "  d2ib2(3,2) = d2ib2(2,3)",
        "  d2ib2(3,3) = 28.0_dp / 9.0_dp * s(2) * jm103",
        "  ! x1 = I1bar - 3, x2 = x1**2, x3 = I2bar**1.5 - 3**1.5, x4 = J + 1/J - 2, x5 = (J-1)**2",
        "  x(1) = ib1 - 3.0_dp",
        "  dx(1,:) = dib1",
        "  d2x(1,:,:) = d2ib1",
        "  x(2) = x(1)**2",
        "  dx(2,:) = 2.0_dp * x(1) * dib1",
        "  do k = 1, 3",
        "    do m = 1, 3",
        "      d2x(2,k,m) = 2.0_dp * dib1(k) * dib1(m) + 2.0_dp * x(1) * d2ib1(k,m)",
        "    end do",
        "  end do",
        "  x(3) = ib2**1.5_dp - 3.0_dp**1.5_dp",
        "  dx(3,:) = 1.5_dp * sqrt(ib2) * dib2",
        "  do k = 1, 3",
        "    do m = 1, 3",
        "      d2x(3,k,m) = 0.75_dp / sqrt(ib2) * dib2(k) * dib2(m) &",
        "                   + 1.5_dp * sqrt(ib2) * d2ib2(k,m)",
        "    end do",
        "  end do",
        "  x(4) = s(3) + 1.0_dp / s(3) - 2.0_dp",
        "  dx(4,3) = 1.0_dp - 1.0_dp / s(3)**2",
        "  d2x(4,3,3) = 2.0_dp / s(3)**3",
        "  x(5) = (s(3) - 1.0_dp)**2",
        "  dx(5,3) = 2.0_dp * (s(3) - 1.0_dp)",
        "  d2x(5,3,3) = 2.0_dp",
    ]


def _layer_block(
    index: int, n_cur: int, n_prev: int | None, w_in: str, w_prev: str | None, b: str
) -> list[str]:
    """Forward-mode value / gradient / Hessian propagation through hidden layer ``index``."""
    lines = [
        f"  ! hidden layer {index}",
        f"  do p = 1, {n_cur}",
        f"    a = {b}(p)",
        "    ga = 0.0_dp",
        "    ha = 0.0_dp",
    ]
    if n_prev is not None and w_prev is not None:
        lines += [
            f"    do q = 1, {n_prev}",
            f"      a = a + {w_prev}(p,q) * z{index - 1}(q)",
            f"      ga(:) = ga(:) + {w_prev}(p,q) * gz{index - 1}(q,:)",
            f"      ha(:,:) = ha(:,:) + {w_prev}(p,q) * hz{index - 1}(q,:,:)",
            "    end do",
        ]
    lines += [
        "    do i = 1, nin",
        f"      a = a + {w_in}(p,i) * x(i)",
        f"      ga(:) = ga(:) + {w_in}(p,i) * dx(i,:)",
        f"      ha(:,:) = ha(:,:) + {w_in}(p,i) * d2x(i,:,:)",
        "    end do",
        "    t = beta * a",
        "    if (t >= 0.0_dp) then",
        "      d1 = 1.0_dp / (1.0_dp + exp(-t))",
        "    else",
        "      d1 = exp(t) / (1.0_dp + exp(t))",
        "    end if",
        "    d2 = beta * d1 * (1.0_dp - d1)",
        f"    z{index}(p) = (max(t, 0.0_dp) + log(1.0_dp + exp(-abs(t))) - ln2) / beta",
        f"    gz{index}(p,:) = d1 * ga(:)",
        "    do k = 1, 3",
        "      do m = 1, 3",
        f"        hz{index}(p,k,m) = d2 * ga(k) * ga(m) + d1 * ha(k,m)",
        "      end do",
        "    end do",
        "  end do",
    ]
    return lines


def _helper_source(weights: dict[str, Any], basis: str) -> list[str]:
    """The ``fm_pann_derivs`` subroutine: ``W`` and its gradient / Hessian in ``(I1, I2, J)``."""
    hidden = [int(weights["w0"].shape[0])] + [int(t.shape[0]) for t in weights["wz"]]
    nin = int(weights["w0"].shape[1])
    n_layers = len(hidden)
    lines: list[str] = [
        f"recursive subroutine {_HELPER_ROUTINE}(s, w, g, hess)",
        "  implicit none",
        "  integer, parameter :: dp = kind(1.0d0)",
        f"  integer, parameter :: nin = {nin}",
    ]
    for li, h in enumerate(hidden):
        lines.append(f"  integer, parameter :: h{li} = {h}")
    lines += [
        "  real(dp), intent(in) :: s(3)",
        "  real(dp), intent(out) :: w, g(3), hess(3,3)",
        f"  real(dp), parameter :: beta = {_d(weights['beta'])}",
        "  real(dp), parameter :: ln2 = 0.693147180559945309417232121458d0",
        "  integer :: i, k, m, p, q",
        "  real(dp) :: a, t, d1, d2, ga(3), ha(3,3), x(nin), dx(nin,3), d2x(nin,3,3)",
        "  real(dp) :: y, gy(3), hy(3,3), logj",
    ]
    if basis == "isochoric_polyconvex":
        lines.append(
            "  real(dp) :: jm23, jm53, jm83, jm43, jm73, jm103, ib1, dib1(3), d2ib1(3,3), "
            "ib2, dib2(3), d2ib2(3,3)"
        )
    for li in range(n_layers):
        lines.append(f"  real(dp) :: z{li}(h{li}), gz{li}(h{li},3), hz{li}(h{li},3,3)")
    # Weights: DATA-initialised, so they are static and read-only.
    lines.append("  real(dp) :: w0(h0,nin), b0(h0)")
    for li in range(1, n_layers):
        lines.append(
            f"  real(dp) :: wz{li}(h{li},h{li - 1}), wx{li}(h{li},nin), bh{li}(h{li})"
        )
    lines.append(f"  real(dp) :: wout(h{n_layers - 1}), wxout(nin)")
    _data_columns(lines, "w0", weights["w0"].tolist())
    _data_vector(lines, "b0", weights["b0"].tolist())
    for li in range(1, n_layers):
        _data_columns(lines, f"wz{li}", weights["wz"][li - 1].tolist())
        _data_columns(lines, f"wx{li}", weights["wx"][li - 1].tolist())
        _data_vector(lines, f"bh{li}", weights["bh"][li - 1].tolist())
    _data_vector(lines, "wout", weights["w_out"].tolist())
    _data_vector(lines, "wxout", weights["wx_out"].tolist())

    lines += [
        "",
        "  x = 0.0_dp",
        "  dx = 0.0_dp",
        "  d2x = 0.0_dp",
    ]
    if basis == "isochoric_polyconvex":
        lines += [
            "  dib1 = 0.0_dp",
            "  d2ib1 = 0.0_dp",
            "  dib2 = 0.0_dp",
            "  d2ib2 = 0.0_dp",
        ]
    lines += _feature_map(basis)
    lines += _layer_block(0, hidden[0], None, "w0", None, "b0")
    for li in range(1, n_layers):
        lines += _layer_block(
            li, hidden[li], hidden[li - 1], f"wx{li}", f"wz{li}", f"bh{li}"
        )
    last = n_layers - 1
    lines += [
        "  ! output: y = wout . z + wxout . x",
        "  y = 0.0_dp",
        "  gy = 0.0_dp",
        "  hy = 0.0_dp",
        f"  do p = 1, h{last}",
        f"    y = y + wout(p) * z{last}(p)",
        f"    gy(:) = gy(:) + wout(p) * gz{last}(p,:)",
        f"    hy(:,:) = hy(:,:) + wout(p) * hz{last}(p,:,:)",
        "  end do",
        "  do i = 1, nin",
        "    y = y + wxout(i) * x(i)",
        "    gy(:) = gy(:) + wxout(i) * dx(i,:)",
        "    hy(:,:) = hy(:,:) + wxout(i) * d2x(i,:,:)",
        "  end do",
        f"  y = y - ({_d(weights['y0'])})",
        "  logj = log(s(3))",
        f"  ! {basis} energy",
    ]
    mu, kappa, n0 = weights["mu"], weights["kappa"], weights["n0"]
    if basis == "coupled":
        lines += [
            f"  w = y - ({_d(n0)}) * logj + 0.5_dp * ({_d(mu)}) * (s(1) - 3.0_dp - 2.0_dp * logj) &",
            f"      + 0.25_dp * ({_d(kappa)}) * (s(3)**2 - 1.0_dp - 2.0_dp * logj)",
            "  g = gy",
            f"  g(1) = g(1) + 0.5_dp * ({_d(mu)})",
            f"  g(3) = g(3) - ({_d(n0)}) / s(3) - ({_d(mu)}) / s(3) &",
            f"         + 0.5_dp * ({_d(kappa)}) * (s(3) - 1.0_dp / s(3))",
            "  hess = hy",
            f"  hess(3,3) = hess(3,3) + (({_d(n0)}) + ({_d(mu)})) / s(3)**2 &",
            f"              + 0.5_dp * ({_d(kappa)}) * (1.0_dp + 1.0_dp / s(3)**2)",
        ]
    else:
        lines += [
            f"  w = y + 0.5_dp * ({_d(mu)}) * (ib1 - 3.0_dp) &",
            f"      + 0.25_dp * ({_d(kappa)}) * (s(3)**2 - 1.0_dp - 2.0_dp * logj)",
            f"  g = gy + 0.5_dp * ({_d(mu)}) * dib1",
            f"  g(3) = g(3) + 0.5_dp * ({_d(kappa)}) * (s(3) - 1.0_dp / s(3))",
            f"  hess = hy + 0.5_dp * ({_d(mu)}) * d2ib1",
            f"  hess(3,3) = hess(3,3) + 0.5_dp * ({_d(kappa)}) * (1.0_dp + 1.0_dp / s(3)**2)",
        ]
    lines += ["end subroutine " + _HELPER_ROUTINE, ""]
    return lines


_UMAT_BODY_HEAD: Final[tuple[str, ...]] = (
    "subroutine umat(stress, statev, ddsdde, sse, spd, scd, rpl, ddsddt, drplde, drpldt, &",
    "                stran, dstran, time, dtime, temp, dtemp, predef, dpred, cmname, ndi, nshr, &",
    "                ntens, nstatv, props, nprops, coords, drot, pnewdt, celent, dfgrd0, dfgrd1, &",
    "                noel, npt, layer, kspt, kstep, kinc)",
    "  implicit none",
    "  integer, parameter :: dp = kind(1.0d0)",
    "  integer, intent(in) :: ndi, nshr, ntens, nstatv, nprops, noel, npt, layer, kspt, kstep, kinc",
    "  character(len=80), intent(in) :: cmname",
    "  real(dp), intent(inout) :: stress(ntens), statev(nstatv), ddsdde(ntens,ntens)",
    "  real(dp), intent(inout) :: sse, spd, scd, rpl, ddsddt(ntens), drplde(ntens), drpldt",
    "  real(dp), intent(in) :: stran(ntens), dstran(ntens), time(2), dtime, temp, dtemp",
    "  real(dp), intent(in) :: predef(1), dpred(1), props(nprops), coords(3), drot(3,3), celent",
    "  real(dp), intent(in) :: dfgrd0(3,3), dfgrd1(3,3)",
    "  real(dp), intent(inout) :: pnewdt",
    "  integer, parameter :: vi(6) = (/ 1, 2, 3, 1, 1, 2 /)",
    "  integer, parameter :: vj(6) = (/ 1, 2, 3, 2, 3, 3 /)",
    "  integer :: i, j, k, l, m, n, r, cc",
    "  real(dp) :: f(3,3), finv(3,3), cmat(3,3), bmat(3,3), fc(3,3), detj, s(3), w, g(3), hh(3,3)",
    "  real(dp) :: di(3,3,3), p(3,3), a(3,3,3,3), tau(3,3), y(3,3,3,3), c4(3,3,3,3)",
    "  real(dp) :: i1, delta(3,3), val",
    "",
    "  if (ntens /= 6 .or. ndi /= 3) then",
    "    ! Only 3D solid elements are supported (no plane stress, shell or beam sections).",
    "    pnewdt = 0.25_dp",
    "    return",
    "  end if",
    "  f = dfgrd1",
    "  detj = f(1,1) * (f(2,2) * f(3,3) - f(2,3) * f(3,2)) &",
    "       - f(1,2) * (f(2,1) * f(3,3) - f(2,3) * f(3,1)) &",
    "       + f(1,3) * (f(2,1) * f(3,2) - f(2,2) * f(3,1))",
    "  if (.not. (detj > 1.0d-12)) then",
    "    ! Inadmissible deformation: ask the solver for a smaller increment.",
    "    stress = 0.0_dp",
    "    ddsdde = 0.0_dp",
    "    pnewdt = 0.25_dp",
    "    return",
    "  end if",
    "  finv(1,1) = (f(2,2) * f(3,3) - f(2,3) * f(3,2)) / detj",
    "  finv(1,2) = (f(1,3) * f(3,2) - f(1,2) * f(3,3)) / detj",
    "  finv(1,3) = (f(1,2) * f(2,3) - f(1,3) * f(2,2)) / detj",
    "  finv(2,1) = (f(2,3) * f(3,1) - f(2,1) * f(3,3)) / detj",
    "  finv(2,2) = (f(1,1) * f(3,3) - f(1,3) * f(3,1)) / detj",
    "  finv(2,3) = (f(1,3) * f(2,1) - f(1,1) * f(2,3)) / detj",
    "  finv(3,1) = (f(2,1) * f(3,2) - f(2,2) * f(3,1)) / detj",
    "  finv(3,2) = (f(1,2) * f(3,1) - f(1,1) * f(3,2)) / detj",
    "  finv(3,3) = (f(1,1) * f(2,2) - f(1,2) * f(2,1)) / detj",
    "  delta = 0.0_dp",
    "  delta(1,1) = 1.0_dp",
    "  delta(2,2) = 1.0_dp",
    "  delta(3,3) = 1.0_dp",
    "  do i = 1, 3",
    "    do j = 1, 3",
    "      cmat(i,j) = f(1,i) * f(1,j) + f(2,i) * f(2,j) + f(3,i) * f(3,j)",
    "      bmat(i,j) = f(i,1) * f(j,1) + f(i,2) * f(j,2) + f(i,3) * f(j,3)",
    "    end do",
    "  end do",
    "  fc = matmul(f, cmat)",
    "  i1 = cmat(1,1) + cmat(2,2) + cmat(3,3)",
    "  s(1) = i1",
    "  s(2) = 0.5_dp * (i1 * i1 - sum(cmat * cmat))",
    "  s(3) = detj",
    f"  call {_HELPER_ROUTINE}(s, w, g, hh)",
    "",
    "  ! di(a,:,:) is d I_a / d F.",
    "  do i = 1, 3",
    "    do j = 1, 3",
    "      di(1,i,j) = 2.0_dp * f(i,j)",
    "      di(2,i,j) = 2.0_dp * (i1 * f(i,j) - fc(i,j))",
    "      di(3,i,j) = detj * finv(j,i)",
    "    end do",
    "  end do",
    "  p = g(1) * di(1,:,:) + g(2) * di(2,:,:) + g(3) * di(3,:,:)",
    "",
    "  ! First elasticity tensor a(i,J,k,L) = d P_iJ / d F_kL.",
    "  do i = 1, 3",
    "    do j = 1, 3",
    "      do k = 1, 3",
    "        do l = 1, 3",
    "          val = 0.0_dp",
    "          do m = 1, 3",
    "            do n = 1, 3",
    "              val = val + hh(m,n) * di(m,i,j) * di(n,k,l)",
    "            end do",
    "          end do",
    "          ! g1 * d2 I1: 2 delta_ik delta_jl",
    "          val = val + g(1) * 2.0_dp * delta(i,k) * delta(j,l)",
    "          ! g2 * d2 I2",
    "          val = val + g(2) * 2.0_dp * (2.0_dp * f(i,j) * f(k,l) + i1 * delta(i,k) * delta(j,l) &",
    "                - delta(i,k) * cmat(l,j) - f(i,l) * f(k,j) - bmat(i,k) * delta(j,l))",
    "          ! g3 * d2 J",
    "          val = val + g(3) * detj * (finv(j,i) * finv(l,k) - finv(l,i) * finv(j,k))",
    "          a(i,j,k,l) = val",
    "        end do",
    "      end do",
    "    end do",
    "  end do",
    "",
    "  ! Kirchhoff stress tau = P F^T and the Cauchy stress sigma = tau / J.",
    "  do i = 1, 3",
    "    do j = 1, 3",
    "      tau(i,j) = p(i,1) * f(j,1) + p(i,2) * f(j,2) + p(i,3) * f(j,3)",
    "    end do",
    "  end do",
    "",
    "  ! y(i,j,k,n) = a(i,J,k,L) F_jJ F_nL + delta_jk tau_in: change of tau for F' = (I + eps) F.",
    "  do i = 1, 3",
    "    do j = 1, 3",
    "      do k = 1, 3",
    "        do n = 1, 3",
    "          val = delta(j,k) * tau(i,n)",
    "          do r = 1, 3",
    "            do cc = 1, 3",
    "              val = val + a(i,r,k,cc) * f(j,r) * f(n,cc)",
    "            end do",
    "          end do",
    "          y(i,j,k,n) = val",
    "        end do",
    "      end do",
    "    end do",
    "  end do",
    "  do i = 1, 3",
    "    do j = 1, 3",
    "      do k = 1, 3",
    "        do n = 1, 3",
    "          c4(i,j,k,n) = 0.5_dp * (y(i,j,k,n) + y(i,j,n,k))",
    "        end do",
    "      end do",
    "    end do",
    "  end do",
    "",
)

_UMAT_BODY_TAIL: Final[tuple[str, ...]] = (
    "  do i = 1, 6",
    "    stress(i) = tau(vi(i), vj(i)) / detj",
    "    do j = 1, 6",
    "      ddsdde(i,j) = c4(vi(i), vj(i), vi(j), vj(j)) / detj",
    "    end do",
    "  end do",
    "  if (.not. (maxval(abs(stress)) < huge(1.0_dp)) .or. .not. (maxval(abs(ddsdde)) < huge(1.0_dp))) then",
    "    stress = 0.0_dp",
    "    ddsdde = 0.0_dp",
    "    pnewdt = 0.25_dp",
    "  end if",
    "end subroutine umat",
)


def _polar_source() -> list[str]:
    """Fortran ``fm_pann_polar(f, rr, ok)``: the rotation ``R`` of ``F = R U``.

    Higham's scaled Newton iteration ``R <- (g R + R^-T / g) / 2`` with ``g = sqrt(|R^-1| / |R|)``
    (Frobenius norms). It converges for every non-singular ``F``, needs no eigenvalues, and ``ok``
    is false when it does not settle or the result is not orthogonal, so the caller can ask the
    solver for a smaller increment instead of handing it a wrong rotation.
    """
    inverse = [
        "    rinv(1,1) = (rr(2,2) * rr(3,3) - rr(2,3) * rr(3,2)) / detr",
        "    rinv(1,2) = (rr(1,3) * rr(3,2) - rr(1,2) * rr(3,3)) / detr",
        "    rinv(1,3) = (rr(1,2) * rr(2,3) - rr(1,3) * rr(2,2)) / detr",
        "    rinv(2,1) = (rr(2,3) * rr(3,1) - rr(2,1) * rr(3,3)) / detr",
        "    rinv(2,2) = (rr(1,1) * rr(3,3) - rr(1,3) * rr(3,1)) / detr",
        "    rinv(2,3) = (rr(1,3) * rr(2,1) - rr(1,1) * rr(2,3)) / detr",
        "    rinv(3,1) = (rr(2,1) * rr(3,2) - rr(2,2) * rr(3,1)) / detr",
        "    rinv(3,2) = (rr(1,2) * rr(3,1) - rr(1,1) * rr(3,2)) / detr",
        "    rinv(3,3) = (rr(1,1) * rr(2,2) - rr(1,2) * rr(2,1)) / detr",
    ]
    return [
        f"subroutine {_POLAR_ROUTINE}(f, rr, ok)",
        "  implicit none",
        "  integer, parameter :: dp = kind(1.0d0)",
        "  real(dp), intent(in) :: f(3,3)",
        "  real(dp), intent(out) :: rr(3,3)",
        "  logical, intent(out) :: ok",
        "  real(dp) :: rinv(3,3), rn(3,3), chk(3,3), detr, gam, nr, ni, step",
        "  integer :: it",
        "  ok = .false.",
        "  rr = f",
        "  do it = 1, 100",
        "    detr = rr(1,1) * (rr(2,2) * rr(3,3) - rr(2,3) * rr(3,2)) &",
        "         - rr(1,2) * (rr(2,1) * rr(3,3) - rr(2,3) * rr(3,1)) &",
        "         + rr(1,3) * (rr(2,1) * rr(3,2) - rr(2,2) * rr(3,1))",
        "    if (.not. (abs(detr) > 1.0d-300)) return",
        *inverse,
        "    nr = sqrt(sum(rr * rr))",
        "    ni = sqrt(sum(rinv * rinv))",
        "    gam = sqrt(ni / nr)",
        "    rn = 0.5_dp * (gam * rr + transpose(rinv) / gam)",
        "    step = maxval(abs(rn - rr))",
        "    rr = rn",
        "    if (step < 1.0d-14) then",
        "      chk = matmul(transpose(rr), rr)",
        "      chk(1,1) = chk(1,1) - 1.0_dp",
        "      chk(2,2) = chk(2,2) - 1.0_dp",
        "      chk(3,3) = chk(3,3) - 1.0_dp",
        "      ok = maxval(abs(chk)) < 1.0d-12",
        "      return",
        "    end if",
        "  end do",
        f"end subroutine {_POLAR_ROUTINE}",
        "",
    ]


def _rotate_index_lines(dst: str, src: str, position: int) -> list[str]:
    """Fortran that rotates one index of a fourth-order tensor: ``dst = R^T`` applied at ``position``."""
    out_idx = ["i", "j", "k", "n"]
    src_idx = list(out_idx)
    src_idx[position] = "m"
    return [
        "  do i = 1, 3",
        "    do j = 1, 3",
        "      do k = 1, 3",
        "        do n = 1, 3",
        "          val = 0.0_dp",
        "          do m = 1, 3",
        f"            val = val + rr(m,{out_idx[position]}) * {src}({','.join(src_idx)})",
        "          end do",
        f"          {dst}(i,j,k,n) = val",
        "        end do",
        "      end do",
        "    end do",
        "  end do",
    ]


def _corotational_block() -> list[str]:
    """Fortran that turns ``tau`` and ``c4`` into their corotational form before they are copied out."""
    return [
        "  ! CalculiX target: STRESS and DDSDDE are expressed in the corotational frame, F = R U.",
        "  ! CalculiX's ABAQUSNL adapter rotates them back with R itself, so they must not be rotated twice.",
        f"  call {_POLAR_ROUTINE}(f, rr, polar_ok)",
        "  if (.not. polar_ok) then",
        "    stress = 0.0_dp",
        "    ddsdde = 0.0_dp",
        "    pnewdt = 0.25_dp",
        "    return",
        "  end if",
        "  tau = matmul(transpose(rr), matmul(tau, rr))",
        "  ! c4(i,j,k,n) <- R(m,i) R(l,j) R(r,k) R(c,n) c4(m,l,r,c), one index at a time.",
        *_rotate_index_lines("y", "c4", 0),
        *_rotate_index_lines("c4", "y", 1),
        *_rotate_index_lines("y", "c4", 2),
        *_rotate_index_lines("c4", "y", 3),
    ]


def _umat_body(target: str) -> list[str]:
    head = list(_UMAT_BODY_HEAD)
    if target != "calculix":
        return head + list(_UMAT_BODY_TAIL)
    anchor = "  real(dp) :: i1, delta(3,3), val"
    at = head.index(anchor)
    head[at + 1 : at + 1] = ["  real(dp) :: rr(3,3)", "  logical :: polar_ok"]
    return head + _corotational_block() + list(_UMAT_BODY_TAIL)


def _check_target(target: str) -> str:
    if target not in UMAT_TARGETS:
        raise ValueError(f"target must be one of {UMAT_TARGETS}, got {target!r}")
    return target


def render_umat_source(
    material: PolyconvexNeuralMaterial,
    *,
    name: str = "pann",
    target: str = DEFAULT_TARGET,
) -> str:
    """The free-form Fortran 90 source of ``material`` as an Abaqus-style ``UMAT``.

    ``target="abaqus"`` returns the spatial Cauchy stress. ``target="calculix"`` returns the
    corotational stress CalculiX's ``ABAQUSNL`` adapter expects (see the module docstring).
    """
    if not isinstance(material, PolyconvexNeuralMaterial):
        raise TypeError("material must be a PolyconvexNeuralMaterial")
    _check_target(target)
    basis = material.config.invariant_basis
    weights = _weights(material)
    stem = _ident(name)
    if target == "calculix":
        frame_lines = [
            "! target        : calculix (the ABAQUSNL adapter of CalculiX, see docs/umat-export.md)",
            "! stress        : Cauchy stress in the corotational frame, R^T sigma R with F = R U,",
            "!                 Abaqus order 11 22 33 12 13 23",
            "! DDSDDE        : tangent of that stress rotated with R, engineering shear columns",
            f"! CalculiX      : name the material ABAQUSNL_{stem.upper()}; no *ORIENTATION; link this",
            "!                 file ahead of the ccx archive so that it replaces the stub umat.f",
        ]
    else:
        frame_lines = [
            "! stress        : Cauchy stress, Abaqus order 11 22 33 12 13 23",
            "! DDSDDE        : Jaumann rate of the Kirchhoff stress / J, engineering shear columns",
        ]
    header = [
        f"! FormaMech UMAT export ({UMAT_EXPORT_SCHEMA})",
        f"! material      : {stem}",
        f"! model        : {material.model_name}",
        f"! content hash : {material.content_hash}",
        f"! basis        : {basis}, hidden dims {list(material.config.hidden_dims)}, "
        f"softplus beta {material.config.softplus_beta}",
        *frame_lines,
        "! elements      : 3D solids only (NDI = 3, NSHR = 3). PROPS is not used.",
        "! units         : those of the identified material (MPa with mm for N-mm-MPa models)",
        "! SSE/SPD/SCD   : not set (the energy is not reported to the solver)",
        *textwrap.wrap(
            SCOPE_NOTE,
            width=100,
            initial_indent="! scope         : ",
            subsequent_indent="!                 ",
        ),
        "",
    ]
    helpers = _helper_source(weights, basis)
    if target == "calculix":
        helpers = helpers + _polar_source()
    body = helpers + _umat_body(target)
    return "\n".join(header + body) + "\n"


def _inp_snippet(stem: str, source_name: str, target: str = DEFAULT_TARGET) -> str:
    if target == "calculix":
        return "\n".join(
            [
                f"** Material {stem} (FormaMech UMAT export, target calculix).",
                "** CalculiX calls a user material through its nonlinear Abaqus adapter only when the",
                "** material name starts with ABAQUSNL. Do not combine it with *ORIENTATION.",
                f"** Compile {source_name} and link it ahead of the ccx archive, so that it replaces",
                "** the stub umat.f, then rebuild ccx (see docs/umat-export.md).",
                f"*MATERIAL, NAME=ABAQUSNL_{stem.upper()}",
                "*USER MATERIAL, CONSTANTS=1",
                "0.,",
                "",
            ]
        )
    return "\n".join(
        [
            f"** Material {stem} (FormaMech UMAT export). Compile and link {source_name}",
            "** with the solver, for example: abaqus job=<job> user=" + source_name,
            f"*MATERIAL, NAME={stem.upper()}",
            "*USER MATERIAL, CONSTANTS=1",
            "0.,",
            "",
        ]
    )


def _find_compiler() -> str | None:
    for candidate in ("gfortran", "ifx", "ifort"):
        path = shutil.which(candidate)
        if path:
            return path
    return None


def _compiler_version(compiler: str) -> str:
    try:
        out = subprocess.run(
            [compiler, "--version"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return (out.stdout.splitlines() or ["unknown"])[0].strip()


def _random_deformations(n: int, seed: int) -> FloatArray:
    """Admissible deformation gradients ``F = R exp(S)``: rotations and stretches ~0.6-1.7."""
    rng = np.random.default_rng(seed)
    out = np.empty((n, 3, 3), dtype=np.float64)
    for k in range(n):
        sym = rng.normal(size=(3, 3))
        sym = 0.5 * (sym + sym.T)
        scale = (
            0.5
            * float(rng.uniform(0.05, 1.0))
            / max(float(np.linalg.norm(sym, 2)), 1.0e-9)
        )
        evals, evecs = np.linalg.eigh(sym * scale)
        stretch = (evecs * np.exp(evals)) @ evecs.T
        q, r = np.linalg.qr(rng.normal(size=(3, 3)))
        q = q * np.sign(np.diag(r))
        if np.linalg.det(q) < 0.0:
            q[:, 0] = -q[:, 0]
        out[k] = q @ stretch
    out[0] = np.eye(3)
    return out


_VOIGT: Final = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


def _kirchhoff(material: PolyconvexNeuralMaterial, f: FloatArray) -> FloatArray:
    ft = torch.as_tensor(f, dtype=torch.float64)
    p = material.first_piola(ft).detach().numpy()
    return np.asarray(p @ f.T)


def _abaqus_tangent_reference(
    material: PolyconvexNeuralMaterial, f: FloatArray, step: float = 1.0e-6
) -> FloatArray:
    """Central-difference Abaqus Jacobian from the PyTorch Kirchhoff stress.

    ``F' = (I + eps) F`` with a small symmetric ``eps`` is a pure stretch of the current
    configuration, so ``d tau / d eps`` is the Jaumann rate tangent. Divided by ``J`` and
    with engineering shear columns it is the quantity Abaqus calls ``DDSDDE``.
    """
    detj = float(np.linalg.det(f))
    jac = np.zeros((6, 6), dtype=np.float64)
    for col, (k, n) in enumerate(_VOIGT):
        eps = np.zeros((3, 3), dtype=np.float64)
        if k == n:
            eps[k, k] = step
            width = step
        else:
            eps[k, n] = eps[n, k] = 0.5 * step  # engineering shear gamma = step
            width = step
        plus = _kirchhoff(material, (np.eye(3) + eps) @ f)
        minus = _kirchhoff(material, (np.eye(3) - eps) @ f)
        dtau = (plus - minus) / (2.0 * width)
        for row, (i, j) in enumerate(_VOIGT):
            jac[row, col] = dtau[i, j] / detj
    return jac


def _polar_rotation(f: FloatArray) -> FloatArray:
    """The rotation ``R`` of ``F = R U`` (``det F > 0``), from the singular value decomposition."""
    u, _, vt = np.linalg.svd(f)
    return np.asarray(u @ vt)


def _tangent_tensor(jac: FloatArray) -> FloatArray:
    """The fourth-order tensor behind a 6x6 Abaqus Jacobian (engineering shear columns)."""
    c4 = np.zeros((3, 3, 3, 3), dtype=np.float64)
    for row, (i, j) in enumerate(_VOIGT):
        for col, (k, n) in enumerate(_VOIGT):
            for a, b in ((i, j), (j, i)):
                for c, d in ((k, n), (n, k)):
                    c4[a, b, c, d] = jac[row, col]
    return c4


def _tangent_voigt(c4: FloatArray) -> FloatArray:
    jac = np.zeros((6, 6), dtype=np.float64)
    for row, (i, j) in enumerate(_VOIGT):
        for col, (k, n) in enumerate(_VOIGT):
            jac[row, col] = c4[i, j, k, n]
    return jac


def _to_corotational(
    sigma: FloatArray, jac: FloatArray, rot: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """``R^T sigma R`` and the Jacobian rotated the same way: what the calculix target returns."""
    c4 = np.einsum("mi,lj,rk,cn,mlrc->ijkn", rot, rot, rot, rot, _tangent_tensor(jac))
    return rot.T @ sigma @ rot, _tangent_voigt(c4)


def _random_rotation(rng: np.random.Generator) -> FloatArray:
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0.0:
        q[:, 0] = -q[:, 0]
    return np.asarray(q)


def _call_umat(lib: ctypes.CDLL, f: FloatArray) -> tuple[FloatArray, FloatArray, float]:
    """Call the compiled ``umat_`` once; returns ``(stress, ddsdde, pnewdt)``."""
    c_double = ctypes.c_double
    c_int = ctypes.c_int
    f_fortran = np.asfortranarray(f, dtype=np.float64)
    stress = np.zeros(6, dtype=np.float64)
    ddsdde = np.zeros((6, 6), dtype=np.float64, order="F")
    statev = np.zeros(1, dtype=np.float64)
    ddsddt = np.zeros(6, dtype=np.float64)
    drplde = np.zeros(6, dtype=np.float64)
    stran = np.zeros(6, dtype=np.float64)
    dstran = np.zeros(6, dtype=np.float64)
    time = np.zeros(2, dtype=np.float64)
    predef = np.zeros(1, dtype=np.float64)
    dpred = np.zeros(1, dtype=np.float64)
    props = np.zeros(1, dtype=np.float64)
    coords = np.zeros(3, dtype=np.float64)
    drot = np.asfortranarray(np.eye(3, dtype=np.float64))
    f0 = np.asfortranarray(np.eye(3, dtype=np.float64))
    sse, spd, scd, rpl, drpldt = (c_double(0.0) for _ in range(5))
    dtime, temp, dtemp, celent = (
        c_double(1.0),
        c_double(0.0),
        c_double(0.0),
        c_double(1.0),
    )
    pnewdt = c_double(1.0)
    ndi, nshr, ntens, nstatv, nprops = (
        c_int(3),
        c_int(3),
        c_int(6),
        c_int(1),
        c_int(1),
    )
    ints = [c_int(v) for v in (1, 1, 1, 1, 1, 1)]
    cmname = ctypes.create_string_buffer(b"FORMAMECH".ljust(80))

    def ptr(a: FloatArray) -> Any:
        return a.ctypes.data_as(ctypes.POINTER(c_double))

    routine = getattr(lib, f"{UMAT_ROUTINE}_")
    routine.restype = None
    routine(
        ptr(stress), ptr(statev), ptr(ddsdde), ctypes.byref(sse), ctypes.byref(spd),
        ctypes.byref(scd), ctypes.byref(rpl), ptr(ddsddt), ptr(drplde), ctypes.byref(drpldt),
        ptr(stran), ptr(dstran), ptr(time), ctypes.byref(dtime), ctypes.byref(temp),
        ctypes.byref(dtemp), ptr(predef), ptr(dpred), cmname, ctypes.byref(ndi),
        ctypes.byref(nshr), ctypes.byref(ntens), ctypes.byref(nstatv), ptr(props),
        ctypes.byref(nprops), ptr(coords), ptr(drot), ctypes.byref(pnewdt),
        ctypes.byref(celent), ptr(f0), ptr(f_fortran), *(ctypes.byref(v) for v in ints),
        ctypes.c_size_t(80),
    )  # fmt: skip
    return stress, np.array(ddsdde), float(pnewdt.value)


def _unload(lib: ctypes.CDLL) -> None:
    """Release a compiled library so that the file can be deleted.

    Windows refuses to delete a DLL that is still loaded; elsewhere the file can go while it is.
    """
    if sys.platform == "win32":
        import ctypes.wintypes

        free = ctypes.WinDLL("kernel32").FreeLibrary
        free.argtypes = [ctypes.wintypes.HMODULE]
        free.restype = ctypes.wintypes.BOOL
        free(lib._handle)


def verify_umat_parity(
    material: PolyconvexNeuralMaterial,
    source: str,
    *,
    n_points: int = 24,
    seed: int = 20261214,
    stress_tolerance: float = DEFAULT_STRESS_TOLERANCE,
    tangent_tolerance: float = DEFAULT_TANGENT_TOLERANCE,
    objectivity_tolerance: float = DEFAULT_OBJECTIVITY_TOLERANCE,
    target: str = DEFAULT_TARGET,
) -> dict[str, Any]:
    """Compile ``source`` and compare it with ``material`` at random deformations.

    The stress is compared with the PyTorch Cauchy stress. The Jacobian is compared with a
    central difference of the PyTorch Kirchhoff stress, the definition Abaqus uses. Errors
    are relative to the largest stress or stiffness over all test points. Returns ``status`` ``"verified"``,
    ``"failed"`` or ``"not_run"`` (no Fortran compiler on this machine).

    For ``target="calculix"`` both references are rotated with the ``R`` of ``F = R U``, and the
    routine is also called at ``Q F`` for a random rotation ``Q``: the corotational stress and
    tangent must not change (``max_relative_objectivity_error``), which is the property that
    keeps CalculiX from rotating the stress twice.
    """
    _check_target(target)
    compiler = _find_compiler()
    if compiler is None:
        return {
            "status": "not_run",
            "reason": "no Fortran compiler (gfortran, ifx or ifort) was found on PATH",
            "scope": SCOPE_NOTE,
        }
    with tempfile.TemporaryDirectory(prefix="fm_umat_") as tmp:
        src_path = Path(tmp) / "umat_check.f90"
        lib_path = Path(tmp) / (
            "umat_check.dll" if sys.platform == "win32" else "libumat_check.so"
        )
        src_path.write_text(source, encoding="utf-8")
        # Every Windows object is position independent already and -fPIC only draws a warning.
        flags = (
            ["-O2", "-shared"]
            if sys.platform == "win32"
            else ["-O2", "-fPIC", "-shared"]
        )
        build = subprocess.run(
            [compiler, *flags, "-o", str(lib_path), str(src_path)],
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        if build.returncode != 0:
            return {
                "status": "failed",
                "reason": "the generated Fortran did not compile",
                "compiler_output": build.stderr[-2000:],
                "compiler": _compiler_version(compiler),
                "scope": SCOPE_NOTE,
            }
        lib = ctypes.CDLL(str(lib_path))
        try:
            abs_stress = 0.0
            abs_tangent = 0.0
            abs_symmetry = 0.0
            abs_objectivity = 0.0
            scale_s = 1.0e-12
            scale_t = 1.0e-12
            rng = np.random.default_rng(seed + 1)
            for f in _random_deformations(n_points, seed):
                stress, ddsdde, pnewdt = _call_umat(lib, f)
                if pnewdt < 1.0:
                    return {
                        "status": "failed",
                        "reason": "the UMAT asked for a cutback at an admissible deformation",
                        "compiler": _compiler_version(compiler),
                        "scope": SCOPE_NOTE,
                    }
                tau = _kirchhoff(material, f)
                sigma = tau / float(np.linalg.det(f))
                ref_stress = np.array([sigma[i, j] for i, j in _VOIGT])
                ref_tangent = _abaqus_tangent_reference(material, f)
                if target == "calculix":
                    sigma_c, ref_tangent = _to_corotational(
                        sigma, ref_tangent, _polar_rotation(f)
                    )
                    ref_stress = np.array([sigma_c[i, j] for i, j in _VOIGT])
                    stress_q, ddsdde_q, pnewdt_q = _call_umat(
                        lib, _random_rotation(rng) @ f
                    )
                    if pnewdt_q < 1.0:
                        return {
                            "status": "failed",
                            "reason": "the UMAT asked for a cutback at a rotated, admissible deformation",
                            "compiler": _compiler_version(compiler),
                            "scope": SCOPE_NOTE,
                        }
                    abs_objectivity = max(
                        abs_objectivity,
                        float(np.max(np.abs(stress_q - stress))),
                        float(np.max(np.abs(ddsdde_q - ddsdde))),
                    )
                scale_s = max(scale_s, float(np.max(np.abs(ref_stress))))
                scale_t = max(scale_t, float(np.max(np.abs(ref_tangent))))
                abs_stress = max(abs_stress, float(np.max(np.abs(stress - ref_stress))))
                abs_tangent = max(
                    abs_tangent, float(np.max(np.abs(ddsdde - ref_tangent)))
                )
                abs_symmetry = max(
                    abs_symmetry, float(np.max(np.abs(ddsdde - ddsdde.T)))
                )
            # Errors are relative to the largest stress / stiffness seen over all points, so the
            # stress-free reference state (where the stress is zero) does not inflate them.
            worst_stress = abs_stress / scale_s
            worst_tangent = abs_tangent / scale_t
            worst_symmetry = abs_symmetry / scale_t
            worst_objectivity = abs_objectivity / max(scale_s, scale_t)
            # The solver must be asked for a cutback, never handed a stress, at J <= 0.
            _, _, cut = _call_umat(lib, np.diag([1.0, 1.0, -1.0]))
            cutback_ok = cut < 1.0
        finally:
            _unload(lib)
    ok = (
        worst_stress <= stress_tolerance
        and worst_tangent <= tangent_tolerance
        and cutback_ok
        and (target != "calculix" or worst_objectivity <= objectivity_tolerance)
    )
    extra: dict[str, Any] = (
        {
            "max_relative_objectivity_error": worst_objectivity,
            "objectivity_tolerance": objectivity_tolerance,
        }
        if target == "calculix"
        else {}
    )
    return {
        "status": "verified" if ok else "failed",
        "target": target,
        "n_points": int(n_points),
        "seed": int(seed),
        "max_relative_stress_error": worst_stress,
        "max_relative_tangent_error": worst_tangent,
        "max_relative_tangent_asymmetry": worst_symmetry,
        "stress_tolerance": stress_tolerance,
        "tangent_tolerance": tangent_tolerance,
        "cutback_at_inadmissible_deformation": bool(cutback_ok),
        **extra,
        "compiler": _compiler_version(compiler),
        "scope": SCOPE_NOTE,
    }


_CONVENTIONS: Final = {
    "abaqus": {
        "stress": "Cauchy, Abaqus order 11 22 33 12 13 23",
        "ddsdde": "Jaumann rate of Kirchhoff stress / J, engineering shear columns",
    },
    "calculix": {
        "stress": "corotational Cauchy stress R^T sigma R (F = R U), Abaqus order 11 22 33 12 13 23",
        "ddsdde": "Jaumann rate of Kirchhoff stress / J rotated with R, engineering shear columns",
        "deck": "material name must start with ABAQUSNL; no *ORIENTATION",
    },
}


def export_pann_umat(
    material: PolyconvexNeuralMaterial,
    output_dir: Path | str,
    *,
    name: str = "pann",
    verify: bool = True,
    n_points: int = 24,
    target: str = DEFAULT_TARGET,
) -> dict[str, Any]:
    """Write the ``UMAT`` source, an input-deck snippet and a report to ``output_dir``.

    ``target`` is ``"abaqus"`` (spatial Cauchy stress, the default) or ``"calculix"`` (the
    corotational stress that CalculiX's ``ABAQUSNL`` adapter expects). A CalculiX export gets
    ``_calculix`` in its file names, so both can sit in one directory.

    Returns the report document. When ``verify`` is true and a Fortran compiler is
    available the material-point check runs, and a failed check raises ``ValueError``
    after the files are written, so the caller never mistakes a bad export for a good one.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _check_target(target)
    stem = _ident(name)
    tag = "_calculix" if target == "calculix" else ""
    source = render_umat_source(material, name=stem, target=target)
    source_path = out_dir / f"umat_{stem}{tag}.f90"
    source_path.write_text(source, encoding="utf-8")
    inp_path = out_dir / f"{stem}{tag}_material.inp"
    inp_path.write_text(_inp_snippet(stem, source_path.name, target), encoding="utf-8")
    parity = (
        verify_umat_parity(material, source, n_points=n_points, target=target)
        if verify
        else {
            "status": "not_run",
            "reason": "verification was not requested",
            "scope": SCOPE_NOTE,
        }
    )
    report: dict[str, Any] = {
        "schema": UMAT_EXPORT_SCHEMA,
        "name": stem,
        "target": target,
        "model_name": material.model_name,
        "material_content_hash": material.content_hash,
        "invariant_basis": material.config.invariant_basis,
        "hidden_dims": list(material.config.hidden_dims),
        "source_file": source_path.name,
        "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
        "inp_file": inp_path.name,
        "conventions": {
            **_CONVENTIONS[target],
            "elements": "3D solids (NDI=3, NSHR=3)",
            "props": "unused, one placeholder constant",
            "state_variables": 0,
        },
        "parity": parity,
        "scope": SCOPE_NOTE,
    }
    report_path = out_dir / f"{stem}{tag}_umat_report.json"
    report_path.write_bytes(canonical_json_bytes(report))
    report["report_file"] = report_path.name
    if parity["status"] == "failed":
        raise ValueError(
            "the generated UMAT failed its material-point check "
            f"({parity.get('reason') or 'errors above tolerance'}); see {report_path.name}"
        )
    return report


__all__ = (
    "DEFAULT_OBJECTIVITY_TOLERANCE",
    "DEFAULT_STRESS_TOLERANCE",
    "DEFAULT_TANGENT_TOLERANCE",
    "DEFAULT_TARGET",
    "SCOPE_NOTE",
    "UMAT_EXPORT_SCHEMA",
    "UMAT_TARGETS",
    "export_pann_umat",
    "render_umat_source",
    "verify_umat_parity",
)
