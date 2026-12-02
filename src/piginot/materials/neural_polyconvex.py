"""Finite-strain Polyconvex Augmented Neural Network (PANN) constitutive models.

Implements clean-room finite-strain isotropic polyconvex, coercive,
non-negative, and zero-anchored neural strain-energy densities (motivated by
Klein et al. 2022, Linden et al. 2023, and Holthusen, Knipper & Linka,
arXiv:2610.31322):

.. math::

    W_{\\mathrm{PANN}}(F; \\theta)
      = \\big[\\mathcal{N}_\\theta(I_1 - 3, I_2 - 3, J + J^{-1} - 2)
             - \\mathcal{N}_\\theta(0, 0, 0) - n_0 \\ln J\\big]
      + \\frac{\\mu_{\\mathrm{base}}}{2}(I_1 - 3 - 2 \\ln J)
      + \\frac{\\kappa_{\\mathrm{base}}}{4}(J^2 - 1 - 2 \\ln J)

where:

* :math:`\\mathcal{N}_\\theta` is a :math:`C^\\infty` strictly convex,
  monotonically non-decreasing Input-Convex Neural Network (ICNN) with
  non-negative weights parameterized via ``softplus`` and shifted softplus
  activations ``sp_beta(t) = softplus(beta * t) / beta - log(2) / beta``.
* :math:`n_0 = 2 \\alpha_1 + 4 \\alpha_2 \\ge 0` with
  :math:`\\alpha_i = \\partial \\mathcal{N}_\\theta / \\partial x_i |_{x=0}`
  computed analytically via exact forward-mode chain rule (avoiding nested
  autograd inside ``_energy`` so first Piola stress, consistent tangent,
  MMS divergence, and FEMU reduced adjoints all remain exact and smooth).
* By convexity of :math:`\\mathcal{N}_\\theta` and AM-GM on singular values,
  :math:`W_{\\mathrm{PANN}}(F) \\ge 0` everywhere on :math:`\\mathrm{GL}_+^3`,
  :math:`W_{\\mathrm{PANN}}(I) = 0`, :math:`P_{\\mathrm{PANN}}(I) = 0`,
  objectivity :math:`W(QF) = W(F)`, isotropy :math:`W(FQ) = W(F)`,
  volumetric coercivity as :math:`J \\to 0^+, +\\infty`, and strict strong
  ellipticity hold for **all** unconstrained network parameter values.

Package isolation: uses strictly PyTorch, Python stdlib, ``safetensors``, and
:mod:`piginot.contracts` / :mod:`piginot.physics._validation` (zero SciPy,
FEM, mesh, or SymPy imports, preserving S25 anti-scope guarantees).
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

import torch
import torch.nn.functional as F_nn
from safetensors.torch import load as load_safetensors_bytes
from safetensors.torch import save as save_safetensors_bytes
from torch import nn

from piginot.contracts import CanonicalQuantity, MaterialSpec, Unit
from piginot.contracts.canonical import canonical_json_bytes
from piginot.materials.hyperelastic import (
    BRACKET_STEPS,
    CLOSURE_TOLERANCE,
    _require_finite,
    _step,
    embed,
    invariants,
)
from piginot.physics._validation import (
    determinant_is_admissible,
    require_admissible,
    validate_tensor,
)
from piginot.physics.errors import (
    NewtonNonConvergenceError,
    PlaneStressClosureError,
)

NEURAL_PANN_SCHEMA: Final = "formamech.neural-pann-v1"
NEURAL_PANN_PREFIX: Final = "pann-"
_THREE_POW_1P5: Final = 3.0 * math.sqrt(3.0)


def _inv_softplus(value: float, floor: float = 1.0e-8) -> float:
    """Inverse of ``softplus(y) = log(1 + exp(y))`` for positive ``value``."""
    v = max(float(value), floor)
    if v > 30.0:
        return v
    return math.log(math.expm1(v))


def _shifted_softplus(x: torch.Tensor, beta: float) -> torch.Tensor:
    """C^inf strictly convex, strictly increasing activation with ``f(0) = 0``."""
    return F_nn.softplus(x, beta=beta) - (math.log(2.0) / beta)


@dataclass(frozen=True, slots=True)
class PolyconvexNeuralConfig:
    """Immutable architecture and coercivity configuration of a finite-strain PANN."""

    hidden_dims: tuple[int, ...] = (16, 16)
    softplus_beta: float = 1.0
    min_shear_mpa: float = 0.05
    min_bulk_mpa: float = 0.25
    initial_shear_mpa: float = 2.0
    initial_bulk_mpa: float = 6.0
    initial_icnn_scale: float = 0.02
    seed: int = 0
    invariant_basis: Literal["coupled", "isochoric_polyconvex"] = "coupled"

    def __post_init__(self) -> None:
        if not self.hidden_dims or any(
            type(h) is not int or h < 2 for h in self.hidden_dims
        ):
            raise ValueError("hidden_dims must be a non-empty tuple of integers >= 2")
        if not math.isfinite(self.softplus_beta) or self.softplus_beta <= 0.0:
            raise ValueError("softplus_beta must be finite and strictly positive")
        if not math.isfinite(self.min_shear_mpa) or self.min_shear_mpa <= 0.0:
            raise ValueError("min_shear_mpa must be finite and strictly positive")
        if not math.isfinite(self.min_bulk_mpa) or self.min_bulk_mpa <= 0.0:
            raise ValueError("min_bulk_mpa must be finite and strictly positive")
        if (
            not math.isfinite(self.initial_shear_mpa)
            or self.initial_shear_mpa < self.min_shear_mpa
        ):
            raise ValueError("initial_shear_mpa must be >= min_shear_mpa")
        if (
            not math.isfinite(self.initial_bulk_mpa)
            or self.initial_bulk_mpa < self.min_bulk_mpa
        ):
            raise ValueError("initial_bulk_mpa must be >= min_bulk_mpa")
        if not math.isfinite(self.initial_icnn_scale) or self.initial_icnn_scale <= 0.0:
            raise ValueError("initial_icnn_scale must be finite and strictly positive")
        if type(self.seed) is not int:
            raise ValueError("seed must be an integer")
        if self.invariant_basis not in ("coupled", "isochoric_polyconvex"):
            raise ValueError(
                "invariant_basis must be 'coupled' or 'isochoric_polyconvex'"
            )

    def document(self) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "schema": NEURAL_PANN_SCHEMA,
            "hidden_dims": list(self.hidden_dims),
            "softplus_beta": float(self.softplus_beta),
            "min_shear_mpa": float(self.min_shear_mpa),
            "min_bulk_mpa": float(self.min_bulk_mpa),
            "initial_shear_mpa": float(self.initial_shear_mpa),
            "initial_bulk_mpa": float(self.initial_bulk_mpa),
            "initial_icnn_scale": float(self.initial_icnn_scale),
            "seed": self.seed,
        }
        if self.invariant_basis != "coupled":
            doc["invariant_basis"] = self.invariant_basis
        return doc

    @classmethod
    def from_document(cls, doc: dict[str, Any]) -> PolyconvexNeuralConfig:
        if doc.get("schema") != NEURAL_PANN_SCHEMA:
            raise ValueError(f"unsupported neural PANN schema {doc.get('schema')!r}")
        raw_basis = doc.get("invariant_basis", "coupled")
        if raw_basis not in ("coupled", "isochoric_polyconvex"):
            raise ValueError(f"unsupported invariant_basis {raw_basis!r}")
        basis: Literal["coupled", "isochoric_polyconvex"] = raw_basis
        return cls(
            hidden_dims=tuple(int(v) for v in doc["hidden_dims"]),
            softplus_beta=float(doc["softplus_beta"]),
            min_shear_mpa=float(doc["min_shear_mpa"]),
            min_bulk_mpa=float(doc["min_bulk_mpa"]),
            initial_shear_mpa=float(doc["initial_shear_mpa"]),
            initial_bulk_mpa=float(doc["initial_bulk_mpa"]),
            initial_icnn_scale=float(doc["initial_icnn_scale"]),
            seed=int(doc["seed"]),
            invariant_basis=basis,
        )


class PolyconvexNeuralMaterial(nn.Module):
    """Finite-strain isotropic polyconvex, coercive, zero-anchored neural material."""

    def __init__(self, config: PolyconvexNeuralConfig | None = None) -> None:
        super().__init__()
        cfg = PolyconvexNeuralConfig() if config is None else config
        self.config = cfg
        self.directions: dict[str, tuple[float, float, float]] = {}

        gen = torch.Generator().manual_seed(cfg.seed)
        dims = cfg.hidden_dims
        is_iso = cfg.invariant_basis == "isochoric_polyconvex"
        in_dim = 5 if is_iso else 3

        # Layer 0: x -> h_0 (non-negative weights via softplus)
        w0_target = cfg.initial_icnn_scale * (
            0.5
            + 0.5 * torch.rand((dims[0], in_dim), generator=gen, dtype=torch.float64)
        )
        self.raw_w0 = nn.Parameter(
            torch.tensor(
                [[_inv_softplus(float(v)) for v in row] for row in w0_target],
                dtype=torch.float64,
            )
        )
        self.b0 = nn.Parameter(
            torch.linspace(-1.5, 0.2, dims[0], dtype=torch.float64)
            if is_iso
            else 0.05 * torch.randn((dims[0],), generator=gen, dtype=torch.float64)
        )

        # Hidden ICNN layers: z_{l-1}, x -> z_l (all weights non-negative via softplus)
        raw_wz: list[nn.Parameter] = []
        raw_wx: list[nn.Parameter] = []
        biases: list[nn.Parameter] = []
        for idx in range(1, len(dims)):
            h_prev, h_cur = dims[idx - 1], dims[idx]
            wz_t = (cfg.initial_icnn_scale / math.sqrt(h_prev)) * (
                0.5
                + 0.5 * torch.rand((h_cur, h_prev), generator=gen, dtype=torch.float64)
            )
            wx_t = cfg.initial_icnn_scale * (
                0.5
                + 0.5 * torch.rand((h_cur, in_dim), generator=gen, dtype=torch.float64)
            )
            raw_wz.append(
                nn.Parameter(
                    torch.tensor(
                        [[_inv_softplus(float(v)) for v in row] for row in wz_t],
                        dtype=torch.float64,
                    )
                )
            )
            raw_wx.append(
                nn.Parameter(
                    torch.tensor(
                        [[_inv_softplus(float(v)) for v in row] for row in wx_t],
                        dtype=torch.float64,
                    )
                )
            )
            biases.append(
                nn.Parameter(
                    0.05 * torch.randn((h_cur,), generator=gen, dtype=torch.float64)
                )
            )
        self.raw_wz = nn.ParameterList(raw_wz)
        self.raw_wx = nn.ParameterList(raw_wx)
        self.hidden_biases = nn.ParameterList(biases)

        # Output linear projection (non-negative weights via softplus)
        w_out_t = (cfg.initial_icnn_scale / math.sqrt(dims[-1])) * (
            0.5 + 0.5 * torch.rand((dims[-1],), generator=gen, dtype=torch.float64)
        )
        wx_out_t = cfg.initial_icnn_scale * (
            0.5 + 0.5 * torch.rand((in_dim,), generator=gen, dtype=torch.float64)
        )
        self.raw_w_out = nn.Parameter(
            torch.tensor(
                [_inv_softplus(float(v)) for v in w_out_t], dtype=torch.float64
            )
        )
        self.raw_wx_out = nn.Parameter(
            torch.tensor(
                [_inv_softplus(float(v)) for v in wx_out_t], dtype=torch.float64
            )
        )

        # Trainable strictly positive baseline Neo-Hookean shear & volumetric bulk terms
        mu_excess = max(cfg.initial_shear_mpa - cfg.min_shear_mpa, 1.0e-4)
        # Note: for W_vol = (kappa/4)*(J^2 - 1 - 2 log J), small-strain Lame lambda = kappa.
        # Under coupled (I1 - 3 - 2 ln J), K0 = kappa + 2/3 * mu; under isochoric (I1_bar - 3), K0 = kappa.
        kappa_target = (
            max(cfg.initial_bulk_mpa, cfg.min_bulk_mpa + 1.0e-4)
            if is_iso
            else max(
                cfg.initial_bulk_mpa - (2.0 / 3.0) * cfg.initial_shear_mpa,
                cfg.min_bulk_mpa + 1.0e-4,
            )
        )
        kappa_excess = max(kappa_target - cfg.min_bulk_mpa, 1.0e-4)
        self.raw_mu_excess = nn.Parameter(
            torch.tensor(_inv_softplus(mu_excess), dtype=torch.float64)
        )
        self.raw_kappa_excess = nn.Parameter(
            torch.tensor(_inv_softplus(kappa_excess), dtype=torch.float64)
        )

    # ------------------------------------------------- positive weight helpers

    def _positive_weights(
        self,
        *,
        device: torch.device | None = None,
    ) -> tuple[
        torch.Tensor,
        list[torch.Tensor],
        list[torch.Tensor],
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        dev = self.raw_w0.device if device is None else device
        w0 = F_nn.softplus(self.raw_w0).to(device=dev)
        wz = [F_nn.softplus(p).to(device=dev) for p in self.raw_wz]
        wx = [F_nn.softplus(p).to(device=dev) for p in self.raw_wx]
        w_out = F_nn.softplus(self.raw_w_out).to(device=dev)
        wx_out = F_nn.softplus(self.raw_wx_out).to(device=dev)
        mu_base = (self.config.min_shear_mpa + F_nn.softplus(self.raw_mu_excess)).to(
            device=dev
        )
        kappa_base = (
            self.config.min_bulk_mpa + F_nn.softplus(self.raw_kappa_excess)
        ).to(device=dev)
        return w0, wz, wx, w_out, wx_out, mu_base, kappa_base

    def _act(self, a: torch.Tensor) -> torch.Tensor:
        return _shifted_softplus(a, self.config.softplus_beta)

    def _act_deriv(self, a: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.config.softplus_beta * a)

    def _icnn_eval(
        self,
        x: torch.Tensor,
        w0: torch.Tensor,
        wz: list[torch.Tensor],
        wx: list[torch.Tensor],
        w_out: torch.Tensor,
        wx_out: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate convex non-decreasing ICNN ``N(x)``."""
        dev = w0.device
        z = self._act(F_nn.linear(x, w0, self.b0.to(device=dev)))
        for w_z_l, w_x_l, b_l in zip(wz, wx, self.hidden_biases, strict=True):
            z = self._act(
                F_nn.linear(z, w_z_l) + F_nn.linear(x, w_x_l, b_l.to(device=dev))
            )
        return torch.einsum("...h,h->...", z, w_out) + torch.einsum(
            "...i,i->...", x, wx_out
        )

    def _icnn_origin_value_and_grad(
        self,
        w0: torch.Tensor,
        wz: list[torch.Tensor],
        wx: list[torch.Tensor],
        w_out: torch.Tensor,
        wx_out: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Analytical ``(N(0), grad_x N(0))`` via exact forward-mode chain rule.

        Keeps the full autograd graph w.r.t. network parameters without requiring
        nested ``autograd.grad(..., create_graph=True)`` inside ``_energy``.
        """
        dev = w0.device
        a0 = self.b0.to(device=dev)  # (H_0,)
        z = self._act(a0)
        d0 = self._act_deriv(a0)  # (H_0,)
        jac = d0.unsqueeze(-1) * w0  # (H_0, in_dim)

        for w_z_l, w_x_l, b_l in zip(wz, wx, self.hidden_biases, strict=True):
            a_l = F_nn.linear(z, w_z_l, b_l.to(device=dev))  # (H_l,)
            z = self._act(a_l)
            d_l = self._act_deriv(a_l)  # (H_l,)
            jac = d_l.unsqueeze(-1) * (w_z_l @ jac + w_x_l)  # (H_l, in_dim)

        y0 = torch.dot(w_out, z)  # scalar
        grad0 = w_out @ jac + wx_out  # (in_dim,)
        return y0, grad0

    def icnn_raw(self, x: torch.Tensor) -> torch.Tensor:
        """Expose raw ICNN ``N_theta(x)`` for convexity and structural gate tests."""
        w0, wz, wx, w_out, wx_out, _, _ = self._positive_weights(device=x.device)
        out64 = self._icnn_eval(x.to(dtype=torch.float64), w0, wz, wx, w_out, wx_out)
        return out64.to(dtype=x.dtype)

    # ---------------------------------------------------- constitutive kernel

    def _energy(self, deformation: torch.Tensor) -> torch.Tensor:
        orig_dtype = deformation.dtype
        f64 = deformation.to(dtype=torch.float64)
        inv = invariants(f64)
        i1 = inv["I1"]
        i2 = inv["I2"]
        j = inv["J"]
        log_j = torch.log(j)

        w0, wz, wx, w_out, wx_out, mu_base, kappa_base = self._positive_weights(
            device=f64.device
        )
        if self.config.invariant_basis == "isochoric_polyconvex":
            i1_bar = i1 * j.pow(-2.0 / 3.0)
            i2_bar = (i2 * j.pow(-4.0 / 3.0)).clamp_min(1.0e-12)
            i1m3 = i1_bar - 3.0
            x = torch.stack(
                (
                    i1m3,
                    i1m3 * i1m3,
                    i2_bar.pow(1.5) - _THREE_POW_1P5,
                    j + (1.0 / j) - 2.0,
                    (j - 1.0) * (j - 1.0),
                ),
                dim=-1,
            )
            y = self._icnn_eval(x, w0, wz, wx, w_out, wx_out)
            y0, _ = self._icnn_origin_value_and_grad(w0, wz, wx, w_out, wx_out)
            w_icnn = y - y0
            w_growth = 0.5 * mu_base * (i1_bar - 3.0) + 0.25 * kappa_base * (
                j * j - 1.0 - 2.0 * log_j
            )
            return (w_icnn + w_growth).to(dtype=orig_dtype)

        x = torch.stack((i1 - 3.0, i2 - 3.0, j + (1.0 / j) - 2.0), dim=-1)
        y = self._icnn_eval(x, w0, wz, wx, w_out, wx_out)
        y0, grad0 = self._icnn_origin_value_and_grad(w0, wz, wx, w_out, wx_out)
        n0 = 2.0 * grad0[0] + 4.0 * grad0[1]

        w_icnn = (y - y0) - n0 * log_j
        w_growth = 0.5 * mu_base * (i1 - 3.0 - 2.0 * log_j) + 0.25 * kappa_base * (
            j * j - 1.0 - 2.0 * log_j
        )
        return (w_icnn + w_growth).to(dtype=orig_dtype)

    def energy_density(self, deformation: torch.Tensor) -> torch.Tensor:
        """Strain-energy density in MPa of 3D deformations ``(..., 3, 3)``."""
        deformation = validate_tensor(deformation, (3, 3))
        require_admissible(torch.linalg.det(deformation))
        if deformation.requires_grad and torch.is_grad_enabled():
            energy = self._energy(deformation)
            _require_finite(energy.detach())
            return energy
        with torch.no_grad():
            energy = self._energy(deformation.detach())
            _require_finite(energy)
        return energy

    def admissibility(self, deformation: torch.Tensor) -> bool:
        """Whether every deformation has an admitted ``J > 0`` and finite energy."""
        deformation = validate_tensor(deformation, (3, 3))
        determinant = torch.linalg.det(deformation)
        if not bool(determinant_is_admissible(determinant).all().item()):
            return False
        with torch.no_grad():
            energy = self._energy(deformation.detach())
        return bool(torch.isfinite(energy).all().item())

    def first_piola(self, deformation: torch.Tensor) -> torch.Tensor:
        """``P = dW/dF`` in MPa; differentiable w.r.t. both ``F`` and parameters when ``deformation.requires_grad``."""
        deformation = validate_tensor(deformation, (3, 3))
        require_admissible(torch.linalg.det(deformation))
        if deformation.requires_grad and torch.is_grad_enabled():
            energy = self._energy(deformation)
            _require_finite(energy.detach())
            (stress,) = torch.autograd.grad(
                energy.sum(), deformation, create_graph=True
            )
            return stress
        with torch.enable_grad():
            leaf = deformation.detach().requires_grad_(True)
            energy = self._energy(leaf)
            _require_finite(energy.detach())
            (stress,) = torch.autograd.grad(energy.sum(), leaf)
        return stress.detach()

    def consistent_tangent(self, deformation: torch.Tensor) -> torch.Tensor:
        """``dP_iJ/dF_kL`` with layout ``(..., i, J, k, L)``."""
        deformation = validate_tensor(deformation, (3, 3))
        require_admissible(torch.linalg.det(deformation))
        with torch.enable_grad():
            leaf = deformation.detach().requires_grad_(True)
            (stress,) = torch.autograd.grad(
                self._energy(leaf).sum(), leaf, create_graph=True
            )
            rows = []
            for i in range(3):
                for j in range(3):
                    (row,) = torch.autograd.grad(
                        stress[..., i, j].sum(), leaf, retain_graph=True
                    )
                    rows.append(row)
        tangent = torch.stack(rows, dim=-3)
        return tangent.reshape(*deformation.shape[:-2], 3, 3, 3, 3).detach()

    @property
    def moduli(self) -> tuple[float, float]:
        """Exact small-strain isotropic ``(shear_modulus, bulk_modulus)`` at ``F = I``."""
        eye = torch.eye(3, dtype=torch.float64)[None]
        c_ref = self.consistent_tangent(eye)[0]
        shear = float(c_ref[0, 1, 0, 1].item())
        lame = float(c_ref[0, 0, 1, 1].item())
        bulk = lame + (2.0 / 3.0) * shear
        return shear, bulk

    # ---------------------------------------------------------- plane stress

    def thickness_terms(
        self, deformation_2d: torch.Tensor, f33: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``P33``, ``dP33/dF33`` and ``dP33/dF2`` at ``[[F2, 0], [0, F33]]``."""
        with torch.enable_grad():
            leaf = embed(deformation_2d.detach(), f33.detach()).requires_grad_(True)
            (stress,) = torch.autograd.grad(
                self._energy(leaf).sum(), leaf, create_graph=True
            )
            normal = stress[..., 2, 2]
            (row,) = torch.autograd.grad(normal.sum(), leaf)
        return normal.detach(), row[..., 2, 2].detach(), row[..., :2, :2].detach()

    def _p33_only(
        self, deformation_2d: torch.Tensor, f33: torch.Tensor
    ) -> torch.Tensor:
        """Evaluate ``P33 = dW/dF33`` using scalar autograd (no 2nd derivative)."""
        with torch.enable_grad():
            f33_leaf = f33.detach().requires_grad_(True)
            leaf = embed(deformation_2d.detach(), f33_leaf)
            (p33,) = torch.autograd.grad(self._energy(leaf).sum(), f33_leaf)
        return p33.detach()

    def _p33_and_slope(
        self, deformation_2d: torch.Tensor, f33: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate ``(P33, dP33/dF33)`` using scalar autograd w.r.t. ``f33`` only."""
        with torch.enable_grad():
            f33_leaf = f33.detach().requires_grad_(True)
            leaf = embed(deformation_2d.detach(), f33_leaf)
            (p33,) = torch.autograd.grad(
                self._energy(leaf).sum(), f33_leaf, create_graph=True
            )
            (slope,) = torch.autograd.grad(p33.sum(), f33_leaf)
        return p33.detach(), slope.detach()

    def _residual_only(
        self, deformation_2d: torch.Tensor, log_f33: torch.Tensor
    ) -> torch.Tensor:
        f33 = torch.exp(log_f33)
        determinant = torch.linalg.det(deformation_2d) * f33
        safe = determinant_is_admissible(determinant)
        normal = self._p33_only(
            deformation_2d, torch.where(safe, f33, torch.ones_like(f33))
        )
        return torch.where(safe, f33 * normal, torch.full_like(f33, math.nan))

    def _residual(
        self, deformation_2d: torch.Tensor, log_f33: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        f33 = torch.exp(log_f33)
        determinant = torch.linalg.det(deformation_2d) * f33
        safe = determinant_is_admissible(determinant)
        normal, slope = self._p33_and_slope(
            deformation_2d, torch.where(safe, f33, torch.ones_like(f33))
        )
        residual = torch.where(safe, f33 * normal, torch.full_like(f33, math.nan))
        derivative = torch.where(
            safe, f33 * (normal + f33 * slope), torch.full_like(f33, math.nan)
        )
        return residual, derivative

    def _bracket(
        self, deformation_2d: torch.Tensor, centre: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        below = torch.full_like(centre, 0.25)
        above = torch.full_like(centre, 0.25)
        for _ in range(BRACKET_STEPS):
            low_value = self._residual_only(deformation_2d, centre - below)
            high_value = self._residual_only(deformation_2d, centre + above)
            low_ok = low_value < 0.0
            high_ok = high_value > 0.0
            if bool((low_ok & high_ok).all().item()):
                return centre - below, centre + above
            below = _step(below, low_ok, low_value)
            above = _step(above, high_ok, high_value)
        raise PlaneStressClosureError(
            "no plane-stress root bracket inside the neural energy's domain"
        )

    def solve_f33(
        self,
        deformation_2d: torch.Tensor,
        initial_f33: float = 1.0,
        max_iterations: int = 32,
    ) -> torch.Tensor:
        """Safeguarded Newton-bisection solver for ``P33 = 0`` in ``log F33``."""
        if isinstance(max_iterations, bool) or not isinstance(max_iterations, int):
            raise PlaneStressClosureError("max_iterations must be an integer")
        if max_iterations <= 0:
            raise NewtonNonConvergenceError(
                "plane-stress Newton solve requires at least one iteration"
            )
        if not (math.isfinite(initial_f33) and initial_f33 > 0.0):
            raise PlaneStressClosureError("initial_f33 must be finite and positive")
        deformation_2d = deformation_2d.detach()
        centre = torch.full(
            deformation_2d.shape[:-2],
            math.log(initial_f33),
            dtype=deformation_2d.dtype,
            device=deformation_2d.device,
        )
        lower, upper = self._bracket(deformation_2d, centre)
        log_f33 = 0.5 * (lower + upper)
        epsilon = torch.finfo(deformation_2d.dtype).eps
        converged = torch.zeros_like(log_f33, dtype=torch.bool)
        for _ in range(max_iterations):
            residual, derivative = self._residual(deformation_2d, log_f33)
            correction = residual / derivative
            tolerance = (
                CLOSURE_TOLERANCE * epsilon * torch.clamp(log_f33.abs(), min=1.0)
            )
            converged = converged | (residual == 0.0) | (correction.abs() <= tolerance)
            if bool(converged.all().item()):
                break
            newton = log_f33 - correction
            inside = torch.isfinite(newton) & (newton > lower) & (newton < upper)
            candidate = torch.where(inside, newton, 0.5 * (lower + upper))
            value = self._residual_only(deformation_2d, candidate)
            lower = torch.where(value <= 0.0, candidate, lower)
            upper = torch.where(value > 0.0, candidate, upper)
            log_f33 = torch.where(converged, log_f33, candidate)
        residual, derivative = self._residual(deformation_2d, log_f33)
        tolerance = CLOSURE_TOLERANCE * epsilon * torch.clamp(log_f33.abs(), min=1.0)
        done = (residual == 0.0) | ((residual / derivative).abs() <= tolerance)
        if not bool(done.all().item()):
            raise NewtonNonConvergenceError(
                f"plane-stress Newton solve did not converge in {max_iterations} "
                "iterations"
            )
        return torch.exp(log_f33)

    def plane_stress_closure(
        self,
        deformation_2d: torch.Tensor,
        *,
        initial_f33: float = 1.0,
        max_iterations: int = 32,
    ) -> torch.Tensor:
        """``F33`` with ``P33 = 0``, differentiable via implicit function theorem."""
        deformation_2d = validate_tensor(deformation_2d, (2, 2))
        require_admissible(torch.linalg.det(deformation_2d))
        apply: Callable[..., torch.Tensor] = _NeuralClosure.apply
        return apply(deformation_2d, self, initial_f33, max_iterations)

    # ---------------------------------------------- identity & serialization

    @property
    def content_hash(self) -> str:
        """Deterministic SHA-256 digest of canonical config + raw float64 weights."""
        h = hashlib.sha256()
        h.update(canonical_json_bytes(self.config.document()))
        for name in sorted(self.state_dict().keys()):
            tensor = (
                self.state_dict()[name].detach().cpu().contiguous().to(torch.float64)
            )
            h.update(name.encode("utf-8"))
            h.update(str(tuple(tensor.shape)).encode("utf-8"))
            h.update(tensor.numpy().tobytes())
        return h.hexdigest()

    @property
    def model_name(self) -> str:
        """Content-addressed model registry identifier ``pann-<16 hex>``."""
        return f"{NEURAL_PANN_PREFIX}{self.content_hash[:16]}"

    def to_material_spec(self, name: str = "neural-pann") -> MaterialSpec:
        """Build a canonical :class:`MaterialSpec` pointing at this registered PANN."""
        shear, bulk = self.moduli
        return MaterialSpec(
            name=name,
            model=self.model_name,
            properties={
                "shear_modulus_ref": CanonicalQuantity(shear, Unit.MPA),
                "bulk_modulus_ref": CanonicalQuantity(bulk, Unit.MPA),
            },
        )


class _NeuralClosure(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        deformation_2d: torch.Tensor,
        material: PolyconvexNeuralMaterial,
        initial_f33: float,
        max_iterations: int,
    ) -> torch.Tensor:
        f33 = material.solve_f33(deformation_2d, initial_f33, max_iterations)
        _, slope, cross = material.thickness_terms(deformation_2d, f33)
        ctx.save_for_backward(-cross / slope[..., None, None])
        return f33

    @staticmethod
    def backward(
        ctx: Any, grad_output: torch.Tensor
    ) -> tuple[torch.Tensor, None, None, None]:
        (derivative,) = ctx.saved_tensors
        return grad_output[..., None, None] * derivative, None, None, None


_MAX_SAFETENSORS_HEADER_BYTES: Final = 16 * 1024 * 1024


def serialize_neural_material_bytes(material: PolyconvexNeuralMaterial) -> bytes:
    """Serialize ``material`` to tamper-checked ``safetensors`` bytes with SHA-256 metadata."""
    if not isinstance(material, PolyconvexNeuralMaterial):
        raise TypeError("material must be a PolyconvexNeuralMaterial")
    tensors = {
        name: tensor.detach().cpu().contiguous().to(torch.float64)
        for name, tensor in material.state_dict().items()
    }
    digest = material.content_hash
    metadata = {
        "schema": NEURAL_PANN_SCHEMA,
        "model_name": material.model_name,
        "content_hash": digest,
        "config_json": json.dumps(material.config.document(), sort_keys=True),
    }
    return bytes(save_safetensors_bytes(tensors, metadata=metadata))


def deserialize_neural_material_bytes(payload: bytes) -> PolyconvexNeuralMaterial:
    """Authenticate and load a ``PolyconvexNeuralMaterial`` from ``safetensors`` bytes."""
    if not isinstance(payload, (bytes, bytearray)) or len(payload) < 8:
        raise ValueError("neural material payload is too short to be valid safetensors")
    raw_bytes = bytes(payload)
    (header_len,) = struct.unpack("<Q", raw_bytes[:8])
    if header_len > _MAX_SAFETENSORS_HEADER_BYTES or 8 + header_len > len(raw_bytes):
        raise ValueError("neural material safetensors header is malformed")
    try:
        header = json.loads(raw_bytes[8 : 8 + header_len].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(
            "neural material safetensors header is not valid JSON"
        ) from exc
    meta = header.get("__metadata__", {}) if isinstance(header, dict) else {}
    if not isinstance(meta, dict):
        raise ValueError("neural material metadata header is malformed")
    if meta.get("schema") != NEURAL_PANN_SCHEMA:
        raise ValueError(
            f"unexpected neural material schema {meta.get('schema')!r}; "
            f"expected {NEURAL_PANN_SCHEMA!r}"
        )
    raw_cfg = meta.get("config_json")
    expected_hash = meta.get("content_hash")
    if not isinstance(raw_cfg, str) or not isinstance(expected_hash, str):
        raise ValueError("neural material metadata missing config_json or content_hash")

    cfg = PolyconvexNeuralConfig.from_document(json.loads(raw_cfg))
    mat = PolyconvexNeuralMaterial(cfg)
    try:
        tensors = load_safetensors_bytes(raw_bytes)
    except Exception as exc:
        raise ValueError(f"failed to decode neural material tensors: {exc}") from exc
    mat.load_state_dict(
        {k: v.to(dtype=torch.float64) for k, v in tensors.items()},
        strict=True,
    )
    actual_hash = mat.content_hash
    if actual_hash != expected_hash:
        raise ValueError(
            f"neural material tamper check failed: expected {expected_hash}, "
            f"computed {actual_hash}"
        )
    if meta.get("model_name") != mat.model_name:
        raise ValueError("neural material model_name mismatch")
    return mat


def save_neural_material(
    material: PolyconvexNeuralMaterial,
    path: Path | str,
) -> dict[str, Any]:
    """Persist ``material`` to tamper-checked ``safetensors`` with SHA-256 sidecar metadata."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = serialize_neural_material_bytes(material)
    out.write_bytes(payload)
    return {
        "schema": NEURAL_PANN_SCHEMA,
        "path": str(out),
        "model_name": material.model_name,
        "content_hash": material.content_hash,
        "file_sha256": hashlib.sha256(payload).hexdigest(),
    }


def load_neural_material(path: Path | str) -> PolyconvexNeuralMaterial:
    """Load and cryptographically authenticate a saved ``PolyconvexNeuralMaterial``."""
    src = Path(path)
    if not src.is_file():
        raise FileNotFoundError(f"neural material artifact not found: {src}")
    return deserialize_neural_material_bytes(src.read_bytes())


__all__ = (
    "NEURAL_PANN_PREFIX",
    "NEURAL_PANN_SCHEMA",
    "PolyconvexNeuralConfig",
    "PolyconvexNeuralMaterial",
    "deserialize_neural_material_bytes",
    "load_neural_material",
    "save_neural_material",
    "serialize_neural_material_bytes",
)
