"""Thermodynamically consistent path-dependent ``STATEFUL_NEURAL`` constitutive model (Track 4A).

Implements a Generalized Standard Material (GSM) finite-strain neural constitutive law
combining:

1. **Explicit Gauss-point internal variables:** ``alpha`` of shape ``(..., M, 6)``
   representing symmetric viscous/inelastic Green-Lagrange strain tensors in
   isometric Mandel notation ``[E11, E22, E33, sqrt(2)*E12, sqrt(2)*E13, sqrt(2)*E23]``,
   explicitly declared in :class:`~piginot.contracts.stateful.StateSchema` and hashed
   by FormaMech's 2D/3D stateful FEM steppers (never opaque RNN hidden vectors).
2. **Objective polyconvex + convex Helmholtz free energy:**

   .. math::

       \\psi(F, \\alpha) = \\psi_{\\mathrm{eq}}(F)
       + \\sum_{m=1}^M \\left[
           \\frac{1}{2} G_m \\|e(F) - \\alpha_m\\|_2^2
           + \\mathcal{N}_{\\mathrm{neq},m}\\!\\left(\\frac{1}{2}\\|e(F) - \\alpha_m\\|_2^2\\right)
         \\right]

   where :math:`\\psi_{\\mathrm{eq}}(F)` is a finite-strain
   :class:`~piginot.materials.neural_polyconvex.PolyconvexNeuralMaterial`
   (``isochoric_polyconvex`` basis, exact :math:`\\psi_{\\mathrm{eq}}(I)=0, P_{\\mathrm{eq}}(I)=0`),
   :math:`e(F)` is the objective Green-Lagrange strain :math:`\\frac{1}{2}(F^\\top F - I)`
   in Mandel notation, and each :math:`\\mathcal{N}_{\\mathrm{neq},m}` is a strictly
   convex, monotonically non-decreasing scalar ICNN anchored at zero.
3. **Strictly convex ICNN dual dissipation potential (Second Law guaranteed):**

   .. math::

       \\Phi_m^*(Y_m) = \\frac{1}{2 \\eta_m} \\|Y_m\\|_2^2
       + \\mathcal{N}_{\\mathrm{diss},m}\\!\\left(\\frac{1}{2}\\|Y_m\\|_2^2\\right),
       \\qquad \\dot{\\alpha}_m = \\frac{\\partial \\Phi_m^*}{\\partial Y_m},
       \\qquad Y_m = -\\frac{\\partial \\psi}{\\partial \\alpha_m}.

   By convexity and nonnegativity of :math:`\\mathcal{N}_{\\mathrm{diss},m}'`,
   Clausius-Duhem dissipation :math:`\\mathcal{D} = \\sum_m Y_m \\cdot \\dot{\\alpha}_m \\ge 0`
   holds **identically for all unconstrained network parameters, deformations, and step sizes**
   :math:`\\Delta t > 0`.
4. **Unconditionally convergent implicit Backward-Euler update & exact algorithmic tangent:**
   Radial collinearity reduces each branch's implicit update to a strictly monotone 1D
   scalar equation (:math:`g'(q) \\ge 1`) solved vectorized to machine precision, with
   exact implicit-function-theorem (IFT) differentiation for training and exact
   consistent algorithmic tangent :math:`\\mathbb{A}_{\\mathrm{alg}} = dP/dF_{\\mathrm{new}}`
   for quadratic Newton convergence in 2D and 3D stateful FEM.
5. **Tamper-checked ``MaterialArtifactKind.STATEFUL_NEURAL`` persistence:**
   Saves/loads ``safetensors`` + canonical SHA-256 JSON manifests via
   :class:`~piginot.materials.artifact.MaterialArtifactRef`.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import torch
import torch.nn.functional as F_nn
from safetensors.torch import load as load_safetensors_bytes
from safetensors.torch import save as save_safetensors_bytes
from torch import nn

from piginot.contracts.canonical import canonical_json_bytes
from piginot.contracts.stateful import StateSchema, StateVariableSpec
from piginot.materials.artifact import MaterialArtifactKind, MaterialArtifactRef
from piginot.materials.neural_polyconvex import (
    PolyconvexNeuralConfig,
    PolyconvexNeuralMaterial,
)
from piginot.stateful.constitutive import MaterialUpdate, verify_algorithmic_tangent

STATEFUL_NEURAL_SCHEMA: Final = "formamech.stateful-neural-gsm-v1"
STATEFUL_NEURAL_MODEL_ID: Final = "stateful-neural-gsm-v1"
STATEFUL_NEURAL_PREFIX: Final = "stateful-gsm-"
_SQRT2: Final = math.sqrt(2.0)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _inv_softplus(value: float, floor: float = 1.0e-8) -> float:
    v = max(float(value), floor)
    if v > 30.0:
        return v
    return math.log(math.expm1(v))


def _shifted_softplus(x: torch.Tensor, beta: float) -> torch.Tensor:
    return F_nn.softplus(x, beta=beta) - (math.log(2.0) / beta)


def _green_lagrange_mandel(f_tensor: torch.Tensor) -> torch.Tensor:
    """Compute objective Green-Lagrange strain ``E = 0.5*(F^T F - I)`` in Mandel 6-vector."""
    eye = torch.eye(3, dtype=f_tensor.dtype, device=f_tensor.device)
    e_mat = 0.5 * (torch.matmul(f_tensor.transpose(-1, -2), f_tensor) - eye)
    return torch.stack(
        (
            e_mat[..., 0, 0],
            e_mat[..., 1, 1],
            e_mat[..., 2, 2],
            _SQRT2 * e_mat[..., 0, 1],
            _SQRT2 * e_mat[..., 0, 2],
            _SQRT2 * e_mat[..., 1, 2],
        ),
        dim=-1,
    )


def _mandel_to_sym3x3(vec: torch.Tensor) -> torch.Tensor:
    """Invert Mandel 6-vector back to symmetric ``(..., 3, 3)`` second-order tensor."""
    inv_s2 = 1.0 / _SQRT2
    s00 = vec[..., 0]
    s11 = vec[..., 1]
    s22 = vec[..., 2]
    s01 = vec[..., 3] * inv_s2
    s02 = vec[..., 4] * inv_s2
    s12 = vec[..., 5] * inv_s2
    row0 = torch.stack((s00, s01, s02), dim=-1)
    row1 = torch.stack((s01, s11, s12), dim=-1)
    row2 = torch.stack((s02, s12, s22), dim=-1)
    return torch.stack((row0, row1, row2), dim=-2)


class MonotoneConvexScalarICNN(nn.Module):
    """C^inf strictly convex, monotonically non-decreasing scalar ICNN with ``f(0) = 0``.

    For any nonnegative scalar ``s >= 0``:
    * ``f(0) == 0``
    * ``f'(s) >= 0`` (non-decreasing)
    * ``f''(s) >= 0`` (convex)
    Evaluates ``(f(s), f'(s), f''(s))`` analytically via forward-mode chain rule
    so nested autograd is never needed inside implicit return-mapping iterations.
    """

    def __init__(
        self,
        hidden_dim: int = 8,
        *,
        softplus_beta: float = 2.0,
        init_scale: float = 0.02,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.beta = float(softplus_beta)
        self.w1_raw = nn.Parameter(
            torch.full(
                (self.hidden_dim,), _inv_softplus(init_scale), dtype=torch.float64
            )
        )
        self.b1 = nn.Parameter(
            torch.linspace(-0.2, 0.2, self.hidden_dim, dtype=torch.float64)
        )
        self.w2_raw = nn.Parameter(
            torch.full(
                (self.hidden_dim,), _inv_softplus(init_scale), dtype=torch.float64
            )
        )

    def value_and_derivs(
        self, s: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(f(s) - f(0), f'(s), f''(s))`` with exact forward-mode derivatives."""
        w1 = F_nn.softplus(self.w1_raw)  # (H,) > 0
        w2 = F_nn.softplus(self.w2_raw)  # (H,) > 0
        beta = self.beta

        z = s.unsqueeze(-1) * w1 + self.b1  # (..., H)
        z0 = self.b1  # (H,)

        act = _shifted_softplus(z, beta)
        act0 = _shifted_softplus(z0, beta)
        sig = torch.sigmoid(beta * z)
        # d/dz shifted_softplus = sig; d^2/dz^2 = beta * sig * (1 - sig)
        sig_p = beta * sig * (1.0 - sig)

        val = torch.sum((act - act0) * w2, dim=-1)
        d1 = torch.sum(sig * w1 * w2, dim=-1)
        d2 = torch.sum(sig_p * w1 * w1 * w2, dim=-1)
        return val, d1, d2


class _RadialImplicitSolve(torch.autograd.Function):
    """Exact differentiable implicit solve for ``q + dt * phi(q) = q_tr`` (``g'(q) >= 1``).

    Forward solves the strictly monotone 1D equation via damped Newton to ``< 1e-13``
    across arbitrary batch shapes. Backward applies the exact Implicit Function Theorem
    so training gradients flow cleanly through both ``q_tr`` and all ICNN weights without
    backpropagating through Newton iterations.
    """

    @staticmethod
    def forward(
        ctx: Any,
        q_tr: torch.Tensor,
        g_lin: torch.Tensor,
        eta_lin: torch.Tensor,
        neq_w1: torch.Tensor,
        neq_b1: torch.Tensor,
        neq_w2: torch.Tensor,
        diss_w1: torch.Tensor,
        diss_b1: torch.Tensor,
        diss_w2: torch.Tensor,
        dt: float,
        beta: float,
        max_iter: int,
    ) -> torch.Tensor:
        q = q_tr.detach().clone().clamp_min(0.0)
        q_tr_d = q_tr.detach().clamp_min(0.0)
        g_d = g_lin.detach()
        eta_d = eta_lin.detach()
        nw1, nb1, nw2 = neq_w1.detach(), neq_b1.detach(), neq_w2.detach()
        dw1, db1, dw2 = diss_w1.detach(), diss_b1.detach(), diss_w2.detach()

        def _phi_and_dphi(qv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            # s = 0.5 * q^2
            s = 0.5 * qv * qv
            z_n = s.unsqueeze(-1) * nw1 + nb1
            sig_n = torch.sigmoid(beta * z_n)
            sig_np = beta * sig_n * (1.0 - sig_n)
            n_p = torch.sum(sig_n * nw1 * nw2, dim=-1)
            n_pp = torch.sum(sig_np * nw1 * nw1 * nw2, dim=-1)
            g_eff = g_d + n_p
            # y = g_eff * q; dy/dq = g_eff + q^2 * n_pp >= g_d > 0
            y = g_eff * qv
            dy_dq = g_eff + (qv * qv) * n_pp

            # u = 0.5 * y^2
            u = 0.5 * y * y
            z_d = u.unsqueeze(-1) * dw1 + db1
            sig_d = torch.sigmoid(beta * z_d)
            sig_dp = beta * sig_d * (1.0 - sig_d)
            d_p = torch.sum(sig_d * dw1 * dw2, dim=-1)
            d_pp = torch.sum(sig_dp * dw1 * dw1 * dw2, dim=-1)
            mu_eff = (1.0 / eta_d) + d_p
            # phi = mu_eff * y; dphi/dy = mu_eff + y^2 * d_pp >= 1/eta_d > 0
            phi = mu_eff * y
            dphi_dy = mu_eff + (y * y) * d_pp
            return phi, dphi_dy * dy_dq

        # Initial guess from linearized viscoelastic decay factor
        q = q_tr_d / (1.0 + dt * (g_d / eta_d))
        for _ in range(max_iter):
            phi, dphi_dq = _phi_and_dphi(q)
            res = q + dt * phi - q_tr_d
            if float(res.abs().max().item()) <= 1.0e-13 * max(
                float(q_tr_d.max().item()), 1.0
            ):
                break
            jac = 1.0 + dt * dphi_dq
            q = torch.minimum((q - res / jac).clamp_min(0.0), q_tr_d)

        ctx.save_for_backward(q, q_tr_d, g_d, eta_d, nw1, nb1, nw2, dw1, db1, dw2)
        ctx.dt = dt
        ctx.beta = beta
        return q

    @staticmethod
    def backward(
        ctx: Any, grad_q: torch.Tensor
    ) -> tuple[
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        None,
        None,
        None,
    ]:
        (q, _q_tr_d, g_d, eta_d, nw1, nb1, nw2, dw1, db1, dw2) = ctx.saved_tensors
        dt = float(ctx.dt)
        beta = float(ctx.beta)

        # Differentiate G(q, theta) = q + dt * phi(q, theta) - q_tr = 0 via IFT
        with torch.enable_grad():
            q_v = q.detach().requires_grad_(True)
            g_v = g_d.detach().requires_grad_(True)
            eta_v = eta_d.detach().requires_grad_(True)
            nw1_v = nw1.detach().requires_grad_(True)
            nb1_v = nb1.detach().requires_grad_(True)
            nw2_v = nw2.detach().requires_grad_(True)
            dw1_v = dw1.detach().requires_grad_(True)
            db1_v = db1.detach().requires_grad_(True)
            dw2_v = dw2.detach().requires_grad_(True)

            s = 0.5 * q_v * q_v
            z_n = s.unsqueeze(-1) * nw1_v + nb1_v
            n_p = torch.sum(torch.sigmoid(beta * z_n) * nw1_v * nw2_v, dim=-1)
            y = (g_v + n_p) * q_v
            u = 0.5 * y * y
            z_d = u.unsqueeze(-1) * dw1_v + db1_v
            d_p = torch.sum(torch.sigmoid(beta * z_d) * dw1_v * dw2_v, dim=-1)
            phi = ((1.0 / eta_v) + d_p) * y
            g_res = q_v + dt * phi

            (dg_dq,) = torch.autograd.grad(g_res.sum(), q_v, retain_graph=True)
            adj = grad_q / dg_dq.clamp_min(1.0)
            # dL/dq_tr = adj (since dG/dq_tr = -1)
            grad_q_tr = adj
            # dL/dtheta = -adj * dG/dtheta
            grads_theta = torch.autograd.grad(
                -(adj.detach() * g_res).sum(),
                (g_v, eta_v, nw1_v, nb1_v, nw2_v, dw1_v, db1_v, dw2_v),
                allow_unused=True,
            )

        return (
            grad_q_tr,
            grads_theta[0],
            grads_theta[1],
            grads_theta[2],
            grads_theta[3],
            grads_theta[4],
            grads_theta[5],
            grads_theta[6],
            grads_theta[7],
            None,
            None,
            None,
        )


@dataclass(frozen=True, slots=True)
class StatefulNeuralConfig:
    """Immutable configuration for a GSM ``StatefulNeuralMaterial``."""

    n_branches: int = 2
    branch_hidden_dim: int = 8
    softplus_beta: float = 2.0
    equilibrium_config: PolyconvexNeuralConfig = PolyconvexNeuralConfig(
        hidden_dims=(12, 12),
        initial_shear_mpa=2.0,
        initial_bulk_mpa=6.0,
        invariant_basis="isochoric_polyconvex",
    )
    initial_branch_moduli_mpa: tuple[float, ...] = (1.5, 0.8)
    initial_relaxation_times_s: tuple[float, ...] = (0.5, 4.0)
    min_branch_modulus_mpa: float = 1.0e-3
    min_viscosity_mpa_s: float = 1.0e-4
    initial_icnn_scale: float = 0.02
    newton_max_iter: int = 24
    seed: int = 0

    def __post_init__(self) -> None:
        if type(self.n_branches) is not int or self.n_branches < 1:
            raise ValueError("n_branches must be a positive integer")
        if type(self.branch_hidden_dim) is not int or self.branch_hidden_dim < 2:
            raise ValueError("branch_hidden_dim must be >= 2")
        if not math.isfinite(self.softplus_beta) or self.softplus_beta <= 0.0:
            raise ValueError("softplus_beta must be finite and positive")
        if len(self.initial_branch_moduli_mpa) != self.n_branches:
            raise ValueError("initial_branch_moduli_mpa length must match n_branches")
        if len(self.initial_relaxation_times_s) != self.n_branches:
            raise ValueError("initial_relaxation_times_s length must match n_branches")
        if any(
            not math.isfinite(v) or v <= 0.0 for v in self.initial_branch_moduli_mpa
        ):
            raise ValueError("initial_branch_moduli_mpa values must be positive")
        if any(
            not math.isfinite(v) or v <= 0.0 for v in self.initial_relaxation_times_s
        ):
            raise ValueError("initial_relaxation_times_s values must be positive")
        if type(self.newton_max_iter) is not int or self.newton_max_iter < 4:
            raise ValueError("newton_max_iter must be >= 4")

    def document(self) -> dict[str, Any]:
        return {
            "schema": STATEFUL_NEURAL_SCHEMA,
            "n_branches": self.n_branches,
            "branch_hidden_dim": self.branch_hidden_dim,
            "softplus_beta": float(self.softplus_beta),
            "equilibrium_config": self.equilibrium_config.document(),
            "initial_branch_moduli_mpa": [
                float(v) for v in self.initial_branch_moduli_mpa
            ],
            "initial_relaxation_times_s": [
                float(v) for v in self.initial_relaxation_times_s
            ],
            "min_branch_modulus_mpa": float(self.min_branch_modulus_mpa),
            "min_viscosity_mpa_s": float(self.min_viscosity_mpa_s),
            "initial_icnn_scale": float(self.initial_icnn_scale),
            "newton_max_iter": self.newton_max_iter,
            "seed": self.seed,
        }

    @classmethod
    def from_document(cls, doc: Mapping[str, Any]) -> StatefulNeuralConfig:
        eq_doc = doc["equilibrium_config"]
        eq_cfg = PolyconvexNeuralConfig(
            hidden_dims=tuple(int(h) for h in eq_doc["hidden_dims"]),
            softplus_beta=float(eq_doc["softplus_beta"]),
            min_shear_mpa=float(eq_doc["min_shear_mpa"]),
            min_bulk_mpa=float(eq_doc["min_bulk_mpa"]),
            initial_shear_mpa=float(eq_doc["initial_shear_mpa"]),
            initial_bulk_mpa=float(eq_doc["initial_bulk_mpa"]),
            initial_icnn_scale=float(eq_doc["initial_icnn_scale"]),
            seed=int(eq_doc.get("seed", 0)),
            invariant_basis=eq_doc.get("invariant_basis", "isochoric_polyconvex"),
        )
        return cls(
            n_branches=int(doc["n_branches"]),
            branch_hidden_dim=int(doc["branch_hidden_dim"]),
            softplus_beta=float(doc["softplus_beta"]),
            equilibrium_config=eq_cfg,
            initial_branch_moduli_mpa=tuple(
                float(v) for v in doc["initial_branch_moduli_mpa"]
            ),
            initial_relaxation_times_s=tuple(
                float(v) for v in doc["initial_relaxation_times_s"]
            ),
            min_branch_modulus_mpa=float(doc["min_branch_modulus_mpa"]),
            min_viscosity_mpa_s=float(doc["min_viscosity_mpa_s"]),
            initial_icnn_scale=float(doc["initial_icnn_scale"]),
            newton_max_iter=int(doc.get("newton_max_iter", 24)),
            seed=int(doc.get("seed", 0)),
        )


class StatefulNeuralMaterial(nn.Module):
    """GSM path-dependent ``STATEFUL_NEURAL`` constitutive model implementing ``ConstitutiveModel``.

    Plugs directly into FormaMech's 2D (:func:`~piginot.stateful.fem_stepper.solve_incremental_fem_trajectory`)
    and 3D (:func:`~piginot.stateful.fem_stepper_3d.solve_stateful_3d_trajectory`,
    :class:`~piginot.stateful.fem_stepper_3d.GuardedStatefulStepper3D`) stateful FEM steppers.
    """

    def __init__(
        self,
        model_name: str,
        config: StatefulNeuralConfig | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string")
        self.model_name = (
            model_name
            if model_name.startswith(STATEFUL_NEURAL_PREFIX)
            else f"{STATEFUL_NEURAL_PREFIX}{model_name}"
        )
        self.config = StatefulNeuralConfig() if config is None else config
        torch.manual_seed(self.config.seed)

        self.equilibrium = PolyconvexNeuralMaterial(self.config.equilibrium_config)

        # Positive branch moduli G_m and viscosities eta_m = G_m * tau_m
        g_raw = [
            _inv_softplus(max(g - self.config.min_branch_modulus_mpa, 1.0e-5))
            for g in self.config.initial_branch_moduli_mpa
        ]
        eta_raw = [
            _inv_softplus(max(g * tau - self.config.min_viscosity_mpa_s, 1.0e-5))
            for g, tau in zip(
                self.config.initial_branch_moduli_mpa,
                self.config.initial_relaxation_times_s,
                strict=True,
            )
        ]
        self.branch_g_raw = nn.Parameter(torch.tensor(g_raw, dtype=torch.float64))
        self.branch_eta_raw = nn.Parameter(torch.tensor(eta_raw, dtype=torch.float64))
        self.neq_icnns = nn.ModuleList(
            [
                MonotoneConvexScalarICNN(
                    self.config.branch_hidden_dim,
                    softplus_beta=self.config.softplus_beta,
                    init_scale=self.config.initial_icnn_scale,
                )
                for _ in range(self.config.n_branches)
            ]
        )
        self.diss_icnns = nn.ModuleList(
            [
                MonotoneConvexScalarICNN(
                    self.config.branch_hidden_dim,
                    softplus_beta=self.config.softplus_beta,
                    init_scale=self.config.initial_icnn_scale,
                )
                for _ in range(self.config.n_branches)
            ]
        )
        self._schema = StateSchema(
            model_id=f"{STATEFUL_NEURAL_MODEL_ID}:{self.model_name}",
            variables=(
                StateVariableSpec(
                    name="alpha",
                    shape=(self.config.n_branches, 6),
                    unit="1",
                    initial_rule="zeros",
                ),
            ),
        )

    @property
    def state_schema(self) -> StateSchema:
        return self._schema

    @property
    def content_hash(self) -> str:
        """Deterministic SHA-256 over architecture config and current tensor bytes."""
        h = hashlib.sha256()
        h.update(
            canonical_json_bytes(
                {"model_name": self.model_name, **self.config.document()}
            )
        )
        for name, param in sorted(self.state_dict().items()):
            arr = param.detach().to(device="cpu", dtype=torch.float64).contiguous()
            h.update(name.encode("utf-8"))
            h.update(struct.pack("<I", arr.ndim))
            for dim in arr.shape:
                h.update(struct.pack("<Q", dim))
            h.update(arr.numpy().tobytes())
        return h.hexdigest()

    def initial_state(
        self,
        batch_shape: tuple[int, ...],
        *,
        dtype: torch.dtype = torch.float64,
        device: torch.device | None = None,
    ) -> dict[str, torch.Tensor]:
        return {
            "alpha": torch.zeros(
                (*batch_shape, self.config.n_branches, 6), dtype=dtype, device=device
            )
        }

    def _branch_moduli_and_viscosities(
        self, dtype: torch.dtype, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        g_lin = (
            self.config.min_branch_modulus_mpa + F_nn.softplus(self.branch_g_raw)
        ).to(dtype=dtype, device=device)
        eta_lin = (
            self.config.min_viscosity_mpa_s + F_nn.softplus(self.branch_eta_raw)
        ).to(dtype=dtype, device=device)
        return g_lin, eta_lin

    def step_differentiable(
        self,
        f_new: torch.Tensor,
        alpha_old: torch.Tensor,
        dt: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Differentiable GSM step returning ``(P_new, alpha_new, free_energy, dissipation)``.

        Preserves exact PyTorch gradients w.r.t. BOTH ``f_new`` and all trainable
        network parameters ``theta`` for end-to-end cyclic/relaxation calibration.
        """
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be finite and strictly positive")
        dtype = f_new.dtype
        device = f_new.device
        batch_shape = f_new.shape[:-2]
        n_b = self.config.n_branches

        # Equilibrium polyconvex response
        f_eq_in = (
            f_new.detach().requires_grad_(True) if not f_new.requires_grad else f_new
        )
        w_eq = self.equilibrium.energy_density(f_eq_in)
        (p_eq,) = torch.autograd.grad(
            w_eq.sum(), f_eq_in, create_graph=torch.is_grad_enabled()
        )

        # Objective Green-Lagrange strain e(F_new) in Mandel 6-vector: (..., 6)
        e_new = _green_lagrange_mandel(f_new)
        g_lin, eta_lin = self._branch_moduli_and_viscosities(dtype, device)

        s_neq_mandel = torch.zeros((*batch_shape, 6), dtype=dtype, device=device)
        w_neq_total = torch.zeros(batch_shape, dtype=dtype, device=device)
        diss_total = torch.zeros(batch_shape, dtype=dtype, device=device)
        alpha_new_list: list[torch.Tensor] = []

        for m in range(n_b):
            neq_net = self.neq_icnns[m]
            diss_net = self.diss_icnns[m]
            assert isinstance(neq_net, MonotoneConvexScalarICNN)
            assert isinstance(diss_net, MonotoneConvexScalarICNN)

            q_tr_vec = e_new - alpha_old[..., m, :]  # (..., 6)
            q_tr_norm = torch.linalg.vector_norm(q_tr_vec, dim=-1)  # (...,)
            safe_dir = q_tr_vec / q_tr_norm.clamp_min(1.0e-15).unsqueeze(-1)

            nw1 = F_nn.softplus(neq_net.w1_raw).to(dtype=dtype, device=device)
            nb1 = neq_net.b1.to(dtype=dtype, device=device)
            nw2 = F_nn.softplus(neq_net.w2_raw).to(dtype=dtype, device=device)
            dw1 = F_nn.softplus(diss_net.w1_raw).to(dtype=dtype, device=device)
            db1 = diss_net.b1.to(dtype=dtype, device=device)
            dw2 = F_nn.softplus(diss_net.w2_raw).to(dtype=dtype, device=device)

            q_norm: torch.Tensor = _RadialImplicitSolve.apply(  # type: ignore[no-untyped-call]
                q_tr_norm,
                g_lin[m],
                eta_lin[m],
                nw1,
                nb1,
                nw2,
                dw1,
                db1,
                dw2,
                float(dt),
                float(self.config.softplus_beta),
                int(self.config.newton_max_iter),
            )
            # Zero-norm safeguard: when q_tr_norm == 0, q_vec == 0 identically
            q_vec = torch.where(
                (q_tr_norm > 1.0e-15).unsqueeze(-1),
                q_norm.unsqueeze(-1) * safe_dir,
                torch.zeros_like(q_tr_vec),
            )
            alpha_new_m = e_new - q_vec
            alpha_new_list.append(alpha_new_m)

            # Nonequilibrium free energy & Mandel overstress Y_m = d psi_neq / d q_m
            s_m = 0.5 * q_norm * q_norm
            n_val, n_d1, _ = neq_net.value_and_derivs(s_m)
            n_val = n_val.to(dtype=dtype, device=device)
            n_d1 = n_d1.to(dtype=dtype, device=device)
            w_neq_total = w_neq_total + (g_lin[m] * s_m + n_val)
            g_eff_m = g_lin[m] + n_d1
            y_vec = g_eff_m.unsqueeze(-1) * q_vec  # (..., 6)
            s_neq_mandel = s_neq_mandel + y_vec

            # Discrete step dissipation D_m = Y_m : (alpha_new - alpha_old) = g_eff * q * (q_tr - q) >= 0
            dq_m = (q_tr_norm - q_norm).clamp_min(0.0)
            diss_total = diss_total + (g_eff_m * q_norm * dq_m)

        # Push Mandel second Piola-Kirchhoff stress S_neq -> first Piola P_neq = F S_neq
        s_neq_3x3 = _mandel_to_sym3x3(s_neq_mandel)
        p_total = p_eq + torch.matmul(f_new, s_neq_3x3)
        alpha_new = torch.stack(alpha_new_list, dim=-2)  # (..., M, 6)
        free_energy = w_eq + w_neq_total
        return p_total, alpha_new, free_energy, diss_total

    def update(
        self,
        f_old: torch.Tensor,
        f_new: torch.Tensor,
        state_old: Mapping[str, torch.Tensor],
        dt: float,
        *,
        temperature: torch.Tensor | None = None,
    ) -> MaterialUpdate:
        """Authoritative local GSM constitutive update with exact consistent tangent."""
        del f_old, temperature
        if "alpha" not in state_old:
            raise KeyError("state_old is missing required internal variable 'alpha'")
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be finite and strictly positive")

        alpha_old = state_old["alpha"].to(dtype=f_new.dtype, device=f_new.device)
        batch_shape = f_new.shape[:-2]
        expected_alpha = (*batch_shape, self.config.n_branches, 6)
        if tuple(alpha_old.shape) != expected_alpha:
            raise ValueError(
                f"alpha shape {tuple(alpha_old.shape)} != expected {expected_alpha}"
            )

        det_f = torch.linalg.det(f_new)
        det_ok = bool((det_f > 0.0).all().item())
        if not det_ok:
            zeros_p = torch.zeros_like(f_new)
            zeros_a = torch.zeros(
                (*batch_shape, 3, 3, 3, 3), dtype=f_new.dtype, device=f_new.device
            )
            zeros_e = torch.zeros(batch_shape, dtype=f_new.dtype, device=f_new.device)
            return MaterialUpdate(
                stress=zeros_p,
                state_new={"alpha": alpha_old.detach().clone()},
                algorithmic_tangent=zeros_a,
                free_energy=zeros_e,
                incremental_potential=zeros_e,
                dissipation=zeros_e,
                det_f=det_f.detach(),
                admissible=False,
                guards={
                    "det_f_positive": False,
                    "finite_response": True,
                    "nonnegative_dissipation": True,
                },
            )

        # Compute stress + exact algorithmic tangent A_ijkl = dP_ij / dF_kl via autograd
        with torch.enable_grad():
            f_leaf = f_new.detach().clone().requires_grad_(True)
            p_tot, alpha_new, free_e, diss = self.step_differentiable(
                f_leaf, alpha_old.detach(), dt
            )
            tangent = torch.empty(
                (*batch_shape, 3, 3, 3, 3), dtype=f_new.dtype, device=f_new.device
            )
            for i in range(3):
                for j in range(3):
                    (g_ij,) = torch.autograd.grad(
                        p_tot[..., i, j].sum(),
                        f_leaf,
                        retain_graph=(i < 2 or j < 2),
                        create_graph=False,
                    )
                    tangent[..., i, j, :, :] = g_ij

        stress_d = p_tot.detach()
        alpha_d = alpha_new.detach()
        free_d = free_e.detach()
        diss_d = diss.detach()
        inc_pot = free_d + diss_d
        finite_ok = bool(
            torch.isfinite(stress_d).all().item()
            and torch.isfinite(tangent).all().item()
            and torch.isfinite(free_d).all().item()
            and torch.isfinite(diss_d).all().item()
        )
        diss_ok = bool((diss_d >= -1.0e-12).all().item())
        return MaterialUpdate(
            stress=stress_d,
            state_new={"alpha": alpha_d},
            algorithmic_tangent=tangent.detach(),
            free_energy=free_d,
            incremental_potential=inc_pot,
            dissipation=diss_d.clamp_min(0.0),
            det_f=det_f.detach(),
            admissible=det_ok and finite_ok and diss_ok,
            guards={
                "det_f_positive": det_ok,
                "finite_response": finite_ok,
                "nonnegative_dissipation": diss_ok,
            },
        )


# ---------------------------------------------------------------------------
# Thermodynamic Admission & Tamper-Checked STATEFUL_NEURAL Artifact Persistence
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class StatefulAdmissionReport:
    """Auditable thermodynamic & consistency check suite for ``StatefulNeuralMaterial``."""

    model_name: str
    content_hash: str
    zero_reference_passed: bool
    objectivity_passed: bool
    second_law_dissipation_passed: bool
    algorithmic_tangent_passed: bool
    max_objectivity_error: float
    min_dissipation_seen: float
    tangent_rel_error: float
    passed: bool

    def document(self) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "schema": f"{STATEFUL_NEURAL_SCHEMA}.admission",
            "model_name": self.model_name,
            "content_hash": self.content_hash,
            "zero_reference_passed": self.zero_reference_passed,
            "objectivity_passed": self.objectivity_passed,
            "second_law_dissipation_passed": self.second_law_dissipation_passed,
            "algorithmic_tangent_passed": self.algorithmic_tangent_passed,
            "max_objectivity_error": float(self.max_objectivity_error),
            "min_dissipation_seen": float(self.min_dissipation_seen),
            "tangent_rel_error": float(self.tangent_rel_error),
            "passed": self.passed,
        }
        doc["report_sha256"] = _sha256_bytes(canonical_json_bytes(doc))
        return doc


def verify_stateful_neural_admission(
    material: StatefulNeuralMaterial,
    *,
    dt: float = 0.25,
) -> StatefulAdmissionReport:
    """Verify zero-reference, frame-indifference, Second Law (D >= 0), and tangent parity."""
    eye = torch.eye(3, dtype=torch.float64).unsqueeze(0)
    st0 = material.initial_state((1,), dtype=torch.float64)
    u0 = material.update(eye, eye, st0, dt)
    zero_ok = bool(
        float(u0.free_energy.abs().max().item()) < 1.0e-12
        and float(u0.stress.abs().max().item()) < 1.0e-12
        and float(u0.dissipation.abs().max().item()) < 1.0e-12
    )

    # Multi-step cyclic path + SO(3) rotation objectivity test
    f_seq = [
        torch.tensor(
            [[[1.15, 0.08, 0.0], [0.0, 0.94, 0.03], [0.0, 0.0, 0.94]]],
            dtype=torch.float64,
        ),
        torch.tensor(
            [[[1.30, 0.14, 0.02], [0.0, 0.88, 0.05], [0.0, 0.0, 0.89]]],
            dtype=torch.float64,
        ),
        torch.tensor(
            [[[1.08, 0.04, 0.0], [0.0, 0.96, 0.01], [0.0, 0.0, 0.97]]],
            dtype=torch.float64,
        ),
        torch.tensor(
            [[[0.92, -0.05, 0.0], [0.0, 1.04, -0.02], [0.0, 0.0, 1.05]]],
            dtype=torch.float64,
        ),
    ]
    # Exact SO(3) rotation matrix (angle 0.7 rad around axis [1, 2, -1])
    ang = 0.7
    ax = torch.tensor([1.0, 2.0, -1.0], dtype=torch.float64)
    ax = ax / torch.linalg.vector_norm(ax)
    k_skew = torch.tensor(
        [[0.0, -ax[2], ax[1]], [ax[2], 0.0, -ax[0]], [-ax[1], ax[0], 0.0]],
        dtype=torch.float64,
    )
    q_rot = (
        torch.eye(3, dtype=torch.float64)
        + math.sin(ang) * k_skew
        + (1.0 - math.cos(ang)) * (k_skew @ k_skew)
    )

    st_a = material.initial_state((1,), dtype=torch.float64)
    st_b = material.initial_state((1,), dtype=torch.float64)
    min_diss = float("inf")
    max_obj_err = 0.0
    f_prev = eye
    for f_cur in f_seq:
        upd_a = material.update(f_prev, f_cur, st_a, dt)
        upd_b = material.update(q_rot @ f_prev, q_rot @ f_cur, st_b, dt)
        min_diss = min(min_diss, float(upd_a.dissipation.min().item()))
        p_rot_err = float(
            torch.linalg.vector_norm(upd_b.stress - (q_rot @ upd_a.stress)).item()
            / max(float(torch.linalg.vector_norm(upd_a.stress).item()), 1.0e-12)
        )
        w_err = float(abs(upd_b.free_energy.item() - upd_a.free_energy.item()))
        max_obj_err = max(max_obj_err, p_rot_err, w_err)
        st_a = dict(upd_a.state_new)
        st_b = dict(upd_b.state_new)
        f_prev = f_cur

    tan_chk = verify_algorithmic_tangent(
        material, f_seq[0], f_seq[1], st_a, dt, eps=1.0e-6, rel_tol=1.0e-4
    )
    obj_ok = max_obj_err < 1.0e-10
    diss_ok = min_diss >= -1.0e-12
    passed = zero_ok and obj_ok and diss_ok and tan_chk.passed
    return StatefulAdmissionReport(
        model_name=material.model_name,
        content_hash=material.content_hash,
        zero_reference_passed=zero_ok,
        objectivity_passed=obj_ok,
        second_law_dissipation_passed=diss_ok,
        algorithmic_tangent_passed=tan_chk.passed,
        max_objectivity_error=max_obj_err,
        min_dissipation_seen=min_diss,
        tangent_rel_error=tan_chk.relative_error,
        passed=passed,
    )


def save_stateful_neural_material(
    material: StatefulNeuralMaterial,
    weights_path: Path | str,
    *,
    manifest_path: Path | str | None = None,
    base_dir: Path | str | None = None,
    material_name: str | None = None,
    run_admission: bool = True,
    metadata: Mapping[str, Any] | None = None,
) -> MaterialArtifactRef:
    """Persist ``StatefulNeuralMaterial`` to tamper-checked ``safetensors`` + JSON manifest."""
    if not isinstance(material, StatefulNeuralMaterial):
        raise TypeError("material must be a StatefulNeuralMaterial")
    w_path = Path(weights_path).resolve()
    w_path.parent.mkdir(parents=True, exist_ok=True)

    tensors = {
        k: v.detach().to(device="cpu", dtype=torch.float64).contiguous()
        for k, v in material.state_dict().items()
    }
    meta_dict = {
        "schema": STATEFUL_NEURAL_SCHEMA,
        "model_name": material.model_name,
        "config_json": json.dumps(material.config.document(), sort_keys=True),
        "content_hash": material.content_hash,
    }
    raw_bytes = save_safetensors_bytes(tensors, metadata=meta_dict)
    w_path.write_bytes(raw_bytes)
    w_sha = _sha256_bytes(raw_bytes)

    adm_passed: bool | None = None
    adm_sha: str | None = None
    if run_admission:
        rep = verify_stateful_neural_admission(material)
        adm_passed = rep.passed
        adm_sha = str(rep.document()["report_sha256"])

    if base_dir is not None:
        relpath = w_path.relative_to(Path(base_dir).resolve()).as_posix()
    elif manifest_path is not None:
        relpath = w_path.relative_to(Path(manifest_path).resolve().parent).as_posix()
    else:
        relpath = w_path.name

    ref = MaterialArtifactRef(
        kind=MaterialArtifactKind.STATEFUL_NEURAL,
        model_name=material.model_name,
        material_name=material_name or material.model_name,
        weights_relpath=relpath,
        weights_sha256=w_sha,
        content_hash=material.content_hash,
        admission_passed=adm_passed,
        admission_sha256=adm_sha,
        metadata={} if metadata is None else dict(metadata),
    )
    if manifest_path is not None:
        m_path = Path(manifest_path).resolve()
        m_path.parent.mkdir(parents=True, exist_ok=True)
        m_path.write_bytes(canonical_json_bytes(ref.to_manifest_document()) + b"\n")
    return ref


def load_stateful_neural_material(
    path: Path | str,
) -> tuple[StatefulNeuralMaterial, MaterialArtifactRef]:
    """Load and SHA-256-verify a persisted ``STATEFUL_NEURAL`` artifact (.json or .safetensors)."""
    src = Path(path).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"stateful neural material artifact not found: {src}")

    ref: MaterialArtifactRef | None = None
    if src.suffix.lower() == ".json":
        doc = json.loads(src.read_text(encoding="utf-8"))
        ref = MaterialArtifactRef.from_document(doc)
        if ref.kind is not MaterialArtifactKind.STATEFUL_NEURAL:
            raise ValueError(
                f"expected STATEFUL_NEURAL artifact, got {ref.kind.value!r}"
            )
        if not ref.weights_relpath:
            raise ValueError("STATEFUL_NEURAL manifest is missing weights_relpath")
        w_path = (src.parent / ref.weights_relpath).resolve()
        if not w_path.is_file():
            raise FileNotFoundError(f"stateful neural weights not found: {w_path}")
    else:
        w_path = src

    raw = w_path.read_bytes()
    actual_sha = _sha256_bytes(raw)
    if (
        ref is not None
        and ref.weights_sha256 is not None
        and actual_sha != ref.weights_sha256
    ):
        raise ValueError(
            f"stateful neural weights SHA-256 mismatch: expected {ref.weights_sha256}, "
            f"got {actual_sha}"
        )

    # Parse safetensors header metadata safely (no pickle)
    header_len = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    st_meta = header.get("__metadata__", {})
    if st_meta.get("schema") != STATEFUL_NEURAL_SCHEMA:
        raise ValueError(
            f"unexpected stateful neural safetensors schema {st_meta.get('schema')!r}"
        )
    cfg = StatefulNeuralConfig.from_document(json.loads(st_meta["config_json"]))
    model = StatefulNeuralMaterial(str(st_meta["model_name"]), cfg)
    tensors = load_safetensors_bytes(raw)
    model.load_state_dict(tensors, strict=True)

    if st_meta.get("content_hash") and model.content_hash != st_meta["content_hash"]:
        raise ValueError("stateful neural content_hash mismatch inside safetensors")
    if ref is not None:
        if ref.model_name != model.model_name:
            raise ValueError("stateful neural model_name mismatch with manifest")
        if ref.content_hash is not None and ref.content_hash != model.content_hash:
            raise ValueError("stateful neural content_hash mismatch with manifest")
        return model, ref

    return model, MaterialArtifactRef(
        kind=MaterialArtifactKind.STATEFUL_NEURAL,
        model_name=model.model_name,
        material_name=model.model_name,
        weights_relpath=w_path.name,
        weights_sha256=actual_sha,
        content_hash=model.content_hash,
    )


def fit_stateful_neural_material(
    material: StatefulNeuralMaterial,
    trajectories: Sequence[tuple[torch.Tensor, torch.Tensor, float]],
    *,
    epochs: int = 80,
    lr: float = 2.0e-2,
) -> dict[str, float]:
    """Fit ``StatefulNeuralMaterial`` to cyclic/relaxation ``(F_seq, P_target_seq, dt)`` data.

    Each trajectory has ``F_seq`` of shape ``(T, B, 3, 3)``, ``P_target_seq`` of shape
    ``(T, B, 3, 3)``, and step size ``dt > 0``. Uses exact differentiable IFT updates,
    preserving strict thermodynamic consistency at every optimizer iteration.
    """
    if not trajectories:
        raise ValueError("trajectories must be non-empty")
    opt = torch.optim.Adam(material.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(epochs, 1), eta_min=lr * 0.05
    )
    init_loss = 0.0
    final_loss = 0.0
    for ep in range(epochs):
        opt.zero_grad(set_to_none=True)
        total = torch.zeros((), dtype=torch.float64)
        n_steps_tot = 0
        for f_seq, p_ref_seq, dt in trajectories:
            t_len = int(f_seq.shape[0])
            b_shape = tuple(int(d) for d in f_seq.shape[1:-2])
            alpha = material.initial_state(
                b_shape, dtype=f_seq.dtype, device=f_seq.device
            )["alpha"]
            ref_scale = torch.linalg.vector_norm(p_ref_seq).clamp_min(1.0e-6)
            for k in range(t_len):
                p_pred, alpha, _, _ = material.step_differentiable(f_seq[k], alpha, dt)
                diff = p_pred - p_ref_seq[k]
                total = total + torch.sum(diff * diff) / (ref_scale * ref_scale)
                n_steps_tot += 1
        loss = total / float(max(n_steps_tot, 1))
        val = float(loss.detach().item())
        if ep == 0:
            init_loss = val
        final_loss = val
        loss.backward()  # type: ignore[no-untyped-call]
        torch.nn.utils.clip_grad_norm_(material.parameters(), max_norm=5.0)
        opt.step()
        sched.step()
    return {
        "initial_loss": init_loss,
        "final_loss": final_loss,
        "loss_reduction_x": init_loss / max(final_loss, 1.0e-12),
    }


__all__ = (
    "STATEFUL_NEURAL_MODEL_ID",
    "STATEFUL_NEURAL_PREFIX",
    "STATEFUL_NEURAL_SCHEMA",
    "MonotoneConvexScalarICNN",
    "StatefulAdmissionReport",
    "StatefulNeuralConfig",
    "StatefulNeuralMaterial",
    "fit_stateful_neural_material",
    "load_stateful_neural_material",
    "save_stateful_neural_material",
    "verify_stateful_neural_admission",
)
