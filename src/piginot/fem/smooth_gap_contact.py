"""Globally C^2-smooth separating-hyperplane contact gap potential (W3.2).

Augments FormaMech's clamped IPC log-barrier (:mod:`piginot.fem.ipc_contact_3d`)
with a globally :math:`C^2`-smooth repulsive far-field separating-hyperplane
potential for differentiable robotics motion planning, HOCBF contact margins,
and zero-copy DLPack export to Newton (Warp) / Genesis World:

.. math::

    B_{\\text{smooth}}(d) = \\underbrace{b_{\\text{IPC}}(d; \\hat{d})}_{C^2 \\text{ at } d=\\hat{d},\\; \\to +\\infty \\text{ as } d \\to 0^+}
    + \\underbrace{\\kappa_{\\text{far}} \\exp\\!(-d / \\ell_{\\text{far}})}_{C^\\infty \\text{ globally non-vanishing gradient}}

Key mathematical invariants:
1. **Zero tunneling:** :math:`B_{\\text{smooth}}(d) \\to +\\infty` as :math:`d \\to 0^+`.
2. **Global :math:`C^2` continuity:** Exact match of energy, first derivative,
   and second derivative across :math:`d = \\hat{d}` since :math:`b_{\\text{IPC}}(\\hat{d}) = b'_{\\text{IPC}}(\\hat{d}) = b''_{\\text{IPC}}(\\hat{d}) = 0`.
3. **Non-vanishing planning gradients:** :math:`\\partial B_{\\text{smooth}} / \\partial d < 0`
   strictly for all :math:`d > 0` (even when :math:`d > \\hat{d}`), preventing zero-gradient
   dead zones in differentiable trajectory optimization and HOCBF barrier filtering.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Final

import torch

SMOOTH_GAP_SCHEMA: Final = "formamech.smooth-c2-gap-contact-v1"


@dataclass(frozen=True, slots=True)
class SmoothGapConfig:
    """Parameters governing globally C^2-smooth separating-hyperplane contact."""

    d_hat_mm: float = 0.5
    ipc_stiffness: float = 100.0
    far_field_weight: float = 1.0
    far_field_length_mm: float = 2.0
    logsumexp_beta: float = 25.0  # sharpness of smooth min-distance / hyperplane

    def __post_init__(self) -> None:
        if self.d_hat_mm <= 0.0 or not math.isfinite(self.d_hat_mm):
            raise ValueError("d_hat_mm must be finite and strictly positive")
        if self.ipc_stiffness <= 0.0 or not math.isfinite(self.ipc_stiffness):
            raise ValueError("ipc_stiffness must be finite and strictly positive")
        if self.far_field_weight < 0.0 or not math.isfinite(self.far_field_weight):
            raise ValueError("far_field_weight must be finite and nonnegative")
        if self.far_field_length_mm <= 0.0 or not math.isfinite(
            self.far_field_length_mm
        ):
            raise ValueError("far_field_length_mm must be finite and strictly positive")
        if self.logsumexp_beta <= 0.0 or not math.isfinite(self.logsumexp_beta):
            raise ValueError("logsumexp_beta must be finite and strictly positive")


def smooth_c2_gap_potential(
    gap: torch.Tensor,
    config: SmoothGapConfig | None = None,
) -> torch.Tensor:
    """Evaluate globally C^2-smooth contact barrier potential ``B_smooth(gap)``."""
    cfg = config or SmoothGapConfig()
    if bool(torch.any(gap <= 0.0)):
        raise ValueError("smooth_c2_gap_potential requires strictly positive gap d > 0")

    d_hat = cfg.d_hat_mm
    active = gap < d_hat
    # Clamp safe_d inside log to avoid NaN gradients in inactive branch
    safe_d = torch.where(active, gap, torch.full_like(gap, d_hat))
    ipc_term = torch.where(
        active,
        -cfg.ipc_stiffness * ((safe_d - d_hat) ** 2) * torch.log(safe_d / d_hat),
        torch.zeros_like(gap),
    )
    far_term = cfg.far_field_weight * torch.exp(-gap / cfg.far_field_length_mm)
    return ipc_term + far_term


def smooth_c2_gap_derivatives(
    gap: torch.Tensor,
    config: SmoothGapConfig | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return exact analytical ``(energy, dE/dd, d^2E/dd^2)`` verifying C^2 smoothness."""
    cfg = config or SmoothGapConfig()
    if bool(torch.any(gap <= 0.0)):
        raise ValueError(
            "smooth_c2_gap_derivatives requires strictly positive gap d > 0"
        )

    d_hat = cfg.d_hat_mm
    active = gap < d_hat
    safe_d = torch.where(active, gap, torch.full_like(gap, d_hat))
    log_ratio = torch.log(safe_d / d_hat)
    diff = safe_d - d_hat

    e_ipc = torch.where(
        active, -cfg.ipc_stiffness * (diff * diff) * log_ratio, torch.zeros_like(gap)
    )
    g_ipc = torch.where(
        active,
        -cfg.ipc_stiffness * (2.0 * diff * log_ratio + (diff * diff) / safe_d),
        torch.zeros_like(gap),
    )
    h_ipc = torch.where(
        active,
        -cfg.ipc_stiffness
        * (2.0 * log_ratio + 4.0 * diff / safe_d - (diff * diff) / (safe_d * safe_d)),
        torch.zeros_like(gap),
    )

    ell = cfg.far_field_length_mm
    exp_term = cfg.far_field_weight * torch.exp(-gap / ell)
    e_far = exp_term
    g_far = -exp_term / ell
    h_far = exp_term / (ell * ell)
    return (e_ipc + e_far, g_ipc + g_far, h_ipc + h_far)


@dataclass(frozen=True, slots=True)
class SmoothSeparatingContactResult:
    """Differentiable separating-hyperplane witness, gap, energy, and nodal forces."""

    separating_normal: torch.Tensor  # (3,) unit witness vector from A -> B
    signed_gap_mm: torch.Tensor  # scalar smooth separating gap (> 0 if separated)
    contact_energy: torch.Tensor  # scalar globally C^2 potential energy
    forces_on_a: torch.Tensor  # (Na, 3) = -dE/dx_a
    forces_on_b: torch.Tensor  # (Nb, 3) = -dE/dx_b

    def dlpack_forces(self) -> dict[str, Any]:
        """Export zero-copy DLPack capsules for Newton (Warp) / Genesis World."""
        return {
            "separating_normal": self.separating_normal.detach()
            .contiguous()
            .__dlpack__(),
            "forces_on_a": self.forces_on_a.detach().contiguous().__dlpack__(),
            "forces_on_b": self.forces_on_b.detach().contiguous().__dlpack__(),
        }


def smooth_separating_hyperplane_contact(
    points_a: torch.Tensor,
    points_b: torch.Tensor,
    *,
    config: SmoothGapConfig | None = None,
) -> SmoothSeparatingContactResult:
    """Compute differentiable separating-hyperplane gap & globally C^2 contact forces.

    Constructs a smooth separating normal from the centroids of bodies A and B,
    evaluates the smooth support gap ``min_{b in B} (n . b) - max_{a in A} (n . a)``
    using temperature-controlled log-sum-exp, and differentiates ``B_smooth(gap)``
    with respect to both bodies' vertices.
    """
    cfg = config or SmoothGapConfig()
    pa = (
        points_a
        if points_a.requires_grad
        else points_a.detach().clone().requires_grad_(True)
    )
    pb = (
        points_b
        if points_b.requires_grad
        else points_b.detach().clone().requires_grad_(True)
    )

    c_a = torch.mean(pa, dim=0)
    c_b = torch.mean(pb, dim=0)
    diff_c = c_b - c_a
    n_sep = diff_c / torch.sqrt(torch.sum(diff_c * diff_c) + 1.0e-12)

    proj_a = pa @ n_sep
    proj_b = pb @ n_sep
    beta = cfg.logsumexp_beta

    # Smooth max(proj_a) and smooth min(proj_b) (strictly conservative inner margin)
    smax_a = torch.logsumexp(beta * proj_a, dim=0) / beta
    smin_b = -torch.logsumexp(-beta * proj_b, dim=0) / beta
    gap = smin_b - smax_a

    # Enforce strict positive gap for barrier evaluation (zero-tunneling guard)
    if float(gap.item()) <= 1.0e-9:
        raise ValueError(
            f"Separating-hyperplane penetration detected (gap={float(gap.item()):.4e} <= 0)"
        )

    energy = smooth_c2_gap_potential(gap, cfg)
    grad_a, grad_b = torch.autograd.grad(energy, (pa, pb), create_graph=True)
    return SmoothSeparatingContactResult(
        separating_normal=n_sep,
        signed_gap_mm=gap,
        contact_energy=energy,
        forces_on_a=-grad_a,
        forces_on_b=-grad_b,
    )


__all__ = (
    "SMOOTH_GAP_SCHEMA",
    "SmoothGapConfig",
    "SmoothSeparatingContactResult",
    "smooth_c2_gap_derivatives",
    "smooth_c2_gap_potential",
    "smooth_separating_hyperplane_contact",
)
