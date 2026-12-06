"""Identically divergence-free Maxwell stress-potential H(div) head for zero-FEM CRE (W2.2).

Constructs a symmetric 3D statically admissible stress tensor field
``sigma(x)`` directly from 3 smooth scalar Maxwell stress potentials
``phi = (phi_1, phi_2, phi_3)``:

.. math::

    \\sigma_{xx} = \\partial_{yy}\\phi_3 + \\partial_{zz}\\phi_2,\\quad
    \\sigma_{yy} = \\partial_{zz}\\phi_1 + \\partial_{xx}\\phi_3,\\quad
    \\sigma_{zz} = \\partial_{xx}\\phi_2 + \\partial_{yy}\\phi_1

.. math::

    \\sigma_{xy} = -\\partial_{xy}\\phi_3,\\quad
    \\sigma_{yz} = -\\partial_{yz}\\phi_1,\\quad
    \\sigma_{xz} = -\\partial_{xz}\\phi_2

By equality of mixed partials, ``div(sigma) == 0`` **identically** everywhere
in 3D for any smooth neural parameterization of ``phi(x)``, enabling zero-FEM-
assembly Prager-Synge Constitutive Relation Error (CRE) upper bounds directly
from ``||sigma_kin(u_hat) - sigma_maxwell||_{C^{-1}}``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn

from piginot.operators.canto_nurbs import CantoGeometryEncoding, _fourier_encode_3d


@dataclass(frozen=True, slots=True)
class DualStressHeadConfig:
    """Configuration for :class:`MaxwellHDivStressHead`."""

    latent_dim: int = 32
    parameter_dim: int = 2
    hidden_dim: int = 32
    positional_frequencies: int = 2


def maxwell_stress_from_potentials(
    phi: torch.Tensor,
    coords: torch.Tensor,
    *,
    create_graph: bool = True,
) -> torch.Tensor:
    """Compute identically divergence-free Voigt stress ``(Q, 6)`` from Maxwell ``phi (Q, 3)``.

    Voigt ordering matches :mod:`piginot.certify.hypercircle_3d_bridge`:
    ``[sxx, syy, szz, syz, sxz, sxy]``.
    """
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError("coords must have shape (Q, 3) with requires_grad=True")
    if phi.shape != coords.shape:
        raise ValueError("phi must have shape (Q, 3)")

    grads = []
    for c_idx in range(3):
        (g_c,) = torch.autograd.grad(
            phi[:, c_idx].sum(),
            coords,
            create_graph=True,
            retain_graph=True,
        )
        grads.append(g_c)  # each (Q, 3) = [d/dx, d/dy, d/dz]

    # Second derivatives needed for Maxwell tensor:
    # phi_1 (idx 0): d_zz, d_yy, d_yz
    (g0_y,) = torch.autograd.grad(
        grads[0][:, 1].sum(), coords, create_graph=create_graph, retain_graph=True
    )
    (g0_z,) = torch.autograd.grad(
        grads[0][:, 2].sum(), coords, create_graph=create_graph, retain_graph=True
    )
    phi1_yy = g0_y[:, 1]
    phi1_zz = g0_z[:, 2]
    phi1_yz = g0_y[:, 2]

    # phi_2 (idx 1): d_zz, d_xx, d_xz
    (g1_x,) = torch.autograd.grad(
        grads[1][:, 0].sum(), coords, create_graph=create_graph, retain_graph=True
    )
    (g1_z,) = torch.autograd.grad(
        grads[1][:, 2].sum(), coords, create_graph=create_graph, retain_graph=True
    )
    phi2_xx = g1_x[:, 0]
    phi2_zz = g1_z[:, 2]
    phi2_xz = g1_x[:, 2]

    # phi_3 (idx 2): d_yy, d_xx, d_xy
    (g2_x,) = torch.autograd.grad(
        grads[2][:, 0].sum(), coords, create_graph=create_graph, retain_graph=True
    )
    (g2_y,) = torch.autograd.grad(
        grads[2][:, 1].sum(), coords, create_graph=create_graph, retain_graph=True
    )
    phi3_xx = g2_x[:, 0]
    phi3_yy = g2_y[:, 1]
    phi3_xy = g2_x[:, 1]

    sxx = phi3_yy + phi2_zz
    syy = phi1_zz + phi3_xx
    szz = phi2_xx + phi1_yy
    syz = -phi1_yz
    sxz = -phi2_xz
    sxy = -phi3_xy
    return torch.stack([sxx, syy, szz, syz, sxz, sxy], dim=-1)


def stress_divergence_3d(
    sigma_voigt: torch.Tensor,
    coords: torch.Tensor,
) -> torch.Tensor:
    """Compute ``div(sigma)`` ``(Q, 3)`` via autograd to verify exact equilibrium."""
    sxx, syy, szz, syz, sxz, sxy = sigma_voigt.unbind(dim=-1)
    (g_sxx,) = torch.autograd.grad(sxx.sum(), coords, retain_graph=True)
    (g_syy,) = torch.autograd.grad(syy.sum(), coords, retain_graph=True)
    (g_szz,) = torch.autograd.grad(szz.sum(), coords, retain_graph=True)
    (g_syz,) = torch.autograd.grad(syz.sum(), coords, retain_graph=True)
    (g_sxz,) = torch.autograd.grad(sxz.sum(), coords, retain_graph=True)
    (g_sxy,) = torch.autograd.grad(sxy.sum(), coords, retain_graph=True)

    div_x = g_sxx[:, 0] + g_sxy[:, 1] + g_sxz[:, 2]
    div_y = g_sxy[:, 0] + g_syy[:, 1] + g_syz[:, 2]
    div_z = g_sxz[:, 0] + g_syz[:, 1] + g_szz[:, 2]
    return torch.stack([div_x, div_y, div_z], dim=-1)


def kinematic_linear_stress_3d(
    u: torch.Tensor,
    coords: torch.Tensor,
    *,
    youngs_modulus_mpa: float,
    poisson_ratio: float,
    create_graph: bool = True,
) -> torch.Tensor:
    """Compute 3D linear elastic Cauchy stress Voigt ``(Q, 6)`` from smooth ``u(x)``."""
    mu = youngs_modulus_mpa / (2.0 * (1.0 + poisson_ratio))
    lam = (
        youngs_modulus_mpa
        * poisson_ratio
        / ((1.0 + poisson_ratio) * (1.0 - 2.0 * poisson_ratio))
    )
    grads = []
    for c_idx in range(3):
        (gc,) = torch.autograd.grad(
            u[:, c_idx].sum(), coords, create_graph=create_graph, retain_graph=True
        )
        grads.append(gc)
    exx = grads[0][:, 0]
    eyy = grads[1][:, 1]
    ezz = grads[2][:, 2]
    tr = exx + eyy + ezz
    sxx = lam * tr + 2.0 * mu * exx
    syy = lam * tr + 2.0 * mu * eyy
    szz = lam * tr + 2.0 * mu * ezz
    syz = mu * (grads[1][:, 2] + grads[2][:, 1])
    sxz = mu * (grads[0][:, 2] + grads[2][:, 0])
    sxy = mu * (grads[0][:, 1] + grads[1][:, 0])
    return torch.stack([sxx, syy, szz, syz, sxz, sxy], dim=-1)


def constitutive_relation_error_3d(
    sigma_kin: torch.Tensor,
    sigma_adm: torch.Tensor,
    *,
    youngs_modulus_mpa: float,
    poisson_ratio: float,
    quadrature_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute global Prager-Synge CRE norm ``sqrt(int (ds : C^{-1} : ds) dV)``."""
    ds = sigma_kin - sigma_adm  # (..., 6)
    sxx, syy, szz, syz, sxz, sxy = ds.unbind(dim=-1)
    tr = sxx + syy + szz
    inv_e = 1.0 / float(youngs_modulus_mpa)
    nu = float(poisson_ratio)
    # Exact isotropic complementary energy density 2 * W*(ds) = ds : C^{-1} : ds
    density = inv_e * (
        (1.0 + nu) * (sxx**2 + syy**2 + szz**2 + 2.0 * (syz**2 + sxz**2 + sxy**2))
        - nu * (tr**2)
    ).clamp_min(0.0)
    if quadrature_weights is None:
        return torch.sqrt(torch.mean(density) + 1.0e-18)
    return torch.sqrt(torch.sum(density * quadrature_weights) + 1.0e-18)


class MaxwellHDivStressHead(nn.Module):
    """Smooth neural Maxwell potential head emitting identically div-free 3D stress."""

    def __init__(self, config: DualStressHeadConfig | None = None) -> None:
        super().__init__()
        self.config = DualStressHeadConfig() if config is None else config
        pos_dim = 3 * (1 + 2 * self.config.positional_frequencies)
        in_dim = pos_dim + self.config.latent_dim + self.config.parameter_dim
        h = self.config.hidden_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, h),
            nn.SiLU(),
            nn.Linear(h, h),
            nn.SiLU(),
            nn.Linear(h, 3),
        )
        # Learnable constant symmetric stress bias (always div-free!)
        self.const_stress = nn.Parameter(torch.zeros(6))

    def predict_potentials(
        self,
        encoding: CantoGeometryEncoding,
        coords: torch.Tensor,
        parameters: torch.Tensor,
    ) -> torch.Tensor:
        """Return Maxwell scalar potentials ``phi (Q, 3)`` for a single solid (B=1)."""
        q = coords.shape[0]
        origin = encoding.origin[0]
        extent = encoding.extent[0]
        norm_q = (coords - origin.unsqueeze(0)) / extent.unsqueeze(0)
        z_global = torch.mean(encoding.latent_tokens[0], dim=0, keepdim=True).expand(
            q, -1
        )
        p_vec = parameters.reshape(1, -1).expand(q, -1)
        inp = torch.cat(
            [
                _fourier_encode_3d(norm_q, self.config.positional_frequencies),
                z_global,
                p_vec,
            ],
            dim=-1,
        )
        phi: torch.Tensor = self.net(inp)
        # Scale by extent^2 so second derivatives stay O(1) across part sizes
        scale = float(math.pow(float(torch.mean(extent).detach().item()), 2))
        return phi * scale

    def predict_admissible_stress(
        self,
        encoding: CantoGeometryEncoding,
        coords: torch.Tensor,
        parameters: torch.Tensor,
        *,
        create_graph: bool = True,
    ) -> torch.Tensor:
        """Predict identically divergence-free Voigt stress ``(Q, 6)`` at ``coords``."""
        phi = self.predict_potentials(encoding, coords, parameters)
        s_var = maxwell_stress_from_potentials(phi, coords, create_graph=create_graph)
        return s_var + self.const_stress.unsqueeze(0)


__all__ = (
    "DualStressHeadConfig",
    "MaxwellHDivStressHead",
    "constitutive_relation_error_3d",
    "kinematic_linear_stress_3d",
    "maxwell_stress_from_potentials",
    "stress_divergence_3d",
)
