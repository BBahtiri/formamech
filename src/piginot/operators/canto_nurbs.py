"""CAD-Native Tensor-Product NURBS Operator (CANTO) with exact shape autograd (W2.2).

Conditions FormaMech's :class:`~piginot.operators.surface_operator_3d.PhysicsSliceAttention`
directly on untrimmed NURBS patch control nets ``(P, w)`` from a
:class:`~piginot.cad.crg.CanonicalRegionGraph` (no voxelization or tetrahedral
remeshing required) while keeping exact higher-order autograd support for:

* Variational energy-form / Deep Ritz training.
* Zero-remesh exact CAD control-point shape gradients ``dJ / dP_control``
  wired directly into Agentic CAD sensitivity queries.

Byte-frozen ``energy_operator.py`` and ``architecture.py`` remain untouched;
``Surface3DEnergyOperator`` stays intact as the dual track for legacy meshes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

import numpy as np
import torch
from torch import nn

from piginot.cad.crg import CanonicalRegionGraph
from piginot.operators.surface_operator_3d import (
    PhysicsSliceAttention,
    _ExplicitMultiHeadAttention,
)

CANTO_ARCHITECTURE_ID: Final = "formamech-canto-nurbs-energy-v1"


@dataclass(frozen=True, slots=True)
class CantoNurbsConfig:
    """Hyperparameters for :class:`CantoNurbsEnergyOperator`."""

    parameter_dim: int = 2
    hidden_dim: int = 32
    latent_tokens: int = 12
    slice_count: int = 8
    num_heads: int = 4
    num_blocks: int = 2
    positional_frequencies: int = 3
    uv_grid_size: int = 4

    def __post_init__(self) -> None:
        if self.hidden_dim <= 0 or self.hidden_dim % self.num_heads != 0:
            raise ValueError("hidden_dim must be positive and divisible by num_heads")
        if self.latent_tokens < 1 or self.slice_count < 1 or self.num_blocks < 1:
            raise ValueError("latent_tokens, slice_count, num_blocks must be >= 1")
        if self.uv_grid_size < 2:
            raise ValueError("uv_grid_size must be >= 2")


@dataclass(frozen=True, slots=True)
class CantoGeometryEncoding:
    """Differentiable Perceiver-pooled CAD NURBS geometry latent code."""

    latent_tokens: torch.Tensor  # (B, L, D)
    origin: torch.Tensor  # (B, 3)
    extent: torch.Tensor  # (B, 3)


def _fourier_encode_3d(coords: torch.Tensor, num_freqs: int) -> torch.Tensor:
    """Smooth C^inf Fourier positional features for 3D coordinates ``(..., 3)``."""
    parts = [coords]
    for k in range(num_freqs):
        freq = (2.0**k) * math.pi
        parts.append(torch.sin(freq * coords))
        parts.append(torch.cos(freq * coords))
    return torch.cat(parts, dim=-1)


def _uniform_bspline_basis_matrix(
    n_ctrl: int,
    degree: int,
    n_samples: int,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Clamped uniform B-spline evaluation matrix ``(n_samples, n_ctrl)``."""
    n_internal = max(n_ctrl - degree - 1, 0)
    internal = (
        [float(i) / (n_internal + 1) for i in range(1, n_internal + 1)]
        if n_internal > 0
        else []
    )
    knots = [0.0] * (degree + 1) + internal + [1.0] * (degree + 1)
    k = np.asarray(knots, dtype=np.float64)
    ts = np.linspace(0.0, 1.0, n_samples)
    mat = np.zeros((n_samples, n_ctrl), dtype=np.float64)
    for row_i, t in enumerate(ts):
        basis = np.zeros(n_ctrl + degree, dtype=np.float64)
        for i in range(n_ctrl):
            if k[i] <= t < k[i + 1]:
                basis[i] = 1.0
        if t >= k[n_ctrl] - 1.0e-15:
            basis[:] = 0.0
            basis[n_ctrl - 1] = 1.0
        for p in range(1, degree + 1):
            nxt = np.zeros(n_ctrl + degree, dtype=np.float64)
            for i in range(n_ctrl):
                d1 = k[i + p] - k[i]
                d2 = k[i + p + 1] - k[i + 1]
                c1 = ((t - k[i]) / d1) * basis[i] if d1 > 1.0e-15 else 0.0
                c2 = ((k[i + p + 1] - t) / d2) * basis[i + 1] if d2 > 1.0e-15 else 0.0
                nxt[i] = c1 + c2
            basis = nxt
        mat[row_i] = basis[:n_ctrl]
    return torch.tensor(mat, dtype=dtype, device=device)


def evaluate_nurbs_patches_torch(
    control_points: torch.Tensor,
    weights: torch.Tensor,
    *,
    uv_grid_size: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiably evaluate batched NURBS patches ``(B, P, Nu, Nv, 3)`` -> ``(pts, normals)``.

    Returns surface points and approximate unit tangent normals of shape
    ``(B, P * uv_grid_size * uv_grid_size, 3)`` while preserving exact autograd
    gradients with respect to ``control_points`` and ``weights``.
    """
    b, n_patches, nu, nv, _ = control_points.shape
    deg_u = min(2, nu - 1)
    deg_v = min(2, nv - 1)
    bu = _uniform_bspline_basis_matrix(
        nu,
        deg_u,
        uv_grid_size,
        dtype=control_points.dtype,
        device=control_points.device,
    )
    bv = _uniform_bspline_basis_matrix(
        nv,
        deg_v,
        uv_grid_size,
        dtype=control_points.dtype,
        device=control_points.device,
    )
    # Differentiable rational surface evaluation S(u, v) = sum(Bu Bv w P) / sum(Bu Bv w)
    w_pts = control_points * weights.unsqueeze(-1)  # (B, P, Nu, Nv, 3)
    num = torch.einsum("mu,nv,bpuvk->bpmnk", bu, bv, w_pts)
    den = torch.einsum("mu,nv,bpuv->bpmn", bu, bv, weights).clamp_min(1.0e-12)
    surf = num / den.unsqueeze(-1)  # (B, P, M, M, 3)

    # Smooth finite-difference tangent vectors on the evaluated (u, v) grid
    du = torch.zeros_like(surf)
    du[:, :, 1:-1, :, :] = 0.5 * (surf[:, :, 2:, :, :] - surf[:, :, :-2, :, :])
    du[:, :, 0, :, :] = surf[:, :, 1, :, :] - surf[:, :, 0, :, :]
    du[:, :, -1, :, :] = surf[:, :, -1, :, :] - surf[:, :, -2, :, :]

    dv = torch.zeros_like(surf)
    dv[:, :, :, 1:-1, :] = 0.5 * (surf[:, :, :, 2:, :] - surf[:, :, :, :-2, :])
    dv[:, :, :, 0, :] = surf[:, :, :, 1, :] - surf[:, :, :, 0, :]
    dv[:, :, :, -1, :] = surf[:, :, :, -1, :] - surf[:, :, :, -2, :]

    normals_raw = torch.linalg.cross(du, dv, dim=-1)
    n_norm = torch.sqrt(
        torch.sum(normals_raw * normals_raw, dim=-1, keepdim=True) + 1.0e-12
    )
    normals = normals_raw / n_norm

    n_tokens = n_patches * uv_grid_size * uv_grid_size
    return surf.reshape(b, n_tokens, 3), normals.reshape(b, n_tokens, 3)


def extract_crg_nurbs_tensors(
    crg: CanonicalRegionGraph,
    *,
    dtype: torch.dtype = torch.float64,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor, tuple[str, ...]]:
    """Stack all NURBS patches in a :class:`CanonicalRegionGraph` into uniform tensors.

    Returns ``(control_points (1, P, Nu, Nv, 3), weights (1, P, Nu, Nv), face_ids)``.
    """
    if not crg.regions:
        raise ValueError("CRG contains no regions")
    shapes = {r.nurbs_patch.shape for r in crg.regions}
    if len(shapes) != 1:
        raise ValueError(
            f"All CRG patches must share uniform (Nu, Nv) net shape for batching, got {shapes}"
        )
    ctrl_list = [r.nurbs_patch.control_points_array() for r in crg.regions]
    w_list = [r.nurbs_patch.weights_array() for r in crg.regions]
    face_ids = tuple(r.canonical_face_id for r in crg.regions)
    ctrl = torch.tensor(
        np.stack(ctrl_list, axis=0), dtype=dtype, device=device
    ).unsqueeze(0)
    wts = torch.tensor(np.stack(w_list, axis=0), dtype=dtype, device=device).unsqueeze(
        0
    )
    return ctrl, wts, face_ids


class CantoNurbsEnergyOperator(nn.Module):
    """Perceiver-pooled NURBS CAD operator with PhysicsSliceAttention & exact shape autograd."""

    def __init__(self, config: CantoNurbsConfig | None = None) -> None:
        super().__init__()
        self.config = CantoNurbsConfig() if config is None else config
        d = self.config.hidden_dim
        pos_dim = 3 * (1 + 2 * self.config.positional_frequencies)

        self.surface_embed = nn.Sequential(
            nn.Linear(pos_dim + 3, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.slice_blocks = nn.ModuleList(
            [
                PhysicsSliceAttention(
                    hidden_dim=d,
                    slice_count=self.config.slice_count,
                    num_heads=self.config.num_heads,
                )
                for _ in range(self.config.num_blocks)
            ]
        )
        self.latent_queries = nn.Parameter(
            torch.randn(1, self.config.latent_tokens, d) * (1.0 / math.sqrt(d))
        )
        self.perceiver_pool = _ExplicitMultiHeadAttention(d, self.config.num_heads)
        self.perceiver_norm = nn.LayerNorm(d)

        self.query_embed = nn.Sequential(
            nn.Linear(pos_dim + self.config.parameter_dim, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.decoder_attn = _ExplicitMultiHeadAttention(d, self.config.num_heads)
        self.decoder_norm = nn.LayerNorm(d)
        self.disp_head = nn.Sequential(
            nn.Linear(d, d),
            nn.SiLU(),
            nn.Linear(d, 3),
        )

    def encode_nurbs_patches(
        self,
        control_points: torch.Tensor,
        weights: torch.Tensor,
    ) -> CantoGeometryEncoding:
        """Encode raw NURBS control points ``(B, P, Nu, Nv, 3)`` into Perceiver latents."""
        pts, normals = evaluate_nurbs_patches_torch(
            control_points, weights, uv_grid_size=self.config.uv_grid_size
        )
        origin = torch.mean(pts, dim=1)  # (B, 3)
        centered = pts - origin.unsqueeze(1)
        # Smooth C^inf RMS extent avoids non-differentiable ties on symmetric CAD parts
        extent = torch.sqrt(torch.mean(centered * centered, dim=1) + 1.0e-6)  # (B, 3)
        norm_pts = centered / extent.unsqueeze(1)

        feats = torch.cat(
            [
                _fourier_encode_3d(norm_pts, self.config.positional_frequencies),
                normals,
            ],
            dim=-1,
        )
        h: torch.Tensor = self.surface_embed(feats)
        for blk in self.slice_blocks:
            h, _ = blk(h)

        b = control_points.shape[0]
        q_lat = self.latent_queries.expand(b, -1, -1)
        lat = self.perceiver_norm(q_lat + self.perceiver_pool(q_lat, h, h))
        return CantoGeometryEncoding(latent_tokens=lat, origin=origin, extent=extent)

    def decode_features(
        self,
        encoding: CantoGeometryEncoding,
        query_xyz: torch.Tensor,
        parameters: torch.Tensor,
    ) -> torch.Tensor:
        """Decode latent geometry features ``(B, Q, D)`` at arbitrary 3D query points."""
        b, q, _ = query_xyz.shape
        norm_q = (query_xyz - encoding.origin.unsqueeze(1)) / encoding.extent.unsqueeze(
            1
        )
        p_exp = parameters.unsqueeze(1).expand(b, q, -1)
        q_in = torch.cat(
            [_fourier_encode_3d(norm_q, self.config.positional_frequencies), p_exp],
            dim=-1,
        )
        qh: torch.Tensor = self.query_embed(q_in)
        lat = encoding.latent_tokens
        out: torch.Tensor = self.decoder_norm(qh + self.decoder_attn(qh, lat, lat))
        return out

    def displacement(
        self,
        encoding: CantoGeometryEncoding,
        query_xyz: torch.Tensor,
        parameters: torch.Tensor,
        *,
        lifting_offset: torch.Tensor | None = None,
        lifting_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict 3D displacement field ``(B, Q, 3)`` with optional exact ADF lifting."""
        feat = self.decode_features(encoding, query_xyz, parameters)
        raw_u: torch.Tensor = self.disp_head(feat)
        if lifting_scale is not None:
            raw_u = raw_u * lifting_scale
        if lifting_offset is not None:
            raw_u = raw_u + lifting_offset
        return raw_u

    def compute_control_point_sensitivities(
        self,
        control_points: torch.Tensor,
        weights: torch.Tensor,
        query_xyz: torch.Tensor,
        parameters: torch.Tensor,
        *,
        objective: str = "displacement_energy",
        lifting_offset: torch.Tensor | None = None,
        lifting_scale: torch.Tensor | None = None,
    ) -> tuple[float, torch.Tensor]:
        """Compute exact zero-remesh autograd shape derivative ``dJ / dP_control``."""
        if objective not in ("displacement_energy", "max_displacement_lse"):
            raise ValueError(
                f"unsupported objective {objective!r}; expected 'displacement_energy' or 'max_displacement_lse'"
            )
        cp = control_points.detach().clone().requires_grad_(True)
        enc = self.encode_nurbs_patches(cp, weights)
        u = self.displacement(
            enc,
            query_xyz,
            parameters,
            lifting_offset=lifting_offset,
            lifting_scale=lifting_scale,
        )
        if objective == "displacement_energy":
            j_val = 0.5 * torch.mean(torch.sum(u * u, dim=-1))
        else:
            u_norm = torch.sqrt(torch.sum(u * u, dim=-1) + 1.0e-12)
            j_val = (1.0 / 20.0) * torch.logsumexp(20.0 * u_norm, dim=-1).mean()
        (grad_cp,) = torch.autograd.grad(j_val, cp, create_graph=False)
        return float(j_val.detach().item()), grad_cp.detach()


__all__ = (
    "CANTO_ARCHITECTURE_ID",
    "CantoGeometryEncoding",
    "CantoNurbsConfig",
    "CantoNurbsEnergyOperator",
    "evaluate_nurbs_patches_torch",
    "extract_crg_nurbs_tensors",
)
