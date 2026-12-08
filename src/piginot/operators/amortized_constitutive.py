"""Amortized polyconvex constitutive operator: one forward pass from full-field DIC to a material law.

Iterative inverse FEM (FEMU, EUCLID) identifies a hyperelastic law by solving many
forward problems. This operator is trained once on FEM-simulated experiments and
then maps a new experiment (full-field displacement frames plus reaction forces
at a fixed load-factor protocol) directly to a :class:`PolyconvexNeuralMaterial`.

Why the output is always admissible: the network predicts the *unconstrained*
parameters of the PANN, and the PANN maps any unconstrained vector to a strictly
polyconvex, objective, coercive, zero-anchored strain energy (``W(I) = 0``,
``P(I) = 0``). No prediction can leave the admissible set, so the Material
Admission checks in :mod:`piginot.materials.admission` remain a verification and
not a repair step.

Discretization independence: the encoder never sees nodal values. Each frame is
reduced to quantiles of element-wise principal stretches and the Jacobian plus
the reaction forces, so the same trained operator accepts meshes of any size.

This is a clean-room implementation of the idea in Flaschel, Liu & Kuhl,
"Neural operators solve inverse problems for constitutive model discovery"
(arXiv:2607.15049). It differs from the paper: the encoder uses invariant
quantiles instead of Laplacian eigenfunctions, and the output is a PANN rather
than the paper's operator families.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from piginot.materials.neural_polyconvex import (
    PolyconvexNeuralConfig,
    PolyconvexNeuralMaterial,
)

FloatArray = NDArray[np.float64]

QUANTILES: tuple[float, ...] = (0.10, 0.25, 0.50, 0.75, 0.90)
FEATURES_PER_FRAME = 3 * len(QUANTILES) + 1  # quantiles of (l1, l2, J) + load factor


def element_deformation_gradients(
    displacement: FloatArray, cells: NDArray[np.int64], d_phys: FloatArray
) -> FloatArray:
    """Per-element 2D ``F = I + sum_a u_a (x) grad N_a`` for P1 triangles (``Q = 1``)."""
    n_nodes = displacement.size // 2
    u = displacement.reshape(n_nodes, 2)[cells]  # (E, 3, 2)
    grad = np.einsum("eai,eaj->eij", u, d_phys[:, 0])  # (E, 2, 2)
    return np.asarray(grad + np.eye(2)[None], dtype=np.float64)


def frame_invariant_features(f2d: FloatArray) -> FloatArray:
    """Mesh-independent quantiles of principal stretches and ``J`` of one frame."""
    c = np.einsum("eki,ekj->eij", f2d, f2d)
    tr, det = c[:, 0, 0] + c[:, 1, 1], c[:, 0, 0] * c[:, 1, 1] - c[:, 0, 1] ** 2
    disc = np.sqrt(np.maximum(tr * tr - 4.0 * det, 0.0))
    l1 = np.sqrt(np.maximum(0.5 * (tr + disc), 1.0e-12))
    l2 = np.sqrt(np.maximum(0.5 * (tr - disc), 1.0e-12))
    j = np.linalg.det(f2d)
    qs = np.asarray(QUANTILES)
    out: FloatArray = np.concatenate(
        [np.quantile(l1, qs), np.quantile(l2, qs), np.quantile(j, qs)]
    ).astype(np.float64)
    return out


@dataclass(frozen=True, slots=True)
class FieldObservation:
    """One experiment: frames at a fixed load-factor protocol.

    ``frame_features`` is ``(L, FEATURES_PER_FRAME - 1)`` invariant features (see
    :func:`frame_invariant_features`), ``reactions`` is ``(L, R)`` in newtons.
    """

    load_factors: FloatArray
    frame_features: FloatArray
    reactions: FloatArray

    def __post_init__(self) -> None:
        lf = np.asarray(self.load_factors)
        if lf.ndim != 1 or self.frame_features.shape[0] != lf.shape[0]:
            raise ValueError("frame_features must have one row per load factor")
        if self.reactions.shape[0] != lf.shape[0]:
            raise ValueError("reactions must have one row per load factor")


@dataclass(frozen=True, slots=True)
class AmortizedConstitutiveConfig:
    pann: PolyconvexNeuralConfig = field(
        default_factory=lambda: PolyconvexNeuralConfig(
            hidden_dims=(12,),
            initial_shear_mpa=1.0,
            initial_bulk_mpa=3.0,
            min_shear_mpa=0.05,
            min_bulk_mpa=0.10,
            initial_icnn_scale=0.15,
            invariant_basis="isochoric_polyconvex",
            seed=0,
        )
    )
    n_reactions: int = 2
    reaction_scale_n: float = 10.0
    width: int = 128
    seed: int = 0


def theta_size(config: PolyconvexNeuralConfig) -> int:
    return sum(p.numel() for p in PolyconvexNeuralMaterial(config).parameters())


def material_to_theta(material: PolyconvexNeuralMaterial) -> torch.Tensor:
    """Flatten the unconstrained PANN parameters (the space where admissibility is free)."""
    return torch.cat([p.detach().reshape(-1) for p in material.parameters()])


class AmortizedPannOperator(nn.Module):
    """DeepSets encoder over frames, MLP head to unconstrained PANN parameters."""

    def __init__(self, config: AmortizedConstitutiveConfig | None = None) -> None:
        super().__init__()
        self.config = AmortizedConstitutiveConfig() if config is None else config
        cfg = self.config
        torch.manual_seed(cfg.seed)
        in_dim = FEATURES_PER_FRAME + cfg.n_reactions
        w = cfg.width
        self.frame_encoder = nn.Sequential(
            nn.Linear(in_dim, w), nn.GELU(), nn.Linear(w, w), nn.GELU()
        )
        self.head = nn.Sequential(
            nn.Linear(2 * w, w), nn.GELU(), nn.Linear(w, theta_size(cfg.pann))
        )
        self._template = PolyconvexNeuralMaterial(cfg.pann)
        base = material_to_theta(self._template)
        self.register_buffer("theta_base", base.to(torch.float64))
        self.double()
        # Start at the template material: residual zero at initialization.
        last = self.head[-1]
        assert isinstance(last, nn.Linear)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def frame_inputs(self, obs: FieldObservation) -> torch.Tensor:
        cfg = self.config
        lf = torch.as_tensor(obs.load_factors, dtype=torch.float64)[:, None]
        feats = torch.as_tensor(obs.frame_features, dtype=torch.float64)
        reac = (
            torch.as_tensor(obs.reactions, dtype=torch.float64) / cfg.reaction_scale_n
        )
        return torch.cat([lf, feats, reac], dim=1)

    def theta(self, inputs: torch.Tensor) -> torch.Tensor:
        """``(L, D)`` frame inputs (or ``(B, L, D)``) -> unconstrained parameters."""
        batched = inputs.ndim == 3
        x = inputs if batched else inputs[None]
        emb = self.frame_encoder(x)
        pooled = torch.cat([emb.mean(dim=1), emb.max(dim=1).values], dim=1)
        theta: torch.Tensor = self.theta_base + self.head(pooled)
        return theta if batched else theta[0]

    @torch.no_grad()
    def predict(self, obs: FieldObservation) -> PolyconvexNeuralMaterial:
        """One forward pass to an admissible-by-construction material."""
        return self.material_from_theta(self.theta(self.frame_inputs(obs)))

    def material_from_theta(self, theta: torch.Tensor) -> PolyconvexNeuralMaterial:
        material = copy.deepcopy(self._template)
        torch.nn.utils.vector_to_parameters(
            theta.detach().to(torch.float64), list(material.parameters())
        )
        return material

    def stress(self, theta: torch.Tensor, f3: torch.Tensor) -> torch.Tensor:
        """Differentiable first Piola stress of the material ``theta`` at ``f3`` ``(S, 3, 3)``."""
        names = [n for n, _ in self._template.named_parameters()]
        sizes = [p.numel() for p in self._template.parameters()]
        shapes = [tuple(p.shape) for p in self._template.parameters()]
        params = {
            f"material.{n}": chunk.reshape(s)
            for n, chunk, s in zip(
                names, torch.split(theta, sizes), shapes, strict=True
            )
        }
        f = f3.detach().clone().requires_grad_(True)
        out: torch.Tensor = torch.func.functional_call(
            _PiolaCall(self._template), params, (f,)
        )
        return out


class _PiolaCall(nn.Module):
    def __init__(self, material: PolyconvexNeuralMaterial) -> None:
        super().__init__()
        self.material = material

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        return self.material.first_piola(f)


def observation_from_frames(
    load_factors: Sequence[float],
    frame_f2d: Sequence[FloatArray],
    reactions: FloatArray,
) -> FieldObservation:
    """Build an observation from per-frame element deformation gradients."""
    feats = np.stack([frame_invariant_features(f) for f in frame_f2d])
    return FieldObservation(
        load_factors=np.asarray(load_factors, dtype=np.float64),
        frame_features=feats,
        reactions=np.asarray(reactions, dtype=np.float64),
    )


def stacked_state_document(op: AmortizedPannOperator) -> Mapping[str, object]:
    return {
        "schema": "formamech.amortized-constitutive-v1",
        "theta_size": int(torch.as_tensor(op.theta_base).numel()),
        "width": op.config.width,
        "n_reactions": op.config.n_reactions,
        "pann_hidden_dims": list(op.config.pann.hidden_dims),
        "quantiles": list(QUANTILES),
    }


__all__ = (
    "FEATURES_PER_FRAME",
    "QUANTILES",
    "AmortizedConstitutiveConfig",
    "AmortizedPannOperator",
    "FieldObservation",
    "element_deformation_gradients",
    "frame_invariant_features",
    "material_to_theta",
    "observation_from_frames",
    "stacked_state_document",
    "theta_size",
)
