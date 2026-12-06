"""FEM-free Energy-Form CANTO + Dual H(div) Stress Head training engine (W2.2).

Strictly obeys the ``piginot.training`` import boundary (zero ``piginot.fem``
or ``skfem`` imports). Trains :class:`CantoNurbsEnergyOperator` jointly with
optional :class:`MaxwellHDivStressHead` using displacement supervision + zero-
FEM constitutive-relation-error (CRE) consistency loss.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from piginot.operators.canto_nurbs import CantoNurbsEnergyOperator
from piginot.operators.dual_stress_head import (
    MaxwellHDivStressHead,
    constitutive_relation_error_3d,
    kinematic_linear_stress_3d,
)


@dataclass(frozen=True, slots=True)
class CantoTrainConfig:
    """Training hyperparameters for CANTO NURBS operator + dual stress head."""

    epochs: int = 25
    lr: float = 5.0e-3
    cre_loss_weight: float = 0.05
    youngs_modulus_mpa: float = 1000.0
    poisson_ratio: float = 0.30
    seed: int = 0


@dataclass(frozen=True, slots=True)
class CantoTrainSample:
    """One supervised CAD NURBS training sample."""

    control_points: torch.Tensor  # (1, P, Nu, Nv, 3)
    weights: torch.Tensor  # (1, P, Nu, Nv)
    query_xyz: torch.Tensor  # (1, Q, 3)
    parameters: torch.Tensor  # (1, ParamDim)
    target_displacement: torch.Tensor  # (1, Q, 3)


@dataclass(frozen=True, slots=True)
class CantoTrainResult:
    """Summary of a completed CANTO training run."""

    epochs: int
    initial_loss: float
    final_loss: float
    final_disp_mse: float
    final_cre_gap: float | None


def train_canto_nurbs_operator(
    operator: CantoNurbsEnergyOperator,
    samples: list[CantoTrainSample],
    *,
    dual_head: MaxwellHDivStressHead | None = None,
    config: CantoTrainConfig | None = None,
) -> CantoTrainResult:
    """Train CANTO operator (and optional H(div) Maxwell stress head) without FEM imports."""
    if not samples:
        raise ValueError("samples must be non-empty")
    cfg = CantoTrainConfig() if config is None else config
    torch.manual_seed(cfg.seed)

    params = list(operator.parameters())
    if dual_head is not None:
        params.extend(list(dual_head.parameters()))
    opt = torch.optim.Adam(params, lr=cfg.lr)

    initial_loss = 0.0
    final_loss = 0.0
    final_mse = 0.0
    final_cre: float | None = None

    for epoch in range(cfg.epochs):
        epoch_loss = 0.0
        epoch_mse = 0.0
        epoch_cre = 0.0
        for s in samples:
            opt.zero_grad()
            enc = operator.encode_nurbs_patches(s.control_points, s.weights)
            if dual_head is not None and cfg.cre_loss_weight > 0.0:
                q_req = s.query_xyz[0].detach().clone().requires_grad_(True)
                u_pred = operator.displacement(enc, q_req.unsqueeze(0), s.parameters)
                mse = torch.mean((u_pred - s.target_displacement) ** 2)
                s_kin = kinematic_linear_stress_3d(
                    u_pred[0],
                    q_req,
                    youngs_modulus_mpa=cfg.youngs_modulus_mpa,
                    poisson_ratio=cfg.poisson_ratio,
                    create_graph=True,
                )
                s_adm = dual_head.predict_admissible_stress(
                    enc, q_req, s.parameters[0], create_graph=True
                )
                cre = constitutive_relation_error_3d(
                    s_kin,
                    s_adm,
                    youngs_modulus_mpa=cfg.youngs_modulus_mpa,
                    poisson_ratio=cfg.poisson_ratio,
                )
                loss = mse + cfg.cre_loss_weight * cre
                epoch_cre += float(cre.detach().item())
            else:
                u_pred = operator.displacement(enc, s.query_xyz, s.parameters)
                mse = torch.mean((u_pred - s.target_displacement) ** 2)
                loss = mse

            torch.autograd.backward([loss])
            opt.step()
            epoch_loss += float(loss.detach().item())
            epoch_mse += float(mse.detach().item())

        n_s = float(len(samples))
        avg_loss = epoch_loss / n_s
        avg_mse = epoch_mse / n_s
        if epoch == 0:
            initial_loss = avg_loss
        final_loss = avg_loss
        final_mse = avg_mse
        if dual_head is not None and cfg.cre_loss_weight > 0.0:
            final_cre = epoch_cre / n_s

    return CantoTrainResult(
        epochs=cfg.epochs,
        initial_loss=initial_loss,
        final_loss=final_loss,
        final_disp_mse=final_mse,
        final_cre_gap=final_cre,
    )


__all__ = (
    "CantoTrainConfig",
    "CantoTrainResult",
    "CantoTrainSample",
    "train_canto_nurbs_operator",
)
