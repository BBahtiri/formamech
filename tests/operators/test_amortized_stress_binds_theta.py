"""Regression: the stress of ``theta`` must depend on ``theta`` (a prefix bug once made it a no-op)."""

from __future__ import annotations

import torch

from piginot.operators.amortized_constitutive import (
    AmortizedConstitutiveConfig,
    AmortizedPannOperator,
)


def test_stress_depends_on_theta_and_has_gradient() -> None:
    op = AmortizedPannOperator(AmortizedConstitutiveConfig())
    f = torch.eye(3, dtype=torch.float64).repeat(4, 1, 1) + 0.05 * torch.randn(
        4, 3, 3, dtype=torch.float64
    )
    th = op.theta_base.clone().requires_grad_(True)
    p0 = op.stress(th, f)
    p0.sum().backward()
    assert th.grad is not None and float(th.grad.norm()) > 0.0
    shifted = (op.theta_base + 0.5).clone()
    assert not torch.allclose(op.stress(shifted, f), p0.detach())
