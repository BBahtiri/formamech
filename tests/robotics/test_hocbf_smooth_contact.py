"""Tests for W3.2 HOCBF, Buckling Regime Guard, and globally C^2 smooth gap contact."""

from __future__ import annotations

import numpy as np
import torch

from piginot.fem.smooth_gap_contact import (
    SmoothGapConfig,
    smooth_c2_gap_derivatives,
    smooth_c2_gap_potential,
    smooth_separating_hyperplane_contact,
)
from piginot.robotics.cbf import ControlSafetyState
from piginot.robotics.hocbf import (
    BucklingRegimeGuard,
    HigherOrderCbfSafetyFilter,
    HocbfBarrierSpec,
)
from piginot.robotics.newton_warp_bridge import from_dlpack_zero_copy


def test_hocbf_1khz_zero_violations_and_ood_safe_hold() -> None:
    """2nd-order soft continuum arm approaching fragile tissue limit: 0 violations with HOCBF."""
    dt = 0.001  # 1 kHz control loop
    tissue_limit_n = 2.0
    conformal_margin = 0.15

    # Continuum stiffness: contact_force(q) = 2.5 * q[0] + 0.4 * q[0]^2
    def field_fn(
        q: np.ndarray,
    ) -> tuple[dict[str, float], dict[str, np.ndarray], float]:
        q0 = float(q[0])
        force = 2.5 * q0 + 0.4 * q0 * q0
        dforce_dq = np.array([2.5 + 0.8 * q0], dtype=np.float64)
        ood_dist = float(abs(q0))  # OOD when |q0| > threshold
        return ({"tissue_force_n": force}, {"tissue_force_n": dforce_dq}, ood_dist)

    def dynamics_fn(q: np.ndarray, q_dot: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # Second-order damped soft arm: q_ddot = -1.5 q_dot - 0.8 q + u
        f_drift = -1.5 * q_dot - 0.8 * q
        g_mat = np.eye(1, dtype=np.float64)
        return (f_drift, g_mat)

    hocbf = HigherOrderCbfSafetyFilter(
        barriers=(
            HocbfBarrierSpec(
                name="tissue_force_n",
                safety_limit=tissue_limit_n,
                conformal_margin=conformal_margin,
                contact_margin=0.05,
                alpha_1=14.0,
                alpha_2=14.0,
            ),
        ),
        ood_threshold=2.5,
        u_min=np.array([-25.0], dtype=np.float64),
        u_max=np.array([25.0], dtype=np.float64),
    )

    # 1. Baseline unfiltered aggressive push -> violates tissue_limit_n!
    q_u = np.array([0.1], dtype=np.float64)
    qd_u = np.array([0.0], dtype=np.float64)
    u_cmd = np.array([12.0], dtype=np.float64)
    unfiltered_peak = 0.0
    for _ in range(600):
        f_d, g_m = dynamics_fn(q_u, qd_u)
        qd_u = qd_u + dt * (f_d + g_m @ u_cmd)
        q_u = q_u + dt * qd_u
        y_u, _, _ = field_fn(q_u)
        unfiltered_peak = max(unfiltered_peak, y_u["tissue_force_n"])
    assert unfiltered_peak > tissue_limit_n

    # 2. HOCBF-filtered 1 kHz closed-loop replay -> ZERO violations!
    q_s = np.array([0.1], dtype=np.float64)
    qd_s = np.array([0.0], dtype=np.float64)
    safe_peak = 0.0
    interventions = 0
    for _ in range(600):
        dec = hocbf.filter_action(
            q_s, qd_s, u_cmd, field_fn=field_fn, dynamics_fn=dynamics_fn
        )
        if dec.state is ControlSafetyState.CBF_MODIFIED:
            interventions += 1
        f_d, g_m = dynamics_fn(q_s, qd_s)
        qd_s = qd_s + dt * (f_d + g_m @ dec.u_safe)
        q_s = q_s + dt * qd_s
        y_s, _, _ = field_fn(q_s)
        safe_peak = max(safe_peak, y_s["tissue_force_n"])
    assert interventions >= 1
    assert safe_peak <= tissue_limit_n

    # 3. OOD perturbation -> fail-closed SAFE_HOLD_OOD
    dec_ood = hocbf.filter_action(
        np.array([4.0], dtype=np.float64),
        np.array([0.5], dtype=np.float64),
        u_cmd,
        field_fn=field_fn,
        dynamics_fn=dynamics_fn,
    )
    assert dec_ood.state is ControlSafetyState.SAFE_HOLD_OOD
    assert float(dec_ood.u_safe[0]) < 0.0  # active velocity braking


def test_buckling_guard_and_smooth_c2_gap_contact() -> None:
    # 1. Buckling regime guard detects tangent-stiffness collapse before snap-through
    k_ref = np.diag([10.0, 25.0, 40.0])
    guard = BucklingRegimeGuard(reference_min_eig=10.0, min_stability_ratio=0.15)
    v_ok = guard.check_tangent_matrix(k_ref)
    assert v_ok.stable is True and v_ok.recommended_state is ControlSafetyState.NOMINAL

    k_near_buckling = np.diag([0.8, 22.0, 39.0])
    v_crit = guard.check_tangent_matrix(k_near_buckling)
    assert v_crit.stable is False
    assert v_crit.recommended_state is ControlSafetyState.SAFE_HOLD_OOD

    # 2. Globally C^2 smoothness across d_hat boundary + non-vanishing far-field gradient
    cfg = SmoothGapConfig(
        d_hat_mm=0.5, ipc_stiffness=80.0, far_field_weight=2.0, far_field_length_mm=1.5
    )
    eps = 1.0e-7
    d_left = torch.tensor([cfg.d_hat_mm - eps], dtype=torch.float64)
    d_right = torch.tensor([cfg.d_hat_mm + eps], dtype=torch.float64)
    e_l, g_l, h_l = smooth_c2_gap_derivatives(d_left, cfg)
    e_r, g_r, h_r = smooth_c2_gap_derivatives(d_right, cfg)
    assert float(torch.abs(e_l - e_r).item()) < 1.0e-5
    assert float(torch.abs(g_l - g_r).item()) < 1.0e-4
    assert float(torch.abs(h_l - h_r).item()) < 1.0e-3

    # Strictly non-vanishing repulsive gradient even for d = 3.0 >> d_hat = 0.5
    d_far = torch.tensor([3.0], dtype=torch.float64, requires_grad=True)
    e_far = smooth_c2_gap_potential(d_far, cfg)
    (g_far_ad,) = torch.autograd.grad(e_far, d_far)
    assert float(g_far_ad.item()) < -1.0e-3

    # 3. Differentiable separating-hyperplane contact + DLPack zero-copy exchange
    pts_a = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 1.0, 0.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    pts_b = torch.tensor(
        [[2.2, 0.0, 0.0], [3.2, 0.0, 0.0], [2.7, 1.0, 0.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    res = smooth_separating_hyperplane_contact(pts_a, pts_b, config=cfg)
    assert float(res.signed_gap_mm.item()) > 0.5
    # Action-reaction Newton 3rd law: sum(forces_a) + sum(forces_b) == 0
    net_force = torch.sum(res.forces_on_a, dim=0) + torch.sum(res.forces_on_b, dim=0)
    assert float(torch.linalg.norm(net_force).item()) < 1.0e-10
    # Zero-copy DLPack export round-trip
    caps = res.dlpack_forces()
    fa_dl = from_dlpack_zero_copy(caps["forces_on_a"])
    assert torch.allclose(fa_dl, res.forces_on_a.detach())
