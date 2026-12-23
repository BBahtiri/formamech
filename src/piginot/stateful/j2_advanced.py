"""Advanced 3D elastoplasticity: combined kinematic-isotropic & finite-strain J2 (V3-4B).

Provides two ``ConstitutiveModel``-compliant 3D plasticity kernels:

1. :class:`J2CombinedHardeningPlasticity`: small-strain 3D J2 plasticity with
   Armstrong-Frederick nonlinear kinematic hardening (capturing the Bauschinger
   effect under cyclic reversals), linear + Voce isotropic hardening, optional
   temperature softening via ``temperature``, and exact closed-form consistent
   algorithmic tangent.
2. :class:`FiniteStrainJ2Plasticity`: multiplicative finite-strain J2 plasticity
   (``F = F_e F_p``) via spectral Hencky logarithmic-strain exponential-map
   return mapping, exact consistent tangent ``dP/dF``, and thermodynamic guards.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

import torch

from piginot.contracts.stateful import StateSchema, StateVariableSpec
from piginot.stateful.constitutive import MaterialUpdate

J2_COMBINED_MODEL_ID: Final = "j2_combined_kinematic_voce_v1"
FINITE_J2_MODEL_ID: Final = "finite_strain_j2_hencky_v1"


@dataclass(frozen=True, slots=True)
class J2CombinedHardeningConfig:
    """Parameters for 3D combined kinematic (Armstrong-Frederick) + Voce J2 plasticity."""

    youngs_modulus_mpa: float = 70_000.0
    poisson_ratio: float = 0.33
    yield_stress_mpa: float = 200.0
    linear_hardening_mpa: float = 500.0
    voce_saturation_mpa: float = 40.0
    voce_rate: float = 20.0
    kinematic_modulus_mpa: float = 4_000.0
    kinematic_recovery: float = 15.0
    thermal_softening_per_k: float = 0.0
    reference_temp_k: float = 293.15

    def __post_init__(self) -> None:
        if not math.isfinite(self.youngs_modulus_mpa) or self.youngs_modulus_mpa <= 0.0:
            raise ValueError("youngs_modulus_mpa must be positive")
        if not (-1.0 < self.poisson_ratio < 0.5):
            raise ValueError("poisson_ratio must lie in (-1, 0.5)")
        if not math.isfinite(self.yield_stress_mpa) or self.yield_stress_mpa <= 0.0:
            raise ValueError("yield_stress_mpa must be positive")
        if self.kinematic_modulus_mpa < 0.0 or self.kinematic_recovery < 0.0:
            raise ValueError("kinematic hardening parameters must be nonnegative")

    @property
    def shear_modulus_mpa(self) -> float:
        return self.youngs_modulus_mpa / (2.0 * (1.0 + self.poisson_ratio))

    @property
    def bulk_modulus_mpa(self) -> float:
        return self.youngs_modulus_mpa / (3.0 * (1.0 - 2.0 * self.poisson_ratio))


def _fourth_order_elasticity(
    bulk: float, shear: float, *, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    eye = torch.eye(3, dtype=dtype, device=device)
    i_otimes_i = torch.einsum("ij,kl->ijkl", eye, eye)
    i_sym = 0.5 * (
        torch.einsum("ik,jl->ijkl", eye, eye) + torch.einsum("il,jk->ijkl", eye, eye)
    )
    i_dev = i_sym - (1.0 / 3.0) * i_otimes_i
    return bulk * i_otimes_i + 2.0 * shear * i_dev


class J2CombinedHardeningPlasticity:
    """3D J2 elastoplasticity with Armstrong-Frederick kinematic + Voce isotropic hardening."""

    def __init__(self, config: J2CombinedHardeningConfig) -> None:
        self.config = config
        self._schema = StateSchema(
            model_id=J2_COMBINED_MODEL_ID,
            variables=(
                StateVariableSpec("plastic_strain", (3, 3), "1"),
                StateVariableSpec("backstress", (3, 3), "MPa"),
                StateVariableSpec("eq_plastic_strain", (), "1"),
            ),
        )

    @property
    def state_schema(self) -> StateSchema:
        return self._schema

    def initial_state(
        self,
        batch_shape: tuple[int, ...],
        *,
        dtype: torch.dtype = torch.float64,
        device: torch.device | None = None,
    ) -> dict[str, torch.Tensor]:
        return {
            "plastic_strain": torch.zeros(
                (*batch_shape, 3, 3), dtype=dtype, device=device
            ),
            "backstress": torch.zeros((*batch_shape, 3, 3), dtype=dtype, device=device),
            "eq_plastic_strain": torch.zeros(batch_shape, dtype=dtype, device=device),
        }

    def _yield_and_deriv(
        self, ep_bar: torch.Tensor, temp_scale: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        c = self.config
        exp_t = torch.exp(-c.voce_rate * ep_bar)
        sig_y = temp_scale * (
            c.yield_stress_mpa
            + c.linear_hardening_mpa * ep_bar
            + c.voce_saturation_mpa * (1.0 - exp_t)
        )
        dsig_y = temp_scale * (
            c.linear_hardening_mpa + c.voce_saturation_mpa * c.voce_rate * exp_t
        )
        return sig_y, dsig_y

    def update(
        self,
        f_old: torch.Tensor,
        f_new: torch.Tensor,
        state_old: Mapping[str, torch.Tensor],
        dt: float,
        *,
        temperature: torch.Tensor | None = None,
    ) -> MaterialUpdate:
        del f_old, dt
        dtype = f_new.dtype
        device = f_new.device
        batch = f_new.shape[:-2]
        eye = torch.eye(3, dtype=dtype, device=device)

        eps_new = 0.5 * ((f_new - eye) + (f_new - eye).transpose(-1, -2))
        ep_old = state_old["plastic_strain"]
        alpha_old = state_old["backstress"]
        p_old = state_old["eq_plastic_strain"]

        if temperature is not None and self.config.thermal_softening_per_k > 0.0:
            temp_scale = torch.clamp(
                1.0
                - self.config.thermal_softening_per_k
                * (
                    temperature.to(dtype=dtype, device=device)
                    - self.config.reference_temp_k
                ),
                min=0.1,
                max=2.0,
            )
        else:
            temp_scale = torch.ones(batch, dtype=dtype, device=device)

        mu = self.config.shear_modulus_mpa
        kappa = self.config.bulk_modulus_mpa
        c_kin = self.config.kinematic_modulus_mpa
        g_kin = self.config.kinematic_recovery

        eps_e_tr = eps_new - ep_old
        tr_e = torch.diagonal(eps_e_tr, dim1=-2, dim2=-1).sum(dim=-1)
        dev_e = eps_e_tr - (tr_e / 3.0)[..., None, None] * eye
        s_trial = 2.0 * mu * dev_e

        # Relative shifted deviatoric stress xi_trial = s_trial - alpha_old / (1 + g_kin * dg)
        # First check elastic trial yield with dg = 0
        xi_0 = s_trial - alpha_old
        q_0 = torch.sqrt(1.5 * torch.sum(xi_0 * xi_0, dim=(-2, -1)).clamp_min(1.0e-30))
        sig_y0, _ = self._yield_and_deriv(p_old, temp_scale)
        active = (q_0 - sig_y0) > 1.0e-12

        # Scalar Newton solve for plastic multiplier dg >= 0:
        # Let beta(dg) = 1 / (1 + g_kin * dg).
        # Shifted trial stress: xi_eff(dg) = s_trial - beta(dg) * alpha_old
        # Residual: r(dg) = q_eff(dg) - (3*mu + c_kin * beta(dg)) * dg - sig_y(p_old + dg) = 0
        dg = torch.zeros(batch, dtype=dtype, device=device)
        if bool(active.any()):
            for _ in range(25):
                beta = 1.0 / (1.0 + g_kin * dg)
                dbeta = -g_kin * beta * beta
                xi_eff = s_trial - beta[..., None, None] * alpha_old
                xi_norm_sq = torch.sum(xi_eff * xi_eff, dim=(-2, -1)).clamp_min(1.0e-30)
                q_eff = torch.sqrt(1.5 * xi_norm_sq)
                dq_ddg = (
                    1.5
                    * torch.sum(
                        xi_eff * (-dbeta[..., None, None] * alpha_old), dim=(-2, -1)
                    )
                    / q_eff
                )
                sig_y, dsig_y = self._yield_and_deriv(p_old + dg, temp_scale)
                res = q_eff - (3.0 * mu + c_kin * beta) * dg - sig_y
                dres = dq_ddg - (3.0 * mu + c_kin * beta + c_kin * dbeta * dg) - dsig_y
                step = torch.where(
                    active, res / dres.clamp_max(-1.0e-12), torch.zeros_like(dg)
                )
                dg = torch.clamp(dg - step, min=0.0)
                if (
                    float(
                        torch.max(
                            torch.abs(torch.where(active, res, torch.zeros_like(res)))
                        ).item()
                    )
                    < 1.0e-11
                ):
                    break

        beta = 1.0 / (1.0 + g_kin * dg)
        xi_eff = s_trial - beta[..., None, None] * alpha_old
        xi_norm = torch.sqrt(
            torch.sum(xi_eff * xi_eff, dim=(-2, -1)).clamp_min(1.0e-30)
        )
        q_eff = math.sqrt(1.5) * xi_norm
        n_dir = xi_eff / xi_norm[..., None, None]  # ||n||_F = 1
        d_ep = torch.where(
            active[..., None, None],
            math.sqrt(1.5) * dg[..., None, None] * n_dir,
            torch.zeros_like(ep_old),
        )
        ep_new = ep_old + d_ep
        p_new = p_old + torch.where(active, dg, torch.zeros_like(dg))
        alpha_new = torch.where(
            active[..., None, None],
            beta[..., None, None] * (alpha_old + (2.0 / 3.0) * c_kin * d_ep),
            alpha_old,
        )
        s_new = s_trial - 2.0 * mu * d_ep
        sigma_new = (kappa * tr_e)[..., None, None] * eye + s_new

        # Exact consistent algorithmic tangent d(sigma_new)/d(eps_new)
        c_el = _fourth_order_elasticity(kappa, mu, dtype=dtype, device=device)
        c_alg = c_el.expand((*batch, 3, 3, 3, 3)).clone()
        if bool(active.any()):
            sig_y, dsig_y = self._yield_and_deriv(p_new, temp_scale)
            dbeta = -g_kin * beta * beta
            dq_ddg = (
                1.5
                * torch.sum(
                    xi_eff * (-dbeta[..., None, None] * alpha_old), dim=(-2, -1)
                )
                / q_eff
            )
            h_eff = (3.0 * mu + c_kin * beta + c_kin * dbeta * dg) + dsig_y - dq_ddg
            # d(dg)/d(eps) = (3 * mu / h_eff) * sqrt(2/3) * n_dir
            # d(s_new)/d(eps) = 2*mu*(1 - 3*mu*dg/q_eff)*I_dev
            #   + 2*mu*(3*mu*dg/q_eff - 3*mu/h_eff)*(n outer n)
            #   + backstress coupling term via d(xi_eff)/d(dg)
            i_sym = 0.5 * (
                torch.einsum("ik,jl->ijkl", eye, eye)
                + torch.einsum("il,jk->ijkl", eye, eye)
            )
            i_dev = i_sym - (1.0 / 3.0) * torch.einsum("ij,kl->ijkl", eye, eye)
            c1 = 1.0 - (3.0 * mu * dg) / q_eff
            c2 = (3.0 * mu * dg) / q_eff - (3.0 * mu) / h_eff
            nn_outer = torch.einsum("...ij,...kl->...ijkl", n_dir, n_dir)
            # Correction when g_kin > 0 because xi_eff depends on dg via alpha_old:
            # dn/ddg = (1/xi_norm) * (-dbeta * alpha_old - (n : (-dbeta*alpha_old)) n)
            dxi_ddg = -dbeta[..., None, None] * alpha_old
            proj_dxi = (
                dxi_ddg
                - torch.sum(n_dir * dxi_ddg, dim=(-2, -1))[..., None, None] * n_dir
            )
            dn_ddg = proj_dxi / xi_norm[..., None, None]
            # ds/deps extra term: -2*mu*sqrt(3/2)*dg * (dn_ddg outer (ddg/deps))
            ddg_deps = (math.sqrt(6.0) * mu / h_eff)[..., None, None] * n_dir
            extra_kin = (
                -2.0
                * mu
                * math.sqrt(1.5)
                * dg[..., None, None, None, None]
                * torch.einsum("...ij,...kl->...ijkl", dn_ddg, ddg_deps)
            )
            c_pl = (
                kappa * torch.einsum("ij,kl->ijkl", eye, eye)
                + 2.0 * mu * c1[..., None, None, None, None] * i_dev
                + 2.0 * mu * c2[..., None, None, None, None] * nn_outer
                + extra_kin
            )
            c_alg = torch.where(active[..., None, None, None, None], c_pl, c_alg)

        eps_e_new = eps_new - ep_new
        psi_el = 0.5 * kappa * tr_e.square() + mu * torch.sum(
            (eps_e_new - (tr_e / 3.0)[..., None, None] * eye).square(), dim=(-2, -1)
        )
        # Plastic dissipation D_p = (sigma - alpha) : d_ep - d_psi_iso >= 0
        diss = torch.sum((sigma_new - alpha_new) * d_ep, dim=(-2, -1))
        det_f = torch.linalg.det(f_new)
        xi_final = s_new - alpha_new
        q_final = torch.sqrt(
            1.5 * torch.sum(xi_final * xi_final, dim=(-2, -1)).clamp_min(1.0e-30)
        )
        sig_y_final, _ = self._yield_and_deriv(p_new, temp_scale)
        tr_ep = torch.diagonal(ep_new, dim1=-2, dim2=-1).sum(dim=-1)

        guards = {
            "yield_admissible": bool(
                torch.all(
                    q_final - sig_y_final <= 1.0e-5 * sig_y_final.clamp_min(1.0)
                ).item()
            ),
            "plastic_multiplier_nonnegative": bool(torch.all(dg >= -1.0e-12).item()),
            "plastic_incompressibility": bool(
                torch.all(torch.abs(tr_ep) <= 1.0e-10).item()
            ),
            "nonnegative_dissipation": bool(torch.all(diss >= -1.0e-9).item()),
            "det_f_positive": bool(torch.all(det_f > 0.0).item()),
            "finite_response": bool(
                torch.isfinite(sigma_new).all().item()
                and torch.isfinite(c_alg).all().item()
            ),
        }
        return MaterialUpdate(
            stress=sigma_new,
            state_new={
                "plastic_strain": ep_new,
                "backstress": alpha_new,
                "eq_plastic_strain": p_new,
            },
            algorithmic_tangent=c_alg,
            free_energy=psi_el,
            incremental_potential=psi_el + diss,
            dissipation=diss,
            det_f=det_f,
            admissible=all(guards.values()),
            guards=guards,
        )


@dataclass(frozen=True, slots=True)
class FiniteStrainJ2Config:
    """Parameters for multiplicative finite-strain Hencky J2 elastoplasticity.

    The yield stress (Cauchy, over logarithmic plastic strain ``p``) is
    ``yield + linear * p + voce_saturation * (1 - exp(-voce_rate * p))``.
    """

    youngs_modulus_mpa: float = 20_000.0
    poisson_ratio: float = 0.30
    yield_stress_mpa: float = 250.0
    linear_hardening_mpa: float = 800.0
    voce_saturation_mpa: float = 0.0
    voce_rate: float = 0.0

    def __post_init__(self) -> None:
        for name in ("youngs_modulus_mpa", "yield_stress_mpa"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"{name} must be finite and positive")
        if not (-1.0 < self.poisson_ratio < 0.5):
            raise ValueError("poisson_ratio must lie in (-1, 0.5)")
        for name in ("linear_hardening_mpa", "voce_saturation_mpa", "voce_rate"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value >= 0.0):
                raise ValueError(f"{name} must be finite and not negative")

    @property
    def shear_modulus_mpa(self) -> float:
        return self.youngs_modulus_mpa / (2.0 * (1.0 + self.poisson_ratio))

    @property
    def bulk_modulus_mpa(self) -> float:
        return self.youngs_modulus_mpa / (3.0 * (1.0 - 2.0 * self.poisson_ratio))


@dataclass(frozen=True, slots=True)
class _HenckyReturn:
    """One return-mapping step in the principal axes of the trial strain."""

    axes: torch.Tensor  # (N, 3, 3) principal directions, in columns
    b_trial: torch.Tensor  # (N, 3) principal values of the trial b_e
    tau: torch.Tensor  # (N, 3) principal Kirchhoff stress
    tau_dev: torch.Tensor  # (N, 3)
    log_strain: torch.Tensor  # (N, 3) elastic, after the return
    q_trial: torch.Tensor  # (N,)
    shrink: torch.Tensor  # (N,) deviatoric stress over its trial value
    multiplier: torch.Tensor  # (N,) plastic strain of the step
    hardening_slope: torch.Tensor  # (N,)
    yields: torch.Tensor  # (N,) bool


class FiniteStrainJ2Plasticity:
    """Multiplicative ``F = F_e F_p`` 3D finite-strain Hencky J2 plasticity."""

    def __init__(self, config: FiniteStrainJ2Config) -> None:
        self.config = config
        self._schema = StateSchema(
            model_id=FINITE_J2_MODEL_ID,
            variables=(
                StateVariableSpec("cp_inv", (3, 3), "1"),
                StateVariableSpec("eq_plastic_strain", (), "1"),
            ),
        )

    @property
    def state_schema(self) -> StateSchema:
        return self._schema

    def initial_state(
        self,
        batch_shape: tuple[int, ...],
        *,
        dtype: torch.dtype = torch.float64,
        device: torch.device | None = None,
    ) -> dict[str, torch.Tensor]:
        eye = (
            torch.eye(3, dtype=dtype, device=device)
            .expand((*batch_shape, 3, 3))
            .clone()
        )
        return {
            "cp_inv": eye,
            "eq_plastic_strain": torch.zeros(batch_shape, dtype=dtype, device=device),
        }

    def _yield_stress(self, p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Yield stress at plastic strain ``p``, and its slope."""
        c = self.config
        decay = torch.exp(-c.voce_rate * p)
        return (
            c.yield_stress_mpa
            + c.linear_hardening_mpa * p
            + c.voce_saturation_mpa * (1.0 - decay),
            c.linear_hardening_mpa + c.voce_saturation_mpa * c.voce_rate * decay,
        )

    def _plastic_work(self, p: torch.Tensor) -> torch.Tensor:
        """Integral of the yield stress from no plastic strain to ``p``."""
        c = self.config
        work = c.yield_stress_mpa * p + 0.5 * c.linear_hardening_mpa * p.square()
        if c.voce_saturation_mpa > 0.0 and c.voce_rate > 0.0:
            decayed = -torch.expm1(-c.voce_rate * p) / c.voce_rate
            work = work + c.voce_saturation_mpa * (p - decayed)
        return work

    def _return_to_yield(
        self, f_mat: torch.Tensor, cp_inv_old: torch.Tensor, p_old: torch.Tensor
    ) -> _HenckyReturn:
        mu = self.config.shear_modulus_mpa
        kappa = self.config.bulk_modulus_mpa
        b_tr = f_mat @ cp_inv_old @ f_mat.transpose(-1, -2)
        b_val, axes = torch.linalg.eigh(0.5 * (b_tr + b_tr.transpose(-1, -2)))
        b_val = b_val.clamp_min(1.0e-12)
        e_tr = 0.5 * torch.log(b_val)
        volume = e_tr.sum(dim=-1, keepdim=True)
        e_dev = e_tr - volume / 3.0
        tau_dev_tr = 2.0 * mu * e_dev
        q_tr = torch.sqrt(
            1.5 * torch.sum(tau_dev_tr.square(), dim=-1).clamp_min(1.0e-30)
        )
        yield_old, _ = self._yield_stress(p_old)
        # A state that already lies on the yield surface is elastic until it is loaded on.
        # Rounding must not decide that, or taking the load off starts with a soft part.
        yields = q_tr > yield_old * (1.0 + 1.0e-9)
        multiplier = torch.zeros_like(q_tr)
        # The residual is convex and falls with the multiplier, so Newton from zero runs
        # up to the root from one side and never leaves it.
        for _ in range(50):
            sig_y, slope = self._yield_stress(p_old + multiplier)
            excess = q_tr - 3.0 * mu * multiplier - sig_y
            step = torch.where(
                yields, excess / (3.0 * mu + slope), torch.zeros_like(q_tr)
            )
            multiplier = multiplier + step
            if bool(torch.all(step.abs() <= 1.0e-14 + 1.0e-12 * multiplier)):
                break
        _, slope = self._yield_stress(p_old + multiplier)
        shrink = 1.0 - 3.0 * mu * multiplier / q_tr
        e_new = shrink[..., None] * e_dev + volume / 3.0
        tau_dev = shrink[..., None] * tau_dev_tr
        return _HenckyReturn(
            axes=axes,
            b_trial=b_val,
            tau=kappa * volume + tau_dev,
            tau_dev=tau_dev,
            log_strain=e_new,
            q_trial=q_tr,
            shrink=shrink,
            multiplier=multiplier,
            hardening_slope=slope,
            yields=yields,
        )

    def _tangent(
        self, step: _HenckyReturn, f_inv: torch.Tensor, expected: torch.Tensor | None
    ) -> torch.Tensor:
        """``dP/dF`` of the return mapping, in closed form.

        Along ``dF`` the trial ``b`` changes by ``l b + b l^T`` with ``l = dF F^-1``. In
        its principal axes ``tau`` then changes on the diagonal through the principal
        stresses, and off it by ``(tau_a - tau_b) / (b_a - b_b)``, because the axes turn.
        ``dP = (dtau - tau l^T) F^-T``.

        A flowing point is soft along the normal ``n`` to the yield surface, and Newton's
        method overshoots there. ``expected`` is the Kirchhoff stress that the iteration
        expects, ``s`` its deviator, scaled to lie within the yield surface. With
        ``(s n + n s) / 2`` in place of ``n n`` a point is soft only as far as the two agree
        (Chan, Golub and Mulet, SIAM J. Sci. Comput. 20, 1999, for a function of the same
        shape). At the solution they do, and the tangent is the consistent one.
        """
        mu = self.config.shear_modulus_mpa
        kappa = self.config.bulk_modulus_mpa
        eye = torch.eye(3, dtype=f_inv.dtype, device=f_inv.device)
        batch = f_inv.shape[:-2]
        # Slopes of the principal stresses with the principal logarithmic strains.
        direct = kappa + (2.0 * mu * step.shrink)[..., None, None] * (eye - 1.0 / 3.0)
        softer = torch.where(
            step.yields,
            9.0
            * mu**2
            * (1.0 / (3.0 * mu + step.hardening_slope) - step.multiplier / step.q_trial)
            / (step.shrink * step.q_trial).square().clamp_min(1.0e-30),
            torch.zeros_like(step.q_trial),
        )
        # tau_a - tau_b = mu * shrink * log(b_a / b_b), divided by b_a - b_b.
        b = step.b_trial
        ratio = b[..., :, None] / b[..., None, :] - 1.0
        near = ratio.abs() < 1.0e-5
        safe = torch.where(near, torch.ones_like(ratio), ratio)
        slope = torch.where(
            near, 1.0 - ratio / 2.0 + ratio.square() / 3.0, torch.log1p(safe) / safe
        )
        turning = (mu * step.shrink)[..., None, None] * slope / b[..., None, :]
        turning = turning * (1.0 - eye)
        along = turning * b[..., None, :]  # dtau_ab with l_ab
        across = turning * b[..., :, None] - step.tau[..., :, None]  # with l_ba
        # The same as one 9x9 matrix from l to dP F^T, both in principal axes.
        pair = torch.arange(9, device=f_inv.device)
        swapped = pair.reshape(3, 3).T.reshape(9)
        in_axes = torch.zeros((*batch, 9, 9), dtype=f_inv.dtype, device=f_inv.device)
        in_axes[..., pair, pair] = along.reshape(*batch, 9)
        in_axes[..., pair, swapped] += across.reshape(*batch, 9)
        in_axes[..., ::4, ::4] += direct
        normal = torch.zeros((*batch, 9), dtype=f_inv.dtype, device=f_inv.device)
        # The return keeps the direction of the deviator, the normal to the yield surface.
        normal[..., ::4] = step.tau_dev
        along_normal = normal
        if expected is not None:
            guess = step.axes.transpose(-1, -2) @ expected @ step.axes
            guess = 0.5 * (guess + guess.transpose(-1, -2))
            mean = guess.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
            guess = (guess - mean[..., None, None] * eye).reshape(*batch, 9)
            longer = torch.linalg.vector_norm(guess, dim=-1) / torch.linalg.vector_norm(
                normal, dim=-1
            ).clamp_min(1.0e-30)
            along_normal = guess / longer.clamp_min(1.0)[..., None]
        soft = (0.5 * softer)[..., None, None] * (
            along_normal[..., :, None] * normal[..., None, :]
        )
        in_axes -= soft + soft.transpose(-1, -2)
        # Row ab holds n_ia (F^-1 n)_Jb, which takes dF to l_ab and brings dP back.
        pulled = f_inv @ step.axes
        basis = torch.einsum("...ia,...jb->...abij", step.axes, pulled).reshape(
            *batch, 9, 9
        )
        c_alg = basis.transpose(-1, -2) @ in_axes @ basis
        return c_alg.reshape(*batch, 3, 3, 3, 3)

    def update(
        self,
        f_old: torch.Tensor,
        f_new: torch.Tensor,
        state_old: Mapping[str, torch.Tensor],
        dt: float,
        *,
        temperature: torch.Tensor | None = None,
    ) -> MaterialUpdate:
        del f_old, dt, temperature
        return self._updated(f_new, state_old, None)

    def guided_update(
        self,
        f_old: torch.Tensor,
        f_new: torch.Tensor,
        state_old: Mapping[str, torch.Tensor],
        dt: float,
        expected_stress: torch.Tensor,
        *,
        temperature: torch.Tensor | None = None,
    ) -> MaterialUpdate:
        """:meth:`update` with the tangent for a Newton iteration, see :meth:`_tangent`."""
        del f_old, dt, temperature
        return self._updated(f_new, state_old, expected_stress)

    def _updated(
        self,
        f_new: torch.Tensor,
        state_old: Mapping[str, torch.Tensor],
        expected_stress: torch.Tensor | None,
    ) -> MaterialUpdate:
        mu = self.config.shear_modulus_mpa
        kappa = self.config.bulk_modulus_mpa
        p_old = state_old["eq_plastic_strain"]
        step = self._return_to_yield(f_new, state_old["cp_inv"], p_old)
        n = step.axes
        tau = torch.einsum("...ia,...a,...ja->...ij", n, step.tau, n)
        b_e = torch.einsum(
            "...ia,...a,...ja->...ij", n, torch.exp(2.0 * step.log_strain), n
        )
        det_f = torch.linalg.det(f_new)
        f_inv = torch.linalg.inv(f_new)
        p_stress = tau @ f_inv.transpose(-1, -2)
        cp_new = f_inv @ b_e @ f_inv.transpose(-1, -2)
        cp_new = 0.5 * (cp_new + cp_new.transpose(-1, -2))
        # Not where nothing yields: the product above would only add rounding.
        cp_new = torch.where(step.yields[..., None, None], cp_new, state_old["cp_inv"])
        p_new = p_old + step.multiplier
        volume = step.log_strain.sum(dim=-1)
        e_dev = step.log_strain - volume[..., None] / 3.0
        psi_el = 0.5 * kappa * volume.square() + mu * torch.sum(e_dev.square(), dim=-1)
        diss = self._yield_stress(p_new)[0] * step.multiplier
        c_alg = self._tangent(step, f_inv, expected_stress)

        guards = {
            "det_f_positive": bool(torch.all(det_f > 0.0).item()),
            "plastic_incompressibility": bool(
                torch.all(torch.abs(torch.linalg.det(cp_new) - 1.0) <= 1.0e-5).item()
            ),
            "nonnegative_dissipation": bool(torch.all(diss >= -1.0e-9).item()),
            "finite_response": bool(
                torch.isfinite(p_stress).all().item()
                and torch.isfinite(c_alg).all().item()
            ),
        }
        return MaterialUpdate(
            stress=p_stress,
            state_new={"cp_inv": cp_new, "eq_plastic_strain": p_new},
            algorithmic_tangent=c_alg,
            free_energy=psi_el,
            # The stress is the derivative of this one, not of ``psi_el + diss``.
            incremental_potential=psi_el
            + self._plastic_work(p_new)
            - self._plastic_work(p_old),
            dissipation=diss,
            det_f=det_f,
            admissible=all(guards.values()),
            guards=guards,
        )


__all__ = (
    "FINITE_J2_MODEL_ID",
    "J2_COMBINED_MODEL_ID",
    "FiniteStrainJ2Config",
    "FiniteStrainJ2Plasticity",
    "J2CombinedHardeningConfig",
    "J2CombinedHardeningPlasticity",
)
