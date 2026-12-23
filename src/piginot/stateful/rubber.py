"""Rubber that softens after its first load and lags behind the load.

Filled rubber is stiff on its first loading and softer on every later one, up to the
largest strain it has seen (the Mullins effect). It also creeps and dissipates. This law
puts both on top of any hyperelastic material of the project: the Ogden-Roxburgh
softening acts on its equilibrium stress, and the Maxwell branches of
:mod:`piginot.stateful.viscoelastic` add the rate-dependent part.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import torch

from piginot.contracts import MaterialSpec
from piginot.contracts.stateful import StateSchema, StateVariableSpec
from piginot.fem.visco_hysteresis_3d import MullinsDamageSpec
from piginot.physics import consistent_tangent, energy_density, first_piola
from piginot.stateful.constitutive import MaterialUpdate
from piginot.stateful.viscoelastic import MaxwellBranch, maxwell_response

RUBBER_MODEL_ID = "ogden-roxburgh-maxwell-v1"


def _lame_at_rest(material: MaterialSpec) -> tuple[float, float]:
    rest = consistent_tangent(torch.eye(3, dtype=torch.float64)[None], material)[0]
    return float(rest[0, 1, 0, 1]), float(rest[0, 0, 1, 1])


def moduli_at_rest(material: MaterialSpec) -> tuple[float, float]:
    """Young's modulus (MPa) and Poisson's ratio of an undeformed isotropic material."""
    mu, lam = _lame_at_rest(material)
    return mu * (3.0 * lam + 2.0 * mu) / (lam + mu), lam / (2.0 * (lam + mu))


class SofteningRubber:
    """Hyperelastic material with Mullins softening and Maxwell branches."""

    def __init__(
        self,
        material: MaterialSpec,
        *,
        mullins: MullinsDamageSpec | None = None,
        branches: Sequence[MaxwellBranch] = (),
    ) -> None:
        self.material = material
        self.mullins = MullinsDamageSpec(enabled=False) if mullins is None else mullins
        self.branches = tuple(branches)
        # The stiffness ratios refer to the undeformed material.
        self._mu, self._lambda = _lame_at_rest(material)
        variables = [
            StateVariableSpec("largest_energy", (), "MPa"),
            StateVariableSpec("softening", (), "1"),
        ]
        if self.branches:
            variables.append(
                StateVariableSpec("viscous_strain", (len(self.branches), 3, 3), "1")
            )
        self._schema = StateSchema(model_id=RUBBER_MODEL_ID, variables=tuple(variables))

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
            v.name: torch.zeros((*batch_shape, *v.shape), dtype=dtype, device=device)
            for v in self._schema.variables
        }

    def _lost_to_softening(
        self, energy: torch.Tensor, largest: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Stress factor ``eta``, its slope with the energy, and the damage function.

        With ``x = (W_max - W) / (m + beta W_max)`` the stress is multiplied by
        ``eta = 1 - erf(x) / r``. The damage function ``phi`` is what makes
        ``eta W + phi`` the potential of that stress. At no strain it is the energy that
        softening has taken for good.
        """
        spec = self.mullins
        scale = spec.m_energy_density + spec.beta_param * largest
        x = (largest - energy).clamp_min(0.0) / scale
        eta = 1.0 - torch.erf(x) / spec.r_param
        slope = torch.where(
            energy < largest,
            2.0 / (spec.r_param * math.sqrt(math.pi)) * torch.exp(-x * x) / scale,
            torch.zeros_like(x),
        )
        phi = (
            largest * torch.erf(x) + scale * torch.expm1(-x * x) / math.sqrt(math.pi)
        ) / spec.r_param
        return eta, slope, phi

    def update(
        self,
        f_old: torch.Tensor,
        f_new: torch.Tensor,
        state_old: Mapping[str, torch.Tensor],
        dt: float,
        *,
        temperature: torch.Tensor | None = None,
    ) -> MaterialUpdate:
        del f_old, temperature
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be finite and strictly positive")
        det_f = torch.linalg.det(f_new)
        energy = energy_density(f_new, self.material)
        stress = first_piola(f_new, self.material)
        tangent = consistent_tangent(f_new, self.material)
        largest_old = state_old["largest_energy"]
        state = {
            "largest_energy": largest_old,
            "softening": torch.zeros_like(largest_old),
        }
        dissipation = torch.zeros_like(energy)
        free_energy = potential = energy
        levels: torch.Tensor | None = None
        if self.mullins.enabled:
            largest = torch.maximum(largest_old, energy)
            eta, slope, phi = self._lost_to_softening(energy, largest)
            nothing = torch.zeros_like(energy)
            _, _, lost = self._lost_to_softening(nothing, largest)
            _, _, lost_before = self._lost_to_softening(nothing, largest_old)
            tangent = eta[..., None, None, None, None] * tangent + torch.einsum(
                "...,...ij,...kl->...ijkl", slope, stress, stress
            )
            stress = eta[..., None, None] * stress
            potential = eta * energy + phi
            free_energy = potential - lost
            dissipation = lost - lost_before
            state = {"largest_energy": largest, "softening": 1.0 - eta}
        if self.branches:
            added = maxwell_response(
                f_new,
                state_old["viscous_strain"],
                self.branches,
                dt,
                mu_mpa=self._mu,
                lambda_mpa=self._lambda,
            )
            stress = stress + added.piola
            tangent = tangent + added.tangent
            free_energy = free_energy + added.free_energy
            potential = potential + added.incremental_potential
            levels = torch.cat((dissipation[..., None], added.dissipation_levels), -1)
            dissipation = dissipation + added.dissipation_levels.sum(dim=-1)
            state["viscous_strain"] = added.viscous_strain
        guards = {
            "det_f_positive": bool((det_f > 0.0).all()),
            "finite_response": bool(
                torch.isfinite(stress).all() and torch.isfinite(tangent).all()
            ),
            "nonnegative_dissipation": bool((dissipation >= -1.0e-12).all()),
        }
        return MaterialUpdate(
            stress=stress,
            state_new=state,
            algorithmic_tangent=tangent,
            free_energy=free_energy,
            incremental_potential=potential,
            dissipation=dissipation,
            det_f=det_f,
            admissible=all(guards.values()),
            guards=guards,
            dissipation_by_level=levels,
        )


__all__ = ("RUBBER_MODEL_ID", "SofteningRubber", "moduli_at_rest")
