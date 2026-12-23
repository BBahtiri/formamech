r"""Rubber that a crack takes the stiffness from, at any strain.

What is left of a broken place is worth nothing, but it still has to be followed: it opens
to many times its length, and a hyperelastic law gives no answer once an element has
turned inside out. Two things keep that away.

- **The volume lets go first.** Rubber that is whole keeps its volume. With the share ``g``
  of its stiffness left, the energy that changes shape is multiplied by ``g``, and that of
  the volume by ``g^3``, so a crack can open (Li and Bouklas, *Int. J. Solids Struct.*
  182-183, 2020; Ang, Bouklas and Li, *Int. J. Numer. Methods Eng.* 123, 2022, who have
  ``g^(3/2)`` on the pressure, which is the same).
- **A broken place is linear.** Between a share of 0.3 and one of 0.05 the law passes over
  to linear elasticity with the same stiffness at rest, which has an answer for every
  movement (Wang, Lazarov, Sigmund and Jensen, *Comput. Methods Appl. Mech. Eng.* 276,
  2014).

With ``H`` the displacement gradient and ``y`` going from 1 to 0 in between, the energy is

.. math::

    \psi(I + yH) - \psi_L(yH) + \psi_L(H)

for the two parts by themselves. The volume part is the energy of the same change of volume
with no change of shape. Pressure closes no crack here: a broken place lets itself be
squeezed, so the two faces of a crack that is pressed shut do not hold each other.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

import torch

from piginot.contracts import MaterialSpec
from piginot.physics import consistent_tangent, energy_density, first_piola

#: Shares of the stiffness between which the law passes over to a linear one.
_LINEAR_BELOW: Final = 0.05
_WHOLE_ABOVE: Final = 0.3
#: Power of the share of the stiffness that is left of the volume part.
_VOLUME_POWER: Final = 3.0
#: Share of the stiffness that always stays, so that the equations can be solved.
_ALWAYS_LEFT: Final = 1.0e-5
_ONE: Final = torch.eye(3, dtype=torch.float64)


def _times(factor: torch.Tensor, tensor: torch.Tensor) -> torch.Tensor:
    """A number for each point, times the tensor there."""
    return factor.reshape(factor.shape + (1,) * (tensor.dim() - factor.dim())) * tensor


@dataclass(frozen=True, slots=True, eq=False)
class RubberEnergy:
    #: ``False`` where a place that still counts has turned inside out.
    admissible: bool
    stored_mpa: torch.Tensor
    #: What opens a crack: ``stored`` falls by this times the slope of the share left.
    opening_mpa: torch.Tensor
    #: Change of volume, 1 where the place is linear.
    det_f: torch.Tensor


class CrackedRubber:
    """A hyperelastic material of the project, with a share ``left`` of its stiffness."""

    def __init__(self, material: MaterialSpec) -> None:
        self.material = material
        rest = consistent_tangent(_ONE[None], material)[0]
        self.shear_mpa = float(rest[0, 1, 0, 1])
        self.bulk_mpa = float(rest[0, 0, 1, 1]) + 2.0 * self.shear_mpa / 3.0
        same = torch.einsum("ik,jl->ijkl", _ONE, _ONE)
        turned = torch.einsum("il,jk->ijkl", _ONE, _ONE)
        both = torch.einsum("ij,kl->ijkl", _ONE, _ONE)
        self._linear_volume = self.bulk_mpa * both
        self._linear_shape = self.shear_mpa * (same + turned - 2.0 / 3.0 * both)
        self._always = _ALWAYS_LEFT * self.shear_mpa * same

    def strained(
        self, gradient: torch.Tensor, left: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The deformation that the hyperelastic law sees, and its share ``y``."""
        x = ((left - _LINEAR_BELOW) / (_WHOLE_ABOVE - _LINEAR_BELOW)).clamp(0.0, 1.0)
        share = x * x * (3.0 - 2.0 * x)
        return _ONE + _times(share, gradient), share

    def _linear(
        self, gradient: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Linear energies of shape and volume, and their stresses."""
        strain = 0.5 * (gradient + gradient.transpose(-1, -2))
        growth = torch.einsum("...ii", strain)
        shape = strain - _times(growth / 3.0, _ONE.expand_as(strain))
        return (
            self.shear_mpa * (shape * shape).sum(dim=(-1, -2)),
            0.5 * self.bulk_mpa * growth**2,
            2.0 * self.shear_mpa * shape,
            _times(self.bulk_mpa * growth, _ONE.expand_as(strain)),
        )

    def energy(self, gradient: torch.Tensor, left: torch.Tensor) -> RubberEnergy:
        """Energies for displacement gradients of shape ``(..., 3, 3)``."""
        f, share = self.strained(gradient, left)
        det_f = torch.linalg.det(f)
        if not bool((det_f > 1.0e-2).all()):
            nothing = torch.zeros_like(left)
            return RubberEnergy(False, nothing + math.inf, nothing, det_f)
        whole = energy_density(f, self.material)
        volume = energy_density(self._dilated(det_f), self.material)
        by_shape, by_volume, _, _ = self._linear(gradient)
        gone = 1.0 - share**2
        shape = whole - volume + gone * by_shape
        volume = volume + gone * by_volume
        stored = (
            left * shape
            + left**_VOLUME_POWER * volume
            + 0.5 * _ALWAYS_LEFT * self.shear_mpa * (gradient**2).sum(dim=(-1, -2))
        )
        grown = det_f + (1.0 - share) * torch.einsum("...ii", gradient) > 1.0
        opening = shape + _VOLUME_POWER * left ** (_VOLUME_POWER - 1.0) * torch.where(
            grown, volume, torch.zeros_like(volume)
        )
        passing = (share > 0.0) & (share < 1.0)
        if bool(passing.any()):
            h, g, y = gradient[passing], left[passing], share[passing]
            whole_stress = first_piola(f[passing], self.material)
            volume_stress = self._volume_stress(f[passing], det_f[passing])[0]
            of_shape = ((whole_stress - volume_stress) * h).sum(dim=(-1, -2))
            of_volume = (volume_stress * h).sum(dim=(-1, -2))
            x = (g - _LINEAR_BELOW) / (_WHOLE_ABOVE - _LINEAR_BELOW)
            slope = 6.0 * x * (1.0 - x) / (_WHOLE_ABOVE - _LINEAR_BELOW)
            opening[passing] += slope * (
                g * (of_shape - 2.0 * y * by_shape[passing])
                + g**_VOLUME_POWER * (of_volume - 2.0 * y * by_volume[passing])
            )
            opening = opening.clamp_min(0.0)
        return RubberEnergy(True, stored, opening, det_f)

    @staticmethod
    def _dilated(det_f: torch.Tensor) -> torch.Tensor:
        return _times(det_f ** (1.0 / 3.0), _ONE.expand(*det_f.shape, 3, 3))

    def _volume_stress(
        self, f: torch.Tensor, det_f: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Stress of the volume energy ``U(J)``, with ``F^-T`` and the slope of ``U``."""
        turned = torch.linalg.inv(f).transpose(-1, -2)
        # From the law at an even dilation.
        even = first_piola(self._dilated(det_f), self.material)
        p = torch.einsum("...ii", even) / (3.0 * det_f ** (2.0 / 3.0))
        return _times(p * det_f, turned), turned, p

    def stress(
        self, gradient: torch.Tensor, left: torch.Tensor, *, with_tangent: bool
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """First Piola-Kirchhoff stress, and its derivative by the gradient."""
        f, share = self.strained(gradient, left)
        stress = first_piola(f, self.material)
        tangent = consistent_tangent(f, self.material) if with_tangent else None
        # Only the places that a crack has softened need the parts by themselves.
        soft = left < 1.0
        if bool(soft.any()):
            of_stress, of_tangent = self._softened(
                gradient[soft],
                f[soft],
                left[soft],
                share[soft],
                stress[soft],
                None if tangent is None else tangent[soft],
            )
            stress[soft] = of_stress
            if tangent is not None and of_tangent is not None:
                tangent[soft] = of_tangent
        stress = stress + _ALWAYS_LEFT * self.shear_mpa * gradient
        return stress, None if tangent is None else tangent + self._always

    def _softened(
        self,
        gradient: torch.Tensor,
        f: torch.Tensor,
        left: torch.Tensor,
        share: torch.Tensor,
        whole: torch.Tensor,
        of_whole: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Both, from those of the hyperelastic law at ``f``."""
        kept = left**_VOLUME_POWER
        det_f = torch.linalg.det(f)
        volume, turned, p = self._volume_stress(f, det_f)
        _, _, by_shape, by_volume = self._linear(gradient)
        gone = 1.0 - share**2
        stress = (
            _times(left * share, whole - volume)
            + _times(left * gone, by_shape)
            + _times(kept * share, volume)
            + _times(kept * gone, by_volume)
        )
        if of_whole is None:
            return stress, None
        dilated = self._dilated(det_f)
        curve = torch.einsum("...iikk", consistent_tangent(dilated, self.material))
        slope = curve / (9.0 * det_f ** (4.0 / 3.0)) - 2.0 * p / (3.0 * det_f)
        of_volume = _times(
            (slope * det_f + p) * det_f,
            torch.einsum("...ij,...kl->...ijkl", turned, turned),
        ) - _times(p * det_f, torch.einsum("...il,...kj->...ijkl", turned, turned))
        there = (*left.shape, 3, 3, 3, 3)
        return stress, (
            _times(left * share**2, of_whole - of_volume)
            + _times(left * gone, self._linear_shape.expand(there))
            + _times(kept * share**2, of_volume)
            + _times(kept * gone, self._linear_volume.expand(there))
        )


__all__ = ("CrackedRubber", "RubberEnergy")
