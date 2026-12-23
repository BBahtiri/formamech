r"""Energies of a crack that is smeared over a few elements, and what opens it.

Every model is the same formula with other functions in it. A point with damage ``d``
(0 is intact, 1 is broken) stores and spends, per volume,

.. math::

    g(d)\,\psi^+ + \psi^- + \frac{G_c}{c_w}\Bigl(\frac{w(d)}{\ell} + \ell|\nabla d|^2\Bigr)

``psi+`` is the part of the elastic energy that opens a crack, ``g`` what the damage
leaves of it, ``Gc`` the energy to break a unit of area, and ``l`` the length over which
the crack is smeared. :class:`CrackModel` picks ``g``, ``w`` and ``c_w``:

- ``cohesive`` (Wu, *J. Mech. Phys. Solids* 103, 2017): breaks at the tensile strength of
  the material and then loses its force little by little. Its answer hardly depends on
  ``l`` once that is small beside the part.
- ``at1`` and ``at2`` (Ambrosio-Tortorelli; Pham et al., *Int. J. Damage Mech.* 20, 2011):
  brittle. Their strength follows from ``l``, so ``l`` is a property of the material there.

:class:`TensionSplit` says what counts as opening: the tensile principal strains (Miehe et
al., *Comput. Methods Appl. Mech. Eng.* 199, 2010), or a growing volume and shear (Amor et
al., *J. Mech. Phys. Solids* 57, 2009).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

#: The two independent components of a symmetric pair, in the order used below.
_PAIRS: Final = ((0, 1), (0, 2), (1, 2))
#: Longest ``l`` over the characteristic length ``E Gc / ft^2`` of a cohesive crack that
#: still starts at the strength (Wu and Nguyen, *J. Mech. Phys. Solids* 119, 2018).
_LONGEST_COHESIVE: Final = 8.0 / (3.0 * math.pi)


class CrackModel(StrEnum):
    COHESIVE = "cohesive"
    AT1 = "at1"
    AT2 = "at2"


class Softening(StrEnum):
    """How the force across a cohesive crack falls while the crack opens."""

    LINEAR = "linear"
    EXPONENTIAL = "exponential"
    #: Measured on concrete (Cornelissen, Hordijk and Reinhardt, *Heron* 31, 1986).
    CONCRETE = "concrete"


class TensionSplit(StrEnum):
    SPECTRAL = "spectral"
    VOLUMETRIC_DEVIATORIC = "volumetric_deviatoric"


_SOFTENING: Final = {
    # p, a2, a3 of the degradation function
    Softening.LINEAR: (2.0, -0.5, 0.0),
    Softening.EXPONENTIAL: (2.5, 2.0 ** (5.0 / 3.0) - 3.0, 0.0),
    Softening.CONCRETE: (2.0, 1.3868, 0.6567),
}


def _principal_values(symmetric: FloatArray) -> FloatArray:
    """The three eigenvalues of each 3x3 matrix, by the formula for a cubic equation."""
    mean = np.trace(symmetric, axis1=1, axis2=2) / 3.0
    a, b, c = (symmetric[:, k, k] - mean for k in range(3))
    p, q, r = symmetric[:, 1, 2], symmetric[:, 0, 2], symmetric[:, 0, 1]
    size = np.sqrt((a * a + b * b + c * c + 2.0 * (p * p + q * q + r * r)) / 6.0)
    half = 0.5 * (a * (b * c - p * p) - r * (r * c - p * q) + q * (r * p - b * q))
    cube = np.maximum(size**3, 1.0e-300)
    angle = np.arccos(np.clip(half / cube, -1.0, 1.0)) / 3.0
    turns = angle[:, None] + np.asarray((0.0, 2.0, 4.0)) * math.pi / 3.0
    return np.asarray(mean[:, None] + 2.0 * size[:, None] * np.cos(turns))


@dataclass(frozen=True, slots=True)
class CrackLaw:
    """An isotropic elastic material that can crack."""

    youngs_modulus_mpa: float
    poisson_ratio: float
    toughness_n_per_mm: float
    length_scale_mm: float
    model: CrackModel = CrackModel.AT2
    #: Needed for a cohesive crack. The other models have theirs from the length.
    tensile_strength_mpa: float | None = None
    softening: Softening = Softening.CONCRETE
    split: TensionSplit = TensionSplit.SPECTRAL
    #: Share of the stiffness that a broken point keeps, so the equations stay solvable.
    residual_stiffness: float = 1.0e-7

    def __post_init__(self) -> None:
        for name in ("youngs_modulus_mpa", "toughness_n_per_mm", "length_scale_mm"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"{name} must be finite and positive")
        if not -1.0 < self.poisson_ratio < 0.5:
            raise ValueError("poisson_ratio must lie in (-1, 0.5)")
        if not 0.0 < self.residual_stiffness < 1.0:
            raise ValueError("residual_stiffness must lie in (0, 1)")
        if self.model is not CrackModel.COHESIVE:
            if self.tensile_strength_mpa is not None:
                raise ValueError(
                    f"the strength of {self.model.value} follows from length_scale_mm: "
                    "leave tensile_strength_mpa out, or use the cohesive model"
                )
            return
        strength = self.tensile_strength_mpa
        if strength is None or not (math.isfinite(strength) and strength > 0.0):
            raise ValueError("a cohesive crack needs a positive tensile_strength_mpa")
        if self.length_scale_mm > self.longest_length_scale_mm * (1.0 + 1.0e-9):
            raise ValueError(
                f"length_scale_mm must be at most {self.longest_length_scale_mm:.4g} mm "
                "for this stiffness, toughness and strength"
            )

    # -- constants -------------------------------------------------------------------

    @property
    def lame_mpa(self) -> tuple[float, float]:
        e, nu = self.youngs_modulus_mpa, self.poisson_ratio
        return e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)), e / (2.0 * (1.0 + nu))

    @property
    def surface_constant(self) -> float:
        """``c_w``: makes a fully developed crack cost ``Gc`` per area."""
        return {
            CrackModel.COHESIVE: math.pi,
            CrackModel.AT1: 8.0 / 3.0,
            CrackModel.AT2: 2.0,
        }[self.model]

    @property
    def characteristic_length_mm(self) -> float | None:
        """``E Gc / ft^2``: parts much larger than this break like glass."""
        if self.tensile_strength_mpa is None:
            return None
        return (
            self.youngs_modulus_mpa
            * self.toughness_n_per_mm
            / self.tensile_strength_mpa**2
        )

    @property
    def longest_length_scale_mm(self) -> float:
        """Longest ``l`` with which this material still breaks at its strength."""
        length = self.characteristic_length_mm
        return math.inf if length is None else _LONGEST_COHESIVE * length

    @property
    def strength_mpa(self) -> float:
        """Stress at which an even bar breaks. Of a brittle model it follows from ``l``."""
        if self.tensile_strength_mpa is not None:
            return self.tensile_strength_mpa
        base = math.sqrt(
            self.youngs_modulus_mpa * self.toughness_n_per_mm / self.length_scale_mm
        )
        if self.model is CrackModel.AT1:
            return math.sqrt(3.0 / 8.0) * base
        return 9.0 / 16.0 / math.sqrt(3.0) * base

    @property
    def surface_density(self) -> float:
        """``Gc / (c_w l)`` (MPa): what ``w`` is multiplied with."""
        return self.toughness_n_per_mm / (self.surface_constant * self.length_scale_mm)

    # -- the two functions of the damage ------------------------------------------------

    def degradation(self, d: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
        """``g``, ``g'`` and ``g''``."""
        x = 1.0 - d
        if self.model is not CrackModel.COHESIVE:
            return x * x + self.residual_stiffness, -2.0 * x, np.full_like(d, 2.0)
        length = self.characteristic_length_mm
        assert length is not None
        p, a2, a3 = _SOFTENING[self.softening]
        a1 = 4.0 * length / (math.pi * self.length_scale_mm)
        n0, n1, n2 = x**p, -p * x ** (p - 1.0), p * (p - 1.0) * x ** (p - 2.0)
        q0 = n0 + a1 * d * (1.0 + a2 * d * (1.0 + a3 * d))
        q1 = n1 + a1 * (1.0 + 2.0 * a2 * d + 3.0 * a2 * a3 * d * d)
        q2 = n2 + a1 * (2.0 * a2 + 6.0 * a2 * a3 * d)
        first = (n1 * q0 - n0 * q1) / q0**2
        return (
            n0 / q0 + self.residual_stiffness,
            first,
            (n2 * q0 - n0 * q2) / q0**2 - 2.0 * q1 * first / q0,
        )

    def surface(self, d: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
        """``w``, ``w'`` and ``w''``."""
        xi = {CrackModel.COHESIVE: 2.0, CrackModel.AT1: 1.0, CrackModel.AT2: 0.0}[
            self.model
        ]
        return (
            xi * d + (1.0 - xi) * d * d,
            xi + 2.0 * (1.0 - xi) * d,
            np.full_like(d, 2.0 * (1.0 - xi)),
        )

    @property
    def open_damage(self) -> float:
        """Damage at which a hundredth of the stiffness is left: the crack is open there.

        This is 0.9 for the brittle models. A cohesive crack has lost as much earlier.
        """
        low, high = 0.0, 1.0
        for _ in range(50):
            middle = 0.5 * (low + high)
            if float(self.degradation(np.asarray([middle]))[0][0]) > 0.01:
                low = middle
            else:
                high = middle
        return 0.5 * (low + high)

    # -- elastic energy, stress and tangent ------------------------------------------------

    def opening_energy(self, strain: FloatArray) -> FloatArray:
        """``psi+`` (MPa) for strains of shape ``(n, 3, 3)``."""
        lam, mu = self.lame_mpa
        trace = np.trace(strain, axis1=1, axis2=2)
        if self.split is TensionSplit.SPECTRAL:
            tensile = np.maximum(_principal_values(strain), 0.0)
            return np.asarray(
                0.5 * lam * np.maximum(trace, 0.0) ** 2
                + mu * np.sum(tensile**2, axis=1)
            )
        shear = strain - trace[:, None, None] * np.eye(3) / 3.0
        bulk = lam + 2.0 * mu / 3.0
        return np.asarray(
            0.5 * bulk * np.maximum(trace, 0.0) ** 2
            + mu * np.sum(shear**2, axis=(1, 2))
        )

    def elastic_energy(self, strain: FloatArray, left: FloatArray) -> FloatArray:
        """``left * psi+ + psi-`` (MPa), with the share ``left`` of the opening part."""
        lam, mu = self.lame_mpa
        trace = np.trace(strain, axis1=1, axis2=2)
        whole = 0.5 * lam * trace**2 + mu * np.sum(strain**2, axis=(1, 2))
        return np.asarray(whole - (1.0 - left) * self.opening_energy(strain))

    def stress(self, strain: FloatArray, left: FloatArray) -> FloatArray:
        """Derivative of :meth:`elastic_energy` by the strain, ``(n, 3, 3)``."""
        lam, mu = self.lame_mpa
        one = np.eye(3)
        trace = np.trace(strain, axis1=1, axis2=2)
        stress = 2.0 * mu * strain + (lam * trace)[:, None, None] * one
        soft = np.nonzero(left < 1.0)[0]
        if len(soft):
            strain, trace, lost = strain[soft], trace[soft], 1.0 - left[soft]
            opens = lost * np.maximum(trace, 0.0)
            if self.split is TensionSplit.SPECTRAL:
                values, axes = np.linalg.eigh(strain)
                force = 2.0 * mu * lost[:, None] * np.maximum(values, 0.0)
                stress[soft] -= (
                    np.matmul(axes * force[:, None, :], axes.swapaxes(1, 2))
                    + (lam * opens)[:, None, None] * one
                )
            else:
                shear = strain - trace[:, None, None] * one / 3.0
                stress[soft] -= (2.0 * mu * lost)[:, None, None] * shear + (
                    (lam + 2.0 * mu / 3.0) * opens
                )[:, None, None] * one
        return np.asarray(stress)

    def stress_and_tangent(
        self, strain: FloatArray, left: FloatArray
    ) -> tuple[FloatArray, FloatArray]:
        """:meth:`stress`, and its derivative ``(n, 3, 3, 3, 3)``."""
        lam, mu = self.lame_mpa
        one = np.eye(3)
        both = np.einsum("ij,kl->ijkl", one, one)
        same = 0.5 * (
            np.einsum("ik,jl->ijkl", one, one) + np.einsum("il,jk->ijkl", one, one)
        )
        trace = np.trace(strain, axis1=1, axis2=2)
        stress = 2.0 * mu * strain + (lam * trace)[:, None, None] * one
        tangent = np.empty((len(strain), 3, 3, 3, 3))
        tangent[:] = 2.0 * mu * same + lam * both
        # Only the elements that a crack has softened need the parts of their strain.
        soft = np.nonzero(left < 1.0)[0]
        if not len(soft):
            return stress, tangent
        lost, strain, trace = 1.0 - left[soft], strain[soft], trace[soft]
        opens = np.where(trace > 0.0, lost, 0.0)
        if self.split is TensionSplit.VOLUMETRIC_DEVIATORIC:
            bulk = (lam + 2.0 * mu / 3.0) * opens
            shear = 2.0 * mu * lost
            stress[soft] -= (
                shear[:, None, None] * (strain - trace[:, None, None] * one / 3.0)
                + (bulk * trace)[:, None, None] * one
            )
            tangent[soft] -= np.multiply.outer(shear, same) + np.multiply.outer(
                bulk - shear / 3.0, both
            )
            return stress, tangent
        n = len(soft)
        values, axes = np.linalg.eigh(strain)
        gone = np.where(values > 0.0, lost[:, None], 0.0)
        force = gone * values
        stress[soft] -= (
            np.matmul(axes * (2.0 * mu * force)[:, None, :], axes.swapaxes(1, 2))
            + (lam * opens * trace)[:, None, None] * one
        )
        # One 3x3 pattern for each pair of principal directions, and how stiff it is.
        patterns = np.empty((n, 6, 9))
        stiffness = np.empty((n, 6))
        for a in range(3):
            patterns[:, a] = (axes[:, :, None, a] * axes[:, None, :, a]).reshape(n, 9)
            stiffness[:, a] = 2.0 * mu * gone[:, a]
        for k, (a, b) in enumerate(_PAIRS, start=3):
            mixed = axes[:, :, None, a] * axes[:, None, :, b]
            patterns[:, k] = (0.5 * (mixed + mixed.swapaxes(1, 2))).reshape(n, 9)
            apart = values[:, a] - values[:, b]
            size = np.maximum(np.abs(values[:, a]), np.abs(values[:, b]))
            distinct = np.abs(apart) > 1.0e-9 * size
            slope = np.where(
                distinct,
                (force[:, a] - force[:, b]) / np.where(distinct, apart, 1.0),
                0.5 * (gone[:, a] + gone[:, b]),
            )
            stiffness[:, k] = 4.0 * mu * slope
        tangent[soft] -= np.matmul(
            patterns.swapaxes(1, 2) * stiffness[:, None, :], patterns
        ).reshape(n, 3, 3, 3, 3) + np.multiply.outer(lam * opens, both)
        return stress, tangent

    def document(self) -> dict[str, Any]:
        return {
            "model": self.model.value,
            "youngs_modulus_mpa": self.youngs_modulus_mpa,
            "poisson_ratio": self.poisson_ratio,
            "toughness_n_per_mm": self.toughness_n_per_mm,
            "length_scale_mm": self.length_scale_mm,
            "tensile_strength_mpa": self.tensile_strength_mpa,
            "strength_of_model_mpa": self.strength_mpa,
            "softening": (
                self.softening.value if self.model is CrackModel.COHESIVE else None
            ),
            "tension_split": self.split.value,
            "residual_stiffness": self.residual_stiffness,
        }


@dataclass(frozen=True, slots=True)
class BrittleMaterial:
    """What a material resists a crack with, before a length scale is chosen for it."""

    youngs_modulus_mpa: float
    poisson_ratio: float
    toughness_n_per_mm: float
    #: Can be left out for a part that is cracked already.
    tensile_strength_mpa: float | None = None
    model: CrackModel = CrackModel.COHESIVE
    softening: Softening = Softening.LINEAR
    split: TensionSplit = TensionSplit.SPECTRAL

    @property
    def characteristic_length_mm(self) -> float | None:
        """See :attr:`CrackLaw.characteristic_length_mm`."""
        if self.tensile_strength_mpa is None:
            return None
        return (
            self.youngs_modulus_mpa
            * self.toughness_n_per_mm
            / self.tensile_strength_mpa**2
        )

    @property
    def fitting_length_mm(self) -> float | None:
        """The longest length scale with which a crack starts at the tensile strength.

        A cohesive crack can take any shorter one. The strength of the brittle models
        follows from their length scale, so they have just this one.
        """
        natural = self.characteristic_length_mm
        if natural is None:
            return None
        share = {
            CrackModel.COHESIVE: 8.0 / (3.0 * math.pi),
            CrackModel.AT1: 3.0 / 8.0,
            CrackModel.AT2: 27.0 / 256.0,
        }[self.model]
        return share * natural

    def law(self, length_scale_mm: float) -> CrackLaw:
        """The law with a crack smeared over ``length_scale_mm``."""
        cohesive = self.model is CrackModel.COHESIVE
        return CrackLaw(
            youngs_modulus_mpa=self.youngs_modulus_mpa,
            poisson_ratio=self.poisson_ratio,
            toughness_n_per_mm=self.toughness_n_per_mm,
            length_scale_mm=length_scale_mm,
            model=self.model,
            tensile_strength_mpa=self.tensile_strength_mpa if cohesive else None,
            softening=self.softening,
            split=self.split,
        )


def toughness_from_stress_intensity(
    k_ic_mpa_sqrt_m: float, youngs_modulus_mpa: float, poisson_ratio: float
) -> float:
    """``Gc`` (N/mm) from ``K_Ic`` (MPa sqrt(m)), as datasheets have it, in plane strain."""
    if not (math.isfinite(k_ic_mpa_sqrt_m) and k_ic_mpa_sqrt_m > 0.0):
        raise ValueError("the fracture toughness K_Ic must be finite and positive")
    # MPa^2 m over MPa is 1000 N/mm.
    return 1000.0 * k_ic_mpa_sqrt_m**2 * (1.0 - poisson_ratio**2) / youngs_modulus_mpa


__all__ = (
    "BrittleMaterial",
    "CrackLaw",
    "CrackModel",
    "Softening",
    "TensionSplit",
    "toughness_from_stress_intensity",
)
