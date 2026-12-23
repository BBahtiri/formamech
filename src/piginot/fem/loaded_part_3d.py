"""A part under its loads, at any displacement: what a solver would find there.

A displacement that a model predicts is no solution. This says what it means: how much
energy the part holds, how large the stresses are, and how far the forces inside are from
balancing the loads.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Self

import numpy as np
import torch
from numpy.typing import NDArray

from piginot.fem.backend_3d import (
    FemRequest3D,
    TorchFemBackend3D,
    assemble_surface_tractions_3d,
    face_node_indices_3d,
    nodal_von_mises_3d,
)
from piginot.fem.tangent_assembly_3d import MIN_DET_F, deformation_gradient_3d
from piginot.physics import energy_density, first_piola

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True, eq=False)
class DisplacedState:
    """The part at one displacement, with the stresses as the solver reports them."""

    displacement_mm: FloatArray  # (N, 3)
    nodal_von_mises_mpa: FloatArray  # (N,)
    quadrature_peak_von_mises_mpa: float
    min_det_f: float
    #: Force that is not balanced at the free nodes, relative to the loads. 0 is a solution.
    out_of_balance: float


class LoadedPart3D:
    """Potential energy of a part under its loads, at any displacement."""

    def __init__(self, request: FemRequest3D) -> None:
        self._mesh = request.mesh
        self._material = request.material
        self._cells, self._d_phys, self._w_vol, _ = (
            TorchFemBackend3D()._element_geometry(request.mesh)
        )
        self._apply(request)

    def under(self, request: FemRequest3D) -> Self:
        """The same part, mesh and material under the loads and supports of ``request``."""
        if (request.mesh.mesh_id, request.material) != (
            self._mesh.mesh_id,
            self._material,
        ):
            raise ValueError("the request is about another mesh or material")
        other = copy.copy(self)
        other._apply(request)
        return other

    def _apply(self, request: FemRequest3D) -> None:
        self._load = assemble_surface_tractions_3d(request.mesh, request.traction_bcs)
        self._held = np.zeros(self._load.shape, dtype=bool)
        self._places = np.zeros(self._load.shape, dtype=np.float64)
        for bc in request.dirichlet_bcs:
            nodes = list(face_node_indices_3d(request.mesh, bc.face_tags))
            for axis, value in zip(bc.components, bc.values_mm, strict=True):
                self._held[nodes, "xyz".index(axis)] = True
                self._places[nodes, "xyz".index(axis)] = value

    def on_supports(self, displacement_mm: FloatArray) -> FloatArray:
        """The same field with every held node where its support puts it."""
        return np.where(self._held, self._places, displacement_mm)

    def energy(self, displacement_mm: FloatArray) -> float:
        """Strain energy less the work of the loads. Infinite where it is no state."""
        if not np.all(np.isfinite(displacement_mm)):
            return math.inf
        gradient = deformation_gradient_3d(displacement_mm, self._cells, self._d_phys)
        if not float(np.min(np.linalg.det(gradient))) > MIN_DET_F:
            return math.inf
        with torch.no_grad():
            density = energy_density(torch.from_numpy(gradient), self._material).numpy()
        return float(np.sum(density * self._w_vol)) - float(
            np.sum(self._load * displacement_mm)
        )

    def state(self, displacement_mm: FloatArray) -> DisplacedState:
        """Stresses and out-of-balance forces at a displacement."""
        moved = np.asarray(displacement_mm, dtype=np.float64)
        gradient = deformation_gradient_3d(moved, self._cells, self._d_phys)
        min_det = float(np.min(np.linalg.det(gradient)))
        if not min_det > MIN_DET_F:
            return DisplacedState(
                moved, np.full(len(moved), math.inf), math.inf, min_det, math.inf
            )
        with torch.no_grad():
            stress = first_piola(torch.from_numpy(gradient), self._material).numpy()
        nodal, peak = nodal_von_mises_3d(self._mesh, stress, gradient, self._w_vol)
        pull = np.einsum(
            "eqij,eqaj,eq->eai", stress, self._d_phys, self._w_vol, optimize=True
        )
        at = self._cells.reshape(-1)
        inside = np.stack(
            [
                np.bincount(at, weights=pull[..., i].reshape(-1), minlength=len(moved))
                for i in range(3)
            ],
            axis=1,
        )
        # Where the part is held the support takes up the rest.
        rest = np.where(self._held, 0.0, inside - self._load)
        loads = float(np.linalg.norm(self._load))
        if loads == 0.0:
            # The part is moved, not loaded: compare with what holds it.
            loads = float(np.linalg.norm(np.where(self._held, inside, 0.0)))
        return DisplacedState(
            moved,
            nodal,
            peak,
            min_det,
            float(np.linalg.norm(rest)) / max(loads, 1.0e-300),
        )


__all__ = ("DisplacedState", "LoadedPart3D")
