"""One held part under several loads, solved with small strains and one factorisation.

For searches that solve a part dozens of times on a coarse mesh. What they find is checked
afterwards by the solver of the part check.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from numpy.typing import NDArray

from piginot.fem.backend_3d import (
    DirichletBC3D,
    TorchFemBackend3D,
    TractionBC3D,
    assemble_surface_tractions_3d,
)
from piginot.fem.buckling_3d import free_dofs_of_fixed_supports
from piginot.fem.linear_solvers import (
    DisplacementUnknowns,
    FactoredTangent,
    LinearSolverConfig,
)
from piginot.fem.tangent_assembly_3d import TangentPattern3D
from piginot.geometry.mesh3d import CanonicalMesh3D

FloatArray = NDArray[np.float64]


class LinearPart:
    """The part with a stiffness of its own for every element."""

    def __init__(
        self,
        mesh: CanonicalMesh3D,
        *,
        youngs_modulus_mpa: float,
        poisson_ratio: float,
        dirichlet_bcs: Sequence[DirichletBC3D],
        load_cases: Sequence[Sequence[TractionBC3D]],
    ) -> None:
        geometry = TorchFemBackend3D()._element_geometry(mesh)
        self.cells, self.grads, self.weights, self.volume = geometry
        e, nu = youngs_modulus_mpa, poisson_ratio
        self.lam, self.mu = e * nu / ((1 + nu) * (1 - 2 * nu)), e / (2 * (1 + nu))
        # K_ab = sum_q w (lam g_a g_b' + mu g_b g_a' + mu (g_a . g_b) I)
        pair = np.einsum(
            "eq,eqai,eqbj->eabij", self.weights, self.grads, self.grads, optimize=True
        )
        blocks = self.lam * pair + self.mu * np.swapaxes(pair, 3, 4)
        trace = np.einsum("eabkk->eab", pair)
        blocks += self.mu * trace[..., None, None] * np.eye(3)
        self.blocks: FloatArray = blocks
        self.pattern = TangentPattern3D.from_cells(self.cells, len(mesh.nodes))
        self._flat = torch.from_numpy(blocks.reshape(len(blocks), -1))
        self.free = free_dofs_of_fixed_supports(
            mesh, dirichlet_bcs, caller="a search on a coarse mesh"
        )
        self.loads = [
            assemble_surface_tractions_3d(mesh, case).reshape(-1) for case in load_cases
        ]
        self.unknowns = DisplacementUnknowns(
            np.asarray(mesh.nodes, dtype=np.float64), self.free
        )

    def displacements(self, scale: FloatArray | None = None) -> list[FloatArray]:
        """Of every node under every load case, with the stiffness of the elements scaled."""
        values = self._flat
        if scale is not None:
            values = values * torch.from_numpy(scale)[:, None]
        summed = torch.zeros((len(self.pattern.columns), 9), dtype=torch.float64)
        summed.index_add_(0, self.pattern.slots, values.reshape(-1, 9))
        whole = self.pattern.matrix(summed.numpy().reshape(-1, 3, 3))
        factored = FactoredTangent(
            whole[self.free][:, self.free],
            # A wall is one or two elements thick, which is quick to factor.
            config=LinearSolverConfig(rtol=1e-6, direct_dof_threshold=60_000),
            unknowns=self.unknowns,
            positive=True,
        )
        out: list[FloatArray] = []
        for load in self.loads:
            u = np.zeros(len(load))
            u[self.free] = factored.solve(load[self.free])
            out.append(u.reshape(-1, 3))
        return out

    def compliance(self, scale: FloatArray) -> tuple[float, FloatArray]:
        """Over all load cases, and the part of it in every element at scale 1."""
        total, each = 0.0, np.zeros(len(self.cells))
        for load, u in zip(self.loads, self.displacements(scale), strict=True):
            local = u[self.cells]
            total += float(load @ u.reshape(-1))
            each += np.einsum(
                "eai,eabij,ebj->e", local, self.blocks, local, optimize=True
            )
        return total, each

    def stress_tensors(self, u: FloatArray) -> FloatArray:
        """Symmetric 3x3 Cauchy stress tensors in MPa at every quadrature point."""
        slope = np.einsum("eai,eqaj->eqij", u[self.cells], self.grads, optimize=True)
        strain = 0.5 * (slope + np.swapaxes(slope, 2, 3))
        tr = np.trace(strain, axis1=2, axis2=3)
        return np.asarray(
            self.lam * tr[..., None, None] * np.eye(3, dtype=np.float64)
            + 2.0 * self.mu * strain,
            dtype=np.float64,
        )

    def von_mises(self, u: FloatArray) -> FloatArray:
        """Stress in MPa at every quadrature point of every element."""
        slope = np.einsum("eai,eqaj->eqij", u[self.cells], self.grads, optimize=True)
        strain = 0.5 * (slope + np.swapaxes(slope, 2, 3))
        shape = strain - np.trace(strain, axis1=2, axis2=3)[
            ..., None, None
        ] / 3 * np.eye(3)
        return np.asarray(
            2.0 * self.mu * np.sqrt(1.5 * np.sum(shape**2, axis=(2, 3))),
            dtype=np.float64,
        )


def von_mises_from_tensors(sigma: FloatArray) -> FloatArray:
    """Von Mises equivalent stress in MPa from ``(..., 3, 3)`` Cauchy stress tensors."""
    arr = np.asarray(sigma, dtype=np.float64)
    if arr.shape[-2:] != (3, 3):
        raise ValueError(
            f"von_mises_from_tensors expected trailing shape (3, 3), got {arr.shape}"
        )
    tr = np.trace(arr, axis1=-2, axis2=-1)
    dev = arr - (tr / 3.0)[..., None, None] * np.eye(3, dtype=np.float64)
    return np.asarray(np.sqrt(1.5 * np.sum(dev * dev, axis=(-2, -1))), dtype=np.float64)


__all__ = ("LinearPart", "von_mises_from_tensors")
