"""Tangent assembly for tetrahedral meshes, sized for a million unknowns.

The tangent of a displacement problem is a matrix of 3x3 blocks, one for each pair
of nodes that share an element. :class:`TangentPattern3D` finds those pairs once per
mesh and remembers where each element adds to them. Every later assembly fills the
blocks in place, a slice of elements at a time, so what it needs beside the matrix
itself does not grow with the mesh.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.sparse import bsr_matrix, csr_matrix  # type: ignore[import-untyped]

from piginot.contracts import MaterialSpec
from piginot.physics import consistent_tangent, energy_density, first_piola

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

# Quadrature points times node pairs handled at a time: a few hundred MB of scratch.
_SLICE_WORK = 262_144
#: A smaller determinant of ``F`` means an element turned inside out.
MIN_DET_F = 1.0e-8


@dataclass(frozen=True, slots=True)
class TangentPattern3D:
    """Node pairs of a mesh, in the row order of a block sparse matrix."""

    n_nodes: int
    row_starts: IntArray  # (n_nodes + 1,)
    columns: IntArray  # (n_blocks,)
    slots: torch.Tensor  # (n_elements * n_loc * n_loc,): the block each pair adds to

    @classmethod
    def from_cells(cls, cells: IntArray, n_nodes: int) -> TangentPattern3D:
        n_loc = cells.shape[1]
        first = np.repeat(cells, n_loc, axis=1).reshape(-1)
        second = np.tile(cells, (1, n_loc)).reshape(-1)
        pairs = first * n_nodes + second
        blocks, slots = np.unique(pairs, return_inverse=True)
        row_starts = np.searchsorted(
            blocks, np.arange(n_nodes + 1, dtype=np.int64) * n_nodes
        )
        return cls(
            n_nodes=n_nodes,
            row_starts=np.asarray(row_starts, dtype=np.int64),
            columns=np.asarray(blocks % n_nodes, dtype=np.int64),
            slots=torch.from_numpy(np.asarray(slots, dtype=np.int64).reshape(-1)),
        )

    @property
    def n_dofs(self) -> int:
        return 3 * self.n_nodes

    def matrix(self, blocks: FloatArray) -> csr_matrix:
        """The sparse matrix with ``blocks`` of shape ``(n_blocks, 3, 3)``."""
        return bsr_matrix(
            (blocks, self.columns, self.row_starts), shape=(self.n_dofs, self.n_dofs)
        ).tocsr()


def deformation_gradient_3d(
    u_flat: FloatArray, cells: IntArray, d_phys: FloatArray
) -> FloatArray:
    """``F`` at every quadrature point, of shape ``(E, Q, 3, 3)``."""
    u_elem = np.asarray(u_flat, dtype=np.float64).reshape(-1, 3)[cells]
    f_np: FloatArray = np.einsum("eni,eqnj->eqij", u_elem, d_phys)
    f_np += np.eye(3, dtype=np.float64)
    return f_np


class ElementSums:
    """Internal force and tangent, summed up a slice of elements at a time."""

    def __init__(
        self,
        cells: IntArray,
        d_phys: FloatArray,
        w_vol: FloatArray,
        pattern: TangentPattern3D,
    ) -> None:
        self._cells = cells
        self._d_phys = d_phys
        self._w_vol = w_vol
        self._pattern = pattern
        self._force = torch.zeros((pattern.n_nodes, 3), dtype=torch.float64)
        self._blocks: torch.Tensor | None = None

    def slices(self, first: int = 0, end: int | None = None) -> Iterator[slice]:
        """Slices of elements, from ``first`` to ``end``, that keep the memory small."""
        n_elem, n_loc = self._cells.shape
        stop = n_elem if end is None else end
        step = max(1, _SLICE_WORK // (self._w_vol.shape[1] * n_loc * n_loc))
        for start in range(first, stop, step):
            yield slice(start, min(start + step, stop))

    def add(
        self, part: slice, stress: torch.Tensor, tangent: torch.Tensor | None
    ) -> None:
        """Add the slice ``part`` from ``P`` and ``dP/dF`` at its quadrature points."""
        grads = torch.from_numpy(self._d_phys[part])
        weights = torch.from_numpy(self._w_vol[part])
        n_quad, n_loc = grads.shape[1], grads.shape[2]
        # f_ni = sum_q w P_ij dN_nj
        f_elem = torch.einsum(
            "eqij,eqnj->eni", stress * weights[..., None, None], grads
        )
        self._force.index_add_(
            0,
            torch.from_numpy(self._cells[part].reshape(-1)),
            f_elem.reshape(-1, 3),
        )
        if tangent is None:
            return
        if self._blocks is None:
            self._blocks = torch.zeros(
                (self._pattern.columns.shape[0], 9), dtype=torch.float64
            )
        # K_nm^ik = sum_q dN_nj (w C_ijkl) dN_ml, as two matrix products for each element:
        # over l at every point, then over j and all points at once.
        n_elem = grads.shape[0]
        tangent = tangent * weights[..., None, None, None, None]
        right = torch.matmul(
            tangent.reshape(n_elem, n_quad, 27, 3), grads.transpose(-1, -2)
        )
        right = right.reshape(n_elem, n_quad, 3, 3, 3 * n_loc).transpose(2, 3)
        left = grads.permute(0, 2, 1, 3).reshape(n_elem, n_loc, 3 * n_quad)
        k_elem = torch.matmul(
            left, right.reshape(n_elem, 3 * n_quad, 9 * n_loc)
        ).reshape(n_elem, n_loc, 3, 3, n_loc)
        pairs = n_loc * n_loc
        self._blocks.index_add_(
            0,
            self._pattern.slots[part.start * pairs : part.stop * pairs],
            k_elem.permute(0, 1, 4, 2, 3).reshape(-1, 9),
        )

    def force(self) -> FloatArray:
        return np.asarray(self._force.numpy().reshape(-1), dtype=np.float64)

    def matrix(self) -> csr_matrix:
        if self._blocks is None:
            raise ValueError("no tangent was added")
        return self._pattern.matrix(self._blocks.numpy().reshape(-1, 3, 3))


def assemble_hyperelastic_3d(
    u_flat: FloatArray,
    cells: IntArray,
    d_phys: FloatArray,
    w_vol: FloatArray,
    pattern: TangentPattern3D,
    material: MaterialSpec,
) -> tuple[FloatArray, csr_matrix, FloatArray, FloatArray, float, float]:
    """Internal force, tangent, ``P``, ``F``, strain energy and smallest ``det(F)``.

    A deformation with an element turned inside out has no stress: it gives zero
    force and tangent, infinite energy and the determinant that says so.
    """
    n_dofs = pattern.n_dofs
    f_np = deformation_gradient_3d(u_flat, cells, d_phys)
    min_det = float(np.min(np.linalg.det(f_np)))
    # Written so that a determinant that is not a number is turned away as well.
    if not min_det > MIN_DET_F or not np.all(np.isfinite(f_np)):
        return (
            np.zeros(n_dofs, dtype=np.float64),
            csr_matrix((n_dofs, n_dofs), dtype=np.float64),
            np.zeros_like(f_np),
            f_np,
            float("inf"),
            min_det,
        )

    p_np = np.empty_like(f_np)
    total_energy = 0.0
    sums = ElementSums(cells, d_phys, w_vol, pattern)
    with torch.no_grad():
        for part in sums.slices():
            f_t = torch.from_numpy(f_np[part])
            stress = first_piola(f_t, material)
            p_np[part] = stress.numpy()
            total_energy += float(
                torch.sum(energy_density(f_t, material) * torch.from_numpy(w_vol[part]))
            )
            sums.add(part, stress, consistent_tangent(f_t, material))
    return sums.force(), sums.matrix(), p_np, f_np, total_energy, min_det


def typical_element_size(w_vol: FloatArray) -> float:
    """Edge of a cube with the volume of the largest element."""
    return math.cbrt(float(np.max(np.sum(w_vol, axis=1))))


def rounding_of_internal_forces(
    tangent: csr_matrix, displacement: FloatArray, element_size_mm: float
) -> float:
    """Norm that the residual can not be brought below in double precision.

    Internal forces add up products that are many orders larger than they are. In a
    thin sheet the leftover digits of that sum can outweigh a residual tolerance, and
    Newton then goes in circles around a state that is as good as solved. The gradient
    ``I + grad(u)`` rounds relative to the identity, which counts like a displacement of
    one element size.

    A part of the worst case, because rounding errors mostly cancel. On cubes, beams and
    sheets the residual ends at 0.01 to 0.11 of the worst case.
    """
    size = np.abs(displacement) + element_size_mm
    worst = np.asarray(abs(tangent) @ size, dtype=np.float64)
    return 0.25 * float(np.finfo(np.float64).eps) * float(np.linalg.norm(worst))


__all__ = (
    "MIN_DET_F",
    "ElementSums",
    "TangentPattern3D",
    "assemble_hyperelastic_3d",
    "deformation_gradient_3d",
    "rounding_of_internal_forces",
    "typical_element_size",
)
