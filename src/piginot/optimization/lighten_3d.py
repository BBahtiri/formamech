"""Which walls of a part can have pockets, and where, so that it stays as stiff as it can.

The part is solved again and again on one mesh while the material in its flat walls is made
thinner, first where it carries the least (SIMP with a density filter and optimality criteria).
The density is one number for the whole depth of a wall, so every hole in it is a pocket that
goes straight through. On the way to the lightest part the pockets of each target are written
down, as shapes that a cutter can make (:mod:`piginot.optimization.pocket_layout_3d`).

This says where material is worth the least. It says nothing about the stress: that is up to
the part check of the part with its pockets.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.signal import fftconvolve  # type: ignore[import-untyped]
from scipy.sparse import coo_matrix, csr_matrix  # type: ignore[import-untyped]

from piginot.cad.part_edits import Pocket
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
from piginot.optimization.pocket_layout_3d import Wall, pockets_from
from piginot.optimization.topology_opt_3d import _heaviside_project

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

#: Stiffness of what was taken away, over that of the material.
_VOID = 1.0e-4
_POWER = 3.0
_MOVE = 0.2
#: Share of the removable material that goes in one step.
_STEP = 0.06
#: Steps on the spot before the pockets of a target are written down.
_SETTLE = 5
#: Turns smooth densities into nearly full and nearly empty ones, at this one.
_SHARPNESS, _HALF = 4.0, 0.5
#: A pocket ends where the smooth density is this high at most, so no strut that carries
#: something is cut to reach a target.
_HIGHEST = 0.65
#: Share of the removable material that can be gone at most.
_MOST = 0.95


class NothingToRemove(ValueError):
    """The part has no wall that a pocket fits into."""


@dataclass(frozen=True, slots=True)
class LighterPart:
    """The pockets for one target."""

    #: Share of the volume of the part that the pockets were to take, and that they take.
    asked: float
    removed: float
    pockets: tuple[Pocket, ...]
    #: Which wall each of them goes through.
    walls: tuple[Wall, ...]
    #: How far the part gives way under the loads, over what it does without pockets.
    softer: float


@dataclass(frozen=True, slots=True)
class LightenPlan:
    parts: tuple[LighterPart, ...]
    #: Share of the volume that pockets could take at most.
    removable: float
    steps: int
    #: Targets that were not reached before the time was over.
    not_reached: tuple[float, ...]


class _Stiffness:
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
        self.cells, grads, weights, self.volume = geometry
        e, nu = youngs_modulus_mpa, poisson_ratio
        lam, mu = e * nu / ((1 + nu) * (1 - 2 * nu)), e / (2 * (1 + nu))
        # K_ab = sum_q w (lam g_a g_b' + mu g_b g_a' + mu (g_a . g_b) I)
        pair = np.einsum("eq,eqai,eqbj->eabij", weights, grads, grads, optimize=True)
        blocks = lam * pair + mu * np.swapaxes(pair, 3, 4)
        blocks += mu * np.einsum("eabkk->eab", pair)[..., None, None] * np.eye(3)
        self.blocks: FloatArray = blocks
        self.pattern = TangentPattern3D.from_cells(self.cells, len(mesh.nodes))
        self._flat = torch.from_numpy(blocks.reshape(len(blocks), -1))
        self.free = free_dofs_of_fixed_supports(
            mesh, dirichlet_bcs, caller="lightening a part"
        )
        self.loads = [
            assemble_surface_tractions_3d(mesh, case).reshape(-1) for case in load_cases
        ]
        self.unknowns = DisplacementUnknowns(
            np.asarray(mesh.nodes, dtype=np.float64), self.free
        )

    def solve(self, scale: FloatArray) -> tuple[float, FloatArray]:
        """Compliance over all load cases, and the part of it in every element at scale 1."""
        values = self._flat * torch.from_numpy(scale)[:, None]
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
        total, each = 0.0, np.zeros(len(self.cells))
        for load in self.loads:
            u = np.zeros(len(load))
            u[self.free] = factored.solve(load[self.free])
            local = u.reshape(-1, 3)[self.cells]
            total += float(load @ u)
            each += np.einsum(
                "eai,eabij,ebj->e", local, self.blocks, local, optimize=True
            )
        return total, each


class _Design:
    """The densities on the grids of all walls, and what they are in the elements."""

    def __init__(
        self,
        mesh: CanonicalMesh3D,
        walls: Sequence[Wall],
        volume: FloatArray,
        reach_mm: float,
    ) -> None:
        points, share = _points(mesh)
        n_elem = len(points) // share
        x = points.reshape(-1, 3)
        taken = np.zeros(len(x), dtype=bool)
        rows: list[IntArray] = []
        columns: list[IntArray] = []
        self.walls: list[Wall] = []
        self.free: list[NDArray[np.bool_]] = []
        self.starts = [0]
        # The thinnest wall first: what it can give is not for another one to take.
        for wall in walls:
            a, b = (wall.axis + 1) % 3, (wall.axis + 2) % 3
            iu = np.rint((x[:, a] - wall.origin_mm[0]) / wall.pitch_mm).astype(np.int64)
            iv = np.rint((x[:, b] - wall.origin_mm[1]) / wall.pitch_mm).astype(np.int64)
            w = x[:, wall.axis]
            within = wall.inside[iu, iv]
            within &= (w >= wall.low_mm[iu, iv]) & (w <= wall.high_mm[iu, iv])
            free = wall.free.copy()
            both = within & taken
            free[iu[both], iv[both]] = False
            mine = within & free[iu, iv] & ~taken
            if not np.any(mine):
                continue
            taken |= mine
            number = np.full(free.shape, -1, dtype=np.int64)
            number[free] = np.arange(np.count_nonzero(free))
            at = np.flatnonzero(mine)
            rows.append(np.asarray(at // share, dtype=np.int64))
            columns.append(self.starts[-1] + number[iu[at], iv[at]])
            self.walls.append(wall)
            self.free.append(free)
            self.starts.append(self.starts[-1] + int(np.count_nonzero(free)))
        if not self.walls:
            raise NothingToRemove("no wall of this part has room for a pocket")
        n = self.starts[-1]
        row, column = np.concatenate(rows), np.concatenate(columns)
        #: Share of every element that lies under each ray.
        self.under: csr_matrix = coo_matrix(
            (np.full(len(row), 1.0 / share), (row, column)), shape=(n_elem, n)
        ).tocsr()
        self.fixed = 1.0 - np.asarray(self.under.sum(axis=1)).reshape(-1)
        self.volume = np.asarray(self.under.T @ volume, dtype=np.float64)
        self.kernels = [_cone(reach_mm / w.pitch_mm) for w in self.walls]
        self.weight = [
            _spread(w.inside.astype(np.float64), k)
            for w, k in zip(self.walls, self.kernels, strict=True)
        ]

    def smooth(self, density: FloatArray) -> list[FloatArray]:
        """The densities on the grid of every wall, evened out. What stays counts as full."""
        out: list[FloatArray] = []
        for k, wall in enumerate(self.walls):
            grid = wall.inside.astype(np.float64)
            grid[self.free[k]] = density[self.starts[k] : self.starts[k + 1]]
            even = _spread(grid, self.kernels[k])
            out.append(
                np.where(wall.inside, even / np.maximum(self.weight[k], 1e-12), 1.0)
            )
        return out

    def of_free(self, grids: Sequence[FloatArray]) -> FloatArray:
        return np.concatenate([g[f] for g, f in zip(grids, self.free, strict=True)])

    def back(self, by_smooth: FloatArray) -> FloatArray:
        """Derivatives by the densities from those by the smooth ones."""
        out: list[FloatArray] = []
        for k in range(len(self.walls)):
            grid = np.zeros(self.walls[k].inside.shape)
            grid[self.free[k]] = by_smooth[self.starts[k] : self.starts[k + 1]]
            grid /= np.maximum(self.weight[k], 1e-12)
            even = _spread(grid, self.kernels[k])
            out.append(even[self.free[k]])
        return np.concatenate(out)


def _spread(grid: FloatArray, kernel: FloatArray) -> FloatArray:
    # The transform rounds a zero to a little below it.
    return np.maximum(fftconvolve(grid, kernel, mode="same"), 0.0)


def _cone(reach: float) -> FloatArray:
    half = max(int(math.ceil(reach)), 1)
    at = np.arange(-half, half + 1)
    return np.maximum(reach - np.hypot(at[:, None], at[None, :]), 0.0)


def _points(mesh: CanonicalMesh3D) -> tuple[FloatArray, int]:
    """Middles of the eight parts of every tetrahedron that is cut at its edge middles."""
    corner = np.asarray(mesh.nodes, dtype=np.float64)[
        np.asarray(mesh.cells, dtype=np.int64)[:, :4]
    ]
    whole = np.eye(4)

    def mid(i: int, j: int) -> FloatArray:
        return np.asarray(0.5 * (whole[i] + whole[j]), dtype=np.float64)

    inner = (mid(0, 1), mid(0, 2), mid(0, 3), mid(1, 2), mid(1, 3), mid(2, 3))
    m01, m02, m03, m12, m13, m23 = inner
    parts = (
        (whole[0], m01, m02, m03),
        (whole[1], m01, m12, m13),
        (whole[2], m02, m12, m23),
        (whole[3], m03, m13, m23),
        (m01, m23, m02, m03),
        (m01, m23, m03, m13),
        (m01, m23, m13, m12),
        (m01, m23, m12, m02),
    )
    weights = np.array([np.mean(p, axis=0) for p in parts])
    return np.einsum("pc,eci->epi", weights, corner).reshape(-1, 3), len(parts)


def _update(
    design: _Design,
    density: FloatArray,
    gain: FloatArray,
    cost: FloatArray,
    volume: float,
) -> FloatArray:
    """The densities of the next step, with a given volume left on the free rays."""
    low, high = 0.0, float(np.max(gain / np.maximum(cost, 1e-300))) * 10.0 + 1e-300
    out = density
    for _ in range(40):
        middle = 0.5 * (low + high)
        wanted = density * np.sqrt(gain / np.maximum(middle * cost, 1e-300))
        out = np.clip(
            wanted, np.maximum(0.0, density - _MOVE), np.minimum(1.0, density + _MOVE)
        )
        left, _ = _heaviside_project(
            design.of_free(design.smooth(out)), _SHARPNESS, _HALF
        )
        if float(design.volume @ left) > volume:
            low = middle
        else:
            high = middle
        if high - low <= 1e-4 * high:
            break
    return out


def lighten(
    mesh: CanonicalMesh3D,
    walls: Sequence[Wall],
    *,
    youngs_modulus_mpa: float,
    poisson_ratio: float,
    dirichlet_bcs: Sequence[DirichletBC3D],
    load_cases: Sequence[Sequence[TractionBC3D]],
    reductions: Sequence[float],
    min_wall_mm: float,
    radius_mm: float,
    element_mm: float,
    deadline: float = math.inf,
    clock: Callable[[], float] = time.monotonic,
) -> LightenPlan:
    """Pockets that take the given shares of the volume and leave the part stiff.

    ``load_cases``: the part is made stiff for all of them together, so a load that is
    turned a little does not meet a part that was made for one direction only.
    """
    part = _Stiffness(
        mesh,
        youngs_modulus_mpa=youngs_modulus_mpa,
        poisson_ratio=poisson_ratio,
        dirichlet_bcs=dirichlet_bcs,
        load_cases=load_cases,
    )
    design = _Design(mesh, walls, part.volume, max(1.5 * min_wall_mm, 1.2 * element_mm))
    whole = float(np.sum(part.volume))
    available = float(np.sum(design.volume))
    density = np.ones(design.starts[-1])
    targets = sorted(set(float(r) for r in reductions))
    found: list[LighterPart] = []
    steps, at_start, longest = 0, 0.0, 0.0
    gone = 0.0  # share of the volume that is to be gone after this step
    for target in targets:
        settle = _SETTLE
        while True:
            begun = clock()
            if begun + 1.5 * longest > deadline:
                return LightenPlan(
                    tuple(found), available / whole, steps, tuple(targets[len(found) :])
                )
            grids = design.smooth(density)
            solid, steep = _heaviside_project(design.of_free(grids), _SHARPNESS, _HALF)
            filled = design.fixed + design.under @ solid
            scale = _VOID + (1.0 - _VOID) * filled**_POWER
            compliance, each = part.solve(scale)
            steps += 1
            at_start = at_start or compliance
            if gone >= target - 1e-9:
                if settle == 0:
                    pockets, enough = _pockets_that_take(
                        design,
                        grids,
                        target * whole,
                        min_wall_mm=min_wall_mm,
                        radius_mm=radius_mm,
                    )
                    taken = float(sum(p.volume_mm3 for _, p in pockets)) / whole
                    if enough or gone >= min(1.6 * target, _MOST * available / whole):
                        break
                    # A cutter does not get into every corner, so some more has to go.
                    gone += max(target - taken, 0.5 * _STEP * available / whole)
                    settle = _SETTLE // 2
                settle -= 1
            else:
                gone = min(target, gone + _STEP * available / whole)
            by_element = (1.0 - _VOID) * _POWER * filled ** (_POWER - 1.0) * each
            density = _update(
                design,
                density,
                np.maximum(design.back(steep * (design.under.T @ by_element)), 0.0),
                design.back(steep * design.volume),
                available - min(gone * whole, _MOST * available),
            )
            longest = max(longest, clock() - begun)
        found.append(
            LighterPart(
                asked=target,
                removed=taken,
                pockets=tuple(p for _, p in pockets),
                walls=tuple(w for w, _ in pockets),
                softer=compliance / at_start,
            )
        )
    return LightenPlan(tuple(found), available / whole, steps, ())


def _pockets_that_take(
    design: _Design,
    grids: Sequence[FloatArray],
    volume: float,
    *,
    min_wall_mm: float,
    radius_mm: float,
) -> tuple[list[tuple[Wall, Pocket]], bool]:
    """Pockets where the density is lowest, as near to a volume as they get, and whether
    that is all there is to it: False when they would have to take more than they can.

    Two pockets can become one all at once, and one can become large enough to be worth
    making. Then what they take jumps past the volume, and the nearer side of it counts.
    """

    def below(value: float) -> list[tuple[Wall, Pocket]]:
        out: list[tuple[Wall, Pocket]] = []
        for wall, free, grid in zip(design.walls, design.free, grids, strict=True):
            needed = np.where(free, grid, np.inf)
            some = pockets_from(
                wall, needed, value, min_wall_mm=min_wall_mm, radius_mm=radius_mm
            )
            out += [(wall, pocket) for pocket in some]
        return out

    def takes(some: list[tuple[Wall, Pocket]]) -> float:
        return float(sum(p.volume_mm3 for _, p in some))

    low, high = 0.0, _HIGHEST
    best = below(high)
    if takes(best) <= volume:
        return best, takes(best) >= 0.95 * volume
    less, more = [], best
    for _ in range(12):
        middle = 0.5 * (low + high)
        some = below(middle)
        if takes(some) > volume:
            high, more = middle, some
        else:
            low, less = middle, some
    return min(less, more, key=lambda some: abs(takes(some) - volume)), True


__all__ = ("LightenPlan", "LighterPart", "NothingToRemove", "lighten")
