"""What a slender part does once its load reaches the buckling load.

Linear buckling gives a load at which a perfect part becomes unstable. It says nothing
about how much of that load the real part reaches, nor about what happens afterwards:
whether the part goes on carrying load, sags, or snaps through into another shape. This
module follows the equilibrium of the part through that point:

1. linear buckling of the part as drawn, for the lowest mode,
2. the same part with an imperfection in the shape of that mode, because a perfect part
   can stay on the unbuckled branch for ever,
3. arc-length continuation (:func:`piginot.fem.buckling_3d.solve_riks_continuation`),
   which lets the load fall as well as rise, until the load or displacement asked for.

The loads keep their direction while the part deforms, and surfaces of the part that
come to touch each other pass through each other: contact is not part of this solve.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from functools import partial
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]

from piginot.contracts import MaterialSpec
from piginot.contracts.convergence import ConvergenceReport
from piginot.fem.backend_3d import (
    DirichletBC3D,
    TorchFemBackend3D,
    TractionBC3D,
    _cauchy_von_mises_3d,
    _project_cell_scalar_to_nodes_3d,
    assemble_surface_tractions_3d,
)
from piginot.fem.buckling_3d import (
    InadmissibleDeformationError,
    NoBucklingModeError,
    RiksConfig,
    RiksStepRecord,
    free_dofs_of_fixed_supports,
    solve_3d_linear_buckling,
    solve_riks_continuation,
)
from piginot.fem.linear_solvers import DisplacementUnknowns, LinearSolverConfig
from piginot.fem.tangent_assembly_3d import (
    TangentPattern3D,
    assemble_hyperelastic_3d,
    rounding_of_internal_forces,
    typical_element_size,
)
from piginot.geometry.mesh3d import CanonicalMesh3D

FloatArray = NDArray[np.float64]

POST_BUCKLING_3D_RESULT_SCHEMA: Final = "formamech.post-buckling-3d-result-v1"


class PathEnd(StrEnum):
    """Why the path ends where it does."""

    LOAD = "load"
    DISPLACEMENT = "displacement"
    STEPS = "steps"
    STALLED = "stalled"


@dataclass(frozen=True, slots=True)
class PostBucklingConfig:
    """How far the path is followed, and how imperfect the part is."""

    #: Largest offset of the imperfect shape from the drawn one. ``None``: a thousandth
    #: of the longest edge of the part, the bow that is common for a straight member.
    imperfection_mm: float | None = None
    #: The path ends at this multiple of the load that was given.
    max_load_factor: float = 2.0
    #: The path ends when a point has moved this far. ``None``: half the longest edge.
    max_displacement_mm: float | None = None
    max_steps: int = 200
    #: Load factor of the first step, or that part of the linear buckling load if it is
    #: lower. Later steps adapt to how fast Newton converges.
    first_load_factor: float = 0.05
    tolerance: float = 1.0e-7

    def __post_init__(self) -> None:
        for name in ("imperfection_mm", "max_displacement_mm"):
            value = getattr(self, name)
            if value is not None and not (math.isfinite(value) and value >= 0.0):
                raise ValueError(f"{name} must be finite and not negative")
        if self.max_displacement_mm == 0.0:
            raise ValueError("max_displacement_mm must be positive")
        for name in ("max_load_factor", "first_load_factor", "tolerance"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"{name} must be finite and positive")
        if type(self.max_steps) is not int or self.max_steps < 1:
            raise ValueError("max_steps must be an integer >= 1")


@dataclass(frozen=True, slots=True)
class PathPoint:
    """One equilibrium of the path."""

    load_factor: float
    #: Travel of the loads along their own direction: the work of a load step is the
    #: total load times the change of this.
    load_displacement_mm: float
    max_displacement_mm: float
    strain_energy_n_mm: float
    min_det_f: float
    newton_iterations: int


@dataclass(frozen=True, slots=True, eq=False)
class PathState:
    """The deformed part at one point of the path."""

    point_index: int
    displacement_mm: FloatArray  # (N_nodes, 3), from the imperfect shape
    von_mises_mpa: FloatArray  # (N_nodes,)


@dataclass(frozen=True, slots=True, eq=False)
class PostBuckling3DResult:
    """The load-displacement path of a part through and past its buckling load."""

    mesh_id: str
    total_load_n: float
    #: Buckling load factor of the perfect part; ``None`` when no load of this
    #: direction makes it unstable.
    linear_buckling_factor: float | None
    imperfection_mm: float
    imperfection_shape_mm: FloatArray  # (N_nodes, 3)
    path: tuple[PathPoint, ...]  # starts with the unloaded part
    #: First load the part can not be pushed past; ``None`` when none was met.
    limit_index: int | None
    limit_load_factor: float | None
    ended_by: PathEnd
    end_state: PathState
    limit_state: PathState | None
    energy_balance_error_rel: float
    convergence: ConvergenceReport
    wall_time_s: float

    @property
    def converged(self) -> bool:
        return self.convergence.converged

    def document(self) -> dict[str, Any]:
        return {
            "schema": POST_BUCKLING_3D_RESULT_SCHEMA,
            "mesh_id": self.mesh_id,
            "converged": self.converged,
            "total_load_n": self.total_load_n,
            "linear_buckling_factor": self.linear_buckling_factor,
            "imperfection_mm": self.imperfection_mm,
            "limit_load_factor": self.limit_load_factor,
            "limit_step": self.limit_index,
            "ended_by": self.ended_by.value,
            "max_load_factor_reached": max(p.load_factor for p in self.path),
            "path": {
                "load_factor": [p.load_factor for p in self.path],
                "load_n": [p.load_factor * self.total_load_n for p in self.path],
                "load_displacement_mm": [p.load_displacement_mm for p in self.path],
                "max_displacement_mm": [p.max_displacement_mm for p in self.path],
                "strain_energy_n_mm": [p.strain_energy_n_mm for p in self.path],
            },
            "peak_von_mises_mpa_at_end": float(np.max(self.end_state.von_mises_mpa)),
            "peak_von_mises_mpa_at_limit": (
                None
                if self.limit_state is None
                else float(np.max(self.limit_state.von_mises_mpa))
            ),
            "min_det_f": min(p.min_det_f for p in self.path),
            "energy_balance_error_rel": self.energy_balance_error_rel,
            "wall_time_s": self.wall_time_s,
            "convergence": self.convergence.document(),
        }


def _peak_between_steps(points: Sequence[PathPoint], index: int) -> float:
    """Top of the parabola through the highest solved point and its two neighbours.

    The solved points lie on the path, but rarely exactly at its top.
    """
    if not 0 < index < len(points) - 1:
        return points[index].load_factor
    q = [points[i].load_displacement_mm for i in (index - 1, index, index + 1)]
    f = [points[i].load_factor for i in (index - 1, index, index + 1)]
    if not (q[0] < q[1] < q[2]):  # the path turns back here: no function of travel
        return f[1]
    a, b, c = np.polyfit(np.asarray(q) - q[1], f, 2)
    if not a < 0.0:
        return f[1]
    return float(c - b * b / (4.0 * a))


def _energy_balance_error(path: Sequence[PathPoint], total_load_n: float) -> float:
    """Work of the loads along the path against the energy stored at its end."""
    load = np.asarray([p.load_factor for p in path]) * total_load_n
    travel = np.asarray([p.load_displacement_mm for p in path])
    work = np.concatenate(
        ([0.0], np.cumsum(0.5 * (load[1:] + load[:-1]) * np.diff(travel)))
    )
    stored = np.asarray([p.strain_energy_n_mm for p in path])
    scale = max(float(np.max(np.abs(stored))), 1.0e-300)
    return float(np.max(np.abs(work - stored))) / scale


def solve_3d_post_buckling(
    mesh: CanonicalMesh3D,
    material: MaterialSpec,
    *,
    dirichlet_bcs: Sequence[DirichletBC3D],
    traction_bcs: Sequence[TractionBC3D],
    config: PostBucklingConfig | None = None,
    linear_solver: LinearSolverConfig | None = None,
) -> PostBuckling3DResult:
    """Follow a part through its buckling load and past it."""
    t0 = time.perf_counter()
    cfg = PostBucklingConfig() if config is None else config
    free = free_dofs_of_fixed_supports(
        mesh, dirichlet_bcs, caller="solve_3d_post_buckling"
    )
    nodes = np.asarray(mesh.nodes, dtype=np.float64)
    n_dofs = nodes.size
    longest_edge = float(np.max(np.ptp(nodes, axis=0)))
    f_ref = np.asarray(
        assemble_surface_tractions_3d(mesh, traction_bcs), dtype=np.float64
    ).reshape(n_dofs)
    # Loads that balance each other still load the part, so each counts by itself.
    total_load = sum(
        float(
            np.linalg.norm(
                np.sum(
                    assemble_surface_tractions_3d(mesh, (bc,)).reshape(-1, 3), axis=0
                )
            )
        )
        for bc in traction_bcs
    )
    if not total_load > 0.0:
        raise ValueError("a load is needed to follow a part into buckling")

    # 1. The lowest mode of the drawn part gives the shape of the imperfection.
    linear_factor: float | None = None
    shape = np.zeros_like(nodes)
    try:
        linear = solve_3d_linear_buckling(
            mesh,
            material,
            dirichlet_bcs=dirichlet_bcs,
            traction_bcs=traction_bcs,
            num_modes=1,
        )
    except NoBucklingModeError:
        amplitude = 0.0
    else:
        linear_factor = float(linear.load_factors[0])
        amplitude = (
            1.0e-3 * longest_edge
            if cfg.imperfection_mm is None
            else cfg.imperfection_mm
        )
        mode = linear.mode_shapes_nodal[0]
        # The sign of a mode is arbitrary: take the one the load itself pushes towards.
        if float(np.sum(mode * linear.prebuckling_displacement_mm)) < 0.0:
            mode = -mode
        shape = amplitude * mode / float(np.max(np.linalg.norm(mode, axis=1)))
    imperfect = (
        replace(mesh, nodes=tuple(map(tuple, (nodes + shape).tolist())))
        if amplitude > 0.0
        else mesh
    )

    # 2. Its equilibrium, from no load on.
    cells, d_phys, w_vol, cell_volumes = TorchFemBackend3D()._element_geometry(
        imperfect
    )
    pattern = TangentPattern3D.from_cells(cells, len(nodes))
    # Energy, stresses and det(F) of the state that was assembled last. The solver ends
    # every step with an assembly at the solved state, so there they belong to it.
    assembled: tuple[FloatArray, FloatArray, float, float]

    def _forces(u_free: FloatArray) -> tuple[FloatArray, csr_matrix]:
        nonlocal assembled
        u = np.zeros(n_dofs, dtype=np.float64)
        u[free] = u_free
        f_int, k_mat, piola, gradient, energy, min_det = assemble_hyperelastic_3d(
            u, cells, d_phys, w_vol, pattern, material
        )
        if not min_det > 1.0e-8:
            raise InadmissibleDeformationError(
                f"an element is turned inside out (min det(F) = {min_det:.3g})"
            )
        assembled = (piola, gradient, energy, min_det)
        return f_int[free], k_mat[free][:, free]

    def _state(index: int, u_free: FloatArray) -> PathState:
        u = np.zeros(n_dofs, dtype=np.float64)
        u[free] = u_free
        piola, gradient, _, _ = assembled
        von_mises = _cauchy_von_mises_3d(piola, gradient)
        per_cell = np.sum(von_mises * w_vol, axis=1) / cell_volumes
        return PathState(
            index,
            u.reshape(-1, 3),
            _project_cell_scalar_to_nodes_3d(mesh, per_cell, cell_volumes),
        )

    path = [PathPoint(0.0, 0.0, 0.0, 0.0, 1.0, 0)]
    highest: PathState | None = None
    last: PathState | None = None
    limit_index: int | None = None
    ended_by: PathEnd | None = None
    max_travel = (
        0.5 * longest_edge
        if cfg.max_displacement_mm is None
        else cfg.max_displacement_mm
    )

    def _on_step(step: RiksStepRecord, u_free: FloatArray) -> bool:
        nonlocal highest, last, limit_index, ended_by
        _, _, energy, min_det = assembled
        last = _state(len(path), u_free)
        moved = float(np.max(np.linalg.norm(last.displacement_mm, axis=1)))
        path.append(
            PathPoint(
                load_factor=step.load_factor,
                load_displacement_mm=float(f_ref[free] @ u_free) / total_load,
                max_displacement_mm=moved,
                strain_energy_n_mm=energy,
                min_det_f=min_det,
                newton_iterations=step.newton_iters,
            )
        )
        if limit_index is None:
            if step.load_factor < path[-2].load_factor:
                limit_index = len(path) - 2
            else:
                highest = last
        if step.load_factor >= cfg.max_load_factor:
            ended_by = PathEnd.LOAD
        elif moved >= max_travel:
            ended_by = PathEnd.DISPLACEMENT
        return ended_by is not None

    riks = solve_riks_continuation(
        _forces,
        n_free=int(free.size),
        f_ref=f_ref[free],
        config=RiksConfig(
            max_steps=cfg.max_steps,
            tolerance=cfg.tolerance,
            normalize_load_scale=True,
            # A load stated far above the buckling load must not be jumped to at once.
            first_load_factor=cfg.first_load_factor * min(1.0, linear_factor or 1.0),
            desired_iters=5,
            # A step moves the points of the part by a twentieth of its size on average.
            max_arc_length=0.05 * longest_edge * math.sqrt(free.size / 3.0),
        ),
        linear_solver=linear_solver,
        unknowns=DisplacementUnknowns(nodes, free),
        on_step=_on_step,
        keep_displacements=False,
        rounding=partial(
            rounding_of_internal_forces, element_size_mm=typical_element_size(w_vol)
        ),
    )
    report = riks.convergence
    assert report is not None
    if last is None:
        last = PathState(0, np.zeros_like(nodes), np.zeros(len(nodes)))
    if ended_by is None:
        ended_by = PathEnd.STEPS if report.converged else PathEnd.STALLED
    energy_error = _energy_balance_error(path, total_load)
    return PostBuckling3DResult(
        mesh_id=mesh.mesh_id,
        total_load_n=total_load,
        linear_buckling_factor=linear_factor,
        imperfection_mm=amplitude,
        imperfection_shape_mm=shape,
        path=tuple(path),
        limit_index=limit_index,
        limit_load_factor=(
            None if limit_index is None else _peak_between_steps(path, limit_index)
        ),
        ended_by=ended_by,
        end_state=last,
        limit_state=highest if limit_index is not None else None,
        energy_balance_error_rel=energy_error,
        convergence=replace(report, energy_balance_error_rel=energy_error),
        wall_time_s=time.perf_counter() - t0,
    )
