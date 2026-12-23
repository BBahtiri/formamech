"""A part taken through a history of loads: past yield and back, pressed, or struck.

One solver for every material of :mod:`piginot.stateful` and for whatever acts on the
part: loads that keep their direction, pressure that follows the surface, a rigid tool
pressed into it, and, when time matters, the part's own inertia. All of them add to the
same balance of forces, so they can be combined. A steel plate dented by a ball and then
let go is this solver with a plastic material and a tool.

A step that does not converge is taken again in smaller ones. A step that still fails
ends the history at the last state that was solved, and the convergence report says so.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Final, NamedTuple

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]

from piginot.contracts.convergence import (
    ConvergenceRecorder,
    ConvergenceReport,
    StopCause,
)
from piginot.fem.backend_3d import (
    DirichletBC3D,
    TractionBC3D,
    _cauchy_von_mises_3d,
    _project_cell_scalar_to_nodes_3d,
    assemble_surface_tractions_3d,
    face_node_indices_3d,
)
from piginot.fem.follower_3d import (
    FollowerPressureBC3D,
    assemble_follower_pressure_3d,
    follower_facets,
)
from piginot.fem.linear_solvers import (
    DisplacementUnknowns,
    LinearSolverConfig,
    TangentSequence,
    solve_linear_system,
)
from piginot.fem.load_stepping import LoadStepper
from piginot.fem.modal_3d import assemble_3d_mass_matrix
from piginot.fem.part_contact_3d import PartContact3D
from piginot.fem.tangent_assembly_3d import (
    rounding_of_internal_forces,
    typical_element_size,
)
from piginot.fem.tool_contact_3d import ToolContact3D, ToolForces
from piginot.geometry.mesh3d import CanonicalMesh3D
from piginot.stateful.constitutive import ConstitutiveModel
from piginot.stateful.law_assembly_3d import LawAssembly, LawMesh3D, LawOfElements

FloatArray = NDArray[np.float64]

LOAD_HISTORY_3D_SCHEMA: Final = "formamech.load-history-3d-v1"

#: How the state variables of the material laws are called as fields on the part.
_FIELD_OF_STATE: Final[Mapping[str, str]] = {
    "eq_plastic_strain": "nodal_plastic_strain",
    "softening": "nodal_softening",
}


def _peaks(state: Mapping[str, torch.Tensor]) -> dict[str, float]:
    """Largest value of everything that has a field for the viewer."""
    return {
        name.removeprefix("nodal_"): float(torch.max(state[key]))
        for key, name in _FIELD_OF_STATE.items()
        if key in state
    }


@dataclass(frozen=True, slots=True)
class Inertia3D:
    """Mass and damping, for a history in which time matters."""

    density_t_per_mm3: float
    #: Damping forces are this many seconds times the elastic stiffness at rest.
    stiffness_damping_s: float = 0.0

    def __post_init__(self) -> None:
        if not (math.isfinite(self.density_t_per_mm3) and self.density_t_per_mm3 > 0.0):
            raise ValueError("density_t_per_mm3 must be finite and positive")
        if not (
            math.isfinite(self.stiffness_damping_s) and self.stiffness_damping_s >= 0.0
        ):
            raise ValueError("stiffness_damping_s must be finite and not negative")


@dataclass(frozen=True, slots=True)
class LoadHistoryConfig:
    """How closely each step is solved, and when it is given up."""

    #: Residual force over the largest force that has acted so far.
    relative_tolerance: float = 1.0e-6
    max_iterations: int = 25
    #: A failing step is halved this many times before the history ends.
    max_halvings: int = 6
    #: Reading of ``time.perf_counter()`` at which the history ends where it is.
    stop_at: float | None = None

    def __post_init__(self) -> None:
        if not 0.0 < self.relative_tolerance < 1.0:
            raise ValueError("relative_tolerance must be between 0 and 1")
        if self.max_iterations < 1:
            raise ValueError("max_iterations must be at least 1")
        if self.max_halvings < 0:
            raise ValueError("max_halvings must not be negative")


@dataclass(frozen=True, slots=True)
class HistoryPoint:
    """One solved state of the history."""

    time_s: float
    load_factor: float
    tool_travel_mm: float
    #: Travel of the loads along their own direction: the work of a small step is the
    #: total load times the change of this.
    load_displacement_mm: float
    max_displacement_mm: float
    tool_force_n: float
    contact_area_mm2: float
    peak_contact_pressure_mpa: float
    peak_von_mises_mpa: float  # largest at any integration point
    #: Largest value of each remembered quantity, such as the plastic strain.
    peak_state: Mapping[str, float]
    applied_work_n_mm: float
    stored_energy_n_mm: float
    dissipated_energy_n_mm: float
    kinetic_energy_n_mm: float
    min_det_f: float
    newton_iterations: int


@dataclass(frozen=True, slots=True, eq=False)
class PartFields:
    """The part at one point of the history."""

    point_index: int
    displacement_mm: FloatArray  # (N, 3)
    von_mises_mpa: FloatArray  # (N,)
    extra: Mapping[str, FloatArray]  # name to (N,), e.g. ``nodal_plastic_strain``


@dataclass(frozen=True, slots=True, eq=False)
class LoadHistory3DResult:
    """Every solved state of a history, and how the solve went."""

    mesh_id: str
    model_id: str
    total_load_n: float
    points: tuple[HistoryPoint, ...]  # starts with the unloaded part
    energy_balance_error_rel: float
    convergence: ConvergenceReport
    wall_time_s: float

    @property
    def converged(self) -> bool:
        return self.convergence.converged

    def document(self) -> dict[str, Any]:
        pts = self.points
        names = tuple(pts[-1].peak_state)
        history: dict[str, list[float]] = {
            "time_s": [p.time_s for p in pts],
            "load_factor": [p.load_factor for p in pts],
            "load_n": [p.load_factor * self.total_load_n for p in pts],
            "load_displacement_mm": [p.load_displacement_mm for p in pts],
            "max_displacement_mm": [p.max_displacement_mm for p in pts],
            "tool_travel_mm": [p.tool_travel_mm for p in pts],
            "tool_force_n": [p.tool_force_n for p in pts],
            "contact_area_mm2": [p.contact_area_mm2 for p in pts],
            "peak_contact_pressure_mpa": [p.peak_contact_pressure_mpa for p in pts],
            "peak_von_mises_mpa": [p.peak_von_mises_mpa for p in pts],
            "applied_work_n_mm": [p.applied_work_n_mm for p in pts],
            "stored_energy_n_mm": [p.stored_energy_n_mm for p in pts],
            "dissipated_energy_n_mm": [p.dissipated_energy_n_mm for p in pts],
            "kinetic_energy_n_mm": [p.kinetic_energy_n_mm for p in pts],
        }
        for name in names:
            history[f"peak_{name}"] = [p.peak_state.get(name, 0.0) for p in pts]
        return {
            "schema": LOAD_HISTORY_3D_SCHEMA,
            "mesh_id": self.mesh_id,
            "model_id": self.model_id,
            "converged": self.converged,
            "total_load_n": self.total_load_n,
            "history": history,
            "min_det_f": min(p.min_det_f for p in pts),
            "energy_balance_error_rel": self.energy_balance_error_rel,
            "wall_time_s": self.wall_time_s,
            "convergence": self.convergence.document(),
        }


@dataclass(frozen=True, slots=True, eq=False)
class _Solved:
    """Everything the next step starts from."""

    time_s: float
    load_factor: float
    travel_mm: float
    u: FloatArray
    velocity: FloatArray
    acceleration: FloatArray
    assembly: LawAssembly
    #: What acts on the part: loads, supports and tool. Internal, damping and inertia
    #: forces balance it.
    applied_force: FloatArray
    tool: ToolForces | None
    #: Largest force so far, which the tolerance refers to.
    reference_n: float
    damped_n_mm: float


class _Move(NamedTuple):
    """What changed in one step."""

    dt_s: float
    load_factor: float
    travel_mm: float
    u: FloatArray


class _Trial(NamedTuple):
    assembly: LawAssembly
    tool: ToolForces | None
    residual: FloatArray
    potential: float
    velocity: FloatArray
    acceleration: FloatArray
    external: FloatArray


class Snapshot(NamedTuple):
    """A state of the history to go back to, or to look at."""

    state: _Solved
    last_move: _Move | None
    points: int
    step: float
    recorded: int


class _StepFailedError(RuntimeError):
    def __init__(self, cause: StopCause, reason: str) -> None:
        super().__init__(reason)
        self.cause = cause


class _OutOfTimeError(_StepFailedError):
    def __init__(self) -> None:
        super().__init__(StopCause.TIME_LIMIT, "the time for this call ran out")


class LoadHistory3D:
    """Takes a part from state to state with :meth:`advance`."""

    def __init__(
        self,
        mesh: CanonicalMesh3D,
        law: ConstitutiveModel | Sequence[LawOfElements],
        *,
        dirichlet_bcs: Sequence[DirichletBC3D],
        carried_bcs: Sequence[DirichletBC3D] = (),
        traction_bcs: Sequence[TractionBC3D] = (),
        follower_bcs: Sequence[FollowerPressureBC3D] = (),
        tool: ToolContact3D | PartContact3D | None = None,
        inertia: Inertia3D | None = None,
        config: LoadHistoryConfig | None = None,
        linear_solver: LinearSolverConfig | None = None,
        expected_steps: int = 1,
        timed: bool = False,
    ) -> None:
        """A part at rest, before its history.

        ``carried_bcs``: supports that move with the tool, by their values for every mm of
        its travel. So a second part is pressed in, where the tool is one.
        ``expected_steps``: calls of :meth:`advance` to come, for the progress report.
        ``timed``: the times mean something without inertia too, as for a law with rates.
        """
        if not dirichlet_bcs and inertia is None:
            raise ValueError("a part without inertia needs a support")
        self._t0 = time.perf_counter()
        self._cfg = LoadHistoryConfig() if config is None else config
        self._linear = linear_solver
        self._mesh = mesh
        self._body = LawMesh3D(mesh, law)
        self._nodes = np.asarray(mesh.nodes, dtype=np.float64)
        n_dofs = self._nodes.size
        self._n_dofs = n_dofs
        self._element_size = typical_element_size(self._body.w_vol)

        prescribed = np.zeros(n_dofs, dtype=np.float64)
        carried = np.zeros(n_dofs, dtype=np.float64)
        held = np.zeros(n_dofs, dtype=bool)
        for places, bcs in ((prescribed, dirichlet_bcs), (carried, carried_bcs)):
            for bc in bcs:
                nodes = np.asarray(
                    face_node_indices_3d(mesh, bc.face_tags), dtype=np.int64
                )
                for axis, value in zip(bc.components, bc.values_mm, strict=True):
                    dofs = 3 * nodes + "xyz".index(axis)
                    held[dofs] = True
                    places[dofs] = value
        self._held = np.nonzero(held)[0]
        self._prescribed, self._carried = prescribed[self._held], carried[self._held]
        self._free = np.nonzero(~held)[0]
        self._unknowns = DisplacementUnknowns(self._nodes, self._free)
        self._tangents = TangentSequence(self._unknowns)

        self._dead = np.asarray(
            assemble_surface_tractions_3d(mesh, traction_bcs), dtype=np.float64
        ).reshape(n_dofs)
        self._followers = tuple(follower_bcs)
        self._facets = follower_facets(mesh, self._followers)
        # Loads that balance each other still load the part, so each counts by itself.
        self.total_load_n = sum(
            float(
                np.linalg.norm(
                    np.sum(assemble_surface_tractions_3d(mesh, (bc,)), axis=0)
                )
            )
            for bc in traction_bcs
        ) + sum(
            abs(bc.pressure_mpa) * float(np.sum(f.area_weights(self._nodes)))
            for bc, f in zip(self._followers, self._facets, strict=True)
        )
        at_rest = np.zeros(n_dofs, dtype=np.float64)
        self._load_shape = self._dead + self._follower_load(1.0, at_rest)[0]
        self._tool = tool

        self._inertia = inertia
        gradient = np.broadcast_to(np.eye(3), (*self._body.w_vol.shape, 3, 3)).copy()
        rest = self._body.assemble(at_rest, gradient, self._body.initial_state(), 1.0)
        self._mass: csr_matrix | None = None
        self._damping: csr_matrix | None = None
        if inertia is not None:
            self._mass = assemble_3d_mass_matrix(
                mesh, density_t_per_mm3=inertia.density_t_per_mm3
            )
            if inertia.stiffness_damping_s > 0.0 and rest.tangent is not None:
                self._damping = inertia.stiffness_damping_s * rest.tangent
        self._now = _Solved(
            time_s=0.0,
            load_factor=0.0,
            travel_mm=0.0,
            u=at_rest,
            velocity=at_rest,
            acceleration=at_rest,
            assembly=replace(rest, tangent=None, point_tangent=None),
            applied_force=at_rest,
            tool=None,
            reference_n=0.0,
            damped_n_mm=0.0,
        )
        self._trace = ConvergenceRecorder("load-history-3d")
        self._expected = max(expected_steps, 1)
        self._advances = 0
        self._goal = 0.0
        self._reached: Callable[[HistoryPoint], float] | None = None
        self._timed = timed or inertia is not None
        self._step = 1.0
        self.failed = False
        self._rest_energy = rest.free_energy
        self._last_move: _Move | None = None
        self.points: list[HistoryPoint] = [self._point(self._now, None, 0)]

    # -- what the part feels ---------------------------------------------------------

    def _follower_load(
        self, load_factor: float, u: FloatArray
    ) -> tuple[FloatArray, csr_matrix | None]:
        if not self._followers:
            return np.zeros(self._n_dofs, dtype=np.float64), None
        made = assemble_follower_pressure_3d(
            self._mesh,
            tuple(bc.at_factor(load_factor) for bc in self._followers),
            u,
            facets=self._facets,
        )
        return made.external_force, made.load_stiffness

    def _motion(
        self, u: FloatArray, dt: float
    ) -> tuple[FloatArray, FloatArray, float, float]:
        """Velocity and acceleration by the average-acceleration rule, and their slopes."""
        now = self._now
        if self._mass is None:
            return now.velocity, now.acceleration, 0.0, 0.0
        by_u_v, by_u_a = 2.0 / dt, 4.0 / dt**2
        du = u - now.u
        velocity = by_u_v * du - now.velocity
        acceleration = by_u_a * du - 2.0 * by_u_v * now.velocity - now.acceleration
        return velocity, acceleration, by_u_v, by_u_a

    def _evaluate(
        self,
        u: FloatArray,
        dt: float,
        load_factor: float,
        travel: float,
        *,
        tangent: bool,
        after: LawAssembly | None = None,
    ) -> tuple[_Trial, csr_matrix | None]:
        """Residual and potential at ``u``, with the tangent when it is asked for.

        ``after`` is the state that the iteration comes from.

        A pressure that follows the surface has no potential. It counts here as if it had
        always been what it is at ``u``.
        """
        now = self._now
        body = self._body.assemble(
            u,
            now.assembly.gradient,
            now.assembly.state,
            dt,
            tangent=tangent,
            after=after,
        )
        follow, k_follow = self._follower_load(load_factor, u)
        external = load_factor * self._dead + follow
        residual = body.internal_force - external
        k_mat = body.tangent
        potential = body.potential - float(external @ u)
        if k_follow is not None and k_mat is not None:
            k_mat = k_mat + k_follow
        tool: ToolForces | None = None
        if self._tool is not None:
            tool = self._tool.forces(u, travel)
            residual = residual - tool.force
            potential += tool.energy_n_mm
            if k_mat is not None:
                k_mat = k_mat + tool.stiffness
        velocity, acceleration, by_v, by_a = self._motion(u, dt)
        if self._mass is not None:
            inertia = self._mass @ acceleration
            residual = residual + inertia
            potential += 0.5 * float(acceleration @ inertia) / by_a
            if k_mat is not None:
                k_mat = k_mat + by_a * self._mass
            if self._damping is not None:
                drag = self._damping @ velocity
                residual = residual + drag
                potential += 0.5 * float(velocity @ drag) / by_v
                if k_mat is not None:
                    k_mat = k_mat + by_v * self._damping
        trial = _Trial(
            body, tool, residual, potential, velocity, acceleration, external
        )
        return trial, None if k_mat is None else k_mat.tocsr()

    # -- one step --------------------------------------------------------------------

    def _support_places(self, load_factor: float, travel: float) -> FloatArray:
        """Displacements of the supported unknowns."""
        return load_factor * self._prescribed + travel * self._carried

    def _solve_equations(
        self, k_mat: csr_matrix, rhs: FloatArray, rtol: float = 1.0e-4
    ) -> FloatArray:
        """Displacements for ``rhs``, to ``rtol`` where they are found iteratively."""
        matrix = k_mat[self._free][:, self._free]
        symmetric = not self._followers
        if self._linear is None:
            du, report = self._tangents.solve(
                matrix, rhs[self._free], rtol=rtol, is_symmetric=symmetric
            )
        else:
            du, report = solve_linear_system(
                matrix,
                rhs[self._free],
                config=self._linear,
                is_symmetric=symmetric,
                unknowns=self._unknowns,
            )
        if not report.converged or not np.all(np.isfinite(du)):
            raise _StepFailedError(
                StopCause.DIVERGED,
                f"the linear equations were not solved ({report.reason})",
            )
        out = np.zeros(self._n_dofs, dtype=np.float64)
        out[self._free] = du
        return out

    def _carried_on(
        self, dt: float, load_factor: float, travel: float
    ) -> FloatArray | None:
        """The last step's movement once more, when loads and tool move on as before.

        The tangent at rest is the elastic one, also where the material is flowing, and
        would spread over the part what is happening in one place.
        """
        now, last = self._now, self._last_move
        if last is None or self._mass is not None:
            return None
        moves = np.array([load_factor - now.load_factor, travel - now.travel_mm])
        before = np.array([last.load_factor, last.travel_mm])
        size = float(before @ before)
        ratio = float(moves @ before) / size if size > 0.0 else dt / last.dt_s
        if not 0.0 <= ratio <= 3.0 * (1.0 + 1.0e-9) or np.any(
            np.abs(moves - ratio * before) > 1.0e-6 * np.abs(ratio * before)
        ):
            return None
        guess = np.asarray(now.u + ratio * last.u, dtype=np.float64)
        guess[self._held] = self._support_places(load_factor, travel)
        return guess

    def _out_of_balance(
        self, u: FloatArray, dt: float, load_factor: float, travel: float
    ) -> float:
        """Size of the forces that are left over at ``u``. Infinite where it is no state."""
        there, _ = self._evaluate(u, dt, load_factor, travel, tangent=False)
        if not math.isfinite(there.potential):
            return math.inf
        return float(np.linalg.norm(there.residual[self._free]))

    def _predicted(self, dt: float, load_factor: float, travel: float) -> FloatArray:
        """Start of the iteration: supports in their new place, the rest following."""
        now = self._now
        carried = self._carried_on(dt, load_factor, travel)
        left = math.inf
        if carried is not None:
            left = self._out_of_balance(carried, dt, load_factor, travel)
            # Once a tool has left the part, the tool moves on and the part does not.
            if math.isfinite(left) and not (
                isinstance(self._tool, ToolContact3D)
                and self._out_of_balance(now.u, dt, load_factor, travel) < left
            ):
                if not isinstance(self._tool, PartContact3D):
                    return carried
            else:
                left = math.inf
        start = now.u.copy()
        moved = self._support_places(load_factor, travel) - start[self._held]
        if np.any(moved != 0.0):
            trial, k_mat = self._evaluate(start, dt, load_factor, travel, tangent=True)
            assert k_mat is not None
            jump = np.zeros(self._n_dofs, dtype=np.float64)
            jump[self._held] = moved
            follow = self._solve_equations(k_mat, -(trial.residual + k_mat @ jump))
            guess = np.asarray(start + jump + follow, dtype=np.float64)
            if carried is not None and math.isfinite(left):
                # Two parts pressed together: which start is better depends on how fast
                # the contact grows, so both are tried.
                follows = self._out_of_balance(guess, dt, load_factor, travel)
                return carried if left <= follows else guess
            check = self._body.assemble(
                guess, now.assembly.gradient, now.assembly.state, dt, tangent=False
            )
            if check.min_det_f > 1.0e-4:
                return guess
            start[self._held] += moved
        return start

    def _reference(self, trial: _Trial) -> float:
        """Size of the forces in play, which the tolerance refers to."""
        forces = [trial.external, trial.residual[self._held]]
        if trial.tool is not None:
            forces.append(trial.tool.force)
        if self._mass is not None:
            forces.append(self._mass @ trial.acceleration)
        return max(self._now.reference_n, *(float(np.linalg.norm(f)) for f in forces))

    def _iterate(
        self,
        u: FloatArray,
        dt: float,
        load_factor: float,
        travel: float,
    ) -> tuple[FloatArray, _Trial, int]:
        """Newton iterations to equilibrium."""
        free = self._free
        previous = math.inf
        stop_at = self._cfg.stop_at
        trial, k_mat = self._evaluate(
            u, dt, load_factor, travel, tangent=True, after=self._now.assembly
        )
        for iteration in range(self._cfg.max_iterations + 1):
            if stop_at is not None and time.perf_counter() > stop_at:
                raise _OutOfTimeError
            assert k_mat is not None
            if not math.isfinite(trial.potential):
                raise _StepFailedError(
                    StopCause.DIVERGED, "an element is turned inside out"
                )
            norm = float(np.linalg.norm(trial.residual[free]))
            tolerance = self._cfg.relative_tolerance * self._reference(trial)
            if norm > max(tolerance, 0.5 * previous) or tolerance == 0.0:
                # No longer improving: solved if only rounding is left.
                tolerance = max(
                    tolerance,
                    rounding_of_internal_forces(k_mat[free], u, self._element_size),
                )
            # Newton corrects what an iterative solve of its equations leaves over. As
            # long as it gains little from step to step, a rough one does as well.
            gain = norm / previous
            previous = norm
            rough = min(
                max(gain * gain, 1.0e-5, 0.1 * tolerance / max(norm, 1.0e-300)), 1.0e-2
            )
            self._trace.residual(norm, tolerance)
            if norm <= tolerance:
                if not trial.assembly.admissible:
                    raise _StepFailedError(
                        StopCause.DIVERGED,
                        "the material update is not admissible: "
                        + ", ".join(trial.assembly.broken_rules),
                    )
                return u, trial, iteration
            if iteration == self._cfg.max_iterations:
                break
            du = self._solve_equations(k_mat, -trial.residual, rough)
            # A first full step may raise the energy where a thin part turns, and still
            # be the right one. Later ones have to bring it down, and so has every one
            # where a contact can catch on the wrong place.
            floor = trial.potential + 1.0e-9 * max(abs(trial.potential), 1.0e-6)
            downhill = float(trial.residual @ du)
            alpha = 1.0
            for _ in range(10):
                candidate = u + alpha * du
                # The first try is nearly always the one, and the next iteration needs
                # its tangent.
                there, k_mat = self._evaluate(
                    candidate,
                    dt,
                    load_factor,
                    travel,
                    tangent=True,
                    after=trial.assembly,
                )
                # With the loads as they were at the start of the search, which gives the
                # energy the right slope there.
                more_load = there.external - trial.external
                energy = there.potential + float(more_load @ candidate)
                if math.isfinite(energy) and (
                    (iteration == 0 and self._tool is None)
                    or alpha <= 0.125
                    or energy <= floor
                ):
                    break
                # The lowest energy lies about where a straight line between the slopes
                # here and at the start is zero.
                uphill = float((there.residual + more_load) @ du)
                shorter = downhill / (downhill - uphill) if uphill > 0.0 else 0.5
                alpha *= min(max(shorter, 0.1), 0.5) if math.isfinite(energy) else 0.5
            else:
                raise _StepFailedError(
                    StopCause.DIVERGED, "no step keeps every element right side out"
                )
            u, trial = candidate, there
            self._trace.change(alpha * float(np.linalg.norm(du)))
        raise _StepFailedError(
            StopCause.MAX_ITER,
            f"no equilibrium after {self._cfg.max_iterations} iterations",
        )

    def _solve(
        self, time_s: float, load_factor: float, travel: float
    ) -> tuple[_Solved, int]:
        """The equilibrium at the end of one step from the present state."""
        now = self._now
        dt = time_s - now.time_s
        u = self._predicted(dt, load_factor, travel)
        u, trial, iterations = self._iterate(u, dt, load_factor, travel)
        balance = trial.assembly.internal_force
        damped = now.damped_n_mm
        if self._mass is not None:
            balance = balance + self._mass @ trial.acceleration
            if self._damping is not None:
                drag = self._damping @ trial.velocity
                balance = balance + drag
                damped += 0.5 * float(
                    (drag + self._damping @ now.velocity) @ (u - now.u)
                )
        return (
            _Solved(
                time_s=time_s,
                load_factor=load_factor,
                travel_mm=travel,
                u=u,
                velocity=trial.velocity,
                acceleration=trial.acceleration,
                # The next step starts from another tangent, and these are large.
                assembly=replace(trial.assembly, tangent=None, point_tangent=None),
                applied_force=balance,
                tool=trial.tool,
                reference_n=self._reference(trial),
                damped_n_mm=damped,
            ),
            iterations,
        )

    # -- the history -----------------------------------------------------------------

    @property
    def mesh(self) -> CanonicalMesh3D:
        return self._mesh

    @property
    def tool(self) -> ToolContact3D | PartContact3D | None:
        return self._tool

    @property
    def tool_force_n(self) -> float:
        return self.points[-1].tool_force_n

    def peak_von_mises_mpa(self, elements: slice) -> float:
        """Largest stress now in some of the elements."""
        now = self._now.assembly
        return float(
            np.max(_cauchy_von_mises_3d(now.piola[elements], now.gradient[elements]))
        )

    def peak_state(self, elements: slice) -> dict[str, float]:
        """Largest value now of what the material of some elements remembers."""
        return _peaks({k: v[elements] for k, v in self._now.assembly.state.items()})

    @property
    def elements_across_contact(self) -> float:
        """Width of the present contact, at its narrowest, in elements."""
        if self._tool is None or self._now.tool is None:
            return 0.0
        return self._tool.elements_across(self._now.tool)

    def advance(
        self, time_s: float, load_factor: float = 0.0, tool_travel_mm: float = 0.0
    ) -> bool:
        """Go to this time, load and tool position; ``False`` when it can not be reached.

        Loads and tool move evenly on the way. Where a step fails it is halved, so the
        history can hold more points than there were calls.
        """
        if self.failed:
            return False
        start = self._now
        if not time_s > start.time_s:
            raise ValueError("time must move on from step to step")
        self._advances += 1
        stepper = LoadStepper(
            1, max_halvings=self._cfg.max_halvings, first_step=self._step
        )
        while not stepper.done:
            part = stepper.next_factor()
            self._trace.start(self._share(part))
            while True:
                try:
                    solved, iterations = self._solve(
                        start.time_s + part * (time_s - start.time_s),
                        start.load_factor + part * (load_factor - start.load_factor),
                        start.travel_mm + part * (tool_travel_mm - start.travel_mm),
                    )
                except _StepFailedError as exc:
                    # A smaller step would not be any faster.
                    if isinstance(exc, _OutOfTimeError) or not stepper.halve():
                        self._trace.stop(exc.cause, self._where(part, load_factor, exc))
                        self.failed = True
                        return False
                    part = stepper.next_factor()
                    self._trace.cutback(self._share(part))
                else:
                    break
            stepper.accept(part)
            self.points.append(self._point(solved, self._now, iterations))
            self._trace.accept(
                None if self._reached is None else self._reached(self.points[-1])
            )
            before, self._now = self._now, solved
            self._last_move = _Move(
                solved.time_s - before.time_s,
                solved.load_factor - before.load_factor,
                solved.travel_mm - before.travel_mm,
                solved.u - before.u,
            )
            self._step = stepper.step
        return True

    def _share(self, part: float) -> float:
        """How much of the history is done after ``part`` of the present step."""
        if self._reached is not None:
            return self._goal
        return min((self._advances - 1 + part) / self._expected, 1.0)

    def count_by(
        self, steps_done: float, reached: Callable[[HistoryPoint], float] | None
    ) -> None:
        """How far the history is, where that is not how often it was moved on.

        With ``reached``, the next steps go towards ``steps_done`` of the expected steps,
        and ``reached`` tells how many of them a point has behind it. Without, steps count
        by themselves again, from ``steps_done`` on.
        """
        self._goal = min(steps_done / self._expected, 1.0)
        self._advances = round(steps_done)
        self._reached = (
            None
            if reached is None
            else lambda point: min(reached(point) / self._expected, 1.0)
        )

    def _where(self, part: float, load_factor: float, exc: Exception) -> str:
        now = self._now
        places = []
        if self._timed:
            places.append(f"after {now.time_s:.4g} s")
        if self.total_load_n > 0.0:
            places.append(f"at {now.load_factor:.4g} times the load")
        if self._tool is not None:
            places.append(
                f"at {now.travel_mm:.4g} mm of tool travel, where the tool presses with "
                f"{self.tool_force_n:.4g} N"
            )
        return " ".join((str(exc), ", ".join(places)))

    def snapshot(self) -> Snapshot:
        """The present state, for :meth:`go_back`."""
        return Snapshot(
            self._now,
            self._last_move,
            len(self.points),
            self._step,
            self._trace.mark(),
        )

    def go_back(self, snapshot: Snapshot) -> None:
        """Forget what happened since ``snapshot`` was taken."""
        self._now, self._step = snapshot.state, snapshot.step
        self._last_move = snapshot.last_move
        del self.points[snapshot.points :]
        self._trace.rewind(snapshot.recorded)

    def end_here(self) -> None:
        """The history is complete, though fewer steps were made than expected."""
        self._trace.complete()

    def _point(
        self, solved: _Solved, before: _Solved | None, iterations: int
    ) -> HistoryPoint:
        body = solved.assembly
        last = self.points[-1] if before is not None else None
        work = 0.0 if last is None else last.applied_work_n_mm
        lost = 0.0 if last is None else last.dissipated_energy_n_mm
        if before is not None:
            work += 0.5 * float(
                (solved.applied_force + before.applied_force) @ (solved.u - before.u)
            )
            lost += body.dissipation + solved.damped_n_mm - before.damped_n_mm
        kinetic = (
            0.0
            if self._mass is None
            else 0.5 * float(solved.velocity @ (self._mass @ solved.velocity))
        )
        tool = solved.tool
        area = pressure = force = 0.0
        if tool is not None and self._tool is not None:
            area = self._tool.touching_area_mm2(tool)
            pressure = float(np.max(self._tool.nodal_pressure_mpa(tool)))
            force = tool.press_force_n
        von_mises = _cauchy_von_mises_3d(body.piola, body.gradient)
        return HistoryPoint(
            time_s=solved.time_s,
            load_factor=solved.load_factor,
            tool_travel_mm=solved.travel_mm,
            load_displacement_mm=(
                float(self._load_shape @ solved.u) / self.total_load_n
                if self.total_load_n > 0.0
                else 0.0
            ),
            max_displacement_mm=float(
                np.max(np.linalg.norm(solved.u.reshape(-1, 3), axis=1))
            ),
            tool_force_n=force,
            contact_area_mm2=area,
            peak_contact_pressure_mpa=pressure,
            peak_von_mises_mpa=float(np.max(von_mises)),
            peak_state=_peaks(body.state),
            applied_work_n_mm=work,
            stored_energy_n_mm=body.free_energy - self._rest_energy,
            dissipated_energy_n_mm=lost,
            kinetic_energy_n_mm=kinetic,
            min_det_f=body.min_det_f,
            newton_iterations=iterations,
        )

    def fields(self, at: Snapshot | None = None) -> PartFields:
        """The part as it is now, or as it was when the snapshot ``at`` was taken."""
        now = self._now if at is None else at.state
        body = self._body

        def to_nodes(values: FloatArray) -> FloatArray:
            per_cell = np.sum(values * body.w_vol, axis=1) / body.cell_volumes
            return _project_cell_scalar_to_nodes_3d(
                self._mesh, per_cell, body.cell_volumes
            )

        extra = {
            name: to_nodes(np.asarray(now.assembly.state[key].numpy()))
            for key, name in _FIELD_OF_STATE.items()
            if key in now.assembly.state
        }
        if self._tool is not None:
            extra["nodal_contact_pressure_mpa"] = (
                np.zeros(len(self._nodes), dtype=np.float64)
                if now.tool is None
                else self._tool.nodal_pressure_mpa(now.tool)
            )
        if self._mass is not None:
            extra["nodal_speed_mm_per_s"] = np.asarray(
                np.linalg.norm(now.velocity.reshape(-1, 3), axis=1), dtype=np.float64
            )
        return PartFields(
            point_index=(len(self.points) if at is None else at.points) - 1,
            displacement_mm=now.u.reshape(-1, 3).copy(),
            von_mises_mpa=to_nodes(
                _cauchy_von_mises_3d(now.assembly.piola, now.assembly.gradient)
            ),
            extra=extra,
        )

    def _energy_balance_error(self) -> float:
        """Work put in, against what is stored, lost and moving."""
        work = np.asarray([p.applied_work_n_mm for p in self.points])
        held = np.asarray(
            [
                p.stored_energy_n_mm + p.dissipated_energy_n_mm + p.kinetic_energy_n_mm
                for p in self.points
            ]
        )
        scale = max(float(np.max(np.abs(work))), float(np.max(np.abs(held))))
        return float(np.max(np.abs(work - held))) / scale if scale > 0.0 else 0.0

    def result(self) -> LoadHistory3DResult:
        """What has been solved so far."""
        error = self._energy_balance_error()
        return LoadHistory3DResult(
            mesh_id=self._mesh.mesh_id,
            model_id=self._body.model_id,
            total_load_n=self.total_load_n,
            points=tuple(self.points),
            energy_balance_error_rel=error,
            convergence=self._trace.report(
                returns_last_solved_state=True, energy_balance_error_rel=error
            ),
            wall_time_s=time.perf_counter() - self._t0,
        )


__all__ = (
    "LOAD_HISTORY_3D_SCHEMA",
    "HistoryPoint",
    "Inertia3D",
    "LoadHistory3D",
    "LoadHistory3DResult",
    "LoadHistoryConfig",
    "PartFields",
    "Snapshot",
)
