"""Incremental 3D stateful FEM trajectory solver & GuardedStatefulStepper3D (V3-4B).

Drives any :class:`~piginot.stateful.constitutive.ConstitutiveModel` (3D J2
isotropic/combined/finite-strain plasticity, 3D Generalized Maxwell
viscoelasticity) on ``CanonicalMesh3D`` ``TET4``/``TET10`` meshes using Phase 1
iterative linear solvers, BLAKE2b quadrature-state hashing, and residual-
triggered 3D FEM fallback for ``Surface3DEnergyOperator``.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.sparse import coo_matrix  # type: ignore[import-untyped]

from piginot.contracts.convergence import (
    ConvergenceRecorder,
    ConvergenceReport,
    StopCause,
)
from piginot.fem.backend_3d import (
    DirichletBC3D,
    TorchFemBackend3D,
    TractionBC3D,
    assemble_surface_tractions_3d,
    face_node_indices_3d,
)
from piginot.fem.linear_solvers import (
    DisplacementUnknowns,
    LinearSolverConfig,
    solve_linear_system,
)
from piginot.geometry.mesh3d import CanonicalMesh3D
from piginot.stateful.constitutive import ConstitutiveModel
from piginot.stateful.energy_audit import (
    EnergyAuditConfig,
    EnergyLedger,
    EnergyLedgerBuilder,
)

FloatArray = NDArray[np.float64]
STATEFUL_3D_TRAJECTORY_SCHEMA: Final = "formamech.stateful-3d-trajectory-v1"


@dataclass(frozen=True, slots=True)
class LoadStep3D:
    """One incremental load step in a 3D stateful trajectory."""

    step_index: int
    time_s: float
    dt_s: float
    dirichlet_bcs: tuple[DirichletBC3D, ...]
    traction_bcs: tuple[TractionBC3D, ...] = ()
    temperature_k: float | None = None


@dataclass(frozen=True, slots=True)
class StatefulStep3DRecord:
    """Auditable per-step record for a 3D stateful FEM or guarded surrogate rollout."""

    step_index: int
    time_s: float
    used_fem_fallback: bool
    converged: bool
    residual_norm: float
    newton_iterations: int
    dissipation_total: float
    min_det_f: float
    max_displacement_mm: float
    state_blake2b: str
    nodal_displacement: FloatArray


@dataclass(frozen=True, slots=True)
class StepEnergySnapshot:
    """What a converged step did, handed to a ``step_observer`` (a co-simulation hook).

    Energies are in mJ (``N*mm``) and densities in mJ/mm^3 (``MPa``); ``dissipation_q``
    is the step's dissipation per unit reference volume at every quadrature point, so
    ``sum(weights_q * dissipation_q) == dissipation_total``.
    """

    step_index: int
    time_s: float
    dt_s: float
    converged: bool
    free_energy_total: float
    dissipation_total: float
    external_work: float
    dissipation_q: FloatArray  # (E, Q)
    weights_q: FloatArray  # (E, Q) reference volume of each quadrature point
    temperature_q: FloatArray | None  # (E, Q) temperature the law saw, if any
    nodal_displacement: FloatArray  # (N, 3)
    internal_force: (
        FloatArray  # (3 N,) applied load plus reactions at the converged state
    )


@dataclass(frozen=True, slots=True)
class Stateful3DTrajectory:
    """Immutable trajectory result with per-step BLAKE2b state digests.

    A step that does not converge ends the trajectory: it is the last record, marked as
    not converged, and ``final_state`` is the material state of the step before it.
    """

    mesh_id: str
    model_id: str
    steps: tuple[StatefulStep3DRecord, ...]
    final_state: Mapping[str, torch.Tensor]
    wall_time_s: float
    # Present only when the run asked for it (``record_energy`` or a step observer), so
    # the document of an ordinary run is exactly what it was.
    energy_ledger: EnergyLedger | None = None
    convergence: ConvergenceReport | None = None

    @property
    def converged(self) -> bool:
        return all(s.converged for s in self.steps)

    @property
    def solved_steps(self) -> tuple[StatefulStep3DRecord, ...]:
        return tuple(s for s in self.steps if s.converged)

    def document(self) -> dict[str, Any]:
        doc = self._base_document()
        if self.energy_ledger is not None:
            doc["energy_audit"] = self.energy_ledger.document()
        if self.convergence is not None:
            doc["convergence"] = self.convergence.document()
        return doc

    def _base_document(self) -> dict[str, Any]:
        return {
            "schema": STATEFUL_3D_TRAJECTORY_SCHEMA,
            "mesh_id": self.mesh_id,
            "model_id": self.model_id,
            "step_count": len(self.steps),
            "fallback_steps": sum(1 for s in self.steps if s.used_fem_fallback),
            "wall_time_s": float(self.wall_time_s),
            "steps": [
                {
                    "step_index": s.step_index,
                    "time_s": float(s.time_s),
                    "used_fem_fallback": s.used_fem_fallback,
                    "converged": s.converged,
                    "residual_norm": float(s.residual_norm),
                    "newton_iterations": s.newton_iterations,
                    "dissipation_total": float(s.dissipation_total),
                    "min_det_f": float(s.min_det_f),
                    "max_displacement_mm": float(s.max_displacement_mm),
                    "state_blake2b": s.state_blake2b,
                }
                for s in self.steps
            ],
        }


def _hash_state_dict(state: Mapping[str, torch.Tensor]) -> str:
    h = hashlib.blake2b(digest_size=32)
    for k in sorted(state.keys()):
        h.update(k.encode())
        h.update(b"\x00")
        h.update(state[k].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def solve_incremental_fem_3d_trajectory(
    mesh: CanonicalMesh3D,
    model: ConstitutiveModel,
    load_steps: Sequence[LoadStep3D],
    *,
    solver_tolerance: float = 1.0e-7,
    max_newton_iterations: int = 25,
    linear_solver: LinearSolverConfig | None = None,
    surrogate_predictor: Callable[[LoadStep3D, FloatArray], FloatArray] | None = None,
    guard_residual_threshold: float | None = None,
    temperature_provider: Callable[[LoadStep3D], float | FloatArray | None]
    | None = None,
    step_observer: Callable[[StepEnergySnapshot], None] | None = None,
    record_energy: bool = False,
    energy_config: EnergyAuditConfig | None = None,
    energy_steps_per_cycle: int | None = None,
) -> Stateful3DTrajectory:
    """Run incremental 3D ``TET4``/``TET10`` FEM (or guarded surrogate + FEM fallback) rollout.

    ``temperature_provider`` is called before each step and returns the temperature the
    law sees: a number, an ``(E, Q)`` array of quadrature-point values, or ``None``;
    without it the step's own ``temperature_k`` is used. ``step_observer`` is called
    after each converged step with a :class:`StepEnergySnapshot`; it is how a thermal solve takes
    the step's dissipation as a heat source and updates the temperature for the next
    step. Either hook, or ``record_energy=True``, adds an energy ledger to the result
    (see :mod:`piginot.stateful.energy_audit`); without them the run is unchanged.

    The run ends at the first step that does not converge: a path-dependent material can
    not go on from a state that was never in equilibrium.
    """
    t0 = time.perf_counter()
    n_nodes = len(mesh.nodes)
    n_dofs = 3 * n_nodes
    helper = TorchFemBackend3D()
    cells, d_phys, w_vol, _, rows, cols = helper._precompute_geometry(mesh)
    n_elem, n_loc = cells.shape
    n_q = d_phys.shape[1]
    n_edof = 3 * n_loc
    lin_cfg = LinearSolverConfig() if linear_solver is None else linear_solver
    comp_idx = {"x": 0, "y": 1, "z": 2}

    state_curr = model.initial_state((n_elem, n_q), dtype=torch.float64)
    u_prev: FloatArray = np.zeros(n_dofs, dtype=np.float64)
    f_old = torch.eye(3, dtype=torch.float64).expand((n_elem, n_q, 3, 3)).clone()
    records: list[StatefulStep3DRecord] = []

    last_update: list[Any] = []
    want_energy = record_energy or step_observer is not None
    builder = EnergyLedgerBuilder(config=energy_config)
    f_int_prev: FloatArray = np.zeros(n_dofs, dtype=np.float64)
    boundary_returned = True

    def _eval_step_state(
        u_vec: FloatArray,
        dt: float,
        temp_k: float | FloatArray | None,
    ) -> tuple[FloatArray, Any, Mapping[str, torch.Tensor], float, float, bool]:
        u_e = u_vec.reshape(n_nodes, 3)[cells]
        f_np = (
            np.einsum("eni,eqnj->eqij", u_e, d_phys)
            + np.eye(3, dtype=np.float64)[None, None, :, :]
        )
        f_t = torch.from_numpy(np.ascontiguousarray(f_np))
        temp_t: torch.Tensor | None
        if temp_k is None:
            temp_t = None
        elif isinstance(temp_k, (int, float)):
            temp_t = torch.full((n_elem, n_q), float(temp_k), dtype=torch.float64)
        else:
            temp_t = torch.from_numpy(
                np.array(np.broadcast_to(temp_k, (n_elem, n_q)), dtype=np.float64)
            )
        upd = model.update(f_old, f_t, state_curr, dt, temperature=temp_t)
        last_update[:] = [upd]
        p_np = upd.stress.detach().numpy()
        c_np = upd.algorithmic_tangent.detach().numpy()
        f_elem = np.einsum("eq,eqij,eqnj->eni", w_vol, p_np, d_phys)
        f_int = np.zeros((n_nodes, 3), dtype=np.float64)
        np.add.at(f_int, cells, f_elem)
        tmp = np.einsum("eq,eqijkl,eqnj->eqnikl", w_vol, c_np, d_phys)
        k_elem = np.einsum("eqnikl,eqml->enimk", tmp, d_phys)
        k_mat = coo_matrix(
            (k_elem.reshape(n_elem, n_edof, n_edof).reshape(-1), (rows, cols)),
            shape=(n_dofs, n_dofs),
        ).tocsr()
        diss_tot = float(np.sum(upd.dissipation.detach().numpy() * w_vol))
        min_det = float(upd.det_f.detach().min().item())
        return (
            f_int.reshape(-1),
            k_mat,
            upd.state_new,
            diss_tot,
            min_det,
            upd.admissible,
        )

    def _virgin_free_energy(dt: float, temp_k: float | FloatArray | None) -> float:
        eye_q = torch.eye(3, dtype=torch.float64).expand((n_elem, n_q, 3, 3)).clone()
        temp0: torch.Tensor | None = None
        if temp_k is not None:
            temp0 = torch.from_numpy(
                np.array(np.broadcast_to(temp_k, (n_elem, n_q)), dtype=np.float64)
            )
        upd0 = model.update(eye_q, eye_q, state_curr, dt, temperature=temp0)
        return float(np.sum(upd0.free_energy.detach().numpy() * w_vol))

    def _observe_step(
        step: LoadStep3D,
        u_sol: FloatArray,
        step_temp: float | FloatArray | None,
        converged: bool,
    ) -> None:
        """Re-evaluate the converged state once and record its energy bookkeeping."""
        nonlocal f_int_prev
        f_end, _, _, diss_end, _, _ = _eval_step_state(u_sol, step.dt_s, step_temp)
        upd = last_update[0]
        psi_total = float(np.sum(upd.free_energy.detach().numpy() * w_vol))
        du = u_sol - u_prev
        work_trap = 0.5 * float(np.dot(f_int_prev + f_end, du))
        work_end = float(np.dot(f_end, du))
        levels = upd.dissipation_by_level
        level_totals = (
            None
            if levels is None
            else [
                float(v)
                for v in np.einsum(
                    "eq,eql->l", w_vol, levels.detach().numpy().reshape(n_elem, n_q, -1)
                )
            ]
        )
        builder.add_step(
            step_index=step.step_index,
            time_s=step.time_s,
            external_work=work_trap,
            free_energy=psi_total,
            dissipation=diss_end,
            external_work_end_point=work_end,
            level_dissipation=level_totals,
        )
        f_int_prev = f_end
        if step_observer is not None:
            temp_q = (
                None
                if step_temp is None
                else np.array(
                    np.broadcast_to(step_temp, (n_elem, n_q)), dtype=np.float64
                )
            )
            step_observer(
                StepEnergySnapshot(
                    step_index=step.step_index,
                    time_s=step.time_s,
                    dt_s=step.dt_s,
                    converged=converged,
                    free_energy_total=psi_total,
                    dissipation_total=diss_end,
                    external_work=work_trap,
                    dissipation_q=np.array(
                        upd.dissipation.detach().numpy(), dtype=np.float64
                    ),
                    weights_q=w_vol,
                    temperature_q=temp_q,
                    nodal_displacement=u_sol.reshape(n_nodes, 3).copy(),
                    internal_force=np.array(f_end, dtype=np.float64),
                )
            )

    if want_energy and load_steps:
        first_temp = (
            temperature_provider(load_steps[0])
            if temperature_provider is not None
            else load_steps[0].temperature_k
        )
        builder = EnergyLedgerBuilder(
            initial_free_energy=_virgin_free_energy(load_steps[0].dt_s, first_temp),
            config=energy_config,
        )

    trace = ConvergenceRecorder("stateful-3d")
    for position, step in enumerate(load_steps, start=1):
        trace.start(position / len(load_steps))
        step_temp: float | FloatArray | None = (
            temperature_provider(step)
            if temperature_provider is not None
            else step.temperature_k
        )
        f_ext = assemble_surface_tractions_3d(mesh, step.traction_bcs).reshape(-1)
        target_d: dict[int, float] = {}
        for bc in step.dirichlet_bcs:
            nids = face_node_indices_3d(mesh, bc.face_tags)
            for comp, val in zip(bc.components, bc.values_mm, strict=True):
                c = comp_idx[comp]
                for nid in nids:
                    target_d[3 * nid + c] = float(val)
        constrained = np.zeros(n_dofs, dtype=bool)
        for dof in target_d:
            constrained[dof] = True
        free_dofs = np.nonzero(~constrained)[0]
        unknowns = DisplacementUnknowns(
            np.asarray(mesh.nodes, dtype=np.float64), free_dofs
        )
        boundary_returned = bool(
            all(abs(v) <= 1.0e-12 for v in target_d.values())
            and not np.any(f_ext != 0.0)
        )

        # Guarded surrogate path: accept iff admissible & equilibrium residual <= guard_threshold
        used_fallback = True
        u_sol: FloatArray = u_prev.copy()
        for dof, val in target_d.items():
            u_sol[dof] = val

        if surrogate_predictor is not None and guard_residual_threshold is not None:
            u_cand = np.asarray(
                surrogate_predictor(step, u_prev.reshape(n_nodes, 3)), dtype=np.float64
            ).reshape(n_dofs)
            for dof, val in target_d.items():
                u_cand[dof] = val
            f_int_s, _, st_s, diss_s, det_s, adm_s = _eval_step_state(
                u_cand, step.dt_s, step_temp
            )
            res_s = float(np.linalg.norm((f_int_s - f_ext)[free_dofs]))
            if adm_s and res_s <= guard_residual_threshold:
                used_fallback = False
                trace.residual(res_s, guard_residual_threshold)
                trace.accept()
                u_sol = u_cand
                if want_energy:
                    _observe_step(step, u_sol, step_temp, True)
                state_curr = {k: v.detach().clone() for k, v in st_s.items()}
                u_e_new = u_sol.reshape(n_nodes, 3)[cells]
                f_old = torch.from_numpy(
                    np.ascontiguousarray(
                        np.einsum("eni,eqnj->eqij", u_e_new, d_phys)
                        + np.eye(3, dtype=np.float64)[None, None, :, :]
                    )
                )
                u_prev = u_sol.copy()
                records.append(
                    StatefulStep3DRecord(
                        step_index=step.step_index,
                        time_s=step.time_s,
                        used_fem_fallback=False,
                        converged=True,
                        residual_norm=res_s,
                        newton_iterations=0,
                        dissipation_total=diss_s,
                        min_det_f=det_s,
                        max_displacement_mm=float(
                            np.max(np.linalg.norm(u_sol.reshape(n_nodes, 3), axis=1))
                        ),
                        state_blake2b=_hash_state_dict(state_curr),
                        nodal_displacement=u_sol.reshape(n_nodes, 3).copy(),
                    )
                )
                continue

        # Authoritative incremental 3D Newton FEM solve with linearized tangent
        # predictor for incremental Dirichlet/traction loads and Armijo-style
        # residual-decreasing backtracking line search.
        constrained_dofs = np.nonzero(constrained)[0]
        du_dirichlet = u_sol[constrained_dofs] - u_prev[constrained_dofs]
        if len(free_dofs) > 0 and (
            np.any(du_dirichlet != 0.0) or np.any(f_ext[free_dofs] != 0.0)
        ):
            f_pred, k_pred, _, _, _, _ = _eval_step_state(u_prev, step.dt_s, step_temp)
            rhs_pred = (
                f_ext[free_dofs]
                - f_pred[free_dofs]
                - k_pred[free_dofs][:, constrained_dofs] @ du_dirichlet
            )
            du_pred, pred_rep = solve_linear_system(
                k_pred[free_dofs][:, free_dofs],
                rhs_pred,
                config=lin_cfg,
                is_symmetric=None,
                unknowns=unknowns,
            )
            if pred_rep.converged and np.all(np.isfinite(du_pred)):
                for alpha_p in (1.0, 0.5, 0.25):
                    u_try = u_sol.copy()
                    u_try[free_dofs] = u_prev[free_dofs] + alpha_p * du_pred
                    u_e_try = u_try.reshape(n_nodes, 3)[cells]
                    f_try = (
                        np.einsum("eni,eqnj->eqij", u_e_try, d_phys)
                        + np.eye(3, dtype=np.float64)[None, None, :, :]
                    )
                    if float(np.min(np.linalg.det(f_try))) > 1.0e-4:
                        u_sol = u_try
                        break

        converged = False
        # Set where the loop gives up; still None when the iterations ran out.
        failure: str | None = None
        n_iters = 0
        f_int, k_mat, last_state, last_diss, last_det, admissible = _eval_step_state(
            u_sol, step.dt_s, step_temp
        )
        res_free = (f_int - f_ext)[free_dofs]
        last_res = float(np.linalg.norm(res_free))
        trace.residual(last_res, solver_tolerance)
        if last_res <= solver_tolerance:
            converged = True
        else:
            for it in range(1, max_newton_iterations + 1):
                n_iters = it
                du_free, lin_rep = solve_linear_system(
                    k_mat[free_dofs][:, free_dofs],
                    -res_free,
                    config=lin_cfg,
                    is_symmetric=None,
                    unknowns=unknowns,
                )
                if not lin_rep.converged or not np.all(np.isfinite(du_free)):
                    failure = f"linear solve failed ({lin_rep.reason})"
                    break
                accepted = False
                best_cand: (
                    tuple[
                        FloatArray,
                        FloatArray,
                        Any,
                        Mapping[str, torch.Tensor],
                        float,
                        float,
                        float,
                        bool,
                    ]
                    | None
                ) = None
                for alpha in (1.0, 0.5, 0.25, 0.125, 0.0625):
                    u_ls = u_sol.copy()
                    u_ls[free_dofs] += alpha * du_free
                    f_c, k_c, st_c, diss_c, det_c, adm_c = _eval_step_state(
                        u_ls, step.dt_s, step_temp
                    )
                    res_c_vec = (f_c - f_ext)[free_dofs]
                    res_c = float(np.linalg.norm(res_c_vec))
                    if det_c > 1.0e-5 and np.isfinite(res_c):
                        if best_cand is None or res_c < best_cand[6]:
                            best_cand = (
                                u_ls,
                                res_c_vec,
                                k_c,
                                st_c,
                                diss_c,
                                det_c,
                                res_c,
                                adm_c,
                            )
                        if (
                            res_c < (1.0 - 1.0e-4 * alpha) * last_res
                            or res_c <= solver_tolerance
                        ):
                            accepted = True
                            u_sol = u_ls
                            res_free = res_c_vec
                            k_mat = k_c
                            last_state = st_c
                            last_diss = diss_c
                            last_det = det_c
                            last_res = res_c
                            admissible = adm_c
                            break
                if not accepted:
                    if best_cand is None:
                        failure = "line search found no step with det(F) > 0"
                        break
                    (
                        u_sol,
                        res_free,
                        k_mat,
                        last_state,
                        last_diss,
                        last_det,
                        last_res,
                        admissible,
                    ) = best_cand
                trace.residual(last_res, solver_tolerance)
                trace.change(float(np.linalg.norm(du_free)))
                if last_res <= solver_tolerance:
                    converged = True
                    break

        if converged and not admissible:
            broken = sorted(k for k, ok in last_update[0].guards.items() if not ok)
            converged = False
            failure = "the material update is not admissible: " + ", ".join(broken)
        if not converged:
            trace.stop(
                StopCause.MAX_ITER if failure is None else StopCause.DIVERGED,
                f"step {step.step_index} did not converge (res={last_res:.3e})"
                + ("" if failure is None else f": {failure}"),
            )
            boundary_returned = False
            records.append(
                StatefulStep3DRecord(
                    step_index=step.step_index,
                    time_s=step.time_s,
                    used_fem_fallback=used_fallback,
                    converged=False,
                    residual_norm=last_res,
                    newton_iterations=n_iters,
                    dissipation_total=last_diss,
                    min_det_f=last_det,
                    max_displacement_mm=float(
                        np.max(np.linalg.norm(u_sol.reshape(n_nodes, 3), axis=1))
                    ),
                    state_blake2b=_hash_state_dict(state_curr),
                    nodal_displacement=u_sol.reshape(n_nodes, 3).copy(),
                )
            )
            break
        trace.accept()

        if want_energy:
            _observe_step(step, u_sol, step_temp, converged)
        state_curr = {k: v.detach().clone() for k, v in last_state.items()}
        u_e_new = u_sol.reshape(n_nodes, 3)[cells]
        f_old = torch.from_numpy(
            np.ascontiguousarray(
                np.einsum("eni,eqnj->eqij", u_e_new, d_phys)
                + np.eye(3, dtype=np.float64)[None, None, :, :]
            )
        )
        u_prev = u_sol.copy()
        records.append(
            StatefulStep3DRecord(
                step_index=step.step_index,
                time_s=step.time_s,
                used_fem_fallback=used_fallback,
                converged=converged,
                residual_norm=last_res,
                newton_iterations=n_iters,
                dissipation_total=last_diss,
                min_det_f=last_det,
                max_displacement_mm=float(
                    np.max(np.linalg.norm(u_sol.reshape(n_nodes, 3), axis=1))
                ),
                state_blake2b=_hash_state_dict(state_curr),
                nodal_displacement=u_sol.reshape(n_nodes, 3).copy(),
            )
        )

    return Stateful3DTrajectory(
        mesh_id=mesh.mesh_id,
        model_id=model.state_schema.model_id,
        steps=tuple(records),
        final_state=state_curr,
        wall_time_s=time.perf_counter() - t0,
        energy_ledger=(
            builder.build(
                cycle_closed=boundary_returned and bool(records),
                steps_per_cycle=energy_steps_per_cycle,
            )
            if want_energy
            else None
        ),
        convergence=(
            trace.report(returns_last_solved_state=True) if load_steps else None
        ),
    )


__all__ = (
    "STATEFUL_3D_TRAJECTORY_SCHEMA",
    "LoadStep3D",
    "Stateful3DTrajectory",
    "StatefulStep3DRecord",
    "StepEnergySnapshot",
    "solve_incremental_fem_3d_trajectory",
)
