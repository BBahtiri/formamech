"""Pluggable 3D sparse linear solvers, preconditioners, and neural deflation (V3-1).

Removes the ~30k-50k DOF CPU direct-LU memory ceiling in 3D finite-strain FEM by
providing symmetric and unsymmetric Krylov solvers with pure-MIT/BSD
preconditioners (3x3 nodal block-Jacobi, symmetric Gauss-Seidel/SSOR, ILU,
optional ``pyamg`` smoothed aggregation AMG, and two-level neural coarse-space
deflation built from operator snapshots).

A caller that says which node and direction each unknown belongs to
(:class:`DisplacementUnknowns`) gets multigrid built on the rigid-body motions of the
part. Its iteration count hardly grows with the mesh, which is what makes a million
unknowns possible.
"""

from __future__ import annotations

import dataclasses
import importlib
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Final, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import (  # type: ignore[import-untyped]
    csc_matrix,
    csr_matrix,
    diags,
    tril,
    triu,
)
from scipy.sparse.linalg import (  # type: ignore[import-untyped]
    LinearOperator,
    gmres,
    spilu,
    splu,
    spsolve,
)

from piginot.contracts.state_machine import (
    StateMachineSpec,
    StateSnapshot,
    TransitionSpec,
    register_state_machine,
)

FloatArray = NDArray[np.float64]
LINEAR_SOLVER_CONFIG_SCHEMA: Final = "formamech.linear-solver-config-v1"
LINEAR_SOLVE_REPORT_SCHEMA: Final = "formamech.linear-solve-report-v1"


class LinearSolverMethod(StrEnum):
    """Supported sparse linear solver strategies for 3D FEM tangents."""

    AUTO = "auto"
    DIRECT = "direct"
    PCG_JACOBI = "pcg-jacobi"
    PCG_SSOR = "pcg-ssor"
    PCG_ILU = "pcg-ilu"
    PCG_AMG = "pcg-amg"
    GMRES_ILU = "gmres-ilu"
    GMRES_AMG = "gmres-amg"
    TORCH_PCG_JACOBI = "torch-pcg-jacobi"
    TORCH_BICGSTAB_JACOBI = "torch-bicgstab-jacobi"


class LinearSolverState(StrEnum):
    """Explicit lifecycle states of one 3D linear solve."""

    INITIALIZED = "INITIALIZED"
    FACTORIZING_PRECOND = "FACTORIZING_PRECOND"
    ITERATING = "ITERATING"
    STAGNATED_FALLBACK = "STAGNATED_FALLBACK"
    CONVERGED = "CONVERGED"
    FAILED = "FAILED"


LINEAR_SOLVER_MACHINE: Final[StateMachineSpec[LinearSolverState]] = (
    register_state_machine(
        StateMachineSpec(
            machine_id="formamech.fem.linear_solver",
            description=(
                "Lifecycle of a 3D sparse tangent linear solve from initialization "
                "through preconditioning, Krylov iteration, optional direct fallback, "
                "to terminal CONVERGED or FAILED."
            ),
            states=tuple(LinearSolverState),
            initial_states=(LinearSolverState.INITIALIZED,),
            terminal_states=(LinearSolverState.CONVERGED, LinearSolverState.FAILED),
            transitions=(
                TransitionSpec(
                    LinearSolverState.INITIALIZED,
                    LinearSolverState.FACTORIZING_PRECOND,
                    "build_preconditioner",
                    "Construct iterative preconditioner or sparse LU factor.",
                ),
                TransitionSpec(
                    LinearSolverState.INITIALIZED,
                    LinearSolverState.CONVERGED,
                    "direct_converged",
                    "Zero-DOF or exact direct solve completed immediately.",
                ),
                TransitionSpec(
                    LinearSolverState.INITIALIZED,
                    LinearSolverState.FAILED,
                    "reject_invalid",
                    "Matrix/RHS invalid or symmetry contract violated.",
                ),
                TransitionSpec(
                    LinearSolverState.FACTORIZING_PRECOND,
                    LinearSolverState.ITERATING,
                    "start_krylov",
                    "Begin Krylov iterations with built preconditioner.",
                ),
                TransitionSpec(
                    LinearSolverState.FACTORIZING_PRECOND,
                    LinearSolverState.CONVERGED,
                    "direct_converged",
                    "Direct sparse factorization solved system within tolerance.",
                ),
                TransitionSpec(
                    LinearSolverState.FACTORIZING_PRECOND,
                    LinearSolverState.STAGNATED_FALLBACK,
                    "precond_fallback",
                    "Preconditioner setup failed; falling back to direct solve.",
                ),
                TransitionSpec(
                    LinearSolverState.FACTORIZING_PRECOND,
                    LinearSolverState.FAILED,
                    "precond_failed",
                    "Preconditioner setup failed with fallback disabled.",
                ),
                TransitionSpec(
                    LinearSolverState.ITERATING,
                    LinearSolverState.CONVERGED,
                    "krylov_converged",
                    "Krylov solver satisfied relative/absolute residual tolerance.",
                ),
                TransitionSpec(
                    LinearSolverState.ITERATING,
                    LinearSolverState.STAGNATED_FALLBACK,
                    "krylov_fallback",
                    "Krylov solver stagnated; escalating to exact direct fallback.",
                ),
                TransitionSpec(
                    LinearSolverState.ITERATING,
                    LinearSolverState.FAILED,
                    "krylov_failed",
                    "Krylov solver failed to converge with fallback disabled.",
                ),
                TransitionSpec(
                    LinearSolverState.STAGNATED_FALLBACK,
                    LinearSolverState.CONVERGED,
                    "fallback_converged",
                    "Direct fallback produced a finite verified increment.",
                ),
                TransitionSpec(
                    LinearSolverState.STAGNATED_FALLBACK,
                    LinearSolverState.FAILED,
                    "fallback_failed",
                    "Direct fallback failed or produced non-finite output.",
                ),
            ),
        )
    )
)


@dataclass(frozen=True, slots=True)
class LinearSolverConfig:
    """Declarative sparse linear solver configuration for 3D FEM backends."""

    method: LinearSolverMethod = LinearSolverMethod.AUTO
    direct_dof_threshold: int = 15_000
    rtol: float = 1.0e-10
    atol: float = 1.0e-12
    max_iterations: int = 2_000
    gmres_restart: int = 50
    ilu_drop_tol: float = 1.0e-4
    ilu_fill_factor: float = 10.0
    ssor_omega: float = 1.0
    allow_fallback_to_direct: bool = True
    use_neural_coarse_deflation: bool = False
    block_size: int = 3
    device: str | None = None
    # A direct factor of a 3D mesh needs memory that grows much faster than the mesh.
    # Beyond this many unknowns a stalled iteration is reported instead of being
    # answered with a factorisation that takes the machine down.
    direct_fallback_dof_limit: int = 300_000

    def __post_init__(self) -> None:
        method = LinearSolverMethod(self.method)
        object.__setattr__(self, "method", method)
        if type(self.direct_dof_threshold) is not int or self.direct_dof_threshold < 0:
            raise ValueError("direct_dof_threshold must be a nonnegative integer")
        if not math.isfinite(self.rtol) or self.rtol <= 0.0:
            raise ValueError("rtol must be finite and positive")
        if not math.isfinite(self.atol) or self.atol < 0.0:
            raise ValueError("atol must be finite and nonnegative")
        if type(self.max_iterations) is not int or self.max_iterations < 1:
            raise ValueError("max_iterations must be >= 1")
        if type(self.gmres_restart) is not int or self.gmres_restart < 1:
            raise ValueError("gmres_restart must be >= 1")
        if not math.isfinite(self.ilu_drop_tol) or self.ilu_drop_tol <= 0.0:
            raise ValueError("ilu_drop_tol must be finite and positive")
        if not math.isfinite(self.ilu_fill_factor) or self.ilu_fill_factor < 1.0:
            raise ValueError("ilu_fill_factor must be >= 1.0")
        if not math.isfinite(self.ssor_omega) or not (0.0 < self.ssor_omega < 2.0):
            raise ValueError("ssor_omega must lie strictly in (0, 2)")
        if type(self.allow_fallback_to_direct) is not bool:
            raise TypeError("allow_fallback_to_direct must be bool")
        if type(self.use_neural_coarse_deflation) is not bool:
            raise TypeError("use_neural_coarse_deflation must be bool")
        if type(self.block_size) is not int or self.block_size < 1:
            raise ValueError("block_size must be >= 1")
        if (
            type(self.direct_fallback_dof_limit) is not int
            or self.direct_fallback_dof_limit < 0
        ):
            raise ValueError("direct_fallback_dof_limit must be a nonnegative integer")
        if self.device is not None and (
            not isinstance(self.device, str) or not self.device.strip()
        ):
            raise ValueError("device must be None or a non-empty device string")

    def document(self) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "schema": LINEAR_SOLVER_CONFIG_SCHEMA,
            "method": self.method.value,
            "direct_dof_threshold": self.direct_dof_threshold,
            "rtol": float(self.rtol),
            "atol": float(self.atol),
            "max_iterations": self.max_iterations,
            "gmres_restart": self.gmres_restart,
            "ilu_drop_tol": float(self.ilu_drop_tol),
            "ilu_fill_factor": float(self.ilu_fill_factor),
            "ssor_omega": float(self.ssor_omega),
            "allow_fallback_to_direct": self.allow_fallback_to_direct,
            "use_neural_coarse_deflation": self.use_neural_coarse_deflation,
            "block_size": self.block_size,
        }
        if self.device is not None:
            doc["device"] = self.device
        if self.direct_fallback_dof_limit != 300_000:
            doc["direct_fallback_dof_limit"] = self.direct_fallback_dof_limit
        return doc


@dataclass(frozen=True, slots=True, eq=False)
class DisplacementUnknowns:
    """Node and direction of every row of a displacement system."""

    node_coordinates: FloatArray  # (N_nodes, 3)
    free_dofs: NDArray[np.intp]  # 3 * node + direction for each row, ascending

    def __post_init__(self) -> None:
        nodes = np.asarray(self.node_coordinates, dtype=np.float64)
        free = np.asarray(self.free_dofs, dtype=np.intp).reshape(-1)
        if nodes.ndim != 2 or nodes.shape[1] != 3:
            raise ValueError("node_coordinates must have shape (N, 3)")
        if free.size and (
            np.any(np.diff(free) <= 0) or free[0] < 0 or free[-1] >= 3 * len(nodes)
        ):
            raise ValueError("free_dofs must be ascending indices of nodal unknowns")
        object.__setattr__(self, "node_coordinates", nodes)
        object.__setattr__(self, "free_dofs", free)

    def whole_nodes(self) -> tuple[NDArray[np.intp], FloatArray]:
        """Place of each row in a system of whole nodes, and its rigid-body motions.

        Multigrid works on 3x3 blocks, but a sliding support takes single directions of
        a node out of the system. The numbering returned here has all three directions
        of every node that keeps at least one. The motions, of shape ``(3 M, 6)``, are
        zero in the directions that are held.
        """
        nodes, which = np.unique(self.free_dofs // 3, return_inverse=True)
        direction = self.free_dofs % 3
        rows = 3 * which + direction
        x = self.node_coordinates[nodes]
        x = x - np.mean(x, axis=0)
        # In units of the part, so all six motions have about the same size.
        x = x / max(float(np.max(np.abs(x))), 1.0e-300)
        motions = np.zeros((3 * len(nodes), 6), dtype=np.float64)
        for c in range(3):
            motions[c::3, c] = 1.0
        motions[0::3, 3], motions[1::3, 3] = -x[:, 1], x[:, 0]
        motions[1::3, 4], motions[2::3, 4] = -x[:, 2], x[:, 1]
        motions[2::3, 5], motions[0::3, 5] = -x[:, 0], x[:, 2]
        held = np.ones(3 * len(nodes), dtype=bool)
        held[rows] = False
        motions[held] = 0.0
        return np.asarray(rows, dtype=np.intp), motions


@dataclass(frozen=True, slots=True)
class LinearSolveReport:
    """Auditable diagnostic record for one 3D tangent linear solve."""

    requested_method: LinearSolverMethod
    method_used: LinearSolverMethod
    state: LinearSolverState
    converged: bool
    iterations: int
    relative_residual: float
    n_dofs: int
    wall_time_s: float
    used_fallback: bool
    used_neural_deflation: bool
    reason: str

    def state_snapshot(self) -> StateSnapshot[LinearSolverState]:
        return LINEAR_SOLVER_MACHINE.snapshot(
            self.state,
            blockers=() if self.converged else (self.reason,),
            metadata={
                "method_used": self.method_used.value,
                "iterations": self.iterations,
                "relative_residual": self.relative_residual,
            },
        )

    def document(self) -> dict[str, Any]:
        return {
            "schema": LINEAR_SOLVE_REPORT_SCHEMA,
            "requested_method": self.requested_method.value,
            "method_used": self.method_used.value,
            "state": self.state.value,
            "converged": self.converged,
            "iterations": self.iterations,
            "relative_residual": (
                float(self.relative_residual)
                if math.isfinite(self.relative_residual)
                else None
            ),
            "n_dofs": self.n_dofs,
            "wall_time_s": float(self.wall_time_s),
            "used_fallback": self.used_fallback,
            "used_neural_deflation": self.used_neural_deflation,
            "reason": self.reason,
        }


class NeuralCoarsePreconditioner:
    """Two-level SPD coarse-space correction built from neural operator snapshots.

    Given a low-dimensional orthonormal basis ``Z`` of shape ``(n_dofs, r)``
    extracted via SVD from neural operator displacement predictions, defines the
    exact Galerkin coarse operator ``K_c = Z^T K Z`` and the symmetric two-level
    preconditioner::

        B = P_c + (I - P_c K) M^{-1} (I - K P_c),   P_c = Z K_c^{-1} Z^T

    which preserves symmetry and positive definiteness for PCG whenever ``K``
    and the fine smoother ``M^{-1}`` are SPD.
    """

    def __init__(
        self,
        basis: FloatArray,
        *,
        regularization: float = 1.0e-12,
    ) -> None:
        arr = np.asarray(basis, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
            raise ValueError("basis must be a non-empty 2D array of shape (n_dofs, r)")
        if not np.all(np.isfinite(arr)):
            raise ValueError("basis must contain only finite entries")
        if not math.isfinite(regularization) or regularization < 0.0:
            raise ValueError("regularization must be finite and nonnegative")
        # Orthonormalize columns via reduced QR
        q_mat, _ = np.linalg.qr(arr, mode="reduced")
        self._basis: FloatArray = np.ascontiguousarray(q_mat, dtype=np.float64)
        self._regularization = float(regularization)

    @classmethod
    def from_snapshots(
        cls,
        snapshots: Sequence[FloatArray],
        *,
        free_dofs: NDArray[np.intp] | None = None,
        max_modes: int = 16,
        energy_threshold: float = 1.0 - 1.0e-10,
    ) -> NeuralCoarsePreconditioner:
        """Build an orthonormal coarse basis from operator displacement snapshots."""
        if not snapshots:
            raise ValueError("at least one displacement snapshot is required")
        if type(max_modes) is not int or max_modes < 1:
            raise ValueError("max_modes must be >= 1")
        cols: list[FloatArray] = []
        for snap in snapshots:
            vec: FloatArray = np.asarray(snap, dtype=np.float64).reshape(-1)
            if free_dofs is not None:
                vec = np.asarray(vec[free_dofs], dtype=np.float64)
            if float(np.linalg.norm(vec)) > 1.0e-14:
                cols.append(vec)
        if not cols:
            raise ValueError("snapshots are all numerically zero on free DOFs")
        mat = np.column_stack(cols)
        u_mat, s_vals, _ = np.linalg.svd(mat, full_matrices=False)
        s_sq = s_vals * s_vals
        total = float(np.sum(s_sq))
        if total <= 0.0:
            raise ValueError("snapshot SVD has zero energy")
        cumulative = np.cumsum(s_sq) / total
        keep = int(np.searchsorted(cumulative, energy_threshold)) + 1
        keep = max(1, min(keep, max_modes, u_mat.shape[1]))
        return cls(u_mat[:, :keep])

    @property
    def n_dofs(self) -> int:
        return int(self._basis.shape[0])

    @property
    def n_modes(self) -> int:
        return int(self._basis.shape[1])

    @property
    def basis(self) -> FloatArray:
        """Orthonormal coarse basis matrix of shape ``(n_dofs, n_modes)``."""
        return self._basis

    def wrap(
        self,
        matrix: csr_matrix,
        fine_preconditioner: LinearOperator,
    ) -> LinearOperator:
        """Combine fine smoother ``M^{-1}`` with exact coarse correction on ``matrix``."""
        n = int(matrix.shape[0])
        if n != self.n_dofs:
            raise ValueError(
                f"NeuralCoarsePreconditioner DOF mismatch: basis has {self.n_dofs}, "
                f"matrix has {n}"
            )
        z = self._basis  # (n, r)
        kz = np.asarray(matrix @ z, dtype=np.float64)  # (n, r)
        k_c = z.T @ kz  # (r, r)
        k_c = 0.5 * (k_c + k_c.T) + self._regularization * np.eye(
            self.n_modes, dtype=np.float64
        )
        # Solve coarse system via stable dense LU/Cholesky
        try:
            chol = np.linalg.cholesky(k_c)

            def _coarse_solve(vec_r: FloatArray) -> FloatArray:
                y = np.linalg.solve(chol, vec_r)
                return np.asarray(np.linalg.solve(chol.T, y), dtype=np.float64)

        except np.linalg.LinAlgError:

            def _coarse_solve(vec_r: FloatArray) -> FloatArray:
                return np.asarray(
                    np.linalg.lstsq(k_c, vec_r, rcond=None)[0], dtype=np.float64
                )

        def _matvec(r: FloatArray) -> FloatArray:
            r_arr = np.asarray(r, dtype=np.float64)
            # Symmetric two-level multiplicative/additive hybrid:
            # y_c1 = Z K_c^{-1} Z^T r
            c1 = _coarse_solve(z.T @ r_arr)
            y_c1 = z @ c1
            # r_perp = r - K y_c1 = r - (K Z) c1
            r_perp = r_arr - kz @ c1
            # fine correction on orthogonal complement
            y_f = np.asarray(fine_preconditioner.matvec(r_perp), dtype=np.float64)
            # project fine correction back: y_f - Z K_c^{-1} (Z^T K) y_f
            c2 = _coarse_solve(kz.T @ y_f)
            return np.asarray(y_c1 + y_f - z @ c2, dtype=np.float64)

        return LinearOperator((n, n), matvec=_matvec, dtype=np.float64)


@runtime_checkable
class LinearSolver3D(Protocol):
    """Protocol for pluggable 3D sparse linear solvers."""

    def solve(
        self,
        matrix: csr_matrix | csc_matrix,
        rhs: FloatArray,
        *,
        is_symmetric: bool = True,
        neural_preconditioner: NeuralCoarsePreconditioner | None = None,
    ) -> tuple[FloatArray, LinearSolveReport]: ...


def is_pyamg_available() -> bool:
    """Return True if optional ``pyamg`` smoothed aggregation AMG is importable."""
    try:
        importlib.import_module("pyamg")
    except ImportError:
        return False
    return True


def _build_block_jacobi_preconditioner(
    matrix: csr_matrix, block_size: int
) -> LinearOperator:
    """Build an exact ``block_size x block_size`` block-diagonal inverse (or diagonal fallback)."""
    n = int(matrix.shape[0])
    if block_size > 1 and n % block_size == 0:
        n_blocks = n // block_size
        inv_blocks = np.zeros((n_blocks, block_size, block_size), dtype=np.float64)
        eye_b = np.eye(block_size, dtype=np.float64)
        # Extract contiguous diagonal blocks directly from CSR
        for b in range(n_blocks):
            start = b * block_size
            end = start + block_size
            sub = matrix[start:end, start:end].toarray()
            sub = 0.5 * (sub + sub.T)
            try:
                inv_blocks[b] = np.linalg.inv(sub)
            except np.linalg.LinAlgError:
                diag_vals = np.diag(sub)
                safe = np.where(np.abs(diag_vals) > 1.0e-14, diag_vals, 1.0)
                inv_blocks[b] = np.diag(1.0 / safe)
                if not np.all(np.isfinite(inv_blocks[b])):
                    inv_blocks[b] = eye_b

        def _block_matvec(v: FloatArray) -> FloatArray:
            v_b = np.asarray(v, dtype=np.float64).reshape(n_blocks, block_size)
            out = np.einsum("bij,bj->bi", inv_blocks, v_b)
            return np.asarray(out.reshape(n), dtype=np.float64)

        return LinearOperator((n, n), matvec=_block_matvec, dtype=np.float64)

    diag = np.asarray(matrix.diagonal(), dtype=np.float64)
    inv_diag = np.where(np.abs(diag) > 1.0e-14, 1.0 / diag, 1.0)
    return LinearOperator(
        (n, n),
        matvec=lambda v: np.asarray(
            inv_diag * np.asarray(v, dtype=np.float64), dtype=np.float64
        ),
        dtype=np.float64,
    )


def _build_ssor_preconditioner(matrix: csr_matrix, omega: float) -> LinearOperator:
    """Build a strictly SPD Symmetric Gauss-Seidel (SSOR) preconditioner for PCG.

    Applies ``M^{-1} = omega*(2-omega) * (D + omega*U)^{-1} D (D + omega*L)^{-1}``
    using zero-fill compiled SuperLU triangular solves for C-level speed.
    """
    n = int(matrix.shape[0])
    diag = np.asarray(matrix.diagonal(), dtype=np.float64)
    safe_diag = np.where(np.abs(diag) > 1.0e-14, diag, 1.0)
    d_mat = diags(safe_diag, format="csc")
    lower = (d_mat + omega * tril(matrix, k=-1, format="csc")).tocsc()
    upper = (d_mat + omega * triu(matrix, k=1, format="csc")).tocsc()
    lu_lower = splu(lower, permc_spec="NATURAL", diag_pivot_thresh=0.0)
    lu_upper = splu(upper, permc_spec="NATURAL", diag_pivot_thresh=0.0)
    scale = omega * (2.0 - omega)

    def _ssor_matvec(v: FloatArray) -> FloatArray:
        v_arr = np.asarray(v, dtype=np.float64)
        y = np.asarray(lu_lower.solve(v_arr), dtype=np.float64)
        z = safe_diag * y
        x = np.asarray(lu_upper.solve(z), dtype=np.float64)
        return np.asarray(scale * x, dtype=np.float64)

    return LinearOperator((n, n), matvec=_ssor_matvec, dtype=np.float64)


def _build_ilu_preconditioner(
    matrix: csc_matrix, *, drop_tol: float, fill_factor: float
) -> LinearOperator:
    """Build a SuperLU incomplete LU preconditioner."""
    n = int(matrix.shape[0])
    ilu = spilu(matrix, drop_tol=drop_tol, fill_factor=fill_factor)
    return LinearOperator(
        (n, n),
        matvec=lambda v: np.asarray(
            ilu.solve(np.asarray(v, dtype=np.float64)), dtype=np.float64
        ),
        dtype=np.float64,
    )


def _build_amg_preconditioner(
    matrix: csr_matrix, unknowns: DisplacementUnknowns | None = None
) -> LinearOperator:
    """Build an optional ``pyamg`` smoothed aggregation V-cycle preconditioner."""
    if unknowns is None:
        pyamg = importlib.import_module("pyamg")
        op: LinearOperator = pyamg.smoothed_aggregation_solver(matrix).aspreconditioner(
            cycle="V"
        )
        return op
    return _as_preconditioner(_build_multigrid(matrix, unknowns), unknowns)


def _build_multigrid(matrix: csr_matrix, unknowns: DisplacementUnknowns) -> Any:
    """Coarser and coarser systems for a displacement system, and the ways between them."""
    pyamg = importlib.import_module("pyamg")
    rows, motions = unknowns.whole_nodes()
    return pyamg.smoothed_aggregation_solver(
        _on_whole_nodes(matrix, rows, int(motions.shape[0])).tobsr((3, 3)),
        B=motions,
        symmetry="symmetric",
        # Chosen on a cube, a 40:1 beam, a 100:1 plate, flat elements and layers of
        # very different stiffness. Coarsening along strong couplings only, and coarse
        # shapes that cost little energy, are what thin parts need: the beam takes 30
        # iterations with both and 116 with neither.
        strength=("symmetric", {"theta": 0.05}),
        smooth=("energy", {"krylov": "cg", "maxiter": 4, "degree": 1}),
        presmoother=_SMOOTHER,
        postsmoother=_SMOOTHER,
        improve_candidates=None,
        max_coarse=100,
    )


#: What runs before and after each coarse correction.
_SMOOTHER: Final = ("block_gauss_seidel", {"sweep": "symmetric"})


def _with_other_matrix(
    multigrid: Any, matrix: csr_matrix, unknowns: DisplacementUnknowns
) -> Any:
    """The same coarse shapes for another matrix of the same part.

    Which nodes belong together, and how they move, is most of the work of a multigrid and
    changes little from step to step. What each of these movements costs is new.
    """
    multilevel = importlib.import_module("pyamg.multilevel")
    smoothing = importlib.import_module("pyamg.relaxation.smoothing")
    rows, motions = unknowns.whole_nodes()
    now = _on_whole_nodes(matrix, rows, int(motions.shape[0])).tobsr((3, 3))
    levels = []
    for old in multigrid.levels:
        level = multilevel.MultilevelSolver.Level()
        level.A = now
        if old is not multigrid.levels[-1]:
            level.P, level.R = old.P, old.R
            now = level.R @ (level.A @ level.P)
        levels.append(level)
    other = multilevel.MultilevelSolver(levels, coarse_solver="pinv")
    smoothing.change_smoothers(other, _SMOOTHER, _SMOOTHER)
    return other


def _as_preconditioner(
    multigrid: Any, unknowns: DisplacementUnknowns
) -> LinearOperator:
    """One V-cycle, for the unknowns that are free."""
    cycle: LinearOperator = multigrid.aspreconditioner(cycle="V")
    rows, motions = unknowns.whole_nodes()
    n, n_full = len(rows), int(motions.shape[0])
    if n == n_full:
        return cycle

    def _matvec(residual: FloatArray) -> FloatArray:
        full = np.zeros(n_full, dtype=np.float64)
        full[rows] = np.asarray(residual, dtype=np.float64).reshape(-1)
        return np.asarray(cycle.matvec(full)[rows], dtype=np.float64)

    return LinearOperator((n, n), matvec=_matvec, dtype=np.float64)


def _on_whole_nodes(
    matrix: csr_matrix, rows: NDArray[np.intp], n_full: int
) -> csr_matrix:
    """``matrix`` with its rows moved to ``rows``, and a lone diagonal in the others."""
    n = int(matrix.shape[0])
    if n == n_full:
        return matrix
    held = np.ones(n_full, dtype=bool)
    held[rows] = False
    counts = np.ones(n_full, dtype=np.int64)
    counts[rows] = np.diff(matrix.indptr)
    starts = np.concatenate(([0], np.cumsum(counts)))
    # ``rows`` ascends, so the entries keep their order and only the held rows, one
    # diagonal entry each, have to be let in between them.
    lone = starts[:-1][held]
    from_matrix = np.ones(int(starts[-1]), dtype=bool)
    from_matrix[lone] = False
    columns = np.empty(int(starts[-1]), dtype=matrix.indices.dtype)
    values = np.empty(int(starts[-1]), dtype=np.float64)
    columns[from_matrix] = rows[matrix.indices]
    values[from_matrix] = matrix.data
    columns[lone] = np.nonzero(held)[0]
    values[lone] = float(np.mean(np.abs(matrix.diagonal())))
    return csr_matrix((values, columns, starts), shape=(n_full, n_full))


def _preconditioned_cg(
    matrix: csr_matrix,
    rhs: FloatArray,
    precond: LinearOperator,
    *,
    target: float,
    max_iterations: int,
) -> tuple[FloatArray, int, str | None]:
    """Conjugate gradients that stop as soon as the matrix shows a negative curvature.

    Returns the last iterate, the iterations, and what stopped it before the residual
    reached ``target`` (``None`` when nothing did). A part close to buckling has a
    tangent without a minimum; plain CG then wanders until its iterations run out.

    The residual CG carries along drifts away from the true one on a thin part. Where
    it does, the iteration starts again from the true residual, until that gains
    nothing more: the caller judges what was reached.
    """
    x = np.zeros_like(rhs)
    res = rhs.copy()
    true_norm = float(np.linalg.norm(rhs))
    iteration = 0
    while True:
        z = np.asarray(precond.matvec(res), dtype=np.float64)
        direction = z.copy()
        rho = float(res @ z)
        while float(np.linalg.norm(res)) > target:
            if iteration == max_iterations:
                return x, iteration, f"no convergence in {max_iterations} iterations"
            if not rho > 0.0:
                return x, iteration, "the preconditioner is not positive definite"
            image = matrix @ direction
            curvature = float(direction @ image)
            if not curvature > 0.0:
                return x, iteration, "the matrix is not positive definite"
            iteration += 1
            step = rho / curvature
            x += step * direction
            res -= step * image
            z = np.asarray(precond.matvec(res), dtype=np.float64)
            rho_next = float(res @ z)
            direction = z + (rho_next / rho) * direction
            rho = rho_next
        res = rhs - matrix @ x
        previous, true_norm = true_norm, float(np.linalg.norm(res))
        if true_norm <= target or true_norm > 0.5 * previous:
            return x, iteration, None


def _restarted_gmres(
    matrix: csr_matrix,
    rhs: FloatArray,
    precond: LinearOperator,
    *,
    target: float,
    restart: int,
    max_iterations: int,
) -> tuple[FloatArray, int, str | None]:
    """GMRES that ends once its residual is lost in rounding.

    Returns what :func:`_preconditioned_cg` returns. SciPy counts restarts instead of
    iterations, and on a thin part it uses all of them up for digits that the residual
    does not have.
    """
    x = np.zeros_like(rhs)
    rhs_norm = float(np.linalg.norm(rhs))
    residual_norm = rhs_norm
    iterations = 0
    inner_target = target

    def _count(_: Any) -> None:
        nonlocal iterations
        iterations += 1

    while iterations < max_iterations:
        before = iterations
        x_next, _ = gmres(
            matrix,
            rhs,
            x0=x,
            rtol=0.0,
            atol=inner_target,
            restart=min(restart, max_iterations - iterations),
            maxiter=1,
            M=precond,
            callback=_count,
            callback_type="pr_norm",
        )
        if not np.all(np.isfinite(x_next)):
            return x, iterations, "GMRES returned values that are not finite"
        x = np.asarray(x_next, dtype=np.float64)
        previous = residual_norm
        residual_norm = float(np.linalg.norm(matrix @ x - rhs))
        if residual_norm <= target:
            return x, iterations, None
        if residual_norm > 0.5 * previous:
            if _as_exact_as_rounding_allows(matrix, x, rhs_norm, residual_norm):
                return x, iterations, None
            if iterations - before < restart and inner_target < 1.0e-6 * target:
                return x, iterations, "GMRES stopped gaining accuracy"
        if iterations - before < restart:
            # It ended early on the preconditioned residual, which is not the true one.
            inner_target *= 0.1
    return x, iterations, f"no convergence in {max_iterations} iterations"


def _as_exact_as_rounding_allows(
    matrix: csr_matrix, solution: FloatArray, rhs_norm: float, residual_norm: float
) -> bool:
    """Whether the residual is down at the rounding of ``matrix @ solution`` itself.

    A thin part moves far under a small load, so the products that make up its residual
    are many orders larger than the load and their rounding hides it. A direct solve
    ends at the same level.
    """
    row_sums = np.asarray(abs(matrix).sum(axis=1), dtype=np.float64)
    scale = float(np.max(row_sums)) * float(np.linalg.norm(solution)) + rhs_norm
    return residual_norm <= 1.0e-15 * scale


def _check_matrix_symmetry(matrix: csr_matrix, tol: float = 1.0e-8) -> bool:
    """Fast Frobenius-norm symmetry check for tangent matrices."""
    diff = matrix - matrix.T
    if diff.nnz == 0:
        return True
    norm_a = float(np.sqrt(np.sum(matrix.data * matrix.data)))
    norm_d = float(np.sqrt(np.sum(diff.data * diff.data)))
    return norm_d <= tol * max(norm_a, 1.0)


def _resolve_effective_method(
    config: LinearSolverConfig,
    *,
    n_dofs: int,
    is_symmetric: bool,
    has_unknowns: bool = False,
) -> LinearSolverMethod:
    """Resolve AUTO dispatch and enforce symmetry safety."""
    method = config.method
    if method is LinearSolverMethod.AUTO:
        if n_dofs <= config.direct_dof_threshold:
            return LinearSolverMethod.DIRECT
        if not is_pyamg_available():
            return LinearSolverMethod.GMRES_ILU
        if is_symmetric:
            return LinearSolverMethod.PCG_AMG
        return (
            LinearSolverMethod.GMRES_AMG
            if has_unknowns
            else LinearSolverMethod.GMRES_ILU
        )
    if not is_symmetric and method in (
        LinearSolverMethod.PCG_JACOBI,
        LinearSolverMethod.PCG_SSOR,
        LinearSolverMethod.PCG_AMG,
        LinearSolverMethod.TORCH_PCG_JACOBI,
    ):
        raise ValueError(
            f"symmetric CG method {method.value!r} cannot be used on an "
            f"unsymmetric tangent matrix; use 'gmres-ilu', 'torch-bicgstab-jacobi', "
            f"'direct', or 'auto'"
        )
    return method


def _quick_factor(columns: csc_matrix) -> Any:
    """Factors in an order made for finite elements, with no search for pivots."""
    return splu(
        columns,
        permc_spec="MMD_AT_PLUS_A",
        diag_pivot_thresh=0.0,
        options={"SymmetricMode": True},
    )


def _solve_direct(matrix: csr_matrix, rhs: FloatArray) -> FloatArray:
    """Solve by factorising. Not finite where the matrix is singular.

    A finite-element matrix has entries on both sides of its diagonal in the same places.
    An order made for that leaves less than half of the fill-in, and without a search for
    pivots the factorisation takes a third of the time or less. It is checked, and a matrix
    that does need pivots is solved again with them.
    """
    columns = matrix.tocsc()
    try:
        quick = np.asarray(_quick_factor(columns).solve(rhs), dtype=np.float64)
        left_over = float(np.linalg.norm(matrix @ quick - rhs))
        if left_over <= 1.0e-10 * float(np.linalg.norm(rhs)):
            return quick
    except RuntimeError:  # a zero pivot
        pass
    return np.asarray(spsolve(columns, rhs), dtype=np.float64)


def solve_linear_system(
    matrix: csr_matrix | csc_matrix,
    rhs: FloatArray,
    *,
    config: LinearSolverConfig | None = None,
    is_symmetric: bool | None = None,
    neural_preconditioner: NeuralCoarsePreconditioner | None = None,
    unknowns: DisplacementUnknowns | None = None,
    multigrid: LinearOperator | None = None,
) -> tuple[FloatArray, LinearSolveReport]:
    """Solve ``matrix @ x = rhs`` with explicit state transitions and fallback control.

    ``unknowns`` says which node and direction each row is, for a displacement system.
    Multigrid then keeps its iteration count as the mesh grows. ``multigrid`` is one
    that was built for this matrix before, so that it is not built again.
    """
    t0 = time.perf_counter()
    cfg = LinearSolverConfig() if config is None else config
    rhs_arr = np.asarray(rhs, dtype=np.float64).reshape(-1)
    n_dofs = int(rhs_arr.shape[0])
    state = LinearSolverState.INITIALIZED

    if matrix.shape != (n_dofs, n_dofs):
        state = LINEAR_SOLVER_MACHINE.require_transition(
            state, LinearSolverState.FAILED, trigger="reject_invalid"
        ).to_state
        raise ValueError(
            f"linear system shape mismatch: matrix={matrix.shape}, rhs=({n_dofs},)"
        )
    if not np.all(np.isfinite(rhs_arr)):
        state = LINEAR_SOLVER_MACHINE.require_transition(
            state, LinearSolverState.FAILED, trigger="reject_invalid"
        ).to_state
        return (
            np.full(n_dofs, np.nan, dtype=np.float64),
            LinearSolveReport(
                requested_method=cfg.method,
                method_used=cfg.method,
                state=state,
                converged=False,
                iterations=0,
                relative_residual=float("inf"),
                n_dofs=n_dofs,
                wall_time_s=time.perf_counter() - t0,
                used_fallback=False,
                used_neural_deflation=False,
                reason="non-finite right-hand side",
            ),
        )
    if n_dofs == 0:
        state = LINEAR_SOLVER_MACHINE.require_transition(
            state, LinearSolverState.CONVERGED, trigger="direct_converged"
        ).to_state
        return (
            np.zeros(0, dtype=np.float64),
            LinearSolveReport(
                requested_method=cfg.method,
                method_used=LinearSolverMethod.DIRECT,
                state=state,
                converged=True,
                iterations=0,
                relative_residual=0.0,
                n_dofs=0,
                wall_time_s=time.perf_counter() - t0,
                used_fallback=False,
                used_neural_deflation=False,
                reason="empty-system",
            ),
        )

    rhs_norm = float(np.linalg.norm(rhs_arr))
    if rhs_norm <= cfg.atol:
        state = LINEAR_SOLVER_MACHINE.require_transition(
            state, LinearSolverState.CONVERGED, trigger="direct_converged"
        ).to_state
        return (
            np.zeros(n_dofs, dtype=np.float64),
            LinearSolveReport(
                requested_method=cfg.method,
                method_used=LinearSolverMethod.DIRECT,
                state=state,
                converged=True,
                iterations=0,
                relative_residual=0.0,
                n_dofs=n_dofs,
                wall_time_s=time.perf_counter() - t0,
                used_fallback=False,
                used_neural_deflation=False,
                reason="zero-rhs",
            ),
        )

    mat_csr = matrix.tocsr()
    sym = (
        _check_matrix_symmetry(mat_csr) if is_symmetric is None else bool(is_symmetric)
    )
    if unknowns is not None and unknowns.free_dofs.size != n_dofs:
        raise ValueError(
            f"unknowns name {unknowns.free_dofs.size} rows, the system has {n_dofs}"
        )
    effective = _resolve_effective_method(
        cfg, n_dofs=n_dofs, is_symmetric=sym, has_unknowns=unknowns is not None
    )
    may_go_direct = (
        cfg.allow_fallback_to_direct and n_dofs <= cfg.direct_fallback_dof_limit
    )
    no_direct = (
        f"; a direct solve of {n_dofs} unknowns was not tried, because it can need more "
        "memory than the machine has"
        if cfg.allow_fallback_to_direct and not may_go_direct
        else ""
    )

    def _run_direct(
        curr_state: LinearSolverState, *, used_fb: bool
    ) -> tuple[FloatArray, LinearSolveReport]:
        sol = _solve_direct(mat_csr, rhs_arr)
        finite = bool(np.all(np.isfinite(sol)))
        rel_res = (
            float(np.linalg.norm(mat_csr @ sol - rhs_arr)) / rhs_norm
            if finite
            else float("inf")
        )
        if finite:
            trig = "fallback_converged" if used_fb else "direct_converged"
            end_s = LINEAR_SOLVER_MACHINE.require_transition(
                curr_state, LinearSolverState.CONVERGED, trigger=trig
            ).to_state
            return (
                sol,
                LinearSolveReport(
                    requested_method=cfg.method,
                    method_used=LinearSolverMethod.DIRECT,
                    state=end_s,
                    converged=True,
                    iterations=1,
                    relative_residual=rel_res,
                    n_dofs=n_dofs,
                    wall_time_s=time.perf_counter() - t0,
                    used_fallback=used_fb,
                    used_neural_deflation=False,
                    reason="direct-fallback-converged"
                    if used_fb
                    else "direct-converged",
                ),
            )
        trig = "fallback_failed" if used_fb else "precond_failed"
        end_s = LINEAR_SOLVER_MACHINE.require_transition(
            curr_state, LinearSolverState.FAILED, trigger=trig
        ).to_state
        return (
            sol,
            LinearSolveReport(
                requested_method=cfg.method,
                method_used=LinearSolverMethod.DIRECT,
                state=end_s,
                converged=False,
                iterations=1,
                relative_residual=float("inf"),
                n_dofs=n_dofs,
                wall_time_s=time.perf_counter() - t0,
                used_fallback=used_fb,
                used_neural_deflation=False,
                reason="direct solve returned non-finite values",
            ),
        )

    state = LINEAR_SOLVER_MACHINE.require_transition(
        state, LinearSolverState.FACTORIZING_PRECOND, trigger="build_preconditioner"
    ).to_state
    if effective is LinearSolverMethod.DIRECT:
        return _run_direct(state, used_fb=False)

    # Build preconditioner (or route to PyTorch CPU/CUDA sparse Krylov backend)
    use_deflation = (
        neural_preconditioner is not None and cfg.use_neural_coarse_deflation
    )
    if effective in (
        LinearSolverMethod.TORCH_PCG_JACOBI,
        LinearSolverMethod.TORCH_BICGSTAB_JACOBI,
    ):
        import torch

        from piginot.fem.torch_sparse_solver import (
            TorchCsrMatrix,
            torch_bicgstab_solve,
            torch_pcg_solve,
        )

        state = LINEAR_SOLVER_MACHINE.require_transition(
            state, LinearSolverState.ITERATING, trigger="start_krylov"
        ).to_state
        t_mat = TorchCsrMatrix.from_scipy(
            mat_csr, device=cfg.device, dtype=torch.float64
        )
        rhs_t = torch.as_tensor(rhs_arr, dtype=torch.float64, device=t_mat.device)
        coarse_t = (
            torch.as_tensor(
                neural_preconditioner.basis,
                dtype=torch.float64,
                device=t_mat.device,
            )
            if (use_deflation and neural_preconditioner is not None)
            else None
        )
        if effective is LinearSolverMethod.TORCH_PCG_JACOBI:
            sol_t, t_stats = torch_pcg_solve(
                t_mat,
                rhs_t,
                rtol=cfg.rtol,
                atol=cfg.atol,
                max_iterations=cfg.max_iterations,
                block_size=cfg.block_size,
                coarse_basis=coarse_t,
            )
        else:
            sol_t, t_stats = torch_bicgstab_solve(
                t_mat,
                rhs_t,
                rtol=cfg.rtol,
                atol=cfg.atol,
                max_iterations=cfg.max_iterations,
                block_size=cfg.block_size,
            )
        sol_np = np.asarray(sol_t.detach().cpu().numpy(), dtype=np.float64)
        if t_stats.converged:
            state = LINEAR_SOLVER_MACHINE.require_transition(
                state, LinearSolverState.CONVERGED, trigger="krylov_converged"
            ).to_state
            return (
                sol_np,
                LinearSolveReport(
                    requested_method=cfg.method,
                    method_used=effective,
                    state=state,
                    converged=True,
                    iterations=max(t_stats.iterations, 1),
                    relative_residual=t_stats.relative_residual,
                    n_dofs=n_dofs,
                    wall_time_s=time.perf_counter() - t0,
                    used_fallback=False,
                    used_neural_deflation=t_stats.used_neural_deflation,
                    reason=f"{t_stats.reason} ({t_stats.device})",
                ),
            )
        if may_go_direct:
            state = LINEAR_SOLVER_MACHINE.require_transition(
                state, LinearSolverState.STAGNATED_FALLBACK, trigger="krylov_fallback"
            ).to_state
            return _run_direct(state, used_fb=True)
        state = LINEAR_SOLVER_MACHINE.require_transition(
            state, LinearSolverState.FAILED, trigger="krylov_failed"
        ).to_state
        return (
            sol_np,
            LinearSolveReport(
                requested_method=cfg.method,
                method_used=effective,
                state=state,
                converged=False,
                iterations=t_stats.iterations,
                relative_residual=t_stats.relative_residual,
                n_dofs=n_dofs,
                wall_time_s=time.perf_counter() - t0,
                used_fallback=False,
                used_neural_deflation=t_stats.used_neural_deflation,
                reason=t_stats.reason + no_direct,
            ),
        )

    precond: LinearOperator | None = None
    precond_error: str | None = None
    try:
        if effective is LinearSolverMethod.PCG_JACOBI:
            precond = _build_block_jacobi_preconditioner(mat_csr, cfg.block_size)
        elif effective is LinearSolverMethod.PCG_SSOR:
            precond = _build_ssor_preconditioner(mat_csr, cfg.ssor_omega)
        elif effective in (LinearSolverMethod.PCG_ILU, LinearSolverMethod.GMRES_ILU):
            precond = _build_ilu_preconditioner(
                mat_csr.tocsc(),
                drop_tol=cfg.ilu_drop_tol,
                fill_factor=cfg.ilu_fill_factor,
            )
        elif effective in (LinearSolverMethod.PCG_AMG, LinearSolverMethod.GMRES_AMG):
            if not is_pyamg_available():
                raise ImportError(
                    "pyamg is not installed; install formamech[scale] for "
                    f"{effective.value}"
                )
            precond = multigrid or _build_amg_preconditioner(
                mat_csr if sym else (0.5 * (mat_csr + mat_csr.T)).tocsr(), unknowns
            )
    except Exception as exc:  # noqa: BLE001
        precond_error = str(exc)

    if precond is None:
        if may_go_direct:
            state = LINEAR_SOLVER_MACHINE.require_transition(
                state,
                LinearSolverState.STAGNATED_FALLBACK,
                trigger="precond_fallback",
            ).to_state
            return _run_direct(state, used_fb=True)
        state = LINEAR_SOLVER_MACHINE.require_transition(
            state, LinearSolverState.FAILED, trigger="precond_failed"
        ).to_state
        return (
            np.full(n_dofs, np.nan, dtype=np.float64),
            LinearSolveReport(
                requested_method=cfg.method,
                method_used=effective,
                state=state,
                converged=False,
                iterations=0,
                relative_residual=float("inf"),
                n_dofs=n_dofs,
                wall_time_s=time.perf_counter() - t0,
                used_fallback=False,
                used_neural_deflation=False,
                reason=f"preconditioner failed: {precond_error}{no_direct}",
            ),
        )

    if use_deflation and neural_preconditioner is not None:
        precond = neural_preconditioner.wrap(mat_csr, precond)

    state = LINEAR_SOLVER_MACHINE.require_transition(
        state, LinearSolverState.ITERATING, trigger="start_krylov"
    ).to_state

    iters = 0
    # PCG_ILU uses GMRES internally because ILU(K) is non-symmetric even when K is SPD,
    # while PCG_JACOBI / PCG_SSOR / PCG_AMG preserve exact symmetry for CG.
    trouble: str | None = None
    sol_raw: FloatArray | None = None
    if effective in (
        LinearSolverMethod.PCG_JACOBI,
        LinearSolverMethod.PCG_SSOR,
        LinearSolverMethod.PCG_AMG,
    ):
        cg_sol, iters, trouble = _preconditioned_cg(
            mat_csr,
            rhs_arr,
            precond,
            target=max(cfg.rtol * rhs_norm, cfg.atol),
            max_iterations=cfg.max_iterations,
        )
        # GMRES does without a positive definite matrix, and the multigrid built for CG
        # serves it as well. The cheap preconditioners are too weak for that.
        if trouble is None or effective is not LinearSolverMethod.PCG_AMG:
            sol_raw = cg_sol
        else:
            effective = LinearSolverMethod.GMRES_AMG
    if sol_raw is None:
        restart = cfg.gmres_restart
        if effective is LinearSolverMethod.GMRES_AMG and sym:
            # A tangent with a negative eigenvalue: every restart forgets the direction
            # that belongs to it, so GMRES gets as many vectors as fit into 1 GB.
            restart = max(restart, min(200, int(1.0e9 / (8 * n_dofs))))
        sol_raw, gmres_iters, trouble = _restarted_gmres(
            mat_csr,
            rhs_arr,
            precond,
            target=max(cfg.rtol * rhs_norm, cfg.atol),
            restart=min(restart, n_dofs),
            max_iterations=cfg.max_iterations,
        )
        iters += gmres_iters

    sol = np.asarray(sol_raw, dtype=np.float64)
    finite = bool(np.all(np.isfinite(sol)))
    rel_res = (
        float(np.linalg.norm(mat_csr @ sol - rhs_arr)) / rhs_norm
        if finite
        else float("inf")
    )
    ok = (
        finite
        and trouble is None
        and (
            rel_res <= cfg.rtol * 10.0
            or rel_res * rhs_norm <= cfg.atol * 10.0
            or _as_exact_as_rounding_allows(mat_csr, sol, rhs_norm, rel_res * rhs_norm)
        )
    )

    if ok:
        state = LINEAR_SOLVER_MACHINE.require_transition(
            state, LinearSolverState.CONVERGED, trigger="krylov_converged"
        ).to_state
        return (
            sol,
            LinearSolveReport(
                requested_method=cfg.method,
                method_used=effective,
                state=state,
                converged=True,
                iterations=max(iters, 1),
                relative_residual=rel_res,
                n_dofs=n_dofs,
                wall_time_s=time.perf_counter() - t0,
                used_fallback=False,
                used_neural_deflation=use_deflation,
                reason="krylov-converged",
            ),
        )

    if may_go_direct:
        state = LINEAR_SOLVER_MACHINE.require_transition(
            state, LinearSolverState.STAGNATED_FALLBACK, trigger="krylov_fallback"
        ).to_state
        return _run_direct(state, used_fb=True)

    state = LINEAR_SOLVER_MACHINE.require_transition(
        state, LinearSolverState.FAILED, trigger="krylov_failed"
    ).to_state
    return (
        sol,
        LinearSolveReport(
            requested_method=cfg.method,
            method_used=effective,
            state=state,
            converged=False,
            iterations=iters,
            relative_residual=rel_res,
            n_dofs=n_dofs,
            wall_time_s=time.perf_counter() - t0,
            used_fallback=False,
            used_neural_deflation=use_deflation,
            reason=(
                f"krylov did not converge ({trouble}, rel_res={rel_res:.3e}){no_direct}"
            ),
        ),
    )


class SingularTangentError(RuntimeError):
    """A tangent could not be solved with: it is singular, or the solver stalled."""


class FactoredTangent:
    """One symmetric tangent that several right-hand sides are solved with.

    The matrix may be indefinite, as it is once a part has buckled. Up to
    ``config.direct_dof_threshold`` unknowns it is factored once. A larger one gets one
    multigrid, and the direct factor only where the iteration stalls, for instance
    within a hair of a limit point.

    ``positive``: the matrix is positive definite, as that of a held part under small
    loads is. It is then factored without a search for pivots, in a third of the time.
    """

    __slots__ = (
        "_config",
        "_factor",
        "_matrix",
        "_multigrid",
        "_positive",
        "_unknowns",
        "solves",
    )

    def __init__(
        self,
        matrix: csr_matrix | csc_matrix | FloatArray,
        *,
        config: LinearSolverConfig | None = None,
        unknowns: DisplacementUnknowns | None = None,
        positive: bool = False,
    ) -> None:
        self._config = LinearSolverConfig() if config is None else config
        self._positive = positive
        self._matrix = csr_matrix(matrix)
        self._unknowns = unknowns
        self._factor: Any | None = None
        self._multigrid: LinearOperator | None = None
        self.solves = 0
        n = int(self._matrix.shape[0])
        if n > self._config.direct_dof_threshold and is_pyamg_available():
            self._multigrid = _build_amg_preconditioner(self._matrix, unknowns)
        else:
            self._factorize()

    @property
    def _may_go_direct(self) -> bool:
        return (
            self._config.allow_fallback_to_direct
            and int(self._matrix.shape[0]) <= self._config.direct_fallback_dof_limit
        )

    def _factorize(self) -> None:
        try:
            columns = self._matrix.tocsc()
            self._factor = _quick_factor(columns) if self._positive else splu(columns)
        except RuntimeError as exc:  # SuperLU: "Factor is exactly singular"
            raise SingularTangentError(str(exc)) from exc

    def solve(self, rhs: FloatArray) -> FloatArray:
        """The solution for one right-hand side.

        Raises :class:`SingularTangentError` when there is none to be had.
        """
        self.solves += 1
        b = np.asarray(rhs, dtype=np.float64).reshape(-1)
        if self._factor is None:
            x, report = solve_linear_system(
                self._matrix,
                b,
                config=dataclasses.replace(
                    self._config,
                    method=LinearSolverMethod.PCG_AMG,
                    allow_fallback_to_direct=False,
                    # A stall costs little time where a direct solve can follow it.
                    max_iterations=(
                        min(self._config.max_iterations, 400)
                        if self._may_go_direct
                        else self._config.max_iterations
                    ),
                ),
                is_symmetric=True,
                unknowns=self._unknowns,
                multigrid=self._multigrid,
            )
            if report.converged:
                return x
            if not self._may_go_direct:
                raise SingularTangentError(report.reason)
            self._factorize()
        assert self._factor is not None
        x = np.asarray(self._factor.solve(b), dtype=np.float64)
        if not np.all(np.isfinite(x)):
            raise SingularTangentError("the direct solve returned non-finite values")
        return x


class TangentSequence:
    """Solver for the tangents of one load history, which differ little from each other.

    The coarse shapes of a multigrid that was built for one tangent serve the later ones
    too, mostly for no more iterations. They are made anew once those cost more than that.

    The factors of one tangent help with the later ones in the same way, and need far fewer
    iterations where the material hardly changes its volume. ``keep_factors_up_to`` says up
    to which size they are used in place of a multigrid.
    """

    #: Unknowns up to which every tangent is factorised.
    DIRECT_UP_TO = 7_000
    #: Building a multigrid takes about as long as this many iterations with it.
    ITERATIONS_TO_BUILD = 10
    #: Factors take about as long as this many iterations with them.
    ITERATIONS_TO_FACTOR = 60

    __slots__ = (
        "_direct_up_to",
        "_factors",
        "_iterations",
        "_keep_factors_up_to",
        "_multigrid",
        "_per_digit",
        "_unknowns",
        "builds",
    )

    def __init__(
        self,
        unknowns: DisplacementUnknowns,
        *,
        direct_up_to: int | None = None,
        keep_factors_up_to: int = 0,
    ) -> None:
        """``direct_up_to``: in place of :attr:`DIRECT_UP_TO`. A flat part one or two
        elements thick is factorised quickly at ten times that size, while its long and
        thin elements are hard on a multigrid."""
        self._unknowns = unknowns
        self._direct_up_to = self.DIRECT_UP_TO if direct_up_to is None else direct_up_to
        self._keep_factors_up_to = keep_factors_up_to
        self._factors: Any | None = None
        self._iterations: list[int] = []  # of every solve with these factors
        self._multigrid: Any | None = None
        self._per_digit = 0.0  # iterations of a new multigrid for a digit of accuracy
        self.builds = 0

    def solve(
        self,
        matrix: csr_matrix,
        rhs: FloatArray,
        *,
        rtol: float,
        is_symmetric: bool | None,
    ) -> tuple[FloatArray, LinearSolveReport]:
        """Solve ``matrix @ x = rhs`` to ``rtol``, or exactly where the part is small.

        ``is_symmetric``: ``None`` looks at the matrix.
        """
        if is_symmetric is None:
            is_symmetric = _check_matrix_symmetry(matrix)
        config = LinearSolverConfig(rtol=rtol, direct_dof_threshold=self._direct_up_to)
        n = int(matrix.shape[0])
        if self._direct_up_to < n <= self._keep_factors_up_to and is_symmetric:
            solved = self._with_factors(matrix, rhs, rtol)
            if solved is not None:
                return solved
        if n <= self._direct_up_to or not is_pyamg_available():
            return solve_linear_system(
                matrix,
                rhs,
                config=config,
                is_symmetric=is_symmetric,
                unknowns=self._unknowns,
            )
        digits = max(-math.log10(rtol), 1.0)
        balanced = matrix if is_symmetric else (0.5 * (matrix + matrix.T)).tocsr()
        if self._multigrid is not None:
            self._multigrid = _with_other_matrix(
                self._multigrid, balanced, self._unknowns
            )
            most = math.ceil(self._per_digit * digits) + self.ITERATIONS_TO_BUILD
            x, report = solve_linear_system(
                matrix,
                rhs,
                # Past that a new one is the better way, not a direct solve.
                config=dataclasses.replace(
                    config, max_iterations=2 * most, allow_fallback_to_direct=False
                ),
                is_symmetric=is_symmetric,
                unknowns=self._unknowns,
                multigrid=_as_preconditioner(self._multigrid, self._unknowns),
            )
            if report.iterations > most or not report.converged:
                self._multigrid = None
            if report.converged:
                return x, report
        try:
            self._multigrid = _build_multigrid(balanced, self._unknowns)
            self.builds += 1
        except Exception:  # noqa: BLE001 - the solve below builds its own and reports it
            self._multigrid = None
        x, report = solve_linear_system(
            matrix,
            rhs,
            config=config,
            is_symmetric=is_symmetric,
            unknowns=self._unknowns,
            multigrid=(
                None
                if self._multigrid is None
                else _as_preconditioner(self._multigrid, self._unknowns)
            ),
        )
        if report.used_fallback or not report.converged:
            self._multigrid = None
        self._per_digit = report.iterations / digits
        return x, report

    def _with_factors(
        self, matrix: csr_matrix, rhs: FloatArray, rtol: float
    ) -> tuple[FloatArray, LinearSolveReport] | None:
        """Solve with the factors of this tangent or of an earlier one, if that works."""
        t0 = time.perf_counter()
        n, size = len(rhs), float(np.linalg.norm(rhs))
        if not size > 0.0 or not np.isfinite(size):
            return None
        x: FloatArray = np.zeros(n)
        iterations, stopped = 0, "there are no factors yet"
        if self._factors is not None:
            x, iterations, reason = _preconditioned_cg(
                matrix,
                rhs,
                LinearOperator((n, n), matvec=self._factors.solve, dtype=np.float64),
                target=rtol * size,
                max_iterations=self.ITERATIONS_TO_FACTOR,
            )
            stopped = reason or ""
            self._iterations.append(iterations)
            # New ones pay once a solve costs more than all of them did on average.
            count = len(self._iterations)
            if iterations * count > self.ITERATIONS_TO_FACTOR + sum(self._iterations):
                self._factors = None
        if stopped:
            try:
                self._factors = _quick_factor(matrix.tocsc())
            except RuntimeError:  # a zero pivot
                self._factors = None
                return None
            self.builds += 1
            self._iterations = []
            x = np.asarray(self._factors.solve(rhs), dtype=np.float64)
        off = float(np.linalg.norm(matrix @ x - rhs)) / size
        if not off <= 1.1 * rtol:
            self._factors = None
            return None
        return x, LinearSolveReport(
            requested_method=LinearSolverMethod.DIRECT,
            method_used=LinearSolverMethod.DIRECT,
            state=LinearSolverState.CONVERGED,
            converged=True,
            iterations=iterations,
            relative_residual=off,
            n_dofs=n,
            wall_time_s=time.perf_counter() - t0,
            used_fallback=False,
            used_neural_deflation=False,
            reason="new-factors" if stopped else "earlier-factors",
        )


class SparseLinearSolver3D:
    """Concrete :class:`LinearSolver3D` wrapping :func:`solve_linear_system`."""

    def __init__(self, config: LinearSolverConfig | None = None) -> None:
        self.config = LinearSolverConfig() if config is None else config

    def solve(
        self,
        matrix: csr_matrix | csc_matrix,
        rhs: FloatArray,
        *,
        is_symmetric: bool = True,
        neural_preconditioner: NeuralCoarsePreconditioner | None = None,
        unknowns: DisplacementUnknowns | None = None,
    ) -> tuple[FloatArray, LinearSolveReport]:
        return solve_linear_system(
            matrix,
            rhs,
            config=self.config,
            is_symmetric=is_symmetric,
            neural_preconditioner=neural_preconditioner,
            unknowns=unknowns,
        )


__all__ = (
    "LINEAR_SOLVER_CONFIG_SCHEMA",
    "LINEAR_SOLVER_MACHINE",
    "LINEAR_SOLVE_REPORT_SCHEMA",
    "DisplacementUnknowns",
    "FactoredTangent",
    "LinearSolveReport",
    "LinearSolver3D",
    "LinearSolverConfig",
    "LinearSolverMethod",
    "LinearSolverState",
    "NeuralCoarsePreconditioner",
    "SingularTangentError",
    "SparseLinearSolver3D",
    "TangentSequence",
    "is_pyamg_available",
    "solve_linear_system",
)
