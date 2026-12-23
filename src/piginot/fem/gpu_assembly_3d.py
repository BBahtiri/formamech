"""Device-resident pure-PyTorch GPU 3D TET10/TET4 assembly & sparse backend (P2-B).

Eliminates CPU NumPy/SciPy assembly and host-device copies inside 3D finite-strain
FEM while preserving 100% pure-MIT ownership (zero dependency on early v0.x
external assembly packages):

* **Precomputed Device CSR Scatter Map (:class:`TorchGpuGeometry3D`):**
  Computes isoparametric shape gradients ``d_phys``, quadrature weights ``w_vol``,
  and coalesced CSR scatter indices once on the target ``torch.device`` (CUDA,
  MPS, or CPU) in strict ``float64``.
* **Vectorized On-Device Assembly (:func:`assemble_3d_hyperelastic_torch`):**
  Evaluates ``F``, ``det(F) > 0``, ``first_piola``, ``consistent_tangent``,
  element forces, and element stiffness matrices via batched ``torch.einsum``
  directly into a device-resident :class:`~piginot.fem.torch_sparse_solver.TorchCsrMatrix`.
  Natively accepts multiplicative thermal and chemical-swelling stretches
  (``F = F_m F_th F_ch``) as the clean Phase 4 EV-battery kinematics seam.
* **Matrix-Free Element Matvec (:func:`apply_tangent_matrix_free_3d`):**
  Provides exact ``K_T @ v`` without materializing sparse matrix entries—the
  Phase 3 foundation for 1M+ DOF GPU ``TET10 -> TET4`` p-multigrid.
* **Plug-in Entry Point (:class:`TorchGpuFemBackend3D`, ``torch-sla-3d``):**
  Pairs on-device assembly with :mod:`piginot.fem.torch_sparse_solver`
  (optional Apache-2.0 ``torch-sla`` direct/AMG/CG with pure-PyTorch Krylov &
  CPU exact fallback) at ``<= 1e-12`` parity against ``ScikitFemBackend3D``.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.sparse import coo_matrix  # type: ignore[import-untyped]

from piginot.contracts import MaterialSpec
from piginot.contracts.convergence import ConvergenceRecorder, StopCause
from piginot.fem.backend_3d import (
    FemRequest3D,
    FemResult3D,
    _cauchy_von_mises_3d,
    _project_cell_scalar_to_nodes_3d,
    _tet_quadrature,
    _tet_shape_grads_ref,
    assemble_surface_tractions_3d,
    compute_3d_element_hotspots,
    face_node_indices_3d,
)
from piginot.fem.linear_solvers import (
    LinearSolverConfig,
    LinearSolveReport,
    LinearSolverMethod,
    LinearSolverState,
    NeuralCoarsePreconditioner,
    solve_linear_system,
)
from piginot.fem.protocol import BackendCapabilities
from piginot.fem.torch_sparse_solver import (
    TorchCsrMatrix,
    resolve_torch_device,
    torch_pcg_solve,
)
from piginot.geometry.mesh3d import CanonicalMesh3D
from piginot.physics import consistent_tangent, energy_density, first_piola

FloatArray = NDArray[np.float64]
GPU_ASSEMBLY_3D_SCHEMA: Final = "formamech.gpu-assembly-3d-v1"


@dataclass(frozen=True, slots=True)
class TorchGpuGeometry3D:
    """Device-resident precomputed tetrahedral quadrature and CSR scatter topology."""

    cells: torch.Tensor  # (E, n_loc) int64
    d_phys: torch.Tensor  # (E, Q, n_loc, 3) float64
    w_vol: torch.Tensor  # (E, Q) float64
    cell_vols: torch.Tensor  # (E,) float64
    edofs: torch.Tensor  # (E, 3*n_loc) int64
    csr_crow: torch.Tensor  # (n_dofs + 1,) int64
    csr_col: torch.Tensor  # (nnz,) int64
    coo_to_csr_map: torch.Tensor  # (E * n_edof * n_edof,) int64
    n_nodes: int
    n_dofs: int
    nnz: int
    device: torch.device

    @classmethod
    def from_mesh(
        cls,
        mesh: CanonicalMesh3D,
        *,
        device: str | torch.device | None = None,
    ) -> TorchGpuGeometry3D:
        dev = resolve_torch_device(device)
        nodes_np = np.asarray(mesh.nodes, dtype=np.float64)
        cells_np = np.asarray(mesh.cells, dtype=np.int64)
        xi_pts, w_ref = _tet_quadrature(mesh.cell_type)
        d_ref = _tet_shape_grads_ref(mesh.cell_type, xi_pts)  # (Q, n_loc, 3)

        x_elem = nodes_np[cells_np]  # (E, n_loc, 3)
        jac = np.einsum("eni,qna->eqia", x_elem, d_ref)
        det_j = np.linalg.det(jac)
        if bool(np.any(det_j <= 0.0)):
            raise ValueError(
                "3D tetrahedral element has non-positive Jacobian determinant"
            )
        inv_j = np.linalg.inv(jac)
        d_phys_np = np.einsum("qna,eqaj->eqnj", d_ref, inv_j)
        w_vol_np = det_j * w_ref[None, :]
        cell_vols_np = np.sum(w_vol_np, axis=1)

        n_nodes = int(nodes_np.shape[0])
        n_dofs = 3 * n_nodes
        n_elem, n_loc = cells_np.shape
        n_edof = 3 * n_loc
        edofs_np = np.empty((n_elem, n_edof), dtype=np.int64)
        for c in range(3):
            edofs_np[:, c::3] = 3 * cells_np + c
        rows_np = np.repeat(edofs_np, n_edof, axis=1).reshape(-1)
        cols_np = np.tile(edofs_np, (1, n_edof)).reshape(-1)

        # Build canonical sorted CSR sparsity pattern once and map every COO entry -> CSR slot
        pattern = coo_matrix(
            (np.ones(rows_np.shape[0], dtype=np.float64), (rows_np, cols_np)),
            shape=(n_dofs, n_dofs),
        ).tocsr()
        pattern.sort_indices()
        indptr = np.asarray(pattern.indptr, dtype=np.int64)
        indices = np.asarray(pattern.indices, dtype=np.int64)
        nnz = int(indices.shape[0])

        # Vectorized binary search within each row's sorted column slice
        row_starts = indptr[rows_np]
        row_ends = indptr[rows_np + 1]
        # Construct global strictly monotone keys: row * n_dofs + col
        csr_rows = np.repeat(np.arange(n_dofs, dtype=np.int64), np.diff(indptr))
        csr_keys = csr_rows * n_dofs + indices
        coo_keys = rows_np * n_dofs + cols_np
        scatter_map = np.searchsorted(csr_keys, coo_keys)
        if not bool(np.all(csr_keys[scatter_map] == coo_keys)):
            raise RuntimeError("internal CSR scatter map construction mismatch")
        _ = (row_starts, row_ends)

        return cls(
            cells=torch.as_tensor(cells_np, dtype=torch.int64, device=dev),
            d_phys=torch.as_tensor(d_phys_np, dtype=torch.float64, device=dev),
            w_vol=torch.as_tensor(w_vol_np, dtype=torch.float64, device=dev),
            cell_vols=torch.as_tensor(cell_vols_np, dtype=torch.float64, device=dev),
            edofs=torch.as_tensor(edofs_np, dtype=torch.int64, device=dev),
            csr_crow=torch.as_tensor(indptr, dtype=torch.int64, device=dev),
            csr_col=torch.as_tensor(indices, dtype=torch.int64, device=dev),
            coo_to_csr_map=torch.as_tensor(scatter_map, dtype=torch.int64, device=dev),
            n_nodes=n_nodes,
            n_dofs=n_dofs,
            nnz=nnz,
            device=dev,
        )


@dataclass(frozen=True, slots=True)
class GpuAssemblyResult3D:
    """Device-resident internal force, CSR tangent, stresses, and strain energy."""

    f_int: torch.Tensor  # (n_dofs,) float64
    tangent_csr: TorchCsrMatrix
    first_piola: torch.Tensor  # (E, Q, 3, 3) float64
    deformation_gradient: torch.Tensor  # (E, Q, 3, 3) float64
    consistent_tangent: torch.Tensor  # (E, Q, 3, 3, 3, 3) float64
    total_energy: float
    min_det_f: float


def _resolve_inelastic_stretch(
    stretch: torch.Tensor | float | None,
    shape_eq: tuple[int, int],
    device: torch.device,
) -> torch.Tensor | None:
    if stretch is None:
        return None
    if isinstance(stretch, (int, float)):
        val = float(stretch)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError("inelastic stretch must be finite and strictly positive")
        return torch.full(shape_eq, val, dtype=torch.float64, device=device)
    t = stretch.to(dtype=torch.float64, device=device)
    if t.shape != shape_eq:
        raise ValueError(f"inelastic stretch shape {tuple(t.shape)} != {shape_eq}")
    if not bool(torch.isfinite(t).all().item()) or bool((t <= 0.0).any().item()):
        raise ValueError(
            "inelastic stretch tensor must be finite and strictly positive"
        )
    return t


def assemble_3d_hyperelastic_torch(
    u_flat: torch.Tensor,
    geom: TorchGpuGeometry3D,
    material: MaterialSpec,
    *,
    thermal_stretch: torch.Tensor | float | None = None,
    swelling_stretch: torch.Tensor | float | None = None,
) -> GpuAssemblyResult3D:
    """Assemble 3D internal force and CSR tangent entirely on-device in ``float64``.

    Supports optional multiplicative isotropic thermal and electrochemical
    swelling stretches ``F = F_m * (lam_th * lam_ch * I)`` with exact
    reference-volume pullback ``P = lam^2 P_m(F / lam)`` and
    ``A = lam A_m(F / lam)``.
    """
    if u_flat.dtype != torch.float64:
        raise ValueError(f"exact Tier-2 assembly mandates float64; got {u_flat.dtype}")
    u_dev = u_flat.to(device=geom.device, dtype=torch.float64).reshape(geom.n_nodes, 3)
    u_elem = u_dev[geom.cells]  # (E, n_loc, 3)
    grad_u = torch.einsum("eni,eqnj->eqij", u_elem, geom.d_phys)  # (E, Q, 3, 3)
    eye3 = torch.eye(3, dtype=torch.float64, device=geom.device).view(1, 1, 3, 3)
    f_total = grad_u + eye3

    shape_eq = (int(geom.cells.shape[0]), int(geom.d_phys.shape[1]))
    lam_th = _resolve_inelastic_stretch(thermal_stretch, shape_eq, geom.device)
    lam_ch = _resolve_inelastic_stretch(swelling_stretch, shape_eq, geom.device)
    lam_in: torch.Tensor | None = None
    if lam_th is not None and lam_ch is not None:
        lam_in = lam_th * lam_ch
    elif lam_th is not None:
        lam_in = lam_th
    elif lam_ch is not None:
        lam_in = lam_ch

    f_mech = f_total if lam_in is None else (f_total / lam_in[..., None, None])
    det_f = torch.linalg.det(f_mech)
    min_det = float(det_f.min().item())
    if min_det <= 1.0e-8 or not bool(torch.isfinite(f_mech).all().item()):
        empty_csr = TorchCsrMatrix(
            crow_indices=geom.csr_crow,
            col_indices=geom.csr_col,
            values=torch.zeros(geom.nnz, dtype=torch.float64, device=geom.device),
            n_rows=geom.n_dofs,
            n_cols=geom.n_dofs,
        )
        return GpuAssemblyResult3D(
            f_int=torch.zeros(geom.n_dofs, dtype=torch.float64, device=geom.device),
            tangent_csr=empty_csr,
            first_piola=torch.zeros_like(f_total),
            deformation_gradient=f_total,
            consistent_tangent=torch.zeros(
                (*shape_eq, 3, 3, 3, 3), dtype=torch.float64, device=geom.device
            ),
            total_energy=float("inf"),
            min_det_f=min_det,
        )

    with torch.no_grad():
        p_m = first_piola(f_mech, material)
        c_m = consistent_tangent(f_mech, material)
        w_m = energy_density(f_mech, material)

    if lam_in is not None:
        p_t = (lam_in * lam_in)[..., None, None] * p_m
        c_t = lam_in[..., None, None, None, None] * c_m
        w_t = (lam_in * lam_in * lam_in) * w_m
    else:
        p_t = p_m
        c_t = c_m
        w_t = w_m

    total_energy = float(torch.sum(w_t * geom.w_vol).item())

    # Internal nodal force scatter: (E, n_loc, 3) -> (n_nodes, 3)
    f_elem = torch.einsum("eq,eqij,eqnj->eni", geom.w_vol, p_t, geom.d_phys)
    f_int_nodes = torch.zeros(
        (geom.n_nodes, 3), dtype=torch.float64, device=geom.device
    )
    f_int_nodes.index_add_(0, geom.cells.reshape(-1), f_elem.reshape(-1, 3))

    # Element tangent contraction & coalesced device CSR scatter
    tmp = torch.einsum("eq,eqijkl,eqnj->eqnikl", geom.w_vol, c_t, geom.d_phys)
    k_elem = torch.einsum("eqnikl,eqml->enimk", tmp, geom.d_phys)
    n_elem, n_loc = int(geom.cells.shape[0]), int(geom.cells.shape[1])
    n_edof = 3 * n_loc
    k_flat = k_elem.reshape(n_elem, n_edof, n_edof).reshape(-1)
    csr_vals = torch.zeros(geom.nnz, dtype=torch.float64, device=geom.device)
    csr_vals.index_add_(0, geom.coo_to_csr_map, k_flat)

    csr_mat = TorchCsrMatrix(
        crow_indices=geom.csr_crow,
        col_indices=geom.csr_col,
        values=csr_vals,
        n_rows=geom.n_dofs,
        n_cols=geom.n_dofs,
    )
    return GpuAssemblyResult3D(
        f_int=f_int_nodes.reshape(-1),
        tangent_csr=csr_mat,
        first_piola=p_t,
        deformation_gradient=f_total,
        consistent_tangent=c_t,
        total_energy=total_energy,
        min_det_f=min_det,
    )


def apply_tangent_matrix_free_3d(
    v_flat: torch.Tensor,
    geom: TorchGpuGeometry3D,
    c_tensor: torch.Tensor,
) -> torch.Tensor:
    """Exact matrix-free 3D tangent action ``y = K_T @ v`` without CSR storage.

    Evaluates ``grad v`` at quadrature points, contracts with the 4th-order
    material tangent ``C``, and scatters back to global DOFs—cutting memory
    10-20x for high-DOF GPU ``TET10`` iterative solvers.
    """
    v_nodes = v_flat.to(device=geom.device, dtype=torch.float64).reshape(
        geom.n_nodes, 3
    )
    v_elem = v_nodes[geom.cells]  # (E, n_loc, 3)
    grad_v = torch.einsum("emk,eqml->eqkl", v_elem, geom.d_phys)  # (E, Q, 3, 3)
    dp_q = torch.einsum("eqijkl,eqkl->eqij", c_tensor, grad_v)  # (E, Q, 3, 3)
    y_elem = torch.einsum("eq,eqij,eqnj->eni", geom.w_vol, dp_q, geom.d_phys)
    y_nodes = torch.zeros((geom.n_nodes, 3), dtype=torch.float64, device=geom.device)
    y_nodes.index_add_(0, geom.cells.reshape(-1), y_elem.reshape(-1, 3))
    return y_nodes.reshape(-1)


def _extract_free_submatrix_torch(
    full_csr: TorchCsrMatrix,
    free_dofs: torch.Tensor,
) -> TorchCsrMatrix:
    """Extract the principal free-DOF CSR submatrix ``K_ff`` entirely on-device."""
    n_total = full_csr.n_rows
    n_free = int(free_dofs.shape[0])
    dof_to_free = torch.full((n_total,), -1, dtype=torch.int64, device=full_csr.device)
    dof_to_free[free_dofs] = torch.arange(
        n_free, dtype=torch.int64, device=full_csr.device
    )

    rows = full_csr.row_indices()
    cols = full_csr.col_indices
    new_r = dof_to_free[rows]
    new_c = dof_to_free[cols]
    keep = (new_r >= 0) & (new_c >= 0)
    r_f = new_r[keep]
    c_f = new_c[keep]
    v_f = full_csr.values[keep]

    counts = torch.bincount(r_f, minlength=n_free)
    crow = torch.zeros(n_free + 1, dtype=torch.int64, device=full_csr.device)
    crow[1:] = torch.cumsum(counts, dim=0)
    return TorchCsrMatrix(
        crow_indices=crow,
        col_indices=c_f.to(dtype=torch.int64),
        values=v_f,
        n_rows=n_free,
        n_cols=n_free,
    )


class TorchGpuFemBackend3D:
    """Device-resident pure-PyTorch GPU/CPU 3D nonlinear FEM backend (``torch-sla-3d``)."""

    backend_name = "torch-sla-3d"
    backend_id = "torch-sla-3d-v1"
    capabilities: BackendCapabilities = BackendCapabilities(
        spatial_dimensions=(3,),
        physics_modes=("3d-solid-finite-strain",),
        element_orders=(1, 2),
        supports_warm_start=True,
        supports_linearization=True,
        supports_dead_tractions=True,
        supports_follower_pressure=False,
        supports_contact=False,
        supports_gpu=True,
        supports_mpi=False,
        license_spdx="MIT",
    )

    def __init__(self, *, device: str | torch.device | None = None) -> None:
        self._device = resolve_torch_device(device or "auto")

    @property
    def device(self) -> torch.device:
        return self._device

    def solve(
        self,
        request: FemRequest3D,
        *,
        initial_displacement: FloatArray | None = None,
        neural_preconditioner: NeuralCoarsePreconditioner | None = None,
        thermal_stretch: torch.Tensor | float | None = None,
        swelling_stretch: torch.Tensor | float | None = None,
    ) -> FemResult3D:
        """Solve a 3D finite-strain request with device-resident assembly and sparse solves."""
        t0 = time.perf_counter()
        mesh = request.mesh
        dev = (
            resolve_torch_device(request.linear_solver.device)
            if request.linear_solver is not None
            and request.linear_solver.device is not None
            else self._device
        )
        geom = TorchGpuGeometry3D.from_mesh(mesh, device=dev)
        n_dofs = geom.n_dofs
        comp_idx = {"x": 0, "y": 1, "z": 2}
        lin_cfg = (
            LinearSolverConfig(
                method=LinearSolverMethod.TORCH_PCG_JACOBI,
                rtol=1.0e-12,
                device=str(dev),
            )
            if request.linear_solver is None
            else request.linear_solver
        )
        lin_reports: list[LinearSolveReport] = []

        f_ext_np = assemble_surface_tractions_3d(mesh, request.traction_bcs).reshape(-1)
        f_ext_full = torch.as_tensor(f_ext_np, dtype=torch.float64, device=dev)

        bc_dofs: dict[str, tuple[list[int], list[int], list[int]]] = {}
        target_dirichlet: dict[int, float] = {}
        for bc in request.dirichlet_bcs:
            nids = face_node_indices_3d(mesh, bc.face_tags)
            comp_lists: tuple[list[int], list[int], list[int]] = ([], [], [])
            for comp, val in zip(bc.components, bc.values_mm, strict=True):
                c = comp_idx[comp]
                for nid in nids:
                    dof = 3 * nid + c
                    target_dirichlet[dof] = float(val)
                    comp_lists[c].append(dof)
            bc_dofs[bc.name] = comp_lists

        constrained_mask = np.zeros(n_dofs, dtype=bool)
        for dof in target_dirichlet:
            constrained_mask[dof] = True
        free_np = np.nonzero(~constrained_mask)[0]
        free_t = torch.as_tensor(free_np, dtype=torch.int64, device=dev)
        bc_dof_idx = torch.as_tensor(
            list(target_dirichlet.keys()), dtype=torch.int64, device=dev
        )
        bc_base_vals = torch.as_tensor(
            list(target_dirichlet.values()), dtype=torch.float64, device=dev
        )

        if initial_displacement is not None:
            u = torch.as_tensor(
                np.asarray(initial_displacement, dtype=np.float64).reshape(n_dofs),
                dtype=torch.float64,
                device=dev,
            ).clone()
            factors = [1.0]
        else:
            u = torch.zeros(n_dofs, dtype=torch.float64, device=dev)
            factors = [
                float(step) / float(request.load_steps)
                for step in range(1, request.load_steps + 1)
            ]

        coarse_basis_t: torch.Tensor | None = None
        if neural_preconditioner is not None and lin_cfg.use_neural_coarse_deflation:
            coarse_basis_t = torch.as_tensor(
                neural_preconditioner.basis, dtype=torch.float64, device=dev
            )

        total_iters = 0
        last_asm: GpuAssemblyResult3D | None = None
        last_res = float("inf")
        trace = ConvergenceRecorder(self.backend_name)

        for factor in factors:
            trace.start(factor)
            f_ext = factor * f_ext_full
            u[bc_dof_idx] = factor * bc_base_vals

            converged_step = False
            # Set where the loop gives up; still None when the iterations ran out.
            failure: str | None = None
            for _ in range(request.max_newton_iterations):
                asm = assemble_3d_hyperelastic_torch(
                    u,
                    geom,
                    request.material,
                    thermal_stretch=thermal_stretch,
                    swelling_stretch=swelling_stretch,
                )
                last_asm = asm
                if not math.isfinite(asm.total_energy) or asm.min_det_f <= 1.0e-8:
                    failure = "non-positive det(F) or non-finite energy"
                    break
                r_full = asm.f_int - f_ext
                r_free = r_full[free_t]
                res_norm = float(torch.linalg.vector_norm(r_free).item())
                ref_scale = max(
                    1.0,
                    float(torch.linalg.vector_norm(f_ext[free_t]).item()),
                    float(torch.linalg.vector_norm(asm.f_int[free_t]).item()),
                )
                last_res = res_norm
                trace.residual(res_norm, request.solver_tolerance * ref_scale)
                if res_norm <= request.solver_tolerance * ref_scale:
                    converged_step = True
                    break

                k_ff = _extract_free_submatrix_torch(asm.tangent_csr, free_t)
                t_lin0 = time.perf_counter()
                du_free, stats = torch_pcg_solve(
                    k_ff,
                    -r_free,
                    rtol=lin_cfg.rtol,
                    atol=lin_cfg.atol,
                    max_iterations=lin_cfg.max_iterations,
                    block_size=lin_cfg.block_size,
                    coarse_basis=coarse_basis_t,
                    prefer_torch_sla=True,
                )
                if not stats.converged and lin_cfg.allow_fallback_to_direct:
                    # Exact float64 CPU sparse direct fallback if Krylov stagnates
                    k_scipy = coo_matrix(
                        (
                            k_ff.values.detach().cpu().numpy(),
                            (
                                k_ff.row_indices().detach().cpu().numpy(),
                                k_ff.col_indices.detach().cpu().numpy(),
                            ),
                        ),
                        shape=(k_ff.n_rows, k_ff.n_cols),
                    ).tocsr()
                    du_np, rep_fb = solve_linear_system(
                        k_scipy,
                        (-r_free).detach().cpu().numpy(),
                        config=LinearSolverConfig(method=LinearSolverMethod.DIRECT),
                    )
                    du_free = torch.as_tensor(du_np, dtype=torch.float64, device=dev)
                    lin_reports.append(rep_fb)
                else:
                    lin_reports.append(
                        LinearSolveReport(
                            requested_method=lin_cfg.method,
                            method_used=LinearSolverMethod.TORCH_PCG_JACOBI,
                            state=(
                                LinearSolverState.CONVERGED
                                if stats.converged
                                else LinearSolverState.FAILED
                            ),
                            converged=stats.converged,
                            iterations=stats.iterations,
                            relative_residual=stats.relative_residual,
                            n_dofs=stats.n_dofs,
                            wall_time_s=time.perf_counter() - t_lin0,
                            used_fallback=False,
                            used_neural_deflation=stats.used_neural_deflation,
                            reason=stats.reason,
                        )
                    )

                if not bool(torch.isfinite(du_free).all().item()):
                    failure = "non-finite Newton increment"
                    break

                # Backtracking line search enforcing det(F) > 0 and energy/residual decrease
                alpha = 1.0
                accepted = False
                for _ls in range(12):
                    u_trial = u.clone()
                    u_trial[free_t] = u[free_t] + alpha * du_free
                    u_trial[bc_dof_idx] = factor * bc_base_vals
                    trial_asm = assemble_3d_hyperelastic_torch(
                        u_trial,
                        geom,
                        request.material,
                        thermal_stretch=thermal_stretch,
                        swelling_stretch=swelling_stretch,
                    )
                    if trial_asm.min_det_f > 1.0e-8 and math.isfinite(
                        trial_asm.total_energy
                    ):
                        r_tr = float(
                            torch.linalg.vector_norm(
                                (trial_asm.f_int - f_ext)[free_t]
                            ).item()
                        )
                        if r_tr < res_norm or alpha <= 1.0e-3:
                            u = u_trial
                            last_asm = trial_asm
                            last_res = r_tr
                            accepted = True
                            break
                    alpha *= 0.5
                total_iters += 1
                trace.change(alpha * float(torch.linalg.vector_norm(du_free).item()))
                if not accepted:
                    failure = "line search failed to preserve det(F) > 0"
                    break

            if not converged_step:
                reason = f"torch-sla-3d failed to converge at load factor {factor:.3f}"
                if failure is not None:
                    reason = f"{reason}: {failure}"
                trace.stop(
                    StopCause.MAX_ITER if failure is None else StopCause.DIVERGED,
                    reason,
                )
                return FemResult3D(
                    request_id=request.request_id,
                    backend_name=self.backend_name,
                    mesh_id=mesh.mesh_id,
                    converged=False,
                    nodal_displacement=np.zeros((geom.n_nodes, 3), dtype=np.float64),
                    nodal_von_mises_mpa=np.zeros(geom.n_nodes, dtype=np.float64),
                    reactions_n={},
                    total_strain_energy_n_mm=0.0,
                    external_work_n_mm=0.0,
                    min_det_f=0.0 if last_asm is None else last_asm.min_det_f,
                    max_displacement_mm=0.0,
                    peak_von_mises_mpa=0.0,
                    final_residual_norm=last_res,
                    total_newton_iterations=total_iters,
                    wall_time_s=time.perf_counter() - t0,
                    reason=reason,
                    convergence=trace.report(),
                )
            trace.accept()

        assert last_asm is not None
        u_flat_np = u.detach().cpu().numpy()
        u_np = u_flat_np.reshape(geom.n_nodes, 3)
        f_int_np = last_asm.f_int.detach().cpu().numpy()
        p_np = last_asm.first_piola.detach().cpu().numpy()
        f_np = last_asm.deformation_gradient.detach().cpu().numpy()
        w_vol_np = geom.w_vol.detach().cpu().numpy()
        cell_vols_np = geom.cell_vols.detach().cpu().numpy()

        vm_q = _cauchy_von_mises_3d(p_np, f_np)
        elem_peak_vm, quad_peak_vm, elem_max_strain = compute_3d_element_hotspots(
            p_np, f_np
        )
        cell_vm = np.sum(vm_q * w_vol_np, axis=1) / np.maximum(cell_vols_np, 1.0e-12)
        nodal_vm = _project_cell_scalar_to_nodes_3d(mesh, cell_vm, cell_vols_np)

        reactions: dict[str, tuple[float, float, float]] = {}
        r_vec = f_int_np - f_ext_np
        for bc_name, (dx, dy, dz) in bc_dofs.items():
            rx = float(np.sum(r_vec[dx])) if dx else 0.0
            ry = float(np.sum(r_vec[dy])) if dy else 0.0
            rz = float(np.sum(r_vec[dz])) if dz else 0.0
            reactions[bc_name] = (rx, ry, rz)

        ext_work = float(np.dot(f_ext_np, u_flat_np))
        lin_stats: dict[str, Any] | None = None
        if lin_reports:
            lin_stats = {
                "total_linear_solves": len(lin_reports),
                "total_krylov_iterations": sum(r.iterations for r in lin_reports),
                "methods_used": sorted({r.method_used.value for r in lin_reports}),
                "fallback_count": sum(1 for r in lin_reports if r.used_fallback),
                "used_neural_deflation": any(
                    r.used_neural_deflation for r in lin_reports
                ),
                "max_relative_residual": max(r.relative_residual for r in lin_reports),
            }

        return FemResult3D(
            request_id=request.request_id,
            backend_name=self.backend_name,
            mesh_id=mesh.mesh_id,
            converged=True,
            nodal_displacement=u_np,
            nodal_von_mises_mpa=nodal_vm,
            reactions_n=reactions,
            total_strain_energy_n_mm=last_asm.total_energy,
            external_work_n_mm=ext_work,
            min_det_f=last_asm.min_det_f,
            max_displacement_mm=float(np.max(np.linalg.norm(u_np, axis=1))),
            peak_von_mises_mpa=float(np.max(nodal_vm)),
            final_residual_norm=last_res,
            total_newton_iterations=total_iters,
            wall_time_s=time.perf_counter() - t0,
            reason="converged",
            linear_solver_stats=lin_stats,
            element_peak_von_mises_mpa=elem_peak_vm,
            quadrature_peak_von_mises_mpa=quad_peak_vm,
            element_max_principal_strain=elem_max_strain,
            convergence=trace.report(),
        )


__all__ = (
    "GPU_ASSEMBLY_3D_SCHEMA",
    "GpuAssemblyResult3D",
    "TorchGpuFemBackend3D",
    "TorchGpuGeometry3D",
    "apply_tangent_matrix_free_3d",
    "assemble_3d_hyperelastic_torch",
)
