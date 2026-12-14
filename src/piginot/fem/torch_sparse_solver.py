"""Differentiable PyTorch sparse linear solvers & implicit adjoints (Track 3C).

Provides CPU and CUDA-native sparse Krylov solvers (Preconditioned Conjugate
Gradient for SPD tangents and Preconditioned BiCGSTAB for unsymmetric systems)
with vectorized nodal block-Jacobi preconditioning, optional two-level neural
coarse-space deflation, optional ``torch-sla`` backend acceleration, and an
exact ``O(nnz)`` implicit-function-theorem ``torch.autograd.Function`` adjoint
(``torch_sparse_solve_adjoint`` / ``torch_coo_solve_adjoint``).

Pure-MIT zero-extra-dependency design: requires only PyTorch and SciPy/NumPy
already in FormaMech; automatically leverages CUDA or optional ``torch_sla``
when installed without breaking CPU-only installations.
"""

from __future__ import annotations

import importlib
import math
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.sparse import csc_matrix, csr_matrix  # type: ignore[import-untyped]

FloatArray = NDArray[np.float64]
TORCH_SPARSE_SOLVER_SCHEMA: Final = "formamech.torch-sparse-solver-v1"


def is_torch_sla_available() -> bool:
    """Return ``True`` when optional ``torch_sla`` GPU sparse solver is importable."""
    try:
        importlib.import_module("torch_sla")
    except ImportError:
        return False
    return True


def diagnose_torch_sla() -> dict[str, Any]:
    """Return actionable runtime & ABI diagnostics for optional ``torch-sla`` backends."""
    cuda_ok = bool(torch.cuda.is_available())
    info: dict[str, Any] = {
        "torch_version": str(torch.__version__),
        "cuda_available": cuda_ok,
        "torch_sla_available": False,
        "cudss_available": False,
        "amgx_available": False,
        "active_fallback": "pytorch-block-jacobi-krylov",
        "license_note": (
            "torch-sla is Apache-2.0; optional user-installed NVIDIA cuDSS carries a "
            "proprietary NVIDIA EULA and is never bundled by FormaMech."
        ),
    }
    if not is_torch_sla_available():
        return info
    try:
        tsla = importlib.import_module("torch_sla")
        info["torch_sla_available"] = True
        info["torch_sla_version"] = str(getattr(tsla, "__version__", "unknown"))
        for key, attr in (
            ("cudss_available", "is_cudss_available"),
            ("amgx_available", "is_amgx_available"),
        ):
            fn = getattr(tsla, attr, None)
            if callable(fn):
                try:
                    info[key] = bool(fn())
                except Exception:  # noqa: BLE001
                    info[key] = False
        if cuda_ok and info["cudss_available"]:
            info["active_fallback"] = "torch-sla-cudss-auto"
        elif cuda_ok and info["amgx_available"]:
            info["active_fallback"] = "torch-sla-amgx-auto"
        else:
            info["active_fallback"] = "torch-sla-krylov-or-scipy"
    except Exception as exc:  # noqa: BLE001
        info["abi_diagnostic"] = (
            f"torch_sla import/probe failed ({type(exc).__name__}: {exc}); "
            "falling back cleanly to pure-PyTorch float64 Krylov."
        )
    return info


def describe_torch_accelerator() -> dict[str, Any]:
    """Name the GPU runtime this PyTorch build drives: NVIDIA CUDA, AMD ROCm (HIP) or none.

    ROCm builds of PyTorch answer through the ``torch.cuda`` API, so ``cuda_available`` is also
    true on an AMD GPU. ``backend`` tells them apart: ``"cuda"``, ``"rocm"`` or ``"none"``.
    ``torch_build`` is what the installed wheel was compiled for, even when no device is present.
    """
    hip = getattr(torch.version, "hip", None)
    cuda = getattr(torch.version, "cuda", None)
    available = bool(torch.cuda.is_available())
    build = "rocm" if hip else "cuda" if cuda else "cpu"
    info: dict[str, Any] = {
        "backend": build if available else "none",
        "torch_build": build,
        "device_available": available,
        "device_name": None,
        "hip_version": None if not hip else str(hip),
        "cuda_version": None if not cuda else str(cuda),
    }
    if available:
        try:
            info["device_name"] = str(torch.cuda.get_device_name(0))
        except Exception:  # noqa: BLE001 - a driver hiccup must not break the report
            info["device_name"] = None
    return info


def resolve_torch_device(device: str | torch.device | None) -> torch.device:
    """Resolve requested device string safely (``'auto'`` prefers CUDA if available)."""
    if device is None:
        return torch.device("cpu")
    if isinstance(device, torch.device):
        return device
    spec = device.strip().lower()
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(spec)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA device requested for torch sparse solver, but CUDA is unavailable"
        )
    return dev


@dataclass(frozen=True, slots=True)
class TorchSparseSolveStats:
    """Auditable diagnostic record for one PyTorch sparse linear solve."""

    converged: bool
    iterations: int
    relative_residual: float
    n_dofs: int
    nnz: int
    device: str
    method: str
    used_torch_sla: bool
    used_neural_deflation: bool
    reason: str

    def document(self) -> dict[str, Any]:
        return {
            "schema": TORCH_SPARSE_SOLVER_SCHEMA,
            "converged": self.converged,
            "iterations": self.iterations,
            "relative_residual": (
                float(self.relative_residual)
                if math.isfinite(self.relative_residual)
                else None
            ),
            "n_dofs": self.n_dofs,
            "nnz": self.nnz,
            "device": self.device,
            "method": self.method,
            "used_torch_sla": self.used_torch_sla,
            "used_neural_deflation": self.used_neural_deflation,
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class TorchCsrMatrix:
    """Device-resident CSR sparse matrix with vectorized matvec & block-Jacobi."""

    crow_indices: torch.Tensor  # (n + 1,) int64
    col_indices: torch.Tensor  # (nnz,) int64
    values: torch.Tensor  # (nnz,) float64/float32
    n_rows: int
    n_cols: int

    def __post_init__(self) -> None:
        if self.crow_indices.ndim != 1 or self.crow_indices.shape[0] != self.n_rows + 1:
            raise ValueError(
                f"crow_indices must have shape ({self.n_rows + 1},), "
                f"got {tuple(self.crow_indices.shape)}"
            )
        if self.col_indices.ndim != 1 or self.values.ndim != 1:
            raise ValueError("col_indices and values must be 1D tensors")
        if self.col_indices.shape[0] != self.values.shape[0]:
            raise ValueError("col_indices and values must have identical length")

    @property
    def nnz(self) -> int:
        return int(self.values.shape[0])

    @property
    def device(self) -> torch.device:
        return self.values.device

    @property
    def dtype(self) -> torch.dtype:
        return self.values.dtype

    @classmethod
    def from_scipy(
        cls,
        matrix: csr_matrix | csc_matrix,
        *,
        device: str | torch.device | None = None,
        dtype: torch.dtype = torch.float64,
    ) -> TorchCsrMatrix:
        """Convert a SciPy sparse matrix into a device-resident :class:`TorchCsrMatrix`."""
        csr = matrix.tocsr()
        csr.sort_indices()
        dev = resolve_torch_device(device)
        crow = torch.as_tensor(
            np.asarray(csr.indptr, dtype=np.int64), dtype=torch.int64, device=dev
        )
        col = torch.as_tensor(
            np.asarray(csr.indices, dtype=np.int64), dtype=torch.int64, device=dev
        )
        val = torch.as_tensor(
            np.asarray(csr.data, dtype=np.float64), dtype=dtype, device=dev
        )
        return cls(
            crow_indices=crow,
            col_indices=col,
            values=val,
            n_rows=int(csr.shape[0]),
            n_cols=int(csr.shape[1]),
        )

    def to_sparse_csr(self) -> torch.Tensor:
        """Return a native ``torch.sparse_csr_tensor`` handle."""
        return torch.sparse_csr_tensor(
            self.crow_indices,
            self.col_indices,
            self.values,
            size=(self.n_rows, self.n_cols),
            dtype=self.dtype,
            device=self.device,
            check_invariants=False,
        )

    def row_indices(self) -> torch.Tensor:
        """Expand ``crow_indices`` into per-nonzero row indices ``(nnz,)``."""
        counts = self.crow_indices[1:] - self.crow_indices[:-1]
        rows = torch.arange(self.n_rows, dtype=torch.int64, device=self.device)
        return torch.repeat_interleave(rows, counts)

    def matvec(self, x: torch.Tensor) -> torch.Tensor:
        """Compute sparse matrix-vector product ``A @ x`` (1D) or ``A @ X`` (2D)."""
        csr_t = self.to_sparse_csr()
        if x.ndim == 1:
            out: torch.Tensor = torch.mv(csr_t, x)
            return out
        out2: torch.Tensor = torch.mm(csr_t, x)
        return out2

    def transpose(self) -> TorchCsrMatrix:
        """Return exact sparse transpose ``A^T`` on the same device."""
        rows = self.row_indices()
        coo_t = torch.sparse_coo_tensor(
            torch.stack((self.col_indices, rows), dim=0),
            self.values,
            size=(self.n_cols, self.n_rows),
            dtype=self.dtype,
            device=self.device,
            check_invariants=False,
        ).coalesce()
        csr_t = coo_t.to_sparse_csr()
        return TorchCsrMatrix(
            crow_indices=csr_t.crow_indices().to(dtype=torch.int64),
            col_indices=csr_t.col_indices().to(dtype=torch.int64),
            values=csr_t.values(),
            n_rows=self.n_cols,
            n_cols=self.n_rows,
        )

    def block_jacobi_inverse(
        self,
        block_size: int = 3,
        *,
        regularization: float = 1.0e-12,
    ) -> tuple[torch.Tensor, int]:
        """Extract and invert nodal diagonal blocks fully vectorized on-device.

        Falls back cleanly to scalar Jacobi (``eff_block = 1``) when ``n_rows``
        is not divisible by ``block_size``.
        """
        n = self.n_rows
        if n == 0:
            return torch.empty((0, 1, 1), dtype=self.dtype, device=self.device), 1
        eff_bs = block_size if (block_size > 1 and n % block_size == 0) else 1
        rows = self.row_indices()
        cols = self.col_indices
        if eff_bs == 1:
            diag = torch.zeros(n, dtype=self.dtype, device=self.device)
            mask = rows == cols
            diag.index_add_(0, rows[mask], self.values[mask])
            safe = torch.where(
                diag.abs() > regularization,
                diag,
                torch.where(diag >= 0.0, regularization, -regularization),
            )
            return (1.0 / safe).view(n, 1, 1), 1

        n_blocks = n // eff_bs
        r_blk = torch.div(rows, eff_bs, rounding_mode="floor")
        c_blk = torch.div(cols, eff_bs, rounding_mode="floor")
        in_diag_blk = r_blk == c_blk
        b_idx = r_blk[in_diag_blk]
        r_loc = rows[in_diag_blk] % eff_bs
        c_loc = cols[in_diag_blk] % eff_bs
        flat_idx = b_idx * (eff_bs * eff_bs) + r_loc * eff_bs + c_loc
        blocks = torch.zeros(
            n_blocks * eff_bs * eff_bs, dtype=self.dtype, device=self.device
        )
        blocks.index_add_(0, flat_idx, self.values[in_diag_blk])
        blocks = blocks.view(n_blocks, eff_bs, eff_bs)
        eye_b = torch.eye(eff_bs, dtype=self.dtype, device=self.device).unsqueeze(0)
        # Try exact batched inverse; regularize any near-singular blocks safely
        inv_blocks, info = torch.linalg.inv_ex(blocks)
        bad = (info != 0) | ~torch.isfinite(inv_blocks).all(dim=(-2, -1))
        if bool(bad.any().item()):
            reg_blocks = blocks[bad] + float(regularization) * eye_b
            inv_reg, info_reg = torch.linalg.inv_ex(reg_blocks)
            still_bad = (info_reg != 0) | ~torch.isfinite(inv_reg).all(dim=(-2, -1))
            if bool(still_bad.any().item()):
                inv_reg = torch.where(
                    still_bad[:, None, None], eye_b.expand_as(inv_reg), inv_reg
                )
            inv_blocks = inv_blocks.clone()
            inv_blocks[bad] = inv_reg
        return inv_blocks, eff_bs


def _apply_block_jacobi(
    inv_blocks: torch.Tensor, eff_bs: int, r: torch.Tensor
) -> torch.Tensor:
    if eff_bs == 1:
        return inv_blocks.view(-1) * r
    n_blk = inv_blocks.shape[0]
    return torch.bmm(inv_blocks, r.view(n_blk, eff_bs, 1)).view(-1)


class _TorchTwoLevelDeflation:
    """Device-resident SPD two-level neural coarse-space deflation wrapper.

    Matches :class:`piginot.fem.linear_solvers.NeuralCoarsePreconditioner`:

    .. math::

        B r = P_c r + (I - P_c K) M^{-1} (I - K P_c) r,
        \\quad P_c = Z (Z^T K Z)^{-1} Z^T
    """

    def __init__(
        self,
        matrix: TorchCsrMatrix,
        basis: torch.Tensor,
        *,
        regularization: float = 1.0e-12,
    ) -> None:
        q_mat, _ = torch.linalg.qr(
            basis.to(device=matrix.device, dtype=matrix.dtype), mode="reduced"
        )
        self.z = q_mat.contiguous()  # (n, r)
        self.kz = matrix.matvec(self.z)  # (n, r)
        kc = self.z.T @ self.kz
        kc = 0.5 * (kc + kc.T)
        r_dim = kc.shape[0]
        eye_r = torch.eye(r_dim, dtype=matrix.dtype, device=matrix.device)
        diag_scale = float(torch.mean(torch.abs(torch.diagonal(kc))).item())
        shift = float(regularization) * max(diag_scale, 1.0)
        self.kc_reg = kc + shift * eye_r
        self.lu, self.pivots = torch.linalg.lu_factor(self.kc_reg)

    def coarse_apply(self, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(P_c v, K P_c v)``."""
        rhs_c = (self.z.T @ v).unsqueeze(-1)
        y_c = torch.linalg.lu_solve(self.lu, self.pivots, rhs_c).squeeze(-1)
        return self.z @ y_c, self.kz @ y_c

    def apply(
        self,
        r: torch.Tensor,
        fine_apply: Any,
    ) -> torch.Tensor:
        pcr, kpcr = self.coarse_apply(r)
        r_orth = r - kpcr
        z_fine = fine_apply(r_orth)
        rhs_proj = (self.kz.T @ z_fine).unsqueeze(-1)
        y_proj = torch.linalg.lu_solve(self.lu, self.pivots, rhs_proj).squeeze(-1)
        z_corr: torch.Tensor = z_fine - self.z @ y_proj
        out: torch.Tensor = pcr + z_corr
        return out


def _try_torch_sla_solve(
    matrix: TorchCsrMatrix,
    rhs: torch.Tensor,
    *,
    is_symmetric: bool,
    rtol: float,
    atol: float,
    max_iterations: int,
    x0: torch.Tensor | None = None,
    direct_dof_cutoff: int = 150_000,
) -> tuple[torch.Tensor, int] | None:
    """Dispatch to optional ``torch_sla`` (direct/AMG/Krylov) when available; return ``None`` on miss."""
    if not is_torch_sla_available():
        return None
    if matrix.dtype != torch.float64:
        return None
    try:
        tsla = importlib.import_module("torch_sla")
        rows = matrix.row_indices()
        # Prefer SparseTensor backend="auto" (cudss <150k DOFs on CUDA, amgx/cg above, scipy on CPU)
        sparse_cls = getattr(tsla, "SparseTensor", None)
        if sparse_cls is not None:
            st = sparse_cls(
                matrix.values,
                rows,
                matrix.col_indices,
                (matrix.n_rows, matrix.n_cols),
            )
            solve_kwargs: dict[str, Any] = {
                "atol": atol,
                "rtol": rtol,
                "maxiter": max_iterations,
            }
            if matrix.device.type == "cuda":
                solve_kwargs["method"] = (
                    "cudss"
                    if matrix.n_rows < direct_dof_cutoff
                    and callable(getattr(tsla, "is_cudss_available", None))
                    and bool(tsla.is_cudss_available())
                    else ("cg" if is_symmetric else "bicgstab")
                )
            else:
                solve_kwargs["method"] = "cg" if is_symmetric else "bicgstab"
            if x0 is not None and solve_kwargs["method"] in ("cg", "bicgstab"):
                solve_kwargs["x0"] = x0
            sol = st.solve(rhs, **solve_kwargs)
            sol_t = torch.as_tensor(
                sol, dtype=matrix.dtype, device=matrix.device
            ).reshape(-1)
            if sol_t.shape == rhs.shape and bool(torch.isfinite(sol_t).all().item()):
                return sol_t, 1

        spsolve_fn = getattr(tsla, "spsolve", None)
        if spsolve_fn is None:
            return None
        method = "cg" if is_symmetric else "bicgstab"
        sol = spsolve_fn(
            matrix.values,
            rows,
            matrix.col_indices,
            (matrix.n_rows, matrix.n_cols),
            rhs,
            method=method,
            atol=atol,
            rtol=rtol,
            maxiter=max_iterations,
        )
        sol_t = torch.as_tensor(sol, dtype=matrix.dtype, device=matrix.device).reshape(
            -1
        )
        if sol_t.shape == rhs.shape and bool(torch.isfinite(sol_t).all().item()):
            return sol_t, 1
    except Exception:  # noqa: BLE001
        return None
    return None


def torch_pcg_solve(
    matrix: TorchCsrMatrix,
    rhs: torch.Tensor,
    *,
    rtol: float = 1.0e-10,
    atol: float = 1.0e-12,
    max_iterations: int = 2_000,
    block_size: int = 3,
    coarse_basis: torch.Tensor | None = None,
    x0: torch.Tensor | None = None,
    prefer_torch_sla: bool = True,
) -> tuple[torch.Tensor, TorchSparseSolveStats]:
    """Solve SPD ``matrix @ x = rhs`` via PyTorch Preconditioned Conjugate Gradient."""
    n = matrix.n_rows
    b = rhs.to(device=matrix.device, dtype=matrix.dtype).reshape(-1)
    if b.shape != (n,):
        raise ValueError(f"rhs shape mismatch: expected ({n},), got {tuple(b.shape)}")
    if n == 0:
        return (
            torch.zeros(0, dtype=matrix.dtype, device=matrix.device),
            TorchSparseSolveStats(
                converged=True,
                iterations=0,
                relative_residual=0.0,
                n_dofs=0,
                nnz=0,
                device=str(matrix.device),
                method="torch-pcg-jacobi",
                used_torch_sla=False,
                used_neural_deflation=False,
                reason="empty-system",
            ),
        )
    if not bool(torch.isfinite(b).all().item()):
        return (
            torch.full((n,), float("nan"), dtype=matrix.dtype, device=matrix.device),
            TorchSparseSolveStats(
                converged=False,
                iterations=0,
                relative_residual=float("inf"),
                n_dofs=n,
                nnz=matrix.nnz,
                device=str(matrix.device),
                method="torch-pcg-jacobi",
                used_torch_sla=False,
                used_neural_deflation=False,
                reason="non-finite-rhs",
            ),
        )

    b_norm = float(torch.linalg.vector_norm(b).item())
    if b_norm <= atol:
        return (
            torch.zeros(n, dtype=matrix.dtype, device=matrix.device),
            TorchSparseSolveStats(
                converged=True,
                iterations=0,
                relative_residual=0.0,
                n_dofs=n,
                nnz=matrix.nnz,
                device=str(matrix.device),
                method="torch-pcg-jacobi",
                used_torch_sla=False,
                used_neural_deflation=False,
                reason="zero-rhs",
            ),
        )

    if prefer_torch_sla and coarse_basis is None:
        sla_out = _try_torch_sla_solve(
            matrix,
            b,
            is_symmetric=True,
            rtol=rtol,
            atol=atol,
            max_iterations=max_iterations,
            x0=x0,
        )
        if sla_out is not None:
            sol_s, it_s = sla_out
            rel_s = float(torch.linalg.vector_norm(matrix.matvec(sol_s) - b).item()) / (
                b_norm
            )
            if rel_s <= rtol * 10.0 or rel_s * b_norm <= atol * 10.0:
                return (
                    sol_s,
                    TorchSparseSolveStats(
                        converged=True,
                        iterations=it_s,
                        relative_residual=rel_s,
                        n_dofs=n,
                        nnz=matrix.nnz,
                        device=str(matrix.device),
                        method="torch-pcg-jacobi",
                        used_torch_sla=True,
                        used_neural_deflation=False,
                        reason="torch-sla-converged",
                    ),
                )

    inv_blocks, eff_bs = matrix.block_jacobi_inverse(block_size=block_size)
    deflation = (
        _TorchTwoLevelDeflation(matrix, coarse_basis)
        if coarse_basis is not None
        else None
    )

    def _precond(v: torch.Tensor) -> torch.Tensor:
        if deflation is None:
            return _apply_block_jacobi(inv_blocks, eff_bs, v)
        return deflation.apply(v, lambda u: _apply_block_jacobi(inv_blocks, eff_bs, u))

    tol = max(rtol * b_norm, atol)
    x = (
        torch.zeros(n, dtype=matrix.dtype, device=matrix.device)
        if x0 is None
        else x0.to(device=matrix.device, dtype=matrix.dtype).reshape(-1).clone()
    )
    r = b - matrix.matvec(x)
    r_norm = float(torch.linalg.vector_norm(r).item())
    if r_norm <= tol:
        return (
            x,
            TorchSparseSolveStats(
                converged=True,
                iterations=0,
                relative_residual=r_norm / b_norm,
                n_dofs=n,
                nnz=matrix.nnz,
                device=str(matrix.device),
                method="torch-pcg-jacobi",
                used_torch_sla=False,
                used_neural_deflation=deflation is not None,
                reason="initial-guess-converged",
            ),
        )

    z = _precond(r)
    p = z.clone()
    rz = torch.dot(r, z)
    converged = False
    iters = 0
    reason = "max-iterations-exceeded"

    for it in range(1, max_iterations + 1):
        iters = it
        ap = matrix.matvec(p)
        pap = torch.dot(p, ap)
        pap_val = float(pap.item())
        if not math.isfinite(pap_val) or pap_val <= 1.0e-30:
            reason = "non-spd-curvature-breakdown"
            break
        alpha = rz / pap
        x = x + alpha * p
        r = r - alpha * ap
        r_norm = float(torch.linalg.vector_norm(r).item())
        if not math.isfinite(r_norm):
            reason = "non-finite-residual"
            break
        if r_norm <= tol:
            converged = True
            reason = "torch-pcg-converged"
            break
        z = _precond(r)
        rz_new = torch.dot(r, z)
        rz_val = float(rz.item())
        if not math.isfinite(float(rz_new.item())) or abs(rz_val) <= 1.0e-30:
            reason = "preconditioner-breakdown"
            break
        beta = rz_new / rz
        p = z + beta * p
        rz = rz_new

    true_res = (
        float(torch.linalg.vector_norm(matrix.matvec(x) - b).item()) / b_norm
        if bool(torch.isfinite(x).all().item())
        else float("inf")
    )
    ok = (
        converged
        and math.isfinite(true_res)
        and (true_res <= rtol * 10.0 or true_res * b_norm <= atol * 10.0)
    )
    return (
        x,
        TorchSparseSolveStats(
            converged=ok,
            iterations=iters,
            relative_residual=true_res,
            n_dofs=n,
            nnz=matrix.nnz,
            device=str(matrix.device),
            method="torch-pcg-jacobi",
            used_torch_sla=False,
            used_neural_deflation=deflation is not None,
            reason=reason if ok else f"torch-pcg-failed:{reason}",
        ),
    )


def torch_bicgstab_solve(
    matrix: TorchCsrMatrix,
    rhs: torch.Tensor,
    *,
    rtol: float = 1.0e-10,
    atol: float = 1.0e-12,
    max_iterations: int = 2_000,
    block_size: int = 3,
    x0: torch.Tensor | None = None,
    prefer_torch_sla: bool = True,
) -> tuple[torch.Tensor, TorchSparseSolveStats]:
    """Solve general (possibly unsymmetric) ``matrix @ x = rhs`` via PyTorch BiCGSTAB."""
    n = matrix.n_rows
    b = rhs.to(device=matrix.device, dtype=matrix.dtype).reshape(-1)
    if b.shape != (n,):
        raise ValueError(f"rhs shape mismatch: expected ({n},), got {tuple(b.shape)}")
    if n == 0:
        return (
            torch.zeros(0, dtype=matrix.dtype, device=matrix.device),
            TorchSparseSolveStats(
                converged=True,
                iterations=0,
                relative_residual=0.0,
                n_dofs=0,
                nnz=0,
                device=str(matrix.device),
                method="torch-bicgstab-jacobi",
                used_torch_sla=False,
                used_neural_deflation=False,
                reason="empty-system",
            ),
        )
    if not bool(torch.isfinite(b).all().item()):
        return (
            torch.full((n,), float("nan"), dtype=matrix.dtype, device=matrix.device),
            TorchSparseSolveStats(
                converged=False,
                iterations=0,
                relative_residual=float("inf"),
                n_dofs=n,
                nnz=matrix.nnz,
                device=str(matrix.device),
                method="torch-bicgstab-jacobi",
                used_torch_sla=False,
                used_neural_deflation=False,
                reason="non-finite-rhs",
            ),
        )

    b_norm = float(torch.linalg.vector_norm(b).item())
    if b_norm <= atol:
        return (
            torch.zeros(n, dtype=matrix.dtype, device=matrix.device),
            TorchSparseSolveStats(
                converged=True,
                iterations=0,
                relative_residual=0.0,
                n_dofs=n,
                nnz=matrix.nnz,
                device=str(matrix.device),
                method="torch-bicgstab-jacobi",
                used_torch_sla=False,
                used_neural_deflation=False,
                reason="zero-rhs",
            ),
        )

    if prefer_torch_sla and x0 is None:
        sla_out = _try_torch_sla_solve(
            matrix,
            b,
            is_symmetric=False,
            rtol=rtol,
            atol=atol,
            max_iterations=max_iterations,
        )
        if sla_out is not None:
            sol_s, it_s = sla_out
            rel_s = (
                float(torch.linalg.vector_norm(matrix.matvec(sol_s) - b).item())
                / b_norm
            )
            if rel_s <= rtol * 10.0 or rel_s * b_norm <= atol * 10.0:
                return (
                    sol_s,
                    TorchSparseSolveStats(
                        converged=True,
                        iterations=it_s,
                        relative_residual=rel_s,
                        n_dofs=n,
                        nnz=matrix.nnz,
                        device=str(matrix.device),
                        method="torch-bicgstab-jacobi",
                        used_torch_sla=True,
                        used_neural_deflation=False,
                        reason="torch-sla-converged",
                    ),
                )

    inv_blocks, eff_bs = matrix.block_jacobi_inverse(block_size=block_size)
    tol = max(rtol * b_norm, atol)
    x = (
        torch.zeros(n, dtype=matrix.dtype, device=matrix.device)
        if x0 is None
        else x0.to(device=matrix.device, dtype=matrix.dtype).reshape(-1).clone()
    )
    r = b - matrix.matvec(x)
    r_hat = r.clone()
    r_norm = float(torch.linalg.vector_norm(r).item())
    if r_norm <= tol:
        return (
            x,
            TorchSparseSolveStats(
                converged=True,
                iterations=0,
                relative_residual=r_norm / b_norm,
                n_dofs=n,
                nnz=matrix.nnz,
                device=str(matrix.device),
                method="torch-bicgstab-jacobi",
                used_torch_sla=False,
                used_neural_deflation=False,
                reason="initial-guess-converged",
            ),
        )

    rho = torch.tensor(1.0, dtype=matrix.dtype, device=matrix.device)
    alpha = torch.tensor(1.0, dtype=matrix.dtype, device=matrix.device)
    omega = torch.tensor(1.0, dtype=matrix.dtype, device=matrix.device)
    v = torch.zeros_like(b)
    p = torch.zeros_like(b)

    converged = False
    iters = 0
    reason = "max-iterations-exceeded"

    for it in range(1, max_iterations + 1):
        iters = it
        rho_new = torch.dot(r_hat, r)
        if abs(float(rho_new.item())) <= 1.0e-30:
            reason = "rho-breakdown"
            break
        if it == 1:
            p = r.clone()
        else:
            beta = (rho_new / rho) * (alpha / omega)
            p = r + beta * (p - omega * v)
        p_hat = _apply_block_jacobi(inv_blocks, eff_bs, p)
        v = matrix.matvec(p_hat)
        r_hat_v = torch.dot(r_hat, v)
        if abs(float(r_hat_v.item())) <= 1.0e-30:
            reason = "alpha-breakdown"
            break
        alpha = rho_new / r_hat_v
        s = r - alpha * v
        s_norm = float(torch.linalg.vector_norm(s).item())
        if s_norm <= tol:
            x = x + alpha * p_hat
            converged = True
            reason = "torch-bicgstab-converged-half"
            break
        s_hat = _apply_block_jacobi(inv_blocks, eff_bs, s)
        t = matrix.matvec(s_hat)
        tt = torch.dot(t, t)
        if float(tt.item()) <= 1.0e-30:
            reason = "omega-breakdown"
            break
        omega = torch.dot(t, s) / tt
        x = x + alpha * p_hat + omega * s_hat
        r = s - omega * t
        rho = rho_new
        r_norm = float(torch.linalg.vector_norm(r).item())
        if not math.isfinite(r_norm):
            reason = "non-finite-residual"
            break
        if r_norm <= tol:
            converged = True
            reason = "torch-bicgstab-converged"
            break
        if abs(float(omega.item())) <= 1.0e-30:
            reason = "omega-zero-stagnation"
            break

    true_res = (
        float(torch.linalg.vector_norm(matrix.matvec(x) - b).item()) / b_norm
        if bool(torch.isfinite(x).all().item())
        else float("inf")
    )
    ok = (
        converged
        and math.isfinite(true_res)
        and (true_res <= rtol * 10.0 or true_res * b_norm <= atol * 10.0)
    )
    return (
        x,
        TorchSparseSolveStats(
            converged=ok,
            iterations=iters,
            relative_residual=true_res,
            n_dofs=n,
            nnz=matrix.nnz,
            device=str(matrix.device),
            method="torch-bicgstab-jacobi",
            used_torch_sla=False,
            used_neural_deflation=False,
            reason=reason if ok else f"torch-bicgstab-failed:{reason}",
        ),
    )


class _SparseLinearSolveAdjoint(torch.autograd.Function):
    """Exact ``O(nnz)`` implicit adjoint for ``K(theta) u = b(theta)`` on CPU/CUDA."""

    @staticmethod
    def forward(
        ctx: Any,
        values: torch.Tensor,
        rhs: torch.Tensor,
        crow_indices: torch.Tensor,
        col_indices: torch.Tensor,
        n_dofs: int,
        is_symmetric: bool,
        rtol: float,
        atol: float,
        max_iterations: int,
        block_size: int,
        coarse_basis: torch.Tensor | None,
    ) -> torch.Tensor:
        mat = TorchCsrMatrix(
            crow_indices=crow_indices,
            col_indices=col_indices,
            values=values.detach(),
            n_rows=n_dofs,
            n_cols=n_dofs,
        )
        if is_symmetric:
            u, stats = torch_pcg_solve(
                mat,
                rhs.detach(),
                rtol=rtol,
                atol=atol,
                max_iterations=max_iterations,
                block_size=block_size,
                coarse_basis=coarse_basis,
            )
        else:
            u, stats = torch_bicgstab_solve(
                mat,
                rhs.detach(),
                rtol=rtol,
                atol=atol,
                max_iterations=max_iterations,
                block_size=block_size,
            )
        if not stats.converged:
            raise RuntimeError(
                f"differentiable torch sparse forward solve failed ({stats.reason}, "
                f"rel_res={stats.relative_residual:.3e})"
            )
        ctx.save_for_backward(values.detach(), crow_indices, col_indices, u)
        ctx.n_dofs = n_dofs
        ctx.is_symmetric = is_symmetric
        ctx.rtol = rtol
        ctx.atol = atol
        ctx.max_iterations = max_iterations
        ctx.block_size = block_size
        ctx.coarse_basis = coarse_basis
        return u

    @staticmethod
    def backward(
        ctx: Any, grad_u: torch.Tensor
    ) -> tuple[
        torch.Tensor | None,
        torch.Tensor | None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    ]:
        values, crow_indices, col_indices, u = ctx.saved_tensors
        mat = TorchCsrMatrix(
            crow_indices=crow_indices,
            col_indices=col_indices,
            values=values,
            n_rows=ctx.n_dofs,
            n_cols=ctx.n_dofs,
        )
        if ctx.is_symmetric:
            lam, stats = torch_pcg_solve(
                mat,
                grad_u.detach(),
                rtol=ctx.rtol,
                atol=ctx.atol,
                max_iterations=ctx.max_iterations,
                block_size=ctx.block_size,
                coarse_basis=ctx.coarse_basis,
            )
        else:
            mat_t = mat.transpose()
            lam, stats = torch_bicgstab_solve(
                mat_t,
                grad_u.detach(),
                rtol=ctx.rtol,
                atol=ctx.atol,
                max_iterations=ctx.max_iterations,
                block_size=ctx.block_size,
            )
        if not stats.converged:
            raise RuntimeError(
                f"differentiable torch sparse adjoint solve failed ({stats.reason}, "
                f"rel_res={stats.relative_residual:.3e})"
            )

        grad_values: torch.Tensor | None = None
        if ctx.needs_input_grad[0]:
            rows = mat.row_indices()
            grad_values = -(lam[rows] * u[col_indices])
        grad_rhs: torch.Tensor | None = lam if ctx.needs_input_grad[1] else None
        return (
            grad_values,
            grad_rhs,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def torch_sparse_solve_adjoint(
    crow_indices: torch.Tensor,
    col_indices: torch.Tensor,
    values: torch.Tensor,
    rhs: torch.Tensor,
    *,
    is_symmetric: bool = True,
    rtol: float = 1.0e-10,
    atol: float = 1.0e-12,
    max_iterations: int = 2_000,
    block_size: int = 3,
    coarse_basis: torch.Tensor | None = None,
) -> torch.Tensor:
    """Differentiably solve ``K u = rhs`` for CSR tensors with exact ``O(nnz)`` adjoint.

    Supports reverse-mode PyTorch autograd w.r.t. both ``values`` and ``rhs``
    on CPU and CUDA without unrolling Krylov iterations:

    .. math::

        K^\\top \\lambda = \\frac{\\partial L}{\\partial u},
        \\quad \\frac{\\partial L}{\\partial b} = \\lambda,
        \\quad \\frac{\\partial L}{\\partial K_{ij}} = -\\lambda_i u_j.
    """
    n_dofs = int(crow_indices.shape[0] - 1)
    if rhs.ndim != 1 or int(rhs.shape[0]) != n_dofs:
        raise ValueError(
            f"rhs must be 1D of length {n_dofs}, got shape {tuple(rhs.shape)}"
        )
    apply_fn: Any = _SparseLinearSolveAdjoint.apply
    out: torch.Tensor = apply_fn(
        values,
        rhs,
        crow_indices.to(dtype=torch.int64, device=values.device),
        col_indices.to(dtype=torch.int64, device=values.device),
        n_dofs,
        bool(is_symmetric),
        float(rtol),
        float(atol),
        int(max_iterations),
        int(block_size),
        coarse_basis,
    )
    return out


def torch_coo_solve_adjoint(
    rows: torch.Tensor,
    cols: torch.Tensor,
    values: torch.Tensor,
    rhs: torch.Tensor,
    n_dofs: int,
    *,
    is_symmetric: bool = True,
    rtol: float = 1.0e-10,
    atol: float = 1.0e-12,
    max_iterations: int = 2_000,
    block_size: int = 3,
    coarse_basis: torch.Tensor | None = None,
) -> torch.Tensor:
    """Coalesce duplicate COO element entries differentiably and solve ``K u = rhs``.

    Ideal for FEM element stiffness assembly (where multiple elements sum into
    shared DOF pairs): duplicate ``(row, col)`` pairs are summed via
    autograd-preserving ``index_add_`` before calling
    :func:`torch_sparse_solve_adjoint`.
    """
    dev = values.device
    rows_i = rows.to(dtype=torch.int64, device=dev).reshape(-1)
    cols_i = cols.to(dtype=torch.int64, device=dev).reshape(-1)
    vals_1d = values.reshape(-1)
    if not (rows_i.shape == cols_i.shape == vals_1d.shape):
        raise ValueError("rows, cols, and values must have identical 1D length")

    # Unique sorted (row, col) keys so row-major order directly yields valid CSR
    keys = rows_i * int(n_dofs) + cols_i
    unique_keys, inverse = torch.unique(keys, sorted=True, return_inverse=True)
    csr_values = torch.zeros(
        unique_keys.shape[0], dtype=vals_1d.dtype, device=dev
    ).index_add(0, inverse, vals_1d)
    u_rows = torch.div(unique_keys, int(n_dofs), rounding_mode="floor")
    u_cols = unique_keys % int(n_dofs)
    row_counts = torch.bincount(u_rows, minlength=int(n_dofs))
    crow = torch.zeros(int(n_dofs) + 1, dtype=torch.int64, device=dev)
    crow[1:] = torch.cumsum(row_counts, dim=0)

    return torch_sparse_solve_adjoint(
        crow,
        u_cols,
        csr_values,
        rhs,
        is_symmetric=is_symmetric,
        rtol=rtol,
        atol=atol,
        max_iterations=max_iterations,
        block_size=block_size,
        coarse_basis=coarse_basis,
    )


__all__ = (
    "TORCH_SPARSE_SOLVER_SCHEMA",
    "TorchCsrMatrix",
    "TorchSparseSolveStats",
    "is_torch_sla_available",
    "resolve_torch_device",
    "torch_bicgstab_solve",
    "torch_coo_solve_adjoint",
    "torch_pcg_solve",
    "torch_sparse_solve_adjoint",
)
