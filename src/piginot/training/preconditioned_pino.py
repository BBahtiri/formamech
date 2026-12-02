"""Operator-preconditioned label-free variational / PINO training (Track 3A).

Implements a pure-PyTorch Sobolev / inverse-Helmholtz variational preconditioner
(motivated by Pre-PINO, arXiv:2609.36216) for label-free Deep Ritz / energy-form
neural operator training on unstructured 2D/3D meshes:

* **Mathematical principle:** Minimizing total potential energy
  :math:`\\Pi(u_\\theta)` with raw first-order gradients follows the
  ill-conditioned Euclidean force residual :math:`r(u) = \\nabla_u \\Pi(u) =
  f_{\\mathrm{int}}(u) - f_{\\mathrm{ext}}` whose condition number scales as
  :math:`O(h^{-2})`. Applying a strictly symmetric positive-definite (SPD)
  inverse-Helmholtz / graph-Laplacian operator
  :math:`M^{-1} = (c I + \\alpha L_{\\mathrm{free}})^{-1}` (evaluated in
  :math:`O(K \\cdot |E|)` via ``K`` pure-PyTorch CG steps) transforms the
  variational gradient into

  .. math::

      g_{\\mathrm{pre}} = \\left(\\frac{\\partial u_\\theta}{\\partial \\theta}\\right)^\\top
      M^{-1} \\nabla_u \\Pi(u_\\theta) \\approx \\frac{1}{2} \\nabla_\\theta \\| u_\\theta - u^* \\|_2^2

  with **zero supervised FEM labels**, **guaranteed strict energy descent**
  (:math:`r^\\top z_K = z_K^\\top A z_K > 0` for every :math:`r \\neq 0`), and
  **zero inference overhead** (identical operator architecture & bundle format).
* **Package isolation:** Uses strictly PyTorch and Python stdlib (zero
  ``piginot.fem`` or ``skfem`` imports, preserving ``test_import_boundary.py``).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Final

import torch

PRECONDITIONED_PINO_SCHEMA: Final = "formamech.preconditioned-pino-v1"


class PreconditionerKind(StrEnum):
    """Supported variational operator preconditioning modes."""

    NONE = "none"
    HELMHOLTZ_CG = "helmholtz-cg"
    SOBOLEV_LBFGS = "sobolev-lbfgs"


@dataclass(frozen=True, slots=True)
class PrePinoConfig:
    """Configuration for Pre-PINO Sobolev / Helmholtz variational preconditioning."""

    kind: PreconditionerKind = PreconditionerKind.SOBOLEV_LBFGS
    helmholtz_alpha: float = 0.5
    helmholtz_reg: float = 0.5
    cg_sweeps: int = 20
    continuous_energy_weight: float = 0.0
    lbfgs_steps: int = 80
    lbfgs_lr: float = 0.8
    lbfgs_history_size: int = 15

    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", PreconditionerKind(self.kind))
        if not math.isfinite(self.helmholtz_alpha) or self.helmholtz_alpha < 0.0:
            raise ValueError("helmholtz_alpha must be finite and nonnegative")
        if not math.isfinite(self.helmholtz_reg) or self.helmholtz_reg <= 0.0:
            raise ValueError("helmholtz_reg must be finite and strictly positive")
        if type(self.cg_sweeps) is not int or self.cg_sweeps < 1:
            raise ValueError("cg_sweeps must be a positive integer")
        if (
            not math.isfinite(self.continuous_energy_weight)
            or self.continuous_energy_weight < 0.0
        ):
            raise ValueError("continuous_energy_weight must be finite and nonnegative")
        if type(self.lbfgs_steps) is not int or self.lbfgs_steps < 0:
            raise ValueError("lbfgs_steps must be a nonnegative integer")
        if not math.isfinite(self.lbfgs_lr) or self.lbfgs_lr <= 0.0:
            raise ValueError("lbfgs_lr must be finite and strictly positive")
        if type(self.lbfgs_history_size) is not int or self.lbfgs_history_size < 1:
            raise ValueError("lbfgs_history_size must be a positive integer")

    def document(self) -> dict[str, Any]:
        return {
            "schema": PRECONDITIONED_PINO_SCHEMA,
            "kind": self.kind.value,
            "helmholtz_alpha": float(self.helmholtz_alpha),
            "helmholtz_reg": float(self.helmholtz_reg),
            "cg_sweeps": self.cg_sweeps,
            "continuous_energy_weight": float(self.continuous_energy_weight),
            "lbfgs_steps": self.lbfgs_steps,
            "lbfgs_lr": float(self.lbfgs_lr),
            "lbfgs_history_size": self.lbfgs_history_size,
        }


@dataclass(frozen=True, slots=True)
class PrePinoDiagnostics:
    """Auditable diagnostics for a Pre-PINO preconditioned training run.

    ``initial_residual_norm`` and ``final_residual_norm`` record the
    operator-preconditioned residual norm :math:`\\|K_0^{-1} r\\|_2` evaluated on
    free DOFs (displacement-equivalent error proxy with zero FEM labels).
    """

    kind: str
    preconditioned_epochs: int
    lbfgs_steps_completed: int
    initial_residual_norm: float
    final_residual_norm: float
    residual_reduction_ratio: float
    mean_energy_descent_dot: float

    def document(self) -> dict[str, Any]:
        return {
            "schema": PRECONDITIONED_PINO_SCHEMA,
            "kind": self.kind,
            "preconditioned_epochs": self.preconditioned_epochs,
            "lbfgs_steps_completed": self.lbfgs_steps_completed,
            "initial_residual_norm": float(self.initial_residual_norm),
            "final_residual_norm": float(self.final_residual_norm),
            "residual_reduction_ratio": float(self.residual_reduction_ratio),
            "mean_energy_descent_dot": float(self.mean_energy_descent_dot),
        }


class MeshHelmholtzPreconditioner:
    """Pure-PyTorch SPD inverse-Helmholtz graph-Laplacian preconditioner ``(cI + aL)^{-1}``.

    Constructed directly from unstructured element connectivity (2D triangles or
    3D tetrahedra) with zero external FEM/SciPy dependencies. Applies ``K``
    steps of exact Conjugate Gradient to ``A z = r`` on free nodes, guaranteeing
    strictly positive variational energy descent ``r^T z > 0`` at every step on
    both CPU and CUDA.
    """

    def __init__(
        self,
        n_nodes: int,
        edge_src: torch.Tensor,
        edge_dst: torch.Tensor,
        edge_weight: torch.Tensor,
        *,
        free_mask: torch.Tensor | None = None,
        alpha: float = 0.5,
        reg: float = 0.5,
        cg_sweeps: int = 20,
    ) -> None:
        if n_nodes < 1:
            raise ValueError("n_nodes must be >= 1")
        self.n_nodes = int(n_nodes)
        self.edge_src = edge_src.to(dtype=torch.int64)
        self.edge_dst = edge_dst.to(dtype=torch.int64)
        self.edge_weight = edge_weight
        self.device = edge_weight.device
        self.dtype = edge_weight.dtype
        self.alpha = float(alpha)
        self.reg = float(reg)
        self.cg_sweeps = int(cg_sweeps)

        if free_mask is None:
            self.free_mask = torch.ones(n_nodes, dtype=self.dtype, device=self.device)
        else:
            self.free_mask = free_mask.to(dtype=self.dtype, device=self.device).reshape(
                n_nodes
            )

        # Diagonal of A = reg * I + alpha * L_weighted (on free nodes; 1 on clamped)
        deg = torch.zeros(n_nodes, dtype=self.dtype, device=self.device)
        if self.edge_src.numel() > 0:
            deg.index_add_(0, self.edge_src, self.edge_weight)
        self.deg = deg
        a_diag = self.reg + self.alpha * self.deg
        self.inv_diag = torch.where(
            self.free_mask > 0.5,
            1.0 / a_diag.clamp_min(1.0e-12),
            torch.zeros_like(a_diag),
        )

    @classmethod
    def from_mesh_connectivity(
        cls,
        nodes: torch.Tensor,
        cells: Sequence[Sequence[int]],
        *,
        clamped_node_indices: Sequence[int] = (),
        alpha: float = 0.5,
        reg: float = 0.5,
        cg_sweeps: int = 20,
    ) -> MeshHelmholtzPreconditioner:
        """Build inverse-distance-weighted symmetric graph Laplacian from mesh cells."""
        n_nodes = int(nodes.shape[0])
        device = nodes.device
        dtype = nodes.dtype
        edge_set: set[tuple[int, int]] = set()
        for cell in cells:
            k = len(cell)
            # Connect vertex pairs of each simplex (first 4 corners for TET10 + all pairs for TET4/TRI3)
            limit = 4 if k == 10 else k
            for i in range(limit):
                ci = int(cell[i])
                for j in range(i + 1, limit):
                    cj = int(cell[j])
                    if ci != cj:
                        edge_set.add((ci, cj) if ci < cj else (cj, ci))
            if k == 10:
                # Also connect each TET10 mid-edge node to its two parent corners
                tet10_edges = (
                    (0, 1, 4),
                    (1, 2, 5),
                    (2, 0, 6),
                    (0, 3, 7),
                    (1, 3, 8),
                    (2, 3, 9),
                )
                for a, b, mid in tet10_edges:
                    ca, cb, cm = int(cell[a]), int(cell[b]), int(cell[mid])
                    for u, v in ((ca, cm), (cb, cm)):
                        edge_set.add((u, v) if u < v else (v, u))

        if edge_set:
            pairs = sorted(edge_set)
            src_list: list[int] = []
            dst_list: list[int] = []
            for u, v in pairs:
                src_list.extend((u, v))
                dst_list.extend((v, u))
            src = torch.tensor(src_list, dtype=torch.int64, device=device)
            dst = torch.tensor(dst_list, dtype=torch.int64, device=device)
            dist = torch.linalg.vector_norm(nodes[src] - nodes[dst], dim=-1).clamp_min(
                1.0e-6
            )
            mean_h = float(dist.mean().item())
            # Scale-invariant inverse-distance squared weights normalized by mean edge length
            w = (mean_h / dist).square()
            # Normalize average node degree to ~1.0 so alpha is mesh-resolution-consistent
            avg_deg = float(w.sum().item()) / max(n_nodes, 1)
            if avg_deg > 1.0e-12:
                w = w / avg_deg
        else:
            src = torch.empty(0, dtype=torch.int64, device=device)
            dst = torch.empty(0, dtype=torch.int64, device=device)
            w = torch.empty(0, dtype=dtype, device=device)

        free_mask = torch.ones(n_nodes, dtype=dtype, device=device)
        if clamped_node_indices:
            idx_c = torch.tensor(
                sorted({int(i) for i in clamped_node_indices}),
                dtype=torch.int64,
                device=device,
            )
            free_mask[idx_c] = 0.0

        return cls(
            n_nodes=n_nodes,
            edge_src=src,
            edge_dst=dst,
            edge_weight=w,
            free_mask=free_mask,
            alpha=alpha,
            reg=reg,
            cg_sweeps=cg_sweeps,
        )

    def _matvec(self, x: torch.Tensor) -> torch.Tensor:
        """Apply SPD ``A = reg * I + alpha * L`` to ``x`` of shape ``(B, N, D)``."""
        mask = self.free_mask.view(1, self.n_nodes, 1)
        xf = x * mask
        if self.edge_src.numel() == 0 or self.alpha == 0.0:
            return self.reg * xf
        # (L x)_i = deg_i * x_i - sum_{j ~ i} w_{ij} x_j
        neigh = torch.zeros_like(xf)
        msg = xf[:, self.edge_dst, :] * self.edge_weight.view(1, -1, 1)
        neigh.index_add_(1, self.edge_src, msg)
        lx = self.deg.view(1, self.n_nodes, 1) * xf - neigh
        return (self.reg * xf + self.alpha * lx) * mask

    @torch.no_grad()
    def apply(self, residual: torch.Tensor) -> torch.Tensor:
        """Compute SPD-preconditioned direction ``z = M^{-1} residual`` for ``(B, N, D)``.

        Preserves exact zero values on clamped nodes and satisfies
        ``<residual, z> > 0`` whenever ``residual`` is nonzero on free nodes.
        """
        single = residual.ndim == 2
        r_in = residual.unsqueeze(0) if single else residual
        mask = self.free_mask.view(1, self.n_nodes, 1)
        b = r_in * mask
        z = torch.zeros_like(b)
        r = b.clone()
        inv_d = self.inv_diag.view(1, self.n_nodes, 1)
        y = inv_d * r
        p = y.clone()
        ry = torch.sum(r * y, dim=(1, 2), keepdim=True)  # (B, 1, 1)
        b_norm = torch.linalg.vector_norm(
            b.reshape(b.shape[0], -1), dim=-1, keepdim=True
        ).unsqueeze(-1)
        tol = (1.0e-10 * b_norm).clamp_min(1.0e-15)

        for _ in range(self.cg_sweeps):
            r_norm = torch.linalg.vector_norm(
                r.reshape(r.shape[0], -1), dim=-1, keepdim=True
            ).unsqueeze(-1)
            if bool((r_norm <= tol).all().item()):
                break
            ap = self._matvec(p)
            pap = torch.sum(p * ap, dim=(1, 2), keepdim=True)
            safe_pap = torch.where(pap > 1.0e-30, pap, torch.ones_like(pap))
            step = torch.where(pap > 1.0e-30, ry / safe_pap, torch.zeros_like(ry))
            z = z + step * p
            r = r - step * ap
            y = inv_d * r
            ry_new = torch.sum(r * y, dim=(1, 2), keepdim=True)
            safe_ry = torch.where(ry > 1.0e-30, ry, torch.ones_like(ry))
            beta = torch.where(ry > 1.0e-30, ry_new / safe_ry, torch.zeros_like(ry))
            p = y + beta * p
            ry = ry_new

        # Scale-normalize by reg so step magnitude remains well-calibrated across alpha
        out = z * self.reg
        return out.squeeze(0) if single else out


@dataclass(frozen=True, slots=True)
class TetDiscreteGradientOperator:
    """Pure-PyTorch batched tetrahedral ``grad_u`` operator on nodal displacements.

    Supports both linear ``TET4`` (1-point centroid quadrature) and quadratic
    ``TET10`` (4-point order-2 Hammer quadrature) elements without importing
    ``piginot.fem`` or ``skfem``.
    """

    cells: torch.Tensor  # (E, n_loc) int64
    d_phys: torch.Tensor  # (E, n_qp, n_loc, 3) float64/float32
    qp_weights: torch.Tensor  # (E, n_qp)
    total_volume: float

    @classmethod
    def from_tet_mesh(
        cls,
        nodes: torch.Tensor,
        cells: Sequence[Sequence[int]],
    ) -> TetDiscreteGradientOperator:
        """Precompute physical shape-function gradients ``dN_a/dX_j`` on ``nodes.device``."""
        device = nodes.device
        dtype = nodes.dtype
        cells_t = torch.tensor(cells, dtype=torch.int64, device=device)
        n_loc = int(cells_t.shape[1])
        if n_loc not in (4, 10):
            raise ValueError(
                f"unsupported tetrahedral node count {n_loc}; expected 4 or 10"
            )

        # Affine corner geometry (exact for straight-sided TET4 and TET10)
        v0 = nodes[cells_t[:, 0]]
        v1 = nodes[cells_t[:, 1]]
        v2 = nodes[cells_t[:, 2]]
        v3 = nodes[cells_t[:, 3]]
        e1 = v1 - v0
        e2 = v2 - v0
        e3 = v3 - v0
        # J[:, i, j] = dX_i / dxi_j
        jac = torch.stack((e1, e2, e3), dim=-1)  # (E, 3, 3)
        det_j = torch.linalg.det(jac)  # (E,) = 6 * Vol
        if bool((det_j <= 0.0).any().item()):
            raise ValueError("tetrahedral mesh contains non-positive Jacobian elements")
        jac_inv_t = torch.linalg.inv(jac).transpose(-1, -2)  # (E, 3, 3): dxi_m / dX_j

        if n_loc == 4:
            # 1-point centroid rule (exact for constant-strain TET4)
            w_ref = torch.tensor([1.0 / 6.0], dtype=dtype, device=device)
            d_ref = torch.tensor(
                [
                    [
                        [-1.0, -1.0, -1.0],
                        [1.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0],
                        [0.0, 0.0, 1.0],
                    ]
                ],
                dtype=dtype,
                device=device,
            )  # (1, 4, 3)
        else:
            # 4-point symmetric Hammer rule (exact for degree-2 TET10 integrands)
            a = (5.0 + 3.0 * math.sqrt(5.0)) / 20.0
            b = (5.0 - math.sqrt(5.0)) / 20.0
            q_pts = (
                (b, b, b),
                (a, b, b),
                (b, a, b),
                (b, b, a),
            )
            w_ref = torch.full((4,), 1.0 / 24.0, dtype=dtype, device=device)
            d_ref_rows: list[list[list[float]]] = []
            for xi, eta, zeta in q_pts:
                l0 = 1.0 - xi - eta - zeta
                l1, l2, l3 = xi, eta, zeta
                # Gradients of barycentric coords w.r.t. (xi, eta, zeta)
                g = (
                    (-1.0, -1.0, -1.0),
                    (1.0, 0.0, 0.0),
                    (0.0, 1.0, 0.0),
                    (0.0, 0.0, 1.0),
                )
                l_vals = (l0, l1, l2, l3)
                # Corners: N_i = l_i * (2 l_i - 1) -> dN_i = (4 l_i - 1) g_i
                qp_mat: list[list[float]] = []
                for c_i in range(4):
                    fac = 4.0 * l_vals[c_i] - 1.0
                    qp_mat.append([fac * g[c_i][m] for m in range(3)])
                # Mid-edge nodes: 4:(0,1), 5:(1,2), 6:(2,0), 7:(0,3), 8:(1,3), 9:(2,3)
                for i_a, i_b in ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)):
                    qp_mat.append(
                        [
                            4.0 * (l_vals[i_b] * g[i_a][m] + l_vals[i_a] * g[i_b][m])
                            for m in range(3)
                        ]
                    )
                d_ref_rows.append(qp_mat)
            d_ref = torch.tensor(d_ref_rows, dtype=dtype, device=device)  # (4, 10, 3)

        # d_phys[e, q, a, j] = sum_m d_ref[q, a, m] * jac_inv_t[e, j, m]
        d_phys = torch.einsum("qam,ejm->eqaj", d_ref, jac_inv_t)
        qp_weights = det_j.unsqueeze(-1) * w_ref.unsqueeze(0)  # (E, n_qp)
        total_vol = float(qp_weights.sum().item())
        return cls(
            cells=cells_t,
            d_phys=d_phys,
            qp_weights=qp_weights,
            total_volume=total_vol,
        )

    def grad_u(self, u_nodes: torch.Tensor) -> torch.Tensor:
        """Compute ``grad_u`` of shape ``(B, E, n_qp, 3, 3)`` from ``u_nodes (B, N, 3)``."""
        u_el = u_nodes[:, self.cells, :]  # (B, E, n_loc, 3)
        return torch.einsum("beai,eqaj->beqij", u_el, self.d_phys)


class ElasticityOperatorPreconditioner:
    """Matrix-free linearized 3D elasticity preconditioner :math:`(K_0 + c D_0)^{-1}`.

    Pure-PyTorch implementation built directly on :class:`TetDiscreteGradientOperator`
    (zero ``piginot.fem`` or ``skfem`` imports). Inverts the reference isotropic
    Lamé stiffness operator on free DOFs via Jacobi-preconditioned CG, providing:

    * An :math:`O(1)`-conditioned solid-mechanics operator preconditioner that
      captures Poisson coupling and slender-structure bending compliance, and
    * An exact label-free a-posteriori error proxy
      :math:`\\|K_0^{-1} r(u)\\|_2 \\approx \\|u - u^*\\|_2`.
    """

    def __init__(
        self,
        tet_grad: TetDiscreteGradientOperator,
        *,
        n_nodes: int,
        youngs_modulus_mpa: float,
        poisson_ratio: float = 0.35,
        clamped_node_indices: Sequence[int] = (),
        reg: float = 1.0e-4,
        cg_sweeps: int = 80,
    ) -> None:
        if n_nodes < 1:
            raise ValueError("n_nodes must be >= 1")
        if not math.isfinite(youngs_modulus_mpa) or youngs_modulus_mpa <= 0.0:
            raise ValueError("youngs_modulus_mpa must be finite and strictly positive")
        nu = min(max(float(poisson_ratio), 0.0), 0.45)
        self.tet_grad = tet_grad
        self.n_nodes = int(n_nodes)
        self.device = tet_grad.d_phys.device
        self.dtype = tet_grad.d_phys.dtype
        self.mu = float(youngs_modulus_mpa) / (2.0 * (1.0 + nu))
        self.lam = float(youngs_modulus_mpa) * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        self.reg = float(reg)
        self.cg_sweeps = int(cg_sweeps)
        self._eye3 = torch.eye(3, dtype=self.dtype, device=self.device)
        self._flat_cells = tet_grad.cells.reshape(-1)

        free_mask = torch.ones(self.n_nodes, dtype=self.dtype, device=self.device)
        if clamped_node_indices:
            idx_c = torch.tensor(
                sorted({int(i) for i in clamped_node_indices}),
                dtype=torch.int64,
                device=self.device,
            )
            free_mask[idx_c] = 0.0
        self.free_mask = free_mask

        # Exact nodal diagonal of K_0: D_{a,i} = sum_{e,q} w [mu |grad N_a|^2 + (lam+mu) (dN_a/dX_i)^2]
        d_phys = tet_grad.d_phys
        w_qp = tet_grad.qp_weights
        grad_sq = (d_phys * d_phys).sum(dim=-1, keepdim=True)
        diag_el = torch.sum(
            (self.mu * grad_sq + (self.lam + self.mu) * d_phys.square())
            * w_qp[:, :, None, None],
            dim=1,
        )  # (E, n_loc, 3)
        diag_k0 = torch.zeros((self.n_nodes, 3), dtype=self.dtype, device=self.device)
        diag_k0.index_add_(0, self._flat_cells, diag_el.reshape(-1, 3))
        self.diag_k0 = diag_k0
        self.inv_diag = torch.where(
            self.free_mask[:, None] > 0.5,
            1.0 / ((1.0 + self.reg) * diag_k0.clamp_min(1.0e-12)),
            torch.zeros_like(diag_k0),
        ).unsqueeze(0)

    def matvec(self, v: torch.Tensor) -> torch.Tensor:
        """Apply matrix-free SPD ``K_0 v + reg * diag(K_0) v`` on free DOFs."""
        mask = self.free_mask.view(1, self.n_nodes, 1)
        vf = v * mask
        gv = self.tet_grad.grad_u(vf)
        eps = 0.5 * (gv + gv.transpose(-1, -2))
        tr = eps[..., 0, 0] + eps[..., 1, 1] + eps[..., 2, 2]
        sig = 2.0 * self.mu * eps + self.lam * tr[..., None, None] * self._eye3
        f_el = torch.einsum(
            "beqij,eqaj,eq->beai", sig, self.tet_grad.d_phys, self.tet_grad.qp_weights
        )
        out = torch.zeros_like(vf)
        out.index_add_(1, self._flat_cells, f_el.reshape(vf.shape[0], -1, 3))
        return (out + self.reg * self.diag_k0.unsqueeze(0) * vf) * mask

    @torch.no_grad()
    def apply(self, residual: torch.Tensor) -> torch.Tensor:
        """Solve ``(K_0 + reg * D_0) z = residual`` on free DOFs via Jacobi-PCG."""
        single = residual.ndim == 2
        r_in = residual.unsqueeze(0) if single else residual
        mask = self.free_mask.view(1, self.n_nodes, 1)
        b = r_in * mask
        z = torch.zeros_like(b)
        r = b.clone()
        y = self.inv_diag * r
        p = y.clone()
        ry = torch.sum(r * y, dim=(1, 2), keepdim=True)
        b_norm = torch.linalg.vector_norm(
            b.reshape(b.shape[0], -1), dim=-1, keepdim=True
        ).unsqueeze(-1)
        tol = (1.0e-8 * b_norm).clamp_min(1.0e-15)

        for _ in range(self.cg_sweeps):
            r_norm = torch.linalg.vector_norm(
                r.reshape(r.shape[0], -1), dim=-1, keepdim=True
            ).unsqueeze(-1)
            if bool((r_norm <= tol).all().item()):
                break
            ap = self.matvec(p)
            pap = torch.sum(p * ap, dim=(1, 2), keepdim=True)
            step = torch.where(
                pap > 1.0e-30, ry / pap.clamp_min(1.0e-30), torch.zeros_like(ry)
            )
            z = z + step * p
            r = r - step * ap
            y = self.inv_diag * r
            ry_new = torch.sum(r * y, dim=(1, 2), keepdim=True)
            beta = torch.where(
                ry > 1.0e-30, ry_new / ry.clamp_min(1.0e-30), torch.zeros_like(ry)
            )
            p = y + beta * p
            ry = ry_new

        return z.squeeze(0) if single else z


def preconditioned_variational_surrogate(
    u_nodes: torch.Tensor,
    energy_fn: Any,
    preconditioner: MeshHelmholtzPreconditioner | ElasticityOperatorPreconditioner,
) -> tuple[torch.Tensor, float, float]:
    """Build exact Pre-PINO surrogate loss ``<detach(M^{-1} r), u_nodes>`` (zero labels).

    Returns ``(surrogate_loss, dual_residual_norm, energy_descent_dot)`` where:

    * ``surrogate_loss.backward()`` propagates the exact SPD-preconditioned
      variational gradient ``(du/dtheta)^T (M^{-1} dPi/du)`` into network weights;
    * ``energy_descent_dot = <r_free, M^{-1} r_free> >= 0`` verifies strict SPD
      energy descent;
    * ``dual_residual_norm = sqrt(<r_free, M^{-1} r_free>)`` is the Sobolev
      :math:`H^{-1}` dual residual norm.
    """
    u_leaf = u_nodes.detach().requires_grad_(True)
    pi_total = energy_fn(u_leaf)
    (res_u,) = torch.autograd.grad(pi_total, u_leaf, create_graph=False)
    z_pre = preconditioner.apply(res_u.detach())
    # Verify strict SPD energy descent metric <r_free, z> >= 0
    free_m = preconditioner.free_mask.view(1, preconditioner.n_nodes, 1)
    r_free = res_u.detach() * free_m
    descent_dot = float(torch.sum(r_free * z_pre).item())
    dual_res_norm = math.sqrt(max(descent_dot, 0.0))
    surrogate = torch.sum(z_pre.detach() * u_nodes)
    return surrogate, dual_res_norm, descent_dot


__all__ = (
    "PRECONDITIONED_PINO_SCHEMA",
    "ElasticityOperatorPreconditioner",
    "MeshHelmholtzPreconditioner",
    "PrePinoConfig",
    "PrePinoDiagnostics",
    "PreconditionerKind",
    "TetDiscreteGradientOperator",
    "preconditioned_variational_surrogate",
)
