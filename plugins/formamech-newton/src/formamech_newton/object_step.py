"""``object_step_fn`` hook for :func:`piginot.robotics.newton_warp_bridge.run_batched_newton_rollout`.

Replaces the built-in spring-damper object model with Newton's tetrahedral
Neo-Hookean solver. FormaMech works in mm and N; Newton works in SI, so the
conversion happens here and nowhere else:

* positions: mm -> m, forces: N -> N, stiffness: MPa -> Pa, time: s.

The step is stateful (Newton integrates velocity), so call :meth:`reset` between
rollouts. ``B`` environments are ``B`` independent copies of the body inside one
Newton model; particle-particle contact is disabled between copies by giving the
particles zero radius.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
import warp as wp

try:  # keep import errors readable: the core package never imports this module
    import newton
except ImportError as exc:  # pragma: no cover
    raise ImportError("formamech-newton requires the `newton` package") from exc

MM_TO_M = 1.0e-3
MPA_TO_PA = 1.0e6


class NewtonObjectStep:
    """Batched deformable-object stepper backed by ``newton.solvers.SolverSemiImplicit``."""

    def __init__(
        self,
        nodes_mm: np.ndarray,
        tets: np.ndarray,
        *,
        youngs_mpa: float,
        poisson: float,
        density_kg_m3: float = 1000.0,
        damping: float = 1.0e-3,
        batch: int = 1,
        fixed_nodes: Sequence[int] = (),
        device: str = "cpu",
        max_substeps: int = 4000,
    ) -> None:
        if not 0.0 < poisson < 0.5:
            raise ValueError("poisson must lie in (0, 0.5)")
        if youngs_mpa <= 0.0 or density_kg_m3 <= 0.0 or batch < 1:
            raise ValueError("youngs_mpa, density and batch must be positive")
        wp.config.quiet = True
        self.nodes_mm = np.asarray(nodes_mm, dtype=np.float64)
        self.tets = np.asarray(tets, dtype=np.int64)
        if self.tets.ndim != 2 or self.tets.shape[1] != 4:
            raise ValueError(
                "tets must have shape (E, 4); reduce TET10 to corner nodes first"
            )
        self.batch = int(batch)
        self.n_nodes = int(self.nodes_mm.shape[0])
        self.fixed = tuple(int(i) for i in fixed_nodes)
        self.device = device
        self.max_substeps = int(max_substeps)

        e_pa = youngs_mpa * MPA_TO_PA
        mu = e_pa / (2.0 * (1.0 + poisson))
        lam = e_pa * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
        self._wave_speed = math.sqrt((lam + 2.0 * mu) / density_kg_m3)
        edges = np.concatenate(
            [self.tets[:, [a, b]] for a in range(4) for b in range(a + 1, 4)]
        )
        lengths = np.linalg.norm(
            self.nodes_mm[edges[:, 0]] - self.nodes_mm[edges[:, 1]], axis=1
        )
        self._h_min_m = float(lengths.min()) * MM_TO_M

        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        verts = [wp.vec3(*(p * MM_TO_M)) for p in self.nodes_mm]
        idx = self.tets.reshape(-1).tolist()
        for _ in range(self.batch):
            builder.add_soft_mesh(
                pos=wp.vec3(0.0, 0.0, 0.0),
                rot=wp.quat_identity(),
                scale=1.0,
                vel=wp.vec3(0.0, 0.0, 0.0),
                vertices=verts,
                indices=idx,
                density=density_kg_m3,
                k_mu=mu,
                k_lambda=lam,
                k_damp=damping,
                particle_radius=0.0,
            )
        for b in range(self.batch):
            for n in self.fixed:
                builder.particle_mass[b * self.n_nodes + n] = 0.0
        self.model = builder.finalize(device=device)
        self.solver = newton.solvers.SolverSemiImplicit(self.model)
        self._s_in, self._s_out = self.model.state(), self.model.state()
        self._control = self.model.control()
        self.reset()

    # -- lifecycle -----------------------------------------------------------------
    def reset(self) -> None:
        self._s_in.particle_qd.zero_()
        self._s_out.particle_qd.zero_()

    def stable_dt(self) -> float:
        """Explicit-integration stability limit with a 0.4 safety factor."""
        return 0.4 * self._h_min_m / self._wave_speed

    # -- hook ----------------------------------------------------------------------
    def __call__(
        self, cur_nodes: torch.Tensor, nodal_f: torch.Tensor, dt: float
    ) -> torch.Tensor:
        """``(B, N, 3)`` nodes in mm and forces in N -> next nodes in mm."""
        if cur_nodes.shape != (self.batch, self.n_nodes, 3):
            raise ValueError(
                f"expected nodes of shape {(self.batch, self.n_nodes, 3)}, got {tuple(cur_nodes.shape)}"
            )
        sub = max(1, math.ceil(dt / self.stable_dt()))
        if sub > self.max_substeps:
            raise RuntimeError(
                f"dt={dt} needs {sub} Newton substeps (> {self.max_substeps}); reduce stiffness or dt"
            )
        h = dt / sub
        q = cur_nodes.detach().cpu().numpy().reshape(-1, 3) * MM_TO_M
        f = nodal_f.detach().cpu().numpy().reshape(-1, 3)
        self._s_in.particle_q.assign(
            wp.array(q.astype(np.float32), dtype=wp.vec3, device=self.device)
        )
        force = wp.array(f.astype(np.float32), dtype=wp.vec3, device=self.device)
        for _ in range(sub):
            self._s_in.clear_forces()
            self._s_in.particle_f.assign(force)
            self.solver.step(self._s_in, self._s_out, self._control, None, h)
            self._s_in, self._s_out = self._s_out, self._s_in
        out = (
            self._s_in.particle_q.numpy().reshape(self.batch, self.n_nodes, 3) / MM_TO_M
        )
        return torch.from_numpy(out).to(device=cur_nodes.device, dtype=cur_nodes.dtype)

    def positions_mm(self) -> np.ndarray:
        return np.asarray(
            self._s_in.particle_q.numpy().reshape(self.batch, self.n_nodes, 3) / MM_TO_M
        )


def make_newton_object_step(**kwargs: Any) -> NewtonObjectStep:
    """Entry-point factory (group ``formamech.robotics.backends``)."""
    return NewtonObjectStep(**kwargs)


__all__ = ("NewtonObjectStep", "make_newton_object_step")
