"""Check the 3D IPC contact solver against Hertz's sphere-on-flat solution.

A near-rigid indenter with a paraboloid tip, ``z = r**2 / (2 R)``, is pushed into
an elastic block. Hertz's half-space solution gives the force for an indentation
``delta``::

    F = 4/3 * E* * sqrt(R) * delta**1.5,     E* = E / (1 - nu**2)

for a rigid indenter. The model is a quarter (symmetry planes ``x = 0`` and
``y = 0``), meshed with linear tetrahedra graded toward the contact. The force is
the barrier force the IPC solver puts on the indenter, and the indentation is the
downward displacement of the block's top surface under the tip.

This is a numerical check of :func:`~piginot.fem.ipc_contact_3d.solve_ipc_deformable_contact_3d`
against an analytical solution, not experimental validation. The block is finite
and its base is held, and linear tetrahedra are stiff on coarse meshes, so the
force comes out above Hertz and the gap shrinks as the mesh is refined.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Final

import numpy as np

from piginot.contracts import (
    CanonicalQuantity,
    MaterialSpec,
    Unit,
    canonical_json_bytes,
)
from piginot.fem.backend_3d import DirichletBC3D, face_node_indices_3d
from piginot.fem.ipc_contact_3d import (
    IpcContact3DConfig,
    assemble_ipc_contact_3d,
    extract_surface_contact_topology,
    solve_ipc_deformable_contact_3d,
)
from piginot.geometry.assembly_3d import AssemblyMesh3D, merge_3d_parts
from piginot.geometry.mesh3d import CanonicalMesh3D, make_brick_tet4_mesh

HERTZ_CHECK_SCHEMA: Final = "formamech.ipc-hertz-check-v1"
HERTZ_CHECK_SCOPE: Final = (
    "Numerical check of the IPC contact solver against Hertz's elastic half-space "
    "solution for a near-rigid paraboloid indenter on a finite block meshed with "
    "linear tetrahedra. Not experimental validation."
)


@dataclass(frozen=True, slots=True)
class HertzCheckConfig:
    """Geometry, material, mesh and solver settings of the Hertz check (mm, MPa)."""

    radius_mm: float = 20.0
    block_half_width_mm: float = 15.0
    block_depth_mm: float = 15.0
    elastic_modulus_mpa: float = 10.0
    poisson_ratio: float = 0.3
    indenter_stiffness_ratio: float = 1000.0
    block_cells: int = 10
    indenter_cells: int = 6
    grading: float = 1.7
    gap_mm: float = 0.05
    d_hat_mm: float = 0.03
    barrier_stiffness: float = 500.0
    load_steps: int = 8
    max_newton_iterations: int = 60
    residual_tol: float = 1.0e-6

    def __post_init__(self) -> None:
        positive = {
            "radius_mm": self.radius_mm,
            "block_half_width_mm": self.block_half_width_mm,
            "block_depth_mm": self.block_depth_mm,
            "elastic_modulus_mpa": self.elastic_modulus_mpa,
            "indenter_stiffness_ratio": self.indenter_stiffness_ratio,
            "gap_mm": self.gap_mm,
            "d_hat_mm": self.d_hat_mm,
            "barrier_stiffness": self.barrier_stiffness,
            "residual_tol": self.residual_tol,
        }
        for name, value in positive.items():
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if not (0.0 <= self.poisson_ratio < 0.5):
            raise ValueError("poisson_ratio must lie in [0, 0.5)")
        if not (1.0 <= self.grading <= 3.0):
            raise ValueError("grading must lie in [1, 3]")
        for name, count in (
            ("block_cells", self.block_cells),
            ("indenter_cells", self.indenter_cells),
            ("load_steps", self.load_steps),
            ("max_newton_iterations", self.max_newton_iterations),
        ):
            if type(count) is not int or count < 1:
                raise ValueError(f"{name} must be a positive integer")

    @property
    def effective_modulus_mpa(self) -> float:
        """Plane-strain modulus ``E* = E / (1 - nu**2)`` of the block."""
        return self.elastic_modulus_mpa / (1.0 - self.poisson_ratio**2)


@dataclass(frozen=True, slots=True)
class HertzPoint:
    """One indentation: what the solver gave and what Hertz predicts."""

    applied_mm: float
    converged: bool
    reason: str
    newton_iterations: int
    indentation_mm: float
    force_n: float
    hertz_force_n: float
    force_ratio: float
    hertz_contact_radius_mm: float
    min_surface_distance_mm: float


@dataclass(frozen=True, slots=True)
class HertzCheckReport:
    """Force against indentation from the IPC solver, next to Hertz."""

    config: HertzCheckConfig
    points: tuple[HertzPoint, ...]
    fitted_exponent: float | None
    scope: str = field(default=HERTZ_CHECK_SCOPE)

    @property
    def all_converged(self) -> bool:
        return all(p.converged for p in self.points)

    @property
    def max_force_error(self) -> float | None:
        """Largest ``|F / F_hertz - 1|`` over the converged points."""
        errs = [abs(p.force_ratio - 1.0) for p in self.points if p.converged]
        return max(errs) if errs else None

    def document(self) -> dict[str, Any]:
        doc: dict[str, Any] = {
            "schema": HERTZ_CHECK_SCHEMA,
            "config": asdict(self.config),
            "effective_modulus_mpa": self.config.effective_modulus_mpa,
            "points": [asdict(p) for p in self.points],
            "all_converged": self.all_converged,
            "fitted_exponent": self.fitted_exponent,
            "hertz_exponent": 1.5,
            "max_force_error": self.max_force_error,
            "scope": self.scope,
        }
        doc["receipt_sha256"] = hashlib.sha256(canonical_json_bytes(doc)).hexdigest()
        return doc


def hertz_force_n(indentation_mm: float, radius_mm: float, e_star_mpa: float) -> float:
    """Hertz force (N) of a rigid sphere of radius ``R`` pressed ``delta`` into a half-space."""
    if indentation_mm <= 0.0:
        return 0.0
    return float(4.0 / 3.0 * e_star_mpa * math.sqrt(radius_mm) * indentation_mm**1.5)


def _material(name: str, e_mpa: float, nu: float) -> MaterialSpec:
    return MaterialSpec(
        name=name,
        model="compressible_neo_hookean",
        properties={
            "elastic_modulus": CanonicalQuantity(e_mpa, Unit.MPA),
            "poisson_ratio": CanonicalQuantity(nu, Unit.ONE),
        },
    )


def _mapped(
    mesh: CanonicalMesh3D,
    warp: Callable[[float, float, float], tuple[float, float, float]],
) -> CanonicalMesh3D:
    return CanonicalMesh3D(
        nodes=tuple(warp(*p) for p in mesh.nodes),
        cells=mesh.cells,
        cell_type=mesh.cell_type,
        surface_triangles=mesh.surface_triangles,
        semantic_face_tags=mesh.semantic_face_tags,
        metadata=mesh.metadata,
    )


def build_hertz_assembly(cfg: HertzCheckConfig) -> AssemblyMesh3D:
    """Quarter model: a graded block and a paraboloid-tipped indenter above it."""
    g = cfg.grading
    w, h = cfg.block_half_width_mm, cfg.block_depth_mm
    nb, ni = cfg.block_cells, cfg.indenter_cells
    block = _mapped(
        make_brick_tet4_mesh(1.0, 1.0, 1.0, nb, nb, nb),
        lambda x, y, z: (w * x**g, w * y**g, h * (1.0 - (1.0 - z) ** g)),
    )
    wi = 0.6 * w
    hi = 0.5 * wi

    def indenter(x: float, y: float, z: float) -> tuple[float, float, float]:
        px, py = wi * x**g, wi * y**g
        tip = (px * px + py * py) / (2.0 * cfg.radius_mm)
        return px, py, h + cfg.gap_mm + hi * z + (1.0 - z) * tip

    tip = _mapped(make_brick_tet4_mesh(1.0, 1.0, 1.0, ni, ni, ni), indenter)
    e = cfg.elastic_modulus_mpa
    return merge_3d_parts(
        [
            ("block", block, _material("hertz-block", e, cfg.poisson_ratio)),
            (
                "indenter",
                tip,
                _material(
                    "hertz-indenter",
                    e * cfg.indenter_stiffness_ratio,
                    cfg.poisson_ratio,
                ),
            ),
        ]
    )


def _fit_exponent(points: Sequence[HertzPoint]) -> float | None:
    good = [p for p in points if p.converged and p.indentation_mm > 0 and p.force_n > 0]
    if len(good) < 2:
        return None
    x = np.log([p.indentation_mm for p in good])
    y = np.log([p.force_n for p in good])
    if float(np.ptp(x)) <= 0.0:
        return None
    return float(np.polyfit(x, y, 1)[0])


def run_hertz_check(
    indentations_mm: Sequence[float] = (0.05, 0.1, 0.2),
    config: HertzCheckConfig | None = None,
) -> HertzCheckReport:
    """Push the indenter to each target indentation and compare the force with Hertz.

    Each target is solved from the undeformed state: the indenter's top is moved
    down by ``gap + target``. A point that does not converge is kept, with its
    reason, and left out of the fitted exponent and the force error.
    """
    cfg = HertzCheckConfig() if config is None else config
    targets = [float(d) for d in indentations_mm]
    if not targets or any(not math.isfinite(d) or d <= 0.0 for d in targets):
        raise ValueError("indentations_mm must be positive and finite")
    asm = build_hertz_assembly(cfg)
    topo = extract_surface_contact_topology(asm)
    nodes = np.asarray(asm.mesh.nodes, dtype=np.float64)
    top = np.asarray(face_node_indices_3d(asm.mesh, ("block:z_max",)), dtype=np.int64)
    centre = int(top[np.argmin(np.linalg.norm(nodes[top, :2], axis=1))])
    on_indenter = topo.vertex_part_id == 1
    solver_cfg = IpcContact3DConfig(
        d_hat_mm=cfg.d_hat_mm,
        barrier_stiffness=cfg.barrier_stiffness,
        enable_self_contact=False,
        enable_edge_edge=False,
        load_steps=cfg.load_steps,
        max_newton_iterations=cfg.max_newton_iterations,
        residual_tol=cfg.residual_tol,
    )
    e_star = cfg.effective_modulus_mpa
    points: list[HertzPoint] = []
    for target in targets:
        bcs = (
            DirichletBC3D("base", ("block:z_min",), ("z",), (0.0,)),
            DirichletBC3D("block_sym_x", ("block:x_min",), ("x",), (0.0,)),
            DirichletBC3D("block_sym_y", ("block:y_min",), ("y",), (0.0,)),
            DirichletBC3D("indenter_sym_x", ("indenter:x_min",), ("x",), (0.0,)),
            DirichletBC3D("indenter_sym_y", ("indenter:y_min",), ("y",), (0.0,)),
            DirichletBC3D(
                "push", ("indenter:z_max",), ("z",), (-(cfg.gap_mm + target),)
            ),
        )
        res = solve_ipc_deformable_contact_3d(
            asm,
            dirichlet_bcs=bcs,
            config=solver_cfg,
            problem_id=f"hertz-check-{target:g}mm",
        )
        x_def = nodes + res.nodal_displacement
        _, grad, *_ = assemble_ipc_contact_3d(x_def, x_def, topo, solver_cfg)
        # Quarter model: the full force is four times the quarter's.
        force = -4.0 * float(grad.reshape(-1, 3)[on_indenter, 2].sum())
        delta = -float(res.nodal_displacement[centre, 2])
        f_hertz = hertz_force_n(delta, cfg.radius_mm, e_star)
        points.append(
            HertzPoint(
                applied_mm=target,
                converged=res.converged,
                reason=res.reason,
                newton_iterations=res.total_newton_iterations,
                indentation_mm=delta,
                force_n=force,
                hertz_force_n=f_hertz,
                force_ratio=force / f_hertz if f_hertz > 0.0 else math.nan,
                hertz_contact_radius_mm=math.sqrt(cfg.radius_mm * max(delta, 0.0)),
                min_surface_distance_mm=res.min_surface_distance_mm,
            )
        )
    return HertzCheckReport(
        config=cfg, points=tuple(points), fitted_exponent=_fit_exponent(points)
    )


__all__ = [
    "HERTZ_CHECK_SCHEMA",
    "HERTZ_CHECK_SCOPE",
    "HertzCheckConfig",
    "HertzCheckReport",
    "HertzPoint",
    "build_hertz_assembly",
    "hertz_force_n",
    "run_hertz_check",
]
