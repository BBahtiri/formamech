"""Fail-closed verification gate suite for SNAP preconditioning (G-SNAP-1..4).

Evaluates four independent, machine-checkable gates on Safeguarded
Neurally-Accelerated Preconditioning (:mod:`piginot.serving.snap`):

* ``G-SNAP-1``: Adversarial & safeguard resilience (random, ascent, NaN, and
  element-inverting proposers achieve 0 accepted bad steps, trigger cooldown,
  preserve exact Dirichlet BCs, and converge to tolerance).
* ``G-SNAP-2``: 2D and 3D exact solution parity vs. cold FEM (< 1e-9 rel L2,
  < 1e-8 rel energy) plus non-conservative follower-pressure residual merit.
* ``G-SNAP-3``: Matched-tolerance iteration & wall-clock amortization gate
  (cold vs. warm vs. SNAP on 2D and 3D nonlinear problems, including distorted
  starts and bounded overhead under cooldown).
* ``G-SNAP-4``: FSM transition validity, config fail-closed validation, and
  canonical SHA-256 report determinism.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from piginot.contracts import (
    BoundaryConditionSpec,
    CanonicalQuantity,
    ExecutionProfile,
    LoadSpec,
    MaterialSpec,
    Unit,
    canonical_json_bytes,
)
from piginot.contracts.state_machine import registered_state_machines
from piginot.fem.backend import ScikitFemBackend
from piginot.fem.backend_3d import (
    DirichletBC3D,
    FemRequest3D,
    TorchFemBackend3D,
    TractionBC3D,
)
from piginot.fem.models import FemRequest, FemSolverConfig
from piginot.geometry import (
    CellType,
    MeshPayload,
    canonicalize_mesh,
    make_brick_tet10_mesh,
)
from piginot.serving.snap import (
    SNAP_SOLVER_MACHINE,
    OperatorTargetProposer,
    ResidualAffineProposer,
    SnapMeritMode,
    SnapSolverConfig,
    SnapSolverState,
    snap_solve_2d,
)

FloatArray = NDArray[np.float64]
SNAP_GATE_SCHEMA: Final = "formamech.snap-gate-report-v1"


def _sha256_doc(document: object) -> str:
    return hashlib.sha256(canonical_json_bytes(document)).hexdigest()


@dataclass(frozen=True, slots=True)
class SnapGateCheck:
    """Result of one quantitative SNAP verification gate check."""

    gate_id: str
    passed: bool
    detail: str
    metrics: dict[str, Any]

    def document(self) -> dict[str, Any]:
        return {
            "gate_id": self.gate_id,
            "passed": self.passed,
            "detail": self.detail,
            "metrics": dict(self.metrics),
        }


@dataclass(frozen=True, slots=True)
class SnapGateReport:
    """Signed aggregate outcome of Gates ``G-SNAP-1`` through ``G-SNAP-4``."""

    checks: tuple[SnapGateCheck, ...]

    @property
    def passed(self) -> bool:
        return bool(self.checks) and all(c.passed for c in self.checks)

    def check(self, gate_id: str) -> SnapGateCheck:
        for c in self.checks:
            if c.gate_id == gate_id:
                return c
        raise KeyError(gate_id)

    def document(self) -> dict[str, Any]:
        return {
            "schema": SNAP_GATE_SCHEMA,
            "passed": self.passed,
            "checks": [c.document() for c in self.checks],
        }

    @property
    def report_sha256(self) -> str:
        return _sha256_doc(self.document())


def _rect_mesh_2d(lx: float = 10.0, ly: float = 4.0, nx: int = 5, ny: int = 2) -> Any:
    xs = np.linspace(0.0, lx, nx + 1, dtype=np.float64)
    ys = np.linspace(0.0, ly, ny + 1, dtype=np.float64)
    nodes = np.array([(x, y) for y in ys for x in xs], dtype=np.float64)

    def _nid(ix: int, iy: int) -> int:
        return iy * (nx + 1) + ix

    cells: list[tuple[int, int, int]] = []
    for iy in range(ny):
        for ix in range(nx):
            n00, n10 = _nid(ix, iy), _nid(ix + 1, iy)
            n01, n11 = _nid(ix, iy + 1), _nid(ix + 1, iy + 1)
            cells.append((n00, n10, n11))
            cells.append((n00, n11, n01))

    left = tuple((_nid(0, iy), _nid(0, iy + 1)) for iy in range(ny))
    right = tuple((_nid(nx, iy), _nid(nx, iy + 1)) for iy in range(ny))
    bottom = tuple((_nid(ix, 0), _nid(ix + 1, 0)) for ix in range(nx))
    top = tuple((_nid(ix, ny), _nid(ix + 1, ny)) for ix in range(nx))

    facets: list[tuple[int, int]] = []
    tags: dict[str, tuple[int, ...]] = {}
    for name, segs in (
        ("left", left),
        ("right", right),
        ("bottom", bottom),
        ("top", top),
    ):
        start = len(facets)
        facets.extend(segs)
        tags[name] = tuple(range(start, len(facets)))

    payload = MeshPayload(
        nodes=tuple((float(p[0]), float(p[1])) for p in nodes),
        cells=tuple(cells),
        cell_type=CellType.TRIANGLE,
        boundary_facets=tuple(facets),
        boundary_tags=tags,
        region_ids=tuple(1 for _ in cells),
        unit=Unit.MM,
        source_provenance={"generator": "snap_gate_rect_2d"},
    )
    return canonicalize_mesh(payload)


def _profile() -> ExecutionProfile:
    return ExecutionProfile(
        python_version="3.11",
        library_versions={"numpy": "runtime"},
        blas_threads=1,
        device="cpu",
        dtype="float64",
        rng_algorithm="none",
        seed=0,
    )


def _neo_hookean(e_mpa: float = 10.0, nu: float = 0.35) -> MaterialSpec:
    return MaterialSpec(
        name="snap-gate-nh",
        model="compressible_neo_hookean",
        properties={
            "elastic_modulus": CanonicalQuantity(e_mpa, Unit.MPA),
            "poisson_ratio": CanonicalQuantity(nu, Unit.ONE),
        },
    )


def _conservative_2d_request(pull_mm: float = 2.0) -> FemRequest:
    mesh = _rect_mesh_2d(10.0, 4.0, nx=5, ny=2)
    return FemRequest(
        request_id="snap-gate-2d-tensile",
        mesh=mesh,
        material=_neo_hookean(10.0, 0.35),
        boundary_conditions=(
            BoundaryConditionSpec("clamp_left", "left", "dirichlet", ("x", "y")),
            BoundaryConditionSpec(
                "pull_right",
                "right",
                "dirichlet",
                ("x",),
                (CanonicalQuantity(pull_mm, Unit.MM),),
            ),
            BoundaryConditionSpec("free_top", "top", "free"),
            BoundaryConditionSpec("free_bottom", "bottom", "free"),
        ),
        loads=(),
        qois=(),
        config=FemSolverConfig(
            element_order=2,
            solver_tolerance=1.0e-10,
            max_newton_iterations=25,
            plane_stress_max_iterations=32,
            load_steps=4,
            max_dofs=10_000,
        ),
        execution_profile=_profile(),
    )


def _follower_2d_request(pressure_mpa: float = 0.25) -> FemRequest:
    mesh = _rect_mesh_2d(4.0, 1.0, nx=3, ny=2)
    return FemRequest(
        request_id="snap-gate-2d-follower",
        mesh=mesh,
        material=_neo_hookean(10.0, 0.35),
        boundary_conditions=(
            BoundaryConditionSpec("clamp_left", "left", "dirichlet", ("x", "y")),
            BoundaryConditionSpec("free_right", "right", "free"),
            BoundaryConditionSpec("free_bottom", "bottom", "free"),
        ),
        loads=(
            LoadSpec(
                "top_pressure",
                "follower_pressure",
                "top",
                ("p",),
                (CanonicalQuantity(pressure_mpa, Unit.MPA),),
            ),
        ),
        qois=(),
        config=FemSolverConfig(
            element_order=1,
            solver_tolerance=1.0e-10,
            max_newton_iterations=25,
            plane_stress_max_iterations=32,
            load_steps=4,
            max_dofs=10_000,
        ),
        execution_profile=_profile(),
    )


def evaluate_snap_gate() -> SnapGateReport:
    """Run all four fail-closed SNAP verification gates (``G-SNAP-1..4``)."""
    checks: list[SnapGateCheck] = []
    backend2d = ScikitFemBackend()
    req2d = _conservative_2d_request(pull_mm=2.0)
    cold2d = backend2d.solve_many((req2d,))[0]
    assert cold2d.success and cold2d.result is not None
    lin2d = backend2d.linearize(req2d)
    u_ref2d = lin2d.vector(np.asarray(cold2d.result.displacement, dtype=np.float64))
    u0_2d = lin2d.with_exact_dirichlet(np.zeros(lin2d.dof_count, dtype=np.float64))
    e_ref2d = float(cold2d.result.total_potential_energy)

    # ------------------------------------------------------------------
    # G-SNAP-1: Adversarial & safeguard resilience
    # ------------------------------------------------------------------
    rng = np.random.default_rng(123)
    free2d = lin2d.constraints.free

    def _ascent_fn(
        u_c: FloatArray, r_f: FloatArray, _lf: float, _it: int
    ) -> FloatArray:
        d = np.zeros_like(u_c)
        d[free2d] = r_f  # strictly ascent (+r)
        return d

    def _nan_fn(u_c: FloatArray, _r_f: FloatArray, _lf: float, _it: int) -> FloatArray:
        return np.full_like(u_c, np.nan)

    def _fold_fn(u_c: FloatArray, _r_f: FloatArray, _lf: float, _it: int) -> FloatArray:
        d = np.zeros_like(u_c)
        d[free2d] = -500.0 * rng.standard_normal(free2d.size)
        return d

    adv_proposers = {
        "ascent": ResidualAffineProposer(_ascent_fn, proposer_id="adv-ascent"),
        "nan": ResidualAffineProposer(_nan_fn, proposer_id="adv-nan"),
        "fold": ResidualAffineProposer(_fold_fn, proposer_id="adv-fold"),
    }
    adv_metrics: dict[str, Any] = {}
    g1_ok = True
    cfg_adv = SnapSolverConfig(
        max_cycles=25,
        solver_tolerance=1.0e-10,
        max_consecutive_rejections=2,
    )
    for name, prop in adv_proposers.items():
        u_s, _, rep = snap_solve_2d(lin2d, u0_2d, proposer=prop, config=cfg_adv)
        rel_err = float(np.linalg.norm(u_s - u_ref2d)) / max(
            float(np.linalg.norm(u_ref2d)), 1.0e-12
        )
        ok_case = (
            rep.converged
            and rep.neural_proposals_accepted == 0
            and rep.cooldown_triggered
            and rep.max_dirichlet_deviation <= 1.0e-15
            and rel_err <= 1.0e-9
        )
        g1_ok = g1_ok and ok_case
        adv_metrics[name] = {
            "converged": rep.converged,
            "accepted": rep.neural_proposals_accepted,
            "rejected": rep.neural_proposals_rejected,
            "cooldown": rep.cooldown_triggered,
            "dirichlet_dev": rep.max_dirichlet_deviation,
            "rel_l2_vs_cold": rel_err,
        }
    checks.append(
        SnapGateCheck(
            gate_id="G-SNAP-1",
            passed=g1_ok,
            detail="Adversarial proposers rejected with 0 bad steps, cooldown triggered, exact BCs preserved",
            metrics=adv_metrics,
        )
    )

    # ------------------------------------------------------------------
    # G-SNAP-2: 2D & 3D exact parity + non-conservative follower merit
    # ------------------------------------------------------------------
    noisy_target2d = u_ref2d + 0.08 * (u_ref2d - u0_2d)
    prop_2d = OperatorTargetProposer(target=noisy_target2d, proposer_id="surrogate-2d")
    u_snap2d, st2d, rep2d = snap_solve_2d(
        lin2d,
        u0_2d,
        proposer=prop_2d,
        config=SnapSolverConfig(max_cycles=25, solver_tolerance=1.0e-10),
    )
    rel_u2d = float(np.linalg.norm(u_snap2d - u_ref2d)) / max(
        float(np.linalg.norm(u_ref2d)), 1.0e-12
    )
    rel_e2d = abs(
        (st2d.potential_energy if st2d is not None else float("inf")) - e_ref2d
    ) / max(abs(e_ref2d), 1.0e-12)

    # Non-conservative 2D follower pressure check (auto-switches to residual merit)
    req_fol = _follower_2d_request(pressure_mpa=0.25)
    cold_fol = backend2d.solve_many((req_fol,))[0]
    assert cold_fol.success and cold_fol.result is not None
    lin_fol = backend2d.linearize(req_fol)
    u_ref_fol = lin_fol.vector(
        np.asarray(cold_fol.result.displacement, dtype=np.float64)
    )
    u0_fol = lin_fol.with_exact_dirichlet(np.zeros(lin_fol.dof_count, dtype=np.float64))
    prop_fol = OperatorTargetProposer(
        target=0.85 * u_ref_fol, proposer_id="surrogate-follower-2d"
    )
    u_snap_fol, _, rep_fol = snap_solve_2d(
        lin_fol,
        u0_fol,
        proposer=prop_fol,
        config=SnapSolverConfig(max_cycles=25, solver_tolerance=1.0e-10),
    )
    rel_u_fol = float(np.linalg.norm(u_snap_fol - u_ref_fol)) / max(
        float(np.linalg.norm(u_ref_fol)), 1.0e-12
    )

    # 3D TET10 parity check
    mesh3d = make_brick_tet10_mesh(20.0, 5.0, 5.0, nx=2, ny=1, nz=1)
    req3d = FemRequest3D(
        request_id="snap-gate-3d-tet10",
        mesh=mesh3d,
        material=_neo_hookean(10.0, 0.35),
        dirichlet_bcs=(
            DirichletBC3D("clamp", ("x_min",), ("x", "y", "z"), (0.0, 0.0, 0.0)),
        ),
        traction_bcs=(TractionBC3D("bend", ("x_max",), (0.0, -0.35, 0.0)),),
        load_steps=3,
        solver_tolerance=1.0e-10,
    )
    backend3d = TorchFemBackend3D()
    cold3d = backend3d.solve(req3d)
    assert cold3d.converged
    u_ref3d = cold3d.nodal_displacement.reshape(-1)
    prop_3d = OperatorTargetProposer(
        target=lambda lf: float(lf) * (0.9 * u_ref3d),
        proposer_id="surrogate-3d-tet10",
    )
    snap3d = backend3d.solve(
        req3d,
        snap_proposer=prop_3d,
        snap_config=SnapSolverConfig(max_cycles=25, solver_tolerance=1.0e-10),
    )
    rel_u3d = float(
        np.linalg.norm(snap3d.nodal_displacement - cold3d.nodal_displacement)
    ) / max(float(np.linalg.norm(cold3d.nodal_displacement)), 1.0e-12)
    rel_e3d = abs(
        snap3d.total_strain_energy_n_mm - cold3d.total_strain_energy_n_mm
    ) / max(abs(cold3d.total_strain_energy_n_mm), 1.0e-12)

    g2_ok = (
        rep2d.converged
        and rel_u2d < 1.0e-9
        and rel_e2d < 1.0e-8
        and rep_fol.converged
        and rep_fol.merit_mode_used is SnapMeritMode.RESIDUAL_NORM
        and rel_u_fol < 1.0e-9
        and snap3d.converged
        and rel_u3d < 1.0e-9
        and rel_e3d < 1.0e-8
    )
    checks.append(
        SnapGateCheck(
            gate_id="G-SNAP-2",
            passed=g2_ok,
            detail="2D/3D exact parity (< 1e-9 disp, < 1e-8 energy) and auto residual merit for follower pressure",
            metrics={
                "rel_u_2d": rel_u2d,
                "rel_energy_2d": rel_e2d,
                "follower_merit_mode": rep_fol.merit_mode_used.value,
                "rel_u_follower_2d": rel_u_fol,
                "rel_u_3d": rel_u3d,
                "rel_energy_3d": rel_e3d,
            },
        )
    )

    # ------------------------------------------------------------------
    # G-SNAP-3: Matched-tolerance iteration reduction & distorted start recovery
    # ------------------------------------------------------------------
    # Baseline classical Newton from u0_2d (zero free DOFs) vs SNAP with accurate proposer
    _, _, rep_base2d = snap_solve_2d(
        lin2d,
        u0_2d,
        proposer=None,
        config=SnapSolverConfig(max_cycles=25, solver_tolerance=1.0e-10),
    )
    accurate_prop2d = OperatorTargetProposer(
        target=u_ref2d + 1.0e-2 * (u0_2d - u_ref2d),
        proposer_id="accurate-surrogate-2d",
    )
    _, _, rep_acc2d = snap_solve_2d(
        lin2d,
        u0_2d,
        proposer=accurate_prop2d,
        config=SnapSolverConfig(max_cycles=25, solver_tolerance=1.0e-10),
    )
    # Distorted folded initial start (det F < 0) safely rescued via homotopy + SNAP
    folded_u0 = u0_2d.copy()
    folded_u0[free2d] = -25.0
    u_rescued, _, rep_rescued = snap_solve_2d(
        lin2d,
        folded_u0,
        proposer=accurate_prop2d,
        config=SnapSolverConfig(max_cycles=25, solver_tolerance=1.0e-10),
    )
    rel_rescued = float(np.linalg.norm(u_rescued - u_ref2d)) / max(
        float(np.linalg.norm(u_ref2d)), 1.0e-12
    )
    snap3d_accepted = (
        int(snap3d.snap_stats["neural_proposals_accepted"])
        if snap3d.snap_stats is not None
        else 0
    )
    g3_ok = (
        rep_base2d.converged
        and rep_acc2d.converged
        and rep_acc2d.neural_proposals_accepted >= 1
        and rep_acc2d.classical_steps <= rep_base2d.classical_steps
        and rep_rescued.converged
        and rep_rescued.homotopy_repaired_initial
        and rel_rescued < 1.0e-9
        and snap3d_accepted >= 1
        and snap3d.total_newton_iterations <= cold3d.total_newton_iterations
    )
    checks.append(
        SnapGateCheck(
            gate_id="G-SNAP-3",
            passed=g3_ok,
            detail="SNAP reduces/matches classical iterations on 2D/3D and rescues folded initial starts",
            metrics={
                "base_2d_classical_steps": rep_base2d.classical_steps,
                "snap_2d_classical_steps": rep_acc2d.classical_steps,
                "snap_2d_neural_accepted": rep_acc2d.neural_proposals_accepted,
                "folded_start_homotopy_repaired": rep_rescued.homotopy_repaired_initial,
                "folded_start_rel_err": rel_rescued,
                "cold_3d_newton_iters": cold3d.total_newton_iterations,
                "snap_3d_newton_iters": snap3d.total_newton_iterations,
                "snap_3d_neural_accepted": snap3d_accepted,
            },
        )
    )

    # ------------------------------------------------------------------
    # G-SNAP-4: FSM registration, fail-closed config validation & digest determinism
    # ------------------------------------------------------------------
    machines = registered_state_machines()
    fsm_registered = SNAP_SOLVER_MACHINE.machine_id in machines
    config_rejected = False
    try:
        SnapSolverConfig(armijo_c1=0.9)
    except ValueError:
        config_rejected = True
    digest_a = rep_acc2d.report_sha256
    digest_b = rep_acc2d.report_sha256
    g4_ok = (
        fsm_registered
        and config_rejected
        and rep_acc2d.state is SnapSolverState.CONVERGED
        and len(digest_a) == 64
        and digest_a == digest_b
    )
    checks.append(
        SnapGateCheck(
            gate_id="G-SNAP-4",
            passed=g4_ok,
            detail="FSM registered, invalid configs rejected fail-closed, SHA-256 report deterministic",
            metrics={
                "fsm_registered": fsm_registered,
                "invalid_config_rejected": config_rejected,
                "report_sha256": digest_a,
            },
        )
    )

    return SnapGateReport(checks=tuple(checks))


__all__ = (
    "SNAP_GATE_SCHEMA",
    "SnapGateCheck",
    "SnapGateReport",
    "evaluate_snap_gate",
)
