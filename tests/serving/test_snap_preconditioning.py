"""Unit, integration, and G-SNAP-1..4 gate tests for SNAP nonlinear preconditioning."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from piginot.bundle import load_bundle
from piginot.certify import verify_receipt_document
from piginot.cli import parse_request
from piginot.fem import ScikitFemBackend
from piginot.serving import (
    SNAP_SOLVER_MACHINE,
    OperatorTargetProposer,
    ResidualAffineProposer,
    ServingMode,
    ServingPath,
    SnapMeritMode,
    SnapSolverConfig,
    SnapSolverState,
    load_recipe,
    serve,
    snap_solve_2d,
    solve_ladder,
)
from piginot.serving.snap_gate import evaluate_snap_gate

ROOT = Path(__file__).resolve().parents[2]
NOTCHED_BUNDLE = ROOT / "bundles" / "notched-v1-cp-freeze"
NOTCHED_REQUEST = ROOT / "bundles" / "requests" / "notched-in-domain.json"
NOTCHED_RECIPE = ROOT / "bundles" / "fem-recipes" / "notched-v1-cp-freeze.json"


def test_snap_config_validation_fail_closed() -> None:
    cfg = SnapSolverConfig()
    doc = cfg.document()
    assert doc["merit_mode"] == "auto"
    assert SNAP_SOLVER_MACHINE.machine_id == "formamech.serving.snap_solver"

    with pytest.raises(ValueError, match="max_cycles"):
        SnapSolverConfig(max_cycles=0)
    with pytest.raises(ValueError, match="solver_tolerance"):
        SnapSolverConfig(solver_tolerance=0.0)
    with pytest.raises(ValueError, match="min_det_f"):
        SnapSolverConfig(min_det_f=-1.0)
    with pytest.raises(ValueError, match="armijo_c1"):
        SnapSolverConfig(armijo_c1=0.6)
    with pytest.raises(ValueError, match="min_descent_cosine"):
        SnapSolverConfig(min_descent_cosine=1.0)
    with pytest.raises(ValueError, match="max_consecutive_rejections"):
        SnapSolverConfig(max_consecutive_rejections=0)
    with pytest.raises(ValueError, match="max_residual_growth_factor"):
        SnapSolverConfig(max_residual_growth_factor=0.5)


def test_snap_full_gate_suite_g_snap_1_through_4() -> None:
    report = evaluate_snap_gate()
    assert report.passed is True, json.dumps(report.document(), indent=2)
    assert len(report.checks) == 4
    for gid in ("G-SNAP-1", "G-SNAP-2", "G-SNAP-3", "G-SNAP-4"):
        assert report.check(gid).passed is True
    assert len(report.report_sha256) == 64


def test_snap_proposer_exception_handled_and_triggers_cooldown() -> None:
    from piginot.serving.snap_gate import _conservative_2d_request

    backend = ScikitFemBackend()
    req = _conservative_2d_request(pull_mm=1.5)
    lin = backend.linearize(req)
    u0 = lin.with_exact_dirichlet(np.zeros(lin.dof_count, dtype=np.float64))

    def _boom(_u: np.ndarray, _r: np.ndarray, _lf: float, _it: int) -> np.ndarray:
        raise RuntimeError("simulated proposer crash")

    prop = ResidualAffineProposer(_boom, proposer_id="crashing-proposer")
    u_sol, _, rep = snap_solve_2d(
        lin,
        u0,
        proposer=prop,
        config=SnapSolverConfig(
            max_cycles=20,
            solver_tolerance=1.0e-10,
            max_consecutive_rejections=1,
        ),
    )
    assert rep.converged is True
    assert rep.state is SnapSolverState.CONVERGED
    assert rep.neural_proposals_accepted == 0
    assert rep.neural_proposals_rejected == 1
    assert rep.cooldown_triggered is True
    assert rep.history[0].neural_reason.startswith("proposer-exception:")
    assert lin.dirichlet_deviation(u_sol) <= 1.0e-15


def test_snap_sign_flip_option_and_exact_neural_direct_convergence() -> None:
    from piginot.serving.snap_gate import _conservative_2d_request

    backend = ScikitFemBackend()
    req = _conservative_2d_request(pull_mm=1.5)
    cold = backend.solve_many((req,))[0]
    assert cold.success and cold.result is not None
    lin = backend.linearize(req)
    u_exact = lin.vector(np.asarray(cold.result.displacement, dtype=np.float64))
    u0 = lin.with_exact_dirichlet(np.zeros(lin.dof_count, dtype=np.float64))

    # Exact target proposer converges directly on the neural step with 0 classical Newton steps
    prop_exact = OperatorTargetProposer(target=u_exact, proposer_id="exact-oracle")
    u_sol, _, rep = snap_solve_2d(
        lin,
        u0,
        proposer=prop_exact,
        config=SnapSolverConfig(max_cycles=10, solver_tolerance=1.0e-10),
    )
    assert rep.converged is True
    assert rep.classical_steps == 0
    assert rep.neural_proposals_accepted == 1
    assert np.linalg.norm(u_sol - u_exact) < 1.0e-10


def test_snap_integration_with_hybrid_serve_and_trust_receipt() -> None:
    if not (
        NOTCHED_BUNDLE.exists() and NOTCHED_REQUEST.exists() and NOTCHED_RECIPE.exists()
    ):
        pytest.skip("shipped notched bundle fixtures not present")

    bundle = load_bundle(NOTCHED_BUNDLE)
    recipe = load_recipe(bundle, NOTCHED_BUNDLE, path=NOTCHED_RECIPE)
    raw_req = json.loads(NOTCHED_REQUEST.read_text(encoding="utf-8"))
    inputs, queries = parse_request(raw_req)

    # 1) Backward compatibility: fast mode is byte-identical without snap_config
    fast_a = serve(bundle, inputs, queries, mode=ServingMode.FAST, confidence=False)
    fast_b = serve(
        bundle,
        inputs,
        queries,
        mode=ServingMode.FAST,
        confidence=False,
        snap_config=None,
    )
    assert fast_a.document() == fast_b.document()

    # 2) Exact mode with SNAP produces SNAP_NEWTON path + verified TrustReceipt
    res_snap = serve(
        bundle,
        inputs,
        queries,
        mode=ServingMode.EXACT,
        recipe=recipe,
        snap_config=SnapSolverConfig(max_cycles=25, solver_tolerance=1.0e-9),
        emit_receipt=True,
    )
    assert res_snap.path is ServingPath.SNAP_NEWTON
    assert res_snap.exact is not None
    assert res_snap.snap_preconditioning is not None
    assert res_snap.snap_preconditioning["converged"] is True
    assert res_snap.trust_receipt is not None
    ok_receipt, receipt_msg = verify_receipt_document(res_snap.trust_receipt)
    assert ok_receipt is True, receipt_msg
    assert "snap_preconditioning" in res_snap.trust_receipt["evidence"]["tier2_fem"]

    # 3) Parity against standard exact solve
    res_std = serve(
        bundle,
        inputs,
        queries,
        mode=ServingMode.EXACT,
        recipe=recipe,
    )
    assert res_std.exact is not None
    u_snap = np.asarray(res_snap.exact.displacement, dtype=np.float64)
    u_std = np.asarray(res_std.exact.displacement, dtype=np.float64)
    rel_diff = float(np.linalg.norm(u_snap - u_std)) / max(
        float(np.linalg.norm(u_std)), 1.0e-12
    )
    assert rel_diff < 1.0e-8

    # 4) Direct solve_ladder call with SNAP from perturbed warm state
    backend = ScikitFemBackend()
    req = recipe.build_request(inputs, res_std.prediction.mesh, "snap-ladder-test")
    lin = backend.linearize(req)
    u_ref_vec = lin.vector(u_std)
    u_init = lin.with_exact_dirichlet(0.85 * u_ref_vec)
    att, attempts = solve_ladder(
        backend,
        req,
        u_init,
        linearization=lin,
        snap_config=SnapSolverConfig(max_cycles=25, solver_tolerance=1.0e-9),
        snap_proposer=OperatorTargetProposer(target=u_ref_vec),
    )
    assert att is not None and att.success
    assert attempts[0].path is ServingPath.SNAP_NEWTON
    assert SnapMeritMode(res_snap.snap_preconditioning["merit_mode_used"]) is (
        SnapMeritMode.POTENTIAL_ENERGY
    )
