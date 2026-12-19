"""Tests for Unified L0/L1/L2 Continuous Precision Dial, HINTS/FPNO & ADR-204 (W2.3)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from scipy.sparse import diags, eye, kron  # type: ignore[import-untyped]

from piginot.bounds.nfcp import NormalizedFunctionalConformalCalibrator
from piginot.bundle import FmbArtifactKind, verify_fmb, write_fmb_archive
from piginot.contracts import CanonicalQuantity, MaterialSpec, Unit
from piginot.fem.backend_3d import (
    DirichletBC3D,
    FemRequest3D,
    TorchFemBackend3D,
    TractionBC3D,
)
from piginot.geometry.mesh3d import make_brick_tet4_mesh
from piginot.serving.dial import DialLevel, PrecisionDialConfig, PrecisionDialEngine
from piginot.serving.fpno_hints import SpectralLowModeProposer, solve_hints_pcg
from piginot.serving.shadow_buffer import (
    ContinualLoopState,
    ShadowCorrectionBuffer,
    evaluate_continual_promotion_gate,
)


def test_hints_fpno_reduces_iterations_at_exact_parity_and_guards_adversarial_proposer() -> (
    None
):
    # 2D 20x20 (400-DOF) SPD discrete FEM elliptic stiffness matrix
    m = 20
    l1 = diags(
        [-1.0 * np.ones(m - 1), 2.0 * np.ones(m), -1.0 * np.ones(m - 1)],
        [-1, 0, 1],
        format="csr",
    )
    i_m = eye(m, format="csr")
    a_mat = (kron(i_m, l1, format="csr") + kron(l1, i_m, format="csr")).tocsr()
    pts = np.linspace(1.0 / (m + 1), m / (m + 1), m)
    gx, gy = np.meshgrid(pts, pts, indexing="ij")
    xx = gx.ravel()
    yy = gy.ravel()
    b = (
        np.sin(np.pi * xx) * np.sin(np.pi * yy)
        + 0.45 * np.sin(2.0 * np.pi * xx) * np.sin(3.0 * np.pi * yy)
        + 0.35 * np.exp(-40.0 * ((xx - 0.65) ** 2 + (yy - 0.35) ** 2))
        + 0.10 * np.sin(9.0 * np.pi * xx) * np.sin(7.0 * np.pi * yy)
    )

    # Smooth 4x4 low-frequency Fourier basis mimicking an FPNO/HINTS coarse neural operator
    modes = np.column_stack(
        [
            np.sin(kx * np.pi * xx) * np.sin(ky * np.pi * yy)
            for kx in range(1, 5)
            for ky in range(1, 5)
        ]
    )
    proposer = SpectralLowModeProposer(modes, a_mat)

    res_classical = solve_hints_pcg(
        a_mat, b, neural_proposer=None, tol=1.0e-10, max_iter=600
    )
    res_hints = solve_hints_pcg(
        a_mat, b, neural_proposer=proposer, tol=1.0e-10, max_iter=600, hints_interval=1
    )
    assert res_classical.converged is True
    assert res_hints.converged is True
    assert res_hints.relative_residual <= 1.0e-10
    assert res_hints.neural_proposals_accepted >= 1
    assert res_hints.iterations < 0.6 * res_classical.iterations
    # Exact discrete parity between classical and HINTS/FPNO solutions (< 1e-9 rel diff)
    rel_diff = float(
        np.linalg.norm(res_hints.solution - res_classical.solution)
    ) / float(np.linalg.norm(res_classical.solution))
    assert rel_diff < 1.0e-9

    # Adversarial proposer (negated residual = anti-descent!) triggers EMA cooldown and still converges!
    res_adv = solve_hints_pcg(
        a_mat,
        b,
        neural_proposer=lambda r: -5.0 * r,
        tol=1.0e-10,
        max_iter=600,
        hints_interval=2,
        max_consecutive_rejects=2,
    )
    assert res_adv.converged is True
    assert res_adv.neural_proposals_accepted == 0
    assert res_adv.neural_cooldown_triggers == 1


def test_precision_dial_l0_l1_l2_and_adr204_immutable_promotion(tmp_path: Path) -> None:
    mesh = make_brick_tet4_mesh(lx=20.0, ly=8.0, lz=8.0, nx=3, ny=2, nz=2)
    mat = MaterialSpec(
        name="dial-nh",
        model="compressible_neo_hookean",
        properties={
            "elastic_modulus": CanonicalQuantity(1000.0, Unit.MPA),
            "poisson_ratio": CanonicalQuantity(0.30, Unit.ONE),
        },
    )
    req = FemRequest3D(
        request_id="dial-3d-test",
        mesh=mesh,
        material=mat,
        dirichlet_bcs=(
            DirichletBC3D("clamp", ("x_min",), ("x", "y", "z"), (0.0, 0.0, 0.0)),
        ),
        traction_bcs=(TractionBC3D("load", ("x_max",), (0.0, -2.0, 0.0)),),
        load_steps=2,
    )
    # Reference exact FEM solution
    ref_res = TorchFemBackend3D().solve(req)
    assert ref_res.converged is True

    # Calibrate NFCP on small perturbation ensemble around ref stress
    rng = np.random.default_rng(5)
    y_true_cal = np.tile(ref_res.nodal_von_mises_mpa, (24, 1))
    y_pred_cal = y_true_cal + rng.normal(0.0, 0.3, size=y_true_cal.shape)
    cal = NormalizedFunctionalConformalCalibrator(alpha=0.10, unit="MPa")
    cal.fit(y_true_cal, y_pred_cal)

    # Create immutable signed parent .fmb v2.0 archive
    parent_fmb = tmp_path / "parent_v2.0.0.fmb"
    manifest_parent = write_fmb_archive(
        parent_fmb,
        {"weights/dummy.bin": b"parent-weights-v1"},
        name="dial-twin",
        version="2.0.0",
        artifact_kind=FmbArtifactKind.OPERATOR_3D,
        created_utc="2026-12-06T00:00:00Z",
    )
    parent_bytes_before = hashlib.sha256(parent_fmb.read_bytes()).hexdigest()

    buf = ShadowCorrectionBuffer(tmp_path / "shadow_buffer.jsonl")
    engine = PrecisionDialEngine(
        surrogate_fn=lambda _: (
            ref_res.nodal_displacement * 0.92,
            ref_res.nodal_von_mises_mpa * 0.92,
        ),
        nfcp_calibrator=cal,
        shadow_buffer=buf,
        config=PrecisionDialConfig(
            parent_manifest_sha256=manifest_parent.manifest_sha256
        ),
    )

    # 1. L0 in-distribution serves instantaneously without FEM
    r_l0 = engine.evaluate(
        req,
        dial=DialLevel.L0_INSTANT_CERTIFIED,
        youngs_modulus_mpa=1000.0,
        poisson_ratio=0.30,
        ood_flagged=False,
    )
    assert r_l0.dial_executed is DialLevel.L0_INSTANT_CERTIFIED
    assert r_l0.escalated is False
    assert r_l0.fem_result is None
    # Its energy interval rests on a stress in exact balance with the load, so it is
    # a bound on the linear-elastic energy, even though the field is a surrogate's.
    assert r_l0.cre_result is not None
    assert r_l0.cre_result.dual_stress_method == "equilibrated"
    assert r_l0.cre_result.bound.passed_tolerance is True
    assert r_l0.document()["cre_dual_stress"]["method"] == "equilibrated"
    # Without the balanced stress the L0 interval is an estimate and says why.
    fast = PrecisionDialEngine(
        surrogate_fn=engine.surrogate_fn,
        config=PrecisionDialConfig(l0_balanced_stress=False),
    ).evaluate(
        req,
        dial=DialLevel.L0_INSTANT_CERTIFIED,
        youngs_modulus_mpa=1000.0,
        poisson_ratio=0.30,
    )
    assert fast.cre_result is not None
    assert fast.cre_result.dual_stress_method == "recovered"
    assert fast.cre_result.bound.passed_tolerance is False
    assert "equilibrate=False" in (fast.cre_result.dual_stress_note or "")

    # 2. L0 on OOD automatically escalates fail-closed to L1 exact FEM!
    r_ood = engine.evaluate(
        req,
        dial=DialLevel.L0_INSTANT_CERTIFIED,
        youngs_modulus_mpa=1000.0,
        poisson_ratio=0.30,
        ood_flagged=True,
    )
    assert r_ood.dial_executed is DialLevel.L1_PRECONDITIONED_EXACT
    assert r_ood.escalated is True
    assert r_ood.fem_result is not None and r_ood.fem_result.converged is True
    rel_err = float(
        np.linalg.norm(r_ood.nodal_displacement - ref_res.nodal_displacement)
    ) / max(float(np.linalg.norm(ref_res.nodal_displacement)), 1.0e-12)
    assert rel_err < 1.0e-8
    # Both intervals bound the same exact energy, so they must overlap.
    assert r_ood.cre_result is not None
    lo0, hi0 = (
        r_l0.cre_result.bound.qoi_lower_ball,
        r_l0.cre_result.bound.qoi_upper_ball,
    )
    lo1, hi1 = (
        r_ood.cre_result.bound.qoi_lower_ball,
        r_ood.cre_result.bound.qoi_upper_ball,
    )
    assert max(lo0, lo1) <= min(hi0, hi1)
    assert lo0 <= lo1

    # 3. L2 appends hash-chained shadow correction entry
    r_l2 = engine.evaluate(
        req,
        dial=DialLevel.L2_ADAPTIVE_CONTINUAL,
        youngs_modulus_mpa=1000.0,
        poisson_ratio=0.30,
    )
    assert r_l2.shadow_entry_sha256 is not None
    chain_ok, chain_errs = buf.verify_chain()
    assert chain_ok is True and chain_errs == ()

    # 4. Frozen holdout regression gate rejects forgetting candidate
    rej = evaluate_continual_promotion_gate(
        parent_fmb_path=parent_fmb,
        new_fmb_output_path=tmp_path / "rejected_v2.0.1.fmb",
        adapter_payload={"adapters/lora.bin": b"bad-lora"},
        baseline_holdout_error=0.05,
        candidate_holdout_error=0.08,  # regressed!
        baseline_ood_error=0.30,
        candidate_ood_error=0.10,
    )
    assert rej.promoted is False
    assert rej.state is ContinualLoopState.REJECTED_REGRESSION

    # 5. Passing candidate mints NEW versioned .fmb while parent remains byte-identical (ADR-204)
    prom = evaluate_continual_promotion_gate(
        parent_fmb_path=parent_fmb,
        new_fmb_output_path=tmp_path / "promoted_v2.0.1.fmb",
        adapter_payload={"adapters/lora.bin": b"good-lora-delta"},
        baseline_holdout_error=0.05,
        candidate_holdout_error=0.049,
        baseline_ood_error=0.30,
        candidate_ood_error=0.09,
        shadow_buffer_digest=r_l2.shadow_entry_sha256,
    )
    assert prom.promoted is True
    assert prom.state is ContinualLoopState.PROMOTED_NEW_FMB
    assert prom.new_archive_path is not None
    new_m, new_files = verify_fmb(prom.new_archive_path)
    assert "adapters/lora.bin" in new_files
    assert new_m.identities["parent_manifest_sha256"] == manifest_parent.manifest_sha256
    assert hashlib.sha256(parent_fmb.read_bytes()).hexdigest() == parent_bytes_before
