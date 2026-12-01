"""Executable architectural interoperability gate suite (G-INTEROP-1..5).

Verifies that SNAP preconditioning, Finite-Strain PANN, and Adaptive POD/ESCW
Hyperreduced FEMU operate as one unified closed-loop architecture across
FormaMech's bundles, workspaces, Agent Harness, MCP server, REST API, CLI,
qualification, active learning, and 3D optimization layers.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final

import numpy as np
import torch

from piginot.contracts import canonical_json_bytes

INTEROP_GATE_SCHEMA: Final = "formamech.interoperability-gate-v1"
_REPO_ROOT: Final = Path(__file__).resolve().parents[3]


def _sha256_doc(doc: object) -> str:
    return hashlib.sha256(canonical_json_bytes(doc)).hexdigest()


@dataclass(frozen=True, slots=True)
class InteropGateCheck:
    """Result of one fail-closed architectural interoperability gate."""

    gate_id: str
    passed: bool
    summary: str
    metrics: Mapping[str, Any]

    def document(self) -> dict[str, Any]:
        return {
            "gate_id": self.gate_id,
            "passed": self.passed,
            "summary": self.summary,
            "metrics": dict(self.metrics),
        }


@dataclass(frozen=True, slots=True)
class InteroperabilityGateReport:
    """SHA-256 signed report across ``G-INTEROP-1`` through ``G-INTEROP-5``."""

    checks: tuple[InteropGateCheck, ...]
    passed: bool
    schema: str = INTEROP_GATE_SCHEMA

    def document(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "passed": self.passed,
            "checks": [c.document() for c in self.checks],
        }

    @property
    def report_sha256(self) -> str:
        return _sha256_doc(self.document())


def _run_fresh_python(code: str) -> tuple[int, str, str]:
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        cwd=str(_REPO_ROOT),
        timeout=120,
    )
    return int(proc.returncode), proc.stdout.strip(), proc.stderr.strip()


def _gate_interop_1_cross_process_material_bundles(
    tmp_root: Path,
) -> InteropGateCheck:
    """G-INTEROP-1: Self-contained PANN bundles reload & verify in fresh Python processes."""
    from piginot.bundle import BundleIntegrityError, build_bundle, load_bundle, predict
    from piginot.bundle.inference import NEURAL_MATERIAL_PATH, WEIGHTS_PATH
    from piginot.cad.parametric_3d import (
        default_holed_block_3d_spec,
        sample_parametric_cad_3d_doe,
    )
    from piginot.cli import parse_request
    from piginot.fem.backend_3d import TractionBC3D
    from piginot.geometry import make_brick_tet4_mesh
    from piginot.materials import (
        PolyconvexNeuralConfig,
        PolyconvexNeuralMaterial,
        register_neural_material,
    )
    from piginot.operators.geometry_3d import SURFACE_3D_GALE_FEATURE_DIM
    from piginot.operators.surface_operator_3d import Surface3DConfig
    from piginot.training.energy_engine_3d import (
        LoadCase3D,
        PlanarClampLifting3D,
        Surface3DTrainingConfig,
        load_surface_3d_bundle,
        predict_3d_bundle,
        save_surface_3d_bundle,
        train_surface_3d_operator,
    )
    from piginot.training.parametric_3d_engine import (
        Parametric3DPhysicsConfig,
        Parametric3DTrainingConfig,
        load_parametric_3d_bundle,
        predict_parametric_3d,
        save_parametric_3d_bundle,
        train_parametric_3d_operator,
    )

    pann = PolyconvexNeuralMaterial(
        PolyconvexNeuralConfig(
            hidden_dims=(8, 8),
            initial_shear_mpa=3.5,
            initial_bulk_mpa=14.0,
            initial_icnn_scale=0.05,
            seed=7,
        )
    )
    register_neural_material(pann)
    pann_spec = pann.to_material_spec("interop-pann")

    # (a) 3D Surface3DBundle with embedded PANN
    mesh3d = make_brick_tet4_mesh(12.0, 4.0, 4.0, nx=2, ny=1, nz=1)
    case = LoadCase3D(
        case_id="c0",
        parameter_vector=(0.25,),
        traction_bcs=(TractionBC3D("tip", ("x_max",), (0.25, 0.0, 0.0)),),
    )
    surf_bundle = train_surface_3d_operator(
        mesh=mesh3d,
        material=pann_spec,
        clamped_face_tags=("x_min",),
        loaded_face_tags=("x_max",),
        lifting=PlanarClampLifting3D(axis="x", plane_coord=0.0, extent_mm=12.0),
        train_cases=(case,),
        operator_config=Surface3DConfig(
            parameter_dim=1,
            hidden_dim=16,
            slice_count=4,
            num_blocks=1,
            num_heads=2,
        ),
        training_config=Surface3DTrainingConfig(
            epochs=2, quadrature_subsample=16, seed=0
        ),
        dtype=torch.float32,
    )
    surf_dir = tmp_root / "surf3d_pann"
    surf_manifest = save_surface_3d_bundle(surf_bundle, surf_dir)
    surf_ref = predict_3d_bundle(surf_bundle, case, mode="fast")

    rc_surf, out_surf, err_surf = _run_fresh_python(
        f"import json; "
        f"from piginot.fem.backend_3d import TractionBC3D; "
        f"from piginot.training.energy_engine_3d import LoadCase3D, load_surface_3d_bundle, predict_3d_bundle; "
        f"b = load_surface_3d_bundle({str(surf_dir)!r}); "
        f"c = LoadCase3D('c0', (0.25,), (TractionBC3D('tip', ('x_max',), (0.25, 0.0, 0.0)),)); "
        f"r = predict_3d_bundle(b, c, mode='fast'); "
        f"print(json.dumps({{'model': b.material.model, 'vm': r.peak_von_mises_mpa, 'u': r.max_displacement_mm}}))"
    )
    if rc_surf != 0:
        raise RuntimeError(f"fresh-process surface3d reload failed: {err_surf}")
    surf_sub = json.loads(out_surf.splitlines()[-1])
    surf_vm_diff = abs(float(surf_sub["vm"]) - float(surf_ref.peak_von_mises_mpa))

    # Tamper 1 byte of surface3d neural_material.safetensors
    nm_surf_path = surf_dir / "neural_material.safetensors"
    orig_nm = nm_surf_path.read_bytes()
    nm_surf_path.write_bytes(orig_nm[:-1] + bytes([orig_nm[-1] ^ 0xFF]))
    surf_tamper_rejected = False
    try:
        load_surface_3d_bundle(surf_dir)
    except ValueError:
        surf_tamper_rejected = True
    finally:
        nm_surf_path.write_bytes(orig_nm)

    # (b) 3D Parametric3DBundle with embedded PANN
    p_spec = default_holed_block_3d_spec(mesh_size_mm=9.5)
    p_doe = sample_parametric_cad_3d_doe(p_spec, count=2, seed_offset=2)
    p_phys = Parametric3DPhysicsConfig.from_material_spec(
        pann_spec, traction_mpa=(0.25, 0.0, 0.0), load_steps=1
    )
    p_bundle = train_parametric_3d_operator(
        p_spec,
        p_phys,
        p_doe.instances,
        operator_config=Surface3DConfig(
            parameter_dim=len(p_spec.parameters),
            surface_feature_dim=SURFACE_3D_GALE_FEATURE_DIM,
            hidden_dim=16,
            slice_count=4,
            num_blocks=1,
            num_heads=2,
        ),
        training_config=Parametric3DTrainingConfig(
            epochs=2, quadrature_subsample=16, seed=0
        ),
        dtype=torch.float32,
    )
    p_dir = tmp_root / "param3d_pann"
    p_manifest = save_parametric_3d_bundle(p_bundle, p_dir)
    p_params = dict(p_doe.instances[0].parameters)
    p_ref = predict_parametric_3d(p_bundle, p_params, mode="fast", emit_receipt=False)

    rc_p3d, out_p3d, err_p3d = _run_fresh_python(
        f"import json; "
        f"from piginot.training.parametric_3d_engine import load_parametric_3d_bundle, predict_parametric_3d; "
        f"b = load_parametric_3d_bundle({str(p_dir)!r}); "
        f"r = predict_parametric_3d(b, {p_params!r}, mode='fast', emit_receipt=False); "
        f"print(json.dumps({{'model': b.physics.material_model, 'vm': r.peak_von_mises_mpa, 'accepted': r.accepted}}))"
    )
    if rc_p3d != 0:
        raise RuntimeError(f"fresh-process parametric3d reload failed: {err_p3d}")
    p3d_sub = json.loads(out_p3d.splitlines()[-1])
    p3d_vm_diff = abs(float(p3d_sub["vm"]) - float(p_ref.peak_von_mises_mpa or 0.0))

    nm_p_path = p_dir / "neural_material.safetensors"
    orig_p = nm_p_path.read_bytes()
    nm_p_path.write_bytes(orig_p[:-1] + bytes([orig_p[-1] ^ 0xFF]))
    p3d_tamper_rejected = False
    try:
        load_parametric_3d_bundle(p_dir)
    except ValueError:
        p3d_tamper_rejected = True
    finally:
        nm_p_path.write_bytes(orig_p)

    # (c) 2D Bundle with embedded PANN & strict G15 rejection on tamper/mismatch
    notched_src = _REPO_ROOT / "bundles" / "notched-v1-cp-freeze"
    notched_req = _REPO_ROOT / "bundles" / "requests" / "notched-in-domain.json"
    src_bundle = load_bundle(notched_src)
    pann_model_spec = replace(
        src_bundle.model,
        material_name=pann.model_name,
        material_model=pann.model_name,
    )
    b2d_dir = tmp_root / "bundle2d_pann"
    build_bundle(
        b2d_dir,
        name="notched-pann-interop",
        created_utc=src_bundle.manifest.created_utc,
        claim_level=src_bundle.manifest.claim_level,
        reference_mesh=src_bundle.reference_mesh,
        morph_map=src_bundle.morph_map,
        envelope=src_bundle.envelope,
        model=pann_model_spec,
        weights=(src_bundle.path / WEIGHTS_PATH).read_bytes(),
        verification=src_bundle.verification,
        limitation_items=list(src_bundle.limitations.get("items", ())),
        identities=dict(src_bundle.manifest.identities),
    )
    req_raw = json.loads(notched_req.read_text(encoding="utf-8"))
    in_parsed, q_parsed = parse_request(req_raw)
    b2d_inproc = load_bundle(b2d_dir)
    pred2d_ref = predict(b2d_inproc, in_parsed, q_parsed, confidence=False)
    assert pred2d_ref.vertices is not None
    pmat_norm_ref = float(torch.linalg.norm(pred2d_ref.vertices.P_material).item())

    rc_2d, out_2d, err_2d = _run_fresh_python(
        f"import json, torch; "
        f"from pathlib import Path; "
        f"from piginot.bundle import load_bundle, predict; "
        f"from piginot.cli import parse_request; "
        f"b = load_bundle({str(b2d_dir)!r}); "
        f"raw = json.loads(Path({str(notched_req)!r}).read_text(encoding='utf-8')); "
        f"inp, q = parse_request(raw); "
        f"p = predict(b, inp, q, confidence=False); "
        f"print(json.dumps({{'model': b.model.material_model, 'pmat_norm': float(torch.linalg.norm(p.vertices.P_material).item())}}))"
    )
    if rc_2d != 0:
        raise RuntimeError(f"fresh-process 2D bundle reload failed: {err_2d}")
    sub_2d = json.loads(out_2d.splitlines()[-1])
    b2d_pmat_diff = abs(float(sub_2d["pmat_norm"]) - pmat_norm_ref)

    nm_2d_path = b2d_dir / NEURAL_MATERIAL_PATH
    orig_2d = nm_2d_path.read_bytes()
    nm_2d_path.write_bytes(orig_2d[:-1] + bytes([orig_2d[-1] ^ 0xFF]))
    b2d_tamper_rejected = False
    try:
        load_bundle(b2d_dir)
    except BundleIntegrityError:
        b2d_tamper_rejected = True
    finally:
        nm_2d_path.write_bytes(orig_2d)

    passed = (
        "neural_material_file" in surf_manifest
        and surf_sub["model"] == pann.model_name
        and surf_vm_diff < 1.0e-12
        and surf_tamper_rejected
        and "neural_material_file" in p_manifest
        and p3d_sub["model"] == pann.model_name
        and bool(p3d_sub["accepted"])
        and p3d_vm_diff < 1.0e-12
        and p3d_tamper_rejected
        and sub_2d["model"] == pann.model_name
        and b2d_pmat_diff < 1.0e-12
        and b2d_tamper_rejected
    )
    return InteropGateCheck(
        gate_id="G-INTEROP-1",
        passed=passed,
        summary="Cross-process self-contained PANN reload & tamper rejection across 3D surface, 3D parametric, and 2D bundles.",
        metrics={
            "pann_model_name": pann.model_name,
            "surface_3d_fresh_proc_vm_diff": surf_vm_diff,
            "surface_3d_tamper_rejected": surf_tamper_rejected,
            "parametric_3d_fresh_proc_vm_diff": p3d_vm_diff,
            "parametric_3d_tamper_rejected": p3d_tamper_rejected,
            "bundle_2d_fresh_proc_pmat_diff": b2d_pmat_diff,
            "bundle_2d_tamper_rejected": b2d_tamper_rejected,
        },
    )


def _gate_interop_2_unified_snap_auto(tmp_root: Path) -> InteropGateCheck:
    """G-INTEROP-2: Automatic snap='auto' acceleration across 3D serving, FFD opt, active oracle, and REST API."""
    from piginot.active import (
        AcquisitionCandidate,
        AcquisitionPlan,
        make_snap_active_oracle,
        run_active_fem_campaign,
    )
    from piginot.cad.parametric_3d import (
        default_holed_block_3d_spec,
        sample_parametric_cad_3d_doe,
    )
    from piginot.contracts import CanonicalQuantity, MaterialSpec, Unit
    from piginot.fem.backend_3d import (
        DirichletBC3D,
        FemRequest3D,
        TorchFemBackend3D,
        TractionBC3D,
    )
    from piginot.geometry import make_brick_tet4_mesh
    from piginot.operators.geometry_3d import SURFACE_3D_GALE_FEATURE_DIM
    from piginot.operators.surface_operator_3d import Surface3DConfig
    from piginot.optimization.ffd_shape_opt_3d import optimize_3d_ffd_shape
    from piginot.serving.api_server import FormaMechApiApplication
    from piginot.serving.audit_ledger import AuditEventKind
    from piginot.training.parametric_3d_engine import (
        Parametric3DPhysicsConfig,
        Parametric3DTrainingConfig,
        predict_parametric_3d,
        train_parametric_3d_operator,
    )

    # 1) Parametric 3D exact mode with snap_mode="auto" vs "off"
    p_spec = default_holed_block_3d_spec(mesh_size_mm=9.5)
    p_doe = sample_parametric_cad_3d_doe(p_spec, count=2, seed_offset=3)
    p_phys = Parametric3DPhysicsConfig(
        youngs_modulus_mpa=15.0,
        poisson_ratio=0.35,
        traction_mpa=(0.25, 0.0, 0.0),
        load_steps=2,
    )
    p_bundle = train_parametric_3d_operator(
        p_spec,
        p_phys,
        p_doe.instances,
        operator_config=Surface3DConfig(
            parameter_dim=len(p_spec.parameters),
            surface_feature_dim=SURFACE_3D_GALE_FEATURE_DIM,
            hidden_dim=16,
            slice_count=4,
            num_blocks=1,
            num_heads=2,
        ),
        training_config=Parametric3DTrainingConfig(
            epochs=2, quadrature_subsample=16, seed=0
        ),
        dtype=torch.float32,
    )
    p_params = dict(p_doe.instances[0].parameters)
    rep_snap = predict_parametric_3d(
        p_bundle, p_params, mode="exact", snap_mode="auto", emit_receipt=True
    )
    rep_off = predict_parametric_3d(
        p_bundle, p_params, mode="exact", snap_mode="off", emit_receipt=True
    )
    assert rep_snap.nodal_displacement is not None
    assert rep_off.nodal_displacement is not None
    p3d_snap_diff = float(
        np.linalg.norm(rep_snap.nodal_displacement - rep_off.nodal_displacement)
        / max(float(np.linalg.norm(rep_off.nodal_displacement)), 1.0e-12)
    )
    p3d_receipt_has_snap = bool(
        rep_snap.trust_receipt is not None
        and isinstance(
            rep_snap.trust_receipt.get("evidence", {})
            .get("tier2_fem", {})
            .get("snap_preconditioning"),
            dict,
        )
    )

    # 2) 3D FFD shape optimization with snap_mode="auto" vs "off"
    mesh = make_brick_tet4_mesh(16.0, 4.0, 4.0, nx=2, ny=1, nz=1)
    nh_mat = MaterialSpec(
        name="ffd-nh",
        model="compressible_neo_hookean",
        properties={
            "elastic_modulus": CanonicalQuantity(20.0, Unit.MPA),
            "poisson_ratio": CanonicalQuantity(0.35, Unit.ONE),
        },
    )
    ffd_bcs_d = (DirichletBC3D("clamp", ("x_min",), ("x", "y", "z"), (0.0, 0.0, 0.0)),)
    ffd_bcs_t = (TractionBC3D("tip", ("x_max",), (0.25, -0.05, 0.0)),)
    ffd_snap = optimize_3d_ffd_shape(
        mesh,
        nh_mat,
        dirichlet_bcs=ffd_bcs_d,
        traction_bcs=ffd_bcs_t,
        max_displacement_limit_mm=5.0,
        iterations=2,
        snap_mode="auto",
    )
    ffd_off = optimize_3d_ffd_shape(
        mesh,
        nh_mat,
        dirichlet_bcs=ffd_bcs_d,
        traction_bcs=ffd_bcs_t,
        max_displacement_limit_mm=5.0,
        iterations=2,
        snap_mode="off",
    )
    ffd_vol_diff = abs(ffd_snap.optimized_volume_mm3 - ffd_off.optimized_volume_mm3)

    # 3) Active-FEM SNAP oracle
    backend3d = TorchFemBackend3D()
    captured_active_snap: list[Any] = []

    def _build_req(cand: AcquisitionCandidate) -> tuple[FemRequest3D, Any]:
        req = FemRequest3D(
            request_id=f"act-{cand.case_id}",
            mesh=mesh,
            material=nh_mat,
            dirichlet_bcs=ffd_bcs_d,
            traction_bcs=ffd_bcs_t,
            load_steps=1,
        )
        return req, np.zeros((len(mesh.nodes), 3), dtype=np.float64)

    oracle = make_snap_active_oracle(
        build_request_and_initial=_build_req, backend=backend3d, snap_mode="auto"
    )
    act_plan = AcquisitionPlan(
        plan_id="snap-active-check",
        arm_kind="physics_dwr_diversity",
        budget_solves=1,
        batch_size=1,
        seed=0,
    )
    run_active_fem_campaign(
        plan=act_plan,
        score_pool=lambda _r, _a: (
            AcquisitionCandidate(
                case_id="train-0",
                partition="TRAIN",
                feature_vector=(0.5,),
                eta_energy=0.1,
            ),
        ),
        solve_train_case=oracle,
        on_round_complete=lambda _r, items: captured_active_snap.extend(
            item[1].payload.get("snap_stats") for item in items
        ),
    )
    active_has_snap = bool(
        captured_active_snap and isinstance(captured_active_snap[0], dict)
    )

    # 4) REST API /v1/predict with default snap_mode="auto" + audit & Prometheus check
    notched_src = _REPO_ROOT / "bundles" / "notched-v1-cp-freeze"
    notched_req = _REPO_ROOT / "bundles" / "requests" / "notched-in-domain.json"
    in_inputs = json.loads(notched_req.read_text(encoding="utf-8"))["inputs"]
    api_app = FormaMechApiApplication(
        tmp_root / "api_snap_ws",
        bundle_path=notched_src,
        default_snap_mode="auto",
    )
    st, _, resp_bytes = api_app.handle_request(
        "POST",
        "/v1/predict",
        json.dumps({"inputs": in_inputs, "mode": "exact"}).encode("utf-8"),
    )
    api_doc = json.loads(resp_bytes.decode("utf-8"))
    api_metrics = api_app.prometheus_metrics_text()
    ledger_entries = api_app.ledger.read_entries()
    api_audit_ok = (
        st == 200
        and api_doc.get("serving_path") == "snap_newton"
        and len(ledger_entries) == 1
        and ledger_entries[0]["event_kind"] == AuditEventKind.FEM_FALLBACK.value
        and "formamech_snap_accelerated_total 1" in api_metrics
    )

    passed = (
        rep_snap.accepted
        and rep_snap.serving_path == "snap_newton_3d"
        and p3d_snap_diff < 1.0e-10
        and p3d_receipt_has_snap
        and ffd_snap.snap_accelerated_evals > 0
        and ffd_vol_diff < 1.0e-9
        and active_has_snap
        and api_audit_ok
    )
    return InteropGateCheck(
        gate_id="G-INTEROP-2",
        passed=passed,
        summary="Unified snap='auto' acceleration across 3D serving, FFD optimization, active learning, and REST API.",
        metrics={
            "parametric_3d_serving_path": rep_snap.serving_path,
            "parametric_3d_snap_vs_off_rel_diff": p3d_snap_diff,
            "parametric_3d_receipt_has_snap": p3d_receipt_has_snap,
            "ffd_snap_accelerated_evals": ffd_snap.snap_accelerated_evals,
            "ffd_vol_diff": ffd_vol_diff,
            "active_oracle_has_snap": active_has_snap,
            "api_serving_path": api_doc.get("serving_path"),
            "api_audit_and_metrics_ok": api_audit_ok,
        },
    )


def _gate_interop_3_zero_glue_harness_loop(tmp_root: Path) -> InteropGateCheck:
    """G-INTEROP-3: Single zero-glue Harness session from CAD -> FEMU -> Admit -> FEM -> Train -> Serve -> Ledger."""
    from piginot.harness import FormaMechAgentHarness, HarnessBudget

    harness = FormaMechAgentHarness(
        tmp_root / "harness_loop_ws",
        budget=HarnessBudget(
            max_fem_solves=16, max_training_epochs=64, max_dofs=100000
        ),
    )

    e_cad = harness.invoke(
        "cad.generate_sample_3d",
        {"workspace_dir": "part3d", "template": "box", "mesh_size_mm": 7.0},
    )
    e_femu = harness.invoke(
        "validate.discover_neural_femu",
        {
            "synthetic_target_model": "mooney_rivlin",
            "nx": 2,
            "ny": 1,
            "nz": 1,
            "adam_steps": 6,
            "lbfgs_steps": 4,
            "enrichment_interval": 5,
            "run_admission_check": True,
        },
    )
    # Implicit artifact_path inherited from session!
    e_admit = harness.invoke("materials.admit_neural_pann", {"samples": 64, "grid": 5})
    # Implicit active PANN inherited in 3D FEM!
    e_fem = harness.invoke("fem.solve_3d_solid", {"load_steps": 1})
    # Implicit active PANN inherited & embedded in 3D parametric operator bundle!
    e_train = harness.invoke(
        "surrogate.train_parametric_3d",
        {"train_count": 2, "epochs": 2, "mesh_size_mm": 9.5},
    )
    # Implicit bundle_dir inherited + snap_mode="auto" in exact mode!
    e_pred = harness.invoke(
        "surrogate.predict_parametric_3d",
        {
            "parameters": {
                "lx": 20.0,
                "ly": 11.666666666666666,
                "hole_radius": 1.96,
            },
            "mode": "exact",
        },
    )
    e_led = harness.invoke("governance.verify_session_ledger", {})
    snap_meta = harness.snapshot().metadata

    r_femu = e_femu.result or {}
    r_admit = e_admit.result or {}
    r_fem = e_fem.result or {}
    r_train = e_train.result or {}
    r_pred = e_pred.result or {}
    r_led = e_led.result or {}

    fem_model = str(r_fem.get("material_model", ""))
    train_model = str(r_train.get("material_model", ""))
    pred_model = str(r_pred.get("material_model", ""))
    femu_model = str(r_femu.get("material_model", ""))

    passed = (
        e_cad.ok
        and e_femu.ok
        and e_admit.ok
        and bool(r_admit.get("passed"))
        and e_fem.ok
        and bool(r_fem.get("converged"))
        and fem_model.startswith("pann-")
        and fem_model == femu_model
        and e_train.ok
        and bool(r_train.get("embedded_neural_material"))
        and train_model == femu_model
        and e_pred.ok
        and pred_model == femu_model
        and r_pred.get("serving_path") == "snap_newton_3d"
        and isinstance(r_pred.get("snap_stats"), dict)
        and e_led.ok
        and bool(r_led.get("verified"))
        and snap_meta.get("active_material_model") == femu_model
        and snap_meta.get("active_material_admitted") is True
        and isinstance(snap_meta.get("active_parametric_bundle_3d"), str)
    )
    return InteropGateCheck(
        gate_id="G-INTEROP-3",
        passed=passed,
        summary="Zero-glue Harness closed loop: CAD -> FEMU -> Admit -> 3D FEM -> 3D Surrogate -> SNAP Serve -> Ledger.",
        metrics={
            "femu_model": femu_model,
            "fem_inherited_model": fem_model,
            "train_inherited_model": train_model,
            "predict_serving_path": r_pred.get("serving_path"),
            "ledger_verified": r_led.get("verified"),
            "session_active_material_admitted": snap_meta.get(
                "active_material_admitted"
            ),
        },
    )


def _gate_interop_4_cli_mcp_workbench_parity(tmp_root: Path) -> InteropGateCheck:
    """G-INTEROP-4: CLI materials/predict --snap, MCP closed-loop prompt, and 3D Workbench summary."""
    from piginot.cli import main as cli_main
    from piginot.materials import (
        PolyconvexNeuralConfig,
        PolyconvexNeuralMaterial,
        export_material_artifact,
    )
    from piginot.mcp_server import FormaMechMcpServer
    from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace

    # 1) CLI: formamech materials admit <artifact>
    pann = PolyconvexNeuralMaterial(
        PolyconvexNeuralConfig(
            hidden_dims=(6, 6), initial_shear_mpa=3.0, initial_bulk_mpa=10.0, seed=1
        )
    )
    art_w = tmp_root / "cli_pann.safetensors"
    art_m = tmp_root / "cli_pann_manifest.json"
    export_material_artifact(pann, art_w, manifest_path=art_m, base_dir=tmp_root)
    admit_out = tmp_root / "cli_admit.json"
    rc_admit = cli_main(
        [
            "materials",
            "admit",
            str(art_m),
            "--samples",
            "64",
            "--grid",
            "5",
            "--output",
            str(admit_out),
        ]
    )
    admit_doc = json.loads(admit_out.read_text(encoding="utf-8"))

    # 2) CLI: formamech predict <bundle> --mode exact --snap auto --receipt
    notched_src = _REPO_ROOT / "bundles" / "notched-v1-cp-freeze"
    notched_req = _REPO_ROOT / "bundles" / "requests" / "notched-in-domain.json"
    pred_out = tmp_root / "cli_pred_snap.json"
    rc_pred = cli_main(
        [
            "predict",
            str(notched_src),
            "--request",
            str(notched_req),
            "--mode",
            "exact",
            "--snap",
            "auto",
            "--receipt",
            "--output",
            str(pred_out),
        ]
    )
    pred_doc = json.loads(pred_out.read_text(encoding="utf-8"))

    # 3) MCP closed-loop prompt
    mcp_ws_dir = tmp_root / "mcp_ws"
    mcp_ws_dir.mkdir(parents=True, exist_ok=True)
    mcp = FormaMechMcpServer(mcp_ws_dir)
    prompt_names = {p["name"] for p in mcp.list_prompts()}
    twin_prompt = mcp.get_prompt("discover-material-to-verified-twin")

    # 4) 3D Workbench active-material + SNAP warm cache
    wb = Workbench3DWorkspace(tmp_root / "wb3d_ws")
    wb.import_sample_box(mesh_size_mm=7.0)
    wb.save_active_material(pann, admission_passed=True)
    wb_res = wb.solve_preview_fem(load_steps=1, snap_mode="auto")
    np.savez(
        wb.results_dir / "latest_fem_3d.npz",
        nodal_displacement=wb_res.nodal_displacement,
        nodal_von_mises_mpa=wb_res.nodal_von_mises_mpa,
    )
    wb_res2 = wb.solve_preview_fem(load_steps=1, snap_mode="auto")
    wb_summary = wb.workspace_summary()

    passed = (
        rc_admit == 0
        and bool(admit_doc.get("passed"))
        and admit_doc.get("model_name") == pann.model_name
        and rc_pred == 0
        and pred_doc.get("path") == "snap_newton"
        and isinstance(pred_doc.get("trust_receipt"), dict)
        and "discover-material-to-verified-twin" in prompt_names
        and "validate.discover_neural_femu"
        in twin_prompt["messages"][0]["content"]["text"]
        and wb_res.converged
        and wb_res2.converged
        and wb_res2.snap_stats is not None
        and wb_summary["active_material"] is not None
        and wb_summary["active_material"]["model_name"] == pann.model_name
        and bool(wb_summary["has_snap_warm_cache"])
    )
    return InteropGateCheck(
        gate_id="G-INTEROP-4",
        passed=passed,
        summary="CLI materials/predict --snap, MCP discover-material-to-verified-twin prompt, and 3D Workbench parity.",
        metrics={
            "cli_admit_rc": rc_admit,
            "cli_admit_passed": admit_doc.get("passed"),
            "cli_predict_rc": rc_pred,
            "cli_predict_path": pred_doc.get("path"),
            "mcp_has_twin_prompt": "discover-material-to-verified-twin" in prompt_names,
            "workbench_second_solve_used_snap": wb_res2.snap_stats is not None,
            "workbench_active_model": (
                None
                if wb_summary["active_material"] is None
                else wb_summary["active_material"]["model_name"]
            ),
        },
    )


def _gate_interop_5_forward_compat_and_epistemic() -> InteropGateCheck:
    """G-INTEROP-5: STATEFUL_NEURAL MaterialArtifact forward-compatibility & tamper rejection."""
    from piginot.materials import (
        MATERIAL_ARTIFACT_SCHEMA,
        MaterialArtifactKind,
        MaterialArtifactRef,
    )

    stateful_ref = MaterialArtifactRef(
        kind=MaterialArtifactKind.STATEFUL_NEURAL,
        model_name="stateful-nanocomposite-cmame2024-v1",
        material_name="short-fiber-epoxy-nanocomposite",
        weights_relpath="materials/nanocomposite.safetensors",
        weights_sha256="0" * 64,
        metadata={
            "constitutive_protocol": "piginot.stateful.ConstitutiveModel",
            "conditioning_channels": ["temperature_k", "moisture_wt_pct", "fiber_vf"],
        },
    )
    manifest_doc = stateful_ref.to_manifest_document()
    roundtrip = MaterialArtifactRef.from_document(manifest_doc)

    tampered = dict(manifest_doc)
    tampered["material_name"] = "tampered-name"
    tamper_rejected = False
    try:
        MaterialArtifactRef.from_document(tampered)
    except ValueError:
        tamper_rejected = True

    passed = (
        roundtrip.schema == MATERIAL_ARTIFACT_SCHEMA
        and roundtrip.kind is MaterialArtifactKind.STATEFUL_NEURAL
        and roundtrip.manifest_sha256 == stateful_ref.manifest_sha256
        and tamper_rejected
    )
    return InteropGateCheck(
        gate_id="G-INTEROP-5",
        passed=passed,
        summary="STATEFUL_NEURAL MaterialArtifactRef contract round-trip & SHA-256 tamper rejection.",
        metrics={
            "schema": roundtrip.schema,
            "kind": roundtrip.kind.value,
            "manifest_sha256": roundtrip.manifest_sha256,
            "tamper_rejected": tamper_rejected,
        },
    )


def evaluate_interoperability_gate(
    workdir: Path | str | None = None,
) -> InteroperabilityGateReport:
    """Run all five fail-closed architectural interoperability gates ``G-INTEROP-1..5``."""
    if workdir is None:
        with tempfile.TemporaryDirectory(prefix="formamech-interop-gate-") as td:
            return evaluate_interoperability_gate(Path(td))
    root = Path(workdir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    checks = (
        _gate_interop_1_cross_process_material_bundles(root / "g1"),
        _gate_interop_2_unified_snap_auto(root / "g2"),
        _gate_interop_3_zero_glue_harness_loop(root / "g3"),
        _gate_interop_4_cli_mcp_workbench_parity(root / "g4"),
        _gate_interop_5_forward_compat_and_epistemic(),
    )
    return InteroperabilityGateReport(
        checks=checks,
        passed=all(c.passed for c in checks),
    )


__all__ = (
    "INTEROP_GATE_SCHEMA",
    "InteropGateCheck",
    "InteroperabilityGateReport",
    "evaluate_interoperability_gate",
)
