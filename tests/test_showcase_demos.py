"""Verification tests for the FormaMech Showcase Demo Suite & UI Credibility Explorer."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from examples.showcase_demos import (
    d3_renderer_available,
    extract_boundary_surface_mesh,
    run_agent_to_certified_step_demo,
    run_epistemic_vv10_roi_demo,
    run_fail_closed_funnel_demo,
    run_zero_approx_snap_demo,
    sim3d_webgl_available,
)
from examples.showcase_demos.__main__ import main as showcase_cli_main
from piginot.geometry.mesh3d import make_brick_tet4_mesh
from piginot.ui.app import WORKFLOW_MODES
from piginot.ui.workbench_3d import (
    SCORECARD_SCHEMA,
    compute_roi_projection,
    load_committed_credibility_scorecard,
    render_scorecard_markdown,
)


def test_demo1_fail_closed_funnel_passes(tmp_path: Path) -> None:
    res = run_fail_closed_funnel_demo(tmp_path / "d1", render_gif=False)
    assert res["all_gates_passed"] is True
    assert res["ood_gate"]["bundle_2d_id_verdict"] == "IN_DOMAIN"
    assert res["ood_gate"]["bundle_2d_ood_verdict"] == "REFUSED"
    assert res["ood_gate"]["foundation_3d_id_accepted"] is True
    assert res["ood_gate"]["foundation_3d_ood_accepted"] is False
    assert res["locking_guard"]["tet4_refused"] is True
    assert res["locking_guard"]["tet10_admitted"] is True
    assert res["spectral_repair"]["raw_folded_converged"] is False
    assert res["spectral_repair"]["repair_succeeded"] is True
    assert res["spectral_repair"]["repaired_min_det_f"] > 0.0
    assert res["receipt"]["clean_verified"] is True
    assert res["receipt"]["tampered_verified"] is False
    assert Path(res["artifacts"]["figure_png"]).is_file()
    assert Path(res["artifacts"]["trust_receipt_json"]).is_file()


def test_demo2_agent_to_certified_step_passes(tmp_path: Path) -> None:
    # The memory limit counts the whole process, which in a full run still holds what
    # thousands of earlier tests left. It has its own tests: test_call_memory_limit.py.
    res = run_agent_to_certified_step_demo(
        tmp_path / "d2", render_gif=False, max_call_rss_mb=8192
    )
    assert res["all_gates_passed"] is True
    assert res["guards"]["path_escape_refused"] is True
    assert res["guards"]["premature_export_refused"] is True
    assert res["brep_step"]["watertight"] is True
    assert res["brep_step"]["open_boundary_edge_count"] == 0
    assert res["brep_step"]["nonmanifold_edge_count"] == 0
    assert res["ledger"]["valid"] is True
    assert res["ledger"]["entry_count"] >= 5
    for key in (
        "step_file",
        "vtu_file",
        "glb_file",
        "ledger_jsonl",
        "transcript_md",
        "figure_png",
    ):
        assert Path(res["artifacts"][key]).is_file(), f"Missing artifact {key}"


def test_demo3_zero_approx_snap_fem_passes(tmp_path: Path) -> None:
    res = run_zero_approx_snap_demo(tmp_path / "d3", render_gif=False)
    assert res["all_gates_passed"] is True
    assert res["solver_3d"]["snap_good_converged"] is True
    assert res["solver_3d"]["snap_adv_converged"] is True
    assert res["solver_3d"]["snap_adv_neural_rejected"] >= 1
    assert res["parity_audit"]["snap_good_vs_cold_rel_u"] < 1.0e-7
    assert res["parity_audit"]["snap_adv_vs_cold_rel_u"] < 1.0e-7
    assert res["parity_audit"]["dual_backend_rel_u"] < 5.0e-3
    assert res["parity_audit"]["snap_max_dirichlet_dev"] <= 1.0e-12
    assert res["serving_2d_snap"]["serving_path"] == "snap_newton"
    assert Path(res["artifacts"]["figure_png"]).is_file()
    assert Path(res["artifacts"]["receipt_json"]).is_file()


def test_demo4_epistemic_vv10_roi_and_scorecard_passes(tmp_path: Path) -> None:
    res = run_epistemic_vv10_roi_demo(tmp_path / "d4")
    assert res["all_gates_passed"] is True
    live = res["live_vv10_loop"]
    assert live["drift_state"] == "REJECTED"
    assert live["recovered_state"] == "VALIDATED"
    assert live["leakage_guard_refused_holdout"] is True
    assert live["drift_numerical_claim"] == "NOT_VERIFIED"
    assert live["recovered_numerical_claim"] == "NOT_VERIFIED"
    assert res["scorecard"]["study_count"] == 18
    assert Path(res["artifacts"]["scorecard_md"]).is_file()
    assert Path(res["artifacts"]["figure_png"]).is_file()


def test_demo5_showcase_panel_helpers_and_ui_mode() -> None:
    assert "Showcase & Credibility Explorer" in WORKFLOW_MODES

    sc1 = load_committed_credibility_scorecard()
    sc2 = load_committed_credibility_scorecard()
    assert sc1["schema"] == SCORECARD_SCHEMA
    assert sc1["study_count"] == 18
    assert sc1["scorecard_sha256"] == sc2["scorecard_sha256"]

    md = render_scorecard_markdown(sc1)
    assert "FormaMech 7-Axis Credibility Scorecard" in md
    assert "REJECTED -> VALIDATED" in md

    proj_lo = compute_roi_projection(
        fem_seconds=10.0,
        inference_seconds=0.01,
        training_wall_seconds=200.0,
        calibration_cases=20,
        planned_queries=10,
        physical_test_cost=500.0,
        planned_physical_tests=100,
        active_reduction_fraction=0.5,
    )
    assert proj_lo["surrogate_pays_off"] is False
    assert proj_lo["projected_tests_saved"] == 50
    assert proj_lo["projected_lab_budget_saved"] == pytest.approx(25_000.0)

    proj_hi = compute_roi_projection(
        fem_seconds=10.0,
        inference_seconds=0.01,
        training_wall_seconds=200.0,
        calibration_cases=20,
        planned_queries=200,
        physical_test_cost=500.0,
        planned_physical_tests=100,
        active_reduction_fraction=0.5,
    )
    assert proj_hi["surrogate_pays_off"] is True
    assert proj_hi["break_even_queries"] == pytest.approx(40.04, rel=1.0e-2)

    with pytest.raises(ValueError):
        compute_roi_projection(
            fem_seconds=0.0,
            inference_seconds=0.01,
            training_wall_seconds=10.0,
            calibration_cases=4,
            planned_queries=20,
            physical_test_cost=100.0,
            planned_physical_tests=10,
            active_reduction_fraction=0.5,
        )


def test_showcase_cli_single_demo_vv10_roi(tmp_path: Path) -> None:
    rc = showcase_cli_main(
        [
            "--demo",
            "vv10-roi",
            "--renderer",
            "matplotlib",
            "--no-gif",
            "--output",
            str(tmp_path),
        ]
    )
    assert rc == 0
    manifest = json.loads(
        (tmp_path / "showcase_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["renderer"] == "matplotlib"
    assert manifest["all_gates_passed"] is True
    assert manifest["demos"]["vv10-roi"]["all_gates_passed"] is True


def test_showcase_cli_d3_renderer_when_available(tmp_path: Path) -> None:
    if not d3_renderer_available():
        pytest.skip("Node.js + Playwright + D3.js renderer not installed locally")
    rc = showcase_cli_main(
        [
            "--demo",
            "vv10-roi",
            "--renderer",
            "d3",
            "--output",
            str(tmp_path),
        ]
    )
    assert rc == 0
    manifest = json.loads(
        (tmp_path / "showcase_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["renderer"] == "d3-svg-playwright"
    assert manifest["all_gates_passed"] is True
    arts = manifest["demos"]["vv10-roi"]["artifacts"]
    fig_path = Path(arts["figure_png"])
    gif_path = Path(arts["animation_gif"])
    assert fig_path.is_file()
    assert gif_path.is_file()
    with Image.open(fig_path) as im:
        assert im.size == (3120, 1840)
    with Image.open(gif_path) as gif:
        assert getattr(gif, "is_animated", False) is True
        assert getattr(gif, "n_frames", 1) >= 10


def test_sim3d_surface_extraction_and_curated_gifs() -> None:
    mesh = make_brick_tet4_mesh(lx=10.0, ly=6.0, lz=4.0, nx=2, ny=2, nz=2)
    surf = extract_boundary_surface_mesh(mesh, feature_angle_deg=25.0)
    assert surf["nodes"].shape[1] == 3
    assert surf["triangles"].shape[0] > 0
    assert len(surf["feature_edges"]) >= 12
    assert isinstance(sim3d_webgl_available(), bool)

    assets_dir = Path("docs/assets/showcase_demos")
    for gif_name in (
        "sim3d_neural_operator_live.gif",
        "sim3d_lbracket_bending.gif",
        "sim3d_topology_carving.gif",
        "sim3d_thermo_warp.gif",
        "sim3d_modal_lug.gif",
    ):
        gpath = assets_dir / gif_name
        assert gpath.is_file(), f"Missing curated 3D simulation GIF: {gpath}"
        with Image.open(gpath) as im:
            assert im.size == (800, 450)
            assert getattr(im, "is_animated", False) is True
            assert getattr(im, "n_frames", 1) >= 24
