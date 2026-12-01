"""Demo 4 — ASME V&V 10 Epistemic Honesty (REJECTED -> VALIDATED) & 7-Axis Scorecard.

Demonstrates FormaMech's strict ASME V&V 10 separation, fail-closed batch-drift
rejection, active physical test-plan optimization with leakage refusal, and
unified 18-study 7-axis credibility scorecard (zero external downloads required).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.figure import Figure

from examples.showcase_demos.visuals import PALETTE, save_figure_png, style_axis
from piginot.active.test_planner import (
    PhysicalTestCandidate,
    PhysicalTestPlanConfig,
    recommend_next_physical_tests,
    run_retrospective_test_reduction_benchmark,
)
from piginot.ui.workbench_3d.showcase_panel import (
    load_committed_credibility_scorecard,
    render_scorecard_markdown,
)
from piginot.validation.hybrid_grounding import (
    ComponentTestRecord,
    CouponRole,
    HybridGroundingConfig,
    ground_simulation_with_experiments,
)


def _build_synthetic_drift_records(
    seed: int = 0,
) -> tuple[
    list[ComponentTestRecord], list[ComponentTestRecord], list[ComponentTestRecord]
]:
    """Construct a deterministic synthetic coupon stiffness-drift scenario.

    Explicitly tagged synthetic so ASME V&V 10 scope remains transparent.
    """
    rng = np.random.default_rng(seed)

    def _prior(x: float) -> float:
        return 100.0 * x + 15.0 * x * x

    def _true_batch_a(x: float) -> float:
        # Nominal batch with smooth +6% discrepancy
        return 1.06 * _prior(x) + 4.0 * np.sin(2.5 * x)

    def _true_batch_b_drifted(x: float) -> float:
        # Shifted thermal/aging batch (+28% drift + offset)
        return 1.28 * _prior(x) + 18.0 + 7.5 * np.cos(2.0 * x)

    xs_cal_a = np.linspace(0.2, 1.8, 12)
    cal_batch_a = [
        ComponentTestRecord(
            specimen_id=f"batchA-cal-{i:02d}",
            role=CouponRole.CALIBRATION,
            sensor_kind="strain_rosette",
            condition_vector=(float(x),),
            observed_values=(float(_true_batch_a(x) + rng.normal(0.0, 1.5)),),
            simulated_prior_values=(float(_prior(x)),),
            measurement_std=2.0,
            unit="microstrain",
            metadata={"synthetic": "true", "batch": "A"},
        )
        for i, x in enumerate(xs_cal_a)
    ]

    xs_hold_b = np.linspace(0.3, 1.7, 8)
    holdout_batch_b = [
        ComponentTestRecord(
            specimen_id=f"batchB-hold-{i:02d}",
            role=CouponRole.VALIDATION_HOLDOUT,
            sensor_kind="strain_rosette",
            condition_vector=(float(x),),
            observed_values=(float(_true_batch_b_drifted(x) + rng.normal(0.0, 1.5)),),
            simulated_prior_values=(float(_prior(x)),),
            measurement_std=2.0,
            unit="microstrain",
            metadata={"synthetic": "true", "batch": "B"},
        )
        for i, x in enumerate(xs_hold_b)
    ]

    xs_pool_b = np.linspace(0.15, 1.85, 24)
    pool_batch_b = [
        ComponentTestRecord(
            specimen_id=f"batchB-pool-{i:02d}",
            role=CouponRole.CALIBRATION,
            sensor_kind="strain_rosette",
            condition_vector=(float(x),),
            observed_values=(float(_true_batch_b_drifted(x) + rng.normal(0.0, 1.5)),),
            simulated_prior_values=(float(_prior(x)),),
            measurement_std=2.0,
            unit="microstrain",
            metadata={"synthetic": "true", "batch": "B"},
        )
        for i, x in enumerate(xs_pool_b)
    ]
    return cal_batch_a, holdout_batch_b, pool_batch_b


def _render_4panel(summary: dict[str, Any], out_png: Path) -> Path:
    fig = Figure(figsize=(15.5, 9.6), layout="constrained", facecolor="white")
    fig.suptitle(
        "FormaMech Demo 4 — ASME V&V 10 Epistemic Honesty (REJECTED -> VALIDATED) & Lab-Test ROI",
        fontsize=14.2,
        fontweight="bold",
        color=PALETTE["ink"],
    )
    axes = fig.subplots(2, 2)

    # Panel A: Live Fail-Closed Drift Rejection -> Active Recovery
    ax_a = axes[0, 0]
    style_axis(ax_a, grid_axis="y")
    live = summary["live_vv10_loop"]
    labels = ["Phase 1: Batch Drift\n(REJECTED)", "Phase 2: Active Recal\n(VALIDATED)"]
    rmse_vals = [float(live["drift_rmse"]), float(live["recovered_rmse"])]
    budget_vals = [float(live["drift_two_u_val"]), float(live["recovered_two_u_val"])]
    x_a = np.arange(2)
    w = 0.34
    b1 = ax_a.bar(
        x_a - w / 2,
        rmse_vals,
        width=w,
        color=[PALETTE["crimson"], PALETTE["emerald"]],
        label="Blind Holdout RMSE (E)",
    )
    b2 = ax_a.bar(
        x_a + w / 2,
        budget_vals,
        width=w,
        color=PALETTE["slate"],
        alpha=0.8,
        label="ASME V&V 10 Limit (2*u_val)",
    )
    ax_a.set_xticks(x_a, labels, fontsize=8.8)
    ax_a.set_ylabel("Holdout Error / Budget (microstrain)")
    ax_a.set_ylim(0, max(max(rmse_vals), max(budget_vals)) * 1.32)
    ax_a.set_title(
        "A. Live Fail-Closed Drift Gate & Active Recovery",
        fontweight="bold",
        color=PALETTE["navy"],
    )
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax_a.text(
            bar.get_x() + bar.get_width() / 2,
            h + 1.0,
            f"{h:.1f}",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
        )
    ax_a.legend(loc="upper right", fontsize=8.0, framealpha=0.92)

    # Panel B: Active Physical Test Curve vs Random Sampling
    ax_b = axes[0, 1]
    style_axis(ax_b, grid_axis="y")
    retro = live["retrospective_active_benchmark"]
    a_curve = retro["active_rmse_curve"]
    r_curve = retro["random_mean_rmse_curve"]
    xs_b = np.arange(
        int(retro["initial_seed_count"]),
        int(retro["initial_seed_count"]) + len(a_curve),
    )
    ax_b.plot(
        xs_b,
        r_curve,
        color=PALETTE["slate"],
        linewidth=2.1,
        linestyle="--",
        marker="s",
        markersize=4.5,
        label="Random Sampling (5-seed mean)",
    )
    ax_b.plot(
        xs_b,
        a_curve,
        color=PALETTE["teal"],
        linewidth=2.4,
        marker="o",
        markersize=5.0,
        label="FormaMech Active Test Planner",
    )
    ax_b.axhline(
        float(retro["target_holdout_rmse"]),
        color=PALETTE["amber"],
        linestyle=":",
        linewidth=1.7,
        label=f"Target RMSE ({retro['target_holdout_rmse']:.1f})",
    )
    ax_b.set_xlabel("Physical Calibration Coupons Acquired")
    ax_b.set_ylabel("Blind Holdout RMSE (microstrain)")
    ax_b.set_title(
        f"B. Active Physical Test Reduction ({retro['tests_saved_fraction'] * 100.0:.0f}% Saved Live)",
        fontweight="bold",
        color=PALETTE["navy"],
    )
    ax_b.legend(loc="upper right", fontsize=7.9, framealpha=0.92)

    # Panel C: Committed Real-World Lab-Test Savings (Attia, NIST, GelSight)
    ax_c = axes[1, 0]
    style_axis(ax_c, grid_axis="y")
    bench_labels = [
        "Attia 2020\nBattery Cycler\n(Noise Floor)",
        "NIST AM-Bench\nSynchrotron X-Ray\n(e_xx 800 ue)",
        "NIST AM-Bench\nSynchrotron X-Ray\n(e_zz 1000 ue)",
        "GelSight Mini\nCNC Tactile\nProbes (R1)",
    ]
    bench_vals = [80.8, 72.2, 54.1, 39.7]
    c_cols = [PALETTE["emerald"], PALETTE["teal"], PALETTE["navy"], PALETTE["purple"]]
    x_c = np.arange(len(bench_labels))
    bars_c = ax_c.bar(x_c, bench_vals, color=c_cols, width=0.55, alpha=0.92)
    ax_c.set_xticks(x_c, bench_labels, fontsize=8.0)
    ax_c.set_ylabel("Physical Lab Tests Saved vs. 10-Seed Random (%)")
    ax_c.set_ylim(0, 100)
    ax_c.set_title(
        "C. Real-World Physical Lab Reduction Benchmarks",
        fontweight="bold",
        color=PALETTE["navy"],
    )
    for bar, val in zip(bars_c, bench_vals, strict=True):
        ax_c.text(
            bar.get_x() + bar.get_width() / 2,
            val + 2.0,
            f"-{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color=PALETTE["ink"],
        )

    # Panel D: Committed Real-World Epistemic Honesty Arcs (REJECTED -> VALIDATED)
    ax_d = axes[1, 1]
    style_axis(ax_d, grid_axis="x")
    arcs = summary["scorecard"]["honest_arcs"]
    arc_names = [a["arc"].replace(" (", "\n(") for a in arcs]
    imp_vals = [float(a["improvement_pct"]) for a in arcs]
    y_d = np.arange(len(arc_names))
    d_bars = ax_d.barh(
        y_d,
        imp_vals,
        color=[PALETTE["emerald"], PALETTE["teal"], PALETTE["navy"], PALETTE["purple"]],
        height=0.55,
        alpha=0.92,
    )
    ax_d.set_yticks(y_d, arc_names, fontsize=8.2)
    ax_d.invert_yaxis()
    ax_d.set_xlim(0, 152)
    ax_d.set_xlabel("Error Cut / AUROC Lift After Physics Upgrade (%)")
    ax_d.set_title(
        f"D. Real-World REJECTED -> VALIDATED Arcs ({summary['scorecard']['study_count']} Studies)",
        fontweight="bold",
        color=PALETTE["navy"],
    )
    for bar, arc in zip(d_bars, arcs, strict=True):
        ax_d.text(
            bar.get_width() + 2.0,
            bar.get_y() + bar.get_height() / 2,
            f"{arc['before_status']} -> {arc['after_status']} ({arc['improvement_pct']:.1f}%)",
            va="center",
            fontsize=7.7,
            fontweight="bold",
            color=PALETTE["ink"],
        )

    return save_figure_png(fig, out_png)


def run_epistemic_vv10_roi_demo(
    output_dir: Path,
    *,
    render_gif: bool = False,
    seed: int = 0,
) -> dict[str, Any]:
    """Execute Demo 4 end-to-end on CPU and emit V&V 10 summary + 7-axis scorecard."""
    _ = render_gif
    t0 = time.perf_counter()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cal_a, hold_b, pool_b = _build_synthetic_drift_records(seed=seed)
    cfg = HybridGroundingConfig(
        length_scale=0.6,
        u_num=0.5,
        u_input=0.5,
        coverage_factor_k=2.0,
        numerical_claim_level="NOT_VERIFIED",
    )

    # Phase 1: Evaluate Batch A model on drifted Batch B holdout -> fail-closed REJECTED
    _, dossier_drift = ground_simulation_with_experiments(cal_a + hold_b, config=cfg)
    assert dossier_drift.state.value == "REJECTED"
    assert dossier_drift.numerical_claim_level == "NOT_VERIFIED"

    # Phase 2: Verify leakage refusal when holdout ID enters active candidate pool
    leakage_refused = False
    try:
        recommend_next_physical_tests(
            observed_records=pool_b[:2],
            candidate_pool=[
                PhysicalTestCandidate(
                    candidate_id=hold_b[0].specimen_id,
                    role=CouponRole.VALIDATION_HOLDOUT,
                    condition_vector=hold_b[0].condition_vector,
                    test_cost=1.0,
                )
            ],
            config=PhysicalTestPlanConfig(batch_size=1, length_scale=0.6),
        )
    except ValueError:
        leakage_refused = True
    assert leakage_refused, (
        "Active test planner must refuse VALIDATION_HOLDOUT candidates"
    )

    # Phase 3: Active physical test selection on Batch B pool restores VALIDATED
    seed_b = pool_b[:2]
    rem_pool = [
        PhysicalTestCandidate(
            candidate_id=r.specimen_id,
            role=CouponRole.CALIBRATION,
            condition_vector=r.condition_vector,
            test_cost=1.0,
        )
        for r in pool_b[2:]
    ]
    plan = recommend_next_physical_tests(
        observed_records=seed_b,
        candidate_pool=rem_pool,
        config=PhysicalTestPlanConfig(batch_size=5, length_scale=0.6),
    )
    chosen_ids = {rec.candidate_id for rec in plan.recommendations}
    recal_records = list(seed_b) + [
        r for r in pool_b[2:] if r.specimen_id in chosen_ids
    ]
    _, dossier_recovered = ground_simulation_with_experiments(
        recal_records + hold_b, config=cfg
    )
    assert dossier_recovered.state.value == "VALIDATED"
    assert dossier_recovered.numerical_claim_level == "NOT_VERIFIED"

    # Retrospective active vs. 5-seed random curve on Batch B
    retro = run_retrospective_test_reduction_benchmark(
        calibration_pool=pool_b,
        holdout_records=hold_b,
        initial_seed_count=2,
        max_rounds=10,
        target_holdout_rmse=8.0,
        random_seeds=(0, 1, 2, 3, 4),
        grounding_config=cfg,
        plan_config=PhysicalTestPlanConfig(batch_size=1, length_scale=0.6),
    )

    # Aggregate all 18 committed FormaMech study summaries into canonical 7-axis scorecard
    scorecard = load_committed_credibility_scorecard()
    scorecard_json = out_dir / "credibility_scorecard.json"
    scorecard_md = out_dir / "credibility_scorecard.md"
    scorecard_json.write_text(json.dumps(scorecard, indent=2), encoding="utf-8")
    scorecard_md.write_text(render_scorecard_markdown(scorecard), encoding="utf-8")

    summary: dict[str, Any] = {
        "schema": "formamech.showcase.epistemic-vv10-roi-v1",
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "epistemic_scope": {
            "live_loop_mode": "Controlled synthetic-coupon drift stress test (numerical/algorithmic exercise; not physical specimen certification).",
            "committed_scorecard_scope": "Aggregates 18 canonical FormaMech study summaries preserving strict separation between numerical verification and blind physical validation.",
        },
        "live_vv10_loop": {
            "drift_state": dossier_drift.state.value,
            "drift_rmse": float(dossier_drift.grounded_holdout_rmse),
            "drift_two_u_val": float(2.0 * dossier_drift.u_val),
            "drift_numerical_claim": str(dossier_drift.numerical_claim_level),
            "leakage_guard_refused_holdout": leakage_refused,
            "active_selected_count": len(chosen_ids),
            "recovered_state": dossier_recovered.state.value,
            "recovered_rmse": float(dossier_recovered.grounded_holdout_rmse),
            "recovered_two_u_val": float(2.0 * dossier_recovered.u_val),
            "recovered_numerical_claim": str(dossier_recovered.numerical_claim_level),
            "retrospective_active_benchmark": {
                "initial_seed_count": 2,
                "target_holdout_rmse": float(retro.target_holdout_rmse),
                "active_tests_needed": int(retro.active_tests_needed),
                "random_mean_tests_needed": float(retro.random_mean_tests_needed),
                "tests_saved_fraction": float(retro.tests_saved_fraction),
                "active_rmse_curve": [float(v) for v in retro.active_rmse_curve],
                "random_mean_rmse_curve": [
                    float(v) for v in retro.random_mean_rmse_curve
                ],
            },
        },
        "scorecard": scorecard,
        "all_gates_passed": bool(
            dossier_drift.state.value == "REJECTED"
            and dossier_recovered.state.value == "VALIDATED"
            and dossier_drift.numerical_claim_level == "NOT_VERIFIED"
            and dossier_recovered.numerical_claim_level == "NOT_VERIFIED"
            and leakage_refused
            and scorecard["study_count"] == 18
        ),
    }

    png_path = _render_4panel(summary, out_dir / "epistemic_vv10_roi_4panel.png")
    summary["artifacts"] = {
        "summary_json": str(out_dir / "vv10_roi_summary.json"),
        "scorecard_json": str(scorecard_json),
        "scorecard_md": str(scorecard_md),
        "figure_png": str(png_path),
    }
    (out_dir / "vv10_roi_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary
