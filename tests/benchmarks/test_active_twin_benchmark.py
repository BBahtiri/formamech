from __future__ import annotations

import copy
import os
import re
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from piginot.benchmarks.active_twin_benchmark import (
    ACTIVE_TWIN_BENCHMARK_SCHEMA,
    ActiveTwinMoment,
    evaluate_active_twin_policies,
    run_builtin_active_twin_benchmark,
    verify_active_twin_benchmark_report,
)
from piginot.geometry.mesh3d import make_brick_tet4_mesh
from piginot.identify.contracts import (
    ObservationError,
    SensorObservation,
    SensorReading,
)
from piginot.identify.experiment_planner import (
    ExperimentPolicy,
    TwinDecisionRequirement,
)
from piginot.identify.response import LinearPartModel, build_sensor_operator
from piginot.identify.sensor_twin import Hypothesis, TwinSettings, simulate_readings

_HEX64_RE = re.compile(r"^[0-9a-f]{64}\Z")
_EXPECTED_POLICIES = (
    "decision_voi",
    "information_gain_matched",
    "always_fourth_channel",
    "never_ask",
)


def test_builtin_active_twin_benchmark_runs_fast_and_enforces_equal_cost() -> None:
    t0 = time.perf_counter()
    report = run_builtin_active_twin_benchmark(moments=12, seed=0)
    elapsed = time.perf_counter() - t0

    assert elapsed < 5.0, f"builtin benchmark took {elapsed:.2f}s (must be < 5s)"
    assert report.schema == ACTIVE_TWIN_BENCHMARK_SCHEMA
    assert report.moments == 12
    assert report.retrospective is False
    assert _HEX64_RE.match(report.policy_sha256)
    assert report.claim["numerical_only"] is True
    assert report.claim["experimental_validation_tier"] == "UNVALIDATED"
    assert isinstance(report.claim["scope"], str) and report.claim["scope"].strip()

    doc = report.document()
    ok, errors = verify_active_twin_benchmark_report(doc)
    assert ok, f"report failed verification: {errors}"

    by_name = {p.policy_name: p for p in report.policies}
    assert tuple(by_name.keys()) == _EXPECTED_POLICIES

    for metrics in report.policies:
        assert metrics.moments == 12
        assert sum(metrics.action_counts.values()) == 12

    voi = by_name["decision_voi"]
    ig = by_name["information_gain_matched"]
    always4 = by_name["always_fourth_channel"]
    never = by_name["never_ask"]

    assert voi.total_measurement_cost > 0.0
    assert ig.total_measurement_cost <= voi.total_measurement_cost + 1.0e-12
    assert voi.total_measurement_cost < always4.total_measurement_cost
    assert voi.action_counts.get("no_further_evidence", 0) > 0
    assert voi.mean_bayes_risk < never.mean_bayes_risk
    assert voi.mean_bayes_risk <= ig.mean_bayes_risk + 1.0e-9
    assert (voi.wrong_decisions + voi.unresolved) < (
        never.wrong_decisions + never.unresolved
    )
    ambiguous = [
        s
        for s in report.moment_summaries
        if str(s["moment_id"]).startswith("ambiguous")
    ]
    assert {bool(s["true_pass"]) for s in ambiguous} == {True, False}
    assert {int(s["true_support_index"]) for s in ambiguous} == {0, 1}
    assert all(s["initial_decision"] != "REFUSED" for s in report.moment_summaries)

    # Mutating report.document() must not corrupt internal report state.
    mutated = report.document()
    mutated["claim"]["experimental_validation_tier"] = "VALIDATED"
    mutated["moment_summaries"][0]["actions"]["decision_voi"]["action_id"] = "hacked"
    assert report.claim["experimental_validation_tier"] == "UNVALIDATED"
    assert (
        report.moment_summaries[0]["actions"]["decision_voi"]["action_id"] != "hacked"
    )


def test_equal_cost_matching_with_unequal_action_costs() -> None:
    report = run_builtin_active_twin_benchmark(
        moments=12,
        fourth_channel_cost=0.6,
        support_inspection_cost=1.5,
        seed=0,
    )
    ok, errors = verify_active_twin_benchmark_report(report.document())
    assert ok, f"report failed verification: {errors}"

    by_name = {p.policy_name: p for p in report.policies}
    voi = by_name["decision_voi"]
    ig = by_name["information_gain_matched"]

    assert ig.total_measurement_cost <= voi.total_measurement_cost + 1.0e-12
    for metrics in report.policies:
        assert sum(metrics.action_counts.values()) == 12

    assert len(report.moment_summaries) == 12
    for summary in report.moment_summaries:
        actions = summary["actions"]
        assert set(actions.keys()) == set(_EXPECTED_POLICIES)
        for policy_name in _EXPECTED_POLICIES:
            assert actions[policy_name]["action_id"] in {
                "fourth_channel",
                "support_inspection",
                "no_further_evidence",
            }


def test_planning_does_not_leak_fourth_channel_value() -> None:
    mesh = make_brick_tet4_mesh(120.0, 12.0, 12.0, nx=8, ny=2, nz=2)
    m0 = LinearPartModel(mesh, 210_000.0, 0.3, ("x_min",))
    m1 = LinearPartModel(mesh, 210_000.0, 0.3, ("x_min", "x_max:z"))
    models = (m0, m1)
    hyps = (
        Hypothesis("H0", 0, m0.clamped_faces, ("z_max",), "pressure"),
        Hypothesis("H1", 1, m1.clamped_faces, ("z_max",), "pressure"),
    )
    sensors = [
        SensorReading(
            sensor_id=f"CH{idx + 1}",
            kind="strain",
            position_mm=(x, 6.0, 0.0),
            direction=(1.0, 0.0, 0.0),
            value=0.0,
            sigma=8.0e-5,
            gage_length_mm=6.0,
        )
        for idx, x in enumerate((18.0, 42.0, 68.0, 102.0))
    ]
    op4 = build_sensor_operator(mesh, sensors)
    y = simulate_readings(m1, op4, hyps[1].columns, [1.0])
    init_readings = tuple(replace(sensors[i], value=float(y[i])) for i in range(3))
    ch4_true = replace(sensors[3], value=float(y[3]))
    ch4_perturbed = replace(sensors[3], value=float(y[3] + 5.0e-2))

    obs_init = SensorObservation(readings=init_readings)
    req = TwinDecisionRequirement(
        allowable_von_mises_mpa=275.0, safety_factor_target=1.5
    )
    pol = ExperimentPolicy(
        mode="decision_voi",
        false_pass_cost=15.0,
        false_fail_cost=5.0,
        unresolved_cost=2.0,
        mc_outer_samples=32,
        stress_draws_per_hypothesis=64,
        seed=0,
    )
    settings = TwinSettings(
        noise_sigma_strain=8.0e-5,
        model_error_fraction=0.02,
        draws=64,
        seed=0,
    )
    r1 = evaluate_active_twin_policies(
        models,
        hyps,
        (ActiveTwinMoment("m0", obs_init, ch4_true, 1, 100.0),),
        requirement=req,
        policy=pol,
        settings=settings,
    )
    r2 = evaluate_active_twin_policies(
        models,
        hyps,
        (ActiveTwinMoment("m0", obs_init, ch4_perturbed, 1, 100.0),),
        requirement=req,
        policy=pol,
        settings=settings,
    )
    s1 = r1.moment_summaries[0]
    s2 = r2.moment_summaries[0]
    assert s1["initial_decision"] == s2["initial_decision"]
    assert s1["initial_pass_probability"] == s2["initial_pass_probability"]
    assert (
        s1["actions"]["decision_voi"]["action_id"]
        == (s2["actions"]["decision_voi"]["action_id"])
    )
    assert s1["info_gain_per_cost"] == s2["info_gain_per_cost"]


def test_evaluate_rejects_invalid_inputs() -> None:
    mesh = make_brick_tet4_mesh(120.0, 12.0, 12.0, nx=4, ny=2, nz=2)
    m0 = LinearPartModel(mesh, 210_000.0, 0.3, ("x_min",))
    hyps = (Hypothesis("H0", 0, m0.clamped_faces, ("z_max",), "pressure"),)
    req = TwinDecisionRequirement(
        allowable_von_mises_mpa=275.0, safety_factor_target=1.5
    )
    pol_voi = ExperimentPolicy(mode="decision_voi")
    pol_ig = ExperimentPolicy(mode="information_gain")
    readings = tuple(
        SensorReading(
            f"CH{i + 1}", "strain", (x, 6.0, 0.0), (1.0, 0.0, 0.0), 1.0e-5, 1.0e-5
        )
        for i, x in enumerate((20.0, 50.0, 80.0))
    )
    ch4 = SensorReading(
        "CH4", "strain", (100.0, 6.0, 0.0), (1.0, 0.0, 0.0), 1.0e-5, 1.0e-5
    )
    moment = ActiveTwinMoment("m0", SensorObservation(readings=readings), ch4, 0, 100.0)

    with pytest.raises(ObservationError):
        evaluate_active_twin_policies((m0,), hyps, (), requirement=req, policy=pol_voi)
    with pytest.raises(ObservationError):
        evaluate_active_twin_policies(
            (m0,), hyps, (moment, moment), requirement=req, policy=pol_voi
        )
    with pytest.raises(ObservationError):
        evaluate_active_twin_policies(
            (m0,),
            hyps,
            (moment,),
            requirement=req,
            policy=pol_voi,
            fourth_channel_cost=0.0,
        )
    with pytest.raises(ObservationError):
        evaluate_active_twin_policies(
            (m0,),
            hyps,
            (moment,),
            requirement=req,
            policy=pol_voi,
            support_inspection_cost=-1.0,
        )
    with pytest.raises(ObservationError):
        evaluate_active_twin_policies(
            (m0,), hyps, (moment,), requirement=req, policy=pol_ig
        )

    # Missing true_max_displacement_mm must fail closed when a displacement limit is set.
    disp_req = TwinDecisionRequirement(
        allowable_von_mises_mpa=275.0,
        safety_factor_target=1.5,
        max_displacement_mm_limit=5.0,
    )
    with pytest.raises(ObservationError, match="true_max_displacement_mm"):
        evaluate_active_twin_policies(
            (m0,), hyps, (moment,), requirement=disp_req, policy=pol_voi
        )


def test_benchmark_report_tamper_and_lazy_import_isolation() -> None:
    report = run_builtin_active_twin_benchmark(moments=6, seed=1)
    base_doc = report.document()
    ok, errors = verify_active_twin_benchmark_report(base_doc)
    assert ok, errors

    # Tampered metric
    bad_metric = copy.deepcopy(base_doc)
    bad_metric["policies"][0]["mean_bayes_risk"] = 999.0
    ok_m, errs_m = verify_active_twin_benchmark_report(bad_metric)
    assert not ok_m and errs_m

    # Tampered policy
    bad_pol = copy.deepcopy(base_doc)
    bad_pol["policy"]["false_pass_cost"] = 99.0
    ok_p, errs_p = verify_active_twin_benchmark_report(bad_pol)
    assert not ok_p and errs_p

    # Extra key
    extra = copy.deepcopy(base_doc)
    extra["unexpected"] = 1
    ok_e, errs_e = verify_active_twin_benchmark_report(extra)
    assert not ok_e and errs_e

    # Missing key
    missing = copy.deepcopy(base_doc)
    missing.pop("policy_sha256")
    ok_miss, errs_miss = verify_active_twin_benchmark_report(missing)
    assert not ok_miss and errs_miss

    # Non-ASCII receipt
    non_ascii = copy.deepcopy(base_doc)
    non_ascii["receipt_sha256"] = "café" * 16
    ok_na, errs_na = verify_active_twin_benchmark_report(non_ascii)
    assert not ok_na and errs_na

    # Lone UTF-16 surrogate receipt
    surrogate = copy.deepcopy(base_doc)
    surrogate["receipt_sha256"] = "\ud800" * 64
    ok_s, errs_s = verify_active_twin_benchmark_report(surrogate)
    assert not ok_s and errs_s

    # Non-string key does not crash sorted(..., key=repr)
    non_str_key: dict[Any, Any] = dict(base_doc)
    non_str_key[123] = "bad"
    ok_nk, errs_nk = verify_active_twin_benchmark_report(non_str_key)
    assert not ok_nk and errs_nk

    # Claim tier tampering
    bad_claim = copy.deepcopy(base_doc)
    bad_claim["claim"]["experimental_validation_tier"] = "VALIDATED"
    ok_c, errs_c = verify_active_twin_benchmark_report(bad_claim)
    assert not ok_c and errs_c

    # Strict lazy PEP 562 isolation in fresh Python subprocess
    root = Path(__file__).resolve().parents[2]
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            filter(None, (str(root / "src"), os.environ.get("PYTHONPATH", "")))
        ),
    }
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, piginot.benchmarks; "
                "assert 'piginot.fem' not in sys.modules; "
                "assert 'torch' not in sys.modules; "
                "assert 'skfem' not in sys.modules; "
                "from piginot.benchmarks import run_builtin_active_twin_benchmark; "
                "assert callable(run_builtin_active_twin_benchmark)"
            ),
        ],
        cwd=root,
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    assert np.isfinite(report.policies[0].mean_bayes_risk)


def test_study7_cli_validation_provenance_and_atomic_output(tmp_path: Path) -> None:
    script = (
        Path(__file__).resolve().parents[2]
        / "scripts"
        / "studies_3d"
        / "study7_active_twin_sum4re.py"
    )
    out_file = tmp_path / "study7_out.json"
    ok_proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--mode",
            "synthetic",
            "--moments",
            "12",
            "--seed",
            "0",
            "--stress-limit-mpa",
            "120.0",
            "--allowable-von-mises-mpa",
            "275.0",
            "--output",
            str(out_file),
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert ok_proc.returncode == 0, ok_proc.stderr
    assert out_file.is_file()
    import json

    saved = json.loads(out_file.read_text(encoding="utf-8"))
    assert saved["verified"] is True
    assert list(tmp_path.glob(".*.tmp")) == []

    # Invalid arguments must fail cleanly with non-zero exit code.
    for bad_args in (
        ["--calibration-frames", "0"],
        ["--blind-frames", "0"],
        ["--stress-limit-mpa", "0"],
        ["--allowable-von-mises-mpa", "-10"],
        ["--stress-limit-mpa", "300", "--allowable-von-mises-mpa", "275"],
    ):
        bad_proc = subprocess.run(
            [sys.executable, str(script), "--mode", "synthetic", *bad_args],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert bad_proc.returncode != 0, bad_args

    # Confirm decoupled allowable_von_mises_mpa and provenance constant exist.
    import importlib.util

    spec = importlib.util.spec_from_file_location("study7_mod", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert "TEST1" in mod.SENSOR_POSITION_PROVENANCE
    assert "study3_digital_twin_3d.py" in mod.SENSOR_POSITION_PROVENANCE
    parsed = mod.build_parser().parse_args(
        ["--stress-limit-mpa", "100.0", "--allowable-von-mises-mpa", "275.0"]
    )
    assert parsed.stress_limit_mpa == 100.0
    assert parsed.allowable_von_mises_mpa == 275.0
