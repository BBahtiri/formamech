"""Tests for the decision-driven active digital twin experiment planner."""

from __future__ import annotations

import copy
import dataclasses
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from piginot.geometry.mesh3d import make_brick_tet10_mesh
from piginot.identify.contracts import (
    ObservationError,
    SensorObservation,
    SensorReading,
)
from piginot.identify.experiment_planner import (
    ACTIVE_TWIN_REQUEST_FILENAME,
    ACTIVE_TWIN_REQUEST_SCHEMA,
    ACTIVE_TWIN_SCOPE,
    MAX_CANDIDATE_ACTIONS,
    ActiveTwinRequestReport,
    CandidateMeasurementAction,
    ExperimentPolicy,
    TwinDecisionRequirement,
    bayes_decision,
    generate_candidate_sensor_actions,
    load_candidate_sensors,
    plan_next_measurement,
    verify_active_twin_report,
)
from piginot.identify.response import (
    LinearPartModel,
    LoadColumn,
    build_sensor_operator,
)
from piginot.identify.sensor_twin import (
    Hypothesis,
    TwinSettings,
    place_sensors,
    simulate_readings,
)
from piginot.identify.sensors import write_gage_table

E_STEEL = 210_000.0
NU = 0.3
TIP_Z = (LoadColumn("x_max", "force", "z"),)
TIP_XYZ = tuple(LoadColumn("x_max", "force", c) for c in "xyz")


@pytest.fixture(scope="module")
def two_support_models() -> tuple[LinearPartModel, LinearPartModel]:
    """Cantilever clamped at x_min vs pinned/clamped support with different load response."""
    mesh = make_brick_tet10_mesh(100.0, 10.0, 10.0, nx=12, ny=2, nz=2)
    return (
        LinearPartModel(mesh, E_STEEL, NU, ("x_min",)),
        LinearPartModel(mesh, E_STEEL, NU, ("x_min", "z_min:z")),
    )


def _observe_clean(
    model: LinearPartModel,
    sensors: list[SensorReading] | tuple[SensorReading, ...],
    columns: tuple[LoadColumn, ...],
    amplitudes: tuple[float, ...],
    *,
    sigma: float,
    noise_seed: int | None = None,
) -> SensorObservation:
    op = build_sensor_operator(model.mesh, sensors)
    vals = simulate_readings(model, op, columns, amplitudes)
    if noise_seed is not None:
        rng = np.random.default_rng(noise_seed)
        vals = vals + rng.normal(scale=sigma, size=vals.size)
    return SensorObservation(
        readings=tuple(
            dataclasses.replace(r, value=float(v), sigma=sigma)
            for r, v in zip(sensors, vals, strict=True)
        ),
        source={"name": "synthetic-active-twin"},
    )


def test_experiment_policy_validates_asymmetric_unresolved_region_and_bayes_decision() -> (
    None
):
    assert ACTIVE_TWIN_REQUEST_SCHEMA == "formamech.active-twin-request-v1"
    assert ACTIVE_TWIN_REQUEST_FILENAME == "identification/active_twin_request.json"
    assert MAX_CANDIDATE_ACTIONS == 64
    assert "Numerical inference only; not an experimental validation." in (
        ACTIVE_TWIN_SCOPE
    )

    req = TwinDecisionRequirement(
        allowable_von_mises_mpa=300.0,
        safety_factor_target=1.5,
        max_displacement_mm_limit=2.0,
    )
    assert math.isclose(req.stress_limit_mpa, 200.0)
    assert req.document()["stress_limit_mpa"] == pytest.approx(200.0)

    for bad_req in (
        {"allowable_von_mises_mpa": 0.0},
        {"allowable_von_mises_mpa": -10.0},
        {"allowable_von_mises_mpa": float("nan")},
        {"allowable_von_mises_mpa": True},
        {"allowable_von_mises_mpa": 100.0, "safety_factor_target": 0.9},
        {"allowable_von_mises_mpa": 100.0, "safety_factor_target": False},
        {"allowable_von_mises_mpa": 100.0, "max_displacement_mm_limit": 0.0},
        {"allowable_von_mises_mpa": 100.0, "max_displacement_mm_limit": float("inf")},
    ):
        with pytest.raises(ObservationError):
            TwinDecisionRequirement(**bad_req)  # type: ignore[arg-type]

    pol = ExperimentPolicy(
        false_pass_cost=15.0, false_fail_cost=5.0, unresolved_cost=2.0
    )
    assert len(pol.policy_sha256) == 64
    assert pol.policy_sha256 == ExperimentPolicy().policy_sha256
    assert pol.document()["mode"] == "decision_voi"

    # Boundary where UNRESOLVED region collapses: (15 * 5) / (15 + 5) == 3.75
    for bad_pol in (
        {"mode": "bad"},
        {"false_pass_cost": 0.0},
        {"false_fail_cost": -1.0},
        {"unresolved_cost": 0.0},
        {"false_pass_cost": 15.0, "false_fail_cost": 5.0, "unresolved_cost": 3.75},
        {"false_pass_cost": 15.0, "false_fail_cost": 5.0, "unresolved_cost": 4.0},
        {"min_net_benefit": -0.1},
        {"min_info_gain_per_cost": -0.1},
        {"mc_outer_samples": 15},
        {"mc_outer_samples": 1001},
        {"mc_outer_samples": True},
        {"stress_draws_per_hypothesis": 31},
        {"stress_draws_per_hypothesis": 2001},
        {"seed": -1},
        {"seed": False},
    ):
        with pytest.raises(ObservationError):
            ExperimentPolicy(**bad_pol)  # type: ignore[arg-type]

    # Candidate action validation
    sensor = SensorReading("S1", "strain", (50.0, 5.0, 10.0), (1.0, 0.0, 0.0), 0.0)
    with pytest.raises(ObservationError):
        CandidateMeasurementAction("BadID", "support_inspection", "bad", 1.0)
    with pytest.raises(ObservationError):
        CandidateMeasurementAction("ok\n", "support_inspection", "bad", 1.0)
    with pytest.raises(ObservationError):
        CandidateMeasurementAction("nfe", "no_further_evidence", "stop", 0.5)
    with pytest.raises(ObservationError):
        CandidateMeasurementAction("insp", "support_inspection", "inspect", 0.0)
    with pytest.raises(ObservationError):
        CandidateMeasurementAction(
            "sg1", "sensor_placement", "add sg", 1.0, sensor=None
        )
    with pytest.raises(ObservationError):
        CandidateMeasurementAction(
            "insp", "support_inspection", "inspect", 1.0, sensor=sensor
        )

    # Bayes decision rule regions and exact-tie conservative tie-breaking
    assert bayes_decision(0.1, pol) == ("FAIL", pytest.approx(0.5))
    assert bayes_decision(0.6, pol) == ("UNRESOLVED", pytest.approx(2.0))
    assert bayes_decision(0.95, pol) == ("PASS", pytest.approx(0.75))
    # Exact ties with UNRESOLVED risk (2.0): p=2/5=0.4 (FAIL vs UNRESOLVED) and p=13/15 (PASS vs UNRESOLVED)
    assert bayes_decision(0.4, pol)[0] == "UNRESOLVED"
    assert bayes_decision(13.0 / 15.0, pol)[0] == "UNRESOLVED"
    # Clamp out-of-range probabilities safely
    assert bayes_decision(-0.5, pol) == ("FAIL", pytest.approx(0.0))
    assert bayes_decision(1.5, pol) == ("PASS", pytest.approx(0.0))


def test_clear_agreement_ambiguous_twin_stops_with_no_further_evidence(
    two_support_models: tuple[LinearPartModel, LinearPartModel],
) -> None:
    m0, _m1 = two_support_models
    hyps = (
        Hypothesis("H01", 0, ("x_min",), ("x_max",), "pressure"),
        Hypothesis("H02", 1, ("x_min", "z_min:z"), ("x_max",), "pressure"),
    )
    # Very gentle pressure -> both hypotheses predict stresses orders of magnitude below limit.
    cols = (LoadColumn("x_max", "pressure"),)
    sensors = [
        SensorReading(
            f"SG{i}", "strain", (x, 5.0, 10.0), (1.0, 0.0, 0.0), 0.0, gage_length_mm=5.0
        )
        for i, x in enumerate((25.0, 45.0, 65.0, 85.0))
    ]
    obs = _observe_clean(m0, sensors, cols, (0.05,), sigma=2.0e-5)
    op = build_sensor_operator(m0.mesh, obs.readings)
    req = TwinDecisionRequirement(
        allowable_von_mises_mpa=500.0, safety_factor_target=1.5
    )
    actions = (
        CandidateMeasurementAction(
            action_id="inspect_support",
            kind="support_inspection",
            label="Inspect bottom roller contact",
            cost=0.5,
        ),
        CandidateMeasurementAction(
            action_id="mid_gage",
            kind="sensor_placement",
            label="Add mid-span strain gage",
            cost=0.5,
            sensor=SensorReading(
                "NEW1",
                "strain",
                (55.0, 5.0, 10.0),
                (1.0, 0.0, 0.0),
                0.0,
                sigma=2.0e-5,
                gage_length_mm=5.0,
            ),
        ),
    )
    report = plan_next_measurement(
        two_support_models,
        op,
        obs,
        hyps,
        requirement=req,
        policy=ExperimentPolicy(
            mode="decision_voi",
            mc_outer_samples=48,
            stress_draws_per_hypothesis=64,
            seed=7,
        ),
        candidate_actions=actions,
        settings=TwinSettings(draws=64, seed=7),
    )
    assert isinstance(report, ActiveTwinRequestReport)
    assert report.current_decision == "PASS"
    assert report.recommended_action_id == "no_further_evidence"
    assert report.recommended_action_kind == "no_further_evidence"
    ok, errs = verify_active_twin_report(report.document())
    assert ok, errs

    # Under information_gain mode, the same scenario selects a positive-info action.
    ig_report = plan_next_measurement(
        two_support_models,
        op,
        obs,
        hyps,
        requirement=req,
        policy=ExperimentPolicy(
            mode="information_gain",
            mc_outer_samples=48,
            stress_draws_per_hypothesis=64,
            seed=7,
        ),
        candidate_actions=actions,
        settings=TwinSettings(draws=64, seed=7),
    )
    assert ig_report.recommended_action_kind in {
        "support_inspection",
        "sensor_placement",
    }
    assert ig_report.ranked_actions[0].total_info_gain_nats > 0.0

    # Empty candidate_actions with auto_generate_surface_candidates=False must work cleanly.
    empty_report = plan_next_measurement(
        two_support_models,
        op,
        obs,
        hyps,
        requirement=req,
        policy=ExperimentPolicy(
            mode="decision_voi",
            mc_outer_samples=32,
            stress_draws_per_hypothesis=64,
            seed=7,
        ),
        candidate_actions=(),
        auto_generate_surface_candidates=False,
        settings=TwinSettings(draws=64, seed=7),
    )
    assert empty_report.recommended_action_id == "no_further_evidence"
    assert len(empty_report.ranked_actions) == 1
    assert empty_report.ranked_actions[0].action_id == "no_further_evidence"


def test_safety_critical_ambiguity_selects_separating_sensor_or_support_inspection(
    two_support_models: tuple[LinearPartModel, LinearPartModel],
) -> None:
    m0, _m1 = two_support_models
    # Top-face pressure produces ~199 MPa/MPa peak stress on the cantilever (x_min)
    # vs ~1.0 MPa/MPa when supported beneath (x_min, z_min:z). Near the tip (x=85..91)
    # with coarse sensor noise, both supports stay plausible while their stress peaks
    # straddle the safety limit — making support inspection strictly positive EVSI.
    h0 = Hypothesis("H01", 0, ("x_min",), ("z_max",), "pressure")
    h1 = Hypothesis("H02", 1, ("x_min", "z_min:z"), ("z_max",), "pressure")
    hyps = (h0, h1)
    cols = (LoadColumn("z_max", "pressure"),)
    sparse = [
        SensorReading(
            "S1", "strain", (85.0, 5.0, 10.0), (1.0, 0.0, 0.0), 0.0, gage_length_mm=5.0
        ),
        SensorReading(
            "S2", "strain", (88.0, 5.0, 10.0), (1.0, 0.0, 0.0), 0.0, gage_length_mm=5.0
        ),
        SensorReading(
            "S3", "strain", (91.0, 5.0, 10.0), (1.0, 0.0, 0.0), 0.0, gage_length_mm=5.0
        ),
    ]
    obs = _observe_clean(m0, sparse, cols, (0.8,), sigma=4.0e-5)
    op = build_sensor_operator(m0.mesh, obs.readings)

    # Under H01 peak stress is ~159 MPa (FAIL at limit 80 MPa, < allowable 240 MPa);
    # under H02 peak stress is ~1 MPa (PASS at limit 80 MPa).
    req = TwinDecisionRequirement(
        allowable_von_mises_mpa=240.0,
        safety_factor_target=3.0,
    )
    useless_on_clamp = SensorReading(
        "CLAMP", "displacement", (0.0, 5.0, 5.0), (0.0, 0.0, 1.0), 0.0, sigma=1.0e-3
    )
    actions = (
        CandidateMeasurementAction(
            action_id="clamp_sensor",
            kind="sensor_placement",
            label="Useless sensor on clamped face",
            cost=0.5,
            sensor=useless_on_clamp,
        ),
        CandidateMeasurementAction(
            action_id="inspect_support",
            kind="support_inspection",
            label="Inspect z_min roller support",
            cost=0.5,
        ),
    )
    pol = ExperimentPolicy(
        mode="decision_voi",
        false_pass_cost=15.0,
        false_fail_cost=5.0,
        unresolved_cost=2.0,
        mc_outer_samples=64,
        stress_draws_per_hypothesis=96,
        seed=11,
    )
    report = plan_next_measurement(
        two_support_models,
        op,
        obs,
        hyps,
        requirement=req,
        policy=pol,
        candidate_actions=actions,
        settings=TwinSettings(draws=64, seed=11),
    )
    assert report.current_decision != "REFUSED"
    assert report.recommended_action_id == "inspect_support"
    assert report.recommended_action_kind == "support_inspection"
    top = report.ranked_actions[0]
    assert top.action_id == "inspect_support"
    assert top.evsi > 0.0
    assert top.net_decision_value > 0.0
    clamp_eval = next(a for a in report.ranked_actions if a.action_id == "clamp_sensor")
    assert clamp_eval.evsi == 0.0
    ok, errs = verify_active_twin_report(report.document())
    assert ok, errs

    # Auto-generated surface candidates also run cleanly and validate.
    auto_report = plan_next_measurement(
        two_support_models,
        op,
        obs,
        hyps,
        requirement=req,
        policy=pol,
        candidate_actions=(),
        auto_generate_surface_candidates=True,
        max_surface_candidates=4,
        sensor_cost=0.5,
        settings=TwinSettings(draws=64, seed=11),
    )
    assert len(auto_report.ranked_actions) >= 2
    ok_auto, errs_auto = verify_active_twin_report(auto_report.document())
    assert ok_auto, errs_auto


def test_zero_information_sensor_has_zero_evsi_with_calibrated_tau(
    two_support_models: tuple[LinearPartModel, LinearPartModel],
) -> None:
    m0, _m1 = two_support_models
    # Use the safety-critical ambiguity setup so current_decision == "UNRESOLVED"
    # with strictly positive Bayes risk (2.0), ensuring calibrated tau > 0 cannot
    # create spurious EVSI on zero-information sensors.
    hyps = (
        Hypothesis("H01", 0, ("x_min",), ("z_max",), "pressure"),
        Hypothesis("H02", 1, ("x_min", "z_min:z"), ("z_max",), "pressure"),
    )
    cols = (LoadColumn("z_max", "pressure"),)
    sensors = [
        SensorReading(
            "S1", "strain", (85.0, 5.0, 10.0), (1.0, 0.0, 0.0), 0.0, gage_length_mm=5.0
        ),
        SensorReading(
            "S2", "strain", (88.0, 5.0, 10.0), (1.0, 0.0, 0.0), 0.0, gage_length_mm=5.0
        ),
        SensorReading(
            "S3", "strain", (91.0, 5.0, 10.0), (1.0, 0.0, 0.0), 0.0, gage_length_mm=5.0
        ),
    ]
    obs = _observe_clean(m0, sensors, cols, (0.8,), sigma=4.0e-5)
    op = build_sensor_operator(m0.mesh, obs.readings)
    req = TwinDecisionRequirement(
        allowable_von_mises_mpa=240.0, safety_factor_target=3.0
    )
    actions = (
        CandidateMeasurementAction(
            action_id="on_clamp",
            kind="sensor_placement",
            label="Sensor on clamped face",
            cost=0.5,
            sensor=SensorReading(
                "Z0",
                "displacement",
                (0.0, 5.0, 5.0),
                (0.0, 0.0, 1.0),
                0.0,
                sigma=1.0e-3,
            ),
        ),
        CandidateMeasurementAction(
            action_id="huge_noise",
            kind="sensor_placement",
            label="Sensor dominated by noise",
            cost=0.5,
            sensor=SensorReading(
                "Z1",
                "strain",
                (35.0, 5.0, 10.0),
                (1.0, 0.0, 0.0),
                0.0,
                sigma=1.0e9,
                gage_length_mm=5.0,
            ),
        ),
    )
    report = plan_next_measurement(
        two_support_models,
        op,
        obs,
        hyps,
        requirement=req,
        policy=ExperimentPolicy(
            mode="decision_voi",
            mc_outer_samples=64,
            stress_draws_per_hypothesis=96,
            seed=5,
        ),
        candidate_actions=actions,
        settings=TwinSettings(between_test_scale=0.15, draws=64, seed=5),
        hypothesis_priors={"H01": 0.8, "H02": 0.2},
    )
    assert report.current_decision == "UNRESOLVED"
    assert report.current_bayes_risk == pytest.approx(2.0)
    for action_id in ("on_clamp", "huge_noise"):
        ev = next(a for a in report.ranked_actions if a.action_id == action_id)
        assert ev.evsi == 0.0
        assert ev.expected_hypothesis_mi_nats == 0.0
        assert ev.expected_parameter_ig_nats <= 1.0e-12
        assert ev.net_decision_value == pytest.approx(-0.5)
    assert report.recommended_action_id == "no_further_evidence"


def test_falsified_misfit_and_yield_breach_fail_closed_refused(
    two_support_models: tuple[LinearPartModel, LinearPartModel],
) -> None:
    m0, _m1 = two_support_models
    hyps = (Hypothesis("H01", 0, ("x_min",), ("x_max",), "force"),)
    layout = place_sensors(
        m0,
        TIP_XYZ,
        (20.0, 30.0, -150.0),
        count=8,
        exclude_faces=("x_min", "x_max"),
        seed=1,
    )
    obs = _observe_clean(m0, layout, TIP_XYZ, (20.0, 30.0, -150.0), sigma=2.0e-6)
    op = build_sensor_operator(m0.mesh, obs.readings)
    req = TwinDecisionRequirement(
        allowable_von_mises_mpa=500.0, safety_factor_target=1.5
    )
    pol = ExperimentPolicy(mc_outer_samples=32, stress_draws_per_hypothesis=64, seed=3)

    # < 3 readings raises ObservationError
    tiny_obs = SensorObservation(readings=obs.readings[:2], source={"name": "tiny"})
    with pytest.raises(ObservationError):
        plan_next_measurement(
            [m0],
            build_sensor_operator(m0.mesh, tiny_obs.readings),
            tiny_obs,
            hyps,
            requirement=req,
            policy=pol,
        )

    # Single group raises ObservationError
    same_group = SensorObservation(
        readings=tuple(dataclasses.replace(r, group="G1") for r in obs.readings[:3]),
        source={"name": "one-group"},
    )
    with pytest.raises(ObservationError):
        plan_next_measurement(
            [m0],
            build_sensor_operator(m0.mesh, same_group.readings),
            same_group,
            hyps,
            requirement=req,
            policy=pol,
        )

    # Held-out misfit breach -> fail closed REFUSED
    corrupted_readings = list(obs.readings)
    corrupted_readings[0] = dataclasses.replace(
        corrupted_readings[0], value=corrupted_readings[0].value + 5.0e-3
    )
    bad_obs = SensorObservation(
        readings=tuple(corrupted_readings), source={"name": "corrupted"}
    )
    misfit_report = plan_next_measurement(
        [m0],
        op,
        bad_obs,
        hyps,
        requirement=req,
        policy=pol,
        settings=TwinSettings(draws=64, seed=3),
    )
    assert misfit_report.current_decision == "REFUSED"
    assert misfit_report.current_pass_probability is None
    assert misfit_report.current_bayes_risk is None
    assert misfit_report.recommended_action_id == "model_refused"
    assert misfit_report.recommended_action_kind == "refused"
    assert misfit_report.ranked_actions == ()
    assert len(misfit_report.refusal_reasons) > 0
    assert "no_further_evidence" in misfit_report.recommendation_summary
    ok, errs = verify_active_twin_report(misfit_report.document())
    assert ok, errs

    # Yield breach -> fail closed REFUSED
    yield_req = TwinDecisionRequirement(
        allowable_von_mises_mpa=1.0, safety_factor_target=1.0
    )
    yield_report = plan_next_measurement(
        [m0],
        op,
        obs,
        hyps,
        requirement=yield_req,
        policy=pol,
        settings=TwinSettings(draws=64, seed=3),
    )
    assert yield_report.current_decision == "REFUSED"
    assert yield_report.current_pass_probability is None
    assert yield_report.current_bayes_risk is None
    assert yield_report.recommended_action_id == "model_refused"
    assert yield_report.recommended_action_kind == "refused"
    assert yield_report.ranked_actions == ()
    assert len(yield_report.refusal_reasons) > 0
    ok_y, errs_y = verify_active_twin_report(yield_report.document())
    assert ok_y, errs_y

    # Under-determined m == 3 (no misfit/yield/strain breach) continues to recommend a sensor!
    under_obs = SensorObservation(
        readings=obs.readings[:3], source={"name": "underdetermined"}
    )
    under_op = build_sensor_operator(m0.mesh, under_obs.readings)
    candidate_sensor = SensorReading(
        "CAND1",
        "strain",
        (25.0, 5.0, 10.0),
        (1.0, 0.0, 0.0),
        0.0,
        sigma=2.0e-6,
        gage_length_mm=5.0,
    )
    under_report = plan_next_measurement(
        [m0],
        under_op,
        under_obs,
        hyps,
        requirement=req,
        policy=ExperimentPolicy(
            mode="information_gain",
            mc_outer_samples=32,
            stress_draws_per_hypothesis=64,
            seed=3,
        ),
        candidate_actions=(
            CandidateMeasurementAction(
                action_id="add_sg",
                kind="sensor_placement",
                label="Add informative strain gage",
                cost=0.5,
                sensor=candidate_sensor,
            ),
        ),
        settings=TwinSettings(draws=64, seed=3),
    )
    assert under_report.twin_verdict == "REFUSED"
    assert under_report.current_decision != "REFUSED"
    assert under_report.recommended_action_id == "add_sg"
    assert under_report.warnings


def test_load_candidate_sensors_accepts_value_free_and_standard_files_and_auto_surface(
    tmp_path: Path,
    two_support_models: tuple[LinearPartModel, LinearPartModel],
) -> None:
    m0, _m1 = two_support_models

    # 1. Value-free CSV (no value/unit columns, meters converted to mm)
    csv_vf = tmp_path / "candidates_vf.csv"
    csv_vf.write_text(
        "# candidate locations\n"
        "sensor_id,kind,x_m,y_m,z_m,dx,dy,dz,sigma,gage_length_mm,group\n"
        "C1,strain,0.05,0.005,0.01,1,0,0,1e-5,5.0,top\n"
        "C2,displacement,0.08,0.005,0.01,0,0,1,0.01,,tip\n",
        encoding="utf-8",
    )
    loaded_vf = load_candidate_sensors(csv_vf)
    assert len(loaded_vf) == 2
    assert loaded_vf[0].position_mm == pytest.approx((50.0, 5.0, 10.0))
    assert loaded_vf[0].value == 0.0
    assert loaded_vf[0].sigma == pytest.approx(1.0e-5)
    assert loaded_vf[1].kind == "displacement"
    assert loaded_vf[1].gage_length_mm == 0.0

    # 2. Standard gage table written with write_gage_table
    std_csv = tmp_path / "standard.csv"
    write_gage_table(std_csv, loaded_vf, comment="standard layout")
    loaded_std = load_candidate_sensors(std_csv)
    assert [r.sensor_id for r in loaded_std] == ["C1", "C2"]

    # 3. Value-free JSON (both {"sensors": [...]} and top-level list)
    json_obj = tmp_path / "candidates.json"
    json_obj.write_text(
        json.dumps(
            {
                "sensors": [
                    {
                        "id": "J1",
                        "kind": "strain",
                        "position_mm": [40.0, 5.0, 10.0],
                        "direction": [1.0, 0.0, 0.0],
                        "gage_length_mm": 5.0,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    assert load_candidate_sensors(json_obj)[0].sensor_id == "J1"

    json_list = tmp_path / "candidates_list.json"
    json_list.write_text(
        json.dumps(
            [
                {
                    "sensor_id": "L1",
                    "kind": "displacement",
                    "x_mm": 60.0,
                    "y_mm": 5.0,
                    "z_mm": 10.0,
                    "dx": 0.0,
                    "dy": 0.0,
                    "dz": 1.0,
                }
            ]
        ),
        encoding="utf-8",
    )
    assert load_candidate_sensors(json_list)[0].sensor_id == "L1"

    # 4. generate_candidate_sensor_actions (with and without top_hypotheses)
    h0 = Hypothesis("H01", 0, ("x_min",), ("x_max",), "pressure")
    h1 = Hypothesis("H02", 1, ("x_min", "z_min:z"), ("x_max",), "pressure")
    gen_diff = generate_candidate_sensor_actions(
        two_support_models,
        (h0, h1),
        top_hypotheses=((h0, np.array([1.0])), (h1, np.array([1.0]))),
        count=4,
        kind="strain",
        exclude_faces=("x_min", "x_max", "z_min"),
        gage_length_mm=5.0,
        expected_sigma=1.0e-5,
        cost=1.25,
        seed=0,
    )
    assert 1 <= len(gen_diff) <= 4
    assert all(a.kind == "sensor_placement" and a.cost == 1.25 for a in gen_diff)
    assert all(
        a.sensor is not None and a.sensor.sigma == pytest.approx(1.0e-5)
        for a in gen_diff
    )

    gen_fallback = generate_candidate_sensor_actions(
        two_support_models,
        (h0, h1),
        count=3,
        kind="displacement",
        exclude_faces=("x_min", "x_max", "z_min"),
        seed=2,
    )
    assert 1 <= len(gen_fallback) <= 3
    assert all(
        a.sensor is not None and a.sensor.kind == "displacement" for a in gen_fallback
    )

    # 5. verify_active_twin_report tamper, schema, non-ASCII, and lone surrogate checks
    sensors = [
        SensorReading(
            f"SG{i}", "strain", (x, 5.0, 10.0), (1.0, 0.0, 0.0), 0.0, gage_length_mm=5.0
        )
        for i, x in enumerate((25.0, 45.0, 65.0, 85.0))
    ]
    obs = _observe_clean(
        m0, sensors, (LoadColumn("x_max", "pressure"),), (0.05,), sigma=2.0e-5
    )
    report_doc = plan_next_measurement(
        two_support_models,
        build_sensor_operator(m0.mesh, obs.readings),
        obs,
        (h0, h1),
        requirement=TwinDecisionRequirement(allowable_von_mises_mpa=500.0),
        policy=ExperimentPolicy(mc_outer_samples=32, stress_draws_per_hypothesis=64),
        settings=TwinSettings(draws=64),
    ).document()
    ok, errs = verify_active_twin_report(report_doc)
    assert ok, errs

    tampered: dict[str, Any] = copy.deepcopy(report_doc)
    tampered["recommended_action_id"] = "tampered"
    ok_t, errs_t = verify_active_twin_report(tampered)
    assert not ok_t and any("receipt" in e for e in errs_t)

    non_ascii = copy.deepcopy(report_doc)
    non_ascii["receipt_sha256"] = "résumé"
    ok_na, errs_na = verify_active_twin_report(non_ascii)
    assert not ok_na and errs_na

    lone_surrogate = copy.deepcopy(report_doc)
    lone_surrogate["receipt_sha256"] = "\ud800"
    ok_ls, errs_ls = verify_active_twin_report(lone_surrogate)
    assert not ok_ls and errs_ls

    lone_body = copy.deepcopy(report_doc)
    lone_body["recommendation_summary"] = "bad\ud800text"
    ok_lb, errs_lb = verify_active_twin_report(lone_body)
    assert not ok_lb and errs_lb

    extra_key = copy.deepcopy(report_doc)
    extra_key["unexpected"] = 1
    assert not verify_active_twin_report(extra_key)[0]

    missing_key = copy.deepcopy(report_doc)
    del missing_key["policy"]
    assert not verify_active_twin_report(missing_key)[0]

    bad_claim = copy.deepcopy(report_doc)
    bad_claim["claim"]["numerical_only"] = False
    assert not verify_active_twin_report(bad_claim)[0]

    # Forged policy_sha256 must fail even when receipt_sha256 is re-signed.
    import hashlib

    from piginot.contracts.canonical import canonical_json_bytes

    forged_pol = copy.deepcopy(report_doc)
    forged_pol["policy_sha256"] = "0" * 64
    unsigned_forged = {k: v for k, v in forged_pol.items() if k != "receipt_sha256"}
    forged_pol["receipt_sha256"] = hashlib.sha256(
        canonical_json_bytes(unsigned_forged)
    ).hexdigest()
    ok_fp, errs_fp = verify_active_twin_report(forged_pol)
    assert not ok_fp and any("policy_sha256" in e for e in errs_fp)

    # Mixed-type (non-string) key must return (False, ...) instead of TypeError.
    non_str_key: dict[Any, Any] = dict(report_doc)
    non_str_key[123] = "bad"
    ok_nk, errs_nk = verify_active_twin_report(non_str_key)
    assert not ok_nk and any("123" in e for e in errs_nk)


def test_auto_candidates_skip_reserved_sensor_ids_and_standard_values_are_zeroed(
    tmp_path: Path,
    two_support_models: tuple[LinearPartModel, LinearPartModel],
) -> None:
    from piginot.identify.sensor_twin import influence_key

    m0, _m1 = two_support_models
    h0 = Hypothesis("H01", 0, ("x_min",), ("x_max",), "pressure")
    h1 = Hypothesis("H02", 1, ("x_min", "z_min:z"), ("x_max",), "pressure")
    cols = (LoadColumn("x_max", "pressure"),)
    obs_readings = [
        SensorReading(
            "CSG01",
            "strain",
            (25.0, 5.0, 10.0),
            (1.0, 0.0, 0.0),
            0.0,
            gage_length_mm=5.0,
        ),
        SensorReading(
            "SG2", "strain", (45.0, 5.0, 10.0), (1.0, 0.0, 0.0), 0.0, gage_length_mm=5.0
        ),
        SensorReading(
            "SG3", "strain", (65.0, 5.0, 10.0), (1.0, 0.0, 0.0), 0.0, gage_length_mm=5.0
        ),
        SensorReading(
            "SG4", "strain", (85.0, 5.0, 10.0), (1.0, 0.0, 0.0), 0.0, gage_length_mm=5.0
        ),
    ]
    obs = _observe_clean(m0, obs_readings, cols, (0.05,), sigma=2.0e-5)
    op = build_sensor_operator(m0.mesh, obs.readings)

    # Reserve CSG01 via obs, CSG02 via influence calibration, CSG03 via explicit action.
    explicit_sensor = SensorReading(
        "CSG03",
        "strain",
        (55.0, 5.0, 10.0),
        (1.0, 0.0, 0.0),
        0.0,
        sigma=2.0e-5,
        gage_length_mm=5.0,
    )
    settings = TwinSettings(
        draws=64,
        influence={
            influence_key(h0.clamped_faces, cols[0]): {"CSG02": (9.0, 0.1)},
            influence_key(h1.clamped_faces, cols[0]): {"CSG02": (9.0, 0.1)},
        },
        influence_error_by_sensor={"CSG02": 0.05},
    )
    report = plan_next_measurement(
        two_support_models,
        op,
        obs,
        (h0, h1),
        requirement=TwinDecisionRequirement(allowable_von_mises_mpa=500.0),
        policy=ExperimentPolicy(mc_outer_samples=24, stress_draws_per_hypothesis=64),
        candidate_actions=(
            CandidateMeasurementAction(
                action_id="explicit_csg03",
                kind="sensor_placement",
                label="Explicit CSG03",
                cost=1.0,
                sensor=explicit_sensor,
            ),
        ),
        settings=settings,
        auto_generate_surface_candidates=True,
        max_surface_candidates=3,
    )
    auto_actions = [
        a
        for a in report.ranked_actions
        if a.kind == "sensor_placement" and a.action_id != "explicit_csg03"
    ]
    assert len(auto_actions) == 3
    auto_sensor_ids = {
        str(a.sensor_spec["sensor_id"])
        for a in auto_actions
        if a.sensor_spec is not None
    }
    assert auto_sensor_ids.isdisjoint({"CSG01", "CSG02", "CSG03"})
    assert len(auto_sensor_ids) == 3

    # Direct call also skips reserved_sensor_ids and keeps action_ids unique.
    gen = generate_candidate_sensor_actions(
        two_support_models,
        (h0, h1),
        count=2,
        exclude_faces=("x_min", "x_max", "z_min"),
        reserved_sensor_ids={"CSG01", "CSG02"},
    )
    assert [a.sensor.sensor_id for a in gen if a.sensor is not None] == [
        "CSG03",
        "CSG04",
    ]
    assert len({a.action_id for a in gen}) == 2

    # Invalid max_surface_candidates is rejected cleanly.
    with pytest.raises(ObservationError):
        plan_next_measurement(
            two_support_models,
            op,
            obs,
            (h0, h1),
            requirement=TwinDecisionRequirement(allowable_von_mises_mpa=500.0),
            max_surface_candidates=-1,
        )

    # Standard observation files loaded via load_candidate_sensors have value zeroed.
    std_csv = tmp_path / "nonzero_standard.csv"
    nonzero_readings = [
        dataclasses.replace(r, value=123.0e-6) for r in obs.readings[:2]
    ]
    write_gage_table(std_csv, nonzero_readings, comment="nonzero values")
    loaded = load_candidate_sensors(std_csv)
    assert all(r.value == 0.0 for r in loaded)
