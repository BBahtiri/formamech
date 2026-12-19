"""Material self-awareness of a soft finger: self-model fit, energy-balance watch, closed loop."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from piginot.contracts.state_machine import get_state_machine
from piginot.robotics.material_awareness import (
    AWARENESS_MACHINE,
    AwarenessRunConfig,
    AwarenessState,
    DriftEvent,
    DriftWatchConfig,
    EnergyBalanceWatch,
    SoftActuatorSelfModel,
    conformal_margin,
    identify_self_model,
    run_material_awareness,
)

DT = 0.005
MASS = 0.02


def _kelvin_voigt_run(
    k1: float, k3: float, c: float, *, seconds: float = 4.0, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A finger that is exactly the self-model's structure, driven by a multi-sine force."""
    truth = SoftActuatorSelfModel(
        mass_kg=MASS, k1_n_per_mm=k1, k3_n_per_mm3=k3, damping_n_s_per_mm=c
    )
    n = int(seconds / DT)
    t = np.arange(n) * DT
    rng = np.random.default_rng(seed)
    u = (
        3.0
        + 2.5 * np.sin(2 * math.pi * 0.7 * t)
        + 1.5 * np.sin(2 * math.pi * 2.9 * t + 1)
    )
    q = np.zeros(n + 1)
    v = np.zeros(n + 1)
    fine = 20  # near-continuous truth: the estimator must not lean on the integrator
    for i in range(n):
        q[i + 1], v[i + 1], _ = truth.rollout_max(
            q[i], v[i], [float(u[i])] * fine, DT / fine
        )
    q_meas = q + rng.normal(0.0, 1e-4, q.size)
    return q_meas, v, u


def test_the_self_model_fit_recovers_a_finger_of_its_own_structure() -> None:
    q, v, u = _kelvin_voigt_run(0.4, 0.002, 0.006)
    model = identify_self_model(q, v, u, dt=DT, mass_kg=MASS)
    assert model.k1_n_per_mm == pytest.approx(0.4, rel=0.03)
    assert model.k3_n_per_mm3 == pytest.approx(0.002, rel=0.1)
    assert model.damping_n_s_per_mm == pytest.approx(0.006, rel=0.1)
    assert model.heldout_r2 > 0.99
    assert model.document()["passive"] is True


def test_the_fit_never_returns_negative_damping() -> None:
    q, v, u = _kelvin_voigt_run(0.4, 0.0, 0.0)
    model = identify_self_model(q, v, u, dt=DT, mass_kg=MASS)
    assert model.damping_n_s_per_mm >= 0.0
    assert model.k3_n_per_mm3 >= 0.0


def test_a_too_short_excitation_is_refused() -> None:
    q, v, u = _kelvin_voigt_run(0.4, 0.0, 0.005, seconds=0.2)
    with pytest.raises(ValueError, match="too short"):
        identify_self_model(q, v, u, dt=DT, mass_kg=MASS)


def _watch_stat(model: SoftActuatorSelfModel, seconds: float = 8.0) -> float:
    q, v, u = _kelvin_voigt_run(0.4, 0.002, 0.006, seconds=seconds, seed=3)
    watch = EnergyBalanceWatch(
        model=model,
        config=DriftWatchConfig(baseline_windows=20),
        dt=DT,
        energy_floor_n_mm=0.1,
    )
    # baseline with the right model, then judge with ``model``
    exact = SoftActuatorSelfModel(MASS, 0.4, 0.002, 0.006)
    watch.model = exact
    peak = 0.0
    for i in range(u.size):
        watch.push(float(q[i]), float(v[i]), float(u[i]))
        if watch.armed:
            watch.model = model
            peak = max(peak, watch.statistic)
    return peak


def test_the_energy_balance_watch_stays_quiet_for_the_right_model_and_alarms_for_a_stiff_one() -> (
    None
):
    exact = SoftActuatorSelfModel(MASS, 0.4, 0.002, 0.006)
    too_stiff = SoftActuatorSelfModel(MASS, 0.4 * 1.3, 0.002 * 1.3, 0.006)
    assert _watch_stat(exact) < DriftWatchConfig().cusum_h
    assert _watch_stat(too_stiff) > DriftWatchConfig().cusum_h


def test_conformal_margin_uses_the_finite_sample_rank() -> None:
    scores = list(np.arange(1.0, 20.0))  # 19 scores: rank ceil(20 * 0.95) = 19
    assert conformal_margin(scores, 0.05) == pytest.approx(19.0)
    assert conformal_margin(scores[:10], 0.05) is None
    assert conformal_margin([], 0.05) is None


def test_drift_events_are_validated() -> None:
    with pytest.raises(ValueError):
        DriftEvent(kind="melt")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        DriftEvent(kind="cut", severity=0.99)
    assert DriftEvent(kind="cut", start_s=1.0, severity=0.3).scales(2.0) == (0.7, 1.0)
    assert (
        DriftEvent(kind="overload", start_s=1.0, duration_s=0.2).external_force(0.5)
        == 0.0
    )


def test_a_healthy_finger_raises_no_alarm_and_keeps_its_limit() -> None:
    doc = run_material_awareness(
        drift=DriftEvent(kind="none"),
        config=AwarenessRunConfig(duration_s=20.0, seed=4),
        compare_unaware=False,
    )
    arm = doc["aware"]
    assert doc["commissioning"]["passed"]
    assert arm["metrics"]["false_alarms"] == 0
    assert arm["requalifications"] == []
    assert arm["metrics"]["limit_exceeded_s"] == 0.0
    assert arm["final_state"] == AwarenessState.MONITORING.value


def test_a_cut_is_noticed_re_measured_and_the_filter_re_qualified() -> None:
    doc = run_material_awareness(
        drift=DriftEvent(kind="cut", start_s=9.0, severity=0.3),
        config=AwarenessRunConfig(seed=1),
    )
    aware, unaware = doc["aware"], doc["unaware"]
    kinds = [e["kind"] for e in aware["events"]]
    assert "drift_alarm" in kinds and "requalified" in kinds
    assert aware["metrics"]["false_alarms"] == 0
    assert 0.0 < aware["metrics"]["detection_delay_s"] < 3.0
    rq = aware["requalifications"][-1]
    assert rq["passed"] and rq["claim_level"] == "NOT_VERIFIED"
    # the plant lost 30 % on top of its Mullins softening; the re-fit sees most of it
    assert -0.5 < rq["stiffness_change_at_grasp"] < -0.2
    assert rq["self_model"]["passive"]
    assert aware["metrics"]["limit_exceeded_s"] == 0.0
    # the unaware run keeps its commissioned model and never re-measures
    assert unaware["requalifications"] == []
    assert unaware["final_self_model"] == doc["commissioning"]["self_model"]
    assert aware["metrics"]["tracking_rms_mm"] < unaware["metrics"]["tracking_rms_mm"]
    assert doc["claim_level"] == "NOT_VERIFIED"


def test_runs_are_reproducible_and_receipted() -> None:
    kwargs = {
        "drift": DriftEvent(kind="cut", start_s=6.0, severity=0.3),
        "config": AwarenessRunConfig(duration_s=12.0, seed=2),
        "compare_unaware": False,
    }
    a = run_material_awareness(**kwargs)  # type: ignore[arg-type]
    b = run_material_awareness(**kwargs)  # type: ignore[arg-type]
    assert a["receipt_sha256"] == b["receipt_sha256"]
    assert len(a["receipt_sha256"]) == 64


def test_a_fit_that_cannot_qualify_takes_the_finger_out_of_service() -> None:
    doc = run_material_awareness(
        config=AwarenessRunConfig(duration_s=12.0, min_heldout_r2=0.99999),
    )
    assert doc["final_state"] == AwarenessState.OUT_OF_SERVICE.value
    assert "commissioning did not qualify" in doc["refusal"]
    assert "aware" not in doc


def test_the_lifecycle_is_a_registered_state_machine_and_runs_follow_it() -> None:
    spec = get_state_machine("formamech.robotics.material_self_awareness")
    assert spec is AWARENESS_MACHINE
    doc = run_material_awareness(
        drift=DriftEvent(kind="overload", start_s=7.0),
        config=AwarenessRunConfig(duration_s=16.0),
        compare_unaware=False,
    )
    to_state = {
        "armed": AwarenessState.MONITORING,
        "drift_alarm": AwarenessState.SAFE_HOLD,
        "filter_hold": AwarenessState.SAFE_HOLD,
        "excite": AwarenessState.EXCITING,
        "requalified": AwarenessState.REQUALIFIED,
        "requalify_failed": AwarenessState.SAFE_HOLD,
        "out_of_service": AwarenessState.OUT_OF_SERVICE,
    }
    state = AwarenessState.BASELINING
    for event in doc["aware"]["events"]:
        target = to_state[event["kind"]]
        if state is AwarenessState.REQUALIFIED:
            assert spec.can_transition(state, AwarenessState.BASELINING)
            state = AwarenessState.BASELINING
        assert spec.can_transition(state, target), (state, target)
        state = target


FIXTURE = (
    Path(__file__).resolve().parents[2]
    / "frontend"
    / "workbench"
    / "src"
    / "__tests__"
    / "selfCheck.fixture.json"
)


def _keys(doc: Any, prefix: str = "") -> set[str]:
    out: set[str] = set()
    if isinstance(doc, dict):
        for k, v in doc.items():
            out.add(prefix + k)
            if k != "filter_states":  # keyed by filter state, not by schema
                out |= _keys(v, prefix + k + ".")
    elif isinstance(doc, list) and doc and isinstance(doc[0], dict):
        out |= _keys(doc[0], prefix + "[].")
    return out


def test_the_workbench_fixture_has_the_fields_the_run_returns() -> None:
    """If this fails, regenerate selfCheck.fixture.json with the call below (max_points=200)."""
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    current = run_material_awareness(
        drift=DriftEvent(kind="cut", start_s=9.0, severity=0.3),
        config=AwarenessRunConfig(seed=0),
        max_points=200,
    )
    current["run_file"] = current["self_model_file"] = ""
    assert _keys(fixture) == _keys(current)
    assert fixture["schema"] == current["schema"]


def test_a_finger_still_changing_while_it_measures_itself_tries_again() -> None:
    doc = run_material_awareness(
        drift=DriftEvent(kind="ageing", start_s=7.0, duration_s=6.0, severity=0.4),
        config=AwarenessRunConfig(duration_s=24.0),
        compare_unaware=False,
    )
    arm = doc["aware"]
    kinds = [e["kind"] for e in arm["events"] if e["kind"] != "armed"]
    assert kinds == [
        "drift_alarm",
        "excite",
        "requalify_failed",
        "excite",
        "requalified",
    ]
    failed, passed = arm["requalifications"]
    assert not failed["passed"] and failed["reasons"]
    assert passed["passed"] and passed["stiffness_change_at_grasp"] < -0.3


def test_a_finger_that_never_settles_goes_out_of_service_and_stays_released() -> None:
    doc = run_material_awareness(
        drift=DriftEvent(kind="ageing", start_s=7.0, duration_s=12.0, severity=0.6),
        config=AwarenessRunConfig(duration_s=24.0),
        compare_unaware=False,
    )
    arm = doc["aware"]
    assert arm["final_state"] == AwarenessState.OUT_OF_SERVICE.value
    assert arm["events"][-1]["kind"] == "out_of_service"
    out_at = arm["events"][-1]["t_s"]
    tr = arm["trace"]
    after = [
        u for t, u in zip(tr["t_s"], tr["force_applied_n"], strict=True) if t > out_at
    ]
    assert after and max(after) == 0.0
    # the self-model is the last one that qualified, not the rejected fit
    assert arm["final_self_model"] == doc["commissioning"]["self_model"]
