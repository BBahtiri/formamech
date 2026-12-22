"""The motors' thermal values from a warm-up log: known answers, verdicts, refusals."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from piginot.identify.contracts import ObservationError
from piginot.identify.joint_drives import JointLog, joint_log_csv, read_joint_log
from piginot.identify.motor_thermal import (
    WarmUpPlan,
    identify_motor_thermal,
    simulate_warm_up,
)
from piginot.robotics.actuator_thermal import (
    THERMAL_NAMES,
    MotorThermal,
    heat_cycle,
    motor_torque,
)
from piginot.robotics.drivetrain import LuGreFriction, critically_damped_bristles

FRICTION = LuGreFriction(
    coulomb_nm=2.0,
    static_nm=2.0,
    stribeck_rad_s=0.05,
    viscous_nms=1.0,
    bristle_nm_per_rad=2.0e4,
    bristle_damping_nms=critically_damped_bristles(2.0e4, 0.1),
)
TRUE = MotorThermal(
    joint="a",
    copper_loss_w_per_nm2=0.03,
    winding_j_per_k=60.0,
    winding_housing_k_per_w=0.5,
    housing_j_per_k=600.0,
    housing_ambient_k_per_w=1.5,
    source="example",
)
SHORT = WarmUpPlan(work_s=1500.0, cool_s=700.0, block_s=240.0, pause_s=60.0)


def _bare(motor: MotorThermal, keep: tuple[str, ...] = ()) -> MotorThermal:
    return replace(motor, **{n: None for n in THERMAL_NAMES if n not in keep})


def _warm_up(plan: WarmUpPlan = SHORT, load: float = 35.0) -> JointLog:
    t = np.linspace(0.0, 2.0, 201)
    q = 0.5 * (1.0 - np.cos(0.5 * math.pi * t))[:, None]
    speed = np.gradient(q, t, axis=0)
    tau, friction = motor_torque(
        np.full_like(q, load) + 5.0 * q, speed, [FRICTION], "viscous"
    )
    cycle = heat_cycle(["a"], t, tau, friction, speed, playback="there_and_back")
    text, times, winding = simulate_warm_up(
        cycle,
        t,
        q,
        tau,
        friction,
        [TRUE],
        plan,
        ambient_c=22.0,
        kinds=["revolute"],
        note={"source": "test"},
    )
    assert winding.shape == (times.size, 1)
    return read_joint_log(text)


@pytest.fixture(scope="module")
def log() -> JointLog:
    return _warm_up()


def _fit(
    log: JointLog, motor: MotorThermal | None = None, **kwargs: Any
) -> tuple[dict[str, Any], list[MotorThermal]]:
    motors = {"a": _bare(TRUE) if motor is None else motor}
    return identify_motor_thermal(log, motors, {"a": FRICTION}, **kwargs)


def test_the_log_carries_temperatures_and_its_own_note(log: JointLog) -> None:
    assert log.note == {"source": "test"}
    assert set(log.winding_c) == {"a"} and not log.housing_c
    assert log.ambient_c is not None
    assert log.document()["temperatures"] == {
        "winding": ["a"],
        "housing": [],
        "ambient": True,
    }
    assert log.sample_rate_hz == pytest.approx(10.0)


def test_recovers_the_known_motor_within_its_stated_spread(log: JointLog) -> None:
    report, fitted = _fit(log)
    row = report["joints"][0]
    assert report["verdict"] == row["verdict"] == "IDENTIFIED"
    assert report["identified_joints"] == ["a"]
    for name, true in zip(THERMAL_NAMES, TRUE.thermal or (), strict=True):
        got = row["estimate"][name]
        assert got["value"] == pytest.approx(true, rel=0.05)
        assert abs(got["value"] - true) < 4.0 * got["std"]
    assert row["fit_rms_k"] < 0.3
    assert len(row["preview"]["time_s"]) == len(row["preview"]["winding_model_c"])
    motor = fitted[0]
    assert (
        motor.source == "fitted"
        and motor.fit_receipt_sha256 == (report["receipt_sha256"])
    )
    assert motor.log_covariance is not None
    assert report["experimental_validation"] is False


def test_a_fit_to_a_simulated_log_is_marked_as_one(log: JointLog) -> None:
    report, fitted = _fit(log, simulated=True)
    assert report["simulated_log"] is True
    assert fitted[0].source == "fitted_simulated" and fitted[0].made_up


def test_a_second_log_checks_the_fit(log: JointLog) -> None:
    other = _warm_up(replace(SHORT, work_s=600.0, cool_s=300.0, seed=5), load=30.0)
    report, _ = _fit(log, validation_log=other)
    check = report["joints"][0]["validation"]
    assert check["rms_k"] < 0.5
    assert check["samples"] > 100
    # A motor of twice the copper loss does not predict it.
    wrong = _bare(replace(TRUE, copper_loss_w_per_nm2=0.03))
    hot = replace(other, tau=1.4 * other.tau)
    report, _ = _fit(log, wrong, validation_log=hot)
    assert report["joints"][0]["validation"]["rms_k"] > 3.0


def test_with_only_the_housing_measured_the_winding_comes_from_the_datasheet() -> None:
    housing = _warm_up(replace(SHORT, measure=("housing",)))
    report, fitted = _fit(housing)
    assert report["verdict"] == "REFUSED" and not fitted
    assert "only the housing is measured" in report["reasons"][0]
    known = _bare(TRUE, ("winding_j_per_k", "winding_housing_k_per_w"))
    report, fitted = _fit(housing, known)
    row = report["joints"][0]
    assert row["verdict"] == "IDENTIFIED"
    assert row["estimate"]["winding_j_per_k"]["fitted"] is False
    assert row["estimate"]["housing_j_per_k"]["value"] == pytest.approx(600.0, rel=0.05)
    assert fitted[0].winding_housing_k_per_w == 0.5


def test_a_log_without_pauses_does_not_fix_the_winding() -> None:
    steady = _warm_up(
        WarmUpPlan(work_s=900.0, cool_s=0.0, block_s=900.0, pause_s=0.0, noise_k=1.0)
    )
    report, fitted = _fit(steady)
    assert report["verdict"] == "AMBIGUOUS" and not fitted
    assert any("cool-down" in r or "step between" in r for r in report["reasons"])


def test_logs_that_cannot_answer_are_refused(log: JointLog) -> None:
    report, _ = _fit(
        replace(log, tau=0.1 * log.tau, winding_c={"a": 22.0 + 0 * log.time_s})
    )
    assert report["verdict"] == "REFUSED"
    assert "at least 8 K" in report["reasons"][0]
    report, _ = identify_motor_thermal(log, {}, {"a": FRICTION})
    assert "no copper loss" in report["reasons"][0]
    with pytest.raises(ObservationError, match="no temperatures"):
        _fit(replace(log, winding_c={}))
    with pytest.raises(ObservationError, match="no ambient_c column"):
        _fit(replace(log, ambient_c=None))
    with pytest.raises(ObservationError, match="log at least 10 min"):
        _fit(replace(log, time_s=log.time_s / 10.0))
    with pytest.raises(ObservationError, match="at least 5 Hz"):
        _fit(replace(log, time_s=log.time_s * 10.0))
    with pytest.raises(ObservationError, match="has no joint b"):
        _fit(log, joints=["b"])


def test_the_air_temperature_can_be_given_as_a_number(log: JointLog) -> None:
    report, _ = _fit(replace(log, ambient_c=None), ambient_c=22.0)
    assert report["verdict"] == "IDENTIFIED"


def test_the_reader_names_a_wrong_temperature_unit_and_a_broken_note() -> None:
    t = np.arange(10) / 10.0
    x = np.zeros((10, 1))
    good = joint_log_csv(["a"], t, x, x, winding_c={"a": t}, ambient_c=t, note={"k": 1})
    assert read_joint_log(good).note == {"k": 1}
    with pytest.raises(ObservationError, match="not one of c"):
        read_joint_log(good.replace("winding_a_c", "winding_a_f"))
    with pytest.raises(ObservationError, match="appears twice"):
        read_joint_log(good.replace("winding_a_c", "ambient_c"))
    with pytest.raises(ObservationError, match="first line cannot be read"):
        read_joint_log(good.replace('{"k": 1}', "{k: 1"))
    with pytest.raises(ObservationError, match="JSON object"):
        read_joint_log(good.replace('{"k": 1}', "[1]"))


def _fast_motion(jump: float) -> dict[str, Any]:
    """The fit to a 1 s motion logged at 10 Hz, whose torque jumps every 40 ms."""
    rng = np.random.default_rng(3)
    t = np.linspace(0.0, 1.0, 101)
    q = 1.0 - np.cos(math.pi * t)[:, None]
    speed = np.gradient(q, t, axis=0)
    jumps = 30.0 + jump * np.repeat(rng.normal(0.0, 1.0, 26), 4)[:101, None]
    tau, friction = motor_torque(jumps, speed, [FRICTION], "viscous")
    cycle = heat_cycle(["a"], t, tau, friction, speed, playback="there_and_back")
    text, _, _ = simulate_warm_up(
        cycle,
        t,
        q,
        tau,
        friction,
        [TRUE],
        SHORT,
        ambient_c=22.0,
        kinds=["revolute"],
        note={},
    )
    row: dict[str, Any] = _fit(read_joint_log(text))[0]["joints"][0]
    return row


def test_a_fast_motion_stays_within_the_stated_spread() -> None:
    row = _fast_motion(6.0)
    assert row["verdict"] == "IDENTIFIED", row["reasons"]
    for name, true in zip(THERMAL_NAMES, TRUE.thermal or (), strict=True):
        got = row["estimate"][name]
        assert abs(got["value"] - true) < 3.0 * got["std"], name


def test_torque_that_jumps_faster_than_the_log_asks_for_a_faster_log() -> None:
    row = _fast_motion(25.0)
    assert row["verdict"] == "AMBIGUOUS"
    assert any("so log faster" in r for r in row["reasons"]), row["reasons"]
