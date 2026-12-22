"""The motors' heat over a repeated run: exact steps, steady state, verdicts."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from piginot.robotics.actuator_thermal import (
    COPPER_ALPHA_PER_K,
    CycleMap,
    HeatCycle,
    HeatQuestion,
    MotorThermal,
    continuous_torque,
    copper_loss_w_per_nm2,
    datasheet_motor,
    example_motors,
    expm_batch,
    forecast,
    heat_cycle,
    held_torque_sq,
    joint_frictions,
    joint_speed,
    motor_heat_report,
    motor_torque,
    motors_document,
    motors_from_document,
)
from piginot.robotics.drivetrain import (
    JointDrive,
    LuGreFriction,
    critically_damped_bristles,
)
from piginot.robotics.robot_import import load_builtin_robot

THETA = np.array([[60.0, 0.5, 900.0, 1.5], [20.0, 1.0, 300.0, 3.0]])
LOSS = np.array([0.03, 0.2])


def _friction(coulomb: float, viscous: float) -> LuGreFriction:
    k = 1.0e4 * coulomb
    return LuGreFriction(
        coulomb_nm=coulomb,
        static_nm=coulomb,
        stribeck_rad_s=0.05,
        viscous_nms=viscous,
        bristle_nm_per_rad=k,
        bristle_damping_nms=critically_damped_bristles(k, 0.1),
    )


def _cycle(torque: tuple[float, float] = (30.0, 8.0)) -> HeatCycle:
    """Two seconds of work and one of rest, with some friction heat."""
    sq = np.array([[t * t for t in torque]] * 20 + [[0.0, 0.0]] * 10)
    friction = np.array([[4.0, 1.0]] * 20 + [[0.0, 0.0]] * 10)
    return HeatCycle(("a", "b"), np.full(30, 0.1), sq, friction)


def _motor(joint: str, k: int = 0, **changes: Any) -> MotorThermal:
    values: dict[str, Any] = {
        "joint": joint,
        "copper_loss_w_per_nm2": float(LOSS[k]),
        "winding_j_per_k": float(THETA[k, 0]),
        "winding_housing_k_per_w": float(THETA[k, 1]),
        "housing_j_per_k": float(THETA[k, 2]),
        "housing_ambient_k_per_w": float(THETA[k, 3]),
    }
    return MotorThermal(**(values | changes))


def _report(
    cycle: HeatCycle,
    motors: list[MotorThermal],
    question: HeatQuestion | None = None,
    held: tuple[float, float] = (0.0, 0.0),
    friction: str = "fitted drive",
) -> dict[str, Any]:
    return motor_heat_report(
        cycle,
        {m.joint: m for m in motors},
        question or HeatQuestion(),
        held_sq=np.array(held),
        torque_units=["N m", "N m"],
        friction_sources={j: friction for j in cycle.joints},
    )


def test_matrix_exponentials_match_scipy() -> None:
    from scipy.linalg import expm

    rng = np.random.default_rng(0)
    m = rng.normal(0.0, 2.0, (5, 3, 3))
    np.testing.assert_allclose(expm_batch(m), [expm(a) for a in m], rtol=1e-9)
    np.testing.assert_allclose(expm_batch(np.zeros((1, 3, 3)))[0], np.eye(3))


def test_the_repeated_cycle_matches_an_ode_solver() -> None:
    cycle = _cycle()
    out = forecast(
        cycle,
        LOSS,
        THETA,
        ambient_c=30.0,
        start_c=np.array([[30.0, 30.0], [50.0, 40.0]]),
        limit_c=np.array([200.0, 200.0]),
        duration_s=300.0,
    )
    for k in range(2):
        c_w, r_wh, c_h, r_ha = THETA[k]

        def rhs(t: float, y: np.ndarray, k: int = k) -> list[float]:
            i = min(int((t % 3.0) / 0.1), 29)
            copper = LOSS[k] * cycle.torque_sq[i, k]
            copper *= 1.0 + COPPER_ALPHA_PER_K * (y[0] - 25.0)
            flow = (y[0] - y[1]) / THETA[k, 1]
            return [
                (copper - flow) / THETA[k, 0],
                (cycle.friction_w[i, k] + flow - (y[1] - 30.0) / THETA[k, 3])
                / THETA[k, 2],
            ]

        start = [30.0, 30.0] if k == 0 else [50.0, 40.0]
        sol = solve_ivp(rhs, (0.0, 300.0), start, max_step=0.05, rtol=1e-8)
        assert out.peak_c[k] == pytest.approx(sol.y[0].max(), abs=0.02)
        assert out.chart_housing_c[-1, k] == pytest.approx(sol.y[1, -1], abs=0.02)


def test_a_constant_load_settles_at_the_closed_form_and_the_continuous_torque_fits() -> (
    None
):
    limit = np.array([110.0, 110.0])
    friction = np.array([2.0, 0.5])
    hold = continuous_torque(LOSS, THETA, limit, 25.0, friction)
    cycle = HeatCycle(
        ("a", "b"), np.array([1.0]), hold[None, :] ** 2, friction[None, :]
    )
    cm = CycleMap.of(cycle, LOSS, THETA, 25.0)
    np.testing.assert_allclose(cm.peak(cm.steady_start()), limit, atol=1e-6)
    # Nothing is left of the torque when the friction alone fills the room up to the limit.
    assert continuous_torque(LOSS, THETA, limit, 25.0, np.array([60.0, 0.0]))[0] == 0.0


def test_a_heavy_load_runs_away_and_says_when() -> None:
    cycle = _cycle((400.0, 8.0))
    cm = CycleMap.of(cycle, LOSS, THETA, 25.0)
    assert cm.settles().tolist() == [False, True]
    assert math.isinf(cm.peak(cm.steady_start())[0])
    doc = _report(cycle, [_motor("a"), _motor("b", 1)])
    assert doc["verdict"] == "FAIL"
    assert doc["first_over"]["joint"] == "a"
    assert "never settle" in doc["reasons"][0]
    row = doc["joints"][0]
    assert row["state"] == "over" and row["steady_winding_c"] is None
    assert 0.0 < row["time_to_limit_s"] < 60.0


def test_time_to_limit_falls_as_the_robot_starts_warmer() -> None:
    cycle = _cycle((90.0, 8.0))
    motors = [_motor("a"), _motor("b", 1)]
    cold = _report(cycle, motors)
    warm = _report(cycle, motors, HeatQuestion(start_c={"a": (80.0, 80.0)}))
    assert cold["verdict"] == warm["verdict"] == "FAIL"
    assert warm["first_over"]["time_s"] < cold["first_over"]["time_s"]
    with pytest.raises(ValueError, match="not in the run"):
        _report(cycle, motors, HeatQuestion(start_c={"c": (80.0, 80.0)}))


def test_a_run_can_fit_a_short_job_and_fail_a_long_one() -> None:
    cycle = _cycle((90.0, 8.0))
    motors = [_motor("a"), _motor("b", 1)]
    for_ever = _report(cycle, motors)
    first = for_ever["first_over"]["time_s"]
    short = _report(cycle, motors, HeatQuestion(duration_s=0.5 * first))
    assert short["verdict"] == "PASS"
    assert short["first_over"] is None
    assert short["rest_needed"]["rest_s"] > 0.0
    assert _report(cycle, motors, HeatQuestion(duration_s=1.5 * first))["verdict"] == (
        "FAIL"
    )


def test_the_rest_it_names_is_the_shortest_that_works() -> None:
    cycle = _cycle((90.0, 8.0))
    motors = [_motor("a"), _motor("b", 1)]
    rest = _report(cycle, motors)["rest_needed"]["rest_s"]
    assert _report(cycle, motors, HeatQuestion(rest_s=1.02 * rest))["verdict"] == "PASS"
    assert _report(cycle, motors, HeatQuestion(rest_s=0.97 * rest))["verdict"] == "FAIL"
    # Holding a pose that needs too much torque leaves no rest that helps.
    held = HeatQuestion(rest_holds_pose=True)
    none = _report(cycle, motors, held, held=(90.0**2, 0.0))["rest_needed"]
    assert none["rest_s"] is None and "no rest" in none["note"]


def test_a_there_and_back_run_rests_at_its_far_end() -> None:
    t = np.linspace(0.0, 1.0, 101)
    tau = np.column_stack([10.0 + 20.0 * t])
    cycle = heat_cycle(
        ["a"],
        t,
        tau,
        np.zeros_like(tau),
        np.zeros_like(tau),
        playback="there_and_back",
    )
    assert cycle.duration_s == pytest.approx(2.0)
    rested = cycle.with_rest(5.0, np.array([900.0]))
    at = int(np.argmax(rested.dt_s))
    assert at == cycle.dt_s.size // 2
    assert rested.torque_sq[at, 0] == 900.0
    # The heat of the way back is the way there, played backwards.
    np.testing.assert_allclose(cycle.torque_sq, cycle.torque_sq[::-1], rtol=1e-12)
    mean = float((cycle.torque_sq[:, 0] * cycle.dt_s).sum() / cycle.duration_s)
    assert mean == pytest.approx(float(np.trapezoid(tau[:, 0] ** 2, t)), rel=1e-9)


def test_friction_a_simulation_leaves_out_is_added_to_the_motor_torque() -> None:
    speed = np.array([[0.5], [-0.5], [0.0]])
    tau = np.array([[10.0], [10.0], [10.0]])
    f = [_friction(2.0, 1.0)]
    measured, loss = motor_torque(tau, speed, f, "all")
    np.testing.assert_allclose(measured, tau)
    np.testing.assert_allclose(loss[:, 0], [2.5, -2.5, 0.0], atol=1e-9)
    without_coulomb, _ = motor_torque(tau, speed, f, "viscous")
    np.testing.assert_allclose(without_coulomb[:, 0], [12.0, 8.0, 10.0], atol=1e-9)
    without_any, _ = motor_torque(tau, speed, f, "none")
    np.testing.assert_allclose(without_any[:, 0], [12.5, 7.5, 10.0], atol=1e-9)
    with pytest.raises(ValueError, match="friction_in_torque"):
        motor_torque(tau, speed, f, "some")  # type: ignore[arg-type]


def test_speed_from_noisy_positions_and_the_held_torque() -> None:
    t = np.arange(1000) / 500.0
    rng = np.random.default_rng(0)
    q = np.sin(t)[:, None] + rng.normal(0.0, 1.0e-4, (1000, 1))
    error = joint_speed(t, q)[50:-50, 0] - np.cos(t)[50:-50]
    raw = np.gradient(q[:, 0], t)[50:-50] - np.cos(t)[50:-50]
    assert np.std(error) < 0.2 * np.std(raw)
    # A slowly sampled log has no room for smoothing.
    np.testing.assert_allclose(
        joint_speed(t[::50], q[::50]), np.gradient(q[::50], t[::50], axis=0)
    )
    tau = np.where(t > 1.95, 3.0, 50.0)[:, None]
    assert held_torque_sq(t, tau, last_s=0.04)[0] == pytest.approx(9.0)


def test_missing_and_made_up_motors_are_refused_not_passed() -> None:
    cycle = _cycle()
    fine = _report(cycle, [_motor("a"), _motor("b", 1)])
    assert fine["verdict"] == "PASS" and fine["rest_needed"] is None
    assert any("test flange" in w for w in fine["warnings"])
    half = _report(cycle, [_motor("a"), _motor("b", 1, housing_j_per_k=None)])
    assert half["verdict"] == "REFUSED"
    assert "no thermal values for b" in half["reasons"][0]
    assert half["joints"][1]["judged"] is False
    none = _report(cycle, [])
    assert none["verdict"] == "REFUSED" and none["series"] is None
    for source in ("example", "fitted_simulated"):
        made_up = _report(cycle, [_motor("a", source=source), _motor("b", 1)])
        assert made_up["verdict"] == "REFUSED"
        assert "made-up" in made_up["reasons"][-1]
    # A made-up motor that overheats is refused too: it is no failure of the user's robot.
    hot = _report(_cycle((400.0, 8.0)), [_motor("a", source="example"), _motor("b", 1)])
    assert hot["verdict"] == "REFUSED"


def test_a_real_motor_over_its_limit_fails_whatever_the_others_lack() -> None:
    doc = _report(_cycle((400.0, 8.0)), [_motor("a")])
    assert doc["verdict"] == "FAIL"
    assert any("no thermal values for b" in r for r in doc["reasons"])


def test_a_limit_inside_the_fitted_spread_is_refused() -> None:
    cycle = _cycle((38.0, 8.0))
    sure = tuple(tuple(1.0e-8 if i == j else 0.0 for j in range(4)) for i in range(4))
    loose = tuple(tuple(0.04 if i == j else 0.0 for j in range(4)) for i in range(4))

    def fitted(cov: Any) -> dict[str, Any]:
        return _report(
            cycle,
            [
                _motor(
                    "a", source="fitted", log_covariance=cov, hottest_logged_c=100.0
                ),
                _motor("b", 1),
            ],
        )

    tight = fitted(sure)
    assert tight["verdict"] == "PASS"
    wide = fitted(loose)
    assert wide["verdict"] == "REFUSED"
    row = wide["joints"][0]
    assert row["state"] == "too_close"
    low, high = row["peak_winding_band_c"]
    assert low < row["peak_winding_c"] < row["limit_c"] <= high
    assert "spread" in wide["reasons"][0]


def test_a_fit_used_far_beyond_its_log_says_so() -> None:
    cov = tuple(tuple(1.0e-8 if i == j else 0.0 for j in range(4)) for i in range(4))
    motor = _motor("a", source="fitted", log_covariance=cov, hottest_logged_c=40.0)
    doc = _report(_cycle((38.0, 8.0)), [motor, _motor("b", 1)])
    assert any("extrapolated" in w for w in doc["warnings"])


def test_no_known_friction_is_said() -> None:
    doc = _report(_cycle(), [_motor("a"), _motor("b", 1)], friction="none")
    assert any("no friction is known for a, b" in w for w in doc["warnings"])


def test_datasheet_values_give_the_copper_loss_and_the_capacities() -> None:
    assert copper_loss_w_per_nm2(0.5, 0.1, 100.0) == pytest.approx(0.005)
    sheet = {
        "winding_resistance_ohm": 0.5,
        "torque_constant_nm_per_a": 0.1,
        "gear_ratio": 100.0,
        "winding_housing_k_per_w": 0.5,
        "housing_ambient_k_per_w": 2.0,
        "winding_time_constant_s": 30.0,
        "housing_time_constant_s": 1200.0,
        "max_winding_c": 155.0,
    }
    m = datasheet_motor("a", sheet)
    assert m.thermal == pytest.approx((60.0, 0.5, 600.0, 2.0))
    assert m.copper_loss_w_per_nm2 == pytest.approx(0.005)
    assert m.max_winding_c == 155.0
    direct = datasheet_motor("a", {"copper_loss_w_per_nm2": 0.005})
    assert direct.thermal is None
    for wrong, message in (
        ({"gear_ratio": 100.0}, "winding_resistance_ohm, torque_constant_nm_per_a"),
        ({**sheet, "copper_loss_w_per_nm2": 0.1}, "twice"),
        ({**sheet, "winding_j_per_k": 60.0}, "not both"),
        (
            {"copper_loss_w_per_nm2": 0.1, "housing_time_constant_s": 900.0},
            "needs housing_ambient_k_per_w",
        ),
        ({"copper_loss_w_per_nm2": -1.0}, "positive"),
    ):
        with pytest.raises(ValueError, match=message):
            datasheet_motor("a", wrong)


def test_the_motors_document_round_trips() -> None:
    cov = tuple(tuple(0.01 * (i == j) for j in range(4)) for i in range(4))
    motors = [
        _motor("a", source="fitted", log_covariance=cov, hottest_logged_c=70.0),
        _motor("b", 1, housing_j_per_k=None),
    ]
    assert motors_from_document(motors_document("r", motors)) == motors
    with pytest.raises(ValueError, match="expected schema"):
        motors_from_document({"schema": "other", "motors": []})
    with pytest.raises(ValueError, match="source"):
        MotorThermal.from_document({**motors[0].document(), "source": "guess"})


def test_example_motors_hold_a_third_of_the_effort_limit() -> None:
    robot = load_builtin_robot("demo_arm_6dof")
    motors = example_motors(robot)
    assert [m.joint for m in motors] == [j.name for j in robot.moving_joints]
    assert all(m.made_up for m in motors)
    theta = np.array([m.thermal for m in motors])
    hold = continuous_torque(
        np.array([m.copper_loss_w_per_nm2 for m in motors]),
        theta,
        np.array([m.max_winding_c for m in motors]),
        25.0,
        np.zeros(len(motors)),
    )
    efforts = np.array([j.effort_limit for j in robot.moving_joints], dtype=float)
    np.testing.assert_allclose(hold, efforts / 3.0, rtol=1e-9)


def test_friction_comes_from_the_fitted_drive_where_there_is_one() -> None:
    robot = load_builtin_robot("demo_arm_6dof")
    drive = JointDrive("elbow", rotor_inertia_kgm2=0.1, friction=_friction(3.0, 0.2))
    out = joint_frictions(robot, [drive])
    assert out["elbow"][1] == "fitted drive"
    assert out["elbow"][0].coulomb_nm == 3.0
    joint = next(j for j in robot.moving_joints if j.name == "shoulder_pan")
    friction, source = out["shoulder_pan"]
    assert source == "robot file"
    assert (
        friction.coulomb_nm == joint.friction and friction.viscous_nms == joint.damping
    )


@pytest.mark.parametrize(
    "bad",
    [
        {"duration_s": 0.0},
        {"ambient_c": 500.0},
        {"margin_k": -1.0},
        {"rest_s": -1.0},
    ],
)
def test_impossible_questions_are_refused(bad: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        HeatQuestion(**bad)  # type: ignore[arg-type]


def test_a_limit_below_the_air_is_an_error() -> None:
    with pytest.raises(ValueError, match="not above the ambient"):
        _report(
            _cycle(),
            [_motor("a", max_winding_c=50.0)],
            HeatQuestion(ambient_c=45.0),
        )
