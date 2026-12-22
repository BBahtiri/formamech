"""A humanoid on its own feet: free base, floor contact, the balance QP and the stand run.

The built-in demo biped stands in for a humanoid so the tests need no download; the same code
stands an imported Unitree G1 (see docs/bring-your-own-robot.md).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from piginot.robotics.dense_qp import DenseQp
from piginot.robotics.floating_base import (
    FREE_BASE_JOINTS,
    GroundContact,
    NativeContactPlant,
    foot_contact_points,
    free_base_model,
    guess_feet,
    settle_height,
    tilt_deg,
    transform_of,
)
from piginot.robotics.humanoid_balance import (
    STAND_SCHEMA,
    Push,
    com_and_jacobian,
    drive_gains,
    leg_joints,
    stand_run,
    support_margin_m,
)
from piginot.robotics.rigid_body import DTYPE, KinematicTree
from piginot.robotics.robot_import import load_builtin_robot
from piginot.robotics.robot_model import IDENTITY, Joint, Link, RobotModel


@pytest.fixture(scope="module")
def biped() -> RobotModel:
    return load_builtin_robot("demo_biped_12dof")


def test_the_free_base_adds_six_massless_coordinates_and_keeps_the_mass(
    biped: RobotModel,
) -> None:
    free = free_base_model(biped)
    assert free.dof == biped.dof + 6
    assert [j.name for j in free.moving_joints[:6]] == list(FREE_BASE_JOINTS)
    assert free.total_mass_kg == pytest.approx(biped.total_mass_kg, rel=1e-12)
    tree = KinematicTree(free)
    assert tree.massless_bodies() == ()
    q = np.zeros(free.dof)
    q[:6] = [0.1, -0.2, 0.3, 0.4, -0.1, 0.2]
    rot, pos = tree.link_poses(q, (biped.base_link,))
    tf = transform_of(q)
    np.testing.assert_allclose(pos[0, 0].numpy(), tf.p, atol=1e-12)
    np.testing.assert_allclose(rot[0, 0].numpy(), tf.r, atol=1e-12)
    # The base moved, but nothing else about the robot did: the same CoM offset from the base.
    com, _, mass = com_and_jacobian(tree, torch.as_tensor(q, dtype=DTYPE))
    assert mass == pytest.approx(biped.total_mass_kg, rel=1e-9)
    assert np.all(np.isfinite(com.numpy()))
    assert tilt_deg(q) == pytest.approx(
        math.degrees(math.acos(math.cos(-0.1) * math.cos(0.2))), abs=1e-9
    )


def test_a_robot_with_names_like_the_free_base_is_refused(biped: RobotModel) -> None:
    clash = biped.with_link(
        Link("ground"),
        Joint("ground_joint", "fixed", biped.base_link, "ground", IDENTITY),
    )
    with pytest.raises(ValueError, match="named like the free base"):
        free_base_model(clash)


def test_feet_are_found_and_stand_on_the_lower_corners_of_their_boxes(
    biped: RobotModel,
) -> None:
    feet = guess_feet(biped)
    assert feet == ("left_ankle_roll_link", "right_ankle_roll_link")
    points = foot_contact_points(biped, feet)
    assert len(points) == 8
    zs = {round(p.point_m[2], 9) for p in points}
    assert zs == {-0.05}  # box centre -0.035 minus half of 0.03
    xs = sorted({round(p.point_m[0], 9) for p in points})
    assert xs == [-0.08, 0.14]
    with pytest.raises(ValueError, match="no collision spheres or box"):
        foot_contact_points(biped, ("left_thigh_link",))
    assert set(leg_joints(biped, feet)) == {j.name for j in biped.moving_joints}


def test_a_held_robot_dropped_on_the_floor_carries_its_weight_on_the_feet(
    biped: RobotModel,
) -> None:
    free = free_base_model(biped)
    tree = KinematicTree(free)
    points = foot_contact_points(free, guess_feet(free))
    q0 = np.zeros(free.dof)
    q0[2] = settle_height(tree, points, q0) + 0.002
    plant = NativeContactPlant(tree, points, GroundContact())
    kp, kd = drive_gains(free.dof, "stiff_hold")
    q, qd, tau = q0.copy(), np.zeros(free.dof), np.zeros(free.dof)
    for _ in range(150):
        now = plant.evaluate(q, qd)
        q, qd, state = plant.step(now, tau, 0.002, drive=(kp, kd, q0))
    weight = biped.total_mass_kg * 9.80665
    assert state.forces_n[:, 2].sum() == pytest.approx(weight, rel=0.02)
    assert np.all(state.forces_n[:, 2] >= 0.0)  # the floor only pushes
    assert float(np.abs(qd).max()) < 0.05


def test_the_dense_qp_meets_the_kkt_conditions_of_a_small_problem() -> None:
    rng = np.random.default_rng(0)
    n = 6
    l_mat = rng.normal(size=(n, n))
    p = l_mat @ l_mat.T + np.eye(n)
    q = rng.normal(size=n)
    # x_i <= 0.1 for all i, and sum(x) == 0.2
    a = np.vstack([np.eye(n), np.ones((1, n))])
    lo = np.concatenate([np.full(n, -np.inf), [0.2]])
    hi = np.concatenate([np.full(n, 0.1), [0.2]])
    res = DenseQp(eps_abs=1e-9, eps_rel=1e-9, max_iter=20000).solve(p, q, a, lo, hi)
    assert res.converged
    x, y = res.x, res.y
    assert np.all(x <= 0.1 + 1e-7)
    assert x.sum() == pytest.approx(0.2, abs=1e-7)
    np.testing.assert_allclose(p @ x + q + a.T @ y, 0.0, atol=1e-6)
    assert np.all(y[:n][x < 0.1 - 1e-6] == pytest.approx(0.0, abs=1e-6))
    with pytest.raises(ValueError, match="inconsistent"):
        DenseQp().solve(p, q, a[:, :2], lo, hi)


def test_the_support_margin_is_signed_distance_to_the_polygon_edge() -> None:
    square = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.5, 0.5]])
    assert support_margin_m(square, np.array([0.5, 0.5])) == pytest.approx(0.5)
    assert support_margin_m(square, np.array([0.9, 0.5])) == pytest.approx(0.1)
    assert support_margin_m(square, np.array([1.2, 0.5])) == pytest.approx(-0.2)
    # On a line of contacts (both feet on their toes) the CoM is at best on it.
    assert support_margin_m(square[:2], np.array([0.5, 0.3])) == pytest.approx(-0.3)
    assert support_margin_m(square[:1], np.array([0.3, 0.4])) == pytest.approx(-0.5)
    assert support_margin_m(np.zeros((0, 2)), np.array([0.0, 0.0])) == -math.inf


@pytest.fixture(scope="module")
def pushed(biped: RobotModel) -> dict[str, object]:
    return stand_run(
        biped,
        duration_s=0.8,
        push=Push("pelvis", (150.0, 0.0, 0.0), start_s=0.2, duration_s=0.1),
    )


def test_the_balance_controller_stands_through_a_push_and_beats_the_stiff_hold(
    pushed: dict[str, object],
) -> None:
    doc = pushed
    assert doc["schema"] == STAND_SCHEMA
    balance = doc["balance"]
    stiff = doc["stiff_hold"]
    assert isinstance(balance, dict) and isinstance(stiff, dict)
    assert balance["stood"] is True and balance["fell"] is None
    assert balance["final_tilt_deg"] < 1.5
    assert balance["final_tilt_deg"] < 0.5 * stiff["final_tilt_deg"]
    assert balance["peak_slip_m"] < 0.01
    assert balance["peak_torque_utilisation"] <= 1.0 + 1e-9
    qp = balance["qp"]
    assert qp["not_converged_steps"] <= qp["steps"] // 50
    series = balance["series"]
    assert any(series["pushing"]) and not series["pushing"][0]
    # Before the push the two feet carry the weight between them.
    weight = 32.6 * 9.80665
    assert sum(series["foot_normal_force_n"][10]) == pytest.approx(weight, rel=0.03)
    assert doc["push"]["impulse_n_s"] == pytest.approx(15.0)
    assert "not a validation" in str(doc["scope"])
    assert len(str(doc["receipt_sha256"])) == 64
    # The drawing leaves out the virtual base links.
    assert "ground" not in balance["final_drawing"]["links"]
    assert "pelvis" in balance["final_drawing"]["links"]


@pytest.mark.parametrize("push_n", [(0.0, 75.0), (-80.0, 60.0), (143.0, 0.0)])
def test_the_feet_stay_put_under_pushes_the_robot_can_take(
    biped: RobotModel, push_n: tuple[float, float]
) -> None:
    # Pushes like these unload one foot or both heels. The load must not swing from foot to foot.
    doc = stand_run(
        biped,
        duration_s=1.0,
        push=Push("pelvis", (*push_n, 0.0), start_s=0.1, duration_s=0.1),
        compare_stiff_hold=False,
    )
    balance = doc["balance"]
    assert balance["stood"] is True
    assert balance["peak_slip_m"] < 0.006
    assert balance["peak_foot_tilt_deg"] < 2.0


def test_a_push_far_too_strong_is_reported_as_a_fall_with_its_reason(
    biped: RobotModel,
) -> None:
    doc = stand_run(
        biped,
        duration_s=1.0,
        push=Push("pelvis", (900.0, 0.0, 0.0), start_s=0.05, duration_s=0.15),
        compare_stiff_hold=False,
    )
    balance = doc["balance"]
    assert balance["stood"] is False
    assert balance["fell"]["time_s"] < 1.0
    assert balance["fell"]["reason"]
    assert balance["steps_run"] < 500  # the run stops at the fall


def test_runs_refuse_what_they_cannot_simulate(biped: RobotModel) -> None:
    with pytest.raises(ValueError, match="dt_s"):
        stand_run(biped, dt_s=0.05)
    with pytest.raises(ValueError, match="effort_limits needs"):
        stand_run(biped, effort_limits=[10.0])
    arm = load_builtin_robot("demo_arm_6dof")
    with pytest.raises(ValueError, match="which links are the feet"):
        stand_run(arm)


def test_mujoco_as_the_plant_stands_the_same_way() -> None:
    pytest.importorskip("mujoco")
    biped = load_builtin_robot("demo_biped_12dof")
    doc = stand_run(biped, duration_s=0.4, compare_stiff_hold=False, mujoco_check=True)
    mj = doc["mujoco"]
    assert mj["plant"] == "mujoco" and mj["stood"] is True
    cmp = mj["comparison"]
    assert cmp["same_verdict"] is True
    assert cmp["max_base_gap_mm"] < 5.0
    assert cmp["max_tilt_gap_deg"] < 0.5
    assert len(mj["plant_info"]["mjcf_sha256"]) == 64


def _keys(doc: object, prefix: str = "") -> set[str]:
    out: set[str] = set()
    if isinstance(doc, dict):
        for k, v in doc.items():
            out.add(prefix + k)
            if k not in {
                "links",
                "link_rotations",
            }:  # keyed by link name, not by schema
                out |= _keys(v, prefix + k + ".")
    elif isinstance(doc, list) and doc and isinstance(doc[0], dict):
        out |= _keys(doc[0], prefix + "[].")
    return out


def test_the_workbench_fixture_has_the_fields_a_stand_run_returns(
    biped: RobotModel,
) -> None:
    """If this fails, regenerate ``humanoidStand.fixture.json`` with the call below
    (``mujoco_check=True``, and ``robot_file`` set as the harness sets it) and update
    ``HumanoidStand`` in ``frontend/workbench/src/lib/robotics.ts``."""
    import importlib.util
    import json
    from pathlib import Path

    fixture_path = (
        Path(__file__).resolve().parents[2]
        / "frontend/workbench/src/__tests__/humanoidStand.fixture.json"
    )
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    has_mujoco = importlib.util.find_spec("mujoco") is not None
    doc = stand_run(
        biped,
        duration_s=0.1,
        push=Push("pelvis", (150.0, 0.0, 0.0), 0.02, 0.05),
        mujoco_check=has_mujoco,
    )
    doc["robot_file"] = fixture["robot_file"]
    if not has_mujoco:
        fixture.pop("mujoco")
    assert _keys(doc) == _keys(fixture)
