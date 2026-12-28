"""What a joint log tells of the life of the part on the robot: motion, stress, damage, range."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from piginot.fem.inertial_loads_3d import load_coefficients
from piginot.geometry.mesh3d import make_brick_tet4_mesh
from piginot.identify.joint_drives import JointLog, joint_log_csv, read_joint_log
from piginot.robotics import part_life_used as module
from piginot.robotics.newton_scenarios import part_arrays_from_mesh
from piginot.robotics.part_health import (
    FatigueSpec,
    FeltLoads,
    PartHealthModel,
    PartHealthSpec,
    PartMaterial,
    build_part_health_model,
    felt_pieces,
    part_health_report,
    plane_damage,
    surface_factor,
)
from piginot.robotics.part_life_used import (
    MOST_HOURS,
    PartLoads,
    derivative,
    life_spread,
    life_summary,
    noise_of,
    other_readings,
    part_loads,
    run_damage,
    run_range,
)
from piginot.robotics.rigid_body import KinematicTree
from piginot.robotics.robot_import import load_builtin_robot
from piginot.robotics.robot_model import RobotModel
from piginot.robotics.robot_runs import PART_LINK_NAME, mount_part

MESH = make_brick_tet4_mesh(60.0, 12.0, 8.0, nx=10, ny=2, nz=2)
#: A bad surface, so that a run does damage that can be counted.
ROUGH = FatigueSpec(120.0, 40.0, -0.12, source="given")
ESTIMATE = FatigueSpec.uniform_material_law(310.0, "aluminium")
ENCODER = 2.0 * math.pi / 2**16


@pytest.fixture(scope="module")
def part() -> PartHealthModel:
    return build_part_health_model(
        MESH,
        material=PartMaterial("Aluminium 6061-T6", 68_900.0, 0.33, 2700.0),
        spec=PartHealthSpec(
            allowable_von_mises_mpa=276.0, safety_factor=1.5, fatigue=ROUGH
        ),
        mount_faces=("x_min",),
        tool_faces=("x_max",),
        payload_kg=1.0,
        payload_point_mm=(60.0, 6.0, 4.0),
    )


def _with_part(robot: str, link: str) -> RobotModel:
    nodes, tets, _ = part_arrays_from_mesh(MESH)
    model, _ = mount_part(
        load_builtin_robot(robot),
        nodes_mm=nodes,
        tets=tets,
        density_kg_m3=2700.0,
        parent_link=link or None,
    )
    return model


@pytest.fixture(scope="module")
def arm() -> RobotModel:
    return _with_part("demo_arm_6dof", "")


def _swings(n: int, dt_s: float) -> tuple[Any, Any, Any, Any]:
    """Six joints that swing smoothly, with the exact speeds and accelerations."""
    t = dt_s * np.arange(n)
    w = 2.0 * math.pi * np.array([0.7, 0.9, 1.1, 1.3, 1.7, 2.1])
    size, late = np.array([0.4, 0.3, 0.3, 0.5, 0.4, 0.6]), 0.3 * np.arange(6)
    angle = np.outer(t, w) + late
    return (
        t,
        size * np.sin(angle),
        size * w * np.cos(angle),
        -size * w**2 * np.sin(angle),
    )


def _log(model: RobotModel, t: Any, q: Any, imu: Any = None) -> JointLog:
    names = [j.name for j in model.moving_joints]
    return read_joint_log(joint_log_csv(names, t, q, 0.0 * q, imu=imu))


# ---- reading ----------------------------------------------------------------------------------


def test_the_noise_of_a_log_is_found_under_its_motion() -> None:
    rng = np.random.default_rng(0)
    t = 0.002 * np.arange(4000)
    move = np.sin(2.0 * np.pi * 1.5 * t)
    white = move + rng.normal(scale=3.0e-4, size=t.size)
    counts = np.round(move / ENCODER) * ENCODER
    noise = noise_of(np.stack([white, counts, 0.0 * t], axis=1))
    assert noise[0] == pytest.approx(3.0e-4, rel=0.05)
    assert noise[1] == pytest.approx(ENCODER / math.sqrt(12.0), rel=0.35)
    assert noise[2] == 0.0


def test_a_derivative_takes_the_shortest_window_that_keeps_the_noise_out() -> None:
    t = 0.002 * np.arange(2000)
    w = 2.0 * np.pi * 2.0
    x = np.sin(w * t)
    clean = derivative(x[:, None], 0.002, 2)
    assert clean.window_s[0] == pytest.approx(0.006) and clean.quiet[0]
    rough = np.round(x / ENCODER) * ENCODER
    read = derivative(rough[:, None], 0.002, 2)
    assert read.quiet[0] and read.window_s[0] > clean.window_s[0]
    exact = -(w**2) * x
    off = np.sqrt(np.mean((read.values[50:-50, 0] - exact[50:-50]) ** 2))
    assert off < 0.1 * w**2
    twice = derivative(rough[:, None], 0.002, 2, times_longer=2.0)
    assert twice.window_s[0] == pytest.approx(2.0 * read.window_s[0], abs=0.003)
    # Noise that no window of a tenth of a second takes out is told.
    loud = x + np.random.default_rng(1).normal(scale=2.0, size=t.size)
    assert not derivative(loud[:, None], 0.002, 2).quiet[0]
    with pytest.raises(ValueError, match="samples or more"):
        derivative(x[:3, None], 0.002, 1)


def test_the_joints_of_an_arm_tell_what_the_part_felt(arm: RobotModel) -> None:
    t, q, qd, qdd = _swings(1500, 0.002)
    w, a, f = KinematicTree(arm).link_motion(q, qd, qdd, PART_LINK_NAME)
    exact = load_coefficients(w.numpy(), a.numpy(), f.numpy())
    read = part_loads(_log(arm, t, q), arm, PART_LINK_NAME)
    assert (read.uses_imu, read.noisy, read.not_logged) == ("none", (), ())
    inside = slice(20, -20)
    np.testing.assert_allclose(
        read.coefficients[inside], exact[inside], atol=0.02 * np.abs(exact).max()
    )


def test_a_joint_that_is_not_in_the_log_is_told(arm: RobotModel) -> None:
    t, q, _, _ = _swings(200, 0.002)
    names = [j.name for j in arm.moving_joints]
    some = read_joint_log(joint_log_csv(names[1:], t, q[:, 1:], 0.0 * q[:, 1:]))
    assert part_loads(some, arm, PART_LINK_NAME).not_logged == (names[0],)
    held = part_loads(some, arm, PART_LINK_NAME, held={names[0]: 0.3})
    assert held.not_logged == ()
    with pytest.raises(ValueError, match="no joints named elbow_of_nobody"):
        other = read_joint_log(
            joint_log_csv(["elbow_of_nobody"], t, q[:, :1], q[:, :1])
        )
        part_loads(other, arm, PART_LINK_NAME)


def test_a_robot_that_moves_its_base_tells_by_its_imu() -> None:
    """The part on a shin, from the base's IMU and the joints, against the free robot's motion."""
    from piginot.robotics.floating_base import free_base_model
    from piginot.robotics.rigid_body import STANDARD_GRAVITY_M_S2

    robot = _with_part("demo_biped_12dof", "left_shin_link")
    tree = KinematicTree(free_base_model(robot))
    n = 1500
    t = 0.002 * np.arange(n)
    w = 2.0 * math.pi * np.linspace(0.4, 1.6, tree.n)
    size = np.concatenate(
        [[0.05, 0.03, 0.02, 0.2, 0.1, 0.15], np.full(tree.n - 6, 0.2)]
    )
    angle = np.outer(t, w) + 0.2 * np.arange(tree.n)
    q, qd = size * np.sin(angle), size * w * np.cos(angle)
    qdd = -size * w**2 * np.sin(angle)
    turning, _, force = tree.link_motion(q, qd, qdd, robot.base_link)
    imu = (turning.numpy(), force.numpy())
    exact = load_coefficients(
        *(v.numpy() for v in tree.link_motion(q, qd, qdd, PART_LINK_NAME))
    )
    # Neither the robot's place nor its tilt is in the log, and gravity is in the force.
    assert np.linalg.norm(STANDARD_GRAVITY_M_S2) > 9.0
    read = part_loads(_log(robot, t, q[:, 6:], imu), robot, PART_LINK_NAME)
    assert read.uses_imu == "base"
    inside = slice(20, -20)
    np.testing.assert_allclose(
        read.coefficients[inside], exact[inside], atol=0.02 * np.abs(exact).max()
    )
    # An IMU on the part itself needs no joints.
    own = tree.link_motion(q, qd, qdd, PART_LINK_NAME)
    alone = part_loads(
        _log(robot, t, 0.0 * q[:, 6:], (own[0].numpy(), own[2].numpy())),
        robot,
        PART_LINK_NAME,
        imu_link=PART_LINK_NAME,
    )
    assert alone.uses_imu == "part"
    np.testing.assert_allclose(
        alone.coefficients[inside], exact[inside], atol=0.02 * np.abs(exact).max()
    )
    with pytest.raises(ValueError, match="fixed neither to the base"):
        part_loads(
            _log(robot, t, q[:, 6:], imu),
            robot,
            PART_LINK_NAME,
            imu_link="right_shin_link",
        )


# ---- stress and damage ------------------------------------------------------------------------


def _loads(n: int = 1200, dt_s: float = 0.002, seed: int = 0) -> PartLoads:
    """Loads that go up and down slowly, with a few jolts."""
    rng = np.random.default_rng(seed)
    t = dt_s * np.arange(n)
    c = np.zeros((n, 12))
    c[:, 2] = 9.8 + 25.0 * np.sin(2.0 * np.pi * 3.0 * t) * np.sin(2.0 * np.pi * 0.4 * t)
    c[:, 1] = 8.0 * np.sin(2.0 * np.pi * 5.0 * t)
    c[rng.integers(50, n - 50, 6), 2] += 60.0
    return PartLoads(dt_s, c, 0.0, (), (), "none")


def test_a_long_log_in_pieces_rings_like_step_by_step(part: PartHealthModel) -> None:
    c = _loads(300).coefficients
    f = part.basis.load_frequencies_hz
    one = FeltLoads(f)
    whole = np.concatenate([one.step(row, 0.002) for row in c])
    for size in (50_000, 37):
        pieces = np.concatenate([p for _, p in felt_pieces(c, 0.002, f, piece=size)])
        np.testing.assert_allclose(pieces, whole, atol=1e-8 * np.abs(whole).max())


def test_the_damage_is_that_of_the_part_check(part: PartHealthModel) -> None:
    loads = _loads()
    n = len(loads.coefficients)
    check = part_health_report(
        part,
        loads.coefficients,
        loads.dt_s * np.arange(n),
        dt_s=0.002,
        steps_completed=1,
    )
    run = run_damage(part, loads)
    assert run.peak_mpa == pytest.approx(check["peak"]["von_mises_mpa"], rel=1e-6)
    # Another node of the same edge, a fifth of a percent less stressed.
    assert run.damage == pytest.approx(check["fatigue"]["damage_per_step"], rel=0.03)
    assert run.softer_mount_peak_mpa == pytest.approx(
        check["evidence"]["on_a_softer_mount_mpa"], rel=1e-6
    )
    # Without other readings the log is the run itself, and nothing is added for it.
    assert (run.reading_factor, run.shock_factor) == (1.0, 1.0)
    least, most = run_range(run)
    assert least <= run.damage <= most


def test_the_fast_count_is_the_library_count() -> None:
    rng = np.random.default_rng(2)
    for n in (3, 40, 400):
        signal = rng.normal(size=n).cumsum()
        stress = np.zeros((n, 6))
        stress[:, 0] = signal
        damage, largest, _ = plane_damage(stress, ROUGH)[0]
        state, out = np.array([0.0, signal[0], signal[0]]), np.empty(n + 1)
        count = module._reversals(signal, 0.0, state, out)
        last = state[1] if state[0] < 0.0 else state[2]
        mine = module._count_damage(
            np.append(out[:count], last), 40.0, -0.12, 120.0, 0.0
        )
        assert mine[0] == pytest.approx(damage, rel=1e-9)
        assert mine[1] == pytest.approx(largest, rel=1e-12)


def test_a_slow_log_says_that_it_may_have_missed_a_shock(part: PartHealthModel) -> None:
    fast = _loads()
    others = (fast, fast)
    enough = run_damage(part, fast, others)
    assert enough.enough_hz == pytest.approx(
        2.0 * math.pi * part.basis.load_frequencies_hz.min(), rel=0.01
    )
    slow = PartLoads(0.01, fast.coefficients[::5], 0.0, (), (), "none")
    seen = run_damage(part, slow, (slow, slow))
    more = seen.enough_hz * 0.01
    assert more > 1.0
    assert seen.shock_factor == pytest.approx(more ** (1.0 / 0.12))
    assert run_range(seen)[1] > run_damage(part, fast).damage
    # A smooth motion has nothing to miss, at the same rate.
    t = 0.01 * np.arange(1000)
    c = np.zeros((1000, 12))
    c[:, 2] = 9.8 + 20.0 * np.sin(2.0 * np.pi * 0.5 * t)
    smooth = PartLoads(0.01, c, 0.0, (), (), "none")
    assert run_damage(part, smooth, (smooth, smooth)).shock_factor == 1.0


def test_the_range_from_a_log_with_noise_has_the_true_damage(
    arm: RobotModel, part: PartHealthModel
) -> None:
    t, q, qd, qdd = _swings(3000, 0.002)
    exact = load_coefficients(
        *(v.numpy() for v in KinematicTree(arm).link_motion(q, qd, qdd, PART_LINK_NAME))
    )
    truth = run_damage(part, PartLoads(0.002, exact, 0.0, (), (), "none"))
    log = _log(arm, t, np.round(q / ENCODER) * ENCODER)
    read = part_loads(log, arm, PART_LINK_NAME)
    told = run_damage(part, read, other_readings(log, arm, PART_LINK_NAME))
    least, most = run_range(told)
    assert truth.damage > 0.0
    assert least <= truth.damage <= most


# ---- how sure that is ---------------------------------------------------------------------------


def test_the_scatter_is_that_of_the_published_tests() -> None:
    law = life_spread(ESTIMATE)
    # An estimated aluminium law and a damage sum with a scatter of 0.3.
    z = 1.2815515655446004
    reach = math.exp(
        z * math.hypot(math.log(14.5) / (2.0 * z), math.sqrt(math.log(1.09)))
    )
    assert law.longer == pytest.approx(reach) and law.band == 14.5
    assert law.shorter == pytest.approx(law.surface_shorter / reach)
    assert law.surface_shorter < 0.5  # nobody said how rough the part is
    from dataclasses import replace

    known = life_spread(replace(ESTIMATE, surface_roughness_rz_um=6.3))
    assert known.surface_shorter == 1.0 and known.longer == law.longer
    measured = life_spread(FatigueSpec(470.0, 700.0, -0.09, family="steel"))
    assert measured.band == 2.09 and measured.longer < 0.5 * law.longer
    assert "Not" not in measured.basis and "2.09" in measured.basis


def test_a_rough_surface_is_weaker() -> None:
    assert surface_factor(1.0, 1000.0, "steel") == 1.0
    # FKM: (1 - 0.27 log10(200) log10(2 * 1000 / 400))^0.43
    assert surface_factor(200.0, 1000.0, "steel") == pytest.approx(
        (1.0 - 0.27 * math.log10(200.0) * math.log10(5.0)) ** 0.43
    )
    assert surface_factor(25.0, 310.0, "aluminium") < surface_factor(
        6.3, 310.0, "aluminium"
    )
    with pytest.raises(ValueError, match="known for steel and aluminium"):
        FatigueSpec(
            950.0, 1500.0, -0.1, family="titanium", surface_roughness_rz_um=10.0
        )
    with pytest.raises(ValueError, match="at most 1000"):
        surface_factor(2000.0, 310.0, "aluminium")


@pytest.mark.parametrize(
    ("damage", "most", "state"),
    [
        (1e-6, 1e-5, "fine"),
        (1e-6, 0.4, "unsure"),  # the logs leave it open, the part does not
        (0.08, 0.08, "plan"),
        (0.3, 0.3, "replace"),
        (0.0, 0.0, "fine"),
    ],
)
def test_what_to_do_follows_from_the_damage(
    damage: float, most: float, state: str
) -> None:
    life = life_summary(damage, damage, most, 100.0, shorter=0.125, longer=4.0)
    assert life["state"] == state
    low, high = life["used_range"]
    assert (low, high) == (damage / 4.0, most / 0.125)
    if damage > 0.0:
        assert life["hours_left"] == pytest.approx(min(100.0 / damage - 100.0, 1e7))
    else:
        assert life["hours_left"] == MOST_HOURS
    assert (
        life["hours_left_range"][0] <= life["hours_left"] <= life["hours_left_range"][1]
    )
