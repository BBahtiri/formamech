"""The band of robots that could be the real one, and a log held against it."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from piginot.identify.joint_drives import JointLog, joint_log_csv, read_joint_log
from piginot.robotics import run_band as rb
from piginot.robotics.rigid_body import KinematicTree
from piginot.robotics.robot_import import parse_urdf
from piginot.robotics.robot_model import RobotModel

POINT_M = (0.0, 0.0, -0.05)
LIMITS = np.array([400.0, 90.0, 40.0])


def _link(name: str, kg: float, down: float) -> str:
    i = kg * down * down / 3.0 + 1.0e-3
    return f"""<link name="{name}"><inertial><origin xyz="0 0 {-down}"/><mass value="{kg}"/>
    <inertia ixx="{i}" iyy="{i}" izz="1e-3" ixy="0" ixz="0" iyz="0"/></inertial></link>"""


def _joint(name: str, kind: str, parent: str, child: str, at: float, k: int) -> str:
    axis = "1 0 0" if kind == "prismatic" else "0 1 0"
    return f"""<joint name="{name}" type="{kind}"><parent link="{parent}"/><child link="{child}"/>
    <origin xyz="0 0 {-at}"/><axis xyz="{axis}"/>
    <limit lower="-3" upper="3" effort="{LIMITS[k]}" velocity="4"/>
    <dynamics friction="{0.05 * LIMITS[k]}" damping="{0.02 * LIMITS[k]}"/></joint>"""


@pytest.fixture(scope="module")
def model() -> RobotModel:
    """Two hinges that hang from a slider: metres and radians in one robot."""
    urdf = f"""<robot name="hanging"><link name="base"/>
    {_link("cart", 8.0, 0.02)}{_link("upper", 4.0, 0.2)}{_link("lower", 2.0, 0.15)}
    {_joint("rail", "prismatic", "base", "cart", 0.0, 0)}
    {_joint("shoulder", "revolute", "cart", "upper", 0.0, 1)}
    {_joint("elbow", "revolute", "upper", "lower", 0.4, 2)}</robot>"""
    read = parse_urdf(urdf.encode())
    return replace(read, joints=tuple(replace(j, armature=0.05) for j in read.joints))


def _run(model: RobotModel, spread: rb.Spread | None = None) -> rb.PlannedRun:
    joints = model.moving_joints
    t = np.linspace(0.0, 1.2, 61)
    s = np.clip(t, 0.0, 1.0)
    way = s**3 * (10.0 - 15.0 * s + 6.0 * s**2)
    start, end = np.array([0.0, 0.3, 0.9]), np.array([0.5, 1.2, 0.1])
    return rb.PlannedRun(
        tree=KinematicTree(model, payload_link="lower", payload_point_m=POINT_M),
        tool="lower",
        point_m=POINT_M,
        time_s=t,
        path=start + way[:, None] * (end - start),
        payload_kg=3.0,
        limits=LIMITS,
        speed_limits=np.array([4.0, 4.0, math.inf]),
        spread=spread
        or rb.Spread(
            rb.PerJoint.about([j.friction for j in joints], 0.3),
            rb.PerJoint.about([j.damping for j in joints], 0.3),
            rb.PerJoint.about([j.armature for j in joints], 0.1),
            mass_share=0.05,
            centre_m=0.005,
            payload_kg=(2.85, 3.15),
            servo_share=0.5,
        ),
    )


@pytest.fixture(scope="module")
def band(model: RobotModel) -> rb.Band:
    return rb.band_of(_run(model), count=60, level=0.9, seed=1)


def _logged(band: rb.Band, robots: rb.Robots, *, noise: float = 0.002) -> JointLog:
    """What this robot's log of the planned run would be."""
    run = band.run
    did = rb.drive(
        run.tree,
        robots,
        band.path,
        band.dt_s,
        limits=run.limits,
        payload_kg=run.payload_kg,
    )
    rng = np.random.default_rng(5)
    names = [j.name for j in run.tree.model.moving_joints]
    text = joint_log_csv(
        names,
        band.dt_s * np.arange(len(band.path)),
        did.q[0] + rng.normal(0.0, 1.0e-5, did.q[0].shape),
        did.tau[0] + rng.normal(0.0, noise, did.tau[0].shape) * run.limits,
    )
    return read_joint_log(text)


def test_many_robots_at_once_move_like_each_one_built_from_its_own_file(
    model: RobotModel,
) -> None:
    run = _run(model)
    robots = rb.draw_robots(model, run.spread, 4, np.random.default_rng(0))
    q, qd = run.path[[10, 25, 30, 50]], np.array([[0.4, -1.0, 2.0]] * 4)
    push = np.array([[30.0, 12.0, -4.0]] * 4)
    many = robots.of(run.tree).forward_dynamics(
        q, qd, push, payload_kg=robots.payload_kg
    )
    bodies = [j.child for j in model.moving_joints]
    for k in range(4):

        def real(link: Any, k: int = k) -> Any:
            if link.name not in bodies:
                return link
            i, own = bodies.index(link.name), link.inertial
            f = float(robots.mass_factor[k, i])
            return replace(
                link,
                inertial=replace(
                    own,
                    mass_kg=f * own.mass_kg,
                    com_m=tuple(np.asarray(own.com_m) + robots.centre_m[k, i]),
                    inertia_kg_m2=tuple(
                        tuple(f * v for v in row) for row in own.inertia_kg_m2
                    ),
                ),
            )

        drives = {
            j.name: {
                "friction": float(robots.coulomb[k, i]),
                "damping": float(robots.viscous[k, i]),
                "armature": float(robots.rotor[k, i]),
            }
            for i, j in enumerate(model.moving_joints)
        }
        own = replace(
            model,
            links=tuple(real(link) for link in model.links),
            joints=tuple(replace(j, **drives.get(j.name, {})) for j in model.joints),
        )
        alone = KinematicTree(own, payload_link="lower", payload_point_m=POINT_M)
        kg = float(robots.payload_kg[k])
        want = alone.forward_dynamics(
            q[k : k + 1], qd[k : k + 1], push[k : k + 1], payload_kg=kg
        )
        assert many[k].numpy() == pytest.approx(want[0].numpy(), rel=1e-9)
        one = robots.of(run.tree, k)
        got = one.forward_dynamics(
            q[k : k + 1], qd[k : k + 1], push[k : k + 1], payload_kg=kg
        )
        assert got[0].numpy() == pytest.approx(want[0].numpy(), rel=1e-9)


def test_a_group_is_driven_like_each_robot_alone(model: RobotModel) -> None:
    run = _run(model)
    robots = rb.draw_robots(model, run.spread, 3, np.random.default_rng(2))
    dt, path = run.ticks()

    def go(some: rb.Robots) -> rb.Driven:
        return rb.drive(run.tree, some, path, dt, limits=run.limits, payload_kg=3.0)

    together, alone = go(robots), go(robots.first(1))
    assert together.q[0] == pytest.approx(alone.q[0], abs=1e-10)
    assert together.tau[0] == pytest.approx(alone.tau[0], abs=1e-7)
    # The robot of the model follows its own plan: its servo knows everything about it.
    frictionless = replace(
        rb.as_modelled(model, 3.0),
        coulomb=np.zeros((1, 3)),
        viscous=np.array([[j.damping for j in model.moving_joints]]),
    )
    assert go(frictionless).q[0] == pytest.approx(path, abs=2e-4)


def test_the_band_holds_the_share_it_promises_for_any_distribution() -> None:
    rng = np.random.default_rng(0)

    def runs(count: int) -> Any:
        steps = rng.exponential(1.0, (count, 40, 2)) * rng.lognormal(
            0, 1, (count, 1, 1)
        )
        return np.cumsum(steps, axis=1)

    inside, near = [], []
    for _ in range(60):
        some, more = runs(60), runs(200)
        band = rb.tube(some, 0.9)
        inside.append(float((band.use(more).max(axis=(1, 2)) <= 1.0).mean()))
        most = rb.reach(some[:, :, 0], 0.9)
        near.append(float((more[:, :, 0] <= most).all(axis=1).mean()))
        assert (more[:, :, 0].max(axis=1) <= most.max()).mean() >= near[-1]
    # Exactly 28/31 = 0.903 on average when 30 robots fix the width.
    assert np.mean(inside) == pytest.approx(28.0 / 31.0, abs=0.025)
    assert np.mean(near) == pytest.approx(28.0 / 31.0, abs=0.025)
    with pytest.raises(ValueError, match="too few"):
        rb.tube(runs(60), 0.99)


def test_a_joint_that_no_shaping_robot_moves_does_not_widen_every_band(
    model: RobotModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    usual = rb.draw_robots

    def few_move(*args: Any) -> rb.Robots:
        # Friction holds the elbow in every robot but the last five, none of which shapes the band.
        robots = usual(*args)
        robots.coulomb[:, 2] = 10.0 * LIMITS[2]
        robots.coulomb[-5:, 2] = 0.0
        return robots

    monkeypatch.setattr(rb, "draw_robots", few_move)
    band = rb.band_of(_run(model), count=60, level=0.9, seed=1)

    for row in band.document["series"]["joints"]:
        wide = np.subtract(row["off"]["high"], row["off"]["low"])
        # In mm for the rail, in degrees for the hinges. The run moves them 500 mm and 52 deg.
        assert wide.max() < (200.0 if row["unit"] == "mm" else 110.0), row["joint"]
    held = [{"joint": "elbow", "robots": 55, "apart": True}]
    assert band.document["held_still"] == held


def test_a_signal_that_stands_apart_does_not_set_the_width() -> None:
    rng = np.random.default_rng(0)
    runs = rng.normal(0.0, 1.0, (40, 30, 2))
    runs[:, :, 1] = 0.0
    runs[-3:, :, 1] = 5.0  # no robot of the first half moves the second signal

    together = rb.tube(runs, 0.9)
    apart = rb.tube(runs, 0.9, apart=np.array([False, True]))

    assert together.half[:, 0].max() > 1.0e9
    assert apart.half[:, 0].max() < 20.0
    assert apart.half[:, 1] == pytest.approx(5.0)


def test_a_band_wider_than_a_joint_can_move_is_refused(model: RobotModel) -> None:
    run = _run(model)
    path = run.ticks()[1]
    q = path + np.random.default_rng(0).normal(0.0, 1.0e-3, (40, *path.shape))
    q[-10:, :, 2] += 30.0  # robots that end up where no joint of this robot can be

    with pytest.raises(ValueError, match="no band can be given"):
        rb._bands(run, path, rb.Driven(0.01, q, q, q), 0.9)


def test_a_late_tool_is_on_its_path_and_one_beside_it_is_not() -> None:
    x = np.linspace(0.0, 1.0, 101)
    way = np.column_stack([x, 0.0 * x, 0.0 * x])
    late = np.column_stack([np.maximum(x - 0.045, 0.0), 0.0 * x, 0.0 * x])
    assert rb.off_the_path(late, way, 10) == pytest.approx(0.0, abs=1e-12)
    # Three ticks of reach are too few for one that is 4.5 ticks late.
    assert rb.off_the_path(late, way, 3)[60] == pytest.approx(0.015)
    beside = way + np.array([0.0, 0.003, 0.004])
    both = rb.off_the_path(np.stack([late, beside]), way, 10)
    assert both[1] == pytest.approx(0.005)


def test_none_of_200_still_leaves_a_share() -> None:
    assert rb.at_most_share(0, 200) == pytest.approx(1.0 - 0.05 ** (1 / 200))
    assert rb.at_most_share(200, 200) == 1.0
    assert rb.at_most_share(5, 200) > 5 / 200
    assert rb.most_of(np.arange(1.0, 100.0), 0.9) == 90.0


def test_the_report_says_how_far_how_close_to_the_limits_and_in_which_units(
    band: rb.Band,
) -> None:
    doc = band.document
    tool = doc["tool"]
    assert 0.0 < tool["expected_off_mm"] < tool["most_off_mm"] < 50.0
    # What the report states is the highest point of what the chart shows.
    shown = np.array(doc["series"]["tool_off_mm"]["most"])
    assert shown.max() == pytest.approx(tool["most_off_mm"], abs=1e-3)
    torque, speed = doc["limits"]["joint_torque"], doc["limits"]["joint_speed"]
    assert torque["over"] == 0 and torque["robots"] == 60
    assert torque["over_at_most"] == pytest.approx(rb.at_most_share(0, 60), abs=1e-4)
    # The shoulder's top speed is 1.875 times 0.9 rad in 1 s, of 4 rad/s.
    assert speed["by"] == "shoulder"
    assert speed["expected"] == pytest.approx(1.875 * 0.9 / 4.0, rel=0.05)
    units = [(j["unit"], j["torque_unit"]) for j in doc["series"]["joints"]]
    assert units == [("mm", "N"), ("deg", "N m"), ("deg", "N m")]
    for joint in doc["series"]["joints"]:
        low, model, high = (
            np.array(joint["torque"][k]) for k in ("low", "model", "high")
        )
        assert ((low <= model) & (model <= high)).all()
    assert doc["schema"] == rb.RUN_BAND_SCHEMA and "not in the band" in doc["scope"]
    assert "7 recorded motions of a real SO-101 arm it held in none" in doc["scope"]


def test_the_only_unknown_is_the_one_that_makes_the_band_wide(
    model: RobotModel,
) -> None:
    known = rb.PerJoint.about
    joints = model.moving_joints
    only_payload = rb.Spread(
        known([j.friction for j in joints], 0.0),
        known([j.damping for j in joints], 0.0),
        known([j.armature for j in joints], 0.0),
        mass_share=0.0,
        centre_m=0.0,
        payload_kg=(2.0, 4.0),
        servo_share=0.0,
    )
    doc = rb.band_of(_run(model, only_payload), count=40, level=0.9, seed=0).document
    share = {r["what"]: r["narrower_share"] for r in doc["makes_it_wide"]}
    assert doc["makes_it_wide"][0]["what"] == rb.PAYLOAD
    assert share.pop(rb.PAYLOAD) == pytest.approx(1.0)
    assert set(share) == set(rb.CAUSES) - {rb.PAYLOAD}
    assert all(v == pytest.approx(0.0, abs=1e-6) for v in share.values())


def test_a_fitted_value_is_drawn_from_its_fit_and_none_is_below_zero() -> None:
    value = rb.PerJoint(
        np.array([1.0, 1.0]), np.array([0.6, 0.6]), np.array([True, False])
    )
    drawn = value.draw(4000, np.random.default_rng(0))
    assert drawn.min() == 0.0
    assert drawn[:, 0].max() > 2.0 and drawn[:, 1].max() <= 1.6
    assert np.median(drawn, axis=0) == pytest.approx([1.0, 1.0], abs=0.04)


def test_logs_of_such_robots_fit(band: rb.Band) -> None:
    more = rb.draw_robots(
        band.run.tree.model, band.run.spread, 20, np.random.default_rng(9)
    )
    fit = 0
    for k in range(20):
        one = rb._each(lambda f, k=k: getattr(more, f)[k : k + 1])  # type: ignore[misc]
        said = rb.check_log(band, _logged(band, one))
        assert said["motion"]["follows_the_plan"]
        assert said["motion"]["starts_at_s"] == pytest.approx(0.0, abs=0.05)
        if said["fits"]:
            fit += 1
            assert said["explained_by"] == [] and said["outside_share_left"] is None
    assert fit >= 0.9 * 20


def test_a_payload_that_is_too_heavy_is_found_and_weighed(band: rb.Band) -> None:
    real = rb.as_modelled(band.run.tree.model, 4.5)
    said = rb.check_log(band, _logged(band, real))
    assert not said["fits"]
    first = said["explained_by"][0]
    assert first["what"] == rb.PAYLOAD and first["joint"] is None
    assert first["more_kg"] == pytest.approx(1.5, abs=0.25)
    assert "heavier than the robot expects" in first["text"]
    assert said["outside_share_left"] <= rb.STRAY_SHARE
    worst = max(said["joints"], key=lambda j: j["outside_share"])
    assert worst["first_outside_s"] is not None


@pytest.mark.parametrize(("joint", "unit"), [(0, "N"), (2, "N m")])
def test_a_joint_that_rubs_is_named(band: rb.Band, joint: int, unit: str) -> None:
    model = band.run.tree.model
    real = rb.as_modelled(model, 3.0)
    coulomb = real.coulomb.copy()
    extra = 0.15 * LIMITS[joint]
    coulomb[0, joint] += extra
    said = rb.check_log(band, _logged(band, replace(real, coulomb=coulomb)))
    assert not said["fits"]
    first = said["explained_by"][0]
    assert (first["what"], first["joint"]) == (
        rb.FRICTION,
        model.moving_joints[joint].name,
    )
    assert first["more_dry"] == pytest.approx(extra, rel=0.35)
    assert f" {unit} harder than expected" in first["text"]


def test_a_log_of_another_motion_is_judged_by_its_torque_alone(
    band: rb.Band, model: RobotModel
) -> None:
    other = replace(band, path=band.path[::-1] + np.array([0.5, 0.0, 0.6]))
    said = rb.check_log(band, _logged(other, rb.as_modelled(model, 3.0)))
    assert said["fits"]
    assert said["motion"] == {
        "follows_the_plan": False,
        "starts_at_s": None,
        "most_off_mm": None,
    }


def test_what_cannot_be_answered_is_refused_with_a_reason(
    band: rb.Band, model: RobotModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _run(model)
    with pytest.raises(ValueError, match="take fewer robots, or a shorter run"):
        rb.band_of(run, count=40, level=0.9, seed=0, stop_at=0.0)
    log = _logged(band, rb.as_modelled(model, 3.0))
    without = JointLog(log.joints[:2], log.time_s, log.q[:, :2], log.tau[:, :2])
    with pytest.raises(ValueError, match="no column for elbow"):
        rb.check_log(band, without)
    monkeypatch.setattr(rb, "_MOST_VALUES", 1000)
    with pytest.raises(ValueError, match="too long for 40 robots"):
        rb.band_of(run, count=40, level=0.9, seed=0)
