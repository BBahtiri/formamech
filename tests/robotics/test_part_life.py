"""The part on a walking robot over many walks: what is drawn, what adds up, and what it says."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from piginot.geometry.mesh3d import make_brick_tet4_mesh
from piginot.robotics import part_life as module
from piginot.robotics.humanoid_walk import GaitSpec
from piginot.robotics.newton_scenarios import part_arrays_from_mesh
from piginot.robotics.part_health import (
    FatigueSpec,
    PartHealthModel,
    PartHealthSpec,
    PartMaterial,
    build_part_health_models,
    felt_loads,
    plane_damage,
)
from piginot.robotics.part_life import (
    PART_LIFE_SCHEMA,
    DrawnWalk,
    PartWithPayload,
    WalkRanges,
    draw_walks,
    middle_walk,
    part_life,
    payloads_to_solve,
)
from piginot.robotics.robot_import import load_builtin_robot
from piginot.robotics.robot_model import RobotModel
from piginot.robotics.robot_runs import PART_LINK_NAME, mount_part

MESH = make_brick_tet4_mesh(60.0, 12.0, 8.0, nx=10, ny=2, nz=2)
AL = PartMaterial("Aluminium 6061-T6", 68_900.0, 0.33, 2700.0)
#: A bad surface, so that the walks do damage that can be counted.
ROUGH = FatigueSpec(120.0, 40.0, -0.12, source="given")
TIP = (60.0, 6.0, 4.0)
RANGES = WalkRanges(
    payload_kg=(0.0, 1.5),
    step_length_m=(0.04, 0.08),
    single_support_s=(0.5, 0.7),
    push_n=80.0,
    push_link="pelvis",
)


def _parts(*payloads_kg: float, at_mm: Any = TIP) -> tuple[PartHealthModel, ...]:
    return build_part_health_models(
        MESH,
        material=AL,
        spec=PartHealthSpec(
            allowable_von_mises_mpa=276.0,
            safety_factor=1.5,
            fatigue=ROUGH,
            stop_when_overstressed=False,
        ),
        mount_faces=("x_min",),
        tool_faces=("x_max",),
        payloads_kg=payloads_kg,
        payload_point_mm=at_mm,
    )


@pytest.fixture(scope="module")
def part() -> PartWithPayload:
    return PartWithPayload(_parts(*payloads_to_solve(1.5)))


@pytest.fixture(scope="module")
def robot() -> RobotModel:
    nodes, tets, _ = part_arrays_from_mesh(MESH)
    mounted, _ = mount_part(
        load_builtin_robot("demo_biped_12dof"),
        nodes_mm=nodes,
        tets=tets,
        density_kg_m3=2700.0,
        parent_link="pelvis",
    )
    return mounted


def test_the_walks_cover_the_ranges_evenly_and_come_again_with_the_same_seed() -> None:
    walks = draw_walks(RANGES, 24, seed=3)
    assert walks == draw_walks(RANGES, 24, seed=3)
    assert walks != draw_walks(RANGES, 24, seed=4)
    assert walks[:8] == draw_walks(RANGES, 8, seed=3)  # more walks keep the first ones
    for name, (low, high) in (
        ("payload_kg", (0.0, 1.5)),
        ("step_length_m", (0.04, 0.08)),
        ("single_support_s", (0.5, 0.7)),
        ("push_n", (0.0, 80.0)),
        ("push_direction_deg", (0.0, 360.0)),
        ("push_at", (0.0, 1.0)),
    ):
        share = (np.array([getattr(w, name) for w in walks]) - low) / (high - low)
        assert share.min() >= 0.0 and share.max() <= 1.0
        # Each quarter of the range gets its share of the walks.
        assert np.histogram(share, bins=4, range=(0.0, 1.0))[0].min() >= 3, name
    middle = middle_walk(RANGES)
    assert (middle.payload_kg, middle.push_n) == (0.75, 0.0)
    fixed = replace(RANGES, payload_kg=(0.7, 0.7), push_n=0.0)
    assert {(w.payload_kg, w.push_n) for w in draw_walks(fixed, 9)} == {(0.7, 0.0)}


@pytest.mark.parametrize(
    ("change", "says"),
    [
        ({"payload_kg": (2.0, 1.0)}, "payload_kg needs a lowest value"),
        ({"payload_kg": (-1.0, 1.0)}, "payload_kg must be from 0"),
        ({"push_n": -1.0}, "push_n must be"),
        ({"push_duration_s": 0.0}, "push_duration_s must be"),
    ],
)
def test_ranges_that_make_no_sense_are_refused(
    change: dict[str, Any], says: str
) -> None:
    with pytest.raises(ValueError, match=says):
        replace(RANGES, **change)


@pytest.mark.parametrize("at_mm", [TIP, (60.0, 6.0, 45.0)])
@pytest.mark.parametrize("kg", [0.05, 0.6, 1.4])
def test_a_payload_between_those_that_were_solved_needs_no_solve(
    at_mm: tuple[float, float, float], kg: float
) -> None:
    part = PartWithPayload(_parts(*payloads_to_solve(1.5), at_mm=at_mm))
    solved, between = _parts(kg, at_mm=at_mm)[0].basis, part.at(kg).basis
    np.testing.assert_allclose(between.stress, solved.stress, atol=1e-9)
    np.testing.assert_allclose(
        between.displacement_mm, solved.displacement_mm, atol=1e-11
    )
    np.testing.assert_allclose(
        between.load_frequencies_hz, solved.load_frequencies_hz, rtol=1e-6
    )
    assert between.payload_t == pytest.approx(kg * 1.0e-3)
    # Never above the real one.
    assert between.first_frequency_hz is not None and solved.first_frequency_hz
    ratio = between.first_frequency_hz / solved.first_frequency_hz
    assert 0.95 < ratio <= 1.0 + 1e-9
    with pytest.raises(ValueError, match="was not solved for a payload of 2 kg"):
        part.at(2.0)
    alone = PartWithPayload(part.solved[:1])
    assert payloads_to_solve(0.0) == (0.0,) and alone.at(0.0) is part.solved[0]


@pytest.fixture(scope="module")
def life(robot: RobotModel, part: PartWithPayload) -> dict[str, Any]:
    return part_life(
        robot,
        part,
        RANGES,
        setup={"gait": GaitSpec(steps=2)},
        payload_link=PART_LINK_NAME,
        payload_offset_m=(0.060, 0.006, 0.004),
        walks=12,
    )


def test_the_hard_walks_decide_how_long_the_part_lasts(life: dict[str, Any]) -> None:
    assert life["schema"] == PART_LIFE_SCHEMA
    assert life["walks_counted"] == life["walks_that_got_there"] == 12
    assert life["steps_walked"] == 24
    walks, sums = life["walks"], life["life"]
    shares = [w["damage_share"] for w in walks]
    assert sum(shares) == pytest.approx(1.0, abs=1e-4)
    assert shares[life["worst_walk"] - 1] == max(shares) > 2.0 / 12.0
    assert sums["likely_from"] <= sums["steps_to_crack"] <= sums["likely_to"]
    assert sums["damage"] == pytest.approx(
        sums["service_steps"] / sums["steps_to_crack"]
    )
    assert sums["walking_hours"] == pytest.approx(
        sums["steps_to_crack"] * 0.8 / 3600.0, rel=0.3
    )
    # The walk in the middle of the ranges has no push and never carries the most.
    one = life["one_walk"]
    assert (one["payload_kg"], one["push_n"], one["push_force_n"]) == (0.75, 0.0, None)
    # Repeated, it would last longer than anyone counts. The walks that differ do not.
    assert one["steps_to_crack"] == sums["most_counted"] > 10.0 * sums["steps_to_crack"]
    assert one["times_the_damage"] > 100.0
    # What the part carries wears it more than anything else.
    assert life["wear"][0]["what"] == "payload_kg" and life["wear"][0]["clear"]
    assert life["peak"]["von_mises_mpa"] == max(w["peak_von_mises_mpa"] for w in walks)
    assert life["ranges"]["step_length_mm"] == [40.0, 80.0]
    assert "Not a validation against a physical test" in life["scope"]


def _walked(damage_mpa: list[float], part: PartWithPayload, **run: Any) -> Any:
    """A walk whose loads swing the part up and down, once for every value."""
    # Slowly enough that the part does not ring.
    loads = np.zeros((2 * len(damage_mpa) + 1, 12))
    loads[1::2, 2] = damage_mpa
    health = module.part_health_report(
        part.at(1.0),
        loads,
        np.arange(len(loads)) * 1.0,
        dt_s=1.0,
        steps_completed=1,
    )
    walk = DrawnWalk(1.0, 0.06, 0.6, 0.0, 0.0, 0.0)
    done = {"fell": None, "stopped": None, "walked": True, "steps_completed": 1}
    return module._Walked(walk, None, 1.0, {**done, **run}, loads, health, 0.8)


def _said(robot: RobotModel, part: PartWithPayload, walks: list[Any]) -> dict[str, Any]:
    counted = [w for w in walks if w.counts]
    return module._report(
        robot, part, RANGES, walks[0], walks, counted, asked=len(walks), seed=0
    )


def test_damage_adds_up_at_one_place_and_over_the_walks(
    robot: RobotModel, part: PartWithPayload
) -> None:
    soft, hard = _walked([30.0, 30.0], part), _walked([60.0], part)
    doc = _said(robot, part, [soft] * 9 + [hard])
    here = doc["life"]
    # Miner's sum of the swings of all walks, over the ten steps.
    row = int(np.searchsorted(part.heavy.basis.corner_nodes, here["node"]))
    plane = next(
        k
        for k, n in enumerate(module.PLANE_NORMALS)
        if np.allclose(n, here["plane_normal"], atol=1e-3)
    )
    stress = part.at(1.0).basis.stress[:, row, :]
    one = {
        g: plane_damage(np.array([0.0, g, 0.0])[:, None] * stress[2], ROUGH)[plane][0]
        for g in (30.0, 60.0)
    }
    assert here["steps_to_crack"] == pytest.approx(
        10.0 / (18.0 * one[30.0] + one[60.0]), rel=1e-6
    )
    # Twice the stress does far more than twice the damage, with these exponents 300 times.
    assert one[60.0] / one[30.0] > 2.0 ** (1.0 / 0.12)
    assert doc["walks"][-1]["damage_share"] == max(
        w["damage_share"] for w in doc["walks"]
    )


def test_cycles_from_one_walk_to_the_next_count(
    robot: RobotModel, part: PartWithPayload
) -> None:
    up, down = _walked([60.0], part), _walked([-60.0], part)
    alone = _said(robot, part, [up] * 10)["life"]["steps_to_crack"]
    both = _said(robot, part, [up, down] * 5)["life"]["steps_to_crack"]
    # Up in one walk and down in the next is one swing of twice the size. Half as many of them
    # do 160 times the damage, less what they save because their mean stress is zero.
    assert alone / 160.0 < both < alone / 50.0


@pytest.mark.parametrize(
    ("spec", "verdict", "says"),
    [
        ({}, "PASS", ""),
        ({"service_steps": 1e12}, "FAIL", "above the budget"),
        ({"allowable_von_mises_mpa": 1.0}, "FAIL", "over its stress limit"),
    ],
)
def test_the_verdict_follows_the_stress_and_the_damage(
    robot: RobotModel,
    part: PartWithPayload,
    spec: dict[str, Any],
    verdict: str,
    says: str,
) -> None:
    limits = replace(part.heavy.spec, **{"service_steps": 100.0, **spec})
    changed = PartWithPayload(tuple(replace(m, spec=limits) for m in part.solved))
    doc = _said(robot, changed, [_walked([30.0], changed)] * 10)
    assert doc["verdict"] == verdict, doc["reasons"]
    assert says in " ".join(doc["reasons"])


def test_a_verdict_is_refused_when_the_walks_do_not_carry_it(
    robot: RobotModel, part: PartWithPayload
) -> None:
    soft, hard = _walked([20.0], part), _walked([60.0], part)
    mixed = [soft] * 11 + [hard]
    life = _said(robot, part, mixed)["life"]
    assert life["likely_to"] > 2.0 * life["steps_to_crack"]
    # A service life between the two ends of the likely range.
    planned = 0.5 * math.sqrt(life["likely_from"] * life["steps_to_crack"])
    limits = replace(part.heavy.spec, service_steps=planned)
    changed = PartWithPayload(tuple(replace(m, spec=limits) for m in part.solved))
    doc = _said(robot, changed, mixed)
    assert doc["verdict"] == "REFUSED"
    assert "on both sides of the budget" in doc["reasons"][0]
    assert any("One walk does" in w for w in doc["warnings"])

    tipped = {"time_s": 1.0, "reason": "it tipped"}
    fell = _walked([20.0], part, fell=tipped, walked=False)
    doc = _said(robot, part, [soft] * 8 + [fell] * 8)
    assert (doc["walks_counted"], doc["walks_that_fell"]) == (8, 8)
    assert any("only 8 of 16 walks got there (8 fell)" in r for r in doc["reasons"])
    assert doc["walks"][-1]["end"] == "fell: it tipped"
    assert doc["walks"][-1]["damage_share"] is None


def test_a_part_that_rings_in_a_walk_is_not_judged(
    robot: RobotModel, part: PartWithPayload
) -> None:
    calm, rings = _walked([20.0], part), _walked([20.0], part)
    assert calm.softer_mount_changes == pytest.approx(0.0, abs=1e-3)
    rings.health["evidence"]["softer_mount_changes"] = -0.4
    doc = _said(robot, part, [calm] * 9 + [rings])
    assert doc["evidence"]["softer_mount_changes"] == -0.4
    assert doc["verdict"] == "REFUSED"
    assert "in 1 of 10 walks the part rings with its load: with 1 kg on it" in " ".join(
        doc["reasons"]
    )
    # A small change is enough when it takes the part over its limit.
    rings.health["evidence"].update(
        softer_mount_changes=0.1, on_a_softer_mount_mpa=190.0
    )
    doc = _said(robot, part, [calm] * 9 + [rings])
    assert "would go to 190 MPa, over the limit 184 MPa" in doc["reasons"][0]


def test_the_life_counts_the_vibration_of_the_part(
    robot: RobotModel, part: PartWithPayload
) -> None:
    there, dt_s = part.at(1.0), 0.002
    # A jolt of a hundredth of a second, and then rest.
    loads = np.zeros((200, 12))
    loads[10:15, 2] = 20.0
    felt, _ = felt_loads(loads, dt_s, there.basis.load_frequencies_hz)
    health = module.part_health_report(
        there, loads, np.arange(200) * dt_s, dt_s=dt_s, steps_completed=1
    )
    walk = DrawnWalk(1.0, 0.06, 0.6, 0.0, 0.0, 0.0)
    done = {"fell": None, "stopped": None, "walked": True, "steps_completed": 1}
    rung = module._Walked(walk, None, 1.0, done, felt, health, 0.8)
    still = replace(rung, felt=loads)
    lasts, longer = (
        _said(robot, part, [w] * 10)["life"]["steps_to_crack"] for w in (rung, still)
    )
    # The same as one walk's own check says, and less than without its ringing.
    assert lasts == pytest.approx(health["fatigue"]["steps_to_crack"], rel=0.05)
    assert lasts < 0.5 * longer


def test_a_part_without_damage_lasts_longer_than_anyone_counts(
    robot: RobotModel, part: PartWithPayload
) -> None:
    doc = _said(robot, part, [_walked([1e-6], part)] * 10)
    assert doc["life"]["steps_to_crack"] == doc["life"]["most_counted"] == 1e12
    assert doc["life"]["walking_hours"] is None and doc["verdict"] == "PASS"


def test_the_time_of_the_call_and_the_number_of_walks_are_kept(
    robot: RobotModel, part: PartWithPayload, monkeypatch: pytest.MonkeyPatch
) -> None:
    ready: dict[str, Any] = {
        "setup": {"gait": GaitSpec(steps=2)},
        "payload_link": "pelvis",
    }
    with pytest.raises(ValueError, match="walks must be from 8 to 200"):
        part_life(robot, part, RANGES, walks=3, **ready)
    with pytest.raises(ValueError, match="no part is mounted"):
        part_life(load_builtin_robot("demo_biped_12dof"), part, RANGES, **ready)
    far = replace(RANGES, step_length_m=(0.04, 0.29), single_support_s=(0.1, 0.1))
    with pytest.raises(ValueError, match="s on one foot and .* kg cannot be planned"):
        part_life(robot, part, far, **ready)

    now = [0.0]

    def walk(*_: Any, part_gate: Any, **__: Any) -> dict[str, Any]:
        now[0] += 10.0
        swing = _walked([20.0], part)
        part_gate.history = list(swing.felt)
        part_gate.times_s = [0.01 * k for k in range(len(swing.felt))]
        return {"fell": None, "stopped": None, "walked": True, "steps_completed": 2}

    monkeypatch.setattr(module, "simulate_walk", walk)
    doc = part_life(robot, part, RANGES, stop_at=105.0, clock=lambda: now[0], **ready)
    # One in the middle and nine that differ; a tenth would end after the time.
    assert (doc["walks_asked"], doc["walks_counted"]) == (24, 9)
    assert "ended after 9 of the 24 walks" in " ".join(doc["warnings"])
    # The payload is on the pelvis, so the part carries nothing.
    now[0] = 0.0
    with pytest.raises(ValueError, match="time of the call ended after 3 of 24 walks"):
        part_life(robot, part, RANGES, stop_at=45.0, clock=lambda: now[0], **ready)
