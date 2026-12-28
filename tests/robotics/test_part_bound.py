"""The stress limit of a mounted part in the balance controller, in Python and in the C code."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from piginot.geometry.mesh3d import make_brick_tet4_mesh
from piginot.robotics.controller_code import (
    CompiledController,
    ControlledByC,
    ControllerSpec,
    find_compiler,
    write_controller,
)
from piginot.robotics.controller_export import TestedMotion, export_controller
from piginot.robotics.floating_base import NativeContactPlant
from piginot.robotics.humanoid_balance import (
    BalanceController,
    Payload,
    Push,
    set_up_stand,
    simulate_stand,
    stand_run,
)
from piginot.robotics.humanoid_walk import SLOWER, GaitSpec, set_up_walk, walk_run
from piginot.robotics.newton_scenarios import part_arrays_from_mesh
from piginot.robotics.part_bound import (
    PLANES,
    REST_ROOM,
    PartBound,
    PartRows,
    build_part_bound,
)
from piginot.robotics.part_health import (
    FatigueSpec,
    PartHealthModel,
    PartHealthSpec,
    PartMaterial,
    PartStressGate,
    build_part_health_model,
)
from piginot.robotics.robot_import import load_builtin_robot
from piginot.robotics.robot_model import RobotModel
from piginot.robotics.robot_runs import PART_LINK_NAME, mount_part
from piginot.robotics.tree_state import TreeStateEvaluator

MESH = make_brick_tet4_mesh(80.0, 10.0, 6.0, nx=16, ny=2, nz=2)
LOAD = Payload(PART_LINK_NAME, 0.5, (0.08, 0.005, 0.003))
AT_REST = 5.80
"""MPa in the bracket while the robot stands still with 0.5 kg on its end."""

needs_compiler = pytest.mark.skipif(
    find_compiler() is None, reason="needs a C compiler (gcc or clang)"
)


def _part(limit_mpa: float) -> PartHealthModel:
    return build_part_health_model(
        MESH,
        material=PartMaterial("Aluminium 6061-T6", 68_900.0, 0.33, 2700.0),
        spec=PartHealthSpec(
            allowable_von_mises_mpa=2.0 * limit_mpa,
            safety_factor=2.0,
            fatigue=FatigueSpec.uniform_material_law(310.0, "aluminium"),
        ),
        mount_faces=("x_min",),
        tool_faces=("x_max",),
        payload_kg=0.5,
    )


def _robot(link: str = "pelvis", turned: bool = False) -> RobotModel:
    nodes, tets, _ = part_arrays_from_mesh(MESH)
    return mount_part(
        load_builtin_robot("demo_biped_12dof"),
        nodes_mm=nodes,
        tets=tets,
        density_kg_m3=2700.0,
        parent_link=link,
        **(
            {"offset_mm": (20.0, -30.0, 40.0), "rpy_deg": (30.0, 40.0, -70.0)}
            if turned
            else {}
        ),
    )[0]


def _bound(part: PartHealthModel, margin: float = 0.15) -> PartBound:
    return build_part_bound(part, PART_LINK_NAME, margin_share=margin)


def _keys(doc: object, prefix: str = "") -> set[str]:
    if not isinstance(doc, dict):
        return set()
    out: set[str] = set()
    for k, v in doc.items():
        out.add(prefix + k)
        if k not in ("material", "provenance", "without"):
            out |= _keys(v, f"{prefix}{k}.")
    return out


def _many_nodes(bound: PartBound) -> PartBound:
    """The same part with 40 nodes that share its stress out, so that the QP has to choose."""
    rng = np.random.default_rng(5)
    turned = [np.linalg.qr(rng.normal(size=(5, 5)))[0] for _ in range(40)]
    stress = np.stack(
        [
            (0.9 + 0.1 * rng.random()) * bound.stress[:, k % bound.stress.shape[1]] @ r
            for k, r in enumerate(turned)
        ],
        axis=1,
    )
    return dataclasses.replace(bound, stress=stress, nodes_mm=np.zeros((40, 3)))


def test_the_rows_know_the_stress_of_every_motion() -> None:
    """In any pose, at any speed, for any accelerations: the stress the gate measures from them."""
    part = _part(10.0)
    robot = set_up_stand(_robot("left_shin_link", turned=True), payload=LOAD).robot
    bound = _bound(part)
    rows = PartRows(bound, robot.tree)
    evaluate = TreeStateEvaluator(robot.tree, ())
    rng = np.random.default_rng(1)
    n = robot.tree.n
    for _ in range(30):
        state = evaluate(rng.uniform(-1, 1, n), rng.uniform(-2, 2, n))
        qdd = rng.uniform(-20, 20, n)
        now = rows.now(state)
        stress = rows.stress(now, qdd)
        # A gate of its own for each motion: the part has not swung to it from another one.
        gate = PartStressGate(model=part, tree=robot.tree, link=PART_LINK_NAME)
        whole = gate.observe(0.0, state, qdd)
        assert bound.peak_share * whole <= rows.largest(stress) <= whole * (1 + 1e-9)
        # A plane at the stress of one motion lets every motion pass that the limit allows.
        a, most = rows.planes(now, stress)
        assert a.shape == (PLANES, n)
        touched = float((a @ qdd - most).max())
        assert touched == pytest.approx(rows.largest(stress) - now.allowed, abs=1e-9)
        for other in rng.uniform(-20, 20, (50, n)):
            if rows.largest(rows.stress(now, other)) <= now.allowed:
                assert bool((a @ other <= most + 1e-9).all())


def test_the_limit_is_below_the_parts_and_survives_a_file() -> None:
    part = _part(10.0)
    bound = _bound(part)
    assert bound.peak_share >= 0.99
    assert bound.held_mpa == pytest.approx(0.85 * bound.peak_share * 10.0)
    assert bound.carried_kg == 0.5
    again = PartBound.from_document(json.loads(json.dumps(bound.document())))
    np.testing.assert_array_equal(again.stress, bound.stress)
    assert again.document() == bound.document()
    for wrong, what in (
        ({"schema": "x"}, "not a part's stress limit"),
        ({"held_mpa": 11.0}, "0 < held_mpa"),
        ({"nodes_mm": [[0.0, 0.0, 0.0]] * 99}, "at one node or more"),
    ):
        with pytest.raises(ValueError, match=what):
            PartBound.from_document({**bound.document(), **wrong})
    with pytest.raises(ValueError, match="margin"):
        _bound(part, margin=0.95)


def test_a_limit_far_away_changes_nothing() -> None:
    setup = set_up_stand(_robot(), payload=LOAD).robot
    evaluate = TreeStateEvaluator(
        setup.tree, tuple((c.link, c.point_m) for c in setup.points)
    )
    torques = []
    for bound in (None, _bound(_part(1000.0))):
        controller = BalanceController(
            setup.tree,
            setup.points,
            friction_mu=0.8,
            effort_limits=setup.effort,
            q_posture=setup.q0,
            com_target_m=evaluate(setup.q0, np.zeros(setup.tree.n)).com_m,
            part=bound,
        )
        qd = np.zeros(setup.tree.n)
        qd[1] = 0.1
        step = controller.step(evaluate(setup.q0, qd))
        assert step.converged
        torques.append(step.tau)
        if bound is None:
            assert step.part is None
        else:
            assert step.part is not None and not step.part.held_back
            assert step.part.over == pytest.approx(0.0, abs=1e-6)
    np.testing.assert_allclose(torques[0], torques[1], atol=1e-5)


def test_a_walk_keeps_the_part_below_what_was_asked() -> None:
    """Without the limit the walk plans up to 6.5 MPa; with it, what the controller may use."""
    part = _part(7.3)
    doc = walk_run(
        _robot(),
        gait=GaitSpec(steps=4),
        payload=LOAD,
        part_health=part,
        part_bound=_bound(part),
    )
    run, health = doc["walk"], doc["part_health"]
    assert run["walked"] and run["qp"]["not_converged_steps"] == 0
    kept = health["gate"]["controller"]
    assert kept["held_mpa"] == pytest.approx(6.18, abs=0.01)
    assert kept["planned_peak_utilisation"] <= kept["held_utilisation"] + 2e-3
    assert 0.0 < kept["held_back_share"] < 0.5 and kept["gave_way_share"] == 0.0
    assert kept["without"]["completed"] and kept["without"]["steps_completed"] == 4
    assert health["peak"]["utilisation"] <= 1.0
    assert health["standing"]["at the start"] == pytest.approx(AT_REST / 7.3, abs=0.01)
    # The Workbench view is tested on this fixture; keep it in step.
    fixture = Path(__file__).resolve().parents[2] / (
        "frontend/workbench/src/__tests__/partHealth.fixture.json"
    )
    assert _keys(json.loads(fixture.read_text("utf-8"))) == _keys(health)


def test_a_walk_that_is_pushed_is_compared_with_the_same_pushed_walk() -> None:
    part = _part(7.3)
    walk = dict(
        gait=GaitSpec(steps=2),
        payload=LOAD,
        part_health=part,
        push=Push("pelvis", (0.0, 40.0, 0.0), 1.5, 0.1),
    )
    alone = walk_run(_robot(), **walk)["part_health"]  # type: ignore[arg-type]
    kept = walk_run(_robot(), part_bound=_bound(part), **walk)["part_health"]  # type: ignore[arg-type]
    assert kept["gate"]["controller"]["without"]["peak_utilisation"] == pytest.approx(
        alone["gate"]["peak_utilisation"], abs=1e-6
    )


def test_a_walk_slows_down_until_the_part_survives_it() -> None:
    part = _part(7.1)
    walk = dict(
        gait=GaitSpec(steps=2, step_length_m=0.1, single_support_s=0.4),
        payload=LOAD,
        part_health=part,
        part_bound=_bound(part),
    )
    asked = walk_run(_robot(), **walk)["part_health"]  # type: ignore[arg-type]
    assert asked["gate"]["pace"] is None and asked["gate"]["peak_utilisation"] > 1.0
    assert "landing of step" in asked["gate"]["peak_during"]
    assert any("Steps that take longer land softer" in w for w in asked["warnings"])
    doc = walk_run(_robot(), slow_down=True, **walk)  # type: ignore[arg-type]
    health = doc["part_health"]
    pace = health["gate"]["pace"]
    times = pace["times_longer"]
    assert times in SLOWER and [t["times_longer"] for t in pace["tried"]] == [
        1.0,
        *SLOWER[: SLOWER.index(times) + 1],
    ]
    assert pace["tried"][0]["peak_utilisation"] == asked["gate"]["peak_utilisation"]
    assert all(
        t["peak_utilisation"] > 1.0 or not t["completed"] for t in pace["tried"][:-1]
    )
    # The report is that of the walk that the part survives.
    assert doc["walk"]["walked"] and health["peak"]["utilisation"] <= 1.0
    assert doc["gait"]["single_support_s"] == pytest.approx(0.4 * times)
    assert "which the part survives" in health["warnings"][0]
    assert pace["tried"][-1]["peak_utilisation"] == health["gate"]["peak_utilisation"]


def test_a_part_no_pace_can_save_is_told_so() -> None:
    part = _part(5.9)  # the weight alone takes 98 %
    doc = walk_run(
        _robot(),
        gait=GaitSpec(steps=2, step_length_m=0.1, single_support_s=0.4),
        payload=LOAD,
        part_health=part,
        part_bound=_bound(part),
        slow_down=True,
    )
    health = doc["part_health"]
    assert health["verdict"] == "FAIL"
    pace = health["gate"]["pace"]
    assert pace["times_longer"] is None and len(pace["tried"]) == 1 + len(SLOWER)
    assert doc["gait"]["single_support_s"] == 0.4
    assert "do not make it survive" in health["warnings"][0]


def test_a_part_that_its_own_weight_overloads_does_not_make_the_robot_fall() -> None:
    """The controller cannot take the weight off. It fell when it was asked not to add to it."""
    part = _part(5.0)
    doc = walk_run(
        _robot(),
        gait=GaitSpec(steps=2),
        payload=LOAD,
        part_health=part,
        part_bound=_bound(part),
    )
    run, health = doc["walk"], doc["part_health"]
    assert run["fell"] is None and run["steps_completed"] == 0
    assert "mounted part reached" in run["stopped"]["reason"]
    assert health["verdict"] == "FAIL"
    kept = health["gate"]["controller"]
    rest = health["standing"]["at the start"]
    assert rest == pytest.approx(AT_REST / 5.0, abs=0.01)
    assert kept["planned_peak_utilisation"] < (1.0 + REST_ROOM) * rest * 1.02
    assert any("No motion takes the weight off" in w for w in health["warnings"])


def test_a_stand_checks_the_part_through_a_push() -> None:
    part = _part(6.4)
    options = dict(
        payload=LOAD,
        duration_s=0.8,
        push=Push("pelvis", (0.0, 100.0, 0.0), 0.1, 0.1),
        compare_stiff_hold=False,
        part_health=part,
    )
    doc = stand_run(_robot(), part_bound=_bound(part), **options)  # type: ignore[arg-type]
    assert doc["balance"]["stood"]
    assert doc["payload"] == {
        "link": PART_LINK_NAME,
        "mass_kg": 0.5,
        "offset_mm": [80.0, 5.0, 3.0],
    }
    health = doc["part_health"]
    assert health["fatigue"]["service_runs"] == part.spec.service_steps
    assert health["fatigue"]["damage_per_run"] > 0.0
    assert health["gate"]["stop_when_overstressed"] is False
    kept = health["gate"]["controller"]
    assert kept["held_back_share"] > 0.0
    assert set(kept["without"]) == {"peak_utilisation", "completed"}
    # Checked only: the controller does not know the part.
    bare = stand_run(_robot(), **options)["part_health"]  # type: ignore[arg-type]
    assert bare["gate"]["controller"] is None
    assert bare["peak"]["utilisation"] == pytest.approx(
        kept["without"]["peak_utilisation"], abs=1e-5
    )


def test_the_limit_has_to_be_that_of_the_part() -> None:
    part = _part(10.0)
    robot = _robot()
    walk = dict(gait=GaitSpec(steps=2), payload=LOAD)
    with pytest.raises(ValueError, match="not that of the part"):
        walk_run(robot, part_health=part, part_bound=_bound(_part(9.0)), **walk)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="needs part_health"):
        walk_run(robot, part_bound=_bound(part), **walk)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="needs part_health"):
        stand_run(robot, part_bound=_bound(part))


@needs_compiler
def test_the_c_code_keeps_the_limit_of_a_part_with_many_nodes(tmp_path: Path) -> None:
    """Pushed, so that the limit acts and has to give way: the same torque at every step."""
    robot = _robot()
    setup = set_up_stand(robot, payload=LOAD, duration_s=0.6)
    r = setup.robot
    bound = _many_nodes(_bound(_part(6.4)))
    spec = ControllerSpec(
        robot=r, q0=r.q0, dt_s=0.002, friction_mu=setup.ground.friction_mu, part=bound
    )
    write_controller(spec, tmp_path / "c", title="test")
    with CompiledController(spec, tmp_path / "c", tmp_path / "build") as controller:
        plant = ControlledByC(
            NativeContactPlant(r.tree, r.points, setup.ground), controller
        )
        run = simulate_stand(
            plant,
            r.q0,
            controller="balance",
            effort_limits=r.effort,
            duration_s=0.6,
            dt_s=0.002,
            push=Push("pelvis", (30.0, 100.0, 0.0), 0.1, 0.1),
            feet=r.feet,
            part_bound=bound,
        )
    assert run["stood"], run["fell"]
    assert plant.max_torque_difference < 1.0e-4
    kept = run["part_limit"]
    assert kept["held_back_share"] > 0.0 and kept["gave_way_share"] > 0.0
    peak = max(c.part_stress for c in plant.commands)
    assert peak == pytest.approx(kept["planned_peak_utilisation"], abs=1e-6)
    allowed = max(c.part_allowed for c in plant.commands)
    assert allowed == pytest.approx(kept["largest_allowed_utilisation"], abs=1e-6)


@needs_compiler
def test_the_exported_walk_says_what_it_does_for_the_part(tmp_path: Path) -> None:
    bound = _bound(_part(7.3))
    setup = set_up_walk(_robot(), gait=GaitSpec(steps=2), payload=LOAD)
    doc = export_controller(
        TestedMotion(setup, dt_s=0.002, part=bound),
        tmp_path,
        package="biped",
        model_sha256="a" * 64,
    )
    native = doc["checks"]["native"]
    assert native["passed"] and native["max_torque_difference_nm"] < 1.0e-4
    assert native["peak_part_share"] <= bound.held_mpa / bound.limit_mpa + 2e-3
    assert doc["part"]["held_mpa"] == bound.held_mpa and "stress" not in doc["part"]
    readme = (tmp_path / "biped" / "README.md").read_text("utf-8")
    assert "below 6.182 MPa, 85% of its limit of 7.3 MPa" in readme
    assert "command.part_stress" in readme
    config = (tmp_path / "biped" / "controller" / "robot_config.h").read_text("utf-8")
    assert f"#define FMC_PART_NODES {len(bound.nodes_mm)} " in config
