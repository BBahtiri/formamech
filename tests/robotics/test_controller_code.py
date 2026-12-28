"""The balance and walking controller in C: the torques of the Python one, and a walk of its own.

The recorded walk and the comparison need a C compiler, which the CI machines have.
"""

from __future__ import annotations

import dataclasses
import math
import shutil
import sys
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from piginot.robotics.controller_code import (
    FAULTS,
    CCommand,
    CompiledController,
    ControlledByC,
    ControllerSpec,
    RecordedPlant,
    compile_c,
    find_compiler,
    robot_config,
    robot_data,
    write_controller,
)
from piginot.robotics.floating_base import GroundContact, NativeContactPlant
from piginot.robotics.humanoid_balance import (
    FreeRobot,
    Push,
    StandPlant,
    set_up_stand,
    simulate_stand,
)
from piginot.robotics.humanoid_walk import (
    GaitSpec,
    Payload,
    WalkSetup,
    set_up_walk,
    simulate_walk,
)
from piginot.robotics.part_bound import PartBound
from piginot.robotics.robot_import import load_builtin_robot
from piginot.robotics.robot_model import RobotModel

needs_compiler = pytest.mark.skipif(
    find_compiler() is None, reason="needs a C compiler (gcc or clang)"
)
FloatArray = NDArray[np.float64]
DT = 0.002
STANDING, STEPPING, STOPPED, OFF = range(4)
START_FAULT = next(i for i, text in enumerate(FAULTS) if "first state" in text)


def _biped(**joint: float) -> RobotModel:
    robot = load_builtin_robot("demo_biped_12dof")
    if not joint:
        return robot
    joints = [
        j if j.kind == "fixed" else dataclasses.replace(j, **joint)
        for j in robot.joints
    ]
    return dataclasses.replace(robot, joints=tuple(joints))


def _walk_spec(setup: WalkSetup) -> ControllerSpec:
    return ControllerSpec(
        robot=setup.robot,
        q0=setup.q0,
        dt_s=DT,
        friction_mu=setup.ground.friction_mu,
        plan=setup.plan,
    )


def _compile(spec: ControllerSpec, folder: Path) -> CompiledController:
    write_controller(spec, folder / "controller", title="test")
    return CompiledController(spec, folder / "controller", folder / "build")


def _compare(controller: CompiledController, recording: FloatArray) -> list[CCommand]:
    """Send recorded states through the C controller; its commands, each the recorded one."""
    n = controller.joints + 6
    controller.restart()
    commands = [controller.step(row[:n], row[n : 2 * n]) for row in recording]
    assert not any(c.fault for c in commands)
    torque = np.array([c.torque for c in commands])
    velocity = np.array([c.velocity for c in commands])
    np.testing.assert_allclose(torque, recording[:, 2 * n : 3 * n - 6], atol=1.0e-4)
    np.testing.assert_allclose(velocity, recording[:, 3 * n - 6 :], atol=1.0e-6)
    return commands


def _drive(
    plant: StandPlant,
    controller: CompiledController,
    q: FloatArray,
    seconds: float,
) -> tuple[FloatArray, list[CCommand]]:
    """The C controller alone on a simulated robot, from ``q`` at rest."""
    n = q.size
    controller.restart()
    state = plant.evaluate(q, np.zeros(n))
    base, commands = np.zeros(6), []
    for _ in range(round(seconds / DT)):
        c = controller.step(state.q, state.qd)
        commands.append(c)
        q, qd, _ = plant.step(
            state,
            np.concatenate([base, c.torque]),
            DT,
            drive=(np.zeros(n), np.concatenate([base, c.damping]), state.q),
            drive_velocity=np.concatenate([base, c.velocity]),
        )
        state = plant.evaluate(q, qd)
        if c.fault:
            break
    return state.q, commands


@dataclasses.dataclass(frozen=True)
class Walked:
    setup: WalkSetup
    recording: FloatArray
    controller: CompiledController


@pytest.fixture(scope="module")
def walked(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Walked]:
    if find_compiler() is None:
        pytest.skip("needs a C compiler (gcc or clang)")
    setup = set_up_walk(_biped(), gait=GaitSpec(steps=2))
    plant = RecordedPlant(setup.plant())
    run = simulate_walk(
        plant, setup.q0, setup.plan, effort_limits=setup.robot.effort, dt_s=DT
    )
    assert run["walked"]
    with _compile(_walk_spec(setup), tmp_path_factory.mktemp("walk")) as controller:
        yield Walked(setup, plant.recording, controller)


def test_every_torque_of_a_walk_is_the_python_one(walked: Walked) -> None:
    commands = _compare(walked.controller, walked.recording)
    assert {c.mode for c in commands} == {STANDING, STEPPING}
    assert [c.steps_landed for c in commands[:: len(commands) - 1]] == [0, 2]
    assert {c.swing_foot for c in commands} == {-1, 0, 1}
    assert all(c.converged for c in commands)


def test_it_walks_from_anywhere_facing_anywhere_and_goes_on_standing(
    walked: Walked,
) -> None:
    """The plan starts at the origin along x; the robot is elsewhere, turned round, and its
    height is measured from another zero than the plan's."""
    setup, turn = walked.setup, 3.0
    q = setup.q0.copy()
    c, s = math.cos(turn), math.sin(turn)
    q[:2] = (12.0 + c * q[0] - s * q[1], -7.0 + s * q[0] + c * q[1])
    q[3] += turn
    end, commands = _drive(
        setup.plant(), walked.controller, q, setup.plan.duration_s + 1.0
    )
    assert commands[-1].mode == STANDING and commands[-1].steps_landed == 2
    ahead = (end[0] - q[0]) * c + (end[1] - q[1]) * s
    aside = (end[1] - q[1]) * c - (end[0] - q[0]) * s
    recorded = walked.recording[-1, 0] - walked.recording[0, 0]
    assert ahead == pytest.approx(recorded, abs=1.0e-3)
    assert abs(aside) < 1.0e-3

    raised = walked.recording[:200].copy()
    raised[:, 2] += 0.4
    _compare(walked.controller, raised)


def test_it_refuses_to_start_from_a_wrong_state_and_stays_off(walked: Walked) -> None:
    controller, q0 = walked.controller, walked.setup.q0
    still = np.zeros(q0.size)

    def first(q: FloatArray, qd: FloatArray) -> CCommand:
        controller.restart()
        return controller.step(q, qd)

    def moved(index: int, by: float, start: FloatArray = q0) -> FloatArray:
        out = start.copy()
        out[index] += by
        return out

    assert first(q0, still).mode == STANDING
    assert first(moved(6, 0.01), still).mode == STANDING
    knee = 6 + walked.controller.joints // 2
    for q, qd in (
        (moved(knee, 0.2), still),  # another pose
        (moved(4, 0.03), still),  # soles not flat on the floor
        (q0, moved(knee, 0.5, still)),  # moving
    ):
        assert first(q, qd).fault == START_FAULT
    refused = controller.step(q0, still)
    assert refused.mode == OFF and refused.fault == START_FAULT
    assert not refused.torque.any() and not refused.velocity.any()
    assert (refused.damping > 0.0).all()

    assert FAULTS[first(moved(8, math.nan), still).fault].endswith("finite number")
    controller.restart()
    for _ in range(5):
        assert controller.step(q0, still).mode == STANDING
    assert "dropped" in FAULTS[controller.step(moved(2, -0.4), still).fault]
    controller.restart()
    controller.step(q0, still)
    assert "tilted" in FAULTS[controller.step(moved(5, 1.0), still).fault]


def test_the_step_gate_keeps_the_foot_down(walked: Walked) -> None:
    """Pushed forward at the moment of the first lift-off, the robot stays on both feet."""
    controller, plan = walked.controller, walked.setup.plan
    n = walked.setup.q0.size
    lift = next(
        i for i in range(len(walked.recording)) if i * DT >= plan.steps[0].liftoff_s
    )
    controller.restart()
    for row in walked.recording[:lift]:
        assert controller.step(row[:n], row[n : 2 * n]).mode == STANDING
    q, qd = walked.recording[lift, :n], walked.recording[lift, n : 2 * n].copy()
    qd[0] += 0.6
    stopped = controller.step(q, qd)
    assert (stopped.mode, stopped.stop, stopped.swing_foot) == (STOPPED, 1, -1)
    later = controller.step(q, walked.recording[lift, n : 2 * n])
    assert later.mode == STOPPED and later.steps_landed == 0
    controller.restart()
    assert controller.step(walked.setup.q0, np.zeros(n)).mode == STANDING


@needs_compiler
@pytest.mark.parametrize("case", ["push", "friction"])
def test_a_stand_in_the_hands_of_the_c_controller(tmp_path: Path, case: str) -> None:
    """Through a push, with every joint rubbing in the second one."""
    robot = _biped(friction=0.4, damping=0.3) if case == "friction" else _biped()
    setup = set_up_stand(robot, duration_s=0.6)
    r = setup.robot
    spec = ControllerSpec(
        robot=r, q0=r.q0, dt_s=DT, friction_mu=setup.ground.friction_mu
    )
    with _compile(spec, tmp_path) as controller:
        plant = ControlledByC(
            NativeContactPlant(r.tree, r.points, setup.ground), controller
        )
        run = simulate_stand(
            plant,
            r.q0,
            controller="balance",
            effort_limits=r.effort,
            duration_s=0.6,
            dt_s=DT,
            push=Push("pelvis", (60.0, 40.0, 0.0), 0.1, 0.1),
            feet=r.feet,
        )
    assert run["stood"], run["fell"]
    assert plant.max_torque_difference < 1.0e-4
    assert max(c.solver_steps for c in plant.commands) > 1
    assert {c.mode for c in plant.commands} == {STANDING}


@needs_compiler
def test_a_payload_and_a_slippery_floor_are_in_the_code(tmp_path: Path) -> None:
    setup = set_up_walk(
        _biped(),
        gait=GaitSpec(steps=2),
        payload=Payload("pelvis", 4.0, (0.05, 0.0, 0.1)),
        ground=GroundContact(friction_mu=0.3),
    )
    plant = RecordedPlant(setup.plant())
    simulate_walk(
        plant,
        setup.q0,
        # The start is enough: the weight shifts and the first foot lifts and lands.
        dataclasses.replace(setup.plan, duration_s=2.2),
        effort_limits=setup.robot.effort,
        dt_s=DT,
    )
    with _compile(_walk_spec(setup), tmp_path) as controller:
        assert _compare(controller, plant.recording)[-1].steps_landed == 1


@needs_compiler
def test_the_base_state_from_an_estimate(tmp_path: Path) -> None:
    """Position, quaternion, velocity and gyro give the coordinates that mean the same."""
    import ctypes

    from piginot.export.c99_codegen import _unload_shared_library

    robot = set_up_stand(_biped()).robot
    spec = ControllerSpec(robot=robot, q0=robot.q0, dt_s=DT, friction_mu=0.8)
    write_controller(spec, tmp_path, title="test")
    library = tmp_path / "base.dll"
    compiler = find_compiler()
    assert compiler is not None
    compile_c(compiler, ["-shared", "-fPIC", tmp_path / "controller.c", "-o", library])
    lib = ctypes.CDLL(str(library))
    n = robot.tree.n
    evaluate = NativeContactPlant(robot.tree, robot.points, GroundContact()).evaluate
    rng = np.random.default_rng(3)
    try:
        for _ in range(20):
            q, qd = np.zeros(n), np.zeros(n)
            q[:3], qd[:6] = rng.uniform(-2, 2, 3), rng.uniform(-2, 2, 6)
            q[3], q[4], q[5] = rng.uniform(-3, 3), *rng.uniform(-1.2, 1.2, 2)
            state = evaluate(q, qd)
            r = state.body_rotation[5]  # the base link
            gyro = r.T @ state.body_velocity[5, :3]
            w = math.sqrt(max(0.0, 1.0 + np.trace(r))) / 2.0
            if w < 0.1:
                continue
            skew = (r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1])
            quaternion = np.array([w, *(v / (4.0 * w) for v in skew)])
            quaternion *= rng.choice([-1.0, 1.0])  # both signs are the same rotation
            got_q, got_qd = np.zeros(n), np.zeros(n)
            inputs = [
                np.ascontiguousarray(v) for v in (q[:3], quaternion, qd[:3], gyro)
            ]
            lib.fmc_base_state(
                *(ctypes.c_void_p(v.ctypes.data) for v in (*inputs, got_q, got_qd))
            )
            np.testing.assert_allclose(got_q[:6], q[:6], atol=1.0e-9)
            np.testing.assert_allclose(got_qd[:6], qd[:6], atol=1.0e-9)
    finally:
        _unload_shared_library(lib)


@pytest.mark.parametrize("compiler", ["gcc", "clang"])
@pytest.mark.parametrize("what", ["stand", "walk", "stand with a part"])
def test_the_code_gives_no_warnings(compiler: str, what: str, tmp_path: Path) -> None:
    if shutil.which(compiler) is None:
        pytest.skip(f"no {compiler} on this computer")
    if compiler == "clang" and sys.platform == "win32":
        pytest.skip("clang builds for Microsoft's linker here, which has no -lm")
    if what == "walk":
        setup = set_up_walk(_biped(), gait=GaitSpec(steps=2))
        spec = _walk_spec(setup)
    else:
        robot = set_up_stand(_biped()).robot
        part = None
        if "part" in what:
            part = PartBound(
                link="pelvis",
                material="a part of six nodes",
                limit_mpa=10.0,
                held_mpa=8.0,
                margin_share=0.2,
                peak_share=1.0,
                carried_kg=0.0,
                nodes_mm=np.zeros((6, 3)),
                stress=np.random.default_rng(0).normal(size=(12, 6, 5)),
                mesh_sha256="",
                provenance={},
            )
        spec = ControllerSpec(
            robot=robot, q0=robot.q0, dt_s=DT, friction_mu=0.8, part=part
        )
    write_controller(spec, tmp_path, title="test")
    strict = "-Wall -Wextra -Wpedantic -Wconversion -Wshadow -Werror".split()
    files = (tmp_path / "replay.c", tmp_path / "controller.c")
    compile_c(compiler, [*strict, *files, "-o", tmp_path / "replay.exe"])


def test_the_data_keeps_every_digit_and_no_name_becomes_code() -> None:
    robot = set_up_stand(_biped()).robot
    free = robot.free
    names = {free.moving_joints[6].name: 'left "hip" \\ Hüfte?'}
    joints = tuple(
        dataclasses.replace(j, name=names.get(j.name, j.name)) for j in free.joints
    )
    renamed: FreeRobot = dataclasses.replace(
        robot, free=dataclasses.replace(free, joints=joints)
    )
    spec = ControllerSpec(robot=renamed, q0=robot.q0, dt_s=DT, friction_mu=1.0 / 3.0)
    title = "walk of */ int bad(void); /* robot\n#error \\"
    text = robot_data(spec, header=title)
    for file in (text, robot_config(spec, header=title)):
        comment, guard = file.splitlines()[:2]
        assert comment == "/* walk of __ int bad_void__ __ robot__error _ */"
        assert guard.startswith("#ifndef")
    assert "#define FMC_FRICTION_MU 0.3333333333333333 " in text
    assert '"left \\042hip\\042 \\134 H\\303\\274fte\\077"' in text
    broken = dataclasses.replace(spec, friction_mu=math.nan)
    with pytest.raises(ValueError, match="nan"):
        robot_data(broken, header="test")
