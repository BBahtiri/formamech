"""Export the stand or the walk you tested as a folder of C code for the robot's own computer.

:func:`export_controller` takes a run of ``control.humanoid_stand`` or ``control.humanoid_walk``,
writes the controller that ran it as C99 (:mod:`piginot.robotics.controller_code`) and shows that
the C does the same:

1. The run is repeated with the Python controller and its commands are recorded.
2. The C is compiled, and the test in the folder sends the recorded states through it: every
   torque has to be the recorded one.
3. The C controller drives the simulated robot itself, through the whole run, on FormaMech's floor
   and, if asked, in MuJoCo.

Nothing is written when the C differs from the Python controller or no longer gets the robot
there. Without a C compiler the folder is written unchecked and says so.

The folder builds with CMake, also as a package in a ROS 2 workspace, and any compiler can build
the four files in ``controller`` on their own.
"""

from __future__ import annotations

import hashlib
import json
import platform
import re
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np
from numpy.typing import NDArray

from piginot.contracts.canonical import canonical_json_bytes
from piginot.robotics.controller_code import (
    FAULTS,
    CompiledController,
    ControlledByC,
    ControllerSpec,
    RecordedPlant,
    compile_c,
    find_compiler,
    write_controller,
)
from piginot.robotics.floating_base import FallLimits, NativeContactPlant
from piginot.robotics.humanoid_balance import (
    MM_PER_M,
    Push,
    StandPlant,
    StandSetup,
    drive_gains,
    simulate_stand,
)
from piginot.robotics.humanoid_walk import WalkSetup, simulate_walk
from piginot.robotics.part_bound import PartBound
from piginot.robotics.robot_runs import to_display

FloatArray = NDArray[np.float64]

CONTROLLER_EXPORT_SCHEMA: Final = "formamech.humanoid-controller-c99-v1"
MANIFEST_NAME: Final = "formamech_manifest.json"
TORQUE_TOLERANCE: Final = 1.0e-4
"""How far a torque of the C code may be from Python's (N m): the solver's own accuracy."""
_PACKAGE_RE: Final = re.compile(r"^[a-z][a-z0-9_]{1,62}$")
_DEFAULT_FALL: Final = FallLimits()


class ControllerMismatchError(ValueError):
    """The C code does not do what the tested controller did, so nothing was exported."""


@dataclass(frozen=True, slots=True)
class TestedMotion:
    """A stand or a walk as it was tested, ready to be run again."""

    # Tells pytest that this is not a test.
    __test__ = False

    setup: StandSetup | WalkSetup
    dt_s: float
    duration_s: float = 2.0  # of a stand; a walk's plan knows its own
    push: Push | None = None
    gate_m: float = 0.02  # in a walk
    fall: FallLimits = _DEFAULT_FALL
    part: PartBound | None = None  # the mounted part that the controller looked after

    @property
    def motion(self) -> Literal["stand", "walk"]:
        return "walk" if isinstance(self.setup, WalkSetup) else "stand"

    @property
    def q0(self) -> FloatArray:
        s = self.setup
        return s.q0 if isinstance(s, WalkSetup) else s.robot.q0

    def spec(self) -> ControllerSpec:
        s = self.setup
        return ControllerSpec(
            robot=s.robot,
            q0=self.q0,
            dt_s=self.dt_s,
            friction_mu=s.ground.friction_mu,
            plan=s.plan if isinstance(s, WalkSetup) else None,
            gate_m=self.gate_m,
            fall=self.fall,
            part=self.part,
        )

    def native_plant(self) -> StandPlant:
        s = self.setup
        if isinstance(s, WalkSetup):
            return s.plant()
        return NativeContactPlant(s.robot.tree, s.robot.points, s.ground)

    def mujoco_plant(self) -> StandPlant:
        from piginot.robotics.humanoid_mujoco import MujocoContactPlant

        s = self.setup
        kp, kd = drive_gains(s.robot.tree.n, "balance")
        return MujocoContactPlant(
            s.model,
            s.robot.tree,
            s.robot.points,
            s.ground,
            dt_s=self.dt_s,
            drive_kp=kp,
            drive_kd=kd,
        )

    def run(self, plant: StandPlant) -> dict[str, Any]:
        """The stand or the walk on ``plant``, as the capability runs it."""
        s = self.setup
        if isinstance(s, WalkSetup):
            return simulate_walk(
                plant,
                s.q0,
                s.plan,
                effort_limits=s.robot.effort,
                dt_s=self.dt_s,
                gate_m=self.gate_m,
                fall=self.fall,
                part_bound=self.part,
                push=self.push,
            )
        return simulate_stand(
            plant,
            s.robot.q0,
            controller="balance",
            effort_limits=s.robot.effort,
            duration_s=self.duration_s,
            dt_s=self.dt_s,
            push=self.push,
            fall=self.fall,
            feet=s.robot.feet,
            part_bound=self.part,
        )


def outcome(run: Mapping[str, Any]) -> dict[str, Any]:
    """What a stand or a walk came to, in a few numbers and a line of text."""
    fell = run["fell"]
    if run["controller"] != "walk":
        stood = bool(run["stood"])
        seconds = f"{float(run['duration_s']):g} s"
        return {
            "passed": stood,
            "text": f"stood for {seconds}"
            if stood
            else f"fell after {fell['time_s']:g} s: {fell['reason']}",
        }
    distance = round(MM_PER_M * float(run["distance_m"]), 3)
    text = (
        f"{run['steps_completed']} of {run['steps_planned']} steps, {distance:.0f} mm"
    )
    if fell is not None:
        text += f", then fell: {fell['reason']}"
    elif run["stopped"] is not None:
        text += f", then stopped: {run['stopped']['reason']}"
    return {
        "passed": bool(run["walked"]),
        "text": text,
        "steps_completed": int(run["steps_completed"]),
        "distance_mm": distance,
    }


def _path_gap_mm(a: Mapping[str, Any], b: Mapping[str, Any]) -> float:
    """The furthest the base of two runs was apart at the same time."""
    p, q = (
        np.asarray(r["series"]["base_position_m"], dtype=np.float64) for r in (a, b)
    )
    k = min(p.shape[0], q.shape[0])
    return round(float(np.linalg.norm(p[:k] - q[:k], axis=1).max()) * MM_PER_M, 4)


_CMAKE: Final = """cmake_minimum_required(VERSION 3.10)
project({package} C)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)

# Do not add -ffast-math here: controller.c refuses it.
add_library({package} STATIC controller/controller.c)
set_target_properties({package} PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(
  {package}
  PUBLIC $<BUILD_INTERFACE:${{CMAKE_CURRENT_SOURCE_DIR}}/controller>
         $<INSTALL_INTERFACE:include/{package}>)
if(UNIX)
  target_link_libraries({package} PUBLIC m)
endif()

# "ctest" sends the recorded run through the controller built here.
include(CTest)
if(BUILD_TESTING)
  add_executable(replay test/replay.c)
  target_link_libraries(replay PRIVATE {package})
  add_test(NAME replay COMMAND replay ${{CMAKE_CURRENT_SOURCE_DIR}}/test/recording.bin)
endif()

install(TARGETS {package} EXPORT {package}Config ARCHIVE DESTINATION lib)
install(FILES controller/controller.h controller/robot_config.h
        DESTINATION include/{package})
install(EXPORT {package}Config NAMESPACE {package}::
        DESTINATION lib/cmake/{package})
install(FILES package.xml DESTINATION share/{package})
"""

_PACKAGE_XML: Final = """<?xml version="1.0"?>
<package format="3">
  <name>{package}</name>
  <version>0.1.0</version>
  <description>Balance and walking controller for {robot}, generated by FormaMech.</description>
  <maintainer email="maintainer@example.com">maintainer</maintainer>
  <license>MIT</license>
  <buildtool_depend>cmake</buildtool_depend>
  <export>
    <build_type>cmake</build_type>
  </export>
</package>
"""

_README: Final = """# {package}

The controller that {what} `{robot}` in FormaMech, as C99. It takes the robot's state every
{period_ms:g} ms and gives each of the {count} motors a torque. No heap, no files, no other library
than the C maths library.

- `controller/` is the controller: `controller.h` is all you call. `robot_config.h` and
  `robot_data.h` are this robot{and_gait}.
- `test/` replays the simulated run and compares every command.

## Build and test

```bash
cmake -S . -B build && cmake --build build
cd build && ctest --verbose
```

Run the test on the robot's own computer: it says whether the build there gives the same torques
and how long a step takes. Or compile `controller/controller.c` into your program directly; any
C99 compiler will do, without `-ffast-math`.

In a ROS 2 workspace this folder is a package: `colcon build --packages-select {package}`, then in
your node's `CMakeLists.txt`:

```cmake
find_package({package} REQUIRED)
target_link_libraries(your_node {package}::{package})
```

## Use

```c
#include "controller.h"

static fmc_controller controller;
static fmc_command command;
double q[FMC_N], qd[FMC_N];

fmc_init(&controller);
/* then every {period_ms:g} ms: */
fmc_base_state(position, quaternion, velocity, gyro, q, qd); /* from your state estimate */
/* q[6 + j], qd[6 + j]: position and speed of joint j, from the encoders */
fmc_step(&controller, q, qd, &command);
/* send command.torque[j], command.velocity[j], command.damping[j] to the drive of joint j */
```

A drive applies `torque + damping * (velocity - measured velocity)` at its own rate. For drives
with the usual command (position, velocity, kp, kd, torque) that is kp = 0 and kd = damping.

Before the first step, bring the joints to the start position below, at rest, with both soles flat
on the floor. The robot may stand anywhere and face any way.

| j | joint | start | effort limit |
|---|---|---|---|
{joints}
{held}{part}
Look at `command.mode` after every step:

{modes}
- `FMC_OFF`: something was wrong and `command.fault` says what. Every torque is zero and the drives
  only damp, so the robot sinks down. Have it on a safety line until you trust it.

## What was tested

{tested}

## What was not

{limits}
"""


def _shown(value: float) -> str:
    """Three decimals, without a minus sign on zero."""
    return f"{round(value, 3) + 0.0:.3f}"


def _held_text(held: Sequence[Mapping[str, Any]]) -> str:
    if not held:
        return ""
    rows = [f"| `{j['joint']}` | {_shown(j['position'])} {j['unit']} |" for j in held]
    return (
        f"\nThe other {len(held)} joints were held still. Hold them there with their own "
        "position control, or the robot is not the one that was tested:\n\n"
        "| joint | held at |\n|---|---|\n" + "\n".join(rows) + "\n"
    )


def _part_text(part: PartBound | None) -> str:
    if part is None:
        return ""
    held = 100.0 * part.held_mpa / part.limit_mpa
    load = f", carrying {part.carried_kg:g} kg" if part.carried_kg > 0.0 else ""
    return (
        f"\n## Your part on the robot\n\n"
        f"The controller keeps the part mounted on the robot ({part.material}{load}) below "
        f"{part.held_mpa:.4g} MPa, {held:.0f}% of its limit of {part.limit_mpa:.4g} MPa (von "
        "Mises): it moves the joints so that their accelerations do not load the part more. "
        "`command.part_stress` is the stress that each step's motion puts in the part and "
        "`command.part_allowed` what the controller keeps it below, both as shares of the limit. "
        "`part_stress` is above `part_allowed` only when the robot could not keep its balance "
        "otherwise. A foot that lands and a push from outside load the part more than that; the "
        "rest of the limit is for them.\n\n"
        "This holds for the part and the load it was computed for. Mount another part or change "
        "the load, and the controller has to be exported again.\n"
    )


def _readme(
    motion: TestedMotion,
    package: str,
    robot: str,
    held: Sequence[Mapping[str, Any]],
    tested: str,
    limits: Sequence[str],
) -> str:
    walk = motion.motion == "walk"
    rows = [
        f"| {j['index']} | `{j['name']}` | {_shown(j['start'])} {j['unit']} "
        f"| {j['effort_limit']:g} {j['effort_unit']} |"
        for j in _joint_table(motion)
    ]
    return _README.format(
        package=package,
        robot=robot,
        what="walked" if walk else "balanced",
        and_gait=" and its walk" if walk else "",
        period_ms=MM_PER_M * motion.dt_s,
        count=len(rows),
        joints="\n".join(rows),
        held=_held_text(held),
        part=_part_text(motion.part),
        modes=(
            "- `FMC_STANDING` and `FMC_STEPPING`: the walk. After its last step the robot goes on\n"
            "  standing.\n"
            "- `FMC_STOPPED`: the step gate kept a foot on the floor because the balance was not\n"
            "  good enough to lift it. The robot stands where it is; `fmc_init` starts again."
            if walk
            else "- `FMC_STANDING`: it balances."
        ),
        tested=tested,
        limits="\n".join(f"- {line}" for line in limits),
    )


def _joint_table(motion: TestedMotion) -> list[dict[str, Any]]:
    robot = motion.setup.robot
    joints = robot.free.moving_joints[6:]
    start = to_display(robot.free, motion.q0)[6:]
    return [
        {
            "index": i,
            "name": j.name,
            "start": round(float(at), 6),
            "unit": "mm" if j.kind == "prismatic" else "deg",
            "effort_limit": float(limit),
            "effort_unit": "N" if j.kind == "prismatic" else "N m",
        }
        for i, (j, at, limit) in enumerate(
            zip(joints, start, robot.effort_limits, strict=True)
        )
    ]


def _version_line(compiler: str) -> str:
    done = subprocess.run(
        [compiler, "--version"], capture_output=True, text=True, timeout=30, check=False
    )
    return (done.stdout.splitlines() or [""])[0].strip()


def _replay(compiler: str, root: Path, build: Path) -> str:
    """Build and run the folder's own test; returns what it printed."""
    program = build / "replay.exe"
    compile_c(
        compiler,
        [
            f"-I{root / 'controller'}",
            *(root / "test" / "replay.c", root / "controller" / "controller.c"),
            *("-o", program),
        ],
    )
    done = subprocess.run(
        [str(program), str(root / "test" / "recording.bin")],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    if done.returncode != 0:
        raise ControllerMismatchError(
            "the C controller does not give the torques of the tested one: "
            + (done.stdout.strip() or f"exit code {done.returncode}")
        )
    return done.stdout.splitlines()[0]


def _drive(
    motion: TestedMotion, plant: StandPlant, controller: CompiledController
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The run with the C controller in charge, and what it did in it."""
    controller.restart()
    driven = ControlledByC(plant, controller)
    run = motion.run(driven)
    faults = [c.fault for c in driven.commands if c.fault]
    return run, {
        **outcome(run),
        "fault": FAULTS[faults[0]] if faults else None,
        "max_torque_difference_nm": float(f"{driven.max_torque_difference:.3g}"),
        "most_solver_steps": max(c.solver_steps for c in driven.commands),
        "not_converged_steps": sum(not c.converged for c in driven.commands),
        **(
            {}
            if motion.part is None
            else {
                "peak_part_share": round(max(c.part_stress for c in driven.commands), 6)
            }
        ),
    }


def _check(
    motion: TestedMotion,
    spec: ControllerSpec,
    root: Path,
    build: Path,
    tested: Mapping[str, Any],
    recording: FloatArray,
    *,
    mujoco_check: bool,
) -> dict[str, Any]:
    """Compile the folder and put its controller in charge of the simulated robot."""
    compiler = find_compiler()
    if compiler is None:
        return {
            "compiled": False,
            "reason": "no C compiler (gcc or clang) on this computer: build the folder and run "
            "its test on yours",
        }
    replay = _replay(compiler, root, build)
    with CompiledController(spec, root / "controller", build) as controller:
        run, native = _drive(motion, motion.native_plant(), controller)
        if (
            native["passed"] is not True
            or native["max_torque_difference_nm"] > TORQUE_TOLERANCE
            or native.get("steps_completed") != tested.get("steps_completed")
        ):
            raise ControllerMismatchError(
                f"with the C controller the robot does not do the same: {native['text']} "
                f"instead of {tested['text']}, torques up to "
                f"{native['max_torque_difference_nm']:g} N m apart"
            )
        mujoco = None
        if mujoco_check:
            other, mujoco = _drive(motion, motion.mujoco_plant(), controller)
            mujoco["path_gap_mm"] = _path_gap_mm(run, other)
        memory = controller.memory_bytes
        ms = controller.times_ms(recording)
    native["path_gap_mm"] = _path_gap_mm(tested["run"], run)
    return {
        "compiled": True,
        "compiler": _version_line(compiler),
        "machine": platform.machine(),
        "replay": replay,
        "native": native,
        "mujoco": mujoco,
        "memory_bytes": memory,
        "step_time_ms": {
            "mean": round(float(ms.mean()), 4),
            "p99": round(float(np.percentile(ms, 99.0)), 4),
            "max": round(float(ms.max()), 4),
            "available": round(MM_PER_M * motion.dt_s, 6),
        },
    }


def _limits(motion: TestedMotion, notes: Sequence[str]) -> list[str]:
    lines = [
        "The real robot. Everything above is simulation with a model of it.",
        "Your state estimate. In simulation the controller got the exact position, orientation "
        "and velocity of the base; on the robot they come from an estimator that you provide.",
        "Joint position and speed limits: the controller does not know them.",
    ]
    if motion.motion == "walk":
        lines.append(
            "Another walk. The number of steps, their length and their timing are part of the "
            "code: to change them, test the new walk and export it again."
        )
    return [*lines, *notes]


def export_controller(
    motion: TestedMotion,
    out_dir: Path,
    *,
    package: str,
    model_sha256: str,
    held_joints: Sequence[Mapping[str, Any]] = (),
    mujoco_check: bool = False,
    notes: Sequence[str] = (),
) -> dict[str, Any]:
    """Write ``out_dir / package`` with the controller of a tested stand or walk as C code.

    ``model_sha256`` names the saved robot that was tested, ``held_joints`` lists the joints it held
    still (:func:`~piginot.robotics.robot_runs.lock_joints_for_run`) and ``notes`` says what else
    about that test the C code leaves out. Returns the report with what was checked and every
    file's hash.
    """
    if _PACKAGE_RE.fullmatch(package) is None:
        raise ValueError(
            "package_name must be lower case letters, digits and '_', and start with a letter"
        )
    spec, robot, name = motion.spec(), motion.setup.robot, motion.setup.model.name
    recorded = RecordedPlant(motion.native_plant())
    python_run = motion.run(recorded)
    tested = {**outcome(python_run), "run": python_run}
    if not tested["passed"]:
        raise ValueError(f"the robot did not get there: {tested['text']}")
    limits = _limits(motion, notes)
    with tempfile.TemporaryDirectory(prefix="formamech_controller_") as scratch:
        root, build = Path(scratch) / package, Path(scratch) / "build"
        build.mkdir()
        names = write_controller(
            spec, root / "controller", title=f"{motion.motion} of {name}"
        )
        (root / "test").mkdir()
        (root / "controller" / "replay.c").rename(root / "test" / "replay.c")
        recording = recorded.recording
        recording.astype("<f8").tofile(root / "test" / "recording.bin")
        checks = _check(
            motion, spec, root, build, tested, recording, mujoco_check=mujoco_check
        )
        texts = {
            "CMakeLists.txt": _CMAKE.format(package=package),
            "package.xml": _PACKAGE_XML.format(package=package, robot=_xml(name)),
            "README.md": _readme(
                motion,
                package,
                name,
                held_joints,
                _tested_text(motion, tested, checks),
                limits,
            ),
        }
        for rel, text in texts.items():
            (root / rel).write_text(text, encoding="utf-8", newline="\n")
        paths = [
            *(f"controller/{n}" for n in names if n != "replay.c"),
            *("test/replay.c", "test/recording.bin", *texts),
        ]
        contents = {rel: (root / rel).read_bytes() for rel in sorted(paths)}
    files = [
        {"path": f"{package}/{rel}", "sha256": hashlib.sha256(data).hexdigest()}
        for rel, data in contents.items()
    ]
    manifest: dict[str, Any] = {
        "schema": CONTROLLER_EXPORT_SCHEMA,
        "package": package,
        "motion": motion.motion,
        "robot": name,
        "model_sha256": model_sha256,
        "control_period_s": motion.dt_s,
        "joints": _joint_table(motion),
        "held_joints": [dict(j) for j in held_joints],
        "feet": list(robot.feet),
        "part": None
        if motion.part is None
        else {
            k: v
            for k, v in motion.part.document().items()
            if k not in ("schema", "stress", "nodes_mm")
        }
        | {"nodes": len(motion.part.nodes_mm)},
        "files": files,
        "not_tested": limits,
    }
    manifest["manifest_sha256"] = hashlib.sha256(
        canonical_json_bytes(manifest)
    ).hexdigest()
    contents[MANIFEST_NAME] = json.dumps(
        manifest, indent=2, ensure_ascii=False
    ).encode()
    for rel, data in contents.items():
        target = out_dir / package / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    tested.pop("run")
    return {**manifest, "python": tested, "checks": checks}


def _xml(text: str) -> str:
    from xml.sax.saxutils import escape

    return escape(text)


def _tested_text(
    motion: TestedMotion, tested: Mapping[str, Any], checks: Mapping[str, Any]
) -> str:
    push = ""
    if motion.push is not None:
        force = float(np.linalg.norm(motion.push.force_n))
        push = f", with a push of {force:.0f} N for {motion.push.duration_s:g} s"
    first = f"In simulation with the Python controller{push}: {tested['text']}."
    if not checks["compiled"]:
        return f"{first} The C code was not compiled there: {checks['reason']}."
    lines = [
        first,
        f"The same run with this C code in charge: {checks['native']['text']}, with torques "
        f"within {TORQUE_TOLERANCE:g} N m of Python's.",
    ]
    if checks["mujoco"] is not None:
        lines.append(f"With this C code in MuJoCo: {checks['mujoco']['text']}.")
    if motion.part is not None:
        peak = float(checks["native"]["peak_part_share"])
        lines.append(
            f"It planned for at most {100.0 * peak:.0f}% of the mounted part's stress limit."
        )
    return "\n".join(lines)


__all__ = (
    "CONTROLLER_EXPORT_SCHEMA",
    "ControllerMismatchError",
    "TestedMotion",
    "export_controller",
    "outcome",
)
