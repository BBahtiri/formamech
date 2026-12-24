"""Write the balance and walking controller as C99 for one robot, and run that C from Python.

``controller_c/controller.c`` is the controller of :mod:`piginot.robotics.humanoid_balance` and
:mod:`piginot.robotics.humanoid_walk` in C: the robot's state, the balance QP with its solver, and
the walk with its step gate. It is written once, by hand, and does not change from robot to robot.
What does change is data, which :func:`robot_config` and :func:`robot_data` write next to it: the
robot's bodies and joints, the gait's plan, the gains and the limits. Numbers are written with all
their digits, so the C starts from exactly the values that Python used.

:class:`CompiledController` builds the two into a library and steps it from Python, and
:class:`ControlledByC` puts it in the place of a simulated robot's Python controller: the run's
torques then come from the C code.
"""

from __future__ import annotations

import ctypes
import math
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Any, Final

import numpy as np
from numpy.typing import NDArray

from piginot.robotics.floating_base import FallLimits, GroundContact
from piginot.robotics.humanoid_balance import (
    DRIVE_KD,
    BalanceGains,
    FreeRobot,
    StandPlant,
)
from piginot.robotics.humanoid_walk import (
    PREVIEW_DT_S,
    WALK_GAINS,
    WalkPlan,
)
from piginot.robotics.part_bound import (
    REST_ROOM,
    SECOND_SOLVE,
    SLACK_CURVATURE,
    SLACK_PRICE,
    PartBound,
    PartRows,
)
from piginot.robotics.rigid_body import STANDARD_GRAVITY_M_S2

if TYPE_CHECKING:
    from piginot.robotics.floating_base import ContactPoint, ContactState, Drive
    from piginot.robotics.rigid_body import KinematicTree
    from piginot.robotics.tree_state import TreeState, TreeStateEvaluator

FloatArray = NDArray[np.float64]

CORE_FILES: Final = ("controller.h", "controller.c", "replay.c")
"""The C files that are the same for every robot."""

FAULTS: Final = (
    "none",
    "a coordinate or a rate was not a finite number",
    "the first state was not near the start position, at rest",
    "the base dropped too low",
    "the base tilted too far",
    "a foot rolled onto its edge",
    "a foot on the floor slid too far",
    "the torques could not be computed",
)
"""What ``fmc_fault`` says, by its value."""


@dataclass(frozen=True, slots=True)
class ControllerSpec:
    """Everything the C controller is built from: the robot, what it should do and its limits."""

    robot: FreeRobot
    q0: FloatArray  # (n,) where it starts, at rest: the pose it goes back to
    dt_s: float
    friction_mu: float
    plan: WalkPlan | None = None  # None: stand
    gate_m: float = 0.02
    fall: FallLimits = FallLimits()
    part: PartBound | None = None  # the mounted part it keeps below its stress limit
    # How far from q0 the first state may be, wherever on the floor the robot stands. Flat soles
    # matter most: of 70 random starts of the demo biped and the Unitree G1, all 36 with every sole
    # point within 3.9 mm of the floor walked, 16 of the other 34 fell. All 77 random starts within
    # the limits below walked.
    start_tolerance_m: float = 0.03
    start_tolerance_rad: float = 0.05
    start_flatness_m: float = 1.5e-3
    start_speed_m_s: float = 0.05
    start_speed_rad_s: float = 0.1

    @property
    def gains(self) -> BalanceGains:
        return BalanceGains() if self.plan is None else WALK_GAINS

    @property
    def joint_names(self) -> tuple[str, ...]:
        return tuple(j.name for j in self.robot.free.moving_joints[6:])


def _number(value: float) -> str:
    """A C double constant with every digit of ``value``."""
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"the controller's data has the value {v}")
    return repr(v)


def _nested(values: Any) -> str:
    if isinstance(values, (list, tuple, np.ndarray)):
        return "{" + ", ".join(_nested(v) for v in values) + "}"
    if isinstance(values, (bool, int, np.integer, np.bool_)):
        return str(int(values))
    return _number(values)


def _array(kind: str, name: str, values: Any) -> str:
    """One ``static const`` array; a row of the first dimension per line."""
    a = np.asarray(values)
    size = "".join(f"[{d}]" for d in a.shape)
    if a.ndim == 1:
        body = _nested(a)
    else:
        body = "{\n" + ",\n".join(f"    {_nested(row)}" for row in a) + "}"
    return f"static const {kind} {name}{size} = {body};\n"


def _text(name: str) -> str:
    """A C string constant; anything but plain characters is written as an octal escape."""
    out = []
    for byte in name.encode("utf-8"):
        plain = 32 <= byte < 127 and chr(byte) not in '"\\?'
        out.append(chr(byte) if plain else f"\\{byte:03o}")
    return '"' + "".join(out) + '"'


def _comment(text: str) -> str:
    """``text`` as a C comment.

    It names the robot, which comes from a file somebody else may have written: nothing in it may
    end the comment, because what follows is compiled.
    """
    return f"/* {re.sub(r'[^A-Za-z0-9_ .,:-]', '_', text)} */\n"


def _defines(values: Iterable[tuple[str, float | int, str]]) -> str:
    return "".join(
        f"#define {name} {v if isinstance(v, int) else _number(v)} /* {note} */\n"
        for name, v, note in values
    )


def robot_config(spec: ControllerSpec, *, header: str) -> str:
    """``robot_config.h``: the sizes and the control period, which the controller's user needs."""
    robot, plan = spec.robot, spec.plan
    steps = 0 if plan is None else len(plan.steps)
    return (
        f"{_comment(header)}#ifndef FORMAMECH_ROBOT_CONFIG_H\n"
        "#define FORMAMECH_ROBOT_CONFIG_H\n\n"
        + _defines(
            (
                ("FMC_JOINTS", robot.tree.n - 6, "joints with a motor"),
                ("FMC_POINTS", len(robot.points), "points of the soles"),
                ("FMC_FEET", len(robot.feet), "feet"),
                ("FMC_STEPS", steps, "footsteps of the walk, 0 to stand"),
                ("FMC_STEP_SLOTS", max(steps, 1), "the same, at least 1"),
                (
                    "FMC_PART_NODES",
                    0 if spec.part is None else len(spec.part.nodes_mm),
                    "nodes of the mounted part it looks after, 0 without one",
                ),
                ("FMC_DT_S", spec.dt_s, "time between two calls of fmc_step, s"),
                (
                    "FMC_MAX_NEWTON_STEPS",
                    spec.gains.qp_max_iter,
                    "most linear solves per call",
                ),
            )
        )
        + "\n#endif\n"
    )


def _plan_rows(plan: WalkPlan) -> FloatArray:
    """The planned CoM: x position, velocity, acceleration, jerk, then y, a row per sample."""
    parts = (
        plan.com_m,
        plan.com_velocity_m_s,
        plan.com_acceleration_m_s2,
        plan.com_jerk_m_s3,
    )
    return np.concatenate(
        [np.stack([p[:, axis] for p in parts], axis=1) for axis in (0, 1)], axis=1
    )


def _part_data(spec: ControllerSpec) -> str:
    """The mounted part: where it is and the stress each of its twelve loads makes."""
    if spec.part is None:
        return ""
    part = PartRows(spec.part, spec.robot.tree)
    return (
        "\n/* The part mounted on the robot. The five numbers per node are the stress over the\n"
        " * part's limit for one unit of each load: the acceleration of its origin less gravity\n"
        " * (m/s^2), then the 3 x 3 matrix of its turning (rad/s^2). Their length is von Mises. */\n"
        + _array("double", "fmc_part_rotation", part.rotation)
        + _array("double", "fmc_part_position", part.position)
        + _array("double", "fmc_part_load", part.per_load)
        + _defines(
            (
                ("FMC_PART_BODY", part.body, "the body that carries it"),
                ("FMC_PART_LIMIT_MPA", spec.part.limit_mpa, "von Mises"),
                ("FMC_PART_HELD", part.held, "share of it that the controller keeps"),
                (
                    "FMC_PART_REST_ROOM",
                    REST_ROOM,
                    "beyond the stress at rest, whatever the limit",
                ),
                ("FMC_PART_SLACK_PRICE", SLACK_PRICE, "of going over it"),
                ("FMC_PART_SLACK_CURVATURE", SLACK_CURVATURE, ""),
                ("FMC_PART_SECOND_SOLVE", SECOND_SOLVE, "excess that asks for one"),
            )
        )
    )


def robot_data(spec: ControllerSpec, *, header: str) -> str:
    """``robot_data.h``: the robot, the plan, the gains and the limits, for ``controller.c``."""
    robot, plan, g, fall = spec.robot, spec.plan, spec.gains, spec.fall
    if g.contact_band_m_s2 is not None:
        raise ValueError("the C controller has no contact band")
    tree = robot.tree
    n, joints = tree.n, tree.model.moving_joints
    q0 = np.asarray(spec.q0, dtype=np.float64)
    if q0.shape != (n,):
        raise ValueError(f"the start position needs {n} values")
    frame_r, frame_p = tree.joint_frames
    bodies = tree.body_inertia
    mass = sum(float(b.mass_kg) for b in bodies)
    foot_of = {name: i for i, name in enumerate(robot.feet)}
    point_frames = [tree.frames[c.link] for c in robot.points]
    foot_frames = [tree.frames[f] for f in robot.feet]
    state = _evaluator(robot)(q0, np.zeros(n))
    weight = mass * abs(float(STANDARD_GRAVITY_M_S2[2]))
    # A stand has no plan; the controller never reads this one row.
    rows = np.zeros((1, 8)) if plan is None else _plan_rows(plan)
    steps = () if plan is None else plan.steps
    first = q0[2]
    out = [
        f"{_comment(header)}#ifndef FORMAMECH_ROBOT_DATA_H\n#define FORMAMECH_ROBOT_DATA_H\n\n",
        "/* The robot: a tree of bodies, each moved by one coordinate. The first six are the free\n"
        " * base's; a body comes after the one that carries it. */\n",
        _array("int", "fmc_parent", [int(p) for p in tree.parent]),
        _array("int", "fmc_joint_slides", [int(j.kind == "prismatic") for j in joints]),
        _array("double", "fmc_joint_rotation", frame_r),
        _array("double", "fmc_joint_position", frame_p),
        _array("double", "fmc_joint_axis", [j.axis for j in joints]),
        _array("double", "fmc_joint_armature", tree.armature.numpy()),
        _array("double", "fmc_joint_damping", tree.damping.numpy()),
        _array("double", "fmc_joint_friction", tree.friction.numpy()),
        _array("double", "fmc_effort_limit", robot.effort),
        _array("double", "fmc_body_mass", [float(b.mass_kg) for b in bodies]),
        _array("double", "fmc_body_com", [b.com_m for b in bodies]),
        _array("double", "fmc_body_inertia", [b.inertia_kg_m2 for b in bodies]),
        _defines(
            (
                (
                    "FMC_HEAVIEST_BODY",
                    int(np.argmax([b.mass_kg for b in bodies])),
                    "its origin is where moments are taken",
                ),
                ("FMC_MASS_KG", mass, "all moving bodies"),
            )
        ),
        "\n/* The feet and the points of their soles. */\n",
        _array("int", "fmc_foot_body", [f.body for f in foot_frames]),
        _array("double", "fmc_foot_offset", [f.offset.r for f in foot_frames]),
        _array("int", "fmc_point_body", [f.body for f in point_frames]),
        _array("int", "fmc_point_foot", [foot_of[c.link] for c in robot.points]),
        _array(
            "double",
            "fmc_point_offset",
            [
                f.offset.apply(np.asarray(c.point_m, dtype=np.float64))
                for f, c in zip(point_frames, robot.points, strict=True)
            ],
        ),
        _defines((("FMC_FRICTION_MU", spec.friction_mu, "of the soles on the floor"),)),
        "\n/* The walk: the planned centre of mass and the footsteps. */\n",
        _array("double", "fmc_plan", rows),
        _array("int", "fmc_step_foot", [foot_of[s.foot] for s in steps] or [0]),
        _array("double", "fmc_step_liftoff", [s.liftoff_s for s in steps] or [0.0]),
        _array("double", "fmc_step_touchdown", [s.touchdown_s for s in steps] or [0.0]),
        _array(
            "double",
            "fmc_step_displacement",
            [s.displacement_m for s in steps] or [(0.0, 0.0)],
        ),
        _defines(
            (
                ("FMC_PLAN_SAMPLES", int(rows.shape[0]), "rows of fmc_plan"),
                ("FMC_PLAN_DT_S", PREVIEW_DT_S, "between two of them, s"),
                (
                    "FMC_COM_HEIGHT_M",
                    float(state.com_m[2]) if plan is None else plan.com_height_m,
                    "of the centre of mass",
                ),
                (
                    "FMC_OMEGA_1_S",
                    1.0 if plan is None else plan.omega_1_s,
                    "sqrt(g / that height)",
                ),
                ("FMC_GATE_M", spec.gate_m, "the step gate"),
                (
                    "FMC_DOUBLE_SUPPORT_S",
                    1.0 if plan is None else plan.gait.double_support_s,
                    "on both feet between steps",
                ),
                (
                    "FMC_SWING_HEIGHT_M",
                    0.0 if plan is None else plan.gait.swing_height_m,
                    "of the foot in the air",
                ),
            )
        ),
        "\n/* The balance QP: gains (1/s^2 and 1/s) and weights of its tasks. */\n",
        _defines(
            (
                ("FMC_COM_KP", g.com_kp, "centre of mass"),
                ("FMC_COM_KD", g.com_kd, ""),
                ("FMC_COM_WEIGHT", g.com_weight, ""),
                ("FMC_BASE_KP", g.base_kp, "the base's orientation"),
                ("FMC_BASE_KD", g.base_kd, ""),
                ("FMC_BASE_WEIGHT", g.base_weight, ""),
                ("FMC_YAW_WEIGHT", g.yaw_weight, ""),
                ("FMC_FEET_KP", g.feet_kp, "the soles"),
                ("FMC_FEET_KD", g.feet_kd, ""),
                ("FMC_FEET_WEIGHT", g.feet_weight, ""),
                ("FMC_POSTURE_KP", g.posture_kp, "the joints' start position"),
                ("FMC_POSTURE_KD", g.posture_kd, ""),
                ("FMC_POSTURE_WEIGHT", g.posture_weight, ""),
                ("FMC_FORCE_WEIGHT", g.force_weight, "even floor forces"),
                ("FMC_INTERNAL_FORCE_WEIGHT", g.internal_force_weight, ""),
                ("FMC_ACCEL_WEIGHT", g.accel_weight, "small accelerations"),
                (
                    "FMC_VELOCITY_TERMS",
                    int(g.velocity_terms),
                    "with the dJ/dt qd terms",
                ),
                ("FMC_FORCE_SCALE_N", weight / len(robot.points), "one point's share"),
            )
        ),
        _part_data(spec),
        "\n/* The drives. */\n",
        _defines(
            (
                ("FMC_DRIVE_DAMPING", DRIVE_KD, "N m s/rad"),
                (
                    "FMC_DRIVE_WITHIN_EFFORT",
                    int(plan is not None),
                    "damp only with the effort the torque leaves",
                ),
            )
        ),
        "\n/* When the controller refuses to start, and when it switches itself off. */\n",
        _defines(
            (
                ("FMC_START_TOLERANCE_M", spec.start_tolerance_m, "of the base"),
                ("FMC_START_TOLERANCE_RAD", spec.start_tolerance_rad, "of a joint"),
                ("FMC_START_FLATNESS_M", spec.start_flatness_m, "of the soles"),
                ("FMC_START_SPEED_M_S", spec.start_speed_m_s, ""),
                ("FMC_START_SPEED_RAD_S", spec.start_speed_rad_s, ""),
                (
                    "FMC_MIN_HEIGHT_M",
                    fall.min_height_fraction * float(first),
                    "of the base",
                ),
                ("FMC_MAX_TILT_RAD", math.radians(fall.max_tilt_deg), "of the base"),
                (
                    "FMC_MAX_FOOT_TILT_RAD",
                    math.radians(fall.max_foot_tilt_deg),
                    "standing only",
                ),
                ("FMC_MAX_SLIP_M", fall.max_slip_m, "of a foot on the floor"),
            )
        ),
        "\n/* What controller.h declares. */\n",
        "const char *const fmc_joint_names[FMC_JOINTS] = {\n"
        + ",\n".join(f"    {_text(name)}" for name in spec.joint_names)
        + "};\n",
        "const char *const fmc_foot_names[FMC_FEET] = {"
        + ", ".join(_text(name) for name in robot.feet)
        + "};\n",
        f"const double fmc_start_position[FMC_N] = {_nested(q0)};\n",
        "\n#endif\n",
    ]
    return "".join(out).replace(" /*  */", "")


def _evaluator(robot: FreeRobot) -> TreeStateEvaluator:
    from piginot.robotics.tree_state import TreeStateEvaluator

    return TreeStateEvaluator(
        robot.tree, tuple((c.link, c.point_m) for c in robot.points)
    )


def write_controller(spec: ControllerSpec, out_dir: Path, *, title: str) -> list[str]:
    """Write the controller's C files for ``spec`` into ``out_dir``; returns their names."""
    header = f"{title}: generated by FormaMech, do not edit."
    texts = {
        "robot_config.h": robot_config(spec, header=header),
        "robot_data.h": robot_data(spec, header=header),
    }
    core = resources.files("piginot.robotics") / "controller_c"
    for name in CORE_FILES:
        texts[name] = (core / name).read_text(encoding="utf-8")
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, text in texts.items():
        (out_dir / name).write_text(text, encoding="utf-8", newline="\n")
    return sorted(texts)


# --------------------------------------------------------------------------- running the C


@dataclass(frozen=True, slots=True)
class CCommand:
    """What one ``fmc_step`` asked for, as Python values."""

    torque: FloatArray  # (joints,)
    velocity: FloatArray
    damping: FloatArray
    mode: int
    stop: int
    fault: int
    swing_foot: int
    steps_landed: int
    solver_steps: int
    converged: bool
    part_stress: float  # shares of the mounted part's limit, 0 without one
    part_allowed: float


_BRIDGE: Final = """
#include "controller.h"
static fmc_controller controller;
static fmc_command command;
void bridge_init(void) { fmc_init(&controller); }
void bridge_step(const double *q, const double *qd, double *joints, int *status) {
    fmc_step(&controller, q, qd, &command);
    for (int j = 0; j < FMC_JOINTS; ++j) {
        joints[j] = command.torque[j];
        joints[FMC_JOINTS + j] = command.velocity[j];
        joints[2 * FMC_JOINTS + j] = command.damping[j];
    }
    joints[3 * FMC_JOINTS] = command.part_stress;
    joints[3 * FMC_JOINTS + 1] = command.part_allowed;
    status[0] = (int)command.mode;
    status[1] = (int)command.stop;
    status[2] = (int)command.fault;
    status[3] = command.swing_foot;
    status[4] = command.steps_landed;
    status[5] = command.solver_steps;
    status[6] = command.solver_converged;
}
unsigned long bridge_memory(void) { return (unsigned long)sizeof controller; }
"""


def _own_time() -> float:
    """Seconds this thread has computed for, so pauses by the computer do not count.

    Windows counts them in steps far longer than one of ours: there, the time that passed.
    """
    return time.perf_counter() if sys.platform == "win32" else time.thread_time()


def find_compiler() -> str | None:
    """A C compiler of this computer that builds the controller's library, or None.

    Clang on Windows builds for Microsoft's linker, which takes other options.
    """
    return shutil.which("gcc") or (
        None if sys.platform == "win32" else shutil.which("clang")
    )


def compile_c(compiler: str, arguments: Sequence[str | Path]) -> None:
    """Run ``compiler``; raises when it fails.

    Warnings are left to the tests: compilers differ in what they warn about, and that is no reason
    to refuse somebody's export.
    """
    done = subprocess.run(
        [compiler, "-std=c99", "-O2", *map(str, arguments), "-lm"],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    if done.returncode != 0:
        raise RuntimeError(
            f"the exported controller did not compile with {Path(compiler).name}: "
            f"{done.stderr.strip()[:2000]}"
        )


class CompiledController:
    """The exported C controller of a folder, compiled and callable from Python.

    A library holds one controller. Use it as a context manager, so the library is let go of.
    """

    def __init__(self, spec: ControllerSpec, source_dir: Path, build_dir: Path) -> None:
        compiler = find_compiler()
        if compiler is None:
            raise RuntimeError("no C compiler (gcc or clang) on this computer")
        self.compiler = compiler
        build_dir.mkdir(parents=True, exist_ok=True)
        bridge = build_dir / "bridge.c"
        bridge.write_text(_BRIDGE, encoding="utf-8")
        library = build_dir / ("bridge.dll" if sys.platform == "win32" else "bridge.so")
        compile_c(
            compiler,
            [
                *("-shared", "-fPIC", f"-I{source_dir}"),
                *(bridge, source_dir / "controller.c", "-o", library),
            ],
        )
        self._lib = ctypes.CDLL(str(library.resolve()))
        self._lib.bridge_memory.restype = ctypes.c_ulong
        self.memory_bytes = int(self._lib.bridge_memory())
        self.joints = spec.robot.tree.n - 6
        self._out: FloatArray = np.zeros(3 * self.joints + 2)
        self._status = (ctypes.c_int * 7)()
        self.restart()

    def __enter__(self) -> CompiledController:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        value: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        """Unload the library; Windows keeps its file locked until then."""
        from piginot.export.c99_codegen import _unload_shared_library

        _unload_shared_library(self._lib)

    def restart(self) -> None:
        """``fmc_init``: the next step is the first one of a new run."""
        self._lib.bridge_init()

    def step(self, q: FloatArray, qd: FloatArray) -> CCommand:
        """One ``fmc_step`` at the state ``q``, ``qd``."""
        a = np.ascontiguousarray(q, dtype=np.float64)
        b = np.ascontiguousarray(qd, dtype=np.float64)
        size = self.joints + 6
        if a.shape != (size,) or b.shape != (size,):
            raise ValueError(f"the controller needs {size} coordinates and rates")
        self._call(a, b)
        torque, velocity, damping = self._out[:-2].reshape(3, self.joints).copy()
        mode, stop, fault, swing, landed, solves, converged = self._status
        return CCommand(
            torque=torque,
            velocity=velocity,
            damping=damping,
            mode=mode,
            stop=stop,
            fault=fault,
            swing_foot=swing,
            steps_landed=landed,
            solver_steps=solves,
            converged=bool(converged),
            part_stress=float(self._out[-2]),
            part_allowed=float(self._out[-1]),
        )

    def _call(self, q: FloatArray, qd: FloatArray) -> None:
        pointers = [ctypes.c_void_p(v.ctypes.data) for v in (q, qd, self._out)]
        self._lib.bridge_step(*pointers, self._status)

    def times_ms(self, recording: FloatArray, passes: int = 3) -> FloatArray:
        """How long each step of a recorded run takes on this computer.

        The run is repeated ``passes`` times and every step counts with its fastest: the rest of
        what the computer does in between is not the controller's.
        """
        size = self.joints + 6
        states = [(row[:size].copy(), row[size : 2 * size].copy()) for row in recording]
        took = np.empty((passes, len(states)))
        for once in took:
            self.restart()
            for i, (q, qd) in enumerate(states):
                began = _own_time()
                self._call(q, qd)
                once[i] = 1000.0 * (_own_time() - began)
        self.restart()
        fastest: FloatArray = took.min(axis=0)
        return fastest


# --------------------------------------------------------------------------- the simulated robot


class _WrappedPlant:
    """A simulated robot that does something more at every step."""

    def __init__(self, plant: StandPlant) -> None:
        self.plant = plant
        self.tree: KinematicTree = plant.tree
        self.points: tuple[ContactPoint, ...] = plant.points
        self.ground: GroundContact = plant.ground

    @property
    def name(self) -> str:
        return self.plant.name

    @property
    def evaluate(self) -> TreeStateEvaluator:
        return self.plant.evaluate

    def warm_up(self, state: TreeState, dt_s: float) -> None:
        self.plant.warm_up(state, dt_s)


class RecordedPlant(_WrappedPlant):
    """Keeps the state and the command of every step, for the C code to be compared with."""

    def __init__(self, plant: StandPlant) -> None:
        super().__init__(plant)
        self._rows: list[FloatArray] = []

    @property
    def recording(self) -> FloatArray:
        """A row per step: ``q``, ``qd``, then every joint's torque and velocity command."""
        return np.array(self._rows)

    def step(
        self,
        state: TreeState,
        tau: FloatArray,
        dt_s: float,
        *,
        external: FloatArray | None = None,
        drive: Drive | None = None,
        drive_velocity: FloatArray | None = None,
    ) -> tuple[FloatArray, FloatArray, ContactState]:
        assert drive_velocity is not None  # the balance controller always gives one
        self._rows.append(
            np.concatenate([state.q, state.qd, tau[6:], drive_velocity[6:]])
        )
        return self.plant.step(
            state,
            tau,
            dt_s,
            external=external,
            drive=drive,
            drive_velocity=drive_velocity,
        )


class ControlledByC(_WrappedPlant):
    """A simulated robot that takes its commands from the C controller.

    The Python controller of the run still works out its own command from the same state. That one
    goes nowhere: it is only compared with the C code's.
    """

    def __init__(self, plant: StandPlant, controller: CompiledController) -> None:
        super().__init__(plant)
        self.controller = controller
        self.commands: list[CCommand] = []
        self.max_torque_difference = 0.0
        self.max_velocity_difference = 0.0

    def step(
        self,
        state: TreeState,
        tau: FloatArray,
        dt_s: float,
        *,
        external: FloatArray | None = None,
        drive: Drive | None = None,
        drive_velocity: FloatArray | None = None,
    ) -> tuple[FloatArray, FloatArray, ContactState]:
        assert drive is not None and drive_velocity is not None
        command = self.controller.step(state.q, state.qd)
        self.commands.append(command)
        self.max_torque_difference = max(
            self.max_torque_difference, float(np.abs(command.torque - tau[6:]).max())
        )
        self.max_velocity_difference = max(
            self.max_velocity_difference,
            float(np.abs(command.velocity - drive_velocity[6:]).max()),
        )
        base = np.zeros(6)
        return self.plant.step(
            state,
            np.concatenate([base, command.torque]),
            dt_s,
            external=external,
            drive=(drive[0], np.concatenate([base, command.damping]), drive[2]),
            drive_velocity=np.concatenate([base, command.velocity]),
        )


__all__ = (
    "CORE_FILES",
    "FAULTS",
    "CCommand",
    "CompiledController",
    "ControlledByC",
    "ControllerSpec",
    "RecordedPlant",
    "compile_c",
    "find_compiler",
    "robot_config",
    "robot_data",
    "write_controller",
)
