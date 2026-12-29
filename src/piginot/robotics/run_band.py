"""How far may the real robot be off from a planned run, and does its log fit?

A simulation is one robot: the masses of the CAD model, the friction that was fitted or guessed, the
payload as ordered. The real one differs a little in each. So a planned run is driven with many
robots that could all be the real one, each by its own position control: friction, rotor inertia,
masses, centres of mass, payload and the stiffness of the servo differ as much as is known or stated
(:class:`Spread`). What they do is the band:

* how far the tool is off the planned path, and each joint's position and torque over the run, so
  that the whole run of a robot like these stays inside with the chance that was asked for
  (:func:`tube`);
* how many of them come to a torque or speed limit, or take the part over its stress limit;
* how much narrower the band gets when one of the unknowns is known, so that you know what is worth
  measuring.

A log of the real robot is then held against the band (:func:`check_log`). The torque is predicted
along the motion that was measured, so that this does not hang on the robot's servo. When the log
does not fit, the smallest set of causes that explains it is named: a payload that is heavier than
said, or a joint that rubs more than the model.

The band is as good as the spread that it is given. What no robot in it does (a cable that pulls, a
gearbox that gives way, a collision) is not in it, and shows as a log that does not fit.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Final

import numpy as np
import torch
from numpy.typing import NDArray

from piginot.fem.inertial_loads_3d import load_coefficients
from piginot.identify.joint_drives import JointLog, _derivatives
from piginot.robotics.rigid_body import (
    KinematicTree,
    semi_implicit_euler_step,
    spatial_inertia,
)
from piginot.robotics.robot_model import RobotModel
from piginot.robotics.robot_runs import (
    _HOLD_STIFFNESS_SHARE,
    MM_PER_M,
    PART_LINK_NAME,
    JointServo,
)
from piginot.robotics.working_limits import PartOnTool, seal

FloatArray = NDArray[np.float64]

RUN_BAND_SCHEMA: Final = "formamech.run-band-v1"
FRICTION: Final = "friction"
ROTOR: Final = "rotor_inertia"
MASSES: Final = "masses"
PAYLOAD: Final = "payload"
SERVO: Final = "servo"
CAUSES: Final = (FRICTION, ROTOR, MASSES, PAYLOAD, SERVO)
SCOPE: Final = (
    "Rigid-body simulations of robots that differ from the robot file as stated here, each behind a "
    "simulated position control. What differs in another way, such as a gearbox that gives way, a "
    "cable or a collision, is not in the band. The chance holds for robots drawn like these, and "
    "nothing here is a measurement unless a log of the real robot was given. The chance was confirmed "
    "on simulated robots only: on 7 recorded motions of a real SO-101 arm it held in none (How much "
    "the band is worth, in docs/bring-your-own-robot.md)."
)
_STILL: Final = 0.02
"""Below this speed (rad/s or m/s) friction can point either way."""
_SHOWN: Final = 240
"""So many moments of a run are written into a report."""
_MOST_VALUES: Final = 40_000_000
_LOG_SAMPLES: Final = 2500
_CAUSES_NAMED: Final = 3
_LATE_S: Final = 0.3
"""So much ahead of its time or behind it, the tool still counts as on its path."""
_TICKS: Final = 2
"""The torque band also holds a robot that does the same this many ticks earlier or later."""
_HELD: Final = 0.2
"""A robot that moves a joint less than this share of the run's way holds it (almost) still."""
_LEAST_TURN: Final = 0.002
_LEAST_SLIDE_M: Final = 0.0002
_LEAST_TORQUE: Final = 0.001
_LEAST_OFF_MM: Final = 0.1
"""The least spread that a band takes a signal to have: of a joint ``_LEAST_TURN`` rad or
``_LEAST_SLIDE_M`` m, of a torque this share of the effort limit, of the tool's distance
``_LEAST_OFF_MM``."""
_ROOM: Final = 1.5
"""The distance from the path at one moment has this much room over its own quantile, so that the
largest distance of the run decides, not the moment at which a robot happens to be far off."""
_FOLLOWS: Final = math.radians(15.0)
"""A log with every joint this close to the plan (rad, or m of a slider) follows it."""
STRAY_SHARE: Final = 0.01
STRAY_USE: Final = 1.25
"""A log still fits with this share of its torques outside the band, none by more than this times its
half width. Where a joint turns around, friction is not as simple as the model's."""


@dataclass(frozen=True, eq=False)
class PerJoint:
    """What is known of one value of every joint, ``(n,)`` each.

    ``off`` is the standard deviation where ``fitted`` says that a log of the robot fixed the value,
    else the most that it may be off, either way. No value is below zero.
    """

    middle: FloatArray
    off: FloatArray
    fitted: NDArray[np.bool_]

    @staticmethod
    def about(middle: Sequence[float], share: float) -> PerJoint:
        """Known to within a share of each value."""
        at = np.asarray(middle, dtype=np.float64)
        return PerJoint(at, share * at, np.zeros(at.size, dtype=np.bool_))

    def draw(self, count: int, rng: np.random.Generator) -> FloatArray:
        guess = rng.uniform(-1.0, 1.0, (count, self.middle.size))
        measured = rng.standard_normal((count, self.middle.size))
        drawn = self.middle + self.off * np.where(self.fitted, measured, guess)
        return np.asarray(np.maximum(drawn, 0.0), dtype=np.float64)


@dataclass(frozen=True, eq=False)
class Spread:
    """How far the real robot may be from its model. The shares and ``centre_m`` are the most that
    these may be off, either way."""

    coulomb: PerJoint
    viscous: PerJoint
    rotor: PerJoint
    mass_share: float
    centre_m: float
    payload_kg: tuple[float, float]
    servo_share: float


@dataclass(frozen=True, eq=False)
class Robots:
    """Robots that could be the real one, one per row."""

    coulomb: FloatArray  # (B, n)
    viscous: FloatArray
    rotor: FloatArray
    mass_factor: FloatArray
    centre_m: FloatArray  # (B, n, 3), how far each body's centre of mass is off
    payload_kg: FloatArray  # (B,)
    servo: FloatArray  # (B,), the servo's stiffness over the one that is simulated

    def __len__(self) -> int:
        return int(self.payload_kg.size)

    def first(self, count: int) -> Robots:
        return _each(lambda f: np.asarray(getattr(self, f))[:count])

    def _inertias(self, tree: KinematicTree, k: int) -> list[FloatArray]:
        """The spatial inertia of each body of the ``k``-th robot."""
        out = []
        for i, body in enumerate(tree.body_inertia):
            f = float(self.mass_factor[k, i])
            x, y, z = np.asarray(body.com_m) + self.centre_m[k, i]
            xx, yy, zz = ((f * a, f * b, f * c) for a, b, c in body.inertia_kg_m2)
            real = replace(
                body,
                mass_kg=f * body.mass_kg,
                com_m=(float(x), float(y), float(z)),
                inertia_kg_m2=(xx, yy, zz),
            )
            out.append(spatial_inertia(real))
        return out

    def of(self, tree: KinematicTree, k: int | None = None) -> KinematicTree:
        """``tree`` as all of these robots, or as the ``k``-th."""
        inertia = np.array(
            [self._inertias(tree, b) for b in range(len(self))]
            if k is None
            else self._inertias(tree, k)
        )
        pick: Any = slice(None) if k is None else k
        return tree.many(
            inertia,
            armature=self.rotor[pick],
            damping=self.viscous[pick],
            friction=self.coulomb[pick],
        )


def as_modelled(model: RobotModel, payload_kg: float) -> Robots:
    """The robot of the model, as the only one."""
    joints = model.moving_joints
    return Robots(
        coulomb=np.array([[j.friction for j in joints]]),
        viscous=np.array([[j.damping for j in joints]]),
        rotor=np.array([[j.armature for j in joints]]),
        mass_factor=np.ones((1, len(joints))),
        centre_m=np.zeros((1, len(joints), 3)),
        payload_kg=np.array([payload_kg]),
        servo=np.ones(1),
    )


def draw_robots(
    model: RobotModel, spread: Spread, count: int, rng: np.random.Generator
) -> Robots:
    """``count`` robots that could be the real one."""
    n = len(model.moving_joints)
    return Robots(
        coulomb=spread.coulomb.draw(count, rng),
        viscous=spread.viscous.draw(count, rng),
        rotor=spread.rotor.draw(count, rng),
        mass_factor=1.0 + spread.mass_share * rng.uniform(-1.0, 1.0, (count, n)),
        centre_m=spread.centre_m * rng.uniform(-1.0, 1.0, (count, n, 3)),
        payload_kg=rng.uniform(*spread.payload_kg, count),
        servo=1.0 + spread.servo_share * rng.uniform(-1.0, 1.0, count),
    )


def _if_known(robots: Robots, cause: str, spread: Spread, payload_kg: float) -> Robots:
    """The same robots, but with one of :data:`CAUSES` the same in all of them."""

    def same(value: FloatArray, at: FloatArray | float) -> FloatArray:
        return np.asarray(np.broadcast_to(at, value.shape), dtype=np.float64)

    if cause == FRICTION:
        return replace(
            robots,
            coulomb=same(robots.coulomb, spread.coulomb.middle),
            viscous=same(robots.viscous, spread.viscous.middle),
        )
    if cause == ROTOR:
        return replace(robots, rotor=same(robots.rotor, spread.rotor.middle))
    if cause == MASSES:
        return replace(
            robots,
            mass_factor=same(robots.mass_factor, 1.0),
            centre_m=same(robots.centre_m, 0.0),
        )
    if cause == PAYLOAD:
        return replace(robots, payload_kg=same(robots.payload_kg, payload_kg))
    return replace(robots, servo=same(robots.servo, 1.0))


def _each(values: Callable[[str], FloatArray]) -> Robots:
    return Robots(**{f: values(f) for f in Robots.__dataclass_fields__})


def _together(groups: Sequence[Robots]) -> Robots:
    return _each(lambda f: np.concatenate([getattr(g, f) for g in groups]))


@dataclass(frozen=True, eq=False)
class Driven:
    """What each robot did: ``(B, T, n)``; the torque is the one from each moment to the next."""

    dt_s: float
    q: FloatArray
    qd: FloatArray
    tau: FloatArray


def servo_tick(frequency_hz: float) -> float:
    """The tick at which :class:`JointServo` corrects like a servo of this natural frequency."""
    return math.sqrt(_HOLD_STIFFNESS_SHARE) / (2.0 * math.pi * frequency_hz)


def drive(
    tree: KinematicTree,
    robots: Robots,
    path: FloatArray,
    dt_s: float,
    *,
    limits: FloatArray,
    payload_kg: float,
    stop_at: float = math.inf,
) -> Driven:
    """Send ``path (T, n)`` to every robot. Their servos know the model, not the real robot.

    ``stop_at`` is a reading of ``time.perf_counter`` after which it gives up.
    """
    real = robots.of(tree)
    count, steps = len(robots), len(path)
    q, qd = np.tile(path[0], (count, 1)), np.zeros((count, tree.n))
    servo = JointServo(
        tree,
        path[0],
        dt_s,
        limits=limits,
        lightest_kg=payload_kg,
        expected_kg=payload_kg,
        stiffness=robots.servo[:, None],
    )
    # It stood still in the first pose, and the servo has made up for what it did not know.
    servo.taken_up = (
        real.gravity_torques(q, payload_kg=robots.payload_kg)
        - tree.gravity_torques(q, payload_kg=payload_kg)
    ).numpy()
    out = Driven(dt_s, *(np.zeros((count, steps, tree.n)) for _ in range(3)))
    for k in range(steps):
        if time.perf_counter() > stop_at:
            raise ValueError(
                f"the time for this call was up after {k * dt_s:.2g} s of the {steps * dt_s:.2g} s "
                f"run with {count} robots: take fewer robots, or a shorter run"
            )
        out.q[:, k], out.qd[:, k] = q, qd
        tau = servo.torque(path[min(k + 1, steps - 1)], q, qd)
        out.tau[:, k] = tau
        after = semi_implicit_euler_step(
            real, q, qd, tau, dt_s, payload_kg=robots.payload_kg
        )
        q, qd = after[0].numpy(), after[1].numpy()
    out.tau[:, -1] = out.tau[:, -2]  # The plan says nothing of what comes after it.
    return out


# ---- the band -----------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Tube:
    """A band ``centre +- half`` over a run, ``(T, m)`` for ``m`` signals."""

    centre: FloatArray
    half: FloatArray

    def use(self, x: FloatArray, more: FloatArray | float = 0.0) -> FloatArray:
        """How far ``x`` is from the middle, 1 being the edge of the band widened by ``more``."""
        return np.asarray(np.abs(x - self.centre) / (self.half + more))


def _rank(count: int, level: float) -> int:
    """Which of ``count`` sorted values one more of the kind stays below with chance ``level``."""
    k = math.ceil((count + 1) * level - 1.0e-9)
    if k > count:
        raise ValueError(
            f"{count} robots are too few for a band that holds {100.0 * level:g}% of them"
        )
    return k


def tube(
    runs: FloatArray,
    level: float,
    least: FloatArray | float = 1.0e-12,
    apart: NDArray[np.bool_] | None = None,
) -> Tube:
    """The band in which the whole run of one more robot of this kind stays with chance ``level``.

    ``runs`` is ``(B, T, m)``. The first half of the robots gives the middle and the shape of the
    band. How wide it has to be is counted on the other half, which did not shape it: the band holds
    all signals at every moment of the run at once, for any distribution (split conformal).
    ``least``, one value or ``(m,)``, is the smallest spread that a signal is taken to have.

    The signals that are ``apart`` do not count towards the width: their band is as wide as the
    robot farthest from the middle, at each moment. That is for a signal whose shape the first half
    cannot show, such as a joint that friction holds in every one of those robots. Counted with the
    others, one robot of the second half that moves it would widen every band without end.
    """
    half = len(runs) // 2
    shape, rest = runs[:half], runs[half:]
    centre = shape.mean(axis=0)
    size = shape.std(axis=0)
    size = np.maximum(size, 0.05 * size.max(axis=0, keepdims=True))
    size = np.maximum(size, np.maximum(least, 1.0e-12))
    alone = np.zeros(runs.shape[2], dtype=np.bool_) if apart is None else apart
    used = (np.abs(rest - centre) / size)[:, :, ~alone]
    worst = np.sort(used.max(axis=(1, 2), initial=0.0))
    wide = float(worst[_rank(len(rest), level) - 1]) * size
    around = np.maximum(np.abs(runs - centre).max(axis=0), least)
    return Tube(centre, np.asarray(np.where(alone, around, wide), dtype=np.float64))


def reach(off: FloatArray, level: float) -> FloatArray:
    """How far off the path one more robot of this kind stays below at every moment of its run, with
    chance ``level``, for distances ``(B, T)``. Its highest value holds for the run as a whole.

    As in :func:`tube`, the first half of the robots gives the shape and the other half the size.
    """
    half = len(off) // 2
    shape, rest = off[:half], off[half:]
    most = max(float(np.quantile(shape.max(axis=1), level)), _LEAST_OFF_MM)
    usual = _ROOM * np.quantile(shape, level, axis=0)
    size = np.clip(usual, 0.05 * most, most)
    worst = np.sort((rest / size).max(axis=1))
    return np.asarray(worst[_rank(len(rest), level) - 1] * size, dtype=np.float64)


def most_of(values: FloatArray, level: float) -> float:
    """What one more value of this kind stays below with chance ``level``."""
    return float(np.sort(values)[_rank(values.size, level) - 1])


def at_most_share(hits: int, count: int, confidence: float = 0.95) -> float:
    """The most that a share can be when ``hits`` of ``count`` were counted (Clopper-Pearson)."""
    from scipy.stats import beta  # type: ignore[import-untyped]

    if hits >= count:
        return 1.0
    return float(beta.ppf(confidence, hits + 1, count - hits))


@dataclass(frozen=True, eq=False)
class PlannedRun:
    """A run of a robot on a fixed base, and what is known of the robot that is to do it."""

    tree: KinematicTree  # the payload hangs at its payload point
    tool: str
    point_m: tuple[float, float, float]
    time_s: FloatArray
    path: FloatArray  # (T, n)
    payload_kg: float
    limits: FloatArray
    speed_limits: FloatArray  # inf where there is none
    spread: Spread
    servo_hz: float = 10.0
    part: PartOnTool | None = None

    def ticks(self) -> tuple[float, FloatArray]:
        """The path at the servo's ticks."""
        from scipy.interpolate import CubicSpline  # type: ignore[import-untyped]

        t = self.time_s - self.time_s[0]
        steps = max(2, math.ceil(float(t[-1]) / servo_tick(self.servo_hz)) + 1)
        at = np.linspace(0.0, float(t[-1]), steps)
        return float(at[1]), np.asarray(CubicSpline(t, self.path, axis=0)(at))

    def tool_at(self, q: FloatArray) -> FloatArray:
        """Where the payload is (m), for joints ``(..., n)``."""
        flat = q.reshape(-1, self.tree.n)
        out = np.zeros((len(flat), 3))
        for a in range(0, len(flat), 50_000):
            r, p = self.tree.link_poses(flat[a : a + 50_000], (self.tool,))
            at = p[:, 0] + r[:, 0] @ torch.tensor(self.point_m, dtype=p.dtype)
            out[a : a + 50_000] = at.numpy()
        return out.reshape(*q.shape[:-1], 3)


def off_the_path(tool: FloatArray, way: FloatArray, reach: int) -> FloatArray:
    """How far each tool ``(..., T, 3)`` is from the planned way ``(T, 3)`` at every moment.

    A tool that is late or early is not off its path: the nearest point of the way counts, up to
    ``reach`` ticks before and after.
    """
    steps = len(way)
    to_next = np.diff(way, axis=0)
    length2 = np.maximum((to_next**2).sum(axis=1), 1.0e-30)
    best = np.full(tool.shape[:-1], np.inf)
    for shift in range(-reach, max(reach, 1)):
        k = np.clip(np.arange(steps) + shift, 0, steps - 2)
        from_k = tool - way[k]
        along = np.clip((from_k * to_next[k]).sum(axis=-1) / length2[k], 0.0, 1.0)
        apart = from_k - along[..., None] * to_next[k]
        best = np.minimum(best, np.linalg.norm(apart, axis=-1))
    return best


def _counts(shares: FloatArray, level: float) -> dict[str, Any]:
    over = int((shares >= 1.0 - 1.0e-9).sum())
    return {
        "robots": int(shares.size),
        "over": over,
        "over_at_most": round(at_most_share(over, shares.size), 4),
        "expected": round(float(np.median(shares)), 4),
        "most": round(most_of(shares, level), 4),
    }


def _part_shares(run: PlannedRun, robots: Robots, driven: Driven) -> FloatArray:
    """The part's peak stress over its limit, for each robot."""
    assert run.part is not None
    push = np.diff(driven.qd, axis=1, append=driven.qd[:, -1:]) / driven.dt_s
    limit = run.part.part.heavy.spec.stress_limit_mpa
    out = np.zeros(len(robots))
    for b in range(len(robots)):
        w, a, f = run.tree.link_motion(
            driven.q[b], driven.qd[b], push[b], PART_LINK_NAME
        )
        loads = load_coefficients(w.numpy(), a.numpy(), f.numpy())
        out[b] = (
            run.part.peak(float(robots.payload_kg[b]), loads, driven.dt_s)[0] / limit
        )
    return out


def _limits(
    run: PlannedRun, robots: Robots, driven: Driven, level: float
) -> dict[str, Any]:
    """How much of each limit the robots use, and how many go over it."""
    names = [j.name for j in run.tree.model.moving_joints]

    def of_joints(used: FloatArray, limit: FloatArray) -> dict[str, Any]:
        share = np.abs(used).max(axis=1) / limit
        most = names[int(np.argmax(np.median(share, axis=0)))]
        return _counts(share.max(axis=1), level) | {"by": most}

    out = {"joint_torque": of_joints(driven.tau, run.limits)}
    if bool(np.isfinite(run.speed_limits).any()):
        out["joint_speed"] = of_joints(driven.qd, run.speed_limits)
    if run.part is not None:
        out["part"] = _counts(_part_shares(run, robots, driven), level) | {
            "by": f"{run.part.part.heavy.spec.stress_limit_mpa:.4g} MPa"
        }
    return out


def _least_move(run: PlannedRun) -> FloatArray:
    """The least that counts as a move of each joint (rad, or m of a slider)."""
    return np.array(
        [
            _LEAST_SLIDE_M if j.kind == "prismatic" else _LEAST_TURN
            for j in run.tree.model.moving_joints
        ]
    )


def _still(run: PlannedRun, path: FloatArray, q: FloatArray) -> NDArray[np.bool_]:
    """Which robots of ``q (B, T, n)`` hold a joint (almost) still, ``(B, n)``."""
    most = np.maximum(_HELD * np.ptp(path, axis=0), _least_move(run))
    return np.asarray(np.ptp(q, axis=1) < most, dtype=np.bool_)


def _bands(
    run: PlannedRun, path: FloatArray, driven: Driven, level: float
) -> tuple[Tube, Tube, NDArray[np.bool_]]:
    """The bands of the joints' positions and torques, and which joints stand apart in them."""
    joints = run.tree.model.moving_joints
    least = _least_move(run)
    # A joint that none of the shaping robots moves.
    shaping = _still(run, path, driven.q[: len(driven.q) // 2])
    apart = np.asarray(shaping.all(axis=0), dtype=np.bool_)
    position = tube(driven.q, level, least, apart)
    for i, joint in enumerate(joints):
        most = (
            joint.upper - joint.lower
            if joint.lower is not None and joint.upper is not None
            else 2.0 * math.pi
        )
        if float(position.half[:, i].max()) > most:
            raise ValueError(
                "no band can be given: the simulated robots differ so much that the band of "
                f"{joint.name} would be wider than the joint can move. Give the joints' friction "
                "or fit the drives to a log, and check the masses in the robot file"
            )
    torque = tube(driven.tau, level, _LEAST_TORQUE * run.limits, apart)
    return position, torque, apart


def _units(kind: str) -> dict[str, str]:
    slides = kind == "prismatic"
    return {
        "unit": "mm" if slides else "deg",
        "torque_unit": "N" if slides else "N m",
    }


def _of_joint(kind: str, x: FloatArray) -> list[float]:
    """Joint values in the unit of :func:`_units`."""
    scale = MM_PER_M if kind == "prismatic" else math.degrees(1.0)
    return [round(float(v), 5) for v in scale * x]


def _slides(speed: FloatArray) -> FloatArray:
    """The direction of the friction, going over from one to the other near standstill."""
    return np.asarray(np.clip(speed / _STILL, -1.0, 1.0))


def _near(run: FloatArray, around: int) -> FloatArray:
    """A run ``(T, n)`` as it was up to ``around`` ticks earlier and later, ``(2 around + 1, T, n)``."""
    padded = np.pad(run, ((around, around), (0, 0)), mode="edge")
    shifted = [padded[k : k + len(run)] for k in range(2 * around + 1)]
    return np.asarray(np.stack(shifted), dtype=np.float64)


def _least_slide(path: FloatArray, dt_s: float) -> FloatArray:
    """How much of the friction points against the motion, 0 to 1, the least around each moment.

    Around a standstill the torque can be anything that friction holds, and how much of it is left
    from the motion before hangs on details that no model has.
    """
    slides = np.abs(_slides(np.gradient(path, dt_s, axis=0)))
    around = round(_LATE_S / dt_s / 6.0)
    return np.asarray(_near(slides, around).min(axis=0), dtype=np.float64)


def _shown(time_s: FloatArray) -> NDArray[np.int64]:
    moments = np.linspace(0, time_s.size - 1, min(_SHOWN, time_s.size))
    return np.asarray(np.unique(moments.astype(np.int64)))


@dataclass(frozen=True, eq=False)
class Band:
    """The robots that were driven, and the band they make."""

    run: PlannedRun
    level: float
    dt_s: float
    path: FloatArray
    robots: Robots
    document: dict[str, Any] = field(repr=False)


def band_of(
    run: PlannedRun, *, count: int, level: float, seed: int, stop_at: float = math.inf
) -> Band:
    """Drive the planned run with ``count`` robots that could be the real one."""
    model = run.tree.model
    dt, path = run.ticks()
    few = min(count, max(40, count // 5))
    if (1 + count + len(CAUSES) * few) * len(path) * run.tree.n > _MOST_VALUES:
        raise ValueError(
            f"the run is too long for {count} robots: take fewer robots or a shorter run"
        )
    robots = draw_robots(model, run.spread, count, np.random.default_rng(seed))
    parts = [as_modelled(model, run.payload_kg), robots]
    parts += [
        _if_known(robots.first(few), c, run.spread, run.payload_kg) for c in CAUSES
    ]
    every = drive(
        run.tree,
        _together(parts),
        path,
        dt,
        limits=run.limits,
        payload_kg=run.payload_kg,
        stop_at=stop_at,
    )
    mine = slice(1, 1 + count)
    driven = Driven(dt, every.q[mine], every.qd[mine], every.tau[mine])

    tool = run.tool_at(every.q)
    planned = run.tool_at(path)
    late = max(1, round(_LATE_S / dt))
    off = MM_PER_M * off_the_path(tool, planned, late)  # (B, T)
    in_time = MM_PER_M * np.linalg.norm(tool - planned, axis=2)
    position, torque, unshaped = _bands(run, path, driven, level)
    moved = np.ptp(path, axis=0) > _least_move(run)
    stuck = (_still(run, path, driven.q) & moved).sum(axis=0)
    held = robots.coulomb.max(axis=0) * (1.0 - _least_slide(path, dt))
    least = _near(torque.centre - torque.half - held, _TICKS).min(axis=0)
    most = _near(torque.centre + torque.half + held, _TICKS).max(axis=0)
    way = reach(off[mine], level)

    # How far the tools are apart across the path, and how far if one unknown were known.
    heading = np.gradient(planned, axis=0)
    heading /= np.maximum(np.linalg.norm(heading, axis=1, keepdims=True), 1.0e-9)

    def apart_mm(first: int) -> float:
        some = tool[first : first + few]
        d = some - some.mean(axis=0)
        d = d - (d * heading).sum(axis=2, keepdims=True) * heading
        return MM_PER_M * math.sqrt(float((d**2).sum(axis=2).mean()))

    apart = apart_mm(1)
    known = [apart_mm(1 + count + i * few) for i in range(len(CAUSES))]

    pick = _shown(path[:, 0])
    moved = (position.centre - path)[pick]
    document: dict[str, Any] = {
        "schema": RUN_BAND_SCHEMA,
        "robot": model.name,
        "level": level,
        "robots": count,
        "seed": seed,
        "duration_s": round(dt * (len(path) - 1), 4),
        "servo_frequency_hz": run.servo_hz,
        "payload": {
            "link": run.tool,
            "offset_mm": [round(MM_PER_M * v, 4) for v in run.point_m],
            "expected_kg": run.payload_kg,
            "range_kg": list(run.spread.payload_kg),
        },
        "tool": {
            "most_off_mm": round(float(way.max()), 3),
            "expected_off_mm": round(float(np.median(off[mine].max(axis=1))), 3),
            "most_off_in_time_mm": round(most_of(in_time[mine].max(axis=1), level), 3),
            "apart_mm": round(apart, 4),
            "at_the_end_mm": round(most_of(in_time[mine][:, -1], level), 3),
        },
        "limits": _limits(run, robots, driven, level),
        "held_still": [
            {"joint": j.name, "robots": int(stuck[i]), "apart": bool(unshaped[i])}
            for i, j in enumerate(model.moving_joints)
            if stuck[i] > 0
        ],
        "makes_it_wide": [
            {
                "what": c,
                "apart_if_known_mm": round(left, 4),
                "narrower_share": round(max(0.0, 1.0 - left / apart), 4)
                if apart > 0.0
                else 0.0,
            }
            for c, left in sorted(zip(CAUSES, known, strict=True), key=lambda x: x[1])
        ],
        "series": {
            "time_s": [round(dt * int(k), 4) for k in pick],
            "tool_off_mm": {
                "model": off[0, pick].round(4).tolist(),
                "most": way[pick].round(4).tolist(),
            },
            "joints": [
                {
                    "joint": j.name,
                    **_units(j.kind),
                    "off": {
                        "low": _of_joint(j.kind, moved[:, i] - position.half[pick, i]),
                        "high": _of_joint(j.kind, moved[:, i] + position.half[pick, i]),
                    },
                    "torque": {
                        "model": every.tau[0, pick, i].round(4).tolist(),
                        "low": least[pick, i].round(4).tolist(),
                        "high": most[pick, i].round(4).tolist(),
                    },
                }
                for i, j in enumerate(model.moving_joints)
            ],
        },
        "log": None,
        "claim_level": "numerical prediction from stated and fitted unknowns",
        "scope": SCOPE,
    }
    return Band(run, level, dt, path, robots, document)


# ---- a log of the real robot against it ---------------------------------------------------------


@dataclass(frozen=True, eq=False)
class _Measured:
    """A log, smoothed, in the robot's joint order and thinned out."""

    time_s: FloatArray
    q: FloatArray
    qd: FloatArray
    qdd: FloatArray
    tau: FloatArray
    noise: FloatArray  # (n,), what is left of the sensors' noise in torque and motion, as a torque


def _measured(run: PlannedRun, log: JointLog, smoothing_s: float) -> _Measured:
    names = [j.name for j in run.tree.model.moving_joints]
    missing = [n for n in names if n not in log.joints]
    if missing:
        raise ValueError(f"the log has no column for {', '.join(missing)}")
    order = [log.joints.index(n) for n in names]
    dt = float(np.median(np.diff(log.time_s)))
    q, tau = log.q[:, order], log.tau[:, order]
    qs, qd, qdd = _derivatives(q, dt, smoothing_s)
    ts, _, _ = _derivatives(tau, dt, smoothing_s)
    trim = max(7, round(smoothing_s / dt))
    if len(q) < 4 * trim:
        raise ValueError("the log is too short to say anything")
    # What the smoothing let through of a noise that it took this much of.
    rng = np.random.default_rng(0)
    white = rng.standard_normal((4000, 1))
    w0, _, w2 = (v[50:-50] for v in _derivatives(white, dt, smoothing_s))
    left, bent = float(w0.std()), float(w2.std())
    gone = math.sqrt(max(1.0e-6, 1.0 - left**2))
    noise_q = (q - qs)[trim:-trim].std(axis=0) / gone
    noise_t = (tau - ts)[trim:-trim].std(axis=0) / gone
    heavy = run.tree.mass_matrix(
        qs[:: max(1, len(qs) // 32)], payload_kg=run.payload_kg
    )
    inertia = torch.diagonal(heavy, dim1=-2, dim2=-1).mean(dim=0).numpy()
    keep = slice(trim, len(q) - trim, max(1, len(q) // _LOG_SAMPLES))
    return _Measured(
        (log.time_s - log.time_s[0])[keep],
        qs[keep],
        qd[keep],
        qdd[keep],
        ts[keep],
        np.hypot(left * noise_t, bent * noise_q * inertia),
    )


def _torques(run: PlannedRun, robots: Robots, m: _Measured) -> FloatArray:
    """The torque that each robot needs for the motion that was measured, ``(B, T, n)``."""
    out = np.zeros((len(robots), *m.q.shape))
    for b in range(len(robots)):
        one = robots.of(run.tree, b)
        need = one.inverse_dynamics(
            m.q, m.qd, m.qdd, payload_kg=float(robots.payload_kg[b])
        ).numpy()
        out[b] = need + robots.coulomb[b] * _slides(m.qd) + robots.viscous[b] * m.qd
    return out


@dataclass(frozen=True, slots=True)
class _Cause:
    what: str
    joint: str
    pushes: FloatArray  # (T, n, c): the torque for one unit of each of its values
    slides: bool = False
    speed: float = 0.0  # the joint's typical speed while it moves


def _causes(run: PlannedRun, m: _Measured) -> list[_Cause]:
    per_kg = (
        run.tree.inverse_dynamics(m.q, m.qd, m.qdd, payload_kg=1.0)
        - run.tree.inverse_dynamics(m.q, m.qd, m.qdd, payload_kg=0.0)
    ).numpy()
    out = [_Cause(PAYLOAD, "", per_kg[:, :, None])]
    for i, joint in enumerate(run.tree.model.moving_joints):
        slides = joint.kind == "prismatic"
        speed = np.abs(m.qd[:, i])
        typical = float(speed[speed > _STILL].mean()) if speed.max() > _STILL else 0.0
        rubs = np.zeros((*m.q.shape, 2))
        rubs[:, i, 0], rubs[:, i, 1] = _slides(m.qd[:, i]), m.qd[:, i]
        out.append(_Cause(FRICTION, joint.name, rubs, slides, typical))
        spins = np.zeros((*m.q.shape, 1))
        spins[:, i, 0] = m.qdd[:, i]
        out.append(_Cause(ROTOR, joint.name, spins, slides))
    return out


def _explained(
    causes: Sequence[_Cause], residual: FloatArray, width: FloatArray
) -> tuple[list[dict[str, Any]], FloatArray]:
    """The few causes that explain a residual ``(T, n)``, each the one that takes most of the rest,
    until it fits ``width`` or no further cause helps."""

    def fit(chosen: Sequence[_Cause]) -> tuple[FloatArray, FloatArray]:
        a = np.concatenate([c.pushes for c in chosen], axis=2) / width[:, :, None]
        y = residual / width
        x = np.asarray(
            np.linalg.lstsq(a.reshape(-1, a.shape[2]), y.ravel(), rcond=None)[0],
            dtype=np.float64,
        )
        return x, residual - np.concatenate([c.pushes for c in chosen], axis=2) @ x

    chosen: list[_Cause] = []
    left = residual
    values: FloatArray = np.zeros(0)
    while len(chosen) < _CAUSES_NAMED and bool((np.abs(left) > width).any()):
        before = float(((left / width) ** 2).sum())
        tried = [(c, *fit([*chosen, c])) for c in causes if c not in chosen]
        cause, x, rest = min(tried, key=lambda t: float(((t[2] / width) ** 2).sum()))
        if float(((rest / width) ** 2).sum()) > 0.8 * before:
            break
        chosen, values, left = [*chosen, cause], x, rest
    said: list[dict[str, Any]] = []
    at = 0
    for c in chosen:
        x = values[at : at + c.pushes.shape[2]]
        at += c.pushes.shape[2]
        said.append(_in_words(c, x))
    return said, left


def _in_words(cause: _Cause, x: FloatArray) -> dict[str, Any]:
    """How much more, or less, there is of one cause than the model has."""
    row: dict[str, Any] = {"what": cause.what, "joint": cause.joint or None}
    more = float(x[0])
    if cause.what == PAYLOAD:
        side = "heavier" if more > 0.0 else "lighter"
        return row | {
            "more_kg": round(more, 4),
            "text": f"the payload is about {abs(more):.2g} kg {side} than the robot expects",
        }
    if cause.what == ROTOR:
        side = "more" if more > 0.0 else "less"
        return row | {
            "more_inertia": round(more, 6),
            "text": f"the motor of {cause.joint} has about {abs(more):.2g} "
            f"{'kg' if cause.slides else 'kg m²'} {side} rotor inertia at the joint than expected",
        }
    # Said at the speed the joint had, which is where the log shows it.
    more += float(x[1]) * cause.speed
    side = "harder" if more > 0.0 else "easier"
    return row | {
        "more_dry": round(float(x[0]), 4),
        "more_viscous": round(float(x[1]), 4),
        "text": f"{cause.joint} moves about {abs(more):.2g} {'N' if cause.slides else 'N m'} "
        f"{side} than expected",
    }


def _aligned(band: Band, time_s: FloatArray, q: FloatArray) -> tuple[float, FloatArray]:
    """When the plan starts in the log (s), and where the log is at each tick of the plan."""
    from scipy.interpolate import interp1d

    ticks = band.dt_s * np.arange(len(band.path))
    at = interp1d(time_s, q, axis=0, bounds_error=False, fill_value=(q[0], q[-1]))

    def miss(start: float) -> float:
        return float(((at(ticks + start) - band.path) ** 2).mean())

    step = max(band.dt_s, (time_s[-1] + ticks[-1]) / 400.0)
    starts = np.arange(-0.5 * ticks[-1], time_s[-1] - 0.5 * ticks[-1] + step, step)
    best = min((float(s) for s in starts), key=miss)
    while step > 0.1 * band.dt_s:
        step *= 0.5
        best = min((best - step, best, best + step), key=miss)
    return float(best), np.asarray(at(ticks + best))


def check_log(
    band: Band, log: JointLog, *, smoothing_s: float = 0.06
) -> dict[str, Any]:
    """Whether a log of the real robot fits the band, and if not, what explains it.

    The torque decides. If the log follows the plan, how far the tool was off the path stands beside
    it, but does not decide: that hangs on the robot's own servo.
    """
    run = band.run
    names = [j.name for j in run.tree.model.moving_joints]
    m = _measured(run, log, smoothing_s)
    needs = _torques(run, band.robots, m)
    around = tube(needs, band.level)
    # Standing still, friction can hold back as much as it likes, either way.
    held = band.robots.coulomb.max(axis=0) * (1.0 - np.abs(_slides(m.qd)))
    more = 4.0 * m.noise + held
    use = around.use(m.tau, more)
    out = use > 1.0
    fits = bool(out.mean() <= STRAY_SHARE and use.max() <= STRAY_USE)
    said: list[dict[str, Any]] = []
    left = m.tau - around.centre
    if not fits:
        said, left = _explained(_causes(run, m), left, around.half + more)
    allowed = around.half + more
    for cause in said:
        if cause["what"] == FRICTION:
            # A joint that rubs harder also holds back more while it stands still.
            i = names.index(cause["joint"])
            still = 1.0 - np.abs(_slides(m.qd[:, i]))
            allowed[:, i] += max(cause["more_dry"], 0.0) * still
    start, went = _aligned(band, m.time_s, m.q)
    follows = float(np.abs(went - band.path).max()) < _FOLLOWS
    late = max(1, round(_LATE_S / band.dt_s))
    tool = off_the_path(run.tool_at(went), run.tool_at(band.path), late)
    pick = _shown(m.time_s)
    return {
        "file_sha256": log.csv_sha256,
        "samples": int(log.time_s.size),
        "fits": fits,
        "outside_share": round(float(out.mean()), 4),
        "most_use": round(float(use.max()), 3),
        "joints": [
            {
                "joint": n,
                "outside_share": round(float(out[:, i].mean()), 4),
                "first_outside_s": None
                if not bool(out[:, i].any())
                else round(float(m.time_s[int(np.argmax(out[:, i]))]), 3),
                "most_use": round(float(use[:, i].max()), 3),
                "noise_nm": round(float(m.noise[i]), 4),
            }
            for i, n in enumerate(names)
        ],
        "explained_by": said,
        "outside_share_left": round(float((np.abs(left) > allowed).mean()), 4)
        if said
        else None,
        "motion": {
            "follows_the_plan": follows,
            "starts_at_s": round(start, 3) if follows else None,
            "most_off_mm": round(MM_PER_M * float(tool.max()), 3) if follows else None,
        },
        "series": {
            "time_s": m.time_s[pick].round(4).tolist(),
            "joints": [
                {
                    "joint": n,
                    "torque": m.tau[pick, i].round(4).tolist(),
                    "low": (around.centre - around.half - more)[pick, i]
                    .round(4)
                    .tolist(),
                    "high": (around.centre + around.half + more)[pick, i]
                    .round(4)
                    .tolist(),
                }
                for i, n in enumerate(names)
            ],
        },
    }


def run_band(
    run: PlannedRun,
    *,
    count: int = 200,
    level: float = 0.9,
    seed: int = 0,
    log: JointLog | None = None,
    stop_at: float = math.inf,
) -> dict[str, Any]:
    """The report: the band, and the log of the real robot against it if there is one."""
    band = band_of(run, count=count, level=level, seed=seed, stop_at=stop_at)
    doc: Mapping[str, Any] = band.document
    if log is not None:
        doc = {**doc, "log": check_log(band, log)}
    return seal(dict(doc))


__all__ = (
    "CAUSES",
    "RUN_BAND_SCHEMA",
    "SCOPE",
    "STRAY_SHARE",
    "STRAY_USE",
    "Band",
    "Driven",
    "PerJoint",
    "PlannedRun",
    "Robots",
    "Spread",
    "Tube",
    "as_modelled",
    "at_most_share",
    "band_of",
    "check_log",
    "draw_robots",
    "drive",
    "most_of",
    "off_the_path",
    "reach",
    "run_band",
    "servo_tick",
    "tube",
)
