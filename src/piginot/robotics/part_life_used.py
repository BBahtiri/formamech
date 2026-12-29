"""How much of a mounted part's life a run of the robot used up, read from its joint log.

A simulated run (:mod:`piginot.robotics.part_health`) knows every acceleration. A real robot logs its
joint positions, and the IMU in its base if it walks. That is enough to know what a part on it felt:

* **The part's motion** (:func:`part_loads`). The joints' speeds and accelerations are
  Savitzky-Golay derivatives of the logged positions, over a window that is as short as the
  encoder's noise allows. An arm stands on a fixed base. A robot on legs needs its IMU: the gyro and
  the accelerometer say how its base turns and what specific force it feels, which is all that a
  part on it can feel of the base, so neither the robot's position nor its tilt is needed.
* **The part's stress and damage** (:func:`run_damage`). The twelve loads of
  :mod:`piginot.fem.inertial_loads_3d` pass the part's own vibration and give the stress, as in a
  simulated run. A rainflow count of the normal stress on thirteen planes at the most loaded nodes
  gives the Palmgren-Miner damage, with the S-N law and the mean-stress correction of the run's
  part check.
* **What a log cannot show.** A shock that is shorter than the time between two samples is spread over
  that time. It loads a part that swings at ``f`` by up to ``2 pi f`` times that time more than the
  log says, and the upper end of the range has that. A log that is faster, or a motion that is smooth
  at the log's rate, needs none of it.
* **What nobody measured** (:class:`LifeSpread`). Two equal parts under the same loads crack at
  different times, and an S-N law that is estimated from the tensile strength misses by more. So
  the damage comes with the range that eight of ten such parts lie in. It also covers a mount that
  is a little softer than the rigid one here, a derivative window twice as long, and, when the
  surface is not known, one from polished to machined.

Runs add up (Miner), so a part's life is the sum over the logs of all it did
(:func:`life_summary`). Damage says when a crack starts, in a part without a flaw and below yield; it
does not find a crack.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Literal

import numpy as np
from numpy.typing import NDArray

from piginot.fem.inertial_loads_3d import load_coefficients
from piginot.robotics.compiled import compiled
from piginot.robotics.part_health import (
    PLANE_NORMALS,
    SOFTER_MOUNT,
    STRESS_JUMP_TOLERANCE,
    VIBRATION_DAMPING,
    FatigueSpec,
    PartHealthModel,
    felt_pieces,
    stress_jump,
    surface_factor,
)

if TYPE_CHECKING:
    from piginot.identify.joint_drives import JointLog
    from piginot.robotics.robot_model import RobotModel

FloatArray = NDArray[np.float64]
State = Literal["fine", "unsure", "plan", "replace"]

STEPPED: Final = "semi_implicit_euler"
"""``note["steps"]`` of a simulated log with one row for each step that the simulation took."""
LONGEST_WINDOW_S: Final = 0.1
_SHORTEST_WINDOW: Final = 3
_FEWEST_SAMPLES: Final = 5
_NOISE_SHARE: Final = 0.1
_QUIET: Final = 0.2
"""Noise in an acceleration (rad/s^2 or m/s^2) that no part notices, a fiftieth of gravity."""
_BATCH: Final = 20_000

UNKNOWN_SURFACE_RZ_UM: Final = 25.0
"""Roughness of an ordinary machined surface, the rough end of the range when nobody gave one."""
_Z_80: Final = (
    1.2815515655446004  # eight of ten lie within this many standard deviations
)
MOST_HOURS: Final = 1.0e7
"""More than a thousand years. Beyond it only "that long" is said, not how long."""
MINER_COV: Final = 0.3
"""Scatter of the damage sum at failure around 1 (lognormal), after Wirsching (1984)."""
_LIFE_BAND: Final[dict[tuple[bool, str], float]] = {
    # The life that nine of ten reach not over the life that one in ten reaches: Waechter and
    # Esderts, "On the estimation of cyclic material properties - Part 1", Materials Testing 60
    # (2018) 945-952, 344 data sets with 4120 tests. (estimated from R_m, alloy family)
    (False, "steel"): 2.09,
    (False, "aluminium"): 2.34,
    (True, "steel"): 6.83,
    # Not given there for aluminium. Its law misses the median by a band of 12.6 (table 2); with
    # the tests' own 2.34, both lognormal. The same sum gives 7.0 for steel.
    (True, "aluminium"): 14.5,
}
HOTTEST_NODES: Final = 12
PLANES_COUNTED: Final = 48
_DIRECTIONS: Final = 128
READING_ERROR: Final = 0.05
"""How far the stress read from a log may be off beside its noise (scripts/verify_part_life_used.py)."""
SMOOTH_SHARE: Final = 0.02
"""A stress of which the upper half of the frequencies that a log can show holds less than this share
goes on above them with less still, so the log misses no shocks."""
_GATE: Final = 0.01
"""Cycles below this share of the largest range are left out of the count: they do no damage."""


# ---- the part's motion from a log -------------------------------------------------------------


def noise_of(x: FloatArray) -> FloatArray:
    """The standard deviation of the noise in each column of evenly sampled ``x`` ``(T, n)``.

    From fourth differences, which take out what moves smoothly; their median ignores shocks. An
    encoder that counts in steps has at least the noise of its step.
    """
    fourth = np.abs(np.diff(x, 4, axis=0))
    white = np.median(fourth, axis=0) / (0.6744897501960817 * math.sqrt(70.0))
    step = np.abs(np.diff(x, axis=0))
    smallest = np.where(step > 0.0, step, np.inf).min(axis=0)
    counts = np.where(np.isfinite(smallest), smallest, 0.0) / math.sqrt(12.0)
    out: FloatArray = np.maximum(white, counts)
    return out


@dataclass(frozen=True)
class Derivative:
    """A derivative of logged columns, and the window each one needed."""

    values: FloatArray  # (T, n)
    window_s: FloatArray  # (n,)
    quiet: NDArray[np.bool_]  # whether the noise left in it is small


def _filtered(x: FloatArray, window: int, order: int, dt_s: float) -> FloatArray:
    from scipy.signal import savgol_filter  # type: ignore[import-untyped]

    out: FloatArray = savgol_filter(
        x, window, min(3, window - 1), deriv=order, delta=dt_s, axis=0
    )
    return out


def _stepped(x: FloatArray, dt_s: float, order: int) -> FloatArray:
    """The derivative over the step(s) up to each sample, from rest."""
    out = x
    for _ in range(order):
        out = np.diff(out, axis=0, prepend=out[:1]) / dt_s
    return out


def derivative(
    x: FloatArray, dt_s: float, order: int, *, times_longer: float = 1.0
) -> Derivative:
    """The ``order``-th derivative of each column, over the shortest window that keeps noise out.

    ``times_longer`` stretches the windows found, to see what depends on them.
    """
    from scipy.signal import savgol_coeffs

    if x.shape[0] < _FEWEST_SAMPLES:
        raise ValueError(f"the log needs {_FEWEST_SAMPLES} samples or more")
    longest = min(int(LONGEST_WINDOW_S / dt_s) | 1, (x.shape[0] - 1) | 1)
    if longest > x.shape[0]:
        longest -= 2
    noise = noise_of(x)
    values = np.empty_like(x)
    windows = np.zeros(x.shape[1])
    quiet = np.zeros(x.shape[1], dtype=bool)
    left = np.arange(x.shape[1])
    window = _SHORTEST_WINDOW
    while left.size:
        y = _filtered(x[:, left], window, order, dt_s)
        gain = float(
            np.linalg.norm(
                savgol_coeffs(window, min(3, window - 1), deriv=order, delta=dt_s)
            )
        )
        most = np.maximum(_NOISE_SHARE * np.quantile(np.abs(y), 0.999, axis=0), _QUIET)
        good = gain * noise[left] <= most
        done = good if window < longest else np.ones(left.size, dtype=bool)
        values[:, left[done]] = y[:, done]
        windows[left[done]] = window
        quiet[left[done]] = good[done]
        left = left[~done]
        window = min(max(window + 2, int(1.4 * window) | 1), longest)
    if times_longer > 1.0:
        for w in np.unique(windows):
            longer = max(int(times_longer * w) | 1, int(w) + 2)
            longer = min(longer, (x.shape[0] - 1) | 1)
            longer = longer if longer <= x.shape[0] else longer - 2
            same = windows == w
            values[:, same] = _filtered(x[:, same], longer, order, dt_s)
            windows[same] = longer
    return Derivative(values, windows * dt_s, quiet)


@dataclass(frozen=True)
class PartLoads:
    """The twelve loads on the part over a log, and how they were read."""

    dt_s: float
    coefficients: FloatArray  # (T, 12)
    longest_window_s: float
    noisy: tuple[str, ...]  # what is still noisy over the longest window
    not_logged: tuple[
        str, ...
    ]  # joints between base and part that the log does not have
    uses_imu: Literal["none", "base", "part"]


def _part_joints(model: RobotModel, link: str) -> list[str]:
    """The moving joints between the robot's base and ``link``."""
    above = {j.child: j for j in model.joints}
    moving = {j.name for j in model.moving_joints}
    out: list[str] = []
    at = link
    while at in above:
        if above[at].name in moving:
            out.append(above[at].name)
        at = above[at].parent
    return out


def part_loads(
    log: JointLog,
    model: RobotModel,
    link: str,
    *,
    held: Mapping[str, float] | None = None,
    imu_link: str | None = None,
    times_longer: float = 1.0,
    stepped: bool = False,
) -> PartLoads:
    """What a part fixed to ``link`` of ``model`` (its base pinned, as imported) felt over ``log``.

    ``held`` are joints that were locked in the run, with their positions (rad or m). A log with an
    IMU moves the base by it; ``imu_link`` is the link it sits on, the base link by default. One
    that is fixed to the part itself tells all, and the joints are not needed. Without an IMU the
    base stands still and upright. ``stepped`` reads the
    log of a simulation that took one step from each row to the next (see :data:`STEPPED`): every
    acceleration is then the one of the step, as the simulation had it.
    """
    from piginot.robotics.floating_base import free_base_model
    from piginot.robotics.rigid_body import STANDARD_GRAVITY_M_S2, KinematicTree

    model.link(link)
    names = [j.name for j in model.moving_joints]
    unknown = sorted(set(log.joints) - set(names))
    if unknown:
        raise ValueError(f"the robot has no joints named {', '.join(unknown[:5])}")
    dt = 1.0 / log.sample_rate_hz
    t_count = log.time_s.size
    home = dict(zip(names, model.home_configuration(), strict=True))
    q = np.tile([home[n] for n in names], (t_count, 1)).astype(np.float64)
    for name, value in (held or {}).items():
        if name in names:
            q[:, names.index(name)] = float(value)
    for k, name in enumerate(log.joints):
        q[:, names.index(name)] = log.q[:, k]
    qd, qdd = np.zeros_like(q), np.zeros_like(q)
    has_imu = log.gyro_rad_s is not None and log.accel_m_s2 is not None
    tree = KinematicTree(free_base_model(model) if has_imu else model)
    imu = tree.frames[imu_link or model.base_link]
    on_part = has_imu and imu.body == tree.frames[link].body
    between = [] if on_part else _part_joints(model, link)
    logged = [n for n in between if n in log.joints]
    windows, noisy = [0.0], []
    cols = [names.index(n) for n in logged]
    if logged and stepped:
        qd[:, cols], qdd[:, cols] = (_stepped(q[:, cols], dt, k) for k in (1, 2))
    elif logged:
        speed = derivative(q[:, cols], dt, 1, times_longer=times_longer)
        push = derivative(q[:, cols], dt, 2, times_longer=times_longer)
        qd[:, cols], qdd[:, cols] = speed.values, push.values
        windows.append(float(push.window_s.max()))
        noisy = [n for n, ok in zip(logged, push.quiet, strict=True) if not ok]
    if log.gyro_rad_s is None or log.accel_m_s2 is None:
        motions = [
            tree.link_motion(q[s], qd[s], qdd[s], link) for s in _batches(t_count)
        ]
    else:
        base = tree.frames[link if on_part else model.base_link]
        if imu.body != base.body:
            raise ValueError(
                f"the IMU's link {imu_link!r} is fixed neither to the base {model.base_link!r} nor "
                f"to the part {link!r}: log an IMU that is"
            )
        turn = np.asarray(base.offset.r).T @ np.asarray(imu.offset.r)
        away = np.asarray(base.offset.r).T @ (
            np.asarray(imu.offset.p) - np.asarray(base.offset.p)
        )
        if stepped:
            spin = _stepped(log.gyro_rad_s, dt, 1)
        else:
            read = derivative(log.gyro_rad_s, dt, 1, times_longer=times_longer)
            windows.append(float(read.window_s.max()))
            if not bool(read.quiet.all()):
                noisy.append("the gyro")
            spin = read.values
        omega = log.gyro_rad_s @ turn.T
        alpha = spin @ turn.T
        lever = np.broadcast_to(away, omega.shape)
        force = (
            log.accel_m_s2 @ turn.T
            - np.cross(alpha, lever)
            - np.cross(omega, np.cross(omega, lever))
        )
        if on_part:
            return _loads(dt, [(omega, alpha, force)], windows, noisy, (), "part")
        # The part feels the base's turning and specific force and nothing else of it, so the base
        # may as well be where its six coordinates are zero. There they are x, y, z, then turns
        # about z, y and x, and what their speeds add to the turning acceleration is taken off.
        still = np.zeros((t_count, 6))
        rates = still.copy()
        rates[:, 3:] = omega[:, ::-1]
        gravity = np.asarray(STANDARD_GRAVITY_M_S2, dtype=np.float64)
        motions = []
        for s in _batches(t_count):
            at = np.hstack([still[s], q[s]])
            moves = np.hstack([rates[s], qd[s]])
            push6 = np.hstack([force[s] + gravity, still[s, 3:], qdd[s]])
            _, extra, _ = tree.link_motion(at, moves, push6, model.base_link)
            push6[:, 3:6] = (alpha[s] - extra.numpy())[:, ::-1]
            motions.append(tree.link_motion(at, moves, push6, link))
    return _loads(
        dt,
        [(w.numpy(), a.numpy(), f.numpy()) for w, a, f in motions],
        windows,
        noisy,
        [n for n in between if n not in log.joints and n not in (held or {})],
        "base" if has_imu else "none",
    )


def other_readings(
    log: JointLog, model: RobotModel, link: str, **how: Any
) -> tuple[PartLoads, PartLoads]:
    """The same loads read over windows twice as long, and from one sample to the next."""
    return (
        part_loads(log, model, link, times_longer=2.0, **how),
        part_loads(log, model, link, stepped=True, **how),
    )


def _loads(
    dt_s: float,
    motions: Sequence[tuple[FloatArray, FloatArray, FloatArray]],
    windows: Sequence[float],
    noisy: Sequence[str],
    not_logged: Sequence[str],
    uses_imu: Literal["none", "base", "part"],
) -> PartLoads:
    loads = np.concatenate([load_coefficients(w, a, f) for w, a, f in motions])
    if not bool(np.all(np.isfinite(loads))):
        raise ValueError("the log gives loads on the part that are not finite")
    return PartLoads(
        dt_s, loads, max(windows), tuple(noisy), tuple(not_logged), uses_imu
    )


def _batches(count: int) -> list[slice]:
    return [slice(k, min(k + _BATCH, count)) for k in range(0, count, _BATCH)]


# ---- stress and damage ------------------------------------------------------------------------


@compiled
def _reversals(
    signal: FloatArray, gate: float, state: FloatArray, out: FloatArray
) -> int:
    """The turning points of ``signal`` that a swing larger than ``gate`` follows, into ``out``.

    ``state`` carries the direction (0 before the first swing), the running extreme and the start
    from one piece of a long signal to the next. Returns how many were written.
    """
    way, low, high = state[0], state[1], state[2]
    count = 0
    for v in signal:
        if way == 0.0:
            low, high = min(low, v), max(high, v)
            if high - low > gate:
                way = 1.0 if v == high else -1.0
                out[count] = low if way > 0.0 else high
                count += 1
                low = high = v
        elif way > 0.0:
            if v > high:
                high = v
            elif high - v > gate:
                out[count] = high
                count += 1
                way, low = -1.0, v
        elif v < low:
            low = v
        elif v - low > gate:
            out[count] = low
            count += 1
            way, high = 1.0, v
    state[0], state[1], state[2] = way, low, high
    return count


@compiled
def _count_damage(
    turns: FloatArray, strength: float, exponent: float, tensile: float, limit: float
) -> tuple[float, float, int]:
    """Palmgren-Miner damage of a history repeated as a block, its largest range and its cycles.

    ASTM E1049 rainflow with Goodman's correction and a Basquin law, as
    :func:`piginot.stateful.fatigue_fracture.evaluate_fatigue_life` counts them.
    """
    n = turns.size
    if n < 2:
        return 0.0, 0.0, 0
    top = int(np.argmax(turns))
    stack = np.empty(n + 1)
    depth, damage, largest, cycles = 0, 0.0, 0.0, 0
    for k in range(n + 1):
        v = turns[(top + k) % n]
        # Where the block's end meets its start, points in the middle of a swing are no turns.
        while (
            depth >= 2
            and (stack[depth - 1] - stack[depth - 2]) * (v - stack[depth - 1]) >= 0.0
        ):
            depth -= 1
        stack[depth] = v
        depth += 1
        while depth >= 3:
            newest = abs(stack[depth - 1] - stack[depth - 2])
            before = abs(stack[depth - 2] - stack[depth - 3])
            if newest < before:
                break
            mean = 0.5 * (stack[depth - 2] + stack[depth - 3])
            amplitude = 0.5 * before
            if mean + amplitude >= tensile:
                amplitude = np.inf
            elif mean > 0.0:
                amplitude = amplitude / (1.0 - mean / tensile)
            if amplitude > limit and amplitude > 0.0:
                damage += 2.0 * (amplitude / strength) ** (-1.0 / exponent)
            largest = max(largest, before)
            cycles += 1
            stack[depth - 3] = stack[depth - 1]
            depth -= 2
    return damage, largest, cycles


@dataclass(frozen=True)
class RunDamage:
    """What a run did to the part: its peak stress, and the Miner damage of one such run."""

    damage: float
    peak_mpa: float
    node: int
    xyz_mm: tuple[float, float, float]
    plane: int
    largest_range_mpa: float
    cycles: int
    stress_jump_rel: float
    resolved: bool  # whether the mesh is fine enough where the peak sits
    softer_mount_damage: float
    softer_mount_peak_mpa: float
    read_damage: tuple[float, float]  # over the ways to read the log
    reading_factor: float  # what READING_ERROR in the stress does to the damage
    shock_factor: float  # what shocks shorter than a sample may add to the damage
    enough_hz: float  # a log this fast misses no shock that the part would feel


@dataclass(frozen=True)
class _Watched:
    """The nodes and planes where a run does the most to the part."""

    nodes: NDArray[np.int64]  # among all of the basis
    deviator: FloatArray  # (12, 5 H)
    planes: NDArray[np.int64]  # (P, 2): node, plane
    normal: FloatArray  # (12, P)
    gate_mpa: float  # smaller swings do no damage


def _watch(model: PartHealthModel, loads: PartLoads) -> _Watched:
    """Pick them from the loads that reach furthest, among the nodes where a peak can sit."""
    from piginot.robotics.part_bound import any_motion, pick_nodes, scaled_deviator

    inside = np.flatnonzero(model.evaluated)
    kept, _ = pick_nodes(scaled_deviator(model.basis.stress[:, inside]), any_motion)
    near = inside[kept]
    normal = _normal_stress(model.basis.stress[:, near])
    planes = normal.reshape(12, -1)
    some = planes[:, :: max(planes.shape[1] // _DIRECTIONS, 1)]
    found = []
    for _, piece in felt_pieces(
        loads.coefficients, loads.dt_s, model.basis.load_frequencies_hz
    ):
        along = piece @ some
        ends = np.concatenate([along.argmax(axis=0), along.argmin(axis=0)])
        found.append(piece[np.unique(ends)])
    felt = np.concatenate(found)
    size = np.linalg.norm(
        np.tensordot(felt, scaled_deviator(model.basis.stress[:, near]), axes=1), axis=2
    )
    hot = near[np.argsort(-size.max(axis=0), kind="stable")[:HOTTEST_NODES]]
    signal = felt @ planes
    low, high = signal.min(axis=0), signal.max(axis=0)
    tensile = model.spec.fatigue.ultimate_tensile_mpa
    mean = np.clip(0.5 * (low + high), 0.0, 0.99 * tensile)
    worst = (high - low) / (1.0 - mean / tensile)
    chosen = np.argsort(-worst, kind="stable")[:PLANES_COUNTED]
    node, plane = np.divmod(chosen, normal.shape[2])
    return _Watched(
        nodes=hot,
        deviator=scaled_deviator(model.basis.stress[:, hot]).reshape(12, -1),
        planes=np.stack([near[node], plane], axis=1),
        normal=planes[:, chosen],
        gate_mpa=_GATE * float((high - low)[chosen].max()),
    )


def _normal_stress(stress: FloatArray) -> FloatArray:
    """The normal stress on each plane, ``(12, N, 13)``, from Voigt stresses ``(12, N, 6)``."""
    n = PLANE_NORMALS
    weights = np.stack(
        [
            n[:, 0] ** 2,
            n[:, 1] ** 2,
            n[:, 2] ** 2,
            2.0 * n[:, 1] * n[:, 2],
            2.0 * n[:, 0] * n[:, 2],
            2.0 * n[:, 0] * n[:, 1],
        ]
    )
    out: FloatArray = stress @ weights
    return out


@dataclass(frozen=True)
class _Counted:
    """One pass over a run at the watched nodes and planes."""

    peak_mpa: float
    node: int
    at_peak: FloatArray  # the felt loads (12,) at the peak
    damage: FloatArray  # (P,)
    largest_range_mpa: FloatArray
    cycles: NDArray[np.int64]


def _count(
    model: PartHealthModel,
    loads: PartLoads,
    watched: _Watched,
    *,
    frequency_share: float = 1.0,
    damping: float = VIBRATION_DAMPING,
) -> _Counted:
    law = model.spec.fatigue
    planes = watched.normal.shape[1]
    turns: list[list[FloatArray]] = [[] for _ in range(planes)]
    state = np.zeros((planes, 3))
    peak, node, at_peak = 0.0, int(watched.nodes[0]), loads.coefficients[0]
    pieces = felt_pieces(
        loads.coefficients,
        loads.dt_s,
        frequency_share * model.basis.load_frequencies_hz,
        damping=damping,
    )
    for start, piece in pieces:
        size = np.linalg.norm(
            (piece @ watched.deviator).reshape(len(piece), -1, 5), axis=2
        )
        frame, k = np.unravel_index(int(np.argmax(size)), size.shape)
        if size[frame, k] > peak:
            peak, node = float(size[frame, k]), int(watched.nodes[k])
            at_peak = piece[frame].copy()
        signals = np.ascontiguousarray((piece @ watched.normal).T)
        if start == 0:
            state[:, 1:] = signals[:, :1]
        room = np.empty(signals.shape[1] + 1)
        for p in range(planes):
            count = _reversals(signals[p], watched.gate_mpa, state[p], room)
            turns[p].append(room[:count].copy())
    damage, largest = np.zeros(planes), np.zeros(planes)
    cycles = np.zeros(planes, dtype=np.int64)
    for p in range(planes):
        way = state[p, 0]
        last = [state[p, 1] if way < 0.0 else state[p, 2]] if way != 0.0 else []
        history = np.concatenate([*turns[p], np.asarray(last, dtype=np.float64)])
        damage[p], largest[p], cycles[p] = _count_damage(
            history,
            law.surface_factor * law.fatigue_strength_coeff_mpa,
            law.fatigue_strength_exp,
            law.ultimate_tensile_mpa,
            law.surface_factor * law.endurance_limit_mpa,
        )
    return _Counted(peak, node, at_peak, damage, largest, cycles)


def _missed_shocks(
    model: PartHealthModel, loads: PartLoads, watched: _Watched, run: _Counted
) -> tuple[float, float]:
    """How much higher the stress may be for shocks between the samples, and the rate that shows all.

    The log spreads a change of speed ``J`` over a sample, as ``J / dt``. A part that swings at ``w``
    feels at most ``J w``.
    """
    from scipy.signal import butter, sosfilt

    basis = model.basis
    acts = np.abs(run.at_peak) * np.linalg.norm(basis.stress[:, run.node], axis=1)
    enough_hz = 2.0 * math.pi * float(basis.load_frequencies_hz[int(np.argmax(acts))])
    more = enough_hz * loads.dt_s
    if more <= 1.0:
        return 1.0, enough_hz
    memory, high, whole, mean, count = None, 0.0, 0.0, 0.0, 0
    for start, piece in felt_pieces(
        loads.coefficients, loads.dt_s, basis.load_frequencies_hz, piece=_BATCH
    ):
        signal = piece @ watched.normal[:, 0]
        if start == 0:
            first = float(signal[0])
            continue
        if memory is None:
            per_step = len(piece) // min(len(loads.coefficients) - 1, _BATCH)
            sos = butter(4, 0.5 / per_step, btype="high", output="sos")
            memory = np.zeros((sos.shape[0], 2))
        upper, memory = sosfilt(sos, signal - first, zi=memory)
        high += float(upper @ upper)
        whole += float((signal - first) @ (signal - first))
        mean += float((signal - first).sum())
        count += signal.size
    varies = whole - mean**2 / max(count, 1)
    smooth = varies <= 0.0 or high <= SMOOTH_SHARE**2 * varies
    return (1.0 if smooth else more), enough_hz


def run_damage(
    model: PartHealthModel, loads: PartLoads, others: Sequence[PartLoads] = ()
) -> RunDamage:
    """The damage that a run with ``loads`` does to the part, counted as a block that repeats.

    ``others`` are the loads of the same run as its log may be read too: smoother, over longer
    windows, and rawer, from one sample to the next. Smoothing takes shocks out of the damage and
    noise adds to it, so the true damage lies between them.
    """
    watched = _watch(model, loads)
    run = _count(model, loads, watched)
    softer = _count(
        model,
        loads,
        watched,
        frequency_share=SOFTER_MOUNT,
        damping=0.5 * VIBRATION_DAMPING,
    )
    read = [run, *(_count(model, other, watched) for other in others)]
    worst = int(
        np.argmax(
            np.where(run.damage > 0.0, run.damage, run.largest_range_mpa * 1.0e-300)
        )
    )
    node, plane = (int(v) for v in watched.planes[worst])
    # A simulated run read step by step is the run itself.
    more, enough_hz = _missed_shocks(model, loads, watched, run)
    exponent = -1.0 / model.spec.fatigue.fatigue_strength_exp
    jump, _ = stress_jump(model, int(model.basis.corner_nodes[run.node]), run.at_peak)
    x, y, z = (float(v) for v in model.basis.positions_mm[node])
    return RunDamage(
        damage=float(run.damage[worst]),
        peak_mpa=run.peak_mpa,
        node=int(model.basis.corner_nodes[node]),
        xyz_mm=(x, y, z),
        plane=plane,
        largest_range_mpa=float(run.largest_range_mpa[worst]),
        cycles=int(run.cycles[worst]),
        stress_jump_rel=jump,
        resolved=jump <= STRESS_JUMP_TOLERANCE,
        softer_mount_damage=float(softer.damage.max()),
        softer_mount_peak_mpa=softer.peak_mpa,
        read_damage=(
            min(float(r.damage.max()) for r in read),
            max(float(r.damage.max()) for r in read),
        ),
        reading_factor=(1.0 + READING_ERROR) ** exponent if others else 1.0,
        shock_factor=more**exponent if others else 1.0,
        enough_hz=enough_hz,
    )


# ---- how sure that is, and what is left ---------------------------------------------------------


@dataclass(frozen=True)
class LifeSpread:
    """How far the real life of a part may be from the one computed, for eight of ten such parts."""

    band: (
        float  # the life nine of ten reach not, over the life one of ten does not reach
    )
    shorter: float  # share of the computed life at the short end
    longer: float
    surface_shorter: (
        float  # what an unknown surface takes off the short end, contained in it
    )
    basis: str

    def document(self) -> dict[str, Any]:
        return {
            "eight_of_ten_within": [round(self.shorter, 6), round(self.longer, 6)],
            "sn_band": self.band,
            "miner_cov": MINER_COV,
            "unknown_surface_rz_um": None
            if self.surface_shorter == 1.0
            else UNKNOWN_SURFACE_RZ_UM,
            "unknown_surface_life_factor": round(self.surface_shorter, 6),
            "basis": self.basis,
        }


def estimated_curve_warning(family: str | None) -> str:
    """What every result says whose fatigue life rests on a curve from the tensile strength."""
    band = _LIFE_BAND[True, "steel" if family == "steel" else "aluminium"]
    return (
        "The fatigue curve is estimated from the tensile strength, not measured. Eight in ten "
        f"smooth test bars last within a factor of about {math.sqrt(band):.0f} of the life such "
        "a curve gives, and a notched part can be much further off. For a decision, give a "
        "measured curve (fatigue_strength_coeff_mpa and fatigue_strength_exp)."
    )


def life_spread(law: FatigueSpec) -> LifeSpread:
    """The scatter of parts and laws, from published tests; see the module text."""
    family = "steel" if law.family == "steel" else "aluminium"
    band = _LIFE_BAND[law.estimated, family]
    law_sd = math.log(band) / (2.0 * _Z_80)
    sum_sd = math.sqrt(math.log(1.0 + MINER_COV**2))
    reach = math.exp(_Z_80 * math.hypot(law_sd, sum_sd))
    surface = 1.0
    if (
        law.estimated
        and law.surface_roughness_rz_um is None
        and law.family in ("steel", "aluminium")
    ):
        weaker = surface_factor(
            UNKNOWN_SURFACE_RZ_UM, law.ultimate_tensile_mpa, law.family
        )
        surface = weaker ** (-1.0 / law.fatigue_strength_exp)
    where = (
        "an S-N law estimated from the tensile strength"
        if law.estimated
        else "a measured S-N law"
    )
    other = (
        ""
        if law.family in ("steel", "aluminium")
        else ", taken from aluminium alloys, since the tests had no others"
    )
    return LifeSpread(
        band=band,
        shorter=surface / reach,
        longer=reach,
        surface_shorter=surface,
        basis=(
            f"Scatter of {where}: nine of ten lives lie below {band:g} times the life that one "
            f"in ten does not reach (Waechter and Esderts 2018, 344 data sets{other}). Damage "
            f"sum at failure 1 with a coefficient of variation of {MINER_COV:g} (Wirsching 1984)."
            + (
                ""
                if surface == 1.0
                else " The short end also has an ordinary machined surface, Rz "
                f"{UNKNOWN_SURFACE_RZ_UM:g} um, since the part's is not known (FKM guideline)."
            )
        ),
    )


def run_range(run: RunDamage) -> tuple[float, float]:
    """The run's least and most damage: a softer mount, the ways to read its log and what it misses."""
    low, high = run.read_damage
    if run.damage <= 0.0:
        return 0.0, max(high, run.softer_mount_damage) * run.shock_factor
    mount = run.softer_mount_damage / run.damage
    return (
        low * min(1.0, mount) / run.reading_factor,
        high * max(1.0, mount) * run.reading_factor * run.shock_factor,
    )


def life_summary(
    damage: float,
    least: float,
    most: float,
    hours: float,
    *,
    shorter: float,
    longer: float,
) -> dict[str, Any]:
    """What is used and what is left, when the robot goes on as it did over ``hours``.

    ``damage`` is the Miner sum of all runs, ``least`` and ``most`` its range from
    :func:`run_range`; ``shorter`` and ``longer`` are the ends of a :class:`LifeSpread`. The part is due (``plan``, ``replace``) by what was counted and the scatter
    of parts. Where only the reading of the logs takes the range that far, the state is ``unsure``:
    a better log helps, a new part does not.
    """
    low, high = least / longer, most / shorter
    counted = damage / shorter
    state: State = "fine"
    if counted >= 0.5:
        state = "replace" if counted >= 1.0 else "plan"
    elif high >= 0.5:
        state = "unsure"

    def left(used: float) -> float:
        if used * MOST_HOURS <= hours:
            return MOST_HOURS
        return min(max(hours / used - hours, 0.0), MOST_HOURS)

    return {
        "state": state,
        "used": damage,
        "used_range": [low, high],
        "hours": round(hours, 6),
        "hours_left": left(damage),
        "hours_left_range": [left(high), left(low)],
        "most_hours": MOST_HOURS,
    }


__all__ = (
    "LONGEST_WINDOW_S",
    "STEPPED",
    "MINER_COV",
    "MOST_HOURS",
    "READING_ERROR",
    "UNKNOWN_SURFACE_RZ_UM",
    "Derivative",
    "LifeSpread",
    "PartLoads",
    "RunDamage",
    "derivative",
    "life_spread",
    "life_summary",
    "noise_of",
    "other_readings",
    "part_loads",
    "run_damage",
    "run_range",
)
