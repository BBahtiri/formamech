"""Did a logged contact slip or jam? Physics checks on a force log, without a learned model.

A robot test leaves a log of the force at one contact: the wrist sensor during an insertion, one
fingertip of a hand, the contact force a simulator wrote. :func:`check_contact_log` reads two
things off it.

* **Slip.** A contact carries sideways force up to ``mu`` times the force that presses it
  (Coulomb). Where the log stays at that limit for ``min_slip_s``, the contact is sliding. With the
  law of the robot's own soft fingertip (:mod:`piginot.robotics.fingertip`) the limit is the lower
  one at which half of that pad already slips. The log also shows how much friction the contact
  had at least: the largest share of the pressing force it carried sideways for that long. Well
  above ``friction_mu`` that means the friction given is too low, or that the force does not come
  from one surface facing ``normal_axis`` (a peg also leans on the wall of its hole). The slips
  are then not counted.
* **Jam.** With the tool's position in the log, a jam is a contact under load that hardly moves
  while the command moves on by more than ``jam_behind_mm``, until the tool moves again or the
  force goes away. A tool that reaches its end stop is behind its command too, by the little that
  the command overshoots, so that distance is the tolerance of the task. Without the commanded
  position all that can be said is that the tool pushed without moving, which a deliberate press
  does too.

Both are statements about the logged numbers and the friction given. Neither sees the object: a
part that slides while the sensor reads less than the limit, because the friction given is too
high, is not found.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal

import numpy as np
from numpy.typing import NDArray

from piginot.contracts.canonical import canonical_json_bytes
from piginot.robotics.bridges import SimulatorWrenchTrace
from piginot.robotics.fingertip import FingertipLaw

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]

CONTACT_LOG_SCHEMA: Final = "formamech.contact-log-check-v1"
AXES: Final = ("x", "y", "z")
NormalAxis = Literal["auto", "x", "y", "z"]

# A sliding contact sits at the friction limit, and noise puts samples on both sides of it.
_AT_LIMIT: Final = 0.95
# The friction the log shows may pass the one given by this much before the two disagree.
_FRICTION_SLACK: Final = 1.1
# Without contact_force_n, less than this share of the hardest press counts as no contact.
_CONTACT_SHARE: Final = 0.1
# The tool keeps up with its command while it covers more than this share of it.
_KEEPS_UP: Final = 0.2
_MAX_EVENTS: Final = 50
_MAX_POINTS: Final = 600


@dataclass(frozen=True, slots=True)
class ContactLogSettings:
    """What counts as contact, slip and jam."""

    friction_mu: float = 0.6
    normal_axis: NormalAxis = "auto"
    """Axis of the sensor frame that points into the contact."""
    contact_force_n: float | None = None
    """Less pressing force than this is no contact. ``None``: 10% of the hardest press."""
    min_slip_s: float = 0.02
    stall_speed_mm_s: float = 1.0
    """Slower than this the tool, and its command, stand still."""
    stall_window_s: float = 0.25
    """Travel is measured over this long, and a jam lasts at least this long."""
    jam_behind_mm: float = 2.0
    """A jam leaves the tool more than this behind a command that moves on."""
    safety_factor: float = 1.5
    tare_s: float = 0.0
    """Seconds at the start with nothing touching; their mean force is the sensor's zero."""

    def __post_init__(self) -> None:
        for name in (
            "friction_mu",
            "min_slip_s",
            "stall_speed_mm_s",
            "stall_window_s",
            "jam_behind_mm",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be positive")
        if self.normal_axis not in ("auto", *AXES):
            raise ValueError("normal_axis must be auto, x, y or z")
        if self.contact_force_n is not None and not self.contact_force_n > 0.0:
            raise ValueError("contact_force_n must be positive")
        if not math.isfinite(self.safety_factor) or self.safety_factor < 1.0:
            raise ValueError("safety_factor must be at least 1")
        if not math.isfinite(self.tare_s) or self.tare_s < 0.0:
            raise ValueError("tare_s must be zero or more")


def _runs(mask: BoolArray) -> list[tuple[int, int]]:
    """Stretches of true samples as (first, last)."""
    edges = np.diff(np.concatenate(([False], mask, [False])).astype(np.int8))
    return [
        (int(a), int(b) - 1)
        for a, b in zip(
            np.nonzero(edges == 1)[0], np.nonzero(edges == -1)[0], strict=True
        )
    ]


def _joined(
    runs: Sequence[tuple[int, int]], times: FloatArray, gap_s: float
) -> list[tuple[int, int]]:
    """Runs with less than ``gap_s`` between them, as one."""
    out: list[tuple[int, int]] = []
    for a, b in runs:
        if out and times[a] - times[out[-1][1]] < gap_s:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


def _held(values: FloatArray, samples: int) -> FloatArray:
    """The value that each sample and the ``samples - 1`` before it all reach."""
    if samples <= 1:
        return values.copy()
    padded = np.concatenate((np.full(samples - 1, -np.inf), values))
    return np.asarray(
        np.lib.stride_tricks.sliding_window_view(padded, samples).min(axis=1),
        dtype=np.float64,
    )


def _travel(times: FloatArray, positions: FloatArray, window_s: float) -> FloatArray:
    """How far a point is from where it was ``window_s`` earlier (mm); 0 before that."""
    before = np.maximum(times - window_s, times[0])
    then = np.column_stack(
        [np.interp(before, times, positions[:, k]) for k in range(3)]
    )
    moved = np.linalg.norm(positions - then, axis=1)
    return np.asarray(moved, dtype=np.float64)


def _pressing(
    forces: FloatArray, settings: ContactLogSettings, held_samples: int
) -> tuple[FloatArray, FloatArray, str, float, BoolArray]:
    """Force into the contact, force along it, the axis, its sign and where there is contact."""
    size = np.abs(forces)
    busy = np.linalg.norm(forces, axis=1)
    pushed = busy > _CONTACT_SHARE * float(busy.max())
    k = (
        int(np.argmax(size[pushed].mean(axis=0)))
        if settings.normal_axis == "auto"
        else AXES.index(settings.normal_axis)
    )
    sign = 1.0 if float(forces[pushed, k].sum()) >= 0.0 else -1.0
    normal = sign * forces[:, k]
    along = np.linalg.norm(np.delete(forces, k, axis=1), axis=1)
    # A single spike as two bodies meet is not how hard the contact presses.
    hardest = float(_held(normal, held_samples).max())
    least = (
        _CONTACT_SHARE * hardest
        if settings.contact_force_n is None
        else settings.contact_force_n
    )
    return normal, np.asarray(along), AXES[k], least, normal > least


def _press_for(
    along_n: float, friction_mu: float, law: FingertipLaw | None
) -> float | None:
    """The least pressing force that carries ``along_n`` without slip; ``None`` if not measured."""
    if law is None:
        return along_n / friction_mu
    lo, hi = law.range_n
    if law.at(hi).half_slip_tangential_force_n < along_n:
        return None
    if law.at(lo).half_slip_tangential_force_n >= along_n:
        return lo
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if law.at(mid).half_slip_tangential_force_n < along_n:
            lo = mid
        else:
            hi = mid
    return hi


def _slips(
    times: FloatArray,
    normal: FloatArray,
    along: FloatArray,
    contact: BoolArray,
    settings: ContactLogSettings,
    law: FingertipLaw | None,
    held_samples: int,
) -> tuple[dict[str, Any], FloatArray]:
    mu = settings.friction_mu
    pressing = np.where(contact, normal, 1.0)
    limit = np.where(contact, mu * normal, 0.0)
    at = _AT_LIMIT * mu * pressing
    unmeasured = 0.0
    if law is not None:
        pads, inside = law.half_slip_forces(pressing)
        on_pads = contact & inside
        limit = np.where(on_pads, pads, limit)
        at = np.where(on_pads, pads, at)
        unmeasured = float(np.mean(~inside[contact]))
    share = np.where(contact, along / pressing, 0.0)
    kept = _held(share, held_samples)
    shown = float(kept.max())
    use = _held(
        np.where(contact, along / np.where(contact, limit, 1.0), 0.0), held_samples
    )
    sliding = contact & (along >= at)
    runs = [
        (a, b)
        for a, b in _joined(_runs(sliding), times, settings.min_slip_s)
        if b - a + 1 >= held_samples
    ]
    steady = _held(np.where(contact, along, 0.0), held_samples)
    events: list[dict[str, Any]] = []
    for a, b in runs:
        peak = a + int(np.argmax(steady[a : b + 1]))
        need = _press_for(float(steady[peak]), mu, law)
        events.append(
            {
                "kind": "slip",
                "start_s": float(times[a]),
                "end_s": float(times[b]),
                "duration_s": float(times[b] - times[a]),
                "sideways_force_n": float(steady[peak]),
                "pressing_force_n": float(normal[peak]),
                "press_with_n": need,
            }
        )
    # Without a slip, what the log asked for at most; during one, the contact carried no more
    # than its limit, so the press it would have needed is at least this.
    most = max(
        (float(e["sideways_force_n"]) for e in events), default=float(steady.max())
    )
    need = _press_for(most, mu, law)
    doc: dict[str, Any] = {
        "limit": "friction" if law is None else "own_fingertip",
        "friction_mu": mu,
        "highest_use_of_limit": float(min(use.max(), 1.0e6)),
        "friction_shown": shown,
        "one_surface": bool(shown <= _FRICTION_SLACK * mu),
        "events": events,
        "sliding_s": float(sum(e["duration_s"] for e in events)),
        "largest_sideways_force_n": most,
        "press_with_at_least_n": need,
        "suggested_press_n": None if need is None else settings.safety_factor * need,
    }
    if law is not None:
        doc["share_outside_measured_squeezes"] = unmeasured
        doc["measured_range_n"] = list(law.range_n)
    return doc, limit


def _jams(
    times: FloatArray,
    size: FloatArray,
    contact_force_n: float,
    trace: SimulatorWrenchTrace,
    settings: ContactLogSettings,
) -> tuple[dict[str, Any], FloatArray | None, FloatArray | None]:
    window = settings.stall_window_s
    if trace.positions_mm is None:
        return (
            {
                "checked": False,
                "reason": (
                    "the log has no tool position: add the columns x, y, z, and x_cmd, y_cmd, "
                    "z_cmd for the commanded position, to see a jam"
                ),
                "events": [],
            },
            None,
            None,
        )
    loaded = size > contact_force_n
    moved = _travel(times, trace.positions_mm, window)
    commanded = trace.commanded_mm
    asked = None if commanded is None else _travel(times, commanded, window)
    still = settings.stall_speed_mm_s * window
    slow = still if asked is None else np.maximum(still, _KEEPS_UP * asked)
    # The first window has no earlier position to compare with.
    ready = times - times[0] >= window
    stuck = ready & loaded & (moved < slow)
    events: list[dict[str, Any]] = []
    for a, b in _joined(_runs(stuck), times, 0.5 * window):
        # The tool has stood still under load since the last sample that says otherwise.
        i0 = int(np.searchsorted(times, times[a] - window, side="left"))
        away = np.linalg.norm(
            trace.positions_mm[i0 : a + 1] - trace.positions_mm[a], axis=1
        )
        before = np.nonzero((away > still) | ~loaded[i0 : a + 1])[0]
        if before.size:
            i0 += int(before[-1]) + 1
        kind, behind = "stall", None
        if asked is not None and commanded is not None:
            # A press that turns into a jam starts when the command moves on.
            told = np.nonzero(asked[a : b + 1] >= still)[0]
            if told.size and told[0] > 0:
                i0 = a + int(told[0])
            lag = commanded[i0 : b + 1] - trace.positions_mm[i0 : b + 1]
            behind = float(np.linalg.norm(lag - lag[0], axis=1).max())
            kind = "jam" if behind > settings.jam_behind_mm else "stall"
        if times[b] - times[i0] < window * (1.0 - 1.0e-9):
            continue
        event: dict[str, Any] = {
            "kind": kind,
            "start_s": float(times[i0]),
            "end_s": float(times[b]),
            "duration_s": float(times[b] - times[i0]),
            "peak_force_n": float(size[i0 : b + 1].max()),
            "moved_mm": float(
                np.linalg.norm(trace.positions_mm[b] - trace.positions_mm[i0])
            ),
            # How far the command moved on without the tool.
            "behind_mm": behind,
            # The force went away, the tool moved on, or the log ends there.
            "ended": "log_end"
            if b == times.size - 1
            else "moved"
            if loaded[b + 1]
            else "released",
        }
        events.append(event)
    speed = moved / window
    return (
        {
            "checked": commanded is not None,
            "reason": None
            if commanded is not None
            else (
                "the log has no commanded position (x_cmd, y_cmd, z_cmd), so pushing without "
                "moving may be a jam or a deliberate press"
            ),
            "events": events,
        },
        speed,
        None if asked is None else asked / window,
    )


def _drawn(times: FloatArray, events: Sequence[dict[str, Any]], *peaks: int) -> Any:
    """Samples to draw: evenly spread, with the edges of every event and the peaks."""
    count = times.size
    even = np.linspace(0, count - 1, min(count, _MAX_POINTS)).astype(np.int64)
    edges = [
        int(np.searchsorted(times, e[key]))
        for e in events
        for key in ("start_s", "end_s")
    ]
    keep = np.unique(
        np.concatenate((even, np.asarray([*edges, *peaks], dtype=np.int64)))
    )
    return np.clip(keep, 0, count - 1)


def _verdict(slip: dict[str, Any], jam: bool) -> str:
    if not slip["one_surface"] and not jam:
        return "slip_unclear"
    slipped = bool(slip["events"]) and slip["one_surface"]
    return (
        "slip_and_jam"
        if slipped and jam
        else "slip"
        if slipped
        else "jam"
        if jam
        else "clear"
    )


def _checked(
    trace: SimulatorWrenchTrace,
    cfg: ContactLogSettings,
    fingertip: FingertipLaw | None,
) -> tuple[FloatArray, float]:
    """The log's force with its zero taken off, and the usual step between samples."""
    times = trace.times_s
    if times.size < 3:
        raise ValueError("the log needs at least 3 samples")
    columns = [times[:, None], trace.forces_n, trace.positions_mm, trace.commanded_mm]
    if not all(np.all(np.isfinite(c)) for c in columns if c is not None):
        raise ValueError(
            "the log has samples without a number; remove those rows first"
        )
    steps = np.diff(times)
    if np.any(steps <= 0.0):
        row = int(np.argmax(steps <= 0.0)) + 2
        raise ValueError(
            f"the log's time must grow from sample to sample; it does not at sample {row}"
        )
    if fingertip is not None and not math.isclose(
        cfg.friction_mu, fingertip.friction_mu, rel_tol=0.02
    ):
        raise ValueError(
            f"your fingertip was measured with friction_mu {fingertip.friction_mu:g}, not "
            f"{cfg.friction_mu:g}; leave friction_mu out to use the measured one"
        )
    step_s = float(np.median(steps))
    if cfg.stall_window_s < 3.0 * step_s:
        raise ValueError(
            f"the log has a sample every {step_s:.3g} s; stall_window_s must be at least "
            f"{3.0 * step_s:.3g}"
        )
    if cfg.min_slip_s > times[-1] - times[0]:
        raise ValueError("the log is shorter than min_slip_s")
    forces = trace.forces_n
    if cfg.tare_s > 0.0:
        forces = forces - forces[times - times[0] <= cfg.tare_s].mean(axis=0)
    if not float(np.linalg.norm(forces, axis=1).max()) > 0.0:
        raise ValueError(
            "the log's force is zero throughout; there is no contact to check"
        )
    return forces, step_s


def check_contact_log(
    trace: SimulatorWrenchTrace,
    settings: ContactLogSettings | None = None,
    *,
    fingertip: FingertipLaw | None = None,
) -> dict[str, Any]:
    """Where the logged contact slipped and where the tool jammed, with what would prevent it.

    With ``fingertip`` the friction is the one that pad was measured with, and the slip limit is
    where half of the pad slips; outside the squeezes it was measured at, plain friction.
    """
    cfg = ContactLogSettings() if settings is None else settings
    forces, step_s = _checked(trace, cfg, fingertip)
    times = trace.times_s
    # At least two samples: a single one at the limit is noise.
    held_samples = min(
        max(2, math.ceil(cfg.min_slip_s / step_s - 1.0e-9) + 1), times.size
    )
    normal, along, axis, least, contact = _pressing(forces, cfg, held_samples)
    if not np.any(contact):
        raise ValueError(
            f"nothing presses along {axis} with more than {least:.3g} N; choose another "
            "normal_axis or a lower contact_force_n"
        )
    slip, limit = _slips(times, normal, along, contact, cfg, fingertip, held_samples)
    size = np.asarray(np.linalg.norm(forces, axis=1), dtype=np.float64)
    jam, speed, asked = _jams(times, size, least, trace, cfg)
    jam["jam_count"] = sum(1 for e in jam["events"] if e["kind"] == "jam")
    found = [*slip["events"], *jam["events"]]
    keep = _drawn(times, found, int(np.argmax(along)), int(np.argmax(normal)))
    for part in (slip, jam):
        part["event_count"] = len(part["events"])
        longest = sorted(part["events"], key=lambda e: -float(e["duration_s"]))
        part["events"] = sorted(
            longest[:_MAX_EVENTS], key=lambda e: float(e["start_s"])
        )
    series: dict[str, Any] = {
        "times_s": times[keep].tolist(),
        "pressing_force_n": normal[keep].tolist(),
        "sideways_force_n": along[keep].tolist(),
        "slip_limit_n": limit[keep].tolist(),
        "speed_mm_s": None if speed is None else speed[keep].tolist(),
        "commanded_speed_mm_s": None if asked is None else asked[keep].tolist(),
    }
    doc: dict[str, Any] = {
        "schema": CONTACT_LOG_SCHEMA,
        "verdict": _verdict(slip, jam["jam_count"] > 0),
        "log": {
            "sha256": trace.trace_sha256,
            "sample_count": int(times.size),
            "duration_s": float(times[-1] - times[0]),
            "sample_interval_s": step_s,
        },
        "contact": {
            "normal_axis": axis,
            "chosen_by": "log" if cfg.normal_axis == "auto" else "argument",
            "least_force_n": float(least),
            "largest_pressing_force_n": float(_held(normal, held_samples).max()),
            "contact_s": float(np.sum(np.diff(times)[contact[1:] & contact[:-1]])),
        },
        "slip": slip,
        "jam": jam,
        "settings": {
            "min_slip_s": cfg.min_slip_s,
            "stall_speed_mm_s": cfg.stall_speed_mm_s,
            "stall_window_s": cfg.stall_window_s,
            "jam_behind_mm": cfg.jam_behind_mm,
            "safety_factor": cfg.safety_factor,
            "tare_s": cfg.tare_s,
        },
        "series": series,
        "scope": (
            "Physics checks on the logged force, not a trained detector. Slip: the sideways force "
            + (
                "stays at the friction limit"
                if fingertip is None
                else "reaches the force at which half of your fingertip slips"
            )
            + f" for friction {cfg.friction_mu:g}, with {axis} pointing into the contact. A slip "
            "on a surface with less friction than that is not seen. Jam: the tool is loaded and "
            f"hardly moves while its command moves on by more than {cfg.jam_behind_mm:g} mm; a "
            "command that means to push on into a surface looks the same. The numbers are only as "
            "good as the sensor, its zero and the friction given."
        ),
    }
    doc["receipt_sha256"] = hashlib.sha256(canonical_json_bytes(doc)).hexdigest()
    return doc


__all__ = (
    "AXES",
    "CONTACT_LOG_SCHEMA",
    "ContactLogSettings",
    "NormalAxis",
    "check_contact_log",
)
