"""Replay a sensor log through the Sensor Twin, one moment after another.

A log is a CSV with one row per moment: an optional time column (``t_s``,
``time_s``, ``time`` or ``t``) and one column per sensor, named by the sensor
ids of a readings file that says where each sensor sits (its position,
direction, kind and gage length). That readings file is the layout; its own
values are not used. Every selected moment goes through the same
:func:`~piginot.identify.sensor_twin.reconstruct` as a single reading set, on
the same FEM factorization, so a log costs one solve per support set however
long it is.

The noise of each channel is estimated from the log itself (second differences
along time) unless it is stated. Optional reference columns, such as the load
cells of a lab test, are compared with the identified loads after the fact; the
twin never sees them.
"""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import io
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from piginot.identify.contracts import (
    ObservationError,
    SensorObservation,
    SensorReading,
)
from piginot.identify.sensors import (
    displacement_scale_to_mm,
    second_difference_sigma,
    strain_scale_to_one,
)

FloatArray = NDArray[np.float64]

REPLAY_SCHEMA = "formamech.sensor-log-replay-v1"
MAX_LOG_BYTES = 32 * 1024 * 1024
MAX_LOG_ROWS = 500_000
MAX_FRAMES = 2000
TIME_COLUMNS = ("t_s", "time_s", "time", "t")
_FORCE_TO_N = {"n": 1.0, "kn": 1.0e3, "mn": 1.0e6, "lbf": 4.4482216152605}

REPLAY_SCOPE = (
    "Each moment is a numerical inference under the linear-elastic FEM model of the "
    "part, as for one set of readings: the loads that best explain that moment, with "
    "their spread. Moments are treated one at a time (no dynamics, no smoothing "
    "between them). Comparing with reference columns such as load cells is a check "
    "of the twin on this log, not an experimental validation of the model."
)


@dataclass(frozen=True)
class SensorLog:
    """The numeric columns of a log, in the units of the file."""

    times_s: FloatArray
    columns: Mapping[str, FloatArray]
    time_column: str | None
    source: Mapping[str, Any]

    @property
    def rows(self) -> int:
        return int(self.times_s.size)


@dataclass(frozen=True)
class ReferenceLoad:
    """A log column that measured the load on one face, such as a load cell."""

    face_tag: str
    column: str
    unit: str = "N"
    component: str = "magnitude"  # "magnitude" or "x" / "y" / "z"

    def scale_to_n(self) -> float:
        key = self.unit.strip().lower()
        if key not in _FORCE_TO_N:
            raise ObservationError(
                f"reference {self.column!r}: unknown force unit {self.unit!r}; use one "
                f"of {sorted(_FORCE_TO_N)}"
            )
        return _FORCE_TO_N[key]


def _cell(raw: str) -> float:
    raw = raw.strip()
    if not raw:
        return math.nan
    try:
        val = float(raw)
    except ValueError:
        return math.nan
    return val if math.isfinite(val) else math.nan


def parse_sensor_log(
    text: str, *, source: Mapping[str, Any] | None = None
) -> SensorLog:
    """Read a log: comment lines start with ``#``; blank or non-numeric cells are gaps."""
    lines = [
        ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")
    ]
    if len(lines) < 2:
        raise ObservationError(
            "the log needs a header row and at least one row of values"
        )
    reader = csv.reader(io.StringIO("\n".join(lines)))
    header = [h.strip() for h in next(reader)]
    if len(set(h.lower() for h in header)) != len(header) or any(not h for h in header):
        raise ObservationError(
            "every column of the log needs a name, and names must differ"
        )
    rows: list[list[str]] = []
    for row in reader:
        rows.append(row)
        if len(rows) > MAX_LOG_ROWS:
            raise ObservationError(f"the log has more than {MAX_LOG_ROWS} rows")
    lower = [h.lower() for h in header]
    t_col = next((c for c in TIME_COLUMNS if c in lower), None)
    data = np.full((len(rows), len(header)), np.nan)
    for i, row in enumerate(rows):
        for j, raw in enumerate(row[: len(header)]):
            data[i, j] = _cell(raw)
    if t_col is None:
        times: FloatArray = np.arange(len(rows), dtype=np.float64)
    else:
        times = np.asarray(data[:, lower.index(t_col)], dtype=np.float64)
        if np.isnan(times).any():
            raise ObservationError(
                f"the time column {t_col!r} has a gap or a non-number"
            )
        if np.any(np.diff(times) < 0.0):
            raise ObservationError(f"the time column {t_col!r} must not go backwards")
    columns = {
        h: data[:, j].copy()
        for j, h in enumerate(header)
        if t_col is None or lower[j] != t_col
    }
    return SensorLog(
        times_s=times,
        columns=columns,
        time_column=None if t_col is None else header[lower.index(t_col)],
        source=dict(source or {}),
    )


def read_sensor_log(path: Path) -> SensorLog:
    if not path.is_file():
        raise FileNotFoundError(f"log not found: {path}")
    if path.stat().st_size > MAX_LOG_BYTES:
        raise ObservationError(f"the log is larger than {MAX_LOG_BYTES} bytes")
    data = path.read_bytes()
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ObservationError("the log is not UTF-8 text") from exc
    return parse_sensor_log(
        text, source={"file": path.name, "sha256": hashlib.sha256(data).hexdigest()}
    )


def _column(log: SensorLog, name: str) -> tuple[str, FloatArray]:
    by_lower = {k.lower(): k for k in log.columns}
    key = by_lower.get(name.lower())
    if key is None:
        raise ObservationError(
            f"the log has no column {name!r}; its columns are "
            f"{', '.join(sorted(log.columns)[:12])}"
        )
    return key, np.asarray(log.columns[key], dtype=np.float64)


def select_frames(
    times_s: FloatArray,
    *,
    start_s: float | None = None,
    end_s: float | None = None,
    every: int = 1,
    max_frames: int = 200,
) -> tuple[NDArray[np.intp], int]:
    """Rows to replay and how many rows the window held before thinning to ``max_frames``."""
    if every < 1:
        raise ObservationError("every must be 1 or more")
    if not 1 <= max_frames <= MAX_FRAMES:
        raise ObservationError(f"max_frames must be between 1 and {MAX_FRAMES}")
    keep = np.ones(times_s.size, dtype=bool)
    if start_s is not None:
        keep &= times_s >= float(start_s)
    if end_s is not None:
        keep &= times_s <= float(end_s)
    rows = np.nonzero(keep)[0][::every]
    if rows.size == 0:
        raise ObservationError("no row of the log falls in the chosen time window")
    in_window = int(rows.size)
    if rows.size > max_frames:
        rows = rows[np.linspace(0, rows.size - 1, max_frames).round().astype(np.intp)]
        rows = np.unique(rows)
    return rows.astype(np.intp), in_window


@dataclass(frozen=True)
class ChannelPlan:
    """How one layout sensor is read from the log."""

    reading: SensorReading
    column: str
    scale: float  # file unit -> canonical unit
    offset: float  # canonical, subtracted from every value
    sigma: float | None  # canonical
    sigma_source: str


def plan_channels(
    layout: SensorObservation,
    log: SensorLog,
    *,
    strain_unit: str = "microstrain",
    displacement_unit: str = "mm",
    zero_at_start: bool = False,
    noise_sigma_strain: float | None = None,
    noise_sigma_mm: float | None = None,
) -> list[ChannelPlan]:
    """Match each layout sensor to its log column, with units, offset and noise."""
    s_scale = strain_scale_to_one(strain_unit)
    d_scale = displacement_scale_to_mm(displacement_unit)
    plans: list[ChannelPlan] = []
    for r in layout.readings:
        name, values = _column(log, r.sensor_id)
        scale = s_scale if r.kind == "strain" else d_scale
        canon = values * scale
        finite = canon[np.isfinite(canon)]
        if finite.size == 0:
            raise ObservationError(f"the log column {name!r} has no numbers")
        offset = float(finite[0]) if zero_at_start else 0.0
        stated = noise_sigma_strain if r.kind == "strain" else noise_sigma_mm
        if r.sigma is not None:
            sigma, how = float(r.sigma), "stated in the layout"
        elif stated is not None:
            sigma, how = float(stated), "given as an argument"
        else:
            est = second_difference_sigma([float(v) for v in finite])
            if est is None:
                sigma, how = None, "left to the twin: too few or too flat to estimate"
            else:
                sigma, how = (
                    est,
                    "estimated from the log (second differences along time)",
                )
        plans.append(ChannelPlan(r, name, scale, offset, sigma, how))
    return plans


def frame_observation(
    plans: Sequence[ChannelPlan], log: SensorLog, row: int
) -> SensorObservation | None:
    """The readings of one row, or ``None`` when a channel has a gap there."""
    readings: list[SensorReading] = []
    for p in plans:
        raw = float(log.columns[p.column][row])
        if not math.isfinite(raw):
            return None
        readings.append(
            dataclasses.replace(
                p.reading, value=raw * p.scale - p.offset, sigma=p.sigma
            )
        )
    return SensorObservation(
        readings=tuple(readings),
        source={**dict(log.source), "row": int(row), "t_s": float(log.times_s[row])},
    )


Reconstructor = Callable[[SensorObservation], Mapping[str, Any]]


def _frame_load(ld: Mapping[str, Any]) -> dict[str, Any]:
    """One identified load as a force vector with 90% bands, whether fitted as a force or a pressure."""
    mag = float(ld.get("magnitude_n") or 0.0)
    if ld.get("kind") == "pressure":
        area = float(ld["area_mm2"])
        vec = [float(v) for v in ld["equivalent_force_n"]]
        p = float(ld["pressure_mpa"])
        lo_p, hi_p = (float(v) for v in ld["pressure_90_mpa"])
        unit = [v / (-p * area) if p != 0.0 else 0.0 for v in vec]
        comp_90 = [sorted((-lo_p * area * n, -hi_p * area * n)) for n in unit]
        if lo_p <= 0.0 <= hi_p:
            mag_90 = [0.0, max(abs(lo_p), abs(hi_p)) * area]
        else:
            mag_90 = sorted((abs(lo_p) * area, abs(hi_p) * area))
    else:
        vec = [float(v) for v in ld["force_n"]]
        comp_90 = [[float(a), float(b)] for a, b in ld["force_90_n"]]
        std = np.asarray(ld["force_std_n"], dtype=np.float64)
        direction = np.asarray(vec) / mag if mag > 0.0 else np.zeros(3)
        half = 1.645 * float(np.sqrt(np.sum((direction * std) ** 2)))
        mag_90 = [max(mag - half, 0.0), mag + half]
    return {
        "face_tag": str(ld["face_tag"]),
        "kind": str(ld.get("kind")),
        "force_n": vec,
        "force_90_n": comp_90,
        "magnitude_n": mag,
        "magnitude_90_n": [float(v) for v in mag_90],
    }


def _frame_row(
    row: int, t_s: float, report: Mapping[str, Any] | None, error: str | None
) -> dict[str, Any]:
    """One moment. Only an IDENTIFIED moment carries loads and stresses."""
    base: dict[str, Any] = {
        "row": row,
        "t_s": t_s,
        "loads": [],
        "peak_von_mises_mpa": None,
        "safety_factor": None,
    }
    if report is None:
        return {
            **base,
            "verdict": "REFUSED" if error else "GAP",
            "reason": error or "a channel has no reading at this moment",
        }
    verdict = str(report["verdict"])
    reasons = report.get("reasons") or []
    if verdict != "IDENTIFIED":
        return {
            **base,
            "verdict": verdict,
            "reason": str(reasons[0]) if reasons else None,
        }
    est = report.get("estimate") or {}
    peak = est.get("peak_von_mises_mpa") or {}
    safety = est.get("safety") or {}
    return {
        **base,
        "verdict": verdict,
        "reason": None,
        "selected": report.get("selected"),
        "loads": [_frame_load(ld) for ld in est.get("loads", []) or []],
        # Candidate faces left unloaded, with the most load (90%) the readings still allow.
        "unloaded_upper_90_n": {
            str(u["face_tag"]): u.get("upper_90_n")
            for u in est.get("unloaded_candidate_faces", []) or []
        },
        "peak_von_mises_mpa": {k: peak.get(k) for k in ("mean", "p05", "p95")},
        "safety_factor": safety.get("safety_factor"),
    }


def _component(vec: Sequence[float], component: str) -> float:
    if component == "magnitude":
        return float(np.linalg.norm(np.asarray(vec, dtype=np.float64)))
    return float(vec["xyz".index(component)])


def _band(load: Mapping[str, Any], component: str) -> tuple[float, float]:
    if component == "magnitude":
        lo, hi = load["magnitude_90_n"]
    else:
        lo, hi = load["force_90_n"]["xyz".index(component)]
    return float(lo), float(hi)


def compare_references(
    frames: Sequence[Mapping[str, Any]],
    log: SensorLog,
    references: Sequence[ReferenceLoad],
) -> list[dict[str, Any]]:
    """Identified load against each reference column, on the identified moments only."""
    out: list[dict[str, Any]] = []
    for ref in references:
        name, values = _column(log, ref.column)
        to_n = ref.scale_to_n()
        errs: list[float] = []
        inside = 0
        missing = 0
        series: list[dict[str, Any]] = []
        for fr in frames:
            truth = float(values[int(fr["row"])]) * to_n
            load = next(
                (ld for ld in fr["loads"] if ld["face_tag"] == ref.face_tag), None
            )
            series.append(
                {
                    "t_s": fr["t_s"],
                    "measured_n": truth if math.isfinite(truth) else None,
                    "identified_n": None
                    if load is None
                    else _component(load["force_n"], ref.component),
                }
            )
            if fr["verdict"] != "IDENTIFIED" or not math.isfinite(truth):
                continue
            if load is None:
                # The answer leaves this face unloaded: inside when the most load the
                # readings still allow on it covers the measured one.
                missing += 1
                upper = (fr.get("unloaded_upper_90_n") or {}).get(ref.face_tag)
                bound = 0.0 if upper is None else float(upper)
                low = 0.0 if ref.component == "magnitude" else -bound
                est, band = 0.0, (low, bound)
            else:
                est = _component(load["force_n"], ref.component)
                band = _band(load, ref.component)
            if ref.component == "magnitude":
                truth = abs(truth)
            errs.append(est - truth)
            if band[0] <= truth <= band[1]:
                inside += 1
        n = len(errs)
        arr = np.asarray(errs, dtype=np.float64)
        out.append(
            {
                "face_tag": ref.face_tag,
                "column": name,
                "component": ref.component,
                "unit_in_log": ref.unit,
                "moments_compared": n,
                "moments_face_not_loaded": missing,
                "rms_error_n": None if n == 0 else float(np.sqrt(np.mean(arr**2))),
                "mean_error_n": None if n == 0 else float(np.mean(arr)),
                "max_abs_error_n": None if n == 0 else float(np.max(np.abs(arr))),
                "inside_90_band": inside,
                "series": series,
            }
        )
    return out


def replay(
    plans: Sequence[ChannelPlan],
    log: SensorLog,
    rows: Sequence[int],
    reconstruct_one: Reconstructor,
    *,
    deadline: float | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> tuple[list[dict[str, Any]], bool]:
    """Run every selected row; stop cleanly, flagged, when ``deadline`` passes."""
    frames: list[dict[str, Any]] = []
    for row in rows:
        if deadline is not None and clock() > deadline:
            return frames, True
        t_s = float(log.times_s[int(row)])
        obs = frame_observation(plans, log, int(row))
        if obs is None:
            frames.append(_frame_row(int(row), t_s, None, None))
            continue
        try:
            report = reconstruct_one(obs)
        except ObservationError as exc:
            frames.append(_frame_row(int(row), t_s, None, str(exc)))
            continue
        frames.append(_frame_row(int(row), t_s, report, None))
    return frames, False


def summarize(frames: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    counts: dict[str, int] = {}
    for fr in frames:
        counts[fr["verdict"]] = counts.get(fr["verdict"], 0) + 1
    ident = [fr for fr in frames if fr["verdict"] == "IDENTIFIED"]
    peak = None
    if ident:
        worst = max(
            ident,
            key=lambda fr: float((fr["peak_von_mises_mpa"] or {}).get("mean") or 0.0),
        )
        pv = worst["peak_von_mises_mpa"] or {}
        peak = {
            "row": worst["row"],
            "t_s": worst["t_s"],
            "mean": pv.get("mean"),
            "p95": pv.get("p95"),
            "safety_factor": worst.get("safety_factor"),
        }
    faces = sorted({ld["face_tag"] for fr in ident for ld in fr["loads"]})
    max_load = {
        f: max(
            float(ld.get("magnitude_n") or 0.0)
            for fr in ident
            for ld in fr["loads"]
            if ld["face_tag"] == f
        )
        for f in faces
    }
    return {
        "moments": len(frames),
        "verdicts": counts,
        "identified_share": 0.0 if not frames else len(ident) / len(frames),
        "highest_peak_von_mises": peak,
        "largest_load_n": max_load,
    }


__all__ = (
    "MAX_FRAMES",
    "REPLAY_SCHEMA",
    "REPLAY_SCOPE",
    "ChannelPlan",
    "ReferenceLoad",
    "SensorLog",
    "compare_references",
    "frame_observation",
    "parse_sensor_log",
    "plan_channels",
    "read_sensor_log",
    "replay",
    "select_frames",
    "summarize",
)
