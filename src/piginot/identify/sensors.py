"""Read sensor files into a ``formamech.observation-v1`` observation.

Four layouts are understood, each a UTF-8 file inside the workspace:

``gage table`` (CSV)
    One row per sensor: ``sensor_id, kind, x_mm, y_mm, z_mm, dx, dy, dz, value,
    unit`` and optionally ``sigma`` (in the same unit as ``value``),
    ``gage_length_mm`` and ``group``. ``kind`` is ``strain`` or
    ``displacement``. Strain units: ``microstrain`` (also ``ue``, ``µε``),
    ``strain``, ``mm/m``, ``%``. Displacement units: ``mm``, ``um`` (``µm``),
    ``m``, ``in``.

``DIC points`` (CSV)
    One row per point: ``x_mm, y_mm, z_mm, ux_mm, uy_mm, uz_mm`` and optionally
    ``sigma_mm``. Each point becomes three displacement readings that are held
    out together.

``fibre line`` (CSV)
    The points of one optical fibre in order along it: ``x_mm, y_mm, z_mm`` and
    ``microstrain`` (or ``strain``), optionally ``sigma_microstrain`` and
    ``gage_length_mm``. The measuring direction of each point follows the
    fibre. Without a stated sigma the noise is estimated from second
    differences along the fibre.

``observation`` (JSON)
    A ``formamech.observation-v1`` document as this module writes it.

Positions may also be given in m, cm or in (``x_m``, ``x_cm``, ``x_in``); they
are converted to mm. Lines that start with ``#`` are comments.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

from piginot.identify.contracts import (
    ObservationError,
    SensorObservation,
    SensorReading,
)

MAX_SENSOR_FILE_BYTES: Final = 50 * 1024 * 1024
#: First comment of a file with readings that nobody measured.
SIMULATED: Final = "Simulated readings, not a measurement."
MAX_READINGS: Final = 20_000

_LENGTH_TO_MM: Final[dict[str, float]] = {
    "mm": 1.0,
    "cm": 10.0,
    "m": 1000.0,
    "in": 25.4,
}
_DISPLACEMENT_TO_MM: Final[dict[str, float]] = {
    "mm": 1.0,
    "um": 1.0e-3,
    "µm": 1.0e-3,
    "micron": 1.0e-3,
    "m": 1000.0,
    "in": 25.4,
}
_STRAIN_TO_ONE: Final[dict[str, float]] = {
    "microstrain": 1.0e-6,
    "ue": 1.0e-6,
    "µε": 1.0e-6,
    "με": 1.0e-6,
    "ustrain": 1.0e-6,
    "strain": 1.0,
    "mm/m": 1.0e-3,
    "%": 1.0e-2,
}


def _norm_unit(raw: str) -> str:
    return raw.strip().lower().replace(" ", "")


def displacement_scale_to_mm(unit: str) -> float:
    key = _norm_unit(unit)
    if key not in _DISPLACEMENT_TO_MM:
        raise ObservationError(
            f"unknown displacement unit {unit!r}; use one of {sorted(_DISPLACEMENT_TO_MM)}"
        )
    return _DISPLACEMENT_TO_MM[key]


def strain_scale_to_one(unit: str) -> float:
    key = _norm_unit(unit)
    if key not in _STRAIN_TO_ONE:
        raise ObservationError(
            f"unknown strain unit {unit!r}; use one of {sorted(_STRAIN_TO_ONE)}"
        )
    return _STRAIN_TO_ONE[key]


def second_difference_sigma(values: Sequence[float]) -> float | None:
    """Noise standard deviation of an ordered, smooth signal from its second differences.

    For white noise of variance s^2 on a signal whose curvature is small at the
    sample spacing, the second difference has variance 6 s^2. The median absolute
    deviation keeps a few genuine kinks (a support, a load point) from inflating it.
    Returns ``None`` with fewer than five points.
    """
    if len(values) < 5:
        return None
    d2 = [
        values[i + 1] - 2.0 * values[i] + values[i - 1]
        for i in range(1, len(values) - 1)
    ]
    med = statistics.median(d2)
    mad = statistics.median(abs(v - med) for v in d2)
    sigma = 1.4826 * mad / math.sqrt(6.0)
    return sigma if sigma > 0.0 else None


def _rows(text: str) -> tuple[list[str], list[dict[str, str]]]:
    lines = [
        ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")
    ]
    if not lines:
        raise ObservationError("the sensor file has no rows")
    reader = csv.DictReader(io.StringIO("\n".join(lines)))
    header = [h.strip().lower() for h in (reader.fieldnames or [])]
    rows: list[dict[str, str]] = []
    for raw in reader:
        rows.append(
            {str(k).strip().lower(): (v or "").strip() for k, v in raw.items() if k}
        )
        if len(rows) > MAX_READINGS:
            raise ObservationError(f"more than {MAX_READINGS} rows in the sensor file")
    if not rows:
        raise ObservationError("the sensor file has a header but no rows")
    return header, rows


def _position_columns(header: Sequence[str]) -> tuple[tuple[str, str, str], float]:
    for unit, scale in _LENGTH_TO_MM.items():
        cols = (f"x_{unit}", f"y_{unit}", f"z_{unit}")
        if all(c in header for c in cols):
            return cols, scale
    if all(c in header for c in ("x", "y", "z")):
        return ("x", "y", "z"), 1.0
    raise ObservationError(
        "the sensor file needs position columns x_mm, y_mm, z_mm (or x_m, x_cm, x_in)"
    )


def _num(row: Mapping[str, str], col: str, line: int) -> float:
    raw = row.get(col, "")
    try:
        val = float(raw)
    except ValueError:
        raise ObservationError(
            f"row {line}: column {col!r} is not a number ({raw!r})"
        ) from None
    if not math.isfinite(val):
        raise ObservationError(f"row {line}: column {col!r} is not finite")
    return val


def _opt_num(row: Mapping[str, str], col: str, line: int) -> float | None:
    if not row.get(col, ""):
        return None
    return _num(row, col, line)


def _read_gage_table(
    header: Sequence[str], rows: Sequence[Mapping[str, str]]
) -> list[SensorReading]:
    pos_cols, pos_scale = _position_columns(header)
    id_col = "sensor_id" if "sensor_id" in header else "id"
    needed = (id_col, "kind", "dx", "dy", "dz", "value", "unit")
    missing = [c for c in needed if c not in header]
    if missing:
        raise ObservationError(f"gage table is missing column(s): {', '.join(missing)}")
    out: list[SensorReading] = []
    for line, row in enumerate(rows, start=2):
        kind = row.get("kind", "").lower()
        unit = row.get("unit", "")
        if kind == "strain":
            scale = strain_scale_to_one(unit)
        elif kind == "displacement":
            scale = displacement_scale_to_mm(unit)
        else:
            raise ObservationError(
                f"row {line}: kind must be 'strain' or 'displacement'"
            )
        sigma = _opt_num(row, "sigma", line)
        gage = _opt_num(row, "gage_length_mm", line)
        out.append(
            SensorReading(
                sensor_id=row[id_col],
                kind=kind,  # type: ignore[arg-type]
                position_mm=tuple(_num(row, c, line) * pos_scale for c in pos_cols),  # type: ignore[arg-type]
                direction=(
                    _num(row, "dx", line),
                    _num(row, "dy", line),
                    _num(row, "dz", line),
                ),
                value=_num(row, "value", line) * scale,
                sigma=None if sigma is None else abs(sigma) * scale,
                gage_length_mm=0.0 if gage is None or kind == "displacement" else gage,
                group=row.get("group", ""),
            )
        )
    return out


def _read_dic(
    header: Sequence[str], rows: Sequence[Mapping[str, str]]
) -> list[SensorReading]:
    pos_cols, pos_scale = _position_columns(header)
    comp_unit = next(
        (u for u in ("mm", "um", "m") if all(f"u{a}_{u}" in header for a in "xyz")),
        None,
    )
    if comp_unit is None:
        raise ObservationError(
            "DIC points need columns ux_mm, uy_mm, uz_mm (or _um, _m)"
        )
    scale = displacement_scale_to_mm(comp_unit)
    sigma_col = f"sigma_{comp_unit}"
    out: list[SensorReading] = []
    for line, row in enumerate(rows, start=2):
        pos = tuple(_num(row, c, line) * pos_scale for c in pos_cols)
        sigma = _opt_num(row, sigma_col, line)
        point = row.get("point_id") or f"P{line - 1:05d}"
        for axis, direction in (
            ("x", (1.0, 0.0, 0.0)),
            ("y", (0.0, 1.0, 0.0)),
            ("z", (0.0, 0.0, 1.0)),
        ):
            out.append(
                SensorReading(
                    sensor_id=f"{point}.u{axis}",
                    kind="displacement",
                    position_mm=pos,  # type: ignore[arg-type]
                    direction=direction,
                    value=_num(row, f"u{axis}_{comp_unit}", line) * scale,
                    sigma=None if sigma is None else abs(sigma) * scale,
                    group=point,
                )
            )
    return out


def _read_fibre(
    header: Sequence[str], rows: Sequence[Mapping[str, str]]
) -> tuple[list[SensorReading], dict[str, Any]]:
    pos_cols, pos_scale = _position_columns(header)
    if "microstrain" in header:
        value_col, scale, sigma_col = "microstrain", 1.0e-6, "sigma_microstrain"
    elif "strain" in header:
        value_col, scale, sigma_col = "strain", 1.0, "sigma_strain"
    else:
        raise ObservationError("a fibre line needs a 'microstrain' or 'strain' column")
    if len(rows) < 2:
        raise ObservationError(
            "a fibre line needs at least two points to have a direction"
        )
    pts = [
        tuple(_num(r, c, i + 2) * pos_scale for c in pos_cols)
        for i, r in enumerate(rows)
    ]
    values = [_num(r, value_col, i + 2) * scale for i, r in enumerate(rows)]
    sigmas = [_opt_num(r, sigma_col, i + 2) for i, r in enumerate(rows)]
    noise: dict[str, Any] = {}
    if all(s is None for s in sigmas):
        est = second_difference_sigma(values)
        if est is not None:
            noise = {
                "method": "second-difference along the fibre",
                "sigma": est,
                "kind": "strain",
            }
    out: list[SensorReading] = []
    for i, row in enumerate(rows):
        a = pts[max(i - 1, 0)]
        b = pts[min(i + 1, len(pts) - 1)]
        direction = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
        gage = _opt_num(row, "gage_length_mm", i + 2)
        sig = sigmas[i]
        out.append(
            SensorReading(
                sensor_id=row.get("sensor_id") or f"F{i + 1:05d}",
                kind="strain",
                position_mm=pts[i],  # type: ignore[arg-type]
                direction=direction,
                value=values[i],
                sigma=None if sig is None else abs(sig) * scale,
                gage_length_mm=0.0 if gage is None else gage,
            )
        )
    return out, noise


def detect_layout(header: Sequence[str]) -> str:
    """``gage-table``, ``dic-points`` or ``fibre-line`` from a CSV header."""
    cols = set(header)
    if "kind" in cols and "value" in cols:
        return "gage-table"
    if any(c.startswith("ux_") for c in cols):
        return "dic-points"
    if "microstrain" in cols or "strain" in cols:
        return "fibre-line"
    raise ObservationError(
        "cannot tell the layout of this sensor file: expected a gage table "
        "(kind, value, unit columns), DIC points (ux_mm, uy_mm, uz_mm) or a fibre "
        "line (microstrain column)"
    )


def parse_sensor_text(
    text: str, *, suffix: str = ".csv", source: Mapping[str, Any] | None = None
) -> SensorObservation:
    """Parse the content of a sensor file; ``suffix`` decides between CSV and JSON."""
    src: dict[str, Any] = dict(source or {})
    if suffix.lower() == ".json":
        try:
            doc = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ObservationError(f"the sensor file is not valid JSON: {exc}") from exc
        if not isinstance(doc, dict):
            raise ObservationError(
                "a JSON sensor file must hold one observation document"
            )
        obs = SensorObservation.from_document(doc)
        return SensorObservation(
            readings=obs.readings,
            source={**dict(obs.source), **src, "layout": "observation"},
            noise_estimate=obs.noise_estimate,
        )
    header, rows = _rows(text)
    layout = detect_layout(header)
    noise: dict[str, Any] = {}
    if layout == "gage-table":
        readings = _read_gage_table(header, rows)
    elif layout == "dic-points":
        readings = _read_dic(header, rows)
    else:
        readings, noise = _read_fibre(header, rows)
    if len(readings) > MAX_READINGS:
        raise ObservationError(f"more than {MAX_READINGS} readings")
    return SensorObservation(
        readings=tuple(readings),
        source={**src, "layout": layout},
        noise_estimate=noise,
    )


def is_simulated(path: Path) -> bool:
    """Whether a file says in its comments that nobody measured these readings."""
    with path.open(encoding="utf-8-sig") as lines:
        for line in lines:
            if not line.startswith("#"):
                return False
            if line.lstrip("# ").startswith(SIMULATED):
                return True
    return False


def read_sensor_file(path: Path) -> SensorObservation:
    """Read a sensor file (see the module docstring for the layouts)."""
    if not path.is_file():
        raise FileNotFoundError(f"sensor file not found: {path}")
    size = path.stat().st_size
    if size > MAX_SENSOR_FILE_BYTES:
        raise ObservationError(
            f"the sensor file is larger than {MAX_SENSOR_FILE_BYTES} bytes"
        )
    data = path.read_bytes()
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ObservationError("the sensor file is not UTF-8 text") from exc
    return parse_sensor_text(
        text,
        suffix=path.suffix,
        source={"file": path.name, "sha256": hashlib.sha256(data).hexdigest()},
    )


def write_gage_table(
    path: Path, readings: Sequence[SensorReading], *, comment: str = ""
) -> None:
    """Write readings as a gage table that :func:`read_sensor_file` reads back unchanged."""
    buf = io.StringIO()
    for line in comment.splitlines():
        buf.write(f"# {line}\n")
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(
        [
            "sensor_id",
            "kind",
            "x_mm",
            "y_mm",
            "z_mm",
            "dx",
            "dy",
            "dz",
            "value",
            "unit",
            "sigma",
            "gage_length_mm",
            "group",
        ]
    )
    for r in readings:
        if r.kind == "strain":
            value, unit, sigma = (
                r.value * 1.0e6,
                "microstrain",
                None if r.sigma is None else r.sigma * 1.0e6,
            )
        else:
            value, unit, sigma = r.value, "mm", r.sigma
        w.writerow(
            [
                r.sensor_id,
                r.kind,
                *(f"{v:.6g}" for v in r.position_mm),
                *(f"{v:.6g}" for v in r.direction),
                f"{value:.9g}",
                unit,
                "" if sigma is None else f"{sigma:.6g}",
                f"{r.gage_length_mm:.6g}" if r.kind == "strain" else "",
                "" if r.group == r.sensor_id else r.group,
            ]
        )
    path.write_text(buf.getvalue(), encoding="utf-8")


__all__ = (
    "MAX_READINGS",
    "MAX_SENSOR_FILE_BYTES",
    "SIMULATED",
    "detect_layout",
    "displacement_scale_to_mm",
    "is_simulated",
    "parse_sensor_text",
    "read_sensor_file",
    "second_difference_sigma",
    "strain_scale_to_one",
    "write_gage_table",
)
