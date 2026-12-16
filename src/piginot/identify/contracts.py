"""Shared contracts of the identification layer.

``formamech.observation-v1`` is the one envelope every identification input
uses. This release fills two of its kinds: ``sensors`` (gauge, fibre-optic and
DIC readings on a part) and ``statement`` (a load case written in words).
``examples`` (tests on specimens of one material) is reserved for the
law-from-examples feature.

``formamech.identification-report-v1`` is what every identification returns:
ranked candidates, the spread of the answer, a verdict and a receipt. A result
that is not ``IDENTIFIED`` is never written where the rest of FormaMech reads
results.

Only the standard library and the canonical JSON helper are imported here, so
the schemas can be read without NumPy.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Final, Literal

from piginot.contracts.canonical import canonical_json_bytes

OBSERVATION_SCHEMA: Final = "formamech.observation-v1"
IDENTIFICATION_REPORT_SCHEMA: Final = "formamech.identification-report-v1"

SensorKind = Literal["displacement", "strain"]
SENSOR_KINDS: Final[tuple[str, ...]] = ("displacement", "strain")


class ObservationError(ValueError):
    """An observation that cannot be read or does not describe a measurement."""


class IdentificationVerdict(StrEnum):
    """What an identification may say about its own answer."""

    IDENTIFIED = "IDENTIFIED"
    AMBIGUOUS = "AMBIGUOUS"
    REFUSED = "REFUSED"


def _unit_vector(raw: Sequence[float], what: str) -> tuple[float, float, float]:
    if len(raw) != 3:
        raise ObservationError(f"{what} must have three components")
    vals = tuple(float(v) for v in raw)
    if not all(math.isfinite(v) for v in vals):
        raise ObservationError(f"{what} must be finite")
    norm = math.sqrt(sum(v * v for v in vals))
    if norm <= 1.0e-12:
        raise ObservationError(f"{what} must not be the zero vector")
    return (vals[0] / norm, vals[1] / norm, vals[2] / norm)


@dataclass(frozen=True, slots=True)
class SensorReading:
    """One scalar measurement on the part, in canonical units.

    ``displacement`` readings are in mm along ``direction``. ``strain`` readings
    are dimensionless normal strain along ``direction`` (a reading of 250
    microstrain is stored as ``2.5e-4``), averaged over ``gauge_length_mm``
    when that is positive. ``sigma`` is the standard deviation of the
    measurement noise in the same unit, or ``None`` when the file does not
    state it. Readings that share a ``group`` (the three components of one DIC
    point) are held out together during cross-validation.
    """

    sensor_id: str
    kind: SensorKind
    position_mm: tuple[float, float, float]
    direction: tuple[float, float, float]
    value: float
    sigma: float | None = None
    gauge_length_mm: float = 0.0
    group: str = ""

    def __post_init__(self) -> None:
        if not self.sensor_id.strip():
            raise ObservationError("every reading needs a sensor id")
        if self.kind not in SENSOR_KINDS:
            raise ObservationError(
                f"sensor {self.sensor_id!r}: kind must be one of {SENSOR_KINDS}"
            )
        pos = tuple(float(v) for v in self.position_mm)
        if len(pos) != 3 or not all(math.isfinite(v) for v in pos):
            raise ObservationError(
                f"sensor {self.sensor_id!r}: position must be three finite numbers"
            )
        object.__setattr__(self, "position_mm", pos)
        object.__setattr__(
            self,
            "direction",
            _unit_vector(self.direction, f"sensor {self.sensor_id!r} direction"),
        )
        if not math.isfinite(float(self.value)):
            raise ObservationError(f"sensor {self.sensor_id!r}: value must be finite")
        object.__setattr__(self, "value", float(self.value))
        if self.sigma is not None:
            sig = float(self.sigma)
            if not math.isfinite(sig) or sig <= 0.0:
                raise ObservationError(
                    f"sensor {self.sensor_id!r}: sigma must be positive and finite"
                )
            object.__setattr__(self, "sigma", sig)
        gl = float(self.gauge_length_mm)
        if not math.isfinite(gl) or gl < 0.0:
            raise ObservationError(
                f"sensor {self.sensor_id!r}: gauge length must be zero or positive"
            )
        if self.kind == "displacement" and gl > 0.0:
            raise ObservationError(
                f"sensor {self.sensor_id!r}: a displacement reading has no gauge length"
            )
        object.__setattr__(self, "gauge_length_mm", gl)
        if not self.group:
            object.__setattr__(self, "group", self.sensor_id)

    def document(self) -> dict[str, Any]:
        return {
            "sensor_id": self.sensor_id,
            "kind": self.kind,
            "position_mm": list(self.position_mm),
            "direction": list(self.direction),
            "value": self.value,
            "sigma": self.sigma,
            "gauge_length_mm": self.gauge_length_mm,
            "group": self.group,
        }

    @classmethod
    def from_document(cls, doc: Mapping[str, Any]) -> SensorReading:
        try:
            kind = str(doc["kind"])
            sigma = doc.get("sigma")
            return cls(
                sensor_id=str(doc["sensor_id"]),
                kind=kind,  # type: ignore[arg-type]
                position_mm=tuple(float(v) for v in doc["position_mm"]),  # type: ignore[arg-type]
                direction=tuple(float(v) for v in doc["direction"]),  # type: ignore[arg-type]
                value=float(doc["value"]),
                sigma=None if sigma is None else float(sigma),
                gauge_length_mm=float(doc.get("gauge_length_mm", 0.0)),
                group=str(doc.get("group", "")),
            )
        except (KeyError, TypeError, ValueError) as exc:
            if isinstance(exc, ObservationError):
                raise
            raise ObservationError(f"malformed sensor reading: {exc}") from exc


@dataclass(frozen=True, slots=True)
class SensorObservation:
    """Readings taken on one part under one load state."""

    readings: tuple[SensorReading, ...]
    source: Mapping[str, Any] = field(default_factory=dict)
    noise_estimate: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.readings:
            raise ObservationError("the observation has no readings")
        ids = [r.sensor_id for r in self.readings]
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        if dupes:
            raise ObservationError(f"duplicate sensor id(s): {', '.join(dupes[:5])}")
        object.__setattr__(self, "source", dict(self.source))
        object.__setattr__(self, "noise_estimate", dict(self.noise_estimate))

    @property
    def count(self) -> int:
        return len(self.readings)

    def kinds(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for r in self.readings:
            out[r.kind] = out.get(r.kind, 0) + 1
        return out

    def document(self) -> dict[str, Any]:
        return {
            "schema": OBSERVATION_SCHEMA,
            "kind": "sensors",
            "source": dict(self.source),
            "noise_estimate": dict(self.noise_estimate),
            "readings": [r.document() for r in self.readings],
        }

    @property
    def observation_sha256(self) -> str:
        return hashlib.sha256(canonical_json_bytes(self.document())).hexdigest()

    @classmethod
    def from_document(cls, doc: Mapping[str, Any]) -> SensorObservation:
        if doc.get("schema") != OBSERVATION_SCHEMA:
            raise ObservationError(
                f"expected schema {OBSERVATION_SCHEMA!r}, got {doc.get('schema')!r}"
            )
        if doc.get("kind") != "sensors":
            raise ObservationError(
                f"expected an observation of kind 'sensors', got {doc.get('kind')!r}"
            )
        raw = doc.get("readings")
        if not isinstance(raw, list):
            raise ObservationError("readings must be a list")
        return cls(
            readings=tuple(SensorReading.from_document(r) for r in raw),
            source=dict(doc.get("source") or {}),
            noise_estimate=dict(doc.get("noise_estimate") or {}),
        )


@dataclass(frozen=True, slots=True)
class StatementObservation:
    """A problem written in words, kept verbatim so every number can point back to it."""

    text: str

    def __post_init__(self) -> None:
        if not self.text.strip():
            raise ObservationError("the statement is empty")
        if len(self.text) > 20_000:
            raise ObservationError("the statement is longer than 20,000 characters")

    def document(self) -> dict[str, Any]:
        return {"schema": OBSERVATION_SCHEMA, "kind": "statement", "text": self.text}

    @property
    def observation_sha256(self) -> str:
        return hashlib.sha256(canonical_json_bytes(self.document())).hexdigest()


def identification_receipt(report: Mapping[str, Any]) -> str:
    """SHA-256 of a report's canonical JSON, without its own receipt field."""
    body = {k: v for k, v in report.items() if k != "receipt_sha256"}
    return hashlib.sha256(canonical_json_bytes(body)).hexdigest()


__all__ = (
    "IDENTIFICATION_REPORT_SCHEMA",
    "OBSERVATION_SCHEMA",
    "SENSOR_KINDS",
    "IdentificationVerdict",
    "ObservationError",
    "SensorKind",
    "SensorObservation",
    "SensorReading",
    "StatementObservation",
    "identification_receipt",
)
