"""Identify what governs a part from the data a user already has.

The identification layer sits in front of the exact FEM: it reads observations
(sensor readings now; specimen tests and written statements share the same
contract), ranks candidate explanations, and hands only an accepted answer to
the rest of FormaMech. Every result carries its spread and a verdict
(``IDENTIFIED``, ``AMBIGUOUS`` or ``REFUSED``).

Importing this package stays light: the numerical modules import NumPy, SciPy
and the FEM kernels only when they are used.
"""

from __future__ import annotations

from piginot.identify.contracts import (
    IDENTIFICATION_REPORT_SCHEMA,
    OBSERVATION_SCHEMA,
    IdentificationVerdict,
    ObservationError,
    SensorObservation,
    SensorReading,
    identification_receipt,
)

__all__ = (
    "IDENTIFICATION_REPORT_SCHEMA",
    "OBSERVATION_SCHEMA",
    "IdentificationVerdict",
    "ObservationError",
    "SensorObservation",
    "SensorReading",
    "identification_receipt",
)
