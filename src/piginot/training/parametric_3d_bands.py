"""Calibrated error bands for a parametric 3D surrogate bundle.

A fast answer from :func:`~piginot.training.parametric_3d_engine.predict_parametric_3d`
says nothing about how far it may be from FEM. This module calibrates that on
designs the bundle never saw: each is predicted and solved with exact FEM, and the
errors give split-conformal bands (finite-sample, distribution-free):

* **Quantity bands.** Two-sided intervals for the peak von Mises stress (nodal and
  Gauss-point), the largest displacement and the compliance, plus a one-sided
  conservative peak, from :class:`~piginot.bounds.conformal_3d.Conformal3DCalibrator`.
* **Whole-field bands.** One half-width for the whole von Mises field and one for
  the whole displacement-magnitude field, so every node of the part is covered at
  once, not only the peak. The score of a design is the largest nodal error over
  the part divided by the predicted peak, so the band is a fraction of the peak
  and carries over to designs of a different size
  (:func:`~piginot.bounds.cad_calibration.calibrate_functional_band`).

The bands are stored beside the bundle in ``error_bands.json``, bound to the
bundle by content hash, with the SHA-256 of their own body. A file that fails a
check is ignored: a prediction then carries no band rather than a wrong one.

Scope: the coverage is the nominal ``1 - alpha`` on average over the designs the
surrogate answers, drawn like the calibration designs (uniformly inside the
parameter envelope), against the reference solver named in the file. It is numerical agreement with the
discrete FEM model, not experimental validation.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from piginot.bounds.cad_calibration import calibrate_functional_band
from piginot.bounds.conformal import NoFiniteBound
from piginot.bounds.conformal_3d import (
    Conformal3DCalibrationRecord,
    Conformal3DCalibrator,
    Conformal3DDevSample,
)
from piginot.cad.parametric_3d import (
    ParametricInstance3D,
    sample_parametric_cad_3d_doe,
)
from piginot.contracts import canonical_json_bytes
from piginot.fem.backend_3d import Solver3D
from piginot.training.parametric_3d_engine import (
    Parametric3DBundle,
    Parametric3DPredictionReport,
    predict_parametric_3d,
)

FloatArray = NDArray[np.float64]

ERROR_BANDS_SCHEMA: Final = "formamech.parametric-3d-error-bands-v1"
ERROR_BANDS_NAME: Final = "error_bands.json"
ERROR_BANDS_SCOPE: Final = (
    "Split-conformal bands from exact FEM solves of designs drawn uniformly inside "
    "the parameter envelope that the surrogate answers: the stated coverage holds "
    "on average over such designs, against the named reference solver. Numerical agreement with the "
    "discrete FEM model, not experimental validation."
)
DEFAULT_BAND_COUNT: Final = 19
DEFAULT_BAND_ALPHA: Final = 0.10
DEFAULT_BAND_SEED: Final = 211
_REDRAW_SEED_STEP: Final = 7919

QOI_UNITS: Final[Mapping[str, str]] = {
    "max_displacement_mm": "mm",
    "peak_von_mises_mpa": "MPa",
    "quadrature_peak_von_mises_mpa": "MPa",
    "compliance_n_mm": "N*mm",
}
FIELD_UNITS: Final[Mapping[str, str]] = {
    "von_mises_mpa": "MPa",
    "displacement_mm": "mm",
}


class BandCalibrationError(RuntimeError):
    """A calibration design could not be predicted or solved."""


@dataclass(frozen=True, slots=True)
class FieldBand:
    """Whole-field band: every node within ``fraction_of_peak`` times the predicted peak."""

    field_name: str
    unit: str
    alpha: float
    sample_count: int
    rank_k: int
    fraction_of_peak: float

    def document(self) -> dict[str, Any]:
        return {
            "field_name": self.field_name,
            "unit": self.unit,
            "alpha": self.alpha,
            "nominal_coverage": 1.0 - self.alpha,
            "sample_count": self.sample_count,
            "rank_k": self.rank_k,
            "fraction_of_peak": self.fraction_of_peak,
        }


@dataclass(frozen=True, slots=True)
class BandCalibration:
    """Quantity and whole-field bands of one bundle, with how they were made."""

    bundle_hash: str
    alpha: float
    seed_offset: int
    design_ids: tuple[str, ...]
    refused_ids: tuple[str, ...]
    reference_solver: Mapping[str, Any]
    qoi_record: Conformal3DCalibrationRecord
    field_bands: Mapping[str, FieldBand]
    worst_field_errors: Mapping[str, float]

    def body(self) -> dict[str, Any]:
        return {
            "schema": ERROR_BANDS_SCHEMA,
            "bundle_hash": self.bundle_hash,
            "alpha": self.alpha,
            "nominal_coverage": 1.0 - self.alpha,
            "seed_offset": self.seed_offset,
            "design_count": len(self.design_ids),
            "design_ids": list(self.design_ids),
            "refused_design_count": len(self.refused_ids),
            "refused_design_ids": list(self.refused_ids),
            "reference_solver": dict(self.reference_solver),
            "qoi_record": self.qoi_record.document(),
            "field_bands": {
                k: v.document() for k, v in sorted(self.field_bands.items())
            },
            "worst_field_errors": {
                k: float(v) for k, v in sorted(self.worst_field_errors.items())
            },
            "scope": ERROR_BANDS_SCOPE,
        }

    def document(self) -> dict[str, Any]:
        doc = self.body()
        doc["bands_sha256"] = _sha256(doc)
        return doc


def _sha256(doc: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json_bytes(dict(doc))).hexdigest()


def _qois(rep: Parametric3DPredictionReport) -> dict[str, float]:
    out: dict[str, float] = {}
    for name in QOI_UNITS:
        val = getattr(rep, name)
        if val is not None:
            out[name] = float(val)
    return out


def _fields(rep: Parametric3DPredictionReport) -> dict[str, FloatArray]:
    out: dict[str, FloatArray] = {}
    if rep.nodal_von_mises_mpa is not None:
        out["von_mises_mpa"] = np.asarray(rep.nodal_von_mises_mpa, dtype=np.float64)
    if rep.nodal_displacement is not None:
        u = np.asarray(rep.nodal_displacement, dtype=np.float64)
        out["displacement_mm"] = np.linalg.norm(u.reshape(-1, 3), axis=1)
    return out


def calibrate_parametric_3d_bands(
    bundle: Parametric3DBundle,
    *,
    count: int = DEFAULT_BAND_COUNT,
    alpha: float = DEFAULT_BAND_ALPHA,
    seed_offset: int = DEFAULT_BAND_SEED,
    backend: Solver3D | None = None,
) -> BandCalibration:
    """Predict and FEM-solve ``count`` fresh designs and fit the bands.

    Designs the surrogate refuses are skipped and replaced (it never serves them),
    and recorded. Raises :class:`BandCalibrationError` when an FEM solve fails (a
    band fitted on the solves that happened to work would be optimistic) or too
    many designs are refused, and
    :class:`~piginot.bounds.conformal.NoFiniteBound` when ``count`` is too small for
    ``alpha``.
    """
    if type(count) is not int or count < 1:
        raise ValueError("count must be a positive integer")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie strictly in (0, 1)")
    from piginot.reference_solvers import in_house_reference_document

    reference = (
        dict(getattr(backend, "info", None) or {})
        if backend is not None
        else in_house_reference_document()
    )
    if not reference:
        reference = {"id": str(getattr(backend, "backend_name", "custom"))}

    # Designs the surrogate refuses are never served, so the bands describe the
    # answers it gives: refused designs are skipped and replaced from a second
    # draw, and only accepted ones are solved with FEM.
    def _draws() -> Iterator[tuple[str, ParametricInstance3D]]:
        for seed in (seed_offset, seed_offset + _REDRAW_SEED_STEP):
            for inst in sample_parametric_cad_3d_doe(
                bundle.spec, count=count, seed_offset=seed
            ).instances:
                yield f"seed{seed}:{inst.instance_id}", inst

    samples: list[Conformal3DDevSample] = []
    residuals: dict[str, list[FloatArray]] = {k: [] for k in FIELD_UNITS}
    scales: dict[str, list[FloatArray]] = {k: [] for k in FIELD_UNITS}
    worst: dict[str, float] = {k: 0.0 for k in FIELD_UNITS}
    used: list[str] = []
    refused: list[str] = []
    for case_id, inst in _draws():
        if len(used) == count:
            break
        fast = predict_parametric_3d(
            bundle, inst.parameters, mode="fast", instance=inst, emit_receipt=False
        )
        if not fast.accepted:
            refused.append(case_id)
            continue
        exact = predict_parametric_3d(
            bundle,
            inst.parameters,
            mode="exact",
            backend=backend,
            instance=inst,
            emit_receipt=False,
        )
        if not exact.accepted:
            raise BandCalibrationError(
                f"calibration design {case_id}: FEM solve failed: {exact.reason}"
            )
        used.append(case_id)
        samples.append(
            Conformal3DDevSample(
                case_id=case_id,
                predicted_qois=_qois(fast),
                true_qois=_qois(exact),
            )
        )
        f_pred, f_true = _fields(fast), _fields(exact)
        for name in FIELD_UNITS:
            if name not in f_pred or name not in f_true:
                raise BandCalibrationError(
                    f"calibration design {case_id} has no {name} field"
                )
            pred, true = f_pred[name], f_true[name]
            if pred.shape != true.shape:
                raise BandCalibrationError(
                    f"calibration design {case_id}: {name} fields differ in size"
                )
            peak = max(float(np.max(np.abs(pred))), 1.0e-12)
            residuals[name].append(true - pred)
            scales[name].append(np.full(pred.shape, peak))
            worst[name] = max(worst[name], float(np.max(np.abs(true - pred))) / peak)
    if len(used) < count:
        raise BandCalibrationError(
            f"the surrogate refused {len(refused)} of {len(used) + len(refused)} "
            f"designs drawn, leaving {len(used)} of the {count} needed; train on more "
            "designs or widen its envelope check first"
        )
    record = Conformal3DCalibrator.fit(
        bundle.bundle_hash, samples, qoi_units=QOI_UNITS, alpha=alpha
    )
    bands: dict[str, FieldBand] = {}
    for name, unit in FIELD_UNITS.items():
        cal = calibrate_functional_band(
            field_name=name,
            unit=unit,
            residuals=[r.tolist() for r in residuals[name]],
            alpha=alpha,
            scales=[s.tolist() for s in scales[name]],
        )
        bands[name] = FieldBand(
            field_name=name,
            unit=unit,
            alpha=cal.alpha,
            sample_count=cal.sample_count,
            rank_k=cal.rank_k,
            fraction_of_peak=cal.supremum_quantile,
        )
    return BandCalibration(
        bundle_hash=bundle.bundle_hash,
        alpha=float(alpha),
        seed_offset=int(seed_offset),
        design_ids=tuple(used),
        refused_ids=tuple(refused),
        reference_solver=reference,
        qoi_record=record,
        field_bands=bands,
        worst_field_errors=worst,
    )


def write_error_bands(bundle_dir: Path | str, document: Mapping[str, Any]) -> Path:
    """Store a band calibration beside the bundle it names."""
    out = Path(bundle_dir) / ERROR_BANDS_NAME
    out.write_bytes(canonical_json_bytes(dict(document)) + b"\n")
    return out


def read_error_bands(
    bundle_dir: Path | str, *, bundle_hash: str
) -> tuple[dict[str, Any] | None, str | None]:
    """The band calibration for this bundle, or ``(None, why)`` when none applies."""
    path = Path(bundle_dir) / ERROR_BANDS_NAME
    if not path.is_file():
        return None, "no error bands calibrated"
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return None, f"error bands unreadable: {exc}"
    if not isinstance(doc, dict) or doc.get("schema") != ERROR_BANDS_SCHEMA:
        return None, "error bands have an unexpected schema"
    if doc.get("bundle_hash") != bundle_hash:
        return None, "error bands belong to a different bundle"
    claimed = doc.get("bands_sha256")
    body = {k: v for k, v in doc.items() if k != "bands_sha256"}
    if not isinstance(claimed, str) or claimed != _sha256(body):
        return None, "error bands fail their own hash check (edited or corrupted)"
    return doc, None


def qoi_record_from(doc: Mapping[str, Any]) -> Conformal3DCalibrationRecord:
    """The quantity-band record of a stored calibration."""
    return Conformal3DCalibrationRecord.from_document(doc["qoi_record"])


def field_bands_for(
    doc: Mapping[str, Any], rep: Parametric3DPredictionReport
) -> dict[str, Any] | None:
    """Whole-field half-widths for one surrogate answer, in the field's units.

    ``None`` when the answer is not the surrogate's own (refused, or solved with FEM),
    since the band describes the surrogate's error.
    """
    if not rep.accepted or rep.escalated or rep.mode == "exact":
        return None
    fields = _fields(rep)
    out: dict[str, Any] = {}
    for name, band in dict(doc.get("field_bands", {})).items():
        if name not in fields:
            continue
        peak = float(np.max(np.abs(fields[name])))
        frac = float(band["fraction_of_peak"])
        out[name] = {
            "unit": band["unit"],
            "predicted_peak": peak,
            "half_width": frac * peak,
            "fraction_of_peak": frac,
            "nominal_coverage": float(band["nominal_coverage"]),
            "sample_count": int(band["sample_count"]),
        }
    return out or None


def bands_for_answer(
    doc: Mapping[str, Any] | None, why: str | None, rep: Parametric3DPredictionReport
) -> dict[str, Any]:
    """The ``error_bands`` block of a prediction: what is calibrated, or why none is.

    ``doc`` and ``why`` are what :func:`read_error_bands` returned for the bundle.
    The bands describe the surrogate's own answer, so a refused answer or one that
    was solved with FEM carries none.
    """
    if doc is None:
        return {"available": False, "reason": why or "no error bands calibrated"}
    if not rep.accepted:
        return {"available": False, "reason": "the design was refused"}
    if rep.mode == "exact" or rep.escalated:
        return {
            "available": False,
            "reason": "the answer is an exact FEM solve, so the surrogate bands do not apply",
        }
    quantities: dict[str, Any] = {}
    if rep.conformal_uq is not None:
        for name, b in rep.conformal_uq.document().get("bounds", {}).items():
            quantities[name] = {
                "unit": b.get("unit"),
                "predicted": b.get("predicted_value"),
                "lower": b.get("lower_conformal_bound"),
                "upper": b.get("upper_conformal_bound"),
                "conservative_upper": b.get("conservative_shifted_value"),
            }
    return {
        "available": True,
        "nominal_coverage": float(doc["nominal_coverage"]),
        "design_count": int(doc["design_count"]),
        "bands_sha256": doc["bands_sha256"],
        "reference_solver": doc.get("reference_solver"),
        "quantities": quantities,
        "fields": field_bands_for(doc, rep) or {},
        "scope": ERROR_BANDS_SCOPE,
    }


__all__ = [
    "bands_for_answer",
    "DEFAULT_BAND_ALPHA",
    "DEFAULT_BAND_COUNT",
    "DEFAULT_BAND_SEED",
    "ERROR_BANDS_NAME",
    "ERROR_BANDS_SCHEMA",
    "ERROR_BANDS_SCOPE",
    "BandCalibration",
    "BandCalibrationError",
    "FieldBand",
    "NoFiniteBound",
    "calibrate_parametric_3d_bands",
    "field_bands_for",
    "qoi_record_from",
    "read_error_bands",
    "write_error_bands",
]
