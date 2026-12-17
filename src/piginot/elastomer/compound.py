"""A rubber compound inferred from a calibrated bushing twin, for designing other bushings.

A component twin (:mod:`piginot.elastomer.twin`) describes one bushing: force against displacement
of its inner sleeve. To design a *different* bushing from the same rubber, the twin has to be turned
into a material: a complex shear modulus ``G*(f, gamma)`` over frequency ``f`` and shear-strain
amplitude ``gamma``. This module does that on the geometry the twin was calibrated with (the
*reference* bushing):

* **Frequency.** ``G*(f) = K_twin(f) / phi`` with ``phi`` the static radial shape factor of the
  reference bushing, then corrected once against 3D complex-modulus FEM of the reference bushing,
  because only the shear part relaxes and a bushing's rate is not exactly ``G* x phi`` (the same
  fixed-point step as the flagship's material card). The correction ``c(f) = G*(f) / K_twin(f)`` is
  kept, interpolated in log frequency.
* **Amplitude.** Filled rubber softens and damps more with strain (the Payne effect), and a
  bushing's twin records that over displacement. The compound maps it to strain through the
  nominal radial shear strain ``gamma = a / (r_o - r_i)``: on a bushing with another wall, the
  same strain is reached at another displacement. So ``G*(f, gamma) = c(f) K_twin(gamma t_ref, f)``.
* **Bulk.** Elastic, from a reference Poisson ratio at the band's geometric-mean frequency, as in
  the flagship's card (0.495 keeps quadratic elements free of locking; real rubber is stiffer in
  bulk).

What this rests on, and says in every document: the Paderborn data give no bushing dimensions, so
the reference geometry is *assumed* for the bundled compounds; the strain mapping is nominal; and
outside the twin's calibrated amplitude and frequency range the compound falls back to the
twin's physics part and flags it.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Final

import numpy as np

from piginot.elastomer.twin import BushingTwin, fit_bushing_twin
from piginot.geometry.bushing import BushingGeometry

COMPOUND_SCHEMA: Final = "formamech.bushing-compound-v1"
BUNDLED_COMPOUNDS: Final = ("bush1", "bush2", "bush3", "bush4")
REFERENCE_AMPLITUDE_MM: Final = 0.10
# The flagship's 3D mesh: three elements through the wall, 24 around, 6 along.
REFERENCE_RESOLUTION: Final = (3, 24, 6)
_N_CORRECTION_FREQS: Final = 5
_MAX_UPDATES: Final = 4


@dataclass(frozen=True, slots=True)
class Compound:
    """A complex shear modulus over frequency and strain, inferred from one bushing twin."""

    name: str
    twin: BushingTwin
    reference_geometry: BushingGeometry
    reference_case: str
    reference_amplitude_mm: float
    poisson_ratio: float
    bulk_modulus_mpa: float
    correction_freqs_hz: tuple[float, ...]
    correction_log: tuple[complex, ...]
    inference_residual_stiffness_rel: float
    inference_residual_loss_factor_rel: float
    source: Mapping[str, Any] = field(default_factory=dict)
    cache_key: str = ""
    from_cache: bool = field(default=False, compare=False)

    @property
    def reference_wall_mm(self) -> float:
        return self.reference_geometry.wall_thickness_mm

    @property
    def frequency_band_hz(self) -> tuple[float, float]:
        return self.twin.calibrated.frequency_hz

    @property
    def strain_band(self) -> tuple[float, float]:
        """Nominal shear-strain amplitudes the twin was calibrated over (dimensionless)."""
        a0, a1 = self.twin.calibrated.amplitude_mm
        return a0 / self.reference_wall_mm, a1 / self.reference_wall_mm

    def _correction(self, frequency_hz: float) -> complex:
        lf = math.log(frequency_hz)
        xs = np.log(np.asarray(self.correction_freqs_hz))
        re = float(np.interp(lf, xs, [c.real for c in self.correction_log]))
        im = float(np.interp(lf, xs, [c.imag for c in self.correction_log]))
        return complex(np.exp(complex(re, im)))

    def in_range(self, frequency_hz: float, shear_strain: float) -> bool:
        return self.twin.check_range(
            shear_strain * self.reference_wall_mm, frequency_hz
        )

    def shear_modulus(self, frequency_hz: float, shear_strain: float) -> complex:
        """``G*`` in MPa. Outside the calibrated range, the twin's physics part only."""
        if not (frequency_hz > 0.0 and shear_strain > 0.0):
            raise ValueError("frequency and shear strain must be positive")
        a_ref = shear_strain * self.reference_wall_mm
        inside = self.twin.check_range(a_ref, frequency_hz)
        k = self.twin.complex_stiffness(a_ref, frequency_hz, physics_only=not inside)
        return self._correction(frequency_hz) * k

    def document(self) -> dict[str, Any]:
        f0, f1 = self.frequency_band_hz
        s0, s1 = self.strain_band
        f_mid = math.sqrt(f0 * f1)
        g_mid = self.shear_modulus(
            f_mid, REFERENCE_AMPLITUDE_MM / self.reference_wall_mm
        )
        return {
            "schema": COMPOUND_SCHEMA,
            "name": self.name,
            "source": dict(self.source),
            "reference_geometry": self.reference_geometry.document(),
            "reference_geometry_assumed": bool(
                self.source.get("geometry_assumed", True)
            ),
            "reference_case": self.reference_case,
            "reference_amplitude_mm": self.reference_amplitude_mm,
            "frequency_band_hz": [f0, f1],
            "shear_strain_band": [s0, s1],
            "poisson_ratio": self.poisson_ratio,
            "bulk_modulus_mpa": self.bulk_modulus_mpa,
            "storage_modulus_mpa_at_mid_band": g_mid.real,
            "loss_factor_at_mid_band": g_mid.imag / g_mid.real,
            "mid_band_hz": f_mid,
            "inference_residual_stiffness_rel": self.inference_residual_stiffness_rel,
            "inference_residual_loss_factor_rel": self.inference_residual_loss_factor_rel,
            "strain_mapping": "nominal radial shear strain a / (r_o - r_i)",
        }


def _cache_key(
    twin: BushingTwin,
    reference_geometry: BushingGeometry,
    reference_case: str,
    poisson_ratio: float,
    reference_amplitude_mm: float,
    resolution: tuple[int, int, int],
) -> str:
    doc = {
        "schema": COMPOUND_SCHEMA,
        "twin": twin.document(),
        "geometry": reference_geometry.document(),
        "case": reference_case,
        "poisson_ratio": poisson_ratio,
        "amplitude": reference_amplitude_mm,
        "resolution": list(resolution),
        "n_freqs": _N_CORRECTION_FREQS,
    }
    return hashlib.sha256(
        json.dumps(doc, sort_keys=True, default=float).encode("utf-8")
    ).hexdigest()


def compound_record(compound: Compound) -> dict[str, Any]:
    """Everything needed to rebuild the compound without FEM, plus its summary document."""
    return {
        **compound.document(),
        "twin": compound.twin.document(),
        "correction_freqs_hz": list(compound.correction_freqs_hz),
        "correction_log": [[c.real, c.imag] for c in compound.correction_log],
        "cache_key": compound.cache_key,
    }


def compound_from_record(doc: Mapping[str, Any]) -> Compound:
    if doc.get("schema") != COMPOUND_SCHEMA:
        raise ValueError("that file is not a bushing compound")
    return Compound(
        name=str(doc["name"]),
        twin=BushingTwin.from_document(dict(doc["twin"])),
        reference_geometry=BushingGeometry.from_mapping(doc["reference_geometry"]),
        reference_case=str(doc["reference_case"]),
        reference_amplitude_mm=float(doc["reference_amplitude_mm"]),
        poisson_ratio=float(doc["poisson_ratio"]),
        bulk_modulus_mpa=float(doc["bulk_modulus_mpa"]),
        correction_freqs_hz=tuple(float(v) for v in doc["correction_freqs_hz"]),
        correction_log=tuple(
            complex(float(a), float(b)) for a, b in doc["correction_log"]
        ),
        inference_residual_stiffness_rel=float(doc["inference_residual_stiffness_rel"]),
        inference_residual_loss_factor_rel=float(
            doc["inference_residual_loss_factor_rel"]
        ),
        source=dict(doc.get("source") or {}),
        cache_key=str(doc.get("cache_key", "")),
    )


def compound_from_twin(
    twin: BushingTwin,
    *,
    name: str,
    reference_geometry: BushingGeometry,
    reference_case: str = "radial_x",
    poisson_ratio: float = 0.495,
    reference_amplitude_mm: float = REFERENCE_AMPLITUDE_MM,
    resolution: tuple[int, int, int] = REFERENCE_RESOLUTION,
    source: Mapping[str, Any] | None = None,
    cache_dir: Path | None = None,
) -> Compound:
    """Infer the compound of a twin on its reference bushing.

    A few complex FEM solves per frequency: the shear modulus is updated until the FEM rate of the
    reference bushing reproduces the twin (a secant step in log space; it converges in two or
    three updates to well under 0.1 %). With ``cache_dir``, the result is kept there as
    ``<name>.json`` and reused while the twin, the geometry and the settings are unchanged.
    """
    from piginot.fem.bushing_stiffness_3d import (
        ComplexRateSolver,
        assemble_bushing_operators,
        bulk_from_poisson,
        bushing_stiffness_3d,
    )
    from piginot.geometry.bushing import make_bushing_mesh

    if reference_case not in ("radial_x", "radial_y"):
        raise ValueError("the reference case is radial_x or radial_y")
    key = _cache_key(
        twin,
        reference_geometry,
        reference_case,
        poisson_ratio,
        reference_amplitude_mm,
        resolution,
    )
    cache_file = None if cache_dir is None else Path(cache_dir) / f"{name}.json"
    if cache_file is not None and cache_file.is_file():
        try:
            cached = compound_from_record(
                json.loads(cache_file.read_text(encoding="utf-8"))
            )
        except (ValueError, KeyError, TypeError):
            cached = None  # an unreadable cache entry is rebuilt, never trusted
        if cached is not None and cached.cache_key == key:
            return replace(cached, from_cache=True)
    nr, nt, nz = resolution
    mesh = make_bushing_mesh(
        reference_geometry, n_radial=nr, n_circumferential=nt, n_axial=nz
    )
    ops = assemble_bushing_operators(mesh)
    phi = bushing_stiffness_3d(
        mesh,
        shear_modulus_mpa=1.0,
        poisson_ratio=poisson_ratio,
        cases=(reference_case,),
        operators=ops,
    ).shape_factors()[reference_case]
    solver = ComplexRateSolver(ops, poisson_ratio=poisson_ratio)
    a0, a1 = twin.calibrated.amplitude_mm
    a_ref = min(max(reference_amplitude_mm, a0), a1)
    f0, f1 = twin.calibrated.frequency_hz
    freqs = [float(v) for v in np.geomspace(f0, f1, _N_CORRECTION_FREQS)]
    k_twin = np.asarray([twin.complex_stiffness(a_ref, f) for f in freqs])
    g_mid = abs(twin.complex_stiffness(a_ref, math.sqrt(f0 * f1))) / phi
    bulk = bulk_from_poisson(g_mid, poisson_ratio)

    def fem(gs: Any) -> Any:
        return np.asarray([solver.rate(complex(g), bulk, reference_case) for g in gs])

    log_kt = np.log(k_twin)
    log_g = np.log(k_twin / phi)
    log_k = np.log(fem(np.exp(log_g)))
    # First update assumes K proportional to G; later ones use the secant slope per frequency.
    slope = np.ones_like(log_g)
    for _ in range(_MAX_UPDATES):
        step = (log_kt - log_k) / slope
        new_g = log_g + step
        new_k = np.log(fem(np.exp(new_g)))
        dk = new_k - log_k
        ok = np.abs(step) > 1.0e-14
        slope = np.where(ok, dk / np.where(ok, step, 1.0), slope)
        log_g, log_k = new_g, new_k
        if float(np.max(np.abs(log_kt - log_k))) < 1.0e-4:
            break
    g1 = np.exp(log_g)
    k1 = np.exp(log_k)
    res_k = float(np.max(np.abs(np.abs(k1) / np.abs(k_twin) - 1.0)))
    res_l = float(
        np.max(np.abs((k1.imag / k1.real) / (k_twin.imag / k_twin.real) - 1.0))
    )
    corr = tuple(complex(np.log(g / kt)) for g, kt in zip(g1, k_twin, strict=True))
    compound = Compound(
        name=name,
        twin=twin,
        reference_geometry=reference_geometry,
        reference_case=reference_case,
        reference_amplitude_mm=a_ref,
        poisson_ratio=poisson_ratio,
        bulk_modulus_mpa=bulk,
        correction_freqs_hz=tuple(freqs),
        correction_log=corr,
        inference_residual_stiffness_rel=res_k,
        inference_residual_loss_factor_rel=res_l,
        source=dict(source or {}),
        cache_key=key,
    )
    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(
            json.dumps(compound_record(compound), indent=2), encoding="utf-8"
        )
    return compound


def bundled_twin(
    bushing: str, specimen: str | None = None
) -> tuple[BushingTwin, dict[str, Any]]:
    """Twin of one Paderborn bushing, fitted on every run of one specimen and direction."""
    from piginot.datasets import paderborn_bushings as pb
    from piginot.elastomer.component_model import ComplexStiffnessSample

    if bushing not in BUNDLED_COMPOUNDS:
        raise ValueError(
            f"bundled compounds are {list(BUNDLED_COMPOUNDS)}, not {bushing!r}"
        )
    doc = pb.load_bundled_characteristics()
    specs = pb.specimens(doc, bushing)
    spec = specimen or specs[0]
    if spec not in specs:
        raise ValueError(f"{bushing} has specimens {specs}, not {spec!r}")
    points = pb.characteristic_points(doc, bushing, [spec])
    direction = sorted({p.direction for p in points})[0]
    points = [p for p in points if p.direction == direction]
    twin = fit_bushing_twin(
        [
            ComplexStiffnessSample(
                p.displacement_amplitude_mm,
                p.frequency_hz,
                p.complex_stiffness_n_per_mm,
            )
            for p in points
        ]
    )
    return twin, {
        "source": "Paderborn rubber-metal bushing dataset",
        "doi": pb.DATASET_DOI,
        "licence": pb.LICENSE,
        "attribution": pb.ATTRIBUTION,
        "bushing": bushing,
        "specimen": spec,
        "direction": direction,
        "n_runs": len(points),
        "fitted_on": "every run of the specimen (its held-out accuracy is what validate.calibrate_bushing_twin reports)",
        "geometry_assumed": True,
    }


@lru_cache(maxsize=16)
def bundled_compound(
    bushing: str,
    poisson_ratio: float = 0.495,
    specimen: str | None = None,
    cache_dir: Path | None = None,
) -> Compound:
    """The rubber of a bundled Paderborn bushing, on the assumed default geometry (cached)."""
    twin, source = bundled_twin(bushing, specimen)
    return compound_from_twin(
        twin,
        name=bushing,
        reference_geometry=BushingGeometry(),
        poisson_ratio=poisson_ratio,
        source=source,
        cache_dir=cache_dir,
    )


def compound_from_flagship(
    flagship: Mapping[str, Any],
    *,
    poisson_ratio: float = 0.495,
    name: str = "project",
    cache_dir: Path | None = None,
) -> Compound:
    """The rubber of the project's calibrated twin, on the bushing it was calibrated with."""
    twin = BushingTwin.from_document(dict(flagship["twin"]))
    geo = flagship.get("geometry") or {}
    params = geo.get("parameters")
    geometry = BushingGeometry.from_mapping(params) if params else BushingGeometry()
    data = flagship.get("data") or {}
    direction = str(data.get("direction", "x"))
    case = "radial_y" if direction == "y" else "radial_x"
    source = {
        "source": str(data.get("source", "project calibration")),
        "bushing": data.get("bushing"),
        "specimen": (data.get("specimens") or [None])[0],
        "direction": direction,
        "fitted_on": "the calibration runs of validate.calibrate_bushing_twin",
        "geometry_assumed": data.get("source") != "your tests" or not params,
    }
    return compound_from_twin(
        twin,
        name=name,
        reference_geometry=geometry,
        reference_case=case,
        poisson_ratio=poisson_ratio,
        source=source,
        cache_dir=cache_dir,
    )


__all__ = (
    "BUNDLED_COMPOUNDS",
    "COMPOUND_SCHEMA",
    "Compound",
    "bundled_compound",
    "bundled_twin",
    "compound_from_flagship",
    "compound_from_record",
    "compound_from_twin",
    "compound_record",
)
