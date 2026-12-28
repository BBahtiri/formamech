"""Elastomer bushing flagship: calibrate a twin on component tests, predict held-out tests.

One function, :func:`run_bushing_flagship`, ties the pieces together so that the Workbench, the
CLI harness and the MCP server all run the same flow:

1. **Data.** First-harmonic dynamic stiffness and loss angle per test run (the Paderborn
   bushing table that ships with FormaMech, or your own CSV in the same layout).
2. **Split.** A pre-registered split into calibration and held-out runs: interleaved amplitudes
   (the default: calibrate on 0.04, 0.06, 0.10, 0.14 and 0.30 mm, predict 0.08, 0.12 and
   0.20 mm), interleaved frequencies (every third frequency held out: 56 of 168 runs per
   specimen, the proportion of the dataset authors' own study), or specimen to specimen.
3. **Twin.** The generalised Berg model (spring, Maxwell arms, slip elements) plus an optional
   bounded smooth correction (:mod:`piginot.elastomer.twin`), fitted on the calibration runs only.
4. **Held-out check.** Errors of dynamic stiffness and loss factor on the held-out runs, for the
   physics core alone and for the hybrid, against the targets (5 % and 10 % by default). Plain
   linear interpolation between calibration runs is scored on the same runs as a baseline: when it
   does as well, the twin is not needed for those two numbers.
5. **Bounds.** Split-conformal error bounds, calibrated by leave-one-group-out refits inside the
   calibration runs, and their coverage on the held-out runs.
6. **Loops and heat.** Measured against predicted hysteresis loops; the quasi-static loops at
   0.05 Hz and about 1 mm are far outside the calibrated amplitudes and are shown as an
   extrapolation check, not as evidence. Heat power at an operating point.
7. **Geometry (optional).** With a bushing mesh: 3D shape factors, the shear modulus the measured
   rate implies for that geometry, an amplitude-matched Prony card for finite-element use, a
   complex-FEM check of that card against the twin, and the steady temperature rise.

What the result is and is not, recorded in ``claim``: a component twin calibrated on part of a
test matrix and checked on runs it did not see. It is not a prediction from geometry and coupon
tests (the Paderborn data has neither), and Mullins softening, friction against the housing and
self-heating cannot be tested on it.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from piginot.datasets.paderborn_bushings import CharacteristicPoint
from piginot.elastomer.component_model import (
    ComplexStiffnessSample,
    FitTolerances,
    fit_linear_viscoelastic,
)
from piginot.elastomer.twin import BushingTwin, fit_bushing_twin

FloatArray = NDArray[np.float64]

FLAGSHIP_SCHEMA: Final = "formamech.bushing-flagship-v1"
SPLITS: Final = ("amplitude-interleaved", "frequency-interleaved", "specimen")
# The splits that hold out an amplitude or a frequency, so held-out runs can be interpolated.
INTERPOLATED_SPLITS: Final = SPLITS[:2]
CLAIM_LEVEL: Final = "calibrated-and-held-out"
CANNOT_TEST: Final = (
    "Prediction from geometry and coupon tests: the dataset has no part geometry and no compound data.",
    "Mullins softening: no virgin first loading is documented.",
    "Friction against the housing: the bushings are press-fitted and do not slip.",
    "Self-heating: there is no temperature channel, so the temperature rise is a model prediction only.",
)
PLAUSIBLE_SHEAR_MODULUS_MPA: Final = (0.3, 3.0)


@dataclass(frozen=True, slots=True)
class FlagshipOptions:
    split: str = "amplitude-interleaved"
    hybrid: bool = True
    stiffness_target_rel: float = 0.05
    loss_factor_target_rel: float = 0.10
    conformal_level: float = 0.90
    operating_amplitude_mm: float = 0.10
    operating_frequency_hz: float = 20.0
    poisson_ratio: float = 0.495
    convection_w_per_mm2_k: float = 1.0e-5

    def __post_init__(self) -> None:
        if self.split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}")
        if not (0.5 <= self.conformal_level < 1.0):
            raise ValueError("conformal_level must lie in [0.5, 1)")
        if not (self.stiffness_target_rel > 0.0 and self.loss_factor_target_rel > 0.0):
            raise ValueError("targets must be positive")
        if not (
            self.operating_amplitude_mm > 0.0 and self.operating_frequency_hz > 0.0
        ):
            raise ValueError("the operating point must be positive")
        if not (0.0 < self.poisson_ratio < 0.5):
            raise ValueError("poisson_ratio must lie in (0, 0.5)")


def _sample(p: CharacteristicPoint) -> ComplexStiffnessSample:
    return ComplexStiffnessSample(
        p.displacement_amplitude_mm, p.frequency_hz, p.complex_stiffness_n_per_mm
    )


def split_points(
    points: Sequence[CharacteristicPoint], split: str
) -> tuple[list[CharacteristicPoint], list[CharacteristicPoint], dict[str, Any]]:
    """Pre-registered calibration / held-out split, decided by position, never by results."""
    amps = sorted({round(p.amplitude_nominal_mm, 6) for p in points})
    freqs = sorted({round(p.frequency_nominal_hz, 6) for p in points})
    specs = list(dict.fromkeys(p.specimen for p in points))
    if split == "amplitude-interleaved":
        if len(amps) < 4:
            raise ValueError("the amplitude split needs at least 4 amplitudes")
        held = set(amps[2 : len(amps) - 1 : 2])
        train = [p for p in points if round(p.amplitude_nominal_mm, 6) not in held]
        test = [p for p in points if round(p.amplitude_nominal_mm, 6) in held]
        info = {
            "held_out_amplitudes_mm": sorted(held),
            "rule": "interior amplitudes at even positions",
        }
    elif split == "frequency-interleaved":
        if len(freqs) < 4:
            raise ValueError("the frequency split needs at least 4 frequencies")
        held = {f for i, f in enumerate(freqs) if i % 3 == 1}
        train = [p for p in points if round(p.frequency_nominal_hz, 6) not in held]
        test = [p for p in points if round(p.frequency_nominal_hz, 6) in held]
        info = {
            "held_out_frequencies_hz": sorted(held),
            "rule": "every third frequency, from the second",
        }
    else:
        if len(specs) < 2:
            raise ValueError("the specimen split needs at least 2 specimens")
        train = [p for p in points if p.specimen == specs[0]]
        test = [p for p in points if p.specimen != specs[0]]
        info = {"calibration_specimen": specs[0], "held_out_specimens": specs[1:]}
    if len(train) < 6 or not test:
        raise ValueError("the split leaves too few calibration or held-out runs")
    return train, test, info


def _errors(
    twin: BushingTwin, pts: Sequence[CharacteristicPoint], *, physics_only: bool
) -> tuple[FloatArray, FloatArray]:
    ek: list[float] = []
    el: list[float] = []
    for p in pts:
        kp = twin.complex_stiffness(
            p.displacement_amplitude_mm, p.frequency_hz, physics_only=physics_only
        )
        km = p.complex_stiffness_n_per_mm
        ek.append(abs(abs(kp) / abs(km) - 1.0))
        el.append(abs((kp.imag / kp.real) / (km.imag / km.real) - 1.0))
    return np.asarray(ek), np.asarray(el)


def _metrics(ek: FloatArray, el: FloatArray, opts: FlagshipOptions) -> dict[str, Any]:
    within_k = ek <= opts.stiffness_target_rel
    within_l = el <= opts.loss_factor_target_rel
    return {
        "n": int(ek.size),
        "stiffness_error_max_rel": float(ek.max()),
        "stiffness_error_mean_rel": float(ek.mean()),
        "stiffness_error_p95_rel": float(np.quantile(ek, 0.95)),
        "loss_factor_error_max_rel": float(el.max()),
        "loss_factor_error_mean_rel": float(el.mean()),
        "loss_factor_error_p95_rel": float(np.quantile(el, 0.95)),
        "share_within_stiffness_target": float(within_k.mean()),
        "share_within_loss_factor_target": float(within_l.mean()),
        "meets_stiffness_target_everywhere": bool(within_k.all()),
        "meets_loss_factor_target_everywhere": bool(within_l.all()),
        "n_within_both_targets": int((within_k & within_l).sum()),
    }


def interpolate_held_out(
    train: Sequence[CharacteristicPoint], point: CharacteristicPoint, split: str
) -> tuple[float, float] | None:
    """Dynamic stiffness and loss factor of a held-out run from its neighbouring calibration runs.

    Linear interpolation along the variable the split held out (measured amplitude or frequency),
    among the calibration runs of the same specimen at the same nominal setting of the other one.
    Repeated settings are averaged. ``None`` when the run does not lie between two of them: the
    baseline never extrapolates.
    """
    if split not in INTERPOLATED_SPLITS:
        raise ValueError(f"the {split} split holds out no amplitude or frequency")
    by_amplitude = split == "amplitude-interleaved"

    def setting(p: CharacteristicPoint) -> tuple[str, float]:
        other = p.frequency_nominal_hz if by_amplitude else p.amplitude_nominal_mm
        return p.specimen, round(other, 6)

    def along(p: CharacteristicPoint) -> float:
        return p.displacement_amplitude_mm if by_amplitude else p.frequency_hz

    near = [p for p in train if setting(p) == setting(point)]
    x = along(point)
    if not near or not min(map(along, near)) <= x <= max(map(along, near)):
        return None
    xs, inverse = np.unique([along(p) for p in near], return_inverse=True)
    runs = np.bincount(inverse)
    stiffness, loss = (
        float(np.interp(x, xs, np.bincount(inverse, weights=values) / runs))
        for values in (
            [p.dynamic_stiffness_n_per_mm for p in near],
            [p.loss_factor for p in near],
        )
    )
    return stiffness, loss


def _interpolation_baseline(
    train: Sequence[CharacteristicPoint],
    test: Sequence[CharacteristicPoint],
    opts: FlagshipOptions,
) -> dict[str, Any]:
    if opts.split not in INTERPOLATED_SPLITS:
        return {
            "available": False,
            "reason": "no amplitude or frequency is held out, so there is nothing to interpolate",
        }
    ek: list[float] = []
    el: list[float] = []
    for p in test:
        value = interpolate_held_out(train, p, opts.split)
        if value is not None:
            ek.append(abs(value[0] / p.dynamic_stiffness_n_per_mm - 1.0))
            el.append(abs(value[1] / p.loss_factor - 1.0))
    if not ek:
        return {
            "available": False,
            "reason": "no held-out run lies between two calibration runs at the same setting",
        }
    return {
        "available": True,
        "method": (
            "linear interpolation between the two neighbouring calibration runs at the same "
            "setting; no model and no extrapolation"
        ),
        "n_unanswered": len(test) - len(ek),
        **_metrics(np.asarray(ek), np.asarray(el), opts),
    }


def _conformal_quantile(scores: FloatArray, level: float) -> float:
    n = scores.size
    rank = math.ceil((n + 1) * level)
    if rank > n:
        return math.inf
    return float(np.sort(scores)[rank - 1])


def _conformal(
    train: Sequence[CharacteristicPoint],
    test: Sequence[CharacteristicPoint],
    twin: BushingTwin,
    opts: FlagshipOptions,
    tol: FitTolerances,
) -> dict[str, Any]:
    if opts.split == "specimen":
        # Refits inside one specimen say nothing about the spread between specimens, and
        # leaving out the first or last amplitude would score an extrapolation.
        return {
            "available": False,
            "reason": (
                "a bound on the error from one specimen to another needs more than one "
                "calibration specimen; the errors on the held-out specimens are the evidence"
            ),
        }
    group_by_freq = opts.split == "frequency-interleaved"

    def key(p: CharacteristicPoint) -> float:
        return round(
            p.frequency_nominal_hz if group_by_freq else p.amplitude_nominal_mm, 6
        )

    # Only interior groups: the held-out runs of an interleaved split are interpolations, and a
    # fold that drops the first or last group would score an extrapolation instead.
    all_groups = sorted({key(p) for p in train})
    groups = all_groups[1:-1]
    sk: list[float] = []
    sl: list[float] = []
    for g in groups:
        fit_pts = [p for p in train if key(p) != g]
        out_pts = [p for p in train if key(p) == g]
        if len({key(p) for p in fit_pts}) < 3:
            continue
        fold = fit_bushing_twin(
            [_sample(p) for p in fit_pts], hybrid=opts.hybrid, tolerances=tol
        )
        # The refit stands in for the twin in use, so it answers over that twin's range: the
        # box of its own measured amplitudes and frequencies can be a few per cent narrower.
        fold = replace(fold, calibrated=twin.calibrated)
        ek, el = _errors(fold, out_pts, physics_only=False)
        sk.extend(ek.tolist())
        sl.extend(el.tolist())
    if not sk:
        return {
            "available": False,
            "reason": "too few groups for leave-one-group-out calibration",
        }
    qk = _conformal_quantile(np.asarray(sk), opts.conformal_level)
    ql = _conformal_quantile(np.asarray(sl), opts.conformal_level)
    ek, el = _errors(twin, test, physics_only=False)
    return {
        "available": True,
        "level": opts.conformal_level,
        "method": (
            "split conformal on absolute relative errors; calibration scores from refits that "
            f"leave one interior {'frequency' if group_by_freq else 'amplitude'} of the "
            "calibration runs out"
        ),
        "n_calibration_scores": len(sk),
        "stiffness_bound_rel": qk,
        "loss_factor_bound_rel": ql,
        "held_out_coverage_stiffness": float(np.mean(ek <= qk)),
        "held_out_coverage_loss_factor": float(np.mean(el <= ql)),
        "caveat": (
            "Runs of one specimen are not exchangeable in the strict sense (neighbouring "
            "frequencies share errors), so the level is a guide, and the held-out coverage is "
            "the evidence. The bounds cover interpolation inside the calibrated range only."
        ),
    }


def _ellipse(
    k: complex, amplitude: float, n: int = 64
) -> tuple[list[float], list[float]]:
    phi = np.linspace(0.0, 2.0 * math.pi, n + 1)
    u = amplitude * np.cos(phi)
    f = amplitude * (k.real * np.cos(phi) - k.imag * np.sin(phi))
    return [float(v) for v in u], [float(v) for v in f]


def _loop_entry(
    twin: BushingTwin, loop: Mapping[str, Any], *, quasi_static: bool
) -> dict[str, Any]:
    disp = [float(v) for v in loop["displacement_mm"]]
    force = [float(v) for v in loop["force_n"]]
    amp = 0.5 * (max(disp) - min(disp))
    freq = float(loop["frequency_hz"])
    u_phys, f_phys = twin.physics.steady_loop(amp, freq, cycles=4, steps_per_cycle=240)
    inside = twin.check_range(amp, freq)
    k = twin.complex_stiffness(amp, freq)
    eu, ef = _ellipse(k, amp)
    measured_k = loop.get("dynamic_stiffness_n_per_mm")
    measured_angle = loop.get("loss_angle_deg")
    if measured_k is None and len(disp) >= 8:
        # Phase-averaged loops are sampled evenly over one period: their first Fourier
        # coefficients give the measured complex stiffness of the loop itself.
        k_meas = np.fft.rfft(np.asarray(force))[1] / np.fft.rfft(np.asarray(disp))[1]
        measured_k = abs(k_meas)
        measured_angle = math.degrees(math.atan2(k_meas.imag, k_meas.real))
    return {
        "kind": "quasi-static" if quasi_static else "dynamic",
        "amplitude_mm": amp,
        "frequency_hz": freq,
        "in_calibrated_range": inside,
        "measured": {"displacement_mm": disp + disp[:1], "force_n": force + force[:1]},
        "physics_loop": {
            "displacement_mm": [float(v) for v in u_phys],
            "force_n": [float(v) for v in f_phys],
        },
        "first_harmonic_loop": {"displacement_mm": eu, "force_n": ef},
        "measured_loss_angle_deg": None
        if measured_angle is None
        else float(measured_angle),
        "predicted_loss_angle_deg": math.degrees(math.atan2(k.imag, k.real)),
        "measured_dynamic_stiffness_n_per_mm": None
        if measured_k is None
        else float(measured_k),
        "predicted_dynamic_stiffness_n_per_mm": abs(k),
    }


def _card_from_response(
    freqs: Sequence[float], shear_moduli: Sequence[complex]
) -> tuple[float, list[float], list[float], float, float]:
    """Spring plus Maxwell arms fitted to a complex shear modulus over frequency."""
    lin = fit_linear_viscoelastic(freqs, shear_moduli)
    g_inf = lin.equilibrium_stiffness_n_per_mm
    keep = [
        i
        for i, g in enumerate(lin.maxwell_stiffness_n_per_mm)
        if g > 1.0e-6 * max(g_inf, 1.0e-12)
    ]
    g_i = [lin.maxwell_stiffness_n_per_mm[i] for i in keep]
    taus = [lin.relaxation_times_s[i] for i in keep]
    err_k = max(
        abs(abs(lin.complex_stiffness(1.0, f)) / abs(g) - 1.0)
        for f, g in zip(freqs, shear_moduli, strict=True)
    )
    err_l = max(
        abs(
            (lin.complex_stiffness(1.0, f).imag / lin.complex_stiffness(1.0, f).real)
            / (g.imag / g.real)
            - 1.0
        )
        for f, g in zip(freqs, shear_moduli, strict=True)
    )
    return g_inf, g_i, taus, err_k, err_l


def _card_document(
    g_inf: float,
    g_i: Sequence[float],
    taus: Sequence[float],
    *,
    bulk: float,
    design_amplitude_mm: float,
    band: tuple[float, float],
    poisson_ratio: float,
    shape_factor_mm: float,
    err_k: float,
    err_l: float,
) -> dict[str, Any]:
    g0 = g_inf + sum(g_i)
    return {
        "kind": "amplitude-matched linear viscoelastic (Prony series in shear, elastic bulk)",
        "design_amplitude_mm": design_amplitude_mm,
        "valid_frequencies_hz": [band[0], band[1]],
        "shear_modulus_long_term_mpa": g_inf,
        "shear_modulus_instantaneous_mpa": g0,
        "prony_shear_moduli_mpa": list(g_i),
        "prony_ratios_g": [g / g0 for g in g_i],
        "relaxation_times_s": list(taus),
        "bulk_modulus_mpa": bulk,
        "poisson_ratio_reference": poisson_ratio,
        "reference_frequency_hz": math.sqrt(band[0] * band[1]),
        "fit_error_stiffness_max_rel": err_k,
        "fit_error_loss_factor_max_rel": err_l,
        "shape_factor_mm": shape_factor_mm,
        "note": (
            "Valid at the design amplitude only: the amplitude dependence of filled rubber is in the "
            "twin, not in a linear viscoelastic card. The moduli hold for the assumed geometry only."
        ),
    }


def prony_card(
    twin: BushingTwin,
    shape_factor_mm: float,
    *,
    design_amplitude_mm: float,
    poisson_ratio: float,
) -> dict[str, Any]:
    """Amplitude-matched linear viscoelastic material for an assumed geometry.

    The twin's complex stiffness at ``design_amplitude_mm`` over the calibrated band, divided by
    the radial shape factor of the geometry (``k_r / G``), is fitted by a spring and Maxwell arms
    in shear. The bulk modulus follows from ``poisson_ratio`` at the shear modulus of the band's
    geometric-mean frequency; it does not relax.
    """
    band = twin.calibrated.frequency_hz
    freqs = [float(v) for v in np.geomspace(band[0], band[1], 25)]
    g_target = [
        twin.complex_stiffness(design_amplitude_mm, f) / shape_factor_mm for f in freqs
    ]
    g_inf, g_i, taus, err_k, err_l = _card_from_response(freqs, g_target)
    f_ref = math.sqrt(band[0] * band[1])
    g_ref = abs(
        _shear_modulus(
            {
                "shear_modulus_long_term_mpa": g_inf,
                "prony_shear_moduli_mpa": g_i,
                "relaxation_times_s": taus,
            },
            f_ref,
        )
    )
    bulk = 2.0 * g_ref * (1.0 + poisson_ratio) / (3.0 * (1.0 - 2.0 * poisson_ratio))
    return _card_document(
        g_inf,
        g_i,
        taus,
        bulk=bulk,
        design_amplitude_mm=design_amplitude_mm,
        band=band,
        poisson_ratio=poisson_ratio,
        shape_factor_mm=shape_factor_mm,
        err_k=err_k,
        err_l=err_l,
    )


def _shear_modulus(card: Mapping[str, Any], frequency_hz: float) -> complex:
    w = 2.0 * math.pi * frequency_hz
    g = complex(float(card["shear_modulus_long_term_mpa"]))
    for gi, t in zip(
        card["prony_shear_moduli_mpa"], card["relaxation_times_s"], strict=True
    ):
        x = w * float(t)
        g += float(gi) * complex(x * x, x) / (1.0 + x * x)
    return g


def run_bushing_flagship(
    points: Sequence[CharacteristicPoint],
    *,
    options: FlagshipOptions | None = None,
    dynamic_loops: Sequence[Mapping[str, Any]] = (),
    quasi_static_loops: Sequence[Mapping[str, Any]] = (),
    mesh: Any = None,
    geometry: Mapping[str, Any] | None = None,
    source: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the flagship flow on one set of component tests. See the module docstring."""
    opts = FlagshipOptions() if options is None else options
    if len(points) < 8:
        raise ValueError("at least 8 test runs are needed")
    directions = {p.direction for p in points}
    if len(directions) > 1:
        raise ValueError(
            f"mixing load directions {sorted(directions)}: pick one direction"
        )
    tol = FitTolerances(opts.stiffness_target_rel, opts.loss_factor_target_rel)
    train, test, split_info = split_points(points, opts.split)
    twin = fit_bushing_twin(
        [_sample(p) for p in train], hybrid=opts.hybrid, tolerances=tol
    )

    ek_h, el_h = _errors(twin, test, physics_only=False)
    ek_p, el_p = _errors(twin, test, physics_only=True)
    ek_tr, el_tr = _errors(twin, train, physics_only=False)
    in_range = [
        twin.check_range(p.displacement_amplitude_mm, p.frequency_hz) for p in test
    ]
    held_out: dict[str, Any] = {
        "hybrid": _metrics(ek_h, el_h, opts),
        "physics_only": _metrics(ek_p, el_p, opts),
        "calibration_fit": _metrics(ek_tr, el_tr, opts),
        "n_extrapolated": int(sum(1 for r in in_range if not r)),
        "interpolation": _interpolation_baseline(train, test, opts),
    }
    chosen = held_out["hybrid" if opts.hybrid else "physics_only"]

    rows: list[dict[str, Any]] = []
    for p in points:
        kp = twin.complex_stiffness(p.displacement_amplitude_mm, p.frequency_hz)
        kph = twin.complex_stiffness(
            p.displacement_amplitude_mm, p.frequency_hz, physics_only=True
        )
        rows.append(
            {
                "specimen": p.specimen,
                "set": "held-out" if p in test else "calibration",
                "amplitude_nominal_mm": p.amplitude_nominal_mm,
                "frequency_nominal_hz": p.frequency_nominal_hz,
                "frequency_hz": p.frequency_hz,
                "amplitude_mm": p.displacement_amplitude_mm,
                "measured_dynamic_stiffness_n_per_mm": p.dynamic_stiffness_n_per_mm,
                "measured_loss_factor": p.loss_factor,
                "predicted_dynamic_stiffness_n_per_mm": abs(kp),
                "predicted_loss_factor": kp.imag / kp.real,
                "physics_dynamic_stiffness_n_per_mm": abs(kph),
                "physics_loss_factor": kph.imag / kph.real,
                "in_calibrated_range": twin.check_range(
                    p.displacement_amplitude_mm, p.frequency_hz
                ),
            }
        )

    f0, f1 = twin.calibrated.frequency_hz
    grid = [float(v) for v in np.linspace(f0, f1, 40)]
    curves = []
    for a in sorted({p.amplitude_nominal_mm for p in points}):
        ks = [twin.complex_stiffness(a, f) for f in grid]
        curves.append(
            {
                "amplitude_mm": a,
                "set": "held-out"
                if any(abs(p.amplitude_nominal_mm - a) < 1e-9 for p in test)
                and opts.split == "amplitude-interleaved"
                else "calibration",
                "frequency_hz": grid,
                "dynamic_stiffness_n_per_mm": [abs(k) for k in ks],
                "loss_factor": [k.imag / k.real for k in ks],
            }
        )

    conformal = _conformal(train, test, twin, opts, tol)

    loops: list[dict[str, Any]] = []
    test_amps = {round(p.amplitude_nominal_mm, 6) for p in test}
    for lp in dynamic_loops:
        if (
            opts.split == "amplitude-interleaved"
            and round(float(lp["amplitude_nominal_mm"]), 6) not in test_amps
        ):
            continue
        loops.append(_loop_entry(twin, lp, quasi_static=False))
    for lp in quasi_static_loops:
        loops.append(_loop_entry(twin, lp, quasi_static=True))

    a_op, f_op = opts.operating_amplitude_mm, opts.operating_frequency_hz
    k_op = twin.complex_stiffness(a_op, f_op)
    operating = {
        "amplitude_mm": a_op,
        "frequency_hz": f_op,
        "in_calibrated_range": twin.check_range(a_op, f_op),
        "dynamic_stiffness_n_per_mm": abs(k_op),
        "loss_factor": k_op.imag / k_op.real,
        "loss_angle_deg": math.degrees(math.atan2(k_op.imag, k_op.real)),
        "dissipated_energy_per_cycle_mj": math.pi * a_op * a_op * k_op.imag,
        "heat_power_w": twin.dissipated_power_mw(a_op, f_op) * 1.0e-3,
    }

    geometry_doc: dict[str, Any] | None = None
    if mesh is not None:
        geometry_doc = _geometry_block(
            twin, mesh, geometry, points[0].direction, opts, operating
        )

    meets = (
        chosen["meets_stiffness_target_everywhere"]
        and chosen["meets_loss_factor_target_everywhere"]
    )
    statement = (
        f"Calibrated on {len(train)} runs and checked on {len(test)} runs it did not see "
        f"({opts.split.replace('-', ' ')} split). Dynamic stiffness is within "
        f"{100 * chosen['stiffness_error_max_rel']:.1f} % on every held-out run "
        f"(target {100 * opts.stiffness_target_rel:.0f} %) and the loss factor within "
        f"{100 * chosen['loss_factor_error_max_rel']:.1f} % "
        f"({100 * chosen['share_within_loss_factor_target']:.0f} % of runs within the "
        f"{100 * opts.loss_factor_target_rel:.0f} % target)."
    )
    baseline = held_out["interpolation"]
    if baseline["available"]:
        unanswered = baseline["n_unanswered"]
        gap = f" (it has no answer for {unanswered} of them)" if unanswered else ""
        statement += (
            f" Both targets together are met on {chosen['n_within_both_targets']} of "
            f"{len(test)} held-out runs by the twin, and by plain linear interpolation between "
            f"the calibration runs on {baseline['n_within_both_targets']}{gap}."
        )
    return {
        "schema": FLAGSHIP_SCHEMA,
        "claim": {
            "level": CLAIM_LEVEL,
            "statement": statement,
            "meets_targets_everywhere": bool(meets),
            "cannot_test": list(CANNOT_TEST),
            "scope": (
                "A component twin calibrated on part of a test matrix and checked on runs it did "
                "not see. Not a prediction from geometry and coupon tests, and not an ASME V&V 10 "
                "blind validation: the held-out runs come from the same specimens."
            ),
        },
        "data": {
            **(dict(source) if source else {}),
            "direction": points[0].direction,
            "specimens": list(dict.fromkeys(p.specimen for p in points)),
            "n_runs": len(points),
            "n_calibration": len(train),
            "n_held_out": len(test),
        },
        "split": {"name": opts.split, **split_info},
        "targets": {
            "stiffness_rel": opts.stiffness_target_rel,
            "loss_factor_rel": opts.loss_factor_target_rel,
        },
        "twin": twin.document(),
        "held_out": held_out,
        "conformal": conformal,
        "points": rows,
        "curves": curves,
        "loops": loops,
        "operating_point": operating,
        "geometry": geometry_doc,
    }


def _geometry_block(
    twin: BushingTwin,
    mesh: Any,
    geometry: Mapping[str, Any] | None,
    direction: str,
    opts: FlagshipOptions,
    operating: Mapping[str, Any],
) -> dict[str, Any]:
    from piginot.fem.bushing_stiffness_3d import (
        assemble_bushing_operators,
        bushing_stiffness_3d,
        complex_bushing_stiffness,
        steady_self_heating,
    )
    from piginot.geometry.bushing import free_surface_area_mm2, rubber_volume_mm3

    case = "radial_y" if direction == "y" else "radial_x"
    ops = assemble_bushing_operators(mesh)
    stiff = bushing_stiffness_3d(
        mesh, shear_modulus_mpa=1.0, poisson_ratio=opts.poisson_ratio, operators=ops
    )
    phi = stiff.shape_factors()[case]
    a_op, f_op = opts.operating_amplitude_mm, opts.operating_frequency_hz
    a_card = min(
        max(a_op, twin.calibrated.amplitude_mm[0]), twin.calibrated.amplitude_mm[1]
    )
    band = twin.calibrated.frequency_hz
    card0 = prony_card(
        twin, phi, design_amplitude_mm=a_card, poisson_ratio=opts.poisson_ratio
    )
    bulk = float(card0["bulk_modulus_mpa"])
    g_implied = (
        abs(twin.complex_stiffness(a_card, float(card0["reference_frequency_hz"])))
        / phi
    )

    # One fixed-point step against the 3D FEM: because only the shear part relaxes, the FEM rate
    # of the shape-factor card is not exactly the twin's. Scale the target shear modulus by the
    # complex ratio twin / FEM at a few frequencies and refit the Prony series.
    cal_f = [float(v) for v in np.geomspace(band[0], band[1], 6)]
    fem0 = complex_bushing_stiffness(
        mesh,
        frequencies_hz=cal_f,
        shear_moduli_mpa=[_shear_modulus(card0, f) for f in cal_f],
        bulk_modulus_mpa=bulk,
        case=case,
        operators=ops,
    )
    log_ratio = np.asarray(
        [
            np.log(twin.complex_stiffness(a_card, f) / k)
            for f, k in zip(cal_f, fem0.stiffness_n_per_mm, strict=True)
        ]
    )
    grid = [float(v) for v in np.geomspace(band[0], band[1], 25)]
    lr_re = np.interp(np.log(grid), np.log(cal_f), log_ratio.real)
    lr_im = np.interp(np.log(grid), np.log(cal_f), log_ratio.imag)
    target = [
        _shear_modulus(card0, f) * complex(np.exp(complex(r, i)))
        for f, r, i in zip(grid, lr_re, lr_im, strict=True)
    ]
    g_inf, g_i, taus, err_k, err_l = _card_from_response(grid, target)
    card = _card_document(
        g_inf,
        g_i,
        taus,
        bulk=bulk,
        design_amplitude_mm=a_card,
        band=band,
        poisson_ratio=opts.poisson_ratio,
        shape_factor_mm=phi,
        err_k=err_k,
        err_l=err_l,
    )
    card["calibrated_against_fem"] = True

    check_f = sorted({band[0], math.sqrt(band[0] * band[1]), band[1]})
    fem_rows: list[dict[str, Any]] = []
    for label, c in (("shape-factor card", card0), ("FEM-calibrated card", card)):
        fem = complex_bushing_stiffness(
            mesh,
            frequencies_hz=check_f,
            shear_moduli_mpa=[_shear_modulus(c, f) for f in check_f],
            bulk_modulus_mpa=bulk,
            case=case,
            operators=ops,
        )
        for f, k_fem, chk in zip(
            fem.frequencies_hz,
            fem.stiffness_n_per_mm,
            fem.dissipation_check_rel,
            strict=True,
        ):
            k_tw = twin.complex_stiffness(a_card, f)
            fem_rows.append(
                {
                    "card": label,
                    "frequency_hz": f,
                    "fem_dynamic_stiffness_n_per_mm": abs(k_fem),
                    "twin_dynamic_stiffness_n_per_mm": abs(k_tw),
                    "stiffness_difference_rel": abs(k_fem) / abs(k_tw) - 1.0,
                    "fem_loss_factor": k_fem.imag / k_fem.real,
                    "twin_loss_factor": k_tw.imag / k_tw.real,
                    "loss_factor_difference_rel": (k_fem.imag / k_fem.real)
                    / (k_tw.imag / k_tw.real)
                    - 1.0,
                    "energy_balance_error_rel": chk,
                }
            )
    final = [r for r in fem_rows if r["card"] == "FEM-calibrated card"]
    worst_k = max(abs(r["stiffness_difference_rel"]) for r in final)
    worst_l = max(abs(r["loss_factor_difference_rel"]) for r in final)
    card_ok = (
        worst_k <= opts.stiffness_target_rel and worst_l <= opts.loss_factor_target_rel
    )
    card_warning = (
        None
        if card_ok
        else (
            f"The linear viscoelastic card reproduces the twin only to {100 * worst_k:.1f} % in "
            f"stiffness and {100 * worst_l:.1f} % in loss factor over the band, outside the "
            "targets. A Prony series cannot carry rate-independent (friction-like) damping: use "
            "the twin card for force-element models, and the material card only where this "
            "error is acceptable."
        )
    )
    heat = steady_self_heating(
        mesh,
        heat_power_w=float(operating["heat_power_w"]),
        frequency_hz=f_op,
        shear_modulus_mpa=_shear_modulus(card, f_op),
        bulk_modulus_mpa=bulk,
        case=case,
        convection_w_per_mm2_k=opts.convection_w_per_mm2_k,
        operators=ops,
    )
    vol = rubber_volume_mm3(mesh)
    rho_c = (
        1.15e-9 * 1.8e9 * 1.0e-3
    )  # J/(mm^3 K): density 1150 kg/m^3, c = 1800 J/(kg K)
    lo, hi = PLAUSIBLE_SHEAR_MODULUS_MPA
    return {
        "assumed": True,
        "note": (
            "The Paderborn data gives no dimensions: this geometry is assumed, and the shear "
            "modulus and the Prony card below hold only for it."
        ),
        "parameters": dict(geometry) if geometry else None,
        "rubber_volume_mm3": vol,
        "free_surface_mm2": free_surface_area_mm2(mesh),
        "n_dofs": stiff.n_dofs,
        "poisson_ratio": opts.poisson_ratio,
        "load_case": case,
        "shape_factors": stiff.shape_factors(),
        "shape_factor_units": stiff.units,
        "implied_shear_modulus_mpa": g_implied,
        "implied_shear_modulus_plausible": bool(lo <= g_implied <= hi),
        "plausible_range_mpa": [lo, hi],
        "rates_at_implied_modulus": {
            k: v * g_implied for k, v in stiff.shape_factors().items()
        },
        "material_card": card,
        "card_within_targets": card_ok,
        "card_warning": card_warning,
        "fem_check": {
            "rows": fem_rows,
            "max_stiffness_difference_rel": worst_k,
            "max_loss_factor_difference_rel": worst_l,
            "what": (
                "3D complex-modulus FEM of the bushing (relaxing shear, elastic bulk) against the "
                "twin at the design amplitude, for the card from the shape factor alone and for "
                "the card after one correction step against the FEM. The energy balance error "
                "checks the FEM's dissipation against its own reaction force."
            ),
        },
        "self_heating": {
            **heat.document(),
            "adiabatic_rise_rate_k_per_s": float(operating["heat_power_w"])
            / (rho_c * vol),
            "what": (
                "Steady temperature rise for the heat power of the operating point, released where "
                "the FEM puts the loss, with the sleeves as heat sinks at ambient and convection on "
                "the free rubber surfaces. A prediction: the data has no temperature channel."
            ),
        },
        "fields": {"nodal_temperature_rise_k": heat.nodal_rise_k},
    }


__all__ = (
    "CANNOT_TEST",
    "CLAIM_LEVEL",
    "FLAGSHIP_SCHEMA",
    "INTERPOLATED_SPLITS",
    "SPLITS",
    "FlagshipOptions",
    "interpolate_held_out",
    "prony_card",
    "run_bushing_flagship",
    "split_points",
)
