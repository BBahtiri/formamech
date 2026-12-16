"""Paderborn rubber-metal bushing tests: download, checksum, decode, characterise.

The dataset (Schütte and Wohlleben, Paderborn University, Zenodo record 14851317,
DOI 10.5281/zenodo.14851317, CC BY 4.0) holds radial force-displacement measurements of four
passenger-car suspension bushings under harmonic displacement of the inner sleeve:

* dynamic runs: 8 amplitudes (0.04 to 0.30 mm) x 21 frequencies (2 to 100 Hz) per specimen,
  10 s at 10 kHz, raw volts (``Zeit;Kanal A;Kanal B``: force transducer and eddy-current
  displacement sensor);
* quasi-static runs at 0.05 Hz and about 0.7 to 1.5 mm amplitude, in mm and kN from the
  actuator's own sensors (``.hrm`` files).

It has no part geometry, no compound data and no temperature channel.

This module never bundles the 2.2 GB of raw files. :func:`fetch_archive` downloads one archive
and checks it against the MD5 that Zenodo publishes for it; :func:`characterize_archive` turns an
archive into a compact table of first-harmonic dynamic stiffness and loss angle per run, plus
phase-averaged hysteresis loops. A table made this way from the four archives ships with the
package (``data/paderborn_bushings_characteristics.json``, CC BY 4.0, see the notice next to it)
so that the Workbench and the tests work offline; ``scripts/fetch_paderborn_bushings.py``
rebuilds it from the raw archives.

Processing, and where it departs from the authors' MATLAB script (``LoadDataDYN.m``):

* force is ``Kanal A x 5 kN/V``, as in the script;
* displacement is ``Kanal B x c``, with one gain ``c`` per amplitude folder chosen so that the
  2 Hz run has the nominal amplitude. The script fits ``c`` to ``A cos(2 pi 2 t)`` with the phase
  fixed at the oscilloscope trigger, which shrinks ``c`` by the cosine of the trigger phase
  offset (about 10 degrees in bush1, so about 1.5 %). Here ``c`` matches amplitudes instead; the
  script's gain is stored next to it so the difference stays visible. Either way the absolute
  displacement rests on the commanded 2 Hz amplitude, not on an independent calibration;
* the steady window is ``t`` in [5, 10] s (samples 50000 to 100000, as in the script), both
  channels are linearly detrended, the excitation frequency is estimated from the displacement
  channel (the rig does not hit the nominal frequency: 95 Hz runs at about 91 Hz), and both
  channels are projected on that frequency by linear least squares;
* dynamic stiffness is ``|F1| / |s1|`` and the loss angle is ``arg(F1 / s1)``, with ``F1`` and
  ``s1`` the first-harmonic phasors. For pure sines this equals the script's peak-to-peak ratio
  and its loop-area loss angle.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import urllib.request
import zipfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

CHARACTERISTICS_SCHEMA: Final = "formamech.paderborn-bushing-characteristics-v1"
PROCESSING_VERSION: Final = "1"
ZENODO_RECORD: Final = "14851317"
DATASET_DOI: Final = "10.5281/zenodo.14851317"
DATASET_URL: Final = f"https://zenodo.org/records/{ZENODO_RECORD}"
LICENSE: Final = "CC-BY-4.0"
ATTRIBUTION: Final = (
    "Schütte, J. and Wohlleben, M. (2025). Experimental Dataset: Force and Displacement "
    "Measurements of Four Rubber-Metal Bushing Types from a Passenger Car under Harmonic "
    "Displacement Excitation (v1.0). Paderborn University, Chair of Dynamics and Mechatronics. "
    "Zenodo. https://doi.org/10.5281/zenodo.14851317. Licensed CC BY 4.0. "
    "Changes: reduced by FormaMech to first-harmonic stiffness and loss angle per run and to "
    "phase-averaged hysteresis loops; the raw signals are not included."
)
USER_AGENT: Final = "formamech-data-fetch/0.4 (research dataset download)"

#: Archive name -> (size in bytes, MD5) as published in the Zenodo record.
ARCHIVES: Final[Mapping[str, tuple[int, str]]] = {
    "bush1.zip": (473195513, "612e497732d25caf87c4c10711a60f16"),
    "bush2.zip": (482952154, "5f4c398340b4e54c1f9d989314a48490"),
    "bush3.zip": (593602310, "8bbc5dd6158cb73e700cde691c8d40a1"),
    "bush4.zip": (659202091, "b6013a702ed53cd1a29fbca4205d4f6f"),
    "scripts.zip": (1840231, "4df6a474de3d71062767c5b9fea3dfc2"),
    "Description_v1_0.pdf": (5209062, "67ba2c1f0b1e07ce80ae9b366d79d194"),
}
BUSHINGS: Final = ("bush1", "bush2", "bush3", "bush4")
#: bush1 and bush2 are rotationally symmetric (3 specimens); bush3 and bush4 are not and were
#: tested in x and in y (2 specimens per direction).
SYMMETRIC: Final = frozenset({"bush1", "bush2"})
NOMINAL_AMPLITUDES_MM: Final = (0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.20, 0.30)
NOMINAL_FREQUENCIES_HZ: Final = (2.0, 5.0) + tuple(float(f) for f in range(10, 101, 5))
FORCE_GAIN_N_PER_V: Final = 5000.0
DYN_DT_S: Final = 1.0e-4
DYN_WINDOW: Final = (49999, 100000)  # MATLAB startStep:endStep = 50000:100000, 1-based
LOOP_BINS_DYN: Final = 32
LOOP_BINS_QS: Final = 72
LOOP_FREQUENCIES_HZ: Final = (2.0, 50.0)
_BUNDLED: Final = "paderborn_bushings_characteristics.json"

_AMP_DIR = re.compile(r"A(\d+)_(\d+)$")
_RUN_INDEX = re.compile(r"\((\d+)\)\.csv$")
_QS_AMP = re.compile(r"A(\d+)(?:_(\d+))?mm\((\d+)\)\.hrm$", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class Harmonic:
    """First harmonic of a signal: ``y(t) ~ Re(phasor * exp(i 2 pi f t)) + trend``."""

    frequency_hz: float
    phasor: complex
    third_harmonic_ratio: float
    residual_rms_rel: float


@dataclass(frozen=True, slots=True)
class CharacteristicPoint:
    """One dynamic run reduced to its first harmonic."""

    bushing: str
    specimen: str
    direction: str
    amplitude_nominal_mm: float
    frequency_nominal_hz: float
    frequency_hz: float
    displacement_amplitude_mm: float
    force_amplitude_n: float
    dynamic_stiffness_n_per_mm: float
    loss_angle_deg: float
    force_third_harmonic_ratio: float

    @property
    def complex_stiffness_n_per_mm(self) -> complex:
        return complex(
            self.dynamic_stiffness_n_per_mm
            * math.cos(math.radians(self.loss_angle_deg)),
            self.dynamic_stiffness_n_per_mm
            * math.sin(math.radians(self.loss_angle_deg)),
        )

    @property
    def loss_factor(self) -> float:
        return math.tan(math.radians(self.loss_angle_deg))


# --------------------------------------------------------------------------- download


def _hashes(path: Path) -> tuple[str, str]:
    md5 = hashlib.md5(usedforsecurity=False)
    sha = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            md5.update(chunk)
            sha.update(chunk)
    return md5.hexdigest(), sha.hexdigest()


def verify_archive(path: Path, name: str | None = None) -> dict[str, Any]:
    """Check a downloaded file against the size and MD5 published by Zenodo."""
    key = name or path.name
    if key not in ARCHIVES:
        raise ValueError(f"{key!r} is not a file of Zenodo record {ZENODO_RECORD}")
    size, md5_expected = ARCHIVES[key]
    actual_size = path.stat().st_size
    md5, sha = _hashes(path)
    ok = actual_size == size and md5 == md5_expected
    return {
        "name": key,
        "bytes": actual_size,
        "md5": md5,
        "md5_expected": md5_expected,
        "sha256": sha,
        "ok": ok,
    }


def fetch_archive(name: str, cache_dir: Path, *, timeout_s: float = 120.0) -> Path:
    """Download one file of the record into ``cache_dir`` unless a verified copy is there.

    Raises :class:`ValueError` when the downloaded bytes do not match the published MD5; the
    partial file is removed so that a bad download is never used.
    """
    if name not in ARCHIVES:
        raise ValueError(f"{name!r} is not a file of Zenodo record {ZENODO_RECORD}")
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / name
    if target.is_file() and verify_archive(target)["ok"]:
        return target
    url = f"https://zenodo.org/api/records/{ZENODO_RECORD}/files/{name}/content"
    part = target.with_suffix(target.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})  # noqa: S310
    with urllib.request.urlopen(req, timeout=timeout_s) as resp, part.open("wb") as out:  # noqa: S310
        for chunk in iter(lambda: resp.read(1 << 20), b""):
            out.write(chunk)
    report = verify_archive(part, name)
    if not report["ok"]:
        part.unlink(missing_ok=True)
        raise ValueError(
            f"{name}: downloaded {report['bytes']} bytes with MD5 {report['md5']}, "
            f"expected {ARCHIVES[name][0]} bytes with MD5 {report['md5_expected']}"
        )
    part.replace(target)
    return target


# --------------------------------------------------------------------------- signal processing


_OVERRANGE: Final = (
    "\u221e".encode()
)  # the PicoScope writes "∞" (or "-∞") for an overrange sample


def _parse_semicolon_table(raw: bytes, header_lines: int) -> FloatArray:
    """Parse ``;``-separated numbers with German decimal commas into an (N, 3) array.

    Overrange samples, which the oscilloscope exports as ``∞``, become NaN.
    """
    lines = raw.split(b"\n")[header_lines:]
    body = b" ".join(lines).replace(b",", b".").replace(b";", b" ").replace(b"\r", b" ")
    body = body.replace(_OVERRANGE, b"inf")
    values = np.array(body.split(), dtype=np.float64)
    values[~np.isfinite(values)] = np.nan
    n = values.size // 3
    return values[: 3 * n].reshape(n, 3)


def _finite_rows(data: FloatArray) -> tuple[FloatArray, int]:
    """Rows with all channels finite, and how many rows were dropped."""
    ok = np.all(np.isfinite(data), axis=1)
    return data[ok], int(np.count_nonzero(~ok))


def _detrend(t: FloatArray, y: FloatArray) -> FloatArray:
    design = np.column_stack([np.ones_like(t), t - t.mean()])
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    return np.asarray(y - design @ coef, dtype=np.float64)


def _projection_power(t: FloatArray, y: FloatArray, f: float) -> float:
    w = 2.0 * math.pi * f * t
    c, s = np.cos(w), np.sin(w)
    design = np.column_stack([c, s])
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    fit = design @ coef
    return float(fit @ fit)


def estimate_frequency(
    t: FloatArray,
    y: FloatArray,
    nominal_hz: float,
    *,
    band: tuple[float, float] = (0.85, 1.1),
) -> float:
    """Excitation frequency near ``nominal_hz``: zero-padded FFT peak, then golden-section refine."""
    dt = float(np.median(np.diff(t)))
    uniform = np.arange(t[0], t[-1] + 0.5 * dt, dt)
    yd_raw = _detrend(t, y)
    yd = np.interp(uniform, t, yd_raw) if uniform.size != t.size else yd_raw
    n = yd.size
    pad = 16 * n
    spec = np.abs(np.fft.rfft(yd * np.hanning(n), pad))
    freqs = np.fft.rfftfreq(pad, dt)
    lo, hi = band[0] * nominal_hz, band[1] * nominal_hz
    sel = np.nonzero((freqs >= lo) & (freqs <= hi))[0]
    if sel.size == 0:
        raise ValueError(
            f"the record is too short to resolve the frequency near {nominal_hz} Hz"
        )
    i = int(sel[np.argmax(spec[sel])])
    step = 1.0 / (pad * dt)
    a, b = float(freqs[i]) - step, float(freqs[i]) + step
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    c, d = b - gr * (b - a), a + gr * (b - a)
    fc, fd = _projection_power(t, yd_raw, c), _projection_power(t, yd_raw, d)
    for _ in range(40):
        if fc > fd:
            b, d, fd = d, c, fc
            c = b - gr * (b - a)
            fc = _projection_power(t, yd_raw, c)
        else:
            a, c, fc = c, d, fd
            d = a + gr * (b - a)
            fd = _projection_power(t, yd_raw, d)
    return 0.5 * (a + b)


def first_harmonic(t: FloatArray, y: FloatArray, frequency_hz: float) -> Harmonic:
    """Least-squares phasor at ``frequency_hz`` with a linear trend removed.

    The phasor ``P`` satisfies ``y(t) ~ Re(P exp(i w t))``, so ``|P|`` is the amplitude and
    ``arg P`` the phase. The third harmonic is fitted jointly and reported relative to the first.
    """
    w = 2.0 * math.pi * frequency_hz * t
    tc = t - t.mean()
    design = np.column_stack(
        [np.cos(w), np.sin(w), np.cos(3 * w), np.sin(3 * w), np.ones_like(t), tc]
    )
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ coef
    phasor = complex(float(coef[0]), -float(coef[1]))
    amp = abs(phasor)
    third = math.hypot(float(coef[2]), float(coef[3]))
    return Harmonic(
        frequency_hz=float(frequency_hz),
        phasor=phasor,
        third_harmonic_ratio=third / amp if amp > 0.0 else math.inf,
        residual_rms_rel=float(np.sqrt(np.mean(resid * resid))) / amp
        if amp > 0.0
        else math.inf,
    )


def phase_averaged_loop(
    t: FloatArray,
    displacement: FloatArray,
    force: FloatArray,
    frequency_hz: float,
    phase_ref: float,
    bins: int,
) -> tuple[list[float], list[float]]:
    """Average a periodic record over its cycles into ``bins`` phase bins (a closed loop).

    Both signals are detrended and centred. ``phase_ref`` is the displacement phase, so bin 0
    starts at the displacement maximum and the loop runs in the direction the part was driven.
    """
    s = _detrend(t, displacement)
    f = _detrend(t, force)
    phase = np.mod(2.0 * math.pi * frequency_hz * t + phase_ref, 2.0 * math.pi)
    idx = np.minimum((phase / (2.0 * math.pi) * bins).astype(np.int64), bins - 1)
    counts = np.bincount(idx, minlength=bins).astype(np.float64)
    counts[counts == 0] = 1.0
    s_bin = np.bincount(idx, weights=s, minlength=bins) / counts
    f_bin = np.bincount(idx, weights=f, minlength=bins) / counts
    return [float(v) for v in s_bin], [float(v) for v in f_bin]


# --------------------------------------------------------------------------- archive decoding


def _specimen_direction(bushing: str, specimen_dir: str) -> tuple[str, str]:
    """``DYN1`` -> ("DYN1", "radial"); ``DYN2_Y`` -> ("DYN2_Y", "y")."""
    if bushing in SYMMETRIC:
        return specimen_dir, "radial"
    suffix = specimen_dir.rsplit("_", 1)[-1].lower()
    return specimen_dir, suffix if suffix in ("x", "y") else "radial"


def _amplitude_from_dir(name: str) -> float:
    m = _AMP_DIR.match(name)
    if m is None:
        raise ValueError(f"unexpected amplitude folder {name!r}")
    return float(f"{m.group(1)}.{m.group(2)}")


def _round(v: float, sig: int = 6) -> float:
    if v == 0.0 or not math.isfinite(v):
        return float(v)
    return float(f"{v:.{sig}g}")


def characterize_archive(
    zip_path: Path, *, bushing: str | None = None
) -> dict[str, Any]:
    """Reduce one ``bushN.zip`` to dynamic characteristics, loops and quasi-static loops."""
    name = bushing or zip_path.stem
    if name not in BUSHINGS:
        raise ValueError(f"unknown bushing {name!r}; expected one of {BUSHINGS}")
    rows: list[dict[str, Any]] = []
    loops: list[dict[str, Any]] = []
    qs_loops: list[dict[str, Any]] = []
    gains: list[dict[str, Any]] = []
    with zipfile.ZipFile(zip_path) as zf:
        members = zf.namelist()
        dyn: dict[tuple[str, float], dict[int, str]] = {}
        for m in members:
            parts = m.split("/")
            if (
                len(parts) != 4
                or not parts[1].startswith("DYN")
                or not m.endswith(".csv")
            ):
                continue
            run = _RUN_INDEX.search(parts[3])
            if run is None:
                continue
            key = (parts[1], _amplitude_from_dir(parts[2]))
            dyn.setdefault(key, {})[int(run.group(1))] = m
        lo, hi = DYN_WINDOW
        for (spec_dir, amp_nom), runs in sorted(dyn.items()):
            specimen, direction = _specimen_direction(name, spec_dir)
            if 1 not in runs:
                raise ValueError(
                    f"{spec_dir} A={amp_nom}: the 2 Hz run (01) is missing"
                )
            gain: float | None = None
            for idx in sorted(runs):
                f_nom = NOMINAL_FREQUENCIES_HZ[idx - 1]
                window, dropped = _finite_rows(
                    _parse_semicolon_table(zf.read(runs[idx]), 3)[lo:hi]
                )
                if window.shape[0] < 0.9 * (hi - lo):
                    raise ValueError(
                        f"{runs[idx]}: more than 10 % of the samples are overrange"
                    )
                t = window[:, 0]
                force_n = window[:, 1] * FORCE_GAIN_N_PER_V
                disp_v = window[:, 2]
                f_est = estimate_frequency(t, disp_v, f_nom)
                h_s = first_harmonic(t, disp_v, f_est)
                if gain is None:
                    # 2 Hz run: amplitude-matched gain, and the authors' trigger-phase gain.
                    gain = amp_nom / abs(h_s.phasor)
                    centred = disp_v - disp_v.mean()
                    s_cmd = amp_nom * np.cos(2.0 * math.pi * 2.0 * t)
                    script_gain = -float(s_cmd @ centred) / float(centred @ centred)
                    gains.append(
                        {
                            "specimen": specimen,
                            "amplitude_nominal_mm": amp_nom,
                            "gain_mm_per_v": _round(gain),
                            "published_script_gain_mm_per_v": _round(script_gain),
                        }
                    )
                h_f = first_harmonic(t, force_n, f_est)
                s_ph = h_s.phasor * gain
                k = h_f.phasor / s_ph
                if k.real < 0.0:
                    # The eddy-current sensor's sign is not documented: orient it so the
                    # in-phase stiffness is positive (a passive part cannot be otherwise).
                    gain = -gain
                    s_ph = -s_ph
                    k = -k
                rows.append(
                    {
                        "specimen": specimen,
                        "direction": direction,
                        "amplitude_nominal_mm": amp_nom,
                        "frequency_nominal_hz": f_nom,
                        "frequency_hz": _round(f_est),
                        "displacement_amplitude_mm": _round(abs(s_ph)),
                        "force_amplitude_n": _round(abs(h_f.phasor)),
                        "dynamic_stiffness_n_per_mm": _round(abs(k)),
                        "loss_angle_deg": _round(
                            math.degrees(math.atan2(k.imag, k.real))
                        ),
                        "force_third_harmonic_ratio": _round(
                            h_f.third_harmonic_ratio, 4
                        ),
                        "overrange_samples": dropped,
                    }
                )
                if f_nom in LOOP_FREQUENCIES_HZ:
                    s_loop, f_loop = phase_averaged_loop(
                        t,
                        disp_v * gain,
                        force_n,
                        f_est,
                        -math.atan2(s_ph.imag, s_ph.real),
                        LOOP_BINS_DYN,
                    )
                    loops.append(
                        {
                            "specimen": specimen,
                            "direction": direction,
                            "amplitude_nominal_mm": amp_nom,
                            "frequency_nominal_hz": f_nom,
                            "frequency_hz": _round(f_est),
                            "displacement_mm": [_round(v, 5) for v in s_loop],
                            "force_n": [_round(v, 5) for v in f_loop],
                        }
                    )
        for m in members:
            parts = m.split("/")
            if (
                len(parts) != 3
                or not parts[1].startswith("QS")
                or not m.lower().endswith(".hrm")
            ):
                continue
            qm = _QS_AMP.search(parts[2])
            if qm is None:
                continue
            amp = float(f"{qm.group(1)}.{qm.group(2) or '0'}")
            data, _ = _finite_rows(_parse_semicolon_table(zf.read(m), 9))
            pos_mm, force_kn, t = data[:, 0], data[:, 1], data[:, 2]
            half = t.size // 2
            tw, sw, fw = t[half:], pos_mm[half:], force_kn[half:] * 1000.0
            f_est = estimate_frequency(tw, sw, 0.05, band=(0.8, 1.25))
            h_s = first_harmonic(tw, sw, f_est)
            h_f = first_harmonic(tw, fw, f_est)
            k = h_f.phasor / h_s.phasor
            sign = 1.0 if k.real >= 0.0 else -1.0
            s_loop, f_loop = phase_averaged_loop(
                tw,
                sign * sw,
                fw,
                f_est,
                -math.atan2(sign * h_s.phasor.imag, sign * h_s.phasor.real),
                LOOP_BINS_QS,
            )
            spec_dir = parts[1]
            specimen = spec_dir
            direction = "radial"
            if name not in SYMMETRIC:
                suffix = spec_dir.rsplit("_", 1)[-1].lower()
                direction = suffix if suffix in ("x", "y") else "radial"
            k = k * sign
            qs_loops.append(
                {
                    "specimen": specimen,
                    "direction": direction,
                    "file": parts[2],
                    "amplitude_nominal_mm": amp,
                    "frequency_hz": _round(f_est),
                    "displacement_amplitude_mm": _round(abs(h_s.phasor)),
                    "dynamic_stiffness_n_per_mm": _round(abs(k)),
                    "loss_angle_deg": _round(math.degrees(math.atan2(k.imag, k.real))),
                    "displacement_mm": [_round(v, 5) for v in s_loop],
                    "force_n": [_round(v, 5) for v in f_loop],
                }
            )
    qs_loops.sort(key=lambda r: (r["specimen"], r["file"]))
    return {
        "bushing": name,
        "symmetric": name in SYMMETRIC,
        "rows": rows,
        "dynamic_loops": loops,
        "quasi_static_loops": qs_loops,
        "displacement_gains": gains,
    }


def build_characteristics(
    archives: Mapping[str, Path], *, verify: bool = True
) -> dict[str, Any]:
    """Characterise several archives into one document with provenance and processing notes."""
    sources: list[dict[str, Any]] = []
    bushings: list[dict[str, Any]] = []
    for name in sorted(archives):
        path = archives[name]
        if verify:
            report = verify_archive(path, f"{name}.zip")
            if not report["ok"]:
                raise ValueError(
                    f"{path} does not match the published MD5 of {name}.zip"
                )
            sources.append({k: report[k] for k in ("name", "bytes", "md5", "sha256")})
        bushings.append(characterize_archive(path, bushing=name))
    return {
        "schema": CHARACTERISTICS_SCHEMA,
        "processing_version": PROCESSING_VERSION,
        "dataset": {
            "doi": DATASET_DOI,
            "url": DATASET_URL,
            "license": LICENSE,
            "attribution": ATTRIBUTION,
            "sources": sources,
        },
        "processing": {
            "force_gain_n_per_v": FORCE_GAIN_N_PER_V,
            "displacement_gain": "amplitude-matched to the nominal amplitude of the 2 Hz run",
            "window_samples": list(DYN_WINDOW),
            "detrend": "linear, both channels",
            "frequency": "estimated per run from the displacement channel",
            "stiffness": "|F1|/|s1| of the first-harmonic phasors",
            "loss_angle": "arg(F1/s1)",
            "dynamic_loop_bins": LOOP_BINS_DYN,
            "quasi_static_loop_bins": LOOP_BINS_QS,
            "quasi_static_window": "second half of each record",
        },
        "nominal_amplitudes_mm": list(NOMINAL_AMPLITUDES_MM),
        "nominal_frequencies_hz": list(NOMINAL_FREQUENCIES_HZ),
        "bushings": bushings,
    }


# --------------------------------------------------------------------------- tables


def load_bundled_characteristics() -> dict[str, Any]:
    """The characteristics table that ships with FormaMech (made by :func:`build_characteristics`)."""
    text = (
        resources.files("piginot.datasets")
        .joinpath("data", _BUNDLED)
        .read_text(encoding="utf-8")
    )
    doc = json.loads(text)
    if doc.get("schema") != CHARACTERISTICS_SCHEMA:
        raise ValueError("bundled Paderborn table has an unexpected schema")
    return dict(doc)


def load_characteristics(path: Path) -> dict[str, Any]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("schema") != CHARACTERISTICS_SCHEMA:
        raise ValueError(f"{path} is not a {CHARACTERISTICS_SCHEMA} document")
    return dict(doc)


def _bushing_doc(doc: Mapping[str, Any], bushing: str) -> Mapping[str, Any]:
    for b in doc.get("bushings", []):
        if b.get("bushing") == bushing:
            return dict(b)
    available = [str(b.get("bushing")) for b in doc.get("bushings", [])]
    raise KeyError(f"bushing {bushing!r} is not in the table; available: {available}")


def specimens(doc: Mapping[str, Any], bushing: str) -> list[str]:
    """Specimens of one bushing, in table order."""
    seen: list[str] = []
    for r in _bushing_doc(doc, bushing)["rows"]:
        if r["specimen"] not in seen:
            seen.append(str(r["specimen"]))
    return seen


def characteristic_points(
    doc: Mapping[str, Any], bushing: str, specimen_ids: Iterable[str] | None = None
) -> list[CharacteristicPoint]:
    """Dynamic runs of one bushing (optionally some specimens) as typed points."""
    keep = None if specimen_ids is None else set(specimen_ids)
    out: list[CharacteristicPoint] = []
    for r in _bushing_doc(doc, bushing)["rows"]:
        if keep is not None and r["specimen"] not in keep:
            continue
        out.append(
            CharacteristicPoint(
                bushing=bushing,
                specimen=str(r["specimen"]),
                direction=str(r["direction"]),
                amplitude_nominal_mm=float(r["amplitude_nominal_mm"]),
                frequency_nominal_hz=float(r["frequency_nominal_hz"]),
                frequency_hz=float(r["frequency_hz"]),
                displacement_amplitude_mm=float(r["displacement_amplitude_mm"]),
                force_amplitude_n=float(r["force_amplitude_n"]),
                dynamic_stiffness_n_per_mm=float(r["dynamic_stiffness_n_per_mm"]),
                loss_angle_deg=float(r["loss_angle_deg"]),
                force_third_harmonic_ratio=float(
                    r.get("force_third_harmonic_ratio", 0.0)
                ),
            )
        )
    return out


def loops_for(
    doc: Mapping[str, Any], bushing: str, specimen: str, *, quasi_static: bool
) -> list[dict[str, Any]]:
    key = "quasi_static_loops" if quasi_static else "dynamic_loops"
    bdoc = _bushing_doc(doc, bushing)
    if quasi_static and bushing in SYMMETRIC:
        # Quasi-static folders are QS1..QS3, dynamic ones DYN1..DYN3: pair them by number.
        qs_id = specimen.replace("DYN", "QS")
        return [dict(r) for r in bdoc[key] if r["specimen"] == qs_id]
    if quasi_static:
        qs_id = specimen.replace("DYN", "QS")
        return [dict(r) for r in bdoc[key] if r["specimen"] == qs_id]
    return [dict(r) for r in bdoc[key] if r["specimen"] == specimen]


def points_from_csv(
    text: str, *, bushing: str = "user", specimen: str = "S1"
) -> list[CharacteristicPoint]:
    """Read your own bushing tests from CSV.

    Required columns (header row, comma or semicolon separated): ``amplitude_mm``,
    ``frequency_hz``, ``dynamic_stiffness_n_per_mm``, ``loss_angle_deg``. Optional:
    ``specimen``, ``direction``.
    """
    sep = ";" if text.count(";") > text.count(",") else ","
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if len(lines) < 2:
        raise ValueError("the CSV needs a header row and at least one data row")
    header = [h.strip().lower() for h in lines[0].split(sep)]
    need = (
        "amplitude_mm",
        "frequency_hz",
        "dynamic_stiffness_n_per_mm",
        "loss_angle_deg",
    )
    missing = [c for c in need if c not in header]
    if missing:
        raise ValueError(f"the CSV lacks the columns {missing}")
    col = {h: i for i, h in enumerate(header)}
    out: list[CharacteristicPoint] = []
    for ln in lines[1:]:
        cells = [c.strip() for c in ln.split(sep)]
        amp = float(cells[col["amplitude_mm"]])
        freq = float(cells[col["frequency_hz"]])
        kd = float(cells[col["dynamic_stiffness_n_per_mm"]])
        delta = float(cells[col["loss_angle_deg"]])
        if not (amp > 0.0 and freq > 0.0 and kd > 0.0 and -90.0 < delta < 90.0):
            raise ValueError(
                f"row {ln!r}: amplitude, frequency and stiffness must be positive"
            )
        out.append(
            CharacteristicPoint(
                bushing=bushing,
                specimen=cells[col["specimen"]] if "specimen" in col else specimen,
                direction=cells[col["direction"]] if "direction" in col else "radial",
                amplitude_nominal_mm=amp,
                frequency_nominal_hz=freq,
                frequency_hz=freq,
                displacement_amplitude_mm=amp,
                force_amplitude_n=kd * amp,
                dynamic_stiffness_n_per_mm=kd,
                loss_angle_deg=delta,
                force_third_harmonic_ratio=0.0,
            )
        )
    return out


def summarize_gains(doc: Mapping[str, Any], bushing: str) -> dict[str, float]:
    """How far the authors' trigger-phase gain is from the amplitude-matched gain used here."""
    ratios = [
        abs(g["published_script_gain_mm_per_v"]) / abs(g["gain_mm_per_v"])
        for g in _bushing_doc(doc, bushing).get("displacement_gains", [])
        if g.get("gain_mm_per_v")
    ]
    if not ratios:
        return {}
    arr = np.asarray(ratios, dtype=np.float64)
    return {
        "published_over_matched_min": float(arr.min()),
        "published_over_matched_max": float(arr.max()),
        "published_over_matched_mean": float(arr.mean()),
    }


__all__: Sequence[str] = (
    "ARCHIVES",
    "ATTRIBUTION",
    "BUSHINGS",
    "CHARACTERISTICS_SCHEMA",
    "DATASET_DOI",
    "LICENSE",
    "NOMINAL_AMPLITUDES_MM",
    "NOMINAL_FREQUENCIES_HZ",
    "CharacteristicPoint",
    "Harmonic",
    "build_characteristics",
    "characteristic_points",
    "characterize_archive",
    "estimate_frequency",
    "fetch_archive",
    "first_harmonic",
    "load_bundled_characteristics",
    "load_characteristics",
    "loops_for",
    "phase_averaged_loop",
    "points_from_csv",
    "specimens",
    "summarize_gains",
    "verify_archive",
)
