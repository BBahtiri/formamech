"""Hand an identified bushing to other tools: material cards, a small-strain UMAT, a twin card.

From the result of the bushing flagship (:mod:`piginot.elastomer.flagship`) this writes

* ``<name>_abaqus.inp``: an Abaqus material with a neo-Hookean elastic part and a Prony series in
  shear (``*HYPERELASTIC, NEO HOOKE, MODULI=INSTANTANEOUS`` plus ``*VISCOELASTIC, TIME=PRONY`` with
  ``k_i = 0``: the bulk modulus does not relax). Abaqus reads this natively, no user code;
* ``<name>_umat.f90``: the same linear viscoelastic law as a small-strain Abaqus-interface
  ``UMAT`` for solvers without a native Prony model. CalculiX has none, and calls a user
  material through its small-strain Abaqus adapter when the material name starts with
  ``ABAQUS``; ``<name>_calculix.inp`` is the deck snippet with ``*DEPVAR``. The recursion is the
  exact exponential update of each shear branch for a strain that varies linearly within the
  increment, and the tangent is consistent with it. Six state variables per branch;
* ``<name>_twin.json``: the component twin itself (spring, Maxwell arms, slip elements, the
  bounded correction and its calibrated range), for multibody tools that model the bushing as a
  force element rather than as a meshed part.

When gfortran is on the path, :func:`verify_visco_umat_parity` compiles the UMAT and drives it
through a strain history next to a NumPy implementation of the same update, and the export
reports the largest stress and tangent differences. That checks the generated code at a
material point; it is not a run inside Abaqus or CalculiX, and not an experimental validation.

The card is amplitude matched (valid at the design amplitude and over the calibrated frequency
band) and holds for the assumed bushing geometry only; both are written into every file.
"""

from __future__ import annotations

import ctypes
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final

import numpy as np
from numpy.typing import NDArray

from piginot.elastomer.twin import RANGE_ALLOWANCE_REL

FloatArray = NDArray[np.float64]
BUSHING_EXPORT_SCHEMA: Final = "formamech.bushing-export-v1"
SCOPE: Final = (
    "Amplitude-matched linear viscoelastic card of a component twin calibrated on component "
    "tests, for an assumed geometry. The parity check compares the generated Fortran with "
    "FormaMech at a material point; it is not a run inside Abaqus or CalculiX and not an "
    "experimental validation."
)
_NAME_RE: Final = re.compile(r"[^A-Za-z0-9_]")


def _ident(name: str) -> str:
    stem = _NAME_RE.sub("_", name.strip()) or "bushing"
    if not stem[0].isalpha():
        stem = "m_" + stem
    return stem[:40]


def _d(v: float) -> str:
    return f"{v:.17e}".replace("e", "d")


def _card_values(
    card: Mapping[str, Any],
) -> tuple[float, list[float], list[float], float]:
    g_inf = float(card["shear_modulus_long_term_mpa"])
    g_i = [float(v) for v in card["prony_shear_moduli_mpa"]]
    taus = [float(v) for v in card["relaxation_times_s"]]
    bulk = float(card["bulk_modulus_mpa"])
    if len(g_i) != len(taus) or g_inf < 0.0 or bulk <= 0.0 or any(g < 0 for g in g_i):
        raise ValueError("the material card is inconsistent")
    if any(t <= 0.0 for t in taus):
        raise ValueError("relaxation times must be positive")
    return g_inf, g_i, taus, bulk


def _provenance_lines(card: Mapping[str, Any], prefix: str) -> list[str]:
    band = card.get("valid_frequencies_hz", [None, None])
    lines = [
        f"FormaMech bushing export ({BUSHING_EXPORT_SCHEMA})",
        str(card.get("kind", "linear viscoelastic")),
        f"design amplitude {card.get('design_amplitude_mm')} mm, valid {band[0]} to {band[1]} Hz",
        "units N, mm, s, MPa; holds for the assumed bushing geometry only",
    ]
    lines += textwrap.wrap(SCOPE, width=92)
    return [f"{prefix} {ln}" for ln in lines]


def _array_parameter(name: str, values: Sequence[float]) -> list[str]:
    """A ``real(dp), parameter`` array with one value per continuation line (132-column safe)."""
    lines = [f"  real(dp), parameter :: {name}({len(values)}) = (/ &"]
    for k, v in enumerate(values):
        lines.append(f"      {_d(v)}" + (", &" if k < len(values) - 1 else " /)"))
    return lines


def render_abaqus_material(card: Mapping[str, Any], *, name: str) -> str:
    """Native Abaqus keywords: neo-Hookean instantaneous moduli plus a shear Prony series."""
    g_inf, g_i, taus, bulk = _card_values(card)
    g0 = g_inf + sum(g_i)
    stem = _ident(name).upper()
    out = _provenance_lines(card, "**")
    out += [
        f"*MATERIAL, NAME={stem}",
        "*HYPERELASTIC, NEO HOOKE, MODULI=INSTANTANEOUS",
        f"{0.5 * g0:.9g}, {2.0 / bulk:.9g}",
    ]
    if g_i:
        out.append("*VISCOELASTIC, TIME=PRONY")
        out += [f"{g / g0:.9g}, 0., {t:.9g}" for g, t in zip(g_i, taus, strict=True)]
    return "\n".join(out) + "\n"


def render_visco_umat(card: Mapping[str, Any], *, name: str) -> str:
    """Free-form Fortran 90 small-strain ``UMAT`` of the linear viscoelastic card."""
    g_inf, g_i, taus, bulk = _card_values(card)
    n = len(g_i)
    gs = g_i if n else [0.0]
    ts = taus if n else [1.0]
    head = _provenance_lines(card, "!")
    head += [
        f"! material      : {_ident(name)}",
        "! law           : sigma = 2 G_inf dev(eps) + K tr(eps) I + sum_i h_i,",
        "!                 h_i(n+1) = exp(-dt/tau_i) h_i(n) + 2 G_i tau_i/dt (1 - exp(-dt/tau_i)) dev(d eps)",
        f"! state         : 6 per branch, NSTATV >= {6 * n} (*DEPVAR {6 * n})",
        "! elements      : 3D solids, small strain (NDI = 3, NSHR = 3); PROPS is not used",
        "",
    ]
    body = [
        "subroutine umat(stress, statev, ddsdde, sse, spd, scd, rpl, ddsddt, drplde, drpldt, &",
        "                stran, dstran, time, dtime, temp, dtemp, predef, dpred, cmname, ndi, &",
        "                nshr, ntens, nstatv, props, nprops, coords, drot, pnewdt, celent, &",
        "                dfgrd0, dfgrd1, noel, npt, layer, kspt, kstep, kinc)",
        "  implicit none",
        "  integer, parameter :: dp = kind(1.0d0)",
        f"  integer, parameter :: nbr = {n}",
        "  character(len=80) :: cmname",
        "  integer :: ndi, nshr, ntens, nstatv, nprops, noel, npt, layer, kspt, kstep, kinc",
        "  real(dp) :: stress(ntens), statev(nstatv), ddsdde(ntens, ntens), ddsddt(ntens)",
        "  real(dp) :: drplde(ntens), stran(ntens), dstran(ntens), time(2), predef(1), dpred(1)",
        "  real(dp) :: props(nprops), coords(3), drot(3, 3), dfgrd0(3, 3), dfgrd1(3, 3)",
        "  real(dp) :: sse, spd, scd, rpl, drpldt, dtime, temp, dtemp, pnewdt, celent",
        f"  real(dp), parameter :: g_inf = {_d(g_inf)}",
        f"  real(dp), parameter :: bulk = {_d(bulk)}",
        *_array_parameter("g_br", gs),
        *_array_parameter("tau_br", ts),
        "  real(dp) :: eps(6), de(6), edev(6), dedev(6), tr, dtr, a, b, g_eff, h(6)",
        "  integer :: i, k, j",
        "  if (ntens /= 6 .or. nstatv < 6 * nbr) then",
        "    pnewdt = 0.25_dp",
        "    return",
        "  end if",
        "  ! tensor strains (engineering shear halved), deviators",
        "  do k = 1, 6",
        "    eps(k) = stran(k) + dstran(k)",
        "    de(k) = dstran(k)",
        "  end do",
        "  do k = 4, 6",
        "    eps(k) = 0.5_dp * eps(k)",
        "    de(k) = 0.5_dp * de(k)",
        "  end do",
        "  tr = eps(1) + eps(2) + eps(3)",
        "  dtr = de(1) + de(2) + de(3)",
        "  edev = eps",
        "  dedev = de",
        "  do k = 1, 3",
        "    edev(k) = eps(k) - tr / 3.0_dp",
        "    dedev(k) = de(k) - dtr / 3.0_dp",
        "  end do",
        "  g_eff = g_inf",
        "  do k = 1, 6",
        "    stress(k) = 2.0_dp * g_inf * edev(k)",
        "  end do",
        "  do k = 1, 3",
        "    stress(k) = stress(k) + bulk * tr",
        "  end do",
        "  do i = 1, nbr",
        "    if (dtime > 0.0_dp) then",
        "      a = exp(-dtime / tau_br(i))",
        "      b = tau_br(i) / dtime * (1.0_dp - a)",
        "    else",
        "      a = 1.0_dp",
        "      b = 1.0_dp",
        "    end if",
        "    do k = 1, 6",
        "      h(k) = a * statev(6 * (i - 1) + k) + 2.0_dp * g_br(i) * b * dedev(k)",
        "      statev(6 * (i - 1) + k) = h(k)",
        "      stress(k) = stress(k) + h(k)",
        "    end do",
        "    g_eff = g_eff + g_br(i) * b",
        "  end do",
        "  ! consistent tangent: K 1 (x) 1 + 2 G_eff (I - 1/3 1 (x) 1), engineering shear columns",
        "  ddsdde = 0.0_dp",
        "  do k = 1, 3",
        "    do j = 1, 3",
        "      ddsdde(k, j) = bulk - 2.0_dp * g_eff / 3.0_dp",
        "    end do",
        "    ddsdde(k, k) = bulk + 4.0_dp * g_eff / 3.0_dp",
        "  end do",
        "  do k = 4, 6",
        "    ddsdde(k, k) = g_eff",
        "  end do",
        "end subroutine umat",
    ]
    return "\n".join(head + body) + "\n"


def render_calculix_snippet(
    card: Mapping[str, Any], *, name: str, source_name: str
) -> str:
    n = len(card["prony_shear_moduli_mpa"])
    stem = _ident(name).upper()
    lines = _provenance_lines(card, "**")
    lines += [
        "** CalculiX has no native viscoelastic material. It calls a user material through its",
        "** small-strain Abaqus adapter when the material name starts with ABAQUS. Compile",
        f"** {source_name} and link it ahead of the ccx archive so that it replaces the stub umat.f.",
        f"*MATERIAL, NAME=ABAQUS_{stem}",
        "*USER MATERIAL, CONSTANTS=1",
        "0.,",
        f"*DEPVAR\n{max(6 * n, 1)}",
    ]
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- reference and parity


def reference_visco_stress(
    card: Mapping[str, Any], strains: FloatArray, dt: float
) -> tuple[FloatArray, FloatArray]:
    """NumPy implementation of the UMAT update along a strain history (Voigt, engineering shear).

    Returns stresses ``(T, 6)`` and the tangent of the last step ``(6, 6)``.
    """
    g_inf, g_i, taus, bulk = _card_values(card)
    eps_v = np.asarray(strains, dtype=np.float64)
    h = np.zeros((len(g_i), 6))
    out = np.zeros_like(eps_v)
    prev = np.zeros(6)
    tangent = np.zeros((6, 6))
    for n_step in range(eps_v.shape[0]):
        e = eps_v[n_step].copy()
        de = e - prev
        e[3:] *= 0.5
        de[3:] *= 0.5
        tr, dtr = e[:3].sum(), de[:3].sum()
        ed, ded = e.copy(), de.copy()
        ed[:3] -= tr / 3.0
        ded[:3] -= dtr / 3.0
        s = 2.0 * g_inf * ed
        s[:3] += bulk * tr
        g_eff = g_inf
        for i, (g, t) in enumerate(zip(g_i, taus, strict=True)):
            a = math.exp(-dt / t) if dt > 0 else 1.0
            b = t / dt * (1.0 - a) if dt > 0 else 1.0
            h[i] = a * h[i] + 2.0 * g * b * ded
            s += h[i]
            g_eff += g * b
        out[n_step] = s
        prev = eps_v[n_step]
        tangent = np.zeros((6, 6))
        tangent[:3, :3] = bulk - 2.0 * g_eff / 3.0
        tangent[np.arange(3), np.arange(3)] = bulk + 4.0 * g_eff / 3.0
        tangent[np.arange(3, 6), np.arange(3, 6)] = g_eff
    return out, tangent


def _find_compiler() -> str | None:
    for candidate in ("gfortran", "ifx", "ifort"):
        path = shutil.which(candidate)
        if path:
            return path
    return None


def _call(
    lib: ctypes.CDLL,
    stress: FloatArray,
    statev: FloatArray,
    stran: FloatArray,
    dstran: FloatArray,
    dt: float,
) -> FloatArray:
    c_double, c_int = ctypes.c_double, ctypes.c_int
    ddsdde = np.zeros((6, 6), dtype=np.float64, order="F")
    zeros6 = [np.zeros(6) for _ in range(2)]
    time = np.zeros(2)
    one = np.zeros(1)
    coords = np.zeros(3)
    eye = np.asfortranarray(np.eye(3))
    scal = [c_double(0.0) for _ in range(5)]
    dtime, temp, dtemp, celent, pnewdt = (
        c_double(dt),
        c_double(0.0),
        c_double(0.0),
        c_double(1.0),
        c_double(1.0),
    )
    ints = [c_int(3), c_int(3), c_int(6), c_int(statev.size), c_int(1)]
    tail = [c_int(1) for _ in range(6)]
    cmname = ctypes.create_string_buffer(b"FORMAMECH".ljust(80))

    def ptr(a: FloatArray) -> Any:
        return a.ctypes.data_as(ctypes.POINTER(c_double))

    fn = lib.umat_
    fn.restype = None
    fn(
        ptr(stress), ptr(statev), ptr(ddsdde), *(ctypes.byref(v) for v in scal[:4]),
        ptr(zeros6[0]), ptr(zeros6[1]), ctypes.byref(scal[4]), ptr(stran), ptr(dstran),
        ptr(time), ctypes.byref(dtime), ctypes.byref(temp), ctypes.byref(dtemp), ptr(one),
        ptr(one), cmname, *(ctypes.byref(v) for v in ints), ptr(one), ptr(coords),
        ptr(eye), ctypes.byref(pnewdt), ctypes.byref(celent), ptr(eye), ptr(eye),
        *(ctypes.byref(v) for v in tail), ctypes.c_size_t(80),
    )  # fmt: skip
    return np.array(ddsdde)


def verify_visco_umat_parity(
    card: Mapping[str, Any], source: str, *, steps: int = 60
) -> dict[str, Any]:
    """Compile the UMAT and compare it with :func:`reference_visco_stress` along a strain path."""
    compiler = _find_compiler()
    if compiler is None:
        return {
            "status": "not_run",
            "reason": "no Fortran compiler (gfortran, ifx or ifort) was found",
        }
    _g, g_i, taus, _k = _card_values(card)
    rng = np.random.default_rng(7)
    t = np.arange(1, steps + 1)
    base = rng.normal(size=6) * 1.0e-2
    strains = np.outer(np.sin(2 * math.pi * t / 20.0), base) + 2.0e-3 * rng.normal(
        size=(steps, 6)
    )
    dt = float(min(taus) if taus else 1.0e-2)
    ref, tan_ref = reference_visco_stress(card, strains, dt)
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "umat.f90"
        lib_path = Path(tmp) / ("umat.dll" if sys.platform == "win32" else "umat.so")
        src.write_text(source, encoding="utf-8")
        flags = (
            ["-O2", "-shared"]
            if sys.platform == "win32"
            else ["-O2", "-fPIC", "-shared"]
        )
        build = subprocess.run(
            [compiler, *flags, str(src), "-o", str(lib_path)],
            capture_output=True, text=True, timeout=120, check=False,
        )  # fmt: skip
        if build.returncode != 0:
            return {
                "status": "failed",
                "reason": "compilation failed",
                "log": build.stderr[-2000:],
            }
        lib = ctypes.CDLL(str(lib_path))
        statev = np.zeros(max(6 * len(g_i), 1))
        prev = np.zeros(6)
        got = np.zeros_like(ref)
        tan: FloatArray = np.zeros((6, 6))
        for n in range(steps):
            stress = np.zeros(6)
            stran = prev.copy()
            dstran = strains[n] - prev
            tan = _call(lib, stress, statev, stran, dstran, dt)
            got[n] = stress
            prev = strains[n]
        if sys.platform == "win32":
            free = ctypes.WinDLL("kernel32").FreeLibrary
            free.argtypes = [ctypes.c_void_p]
            free(lib._handle)
        del lib
    scale = float(np.max(np.abs(ref))) or 1.0
    err_s = float(np.max(np.abs(got - ref))) / scale
    err_t = float(np.max(np.abs(tan - tan_ref))) / (
        float(np.max(np.abs(tan_ref))) or 1.0
    )
    ok = err_s < 1.0e-10 and err_t < 1.0e-10
    return {
        "status": "verified" if ok else "failed",
        "max_relative_stress_error": err_s,
        "max_relative_tangent_error": err_t,
        "n_steps": steps,
        "time_step_s": dt,
        "compiler": Path(compiler).name,
    }


def export_bushing(
    flagship: Mapping[str, Any],
    output_dir: Path,
    *,
    name: str = "bushing",
    verify: bool = True,
) -> dict[str, Any]:
    """Write the material cards, the UMAT and the twin card of a flagship result."""
    geometry = flagship.get("geometry")
    if not geometry or not geometry.get("material_card"):
        raise ValueError(
            "the flagship result has no material card: run it with a bushing geometry first"
        )
    card = dict(geometry["material_card"])
    stem = _ident(name)
    output_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, Path] = {
        "abaqus": output_dir / f"{stem}_abaqus.inp",
        "umat": output_dir / f"{stem}_umat.f90",
        "calculix": output_dir / f"{stem}_calculix.inp",
        "twin": output_dir / f"{stem}_twin.json",
    }
    source = render_visco_umat(card, name=stem)
    files["abaqus"].write_text(
        render_abaqus_material(card, name=stem), encoding="utf-8"
    )
    files["umat"].write_text(source, encoding="utf-8")
    files["calculix"].write_text(
        render_calculix_snippet(card, name=stem, source_name=files["umat"].name),
        encoding="utf-8",
    )
    designed = bool(geometry.get("designed"))
    twin_card = {
        "schema": BUSHING_EXPORT_SCHEMA,
        "kind": (
            "designed bushing: material card only, no component twin (the part has not been "
            "tested, so there is no force-element model calibrated on it)"
            if designed
            else "component twin (force element)"
        ),
        "twin": flagship.get("twin"),
        "range_rule": (
            None
            if designed
            else "apply twin.correction only inside twin.calibrated_range widened by "
            f"{100 * RANGE_ALLOWANCE_REL:g} % at each bound; outside, use twin.physics alone"
        ),
        "claim": flagship.get("claim"),
        "data": flagship.get("data"),
        "material_card": card,
        "geometry": geometry.get("parameters"),
        "units": {"force": "N", "displacement": "mm", "time": "s", "stress": "MPa"},
    }
    files["twin"].write_text(json.dumps(twin_card, indent=2), encoding="utf-8")
    parity: dict[str, Any] = (
        verify_visco_umat_parity(card, source)
        if verify
        else {"status": "not_run", "reason": "verify=false"}
    )
    return {
        "schema": BUSHING_EXPORT_SCHEMA,
        "name": stem,
        "files": {k: str(v) for k, v in files.items()},
        "parity": parity,
        "design_amplitude_mm": card.get("design_amplitude_mm"),
        "valid_frequencies_hz": card.get("valid_frequencies_hz"),
        "n_branches": len(card.get("prony_shear_moduli_mpa", [])),
        "scope": SCOPE,
    }


__all__: Sequence[str] = (
    "BUSHING_EXPORT_SCHEMA",
    "SCOPE",
    "export_bushing",
    "reference_visco_stress",
    "render_abaqus_material",
    "render_calculix_snippet",
    "render_visco_umat",
    "verify_visco_umat_parity",
)
