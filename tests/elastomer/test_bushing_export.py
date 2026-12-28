"""Bushing material export: Abaqus Prony card, small-strain UMAT and its parity check."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from piginot.export.bushing_export import (
    export_bushing,
    reference_visco_stress,
    render_abaqus_material,
    render_visco_umat,
    verify_visco_umat_parity,
)

CARD = {
    "kind": "amplitude-matched linear viscoelastic (Prony series in shear, elastic bulk)",
    "design_amplitude_mm": 0.1,
    "valid_frequencies_hz": [2.0, 100.0],
    "shear_modulus_long_term_mpa": 1.5,
    "prony_shear_moduli_mpa": [0.4, 0.3, 0.2],
    "relaxation_times_s": [1.0e-3, 1.0e-2, 1.0e-1],
    "bulk_modulus_mpa": 1000.0,
}


def test_abaqus_card_uses_ratios_of_the_instantaneous_modulus() -> None:
    text = render_abaqus_material(CARD, name="mount 1")
    assert "*MATERIAL, NAME=MOUNT_1" in text
    assert "*VISCOELASTIC, TIME=PRONY" in text
    g0 = 1.5 + 0.9
    lines = text.splitlines()
    i = lines.index("*HYPERELASTIC, NEO HOOKE, MODULI=INSTANTANEOUS")
    c10, d1 = (float(v) for v in lines[i + 1].split(","))
    assert c10 == pytest.approx(g0 / 2)
    assert d1 == pytest.approx(2.0 / 1000.0)
    g1 = float(lines[i + 3].split(",")[0])
    assert g1 == pytest.approx(0.4 / g0)


def test_umat_source_fits_fortran_line_limits() -> None:
    src = render_visco_umat(
        {
            **CARD,
            "prony_shear_moduli_mpa": [0.1] * 12,
            "relaxation_times_s": list(np.logspace(-4, 1, 12)),
        },
        name="m",
    )
    assert max(len(line) for line in src.splitlines()) <= 132
    assert "*DEPVAR 72" in src


def test_reference_update_reproduces_the_complex_modulus() -> None:
    # Steady harmonic shear: the exact exponential recursion gives G*(w) = G_inf + sum G_i iwt/(1+iwt).
    f = 20.0
    n_per_cycle = 400
    dt = 1.0 / (f * n_per_cycle)
    t = np.arange(1, 8 * n_per_cycle + 1) * dt
    gamma = 1.0e-3 * np.sin(2 * math.pi * f * t)
    strains = np.zeros((t.size, 6))
    strains[:, 3] = gamma  # engineering shear
    stress, tangent = reference_visco_stress(CARD, strains, dt)
    last = slice(-n_per_cycle, None)
    ph = 2 * math.pi * f * t[last]
    s = stress[last, 3]
    g_re = 2 * float(np.mean(s * np.sin(ph))) / 1.0e-3
    g_im = 2 * float(np.mean(s * np.cos(ph))) / 1.0e-3
    w = 2 * math.pi * f
    g_star = 1.5 + sum(
        g * 1j * w * tau / (1 + 1j * w * tau)
        for g, tau in zip(
            CARD["prony_shear_moduli_mpa"], CARD["relaxation_times_s"], strict=True
        )
    )
    assert g_re == pytest.approx(g_star.real, rel=2e-3)
    assert g_im == pytest.approx(g_star.imag, rel=2e-2)
    assert tangent[3, 3] > 1.5


def test_parity_with_the_compiled_umat() -> None:
    report = verify_visco_umat_parity(CARD, render_visco_umat(CARD, name="m"))
    if report["status"] == "not_run":
        pytest.skip(report["reason"])
    assert report["status"] == "verified", report
    assert report["max_relative_stress_error"] < 1e-10


def test_export_writes_every_file(tmp_path: Path) -> None:
    flagship = {
        "twin": {"schema": "x"},
        "claim": {"level": "calibrated-and-held-out"},
        "geometry": {"material_card": CARD, "parameters": {}},
    }
    report = export_bushing(flagship, tmp_path, name="b", verify=False)
    for path in report["files"].values():
        assert Path(path).is_file()
    assert report["parity"]["status"] == "not_run"
    twin_card = json.loads(Path(report["files"]["twin"]).read_text(encoding="utf-8"))
    assert "widened by 2 % at each bound" in twin_card["range_rule"]
    with pytest.raises(ValueError, match="material card"):
        export_bushing({"geometry": None}, tmp_path)
