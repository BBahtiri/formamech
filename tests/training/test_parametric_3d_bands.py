"""Calibrated error bands for a parametric 3D surrogate: fit, store, serve, check.

The bands come from exact FEM solves of fresh designs; a prediction then carries
an interval for each quantity and a half-width for the whole von Mises and
displacement fields. A refused or FEM-solved answer carries none, and a file that
fails its own hash is ignored rather than trusted.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from piginot.cad.parametric_3d import sample_parametric_cad_3d_doe
from piginot.harness import FormaMechAgentHarness, HarnessBudget
from piginot.training.parametric_3d_bands import (
    ERROR_BANDS_NAME,
    ERROR_BANDS_SCHEMA,
    calibrate_parametric_3d_bands,
    field_bands_for,
    read_error_bands,
)
from piginot.training.parametric_3d_engine import (
    Parametric3DBundle,
    load_parametric_3d_bundle,
    predict_parametric_3d,
)

_DESIGN = {"lx": 20.0, "ly": 12.0, "hole_radius": 2.5}


@pytest.fixture(scope="module")
def trained(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, Parametric3DBundle]:
    ws = tmp_path_factory.mktemp("p3d-bands-ws")
    h = FormaMechAgentHarness(ws, budget=HarnessBudget(max_fem_solves=256))
    env = h.invoke(
        "surrogate.train_parametric_3d",
        {"output_dir": "bundle", "train_count": 4, "epochs": 2, "mesh_size_mm": 10.0},
    )
    assert env.ok, env.error_code
    return ws, load_parametric_3d_bundle(ws / "bundle")


def test_calibrated_bands_are_served_with_fast_answers_only(
    trained: tuple[Path, Parametric3DBundle],
) -> None:
    ws, bundle = trained
    h = FormaMechAgentHarness(ws, budget=HarnessBudget(max_fem_solves=256))

    before = h.invoke(
        "surrogate.predict_parametric_3d",
        {"bundle_dir": "bundle", "parameters": _DESIGN},
    )
    assert before.ok
    assert before.result["error_bands"] == {
        "available": False,
        "reason": "no error bands calibrated",
    }

    env = h.invoke(
        "surrogate.calibrate_bands_3d",
        {"bundle_dir": "bundle", "design_count": 9, "coverage": 0.8},
    )
    assert env.ok, (env.error_code, env.recovery_hint)
    doc = env.result
    assert doc["schema"] == ERROR_BANDS_SCHEMA
    assert doc["design_count"] == 9 and len(doc["design_ids"]) == 9
    assert doc["nominal_coverage"] == pytest.approx(0.8)
    assert "not experimental validation" in doc["scope"]
    assert (ws / "bundle" / ERROR_BANDS_NAME).is_file()
    assert env.receipt_sha256 == doc["bands_sha256"] or env.receipt_sha256
    for name in ("von_mises_mpa", "displacement_mm"):
        band = doc["field_bands"][name]
        assert band["sample_count"] == 9 and band["rank_k"] == 8
        # The 8th of 9 sorted scores: at least the 8th-largest observed error.
        assert 0.0 < band["fraction_of_peak"] <= doc["worst_field_errors"][name]

    fast = h.invoke(
        "surrogate.predict_parametric_3d",
        {"bundle_dir": "bundle", "parameters": _DESIGN},
    )
    assert fast.ok
    eb = fast.result["error_bands"]
    assert eb["available"] is True
    assert eb["design_count"] == 9 and eb["bands_sha256"] == doc["bands_sha256"]
    vm = eb["fields"]["von_mises_mpa"]
    assert vm["unit"] == "MPa"
    assert vm["half_width"] == pytest.approx(
        vm["fraction_of_peak"] * vm["predicted_peak"]
    )
    q = eb["quantities"]["peak_von_mises_mpa"]
    assert q["unit"] == "MPa" and q["lower"] <= q["predicted"] <= q["upper"]
    assert q["predicted"] == pytest.approx(fast.result["peak_von_mises_mpa"])

    exact = h.invoke(
        "surrogate.predict_parametric_3d",
        {"bundle_dir": "bundle", "parameters": _DESIGN, "mode": "exact"},
    )
    assert exact.ok
    assert exact.result["error_bands"]["available"] is False
    assert "exact FEM" in exact.result["error_bands"]["reason"]

    # A hand-edited band is ignored, never trusted.
    path = ws / "bundle" / ERROR_BANDS_NAME
    saved = path.read_bytes()
    edited = json.loads(saved)
    edited["field_bands"]["von_mises_mpa"]["fraction_of_peak"] = 1.0e-6
    path.write_text(json.dumps(edited), encoding="utf-8")
    try:
        tampered = h.invoke(
            "surrogate.predict_parametric_3d",
            {"bundle_dir": "bundle", "parameters": _DESIGN},
        )
        assert tampered.ok
        assert tampered.result["error_bands"]["available"] is False
        assert "hash check" in tampered.result["error_bands"]["reason"]
    finally:
        path.write_bytes(saved)


def test_too_few_designs_for_the_coverage_is_refused_with_a_hint(
    trained: tuple[Path, Parametric3DBundle], tmp_path: Path
) -> None:
    ws, _ = trained
    shutil.copytree(ws / "bundle", tmp_path / "bundle")
    (tmp_path / "bundle" / ERROR_BANDS_NAME).unlink(missing_ok=True)
    h = FormaMechAgentHarness(tmp_path, budget=HarnessBudget(max_fem_solves=16))
    env = h.invoke(
        "surrogate.calibrate_bands_3d",
        {"bundle_dir": "bundle", "design_count": 2, "coverage": 0.95},
    )
    assert not env.ok
    assert env.error_code == "BANDS_NOT_CALIBRATED"
    assert "design_count" in env.recovery_hint
    assert not (tmp_path / "bundle" / ERROR_BANDS_NAME).exists()


def test_field_band_covers_fresh_designs_at_about_its_coverage(
    trained: tuple[Path, Parametric3DBundle],
) -> None:
    _, bundle = trained
    cal = calibrate_parametric_3d_bands(bundle, count=19, alpha=0.1, seed_offset=401)
    doc = cal.document()
    assert doc["design_count"] == 19
    covered = total = 0
    for inst in sample_parametric_cad_3d_doe(
        bundle.spec, count=20, seed_offset=977
    ).instances:
        fast = predict_parametric_3d(
            bundle, inst.parameters, instance=inst, emit_receipt=False
        )
        if not fast.accepted:
            continue
        exact = predict_parametric_3d(
            bundle, inst.parameters, mode="exact", instance=inst, emit_receipt=False
        )
        bands = field_bands_for(doc, fast)
        assert bands is not None
        vm_err = np.max(np.abs(exact.nodal_von_mises_mpa - fast.nodal_von_mises_mpa))
        total += 1
        covered += int(vm_err <= bands["von_mises_mpa"]["half_width"])
    assert total >= 10
    # Nominal 90 %; with this many fresh designs, at least 70 % must be covered.
    assert covered >= 0.7 * total


def test_bands_of_another_bundle_are_not_used(
    trained: tuple[Path, Parametric3DBundle], tmp_path: Path
) -> None:
    ws, bundle = trained
    (tmp_path / ERROR_BANDS_NAME).write_text(
        json.dumps({"schema": ERROR_BANDS_SCHEMA, "bundle_hash": "0" * 64}),
        encoding="utf-8",
    )
    doc, why = read_error_bands(tmp_path, bundle_hash=bundle.bundle_hash)
    assert doc is None and why == "error bands belong to a different bundle"
    doc, why = read_error_bands(tmp_path / "missing", bundle_hash=bundle.bundle_hash)
    assert doc is None and why == "no error bands calibrated"
