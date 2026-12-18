"""Distilling a surrogate into the C99 edge runtime: fit, margin, guard, refusals, parity, latency."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pytest

from piginot.contracts.canonical import canonical_json_bytes
from piginot.export import c99_edge_distill as edge
from piginot.export.c99_codegen import C99ParityReport, evaluate_c99_spec_reference
from piginot.export.c99_edge_distill import (
    EDGE_EXPORT_SCHEMA,
    C99ParityError,
    distill_surrogate_to_c99,
    fit_distilled_head,
    halton_box,
)

_PARAMS = [("a", 10.0, 20.0), ("b", 1.0, 3.0)]
_HAS_CC = shutil.which("gcc") is not None or shutil.which("clang") is not None


def _stress(p: Mapping[str, float]) -> float:
    return 50.0 + 2.0 * p["a"] - 8.0 * p["b"] + 0.3 * p["a"] * p["b"]


def _disp(p: Mapping[str, float]) -> float:
    return 0.02 * p["a"] / p["b"]


def _smooth(p: Mapping[str, float]) -> dict[str, float | str | None]:
    return {"peak_von_mises_mpa": _stress(p), "max_displacement_mm": _disp(p)}


def _refuses_corner(p: Mapping[str, float]) -> dict[str, float | str | None]:
    # A surrogate that refuses the high corner of the box, as an OOD detector would.
    if p["a"] > 17.0 and p["b"] > 2.4:
        return {"refusal_reason": "OOD refused: Mahalanobis distance > 1.25"}
    return _smooth(p)


def _run(tmp_path: Path, predict=_smooth, **kw: object) -> dict[str, object]:  # type: ignore[no-untyped-def]
    args: dict[str, object] = {
        "parameters": _PARAMS,
        "outputs": ["peak_von_mises_mpa", "max_displacement_mm"],
        "parameter_units": {"a": "mm", "b": "mm"},
        "output_dir": tmp_path / "out",
        "name": "probe",
        "samples": 64,
        "calibration": 40,
        "guard_limit": 90.0,
    }
    args.update(kw)
    return distill_surrogate_to_c99(predict, **args)  # type: ignore[arg-type]


def test_halton_points_fill_the_box_without_repeats() -> None:
    lo, hi = np.array([0.0, -1.0, 5.0]), np.array([1.0, 1.0, 6.0])
    pts = halton_box(50, lo, hi)
    assert pts.shape == (50, 3)
    assert np.all(pts >= lo) and np.all(pts <= hi)
    assert len({tuple(r) for r in np.round(pts, 12)}) == 50


def test_distilled_head_bounds_the_surrogate_with_units(tmp_path: Path) -> None:
    m = _run(tmp_path)
    assert m["schema"] == EDGE_EXPORT_SCHEMA
    d = m["distillation"]
    assert isinstance(d, dict)
    assert d["training_designs"] == 64 and d["training_refused"] == 0
    assert d["calibration_designs"] == 40
    assert d["train_rmse_standardised"] < 0.02
    margins = {x["output"]: x for x in d["margin"]}
    assert margins["peak_von_mises_mpa"]["unit"] == "MPa"
    assert margins["max_displacement_mm"]["unit"] == "mm"
    # A smooth function is fitted well: the margin is a small fraction of the output range.
    assert 0.0 < margins["peak_von_mises_mpa"]["value"] < 0.02 * 40.0
    inputs = m["inputs"]
    assert isinstance(inputs, list)
    assert inputs[0] == {"name": "a", "lower": 10.0, "upper": 20.0, "unit": "mm"}
    assert m["claim_level"] == "NOT_VERIFIED"


def _table(xs: np.ndarray) -> np.ndarray:
    return np.array(
        [[_stress({"a": a, "b": b}), _disp({"a": a, "b": b})] for a, b in xs]
    )


def test_the_margin_covers_fresh_designs_at_the_stated_rate() -> None:
    lo, hi = np.array([10.0, 1.0]), np.array([20.0, 3.0])
    rng = np.random.default_rng(7)
    x_tr = halton_box(48, lo, hi)
    x_cal = lo + rng.random((80, 2)) * (hi - lo)
    head = fit_distilled_head(
        x_tr,
        _table(x_tr),
        x_cal,
        _table(x_cal),
        center=0.5 * (lo + hi),
        scale=0.5 * (hi - lo),
        ood_radius=math.sqrt(2.0),
        input_names=["a", "b"],
        output_names=["peak_von_mises_mpa", "max_displacement_mm"],
        hidden=8,
        coverage=0.9,
    )
    assert head.calibration_count == 80
    xs = lo + np.random.default_rng(123).random((500, 2)) * (hi - lo)
    truth = _table(xs)
    covered = 0
    for x, t in zip(xs, truth, strict=True):
        y, y_up, _jac, ood = evaluate_c99_spec_reference(head.spec, x)
        covered += int(np.all(np.abs(t - y) <= (y_up - y) + 1e-12))
        assert ood <= math.sqrt(2.0) + 1e-12
    # Split-conformal coverage holds on average over calibration draws; leave room for noise.
    assert covered / len(xs) >= 0.85
    # The C's outputs are in physical units: the scaling was folded into the last layer.
    y0, _, _, _ = evaluate_c99_spec_reference(head.spec, np.array([15.0, 2.0]))
    assert y0[0] == pytest.approx(_stress({"a": 15.0, "b": 2.0}), abs=0.5)


def test_refusals_are_counted_with_reasons_and_the_guard_is_honest(
    tmp_path: Path,
) -> None:
    m = _run(tmp_path, predict=_refuses_corner)
    d, g = m["distillation"], m["guard"]
    assert isinstance(d, dict) and isinstance(g, dict)
    refused = d["training_refused"] + d["calibration_refused"]
    assert refused > 0
    assert g["surrogate_refused"] == refused
    assert g["refusal_reasons"] == {"OOD refused": refused}
    # The C guard is a ball, so it cannot cut the corner off; the designs it lets through are named.
    assert 0 < g["refused_admitted_by_guard"] <= refused
    warnings = m["warnings"]
    assert isinstance(warnings, list)
    assert any(
        "the C answers there where the surrogate would not" in w for w in warnings
    )


def test_a_surrogate_that_refuses_almost_everything_is_refused(tmp_path: Path) -> None:
    def mostly_refused(p: Mapping[str, float]) -> dict[str, float | str | None]:
        return (
            _smooth(p) if p["a"] < 10.5 else {"refusal_reason": "topology refused: x"}
        )

    with pytest.raises(ValueError, match="too few to distil"):
        _run(tmp_path, predict=mostly_refused)


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        ({"outputs": []}, "at least one output"),
        ({"outputs": ["stress"]}, "unknown outputs"),
        ({"outputs": ["volume_mm3", "volume_mm3"]}, "distinct"),
        ({"samples": 8}, "samples"),
        ({"calibration": 5}, "calibration"),
        ({"hidden": 2}, "hidden"),
        ({"guard_limit": math.inf}, "finite"),
    ],
)
def test_bad_arguments_are_refused(
    tmp_path: Path, kw: dict[str, object], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        _run(tmp_path, **kw)


def test_manifest_hash_is_reproducible_and_written(tmp_path: Path) -> None:
    a = _run(tmp_path / "a", measure_latency=False)
    b = _run(tmp_path / "b", measure_latency=False)
    assert a["manifest_sha256"] == b["manifest_sha256"]
    on_disk = json.loads((tmp_path / "a" / "out" / "probe.edge.json").read_text())
    body = {k: v for k, v in on_disk.items() if k not in ("latency", "manifest_sha256")}
    assert (
        hashlib.sha256(canonical_json_bytes(body)).hexdigest() == a["manifest_sha256"]
    )
    assert on_disk["latency"] == {"measured": False, "reason": "not requested"}
    assert any("not measured: not requested" in w for w in on_disk["warnings"])
    names = {f["path"] for f in on_disk["files"]}
    assert {"c99/probe.h", "c99/probe.c", "efmi/manifest.xml"} <= names
    assert on_disk["runtime"]["zero_heap_verified"] is True
    assert on_disk["guard"]["active"] is True and on_disk["guard"]["limit"] == 90.0


@pytest.mark.skipif(not _HAS_CC, reason="needs gcc or clang")
def test_parity_and_latency_are_measured_with_a_compiler(tmp_path: Path) -> None:
    m = _run(tmp_path)
    parity, lat = m["parity"], m["latency"]
    assert isinstance(parity, dict) and isinstance(lat, dict)
    assert parity["passed"] is True
    # The compiler is named as found on the path: "gcc.EXE" on Windows.
    assert Path(str(parity["native_compiler_used"])).stem.lower() in ("gcc", "clang")
    assert parity["max_abs_error"] <= 1e-8
    assert lat["measured"] is True
    for key in ("eval", "eval_and_filter"):
        t = lat[key]
        assert 0.0 < t["min_us"] <= t["median_us"] <= t["p99_us"] < 1.0e4
    assert lat["flags"] == ["-std=c99", "-O2", "-Wall", "-Wextra"]
    assert lat["compiler"].lower() in ("gcc", "clang")
    # The benchmark executable is removed; its source stays so the user can time the target.
    out = tmp_path / "out" / "c99"
    assert (out / "bench.c").is_file()
    assert not any(p.name in ("bench", "bench.exe") for p in out.iterdir())


def test_without_a_compiler_latency_says_why(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(edge.shutil, "which", lambda _name: None)
    m = _run(tmp_path, efmi=False)
    lat = m["latency"]
    assert isinstance(lat, dict)
    assert lat["measured"] is False
    assert "no C compiler" in lat["reason"]
    assert m["efmi"] is None


def test_a_c_file_that_does_not_match_is_refused_and_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def mismatch(*_args: object, **kw: object) -> C99ParityReport:
        return C99ParityReport(
            passed=False,
            max_abs_error=0.5,
            max_rel_error=0.1,
            max_jacobian_error=0.2,
            tolerance=float(kw["tolerance"]),  # type: ignore[arg-type]
            samples_checked=32,
            native_compiler_used="gcc",
            receipt_sha256="0" * 64,
        )

    monkeypatch.setattr(edge, "verify_c99_parity", mismatch)
    with pytest.raises(C99ParityError, match="does not match the distilled network"):
        _run(tmp_path)
    assert not (tmp_path / "out" / "c99").exists()
    assert not (tmp_path / "out" / "probe.edge.json").exists()
