"""Gate G1 on synthetic twins: readings made on a fine mesh, explained on a coarse one.

Making the readings with a finer mesh than the reconstruction keeps the test honest:
the model that explains the readings is not the one that made them, as with a real
part.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

import numpy as np
import pytest

from piginot.geometry.mesh3d import make_brick_tet10_mesh
from piginot.identify.contracts import (
    IDENTIFICATION_REPORT_SCHEMA,
    IdentificationVerdict,
    ObservationError,
    SensorObservation,
    SensorReading,
    identification_receipt,
)
from piginot.identify.response import (
    LinearPartModel,
    LoadColumn,
    build_sensor_operator,
)
from piginot.identify.sensor_twin import (
    TwinSettings,
    enumerate_hypotheses,
    place_sensors,
    reconstruct,
    simulate_readings,
)

E_STEEL = 210_000.0
NU = 0.3
TIP = tuple(LoadColumn("x_max", "force", c) for c in "xyz")
CANDIDATES = ("x_max", "z_max", "y_max")


@pytest.fixture(scope="module")
def beams() -> tuple[LinearPartModel, LinearPartModel]:
    fine = make_brick_tet10_mesh(100.0, 10.0, 10.0, nx=40, ny=4, nz=4)
    coarse = make_brick_tet10_mesh(100.0, 10.0, 10.0, nx=20, ny=2, nz=2)
    return (
        LinearPartModel(fine, E_STEEL, NU, ("x_min",)),
        LinearPartModel(coarse, E_STEEL, NU, ("x_min",)),
    )


def _observe(
    fine: LinearPartModel,
    readings: Sequence[SensorReading],
    columns: Sequence[LoadColumn],
    amplitudes: Sequence[float],
    *,
    sigma: float,
    seed: int,
) -> SensorObservation:
    clean = simulate_readings(
        fine, build_sensor_operator(fine.mesh, readings), columns, amplitudes
    )
    rng = np.random.default_rng(seed)
    noisy = clean + rng.normal(scale=sigma, size=clean.size)
    return SensorObservation(
        readings=tuple(
            dataclasses.replace(r, value=float(v), sigma=sigma)
            for r, v in zip(readings, noisy, strict=True)
        ),
        source={"name": "synthetic"},
    )


def _run(
    coarse: LinearPartModel,
    obs: SensorObservation,
    candidates: Sequence[str] = CANDIDATES,
    supports: Sequence[Sequence[str]] = (("x_min",),),
    models: Sequence[LinearPartModel] | None = None,
    allowable: float = 355.0,
    max_faces: int = 2,
) -> dict:  # type: ignore[type-arg]
    hyps = enumerate_hypotheses(supports, candidates, max_faces=max_faces)
    return reconstruct(
        models or [coarse],
        build_sensor_operator(coarse.mesh, obs.readings),
        obs,
        hyps,
        allowable_von_mises_mpa=allowable,
        settings=TwinSettings(draws=120),
    ).report


def test_tip_force_is_identified_with_honest_bands(beams) -> None:  # type: ignore[no-untyped-def]
    fine, coarse = beams
    truth = np.array([30.0, 60.0, -300.0])
    layout = place_sensors(
        coarse, TIP, truth, count=12, exclude_faces=("x_min", "x_max"), seed=2
    )
    inside = 0
    total = 0
    for seed in range(12):
        report = _run(
            coarse, _observe(fine, layout, TIP, truth, sigma=2.0e-6, seed=100 + seed)
        )
        assert report["verdict"] == "IDENTIFIED", report["reasons"]
        load = report["estimate"]["loads"][0]
        assert load["face_tag"] == "x_max" and load["kind"] == "force"
        # The vertical load, the one that matters for the stress, within 1.5 %.
        assert abs(load["force_n"][2] - truth[2]) < 0.015 * abs(truth[2])
        for k in range(3):
            lo, hi = load["force_90_n"][k]
            inside += int(lo <= truth[k] <= hi)
            total += 1
    # 90 % bands should hold the truth about nine times in ten; allow sampling noise.
    assert inside / total >= 0.75


def test_report_follows_the_contract(beams) -> None:  # type: ignore[no-untyped-def]
    fine, coarse = beams
    truth = (0.0, 0.0, -200.0)
    layout = place_sensors(
        coarse, TIP, truth, count=10, exclude_faces=("x_min", "x_max"), seed=1
    )
    report = _run(coarse, _observe(fine, layout, TIP, truth, sigma=2.0e-6, seed=0))
    assert report["schema"] == IDENTIFICATION_REPORT_SCHEMA
    assert report["experimental_validation"] is False
    assert report["receipt_sha256"] == identification_receipt(report)
    assert (
        report["observation"]["noise"]["strain"]["source"]
        == "stated in the sensor file"
    )
    assert report["selected"] == next(
        c["hypothesis_id"] for c in report["candidates"] if c["selected"]
    )
    peak = report["estimate"]["peak_von_mises_mpa"]
    assert peak["p05"] <= peak["mean"] <= peak["p95"]


def test_pressure_on_the_top_face_is_the_simplest_explanation(beams) -> None:  # type: ignore[no-untyped-def]
    fine, coarse = beams
    cols = (LoadColumn("z_max", "pressure"),)
    layout = place_sensors(
        coarse, cols, (0.2,), count=12, exclude_faces=("x_min", "z_max"), seed=4
    )
    report = _run(coarse, _observe(fine, layout, cols, (0.2,), sigma=2.0e-6, seed=3))
    assert report["verdict"] == "IDENTIFIED", report["reasons"]
    (load,) = report["estimate"]["loads"]
    assert load["face_tag"] == "z_max" and load["kind"] == "pressure"
    assert abs(load["pressure_mpa"] - 0.2) < 0.01


def test_sensors_on_one_line_cannot_see_a_sideways_load(beams) -> None:  # type: ignore[no-untyped-def]
    fine, coarse = beams
    truth = (10.0, 40.0, -200.0)
    line = tuple(
        SensorReading(
            f"T{i}", "strain", (x, 5.0, 10.0), (1.0, 0.0, 0.0), 0.0, gauge_length_mm=5.0
        )
        for i, x in enumerate((15.0, 30.0, 45.0, 60.0, 75.0, 90.0))
    )
    report = _run(coarse, _observe(fine, line, TIP, truth, sigma=2.0e-6, seed=5))
    assert report["verdict"] == "REFUSED"
    reasons = " ".join(report["reasons"])
    assert "a force on x_max" in reasons and "y component" in reasons
    assert "add sensors" in reasons


def test_too_few_readings_are_refused(beams) -> None:  # type: ignore[no-untyped-def]
    fine, coarse = beams
    truth = (0.0, 40.0, -200.0)
    layout = place_sensors(
        coarse, TIP, truth, count=4, exclude_faces=("x_min", "x_max"), seed=3
    )
    report = _run(
        coarse,
        _observe(fine, layout, TIP, truth, sigma=2.0e-6, seed=6),
        candidates=("x_max",),
    )
    assert report["verdict"] == "REFUSED"
    assert "too few" in " ".join(report["reasons"]) or "cannot fix" in " ".join(
        report["reasons"]
    )


def test_gauges_on_the_clamped_face_see_nothing(beams) -> None:  # type: ignore[no-untyped-def]
    fine, coarse = beams
    on_clamp = tuple(
        SensorReading(f"C{i}", "displacement", (0.0, y, z), (0.0, 0.0, 1.0), 0.0)
        for i, (y, z) in enumerate(
            ((2.0, 2.0), (8.0, 2.0), (2.0, 8.0), (8.0, 8.0), (5.0, 5.0), (5.0, 2.0))
        )
    )
    report = _run(
        coarse,
        _observe(fine, on_clamp, TIP, (0.0, 0.0, -200.0), sigma=1.0e-4, seed=7),
        candidates=("x_max",),
    )
    assert report["verdict"] == "REFUSED"


def test_two_faces_that_explain_the_readings_equally_are_ambiguous(beams) -> None:  # type: ignore[no-untyped-def]
    fine, coarse = beams
    cols = (LoadColumn("y_max", "pressure"),)
    layout = place_sensors(
        coarse, cols, (0.05,), count=10, exclude_faces=("x_min",), seed=1
    )
    report = _run(
        coarse,
        _observe(fine, layout, cols, (0.05,), sigma=2.0e-6, seed=8),
        candidates=("y_max", "y_min"),
        max_faces=1,
    )
    assert report["verdict"] == "AMBIGUOUS"
    assert any("peak von Mises" in w for w in report["warnings"])
    assert len(report["estimate"]["peak_von_mises_of_equal_explanations_mpa"]) == 2


def test_a_wrong_support_does_not_explain_the_readings(beams) -> None:  # type: ignore[no-untyped-def]
    fine, coarse = beams
    truth = (0.0, 40.0, -200.0)
    layout = place_sensors(
        coarse, TIP, truth, count=12, exclude_faces=("x_min", "x_max"), seed=2
    )
    obs = _observe(fine, layout, TIP, truth, sigma=2.0e-6, seed=9)
    wrong = LinearPartModel(coarse.mesh, E_STEEL, NU, ("z_min",))
    report = _run(
        coarse,
        obs,
        candidates=("x_max", "z_max"),
        supports=(("z_min",),),
        models=[wrong],
    )
    assert report["verdict"] == "REFUSED"
    assert "held-out" in " ".join(report["reasons"])


def test_alternative_supports_are_ranked_too(beams) -> None:  # type: ignore[no-untyped-def]
    fine, coarse = beams
    truth = (0.0, 40.0, -200.0)
    layout = place_sensors(
        coarse, TIP, truth, count=12, exclude_faces=("x_min", "x_max"), seed=2
    )
    obs = _observe(fine, layout, TIP, truth, sigma=2.0e-6, seed=10)
    other = LinearPartModel(coarse.mesh, E_STEEL, NU, ("x_min", "z_min"))
    report = _run(
        coarse,
        obs,
        candidates=("x_max",),
        supports=(("x_min",), ("x_min", "z_min")),
        models=[coarse, other],
    )
    assert report["verdict"] == "IDENTIFIED"
    chosen = next(c for c in report["candidates"] if c["selected"])
    assert chosen["clamped_faces"] == ["x_min"]


def test_overload_beyond_yield_is_refused(beams) -> None:  # type: ignore[no-untyped-def]
    fine, coarse = beams
    truth = (0.0, 0.0, -1500.0)
    layout = place_sensors(
        coarse, TIP, truth, count=10, exclude_faces=("x_min", "x_max"), seed=1
    )
    report = _run(
        coarse,
        _observe(fine, layout, TIP, truth, sigma=2.0e-6, seed=11),
        candidates=("x_max",),
    )
    assert report["verdict"] == "REFUSED"
    assert "yielded" in " ".join(report["reasons"])


def test_unstated_noise_is_estimated_and_said_so(beams) -> None:  # type: ignore[no-untyped-def]
    fine, coarse = beams
    truth = (0.0, 40.0, -200.0)
    layout = place_sensors(
        coarse, TIP, truth, count=14, exclude_faces=("x_min", "x_max"), seed=2
    )
    obs = _observe(fine, layout, TIP, truth, sigma=2.0e-6, seed=12)
    bare = SensorObservation(
        readings=tuple(dataclasses.replace(r, sigma=None) for r in obs.readings),
        source={},
    )
    report = _run(coarse, bare, candidates=("x_max",))
    assert (
        "estimated from the residual"
        in report["observation"]["noise"]["strain"]["source"]
    )
    assert report["verdict"] in {"IDENTIFIED", "REFUSED"}


def test_placement_keeps_gauges_on_the_part(beams) -> None:  # type: ignore[no-untyped-def]
    _, coarse = beams
    layout = place_sensors(
        coarse,
        TIP,
        (0.0, 0.0, -100.0),
        count=20,
        exclude_faces=("x_min",),
        gauge_length_mm=5.0,
        seed=0,
    )
    op = build_sensor_operator(coarse.mesh, layout)
    # Every gauge lies whole on the part: all five of its points are found.
    assert all(n == 5 for n in op.located)
    assert len({r.position_mm for r in layout}) == len(layout)


def test_a_sensor_off_the_part_is_refused(beams) -> None:  # type: ignore[no-untyped-def]
    _, coarse = beams
    off = (SensorReading("far", "strain", (500.0, 0.0, 0.0), (1.0, 0.0, 0.0), 0.0),)
    with pytest.raises(ObservationError, match="not on the part"):
        build_sensor_operator(coarse.mesh, off)


def test_hypotheses_are_bounded() -> None:
    with pytest.raises(ObservationError, match="fewer"):
        enumerate_hypotheses([("a",)], [f"f{i}" for i in range(12)], max_faces=2)
    hyps = enumerate_hypotheses([("a",)], ["b", "c"], max_faces=1)
    assert [h.n_params for h in hyps] == [1, 3, 1, 3]
    assert IdentificationVerdict("IDENTIFIED") is IdentificationVerdict.IDENTIFIED
