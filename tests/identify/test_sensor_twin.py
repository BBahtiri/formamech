"""Gate G1 on synthetic twins: readings made on a fine mesh, explained on a coarse one.

Making the readings with a finer mesh than the reconstruction keeps the test honest:
the model that explains the readings is not the one that made them, as with a real
part.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Any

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
    KnownLoadCase,
    TwinSettings,
    calibrate,
    calibrated_settings,
    enumerate_hypotheses,
    place_sensors,
    reconstruct,
    short_calibration_warning,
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
            f"T{i}", "strain", (x, 5.0, 10.0), (1.0, 0.0, 0.0), 0.0, gage_length_mm=5.0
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
        gage_length_mm=5.0,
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


def test_a_beam_on_a_roller_is_identified_with_its_roller(beams) -> None:  # type: ignore[no-untyped-def]
    fine_c, coarse_c = beams
    held = ("x_min", "x_max:z")
    fine = LinearPartModel(fine_c.mesh, E_STEEL, NU, held)
    coarse = LinearPartModel(coarse_c.mesh, E_STEEL, NU, held)
    assert coarse.held_tags == ("x_min", "x_max")
    cols = (LoadColumn("z_max", "pressure"),)
    layout = place_sensors(
        coarse,
        cols,
        (2.0,),
        count=12,
        exclude_faces=("x_min", "x_max", "z_max"),
        seed=4,
    )
    obs = _observe(fine, layout, cols, (2.0,), sigma=2.0e-6, seed=3)
    cantilever = LinearPartModel(coarse_c.mesh, E_STEEL, NU, ("x_min",))
    hyps = enumerate_hypotheses([held, ("x_min",)], ("z_max", "y_max"), max_faces=1)
    out = reconstruct(
        [coarse, cantilever],
        build_sensor_operator(coarse.mesh, obs.readings),
        obs,
        hyps,
        allowable_von_mises_mpa=355.0,
        settings=TwinSettings(draws=60),
    )
    assert out.report["verdict"] == "IDENTIFIED", out.report["reasons"]
    chosen = next(c for c in out.report["candidates"] if c["selected"])
    assert chosen["clamped_faces"] == ["x_min", "x_max:z"]
    assert "x_max (z held)" in chosen["label"]
    (load,) = out.report["estimate"]["loads"]
    assert abs(load["pressure_mpa"] - 2.0) < 0.1
    assert out.proposed_brief is not None
    assert {
        "face_tag": "x_max",
        "role": "supported",
        "fixed": ["z"],
    } in out.proposed_brief["faces"]


def test_supports_that_let_the_part_move_freely_are_refused(beams) -> None:  # type: ignore[no-untyped-def]
    _, coarse = beams
    with pytest.raises(ObservationError, match="rigid body"):
        LinearPartModel(coarse.mesh, E_STEEL, NU, ("x_max:z",))
    with pytest.raises(ObservationError, match="unknown held face"):
        LinearPartModel(coarse.mesh, E_STEEL, NU, ("nowhere:z",))


def test_a_test_with_known_loads_calibrates_the_twin(beams) -> None:  # type: ignore[no-untyped-def]
    fine_c, coarse = beams
    # The real part is 10% softer than the model says (a wrong modulus, say).
    real = LinearPartModel(fine_c.mesh, E_STEEL / 1.1, NU, ("x_min",))
    cols = (LoadColumn("z_max", "pressure"),)
    layout = place_sensors(
        coarse, cols, (0.2,), count=12, exclude_faces=("x_min", "z_max"), seed=4
    )
    cases = [
        KnownLoadCase(
            _observe(real, layout, cols, (p,), sigma=2.0e-6, seed=10 + i),
            coarse,
            cols,
            (p,),
        )
        for i, p in enumerate((0.1, 0.2, 0.3))
    ]
    cal = calibrate(cases)
    assert cal["response_scale"] == pytest.approx(1.1, rel=0.02)
    assert cal["model_error_fraction"] < 0.05
    assert cal["model_error_fraction_without_scale"] > cal["model_error_fraction"]
    assert len(cal["per_sensor"]) == 12 and cal["receipt_sha256"]
    # Three readings per gage are too few for a gage's own share; it takes the shared one.
    assert all(p["model_error_fraction"] is None for p in cal["per_sensor"])

    obs = _observe(real, layout, cols, (0.25,), sigma=2.0e-6, seed=99)
    hyps = enumerate_hypotheses([("x_min",)], CANDIDATES, max_faces=1)
    op = build_sensor_operator(coarse.mesh, obs.readings)

    def pressure(settings: TwinSettings) -> float:
        out = reconstruct([coarse], op, obs, hyps, settings=settings)
        (load,) = out.report["estimate"]["loads"]
        return float(load["pressure_mpa"])

    calibrated = TwinSettings(
        draws=40,
        response_scale=cal["response_scale"],
        model_error_fraction=cal["model_error_fraction"],
    )
    assert pressure(calibrated) == pytest.approx(0.25, rel=0.03)
    assert pressure(TwinSettings(draws=40)) == pytest.approx(0.275, rel=0.03)

    wrong_unit = [
        dataclasses.replace(
            c,
            observation=SensorObservation(
                readings=tuple(
                    dataclasses.replace(r, value=r.value * 1000.0)
                    for r in c.observation.readings
                )
            ),
        )
        for c in cases
    ]
    with pytest.raises(ObservationError, match="factor of two"):
        calibrate(wrong_unit)


def test_a_sensor_the_model_gets_worse_counts_less(beams) -> None:  # type: ignore[no-untyped-def]
    fine, coarse = beams
    cols = (LoadColumn("z_max", "pressure"),)
    layout = place_sensors(
        coarse, cols, (0.2,), count=12, exclude_faces=("x_min", "z_max"), seed=4
    )
    obs = _observe(fine, layout, cols, (0.2,), sigma=2.0e-6, seed=3)
    hyps = enumerate_hypotheses([("x_min",)], CANDIDATES, max_faces=1)
    op = build_sensor_operator(coarse.mesh, obs.readings)
    worst = obs.readings[0].sensor_id
    out = reconstruct(
        [coarse],
        op,
        obs,
        hyps,
        settings=TwinSettings(draws=40, model_error_by_sensor={worst: 0.5}),
    )
    base = reconstruct([coarse], op, obs, hyps, settings=TwinSettings(draws=40))
    sigma = {s["sensor_id"]: s["sigma"] for s in out.report["sensors"]}
    sigma0 = {s["sensor_id"]: s["sigma"] for s in base.report["sensors"]}
    assert sigma[worst] > 2.5 * sigma0[worst]
    assert all(sigma[k] == pytest.approx(sigma0[k]) for k in sigma if k != worst)


def test_a_test_that_loads_faces_one_by_one_teaches_the_twin_each_load(beams) -> None:  # type: ignore[no-untyped-def]
    fine, coarse = beams
    top, side = LoadColumn("z_max", "pressure"), LoadColumn("y_max", "pressure")
    layout = place_sensors(
        coarse,
        (top, side),
        (0.2, 0.2),
        count=10,
        exclude_faces=("x_min", "z_max", "y_max"),
        seed=6,
    )
    op_fine = build_sensor_operator(fine.mesh, layout)
    # The real part passes each load to each gage differently from the model (how
    # the clamp really holds, say): a factor per gage and load the model lacks.
    rng = np.random.default_rng(1)
    distortion = rng.uniform(0.8, 1.2, size=(len(layout), 2))

    def observe(
        p_top: float, p_side: float, seed: int, gain: float = 1.0
    ) -> SensorObservation:
        parts = [
            simulate_readings(fine, op_fine, (c,), (a,))
            for c, a in ((top, p_top), (side, p_side))
        ]
        clean = gain * (parts[0] * distortion[:, 0] + parts[1] * distortion[:, 1])
        noisy = clean + np.random.default_rng(seed).normal(
            scale=1.0e-6, size=clean.size
        )
        return SensorObservation(
            readings=tuple(
                dataclasses.replace(r, value=float(v), sigma=1.0e-6)
                for r, v in zip(layout, noisy, strict=True)
            )
        )

    # The top load goes on first, then the side load on top of it, as with jacks.
    steps = [(p, 0.0) for p in (0.05, 0.1, 0.15, 0.2)] + [
        (0.2, q) for q in (0.05, 0.1, 0.15, 0.2)
    ]
    cases = [
        KnownLoadCase(observe(a, b, 20 + i), coarse, (top, side), (a, b), test="t1")
        for i, (a, b) in enumerate(steps)
    ]
    cal = calibrate(cases)
    learned = {item["column"]: item["factors"] for item in cal["influence"]}
    assert set(learned) == {"z_max:pressure", "y_max:pressure"}
    assert cal["influence_error_fraction"] < cal["model_error_fraction"]
    # One test cannot say how much the part changes between tests: it is assumed.
    assert cal["between_test_scale_source"].startswith("assumed")
    assert cal["between_test_scale"] == cal["model_error_fraction"]

    # Blind: the side load alone, a pattern the test never applied by itself.
    obs = observe(0.0, 0.15, 99)
    # Pressures only: a force on the top face with a sideways part fits just as well.
    hyps = tuple(
        h
        for h in enumerate_hypotheses([("x_min",)], ("z_max", "y_max"), max_faces=2)
        if h.parametrization == "pressure"
    )
    op = build_sensor_operator(coarse.mesh, obs.readings)

    def side_load(settings: TwinSettings) -> tuple[float, float, dict]:  # type: ignore[type-arg]
        report = reconstruct([coarse], op, obs, hyps, settings=settings).report
        (load,) = [x for x in report["estimate"]["loads"] if x["face_tag"] == "y_max"]
        return float(load["pressure_mpa"]), float(load["pressure_std_mpa"]), report

    p_l, sd_l, report = side_load(calibrated_settings(cal, draws=40))
    p_m, _, _ = side_load(
        calibrated_settings(
            cal,
            draws=40,
            influence={},
            influence_error_by_sensor={},
            between_test_scale=0.0,
        )
    )
    assert report["verdict"] == "IDENTIFIED"
    assert report["observation"]["readings_on_learned_response"] >= len(layout) // 2
    assert abs(p_l - 0.15) <= 1.645 * sd_l
    assert abs(p_l - 0.15) < abs(p_m - 0.15)
    (left_out,) = report["estimate"]["unloaded_candidate_faces"]
    assert left_out["face_tag"] == "z_max" and left_out["tested"]
    assert left_out["upper_90_n"] is not None and left_out["upper_90_n"] >= 0.0

    # A second test on the same supports, 6% stiffer, measures the change instead.
    again = [
        dataclasses.replace(
            c, observation=observe(*c.amplitudes, 50 + i, gain=1 / 1.06), test="t2"
        )
        for i, c in enumerate(cases)
    ]
    third = [
        dataclasses.replace(
            c, observation=observe(*c.amplitudes, 80 + i, gain=1.03), test="t3"
        )
        for i, c in enumerate(cases)
    ]
    cal3 = calibrate(cases + again + third)
    assert cal3["tests"] == 3
    assert cal3["between_test_scale_source"].startswith("measured from 3 tests")
    assert 0.02 < cal3["between_test_scale"] < 0.08


def _known(
    sets: int, faces: tuple[str, ...], held: str = "face-0001"
) -> list[dict[str, Any]]:
    """``sets`` known-load cases on the same supports, with every face pushed."""
    loads = [{"face_tag": f, "pressure_mpa": 1.0} for f in faces]
    return [{"held_faces": [held], "loads": loads} for _ in range(sets)]


def test_a_calibration_with_few_readings_per_load_is_called_short() -> None:
    faces = ("face-0002", "face-0003", "face-0004")
    said = short_calibration_warning({"known_load_cases": _known(20, faces)})
    assert said is not None
    assert "20 sets of readings under known loads for 3 loaded faces" in said
    assert "at least 39" in said and "wrong load positions" in said
    # 30 sets still named the wrong jacks on the test beam, 40 nearly never.
    assert (
        short_calibration_warning({"known_load_cases": _known(30, faces)}) is not None
    )
    assert short_calibration_warning({"known_load_cases": _known(39, faces)}) is None


def test_each_set_of_supports_needs_its_own_readings() -> None:
    faces = ("face-0002", "face-0003")
    cases = _known(40, faces) + _known(5, faces, held="face-0005")
    said = short_calibration_warning({"known_load_cases": cases})
    assert said is not None and "5 sets of readings" in said


def test_a_face_that_never_pushed_is_not_a_load_of_the_calibration() -> None:
    cases = _known(13, ("face-0002",))
    for case in cases:
        case["loads"].append({"face_tag": "face-0003", "pressure_mpa": 0.0})
        case["loads"].append({"face_tag": "face-0004", "force_n": [0.0, 0.0, 0.0]})
    assert short_calibration_warning({"known_load_cases": cases}) is None
    assert short_calibration_warning({}) is None
