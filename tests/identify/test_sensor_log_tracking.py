"""Tracking the loads of a sensor log: Kalman filter, RTS smoother and gauge faults."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from piginot.harness import FormaMechAgentHarness, HarnessBudget
from piginot.identify.contracts import ObservationError
from piginot.identify.tracking import (
    TrackerModel,
    channel_faults,
    chi2_quantile,
    consistency,
    face_loads,
    track_loads,
)

M, P, N = 10, 2, 400
SIGMA = 2.0e-6  # 2 microstrain


def _model(rng: np.random.Generator) -> TrackerModel:
    g = rng.normal(0.0, 1.0e-6, size=(M, P))  # strain per N
    return TrackerModel(
        g=g,
        noise_sigma=np.full(M, SIGMA),
        model_error_fraction=np.zeros(M),
        open_part=np.zeros((M, P)),
        scale=np.full(P, 100.0),
        kinds=np.array(["strain"] * M),
        sensor_ids=tuple(f"SG{i:02d}" for i in range(M)),
    )


def _truth(t: np.ndarray) -> np.ndarray:
    """A random walk in load, the model the tracker assumes, with a known rate."""
    rng = np.random.default_rng(7)
    steps = rng.normal(0.0, 1.5, size=(t.size, P))
    return np.asarray(100.0 + np.cumsum(steps, axis=0), dtype=np.float64)


def _static(model: TrackerModel, y: np.ndarray) -> np.ndarray:
    """Each moment on its own: weighted least squares, as the per-moment twin does."""
    sol, *_ = np.linalg.lstsq(model.g, y.T, rcond=None)
    return np.asarray(sol.T, dtype=np.float64)


def test_smoothed_loads_beat_per_moment_reads_and_their_bands_are_honest() -> None:
    rng = np.random.default_rng(0)
    model = _model(rng)
    t = np.arange(N, dtype=np.float64) * 0.01
    theta = _truth(t)
    y = theta @ model.g.T + rng.normal(0.0, SIGMA, size=(N, M))
    res = track_loads(model, y, t)

    rmse_track = float(np.sqrt(np.mean((res.smoothed_mean - theta) ** 2)))
    rmse_static = float(np.sqrt(np.mean((_static(model, y) - theta) ** 2)))
    assert rmse_track < 0.8 * rmse_static
    # The fitted rate lands near the true one (1.5 N per step on a scale of 100 N).
    assert 0.003 <= res.rate_share <= 0.06

    # NEES: the smoothed error against its own covariance averages to the number of
    # unknowns, inside the 95% band of the mean of N chi-square(P) draws.
    err = res.smoothed_mean - theta
    nees = np.einsum("ki,kij,kj->k", err, np.linalg.inv(res.smoothed_cov), err)
    half = 1.96 * np.sqrt(2.0 * P / N)
    assert abs(float(np.mean(nees)) / P - 1.0) < 3.0 * half
    # Filtered estimates use only the past, so they are no better than smoothed ones.
    rmse_filt = float(np.sqrt(np.mean((res.filtered_mean - theta) ** 2)))
    assert rmse_filt >= rmse_track

    cons = consistency(res)
    assert cons["consistent"], cons
    assert all(st.verdict == "TRACKED" for st in res.steps[5:]) or (
        sum(st.verdict != "TRACKED" for st in res.steps) <= 0.01 * N
    )


def test_injected_gauge_faults_are_caught_and_isolated() -> None:
    rng = np.random.default_rng(1)
    model = _model(rng)
    t = np.arange(N, dtype=np.float64)
    theta = _truth(t)
    y = theta @ model.g.T + rng.normal(0.0, SIGMA, size=(N, M))
    # 40 moments where one gauge reads 8 sigma off (a spike or a slip), spread over
    # the log and the gauges.
    faulty = rng.choice(np.arange(20, N), size=40, replace=False)
    which = rng.integers(0, M, size=faulty.size)
    for k, j in zip(faulty, which, strict=True):
        y[k, j] += 8.0 * SIGMA * (1 if rng.random() < 0.5 else -1)
    res = track_loads(model, y, t, false_alarm=1.0e-3)

    caught = sum(res.steps[k].verdict in ("TRACKED_WITHOUT", "REFUSED") for k in faulty)
    isolated = sum(
        int(j) in res.steps[k].excluded for k, j in zip(faulty, which, strict=True)
    )
    healthy = [k for k in range(20, N) if k not in set(faulty.tolist())]
    false = sum(res.steps[k].verdict != "TRACKED" for k in healthy)
    assert caught >= 0.95 * faulty.size
    assert isolated >= 0.9 * faulty.size
    assert false <= 0.05 * len(healthy)
    # A fault does not drag the loads: the smoothed answer stays on the truth.
    err = np.abs(res.smoothed_mean[faulty] - theta[faulty])
    sd = np.sqrt(np.einsum("kii->ki", res.smoothed_cov[faulty]))
    assert float(np.mean(err <= 3.0 * sd)) >= 0.95


def test_a_gauge_that_comes_loose_is_flagged_from_then_on() -> None:
    rng = np.random.default_rng(2)
    model = _model(rng)
    t = np.arange(200, dtype=np.float64)
    theta = _truth(t)[:200]
    y = theta @ model.g.T + rng.normal(0.0, SIGMA, size=(200, M))
    y[120:, 3] = 0.1 * y[120:, 3] + 40.0 * SIGMA  # glue fails: reads a fraction, offset
    res = track_loads(model, y, t)
    (fault,) = [
        f for f in channel_faults(res, model.sensor_ids) if f["sensor_id"] == "SG03"
    ]
    assert fault["persistent"] is True
    assert 120.0 <= fault["first_t_s"] <= 125.0
    assert fault["moments_left_out"] >= 70


def test_gaps_are_bridged_and_their_band_widens() -> None:
    rng = np.random.default_rng(3)
    model = _model(rng)
    t = np.arange(100, dtype=np.float64)
    theta = _truth(t)[:100]
    y = theta @ model.g.T + rng.normal(0.0, SIGMA, size=(100, M))
    y[40:50, :] = np.nan
    y[60, :4] = np.nan  # a few channels missing: the rest still update
    res = track_loads(model, y, t)
    assert all(res.steps[k].verdict == "NO_READING" for k in range(40, 50))
    assert res.steps[60].verdict == "TRACKED" and res.steps[60].dof == M - 4
    sd_filt = np.sqrt(res.filtered_cov[:, 0, 0])
    assert sd_filt[49] > sd_filt[39]  # the filter's band grows across the gap
    assert sd_filt[50] < sd_filt[49]


def test_tracker_refuses_what_it_cannot_use() -> None:
    rng = np.random.default_rng(4)
    model = _model(rng)
    with pytest.raises(ObservationError, match="positive noise"):
        TrackerModel(
            g=model.g,
            noise_sigma=np.zeros(M),
            model_error_fraction=np.zeros(M),
            open_part=np.zeros((M, P)),
            scale=np.ones(P),
            kinds=model.kinds,
            sensor_ids=model.sensor_ids,
        )
    with pytest.raises(ObservationError, match="three moments"):
        track_loads(model, np.zeros((2, M)), np.arange(2.0))
    with pytest.raises(ObservationError, match="backwards"):
        track_loads(model, np.zeros((3, M)), np.array([0.0, 2.0, 1.0]))
    with pytest.raises(ObservationError, match="false_alarm"):
        track_loads(model, np.zeros((3, M)), np.arange(3.0), false_alarm=0.7)


def test_chi2_quantiles_and_pressure_loads() -> None:
    assert chi2_quantile(1, 0.95) == pytest.approx(3.841459, rel=1e-6)
    assert chi2_quantile(10, 0.999) == pytest.approx(29.588298, rel=1e-6)

    class Col:
        def __init__(self, face: str, kind: str, comp: str = "") -> None:
            self.face_tag, self.kind, self.component = face, kind, comp

    loads = face_loads(
        [
            Col("top", "pressure"),
            Col("end", "force", "z"),
            Col("end", "force", "x"),
            Col("end", "force", "y"),
        ],
        np.array([2.0, -300.0, 0.0, 0.0]),
        np.diag([0.01, 25.0, 1.0, 1.0]),
        lambda f: 50.0,
        lambda f: np.array([0.0, 0.0, 1.0]),
    )
    top, end = loads
    # 2 MPa on 50 mm^2 pushing against the outward normal: 100 N down.
    assert top["force_n"] == pytest.approx([0.0, 0.0, -100.0])
    assert top["magnitude_90_n"][0] < 100.0 < top["magnitude_90_n"][1]
    assert end["force_n"] == pytest.approx([0.0, 0.0, -300.0])  # reordered to x, y, z
    lo, hi = end["magnitude_90_n"]
    assert hi - 300.0 == pytest.approx(1.6448536 * 5.0, rel=1e-6)
    assert lo == pytest.approx(300.0 - 1.6448536 * 5.0, rel=1e-6)


# --- the capability, on the simulated cantilever of the replay tests ------------------

CANTILEVER = {
    "workspace_dir": "box",
    "faces": [
        {"face_tag": "face-0001", "role": "clamped"},
        {"face_tag": "face-0002", "role": "loaded", "force_n": [0, 0, -500]},
    ],
    "material": {"preset": "steel-s355"},
    "safety_factor_target": 1.5,
}
CANDIDATES = {"candidate_load_faces": ["face-0002", "face-0004", "face-0006"]}


def _write_log(layout: Path, out: Path) -> None:
    """Ramp to 500 N over 2 s and hold to 4 s at 50 Hz; one gauge comes loose at 3 s."""
    lines = [ln for ln in layout.read_text().splitlines() if not ln.startswith("#")]
    rows = list(csv.DictReader(lines))
    ids = [r["sensor_id"] for r in rows]
    vals = np.array([float(r["value"]) for r in rows])
    rng = np.random.default_rng(1)
    text = ["# a test log", "t_s," + ",".join(ids) + ",LC1_kN"]
    for i in range(201):
        t = 0.02 * i
        f = min(t / 2.0, 1.0)
        reading = vals * f + rng.normal(0.0, 2.0, len(vals))
        if t >= 3.0:
            reading[0] = 0.1 * vals[0] * f + rng.normal(0.0, 2.0)  # SG01 debonds
        cells = [f"{v:.3f}" for v in reading]
        if i == 25:
            cells[2] = ""
        text.append(f"{t:.2f}," + ",".join(cells) + f",{0.5 * f:.4f}")
    out.write_text("\n".join(text) + "\n")


@pytest.fixture(scope="module")
def tracked(tmp_path_factory: pytest.TempPathFactory) -> tuple[Any, Any, Path]:
    root = tmp_path_factory.mktemp("tracking")
    h = FormaMechAgentHarness(
        root / "agent",
        budget=HarnessBudget(
            max_fem_solves=40, max_dofs=200_000, max_training_epochs=10
        ),
    )
    assert h.invoke(
        "cad.generate_sample_3d",
        {"workspace_dir": "box", "template": "box", "mesh_size_mm": 8.0},
    ).ok
    assert h.invoke("cad.set_design_brief_3d", CANTILEVER).ok
    sim = h.invoke(
        "identify.simulate_sensor_readings_3d", {"workspace_dir": "box", "count": 10}
    )
    assert sim.ok, sim.error_message
    agent = root / "agent"
    _write_log(agent / sim.result["readings_path"], agent / "box" / "log.csv")
    env = h.invoke(
        "identify.replay_sensor_log_3d",
        {
            "workspace_dir": "box",
            "layout_path": sim.result["readings_path"],
            "log_path": "box/log.csv",
            **CANDIDATES,
            "max_loaded_faces": 1,
            "max_frames": 60,
            "track_loads": True,
            "reference_loads": [
                {"face_tag": "face-0002", "column": "LC1_kN", "unit": "kN"}
            ],
        },
    )
    assert env.ok, env.error_message
    return h, env, agent


def test_capability_tracks_the_whole_log_and_flags_the_loose_gauge(
    tracked: tuple[Any, Any, Path],
) -> None:
    _, env, _ = tracked
    tr = env.result["tracking"]
    assert tr["schema"] == "formamech.sensor-load-tracking-v1"
    assert tr["status"] in ("TRACKED", "INCONSISTENT")
    # Every row of the log is tracked, not only the 60 replayed moments.
    assert tr["rows_tracked"] == 201 and len(tr["frames"]) == len(env.result["frames"])
    assert tr["explanation"]["hypothesis_id"]
    faults = {f["sensor_id"]: f for f in tr["summary"]["channel_faults"]}
    assert "SG01" in faults and faults["SG01"]["persistent"]
    assert 2.98 <= faults["SG01"]["first_t_s"] <= 3.1
    held = [fr for fr in tr["frames"] if fr["t_s"] >= 2.0]
    for fr in held:
        (load,) = fr["loads"]
        assert load["face_tag"] == "face-0002"
        assert load["magnitude_n"] == pytest.approx(500.0, rel=0.03)
        lo, hi = load["magnitude_90_n"]
        assert lo < load["magnitude_n"] < hi
    after = [fr for fr in tr["frames"] if fr["t_s"] >= 3.1]
    assert all("SG01" in fr["left_out"] for fr in after)
    assert "experimental validation" in tr["epistemic_scope"]


def test_tracked_loads_agree_with_the_load_cell_at_least_as_well(
    tracked: tuple[Any, Any, Path],
) -> None:
    _, env, _ = tracked
    (static,) = env.result["references"]
    (smooth,) = env.result["tracking"]["references"]
    assert smooth["moments_compared"] >= static["moments_compared"]
    assert smooth["rms_error_n"] <= static["rms_error_n"]
    assert smooth["rms_error_n"] < 10.0


def test_tracking_outputs_are_written_and_receipted(
    tracked: tuple[Any, Any, Path],
) -> None:
    _, env, agent = tracked
    r = env.result
    doc = json.loads((agent / r["report_path"]).read_text())
    assert doc["tracking"]["status"] == r["tracking"]["status"]
    assert doc["receipt_sha256"] == r["receipt_sha256"]
    rows = list(
        csv.DictReader((agent / r["tracking"]["csv_path"]).read_text().splitlines())
    )
    assert len(rows) == 201
    assert rows[-1]["left_out"] == "SG01"
    assert float(rows[-1]["face-0002_magnitude_n"]) == pytest.approx(500.0, rel=0.03)
    assert "Load tracking over 201 rows" in r["note"]


def test_without_track_loads_the_report_is_unchanged(
    tracked: tuple[Any, Any, Path],
) -> None:
    h, _, _ = tracked
    env = h.invoke(
        "identify.replay_sensor_log_3d",
        {
            "workspace_dir": "box",
            "layout_path": "box/identification/simulated_readings.csv",
            "log_path": "box/log.csv",
            **CANDIDATES,
            "max_loaded_faces": 1,
            "max_frames": 10,
        },
    )
    assert env.ok, env.error_message
    assert "tracking" not in env.result
