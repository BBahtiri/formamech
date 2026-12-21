"""Replaying a sensor log through the Sensor Twin: the reader, the frames and the capability."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from piginot.harness import FormaMechAgentHarness, HarnessBudget
from piginot.harness.contracts import CostClass
from piginot.identify.contracts import (
    ObservationError,
    SensorObservation,
    SensorReading,
)
from piginot.identify.replay import (
    parse_sensor_log,
    plan_channels,
    replay,
    select_frames,
    summarize,
)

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


def _reading(sid: str, value: float = 0.0) -> SensorReading:
    return SensorReading(
        sensor_id=sid,
        kind="strain",
        position_mm=(0.0, 0.0, 0.0),
        direction=(1.0, 0.0, 0.0),
        value=value,
    )


def test_log_reader_takes_time_comments_and_gaps() -> None:
    log = parse_sensor_log(
        "# from the logger\nTime_s,SG1,sg2,LC\n0,1,2,0\n0.5,,4,1\n1.0,3,nan,2\n"
    )
    assert log.time_column == "Time_s" and log.rows == 3
    assert list(log.times_s) == [0.0, 0.5, 1.0]
    assert np.isnan(log.columns["SG1"][1]) and np.isnan(log.columns["sg2"][2])
    # Without a time column the row number is the time.
    assert list(parse_sensor_log("a,b\n1,2\n3,4\n").times_s) == [0.0, 1.0]


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("t,a\n", "header row and at least one row"),
        ("t,a,A\n0,1,2\n", "names must differ"),
        ("t,a\n1,1\n0,2\n", "must not go backwards"),
        ("t,a\n0,1\n,2\n", "gap or a non-number"),
    ],
)
def test_log_reader_refuses_logs_it_cannot_read(text: str, match: str) -> None:
    with pytest.raises(ObservationError, match=match):
        parse_sensor_log(text)


def test_frames_are_windowed_and_thinned_evenly() -> None:
    times = np.arange(100, dtype=np.float64)
    rows, in_window = select_frames(times, start_s=10, end_s=59, max_frames=5)
    assert in_window == 50 and len(rows) == 5
    assert rows[0] == 10 and rows[-1] == 59
    rows, _ = select_frames(times, every=10)
    assert list(rows) == list(range(0, 100, 10))
    with pytest.raises(ObservationError, match="no row of the log"):
        select_frames(times, start_s=200)


def test_channels_match_ids_case_insensitively_and_estimate_noise() -> None:
    rng = np.random.default_rng(0)
    ramp = np.linspace(0, 500, 400)
    text = "t,sg1,SG2\n" + "\n".join(
        f"{i},{a:.4f},{b:.4f}"
        for i, (a, b) in enumerate(
            zip(
                ramp + rng.normal(0, 3, 400), -ramp + rng.normal(0, 3, 400), strict=True
            )
        )
    )
    log = parse_sensor_log(text)
    layout = SensorObservation(readings=(_reading("SG1"), _reading("sg2")))
    plans = plan_channels(layout, log, zero_at_start=True)
    assert [p.column for p in plans] == ["sg1", "SG2"]
    assert plans[0].sigma_source.startswith("estimated from the log")
    # 3 microstrain of white noise, read back within 30%.
    assert plans[0].sigma == pytest.approx(3e-6, rel=0.3)
    assert plans[0].offset == pytest.approx(log.columns["sg1"][0] * 1e-6)
    with pytest.raises(ObservationError, match="no column 'SG9'"):
        plan_channels(SensorObservation(readings=(_reading("SG9"),)), log)


def test_replay_stops_at_its_deadline_and_says_so() -> None:
    log = parse_sensor_log("t,a,b,c\n" + "\n".join(f"{i},1,2,3" for i in range(10)))
    layout = SensorObservation(readings=(_reading("a"), _reading("b"), _reading("c")))
    plans = plan_channels(layout, log, noise_sigma_strain=1e-6)
    ticks = iter(range(100))
    report = {"verdict": "IDENTIFIED", "estimate": {"loads": []}}
    frames, stopped = replay(
        plans,
        log,
        list(range(10)),
        lambda obs: report,
        deadline=3.5,
        clock=lambda: float(next(ticks)),
    )
    assert stopped and len(frames) == 4
    assert summarize(frames)["verdicts"] == {"IDENTIFIED": 4}


def _harness(root: Path) -> FormaMechAgentHarness:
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
    return h


def _write_log(layout: Path, out: Path) -> None:
    """A load that ramps to the brief's 500 N and holds, with one gap and one bad moment."""
    lines = [ln for ln in layout.read_text().splitlines() if not ln.startswith("#")]
    rows = list(csv.DictReader(lines))
    ids = [r["sensor_id"] for r in rows]
    vals = np.array([float(r["value"]) for r in rows])
    rng = np.random.default_rng(1)
    text = ["# a test log", "t_s," + ",".join(ids) + ",LC1_kN"]
    for i in range(41):
        t = 0.1 * i
        f = min(t / 2.0, 1.0)
        cells = [f"{v:.3f}" for v in vals * f + rng.normal(0.0, 2.0, len(vals))]
        if i == 5:
            cells[2] = ""
        if i == 30:  # two gauges come loose
            cells[0] = f"{-5 * vals[0]:.3f}"
            cells[3] = f"{4 * vals[3]:.3f}"
        text.append(f"{t:.2f}," + ",".join(cells) + f",{0.5 * f:.4f}")
    out.write_text("\n".join(text) + "\n")


@pytest.fixture(scope="module")
def replayed(tmp_path_factory: pytest.TempPathFactory) -> tuple[Any, Any, Path]:
    root = tmp_path_factory.mktemp("replay")
    h = _harness(root)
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
            "reference_loads": [
                {"face_tag": "face-0002", "column": "LC1_kN", "unit": "kN"}
            ],
        },
    )
    assert env.ok, env.error_message
    return h, env, agent


def test_capability_is_registered_on_the_validate_page() -> None:
    from piginot.harness.catalog import build_default_registry
    from piginot.workbench_api.pages import page_for

    spec = build_default_registry().get("identify.replay_sensor_log_3d")[0]
    assert spec.cost_class is CostClass.SOLVER_ORACLE and spec.default_fem_solves == 1
    assert "not an experimental validation" in spec.epistemic_scope.lower()
    assert page_for("identify.replay_sensor_log_3d") == "validate"


def test_every_moment_gets_a_verdict(replayed: tuple[Any, Any, Path]) -> None:
    _, env, _ = replayed
    r = env.result
    by_t = {round(fr["t_s"], 2): fr for fr in r["frames"]}
    assert len(r["frames"]) == 41 and not r["window"]["stopped_at_time_limit"]
    assert by_t[0.5]["verdict"] == "GAP"
    # The moment two gauges came loose is refused, and carries no loads.
    assert by_t[3.0]["verdict"] == "REFUSED" and by_t[3.0]["loads"] == []
    assert "held-out misfit" in by_t[3.0]["reason"]
    # Fully loaded moments read the 500 N within 3%.
    held = [by_t[round(0.1 * i, 2)] for i in range(20, 41) if i != 30]
    assert all(fr["verdict"] == "IDENTIFIED" for fr in held)
    for fr in held:
        (load,) = fr["loads"]
        assert load["face_tag"] == "face-0002"
        assert load["magnitude_n"] == pytest.approx(500.0, rel=0.03)
        lo, hi = load["magnitude_90_n"]
        assert lo < load["magnitude_n"] < hi
    assert r["summary"]["verdicts"]["IDENTIFIED"] >= 35
    assert r["experimental_validation"] is False
    assert r["channels"][0]["sigma_source"] == "stated in the layout"


def test_load_cell_comparison_is_reported(replayed: tuple[Any, Any, Path]) -> None:
    _, env, _ = replayed
    (ref,) = env.result["references"]
    assert ref["column"] == "LC1_kN" and ref["moments_compared"] >= 35
    assert ref["rms_error_n"] < 10.0
    assert ref["inside_90_band"] >= 0.8 * ref["moments_compared"]
    assert len(ref["series"]) == 41 and ref["series"][-1]["measured_n"] == 500.0


def test_outputs_feed_the_next_step(replayed: tuple[Any, Any, Path]) -> None:
    h, env, agent = replayed
    r = env.result
    doc = json.loads((agent / r["report_path"]).read_text())
    assert doc["schema"] == "formamech.sensor-log-replay-v1"
    assert doc["receipt_sha256"] == env.result["receipt_sha256"]
    rows = list(csv.DictReader((agent / r["csv_path"]).read_text().splitlines()))
    assert len(rows) == 41 and rows[30]["verdict"] == "REFUSED"
    assert rows[30]["face-0002_magnitude_n"] == ""
    assert "identify.reconstruct_from_sensors_3d" in env.allowed_next_actions
    # The readings of the highest-stress moment go straight into a reconstruction.
    rec = h.invoke(
        "identify.reconstruct_from_sensors_3d",
        {
            "workspace_dir": "box",
            "readings_path": r["peak_readings_path"],
            **CANDIDATES,
            "max_loaded_faces": 1,
        },
    )
    assert rec.ok, rec.error_message
    assert rec.result["verdict"] == "IDENTIFIED"
    assert rec.result["estimate"]["loads"][0]["magnitude_n"] == pytest.approx(
        500.0, rel=0.03
    )


def test_a_log_without_the_layout_sensors_is_refused(
    replayed: tuple[Any, Any, Path],
) -> None:
    h, _, agent = replayed
    (agent / "box" / "other.csv").write_text("t,X1,X2\n0,1,2\n1,2,3\n")
    env = h.invoke(
        "identify.replay_sensor_log_3d",
        {
            "workspace_dir": "box",
            "layout_path": "box/identification/simulated_readings.csv",
            "log_path": "box/other.csv",
            **CANDIDATES,
        },
    )
    assert not env.ok
    assert "no column 'SG01'" in (env.error_message or "")


def test_model_error_has_no_schema_default_so_forms_keep_the_calibration() -> None:
    """A form fills schema defaults into its arguments; a default here would silently
    replace the model error a calibration measured."""
    from piginot.harness.catalog import build_default_registry

    reg = build_default_registry()
    for name in (
        "identify.replay_sensor_log_3d",
        "identify.reconstruct_from_sensors_3d",
    ):
        prop = reg.get(name)[0].input_schema["properties"]["model_error_fraction"]
        assert "default" not in prop
