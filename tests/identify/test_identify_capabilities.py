"""Sensor twin and statement reader through the agent harness: the path the Workbench, CLI and MCP use."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from piginot.harness import FormaMechAgentHarness, HarnessBudget
from piginot.harness.contracts import CostClass

CANTILEVER = {
    "workspace_dir": "box",
    "faces": [
        {"face_tag": "face-0001", "role": "clamped"},
        {"face_tag": "face-0002", "role": "loaded", "force_n": [0, 0, -500]},
    ],
    "material": {"preset": "steel-s355"},
    "safety_factor_target": 1.5,
}


def _harness(root: Path) -> FormaMechAgentHarness:
    h = FormaMechAgentHarness(
        root / "agent",
        budget=HarnessBudget(
            max_fem_solves=40, max_dofs=200_000, max_training_epochs=10
        ),
    )
    env = h.invoke(
        "cad.generate_sample_3d",
        {"workspace_dir": "box", "template": "box", "mesh_size_mm": 8.0},
    )
    assert env.ok, env.error_message
    return h


@pytest.fixture(scope="module")
def twin(tmp_path_factory: pytest.TempPathFactory):  # type: ignore[no-untyped-def]
    h = _harness(tmp_path_factory.mktemp("twin"))
    assert h.invoke("cad.set_design_brief_3d", CANTILEVER).ok
    sim = h.invoke(
        "identify.simulate_sensor_readings_3d", {"workspace_dir": "box", "count": 10}
    )
    assert sim.ok, sim.error_message
    env = h.invoke(
        "identify.reconstruct_from_sensors_3d",
        {
            "workspace_dir": "box",
            "readings_path": sim.result["readings_path"],
            "candidate_load_faces": ["face-0002", "face-0004", "face-0006"],
            "max_loaded_faces": 1,
        },
    )
    assert env.ok, env.error_message
    return h, sim, env


def test_capabilities_are_registered_with_honest_costs() -> None:
    from piginot.harness.catalog import build_default_registry
    from piginot.workbench_api.pages import page_for

    reg = build_default_registry()
    rec = reg.get("identify.reconstruct_from_sensors_3d")[0]
    assert rec.cost_class is CostClass.SOLVER_ORACLE and rec.default_fem_solves == 1
    assert "not an experimental validation" in rec.epistemic_scope.lower()
    assert (
        reg.get("identify.simulate_sensor_readings_3d")[0].cost_class
        is CostClass.SOLVER_ORACLE
    )
    assert reg.get("cad.propose_brief_from_text")[0].cost_class is CostClass.ZERO_SOLVE
    assert page_for("identify.reconstruct_from_sensors_3d") == "validate"
    assert page_for("identify.simulate_sensor_readings_3d") == "validate"
    assert page_for("cad.propose_brief_from_text") == "geometry"


def test_simulated_readings_say_they_are_simulated(twin) -> None:  # type: ignore[no-untyped-def]
    h, sim, _ = twin
    assert sim.result["simulated"] is True and sim.result["count"] == 10
    text = (h.workspace_root / sim.result["readings_path"]).read_text(encoding="utf-8")
    assert text.startswith("# Simulated readings, not a measurement.")
    assert sim.result["loads_used"] == [
        {"face_tag": "face-0002", "force_n": [0.0, 0.0, -500.0]}
    ]
    assert "identify.reconstruct_from_sensors_3d" in sim.allowed_next_actions


def test_identified_loads_become_the_latest_field_and_a_proposed_brief(twin) -> None:  # type: ignore[no-untyped-def]
    h, _, env = twin
    r = env.result
    assert r["verdict"] == "IDENTIFIED", r["reasons"]
    (load,) = r["estimate"]["loads"]
    assert load["face_tag"] == "face-0002"
    assert abs(load["force_n"][2] + 500.0) < 15.0
    lo, hi = load["force_90_n"][2]
    assert lo <= -500.0 <= hi
    root = h.workspace_root
    report = json.loads((root / r["report_path"]).read_text(encoding="utf-8"))
    assert report["receipt_sha256"] == env.receipt_sha256
    assert report["experimental_validation"] is False
    with (
        np.load(root / r["latest_fields_npz"]) as latest,
        np.load(root / r["fields_npz"]) as twin_fields,
    ):
        assert set(latest.files) == {"nodal_displacement", "nodal_von_mises_mpa"}
        assert {"nodal_von_mises_std_mpa", "nodal_data_informed"} <= set(
            twin_fields.files
        )
        np.testing.assert_allclose(
            latest["nodal_von_mises_mpa"], twin_fields["nodal_von_mises_mpa"]
        )
    assert "cad.set_design_brief_3d" in env.allowed_next_actions
    applied = h.invoke("cad.set_design_brief_3d", r["proposed_brief"])
    assert applied.ok, applied.error_message
    assert applied.result["loaded_faces"] == ["face-0002"]


def test_a_refused_reconstruction_leaves_the_latest_field_alone(tmp_path: Path) -> None:
    h = _harness(tmp_path)
    assert h.invoke("cad.set_design_brief_3d", CANTILEVER).ok
    sim = h.invoke(
        "identify.simulate_sensor_readings_3d", {"workspace_dir": "box", "count": 3}
    )
    assert sim.ok, sim.error_message
    env = h.invoke(
        "identify.reconstruct_from_sensors_3d",
        {"workspace_dir": "box", "readings_path": sim.result["readings_path"]},
    )
    assert env.ok, env.error_message
    assert env.result["verdict"] == "REFUSED"
    assert (
        env.result["latest_fields_npz"] is None and env.result["proposed_brief"] is None
    )
    assert not (h.workspace_root / "box" / "results_3d" / "latest_fem_3d.npz").exists()


def test_readings_outside_the_workspace_are_refused(twin) -> None:  # type: ignore[no-untyped-def]
    h, _, _ = twin
    env = h.invoke(
        "identify.reconstruct_from_sensors_3d",
        {"workspace_dir": "box", "readings_path": "../../etc/passwd"},
    )
    assert not env.ok


def test_without_a_brief_the_supports_must_be_named(tmp_path: Path) -> None:
    h = _harness(tmp_path)
    (h.workspace_root / "r.csv").write_text(
        "sensor_id,kind,x_mm,y_mm,z_mm,dx,dy,dz,value,unit\nA,strain,10,4,8,1,0,0,100,ue\n",
        encoding="utf-8",
    )
    env = h.invoke(
        "identify.reconstruct_from_sensors_3d",
        {
            "workspace_dir": "box",
            "readings_path": "r.csv",
            "material": {"preset": "steel-s355"},
        },
    )
    assert not env.ok
    assert "clamped_faces" in (env.error_message or "")


def test_statement_to_brief_round_trip(tmp_path: Path) -> None:
    h = _harness(tmp_path)
    env = h.invoke(
        "cad.propose_brief_from_text",
        {
            "workspace_dir": "box",
            "text": "Aluminium 7075-T6 bar bolted at the left end, 1.2 kN down at the right end, safety factor 2.",
        },
    )
    assert env.ok, env.error_message
    r = env.result
    assert r["status"] == "COMPLETE" and r["applied"] is False
    assert r["proposed_brief"]["faces"] == [
        {"face_tag": "face-0001", "role": "clamped"},
        {"face_tag": "face-0002", "role": "loaded", "force_n": [0.0, 0.0, -1200.0]},
    ]
    assert not (h.workspace_root / "box" / "design_brief_3d.json").exists()
    assert h.invoke("cad.set_design_brief_3d", r["proposed_brief"]).ok

    # A short edit keeps what it does not mention.
    edit = h.invoke(
        "cad.propose_brief_from_text",
        {"workspace_dir": "box", "text": "now 3 kN down at the right end"},
    )
    assert edit.ok and edit.result["status"] == "NEEDS_CONFIRMATION"
    faces = edit.result["proposed_brief"]["faces"]
    assert {"face_tag": "face-0001", "role": "clamped"} in faces
    assert edit.result["proposed_brief"]["material"]["name"] == "Aluminium 7075-T6"


def test_mcp_prompts_cover_both_flows(tmp_path: Path) -> None:
    from piginot.mcp_server import FormaMechMcpServer

    (tmp_path / "mcp").mkdir()
    mcp = FormaMechMcpServer(tmp_path / "mcp")
    names = {p["name"] for p in mcp.list_prompts()}
    assert {"sensors-to-certified-field", "statement-to-brief"} <= names
    body = mcp.get_prompt("sensors-to-certified-field", {"readings_path": "gauges.csv"})
    text = body["messages"][0]["content"]["text"]
    assert "identify.reconstruct_from_sensors_3d" in text and "gauges.csv" in text


def test_a_known_load_test_calibrates_the_twin_of_the_part(tmp_path: Path) -> None:
    h = _harness(tmp_path)
    assert h.invoke("cad.set_design_brief_3d", CANTILEVER).ok
    paths = []
    for i, scale in enumerate((0.5, 1.0)):
        sim = h.invoke(
            "identify.simulate_sensor_readings_3d",
            {
                "workspace_dir": "box",
                "count": 10,
                "load_scale": scale,
                "seed": i,
                "output_path": f"identification/proof_{i}.csv",
            },
        )
        assert sim.ok, sim.error_message
        paths.append(sim.result["readings_path"])
    cal = h.invoke(
        "identify.calibrate_sensor_twin_3d",
        {
            "workspace_dir": "box",
            "cases": [
                {"readings_path": paths[0], "load_scale": 0.5},
                {"readings_path": paths[1]},
            ],
        },
    )
    assert cal.ok, cal.error_message
    # Readings made by the model itself: no scale and no model error to speak of.
    assert cal.result["response_scale"] == pytest.approx(1.0, abs=0.02)
    assert cal.result["model_error_fraction"] < 0.03
    assert cal.result["experimental_validation"] is False
    assert (h.workspace_root / cal.result["calibration_path"]).is_file()
    assert len(cal.result["known_load_cases"]) == 2
    # The brief's load at two levels teaches how it reaches each gage; one test
    # cannot say how much the part changes between tests, so that is assumed.
    assert cal.result["influence"] and "load-sensor pairs" in cal.result["note"]
    # Two sets of readings are few: the calibration says so, and so does every answer on it.
    (short,) = cal.result["warnings"]
    assert "2 sets of readings under known loads for 1 loaded face" in short
    assert cal.result["between_test_scale_source"].startswith("assumed")

    env = h.invoke(
        "identify.reconstruct_from_sensors_3d",
        {"workspace_dir": "box", "readings_path": paths[1]},
    )
    assert env.ok, env.error_message
    used = env.result["calibration"]
    assert used is not None and used["receipt_sha256"] == cal.result["receipt_sha256"]
    assert env.result["settings"]["response_scale"] == pytest.approx(
        cal.result["response_scale"]
    )
    assert used["between_test_scale"] == pytest.approx(cal.result["between_test_scale"])
    assert used["learned_influences"] > 0 and used["used_as_measured"] is True
    assert short in env.result["warnings"]
    # The replay of a log says it once, for every moment of the log.
    lines = (h.workspace_root / paths[1]).read_text().splitlines()
    rows = list(csv.DictReader(ln for ln in lines if not ln.startswith("#")))
    (h.workspace_root / "box" / "log.csv").write_text(
        "t_s,"
        + ",".join(r["sensor_id"] for r in rows)
        + "".join(f"\n{t}," + ",".join(r["value"] for r in rows) for t in (0, 1))
        + "\n"
    )
    replay = h.invoke(
        "identify.replay_sensor_log_3d",
        {"workspace_dir": "box", "layout_path": paths[1], "log_path": "box/log.csv"},
    )
    assert replay.ok, replay.error_message
    assert replay.result["warnings"] == [short]
    assert env.result["receipt_sha256"]
    # The brief's load is a downward force, so only its vertical part was learned; an
    # explanation with a free force direction stays on the model.
    assert env.result["observation"]["readings_on_learned_response"] >= 0
    off = h.invoke(
        "identify.reconstruct_from_sensors_3d",
        {"workspace_dir": "box", "readings_path": paths[1], "use_calibration": False},
    )
    assert off.ok and off.result["calibration"] is None
    assert short not in off.result["warnings"]
    assert "identify.calibrate_sensor_twin_3d" in env.allowed_next_actions


def test_a_pin_in_the_brief_reaches_the_twin(tmp_path: Path) -> None:
    h = _harness(tmp_path)
    beam = h.invoke(
        "cad.generate_sample_3d",
        {"workspace_dir": "box", "template": "box", "lx": 80.0, "mesh_size_mm": 6.0},
    )
    assert beam.ok, beam.error_message
    brief = {
        **CANTILEVER,
        "faces": [
            {"face_tag": "face-0001", "role": "clamped"},
            {"face_tag": "face-0002", "role": "supported", "fixed": ["z"]},
            {"face_tag": "face-0006", "role": "loaded", "pressure_mpa": 1.0},
        ],
    }
    set_env = h.invoke("cad.set_design_brief_3d", brief)
    assert set_env.ok, set_env.error_message
    assert set_env.result["supported_faces"] == [
        {"face_tag": "face-0002", "fixed": ["z"]}
    ]
    sim = h.invoke(
        "identify.simulate_sensor_readings_3d", {"workspace_dir": "box", "count": 12}
    )
    assert sim.ok, sim.error_message
    env = h.invoke(
        "identify.reconstruct_from_sensors_3d",
        {
            "workspace_dir": "box",
            "readings_path": sim.result["readings_path"],
            "alternative_supports": [["face-0001"]],
        },
    )
    assert env.ok, env.error_message
    chosen = next(c for c in env.result["candidates"] if c["selected"])
    assert chosen["clamped_faces"] == ["face-0001", "face-0002:z"]
    bad = h.invoke(
        "identify.reconstruct_from_sensors_3d",
        {
            "workspace_dir": "box",
            "readings_path": sim.result["readings_path"],
            "clamped_faces": [],
            "supported_faces": ["face-0002:z"],
        },
    )
    assert not bad.ok and "rigid body" in (bad.error_message or "")
