"""Five analyses on a part of the project: past yield, pressure, rubber, a tool, a blow.

Each takes the part's supports, loads and material from the project, and each still runs on
its built-in test piece when no part is named.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from piginot.geometry.mesh3d import make_brick_tet4_mesh
from piginot.harness import FormaMechAgentHarness, HarnessBudget
from piginot.harness.artifacts import KIND_INFO, ArtifactKind
from piginot.harness.contracts import HarnessEnvelope
from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace
from tests.geometry.shapes_3d import dome, plate_with_gap

PAST_YIELD = "multiphysics.solve_stateful_j2_3d"
PRESSURE = "fem.solve_follower_pressure_3d"
RUBBER = "fem.solve_visco_hysteresis_3d"
TOOL = "fem.solve_sdf_contact_3d"
BLOW = "multiphysics.solve_transient_dynamics_3d"
ALL = (PAST_YIELD, PRESSURE, RUBBER, TOOL, BLOW)

STEEL = {"preset": "steel-s355"}
SOFT = {
    "name": "soft rubber",
    "youngs_modulus_mpa": 3.0,
    "poisson_ratio": 0.45,
    "density_g_per_cm3": 1.1,
    "allowable_von_mises_mpa": 0.05,
}
PARTS: dict[str, tuple[Mapping[str, Any], str, list[dict[str, Any]]]] = {
    "bracket": (STEEL, "x_min", [{"face_tag": "x_max", "force_n": [0, 0, -2200]}]),
    "stand": (STEEL, "z_min", [{"face_tag": "z_max", "force_n": [0, 0, -3000]}]),
    "pad": (SOFT, "x_min", [{"face_tag": "z_max", "pressure_mpa": 0.003}]),
    "strap": (SOFT, "x_min", [{"face_tag": "x_max", "force_n": [60, 0, 0]}]),
    # A soft dome that stands on its flat back.
    "bumper": (SOFT, "z_min", [{"face_tag": "z_max", "force_n": [0, 0, -1]}]),
    # Its loaded face has a gap where its middle would be.
    "cover": (STEEL, "z_min", [{"face_tag": "z_max", "force_n": [0, 0, -300]}]),
}


def _add_part(h: FormaMechAgentHarness, folder: str) -> None:
    mesh = make_brick_tet4_mesh(60.0, 20.0, 8.0, 6, 2, 1)
    if folder == "bumper":
        mesh = dome(20.0, 12.0, 8.0, 4)
    elif folder == "cover":
        mesh = plate_with_gap((18.0, 26.0), (6.0, 14.0))
    Workbench3DWorkspace(h.workspace_root / folder).import_canonical_mesh(
        mesh, source="test"
    )
    material, held, loads = PARTS[folder]
    env = h.invoke(
        "cad.set_design_brief_3d",
        {
            "workspace_dir": folder,
            "material": material,
            "faces": [
                {"face_tag": held, "role": "clamped"},
                *({"role": "loaded", **load} for load in loads),
            ],
        },
    )
    assert env.ok, env.error_message


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> FormaMechAgentHarness:
    h = FormaMechAgentHarness(
        tmp_path_factory.mktemp("parts"), budget=HarnessBudget(max_fem_solves=200)
    )
    for folder in PARTS:
        _add_part(h, folder)
    return h


def _solved(env: HarnessEnvelope) -> dict[str, Any]:
    assert env.ok, env.error_message
    assert env.error_code is None, env.error_message
    assert env.result is not None
    doc = dict(env.result)
    assert doc["schema"] == "formamech.part-load-history-3d-v1"
    assert doc["converged"] is True
    assert env.receipt_sha256 == doc["receipt_sha256"]
    return doc


def _fields(h: FormaMechAgentHarness, rel: str) -> dict[str, np.ndarray]:
    with np.load(h.workspace_root / rel) as data:
        return {k: np.array(data[k]) for k in data.files}


def _checked_files(
    h: FormaMechAgentHarness, doc: Mapping[str, Any], kind: ArtifactKind, nodes: int
) -> None:
    """The document is on disk, and every state fits the mesh of the part."""
    info = KIND_INFO[kind]
    path = h.workspace_root / doc["workspace_dir"] / str(info.workspace_file)
    assert json.loads(path.read_text(encoding="utf-8")) == json.loads(json.dumps(doc))
    for state in doc["states"]:
        assert Path(state["fields_npz"]).name in info.with_files
        fields = _fields(h, state["fields_npz"])
        assert all(len(v) == nodes for v in fields.values())
        assert all(np.all(np.isfinite(v)) for v in fields.values())


NODES = 7 * 3 * 2
OTHER = {"tool_shape": "part", "tool_part_dir": "bumper"}


def test_bracket_loaded_past_yield_stays_bent(project: FormaMechAgentHarness) -> None:
    doc = _solved(project.invoke(PAST_YIELD, {"workspace_dir": "bracket"}))
    found = doc["findings"]
    # The bending stress at the clamp is 2200 N x 60 mm / (20 x 8^2 / 6) mm3 = 619 MPa.
    # The mesh reads it inside its single layer of elements, so yielding comes later, but
    # before the whole section flows (1.5 times that load) as it must.
    assert 355.0 / 619.0 < found["yield_load_factor"] < 1.5 * 355.0 / 619.0 * 1.1
    assert found["largest_plastic_strain"] > 0.0003
    assert (
        0.0 < found["permanent_displacement_mm"] < found["displacement_under_load_mm"]
    )
    assert "stays bent" in doc["meaning"]
    assert doc["settings"]["yield_stress_mpa"] == 355.0
    assert "S355" in doc["settings"]["yield_stress_source"]
    assert [s["id"] for s in doc["states"]] == ["loaded", "unloaded"]
    _checked_files(project, doc, ArtifactKind.PAST_YIELD, NODES)
    after = _fields(project, doc["states"][1]["fields_npz"])
    assert np.max(after["nodal_plastic_strain"]) > 0.0


def test_bracket_with_little_load_stays_elastic(project: FormaMechAgentHarness) -> None:
    doc = _solved(
        project.invoke(
            PAST_YIELD,
            {"workspace_dir": "bracket", "load_factor": 0.2, "load_steps": 2},
        )
    )
    assert doc["findings"]["largest_plastic_strain"] == 0.0
    assert "stays elastic" in doc["meaning"]


def test_pressure_turns_with_the_pad(project: FormaMechAgentHarness) -> None:
    doc = _solved(project.invoke(PRESSURE, {"workspace_dir": "pad"}))
    found = doc["findings"]
    assert found["max_displacement_mm"] > 1.0
    assert found["fixed_direction_displacement_mm"] > 0.0
    assert found["max_displacement_mm"] != pytest.approx(
        found["fixed_direction_displacement_mm"], rel=1.0e-3
    )
    assert doc["allowable_von_mises_mpa"] == 0.05
    assert "above the 0.05 MPa" in doc["meaning"]
    _checked_files(project, doc, ArtifactKind.UNDER_PRESSURE, NODES)

    own = {"pressure_mpa": 0.001, "pressure_faces": ["z_max"], "load_steps": 3}
    less = _solved(project.invoke(PRESSURE, {"workspace_dir": "pad", **own}))
    assert less["findings"]["max_displacement_mm"] < found["max_displacement_mm"]


def test_strap_softens_after_its_first_load(project: FormaMechAgentHarness) -> None:
    args = {"workspace_dir": "strap", "cycles": 2, "steps_per_cycle": 8}
    doc = _solved(project.invoke(RUBBER, args))
    first, second = doc["findings"]["cycles"]
    assert first["energy_lost_share"] > second["energy_lost_share"] > 0.0
    assert second["peak_displacement_mm"] > first["peak_displacement_mm"]
    assert [s["id"] for s in doc["states"]] == ["first_peak", "last_peak", "unloaded"]
    _checked_files(project, doc, ArtifactKind.RUBBER_CYCLES, NODES)

    plain = {
        **args,
        "softening": False,
        "stiffness_ratios": [],
        "relaxation_times_s": [],
    }
    elastic = _solved(project.invoke(RUBBER, plain))
    assert abs(elastic["findings"]["cycles"][0]["energy_lost_share"]) < 0.02


def test_punch_dents_the_stand(project: FormaMechAgentHarness) -> None:
    args = {
        "workspace_dir": "stand",
        "tool_shape": "round_punch",
        "tool_radius_mm": 4.0,
        "force_n": 60_000.0,
        "contact_mesh_size_mm": 4.0,
        "load_steps": 3,
    }
    doc = _solved(project.invoke(TOOL, args))
    found = doc["findings"]
    assert found["tool_force_n"] == pytest.approx(60_000.0, rel=0.011)
    assert found["contact_resolved"] is True
    # 60 kN on a face of 50 mm2: far beyond the yield stress of the steel.
    assert found["mean_contact_pressure_mpa"] > 900.0
    assert found["dent_mm"] > 0.0
    assert "dent" in doc["meaning"]
    assert doc["settings"]["contact_face"] == "z_max"
    assert [s["id"] for s in doc["states"]] == ["pressed", "lifted"]
    _checked_files(project, doc, ArtifactKind.TOOL_CONTACT, NODES)

    # The finer mesh under the tool has its own surface to look at.
    close_up = json.loads(
        (project.workspace_root / doc["close_up"]["mesh"]).read_text(encoding="utf-8")
    )
    assert close_up["node_count"] > NODES
    pressed = _fields(project, doc["close_up"]["fields"]["pressed"])
    assert len(pressed["nodal_displacement"]) == len(close_up["nodes_mm"])
    assert np.max(close_up["triangles"]) == len(close_up["nodes_mm"]) - 1
    assert np.max(pressed["nodal_contact_pressure_mpa"]) > 900.0


def test_contact_too_narrow_for_the_mesh_has_no_size(
    project: FormaMechAgentHarness,
) -> None:
    args = {
        "workspace_dir": "stand",
        "tool_shape": "roller",
        "with_yielding": False,
        "contact_mesh_size_mm": 8.0,
        "load_steps": 2,
    }
    doc = _solved(project.invoke(TOOL, args))
    found = doc["findings"]
    # The force comes from the brief.
    assert found["tool_force_n"] == pytest.approx(3000.0, rel=0.011)
    assert "z_max" in doc["settings"]["force_source"]
    assert found["contact_resolved"] is False
    assert found["mean_contact_pressure_mpa"] is None
    assert found["contact_area_mm2"] is None
    # Hertz for 50 N/mm on a roller of 5 mm: half width 0.039 mm.
    assert found["estimated_contact_pressure_mpa"] == pytest.approx(642.0, rel=0.02)
    assert "By formula" in doc["meaning"] and "yield" not in doc["meaning"]
    assert any("narrower than the elements" in w for w in doc["warnings"])


def test_ball_goes_beside_a_gap_and_says_so(project: FormaMechAgentHarness) -> None:
    args = {
        "workspace_dir": "cover",
        "with_yielding": False,
        "contact_mesh_size_mm": 2.0,
        "load_steps": 1,
    }
    doc = _solved(project.invoke(TOOL, args))
    # Left of the gap are 18 mm, right of it 14 mm.
    assert doc["settings"]["aim_mm"] == pytest.approx([9.0, 10.0, 4.0], abs=1.5)
    assert any("a hole or a gap" in w and "aim_mm" in w for w in doc["warnings"])


def test_ball_on_an_edge_gets_no_pressure(project: FormaMechAgentHarness) -> None:
    args = {
        "workspace_dir": "stand",
        "aim_mm": [62.0, 10.0, 8.0],
        "tool_radius_mm": 4.0,
        "force_n": 300.0,
        "contact_mesh_size_mm": 2.0,
        "load_steps": 2,
    }
    doc = _solved(project.invoke(TOOL, args))
    found = doc["findings"]
    assert found["tool_force_n"] == pytest.approx(300.0, rel=0.011)
    assert found["contact_resolved"] is False
    for name in (
        "contact_area_mm2",
        "mean_contact_pressure_mpa",
        "estimated_contact_pressure_mpa",
        "largest_plastic_strain",
        "dent_mm",
    ):
        assert found[name] is None
    assert "rests on an edge of your part" in doc["meaning"]
    assert "yield" not in doc["meaning"] and "dent" not in doc["meaning"]
    assert any("perfectly sharp" in w for w in doc["warnings"])


def test_another_part_is_pressed_in(project: FormaMechAgentHarness) -> None:
    args = {
        "workspace_dir": "stand",
        "tool_shape": "part",
        "tool_part_dir": "bumper",
        "force_n": 4.0,
        "load_steps": 2,
    }
    doc = _solved(project.invoke(TOOL, args))
    found, settings = doc["findings"], doc["settings"]
    assert found["tool_force_n"] == pytest.approx(4.0, rel=0.011)
    # The bumper is modelled standing on its back, and comes from above.
    assert settings["tool_part_held_faces"] == ["z_min"]
    assert settings["tool_part_turned_deg"] == pytest.approx(180.0)
    assert settings["press_direction"] == [0.0, 0.0, -1.0]
    assert settings["tool_part_youngs_modulus_mpa"] == pytest.approx(3.0)
    # Hertz for 3 MPa and a ball of 20 mm on something hard, as the steel is.
    together = 3.0 / (1.0 - 0.45**2)
    half = (0.75 * 4.0 * 20.0 / together) ** (1.0 / 3.0)
    assert found["contact_area_mm2"] == pytest.approx(np.pi * half**2, rel=0.2)
    assert found["mean_contact_pressure_mpa"] == pytest.approx(
        4.0 / (np.pi * half**2), rel=0.2
    )
    assert found["other_part_peak_von_mises_mpa"] > 0.05
    assert "the other part pushes with" in doc["meaning"]
    assert "in the other part" in doc["meaning"] and "its brief" in doc["meaning"]
    # The steel brings its yield stress, and is far from it.
    assert found["largest_plastic_strain"] == 0.0
    _checked_files(project, doc, ArtifactKind.TOOL_CONTACT, NODES)

    # The close-up shows both parts, one behind the other.
    close_up = json.loads(
        (project.workspace_root / doc["close_up"]["mesh"]).read_text(encoding="utf-8")
    )
    shown = {str(group["face_tag"]) for group in close_up["face_groups"]}
    assert {"part:z_max", "pressed:z_max"} <= shown
    pressed = _fields(project, doc["close_up"]["fields"]["pressed"])
    assert len(pressed["nodal_displacement"]) == len(close_up["nodes_mm"])
    height = np.asarray(close_up["nodes_mm"])[:, 2]
    touched = pressed["nodal_contact_pressure_mpa"] > 0.0
    assert np.any(touched & (height > 8.0 + 1.0e-9)) and np.any(
        touched & (height <= 8.0)
    )

    used = {row["path"] for row in project.read_ledger()[-1]["used_files"]}
    assert "bumper/geometry_3d/preview_3d.json" in used
    assert "bumper/design_brief_3d.json" in used


def test_sudden_load_counts_more(project: FormaMechAgentHarness) -> None:
    args = {"workspace_dir": "bracket", "load_factor": 0.2, "end_time_s": 6.0e-4}
    doc = _solved(project.invoke(BLOW, args))
    found = doc["findings"]
    assert 1.6 < found["amplification"] < 2.05
    # A clamped steel bar, 60 mm long and 8 mm thick: 0.162 h / L^2 sqrt(E / rho).
    assert found["first_frequency_hz"] == pytest.approx(1861.0, rel=0.1)
    assert doc["settings"]["density_g_per_cm3"] == pytest.approx(7.85)
    _checked_files(project, doc, ArtifactKind.SUDDEN_LOAD, NODES)

    pulse = {
        **args,
        "load_shape": "half_sine",
        "pulse_duration_s": 0.001,
        "end_time_s": 0.001,
    }
    slow = _solved(project.invoke(BLOW, pulse))
    # A push that takes two swings to rise and fall is more like a slow load.
    assert slow["findings"]["amplification"] < 0.85 * found["amplification"]


def test_result_goes_on_to_an_export(project: FormaMechAgentHarness) -> None:
    env = project.invoke(
        PAST_YIELD, {"workspace_dir": "bracket", "load_steps": 4, "unload": False}
    )
    doc = _solved(env)
    assert "export.vtu_or_glb_3d" in env.allowed_next_actions
    out = project.invoke(
        "export.vtu_or_glb_3d",
        {
            "workspace_dir": "bracket",
            "fields_npz": doc["states"][0]["fields_npz"],
            "output_path": "bent.vtu",
        },
    )
    assert out.ok, out.error_message
    assert (project.workspace_root / "bent.vtu").is_file()


def test_run_names_the_files_it_read_and_wrote(project: FormaMechAgentHarness) -> None:
    project.invoke(PAST_YIELD, {"workspace_dir": "bracket", "load_steps": 2})
    entry = project.read_ledger()[-1]
    used = {row["path"] for row in entry["used_files"]}
    assert any("bracket/" in p and "brief" in p for p in used)
    made = {row["path"] for row in entry["generated_files"]}
    assert "bracket/results_3d/past_yield.json" in made


def test_plan_wants_the_part_only_when_one_is_named(
    project: FormaMechAgentHarness,
) -> None:
    def ready(args: dict[str, Any]) -> bool:
        plan = project.check_plan([{"capability": PAST_YIELD, "arguments": args}])
        return bool(plan["verdict"] == "READY")

    assert ready({"workspace_dir": "bracket"})
    assert ready({})
    assert not ready({"workspace_dir": "nowhere"})


def test_plan_wants_the_part_that_is_pressed_in(project: FormaMechAgentHarness) -> None:
    def rows(folder: str) -> dict[str, str]:
        args = {"workspace_dir": "stand", "tool_shape": "part", "tool_part_dir": folder}
        plan = project.check_plan([{"capability": TOOL, "arguments": args}])
        return {str(n["path"]): str(n["status"]) for n in plan["steps"][0]["needs"]}

    assert rows("bumper")["bumper/geometry_3d/preview_3d.json"] == "present"
    assert rows("nowhere")["nowhere/geometry_3d/preview_3d.json"] == "missing"


# -- when it does not work out ---------------------------------------------------------------


def test_a_run_that_reaches_its_time_limit_keeps_its_steps(tmp_path: Path) -> None:
    h = FormaMechAgentHarness(tmp_path, budget=HarnessBudget(max_fem_solves=9))
    _add_part(h, "bracket")
    # Opening the part takes most of a second: nothing is left for the solve.
    h.limit_calls_to(1.0e6)
    whole = _solved(
        h.invoke(PAST_YIELD, {"workspace_dir": "bracket", "load_steps": 40})
    )
    assert whole["converged"] is True

    import piginot.harness.session as session

    share = session._SOLVE_TIME_SHARE
    session._SOLVE_TIME_SHARE = 1.0e-9
    try:
        env = h.invoke(PAST_YIELD, {"workspace_dir": "bracket"})
    finally:
        session._SOLVE_TIME_SHARE = share
    assert env.ok and env.result is not None
    assert env.error_code == "LOAD_PATH_INCOMPLETE"
    assert env.result["findings"] == {} and env.result["states"] == []
    assert "no answer" in env.result["meaning"]
    assert "--max-call-seconds" in env.recovery_hint
    assert "coarser mesh" in env.recovery_hint


@pytest.mark.parametrize(
    ("capability", "args", "message"),
    [
        (PAST_YIELD, {"nx": 3}, "nx"),
        (TOOL, {"depth_mm": 0.1, "force_n": 5.0}, "not both"),
        (TOOL, {"contact_face": "z_min"}, "supported"),
        (TOOL, {"contact_face": "x_max"}, "nothing pushes"),
        (TOOL, {"contact_face": "nose"}, "nose"),
        (TOOL, {"tool_shape": "part"}, "tool_part_dir"),
        (TOOL, {"tool_part_dir": "bumper"}, 'tool_shape "part"'),
        (TOOL, {"tool_shape": "block", "tool_radius_mm": 3.0}, "tool_radius_mm"),
        (TOOL, {**OTHER, "tool_part_dir": "nowhere"}, "nowhere"),
        (TOOL, {**OTHER, "tool_part_dir": "../out"}, "out"),
        (TOOL, {**OTHER, "tool_part_held_faces": ["nose"]}, "nose"),
        (TOOL, {**OTHER, "tool_part_in_place": True}, "overlap"),
        (
            TOOL,
            {**OTHER, "tool_part_in_place": True, "aim_mm": [1.0, 2.0, 3.0]},
            "aim_mm",
        ),
        (PRESSURE, {}, "pressure"),
        (PRESSURE, {"pressure_faces": ["nose"], "pressure_mpa": 1.0}, "nose"),
        (BLOW, {"pulse_duration_s": 0.1}, "half_sine"),
        (RUBBER, {"stiffness_ratios": [0.1, 0.2]}, "relaxation_times_s"),
    ],
)
def test_calls_that_can_not_be_answered_say_why(
    project: FormaMechAgentHarness, capability: str, args: dict[str, Any], message: str
) -> None:
    env = project.invoke(capability, {"workspace_dir": "stand", **args})
    assert not env.ok
    assert message in str(env.error_message)


def test_part_without_a_brief_needs_the_numbers(tmp_path: Path) -> None:
    h = FormaMechAgentHarness(tmp_path, budget=HarnessBudget(max_fem_solves=9))
    sample = {"workspace_dir": "bracket", "template": "box", "mesh_size_mm": 9.0}
    assert h.invoke("cad.generate_sample_3d", sample).ok
    for capability, wanted in ((PAST_YIELD, "yield_stress_mpa"), (BLOW, "density")):
        env = h.invoke(
            capability, {"workspace_dir": "bracket", "youngs_modulus_mpa": 210_000.0}
        )
        assert not env.ok, capability
        assert wanted in str(env.error_message)


@pytest.mark.parametrize("capability", ALL)
def test_schema_says_which_arguments_belong_to_the_part(
    project: FormaMechAgentHarness, capability: str
) -> None:
    schema = project.registry.get(capability)[0].input_schema
    part = set(schema["x-part-arguments"])
    piece = set(schema["x-test-piece-arguments"])
    names = set(schema["properties"])
    assert "workspace_dir" in part and piece
    assert part | piece <= names and not part & piece
