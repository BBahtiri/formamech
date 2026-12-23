"""The load at which a part of the project breaks, from its brief to the files of a result."""

from __future__ import annotations

import itertools
import json
import math
import time
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from piginot.geometry.mesh3d import CanonicalMesh3D, make_brick_tet4_mesh
from piginot.harness import FormaMechAgentHarness, HarnessBudget
from piginot.harness.artifacts import KIND_INFO, ArtifactKind
from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace

BREAK = "multiphysics.solve_phase_field_fracture_3d"
BEND = "multiphysics.solve_stateful_j2_3d"
#: Quick, and good enough to see what is said about a result.
QUICK = {"max_nodes": 2_000, "follow_until_share": 0.7}

#: A rubber strap, and the cut 5 mm deep in its edge.
RUBBER = {
    "name": "Natural rubber",
    "youngs_modulus_mpa": 3.0,
    "poisson_ratio": 0.45,
    "allowable_von_mises_mpa": 10.0,
}
STRAP = make_brick_tet4_mesh(30.0, 16.0, 1.6, 6, 3, 1)
CUT = {
    "with_crack": True,
    "crack_center_mm": [15.0, -195.0, 0.8],
    "crack_normal": [1.0, 0.0, 0.0],
    "crack_radius_mm": 200.0,
}


def _add_part(
    h: FormaMechAgentHarness,
    folder: str,
    material: Mapping[str, Any],
    mesh: CanonicalMesh3D | None = None,
    force: tuple[float, float, float] = (0.0, 0.0, -500.0),
) -> None:
    Workbench3DWorkspace(h.workspace_root / folder).import_canonical_mesh(
        mesh or make_brick_tet4_mesh(40.0, 10.0, 10.0, 8, 2, 2), source="test"
    )
    env = h.invoke(
        "cad.set_design_brief_3d",
        {
            "workspace_dir": folder,
            "material": dict(material),
            "faces": [
                {"face_tag": "x_min", "role": "clamped"},
                {"face_tag": "x_max", "role": "loaded", "force_n": list(force)},
            ],
        },
    )
    assert env.ok, env.error_message


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> FormaMechAgentHarness:
    h = FormaMechAgentHarness(
        tmp_path_factory.mktemp("parts"), budget=HarnessBudget(max_fem_solves=200)
    )
    _add_part(h, "arm", {"preset": "cast-iron-gjl-250"})
    _add_part(h, "lintel", {"preset": "concrete-c30-37"})
    _add_part(h, "hook", {"preset": "steel-s355"})
    _add_part(h, "strap", RUBBER, STRAP, (20.0, 0.0, 0.0))
    return h


@pytest.fixture(scope="module")
def broken(project: FormaMechAgentHarness) -> dict[str, Any]:
    env = project.invoke(
        BREAK, {"workspace_dir": "arm", **QUICK, "follow_until_share": 0.4}
    )
    assert env.ok and env.error_code is None, env.error_message
    assert env.result is not None and env.receipt_sha256 == env.result["receipt_sha256"]
    return dict(env.result)


def test_a_cast_iron_arm_says_at_which_load_it_breaks(broken: dict[str, Any]) -> None:
    found, settings = broken["findings"], broken["settings"]
    assert broken["schema"] == "formamech.part-load-history-3d-v1"
    assert broken["converged"] is True and found["highest_load_known"] is True
    factor = found["highest_load_factor"]
    assert found["highest_load_n"] == pytest.approx(500.0 * factor)
    assert f"{factor:.3g} times the stated load" in broken["meaning"]
    assert "The crack starts at" in broken["meaning"] and "x_min" in broken["meaning"]
    # Taken from the material of the brief, and said so.
    assert settings["tensile_strength_mpa"] == 250.0
    assert settings["fracture_energy_n_per_mm"] == 1.9
    assert "Grey cast iron" in settings["strength_and_toughness_source"]
    assert settings["crack_model"] == "cohesive" and settings["softening"] == "linear"
    assert broken["material_model"] == "linear_elastic"
    assert any("worst flaw" in text for text in broken["limits"])


def test_its_files_fit_the_part_and_hold_the_crack(
    project: FormaMechAgentHarness, broken: dict[str, Any]
) -> None:
    root = project.workspace_root
    info = KIND_INFO[ArtifactKind.BREAKING_LOAD]
    saved = root / "arm" / str(info.workspace_file)
    assert json.loads(saved.read_text(encoding="utf-8")) == json.loads(
        json.dumps(broken)
    )
    assert broken["states"][0]["id"] == "highest_load"
    for state in broken["states"]:
        assert Path(state["fields_npz"]).name in info.with_files
        with np.load(root / state["fields_npz"]) as fields:
            assert {"nodal_damage", "nodal_strength_used"} <= set(fields.files)
            assert all(len(fields[name]) == 9 * 3 * 3 for name in fields.files)
    close_up = broken["close_up"]
    shown = json.loads((root / close_up["mesh"]).read_text(encoding="utf-8"))
    for state in broken["states"]:
        with np.load(root / close_up["fields"][state["id"]]) as fields:
            assert len(fields["nodal_damage"]) == len(shown["nodes_mm"])
    last = broken["states"][-1]["id"]
    crack = json.loads((root / close_up["cracks"][last]).read_text(encoding="utf-8"))
    points = np.asarray(crack["nodes_mm"])
    assert len(points) == len(crack["displacement_mm"])
    assert np.asarray(crack["triangles"]).max() == len(points) - 1
    assert points[:, 0].max() < 15.0  # it is at the clamped end
    # Everything is on the ledger, so other steps can take it up.
    made = project.read_ledger()[-1]["artifact_paths"]
    assert {close_up["mesh"], close_up["cracks"][last]} <= set(made)


@pytest.mark.parametrize(
    ("folder", "args", "said"),
    [
        ("hook", {}, "fracture_toughness_kic_mpa_sqrt_m from its datasheet"),
        ("hook", {"fracture_toughness_kic_mpa_sqrt_m": 60.0}, "give tensile_strength"),
        (
            "arm",
            {
                "fracture_toughness_kic_mpa_sqrt_m": 15.0,
                "fracture_toughness_gc_n_per_mm": 2.0,
            },
            "not both",
        ),
        ("arm", {"with_crack": True, "crack_radius_mm": 2.0}, "crack_center_mm, crack"),
        ("arm", {"crack_radius_mm": 2.0}, "only with with_crack true"),
        ("arm", {"intact_faces": ["front"]}, "no face front"),
        ("arm", {"load_steps": 4}, "only for the built-in test piece"),
        (
            "arm",
            {"crack_model": "at1", "softening": "linear"},
            'crack_model "cohesive"',
        ),
        ("strap", CUT, "give its tear energy"),
        ("strap", {**CUT, "fracture_toughness_kic_mpa_sqrt_m": 1.0}, "for stiff mate"),
        ("strap", {"fracture_toughness_gc_n_per_mm": 4.0}, "from a cut that it has"),
    ],
)
def test_what_is_missing_or_does_not_fit_is_named(
    project: FormaMechAgentHarness, folder: str, args: Mapping[str, Any], said: str
) -> None:
    env = project.invoke(BREAK, {"workspace_dir": folder, **args})
    assert not env.ok and env.error_code == "INVALID_ARGUMENTS"
    assert said in str(env.error_message)


def test_the_values_of_the_call_count_before_those_of_the_brief(
    project: FormaMechAgentHarness,
) -> None:
    env = project.invoke(
        BREAK,
        {"workspace_dir": "lintel", **QUICK, "tensile_strength_mpa": 4.0},
    )
    assert env.result is not None and env.error_code is None, env.error_message
    settings = env.result["settings"]
    assert settings["tensile_strength_mpa"] == 4.0
    assert settings["fracture_energy_n_per_mm"] == 0.14
    assert settings["softening"] == "concrete"
    assert settings["strength_and_toughness_source"].startswith("as given in the call")
    assert "Concrete" in settings["strength_and_toughness_source"]


def test_a_metal_that_yields_first_is_told_apart(
    project: FormaMechAgentHarness,
) -> None:
    env = project.invoke(
        BREAK,
        {
            "workspace_dir": "hook",
            **QUICK,
            "tensile_strength_mpa": 900.0,
            "fracture_toughness_kic_mpa_sqrt_m": 40.0,
        },
    )
    assert env.result is not None and env.error_code is None, env.error_message
    assert "yields at" in env.result["warnings"][0]
    assert "not its breaking load" in env.result["warnings"][0]
    # The other way round: a brittle material has no yield stress to load past.
    env = project.invoke(BEND, {"workspace_dir": "arm"})
    assert not env.ok and BREAK in str(env.error_message)


def test_a_part_that_is_cracked_already_needs_no_strength(
    project: FormaMechAgentHarness,
) -> None:
    env = project.invoke(
        BREAK,
        {
            "workspace_dir": "hook",
            **QUICK,
            "fracture_toughness_kic_mpa_sqrt_m": 5.0,
            "with_crack": True,
            "crack_center_mm": [12.0, 5.0, 10.0],
            "crack_normal": [1.0, 0.0, 0.0],
            "crack_radius_mm": 4.0,
        },
    )
    assert env.result is not None and env.error_code is None, env.error_message
    assert env.result["settings"]["crack_model"] == "at1"
    assert env.result["settings"]["with_crack"] is True
    assert env.result["findings"]["highest_load_known"] is True
    # The crack is there to see at the highest load too.
    assert "highest_load" in env.result["close_up"]["cracks"]


def test_a_cut_in_a_rubber_part_tears_on_at_large_strains(
    project: FormaMechAgentHarness,
) -> None:
    env = project.invoke(
        BREAK,
        {
            "workspace_dir": "strap",
            **CUT,
            "fracture_toughness_gc_n_per_mm": 4.0,
            "length_scale_lc_mm": 3.0,
            "max_nodes": 6_000,
            "follow_until_share": 0.98,
        },
    )
    assert env.result is not None and env.error_code is None, env.error_message
    found, settings = env.result["findings"], env.result["settings"]
    factor, moved = found["highest_load_factor"], found["movement_at_highest_load_mm"]
    assert found["highest_load_n"] == pytest.approx(20.0 * factor)
    # A third longer than it was: small strains would not say this.
    assert moved > 8.0
    assert "the cut tears on at" in env.result["meaning"].lower()
    assert f"moved by {moved:.3g} mm" in env.result["meaning"]
    assert settings["crack_model"] == "rubber" and settings["large_strains"] is True
    assert env.result["material_model"] != "linear_elastic"
    assert any("speed of the tear" in text for text in env.result["limits"])


def test_a_run_out_of_time_says_what_the_part_held_and_what_to_change(
    project: FormaMechAgentHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The clock jumps past the limit of the call once a few steps are solved.
    looks = itertools.count()
    clock = SimpleNamespace(
        perf_counter=lambda: math.inf if next(looks) > 25 else time.perf_counter()
    )
    monkeypatch.setattr("piginot.stateful.crack_path_3d.time", clock)
    env = project.invoke(BREAK, {"workspace_dir": "arm", **QUICK})
    assert env.result is not None and env.error_code == "LOAD_PATH_INCOMPLETE"
    assert env.recovery_hint.startswith("The result is solved up to")
    assert "times the stated load" in env.recovery_hint
    assert "Lower max_nodes" in env.recovery_hint
    # That one belongs to the test piece.
    assert "load_steps" not in env.recovery_hint
    assert env.result["meaning"].startswith("The part did not break up to")
    assert env.result["findings"]["highest_load_known"] is False
    assert env.suggested_arguments is None


def test_the_mesh_stays_within_what_a_session_allows(tmp_path: Path) -> None:
    h = FormaMechAgentHarness(
        tmp_path, budget=HarnessBudget(max_fem_solves=10, max_dofs=9_000)
    )
    _add_part(h, "arm", {"preset": "cast-iron-gjl-250"})
    env = h.invoke(BREAK, {"workspace_dir": "arm", "follow_until_share": 0.9})
    assert env.result is not None, env.error_message
    assert "kept to 1500 nodes at the start, not 12000" in env.result["warnings"][0]
    assert env.result["findings"]["nodes"] <= 3_000


@pytest.mark.parametrize("method", ["staggered", "monolithic"])
def test_the_test_piece_takes_every_model_and_both_methods(
    project: FormaMechAgentHarness, method: str
) -> None:
    env = project.invoke(
        BREAK,
        {
            "method": method,
            "crack_model": "cohesive",
            "tensile_strength_mpa": 100.0,
            "length_scale_lc_mm": 0.5,
            "end_displacement_x_mm": 0.01,
            "output_dir": f"piece_{method}",
        },
    )
    assert env.result is not None and env.error_code is None, env.error_message
    assert env.result["convergence"]["solver"] == "phase-field-cohesive"
