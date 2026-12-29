"""The load cycles that a part of the project takes, from its brief to the files of a result."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

from piginot.geometry.mesh3d import make_brick_tet4_mesh
from piginot.harness import FormaMechAgentHarness, HarnessBudget
from piginot.harness.artifacts import KIND_INFO, ArtifactKind
from piginot.harness.domains.part_fatigue import _in_words, in_cycles
from piginot.stateful.part_histories_3d import PartHistory
from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace

LIFE = "multiphysics.solve_fatigue_life_3d"
#: Quick, and good enough to see what is said about a result.
QUICK = {"max_nodes": 2_500}
#: The S-N curve of a plastic, whose crack growth nobody has measured.
PLASTIC = {
    "load_factor": 0.2,
    "youngs_modulus_mpa": 2_300.0,
    "poisson_ratio": 0.38,
    "ultimate_tensile_mpa": 65.0,
    "fatigue_strength_coeff_mpa": 100.0,
    "fatigue_strength_exp": -0.1,
}


def _add_part(
    h: FormaMechAgentHarness, folder: str, material: Mapping[str, Any]
) -> None:
    Workbench3DWorkspace(h.workspace_root / folder).import_canonical_mesh(
        make_brick_tet4_mesh(40.0, 10.0, 10.0, 8, 2, 2), source="test"
    )
    env = h.invoke(
        "cad.set_design_brief_3d",
        {
            "workspace_dir": folder,
            "material": material,
            "faces": [
                {"face_tag": "x_min", "role": "clamped"},
                {"face_tag": "x_max", "role": "loaded", "force_n": [0, 0, -500]},
            ],
        },
    )
    assert env.ok, env.error_message


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> FormaMechAgentHarness:
    h = FormaMechAgentHarness(
        tmp_path_factory.mktemp("parts"), budget=HarnessBudget(max_fem_solves=200)
    )
    _add_part(h, "arm", {"preset": "aluminium-6061-t6"})
    _add_part(h, "hook", {"preset": "titanium-ti-6al-4v"})
    _add_part(
        h,
        "clip",
        {
            "name": "my plastic",
            "youngs_modulus_mpa": 2_300.0,
            "poisson_ratio": 0.38,
            "density_kg_m3": 1_200.0,
            "allowable_von_mises_mpa": 60.0,
        },
    )
    return h


@pytest.fixture(scope="module")
def worn(project: FormaMechAgentHarness) -> dict[str, Any]:
    # Enough nodes to follow the crack until the arm breaks.
    env = project.invoke(
        LIFE, {"workspace_dir": "arm", "max_nodes": 3_500, "planned_cycles": 1.0e4}
    )
    assert env.ok and env.error_code is None, env.error_message
    assert env.result is not None and env.receipt_sha256 == env.result["receipt_sha256"]
    return dict(env.result)


def test_an_aluminium_arm_says_how_many_load_cycles_it_takes(
    worn: dict[str, Any],
) -> None:
    found, settings, says = worn["findings"], worn["settings"], worn["meaning"]
    assert worn["schema"] == "formamech.part-load-history-3d-v1"
    assert worn["converged"] is True and found["never_breaks"] is False
    total, until = found["cycles_to_break"], found["cycles_until_crack"]
    assert total > until + found["cycles_while_small"] - 1.0e-6 * total
    assert f"The part breaks after about {in_cycles(total)} load cycles." in says
    assert f"A crack starts at ({found['crack_starts_at_mm'][0]:.3g}" in says
    assert found["takes_planned_cycles"] is (total >= 1.0e4)
    assert ("times the 10,000 it has to take" in says) is (total >= 1.0e4)
    # Everything that was not given is said, with where it comes from.
    assert "uniform material law" in settings["sn_curve_source"]
    assert (
        settings["crack_growth_source"] == "upper bound of BS 7910 for aluminium in air"
    )
    assert settings["paris_m"] == 3.0
    assert "Aluminium 6061-T6" in settings["toughness_source"]
    assert worn["material_model"] == "linear_elastic"
    assert any("S-N curve is that of smooth bars" in text for text in worn["limits"])
    (estimate,) = [w for w in worn["warnings"] if "from the tensile strength" in w]
    assert "factor of about 4" in estimate


def test_its_files_fit_the_part_and_hold_the_crack(
    project: FormaMechAgentHarness, worn: dict[str, Any]
) -> None:
    root = project.workspace_root
    info = KIND_INFO[ArtifactKind.FATIGUE_LIFE]
    saved = root / "arm" / str(info.workspace_file)
    assert json.loads(saved.read_text(encoding="utf-8")) == json.loads(json.dumps(worn))
    assert worn["states"][0]["id"] == "crack_starts"
    for state in worn["states"]:
        assert Path(state["fields_npz"]).name in info.with_files
        with np.load(root / state["fields_npz"]) as fields:
            assert "nodal_damage" in fields.files
            assert all(len(fields[name]) == 9 * 3 * 3 for name in fields.files)
    last = worn["states"][-1]["id"]
    crack = json.loads(
        (root / worn["close_up"]["cracks"][last]).read_text(encoding="utf-8")
    )
    assert np.asarray(crack["nodes_mm"])[:, 0].max() < 15.0  # at the clamped end
    history = worn["history"]
    assert len(history["peak_cycles"]) == len(history["peak_crack_area_mm2"])
    made = project.read_ledger()[-1]["artifact_paths"]
    assert {worn["close_up"]["mesh"], worn["close_up"]["cracks"][last]} <= set(made)


def test_a_crack_that_is_there_grows_from_the_first_cycle(
    project: FormaMechAgentHarness, worn: dict[str, Any]
) -> None:
    cracked = {
        "workspace_dir": "arm",
        **QUICK,
        "with_crack": True,
        "crack_center_mm": [8.0, 5.0, 10.0],
        "crack_normal": [1.0, 0.0, 0.0],
        "crack_radius_mm": 3.0,
    }
    env = project.invoke(LIFE, {**cracked, "planned_cycles": 100.0})
    # With so few nodes it is not followed to its end, and says so.
    assert env.error_code == "LOAD_PATH_INCOMPLETE"
    assert env.result is not None
    found, says = env.result["findings"], env.result["meaning"]
    assert found["cycles_until_crack"] is None and found["cycles_to_break"] is None
    solved = found["cycles_solved"]
    assert 100.0 < solved < 0.01 * worn["findings"]["cycles_to_break"]
    assert f"The part takes at least {in_cycles(solved)} load cycles" in says
    assert found["takes_planned_cycles"] is True and "the 100 it has to take" in says
    # The curve starts with the crack as it is: half a circle of 3 mm.
    first = env.result["history"]["peak_crack_area_mm2"][1]
    assert first == pytest.approx(0.5 * np.pi * 9.0, rel=0.05)


def test_a_part_that_can_not_take_the_load_once(
    project: FormaMechAgentHarness,
) -> None:
    env = project.invoke(
        LIFE,
        {
            "workspace_dir": "arm",
            "max_nodes": 4_500,
            "load_factor": 6.0,
            "with_crack": True,
            "crack_center_mm": [8.0, 5.0, 10.0],
            "crack_normal": [1.0, 0.0, 0.0],
            "crack_radius_mm": 3.0,
            "planned_cycles": 1_000.0,
        },
    )
    assert env.result is not None and env.error_code is None, env.error_message
    assert env.result["findings"]["cycles_to_break"] == 0.0
    assert env.result["findings"]["takes_planned_cycles"] is False
    says = env.result["meaning"]
    assert says.startswith("The part does not stand this load even once.")
    assert "so it does not last" in says


def test_without_the_growth_law_only_the_start_of_a_crack_is_told(
    project: FormaMechAgentHarness,
) -> None:
    env = project.invoke(LIFE, {"workspace_dir": "clip", **QUICK, **PLASTIC})
    assert env.result is not None and env.error_code is None, env.error_message
    found, says = env.result["findings"], env.result["meaning"]
    assert found["cycles_until_crack"] > 1.0 and found["cycles_to_break"] is None
    assert "is not known without the crack growth law" in says
    assert "breaks after" not in says
    assert "crack_growth_source" not in env.result["settings"]
    assert "toughness_source" not in env.result["settings"]
    assert any("not until the part breaks" in w for w in env.result["warnings"])
    # The curve was given, so nothing is said of an estimate.
    assert not any("from the tensile strength" in w for w in env.result["warnings"])
    # A plan that the start of the crack covers already is a plan that it lasts.
    planned = {"planned_cycles": 0.5 * found["cycles_until_crack"]}
    env = project.invoke(LIFE, {"workspace_dir": "clip", **QUICK, **PLASTIC, **planned})
    assert env.result is not None
    assert env.result["findings"]["takes_planned_cycles"] is True
    planned = {"planned_cycles": 2.0 * found["cycles_until_crack"]}
    env = project.invoke(LIFE, {"workspace_dir": "clip", **QUICK, **PLASTIC, **planned})
    assert env.result is not None
    assert env.result["findings"]["takes_planned_cycles"] is None


def test_a_load_that_yields_the_metal_every_time_is_told(
    project: FormaMechAgentHarness,
) -> None:
    env = project.invoke(
        LIFE,
        {"workspace_dir": "arm", **QUICK, "load_factor": 5.0, "load_ratio": -1.0},
    )
    assert env.result is not None and env.error_code is None, env.error_message
    assert "The metal flows in every cycle there" in env.result["warnings"][0]


@pytest.mark.parametrize(
    ("folder", "args", "said"),
    [
        ("clip", {}, "how the material wears under load cycles is not known"),
        ("hook", {}, "fracture_toughness_kic_mpa_sqrt_m from its datasheet"),
        ("arm", {"paris_m": 3.0}, "both paris_c_mm_per_cycle and paris_m"),
        (
            "clip",
            {
                **PLASTIC,
                "with_crack": True,
                "crack_center_mm": [8.0, 5.0, 10.0],
                "crack_normal": [1.0, 0.0, 0.0],
                "crack_radius_mm": 3.0,
            },
            "not how it grows",
        ),
        (
            "arm",
            {
                "fracture_toughness_kic_mpa_sqrt_m": 15.0,
                "fracture_toughness_gc_n_per_mm": 2.0,
            },
            "not both",
        ),
        ("arm", {"crack_radius_mm": 2.0}, "only with with_crack true"),
        ("arm", {"intact_faces": ["front"]}, "no face front"),
    ],
)
def test_what_is_missing_or_does_not_fit_is_named(
    project: FormaMechAgentHarness, folder: str, args: Mapping[str, Any], said: str
) -> None:
    env = project.invoke(LIFE, {"workspace_dir": folder, **args})
    assert not env.ok and env.error_code == "INVALID_ARGUMENTS"
    assert said in str(env.error_message)


@pytest.mark.parametrize(
    ("count", "words"),
    [
        (0.2, "less than one"),
        (1.0, "1"),
        (514.4, "510"),
        (154_321.0, "150,000"),
        (3.29e6, "3.3 million"),
        (4.0e10, "40 billion"),
    ],
)
def test_load_cycles_are_said_as_people_say_them(count: float, words: str) -> None:
    assert in_cycles(count) == words


@pytest.mark.parametrize(
    ("found", "says", "says_not"),
    [
        (
            {"cycles_until_through_wall": 4.0e4},
            "The crack is through the wall it is in after about 40,000 load cycles. That "
            "is 4 times the 10,000 it has to take. It starts at (1, 2, 3) mm, on face-0007, "
            "after about 30,000 load cycles.",
            "The part breaks",
        ),
        (
            {"cycles_until_through_wall": 5.0e3, "cycles_until_crack": 1.0e3},
            "It has to take 10,000, so it does not last.",
            "The part breaks",
        ),
        (
            {"cycles_solved": 3.5e4},
            "The part takes at least 35,000 load cycles: its crack is about 12 mm² large "
            "then, and was not followed any further. That is 3.5 times the 10,000",
            "breaks",
        ),
        (
            {"cycles_solved": 3.0e4},
            "How the crack grows was not found, and the solve stopped there: the time was "
            "over. That is 3 times the 10,000",
            "breaks",
        ),
        (
            {"cycles_until_crack": 4.0e3, "cycles_solved": 5.0e3},
            "The part takes at least 5,000 load cycles",
            "it has to take",
        ),
        (
            {"never_breaks": True},
            "The crack does not grow under this load",
            "No crack starts",
        ),
        (
            {"never_breaks": True, "cycles_until_crack": None},
            "No crack starts under this load",
            "does not grow",
        ),
    ],
)
def test_an_end_other_than_breaking_is_said_as_what_it_is(
    found: dict[str, Any], says: str, says_not: str
) -> None:
    findings = {
        "never_breaks": False,
        "cycles_until_crack": 3.0e4,
        "cycles_to_break": None,
        "cycles_until_through_wall": None,
        "cycles_solved": None,
        "crack_starts_at_mm": (1.0, 2.0, 3.0),
        "crack_starts_at_faces": ("face-0007",),
        "crack_area_mm2": 12.0,
        **found,
    }
    stopped = SimpleNamespace(reason="the time was over")
    history = SimpleNamespace(
        findings=findings, result=SimpleNamespace(convergence=stopped)
    )
    told, _ = _in_words(
        cast(PartHistory, history), {"planned_cycles": 1.0e4}, cracked=False
    )
    assert says in told and says_not not in told
