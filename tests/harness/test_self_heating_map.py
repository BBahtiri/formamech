"""How warm the project's part gets, answered from its map or handed to the solver."""

from __future__ import annotations

import dataclasses
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from piginot.harness import FormaMechAgentHarness, HarnessBudget
from piginot.serving.self_heating_map_3d import MAP_FILE, SelfHeatingMap3D
from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace
from tests.rubber_bar_helpers import bar_mesh

SOLVE = "multiphysics.solve_cyclic_self_heating_3d"
MAP = "surrogate.map_self_heating_3d"
PREDICT = "surrogate.predict_self_heating_3d"
RECHECK = "surrogate.recheck_bands_3d"
# Short cycles, and few runs.
SETUP: dict[str, Any] = {
    "cycles": 1,
    "steps_per_cycle": 8,
    "stiffness_ratios": [1.0],
    "relaxation_times_s": [0.5],
}
SMALL: dict[str, Any] = {
    **SETUP,
    "strain_from": 0.02,
    "frequency_from_hz": 0.3,
    "frequency_to_hz": 3.0,
    "learned_runs": 10,
    "test_runs": 15,
    "coverage": 0.8,
}
LOAD = {"peak_strain": 0.05, "frequency_hz": 1.0}


def _harness(root: Path, **budget: Any) -> FormaMechAgentHarness:
    return FormaMechAgentHarness(
        root, budget=HarnessBudget(**{"max_fem_solves": 100, **budget})
    )


def _call(h: FormaMechAgentHarness, name: str, **args: Any) -> dict[str, Any]:
    env = h.invoke(name, {"workspace_dir": "bar", **args})
    assert env.ok and env.result is not None, env.error_message
    return dict(env.result)


@pytest.fixture(scope="module")
def ready(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A project with a map of its part. Copy it before changing it."""
    root = tmp_path_factory.mktemp("ready")
    h = _harness(root)
    Workbench3DWorkspace(root / "bar").import_canonical_mesh(bar_mesh(), source="test")
    plan = h.invoke(MAP, {"workspace_dir": "bar", **SMALL}, dry_run=True).result
    assert plan is not None
    assert plan["estimated_fem_solves"] == 25
    assert plan["details"]["estimated_seconds"] is None
    env = h.invoke(MAP, {"workspace_dir": "bar", **SMALL})
    assert env.ok and env.result is not None, env.error_message
    assert h.fem_solves_used == 25
    assert env.allowed_next_actions[0] == PREDICT
    result = env.result
    assert env.receipt_sha256 == result["map"]["map_sha256"]
    assert "On 15 runs that the map had not seen" in result["meaning"]
    assert "at least 80% of the loads in its range, with 95%" in result["meaning"]
    assert len(result["grid"]["peak_temperature_rise_k"]) == 5
    assert result["map"]["setup"]["relaxation_times_s"] == [0.5]
    # What was not given is kept too, so that the map says what it is a map of.
    assert result["map"]["setup"]["poisson_ratio"] == 0.4
    return root


@pytest.fixture()
def project(ready: Path, tmp_path: Path) -> Path:
    shutil.copytree(ready, tmp_path / "p")
    return tmp_path / "p"


def test_a_load_is_answered_without_a_solve(project: Path) -> None:
    h = FormaMechAgentHarness.resume(project)
    before = h.fem_solves_used
    result = _call(h, PREDICT, loads=[LOAD], tolerance=0.3)
    assert h.fem_solves_used == before
    one = result["loads"][0]
    assert one["answered_by"] == "model"
    assert one["stays_cool_enough"] is None
    receipt = one["trust_receipt"]
    assert receipt["verification_tier"] == "CONFORMAL_BOUNDED"
    conformal = receipt["evidence"]["tier1_conformal"]
    assert conformal["statement"] == "surrogate_within_conformal_bound"
    assert (conformal["alpha"], conformal["gamma"]) == pytest.approx((0.2, 0.05))
    # The solver agrees, and names the same numbers.
    true = _call(h, SOLVE, **SETUP, **LOAD)
    for name, said in one["quantities"].items():
        assert said["lower"] < said["value"] < said["upper"]
        assert said["value"] == pytest.approx(true[name], rel=0.1)
    with (
        np.load(project / result["fields_npz"]) as said,
        np.load(project / true["fields_npz"]) as solved,
    ):
        name = "nodal_temperature_rise_k"
        assert said[name] == pytest.approx(solved[name], rel=0.2)
        assert said["nodal_temperature_k"].min() > 293.15
    kept = json.loads(
        (project / "bar/results_3d/answered_self_heating.json").read_text()
    )
    assert kept["loads"] == result["loads"]


def test_a_load_past_the_map_goes_to_the_solver(project: Path) -> None:
    h = FormaMechAgentHarness.resume(project)
    before = h.fem_solves_used
    loads = [LOAD, {"name": "faster", "peak_strain": 0.05, "frequency_hz": 6.0}]
    args = {"loads": loads, "tolerance": 0.3}
    plan = h.invoke(PREDICT, {"workspace_dir": "bar", **args}, dry_run=True).result
    assert plan is not None and plan["estimated_fem_solves"] == 1
    result = _call(h, PREDICT, **args)
    assert h.fem_solves_used == before + 1
    assert result["counts"] == {"from_model": 1, "solved": 1, "unanswered": 0}
    assert result["meaning"] == "2 loads: 1 answered by the map, 1 solved."
    faster = result["loads"][1]
    assert faster["name"] == "faster"
    assert faster["answered_by"] == "solver"
    assert "the frequency is outside" in faster["doubts"][0]
    assert faster["verification_tier"] == "DISCRETE_FEM_VERIFIED"
    true = _call(h, SOLVE, **SETUP, **{k: loads[1][k] for k in LOAD})
    peak = faster["quantities"]["peak_temperature_rise_k"]
    assert peak["value"] == peak["lower"] == peak["upper"]
    assert peak["value"] == true["peak_temperature_rise_k"]
    assert (
        faster["trust_receipt"]["evidence"]["tier2_fem"]["result_sha256"]
        == true["result_sha256"]
    )


def test_fast_leaves_it_open(project: Path) -> None:
    h = FormaMechAgentHarness.resume(project)
    before = h.fem_solves_used
    result = _call(
        h,
        PREDICT,
        loads=[{**LOAD, "frequency_hz": 6.0}],
        mode="fast",
        allowed_rise_k=1.0,
    )
    assert h.fem_solves_used == before
    one = result["loads"][0]
    assert (one["answered_by"], one["quantities"]) == ("nobody", None)
    assert one["verification_tier"] == "REFUSED"
    assert one["stays_cool_enough"] == {
        "passed": None,
        "largest_strain": None,
        "at_least": False,
    }
    assert result["meaning"].startswith("There is no answer for this load: the freq")
    assert result["fields_npz"] is None


def test_exact_solves_even_what_the_map_knows(project: Path) -> None:
    h = FormaMechAgentHarness.resume(project)
    result = _call(h, PREDICT, loads=[LOAD], mode="exact")
    one = result["loads"][0]
    assert one["answered_by"] == "solver"
    assert one["trust_receipt"]["evidence"]["tier1_conformal"] is None
    assert result["meaning"].endswith("because an exact solve was asked for.")


def test_how_far_it_can_be_loaded_and_stay_cool(project: Path) -> None:
    h = FormaMechAgentHarness.resume(project)
    peak = _call(h, PREDICT, loads=[LOAD], tolerance=0.3)["loads"][0]["quantities"][
        "peak_temperature_rise_k"
    ]
    for allowed, passed in ((1.01 * peak["upper"], True), (0.5 * peak["value"], False)):
        result = _call(h, PREDICT, loads=[LOAD], tolerance=0.3, allowed_rise_k=allowed)
        cool = result["loads"][0]["stays_cool_enough"]
        assert cool["passed"] is passed
        assert (cool["largest_strain"] > 0.05) is passed
        assert not cool["at_least"]
        assert ("within the" in result["meaning"]) is passed
    cool = _call(h, PREDICT, loads=[LOAD], tolerance=0.3, allowed_rise_k=100.0)
    assert cool["loads"][0]["stays_cool_enough"]["at_least"]
    assert "up to a peak strain of at least 10 %" in cool["meaning"]


def test_another_mesh_needs_another_map(project: Path) -> None:
    finer = bar_mesh(counts=(6, 2, 2))
    Workbench3DWorkspace(project / "bar").import_canonical_mesh(finer, source="test")
    h = FormaMechAgentHarness.resume(project)
    result = _call(h, PREDICT, loads=[LOAD], mode="fast", tolerance=0.3)
    assert result["loads"][0]["doubts"] == [
        "the mesh of the part has changed since the map"
    ]


def test_without_a_map_it_says_how_to_make_one(project: Path) -> None:
    about = project / "bar/heating_map_3d" / MAP_FILE
    text = about.read_text()
    about.write_text(text.replace('"test_runs": 15', '"test_runs": 50'))
    h = FormaMechAgentHarness.resume(project)
    env = h.invoke(PREDICT, {"workspace_dir": "bar", "loads": [LOAD]})
    assert not env.ok
    assert f"Make it again with {MAP}" in str(env.error_message)
    shutil.rmtree(about.parent)
    env = h.invoke(PREDICT, {"workspace_dir": "bar", "loads": [LOAD]})
    assert not env.ok
    assert MAP in f"{env.error_message} {env.recovery_hint}"


def test_wide_bands_are_said_aloud(ready: Path, tmp_path: Path) -> None:
    h = _harness(tmp_path)
    Workbench3DWorkspace(tmp_path / "bar").import_canonical_mesh(
        bar_mesh(counts=(4, 1, 1)), source="test"
    )
    result = _call(
        h,
        MAP,
        **{
            **SMALL,
            "learned_runs": 8,
            "frequency_from_hz": 0.01,
            "frequency_to_hz": 90.0,
        },
    )
    assert "so it will ask the solver" in result["warnings"][0]


def test_a_budget_too_small_spends_nothing(tmp_path: Path) -> None:
    h = _harness(tmp_path, max_fem_solves=24)
    Workbench3DWorkspace(tmp_path / "bar").import_canonical_mesh(
        bar_mesh(), source="test"
    )
    env = h.invoke(MAP, {"workspace_dir": "bar", **SMALL})
    assert env.error_code == "BUDGET_OR_RESOURCE_LIMIT"
    assert h.fem_solves_used == 0


def test_later_runs_say_whether_the_bands_still_hold(project: Path) -> None:
    h = _harness(project)
    _call(h, PREDICT, loads=[LOAD])
    used = h.fem_solves_used
    result = _call(h, RECHECK, bands_of="self_heating", checks=2)
    assert h.fem_solves_used - used == 2
    assert result["checks"]["checked"] == {"asked": 1, "range": 1}
    assert result["new_cases"][0]["case"] == LOAD
    assert result["checks"]["status"] == "NOTHING_AGAINST"
    assert {b["band"] for b in result["bands"]} >= {
        "peak_temperature_rise_k",
        "nodal_rise_k",
    }
    assert _call(h, PREDICT, loads=[LOAD])["band_checks"] == result["checks"]


def test_a_map_that_promises_too_much_is_not_asked(project: Path) -> None:
    folder = project / "bar/heating_map_3d"
    heating = SelfHeatingMap3D.load(folder)
    assert heating is not None
    dataclasses.replace(
        heating, quantities={k: 1.0e-9 for k in heating.quantities}
    ).save(folder)
    h = _harness(project)
    broken = _call(h, RECHECK, bands_of="self_heating", checks=5, loads_from="range")
    assert broken["checks"]["status"] == "BROKEN"
    assert MAP in broken["warnings"][0]
    asked = _call(h, PREDICT, loads=[LOAD], mode="fast", allowed_rise_k=1.0)
    assert asked["loads"][0]["answered_by"] == "nobody"
    assert asked["loads"][0]["stays_cool_enough"]["largest_strain"] is None
    assert MAP in asked["warnings"][0]
