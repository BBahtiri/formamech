"""Which way of answering many loads of a part is the cheapest that is accurate enough."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from piginot.contracts import canonical_json_bytes
from piginot.harness import FormaMechAgentHarness, HarnessBudget
from piginot.harness.domains.method_choice import _meaning
from piginot.training import parametric_3d_engine
from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace
from tests.harness.test_part_answers import (
    CALIBRATE,
    PREDICT,
    TEACH,
    _brief,
    _call,
    _harness,
)
from tests.rubber_bar_helpers import bar_mesh

CHOOSE = "surrogate.choose_method_3d"
MODELS = ("interpolation", "reduced_order_model")
#: 16 loads to learn from (1 size and 2 tilts vary) and 29 to test the picked model on.
SOLVES = 16 + 29


def _part(root: Path) -> FormaMechAgentHarness:
    h = _harness(root)
    Workbench3DWorkspace(root / "bar").import_canonical_mesh(bar_mesh(), source="test")
    _brief(h)
    return h


@pytest.fixture(scope="module")
def chosen(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    """A project that measured the methods for many loads. Copy it before changing it."""
    root = tmp_path_factory.mktemp("chosen")
    h = _part(root)
    before = h.fem_solves_used
    env = h.invoke(CHOOSE, {"workspace_dir": "bar", "expected_loads": 1000})
    assert env.ok and env.result is not None, env.error_message
    assert h.fem_solves_used - before == SOLVES
    assert PREDICT in env.allowed_next_actions
    assert set(env.artifact_paths) == {
        "bar/part_answers_3d/answer_bands.json",
        "bar/part_answers_3d/model.npz",
        "bar/part_answers_3d/report.json",
        "bar/part_answers_3d/method_choice.json",
    }
    return root, dict(env.result)


@pytest.fixture
def project(chosen: tuple[Path, dict[str, Any]], tmp_path: Path) -> Path:
    shutil.copytree(chosen[0], tmp_path / "project")
    return tmp_path / "project"


def _rows(result: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {m["method"]: m for m in result["methods"]}


def test_for_many_loads_a_model_is_measured_and_chosen(
    chosen: tuple[Path, dict[str, Any]],
) -> None:
    result = chosen[1]
    assert result["schema"] == "formamech.method-choice-3d-v1"
    assert result["chosen"] in MODELS
    assert result["solves"] == SOLVES
    rows = _rows(result)
    assert set(rows) == {
        "fem",
        "accelerated_fem",
        "interpolation",
        "reduced_order_model",
        "neural_operator",
    }
    # One model is picked on the loads it learned from, and only that one is tested.
    [tested] = [m for m in MODELS if rows[m]["band"] is not None]
    [other] = [m for m in MODELS if m != tested]
    assert 0.0 < rows[tested]["band"] < 0.05
    assert rows[tested]["solves_for_all_loads"] < 40
    assert rows[other]["admissible"] is False
    assert "loads used to pick" in rows[other]["why_not"]
    assert all(rows[m]["error_on_training_loads"] > 0.0 for m in MODELS)
    # The same bands as quick answers have when they are measured by themselves.
    bands = json.loads(
        (chosen[0] / "bar/part_answers_3d/answer_bands.json").read_text()
    )
    assert (bands["test_loads"], bands["confidence"]) == (29, 0.95)
    assert rows["fem"]["solves_for_all_loads"] == 1000
    assert rows["fem"]["total_seconds"] > rows[result["chosen"]]["total_seconds"]
    assert rows["neural_operator"]["admissible"] is False
    assert "shapes" in rows["neural_operator"]["why_not"]
    assert [m["method"] for m in result["methods"] if m["chosen"]] == [result["chosen"]]
    assert result["break_even_loads"] > 0
    assert "1000 loads" in result["meaning"]
    # A band is not a promise about every load, and the words say so.
    assert "for at least 90 % of loads (95 % confidence)" in result["meaning"]


def test_the_model_is_picked_before_the_loads_that_test_it(
    chosen: tuple[Path, dict[str, Any]], tmp_path: Path
) -> None:
    h = _part(tmp_path)
    env = h.invoke(
        CHOOSE, {"workspace_dir": "bar", "expected_loads": 1000, "test_loads": 36}
    )
    assert env.ok and env.result is not None, env.error_message
    before, now = _rows(chosen[1]), _rows(env.result)
    for name in MODELS:
        assert now[name]["error_on_training_loads"] == pytest.approx(
            before[name]["error_on_training_loads"], rel=1.0e-6
        )


def test_quick_answers_then_use_the_chosen_method(
    project: Path, chosen: tuple[Path, dict[str, Any]]
) -> None:
    h = _harness(project)
    env = h.invoke(
        PREDICT, {"workspace_dir": "bar", "loads": [{"scale": 0.8}, {"scale": 1.2}]}
    )
    assert env.ok and env.result is not None, env.error_message
    assert env.result["counts"] == {"from_model": 2, "solved": 0, "unanswered": 0}
    assert env.result["method"] == chosen[1]["chosen"]
    assert env.result["tolerance"] == chosen[1]["tolerance"]
    assert h.fem_solves_used == 0


def test_the_tolerance_of_the_choice_stays_until_another_is_asked_for(
    project: Path,
) -> None:
    path = project / "bar/part_answers_3d/method_choice.json"
    kept = json.loads(path.read_text())
    kept["tolerance"] = 1.0e-9
    path.write_text(json.dumps(kept))
    h = _harness(project)
    load = {"workspace_dir": "bar", "loads": [{"scale": 0.8}], "mode": "fast"}
    env = h.invoke(PREDICT, load)
    assert env.ok and env.result is not None, env.error_message
    assert env.result["counts"]["from_model"] == 0
    env = h.invoke(PREDICT, {**load, "tolerance": 0.05})
    assert env.ok and env.result is not None, env.error_message
    assert env.result["counts"]["from_model"] == 1
    # The choice was about other bands than those that are there now.
    path.write_text(json.dumps({**kept, "bands_sha256": "measured again since"}))
    env = h.invoke(PREDICT, load)
    assert env.ok and env.result is not None, env.error_message
    assert (env.result["tolerance"], env.result["counts"]["from_model"]) == (0.05, 1)


def test_a_method_that_was_measured_is_not_measured_again(project: Path) -> None:
    h = _harness(project)
    env = h.invoke(CHOOSE, {"workspace_dir": "bar", "expected_loads": 3})
    assert env.ok and env.result is not None, env.error_message
    assert env.result["chosen"] in MODELS
    assert (env.result["solves"], h.fem_solves_used) == (0, 0)


def test_for_a_few_loads_the_solver_is_chosen_without_a_solve(tmp_path: Path) -> None:
    h = _part(tmp_path)
    env = h.invoke(CHOOSE, {"workspace_dir": "bar", "expected_loads": SOLVES})
    assert env.ok and env.result is not None, env.error_message
    result = env.result
    assert (result["chosen"], result["solves"], h.fem_solves_used) == ("fem", 0, 0)
    assert f"{SOLVES} solves" in _rows(result)["interpolation"]["why_not"]
    assert not (tmp_path / "bar/part_answers_3d/answer_bands.json").exists()
    assert (tmp_path / "bar/part_answers_3d/method_choice.json").is_file()


def test_a_taught_part_is_solved_from_a_prediction(tmp_path: Path) -> None:
    h = _part(tmp_path)
    _call(h, TEACH, held_out=1)
    before = h.fem_solves_used
    env = h.invoke(CHOOSE, {"workspace_dir": "bar", "expected_loads": 5})
    assert env.ok and env.result is not None, env.error_message
    result = env.result
    assert (result["chosen"], h.fem_solves_used - before) == ("accelerated_fem", 0)
    rows = _rows(result)
    assert rows["accelerated_fem"]["total_seconds"] < rows["fem"]["total_seconds"]


def test_a_calibrated_model_is_chosen_without_a_solve(tmp_path: Path) -> None:
    h = _part(tmp_path)
    _call(h, TEACH, held_out=1)
    _call(h, CALIBRATE)
    before = h.fem_solves_used
    env = h.invoke(CHOOSE, {"workspace_dir": "bar", "expected_loads": 1000})
    assert env.ok and env.result is not None, env.error_message
    assert env.result["chosen"] == "reduced_order_model"
    assert h.fem_solves_used == before


def test_when_no_model_is_accurate_enough_the_solver_is_chosen(tmp_path: Path) -> None:
    h = _part(tmp_path)
    env = h.invoke(
        CHOOSE,
        {"workspace_dir": "bar", "expected_loads": 1000, "tolerance": 1.0e-9},
    )
    assert env.ok and env.result is not None, env.error_message
    result = env.result
    assert result["chosen"] == "accelerated_fem"
    rows = _rows(result)
    assert any("wider than" in rows[m]["why_not"] for m in MODELS)
    assert "No model came within" in result["meaning"]
    # Quick answers keep to the tolerance of the choice, so they solve every load.
    env = h.invoke(PREDICT, {"workspace_dir": "bar", "loads": [{"scale": 0.8}]})
    assert env.ok and env.result is not None, env.error_message
    assert env.result["counts"] == {"from_model": 0, "solved": 1, "unanswered": 0}


def test_a_dry_run_tells_what_would_be_done(tmp_path: Path) -> None:
    h = _part(tmp_path)
    args = {"workspace_dir": "bar", "expected_loads": 1000}
    env = h.invoke(CHOOSE, args, dry_run=True)
    assert env.ok and env.result is not None, env.error_message
    assert env.result["estimated_fem_solves"] == SOLVES
    assert env.result["details"]["measures"] is True
    env = h.invoke(CHOOSE, {**args, "expected_loads": 4}, dry_run=True)
    assert env.ok and env.result is not None, env.error_message
    assert env.result["estimated_fem_solves"] == 0
    assert env.result["details"]["measures"] is False
    assert h.fem_solves_used == 0


def test_a_measurement_out_of_time_goes_on_and_counts_all_its_solves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from piginot.training import parametric_3d_progress as progress

    h = _part(tmp_path)
    rooms = iter([True] * 20 + [False] + [True] * 100)
    monkeypatch.setattr(
        progress.TrainingControl, "room_for_a_solve", lambda _self: next(rooms)
    )
    args = {"workspace_dir": "bar", "expected_loads": 1000}
    first = h.invoke(CHOOSE, args)
    assert not first.ok and first.error_code == "TRAINING_STOPPED_AT_TIME_LIMIT"
    assert first.allowed_next_actions[0] == CHOOSE
    assert h.fem_solves_used == 20
    env = h.invoke(CHOOSE, args)
    assert env.ok and env.result is not None, env.error_message
    assert h.fem_solves_used == SOLVES
    # What the measurement took, not only what the last call added to it.
    assert env.result["solves"] == SOLVES
    assert f"took {SOLVES} solves" in env.result["meaning"]


def test_more_solves_than_are_left_are_refused_before_the_first(tmp_path: Path) -> None:
    _part(tmp_path)
    h = FormaMechAgentHarness(tmp_path, budget=HarnessBudget(max_fem_solves=10))
    env = h.invoke(CHOOSE, {"workspace_dir": "bar", "expected_loads": 1000})
    assert not env.ok and env.error_code == "BUDGET_OR_RESOURCE_LIMIT"
    assert h.fem_solves_used == 0


def test_a_model_that_is_accurate_but_slower_is_not_called_inaccurate() -> None:
    def row(method: str, chosen: bool, band: float | None) -> dict[str, Any]:
        return {
            "method": method,
            "chosen": chosen,
            "band": band,
            "admissible": band is None or band <= 0.05,
            "total_seconds": 1.0,
        }

    said = _meaning(
        [row("fem", True, None), row("interpolation", False, 0.02)],
        baseline="fem",
        loads=3,
        tolerance=0.05,
        solves=0,
        break_even=None,
        measuring=0,
        coverage=0.9,
        confidence=0.95,
    )
    assert "answers no faster" in said
    assert "No model came within" not in said


def test_for_a_bundle_the_neural_operator_is_compared_with_fem(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h = _harness(tmp_path, max_fem_solves=64)
    env = h.invoke(
        "surrogate.train_parametric_3d",
        {"output_dir": "bundle", "train_count": 4, "epochs": 2, "mesh_size_mm": 10.0},
    )
    assert env.ok, env.error_message

    env = h.invoke(CHOOSE, {"bundle_dir": "bundle"})
    assert not env.ok
    assert "surrogate.calibrate_bands_3d" in str(env.error_message)

    env = h.invoke(
        "surrogate.calibrate_bands_3d",
        {"bundle_dir": "bundle", "design_count": 9, "coverage": 0.8},
    )
    assert env.ok, env.error_message
    before = h.fem_solves_used
    # A barely trained operator: far off, so FEM has to answer.
    env = h.invoke(CHOOSE, {"bundle_dir": "bundle", "expected_loads": 50})
    assert env.ok and env.result is not None, env.error_message
    result = env.result
    assert (result["question"], result["chosen"]) == ("other_shapes", "accelerated_fem")
    assert h.fem_solves_used - before == 1
    rows = _rows(result)
    assert rows["neural_operator"]["band"] > 0.05
    assert "wider than" in rows["neural_operator"]["why_not"]
    assert "For 50 designs" in result["meaning"]

    # Bands as a well-trained operator would have them: it answers then.
    path = tmp_path / "bundle" / "error_bands.json"
    bands = json.loads(path.read_text())
    del bands["bands_sha256"]
    for field in bands["field_bands"].values():
        field["fraction_of_peak"] = 0.01
    bands["bands_sha256"] = hashlib.sha256(canonical_json_bytes(bands)).hexdigest()
    path.write_bytes(canonical_json_bytes(bands))
    # The first answer also pays for starting up, which no design after it does.
    predict, modes = parametric_3d_engine.predict_parametric_3d, []

    def slow_to_start(*args: Any, **kwargs: Any) -> Any:
        report = predict(*args, **kwargs)
        modes.append(kwargs["mode"])
        if modes == ["fast"]:
            return dataclasses.replace(report, wall_time_s=report.wall_time_s + 100.0)
        return report

    monkeypatch.setattr(parametric_3d_engine, "predict_parametric_3d", slow_to_start)
    env = h.invoke(CHOOSE, {"bundle_dir": "bundle", "expected_loads": 50})
    assert env.ok and env.result is not None, env.error_message
    assert env.result["chosen"] == "neural_operator"
    assert "within ±1 % of the peak" in env.result["meaning"]
