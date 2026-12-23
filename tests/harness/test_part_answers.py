"""Loads on the project's part answered from the model, or handed to the solver."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from piginot.harness import FormaMechAgentHarness, HarnessBudget
from piginot.serving.part_answers_3d import AnswerBands
from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace
from tests.rubber_bar_helpers import bar_mesh

TEACH = "surrogate.teach_solver_3d"
CALIBRATE = "surrogate.calibrate_part_3d"
PREDICT = "surrogate.predict_part_3d"


def _harness(root: Path, **budget: Any) -> FormaMechAgentHarness:
    return FormaMechAgentHarness(
        root, budget=HarnessBudget(**{"max_fem_solves": 200, **budget})
    )


def _brief(h: FormaMechAgentHarness, push_n: float = 4.0, allowed: float = 0.5) -> None:
    env = h.invoke(
        "cad.set_design_brief_3d",
        {
            "workspace_dir": "bar",
            "material": {
                "name": "Silicone rubber",
                "youngs_modulus_mpa": 3.0,
                "poisson_ratio": 0.4,
                "density_g_per_cm3": 1.1,
                "allowable_von_mises_mpa": allowed,
            },
            "faces": [
                {"face_tag": "x_min", "role": "clamped"},
                {"face_tag": "x_max", "role": "loaded", "force_n": [0, 0, -push_n]},
            ],
            "safety_factor_target": 1.5,
        },
    )
    assert env.ok, env.error_message


def _call(h: FormaMechAgentHarness, name: str, **args: Any) -> dict[str, Any]:
    env = h.invoke(name, {"workspace_dir": "bar", **args})
    assert env.ok and env.result is not None, env.error_message
    return dict(env.result)


@pytest.fixture(scope="module")
def ready(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A project whose part was taught and calibrated. Copy it before changing it."""
    root = tmp_path_factory.mktemp("ready")
    h = _harness(root)
    Workbench3DWorkspace(root / "bar").import_canonical_mesh(bar_mesh(), source="test")
    _brief(h)
    _call(h, TEACH, held_out=1)
    before = h.fem_solves_used
    env = h.invoke(CALIBRATE, {"workspace_dir": "bar"})
    assert env.ok and env.result is not None, env.error_message
    assert h.fem_solves_used - before == 29
    result = env.result
    assert result["bands"]["bands_sha256"] == env.receipt_sha256
    assert result["bands"]["coverage"] == 0.9
    assert "On 29 loads that the model had not seen" in result["meaning"]
    assert (
        "at least 90% of the loads in its range, with 95% confidence"
        in (result["meaning"])
    )
    assert result["range"]["scale"] == pytest.approx([0.2, 1.5])
    assert set(env.artifact_paths) == {
        "bar/part_answers_3d/answer_bands.json",
        "bar/part_answers_3d/model.npz",
        "bar/part_answers_3d/report.json",
    }
    assert PREDICT in env.allowed_next_actions
    return root


@pytest.fixture
def project(ready: Path, tmp_path: Path) -> Path:
    shutil.copytree(ready, tmp_path / "project")
    return tmp_path / "project"


def test_loads_are_answered_at_once_and_the_others_are_solved(project: Path) -> None:
    h = _harness(project)
    env = h.invoke(
        PREDICT,
        {
            "workspace_dir": "bar",
            "loads": [
                {"scale": 0.8},
                {"name": "gust", "scale": 1.1, "tilt_deg": [5, 0]},
                {"name": "overload", "scale": 1.7},
            ],
        },
    )
    assert env.ok and env.result is not None, env.error_message
    result = env.result
    assert result["counts"] == {"from_model": 2, "solved": 1, "unanswered": 0}
    assert h.fem_solves_used == 1
    first, gust, over = result["loads"]
    assert (first["name"], gust["name"]) == ("load 1", "gust")
    assert first["forces_n"] == {"x_max": pytest.approx([0.0, 0.0, -3.2])}
    stress = first["quantities"]["peak_von_mises_mpa"]
    band = result["bands"]["quantities"]["peak_von_mises_mpa"]
    assert stress["upper"] == pytest.approx(stress["value"] * (1.0 + band))
    # The safety factor takes the larger of the two peaks, and its low end the high stress.
    worst = max(
        first["quantities"][k]["upper"]
        for k in ("peak_von_mises_mpa", "quadrature_peak_von_mises_mpa")
    )
    assert first["safety_factor"]["lower"] == pytest.approx(0.5 / worst)
    assert first["safety_factor"]["lower"] < first["safety_factor"]["value"]

    receipt = first["trust_receipt"]
    assert receipt["verification_tier"] == "CONFORMAL_BOUNDED"
    assert receipt["serving_path"] == "part_model"
    conformal = receipt["evidence"]["tier1_conformal"]
    assert conformal["alpha"] == pytest.approx(0.1) and conformal["refused"] is False
    assert conformal["gamma"] == pytest.approx(0.05)
    assert conformal["statement"] == "surrogate_within_conformal_bound"
    assert receipt["claim_level"] == "NOT_VERIFIED"
    assert env.receipt_sha256 == receipt["receipt_sha256"]

    assert over["answered_by"] == "solver"
    assert over["doubts"] == ["the size of the loads is outside of what was learned"]
    assert over["verification_tier"] == "DISCRETE_FEM_VERIFIED"
    assert over["solve"]["converged"] is True
    exact = over["quantities"]["peak_von_mises_mpa"]
    assert exact["lower"] == exact["value"] == exact["upper"]

    kept = json.loads((project / "bar/results_3d/answered_loads.json").read_text())
    assert kept["counts"] == result["counts"]
    with np.load(project / str(result["fields_npz"])) as fields:
        assert np.max(fields["nodal_von_mises_mpa"]) == pytest.approx(stress["value"])


def test_fast_never_solves_and_exact_always_does(project: Path) -> None:
    h = _harness(project)
    fast = _call(h, PREDICT, mode="fast", loads=[{"scale": 2.0}])
    assert fast["counts"]["unanswered"] == 1 and h.fem_solves_used == 0
    assert fast["loads"][0]["quantities"] is None and fast["fields_npz"] is None
    assert fast["loads"][0]["verification_tier"] == "REFUSED"
    assert fast["meaning"].startswith("There is no answer for this load: the size")
    exact = _call(h, PREDICT, mode="exact")
    assert exact["counts"]["solved"] == 1 and h.fem_solves_used == 1
    model = _call(h, PREDICT)
    ours, true = (
        r["loads"][0]["quantities"]["max_displacement_mm"] for r in (model, exact)
    )
    assert ours["lower"] <= true["value"] <= ours["upper"]


def test_a_force_can_be_given_in_newton_or_as_a_share(project: Path) -> None:
    h = _harness(project)
    result = _call(
        h,
        PREDICT,
        mode="fast",
        loads=[
            {"forces_n": {"x_max": [0.0, 0.2, -3.0]}},
            {"face_scales": {"x_max": 0.75}},
            {"forces_n": {"x_max": [0.0, 0.0, 4.0]}},
        ],
    )
    asked, share, back = result["loads"]
    assert asked["forces_n"]["x_max"] == pytest.approx([0.0, 0.2, -3.0], abs=1.0e-6)
    assert asked["answered_by"] == "model"
    assert share["forces_n"]["x_max"] == pytest.approx([0.0, 0.0, -3.0])
    assert back["answered_by"] == "nobody"
    env = h.invoke(
        PREDICT, {"workspace_dir": "bar", "loads": [{"face_scales": {"y_max": 2.0}}]}
    )
    assert not env.ok and "no load acts on y_max" in str(env.error_message)


def test_the_largest_load_keeps_the_safety_factor_and_a_solve_confirms_it(
    project: Path,
) -> None:
    h = _harness(project)
    peak = _call(h, PREDICT)["loads"][0]["quantities"]["peak_von_mises_mpa"]["value"]
    # So that the part reaches its limit within the range that was learned.
    _brief(h, allowed=1.5 * peak * 1.2)
    used = h.fem_solves_used
    result = _call(h, PREDICT, find_largest_load=True)
    largest = result["largest_load"]
    assert largest["found"] and largest["confirmed"] and not largest["at_least"]
    assert 1.0 < largest["scale"] < 1.5
    assert h.fem_solves_used == used + 1
    factor = largest["load"]["safety_factor"]["value"]
    # Not a hair over the limit, but close: the band is kept as a margin.
    assert 1.5 <= factor < 1.6
    assert "confirmed with a solve" in result["meaning"]

    fast = _call(h, PREDICT, find_largest_load=True, mode="fast")["largest_load"]
    assert fast["found"] and not fast["confirmed"]
    assert fast["scale"] == pytest.approx(largest["scale"], rel=1.0e-6)

    _brief(h, allowed=100.0)
    strong = _call(h, PREDICT, find_largest_load=True, mode="fast")["largest_load"]
    assert strong["at_least"] and strong["scale"] == pytest.approx(1.5)
    _brief(h, allowed=1.0e-3)
    weak = _call(h, PREDICT, find_largest_load=True, mode="fast")
    assert "misses the safety factor" in weak["largest_load"]["reason"]
    assert "No largest load was found" in weak["meaning"]
    single = _call(
        h,
        PREDICT,
        find_largest_load=True,
        mode="fast",
        loads=[{"forces_n": {"x_max": [0, 0, -3]}}],
    )
    assert "do not grow together" in single["largest_load"]["reason"]


def test_a_changed_part_is_solved_instead(project: Path) -> None:
    h = _harness(project)
    result = _call(h, PREDICT, youngs_modulus_mpa=6.0)
    assert result["loads"][0]["answered_by"] == "solver"
    assert "material of the part has changed" in result["why_no_bands"]
    # A larger load in the brief is still one of those that were learned.
    _brief(h, push_n=5.0)
    result = _call(h, PREDICT)
    assert result["loads"][0]["answered_by"] == "model"
    assert result["loads"][0]["forces_n"]["x_max"] == pytest.approx([0, 0, -5.0])
    assert result["range"]["scale"] == pytest.approx([0.16, 1.2])
    Workbench3DWorkspace(project / "bar").import_canonical_mesh(
        bar_mesh(counts=(9, 2, 2)), source="test"
    )
    _brief(h)
    result = _call(h, PREDICT)
    assert result["loads"][0]["answered_by"] == "solver"
    assert "mesh" in result["why_no_bands"]


def test_without_a_lesson_every_load_is_solved_and_the_way_is_shown(
    tmp_path: Path,
) -> None:
    h = _harness(tmp_path)
    Workbench3DWorkspace(tmp_path / "bar").import_canonical_mesh(
        bar_mesh(), source="test"
    )
    _brief(h)
    result = _call(h, PREDICT)
    assert result["loads"][0]["answered_by"] == "solver" and result["bands"] is None
    assert result["warnings"] == [
        f"Run {TEACH} and then {CALIBRATE} to get answers for loads like these without a "
        "solve."
    ]
    nothing = _call(h, PREDICT, find_largest_load=True)["largest_load"]
    assert nothing["found"] is False and "has not been measured" in nothing["reason"]
    env = h.invoke(CALIBRATE, {"workspace_dir": "bar"})
    assert not env.ok and TEACH in str(env.error_message)


def test_a_part_without_a_brief_has_no_largest_load(project: Path) -> None:
    h = _harness(project)
    (project / "bar" / "design_brief.json").unlink(missing_ok=True)
    for path in (project / "bar").rglob("*brief*"):
        path.unlink()
    loads = {
        "youngs_modulus_mpa": 3.0,
        "poisson_ratio": 0.4,
    }
    result = _call(h, PREDICT, mode="fast", **loads)
    assert result["requirement"] is None
    assert result["loads"][0]["safety_factor"] is None
    env = h.invoke(
        PREDICT,
        {"workspace_dir": "bar", "find_largest_load": True, "mode": "fast", **loads},
    )
    assert not env.ok and "cad.set_design_brief_3d" in str(env.error_message)


def test_changed_files_are_not_believed(project: Path) -> None:
    h = _harness(project)
    path = project / "bar/part_answers_3d/answer_bands.json"
    doc = json.loads(path.read_text("utf-8"))
    path.write_text(json.dumps({**doc, "out_of_balance": 1.0e9}), encoding="utf-8")
    result = _call(h, PREDICT, mode="fast")
    assert result["counts"]["unanswered"] == 1
    assert "cannot be used" in result["why_no_bands"]


def test_a_new_lesson_asks_for_new_bands(project: Path) -> None:
    h = _harness(project)
    _call(h, TEACH, held_out=1, seed=1)
    result = _call(h, PREDICT, mode="fast")
    assert result["loads"][0]["answered_by"] == "model"
    assert "taught again" in result["warnings"][0]


def test_dry_runs_tell_the_solves_and_the_reasons(project: Path) -> None:
    h = _harness(project)

    def plan(name: str, **args: Any) -> dict[str, Any]:
        env = h.invoke(name, {"workspace_dir": "bar", **args}, dry_run=True)
        assert env.ok and env.result is not None, env.error_message
        return dict(env.result)

    usual = plan(CALIBRATE)
    assert usual["estimated_fem_solves"] == 29
    details = usual["details"]
    assert (details["closer_solves"], details["test_solves"]) == (0, 29)
    assert details["estimated_seconds"] > 0.0
    asked = plan(
        PREDICT, loads=[{"scale": 1.0}, {"scale": 3.0}], find_largest_load=True
    )
    assert asked["estimated_fem_solves"] == 2
    assert asked["details"]["from_model"] == 1
    assert [x["answered_by"] for x in asked["details"]["loads"]] == ["model", "solver"]
    fast = plan(PREDICT, loads=[{"scale": 3.0}], mode="fast")
    assert fast["estimated_fem_solves"] == 0
    assert fast["details"]["loads"][0]["answered_by"] == "nobody"
    assert h.fem_solves_used == 0


def test_more_solves_than_are_left_are_refused_before_the_first(project: Path) -> None:
    h = _harness(project, max_fem_solves=1)
    env = h.invoke(
        PREDICT, {"workspace_dir": "bar", "loads": [{"scale": 2.0}, {"scale": 3.0}]}
    )
    assert not env.ok and env.error_code == "BUDGET_OR_RESOURCE_LIMIT"
    assert h.fem_solves_used == 0


def test_a_solve_that_fails_or_comes_too_late_leaves_the_load_open(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from piginot.harness.domains import part_answers

    h = _harness(project)
    monkeypatch.setattr(part_answers, "TIME_SHARE", 0.0)
    late = _call(h, PREDICT, loads=[{"scale": 1.0}, {"scale": 2.0}])
    assert late["counts"] == {"from_model": 1, "solved": 0, "unanswered": 1}
    assert "time for one call ran out" in late["loads"][1]["doubts"][-1]
    monkeypatch.undo()
    failed = _call(h, PREDICT, loads=[{"scale": 1.0e6}])
    assert failed["counts"]["unanswered"] == 1
    assert "the solve did not end" in failed["loads"][0]["doubts"][-1]
    assert failed["loads"][0]["solve"]["converged"] is False


def test_bands_that_are_wider_than_accepted_say_what_to_do(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from piginot.harness.domains import part_answers

    monkeypatch.setattr(part_answers, "_TOLERANCE", 1.0e-6)
    h = _harness(project)
    result = _call(h, CALIBRATE)
    assert "wider than" in result["warnings"][0] and "solves" in result["warnings"][0]
    assert AnswerBands.load(project / "bar" / "part_answers_3d") is not None
