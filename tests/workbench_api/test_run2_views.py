"""Measured costs, reuse curves, result fields and the project next-action flow."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from piginot.workbench_api.measurements import measure_costs
from piginot.workbench_api.projects import ProjectStore
from piginot.workbench_api.reuse import reuse_curves

COSTS = {
    "fem_seconds": 12.0,
    "inference_seconds": 0.015,
    "lora_adapt_seconds": 6.0,
    "retrain_seconds": 1800.0,
}


def test_measure_costs_uses_median_of_successful_runs() -> None:
    cost = {
        "fem.solve_3d_solid": "SOLVER_ORACLE",
        "surrogate.train_parametric_3d": "TRAINING_JOB",
        "surrogate.predict_verified": "SURROGATE",
    }
    entries = [
        {"capability": "fem.solve_3d_solid", "ok": True, "wall_time_s": 3.0},
        {"capability": "fem.solve_3d_solid", "ok": True, "wall_time_s": 5.0},
        {"capability": "fem.solve_3d_solid", "ok": True, "wall_time_s": 100.0},
        {"capability": "fem.solve_3d_solid", "ok": False, "wall_time_s": 999.0},
        {
            "capability": "fem.solve_3d_solid",
            "ok": True,
            "dry_run": True,
            "wall_time_s": 999.0,
        },
        {
            "capability": "surrogate.train_parametric_3d",
            "ok": True,
            "wall_time_s": 600.0,
        },
        {"capability": "surrogate.predict_verified", "ok": True, "wall_time_s": 0.02},
    ]
    out = measure_costs(entries, lambda n: cost.get(n, ""))
    assert out["fem_seconds"] == {
        "value": 5.0,
        "runs": 3,
        "capability": "fem.solve_3d_solid",
    }
    assert out["retrain_seconds"]["value"] == 600.0  # type: ignore[index]
    assert out["inference_seconds"]["runs"] == 1  # type: ignore[index]
    assert out["lora_adapt_seconds"] is None


def test_certified_and_exact_predictions_are_not_counted_as_inference() -> None:
    entries = [
        {
            "capability": "surrogate.predict_parametric_3d",
            "ok": True,
            "wall_time_s": 0.1,
            "arguments": {"mode": "fast"},
        },
        {
            "capability": "surrogate.predict_parametric_3d",
            "ok": True,
            "wall_time_s": 2.5,
            "arguments": {"mode": "certified"},
        },
        {
            "capability": "surrogate.predict_parametric_3d",
            "ok": True,
            "wall_time_s": 9.0,
            "arguments": {"mode": "exact"},
        },
    ]
    out = measure_costs(entries, lambda n: "SURROGATE")
    assert out["inference_seconds"] == {
        "value": 0.1,
        "runs": 1,
        "capability": "surrogate.predict_parametric_3d",
    }


def test_reuse_curves_cross_and_agree_with_the_capability_model() -> None:
    out = reuse_curves(COSTS, revision="parameter_shift", expected_queries=500)
    assert out["winner"][-1] != "fem_only"  # retraining pays off at high volume
    assert len(set(out["winner"])) >= 2  # the winner changes along the range
    assert out["decision"]["option"] in {"retrain", "test_time_lora", "serve"}
    assert set(out["series"]) >= {"fem_only", "retrain"}
    lengths = {len(v) for v in out["series"].values()}
    assert lengths == {len(out["queries"])}


def test_reuse_curves_reject_bad_input() -> None:
    with pytest.raises(ValueError):
        reuse_curves(COSTS, revision="not-a-kind", expected_queries=10)
    with pytest.raises(TypeError):
        reuse_curves({"nope": 1.0}, revision="none", expected_queries=10)


def _touch(path: Path, mtime: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("x")
    os.utime(path, (mtime, mtime))


def test_a_project_that_starts_from_a_robot_goes_on_with_the_robot(
    tmp_path: Path,
) -> None:
    store = ProjectStore(tmp_path)
    assert store.describe()["robots"] == []

    _touch(tmp_path / "robots/arm.robot.json", time.time())
    _touch(tmp_path / "robots/arm.run.csv", time.time())
    doc = store.describe()
    assert doc["robots"] == ["robots/arm.robot.json"]
    assert doc["next_action"]["page"] == "robotics"

    # With a part in the project as well, the part's analysis comes first.
    _touch(tmp_path / "study_3d/geometry_3d/preview_3d.json", time.time())
    assert store.describe()["next_action"]["page"] == "analysis"


def test_next_action_walks_the_workflow(tmp_path: Path) -> None:
    store = ProjectStore(tmp_path)
    assert store.describe()["next_action"]["page"] == "geometry"

    now = time.time()
    _touch(tmp_path / "study_3d/geometry_3d/preview_3d.json", now - 100)
    doc = store.describe()
    assert doc["previews"][0]["path"].endswith("preview_3d.json")
    assert doc["next_action"]["page"] == "analysis"

    _touch(tmp_path / "study_3d/results_3d/latest.npz", now - 50)
    assert store.describe()["next_action"]["page"] == "surrogate"

    # geometry regenerated after the result: the result is stale
    _touch(tmp_path / "study_3d/geometry_3d/preview_3d.json", now)
    doc = store.describe()
    assert doc["stale_results"] == ["study_3d/results_3d/latest.npz"]
    assert doc["next_action"]["page"] == "analysis"
    assert "stale" in doc["next_action"]["detail"]


def test_stale_results_are_judged_per_part_workspace(tmp_path: Path) -> None:
    # An agent or the Design page adopts a candidate into its own workspace after
    # the first part was solved: the first part's results stay current.
    now = time.time()
    _touch(tmp_path / "study_3d/geometry_3d/preview_3d.json", now - 300)
    _touch(tmp_path / "study_3d/results_3d/latest.npz", now - 200)
    _touch(tmp_path / "cand_v007/geometry_3d/preview_3d.json", now - 100)
    _touch(tmp_path / "cand_v007/geometry_3d/part.step", now - 100)
    _touch(tmp_path / "cand_v007/results_3d/latest.npz", now - 50)
    assert ProjectStore(tmp_path).describe()["stale_results"] == []

    # A sibling folder whose name starts with the same text is another part.
    _touch(tmp_path / "study_3d_mesh3/geometry_3d/preview_3d.json", now - 10)
    assert ProjectStore(tmp_path).describe()["stale_results"] == []

    # Re-meshing the candidate itself still makes its own result stale, and only it.
    _touch(tmp_path / "cand_v007/geometry_3d/preview_3d.json", now)
    assert ProjectStore(tmp_path).describe()["stale_results"] == [
        "cand_v007/results_3d/latest.npz"
    ]


def test_second_ranking_round_variants_are_not_part_geometry(tmp_path: Path) -> None:
    now = time.time()
    _touch(tmp_path / "study_3d/geometry_3d/preview_3d.json", now - 300)
    _touch(tmp_path / "study_3d/results_3d/latest.npz", now - 200)
    round2 = tmp_path / "study_3d/candidates_3d_round2"
    _touch(round2 / "steps/l-bracket-3d-s1/l-bracket-3d-v007.step", now - 100)
    _touch(round2 / "ranking.json", now - 90)
    # a STEP in a folder named steps without a ranking next to it is still geometry
    _touch(tmp_path / "study_3d/imports/steps/vendor.step", now - 300)
    doc = ProjectStore(tmp_path).describe()
    assert [g["path"] for g in doc["geometry"]] == [
        "study_3d/imports/steps/vendor.step"
    ]
    assert doc["stale_results"] == []


def test_stale_result_without_own_geometry_uses_the_project(tmp_path: Path) -> None:
    now = time.time()
    _touch(tmp_path / "solo/results/latest.npz", now - 50)
    _touch(tmp_path / "study_3d/geometry_3d/preview_3d.json", now)
    assert ProjectStore(tmp_path).describe()["stale_results"] == [
        "solo/results/latest.npz"
    ]


def test_root_level_npz_is_ignored_without_error(tmp_path: Path) -> None:
    (tmp_path / "loose.npz").write_text("x")
    assert ProjectStore(tmp_path).describe()["results"] == []


def test_next_action_waits_for_a_meshed_part(tmp_path: Path) -> None:
    # A STEP file whose meshing failed is not yet a part: the top bar must not send the
    # user to Analysis while the Geometry page says there is no geometry.
    _touch(tmp_path / "study_3d/geometry_3d/l-bracket.step", time.time())
    doc = ProjectStore(tmp_path).describe()
    assert doc["next_action"] == {
        "page": "geometry",
        "title": "Mesh your part",
        "detail": "A CAD file is in the project but it has not been meshed, so it cannot be analysed yet.",
    }
