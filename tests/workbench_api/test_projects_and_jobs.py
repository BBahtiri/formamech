"""Project scan, path confinement and the serial job store (no FastAPI needed)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from piginot.workbench_api.jobs import JobStore
from piginot.workbench_api.projects import ProjectStore
from piginot.workbench_api.security import (
    PathEscapeError,
    resolve_inside,
    token_matches,
)


def test_empty_project_recommends_geometry(tmp_path: Path) -> None:
    doc = ProjectStore(tmp_path).describe()
    assert doc["next_action"]["page"] == "geometry"
    assert doc["geometry"] == [] and doc["bundles"] == []


def test_project_discovers_existing_workspace(tmp_path: Path) -> None:
    (tmp_path / "geometry").mkdir()
    (tmp_path / "geometry" / "part.step").write_text("ISO-10303-21;")
    (tmp_path / "bundles" / "b1").mkdir(parents=True)
    (tmp_path / "bundles" / "b1" / "bundle.json").write_text("{}")
    (tmp_path / "physics.json").write_text("{}")
    doc = ProjectStore(tmp_path).describe()
    assert [g["path"] for g in doc["geometry"]] == ["geometry/part.step"]
    assert doc["bundles"] == ["bundles/b1"]
    assert doc["legacy"]["two_d"] is True
    assert doc["next_action"]["page"] == "certify"


def test_describe_does_not_modify_workspace(tmp_path: Path) -> None:
    (tmp_path / "physics.json").write_text("{}")
    before = sorted(p.name for p in tmp_path.rglob("*"))
    ProjectStore(tmp_path).describe()
    assert sorted(p.name for p in tmp_path.rglob("*")) == before


def test_rename_validates(tmp_path: Path) -> None:
    store = ProjectStore(tmp_path)
    assert store.rename(" Bracket ")["name"] == "Bracket"
    with pytest.raises(ValueError):
        store.rename("   ")


def test_resolve_inside_refuses_escape(tmp_path: Path) -> None:
    assert resolve_inside(tmp_path, "a/b.txt") == (tmp_path / "a/b.txt").resolve()
    for bad in ("../x", "a/../../x", "/etc/passwd", "a\x00b"):
        with pytest.raises(PathEscapeError):
            resolve_inside(tmp_path, bad)


def test_token_matching() -> None:
    assert token_matches(None, None)
    assert not token_matches("abc", None)
    assert not token_matches("abc", "abd")
    assert token_matches("abc", "abc")


def test_cancel_pending_job_and_bad_ids(tmp_path: Path) -> None:
    store = JobStore(tmp_path, autostart=False)
    job = store.submit("discover.capabilities", {})
    assert job["state"] == "PENDING"
    assert store.cancel(job["id"])["state"] == "CANCELLED"
    with pytest.raises(KeyError):
        store.get("../../etc")


def test_running_job_marks_session_busy(tmp_path: Path) -> None:
    store = JobStore(tmp_path, autostart=False)
    job = store.submit("discover.capabilities", {})
    path = store.jobs_dir / job["id"] / "job.json"
    doc = json.loads(path.read_text())
    doc["state"] = "RUNNING"
    path.write_text(json.dumps(doc))
    assert store.busy_job() == job["id"]
    # a restart must not leave a phantom RUNNING job behind
    restarted = JobStore(tmp_path, autostart=False)
    assert restarted.busy_job() is None
    assert restarted.get(job["id"])["state"] == "FAILED"


def test_job_runs_capability_end_to_end(tmp_path: Path) -> None:
    store = JobStore(tmp_path)
    try:
        job = store.submit("discover.capabilities", {})
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            state = store.get(job["id"])["state"]
            if state in ("SUCCEEDED", "FAILED", "REFUSED", "CANCELLED"):
                break
            time.sleep(0.3)
        final = store.get(job["id"])
        assert final["state"] == "SUCCEEDED", final
        result = store.result(job["id"])
        assert result is not None and result["ok"] is True
        # The job says who ran it, so the Workbench tells its own runs from an agent's.
        ledger = (tmp_path / ".formamech-agent" / "ledger.jsonl").read_text()
        last = json.loads(ledger.strip().splitlines()[-1])
        assert last["client"] == {"kind": "workbench"}
        assert last["result_sha256"]
    finally:
        store.shutdown()


def _finished(store: JobStore, job_id: str) -> dict[str, object]:
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        job = store.get(job_id)
        if job["state"] in ("SUCCEEDED", "FAILED", "REFUSED", "CANCELLED"):
            return job
        time.sleep(0.3)
    raise AssertionError(f"{job_id} did not finish")


def test_a_solve_that_stopped_part_way_is_marked_on_its_job(tmp_path: Path) -> None:
    """The run went to its end, so it did not fail; the job still says it has no solution."""
    store = JobStore(tmp_path)
    capability = "multiphysics.solve_phase_field_fracture_3d"
    try:
        first = store.submit(capability, {"staggered_iters": 4})
        job = _finished(store, first["id"])
        assert job["state"] == "SUCCEEDED" and job["ok"] is True, job
        assert job["error_code"] == "LOAD_PATH_INCOMPLETE"
        assert "load step 3 of 6" in str(job["error"])
        # What the page needs to start it again with the suggested change.
        arguments = store.arguments(first["id"])
        result = store.result(first["id"])
        assert arguments == {"staggered_iters": 4} and result is not None
        assert result["suggested_arguments"]["staggered_iters"] == 8
        fine = store.submit(capability, {})
        assert _finished(store, fine["id"])["error_code"] is None
    finally:
        store.shutdown()


def _write_brief_workspace(
    root: Path, *, geometry_id: str = "g1", revision: str = "r1"
) -> Path:
    ws = root / "study_3d"
    (ws / "geometry_3d").mkdir(parents=True)
    (ws / "geometry_3d" / "preview_3d.json").write_text(
        json.dumps({"geometry_id": "g1"})
    )
    (ws / "state_3d.json").write_text(json.dumps({"draft_revision": "r1"}))
    (ws / "design_brief_3d.json").write_text(
        json.dumps(
            {
                "geometry_id": geometry_id,
                "state_revision": revision,
                "faces": [{"face_tag": "a"}, {"face_tag": "b"}],
                "material": {"name": "Structural steel S355"},
                "safety_factor_target": 1.5,
            }
        )
    )
    return ws


def test_project_lists_briefs_and_recommends_checking_the_part(tmp_path: Path) -> None:
    _write_brief_workspace(tmp_path)
    doc = ProjectStore(tmp_path).describe()
    (row,) = doc["briefs"]
    assert row["workspace"] == "study_3d"
    assert row["status"] == "present"
    assert row["face_count"] == 2
    assert row["material"] == "Structural steel S355"
    assert doc["part_checks"] == []
    assert doc["next_action"]["page"] == "certify"
    assert doc["next_action"]["title"] == "Check your part"


def test_a_checked_part_no_longer_asks_to_be_checked(tmp_path: Path) -> None:
    ws = _write_brief_workspace(tmp_path)
    (ws / "certification_3d").mkdir()
    (ws / "certification_3d" / "part_check.json").write_text(
        json.dumps(
            {
                "schema": "formamech.part-check-3d-v1",
                "verdict": "FAIL",
                "receipt_sha256": "ab",
            }
        )
    )
    # Not a report of ours: ignored.
    (ws / "other").mkdir()
    (ws / "other" / "part_check.json").write_text(
        json.dumps({"schema": "x", "verdict": "PASS"})
    )
    doc = ProjectStore(tmp_path).describe()
    (check,) = doc["part_checks"]
    assert check["workspace"] == "study_3d"
    assert check["verdict"] == "FAIL"
    assert doc["next_action"]["title"] != "Check your part"


@pytest.mark.parametrize(
    ("kwargs", "status"),
    [({"geometry_id": "other"}, "stale"), ({"revision": "edited"}, "drifted")],
)
def test_a_brief_that_no_longer_fits_is_not_offered_for_checking(
    tmp_path: Path, kwargs: dict[str, str], status: str
) -> None:
    _write_brief_workspace(tmp_path, **kwargs)
    doc = ProjectStore(tmp_path).describe()
    assert doc["briefs"][0]["status"] == status
    assert doc["next_action"]["title"] != "Check your part"


def test_project_lists_candidate_rankings_and_keeps_variants_out_of_the_geometry(
    tmp_path: Path,
) -> None:
    ws = _write_brief_workspace(tmp_path)
    (ws / "candidates_3d" / "steps" / "family-s1").mkdir(parents=True)
    (ws / "candidates_3d" / "steps" / "family-s1" / "v000.step").write_text("ISO-10303")
    (ws / "candidates_3d" / "ranking.json").write_text(
        json.dumps(
            {
                "schema": "formamech.candidate-ranking-3d-v1",
                "receipt_sha256": "cd",
                "summary": {
                    "n_candidates": 4,
                    "certified_parts": 2,
                    "best_candidate_id": "family-s1-v000",
                },
            }
        )
    )
    (ws / "other").mkdir()
    (ws / "other" / "ranking.json").write_text(json.dumps({"schema": "x"}))
    doc = ProjectStore(tmp_path).describe()
    (row,) = doc["rankings"]
    assert row["workspace"] == "study_3d"
    assert row["path"] == "study_3d/candidates_3d/ranking.json"
    assert (row["n_candidates"], row["certified_parts"]) == (4, 2)
    assert row["best_candidate_id"] == "family-s1-v000"
    # the variants are alternatives under test: not project geometry, never a reason for "stale"
    assert all("candidates_3d" not in g["path"] for g in doc["geometry"])
    files = ProjectStore(tmp_path).list_files([".step"])
    assert any("candidates_3d" in f["path"] for f in files)


def test_an_unreadable_brief_does_not_break_the_scan(tmp_path: Path) -> None:
    ws = tmp_path / "w"
    ws.mkdir()
    (ws / "design_brief_3d.json").write_text("{not json")
    assert ProjectStore(tmp_path).describe()["briefs"] == []
