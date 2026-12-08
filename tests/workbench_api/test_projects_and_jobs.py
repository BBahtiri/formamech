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
    finally:
        store.shutdown()
