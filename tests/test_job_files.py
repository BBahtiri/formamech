"""A job record is replaced by one process while another one reads it."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from piginot import _job_files
from piginot.ui.workbench.job_runner import JobRecord, WorkbenchJobRunner


@pytest.fixture(autouse=True)
def waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    slept: list[float] = []
    monkeypatch.setattr(_job_files.time, "sleep", slept.append)
    return slept


def _refuse_reads(
    monkeypatch: pytest.MonkeyPatch, name: str, times: int
) -> dict[str, int]:
    """As Windows does while the file is being replaced."""
    left = {"n": times}
    read = Path.read_text

    def read_text(self: Path, *args: object, **kwargs: object) -> str:
        if self.name == name and left["n"]:
            left["n"] -= 1
            raise PermissionError(13, "Permission denied", str(self))
        return read(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "read_text", read_text)
    return left


def test_a_job_is_read_and_listed_while_its_record_is_replaced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, waits: list[float]
) -> None:
    runner = WorkbenchJobRunner(tmp_path / "jobs")
    record = JobRecord(
        job_id="j1",
        kind="compile",
        command=("x",),
        pid=1,
        state="RUNNING",
        exit_code=None,
        started_utc="2026-12-24T00:00:00Z",
        finished_utc=None,
        log_path="j1.log",
        output_dir="run",
    )
    runner._save(record)
    left = _refuse_reads(monkeypatch, "j1.json", 2)
    assert runner.load("j1") == record
    left["n"] = 2
    assert runner.list_jobs() == (record,)
    assert len(waits) == 4


def test_a_record_that_stays_refused_or_damaged_is_not_waited_for_forever(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, waits: list[float]
) -> None:
    path = tmp_path / "job.json"
    path.write_text("{half", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        _job_files.read_json(path)
    assert sum(waits) < 0.5
    path.write_text("{}", encoding="utf-8")
    _refuse_reads(monkeypatch, "job.json", 100)
    with pytest.raises(PermissionError):
        _job_files.read_json(path)
    assert sum(waits) < 5.0


@pytest.mark.parametrize("system", ["nt", "posix"])
def test_only_windows_waits_for_a_reader_to_let_go(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, waits: list[float], system: str
) -> None:
    calls = []

    def replace(source: Path, target: Path) -> None:
        calls.append(target)
        if len(calls) < 3:
            raise PermissionError(13, "Permission denied")

    fake = type("Os", (), {"name": system, "replace": staticmethod(replace)})
    monkeypatch.setattr(_job_files, "os", fake)
    source, target = tmp_path / "a", tmp_path / "b"
    if system == "nt":
        _job_files.replace_file(source, target)
        assert len(calls) == 3 and len(waits) == 2
    else:
        with pytest.raises(PermissionError):
            _job_files.replace_file(source, target)
        assert len(calls) == 1 and not waits
