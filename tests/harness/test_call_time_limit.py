"""How long one call may take: the session's limit, and a job's own."""

from __future__ import annotations

import json
import math
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from piginot.cli import main
from piginot.harness import (
    CallResourceExhaustedError,
    FormaMechAgentHarness,
    HarnessBudget,
    run_with_resource_guard,
)
from piginot.harness.circuit_breaker import writing_results
from piginot.workbench_api import jobs as jobs_module
from piginot.workbench_api.jobs import JobStore


def test_a_job_can_take_longer_than_the_session_says(tmp_path: Path) -> None:
    h = FormaMechAgentHarness(tmp_path, budget=HarnessBudget(max_call_wall_time_s=50.0))
    assert h.seconds_per_call == 50.0
    h.limit_calls_to(700.0)
    assert h.seconds_per_call == 700.0
    assert h.circuit_breaker.budget.max_call_wall_time_s == 700.0
    assert h.invoke("discover.capabilities", {"domain": "fem"}).ok
    # The call read the session from disk again, and the job kept its own limit.
    assert h.circuit_breaker.budget.max_call_wall_time_s == 700.0
    # Other clients of the project go by the session's.
    other = FormaMechAgentHarness.resume(tmp_path)
    assert other.seconds_per_call == 50.0


@pytest.mark.parametrize("seconds", [0.0, -1.0, math.inf, math.nan])
def test_the_limit_is_a_positive_number(tmp_path: Path, seconds: float) -> None:
    with pytest.raises(ValueError, match="positive"):
        FormaMechAgentHarness(tmp_path).limit_calls_to(seconds)


def test_a_call_over_its_limit_is_cut_off(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(
        [
            "agent",
            "invoke",
            "cad.generate_sample_3d",
            "--workspace",
            str(tmp_path),
            "--args-json",
            '{"template": "box"}',
        ]
    )
    assert code == 0
    capsys.readouterr()
    main(
        [
            "agent",
            "invoke",
            "fem.solve_3d_solid",
            "--workspace",
            str(tmp_path),
            "--max-call-seconds",
            "0.0001",
        ]
    )
    doc = json.loads(capsys.readouterr().out)
    assert doc["ok"] is False
    assert doc["error_code"] == "CALL_RESOURCE_LIMIT"


def test_workbench_jobs_pass_their_limit_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[list[str]] = []

    class Done:
        returncode = 0

        def __init__(self, argv: list[str], **_: Any) -> None:
            seen.append(argv)

        def poll(self) -> int:
            return 0

    monkeypatch.setattr(jobs_module.subprocess, "Popen", Done)
    store = JobStore(tmp_path, max_call_seconds=900.0, autostart=False)
    job = store.submit("discover.capabilities", {})
    store._run_one(str(job["id"]))
    (argv,) = seen
    assert argv[0] == sys.executable
    assert argv[argv.index("--max-call-seconds") + 1] == "900.0"


def test_a_call_cut_off_for_time_writes_nothing_afterwards(tmp_path: Path) -> None:
    """The work goes on in its thread after the refusal; it must not save then."""
    ended = threading.Event()

    def too_slow() -> None:
        try:
            time.sleep(0.5)
            with writing_results():
                (tmp_path / "result.json").write_text("{}", encoding="utf-8")
        finally:
            ended.set()

    with pytest.raises(CallResourceExhaustedError, match="wall-time"):
        run_with_resource_guard(too_slow, timeout_s=0.1, max_rss_mb=1e6)
    assert ended.wait(10.0)
    assert not (tmp_path / "result.json").exists()


def test_a_result_that_is_being_saved_when_the_time_ends_is_kept(
    tmp_path: Path,
) -> None:
    def save() -> str:
        with writing_results():
            time.sleep(1.5)
            (tmp_path / "result.json").write_text("{}", encoding="utf-8")
        return "saved"

    assert run_with_resource_guard(save, timeout_s=1.0, max_rss_mb=1e6) == "saved"
    assert (tmp_path / "result.json").exists()
