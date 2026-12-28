"""The memory limit of one call: what goes over is refused, what comes after is not."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import piginot._process_memory as process_memory
from piginot.harness import (
    CallResourceExhaustedError,
    FormaMechAgentHarness,
    HarnessBudget,
    get_process_rss_mb,
    run_with_resource_guard,
)
from piginot.harness.circuit_breaker import AgentResourceCircuitBreaker

BLOCK_MB = 400


def _take_and_give_back() -> str:
    block = np.ones(BLOCK_MB * 2**20 // 8)
    time.sleep(1.2)
    del block
    return "done"


def _budget() -> HarnessBudget:
    """A limit that the process is under now and that the block goes over."""
    now = process_memory.get_process_rss_mb()
    return HarnessBudget(max_call_rss_mb=int(now) + BLOCK_MB // 2)


def test_the_memory_read_is_what_the_process_holds_now() -> None:
    before = get_process_rss_mb()
    assert before > 1.0
    block = np.ones(BLOCK_MB * 2**20 // 8)
    held = get_process_rss_mb()
    del block
    assert held - before == pytest.approx(BLOCK_MB, abs=60)
    assert get_process_rss_mb() - before == pytest.approx(0.0, abs=60)


def test_without_proc_the_memory_comes_from_ps(monkeypatch: Any) -> None:
    if process_memory.sys.platform == "win32":
        pytest.skip("Windows has its own call")
    direct = get_process_rss_mb()
    monkeypatch.setattr(process_memory, "_STATM", Path("/no/such/file"))
    assert get_process_rss_mb() == pytest.approx(direct, abs=60)


def test_a_call_after_one_that_went_over_the_limit_runs(tmp_path: Path) -> None:
    harness = FormaMechAgentHarness(tmp_path, budget=_budget())
    _take_and_give_back()
    envelope = harness.invoke("discover.capabilities", {"domain": "cad"})
    assert envelope.ok, envelope.error_message


@pytest.mark.parametrize("capability", ["fem.solve_3d_solid", "cad.import_3d"])
def test_a_call_that_goes_over_the_limit_is_refused_each_time(capability: str) -> None:
    # Capabilities of the cad domain run on the calling thread, the others on a worker.
    breaker = AgentResourceCircuitBreaker(_budget())
    for _ in range(2):
        with pytest.raises(CallResourceExhaustedError, match="exceeded RSS ceiling"):
            breaker.execute_guarded(capability, _take_and_give_back)
    assert breaker.execute_guarded(capability, lambda: "small") == "small"


def test_a_failing_call_keeps_its_own_error() -> None:
    def fail() -> None:
        raise LookupError("no such part")

    with pytest.raises(LookupError, match="no such part"):
        run_with_resource_guard(fail, timeout_s=5.0, max_rss_mb=1e6)
