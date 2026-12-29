"""The memory limit of one call: what goes over is refused, what comes after is not."""

from __future__ import annotations

import dataclasses
import importlib
import time
from collections.abc import Callable
from fnmatch import fnmatch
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
from piginot.harness.circuit_breaker import (
    AgentResourceCircuitBreaker,
    writing_results,
)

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


@pytest.mark.parametrize("capability", ["fem.solve_3d_solid", "cad.import_3d"])
def test_a_call_over_the_limit_is_refused_before_it_writes(
    tmp_path: Path, capability: str
) -> None:
    breaker = AgentResourceCircuitBreaker(_budget())

    def solve_then_write() -> None:
        _take_and_give_back()
        with writing_results():
            (tmp_path / "result.json").write_text("{}", encoding="utf-8")

    with pytest.raises(CallResourceExhaustedError, match="result was not saved"):
        breaker.execute_guarded(capability, solve_then_write)
    assert not (tmp_path / "result.json").exists()


@pytest.mark.parametrize("capability", ["fem.solve_3d_solid", "cad.import_3d"])
def test_writing_a_result_does_not_get_the_call_refused(capability: str) -> None:
    breaker = AgentResourceCircuitBreaker(_budget())

    def write() -> str:
        with writing_results():
            return _take_and_give_back()

    assert breaker.execute_guarded(capability, write) == "done"


# The files that a person or a later call reads as what a check found.
RESULT_FILES = (
    "part_check.json",
    "credibility_passport.*",
    "part_check_fields.npz",
    "latest_fem_3d.npz",
    "ranking.json",
    "ranking.csv",
    "revision_check.json",
    "revision_report.md",
)


def _is_result(path: Path) -> bool:
    return any(fnmatch(path.name, pattern) for pattern in RESULT_FILES)


def _results(root: Path) -> dict[str, bytes]:
    return {
        p.relative_to(root).as_posix(): p.read_bytes()
        for p in root.rglob("*")
        if p.is_file() and _is_result(p)
    }


def _checkable_box(root: Path) -> FormaMechAgentHarness:
    pytest.importorskip("gmsh")
    harness = FormaMechAgentHarness(
        root, budget=HarnessBudget(max_fem_solves=60, max_dofs=200_000)
    )
    for name, arguments in (
        ("cad.generate_sample_3d", {"template": "box", "mesh_size_mm": 8.0}),
        (
            "cad.set_design_brief_3d",
            {
                "faces": [
                    {"face_tag": "face-0001", "role": "clamped"},
                    {
                        "face_tag": "face-0002",
                        "role": "loaded",
                        "force_n": [0, 0, -500],
                    },
                ],
                "material": {"preset": "steel-s355"},
                "safety_factor_target": 1.5,
            },
        ),
    ):
        envelope = harness.invoke(name, {"workspace_dir": "box", **arguments})
        assert envelope.ok, envelope.error_message
    return harness


def _make_checks_heavy(
    harness: FormaMechAgentHarness, monkeypatch: pytest.MonkeyPatch, module: str
) -> None:
    """Every part check now needs more memory than the harness allows."""
    real: Callable[..., Any] = importlib.import_module(module).run_part_check

    def heavy(*args: Any, **kwargs: Any) -> Any:
        report = real(*args, **kwargs)
        _take_and_give_back()
        return report

    monkeypatch.setattr(f"{module}.run_part_check", heavy)
    harness.circuit_breaker.budget = dataclasses.replace(
        harness.budget, max_call_rss_mb=_budget().max_call_rss_mb
    )


def _assert_refused(envelope: Any) -> None:
    assert envelope.error_code == "CALL_RESOURCE_LIMIT", envelope.error_message
    assert not [p for p in envelope.artifact_paths if _is_result(Path(p))]


def test_a_refused_part_check_leaves_no_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    harness = _checkable_box(tmp_path)
    check = {"workspace_dir": "box"}
    with monkeypatch.context() as patch:
        _make_checks_heavy(harness, patch, "piginot.certify.part_check")
        _assert_refused(harness.invoke("certify.check_part_3d", check))
    assert _results(tmp_path) == {}

    harness.circuit_breaker.budget = harness.budget
    assert harness.invoke("certify.check_part_3d", check).ok
    earlier = _results(tmp_path)
    assert earlier

    # A refused second check, with another load factor, keeps the first one's files.
    _make_checks_heavy(harness, monkeypatch, "piginot.certify.part_check")
    again = {**check, "overload_factor": 1.3}
    _assert_refused(harness.invoke("certify.check_part_3d", again))
    assert _results(tmp_path) == earlier


def test_a_refused_ranking_leaves_no_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    harness = _checkable_box(tmp_path)
    _make_checks_heavy(harness, monkeypatch, "piginot.certify.candidate_ranking")
    _assert_refused(
        harness.invoke(
            "design.rank_candidates_3d",
            {
                "workspace_dir": "box",
                "families": [{"family": "parametric-holed-block", "count": 1}],
                "mesh_size_mm": 8.0,
                "held_out": False,
            },
        )
    )
    assert _results(tmp_path) == {}


@pytest.mark.parametrize("checked_before", [False, True])
def test_a_refused_revision_check_leaves_no_new_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, checked_before: bool
) -> None:
    from piginot.cad.importing_3d import generate_3d_box_step

    harness = _checkable_box(tmp_path)
    if checked_before:
        assert harness.invoke("certify.check_part_3d", {"workspace_dir": "box"}).ok
    earlier = _results(tmp_path)
    generate_3d_box_step(tmp_path / "thinner.step", lx=20.0, ly=8.0, lz=6.4)
    _make_checks_heavy(harness, monkeypatch, "piginot.certify.part_check")
    _assert_refused(
        harness.invoke(
            "certify.check_revision_3d",
            {"workspace_dir": "box", "step_path": "thinner.step"},
        )
    )
    assert _results(tmp_path) == earlier
