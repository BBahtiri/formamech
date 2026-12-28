"""The bushing guide states what the benchmark on the published data gives."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[2]


def _tool() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "benchmark_paderborn_bushings",
        ROOT / "scripts" / "benchmark_paderborn_bushings.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_guide_results_are_the_benchmark_results() -> None:
    tool = _tool()
    assert tool.main(["--check"]) == 0, (
        "docs/elastomer-bushing.md differs from the results; run "
        "`python scripts/benchmark_paderborn_bushings.py --write`"
    )
