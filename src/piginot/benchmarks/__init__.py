"""FormaMech reproducible 3D scaling, external V&V datasets & industry benchmarks (V4-2 / V5-3)."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from piginot.benchmarks.external_data import (
        DATASET_REGISTRY,
        EXTERNAL_DATASET_MANIFEST_SCHEMA,
        ExternalDatasetSpec,
        LicenseTier,
        PreparedDatasetCache,
        list_external_datasets,
        prepare_dataset_cache,
        resolve_dataset_spec,
    )
    from piginot.benchmarks.formabench import (
        FORMABENCH_CANDIDATE_SCHEMA,
        FORMABENCH_SCHEMA,
        DiscretizationEvidence,
        FormaBenchCandidate,
        FormaBenchLeaderboard,
        FormaBenchModelResult,
        FormaBenchRunner,
        run_builtin_formabench_suite,
        verify_formabench_leaderboard,
    )
    from piginot.benchmarks.industry_suite import (
        INDUSTRY_BENCHMARK_SCHEMA,
        BcShiftStressResult,
        IndustryBenchmarkConfig,
        IndustryBenchmarkReport,
        ScaleBenchmarkPoint,
        run_industry_benchmark_suite,
    )
    from piginot.benchmarks.suite_3d import (
        BENCHMARK_REPORT_SCHEMA,
        BenchmarkProfile,
        BenchmarkReport3D,
        run_benchmark_suite_3d,
    )

_EXPORTS: dict[str, tuple[str, str]] = {
    "BENCHMARK_REPORT_SCHEMA": (
        "piginot.benchmarks.suite_3d",
        "BENCHMARK_REPORT_SCHEMA",
    ),
    "BenchmarkProfile": ("piginot.benchmarks.suite_3d", "BenchmarkProfile"),
    "BenchmarkReport3D": ("piginot.benchmarks.suite_3d", "BenchmarkReport3D"),
    "run_benchmark_suite_3d": ("piginot.benchmarks.suite_3d", "run_benchmark_suite_3d"),
    "DATASET_REGISTRY": ("piginot.benchmarks.external_data", "DATASET_REGISTRY"),
    "EXTERNAL_DATASET_MANIFEST_SCHEMA": (
        "piginot.benchmarks.external_data",
        "EXTERNAL_DATASET_MANIFEST_SCHEMA",
    ),
    "ExternalDatasetSpec": ("piginot.benchmarks.external_data", "ExternalDatasetSpec"),
    "LicenseTier": ("piginot.benchmarks.external_data", "LicenseTier"),
    "PreparedDatasetCache": (
        "piginot.benchmarks.external_data",
        "PreparedDatasetCache",
    ),
    "list_external_datasets": (
        "piginot.benchmarks.external_data",
        "list_external_datasets",
    ),
    "prepare_dataset_cache": (
        "piginot.benchmarks.external_data",
        "prepare_dataset_cache",
    ),
    "resolve_dataset_spec": (
        "piginot.benchmarks.external_data",
        "resolve_dataset_spec",
    ),
    "FORMABENCH_CANDIDATE_SCHEMA": (
        "piginot.benchmarks.formabench",
        "FORMABENCH_CANDIDATE_SCHEMA",
    ),
    "FORMABENCH_SCHEMA": ("piginot.benchmarks.formabench", "FORMABENCH_SCHEMA"),
    "DiscretizationEvidence": (
        "piginot.benchmarks.formabench",
        "DiscretizationEvidence",
    ),
    "FormaBenchCandidate": ("piginot.benchmarks.formabench", "FormaBenchCandidate"),
    "FormaBenchLeaderboard": ("piginot.benchmarks.formabench", "FormaBenchLeaderboard"),
    "FormaBenchModelResult": ("piginot.benchmarks.formabench", "FormaBenchModelResult"),
    "FormaBenchRunner": ("piginot.benchmarks.formabench", "FormaBenchRunner"),
    "run_builtin_formabench_suite": (
        "piginot.benchmarks.formabench",
        "run_builtin_formabench_suite",
    ),
    "verify_formabench_leaderboard": (
        "piginot.benchmarks.formabench",
        "verify_formabench_leaderboard",
    ),
    "INDUSTRY_BENCHMARK_SCHEMA": (
        "piginot.benchmarks.industry_suite",
        "INDUSTRY_BENCHMARK_SCHEMA",
    ),
    "BcShiftStressResult": (
        "piginot.benchmarks.industry_suite",
        "BcShiftStressResult",
    ),
    "IndustryBenchmarkConfig": (
        "piginot.benchmarks.industry_suite",
        "IndustryBenchmarkConfig",
    ),
    "IndustryBenchmarkReport": (
        "piginot.benchmarks.industry_suite",
        "IndustryBenchmarkReport",
    ),
    "ScaleBenchmarkPoint": (
        "piginot.benchmarks.industry_suite",
        "ScaleBenchmarkPoint",
    ),
    "run_industry_benchmark_suite": (
        "piginot.benchmarks.industry_suite",
        "run_industry_benchmark_suite",
    ),
}


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_path, attr = target
    mod = importlib.import_module(mod_path)
    value = getattr(mod, attr)
    globals()[name] = value
    return value


__all__ = (
    "BENCHMARK_REPORT_SCHEMA",
    "DATASET_REGISTRY",
    "EXTERNAL_DATASET_MANIFEST_SCHEMA",
    "FORMABENCH_CANDIDATE_SCHEMA",
    "FORMABENCH_SCHEMA",
    "INDUSTRY_BENCHMARK_SCHEMA",
    "BcShiftStressResult",
    "BenchmarkProfile",
    "BenchmarkReport3D",
    "ExternalDatasetSpec",
    "DiscretizationEvidence",
    "FormaBenchCandidate",
    "FormaBenchLeaderboard",
    "FormaBenchModelResult",
    "FormaBenchRunner",
    "IndustryBenchmarkConfig",
    "IndustryBenchmarkReport",
    "LicenseTier",
    "PreparedDatasetCache",
    "ScaleBenchmarkPoint",
    "list_external_datasets",
    "prepare_dataset_cache",
    "resolve_dataset_spec",
    "run_benchmark_suite_3d",
    "run_builtin_formabench_suite",
    "run_industry_benchmark_suite",
    "verify_formabench_leaderboard",
)
