"""Reproducible CLI for Study 5 exact replay and Study 6 decision-quality benchmark.

Example:
    python scripts/studies_3d/study6_decision_quality.py --n-pools 40 --pool-size 30
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path

from piginot.benchmarks.decision_quality import (
    format_decision_benchmark_markdown,
    generate_calibrated_mf_pools,
    replay_study5_deepjeb,
    run_decision_quality_benchmark,
    verify_decision_benchmark_report,
)
from piginot.certify.decision_contract import DecisionObjective


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run exact Study 5 combinatorial replay and calibrated multi-fidelity "
            "matched-wall-time decision-quality benchmark."
        )
    )
    parser.add_argument(
        "--n-pools",
        type=int,
        default=40,
        help="Number of calibrated simulation pools (default: 40).",
    )
    parser.add_argument(
        "--pool-size",
        type=int,
        default=30,
        help="Candidates per pool (default: 30).",
    )
    parser.add_argument(
        "--objective",
        choices=[o.value for o in DecisionObjective],
        default=DecisionObjective.FIND_BEST.value,
        help="Decision objective to benchmark (default: find_best).",
    )
    parser.add_argument(
        "--error-correlation",
        type=float,
        default=0.25,
        help="Error correlation rho between model and elastic FEM (default: 0.25).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Deterministic RNG seed (default: 0).",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to atomically write canonical JSON output.",
    )
    return parser


def _atomic_write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".study6_", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def main(argv: Sequence[str] | None = None) -> int:
    """Run Study 5 replay + Study 6 decision-quality benchmark and print Markdown."""
    args = _build_parser().parse_args(argv)
    objective = DecisionObjective(args.objective)

    study5 = replay_study5_deepjeb()
    pools = generate_calibrated_mf_pools(
        n_pools=args.n_pools,
        pool_size=args.pool_size,
        objective=objective,
        error_correlation=args.error_correlation,
        seed=args.seed,
    )
    report = run_decision_quality_benchmark(
        pools,
        seed=args.seed,
        metadata={
            "error_correlation": args.error_correlation,
            "script": "scripts/studies_3d/study6_decision_quality.py",
        },
    )
    bench_doc = report.document()
    ok, reasons = verify_decision_benchmark_report(bench_doc)
    if not ok:
        raise RuntimeError(
            f"Generated benchmark report failed self-verification: {'; '.join(reasons)}"
        )

    print(format_decision_benchmark_markdown(report, study5=study5), end="")

    if args.output_json is not None:
        payload: dict[str, object] = {
            "study5_replay": study5.document(),
            "benchmark": bench_doc,
        }
        _atomic_write_json(args.output_json, payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
