"""Run end-to-end flows on real data and write what came out.

python -m scripts.e2e                                  # every flow, results to docs/
python -m scripts.e2e cad_part --small --out /tmp/e2e  # a stand-in, in minutes
"""

from __future__ import annotations

import argparse
import importlib
import sys
import tempfile
from pathlib import Path

from . import data
from .report import Run

RESULTS = data.REPO_ROOT / "docs" / "assets" / "validation"


def run_flow(flow: str, root: Path, *, small: bool = False) -> Run:
    module = importlib.import_module(f"scripts.e2e.{flow}")
    limits = {"max_dofs": module.MAX_DOFS} if hasattr(module, "MAX_DOFS") else {}
    run = Run(flow, root / "project", real=not small, **limits)
    if small:
        stand_in = root / "stand_in"
        stand_in.mkdir(parents=True, exist_ok=True)
        inputs = module.small_inputs(stand_in)
    else:
        inputs = module.real_inputs(data.paths(flow))
    module.run(run, inputs)
    return run


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("flows", nargs="*", default=[])
    parser.add_argument(
        "--small", action="store_true", help="stand-in parts, no download"
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--work", type=Path, default=None, help="keep the project folders here"
    )
    args = parser.parse_args()
    out = args.out or (
        Path(tempfile.gettempdir()) / "formamech-e2e" if args.small else RESULTS
    )
    missed = 0
    for flow in args.flows or data.FLOWS:
        work = args.work or Path(tempfile.mkdtemp(prefix="formamech-e2e-"))
        print(f"== {flow}", flush=True)
        run = run_flow(flow, work / flow, small=args.small)
        run.write(out / f"e2e_{flow}_check.json")
        missed += sum(not c["passed"] for c in run.checks)
    print(f"{missed} limit(s) missed", flush=True)
    return 1 if missed else 0


if __name__ == "__main__":
    sys.exit(main())
