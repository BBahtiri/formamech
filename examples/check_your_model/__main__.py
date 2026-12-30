"""Check a surrogate from outside FormaMech against the solver, start to finish.

    python -m examples.check_your_model --output check-output

It meshes a rubber L-bracket, writes load cases for it, trains ``my_model.py`` (which
does not know FormaMech) in its own process and checks its answers against the solver.
Every step is a capability that the command line, MCP and the Workbench also offer.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from piginot.harness.contracts import HarnessBudget
from piginot.harness.session import FormaMechAgentHarness

_PART = "bracket"
_RUBBER = {
    "name": "Silicone rubber",
    "youngs_modulus_mpa": 3.0,
    "poisson_ratio": 0.4,
    "density_g_per_cm3": 1.1,
    "allowable_von_mises_mpa": 1.5,
}


def _call(
    harness: FormaMechAgentHarness, capability: str, arguments: Mapping[str, Any]
) -> Mapping[str, Any]:
    print(f"-- {capability}", flush=True)
    envelope = harness.invoke(capability, {"workspace_dir": _PART, **arguments})
    if not envelope.ok or envelope.result is None:
        raise SystemExit(f"{capability}: {envelope.error_message}")
    return envelope.result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="check-output", help="a new folder")
    root = Path(parser.parse_args().output)
    if (root / ".formamech-agent").exists():
        raise SystemExit(
            f"{root} holds an earlier run. Name a new folder with --output"
        )
    harness = FormaMechAgentHarness(
        root,
        budget=HarnessBudget(max_fem_solves=200, max_call_wall_time_s=1_800.0),
    )

    _call(
        harness, "cad.generate_sample_3d", {"template": "l-bracket", "mesh_size_mm": 6}
    )
    faces = [
        {"face_tag": "face-0004", "role": "clamped"},
        {"face_tag": "face-0006", "role": "loaded", "force_n": [0.0, -2.5, 0.0]},
    ]
    brief = {"material": _RUBBER, "faces": faces}
    _call(harness, "cad.set_design_brief_3d", brief)
    test = _call(harness, "validate.prepare_model_test_3d", {"practice_cases": 40})

    # Your model, on your side. FormaMech reads its answers and never runs its code.
    predictions = harness.workspace_root / "predictions.npz"
    print("-- my_model.py", flush=True)
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("my_model.py")),
            str(harness.workspace_root / test["test_dir"]),
            str(predictions),
        ],
        check=True,
    )

    report = _call(
        harness,
        "validate.check_outside_model_3d",
        {
            "predictions_path": "predictions.npz",
            "model_name": "plain-pytorch-mlp",
            "framework": "pytorch",
        },
    )
    print(f"\n{report['verdict']}")
    for finding in report["findings"]:
        print(f"  {finding}")
    print(f"\nReport: {harness.workspace_root / report['markdown_path']}")


if __name__ == "__main__":
    main()
