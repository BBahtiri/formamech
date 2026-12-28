"""The README's first example runs on the ``[runtime]`` extra alone.

That extra installs numpy, torch and safetensors. Predicting with a shipped bundle,
and refusing a request outside its envelope, must not reach for the FEM or CAD stack.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Installed by other extras, never by [runtime]. (sympy comes with torch.)
_NOT_IN_RUNTIME = (
    "ezdxf",
    "gmsh",
    "matplotlib",
    "meshio",
    "scipy",
    "skfem",
    "threadpoolctl",
)

_BLOCK = f"""
import sys

class Block:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in {_NOT_IN_RUNTIME!r}:
            raise ModuleNotFoundError(f"No module named {{name!r}}", name=name)

sys.meta_path.insert(0, Block())
"""

_SCRIPT = """
from formamech.cli import main

bundle = "bundles/notched-v1-cp-freeze"
codes = [
    main(
        ["predict", bundle, "--request", f"bundles/requests/{name}.json",
         "--mode", "fast", "--no-confidence", "--output", f"{sys.argv[1]}/runs/{name}.json"]
    )
    for name in ("notched-in-domain", "notched-out-of-envelope")
]
assert codes == [0, 2], codes
"""


def _run(script: str, *args: str) -> str:
    """Run ``script`` in a fresh interpreter that only has the runtime's packages."""
    environment = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            filter(None, (str(ROOT / "src"), os.environ.get("PYTHONPATH", "")))
        ),
    }
    result = subprocess.run(
        [sys.executable, "-c", _BLOCK + script, *args],
        cwd=ROOT,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


def test_predict_and_refusal_need_only_the_runtime_extra(tmp_path: Path) -> None:
    _run(_SCRIPT, str(tmp_path))
    assert '"IN_DOMAIN"' in (tmp_path / "runs/notched-in-domain.json").read_text(
        "utf-8"
    )
    refused = (tmp_path / "runs/notched-out-of-envelope.json").read_text("utf-8")
    assert '"REFUSED"' in refused
    assert "PARAMETER_OUT_OF_BOUNDS" in refused


def test_readme_example_prints_what_the_readme_shows() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    shown = readme.split("The script asks the model twice", 1)[1]
    shown = shown.split("```text\n", 1)[1].split("```", 1)[0]
    assert _run("from examples.first_prediction import main\nmain()\n") == shown
