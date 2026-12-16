"""The ``calculix`` UMAT target inside a real CalculiX build (skipped unless one is given).

Set ``FORMAMECH_CCX_BUILD`` to the ``src`` directory of a CalculiX source tree that has been built
(it holds ``ccx_<version>.o`` and ``ccx_<version>.a``) and have gfortran on the path. See
``scripts/verify_umat_calculix.py`` for what is run.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

BUILD = os.environ.get("FORMAMECH_CCX_BUILD")
SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "verify_umat_calculix.py"

pytestmark = pytest.mark.skipif(
    not BUILD or shutil.which("gfortran") is None,
    reason="needs FORMAMECH_CCX_BUILD (a built CalculiX source tree) and gfortran",
)


def _run(target: str, tmp_path: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), "--ccx-build", str(BUILD), "--target", target,
         "--workdir", str(tmp_path / target)],
        capture_output=True,
        text=True,
        timeout=1800,
        check=False,
    )  # fmt: skip


def test_the_calculix_target_gives_the_right_stress_force_and_objectivity(
    tmp_path: Path,
) -> None:
    done = _run("calculix", tmp_path)
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stdout.rstrip().endswith("PASS")


def test_the_abaqus_file_is_rotated_twice_by_calculix(tmp_path: Path) -> None:
    """The reported failure: right without rotation, wrong from 30 degrees on."""
    done = _run("abaqus", tmp_path)
    assert done.returncode == 1, done.stdout + done.stderr
    assert "theta    0.0: stress error" in done.stdout
    assert "FAILS" in done.stdout
