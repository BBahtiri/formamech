"""Each end-to-end flow from import to passport on a small stand-in part or robot.

The runs on real data need the downloads of ``scripts.e2e.data``; their result files are held to
their limits in ``test_results.py``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from piginot.robotics.controller_export import find_compiler
from scripts.e2e.__main__ import run_flow

pytest.importorskip("gmsh")
pytest.importorskip("torch")

C_CODE = "the C code gives the commands of the simulation"


@pytest.mark.parametrize(
    "flow", ["cad_part", "stress", "fatigue", "robot_arm", "walking_robot"]
)
def test_flow_runs_from_import_to_passport(flow: str, tmp_path: Path) -> None:
    if flow == "walking_robot":
        pytest.importorskip("mujoco")
    run = run_flow(flow, tmp_path, small=True)

    missed = {
        c["name"]: c["value"]
        for c in run.checks
        if not c["passed"] and not c["needs_real"]
    }
    if find_compiler() is None:
        missed.pop(C_CODE, None)
    assert not missed
    assert run.calls, "the flow made no call"
