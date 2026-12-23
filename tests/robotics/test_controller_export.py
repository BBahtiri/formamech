"""The folder with the C controller: what is in it, and what has to hold before it is written."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from piginot.robotics import controller_export
from piginot.robotics.controller_code import ControllerSpec, find_compiler
from piginot.robotics.controller_export import (
    ControllerMismatchError,
    TestedMotion,
    export_controller,
)
from piginot.robotics.humanoid_balance import Push, set_up_stand
from piginot.robotics.humanoid_walk import GaitSpec, set_up_walk
from piginot.robotics.robot_import import load_builtin_robot

needs_compiler = pytest.mark.skipif(
    find_compiler() is None, reason="needs a C compiler (gcc or clang)"
)


def _stand(push_n: float = 0.0) -> TestedMotion:
    setup = set_up_stand(load_builtin_robot("demo_biped_12dof"), duration_s=0.3)
    push = Push("pelvis", (push_n, 0.0, 0.0), 0.05, 0.1) if push_n else None
    return TestedMotion(setup, dt_s=0.002, duration_s=0.3, push=push)


def _export(motion: TestedMotion, out: Path, **options: Any) -> dict[str, Any]:
    return export_controller(
        motion, out, package="biped", model_sha256="a" * 64, **options
    )


@needs_compiler
def test_the_folder_builds_tests_itself_and_says_what_it_is(tmp_path: Path) -> None:
    held = [{"joint": "neck_joint", "position": -0.0, "unit": "deg"}]
    doc = _export(_stand(60.0), tmp_path, held_joints=held, notes=["The moon."])
    root = tmp_path / "biped"
    for f in doc["files"]:
        data = (tmp_path / f["path"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == f["sha256"]
    manifest = json.loads((root / "formamech_manifest.json").read_text("utf-8"))
    assert manifest["manifest_sha256"] == doc["manifest_sha256"]
    assert [j["name"] for j in manifest["joints"]] == [
        j.name for j in load_builtin_robot("demo_biped_12dof").moving_joints
    ]
    checks = doc["checks"]
    assert checks["replay"].startswith("PASSED: 150 steps")
    assert checks["native"]["passed"] and checks["native"]["path_gap_mm"] < 1.0e-3
    assert checks["step_time_ms"]["available"] == 2.0
    readme = (root / "README.md").read_text("utf-8")
    for text in (
        "every 2 ms",
        "| 0 | `left_hip_yaw_joint` | 0.000 deg | 60 N m |",
        "| `neck_joint` | 0.000 deg |",
        "with a push of 60 N for 0.1 s: stood for 0.3 s",
        "- The moon.",
    ):
        assert text in readme
    if shutil.which("cmake") is None:
        return
    build = tmp_path / "build"
    for command in (
        ["cmake", "-S", root, "-B", build],
        ["cmake", "--build", build, "--config", "Release"],
        ["ctest", "--test-dir", build, "-C", "Release", "--output-on-failure"],
        ["cmake", "--install", build, "--prefix", tmp_path / "installed"],
    ):
        done = subprocess.run(
            list(map(str, command)), capture_output=True, text=True, check=False
        )
        assert done.returncode == 0, done.stdout + done.stderr
    assert (tmp_path / "installed" / "include" / "biped" / "controller.h").is_file()


@needs_compiler
def test_nothing_is_written_when_the_c_code_does_something_else(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = ControllerSpec.gains
    wrong = property(lambda self: dataclasses.replace(spec.__get__(self), com_kp=101.0))
    monkeypatch.setattr(ControllerSpec, "gains", wrong)
    with pytest.raises(ControllerMismatchError, match="FAILED: 150 steps"):
        _export(_stand(60.0), tmp_path)
    assert not list(tmp_path.iterdir())


def test_a_run_that_falls_has_no_controller_to_export(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="did not get there: fell after"):
        _export(_stand(3000.0), tmp_path)
    with pytest.raises(ValueError, match="package_name"):
        export_controller(_stand(), tmp_path, package="My Robot", model_sha256="")
    assert not list(tmp_path.iterdir())


def test_without_a_compiler_the_folder_says_that_it_is_unchecked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(controller_export, "find_compiler", lambda: None)
    doc = _export(_stand(), tmp_path)
    assert doc["checks"]["compiled"] is False
    assert "no C compiler" in doc["checks"]["reason"]
    assert "was not compiled there" in (tmp_path / "biped" / "README.md").read_text(
        "utf-8"
    )


@needs_compiler
def test_the_c_code_walks_in_mujoco_too(tmp_path: Path) -> None:
    pytest.importorskip("mujoco")
    setup = set_up_walk(load_builtin_robot("demo_biped_12dof"), gait=GaitSpec(steps=2))
    doc = _export(TestedMotion(setup, dt_s=0.002), tmp_path, mujoco_check=True)
    for plant in ("native", "mujoco"):
        assert doc["checks"][plant]["passed"], doc["checks"][plant]["text"]
        assert doc["checks"][plant]["max_torque_difference_nm"] < 1.0e-4
    assert doc["python"]["text"] == "2 of 2 steps, 60 mm"
    assert "FMC_STOPPED" in (tmp_path / "biped" / "README.md").read_text("utf-8")
