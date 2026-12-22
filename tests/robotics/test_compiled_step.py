"""The control step compiled with Numba and as plain NumPy: one source, the same numbers.

The rest of the suite runs whichever of the two this environment has. Here the two meet, and the
things that keep a compiled run on time are pinned: every kernel is compiled once, before the first
step, and no QP takes more than its share of Newton steps.
"""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from piginot.robotics import (
    compiled,
    dense_qp,
    floating_base,
    humanoid_balance,
    impulse_contact,
    tree_state,
)
from piginot.robotics.humanoid_balance import Push, stand_run
from piginot.robotics.humanoid_walk import WALK_GAINS, GaitSpec, walk_run
from piginot.robotics.robot_import import load_builtin_robot

KERNELS = [
    (dense_qp, "solve_qp"),
    (dense_qp, "_line_search"),
    (tree_state, "_stacked"),
    (tree_state, "_poses"),
    (tree_state, "_about_origin"),
    (tree_state, "_masses"),
    (tree_state, "_forces"),
    (tree_state, "_points"),
    (humanoid_balance, "_internal_forces"),
    (humanoid_balance, "_problem"),
    (impulse_contact, "_problem"),
    (impulse_contact, "_in_cone"),
]
PLANTS = (floating_base.NativeContactPlant, impulse_contact.ImpulseContactPlant)
needs_numba = pytest.mark.skipif(not compiled.COMPILED, reason="needs numba")


def _runs() -> tuple[dict[str, Any], dict[str, Any]]:
    """A stand through a push and the start of a walk: every kernel, at foot strikes too."""
    robot = load_builtin_robot("demo_biped_12dof")
    push = Push("pelvis", (90.0, 60.0, 0.0), 0.02, 0.1)
    stand = stand_run(robot, duration_s=0.2, push=push, compare_stiff_hold=False)
    return stand["balance"], walk_run(robot, gait=GaitSpec(steps=2))["walk"]


def _without_times(run: dict[str, Any]) -> dict[str, Any]:
    kept = {k: v for k, v in run.items() if k not in ("real_time", "wall_time_s")}
    qp = {k: v for k, v in run["qp"].items() if not k.endswith("_ms")}
    return {**kept, "qp": qp}


@needs_numba
def test_every_kernel_gives_what_its_python_source_gives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: dict[Any, list[tuple[Any, ...]]] = {}

    def recorded(kernel: Any, run: Callable[..., Any]) -> Callable[..., Any]:
        seen = calls.setdefault(kernel, [])

        def call(*args: Any) -> Any:
            seen.append(_copied(args))
            return run(*args)

        return call

    kernels = [getattr(module, name) for module, name in KERNELS]
    with monkeypatch.context() as patch:
        for (module, name), kernel in zip(KERNELS, kernels, strict=True):
            # As Python, so that the kernels they call are seen too. The loops of the stacked
            # product are for the compiler only: Python takes NumPy's.
            run = np.matmul if name == "_stacked" else kernel.py_func
            patch.setattr(module, name, recorded(kernel, run))
        for user in (humanoid_balance, impulse_contact):
            patch.setattr(user, "solve_qp", dense_qp.solve_qp)
        _runs()
    for (_, name), kernel in zip(KERNELS, kernels, strict=True):
        seen = calls[kernel]
        assert seen, f"the runs never used {name}"
        for args in seen[:: max(1, len(seen) // 25)]:
            ours, plain = kernel(*_copied(args)), kernel.py_func(*_copied(args))
            if type(ours) is not tuple:
                ours, plain = (ours,), (plain,)
            for a, b in zip(ours, plain, strict=True):
                size = 1.0 + float(np.abs(b).max(initial=0.0))
                np.testing.assert_allclose(a, b, rtol=0.0, atol=1e-7 * size)


def _copied(args: tuple[Any, ...]) -> tuple[Any, ...]:
    return tuple(np.copy(a) if np.ndim(a) else a for a in args)


@needs_numba
def test_a_run_compiles_nothing_after_its_warm_up() -> None:
    stand, walk = _runs()
    for module, name in KERNELS:
        # One kind of arguments each: a second would have stopped a run for seconds.
        assert len(getattr(module, name).signatures) == 1, name
    for run in (stand, walk):
        assert run["real_time"]["compiled"] is True


@needs_numba
def test_a_kernel_calls_only_kernels_of_its_own_file() -> None:
    """Numba keeps compiled code until the kernel's own file changes, whatever it calls."""
    listed = {getattr(module, name) for module, name in KERNELS}
    for module in {module for module, _ in KERNELS}:
        for name, kernel in vars(module).items():
            if not hasattr(kernel, "py_func") or kernel.__module__ != module.__name__:
                continue
            assert kernel in listed, f"{module.__name__}.{name} is not tested here"
            for used in kernel.py_func.__code__.co_names:
                called = getattr(module, used, None)
                if hasattr(called, "py_func"):
                    assert called.__module__ == module.__name__, f"{name} calls {used}"


def test_the_runs_agree_without_the_compiler() -> None:
    code = (
        "import json, tests.robotics.test_compiled_step as t\n"
        "from piginot.robotics.compiled import COMPILED\n"
        "assert not COMPILED\n"
        "print(json.dumps([t._summary(r) for r in t._runs()]))"
    )
    done = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "FORMAMECH_COMPILE": "0"},
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    for ours, plain in zip(_runs(), json.loads(done.stdout), strict=True):
        assert _summary(ours) == pytest.approx(plain, abs=2e-6)


def _summary(run: dict[str, Any]) -> list[float]:
    return [
        *run["final_base_position_m"],
        run["peak_slip_m"],
        run["peak_torque_utilisation"] / 100.0,
        float(run["steps_run"]),
        float(run["qp"]["not_converged_steps"]),
    ]


def test_warming_up_changes_nothing_in_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    warm = [_without_times(run) for run in _runs()]
    monkeypatch.setattr(
        humanoid_balance.BalanceController, "warm_up", lambda self, state: None
    )
    monkeypatch.setattr(
        impulse_contact.ImpulseContactPlant, "warm_up", lambda self, state, dt_s: None
    )
    for ours, cold in zip(warm, (_without_times(run) for run in _runs()), strict=True):
        assert ours == cold


def test_a_controller_stopped_early_still_walks_and_says_so(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from piginot.robotics import humanoid_walk

    simulate = humanoid_walk.simulate_walk
    short = dataclasses.replace(WALK_GAINS, qp_max_iter=2)
    monkeypatch.setattr(
        humanoid_walk,
        "simulate_walk",
        lambda *args, **kwargs: simulate(*args, **{**kwargs, "gains": short}),
    )
    robot = load_builtin_robot("demo_biped_12dof")
    walk = walk_run(robot, gait=GaitSpec(steps=2))["walk"]
    assert walk["walked"] is True
    assert 0 < walk["qp"]["not_converged_steps"] < 30
    assert max(step["landing_error_mm"] for step in walk["landings"]) < 0.5


@pytest.mark.parametrize("bad", [np.nan, np.inf, 1.0e200])
def test_a_simulation_that_breaks_down_ends_at_its_last_sound_step(
    monkeypatch: pytest.MonkeyPatch, bad: float
) -> None:
    """Compiled, NumPy's solver refuses such numbers; as Python, it passes them on."""
    robot = load_builtin_robot("demo_biped_12dof")
    for plant in PLANTS:
        monkeypatch.setattr(plant, "step", _breaking_down(plant.step, bad, at=50))
    stand = stand_run(robot, duration_s=0.2, compare_stiff_hold=False)["balance"]
    walk = walk_run(robot, gait=GaitSpec(steps=2))["walk"]
    for run in (stand, walk):
        assert run["fell"] == {
            "time_s": 0.1,
            "reason": "the simulation became unstable; try a shorter time step",
        }
        assert run["steps_run"] == 50
        assert run["series"]["time_s"][-1] == pytest.approx(0.098)
        assert run["final_tilt_deg"] < 1.0
    assert walk["walked"] is False and stand["stood"] is False


def test_a_simulation_that_breaks_down_at_once_blames_the_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    robot = load_builtin_robot("demo_biped_12dof")
    for plant in PLANTS:
        monkeypatch.setattr(plant, "step", _breaking_down(plant.step, np.nan, at=1))
    with pytest.raises(ValueError, match="broke down in its first step"):
        stand_run(robot, duration_s=0.2, compare_stiff_hold=False)
    with pytest.raises(ValueError, match="broke down in its first step"):
        walk_run(robot, gait=GaitSpec(steps=2))


def _breaking_down(step: Callable[..., Any], bad: float, at: int) -> Callable[..., Any]:
    """A plant's ``step`` that returns ``bad`` for one joint's rate at step ``at`` of a run."""

    def broken(plant: Any, state: Any, tau: Any, dt_s: float, **kwargs: Any) -> Any:
        q, qd, contact = step(plant, state, tau, dt_s, **kwargs)
        plant.taken = getattr(plant, "taken", 0) + 1
        if plant.taken == at:
            qd = qd.copy()
            qd[8] = bad
        return q, qd, contact

    return broken


def test_a_computer_without_a_folder_for_compiled_code_still_compiles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class NoFolder:
        def njit(self, kernel: Any = None, *, cache: bool = False) -> Any:
            if cache:
                raise RuntimeError("cannot cache function: no locator available")
            return ("compiled", kernel)

    monkeypatch.setattr(compiled, "_numba", NoFolder())
    monkeypatch.setattr(compiled, "COMPILED", True)
    assert compiled.compiled(len) == ("compiled", len)
    monkeypatch.setattr(compiled, "COMPILED", False)
    assert compiled.compiled(len) is len
