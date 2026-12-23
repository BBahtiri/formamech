"""Re-running the Workbench static stress solve on the same part gives the same answer.

The second and later runs are warm-started from the previous result. They used to be
held to a fixed 1e-9 residual instead of the solve's own modulus-scaled tolerance, so a
steel part converged once and then failed every time after, saving a field of zeros.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("skfem")

from piginot.harness import FormaMechAgentHarness, HarnessBudget

STEEL_CANTILEVER = {
    "workspace_dir": "box",
    "faces": [
        {"face_tag": "face-0001", "role": "clamped"},
        {"face_tag": "face-0002", "role": "loaded", "force_n": [0, 0, -500]},
    ],
    "material": {"preset": "steel-s355"},
}


def _briefed_box(tmp_path: Path) -> FormaMechAgentHarness:
    h = FormaMechAgentHarness(
        tmp_path / "agent",
        budget=HarnessBudget(max_fem_solves=20, max_dofs=200_000),
    )
    env = h.invoke(
        "cad.generate_sample_3d",
        {"workspace_dir": "box", "template": "box", "mesh_size_mm": 8.0},
    )
    if not env.ok:
        pytest.skip(f"no 3D CAD kernel to build the sample part: {env.error_message}")
    assert h.invoke("cad.set_design_brief_3d", STEEL_CANTILEVER).ok
    return h


def _fields(h: FormaMechAgentHarness) -> Path:
    return h.workspace_root / "box" / "results_3d" / "latest_fem_3d.npz"


def test_repeated_static_solve_of_a_steel_part_converges_every_time(
    tmp_path: Path,
) -> None:
    h = _briefed_box(tmp_path)
    peaks = []
    for run in range(3):
        env = h.invoke("fem.solve_3d_solid", {"workspace_dir": "box"})
        assert env.ok, env.error_message
        res = env.result
        assert res is not None
        assert res["converged"] is True, f"run {run + 1}: {res['reason']}"
        if run > 0:
            # Later runs take the warm-started (SNAP) path that used to fail.
            assert res.get("snap_stats") is not None
        u = np.load(_fields(h))["nodal_displacement"]
        assert float(np.abs(u).max()) > 0.0
        peaks.append(res["max_displacement_mm"])
    assert peaks[1] == pytest.approx(peaks[0], rel=1e-9)
    assert peaks[2] == pytest.approx(peaks[0], rel=1e-9)


def test_a_failed_solve_keeps_the_last_converged_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from piginot.fem.backend_3d import TorchFemBackend3D

    h = _briefed_box(tmp_path)
    good = h.invoke("fem.solve_3d_solid", {"workspace_dir": "box"})
    assert good.ok and good.result is not None and good.result["converged"]
    before = _fields(h).read_bytes()

    def _fail(self, request, **_kwargs):  # type: ignore[no-untyped-def]
        return self._failed_result(request, "forced failure", 25, 0.0)

    monkeypatch.setattr(TorchFemBackend3D, "solve", _fail)
    bad = h.invoke("fem.solve_3d_solid", {"workspace_dir": "box"})
    assert bad.ok and bad.result is not None
    assert bad.result["converged"] is False
    assert bad.result["fields_npz"] is None
    assert _fields(h).read_bytes() == before


def test_an_all_zero_field_left_by_an_old_failed_run_is_not_a_warm_start(
    tmp_path: Path,
) -> None:
    h = _briefed_box(tmp_path)
    env = h.invoke("fem.solve_3d_solid", {"workspace_dir": "box"})
    assert env.ok and env.result is not None and env.result["converged"]
    n_nodes = np.load(_fields(h))["nodal_displacement"].shape[0]
    np.savez(
        _fields(h),
        nodal_displacement=np.zeros((n_nodes, 3)),
        nodal_von_mises_mpa=np.zeros(n_nodes),
    )
    again = h.invoke("fem.solve_3d_solid", {"workspace_dir": "box"})
    assert again.ok and again.result is not None
    assert again.result["converged"] is True
    assert again.result.get("snap_stats") is None  # solved cold, not from zeros
    assert float(np.abs(np.load(_fields(h))["nodal_displacement"]).max()) > 0.0


def test_a_failed_warm_started_solve_is_repeated_cold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from piginot.fem.backend_3d import TorchFemBackend3D

    h = _briefed_box(tmp_path)
    first = h.invoke("fem.solve_3d_solid", {"workspace_dir": "box"})
    assert first.ok and first.result is not None and first.result["converged"]

    real_solve = TorchFemBackend3D.solve

    def _warm_fails(self, request, **kwargs):  # type: ignore[no-untyped-def]
        if kwargs.get("snap_proposer") is not None:
            return self._failed_result(request, "warm start failed", 25, 0.0)
        return real_solve(self, request, **kwargs)

    monkeypatch.setattr(TorchFemBackend3D, "solve", _warm_fails)
    again = h.invoke("fem.solve_3d_solid", {"workspace_dir": "box"})
    assert again.ok and again.result is not None
    assert again.result["converged"] is True
    assert again.result["max_displacement_mm"] == pytest.approx(
        first.result["max_displacement_mm"], rel=1e-9
    )


def test_a_part_check_whose_nominal_solve_fails_writes_no_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from piginot.fem.backend_3d import TorchFemBackend3D

    h = _briefed_box(tmp_path)

    def _fail(self, request, **_kwargs):  # type: ignore[no-untyped-def]
        return self._failed_result(request, "forced failure", 25, 0.0)

    monkeypatch.setattr(TorchFemBackend3D, "solve", _fail)
    env = h.invoke("certify.check_part_3d", {"workspace_dir": "box"})
    assert env.ok, env.error_message
    assert env.result is not None
    assert "fields_npz" not in env.result
    results = h.workspace_root / "box" / "results_3d"
    assert not (results / "latest_fem_3d.npz").exists()
    assert not (results / "part_check_fields.npz").exists()


def test_a_solve_that_stops_on_the_way_keeps_its_last_state_apart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The viewer can show it, but exports and the next solve do not start from it."""
    from piginot.contracts.convergence import ConvergenceRecorder, StopCause
    from piginot.fem.backend_3d import TorchFemBackend3D

    h = _briefed_box(tmp_path)
    good = h.invoke("fem.solve_3d_solid", {"workspace_dir": "box"})
    assert good.ok and good.result is not None and good.result["converged"]
    before = _fields(h).read_bytes()
    real_solve = TorchFemBackend3D.solve

    def _stops(self, request, **_kwargs):  # type: ignore[no-untyped-def]
        trace = ConvergenceRecorder(self.backend_name)
        trace.start(0.5)
        trace.accept()
        trace.start(1.0)
        trace.stop(StopCause.DIVERGED, "forced failure")
        report = trace.report(returns_last_solved_state=True)
        return replace(real_solve(self, request), converged=False, convergence=report)

    monkeypatch.setattr(TorchFemBackend3D, "solve", _stops)
    env = h.invoke("fem.solve_3d_solid", {"workspace_dir": "box"})
    assert env.ok and env.result is not None
    assert env.error_code == "LOAD_PATH_INCOMPLETE"
    assert env.result["fields_npz"] is None
    kept = h.workspace_root / env.result["stopped_fields_npz"]
    assert np.any(np.load(kept)["nodal_displacement"])
    assert _fields(h).read_bytes() == before
