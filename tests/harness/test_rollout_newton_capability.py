"""``robotics.rollout_newton``: batched one-way against two-way coupled rollout from a form."""

from __future__ import annotations

from pathlib import Path

import pytest

from piginot.harness import FormaMechAgentHarness, HarnessBudget

_SMALL = {"batch_size": 4, "steps": 30}


def _harness(tmp_path: Path) -> FormaMechAgentHarness:
    ws = tmp_path / "ws"
    ws.mkdir()
    return FormaMechAgentHarness(ws, budget=HarnessBudget(max_fem_solves=1))


def test_the_builtin_backend_returns_a_receipted_summary_with_curves(
    tmp_path: Path,
) -> None:
    harness = _harness(tmp_path)
    env = harness.invoke("robotics.rollout_newton", dict(_SMALL))
    assert env.ok is True, env.error_message
    r = env.result
    assert r is not None
    assert r["object_backend"] == "builtin"
    assert r["batch_size"] == 4 and r["steps"] == 30
    assert env.receipt_sha256 == r["receipt_sha256"] and len(r["receipt_sha256"]) == 64
    for key in (
        "times_s",
        "tool_divergence_mean_mm",
        "tool_divergence_max_mm",
        "object_divergence_mean_mm",
        "object_divergence_max_mm",
        "tool_z_command_mm",
        "tool_z_two_way_mm",
    ):
        assert len(r[key]) == 30, key
    assert len(r["peak_reaction_force_n_per_env"]) == 4
    # The scene is pressed: contact happens, so the compliant tool falls short of its command.
    assert max(r["peak_reaction_force_n_per_env"]) > 0.0
    assert r["max_tool_divergence_mm"] > 0.0
    assert r["tool_z_two_way_mm"][-1] > r["tool_z_command_mm"][-1]
    # Deeper pushes load the pad harder.
    peaks = r["peak_reaction_force_n_per_env"]
    assert peaks == sorted(peaks)
    assert r["scenario"]["push_depths_mm"][0] < r["scenario"]["push_depths_mm"][-1]
    assert r["object_model"] == "built-in spring-damper stand-in"
    assert harness.fem_solves_used == 0


def test_the_per_step_curves_do_not_change_the_summary_receipt() -> None:
    import numpy as np

    from piginot.robotics.newton_scenarios import build_push_scenario
    from piginot.robotics.newton_warp_bridge import run_batched_newton_rollout

    sc = build_push_scenario(batch_size=2, steps=10)
    plain = run_batched_newton_rollout(
        sc.nodes_mm, sc.tool_traj_mm, contact_radius_mm=sc.contact_radius_mm
    )
    traced = run_batched_newton_rollout(
        sc.nodes_mm,
        sc.tool_traj_mm,
        contact_radius_mm=sc.contact_radius_mm,
        record_traces=True,
    )
    assert plain.traces is None and traced.traces is not None
    assert set(plain.document()) == set(traced.document())
    assert np.isclose(plain.mean_tool_divergence_mm, traced.mean_tool_divergence_mm)
    assert np.isclose(plain.mean_object_divergence_mm, traced.mean_object_divergence_mm)


def test_a_missing_newton_backend_is_a_clear_refusal_with_a_way_forward(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "piginot.robotics.newton_warp_bridge.is_newton_available", lambda: False
    )
    env = _harness(tmp_path).invoke(
        "robotics.rollout_newton", {**_SMALL, "backend": "newton"}
    )
    assert env.ok is False
    assert env.error_code == "BACKEND_UNAVAILABLE"
    assert "the `newton` package" in (env.error_message or "")
    assert "backend 'builtin'" in (env.error_message or "")
    assert env.recovery_hint


def test_the_newton_backend_runs_when_the_plugin_is_installed(tmp_path: Path) -> None:
    pytest.importorskip("newton")
    pytest.importorskip("formamech_newton")
    env = _harness(tmp_path).invoke(
        "robotics.rollout_newton",
        {"backend": "newton", "batch_size": 2, "steps": 6, "grid_nodes": [3, 3, 3]},
    )
    assert env.ok is True, env.error_message
    assert env.result is not None
    assert env.result["object_backend"] == "newton"
    assert env.result["object_model"] == "Newton tetrahedral Neo-Hookean solver"
    assert env.result["newton_installed"] is True
    assert len(env.result["times_s"]) == 6


@pytest.mark.parametrize(
    "args",
    [
        {"batch_size": 65},
        {"steps": 1},
        {"steps": 401},
        {"dt_s": 0.0},
        {"grid_nodes": [1, 3, 3]},
        {"grid_nodes": [3, 3]},
        {"depth_spread": 1.0},
        {"push_depth_mm": -2.0},
        {"push_depth_mm": 4.0},
        {"batch_size": 8, "steps": 100, "backend": "builtin", "grid_nodes": [12, 3, 3]},
        {"tool_stiffness_n_per_mm": 0.0},
    ],
)
def test_out_of_range_requests_are_refused_as_invalid(
    tmp_path: Path, args: dict[str, object]
) -> None:
    env = _harness(tmp_path).invoke("robotics.rollout_newton", {**_SMALL, **args})
    assert env.ok is False
    assert env.error_code == "INVALID_ARGUMENTS"


def test_unknown_arguments_are_refused(tmp_path: Path) -> None:
    env = _harness(tmp_path).invoke("robotics.rollout_newton", {"nope": 1})
    assert env.ok is False


def test_the_capability_is_discoverable_with_a_page(tmp_path: Path) -> None:
    from piginot.workbench_api.pages import page_for

    harness = _harness(tmp_path)
    desc = harness.invoke("discover.describe", {"name": "robotics.rollout_newton"})
    assert desc.ok is True and desc.result is not None
    assert desc.result["cost_class"] == "ZERO_SOLVE"
    assert page_for("robotics.rollout_newton") == "robotics"
    assert page_for("export.usd_3d") == "deliver"


def test_a_diverged_object_model_is_flagged_not_presented_as_a_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from piginot.robotics import newton_warp_bridge as bridge

    real = bridge.run_batched_newton_rollout

    def blow_up(*args: object, **kwargs: object) -> bridge.BatchedRolloutSummary:
        good = real(*args, **kwargs)  # type: ignore[arg-type]
        assert good.traces is not None
        bad = dict(good.traces)
        bad["object_divergence_max_mm"] = [*bad["object_divergence_max_mm"][:-1], 7.6e3]
        return bridge.BatchedRolloutSummary(
            batch_size=good.batch_size,
            steps=good.steps,
            device=good.device,
            total_wall_time_s=good.total_wall_time_s,
            env_steps_per_second=good.env_steps_per_second,
            mean_tool_divergence_mm=good.mean_tool_divergence_mm,
            max_tool_divergence_mm=good.max_tool_divergence_mm,
            mean_object_divergence_mm=good.mean_object_divergence_mm,
            used_warp=good.used_warp,
            traces=bad,
        )

    monkeypatch.setattr(bridge, "run_batched_newton_rollout", blow_up)
    env = _harness(tmp_path).invoke("robotics.rollout_newton", dict(_SMALL))
    assert env.ok is True
    assert env.result is not None
    assert len(env.result["warnings"]) == 1
    assert "unstable" in env.result["warnings"][0]


def test_a_healthy_run_has_no_warnings(tmp_path: Path) -> None:
    env = _harness(tmp_path).invoke("robotics.rollout_newton", dict(_SMALL))
    assert env.ok is True and env.result is not None
    assert env.result["warnings"] == []
