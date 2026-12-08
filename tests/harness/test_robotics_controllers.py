"""MPC, tendon-arm shape control and tactile slip as harness capabilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from piginot.harness import FormaMechAgentHarness, HarnessBudget
from piginot.workbench_api.pages import page_for


def _harness(tmp_path: Path, solves: int = 32) -> FormaMechAgentHarness:
    return FormaMechAgentHarness(
        tmp_path, budget=HarnessBudget(max_fem_solves=solves, max_dofs=150_000)
    )


def _ok(env: Any) -> dict[str, Any]:
    assert env.ok, env.document().get("error_message")
    assert env.result is not None
    return dict(env.result)


@pytest.mark.parametrize(
    "name",
    [
        "control.mpc_track",
        "control.steer_tendon_arm_clik",
        "control.tactile_slip_sweep",
    ],
)
def test_controllers_are_registered_and_belong_to_the_robotics_page(
    tmp_path: Path, name: str
) -> None:
    env = _harness(tmp_path).invoke("discover.describe", {"name": name})
    assert env.ok
    assert page_for(name) == "robotics"


def test_mpc_tracks_a_reachable_target_and_stays_inside_the_control_period(
    tmp_path: Path,
) -> None:
    out = _ok(
        _harness(tmp_path).invoke(
            "control.mpc_track", {"target_position": 0.7, "true_uncertainty": 1.0}
        )
    )
    loop = out["closed_loop"]
    assert loop["final_error"] < 0.02
    assert loop["violated"] is False
    assert loop["within_control_period"] is True
    assert len(loop["solve_time_ms"]) == len(loop["position"])


def test_the_safety_filter_holds_a_controller_that_wants_to_go_through_the_wall(
    tmp_path: Path,
) -> None:
    # The target is beyond the wall, so the bare controller drives through it.
    out = _ok(
        _harness(tmp_path).invoke(
            "control.mpc_track",
            {"target_position": 1.2, "true_uncertainty": 1.0, "steps": 80},
        )
    )
    assert out["closed_loop_unfiltered"]["violated"] is True
    assert out["closed_loop"]["violated"] is False
    assert out["closed_loop"]["filter_modified_fraction"] > 0.3
    assert out["closed_loop_unfiltered"]["rollout_margin"][0] is None


def test_mpc_breaks_away_from_static_friction(tmp_path: Path) -> None:
    # A small-step linearisation sees no effect of the command inside the stick zone and never moves.
    out = _ok(
        _harness(tmp_path).invoke(
            "control.mpc_track",
            {
                "scenario": "stick_slip_wall",
                "target_position": 0.7,
                "true_uncertainty": 1.0,
                "compare_unfiltered": False,
            },
        )
    )
    assert out["closed_loop"]["final_error"] < 0.05
    assert "closed_loop_unfiltered" not in out


def test_mpc_rejects_a_horizon_of_one(tmp_path: Path) -> None:
    env = _harness(tmp_path).invoke("control.mpc_track", {"horizon": 1})
    assert not env.ok
    assert env.error_code == "INVALID_ARGUMENTS"


def test_arm_controller_closes_in_on_a_reachable_pose(tmp_path: Path) -> None:
    out = _ok(
        _harness(tmp_path).invoke(
            "control.steer_tendon_arm_clik", {"iterations": 4, "num_disks": 3}
        )
    )
    err = out["tip_error_mm"]
    assert len(err) == 5
    assert err[-1] < 0.4 * err[0]
    assert all(
        0.0 <= t <= out["max_tension_n"] for row in out["tensions_n"] for t in row
    )
    assert out["obstacle"] is None
    assert len(out["receipt_sha256"]) == 64


def test_arm_controller_reports_an_unreachable_target_as_not_reached(
    tmp_path: Path,
) -> None:
    out = _ok(
        _harness(tmp_path).invoke(
            "control.steer_tendon_arm_clik",
            {"iterations": 3, "num_disks": 3, "target_tip_mm": [0.0, 0.0, 400.0]},
        )
    )
    assert out["reached"] is False
    assert out["target_source"] == "position"


def test_arm_controller_refuses_tensions_beyond_the_limit(tmp_path: Path) -> None:
    env = _harness(tmp_path).invoke(
        "control.steer_tendon_arm_clik",
        {"start_tensions_n": [50.0, 0.0, 0.0, 0.0], "max_tension_n": 15.0},
    )
    assert not env.ok


def test_slip_sweep_finds_where_the_contact_lets_go(tmp_path: Path) -> None:
    out = _ok(
        _harness(tmp_path).invoke(
            "control.tactile_slip_sweep", {"steps": 4, "shear_max_mm": 1.2}
        )
    )
    slip = out["max_slip_ratio"]
    assert slip == sorted(slip)
    assert slip[0] < 1.0 < slip[-1]
    assert 0.0 < out["slip_onset_shear_mm"] < 1.2
    assert out["slipping_at_max_shear"] is True
    rows, cols = out["taxel_grid"]
    assert len(out["taxel_slip_ratio"]) == rows
    assert len(out["taxel_slip_ratio"][0]) == cols


def test_slip_sweep_spends_one_solve_per_step_and_respects_the_budget(
    tmp_path: Path,
) -> None:
    env = _harness(tmp_path, solves=2).invoke(
        "control.tactile_slip_sweep", {"steps": 3}
    )
    assert not env.ok


def _write_trace(path: Path, rows: int = 600) -> None:
    lines = ["t,fx,fy,fz,tx,ty,tz"]
    for i in range(rows):
        t = i * 0.002
        lines.append(
            f"{t:.4f},{i * 0.01:.4f},0.0,{-2.0 - i * 0.001:.4f},0.0,0.0,{0.001 * i:.5f}"
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def test_wrench_trace_import_summarises_and_thins_a_long_log(tmp_path: Path) -> None:
    _write_trace(tmp_path / "log.csv")
    out = _ok(
        _harness(tmp_path).invoke(
            "robotics.import_wrench_trace", {"input_path": "log.csv"}
        )
    )
    assert out["sample_count"] == 600
    assert out["points_shown"] <= 400
    assert len(out["times_s"]) == len(out["force_magnitude_n"]) == out["points_shown"]
    assert out["peak_force_n"] == pytest.approx(max(out["force_magnitude_n"]), rel=0.05)
    # N m in the log become N mm.
    assert out["peak_torque_n_mm"] == pytest.approx(0.001 * 599 * 1000.0, rel=1e-6)
    assert len(out["trace_sha256"]) == 64


def test_wrench_trace_import_refuses_a_path_outside_the_workspace(
    tmp_path: Path,
) -> None:
    env = _harness(tmp_path).invoke(
        "robotics.import_wrench_trace", {"input_path": "../../etc/passwd"}
    )
    assert not env.ok


def test_mujoco_export_writes_a_fragment_and_a_manifest_and_records_them(
    tmp_path: Path,
) -> None:
    out = _ok(
        _harness(tmp_path).invoke(
            "export.mujoco_compliance",
            {
                "component_name": "finger",
                "stiffness_xyz_n_per_m": [800.0, 800.0, 2500.0],
                "damping_xyz_n_s_per_m": [2.0, 2.0, 5.0],
                "mass_kg": 0.02,
                "max_safe_force_n": 12.0,
            },
        )
    )
    xml = (tmp_path / "exports/mujoco/finger_compliance.xml").read_text(
        encoding="utf-8"
    )
    assert 'stiffness="2500"' in xml
    assert out["mjcf_sha256"]
    assert len(out["files"]) == 2


def test_exports_refuse_a_name_that_would_escape_the_folder(tmp_path: Path) -> None:
    harness = _harness(tmp_path)
    bad_mujoco = harness.invoke(
        "export.mujoco_compliance",
        {
            "component_name": "../../evil",
            "stiffness_xyz_n_per_m": [1.0, 1.0, 1.0],
            "damping_xyz_n_s_per_m": [0.0, 0.0, 0.0],
            "mass_kg": 1.0,
            "max_safe_force_n": 1.0,
        },
    )
    bad_ros = harness.invoke(
        "export.ros2_safety_node", {"node_name": "a/b", "control_rate_hz": 100.0}
    )
    assert not bad_mujoco.ok and not bad_ros.ok
    assert not (tmp_path.parent / "evil_compliance.xml").exists()


def test_ros2_export_records_the_manifest(tmp_path: Path) -> None:
    out = _ok(
        _harness(tmp_path).invoke(
            "export.ros2_safety_node",
            {"node_name": "grip_guard", "control_rate_hz": 200.0},
        )
    )
    assert out["control_rate_hz"] == 200.0
    assert (tmp_path / "exports/ros2/grip_guard_ros2_manifest.json").is_file()
    assert page_for("export.ros2_safety_node") == "deliver"
    assert page_for("robotics.import_wrench_trace") == "robotics"
