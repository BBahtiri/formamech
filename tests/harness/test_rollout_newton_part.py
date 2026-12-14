"""``robotics.rollout_newton`` with ``scene: project_part``: the tool presses the project's own mesh."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

import pytest

from piginot.harness import FormaMechAgentHarness, HarnessBudget
from piginot.harness.domains.robotics_controllers import _check_newton_cost
from piginot.robotics.newton_scenarios import part_arrays_from_mesh
from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace
from tests.part_mesh_helpers import box_part_mesh, write_part_study

_PART = {
    "scene": "project_part",
    "youngs_modulus_mpa": 0.05,
    "batch_size": 4,
    "steps": 30,
}


def _harness(
    tmp_path: Path, *, mesh: bool = True, tet10: bool = True
) -> FormaMechAgentHarness:
    ws = tmp_path / "ws"
    ws.mkdir()
    if mesh:
        write_part_study(ws, box_part_mesh(tet10=tet10))
    return FormaMechAgentHarness(ws, budget=HarnessBudget(max_fem_solves=1))


def test_the_project_part_is_pressed_and_the_result_says_which_mesh_and_material(
    tmp_path: Path,
) -> None:
    harness = _harness(tmp_path)
    env = harness.invoke("robotics.rollout_newton", dict(_PART))
    assert env.ok is True, env.error_message
    r = env.result
    assert r is not None
    sc = r["scenario"]
    mesh_file = Workbench3DWorkspace(tmp_path / "ws" / "study_3d").mesh_path
    assert sc["scene"] == "project_part"
    assert sc["workspace_dir"] == "study_3d"
    assert sc["mesh_sha256"] == hashlib.sha256(mesh_file.read_bytes()).hexdigest()
    # The quadratic mesh was reduced to its corner nodes.
    assert (sc["n_nodes"], sc["n_tets"]) == (80, 216)
    assert sc["n_fixed_nodes"] == 20 and sc["n_contact_nodes"] == 20
    assert sc["surface_edge_length_mm"] == pytest.approx(3.0)
    assert sc["contact_point_mm"] == pytest.approx([0.0, -1.5, 9.0])
    assert sc["youngs_modulus_mpa"] == 0.05 and sc["poisson_ratio"] == 0.45
    # Without an explicit value the contact is as stiff as one element edge: E x h.
    assert sc["contact_stiffness_n_per_mm"] == pytest.approx(0.05 * 3.0)
    # Damping a part's nodes can carry per step, not the lattice's 0.04 N s/mm.
    assert sc["contact_damping_n_s_per_mm"] == pytest.approx(8.1e-7, rel=1e-3)
    assert "grid_nodes" not in sc
    assert env.receipt_sha256 == r["receipt_sha256"]
    assert r["warnings"] == []
    # The tool presses the part: contact happens, deeper pushes load it harder.
    peaks = r["peak_reaction_force_n_per_env"]
    assert peaks == sorted(peaks) and peaks[-1] > 0.0
    assert r["max_tool_divergence_mm"] > 0.0
    assert harness.fem_solves_used == 0


def test_a_part_run_is_reproducible_and_depends_on_the_material_it_was_given(
    tmp_path: Path,
) -> None:
    harness = _harness(tmp_path)
    first = harness.invoke("robotics.rollout_newton", dict(_PART))
    again = harness.invoke("robotics.rollout_newton", dict(_PART))
    stiffer = harness.invoke(
        "robotics.rollout_newton", {**_PART, "youngs_modulus_mpa": 0.5}
    )
    assert (
        first.result is not None
        and again.result is not None
        and stiffer.result is not None
    )
    assert (
        first.result["peak_reaction_force_n_per_env"]
        == again.result["peak_reaction_force_n_per_env"]
    )
    assert (
        stiffer.result["peak_reaction_force_n_per_env"][-1]
        > first.result["peak_reaction_force_n_per_env"][-1]
    )


def test_a_linear_mesh_and_the_chosen_contact_point_and_clamp_are_honoured(
    tmp_path: Path,
) -> None:
    env = _harness(tmp_path, tet10=False).invoke(
        "robotics.rollout_newton",
        {
            **_PART,
            "contact_xy_mm": [6.0, 4.5],
            "support_height_fraction": 0.4,
            "push_depth_mm": 0.3,
            "contact_radius_mm": 5.0,
            "object_stiffness_n_per_mm": 0.3,
            "contact_damping_n_s_per_mm": 0.001,
        },
    )
    assert env.ok is True, env.error_message
    assert env.result is not None
    sc = env.result["scenario"]
    assert sc["contact_point_mm"] == pytest.approx([6.0, 4.5, 9.0])
    assert sc["support_z_mm"] == pytest.approx(3.6)
    assert sc["n_fixed_nodes"] == 40  # two lowest layers of 20 nodes
    assert sc["contact_radius_mm"] == 5.0
    assert sc["contact_stiffness_n_per_mm"] == 0.3
    assert sc["contact_damping_n_s_per_mm"] == 0.001
    assert sc["push_depths_mm"][0] == pytest.approx(0.15)


def test_a_part_needs_its_material_stated(tmp_path: Path) -> None:
    args = {k: v for k, v in _PART.items() if k != "youngs_modulus_mpa"}
    env = _harness(tmp_path).invoke("robotics.rollout_newton", args)
    assert env.ok is False
    assert env.error_code == "INVALID_ARGUMENTS"
    assert "youngs_modulus_mpa" in (env.error_message or "")


def test_no_mesh_in_the_project_points_to_the_geometry_page(tmp_path: Path) -> None:
    env = _harness(tmp_path, mesh=False).invoke("robotics.rollout_newton", dict(_PART))
    assert env.ok is False
    assert "no 3D mesh in workspace study_3d" in (env.error_message or "")
    assert "Geometry page" in (env.error_message or "")


def test_a_push_the_surface_cannot_take_is_refused_with_the_limit(
    tmp_path: Path,
) -> None:
    env = _harness(tmp_path).invoke(
        "robotics.rollout_newton", {**_PART, "push_depth_mm": 3.0}
    )
    assert env.ok is False
    assert env.error_code == "INVALID_ARGUMENTS"
    assert "surface element length" in (env.error_message or "")


def test_the_lattice_stays_the_default_scene(tmp_path: Path) -> None:
    env = _harness(tmp_path).invoke(
        "robotics.rollout_newton", {"batch_size": 2, "steps": 10}
    )
    assert env.ok is True and env.result is not None
    assert env.result["scenario"]["scene"] == "lattice"
    assert env.result["scenario"]["grid_nodes"] == [5, 5, 3]


def test_the_lattice_keeps_the_contact_damping_it_always_had(tmp_path: Path) -> None:
    env = _harness(tmp_path).invoke(
        "robotics.rollout_newton", {"batch_size": 2, "steps": 10}
    )
    assert env.ok is True and env.result is not None
    assert "contact_damping_n_s_per_mm" not in env.result["scenario"]


def test_a_run_whose_objects_drift_further_than_the_push_is_flagged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from piginot.robotics import newton_warp_bridge as bridge

    real = bridge.run_batched_newton_rollout

    def drift(*args: object, **kwargs: object) -> bridge.BatchedRolloutSummary:
        good = real(*args, **kwargs)  # type: ignore[arg-type]
        assert good.traces is not None
        # A finite but impossible 3 mm mean difference.
        traces = {**good.traces, "object_divergence_max_mm": [0.1, 3.0]}
        return replace(good, traces=traces)

    monkeypatch.setattr(bridge, "run_batched_newton_rollout", drift)
    env = _harness(tmp_path).invoke("robotics.rollout_newton", dict(_PART))
    assert env.ok is True and env.result is not None
    # The deepest push is 0.675 mm, so a 3 mm mean difference cannot be a real result.
    assert len(env.result["warnings"]) == 1
    assert "unstable" in env.result["warnings"][0]


def test_the_form_lists_the_part_scene_and_the_capability_stays_on_the_robotics_page(
    tmp_path: Path,
) -> None:
    from piginot.workbench_api.pages import page_for

    desc = _harness(tmp_path).invoke(
        "discover.describe", {"name": "robotics.rollout_newton"}
    )
    assert desc.ok is True and desc.result is not None
    props = desc.result["input_schema"]["properties"]
    assert props["scene"]["enum"] == ["lattice", "project_part"]
    assert {
        "workspace_dir",
        "support_height_fraction",
        "contact_xy_mm",
        "contact_damping_n_s_per_mm",
    } <= set(props)
    assert page_for("robotics.rollout_newton") == "robotics"


def _part_arrays() -> tuple[object, object]:
    nodes, tets, _ = part_arrays_from_mesh(box_part_mesh())
    return nodes, tets


def test_a_stiff_part_is_refused_before_newton_is_asked_to_step_it() -> None:
    nodes, tets = _part_arrays()
    with pytest.raises(
        ValueError, match=r"needs 19128 substeps per step.*stops at 4000"
    ):
        _check_newton_cost(
            nodes, tets, youngs_mpa=500.0, poisson=0.45, dt_s=1.0 / 60.0, env_steps=8
        )


def test_a_part_that_is_too_much_work_for_one_call_says_how_much_fits() -> None:
    nodes, tets = _part_arrays()
    with pytest.raises(
        ValueError, match=r"can run 192 environment-steps.*asked for 193"
    ):
        _check_newton_cost(
            nodes, tets, youngs_mpa=0.05, poisson=0.45, dt_s=1.0 / 60.0, env_steps=193
        )
    _check_newton_cost(
        nodes, tets, youngs_mpa=0.05, poisson=0.45, dt_s=1.0 / 60.0, env_steps=192
    )


def test_the_newton_backend_presses_the_part_when_the_plugin_is_installed(
    tmp_path: Path,
) -> None:
    pytest.importorskip("newton")
    pytest.importorskip("formamech_newton")
    env = _harness(tmp_path, tet10=False).invoke(
        "robotics.rollout_newton",
        {**_PART, "backend": "newton", "batch_size": 2, "steps": 12},
    )
    assert env.ok is True, env.error_message
    assert env.result is not None
    assert env.result["object_backend"] == "newton"
    assert env.result["scenario"]["scene"] == "project_part"
    # Quick ramp, deepest push of 1.1 mm into 3 mm elements: stable with the part's own damping.
    assert env.result["warnings"] == []
    assert len(env.result["times_s"]) == 12
    peaks = env.result["peak_reaction_force_n_per_env"]
    assert peaks[-1] > peaks[0] > 0.0


def test_the_newton_backend_refuses_a_stiff_part_through_the_capability(
    tmp_path: Path,
) -> None:
    pytest.importorskip("newton")
    pytest.importorskip("formamech_newton")
    env = _harness(tmp_path).invoke(
        "robotics.rollout_newton",
        {**_PART, "backend": "newton", "youngs_modulus_mpa": 500.0, "batch_size": 2},
    )
    assert env.ok is False
    assert env.error_code == "INVALID_ARGUMENTS"
    assert "substeps" in (env.error_message or "")
