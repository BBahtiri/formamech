"""Cyclic self-heating of a viscoelastic part: coupling, energy balances and the harness card."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from piginot.fem.backend_3d import DirichletBC3D
from piginot.fem.self_heating_3d import (
    SELF_HEATING_SCHEMA,
    CyclicLoadSpec,
    CyclicSelfHeatingResult,
    SelfHeatingThermal,
    solve_cyclic_self_heating_3d,
)
from piginot.harness import FormaMechAgentHarness, HarnessBudget
from piginot.stateful import (
    GeneralizedMaxwellConfig,
    GeneralizedMaxwellViscoelastic,
    MaxwellBranch,
)
from piginot.stateful.fem_stepper_3d import (
    LoadStep3D,
    solve_incremental_fem_3d_trajectory,
)
from tests.part_mesh_helpers import box_part_mesh, write_part_study


def _law(activation_k: float = 0.0) -> GeneralizedMaxwellConfig:
    return GeneralizedMaxwellConfig(
        equilibrium_modulus_mpa=3.0,
        poisson_ratio=0.4,
        branches=(
            MaxwellBranch(stiffness_ratio=1.0, relaxation_time=0.5),
            MaxwellBranch(stiffness_ratio=0.6, relaxation_time=4.0),
        ),
        activation_temperature_k=activation_k,
    )


def _load(**kwargs: object) -> CyclicLoadSpec:
    base: dict[str, object] = {
        "peak_strain": 0.1,
        "cycles": 2,
        "steps_per_cycle": 24,
    }
    base.update(kwargs)
    return CyclicLoadSpec(**base)  # type: ignore[arg-type]


@pytest.fixture(scope="module")
def mesh():  # type: ignore[no-untyped-def]
    return box_part_mesh(4, 3, 3, 4.0)


@pytest.fixture(scope="module")
def baseline(mesh) -> CyclicSelfHeatingResult:  # type: ignore[no-untyped-def]
    return solve_cyclic_self_heating_3d(mesh, _law(6000.0), _load())


# ------------------------------------------------------------------ the run itself


def test_baseline_run_converges_heats_the_part_and_closes_both_balances(
    baseline: CyclicSelfHeatingResult,
) -> None:
    r = baseline
    assert r.converged
    assert r.time_s.shape == (48,)
    assert np.all(np.diff(r.time_s) > 0.0)
    assert float(np.sum(r.step_dissipation_mj)) > 0.0
    assert np.all(r.step_dissipation_mj >= -1e-12)
    # Dissipation is the heat source, so the part warms, monotonically on average.
    assert r.mean_temperature_k[-1] > r.mean_temperature_k[0]
    assert r.peak_temperature_rise_k > 0.0
    assert r.adiabatic_rise_per_cycle_k_max >= r.adiabatic_rise_per_cycle_k_mean > 0.0
    assert r.entropy_production_j_per_k > 0.0
    # Thermal ledger: heat released = heat stored + convective loss, to solver tolerance.
    hb = r.heat_balance
    assert hb.heat_released_j > 0.0
    assert hb.residual_rel < 1e-8
    # Released heat is the dissipation, converted from mJ to J.
    assert hb.heat_released_j == pytest.approx(
        1e-3 * float(np.sum(r.step_dissipation_mj)), rel=1e-9
    )
    # Mechanical ledger: closes to the scheme's first-order error, second law holds,
    # and the closed cycle did non-negative net work.
    led = r.ledger
    assert led.passed
    assert led.cycle_closed is True
    assert led.cycle_work_ok is True
    assert led.total_dissipation == pytest.approx(
        float(np.sum(r.step_dissipation_mj)), rel=1e-9
    )
    levels = led.level_dissipation_totals
    assert levels is not None
    assert len(levels) == 2
    assert levels[0] > levels[1] > 0.0
    assert len(led.cycle_summaries()) == 2
    # Hysteresis: the loading branch carries more force than the unloading branch.
    assert r.force_n.max() > 0.0
    area = float(
        np.sum(0.5 * (r.force_n[1:] + r.force_n[:-1]) * np.diff(r.displacement_mm))
    )
    assert area > 0.0


def test_nodal_outputs_are_finite_and_shaped_for_the_viewer(
    baseline: CyclicSelfHeatingResult, mesh
) -> None:  # type: ignore[no-untyped-def]
    n = len(mesh.nodes)
    assert baseline.nodal_temperature_k.shape == (n,)
    assert baseline.nodal_displacement.shape == (n, 3)
    assert baseline.nodal_cycle_dissipation_mj_per_mm3.shape == (n,)
    assert np.all(np.isfinite(baseline.nodal_temperature_k))
    assert np.all(baseline.nodal_cycle_dissipation_mj_per_mm3 >= -1e-12)
    # Last full cycle carries the heat the temperature field comes from.
    assert float(baseline.nodal_cycle_dissipation_mj_per_mm3.max()) > 0.0


def test_document_is_a_deterministic_receipt_that_ignores_wall_time(
    mesh, baseline: CyclicSelfHeatingResult
) -> None:  # type: ignore[no-untyped-def]
    again = solve_cyclic_self_heating_3d(mesh, _law(6000.0), _load())
    a, b = baseline.document(), again.document()
    assert a["schema"] == SELF_HEATING_SCHEMA
    assert a["result_sha256"] == b["result_sha256"]
    assert "not an experimental validation" in a["scope"].lower()
    assert a["energy_audit"]["schema"] == "formamech.energy-audit-v1"
    assert a["steps"]["force_n"] and len(a["steps"]["force_n"]) == 48
    assert a["energy_audit"]["cycles"][0]["mean_temperature_k_at_end"] > 293.15
    slim = baseline.document(include_steps=False)
    assert "steps" not in slim
    assert slim["result_sha256"] != a["result_sha256"]


# ------------------------------------------------------------- physics of the coupling


def test_without_convection_all_released_heat_is_stored(mesh) -> None:  # type: ignore[no-untyped-def]
    thermal = SelfHeatingThermal(convection_w_per_mm2_k=0.0)
    r = solve_cyclic_self_heating_3d(mesh, _law(), _load(cycles=1), thermal)
    assert r.heat_balance.convective_loss_j == 0.0
    assert r.heat_balance.stored_thermal_j == pytest.approx(
        r.heat_balance.heat_released_j, rel=1e-9
    )


def test_strong_convection_carries_heat_away_and_the_ledger_still_closes(mesh) -> None:  # type: ignore[no-untyped-def]
    insulated = solve_cyclic_self_heating_3d(
        mesh, _law(), _load(), SelfHeatingThermal(convection_w_per_mm2_k=0.0)
    )
    cooled = solve_cyclic_self_heating_3d(
        mesh, _law(), _load(), SelfHeatingThermal(convection_w_per_mm2_k=5.0e-3)
    )
    assert cooled.heat_balance.convective_loss_j > 0.0
    assert cooled.heat_balance.residual_rel < 1e-8
    assert cooled.peak_temperature_rise_k < insulated.peak_temperature_rise_k
    # Law without activation never sees the temperature, so dissipation is identical.
    assert float(np.sum(cooled.step_dissipation_mj)) == pytest.approx(
        float(np.sum(insulated.step_dissipation_mj)), rel=1e-9
    )


def test_heat_fraction_scales_the_heating_but_not_an_uncoupled_law(mesh) -> None:  # type: ignore[no-untyped-def]
    full = solve_cyclic_self_heating_3d(
        mesh, _law(), _load(cycles=1), SelfHeatingThermal(heat_fraction=1.0)
    )
    half = solve_cyclic_self_heating_3d(
        mesh, _law(), _load(cycles=1), SelfHeatingThermal(heat_fraction=0.5)
    )
    none = solve_cyclic_self_heating_3d(
        mesh, _law(), _load(cycles=1), SelfHeatingThermal(heat_fraction=0.0)
    )
    assert half.heat_balance.heat_released_j == pytest.approx(
        0.5 * full.heat_balance.heat_released_j, rel=1e-9
    )
    assert none.heat_balance.heat_released_j == 0.0
    assert none.peak_temperature_rise_k == pytest.approx(0.0, abs=1e-9)
    assert none.mean_temperature_k[-1] == pytest.approx(293.15, abs=1e-9)
    assert float(np.sum(half.step_dissipation_mj)) == pytest.approx(
        float(np.sum(full.step_dissipation_mj)), rel=1e-9
    )


def test_a_temperature_dependent_law_responds_to_the_part_temperature(mesh) -> None:  # type: ignore[no-untyped-def]
    warm = SelfHeatingThermal(
        initial_temperature_k=313.15, ambient_temperature_k=313.15
    )
    # 96 steps per cycle: at 20 K above the reference the fast relaxation time falls to
    # about a quarter, and the step has to follow it for the audit to pass.
    load = _load(cycles=1, steps_per_cycle=96)
    plain = solve_cyclic_self_heating_3d(mesh, _law(0.0), load, warm)
    shifted = solve_cyclic_self_heating_3d(mesh, _law(6000.0), load, warm)
    d_plain = float(np.sum(plain.step_dissipation_mj))
    d_shifted = float(np.sum(shifted.step_dissipation_mj))
    assert abs(d_shifted - d_plain) / d_plain > 0.05
    assert shifted.ledger.passed
    assert shifted.heat_balance.residual_rel < 1e-8
    assert shifted.activation_temperature_k == 6000.0
    # The same law at the reference temperature is the temperature-independent law.
    at_ref = solve_cyclic_self_heating_3d(mesh, _law(6000.0), load)
    base = solve_cyclic_self_heating_3d(mesh, _law(0.0), load)
    assert float(np.sum(at_ref.step_dissipation_mj)) == pytest.approx(
        float(np.sum(base.step_dissipation_mj)), rel=2e-3
    )


def test_reversed_waveform_is_a_closed_cycle_with_nonnegative_work(mesh) -> None:  # type: ignore[no-untyped-def]
    r = solve_cyclic_self_heating_3d(
        mesh, _law(), _load(waveform="reversed", peak_strain=0.05, cycles=1)
    )
    assert r.displacement_mm.min() < 0.0 < r.displacement_mm.max()
    assert r.ledger.cycle_closed is True
    assert r.ledger.cycle_work_ok is True
    assert r.ledger.second_law_ok


def test_a_coarse_time_step_is_flagged_by_the_energy_audit(mesh) -> None:  # type: ignore[no-untyped-def]
    coarse = solve_cyclic_self_heating_3d(
        mesh, _law(), _load(steps_per_cycle=6, cycles=1)
    )
    assert coarse.ledger.closure_ok is False
    assert coarse.ledger.passed is False
    assert coarse.ledger.second_law_ok is True
    fine = solve_cyclic_self_heating_3d(
        mesh, _law(), _load(steps_per_cycle=48, cycles=1)
    )
    assert fine.ledger.closure_error < coarse.ledger.closure_error / 3.0


def test_the_other_axes_work_and_a_part_without_flat_ends_is_refused(mesh) -> None:  # type: ignore[no-untyped-def]
    r = solve_cyclic_self_heating_3d(mesh, _law(), _load(axis="z", cycles=1))
    assert r.converged
    assert r.ledger.passed
    no_surface = dataclasses.replace(mesh, surface_triangles=())
    with pytest.raises(ValueError, match="flat end face"):
        solve_cyclic_self_heating_3d(no_surface, _law(), _load(cycles=1))


def test_inputs_are_validated(mesh) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValueError, match="millimetres"):
        solve_cyclic_self_heating_3d(box_part_mesh(unit="cm"), _law(), _load())
    with pytest.raises(ValueError, match="axis"):
        CyclicLoadSpec(axis="w")
    with pytest.raises(ValueError, match="waveform"):
        CyclicLoadSpec(waveform="square")
    with pytest.raises(ValueError, match="peak_strain"):
        CyclicLoadSpec(peak_strain=0.5)
    with pytest.raises(ValueError, match="frequency_hz"):
        CyclicLoadSpec(frequency_hz=0.0)
    with pytest.raises(ValueError, match="steps_per_cycle"):
        CyclicLoadSpec(steps_per_cycle=3)
    with pytest.raises(ValueError, match="heat_fraction"):
        SelfHeatingThermal(heat_fraction=1.5)
    with pytest.raises(ValueError, match="convection"):
        SelfHeatingThermal(convection_w_per_mm2_k=-1.0)
    with pytest.raises(ValueError, match="initial_temperature_k"):
        SelfHeatingThermal(initial_temperature_k=0.0)
    load = CyclicLoadSpec(steps_per_cycle=16, frequency_hz=2.0)
    assert load.dt_s == pytest.approx(1.0 / 32.0)
    assert load.strain_at_step(16) == pytest.approx(0.0, abs=1e-15)
    assert load.strain_at_step(8) == pytest.approx(load.peak_strain)


# ------------------------------------------------- stepper hooks stay off by default


def test_stepper_without_hooks_is_unchanged_and_has_no_ledger(mesh) -> None:  # type: ignore[no-untyped-def]
    model = GeneralizedMaxwellViscoelastic(_law())
    nodes = np.asarray(mesh.nodes)
    xmax = float(nodes[:, 0].max())
    tagged = dataclasses.replace(
        mesh,
        semantic_face_tags={
            "lo": tuple(
                i
                for i, t in enumerate(mesh.surface_triangles)
                if np.all(nodes[list(t), 0] == 0.0)
            ),
            "hi": tuple(
                i
                for i, t in enumerate(mesh.surface_triangles)
                if np.all(nodes[list(t), 0] == xmax)
            ),
        },
    )
    steps = [
        LoadStep3D(
            step_index=k,
            time_s=0.1 * (k + 1),
            dt_s=0.1,
            dirichlet_bcs=(
                DirichletBC3D("fix", ("lo",), ("x", "y", "z"), (0.0, 0.0, 0.0)),
                DirichletBC3D("drive", ("hi",), ("x",), (0.2 * (k + 1),)),
            ),
        )
        for k in range(3)
    ]
    plain = solve_incremental_fem_3d_trajectory(tagged, model, steps)
    assert plain.energy_ledger is None
    assert "energy_audit" not in plain.document()
    audited = solve_incremental_fem_3d_trajectory(
        tagged, model, steps, record_energy=True
    )
    assert audited.energy_ledger is not None
    assert len(audited.energy_ledger.steps) == 3
    doc = audited.document()
    assert doc["energy_audit"]["step_count"] == 3
    # The audit only watches: the mechanics is bit-for-bit the same.
    for a, b in zip(plain.steps, audited.steps, strict=True):
        assert a.state_blake2b == b.state_blake2b
        assert np.array_equal(a.nodal_displacement, b.nodal_displacement)


# ------------------------------------------------------------ harness capability


def _harness(tmp_path: Path, **budget: int) -> FormaMechAgentHarness:
    write_part_study(tmp_path, box_part_mesh(4, 3, 3, 4.0))
    return FormaMechAgentHarness(
        tmp_path, budget=HarnessBudget(max_fem_solves=budget.get("solves", 8))
    )


def test_harness_capability_runs_charges_cycles_and_writes_the_field_file(
    tmp_path: Path,
) -> None:
    h = _harness(tmp_path)
    env = h.invoke(
        "multiphysics.solve_cyclic_self_heating_3d",
        {
            "workspace_dir": "study_3d",
            "peak_strain": 0.1,
            "cycles": 3,
            "steps_per_cycle": 24,
            "activation_temperature_k": 6000.0,
        },
    )
    assert env.ok, env
    assert h.fem_solves_used == 3
    assert env.receipt_sha256 is not None
    assert env.result is not None
    res = env.result
    assert res["converged"] is True
    assert res["warnings"] == []
    assert res["energy_audit"]["passed"] is True
    assert res["heat_balance"]["residual_rel"] < 1e-8
    assert res["result_sha256"] == env.receipt_sha256
    npz = tmp_path / res["fields_npz"]
    assert npz.is_file()
    assert npz.parent.name.endswith("results_3d")
    with np.load(npz) as data:
        assert list(data.files)[0] == "nodal_temperature_rise_k"
        assert data["nodal_displacement"].shape[1] == 3
        assert float(data["nodal_temperature_rise_k"].max()) > 0.0
    assert env.artifact_paths == (res["fields_npz"],)


def test_harness_capability_warns_when_the_time_step_is_too_coarse(
    tmp_path: Path,
) -> None:
    h = _harness(tmp_path)
    env = h.invoke(
        "multiphysics.solve_cyclic_self_heating_3d",
        {"workspace_dir": "study_3d", "cycles": 1, "steps_per_cycle": 6},
    )
    assert env.ok, env
    assert env.result is not None
    warnings = env.result["warnings"]
    assert len(warnings) == 1
    assert "steps_per_cycle" in warnings[0]
    assert env.result["energy_audit"]["closure_ok"] is False


def test_harness_capability_respects_the_budget_and_validates_arguments(
    tmp_path: Path,
) -> None:
    h = _harness(tmp_path, solves=2)
    over = h.invoke(
        "multiphysics.solve_cyclic_self_heating_3d",
        {"workspace_dir": "study_3d", "cycles": 3},
    )
    assert over.ok is False
    assert h.fem_solves_used == 0
    for bad in (
        {"cycles": 13},
        {"steps_per_cycle": 2},
        {"peak_strain": 0.9},
        {"axis": "w"},
        {"stiffness_ratios": [1.0], "relaxation_times_s": [0.5, 1.0]},
    ):
        env = h.invoke(
            "multiphysics.solve_cyclic_self_heating_3d",
            {"workspace_dir": "study_3d", **bad},
        )
        assert env.ok is False, bad
    dry = h.invoke(
        "multiphysics.solve_cyclic_self_heating_3d",
        {"workspace_dir": "study_3d", "cycles": 2},
        dry_run=True,
    )
    assert dry.ok is True
    assert h.fem_solves_used == 0
    desc = h.invoke(
        "discover.describe", {"name": "multiphysics.solve_cyclic_self_heating_3d"}
    )
    assert desc.ok
    assert desc.result is not None
    assert desc.result["cost_class"] == "SOLVER_ORACLE"
