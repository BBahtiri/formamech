"""Energy-balance audit of stateful laws and the temperature-dependent Maxwell law."""

from __future__ import annotations

import hashlib
import math
from typing import Any

import pytest
import torch

from piginot.contracts import MaterialSpec, Quantity, Unit
from piginot.contracts.canonical import canonical_json_bytes
from piginot.stateful import (
    EnergyAuditConfig,
    EnergyLedger,
    EnergyLedgerBuilder,
    GeneralizedMaxwellConfig,
    GeneralizedMaxwellViscoelastic,
    MaxwellBranch,
    StatelessHyperelasticModel,
    audit_material_path,
)

F64 = torch.float64


def _config(**extra: Any) -> GeneralizedMaxwellConfig:
    return GeneralizedMaxwellConfig(
        equilibrium_modulus_mpa=3.0,
        poisson_ratio=0.4,
        branches=(
            MaxwellBranch(stiffness_ratio=1.0, relaxation_time=0.5),
            MaxwellBranch(stiffness_ratio=0.5, relaxation_time=5.0),
        ),
        **extra,
    )


def _pulsating_path(
    steps_per_cycle: int, cycles: int, amplitude: float = 0.05
) -> torch.Tensor:
    """Uniaxial-style stretch 0 -> amplitude -> 0, ``cycles`` times, as ``F_1 ... F_T``."""
    n = steps_per_cycle * cycles
    f = torch.eye(3, dtype=F64).repeat(n, 1, 1)
    for k in range(n):
        phase = (k + 1) % steps_per_cycle / steps_per_cycle
        f[k, 0, 0] = 1.0 + amplitude * 0.5 * (1.0 - math.cos(2.0 * math.pi * phase))
    return f


def _closure_error(steps_per_cycle: int, cfg: GeneralizedMaxwellConfig) -> EnergyLedger:
    period = 2.0
    return audit_material_path(
        GeneralizedMaxwellViscoelastic(cfg),
        _pulsating_path(steps_per_cycle, 3),
        period / steps_per_cycle,
        steps_per_cycle=steps_per_cycle,
    )


# ---------------------------------------------------------------- temperature dependence


def test_default_configuration_is_unchanged_by_the_new_fields() -> None:
    cfg = _config()
    assert cfg.temperature_dependent is False
    doc = cfg.document()
    assert "activation_temperature_k" not in doc
    assert "reference_temperature_k" not in doc
    legacy = {
        "model_id": doc["model_id"],
        "equilibrium_modulus_mpa": 3.0,
        "poisson_ratio": 0.4,
        "branches": [b.document() for b in cfg.branches],
    }
    assert doc == legacy
    assert cfg.config_hash == hashlib.sha256(canonical_json_bytes(legacy)).hexdigest()
    # An explicit zero activation is the same configuration.
    assert _config(activation_temperature_k=0.0).config_hash == cfg.config_hash
    # A temperature-dependent law is a different configuration and says so.
    hot = _config(activation_temperature_k=6000.0)
    assert hot.document()["activation_temperature_k"] == 6000.0
    assert hot.config_hash != cfg.config_hash


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"activation_temperature_k": -1.0}, "activation_temperature_k"),
        ({"activation_temperature_k": float("nan")}, "activation_temperature_k"),
        ({"reference_temperature_k": 0.0}, "reference_temperature_k"),
        ({"reference_temperature_k": float("inf")}, "reference_temperature_k"),
    ],
)
def test_temperature_parameters_are_validated(
    kwargs: dict[str, float], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _config(**kwargs)


def _one_step(
    law: GeneralizedMaxwellViscoelastic, temperature: float | None, dt: float = 0.1
) -> Any:
    f_new = torch.eye(3, dtype=F64)
    f_new[0, 0] = 1.08
    f_new[0, 1] = 0.02
    eye = torch.eye(3, dtype=F64)
    temp = None if temperature is None else torch.tensor(temperature, dtype=F64)
    return law.update(eye, f_new, law.initial_state(()), dt, temperature=temp)


def test_arrhenius_shift_speeds_up_relaxation_when_hot() -> None:
    law = GeneralizedMaxwellViscoelastic(_config(activation_temperature_k=6000.0))
    cold = _one_step(law, 273.15)
    ref = _one_step(law, 293.15)
    hot = _one_step(law, 353.15)
    # Shorter relaxation time: the branch has relaxed more, so the step dissipates more
    # and the stress and the stored energy are lower.
    assert float(hot.dissipation) > float(ref.dissipation) > float(cold.dissipation)
    assert float(hot.free_energy) < float(ref.free_energy) < float(cold.free_energy)
    # The reference temperature reproduces the temperature-independent law.
    plain = GeneralizedMaxwellViscoelastic(_config())
    base = _one_step(plain, None)
    assert torch.allclose(ref.stress, base.stress, rtol=1e-12, atol=1e-14)
    assert float(ref.dissipation) == pytest.approx(float(base.dissipation), rel=1e-12)
    # A law without activation ignores the temperature it is given.
    same = _one_step(plain, 400.0)
    assert torch.equal(same.stress, base.stress)


def test_temperature_must_be_positive_and_finite() -> None:
    law = GeneralizedMaxwellViscoelastic(_config(activation_temperature_k=6000.0))
    for bad in (0.0, -5.0, float("nan")):
        with pytest.raises(ValueError, match="temperature"):
            _one_step(law, bad)


def test_algorithmic_tangent_with_temperature_matches_finite_differences() -> None:
    law = GeneralizedMaxwellViscoelastic(_config(activation_temperature_k=6000.0))
    theta = torch.tensor(340.0, dtype=F64)
    eye = torch.eye(3, dtype=F64)
    f_new = eye.clone()
    f_new[0, 0] = 1.1
    f_new[1, 2] = 0.03
    state = law.initial_state(())
    base = law.update(eye, f_new, state, 0.2, temperature=theta)
    eps = 1e-6
    fd = torch.zeros_like(base.algorithmic_tangent)
    for i in range(3):
        for j in range(3):
            d = torch.zeros_like(f_new)
            d[i, j] = eps
            plus = law.update(eye, f_new + d, state, 0.2, temperature=theta).stress
            minus = law.update(eye, f_new - d, state, 0.2, temperature=theta).stress
            fd[..., i, j] = (plus - minus) / (2.0 * eps)
    rel = float(
        torch.linalg.vector_norm(fd - base.algorithmic_tangent)
        / torch.linalg.vector_norm(base.algorithmic_tangent)
    )
    assert rel < 1e-6


def test_dissipation_by_level_sums_to_the_reported_dissipation() -> None:
    law = GeneralizedMaxwellViscoelastic(_config(activation_temperature_k=6000.0))
    upd = _one_step(law, 320.0)
    levels = upd.dissipation_by_level
    assert levels is not None
    assert levels.shape[-1] == 2
    assert bool((levels >= 0.0).all())
    assert float(levels.sum()) == pytest.approx(float(upd.dissipation), rel=1e-12)
    # The fast branch relaxes more in this step, so it dissipates more.
    assert float(levels[0]) > float(levels[1])
    # A law that reports no split leaves the field empty.
    mat = MaterialSpec(
        name="nh",
        model="compressible_neo_hookean",
        properties={
            "elastic_modulus": Quantity(3.0, Unit.MPA).to_canonical(),
            "poisson_ratio": Quantity(0.4, Unit.ONE).to_canonical(),
        },
    )
    stateless = StatelessHyperelasticModel(mat)
    out = stateless.update(
        torch.eye(3, dtype=F64),
        torch.eye(3, dtype=F64),
        stateless.initial_state(()),
        0.1,
    )
    assert out.dissipation_by_level is None


# ------------------------------------------------------------------- energy audit


def test_closure_error_is_first_order_in_the_time_step() -> None:
    cfg = _config(activation_temperature_k=0.0)
    errors = [_closure_error(n, cfg).closure_error for n in (20, 40, 80)]
    assert errors[0] > errors[1] > errors[2]
    for coarse, fine in zip(errors, errors[1:], strict=False):
        assert coarse / fine == pytest.approx(2.0, rel=0.15)


def test_default_tolerance_flags_a_step_that_is_too_coarse() -> None:
    cfg = _config()
    coarse = _closure_error(10, cfg)  # dt / tau_min = 0.4
    fine = _closure_error(40, cfg)
    assert coarse.closure_ok is False
    assert coarse.passed is False
    assert coarse.second_law_ok is True
    assert fine.closure_ok is True
    assert fine.passed is True
    assert coarse.closure_error > EnergyAuditConfig().closure_tolerance
    loose = audit_material_path(
        GeneralizedMaxwellViscoelastic(cfg),
        _pulsating_path(10, 3),
        0.2,
        config=EnergyAuditConfig(closure_tolerance=0.5),
    )
    assert loose.closure_ok is True


def test_closed_cycle_work_is_nonnegative_and_equals_stored_plus_dissipated() -> None:
    ledger = _closure_error(40, _config(activation_temperature_k=6000.0))
    assert ledger.cycle_closed is True
    assert ledger.cycle_work_ok is True
    assert ledger.cycle_work is not None
    assert ledger.cycle_work > 0.0
    # From the virgin state: W_cyc = Psi_N + sum D, up to the scheme's closure error.
    expected = ledger.final_free_energy + ledger.total_dissipation
    assert ledger.cycle_work == pytest.approx(expected, rel=0.1)
    assert ledger.max_negative_dissipation == 0.0


def test_an_open_path_has_no_cycle_verdict() -> None:
    f = _pulsating_path(20, 1)[:-5]  # stops before the strain returns
    ledger = audit_material_path(
        GeneralizedMaxwellViscoelastic(_config()), f, 0.1, steps_per_cycle=20
    )
    assert ledger.cycle_closed is False
    assert ledger.cycle_work is None
    assert ledger.cycle_work_ok is None


def test_level_dissipation_and_cycle_summaries_are_consistent() -> None:
    ledger = _closure_error(40, _config(activation_temperature_k=6000.0))
    totals = ledger.level_dissipation_totals
    assert totals is not None
    assert len(totals) == 2
    assert sum(totals) == pytest.approx(ledger.total_dissipation, rel=1e-12)
    cycles = ledger.cycle_summaries()
    assert [c.cycle_index for c in cycles] == [0, 1, 2]
    assert all(c.step_count == 40 for c in cycles)
    assert sum(c.external_work for c in cycles) == pytest.approx(ledger.total_work)
    assert sum(c.dissipation for c in cycles) == pytest.approx(ledger.total_dissipation)
    assert sum(c.stored_energy_change for c in cycles) == pytest.approx(
        ledger.stored_energy_change
    )
    assert sum(c.closure_residual for c in cycles) == pytest.approx(
        ledger.closure_residual
    )
    # Per-level split of a cycle adds up to that cycle's dissipation.
    for c in cycles:
        assert c.level_dissipation is not None
        assert sum(c.level_dissipation) == pytest.approx(c.dissipation, rel=1e-12)
    # The loop settles: the third cycle dissipates about as much as the second.
    assert cycles[2].dissipation == pytest.approx(cycles[1].dissipation, rel=0.25)
    assert cycles[0].dissipation > cycles[2].dissipation


def test_end_point_and_trapezoid_work_are_both_recorded() -> None:
    ledger = _closure_error(40, _config())
    for rec in ledger.steps:
        assert rec.external_work_end_point is not None
        assert rec.residual_end_point is not None
        assert rec.level_dissipation is not None
        assert rec.residual == pytest.approx(
            rec.external_work
            - (rec.free_energy - _previous_energy(ledger, rec.step_index))
            - rec.dissipation
        )
    # The two rules differ by 0.5 * sum(dP : dF), which is first order in the step, so
    # the gap halves with dt and the two are not interchangeable for a sign test.
    gaps = []
    for n in (40, 80):
        led = _closure_error(n, _config())
        end = sum(r.external_work_end_point or 0.0 for r in led.steps)
        gaps.append(abs(end - led.total_work))
    assert gaps[0] > 0.0
    assert gaps[0] / gaps[1] == pytest.approx(2.0, rel=0.2)


def _previous_energy(ledger: EnergyLedger, index: int) -> float:
    return (
        ledger.initial_free_energy
        if index == 0
        else ledger.steps[index - 1].free_energy
    )


def test_heating_changes_the_dissipated_energy_of_a_cycle() -> None:
    plain = _closure_error(40, _config())
    shifted = audit_material_path(
        GeneralizedMaxwellViscoelastic(_config(activation_temperature_k=6000.0)),
        _pulsating_path(40, 3),
        2.0 / 40,
        temperature=torch.tensor(330.0, dtype=F64),
        steps_per_cycle=40,
    )
    assert shifted.total_dissipation != pytest.approx(plain.total_dissipation, rel=1e-3)
    # A temperature history the right length is accepted, a wrong one is refused.
    ramp = torch.linspace(293.15, 313.15, 120, dtype=F64)
    audit_material_path(
        GeneralizedMaxwellViscoelastic(_config(activation_temperature_k=6000.0)),
        _pulsating_path(40, 3),
        2.0 / 40,
        temperature=ramp,
    )
    with pytest.raises(ValueError, match="temperature"):
        audit_material_path(
            GeneralizedMaxwellViscoelastic(_config()),
            _pulsating_path(40, 3),
            0.05,
            temperature=ramp[:5],
        )


def test_an_elastic_law_dissipates_nothing_and_closes_on_stored_energy() -> None:
    mat = MaterialSpec(
        name="nh",
        model="compressible_neo_hookean",
        properties={
            "elastic_modulus": Quantity(3.0, Unit.MPA).to_canonical(),
            "poisson_ratio": Quantity(0.4, Unit.ONE).to_canonical(),
        },
    )
    ledger = audit_material_path(
        StatelessHyperelasticModel(mat), _pulsating_path(80, 1), 0.01
    )
    assert ledger.total_dissipation == 0.0
    assert ledger.level_dissipation_totals is None
    assert ledger.closure_ok is True  # trapezoid rule integrates the elastic work
    assert ledger.cycle_closed is True
    assert abs(ledger.total_work) < 1e-6 * max(ledger.work_scale, 1e-300) + 1e-9


def test_the_ledger_document_is_deterministic_and_carries_its_scope() -> None:
    a = _closure_error(20, _config()).document()
    b = _closure_error(20, _config()).document()
    assert a == b
    assert a["schema"] == "formamech.energy-audit-v1"
    assert len(a["ledger_sha256"]) == 64
    assert "not experimental validation" in a["scope"]
    assert a["steps_per_cycle"] == 20
    assert len(a["cycles"]) == 3
    assert a["level_dissipation_totals"]


@pytest.mark.parametrize(
    ("f_path", "dt", "message"),
    [
        (torch.eye(3, dtype=F64), 0.1, "f_path"),
        (torch.eye(3, dtype=F64).repeat(2, 1, 1), 0.0, "dt"),
        (torch.eye(3, dtype=F64).repeat(2, 1, 1), [0.1], "dt"),
        (torch.eye(3, dtype=F64).repeat(2, 1, 1), float("nan"), "dt"),
    ],
)
def test_bad_audit_inputs_are_refused(
    f_path: torch.Tensor, dt: Any, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        audit_material_path(GeneralizedMaxwellViscoelastic(_config()), f_path, dt)


def test_audit_config_validation_and_builder_contract() -> None:
    for kwargs in (
        {"closure_tolerance": -0.1},
        {"dissipation_tolerance": -1.0},
        {"cycle_tolerance": float("nan")},
    ):
        with pytest.raises(ValueError):
            EnergyAuditConfig(**kwargs)
    builder = EnergyLedgerBuilder(initial_free_energy=0.0)
    builder.add_step(
        step_index=0, time_s=1.0, external_work=2.0, free_energy=1.5, dissipation=0.5
    )
    ledger = builder.build(cycle_closed=False)
    assert ledger.closure_residual == pytest.approx(0.0)
    assert ledger.cycle_summaries() == ()
    assert ledger.passed is True
    empty = EnergyLedgerBuilder(initial_free_energy=0.0).build(cycle_closed=False)
    assert empty.closure_ok is False
    # A step that reports negative dissipation fails the second law.
    bad = EnergyLedgerBuilder(initial_free_energy=0.0)
    bad.add_step(
        step_index=0, time_s=1.0, external_work=0.0, free_energy=0.0, dissipation=-0.1
    )
    assert bad.build(cycle_closed=False).second_law_ok is False
