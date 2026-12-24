"""Part health: the stress of a part mounted on a robot, its step gate, fatigue and verdict."""

from __future__ import annotations

import math

import numpy as np
import pytest

from piginot.geometry.mesh3d import make_brick_tet4_mesh
from piginot.robotics.humanoid_walk import GaitSpec, Payload, walk_run
from piginot.robotics.newton_scenarios import part_arrays_from_mesh
from piginot.robotics.part_health import (
    PART_HEALTH_SCHEMA,
    VIBRATION_DAMPING,
    FatigueSpec,
    PartHealthModel,
    PartHealthSpec,
    PartMaterial,
    PartStressGate,
    build_part_health_model,
    fatigue_spec_for,
    felt_loads,
    part_health_report,
)
from piginot.robotics.rigid_body import KinematicTree
from piginot.robotics.robot_import import load_builtin_robot
from piginot.robotics.robot_runs import PART_LINK_NAME, mount_part
from piginot.robotics.tree_state import TreeStateEvaluator

G = 9.80665
AL = PartMaterial("Aluminium 6061-T6", 68_900.0, 0.33, 2700.0)
MESH = make_brick_tet4_mesh(80.0, 10.0, 6.0, nx=16, ny=2, nz=2)


def _spec(allowable: float = 276.0, **kw: object) -> PartHealthSpec:
    return PartHealthSpec(
        allowable_von_mises_mpa=allowable,
        safety_factor=1.5,
        fatigue=FatigueSpec.uniform_material_law(310.0, "aluminium"),
        **kw,  # type: ignore[arg-type]
    )


def _model(spec: PartHealthSpec | None = None, **kw: object) -> PartHealthModel:
    args: dict[str, object] = dict(
        material=AL,
        spec=spec or _spec(),
        mount_faces=("x_min",),
        tool_faces=("x_max",),
        payload_kg=0.5,
    )
    args.update(kw)
    return build_part_health_model(MESH, **args)  # type: ignore[arg-type]


@pytest.fixture(scope="module")
def bracket() -> PartHealthModel:
    return _model()


def _bounce(
    g_amp: float = 0.3, hz: float = 2.0, seconds: float = 2.0, dt: float = 0.002
) -> tuple[np.ndarray, np.ndarray]:
    """Standing still with gravity, then a vertical bounce of ``g_amp`` g at ``hz``."""
    t = np.arange(0.0, seconds, dt)
    c = np.zeros((t.size, 12))
    c[:, 2] = G * (1.0 + g_amp * np.sin(2.0 * math.pi * hz * t))
    return c, t


def test_a_bracket_that_bounces_gently_passes_with_its_evidence(
    bracket: PartHealthModel,
) -> None:
    c, t = _bounce()
    doc = part_health_report(bracket, c, t, dt_s=0.002, steps_completed=4)
    assert doc["schema"] == PART_HEALTH_SCHEMA
    assert doc["verdict"] == "PASS", doc["reasons"]
    assert doc["part"]["analysis_cell_type"] == "tet10"
    assert doc["part"]["interface_band_mm"] == pytest.approx(6.0)
    # A 0.5 kg mass 74 mm out from the band's edge on a 10 x 6 mm section: bending stress.
    peak = doc["peak"]["von_mises_mpa"]
    assert peak == pytest.approx(6.0 * 0.5 * 1.3 * G * 74.0 / (10.0 * 6.0**2), rel=0.1)
    assert doc["evidence"]["stress_jump_rel"] < 0.15
    assert abs(doc["evidence"]["softer_mount_changes"]) < 0.02
    fat = doc["fatigue"]
    assert fat["service_steps"] == 1.0e7 and fat["damage"] < 0.5
    assert fat["material"]["source"].startswith("estimate: uniform material law")
    assert "no energy bound is claimed" in doc["evidence"]["certificate"]
    assert doc["claim_level"] == "discrete FEM verification"
    assert (
        len(doc["peak"]["series_time_s"])
        == len(doc["peak"]["series_von_mises_mpa"])
        <= 600
    )
    assert len(doc["receipt_sha256"]) == 64


def test_too_much_stress_or_damage_fails(bracket: PartHealthModel) -> None:
    c, t = _bounce(g_amp=3.0)
    weak = PartHealthModel(**{**_fields(bracket), "spec": _spec(allowable=12.0)})
    doc = part_health_report(weak, c, t, dt_s=0.002, steps_completed=4)
    assert doc["verdict"] == "FAIL"
    assert "above the limit" in doc["reasons"][0]
    tired = PartHealthModel(
        **{**_fields(bracket), "spec": _spec(service_steps=1.0e15, max_damage=0.01)}
    )
    doc = part_health_report(tired, c, t, dt_s=0.002, steps_completed=1)
    assert doc["verdict"] == "FAIL"
    assert any("fatigue damage" in r for r in doc["reasons"])


def _fields(model: PartHealthModel) -> dict[str, object]:
    return {name: getattr(model, name) for name in model.__dataclass_fields__}


def test_the_verdict_is_refused_without_evidence(bracket: PartHealthModel) -> None:
    # A load that varies near the part's own frequency: the stress hangs on both of them.
    f1 = bracket.basis.first_frequency_hz
    assert f1 is not None
    c, t = _bounce(hz=f1 / 1.3, seconds=1.0, dt=0.0005)
    doc = part_health_report(bracket, c, t, dt_s=0.0005, steps_completed=4)
    assert doc["verdict"] == "REFUSED"
    assert any("the part rings at" in r for r in doc["reasons"])
    # No completed step: the damage cannot be scaled to a service life.
    c, t = _bounce()
    doc = part_health_report(bracket, c, t, dt_s=0.002, steps_completed=0)
    assert doc["verdict"] == "REFUSED"
    assert any("completed no step" in r for r in doc["reasons"])
    # Right next to the rigid clamp's corner the stress is a singularity, not a value.
    at_clamp = _model(interface_band_mm=0.0)
    doc = part_health_report(at_clamp, c, t, dt_s=0.002, steps_completed=4)
    assert doc["verdict"] == "REFUSED"
    assert any("not resolved" in r for r in doc["reasons"])


def test_the_parts_own_vibration_is_that_of_a_damped_oscillator() -> None:
    dt, f1 = 0.002, 40.0
    loads = np.zeros((1000, 12))
    loads[:, 2] = G
    loads[500:, 0] = 1.0  # a jump from one step to the next
    rung, step_of = felt_loads(loads, dt, np.full(12, f1))
    assert len(rung) == len(step_of) == 1 + 2 * 999 and step_of[-1] == 999
    # What does not change does not ring; a jump overshoots by exp(-pi zeta / sqrt(1 - zeta^2)).
    np.testing.assert_allclose(rung[:, 2], G, rtol=1e-9)
    over = math.exp(-math.pi * VIBRATION_DAMPING / math.sqrt(1 - VIBRATION_DAMPING**2))
    assert rung[:, 0].max() == pytest.approx(1.0 + over, rel=0.02)
    # A slow sine passes, amplified by 1 / (1 - r^2) once the start has died out.
    t = dt * np.arange(3000)
    loads = np.zeros((3000, 12))
    loads[:, 0] = np.sin(2.0 * math.pi * 10.0 * t)
    late = felt_loads(loads, dt, np.full(12, f1))[0][:, 0]
    late = late[late.size // 2 :]
    assert late.max() == pytest.approx(1.0 / (1.0 - (10.0 / f1) ** 2), rel=0.01)


def test_a_jolt_loads_the_part_the_same_at_any_time_step(
    bracket: PartHealthModel,
) -> None:
    """A foot that lands stops the link within a step: 0.1 m/s here, whatever the step is."""
    peaks = []
    for dt in (0.002, 0.001, 0.0005, 0.00025):
        c = np.zeros((int(0.5 / dt), 12))
        c[:, 2] = G
        c[len(c) // 2, 2] += 0.1 / dt
        doc = part_health_report(
            bracket, c, dt * np.arange(len(c)), dt_s=dt, steps_completed=1
        )
        assert doc["verdict"] == "PASS", doc["reasons"]
        assert doc["peak"]["time_s"] == pytest.approx(0.25, abs=0.01)
        peaks.append(doc["peak"]["von_mises_mpa"])
    # An oscillator that loses the speed v swings through v omega.
    omega = 2.0 * math.pi * float(bracket.basis.load_frequencies_hz[2])
    at_rest = peaks[0] / (1.0 + 0.1 * omega / G)
    np.testing.assert_allclose(peaks, peaks[-1], rtol=0.06)
    assert at_rest == pytest.approx(6.0 * 0.5 * G * 74.0 / (10.0 * 6.0**2), rel=0.12)


def test_the_part_rings_after_each_load_at_the_frequency_of_its_shape(
    bracket: PartHealthModel,
) -> None:
    """A cantilever with a mass on its end: 3 E I / L^3 over the mass and a quarter of its own."""
    basis = bracket.basis
    own = 80.0 * 10.0 * 6.0 * 2.7e-9
    for load, width, depth in ((2, 10.0, 6.0), (1, 6.0, 10.0)):
        stiffness = 3.0 * 68_900.0 * width * depth**3 / 12.0 / 80.0**3
        by_hand = math.sqrt(stiffness / (0.5e-3 + 0.24 * own)) / (2.0 * math.pi)
        assert basis.load_frequencies_hz[load] == pytest.approx(by_hand, rel=0.03)
    assert basis.first_frequency_hz is not None
    # Rayleigh's quotient is never below the first frequency.
    assert basis.load_frequencies_hz.min() >= basis.first_frequency_hz * (1.0 - 1e-9)
    assert basis.load_frequencies_hz[2] < 1.01 * basis.first_frequency_hz


def test_the_gate_and_the_report_see_the_same_peak(bracket: PartHealthModel) -> None:
    model = load_builtin_robot("demo_arm_6dof")
    nodes, tets, _ = part_arrays_from_mesh(MESH)
    mounted, _ = mount_part(model, nodes_mm=nodes, tets=tets, density_kg_m3=2700.0)
    tree = KinematicTree(mounted)
    gate = PartStressGate(model=bracket, tree=tree, link=PART_LINK_NAME)
    evaluate = TreeStateEvaluator(tree, ())
    rng = np.random.default_rng(3)
    q = rng.uniform(-0.5, 0.5, tree.n)
    for k in range(50):
        gate.observe(0.002 * k, evaluate(q, 0.0 * q), rng.uniform(-3.0, 3.0, tree.n))
    doc = part_health_report(
        bracket, gate.coefficients(), gate.times_s, dt_s=0.002, steps_completed=1
    )
    assert doc["peak"]["utilisation"] == pytest.approx(gate.peak_utilisation, abs=1e-6)
    assert doc["peak"]["time_s"] == pytest.approx(gate.peak_time_s, abs=1e-4)


def test_vibration_that_may_take_the_part_over_its_limit_is_not_passed(
    bracket: PartHealthModel,
) -> None:
    f1 = bracket.basis.first_frequency_hz
    assert f1 is not None
    c, t = _bounce(hz=f1 / 4.0, seconds=1.0, dt=0.0005)
    calm = part_health_report(bracket, c, t, dt_s=0.0005, steps_completed=4)
    assert calm["verdict"] == "PASS", calm["reasons"]
    evidence = calm["evidence"]
    assert 0.0 < evidence["softer_mount_changes"] < 0.05
    softer = evidence["on_a_softer_mount_mpa"]
    peak = calm["peak"]["von_mises_mpa"]
    assert softer == pytest.approx(
        (1.0 + evidence["softer_mount_changes"]) * peak, rel=1e-5
    )
    near = PartHealthModel(
        **{**_fields(bracket), "spec": _spec(allowable=1.5 * 0.5 * (softer + peak))}
    )
    doc = part_health_report(near, c, t, dt_s=0.0005, steps_completed=4)
    assert doc["peak"]["utilisation"] < 1.0
    assert doc["verdict"] == "REFUSED" and "over the limit" in doc["reasons"][0]


def test_an_arms_move_counts_there_and_back(bracket: PartHealthModel) -> None:
    """The way back is the way there in reverse, so a one-way ramp makes one full cycle."""
    t = np.linspace(0.0, 1.0, 501)
    c = np.zeros((t.size, 12))
    c[:, 2] = G * (1.0 + t)
    doc = part_health_report(
        bracket, c, t, dt_s=0.002, steps_completed=1, counted="cycle"
    )
    fatigue = doc["fatigue"]
    assert fatigue["cycles_in_run"] == 1
    # The most tensile plane goes from its stress at 1 g to that at 2 g and back.
    assert fatigue["largest_range_mpa"] == pytest.approx(
        0.5 * doc["peak"]["von_mises_mpa"], rel=0.25
    )
    assert fatigue["damage"] == pytest.approx(1.0e7 * fatigue["damage_per_cycle"])
    away = part_health_report(
        bracket, c, t, dt_s=0.002, steps_completed=0, counted="cycle"
    )
    assert away["verdict"] == "REFUSED"
    assert any("did not get to its target" in r for r in away["reasons"])


def test_the_gate_trips_once_the_part_goes_over_its_limit() -> None:
    model = _model(
        spec=_spec(allowable=9.0)
    )  # limit 6 MPa; holding the mass still is about 5.4
    biped = load_builtin_robot("demo_biped_12dof")
    nodes, tets, _ = part_arrays_from_mesh(MESH)
    mounted, _ = mount_part(
        biped,
        nodes_mm=nodes,
        tets=tets,
        density_kg_m3=2700.0,
        parent_link="left_shin_link",
    )
    tree = KinematicTree(mounted)  # pelvis pinned, as imported
    gate = PartStressGate(model=model, tree=tree, link=PART_LINK_NAME)
    zero = np.zeros(tree.n)
    pose = TreeStateEvaluator(tree)(zero, zero)
    still = gate.observe(0.0, pose, zero)
    assert 0.5 < still < 1.0
    assert gate.refusal() is None
    jolt = np.zeros(tree.n)
    jolt[tree.joint_names.index("left_knee_joint")] = 400.0  # rad/s^2 at the knee
    # The part does not follow at once: it swings into the load over a few steps.
    felt = [gate.observe(0.002 * k, pose, jolt) for k in range(1, 6)]
    assert felt[0] < 1.0 < felt[-1]
    reason = gate.refusal()
    assert reason is not None and "of its stress limit at 0.01 s" in reason
    assert gate.last_refusal is not None and gate.last_refusal["utilisation"] > 1.0
    assert gate.refusal() is None  # each decision starts a new window
    assert gate.coefficients().shape == (6, 12)
    assert gate.peak_utilisation > 1.0


def test_fatigue_data_comes_from_the_brief_preset_or_must_be_given() -> None:
    spec = fatigue_spec_for("Aluminium 6061-T6")
    assert spec.ultimate_tensile_mpa == 310.0
    assert spec.fatigue_strength_coeff_mpa == pytest.approx(1.67 * 310.0)
    assert spec.fatigue_strength_exp == -0.095
    steel = fatigue_spec_for("Structural steel S355")
    assert steel.fatigue_strength_coeff_mpa == pytest.approx(1.5 * 470.0)
    given = fatigue_spec_for(
        "custom",
        {
            "ultimate_tensile_mpa": 600.0,
            "fatigue_strength_coeff_mpa": 900.0,
            "fatigue_strength_exp": -0.1,
        },
    )
    assert given.source == "given"
    est = fatigue_spec_for(
        "custom",
        {
            "ultimate_tensile_mpa": 500.0,
            "alloy_family": "steel",
            "endurance_limit_mpa": 200.0,
        },
    )
    assert est.endurance_limit_mpa == 200.0 and "endurance limit given" in est.source
    with pytest.raises(ValueError, match="no fatigue data"):
        fatigue_spec_for("custom")
    with pytest.raises(ValueError, match="needs"):
        fatigue_spec_for("custom", {"fatigue_strength_exp": -0.1})
    with pytest.raises(ValueError, match="safety factor"):
        _spec(allowable=100.0).__class__(100.0, 0.5, spec)


@pytest.fixture(scope="module")
def walked_with_a_weak_part() -> dict[str, object]:
    biped = load_builtin_robot("demo_biped_12dof")
    nodes, tets, _ = part_arrays_from_mesh(MESH)
    mounted, _ = mount_part(
        biped, nodes_mm=nodes, tets=tets, density_kg_m3=2700.0, parent_link="pelvis"
    )
    model = _model(spec=_spec(allowable=10.0))
    return walk_run(
        mounted,
        gait=GaitSpec(steps=2),
        part_health=model,
        payload=Payload(PART_LINK_NAME, 0.5, (0.08, 0.005, 0.003)),
    )


def test_the_walk_stops_and_stands_when_its_part_is_overstressed(
    walked_with_a_weak_part: dict[str, object],
) -> None:
    doc = walked_with_a_weak_part
    run = doc["walk"]
    assert isinstance(run, dict)
    assert run["stopped"] is not None and run["fell"] is None
    assert "mounted part reached" in run["stopped"]["reason"]
    part = doc["part_health"]
    assert isinstance(part, dict)
    assert part["verdict"] == "FAIL"
    assert part["gate"]["stopped_the_walk"] is True
    assert part["gate"]["stopped_at"]["utilisation"] > 1.0
    assert part["part"]["carried_mass_kg"] == pytest.approx(0.5)
    assert part["loads"]["peak_specific_force_g"] > 0.9


def test_a_walk_refuses_a_part_check_that_does_not_match_the_robot() -> None:
    biped = load_builtin_robot("demo_biped_12dof")
    with pytest.raises(ValueError, match="mount the meshed part"):
        walk_run(biped, gait=GaitSpec(steps=2), part_health=_model())
    nodes, tets, _ = part_arrays_from_mesh(MESH)
    mounted, _ = mount_part(
        biped, nodes_mm=nodes, tets=tets, density_kg_m3=2700.0, parent_link="pelvis"
    )
    with pytest.raises(ValueError, match="same payload"):
        walk_run(mounted, gait=GaitSpec(steps=2), part_health=_model())
