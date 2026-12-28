"""The bushing flagship flow on synthetic component tests from a known model."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest

from piginot.datasets.paderborn_bushings import CharacteristicPoint
from piginot.elastomer.component_model import ComponentModel
from piginot.elastomer.flagship import (
    CANNOT_TEST,
    CLAIM_LEVEL,
    FlagshipOptions,
    interpolate_held_out,
    run_bushing_flagship,
    split_points,
)
from piginot.elastomer.twin import BushingTwin
from piginot.geometry.bushing import BushingGeometry, make_bushing_mesh

AMPS = (0.04, 0.06, 0.08, 0.10, 0.12, 0.14, 0.20, 0.30)
FREQS = (2.0, 5.0, 10.0, 20.0, 40.0, 60.0, 80.0, 100.0)
TRUTH = ComponentModel(
    equilibrium_stiffness_n_per_mm=14000.0,
    maxwell_stiffness_n_per_mm=(2500.0, 1500.0, 1000.0),
    relaxation_times_s=(3.0e-4, 3.0e-3, 3.0e-2),
    slip_stiffness_n_per_mm=(5000.0, 3000.0),
    slip_displacements_mm=(0.03, 0.12),
)


def _points() -> list[CharacteristicPoint]:
    out = []
    for a in AMPS:
        for f in FREQS:
            k = TRUTH.complex_stiffness(a, f)
            out.append(
                CharacteristicPoint(
                    bushing="synthetic",
                    specimen="S1",
                    direction="radial",
                    amplitude_nominal_mm=a,
                    frequency_nominal_hz=f,
                    frequency_hz=f,
                    displacement_amplitude_mm=a,
                    force_amplitude_n=abs(k) * a,
                    dynamic_stiffness_n_per_mm=abs(k),
                    loss_angle_deg=math.degrees(math.atan2(k.imag, k.real)),
                    force_third_harmonic_ratio=0.0,
                )
            )
    return out


def test_split_is_decided_by_position() -> None:
    train, test, info = split_points(_points(), "amplitude-interleaved")
    assert info["held_out_amplitudes_mm"] == [0.08, 0.12, 0.2]
    assert len(test) == 3 * len(FREQS)
    assert len(train) + len(test) == len(AMPS) * len(FREQS)
    _, test_f, info_f = split_points(_points(), "frequency-interleaved")
    assert info_f["held_out_frequencies_hz"] == [5.0, 40.0, 100.0]
    assert len(test_f) == 3 * len(AMPS)


def test_flagship_recovers_held_out_runs_and_states_its_limits() -> None:
    doc = run_bushing_flagship(_points(), options=FlagshipOptions())
    assert doc["claim"]["level"] == CLAIM_LEVEL
    assert doc["claim"]["cannot_test"] == list(CANNOT_TEST)
    held = doc["held_out"]["hybrid"]
    # The truth is in the model family (on other relaxation times and slip displacements than
    # the fitting grid), so the held-out runs come back inside the targets.
    assert held["stiffness_error_max_rel"] < 0.02
    assert held["loss_factor_error_max_rel"] < 0.10
    assert doc["claim"]["meets_targets_everywhere"] is True
    assert doc["conformal"]["available"] is True
    assert doc["geometry"] is None
    assert doc["operating_point"]["in_calibrated_range"] is True
    assert {p["set"] for p in doc["points"]} == {"calibration", "held-out"}


def test_mixed_directions_are_refused() -> None:
    pts = _points()
    other = [replace(p, direction="y") for p in pts[:2]]
    with pytest.raises(ValueError, match="directions"):
        run_bushing_flagship(pts + other)


def test_flagship_on_a_bushing_gives_an_fem_checked_card() -> None:
    mesh = make_bushing_mesh(
        BushingGeometry(), n_radial=2, n_circumferential=16, n_axial=4
    )
    doc = run_bushing_flagship(
        _points(),
        options=FlagshipOptions(),
        mesh=mesh,
        geometry=BushingGeometry().document(),
    )
    geo = doc["geometry"]
    card = geo["material_card"]
    assert card["calibrated_against_fem"] is True
    assert len(card["prony_shear_moduli_mpa"]) == len(card["relaxation_times_s"])
    # The FEM correction step brings the 3D bushing to the card's own fit quality; the card
    # itself cannot be better than a Prony series can represent this much friction damping.
    fem = geo["fem_check"]
    assert (
        fem["max_stiffness_difference_rel"]
        <= card["fit_error_stiffness_max_rel"] + 0.03
    )
    assert (
        fem["max_loss_factor_difference_rel"]
        <= card["fit_error_loss_factor_max_rel"] + 0.03
    )
    assert geo["card_within_targets"] is (geo["card_warning"] is None)
    heat = geo["self_heating"]
    assert heat["peak_temperature_rise_k"] > heat["mean_temperature_rise_k"] > 0.0
    assert geo["fields"]["nodal_temperature_rise_k"].shape == (len(mesh.nodes),)


def test_paderborn_held_out_stiffness_meets_the_target_on_every_specimen() -> None:
    # The headline number of the docs: on held-out amplitudes the twin's dynamic stiffness is
    # within 5 % on every run of every specimen and direction of the published dataset.
    from piginot.datasets import paderborn_bushings as pb

    doc = pb.load_bundled_characteristics()
    worst = 0.0
    for bushing in ("bush1", "bush2", "bush3", "bush4"):
        for specimen in pb.specimens(doc, bushing):
            res = run_bushing_flagship(
                pb.characteristic_points(doc, bushing, [specimen])
            )
            worst = max(worst, res["held_out"]["hybrid"]["stiffness_error_max_rel"])
    assert worst < 0.05


def test_an_operating_point_outside_the_range_is_physics_only_down_to_the_heat() -> (
    None
):
    mesh = make_bushing_mesh(
        BushingGeometry(), n_radial=2, n_circumferential=16, n_axial=4
    )
    doc = run_bushing_flagship(
        _points(),
        options=FlagshipOptions(operating_amplitude_mm=0.5),
        mesh=mesh,
        geometry=BushingGeometry().document(),
    )
    twin = BushingTwin.from_document(doc["twin"])
    assert twin.correction is not None
    k = twin.physics.complex_stiffness(0.5, 20.0)
    op = doc["operating_point"]
    assert op["in_calibrated_range"] is False
    assert op["dynamic_stiffness_n_per_mm"] == pytest.approx(abs(k))
    assert op["loss_factor"] == pytest.approx(k.imag / k.real)
    power_w = math.pi * 0.5**2 * k.imag * 20.0 * 1.0e-3
    assert op["heat_power_w"] == pytest.approx(power_w)
    assert doc["geometry"]["self_heating"]["heat_power_w"] == pytest.approx(power_w)


def test_flagship_compares_the_twin_with_interpolation_on_the_same_runs() -> None:
    doc = run_bushing_flagship(_points())
    held = doc["held_out"]
    base = held["interpolation"]
    assert base["available"] is True
    assert base["n"] == held["hybrid"]["n"] == 3 * len(FREQS)
    assert base["n_unanswered"] == 0
    for method in (base, held["hybrid"], held["physics_only"]):
        assert 0 <= method["n_within_both_targets"] <= method["n"]
    assert (
        f"interpolation between the calibration runs on "
        f"{base['n_within_both_targets']}" in doc["claim"]["statement"]
    )


def test_interpolation_takes_the_two_neighbouring_calibration_runs() -> None:
    train, test, _ = split_points(_points(), "amplitude-interleaved")
    p = next(
        q for q in test if q.amplitude_nominal_mm == 0.08 and q.frequency_hz == 20.0
    )
    lo, hi = (
        next(q for q in train if q.amplitude_nominal_mm == a and q.frequency_hz == 20.0)
        for a in (0.06, 0.10)
    )
    want_k = (lo.dynamic_stiffness_n_per_mm + hi.dynamic_stiffness_n_per_mm) / 2.0
    want_eta = (lo.loss_factor + hi.loss_factor) / 2.0
    got = interpolate_held_out(train, p, "amplitude-interleaved")
    assert got == pytest.approx((want_k, want_eta))
    # A repeated calibration run at one setting is averaged with its twin, not picked at random.
    repeat = replace(lo, dynamic_stiffness_n_per_mm=lo.dynamic_stiffness_n_per_mm + 100)
    again = interpolate_held_out([*train, repeat], p, "amplitude-interleaved")
    assert again == pytest.approx((want_k + 25.0, want_eta))


def test_interpolation_does_not_extrapolate_and_skips_the_specimen_split() -> None:
    train, test, _ = split_points(_points(), "amplitude-interleaved")
    beyond = replace(test[0], displacement_amplitude_mm=0.5)
    assert interpolate_held_out(train, beyond, "amplitude-interleaved") is None
    other_frequency = replace(test[0], frequency_nominal_hz=33.0)
    assert interpolate_held_out(train, other_frequency, "amplitude-interleaved") is None

    two = _points() + [replace(p, specimen="S2") for p in _points()]
    doc = run_bushing_flagship(two, options=FlagshipOptions(split="specimen"))
    assert doc["held_out"]["interpolation"]["available"] is False
    assert "interpolation" not in doc["claim"]["statement"]


def test_error_bounds_score_the_refits_over_the_twins_own_range() -> None:
    # Leaving a frequency out narrows the box of measured amplitudes a refit would see, although
    # the twin in use answers those runs with its correction. Scoring them physics-only would put
    # the loss factor bound of this specimen at 17.9 % instead of 15.5 %.
    from piginot.datasets import paderborn_bushings as pb

    doc = pb.load_bundled_characteristics()
    res = run_bushing_flagship(
        pb.characteristic_points(doc, "bush2", ["DYN1"]),
        options=FlagshipOptions(split="frequency-interleaved"),
    )
    assert res["conformal"]["loss_factor_bound_rel"] == pytest.approx(0.155, abs=0.002)
