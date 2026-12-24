"""Certified check of one 3D part against a stated requirement."""

from __future__ import annotations

import math
import time

import numpy as np
import pytest

from piginot.certify.part_check import (
    PartRequirement,
    classify_verdict,
    face_areas_mm2,
    neo_hookean_material_spec,
    net_force_n,
    part_check_receipt,
    rotate_tractions,
    run_part_check,
    scale_tractions,
    shift_axis_for,
)
from piginot.fem.backend_3d import DirichletBC3D, TractionBC3D
from piginot.geometry.mesh3d import make_brick_tet4_mesh
from piginot.mcp_server import ResourceLimitError

CLAMP = (
    DirichletBC3D(
        name="clamp",
        face_tags=("x_min",),
        components=("x", "y", "z"),
        values_mm=(0.0, 0.0, 0.0),
    ),
)


def _load(tz: float = -5.0) -> tuple[TractionBC3D, ...]:
    return (
        TractionBC3D(name="load", face_tags=("x_max",), traction_mpa=(0.0, 0.0, tz)),
    )


@pytest.fixture(scope="module")
def brick():  # type: ignore[no-untyped-def]
    return make_brick_tet4_mesh(lx=24.0, ly=10.0, lz=8.0, nx=4, ny=2, nz=2)


def _check(brick, allowable: float, **kw):  # type: ignore[no-untyped-def]
    # The finer meshes have their own tests, in test_peak_stress_3d.py.
    kw.setdefault("peak_check", "never")
    return run_part_check(
        brick,
        dirichlet_bcs=CLAMP,
        traction_bcs=_load(),
        youngs_modulus_mpa=70_000.0,
        poisson_ratio=0.30,
        requirement=PartRequirement(
            allowable_von_mises_mpa=allowable,
            safety_factor_target=kw.pop("target", 1.5),
        ),
        **kw,
    )


# ---- requirement and load geometry ------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"allowable_von_mises_mpa": 0.0},
        {"allowable_von_mises_mpa": float("nan")},
        {"allowable_von_mises_mpa": 100.0, "safety_factor_target": -1.0},
        {"allowable_von_mises_mpa": 100.0, "overload_factor": 0.9},
        {"allowable_von_mises_mpa": 100.0, "direction_shift_deg": 60.0},
        {"allowable_von_mises_mpa": 100.0, "held_out_margin": 1.5},
        {"allowable_von_mises_mpa": 100.0, "near_miss_floor": 0.0},
    ],
)
def test_requirement_refuses_nonsense(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        PartRequirement(**kwargs)


def test_material_law_matches_the_oracle_envelope() -> None:
    inside = neo_hookean_material_spec(70_000.0 / 10.0, 0.3)
    metal = neo_hookean_material_spec(210_000.0, 0.3)
    assert inside.model == "compressible_neo_hookean"
    assert metal.model == "yeoh"
    from piginot.mcp.oracle_profile import _neo_hookean_spec

    assert _neo_hookean_spec(210_000.0, 0.3) == metal


def test_scale_and_net_force(brick) -> None:  # type: ignore[no-untyped-def]
    areas = face_areas_mm2(brick)
    assert areas["x_max"] == pytest.approx(80.0)
    force = net_force_n(_load(-5.0), areas)
    assert force == pytest.approx([0.0, 0.0, -400.0])
    scaled = scale_tractions(_load(-5.0), 1.1)
    assert scaled[0].traction_mpa == pytest.approx((0.0, 0.0, -5.5))


def test_rotation_turns_the_load_without_changing_its_size(brick) -> None:  # type: ignore[no-untyped-def]
    areas = face_areas_mm2(brick)
    loads = _load(-5.0)
    axis = shift_axis_for(loads, areas)
    assert np.linalg.norm(axis) == pytest.approx(1.0)
    # The axis is perpendicular to the load, so the shift really changes its direction.
    assert abs(float(axis @ np.array([0.0, 0.0, -1.0]))) < 1.0e-12
    turned = rotate_tractions(loads, axis, 10.0)[0].traction_mpa
    assert np.linalg.norm(turned) == pytest.approx(5.0)
    angle = math.degrees(math.acos(float(np.dot(turned, [0, 0, -5.0]) / 25.0)))
    assert angle == pytest.approx(10.0)
    # Same part, same axis: the shift is deterministic.
    assert np.array_equal(axis, shift_axis_for(loads, areas))
    assert rotate_tractions(loads, axis, 0.0)[0].traction_mpa == pytest.approx(
        (0.0, 0.0, -5.0)
    )


def test_shift_axis_of_a_couple_uses_the_largest_force(brick) -> None:  # type: ignore[no-untyped-def]
    areas = {"a": 10.0, "b": 10.0}
    couple = (
        TractionBC3D(name="a", face_tags=("a",), traction_mpa=(0.0, 0.0, 1.0)),
        TractionBC3D(name="b", face_tags=("b",), traction_mpa=(0.0, 0.0, -1.0)),
    )
    axis = shift_axis_for(couple, areas)
    assert np.linalg.norm(axis) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        shift_axis_for(
            (TractionBC3D(name="a", face_tags=("a",), traction_mpa=(0.0, 0.0, 0.0)),),
            areas,
        )


# ---- the verdict ------------------------------------------------------------

REQ = PartRequirement(allowable_von_mises_mpa=100.0, safety_factor_target=2.0)


def test_verdict_table() -> None:
    held = [("overload", 2.0, True), ("direction_shift", 2.0, True)]
    assert (
        classify_verdict(requirement=REQ, nominal_sf=2.5, held_out=held, refused=False)[
            0
        ]
        == "PASS"
    )
    # Passing the nominal load but not the held-out one is a near miss, never a pass.
    weak = [("overload", 1.8, True), ("direction_shift", 2.5, True)]
    verdict, reasons = classify_verdict(
        requirement=REQ, nominal_sf=2.5, held_out=weak, refused=False
    )
    assert verdict == "NEAR_MISS"
    assert any("overload" in r for r in reasons)
    # 5% under the margin still passes, below it does not.
    edge = [("overload", 1.9, True)]
    assert (
        classify_verdict(requirement=REQ, nominal_sf=2.1, held_out=edge, refused=False)[
            0
        ]
        == "PASS"
    )
    assert (
        classify_verdict(
            requirement=REQ,
            nominal_sf=2.1,
            held_out=[("overload", 1.89, True)],
            refused=False,
        )[0]
        == "NEAR_MISS"
    )
    # A held-out solve that did not converge counts against the part.
    assert (
        classify_verdict(
            requirement=REQ,
            nominal_sf=2.5,
            held_out=[("overload", None, False)],
            refused=False,
        )[0]
        == "NEAR_MISS"
    )
    # Below the target: within 15% is a near miss, further away fails.
    assert (
        classify_verdict(requirement=REQ, nominal_sf=1.8, held_out=[], refused=False)[0]
        == "NEAR_MISS"
    )
    assert (
        classify_verdict(requirement=REQ, nominal_sf=1.6, held_out=[], refused=False)[0]
        == "FAIL"
    )
    assert (
        classify_verdict(requirement=REQ, nominal_sf=None, held_out=[], refused=False)[
            0
        ]
        == "REFUSED"
    )
    assert (
        classify_verdict(requirement=REQ, nominal_sf=9.0, held_out=[], refused=True)[0]
        == "REFUSED"
    )


def test_a_pass_without_held_out_loads_says_so() -> None:
    verdict, reasons = classify_verdict(
        requirement=REQ, nominal_sf=3.0, held_out=[], refused=False
    )
    assert verdict == "PASS"
    assert any("not run" in r for r in reasons)


# ---- the check on a real mesh -----------------------------------------------


def test_pass_runs_three_solves_and_certifies_the_energy(brick) -> None:  # type: ignore[no-untyped-def]
    spent: list[int] = []
    report = _check(brick, 1000.0, charge=spent.append)
    doc = report.document
    assert report.verdict == "PASS"
    assert spent == [3]
    assert report.fem_solves_executed == 3
    assert [s["name"] for s in doc["scenarios"]] == [
        "nominal",
        "overload",
        "direction_shift",
    ]
    assert all(s["converged"] for s in doc["scenarios"])
    nominal, overload, _ = doc["scenarios"]
    # +10% load gives about +10% stress, so the overload safety factor is about 1/1.1 of nominal.
    assert overload["safety_factor"] == pytest.approx(
        nominal["safety_factor"] / 1.1, rel=0.03
    )
    # The stress behind the upper side of the energy interval is built in exact
    # balance with the load, so the interval is a bound and the certificate passes.
    tier = doc["tier1_25"]
    assert tier["passed_tolerance"] is True
    adm = tier["static_admissibility"]
    assert adm["admissible"] is True
    assert adm["relative_neumann_violation"] < 1.0e-10
    assert adm["relative_equilibrium_violation"] < 1.0e-10
    assert tier["dual_stress"]["method"] == "equilibrated"
    assert tier["dual_stress"]["note"] is None
    lo, hi = tier["bound"]["qoi_lower_ball"], tier["bound"]["qoi_upper_ball"]
    # The interval starts near the energy of the field the solver returned.
    assert lo == pytest.approx(nominal["total_strain_energy_mj"], rel=0.01)
    assert lo < hi
    assert not any("estimate, not a bound" in w for w in doc["warnings"])
    assert doc["claim"]["verification_tier"] == "HYPERCIRCLE_CERTIFIED"
    assert doc["claim"]["experimental_validation_tier"] == "UNVALIDATED"
    assert doc["sensitivities"] is None, (
        "a passing part is not given face sensitivities"
    )
    assert doc["hotspot"]["face_tag"] in set(face_areas_mm2(brick))
    assert doc["credibility_passport"]["schema"] == "formamech.credibility-passport-v1"
    assert doc["part"]["net_force_n"] == pytest.approx([0.0, 0.0, -400.0])


def test_a_moving_support_falls_back_to_an_estimate_and_says_why(brick) -> None:  # type: ignore[no-untyped-def]
    pushed = (
        DirichletBC3D(
            name="pushed clamp",
            face_tags=("x_min",),
            components=("x", "y", "z"),
            values_mm=(0.0, 0.0, 1.0e-4),
        ),
    )
    doc = run_part_check(
        brick,
        dirichlet_bcs=pushed,
        traction_bcs=_load(),
        youngs_modulus_mpa=70_000.0,
        poisson_ratio=0.30,
        requirement=PartRequirement(allowable_von_mises_mpa=1000.0),
        held_out=False,
    ).document
    tier = doc["tier1_25"]
    assert tier["passed_tolerance"] is False
    assert tier["dual_stress"]["method"] == "recovered"
    assert "non-zero displacement" in tier["dual_stress"]["note"]
    warning = next(w for w in doc["warnings"] if "estimate, not a bound" in w)
    assert "non-zero displacement" in warning
    assert doc["claim"]["verification_tier"] == "DISCRETE_FEM_VERIFIED"


def test_the_same_check_gives_the_same_receipt(brick) -> None:  # type: ignore[no-untyped-def]
    a = _check(brick, 1000.0)
    # The passport is stamped with the second it was made; the receipt must not depend on it.
    time.sleep(1.1)
    b = _check(brick, 1000.0)
    assert (
        a.document["credibility_passport"]["created_utc"]
        != b.document["credibility_passport"]["created_utc"]
    )
    assert a.receipt_sha256 == b.receipt_sha256
    assert a.document["receipt_sha256"] == a.receipt_sha256
    assert _check(brick, 900.0).receipt_sha256 != a.receipt_sha256


def test_the_receipt_can_be_recomputed_and_catches_an_edit(brick) -> None:  # type: ignore[no-untyped-def]
    doc = dict(_check(brick, 1000.0).document)
    assert part_check_receipt(doc) == doc["receipt_sha256"]
    assert "tier1_25.bound.wall_time_ms" in doc["receipt_excludes"]
    edited = dict(doc)
    edited["verdict"] = "FAIL"
    assert part_check_receipt(edited) != doc["receipt_sha256"]
    # A person changing a safety factor inside a scenario is caught too.
    scenarios = [dict(s) for s in doc["scenarios"]]
    scenarios[0]["safety_factor"] = 99.0
    assert part_check_receipt({**doc, "scenarios": scenarios}) != doc["receipt_sha256"]


def test_fail_ranks_the_faces_to_change(brick) -> None:  # type: ignore[no-untyped-def]
    spent: list[int] = []
    report = _check(brick, 40.0, charge=spent.append, max_sensitivity_faces=3)
    assert report.verdict == "FAIL"
    sens = report.document["sensitivities"]
    assert sens is not None and "face_sensitivities" in sens
    faces = [f["face_tag"] for f in sens["face_sensitivities"]]
    assert len(faces) == 3
    assert not {"x_min", "x_max"} & set(faces), (
        "clamped and loaded faces are never edited"
    )
    assert spent == [3, 3]
    assert report.fem_solves_executed == 6


def test_near_miss_from_a_held_out_load(brick) -> None:  # type: ignore[no-untyped-def]
    nominal = _check(brick, 1000.0, held_out=False).document["scenarios"][0]
    stress = nominal["stress_for_sf_mpa"]
    # Nominal safety factor 2% over the target: the nominal load passes, +10% load does not.
    report = _check(brick, stress * 1.5 * 1.02, sensitivities="never")
    assert report.verdict == "NEAR_MISS"
    assert any("overload" in r for r in report.document["reasons"])


def test_sensitivities_can_be_forced_or_switched_off(brick) -> None:  # type: ignore[no-untyped-def]
    assert (
        _check(brick, 1000.0, sensitivities="always", max_sensitivity_faces=2).document[
            "sensitivities"
        ]
        is not None
    )
    assert _check(brick, 40.0, sensitivities="never").document["sensitivities"] is None


def test_an_exhausted_budget_stops_the_check_or_skips_the_sensitivities(brick) -> None:  # type: ignore[no-untyped-def]
    def refuse_all(n: int) -> None:
        raise ResourceLimitError("no solves left")

    with pytest.raises(ResourceLimitError):
        _check(brick, 1000.0, charge=refuse_all)

    calls: list[int] = []

    def refuse_second(n: int) -> None:
        calls.append(n)
        if len(calls) > 1:
            raise ResourceLimitError("no solves left")

    report = _check(brick, 40.0, charge=refuse_second)
    assert report.verdict == "FAIL"
    assert "solve budget" in report.document["sensitivities"]["skipped"]
    assert report.fem_solves_executed == 3


def test_without_held_out_loads_only_one_solve_runs(brick) -> None:  # type: ignore[no-untyped-def]
    spent: list[int] = []
    report = _check(brick, 1000.0, held_out=False, charge=spent.append)
    assert spent == [1]
    assert len(report.document["scenarios"]) == 1
    assert report.verdict == "PASS"


def test_a_part_without_a_clamp_or_a_load_is_refused(brick) -> None:  # type: ignore[no-untyped-def]
    req = PartRequirement(allowable_von_mises_mpa=100.0)
    with pytest.raises(ValueError, match="clamped"):
        run_part_check(
            brick,
            dirichlet_bcs=(),
            traction_bcs=_load(),
            youngs_modulus_mpa=70_000.0,
            poisson_ratio=0.3,
            requirement=req,
        )
    with pytest.raises(ValueError, match="load"):
        run_part_check(
            brick,
            dirichlet_bcs=CLAMP,
            traction_bcs=(),
            youngs_modulus_mpa=70_000.0,
            poisson_ratio=0.3,
            requirement=req,
        )


def test_tet4_at_high_poisson_ratio_is_refused_before_any_solve(brick) -> None:  # type: ignore[no-untyped-def]
    spent: list[int] = []
    report = run_part_check(
        brick,
        dirichlet_bcs=CLAMP,
        traction_bcs=_load(),
        youngs_modulus_mpa=70_000.0,
        poisson_ratio=0.47,
        requirement=PartRequirement(allowable_von_mises_mpa=1000.0),
        charge=spent.append,
    )
    assert report.verdict == "REFUSED"
    assert spent == []
    assert report.fem_solves_executed == 0
    assert report.document["claim"]["verification_tier"] != "HYPERCIRCLE_CERTIFIED"
    assert "locks" in report.document["reasons"][0]
