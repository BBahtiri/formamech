"""Requirement contracts as a pure function of the contract, the brief and the part-check receipt."""

from __future__ import annotations

import copy
from typing import Any

import pytest

from piginot.certify.load_cycles import LoadCycles
from piginot.certify.part_check import part_check_receipt
from piginot.certify.part_histories import history_receipt
from piginot.certify.requirement_contract import (
    CONTRACT_CLOSURE_SCHEMA,
    QOIS,
    ContractError,
    ContractNotSatisfiedError,
    Evidence,
    Requirement,
    RequirementContract,
    closure_document,
    evaluate_contract,
    load_case_digest,
    verify_closure_document,
)

BRIEF: dict[str, Any] = {
    "schema": "formamech.design-brief-3d-v1",
    "geometry_id": "geo-1",
    "faces": [
        {
            "face_tag": "face-0001",
            "role": "clamped",
            "force_n": None,
            "pressure_mpa": None,
        },
        {
            "face_tag": "face-0002",
            "role": "loaded",
            "force_n": [0.0, 0.0, -500.0],
            "pressure_mpa": None,
        },
    ],
    "material": {"name": "S355", "youngs_modulus_mpa": 210000.0, "poisson_ratio": 0.3},
    "safety_factor_target": 2.0,
    "brief_sha256": "b" * 64,
}


def _scenario(
    name: str, sf: float, disp: float, energy: float, lf: float = 1.0
) -> dict[str, Any]:
    return {
        "name": name,
        "load_factor": lf,
        "shift_deg": 10.0 if name == "direction_shift" else 0.0,
        "converged": True,
        "safety_factor": sf,
        "peak_von_mises_mpa": 355.0 / sf,
        "max_displacement_mm": disp,
        "total_strain_energy_mj": energy,
    }


HOLDS: dict[str, Any] = {"status": "HOLDS", "may_still_rise_by": 0.01}


def _report(
    *,
    held_out: bool = True,
    bound: tuple[float, float] | None = (5.0, 6.0),
    energy: float = 5.0,
    regime: str = "EXACT_LINEAR_ELLIPTIC",
    cell_type: str = "tet4",
    admissible: bool = True,
    static: dict[str, Any] | None = None,
    peak: dict[str, Any] | None = HOLDS,
    corners: tuple[dict[str, Any], ...] = (),
) -> dict[str, Any]:
    scen = [_scenario("nominal", 3.0, 0.02, energy)]
    if held_out:
        scen += [
            _scenario("overload", 2.7, 0.022, energy * 1.21, lf=1.1),
            _scenario("direction_shift", 3.1, 0.019, energy * 0.98),
        ]
    doc: dict[str, Any] = {
        "schema": "formamech.part-check-3d-v1",
        "verdict": "PASS",
        "reasons": [],
        "part": {
            "mesh_id": "geo-1",
            "mass_g": 10.0,
            "net_force_n": [0.0, 0.0, -500.0],
            "cell_type": cell_type,
        },
        "requirement": {"allowable_von_mises_mpa": 355.0, "corner_radius_mm": 0.05},
        "scenarios": scen,
        **({} if peak is None else {"peak_stress": peak}),
        "sharp_corners": list(corners),
        "tier1_25": None
        if bound is None
        else {
            "passed_tolerance": True,
            **({} if static is None else {"static_admissibility": static}),
            "bound": {
                "bound_regime": regime,
                "admissibility_passed": admissible,
                "qoi_lower_ball": bound[0],
                "qoi_upper_ball": bound[1],
            },
        },
        "claim": {"verification_tier": "HYPERCIRCLE_CERTIFIED"},
        "provenance": {"brief_sha256": BRIEF["brief_sha256"], "geometry_id": "geo-1"},
        "passport_sha256": "",
        "receipt_excludes": [],
    }
    doc["receipt_sha256"] = part_check_receipt(doc)
    return doc


def _contract(*reqs: Requirement) -> RequirementContract:
    return RequirementContract(
        requirements=reqs, load_case_sha256=load_case_digest(BRIEF)
    )


def _row(ev: dict[str, Any], rid: str) -> dict[str, Any]:
    return next(r for r in ev["requirements"] if r["id"] == rid)


# ---- writing a contract --------------------------------------------------------


def test_contract_round_trips_and_detects_hand_edits() -> None:
    c = _contract(Requirement("mass", "mass_g", max=150.0))
    doc = c.signed_document()
    assert RequirementContract.from_document(doc).contract_sha256 == c.contract_sha256
    edited = copy.deepcopy(doc)
    edited["requirements"][0]["max"] = 1.0e9
    with pytest.raises(ContractError, match="edited outside FormaMech"):
        RequirementContract.from_document(edited)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"id": "x", "qoi": "mass_g"}, "min, a max or both"),
        ({"id": "x", "qoi": "mass_g", "min": 5.0, "max": 1.0}, "below max"),
        ({"id": "x", "qoi": "peak_strain"}, "unknown quantity"),
        (
            {
                "id": "x",
                "qoi": "mass_g",
                "max": 1.0,
                "evidence": Evidence.CERTIFIED_BOUND,
            },
            "cannot be proven",
        ),
        ({"id": "Bad Id", "qoi": "mass_g", "max": 1.0}, "lowercase"),
        ({"id": "x", "qoi": "mass_g", "max": float("nan")}, "finite"),
    ],
)
def test_requirement_rejects_what_cannot_be_checked(
    kwargs: dict[str, Any], match: str
) -> None:
    with pytest.raises(ContractError, match=match):
        Requirement(**kwargs)


def test_a_contract_cannot_ask_for_experimental_validation() -> None:
    with pytest.raises(ContractError, match="numerical evidence only"):
        Requirement.from_document(
            {"qoi": "mass_g", "max": 1.0, "evidence": "EXPERIMENTAL_VALIDATED"}
        )
    with pytest.raises(ContractError, match="numerical evidence only"):
        Requirement.from_document(
            {"qoi": "mass_g", "max": 1.0, "claim_level": "HOLDOUT_VERIFIED"}
        )


def test_a_replacement_records_what_it_supersedes_and_why() -> None:
    req = Requirement("mass", "mass_g", max=150.0)
    with pytest.raises(ContractError, match="supersedes"):
        RequirementContract((req,), load_case_digest(BRIEF), revision=2)
    ok = RequirementContract(
        (req,),
        load_case_digest(BRIEF),
        revision=2,
        supersedes="a" * 64,
        change_reason="customer",
    )
    assert ok.document()["supersedes"] == "a" * 64


def test_load_case_digest_ignores_face_tags_but_not_loads_or_material() -> None:
    renamed = copy.deepcopy(BRIEF)
    renamed["faces"][0]["face_tag"] = "face-0042"
    renamed["geometry_id"] = "geo-2"
    assert load_case_digest(renamed) == load_case_digest(BRIEF)
    lighter = copy.deepcopy(BRIEF)
    lighter["faces"][1]["force_n"] = [0.0, 0.0, -250.0]
    assert load_case_digest(lighter) != load_case_digest(BRIEF)
    softer = copy.deepcopy(BRIEF)
    softer["material"]["youngs_modulus_mpa"] = 70000.0
    assert load_case_digest(softer) != load_case_digest(BRIEF)


def test_every_quantity_names_its_unit_and_evidence() -> None:
    for spec in QOIS.values():
        assert spec.label and spec.definition
        assert Evidence.FEM in spec.evidence


# ---- judging it ----------------------------------------------------------------


def test_fem_window_met_and_violated() -> None:
    c = _contract(
        Requirement("disp", "max_displacement_mm", max=0.05),
        Requirement("mass", "mass_g", max=5.0),
    )
    ev = evaluate_contract(c, brief_doc=BRIEF, report=_report())
    assert _row(ev, "disp")["status"] == "MET"
    mass = _row(ev, "mass")
    assert mass["status"] == "VIOLATED"
    assert mass["next_capabilities"][0] == "design.lighten_part_3d"
    assert "design.lighten_part_3d takes material out" in mass["next_step"]
    assert ev["status"] == "VIOLATED"


def _safety_factor(
    least: float, report: dict[str, Any], evidence: Evidence = Evidence.FEM
) -> dict[str, Any]:
    c = _contract(Requirement("sf", "safety_factor", min=least, evidence=evidence))
    return _row(evaluate_contract(c, brief_doc=BRIEF, report=report), "sf")


def test_a_peak_stress_proves_a_window_only_when_it_holds() -> None:
    # The safety factor of the report is 3.
    assert _safety_factor(2.9, _report())["status"] == "MET"
    # The peak may rise by another percent, which takes it to 2.97.
    close = _safety_factor(2.98, _report())
    assert close["status"] == "UNPROVEN"
    assert "may still rise by 1%" in close["reason"]
    changing = {"status": "STILL_CHANGES", "may_still_rise_by": 0.2}
    assert _safety_factor(2.0, _report(peak=changing))["status"] == "MET"
    assert _safety_factor(2.9, _report(peak=changing))["status"] == "UNPROVEN"
    never = {"status": "NOT_CHECKED", "stopped": "the call asked for that"}
    for peak in (never, None):  # None: a report from before the peak was followed
        row = _safety_factor(2.0, _report(peak=peak))
        assert row["status"] == "UNPROVEN"
        assert row["next_capabilities"] == ["certify.check_part_3d"]
    # What is violated on one mesh is no better on a finer one.
    assert _safety_factor(3.1, _report(peak=never))["status"] == "VIOLATED"
    # A stress window is held to the same.
    c = _contract(Requirement("stress", "peak_von_mises_mpa", max=119.0))
    ev = evaluate_contract(c, brief_doc=BRIEF, report=_report())
    assert _row(ev, "stress")["status"] == "UNPROVEN"
    # Other quantities do not rest on the peak stress.
    c = _contract(Requirement("disp", "max_displacement_mm", max=0.05))
    ev = evaluate_contract(c, brief_doc=BRIEF, report=_report(peak=never))
    assert _row(ev, "disp")["status"] == "MET"


def test_a_sharp_corner_is_judged_by_the_radius_it_needs_for_the_window() -> None:
    corner = {
        "faces": ["face-0008", "face-0009"],
        "angle_deg": 270.0,
        "element_size_mm": 0.5,
        "stress_mpa": {"nominal": 50.0, "overload": 70.0},
        "radius_mm": 0.04,
    }
    report = _report(corners=(corner,))
    assert _safety_factor(1.5, report)["status"] == "MET"
    # A window that asks for more than the brief needs a larger radius.
    row = _safety_factor(2.9, report)
    assert row["status"] == "UNPROVEN"
    assert "face-0008 and face-0009" in row["reason"]
    assert "0.05 mm is assumed" in row["reason"]
    assert "corner_radius_mm" in row["next_step"]
    # Under the held-out loads the stress in the corner is higher.
    assert _safety_factor(2.0, report)["status"] == "MET"
    held_out = _safety_factor(2.0, report, Evidence.FEM_HELD_OUT)
    assert held_out["status"] == "UNPROVEN"


CYCLES = LoadCycles.of({"planned_cycles": 1.0e5}, "Structural steel S355")


def _worn(sf: float, **study: Any) -> dict[str, Any]:
    """A check of a load that comes again. The safety factor is against 355 MPa here."""
    doc = _report(held_out=False, peak=HOLDS | study)
    doc["requirement"] |= {
        "limit_mpa": min(355.0, CYCLES.bearable_mpa),
        "load_cycles": CYCLES.document(),
    }
    peak = 355.0 / sf
    count = CYCLES.until_a_crack(peak)
    doc["scenarios"][0] |= {
        "safety_factor": sf,
        "stress_for_sf_mpa": peak,
        "cycles_until_crack": count if count < float("inf") else None,
        "never_cracks": count == float("inf"),
    }
    doc["receipt_sha256"] = part_check_receipt(doc)
    return doc


def _life_row(report: dict[str, Any], least: float) -> dict[str, Any]:
    c = _contract(Requirement("life", "cycles_until_crack", min=least))
    return _row(evaluate_contract(c, brief_doc=BRIEF, report=report), "life")


def test_a_life_window_reads_the_load_cycles_of_the_check() -> None:
    lasts = CYCLES.until_a_crack(355.0 / 1.4)
    met = _life_row(_worn(1.4), 0.5 * lasts)
    assert met["status"] == "MET" and met["value"] == pytest.approx(lasts)
    assert "load cycles lies inside at least" in met["reason"]
    broken = _life_row(_worn(1.4), 2.0 * lasts)
    assert broken["status"] == "VIOLATED"
    assert broken["next_capabilities"][0] == "design.reshape_part_3d"
    # 5 % more stress is about half the life.
    close = _life_row(_worn(1.4, may_still_rise_by=0.05), 0.9 * lasts)
    assert close["status"] == "UNPROVEN"
    assert "may still rise by 5%" in close["reason"]
    assert _life_row(_worn(1.4, may_still_rise_by=0.05), 0.3 * lasts)["status"] == "MET"


def test_the_life_of_a_rubbed_hole_follows_the_growth_of_its_crack() -> None:
    report = _worn(1.4, may_still_rise_by=0.05)
    report["scenarios"][0] |= {
        "cycles_until_crack": 6_000.0,
        "pin_hole": {"sets_the_count": True},
    }
    report["receipt_sha256"] = part_check_receipt(report)
    # 5 % more stress leaves 1/1.05**3 of a crack's life, not half as by the S-N curve.
    assert _life_row(report, 0.8 * 6_000.0)["status"] == "MET"
    assert _life_row(report, 0.9 * 6_000.0)["status"] == "UNPROVEN"


def test_a_life_window_needs_a_brief_that_says_how_often() -> None:
    row = _life_row(_report(held_out=False), 1.0e5)
    assert row["status"] == "MISSING"
    assert row["next_capabilities"][0] == "cad.set_design_brief_3d"


def test_a_part_that_never_cracks_meets_every_life_window() -> None:
    report = _worn(1.4, may_still_rise_by=0.0)
    report["scenarios"][0] |= {"cycles_until_crack": None, "never_cracks": True}
    report["receipt_sha256"] = part_check_receipt(report)
    row = _life_row(report, 1.0e12)
    assert (row["status"], row["value"]) == ("MET", None)
    assert row["reason"].startswith("any number of load cycles")


def test_a_life_window_judges_a_sharp_corner_by_the_stress_it_allows() -> None:
    corner = {
        "faces": ["face-0003", "face-0004"],
        "angle_deg": 270.0,
        "element_size_mm": 1.0,
        "stress_mpa": {"nominal": 300.0},
    }
    report = _worn(3.0)
    report["sharp_corners"] = [corner]
    report["receipt_sha256"] = part_check_receipt(report)
    row = _life_row(report, 1.0e5)
    assert row["status"] == "UNPROVEN" and "drawn without a radius" in row["reason"]


def _solved(findings: dict[str, Any], **settings: Any) -> dict[str, Any]:
    doc = {
        "design_brief_sha256": BRIEF["brief_sha256"],
        "findings": findings,
        "settings": settings,
    }
    return doc | {"receipt_sha256": history_receipt(doc)}


def test_a_solved_life_and_breaking_load_close_a_contract_on_their_own() -> None:
    c = _contract(
        Requirement("life", "cycles_to_break", min=1.0e6),
        Requirement("most", "breaking_load_factor", min=3.0),
    )
    results = {
        "fatigue_life": _solved({"never_breaks": True}),
        "breaking_load": _solved(
            {"highest_load_factor": 3.5, "highest_load_known": False}
        ),
    }
    # No part check is needed for these two.
    ev = evaluate_contract(c, brief_doc=BRIEF, report=None, results=results)
    assert ev["status"] == "SATISFIED"
    assert _row(ev, "life")["value"] is None
    assert _row(ev, "most")["reason"].startswith("at least 3.5 times the load")
    assert "S-N curve" in ev["claim"]["scope"]
    record = closure_document(c, ev)
    assert record["result_receipts"] == {
        name: doc["receipt_sha256"] for name, doc in results.items()
    }
    assert verify_closure_document(record)[0]


def test_a_solve_that_ended_early_leaves_a_window_open() -> None:
    def most(limits: dict[str, float], known: bool) -> dict[str, Any]:
        c = _contract(Requirement("most", "breaking_load_factor", **limits))
        found = {"highest_load_factor": 2.0, "highest_load_known": known}
        return _row(
            evaluate_contract(
                c,
                brief_doc=BRIEF,
                report=None,
                results={"breaking_load": _solved(found)},
            ),
            "most",
        )

    assert most({"min": 3.0}, True)["status"] == "VIOLATED"
    early = most({"min": 3.0}, False)
    assert early["status"] == "UNPROVEN"
    assert early["next_capabilities"] == ["multiphysics.solve_phase_field_fracture_3d"]
    assert most({"max": 1.5}, False)["status"] == "VIOLATED"
    assert most({"max": 2.5}, False)["status"] == "UNPROVEN"


def test_a_missing_solve_names_the_capability_that_makes_it() -> None:
    c = _contract(Requirement("life", "cycles_to_break", min=1.0e6))
    row = _row(evaluate_contract(c, brief_doc=BRIEF, report=None), "life")
    assert row["status"] == "MISSING"
    assert row["next_capabilities"] == ["multiphysics.solve_fatigue_life_3d"]


def test_how_often_the_load_comes_is_part_of_the_load_case() -> None:
    often = BRIEF | {"load_cycles": CYCLES.document()}
    assert load_case_digest(often) != load_case_digest(BRIEF)


def test_held_out_window_fails_on_the_held_out_scenario() -> None:
    c = _contract(
        Requirement("sf", "safety_factor", min=2.8, evidence=Evidence.FEM_HELD_OUT)
    )
    row = _row(evaluate_contract(c, brief_doc=BRIEF, report=_report()), "sf")
    assert row["status"] == "VIOLATED"
    assert "load turned up" in row["reason"]
    assert [s["name"] for s in row["scenarios"]] == [
        "nominal",
        "overload",
        "direction_shift",
    ]


def test_held_out_window_is_missing_without_held_out_solves() -> None:
    c = _contract(
        Requirement("sf", "safety_factor", min=2.0, evidence=Evidence.FEM_HELD_OUT)
    )
    row = _row(
        evaluate_contract(c, brief_doc=BRIEF, report=_report(held_out=False)), "sf"
    )
    assert row["status"] == "MISSING"
    assert "held_out true" in row["next_step"]


def test_stiffness_is_load_squared_over_twice_the_energy() -> None:
    c = _contract(Requirement("k", "stiffness_n_per_mm", min=1.0))
    row = _row(evaluate_contract(c, brief_doc=BRIEF, report=_report(energy=5.0)), "k")
    assert row["value"] == pytest.approx(500.0**2 / (2 * 5.0))


def test_certified_interval_inside_straddling_and_outside() -> None:
    # Energy in [5, 6] mJ under 500 N -> stiffness in [20833, 25000] N/mm.
    def status(lo: float | None, hi: float | None) -> dict[str, Any]:
        c = _contract(
            Requirement(
                "k",
                "stiffness_n_per_mm",
                min=lo,
                max=hi,
                evidence=Evidence.CERTIFIED_BOUND,
            )
        )
        return _row(evaluate_contract(c, brief_doc=BRIEF, report=_report()), "k")

    inside = status(20000.0, 26000.0)
    assert inside["status"] == "MET"
    assert inside["interval"] == pytest.approx([20833.33, 25000.0], rel=1e-4)
    straddle = status(22000.0, None)
    assert straddle["status"] == "UNPROVEN"
    assert "straddles the limit" in straddle["reason"]
    assert "cad.import_3d" in straddle["next_capabilities"]
    assert status(None, 20000.0)["status"] == "VIOLATED"


def test_certified_interval_that_does_not_contain_the_solve_is_not_evidence() -> None:
    c = _contract(
        Requirement(
            "k", "stiffness_n_per_mm", min=1.0, evidence=Evidence.CERTIFIED_BOUND
        )
    )
    rep = _report(bound=(6.5, 9.0), energy=5.0, cell_type="tet10")
    row = _row(evaluate_contract(c, brief_doc=BRIEF, report=rep), "k")
    assert row["status"] == "UNPROVEN"
    assert "does not contain the solve's own strain energy 5 mJ" in row["reason"]
    assert "FEM evidence" in row["next_step"]
    assert row["next_capabilities"] == ["cad.set_requirement_contract_3d"]


def test_unbalanced_recovered_stress_is_an_estimate_not_a_bound() -> None:
    c = _contract(
        Requirement(
            "k", "stiffness_n_per_mm", min=1.0, evidence=Evidence.CERTIFIED_BOUND
        )
    )
    rep = _report(
        admissible=False,
        static={
            "admissible": False,
            "relative_neumann_violation": 0.412,
            "relative_equilibrium_violation": 0.0031,
        },
    )
    row = _row(evaluate_contract(c, brief_doc=BRIEF, report=rep), "k")
    assert row["status"] == "UNPROVEN"
    assert row["interval"] is None
    assert "not in equilibrium with the loads" in row["reason"]
    assert "traction mismatch on free and loaded faces 41.2%" in row["reason"]
    assert "interior equilibrium residual 0.31%" in row["reason"]
    assert "a finer mesh does not change this" in row["reason"]
    assert row["next_capabilities"] == ["cad.set_requirement_contract_3d"]

    # When the report says why no balanced stress was built, the reason carries it.
    rep["tier1_25"]["dual_stress"] = {
        "method": "recovered",
        "note": "the TET10 mesh has curved cells",
    }
    rep["receipt_sha256"] = part_check_receipt(rep)
    row = _row(evaluate_contract(c, brief_doc=BRIEF, report=rep), "k")
    assert (
        "a balanced stress was not built: the TET10 mesh has curved cells"
        in (row["reason"])
    )

    # Reports without the static audit still refuse on the audit flag alone.
    old = _report(admissible=False)
    row = _row(evaluate_contract(c, brief_doc=BRIEF, report=old), "k")
    assert row["status"] == "UNPROVEN"
    assert "estimate, not a bound" in row["reason"]
    assert "FEM evidence" in row["next_step"]


def test_an_estimate_is_not_a_certified_bound() -> None:
    c = _contract(
        Requirement(
            "k", "stiffness_n_per_mm", min=1.0, evidence=Evidence.CERTIFIED_BOUND
        )
    )
    rep = _report(regime="TANGENT_LINEARIZED_ESTIMATE")
    assert (
        _row(evaluate_contract(c, brief_doc=BRIEF, report=rep), "k")["status"]
        == "UNPROVEN"
    )


def test_cancelling_loads_have_no_stiffness() -> None:
    rep = _report()
    rep["part"]["net_force_n"] = [0.0, 0.0, 0.0]
    rep["receipt_sha256"] = part_check_receipt(rep)
    c = _contract(Requirement("k", "stiffness_n_per_mm", min=1.0))
    row = _row(evaluate_contract(c, brief_doc=BRIEF, report=rep), "k")
    assert row["status"] == "UNPROVEN"
    assert "cancel" in row["reason"]


def test_an_edited_report_proves_nothing() -> None:
    rep = _report()
    rep["scenarios"][0]["max_displacement_mm"] = 1.0e-9
    c = _contract(Requirement("disp", "max_displacement_mm", max=0.05))
    row = _row(evaluate_contract(c, brief_doc=BRIEF, report=rep), "disp")
    assert row["status"] == "MISSING"
    assert "receipt" in row["reason"]


def test_a_stale_or_refused_check_proves_nothing() -> None:
    c = _contract(Requirement("disp", "max_displacement_mm", max=0.05))
    other_brief = {**BRIEF, "brief_sha256": "d" * 64}
    assert (
        "brief changed"
        in _row(evaluate_contract(c, brief_doc=other_brief, report=_report()), "disp")[
            "reason"
        ]
    )
    other_mesh = {**BRIEF, "geometry_id": "geo-2"}
    assert (
        "mesh changed"
        in _row(evaluate_contract(c, brief_doc=other_mesh, report=_report()), "disp")[
            "reason"
        ]
    )
    refused = _report()
    refused["verdict"] = "REFUSED"
    refused["reasons"] = ["a clamped face moved"]
    refused["receipt_sha256"] = part_check_receipt(refused)
    assert (
        "refused"
        in _row(evaluate_contract(c, brief_doc=BRIEF, report=refused), "disp")["reason"]
    )
    assert (
        _row(evaluate_contract(c, brief_doc=BRIEF, report=None), "disp")["status"]
        == "MISSING"
    )


def test_a_changed_load_case_blocks_closure_even_when_every_window_is_met() -> None:
    c = _contract(Requirement("disp", "max_displacement_mm", max=0.05))
    lighter = copy.deepcopy(BRIEF)
    lighter["faces"][1]["force_n"] = [0.0, 0.0, -1.0]
    ev = evaluate_contract(c, brief_doc=lighter, report=_report())
    assert ev["counts"]["MET"] == 1
    assert ev["status"] == "OPEN"
    assert "load case" in ev["blocking_reason"]
    with pytest.raises(ContractNotSatisfiedError) as info:
        closure_document(c, ev)
    assert "cad.set_requirement_contract_3d" in info.value.next_actions


def test_evaluation_is_deterministic() -> None:
    c = _contract(Requirement("disp", "max_displacement_mm", max=0.05))
    a = evaluate_contract(c, brief_doc=BRIEF, report=_report())
    b = evaluate_contract(c, brief_doc=BRIEF, report=_report())
    assert a == b


# ---- closing it ----------------------------------------------------------------


def test_closure_refuses_with_the_missing_evidence_and_signs_when_satisfied() -> None:
    c = _contract(
        Requirement(
            "disp", "max_displacement_mm", max=0.05, evidence=Evidence.FEM_HELD_OUT
        ),
        Requirement(
            "k", "stiffness_n_per_mm", min=22000.0, evidence=Evidence.CERTIFIED_BOUND
        ),
    )
    ev = evaluate_contract(c, brief_doc=BRIEF, report=_report())
    with pytest.raises(ContractNotSatisfiedError) as info:
        closure_document(c, ev)
    assert "k UNPROVEN" in str(info.value)
    assert "A finer mesh narrows the interval" in info.value.recovery_hint

    c2 = _contract(
        Requirement(
            "disp", "max_displacement_mm", max=0.05, evidence=Evidence.FEM_HELD_OUT
        ),
        Requirement(
            "k", "stiffness_n_per_mm", min=20000.0, evidence=Evidence.CERTIFIED_BOUND
        ),
    )
    ev2 = evaluate_contract(c2, brief_doc=BRIEF, report=_report())
    doc = closure_document(c2, ev2)
    assert doc["schema"] == CONTRACT_CLOSURE_SCHEMA
    assert doc["claim"]["experimental_validation_tier"] == "UNVALIDATED"
    assert verify_closure_document(doc) == (True, ())
    tampered = copy.deepcopy(doc)
    tampered["requirements"][0]["value"] = 0.0
    ok, errors = verify_closure_document(tampered)
    assert not ok and "closure_sha256" in errors[0]


def test_closure_refuses_an_evaluation_of_another_contract() -> None:
    c = _contract(Requirement("disp", "max_displacement_mm", max=0.05))
    other = _contract(Requirement("disp", "max_displacement_mm", max=0.04))
    ev = evaluate_contract(other, brief_doc=BRIEF, report=_report())
    with pytest.raises(ContractNotSatisfiedError):
        closure_document(c, ev)
