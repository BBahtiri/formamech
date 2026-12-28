"""Which evidence answers which credibility factor, and what must never count as a test."""

from __future__ import annotations

import copy
from typing import Any

import pytest

from piginot.certify.credibility_table import (
    ANSWERS,
    CHECK,
    FACTORS,
    LIFE,
    Known,
    Status,
    build_credibility_table,
    combined,
    table_errors,
)
from piginot.certify.passport import (
    ContextOfUseSpec,
    CredibilityPassport,
    render_passport_html,
    render_passport_markdown,
    verify_credibility_passport_document,
    with_credibility_table,
)
from piginot.certify.receipt import VerificationTier
from piginot.validation.contracts import ExperimentalValidationTier

ABOUT_TESTS = {f.id for f in FACTORS[7:]}


def _check(**changes: Any) -> dict[str, Any]:
    """The parts of a saved part check that the table reads."""
    return {
        "verdict": "PASS",
        "requirement": {
            "safety_factor_target": 1.5,
            "overload_factor": 1.1,
            "direction_shift_deg": 10.0,
            "corner_radius_mm": 0.2,
        },
        "part": {"net_force_n": [0.0, 0.0, -500.0]},
        "tier0": {"converged": {"ok": True}, "mesh_health": {"passed": True}},
        "tier1_25": {"passed_tolerance": True, "bound": {"relative_half_width": 0.02}},
        "scenarios": [
            {"name": "nominal", "converged": True, "safety_factor": 2.0},
            {"name": "overload", "converged": True, "safety_factor": 1.8},
        ],
        "peak_stress": {
            "status": "HOLDS",
            "on_meshes": [{"stress_mpa": 100.0}, {"stress_mpa": 102.0}],
            "change": 0.02,
            "holds_within": 0.03,
            "set_aside": [],
        },
        "sharp_corners": [],
        **changes,
    }


def _known(**about: Any) -> Known:
    return Known(
        **{"check": _check(), "version": "1.0", "ledger_intact": True, **about}
    )


BANDS = {
    "coverage": 0.9,
    "confidence": 0.95,
    "test_loads": 29,
    "quantities": {"peak_von_mises_mpa": 0.01, "max_displacement_mm": 0.02},
    "family": {"load_from": 0.2, "load_to": 1.5, "turn_deg": 15.0},
}


def _twin(**changes: Any) -> dict[str, Any]:
    load = {"face_tag": "x_max", "force_n": [0.0, 0.0, -250.0]}
    return {
        "intact": True,
        "response_scale": 1.02,
        "model_error_fraction_without_scale": 0.04,
        "tests": 1,
        "readings": 12,
        "known_load_cases": [{"simulated": False, "loads": [load]}],
        **changes,
    }


def _checks(status: str, checked: int = 10, outside: int = 0) -> dict[str, Any]:
    return {
        "status": status,
        "checked": {"range": checked, "asked": 0},
        "outside": {"range": outside, "asked": 0},
    }


def _row(table: dict[str, Any], factor: str) -> dict[str, Any]:
    return next(f for f in table["factors"] if f["id"] == factor)


def _status(table: dict[str, Any], factor: str, claim: str = CHECK) -> str:
    return str(_row(table, factor)["status"][claim])


def _said(table: dict[str, Any], factor: str) -> str:
    return " ".join(e["text"] for e in _row(table, factor)["evidence"])


def test_every_factor_of_the_standard_is_there_and_a_gap_is_named() -> None:
    table = build_credibility_table(_known())
    assert table["standard"] == "ASME V&V 40-2018"
    assert len({f["id"] for f in table["factors"]}) == 13
    assert len(ABOUT_TESTS) == 6
    # Nothing was tested, however well the part was computed.
    for factor in ABOUT_TESTS:
        assert _status(table, factor) == "NONE"
        assert _row(table, factor)["next"]["text"]
    assert _status(table, "discretization_error") == "SHOWN"
    assert _row(table, "discretization_error")["next"] is None
    assert _status(table, "numerical_solver_error") == "SHOWN"
    assert _status(table, "model_inputs") == "PARTLY"
    assert "No test of a real part" in table["reading"]
    assert "no statement of conformity" in table["scope"]
    assert table_errors(table, tested=False) == ()


def test_evidence_against_a_statement_outweighs_the_rest() -> None:
    def of(*said: Status) -> Status:
        return combined([{"claims": ["a"], "status": s.value} for s in said], "a")

    assert of() is of(Status.NONE) is Status.NONE
    assert of(Status.SHOWN, Status.NONE) is Status.SHOWN
    assert of(Status.SHOWN, Status.PARTLY) is Status.PARTLY
    assert of(Status.SHOWN, Status.AGAINST, Status.PARTLY) is Status.AGAINST
    assert combined([{"claims": ["b"], "status": "SHOWN"}], "a") is Status.NONE


@pytest.mark.parametrize(
    ("study", "status", "words"),
    [
        ({"status": "NOT_CHECKED", "on_meshes": [{"stress_mpa": 1.0}]}, "NONE", "one"),
        ({"status": "STILL_CHANGES", "change": 0.2}, "AGAINST", "still changing"),
    ],
)
def test_the_mesh_answers_only_when_the_peak_was_followed(
    study: dict[str, Any], status: str, words: str
) -> None:
    peak = {**_check()["peak_stress"], **study}
    table = build_credibility_table(_known(check=_check(peak_stress=peak)))
    assert _status(table, "discretization_error") == status
    assert words in _said(table, "discretization_error")


def test_a_corner_that_the_check_could_not_judge_speaks_against_the_mesh() -> None:
    corner = {"faces": ["a", "b"], "radius_mm": 0.8}
    table = build_credibility_table(_known(check=_check(sharp_corners=[corner])))
    assert _status(table, "discretization_error") == "AGAINST"
    assert "radius" in _row(table, "discretization_error")["next"]["text"]
    small = {**corner, "radius_mm": 0.1}  # The real part has 0.2 mm there.
    table = build_credibility_table(_known(check=_check(sharp_corners=[small])))
    assert _status(table, "discretization_error") == "SHOWN"


def test_an_energy_interval_that_is_too_wide_checks_nothing() -> None:
    wide = {"passed_tolerance": True, "bound": {"relative_half_width": 1.8}}
    table = build_credibility_table(_known(check=_check(tier1_25=wide)))
    assert _status(table, "numerical_code_verification") == "NONE"
    assert "180 %" in _said(table, "numerical_code_verification")


def test_a_failed_solve_and_a_failed_check_of_the_inputs_are_not_hidden() -> None:
    check = _check(tier0={"mesh_health": {"passed": False}})
    check["scenarios"][1]["converged"] = False
    table = build_credibility_table(_known(check=check, ledger_intact=False))
    assert _status(table, "numerical_solver_error") == "AGAINST"
    assert "overload" in _said(table, "numerical_solver_error")
    assert _status(table, "use_error") == "AGAINST"
    assert _status(table, "software_quality_assurance") == "AGAINST"
    named = "software quality assurance, numerical solver error, use error"
    assert named in table["reading"]


@pytest.mark.parametrize(
    ("checks", "status"),
    [
        (None, "PARTLY"),
        (_checks("NOT_CHECKED", 0), "PARTLY"),
        (_checks("NOTHING_AGAINST"), "SHOWN"),
        (_checks("CONFIRMED", 60, 1), "SHOWN"),
        (_checks("BROKEN", 20, 11), "AGAINST"),
    ],
)
def test_quick_answers_are_a_statement_of_their_own(
    checks: dict[str, Any] | None, status: str
) -> None:
    table = build_credibility_table(_known(bands=BANDS, band_checks=checks))
    assert [c["id"] for c in table["claims"]] == [CHECK, ANSWERS]
    assert "within 2 %" in table["claims"][1]["text"]
    assert _status(table, "numerical_solver_error", ANSWERS) == status
    assert _status(table, "numerical_solver_error") == "SHOWN"
    # The peak rises by 2 % on finer meshes, which is within what the check asks for.
    assert _status(table, "discretization_error", ANSWERS) == "SHOWN"
    assert table_errors(table, tested=False) == ()


def test_quick_answers_on_a_coarse_mesh_are_not_the_stress_of_the_part() -> None:
    check = _check()
    check["peak_stress"]["on_meshes"][-1]["stress_mpa"] = 150.0
    table = build_credibility_table(_known(check=check, bands=BANDS))
    assert _status(table, "discretization_error") == "SHOWN"
    assert _status(table, "discretization_error", ANSWERS) == "AGAINST"
    assert "50 % higher" in _said(table, "discretization_error")
    assert "finer" in _row(table, "discretization_error")["next"]["text"]


def test_counts_that_the_ledger_does_not_know_speak_against_the_bands() -> None:
    for checks in (None, _checks("NOTHING_AGAINST")):
        table = build_credibility_table(
            _known(bands=BANDS, band_checks=checks, band_checks_changed=True)
        )
        assert _status(table, "numerical_solver_error", ANSWERS) == "AGAINST"


def _life(**changes: Any) -> dict[str, Any]:
    """The parts of a record of robot logs that the table reads."""
    entry = {"log": {"source": "measured"}, "stress_jump_rel": 0.04}
    return {
        "intact": True,
        "entries": [entry, {**entry, "log": {"source": "simulated"}}],
        "judged_by": {"fatigue_material": {"source": "a test of the material"}},
        "life": {
            "state": "plan",
            "hours": 120.0,
            "used": 0.2,
            "used_range": [0.1, 0.6],
        },
        **changes,
    }


def test_the_life_on_a_robot_is_a_statement_of_its_own() -> None:
    files = {"check": ("c.json", "1" * 64), "life": ("part_life_used.json", "2" * 64)}
    table = build_credibility_table(_known(life=_life(), files=files))
    assert table_errors(table, tested=False) == ()
    check, life = table["claims"]
    assert check["id"] == CHECK and life["id"] == LIFE
    assert "After 120 h on the robot" in life["text"] and "60 %" in life["text"]
    assert life["result"] == "PLAN" and life["found"] == "most likely 20 %"
    rows = {f["id"]: f for f in table["factors"]}
    said = " ".join(e["text"] for e in rows["model_inputs"]["evidence"])
    assert "a test of the material" in said and "1 of 2 logs is of the real" in said
    assert rows["discretization_error"]["status"] == {CHECK: "SHOWN", LIFE: "PARTLY"}
    # A log of the robot's motion is no test of the part.
    assert all(rows[f]["status"][LIFE] == "NONE" for f in ABOUT_TESTS)

    simulated = _life(entries=_life()["entries"][1:])
    table = build_credibility_table(_known(life=simulated))
    inputs = next(f for f in table["factors"] if f["id"] == "model_inputs")
    assert inputs["next"]["capability"] == "robotics.part_life_used"


def test_a_changed_record_of_the_logs_counts_for_nothing() -> None:
    table = build_credibility_table(_known(life={"intact": False}))
    assert table_errors(table, tested=False) == ()
    assert table["claims"][1]["result"] == "UNPROVEN"
    use = next(f for f in table["factors"] if f["id"] == "use_error")
    assert use["status"][LIFE] == "AGAINST"
    assert (
        "For the life on the robot it speaks against it in: use error"
        in (table["reading"])
    )


def test_a_review_answers_what_software_cannot() -> None:
    review = {"intact": True, "approved": True, "role": "LEAD_STRESS_ENGINEER"}
    table = build_credibility_table(_known(bands=BANDS, review=review))
    assert _status(table, "use_error") == "SHOWN"
    assert _status(table, "use_error", ANSWERS) == "PARTLY"
    assert "lead stress engineer" in _said(table, "use_error")
    for other in ({**review, "approved": False}, {"intact": False}):
        table = build_credibility_table(_known(review=other))
        assert _status(table, "use_error") == "AGAINST"


def test_only_readings_of_a_real_part_are_a_test() -> None:
    table = build_credibility_table(_known(twin=_twin()))
    assert {_status(table, f) for f in ABOUT_TESTS} == {"PARTLY"}
    assert "50% of the load of the brief" in _said(table, "test_conditions")
    assert "No test of a real part" not in table["reading"]

    load = {"loads": [{"force_n": [0.0, 0.0, -1.0]}]}
    for not_a_test in (
        _twin(known_load_cases=[{**load, "simulated": True}]),
        _twin(known_load_cases=[load]),  # An earlier calibration does not say.
        _twin(intact=False),
    ):
        table = build_credibility_table(_known(twin=not_a_test))
        assert {_status(table, f) for f in ABOUT_TESTS} == {"NONE"}
        assert _said(table, "output_comparison")
        assert "No test of a real part" in table["reading"]


def test_a_part_that_strains_more_than_its_model_uses_up_the_reserve() -> None:
    table = build_credibility_table(_known(twin=_twin(response_scale=1.4)))
    assert _status(table, "output_comparison") == "AGAINST"
    assert "miss its target" in _said(table, "output_comparison")


def test_a_test_under_pressure_does_not_claim_a_share_of_the_load() -> None:
    case = {"simulated": False, "loads": [{"pressure_mpa": 0.1}]}
    table = build_credibility_table(_known(twin=_twin(known_load_cases=[case])))
    assert "not known" in _said(table, "test_conditions")


# -- in the passport -------------------------------------------------------------------------


def _passport() -> dict[str, Any]:
    return CredibilityPassport(
        passport_id="p",
        artifact_name="bracket",
        artifact_version="1",
        context_of_use=ContextOfUseSpec("check a part", "does it hold?", "its brief"),
        numerical_claim_level="NOT_VERIFIED",
        verification_tier=VerificationTier.DISCRETE_FEM_VERIFIED,
        experimental_validation_tier=ExperimentalValidationTier.UNVALIDATED,
        limitations=("numerical",),
    ).document()


def test_the_passport_carries_the_table_under_its_digest() -> None:
    plain = _passport()
    assert "credibility_table" not in plain
    table = build_credibility_table(_known(bands=BANDS))
    passport = with_credibility_table(plain, table)
    assert verify_credibility_passport_document(passport) == (True, ())
    assert passport["passport_sha256"] != plain["passport_sha256"]
    assert with_credibility_table(passport, table) == passport

    changed = copy.deepcopy(passport)
    changed["credibility_table"]["factors"][0]["evidence"][0]["text"] = "all is well"
    ok, errors = verify_credibility_passport_document(changed)
    assert not ok and "tampered" in errors[0]


def _claim_a_test(table: dict[str, Any]) -> None:
    row = _row(table, "output_comparison")
    row["evidence"] = [
        {"claims": [CHECK], "status": "SHOWN", "text": "", "source": None}
    ]
    row["status"] = {CHECK: "SHOWN"}


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (_claim_a_test, "experimental validation"),
        (lambda t: _row(t, "model_form")["status"].update({CHECK: "SHOWN"}), "follow"),
        (lambda t: t["factors"].pop(), "every factor"),
        (lambda t: _row(t, "model_form").pop("status"), "malformed"),
        (lambda t: t.update(schema="other"), "schema"),
    ],
)
def test_a_passport_refuses_a_table_that_cannot_be_right(
    change: Any, reason: str
) -> None:
    table = build_credibility_table(_known())
    change(table)
    ok, errors = verify_credibility_passport_document(
        with_credibility_table(_passport(), table)
    )
    assert not ok and reason in " ".join(errors)


def test_the_page_shows_the_table_and_runs_nothing_from_it() -> None:
    check = _check(verdict="</script><script>alert(1)</script>")
    table = build_credibility_table(_known(check=check, bands=BANDS))
    passport = with_credibility_table(_passport(), table)
    page = render_passport_html(passport)
    assert page.count("</script>") == 1
    assert page.count('<th scope="row">') == 13
    assert "Statement 2" in page and "no evidence yet" in page
    note = render_passport_markdown(passport)
    rows = [ln for ln in note.splitlines() if ln.startswith("| ")]
    assert len(rows) == 14 and {r.count(" | ") for r in rows} == {4}
    # Without a table both look as they did.
    assert "Credibility Factors" not in render_passport_markdown(_passport())
    assert "Statement 1" not in render_passport_html(_passport())
