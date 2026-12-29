"""What a new version of a part is judged by: pure functions of two checks and two shapes."""

from __future__ import annotations

from typing import Any

import pytest

from piginot.certify import revision_check as rc
from piginot.certify.part_check import part_check_receipt
from piginot.certify.part_histories import history_receipt
from piginot.certify.requirement_contract import Requirement
from piginot.geometry.mesh3d import CanonicalMesh3D, make_brick_tet4_mesh

from .test_requirement_contract import BRIEF, _contract, _report


def _made(safety_factor: float, *, mass: float = 10.0) -> dict[str, Any]:
    """A part check whose three loads all reach about this safety factor."""
    doc = _report()
    doc["part"]["mass_g"] = mass
    for s, share in zip(doc["scenarios"], (1.0, 0.9, 1.02), strict=True):
        s["safety_factor"] = safety_factor * share
        s["peak_von_mises_mpa"] = 355.0 / (safety_factor * share)
    doc["receipt_sha256"] = part_check_receipt(doc)
    return doc


def _rows(old: dict[str, Any], new: dict[str, Any], *reqs: Requirement) -> Any:
    rows = rc.requirement_rows(
        _contract(*reqs) if reqs else None,
        old_brief=BRIEF,
        old_report=old,
        old_results={},
        new_brief=BRIEF,
        new_report=new,
        new_results={},
    )
    return {r["id"]: r for r in rows}


def test_the_same_values_pass_and_the_brief_safety_factor_is_judged_without_a_contract() -> (
    None
):
    rows = _rows(_made(4.0), _made(4.0))
    assert rows["part-check"]["decision"] == rc.PASS
    assert rows["brief-safety-factor"]["decision"] == rc.PASS
    assert rows["brief-safety-factor"]["limit"] == "at least 2"
    assert rows["mass"]["decision"] == rc.NO_LIMIT
    assert rc.decide(list(rows.values()), blocked=False) == rc.PASS


def test_a_change_that_used_up_most_of_the_margin_is_to_review() -> None:
    row = _rows(_made(4.0), _made(2.4))["brief-safety-factor"]
    assert row["decision"] == rc.REVIEW
    assert "inside the limit" in row["why"]
    assert row["change_percent"] == pytest.approx(-40.0)
    # Half of the margin or more is kept, so nothing to look at.
    assert _rows(_made(4.0), _made(3.5))["brief-safety-factor"]["decision"] == rc.PASS


def test_outside_a_window_fails_and_heavier_without_a_limit_is_to_review() -> None:
    rows = _rows(
        _made(4.0),
        _made(1.2, mass=12.0),
        Requirement("light", "max_displacement_mm", max=0.001),
    )
    assert rows["brief-safety-factor"]["decision"] == rc.FAIL
    assert rows["light"]["decision"] == rc.FAIL
    assert rows["mass"]["decision"] == rc.REVIEW
    assert "20% worse" in rows["mass"]["why"]
    assert rc.decide(list(rows.values()), blocked=False) == rc.FAIL


def test_a_window_that_only_a_solve_of_its_own_proves_is_to_solve_again() -> None:
    row = _rows(
        _made(4.0),
        _made(4.0),
        Requirement("life", "cycles_until_crack", min=1.0e5),
    )["life"]
    assert row["decision"] == rc.SOLVE_AGAIN
    assert row["next_capabilities"]


def test_without_supports_and_loads_only_the_mass_is_known() -> None:
    rows = rc.blocked_rows(
        _contract(Requirement("mass", "mass_g", max=11.0)),
        old_brief=BRIEF,
        old_report=_made(4.0),
        old_results={},
        new_mass_g=12.0,
    )
    by_id = {r["id"]: r for r in rows}
    assert by_id["mass"]["decision"] == rc.FAIL
    assert by_id["mass"]["after"] == "12 g"
    assert by_id["brief-safety-factor"]["decision"] == rc.SOLVE_AGAIN
    assert by_id["brief-safety-factor"]["after"] == "not known"
    assert rc.decide(rows, blocked=True) == rc.BLOCKED


def test_quick_answers_of_the_old_shape_are_measured_again() -> None:
    old = {
        "question": "other_loads",
        "chosen": "interpolation",
        "methods": [{"method": "interpolation", "band": 0.02}],
    }
    assert rc.quick_answers_row(None, None, unchanged=False) is None
    assert rc.quick_answers_row({**old, "chosen": "fem"}, None, unchanged=False) is None
    same = rc.quick_answers_row(old, old, unchanged=True)
    assert same is not None and same["decision"] == rc.PASS
    # The shape is the same, and they were measured for other loads.
    stale = rc.quick_answers_row(old, None, unchanged=True)
    assert stale is not None and stale["decision"] == rc.SOLVE_AGAIN
    gone = rc.quick_answers_row(old, None, unchanged=False)
    assert gone is not None and gone["decision"] == rc.SOLVE_AGAIN
    assert gone["before"] == "interpolation, within ±2%"
    built = rc.quick_answers_row(old, {**old, "meaning": "measured"}, unchanged=False)
    assert built is not None and built["decision"] == rc.PASS


def test_a_calibration_on_readings_does_not_carry_over_to_another_shape() -> None:
    assert rc.physical_test_row(None, unchanged=False) is None
    kept = rc.physical_test_row({"readings": 6}, unchanged=True)
    assert kept is not None and kept["decision"] == rc.PASS
    lost = rc.physical_test_row({"readings": 6}, unchanged=False)
    assert lost is not None and lost["decision"] == rc.TEST_NEEDED
    assert "6 measured readings" in lost["before"]
    tested = rc.physical_test_row(
        {"readings": 6}, unchanged=False, new_calibration={"readings": 8}
    )
    assert tested is not None and tested["decision"] == rc.PASS
    edited = rc.physical_test_row({"readings": 6}, unchanged=True, edited=True)
    assert edited is not None and edited["decision"] == rc.REVIEW


def test_a_saved_check_is_used_only_while_it_answers_the_same_question() -> None:
    report = _made(4.0)
    asked = dict(report["requirement"])
    assert rc.current_report(report, BRIEF, asked)

    def resigned(**changed: Any) -> dict[str, Any]:
        doc = {**report, **changed}
        doc["receipt_sha256"] = part_check_receipt(doc)
        return doc

    assert not rc.current_report(report | {"verdict": "FAIL"}, BRIEF, asked)
    assert not rc.current_report(report, BRIEF | {"brief_sha256": "c" * 64}, asked)
    looser = asked | {"allowable_von_mises_mpa": 3000.0}
    assert not rc.current_report(resigned(requirement=looser), BRIEF, asked)
    alone = resigned(scenarios=report["scenarios"][:1])
    assert not rc.current_report(alone, BRIEF, asked)
    assert not rc.current_report(resigned(verdict="REFUSED"), BRIEF, asked)
    # A run limit stopped it, so a run with more to spend can get further.
    for stopped, again in (
        ("the time of the call ran out", True),
        ("the next mesh has 9 nodes, and 5 are allowed", True),
        ("the peak keeps rising at a sharp corner", False),
    ):
        doc = resigned(peak_stress={"status": "UNPROVEN", "stopped": stopped})
        assert rc.current_report(doc, BRIEF, asked) is not again, stopped


def test_a_part_that_was_refused_does_not_pass() -> None:
    refused = _made(4.0) | {"verdict": "REFUSED"}
    assert _rows(_made(4.0), refused)["part-check"]["decision"] == rc.FAIL


def test_only_the_faces_may_differ_between_the_loads_of_two_versions() -> None:
    def brief(*faces: dict[str, Any]) -> dict[str, Any]:
        return BRIEF | {"faces": [BRIEF["faces"][0], *faces]}

    def loaded(tag: str, force: float) -> dict[str, Any]:
        return {"face_tag": tag, "role": "loaded", "force_n": [0.0, 0.0, force]}

    split = brief(loaded("face-0007", -300.0), loaded("face-0009", -200.0))
    assert rc.other_loads(BRIEF, split) == ""
    assert rc.other_loads(BRIEF, brief(loaded("face-0002", -5000.0)))
    assert rc.other_loads(BRIEF, brief(loaded("face-0002", -5.0)))
    # Forces that cancel each other still load the part.
    opposed = brief(loaded("face-0002", -1000.0), loaded("face-0004", 500.0))
    assert "added up to" in rc.other_loads(BRIEF, opposed)
    pinned = brief({**loaded("face-0002", -500.0), "pin": True})
    plain = brief(loaded("face-0002", -500.0))
    assert "pins gave 0 N" in rc.other_loads(plain, pinned)


def test_stated_faces_that_are_much_smaller_or_larger_are_to_confirm() -> None:
    mesh = _block(20.0)

    def brief(*tags: str) -> dict[str, Any]:
        return {
            "faces": [{"face_tag": "x_min", "role": "clamped"}]
            + [{"face_tag": t, "role": "loaded", "pressure_mpa": 2.0} for t in tags]
        }

    both = brief("y_min", "y_max")
    assert rc.places_row(both, both, mesh, mesh) is None
    one = rc.places_row(both, brief("y_max"), mesh, mesh)
    assert one is not None and one["decision"] == rc.REVIEW
    assert "pressure of 2 MPa on 240 mm² before and 120 mm² now" in one["why"]


def test_a_pressure_on_a_smaller_face_is_a_lighter_load_to_review() -> None:
    before, after = _block(20.0), _block(16.0)
    brief = {"faces": [{"face_tag": "y_max", "role": "loaded", "pressure_mpa": 2.0}]}
    assert rc.pressure_load_row(brief, brief, before, before) is None
    lighter = rc.pressure_load_row(brief, brief, before, after)
    assert lighter is not None and lighter["decision"] == rc.REVIEW
    assert lighter["before"] == "240 N" and lighter["after"] == "192 N"
    heavier = rc.pressure_load_row(brief, brief, after, before)
    assert heavier is not None and heavier["decision"] == rc.PASS


def test_a_life_that_was_without_limit_and_is_short_now_is_not_passed() -> None:
    def life(findings: dict[str, Any], sha: str) -> dict[str, Any]:
        doc = {"findings": findings, "settings": {}, "design_brief_sha256": sha}
        return {"fatigue_life": doc | {"receipt_sha256": history_receipt(doc)}}

    def rows(*reqs: Requirement) -> Any:
        return rc.requirement_rows(
            _contract(*reqs) if reqs else None,
            old_brief=BRIEF,
            old_report=_made(4.0),
            old_results=life({"never_breaks": True}, BRIEF["brief_sha256"]),
            new_brief=BRIEF | {"brief_sha256": "c" * 64},
            new_report=_made(4.0),
            new_results=life({"cycles_to_break": 2.0e5}, "c" * 64),
        )

    for asked in ([], [Requirement("life", "cycles_to_break", min=1.0e5)]):
        row = next(r for r in rows(*asked) if r["qoi"] == "cycles_to_break")
        assert row["decision"] == rc.REVIEW, row


@pytest.mark.parametrize("window", [False, True])
def test_a_life_solved_for_the_old_shape_is_to_be_solved_again(window: bool) -> None:
    life = {
        "findings": {"never_breaks": True},
        "settings": {},
        "design_brief_sha256": BRIEF["brief_sha256"],
    }
    life["receipt_sha256"] = history_receipt(life)
    asked = [Requirement("life", "cycles_to_break", min=1.0e5)] if window else []
    rows = rc.requirement_rows(
        _contract(*asked) if asked else None,
        old_brief=BRIEF,
        old_report=_made(4.0),
        old_results={"fatigue_life": life},
        new_brief=BRIEF | {"brief_sha256": "c" * 64},
        new_report=_made(4.0),
        new_results={},
    )
    solved = [r for r in rows if r["qoi"] == "cycles_to_break"]
    assert [r["decision"] for r in solved] == [rc.SOLVE_AGAIN]
    assert solved[0]["next_capabilities"] == ["multiphysics.solve_fatigue_life_3d"]


def _block(length: float, *, nx: int = 4) -> CanonicalMesh3D:
    return make_brick_tet4_mesh(length, 10.0, 6.0, nx=nx, ny=3, nz=2)


def test_what_changed_between_two_blocks() -> None:
    before, after = _block(20.0), _block(26.0, nx=7)
    volumes = (1200.0, 1560.0)
    same = rc.compare_shapes(before, before, volume_mm3=(1200.0, 1200.0), element_mm=5)
    assert same["identical"] and same["moved_up_to_mm"] == 0.0
    assert rc.shape_text(same) == "The shape is the same as before."
    shape = rc.compare_shapes(before, after, volume_mm3=volumes, element_mm=5)
    assert shape["volume_change_percent"] == pytest.approx(30.0)
    assert shape["moved_up_to_mm"] == pytest.approx(6.0)
    # The end that moved is new; the other end is as it was; the sides got longer.
    assert shape["faces"]["unchanged"] == ["x_min"]
    assert shape["faces"]["new"] == ["x_max"]
    assert sorted(shape["faces"]["changed"]) == ["y_max", "y_min", "z_max", "z_min"]
    text = rc.shape_text(shape)
    assert "+30.0%" in text and "new or moved: x_max" in text
    # Said once: the tag that moved is not also called gone.
    assert "no longer there" not in text


def test_the_report_says_why_and_keeps_its_table() -> None:
    rows = list(_rows(_made(4.0), _made(1.2)).values())
    page = rc.report_markdown(
        {
            "decision": rc.FAIL,
            "before": {"step_file": "a|b.step"},
            "after": {"step_file": "c.step"},
            "shape": {"identical": True},
            "rows": rows,
            "earlier_results": [
                {"name": "Part check", "holds": False, "why": "it is of the old shape"}
            ],
            "next_steps": ["Change the shape."],
            "scope": rc.SCOPE,
        }
    )
    assert "**Decision: Fail.**" in page
    assert "| Safety factor | at least 2 |" in page
    assert "Part check: no longer holds" in page
    assert "- Change the shape." in page
    assert page.rstrip().endswith(f"_{rc.SCOPE}_")
