"""The evidence package's document and page, from checks written out by hand."""

from __future__ import annotations

import hashlib
import io
import zipfile
from collections.abc import Mapping
from typing import Any

import pytest

from piginot.certify.robot_evidence import (
    SCOPE,
    Check,
    Collected,
    EarlierRun,
    PartEvidence,
    Requirement,
    State,
    build_evidence,
    evidence_page,
    file_row,
    pack,
)
from piginot.contracts.canonical import canonical_json_bytes

POSE, HEAT, BAND = "robotics.robot_pose", "robotics.motor_heat", "robotics.run_band"
ROBOT = {"file": "robots/a.robot.json", "name": "a", "model_sha256": "f" * 64}


def _entry(hour: int, **more: Any) -> dict[str, Any]:
    return {
        "entry_sha256": f"{hour:064x}",
        "timestamp_utc": f"2026-01-01T{hour:02d}:00:00Z",
        "receipt_sha256": None,
        "result_sha256": f"{hour + 100:064x}",
        "arguments": {"robot": ROBOT["file"]},
        "used_files": [{"path": ROBOT["file"], "sha256": "a" * 64}],
        "generated_files": [],
        **more,
    }


def _made(capability: str, state: State, hour: int = 1, **more: Any) -> Check:
    more.setdefault("result", {"scope": "a model of it"})
    return Check(
        capability,
        f"Check {capability}",
        "Does it?",
        state,
        **{"answer": "an answer", "entry": _entry(hour), **more},
    )


def _doc(*checks: Check, **more: Any) -> dict[str, Any]:
    return build_evidence(Collected(robot=ROBOT, facts=(), checks=checks, **more))


def _about(doc: Mapping[str, Any]) -> list[str]:
    return [p["about"] for p in doc["open_points"]]


@pytest.mark.parametrize(
    ("states", "of_requirement"),
    [
        ((State.HOLDS, State.HOLDS), State.HOLDS),
        ((State.HOLDS, State.ANSWERED), State.ANSWERED),
        ((State.ANSWERED, State.NOT_MADE), State.UNPROVEN),
        ((State.HOLDS, State.OUT_OF_DATE), State.UNPROVEN),
        ((State.UNPROVEN, State.AGAINST), State.AGAINST),
    ],
)
def test_a_requirement_is_as_good_as_its_worst_check(
    states: tuple[State, State], of_requirement: State
) -> None:
    checks = [_made(c, s) for c, s in zip((POSE, HEAT), states, strict=True)]
    need = Requirement("carries 4 kg", (POSE, HEAT))
    (row,) = _doc(*checks, requirements=(need,))["requirements"]
    assert row["state"] == of_requirement
    assert row["shown_by"] == ["C1", "C2"]


def test_a_requirement_without_a_check_of_this_robot_is_not_shown() -> None:
    asked = (Requirement("can be stopped"), Requirement("walks", ("a.walk", POSE)))
    doc = _doc(_made(POSE, State.HOLDS), requirements=asked)
    assert [r["state"] for r in doc["requirements"]] == [State.UNPROVEN] * 2
    texts = [p["text"] for p in doc["open_points"]]
    assert "it names no check" in texts[0]
    assert "2 of 2 requirements have no check that speaks for them" in doc["reading"]


def test_what_speaks_against_the_robot_comes_first() -> None:
    gaps = [{"what": "motor_heat", "why": "no thermal values", "capability": HEAT}]
    fact = {
        "label": "Real joint friction",
        "text": "not written into the robot",
        "open": True,
        "capability": "robotics.identify_joint_drives",
    }
    contract = {
        "requirements": [
            {"id": "mass", "status": "VIOLATED", "reason": "it weighs 40 g"},
            {"id": "stress", "status": "MET", "reason": "100 MPa"},
        ]
    }
    doc = build_evidence(
        Collected(
            robot=ROBOT,
            facts=(fact,),
            checks=(
                _made(POSE, State.HOLDS, result={"not_checked": gaps}),
                Check(HEAT, "Heat", "Too hot?", State.NOT_MADE, optional=False),
                _made(BAND, State.AGAINST, answer="its log does not fit"),
                Check("a.grasp", "Grasp", "Does it hold?", State.NOT_MADE),
            ),
            part=PartEvidence("arm", contract=contract),
            requirements=(Requirement("stays on its path", (BAND,)),),
            ledger_intact=False,
        )
    )
    assert _about(doc) == ["ledger", "C3", "part", "R1", "robot", "C2", "C1"]
    first, last = doc["open_points"][0], doc["open_points"][-1]
    assert "hash chain" in first["text"]
    assert last["text"].endswith("does not cover: motor heat: no thermal values")
    assert last["capability"] == HEAT


def test_an_optional_check_is_open_once_a_requirement_names_it() -> None:
    grasp = Check("a.grasp", "Grasp", "Does it hold?", State.NOT_MADE)
    assert _about(_doc(grasp)) == ["requirements"]
    named = (Requirement("does not drop it", ("a.grasp",)),)
    assert _about(_doc(grasp, requirements=named)) == ["R1", "C1"]


def test_an_earlier_run_that_did_not_hold_is_not_left_out() -> None:
    earlier = (
        EarlierRun(_entry(3), State.HOLDS, "holds 3 kg"),
        EarlierRun(_entry(2), State.AGAINST, "cannot hold 5 kg", times=2),
    )
    doc = _doc(_made(POSE, State.HOLDS, 4, earlier=earlier))
    (point,) = [p for p in doc["open_points"] if p["about"] == "C1"]
    assert "2 earlier runs on the same robot did not hold" in point["text"]
    assert point["text"].endswith("cannot hold 5 kg")
    page = evidence_page(doc)
    assert "cannot hold 5 kg" in page and "the same in 2 runs" in page
    # When the newest run says no itself, that is the point.
    doc = _doc(_made(POSE, State.AGAINST, 4, earlier=earlier))
    assert _about(doc) == ["C1", "requirements"]


@pytest.mark.parametrize(
    ("capability", "result", "log_of"),
    [
        (POSE, {}, None),
        (BAND, {"log": None}, None),
        (BAND, {"log": {"simulated": True}}, "simulated"),
        (BAND, {"log": {"simulated": False}}, "real robot"),
        (HEAT, {"run": {"simulated": True}}, "simulated"),
        (
            "robotics.part_life_used",
            {"entries": [{"log": {"source": s}} for s in ("simulated", "measured")]},
            "real robot",
        ),
        ("robotics.contact_log_check", {"input_path": "touch.csv"}, "not known"),
    ],
)
def test_it_says_whose_log_an_answer_is_from(
    capability: str, result: dict[str, Any], log_of: str | None
) -> None:
    result["scope"] = "a model"
    doc = _doc(_made(capability, State.HOLDS, result=result))
    assert doc["checks"][0]["log_of"] == log_of
    of_it = f"A log given as the real robot's is behind “Check {capability}”"
    real = of_it in doc["reading"]
    assert real == (log_of == "real robot")
    assert ("unknown origin" in doc["reading"]) == (log_of == "not known")


def test_the_same_checks_give_the_same_document() -> None:
    checks = (_made(POSE, State.HOLDS, 5), _made(HEAT, State.ANSWERED, 2))
    doc = _doc(*checks)
    assert doc == _doc(*checks)
    assert doc["as_of_utc"] == "2026-01-01T05:00:00Z"
    body = {k: v for k, v in doc.items() if k != "receipt_sha256"}
    sha = hashlib.sha256(canonical_json_bytes(body)).hexdigest()
    assert doc["receipt_sha256"] == sha


def test_a_robot_without_any_check_says_so() -> None:
    doc = _doc(Check(POSE, "Pose", "Can it hold it?", State.NOT_MADE, optional=False))
    assert doc["reading"] == "No check of this robot was made yet."
    assert doc["as_of_utc"] is None and doc["checks"][0]["run"] is None
    assert "Can it hold it?" in evidence_page(doc)


def test_a_result_of_another_version_still_gives_its_line() -> None:
    limits = "robotics.working_limits"
    doc = _doc(_made(limits, State.ANSWERED, result={"limits": [{"mass": 1}]}))
    assert doc["checks"][0]["details"] == []
    assert doc["checks"][0]["answer"] == "an answer"


def test_the_page_escapes_what_people_wrote_and_loads_nothing() -> None:
    bad = "<script>alert(1)</script>"
    entry = _entry(1, arguments={"note": bad})
    doc = _doc(
        _made(POSE, State.HOLDS, answer=bad, entry=entry, result={"warnings": [bad]}),
        requirements=(Requirement(bad, (POSE,)),),
        intended_use=bad,
        files=[file_row(f"{bad}.csv", "a" * 64, 3, kept_as=f"inputs/{bad}.csv")],
        left_out=[file_row("big.csv", "b" * 64, 9, why="too large")],
    )
    page = evidence_page(doc)
    assert "<script" not in page and page.count("&lt;script&gt;") >= 6
    assert "http" not in page.replace("http-equiv", "")
    assert SCOPE.split(".")[0] in page and "not in it: too large" in page
    for word in ("certified", "compliant", "validated"):
        assert word not in page.lower()


def test_the_package_checks_itself_and_is_the_same_every_time() -> None:
    files = {"evidence.json": b"{}", "inputs/a.csv": b"t\n0\n"}
    data = pack(files)
    assert data == pack(dict(reversed(files.items())))
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        assert set(z.namelist()) == {*files, "SHA256SUMS"}
        for line in z.read("SHA256SUMS").decode().splitlines():
            sha, name = line.split("  ")
            assert hashlib.sha256(z.read(name)).hexdigest() == sha
