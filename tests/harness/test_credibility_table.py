"""The credibility table of a project's part, from the check to a signed-off report."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from piginot.certify.credibility_table import ANSWERS, CHECK, FACTORS
from piginot.certify.requirement_contract import verify_part_check_receipt
from piginot.harness import FormaMechAgentHarness, HarnessBudget
from tests.harness.test_part_check_capabilities import CANTILEVER

TABLE = "governance.credibility_table_3d"
REPORT = "box/certification_3d/part_check.json"
ABOUT_TESTS = [f.id for f in FACTORS[7:]]


def _harness(root: Path) -> FormaMechAgentHarness:
    return FormaMechAgentHarness(root, budget=HarnessBudget(max_fem_solves=60))


def _call(h: FormaMechAgentHarness, name: str, **args: Any) -> dict[str, Any]:
    env = h.invoke(name, args)
    assert env.ok and env.result is not None, env.error_message
    return dict(env.result)


@pytest.fixture(scope="module")
def ready(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A project with a checked part. Copy it before changing it."""
    root = tmp_path_factory.mktemp("credibility")
    h = _harness(root)
    _call(
        h,
        "cad.generate_sample_3d",
        workspace_dir="box",
        template="box",
        mesh_size_mm=8.0,
    )
    _call(h, "cad.set_design_brief_3d", **CANTILEVER)
    env = h.invoke("certify.check_part_3d", {"workspace_dir": "box"})
    assert env.ok and env.result is not None, env.error_message
    assert {
        REPORT,
        "box/certification_3d/credibility_passport.json",
        "box/certification_3d/credibility_passport.html",
    } <= set(env.artifact_paths)
    assert env.result["passport_page_path"].endswith("credibility_passport.html")
    return root


@pytest.fixture
def project(ready: Path, tmp_path: Path) -> Path:
    shutil.copytree(ready, tmp_path / "project")
    return tmp_path / "project"


def _statuses(table: dict[str, Any], claim: str = CHECK) -> dict[str, str]:
    return {f["id"]: f["status"][claim] for f in table["factors"]}


def test_every_check_comes_with_its_table(project: Path) -> None:
    h = _harness(project)
    report = json.loads((project / REPORT).read_text(encoding="utf-8"))
    assert verify_part_check_receipt(report)
    passport = report["credibility_passport"]
    assert passport["passport_sha256"] == report["passport_sha256"]
    kept = project / "box/certification_3d/credibility_passport.json"
    assert json.loads(kept.read_text(encoding="utf-8")) == passport
    verified = _call(
        h,
        "governance.verify_credibility_passport",
        target_path=str(kept.relative_to(project)),
    )
    assert verified["verified"] and verified["errors"] == []

    table = passport["credibility_table"]
    said = _statuses(table)
    assert len(said) == 13 and [c["id"] for c in table["claims"]] == [CHECK]
    assert table["claims"][0]["result"] == report["verdict"]
    assert {said[f] for f in ABOUT_TESTS} == {"NONE"}
    assert said["numerical_solver_error"] == said["discretization_error"] == "SHOWN"
    assert table["files"] == [{"path": REPORT, "sha256": report["receipt_sha256"]}]

    # Nothing new is known, so nothing changes, and nothing is solved.
    env = h.invoke(TABLE, {"workspace_dir": "box"})
    assert env.ok and env.result is not None, env.error_message
    assert env.result["credibility_table"] == table
    assert env.receipt_sha256 == env.result["passport_sha256"]
    assert env.result["context_of_use"]["risk_tier"] == "MEDIUM"
    assert h.fem_solves_used == 0


def _calibrated_with(h: FormaMechAgentHarness, readings: list[str]) -> None:
    _call(
        h,
        "identify.calibrate_sensor_twin_3d",
        workspace_dir="box",
        cases=[{"readings_path": p} for p in readings],
    )


def test_simulated_readings_are_not_a_test_and_given_ones_are(project: Path) -> None:
    h = _harness(project)
    path = _call(
        h, "identify.simulate_sensor_readings_3d", workspace_dir="box", count=10
    )["readings_path"]
    _calibrated_with(h, [path])
    table = _call(h, TABLE, workspace_dir="box")["credibility_table"]
    assert {_statuses(table)[f] for f in ABOUT_TESTS} == {"NONE"}
    assert "Simulated ones" in json.dumps(table["factors"])

    lines = (project / path).read_text(encoding="utf-8").splitlines(keepends=True)
    measured = project / "box/measured.csv"
    measured.write_text(
        "# Proof load, bench 2\n" + "".join(ln for ln in lines if ln[0] != "#"),
        encoding="utf-8",
    )
    _calibrated_with(h, ["box/measured.csv"])
    table = _call(h, TABLE, workspace_dir="box")["credibility_table"]
    assert {_statuses(table)[f] for f in ABOUT_TESTS} == {"PARTLY"}
    assert "100% of the load of the brief" in json.dumps(table["factors"])
    assert "box/identification/sensor_twin_calibration.json" in {
        f["path"] for f in table["files"]
    }

    # Edited by hand it does not count, and it does not stop a check either.
    twin = project / "box/identification/sensor_twin_calibration.json"
    doc = json.loads(twin.read_text(encoding="utf-8"))
    twin.write_text(json.dumps({**doc, "response_scale": 1.0001}), encoding="utf-8")
    table = _call(h, TABLE, workspace_dir="box")["credibility_table"]
    assert {_statuses(table)[f] for f in ABOUT_TESTS} == {"NONE"}


def _sign(h: FormaMechAgentHarness, sha256: str, approved: bool) -> None:
    by_hand = (
        {
            "hand_calc_note": "beam theory",
            "hand_calc_value": 60.0,
            "model_predicted_value": 62.0,
        }
        if approved
        else {}
    )
    _call(
        h,
        "governance.record_hitl_signoff",
        artifact_id=REPORT,
        artifact_sha256=sha256,
        reviewer_id="reviewer-1",
        approved=approved,
        decision_note="read the report",
        **by_hand,
    )


def test_a_sign_off_counts_for_the_report_it_names(project: Path) -> None:
    h = _harness(project)
    sha = hashlib.sha256((project / REPORT).read_bytes()).hexdigest()

    def use_error() -> str:
        table = _call(h, TABLE, workspace_dir="box")["credibility_table"]
        return _statuses(table)["use_error"]

    _sign(h, "0" * 64, True)
    assert use_error() == "PARTLY"
    _sign(h, sha, True)
    # Writing the passport again leaves the signed report as it is.
    assert use_error() == use_error() == "SHOWN"
    _sign(h, sha, False)
    assert use_error() == "AGAINST"

    ledger = project / "hitl-audit-ledger.jsonl"
    text = ledger.read_text(encoding="utf-8")
    ledger.write_text(text.replace("REJECTED", "APPROVED"), encoding="utf-8")
    assert use_error() == "AGAINST"


def test_a_table_is_only_made_for_the_part_as_it_was_checked(project: Path) -> None:
    h = _harness(project)
    path = project / REPORT
    report = json.loads(path.read_text(encoding="utf-8"))

    def refusal() -> str:
        env = h.invoke(TABLE, {"workspace_dir": "box"})
        assert not env.ok
        return str(env.error_message)

    path.write_text(json.dumps({**report, "verdict": "FAIL"}), encoding="utf-8")
    assert "receipt" in refusal()
    # The receipt leaves the passport out, which has a digest of its own.
    passport = {**report["credibility_passport"], "artifact_name": "another part"}
    changed = {**report, "credibility_passport": passport}
    path.write_text(json.dumps(changed), encoding="utf-8")
    assert "passport" in refusal()
    path.write_text(json.dumps(report), encoding="utf-8")
    assert h.invoke(TABLE, {"workspace_dir": "box"}).ok
    heavier = [
        CANTILEVER["faces"][0],  # type: ignore[index]
        {"face_tag": "face-0002", "role": "loaded", "force_n": [0, 0, -900]},
    ]
    _call(h, "cad.set_design_brief_3d", **{**CANTILEVER, "faces": heavier})
    assert "changed after this check" in refusal()
    path.unlink()
    assert "certify.check_part_3d" in refusal()


def test_quick_answers_and_their_later_checks_are_in_it(project: Path) -> None:
    h = _harness(project)
    _call(h, "surrogate.teach_solver_3d", workspace_dir="box", held_out=1)
    _call(h, "surrogate.calibrate_part_3d", workspace_dir="box")

    def solver_error() -> str:
        table = _call(h, TABLE, workspace_dir="box")["credibility_table"]
        assert [c["id"] for c in table["claims"]] == [CHECK, ANSWERS]
        return _statuses(table, ANSWERS)["numerical_solver_error"]

    assert solver_error() == "PARTLY"
    checks = _call(h, "surrogate.recheck_bands_3d", workspace_dir="box", checks=2)
    assert checks["checks"]["status"] == "NOTHING_AGAINST"
    assert solver_error() == "SHOWN"
    # The ledger remembers that there were checks.
    (project / "box/part_answers_3d/band_checks.json").unlink()
    assert solver_error() == "AGAINST"
