"""``export.robot_evidence_package``: what a project hands to the person who judges the robot."""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from collections.abc import Mapping
from typing import Any

import pytest

from piginot.geometry.mesh3d import make_brick_tet4_mesh
from piginot.harness import FormaMechAgentHarness, HarnessBudget
from piginot.harness.domains.robotics_evidence import CHECKS, _answer_state
from piginot.harness.robot_status import FLOW, _contact
from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace
from piginot.workbench_api.pages import page_for

PACKAGE = "export.robot_evidence_package"
POSE, PART = "robotics.robot_pose", "certify.check_part_3d"
CONTACT = "robotics.contact_pressure_check"
ROBOT = "robots/formamech_demo_arm.robot.json"
NEEDS = [
    {"text": "Holds the 2 kg casting at the shelf", "shown_by": [POSE]},
    {"text": "The bracket does not break", "shown_by": [PART]},
    {"text": "Does not hurt who it touches", "shown_by": [CONTACT]},
]


def _ok(env: Any) -> dict[str, Any]:
    assert env.ok, (env.error_code, env.error_message)
    doc: dict[str, Any] = env.result
    return doc


def _states(doc: Mapping[str, Any]) -> dict[str, str]:
    return {c["capability"]: c["state"] for c in (*doc["checks"], *doc["handed_on"])}


def _card(h: FormaMechAgentHarness) -> tuple[str, str | None]:
    step = h.robot_status()["steps"][-1]
    assert step["capability"] == PACKAGE and step["optional"]
    return step["state"], step["detail"]


@pytest.fixture(scope="module")
def arm(tmp_path_factory: pytest.TempPathFactory) -> FormaMechAgentHarness:
    """The demo arm with a checked bracket, a pose that is too heavy and one that holds."""
    budget = HarnessBudget(max_fem_solves=40, max_call_wall_time_s=600.0)
    h = FormaMechAgentHarness(tmp_path_factory.mktemp("evidence"), budget=budget)
    Workbench3DWorkspace(h.workspace_root / "arm").import_canonical_mesh(
        make_brick_tet4_mesh(60.0, 14.0, 8.0, nx=6, ny=2, nz=2), source="bracket"
    )
    brief = {
        "workspace_dir": "arm",
        "faces": [
            {"face_tag": "x_min", "role": "clamped"},
            {"face_tag": "x_max", "role": "loaded", "force_n": [0, 0, -20]},
        ],
        "material": {"preset": "aluminium-6061-t6"},
        "safety_factor_target": 1.5,
    }
    _ok(h.invoke("cad.set_design_brief_3d", brief))
    _ok(h.invoke(PART, {"workspace_dir": "arm"}))
    _ok(h.invoke("robotics.import_robot", {"builtin": "demo_arm_6dof"}))
    mount = {"workspace_dir": "arm", "density_kg_m3": 2700.0}
    _ok(h.invoke("robotics.mount_part_on_robot", mount))
    for payload in (60.0, 2.0):
        _ok(h.invoke(POSE, {"payload_kg": payload}))
    _ok(h.invoke("export.robot_model", {}))
    return h


@pytest.fixture(scope="module")
def package(arm: FormaMechAgentHarness) -> dict[str, Any]:
    assert _card(arm)[0] == "to_do"
    use = "Puts castings on a shelf. People walk by."
    return _ok(arm.invoke(PACKAGE, {"intended_use": use, "requirements": NEEDS}))


def test_it_collects_the_checks_and_puts_what_is_open_first(
    arm: FormaMechAgentHarness, package: dict[str, Any]
) -> None:
    states = _states(package)
    assert states[POSE] == states[PART] == "HOLDS"
    assert states[CONTACT] == states["robotics.motor_heat"] == "NOT_MADE"
    assert states["export.robot_model"] == "ANSWERED"
    assert [r["state"] for r in package["requirements"]] == [
        *("HOLDS", "HOLDS", "UNPROVEN")
    ]
    texts = [p["text"] for p in package["open_points"]]
    assert "Does not hurt who it touches" in texts[0]
    # The pose with 60 kg did not hold, and the package says so.
    (heavy,) = [t for t in texts if "earlier run" in t]
    assert "cannot hold 60 kg" in heavy
    pose = next(c for c in package["checks"] if c["capability"] == POSE)
    assert pose["asked_with"] == {"payload_kg": 2.0} and pose["log_of"] is None
    assert (
        pose["scope"].startswith("Static holding torques")
        and pose["run"]["read"][0]["path"] == ROBOT
    )
    assert package["ledger_intact"] and page_for(PACKAGE) == "robotics"


def test_the_part_brings_its_own_evidence(package: dict[str, Any]) -> None:
    part = next(c for c in package["checks"] if c["capability"] == PART)
    assert part["answer"].startswith("safety factor ")
    table = package["part"]["credibility_table"]
    assert package["part"]["workspace_dir"] == "arm" and len(table["factors"]) == 13
    assert package["part"]["contract"] is None


def test_the_zip_holds_what_it_names(
    arm: FormaMechAgentHarness, package: dict[str, Any]
) -> None:
    root = arm.workspace_root
    page = (root / package["page_file"]).read_text(encoding="utf-8")
    assert "Holds the 2 kg casting" in page and "People walk by" in page
    with zipfile.ZipFile(
        io.BytesIO((root / package["package_file"]).read_bytes())
    ) as z:
        names = set(z.namelist())
        for line in z.read("SHA256SUMS").decode().splitlines():
            sha, name = line.split("  ")
            assert hashlib.sha256(z.read(name)).hexdigest() == sha
        assert z.read("evidence.html").decode() == page
        doc = json.loads(z.read("evidence.json"))
        entries = [json.loads(ln) for ln in z.read("ledger_entries.jsonl").splitlines()]
    assert doc["receipt_sha256"] == package["receipt_sha256"]
    assert {f["in_package"] for f in doc["files"]} <= names
    assert f"inputs/{ROBOT}" in names and "part/credibility_passport.html" in names
    by_sha = {e["entry_sha256"]: e for e in entries}
    for row in (*doc["checks"], *doc["handed_on"]):
        if row["run"] is None:
            continue
        assert by_sha[row["run"]["entry_sha256"]]["capability"] == row["capability"]
        assert f"results/{row['run']['result_sha256']}.json" in names
        # The run that did not hold is there too, with its result.
        for e in row["earlier_runs"]:
            result = by_sha[e["entry_sha256"]]["result_sha256"]
            assert f"results/{result}.json" in names
    assert [e["timestamp_utc"] for e in entries] == sorted(
        e["timestamp_utc"] for e in entries
    )


def test_a_newer_check_a_changed_robot_and_the_next_package(
    arm: FormaMechAgentHarness, package: dict[str, Any]
) -> None:
    state, detail = _card(arm)
    assert state == "done" and detail is not None and "open point" in detail
    # The same project gives the same package, and the requirements stay.
    zipped = (arm.workspace_root / package["package_file"]).read_bytes()
    again = _ok(arm.invoke(PACKAGE, {}))
    assert (arm.workspace_root / again["package_file"]).read_bytes() == zipped
    assert again["receipt_sha256"] == package["receipt_sha256"]
    assert [r["text"] for r in again["requirements"]] == [r["text"] for r in NEEDS]
    assert _card(arm)[0] == "done"

    _ok(arm.invoke(POSE, {"payload_kg": 60.0}))
    assert _card(arm) == ("out_of_date", "newer runs are not in it: Pose and payload")
    against = _ok(arm.invoke(PACKAGE, {}))
    assert against["open_points"][0]["text"].startswith("Pose and payload: cannot hold")
    assert against["requirements"][0]["state"] == "AGAINST"

    # A load that the check has not seen: the part's evidence is out of date, not good.
    brief = json.loads(
        (arm.workspace_root / "arm/design_brief_3d.json").read_text(encoding="utf-8")
    )
    faces = [{**f} for f in brief["faces"]]
    faces[1]["force_n"] = [0.0, 0.0, -400.0]
    changed = {"workspace_dir": "arm", "faces": faces, "material": brief["material"]}
    _ok(arm.invoke("cad.set_design_brief_3d", changed))
    assert _card(arm)[0] == "out_of_date"
    late = _ok(arm.invoke(PACKAGE, {"requirements": NEEDS[1:2]}))
    assert _states(late)[PART] == "OUT_OF_DATE"
    assert late["part"]["credibility_table"] is None
    assert late["requirements"][0]["state"] == "UNPROVEN"
    assert late["intended_use"] == package["intended_use"]


def test_a_check_that_no_run_made_shows_nothing(
    arm: FormaMechAgentHarness, package: dict[str, Any]
) -> None:
    """A report that was put into the project by hand verifies, and nobody knows its run."""
    ws = arm.workspace_root / "arm"
    brief = json.loads((ws / "design_brief_3d.json").read_text(encoding="utf-8"))
    asked = {"workspace_dir": "arm", "material": brief["material"]}
    faces = [
        {k: v for k, v in f.items() if k in ("face_tag", "role", "force_n") and v}
        for f in brief["faces"]
    ]
    faces[1]["force_n"] = [0, 0, -20]
    asked |= {"faces": faces, "safety_factor_target": 1.5}
    _ok(arm.invoke("cad.set_design_brief_3d", asked))
    _ok(arm.invoke(PART, {"workspace_dir": "arm"}))
    assert _states(_ok(arm.invoke(PACKAGE, {})))[PART] == "HOLDS"
    path = ws / "certification_3d/part_check.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps(report, indent=3), encoding="utf-8")
    doc = _ok(arm.invoke(PACKAGE, {}))
    (part,) = [c for c in doc["checks"] if c["capability"] == PART]
    assert part["state"] == "UNPROVEN" and part["run"] is None
    assert "no run of this project's ledger" in part["answer"]


def test_an_edited_package_does_not_hand_on_its_requirements(
    arm: FormaMechAgentHarness, package: dict[str, Any]
) -> None:
    path = arm.workspace_root / package["evidence_file"]
    kept = path.read_bytes()
    path.write_bytes(kept.replace(b"does not break", b"never bends"))
    refused = arm.invoke(PACKAGE, {})
    assert not refused.ok and "was edited" in (refused.error_message or "")
    given = {"requirements": [], "intended_use": ""}
    doc = _ok(arm.invoke(PACKAGE, given))
    assert doc["requirements"] == [] and doc["intended_use"] == ""
    assert "requirements" in [p["about"] for p in doc["open_points"]]


def test_a_result_that_was_deleted_shows_nothing(tmp_path: Any) -> None:
    h = FormaMechAgentHarness(tmp_path)
    none = h.invoke(PACKAGE, {})
    assert not none.ok and "robotics.import_robot" in (none.error_message or "")
    _ok(h.invoke("robotics.import_robot", {"builtin": "demo_arm_6dof"}))
    pose = h.invoke(POSE, {"payload_kg": 2.0})
    entry = h.read_ledger()[-1]
    assert pose.ok and entry["capability"] == POSE
    (h.session_dir / "results" / f"{entry['result_sha256']}.json").unlink()
    doc = _ok(h.invoke(PACKAGE, {}))
    assert _states(doc)[POSE] == "UNPROVEN" and doc["part"] is None
    assert PART not in _states(doc)


def test_a_requirement_can_name_every_step_with_an_answer() -> None:
    answers = {s.capability for s in FLOW if s.headline is not None}
    assert set(CHECKS) - {PART} == {c for c in answers if not c.startswith("export.")}


def test_a_check_that_could_not_say_is_not_a_no() -> None:
    walk = next(s for s in FLOW if s.capability == "control.humanoid_walk")
    done = {"walked": True, "steps_completed": 2, "steps_planned": 2, "distance_m": 0.1}
    refused = {"verdict": "REFUSED", "peak": {"utilisation": 0.4}}
    fine = {"walk": done, "part_health": refused}
    fell = {"walk": {**done, "walked": False}, "part_health": refused}
    for result, state in ((fine, "UNPROVEN"), (fell, "AGAINST")):
        assert walk.headline is not None and walk.headline(result)[0] is False
        assert _answer_state(walk, result, False) == state
    assert _answer_state(walk, {"verdict": "REFUSED"}, False) == "UNPROVEN"
    assert _answer_state(walk, {"life": {"state": "unsure"}}, False) == "UNPROVEN"
    assert _answer_state(walk, {"life": {"state": "replace"}}, False) == "AGAINST"
    regions = {"hand": {"verdict": "pass"}, "chest": {"verdict": "unresolved"}}
    open_check = {"summary": regions, "verdict": "unresolved"}
    assert _contact(open_check) == (False, "no answer yet for: chest")
    assert _answer_state(walk, open_check, False) == "UNPROVEN"
