"""Versions of the user's own part with moved faces, checked and ready to take over."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("gmsh")

from piginot.harness import FormaMechAgentHarness, HarnessBudget  # noqa: E402
from piginot.harness.domains import part_design  # noqa: E402
from tests.plate_step import write_plate  # noqa: E402

#: Too much for the plate as it is, and not too much for one that uses the room it has.
FORCE = 11_500.0
QUICK = {"workspace_dir": "plate", "held_out": False, "peak_check": "never"}
HELD = {"face-0007", "face-0008", "face-0009"}


@pytest.fixture
def plate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FormaMechAgentHarness:
    """A plate on two screws that is bent by a force on its bore."""
    monkeypatch.setattr(part_design, "_TRIAL_NODES", 1_500)
    budget = HarnessBudget(max_fem_solves=30, max_call_wall_time_s=900.0)
    h = FormaMechAgentHarness(tmp_path / "p", budget=budget)
    write_plate(h.workspace_root / "plate.step")
    made = h.invoke(
        "cad.import_3d",
        {"workspace_dir": "plate", "step_path": "plate.step", "mesh_size_mm": 14.0},
    )
    assert made.ok, made.error_message
    said = h.invoke(
        "cad.set_design_brief_3d",
        {
            "workspace_dir": "plate",
            "faces": [
                {"face_tag": "face-0008", "role": "clamped"},
                {"face_tag": "face-0009", "role": "clamped"},
                {
                    "face_tag": "face-0007",
                    "role": "loaded",
                    "force_n": [0, -FORCE, -0.1 * FORCE],
                },
            ],
            "material": {"preset": "aluminium-6061-t6"},
        },
    )
    assert said.ok, said.error_message
    return h


def test_a_weak_part_gets_strong_enough_and_is_taken_over(
    plate: FormaMechAgentHarness,
) -> None:
    check = plate.invoke("certify.check_part_3d", QUICK)
    assert check.ok, check.error_message
    now = check.result["scenarios"][0]["safety_factor"]
    assert now < 1.5
    assert "design.reshape_part_3d" in check.allowed_next_actions
    solved = plate.fem_solves_used

    env = plate.invoke("design.reshape_part_3d", {**QUICK, "aims": [1.05]})
    assert env.ok, env.error_message
    doc, how = env.result, env.result["reshape"]
    assert plate.fem_solves_used == solved + 3  # the search, the part and one version
    # The search starts from what the check has found, which is on another mesh.
    assert how["safety_factor_found_now"] == pytest.approx(now, rel=1e-6)
    assert how["safety_factor_target"] == 1.5 and how["workspace_dir"] == "plate"
    assert {f for f, why in how["left_out"].items() if "held, loaded" in why} == HELD
    assert len(how["faces"]) == 6

    rows = {c["candidate_id"]: c for c in doc["candidates"]}
    assert list(rows) == ["reshaped-1", "current"]
    (version,), row = how["versions"], rows["reshaped-1"]
    assert (row["verdict"], row["matched_by"]) == ("PASS", "place")
    assert rows["current"]["verdict"] != "PASS"
    assert row["safety_factor"] == pytest.approx(
        version["expected_safety_factor"], rel=0.15
    )
    grown = 100.0 * (row["volume_mm3"] / rows["current"]["volume_mm3"] - 1.0)
    assert version["volume_change_pct"] == pytest.approx(grown, abs=0.5)
    more = "heavier" if grown > 0 else "lighter"
    assert row["label"] == f"{abs(version['volume_change_pct']):.0f}% {more}"
    assert row["parameters"] == {"moved_faces": len(version["moves"])}
    assert not {m["face"] for m in version["moves"]} & HELD

    pick = {"workspace_dir": "plate", "candidate_id": "reshaped-1"}
    taken = plate.invoke("design.adopt_candidate_3d", pick)
    assert taken.ok, taken.error_message
    ws = taken.result["workspace_dir"]
    again = plate.invoke("certify.check_part_3d", {**QUICK, "workspace_dir": ws})
    assert again.ok and again.result["verdict"] == "PASS"


def test_faces_that_must_stay_do(plate: FormaMechAgentHarness) -> None:
    env = plate.invoke(
        "design.reshape_part_3d",
        {
            **QUICK,
            "aims": [1.05, 5.0],
            "keep_faces": ["face-0003", "face-0005"],
            "may_thin": False,
            "max_move_mm": 2.0,
        },
    )
    assert env.ok, env.error_message
    how = env.result["reshape"]
    kept = {"face-0003", "face-0005"} | HELD
    assert set(how["left_out"]) == kept
    assert {f["inwards_mm"] for f in how["faces"]} == {0.0}
    for version in how["versions"]:
        assert not {m["face"] for m in version["moves"]} & kept
        assert all(0.0 < m["by_mm"] <= 2.0 for m in version["moves"])
    # The thickness stays, so five times is out of reach.
    assert any("With these faces the part gets to about" in n for n in how["notes"])
    kinds = {c["candidate_id"] for c in env.result["candidates"]}
    assert kinds == {"current"} | {v["candidate_id"] for v in how["versions"]}


def test_a_version_that_just_misses_its_aim_says_so() -> None:
    say = part_design._out_of_reach
    assert say([1.0 / 1.05, 1.01 / 1.2], [1.05, 1.2], 1.5) == []
    # 1.51 is within the brief, and still not the 1.58 that was aimed at.
    (note,) = say([0.993], [1.05], 1.5)
    assert note.startswith("With these faces the part gets to about 1.51 as its safety")
    assert say([1.0 / 1.05], [1.05, 1.2], 1.5) != []  # the second aim has no version


def test_only_a_check_of_this_part_says_how_strong_it_is(
    plate: FormaMechAgentHarness,
) -> None:
    from piginot.certify.part_check import PartRequirement
    from piginot.harness.session import HarnessContext
    from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace

    ws = Workbench3DWorkspace(plate.workspace_root / "plate")
    ctx = HarnessContext(plate)
    wanted = PartRequirement(allowable_von_mises_mpa=276.0, safety_factor_target=1.5)
    assert part_design._share_used(ctx, ws, "m", wanted) is None
    path = ws.root / "certification_3d" / "part_check.json"
    path.parent.mkdir(parents=True)
    scenarios = [
        {"name": "nominal", "safety_factor": 2.0},
        {"name": "overload", "safety_factor": 1.5},
        {"name": "direction_shift", "safety_factor": None},
    ]
    path.write_text(json.dumps({"part": {"mesh_id": "m"}, "scenarios": scenarios}))
    # The overload has to keep 95% of the target.
    assert part_design._share_used(ctx, ws, "m", wanted) == pytest.approx(0.95)
    assert part_design._share_used(ctx, ws, "older", wanted) is None


@pytest.mark.parametrize(
    ("args", "says"),
    [
        ({"keep_faces": ["face-0044"]}, "the part has no face face-0044"),
        ({"keep_outside": True, "may_thin": False}, "no flat face of this part"),
    ],
)
def test_a_part_whose_faces_all_stay_is_refused(
    plate: FormaMechAgentHarness, args: dict[str, Any], says: str
) -> None:
    env = plate.invoke("design.reshape_part_3d", {**QUICK, **args})
    assert not env.ok and says in (env.error_message or "")
    assert not list(plate.workspace_root.rglob("*reshaped*"))


def test_a_part_without_a_brief_is_refused(tmp_path: Path) -> None:
    h = FormaMechAgentHarness(tmp_path / "p")
    env = h.invoke("design.reshape_part_3d", {"workspace_dir": "none"})
    assert not env.ok and "cad.import_3d" in (env.error_message or "")
