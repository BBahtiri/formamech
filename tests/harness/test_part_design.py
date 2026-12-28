"""Changing the CAD file of the user's own part, with its supports and loads kept."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("gmsh")

from piginot.harness import FormaMechAgentHarness, HarnessBudget  # noqa: E402

CORNER = ["face-0008", "face-0009"]
#: The bracket is held at the foot and loaded in its bore, which is no side of the part.
BRIEF: dict[str, Any] = {
    "workspace_dir": "bracket",
    "faces": [
        {"face_tag": "face-0002", "role": "clamped"},
        {"face_tag": "face-0007", "role": "loaded", "force_n": [0, 0, -100]},
        {"face_tag": "face-0006", "role": "loaded", "pressure_mpa": 0.5},
    ],
    "material": {"preset": "steel-s355"},
}


@pytest.fixture
def bracket(tmp_path: Path) -> FormaMechAgentHarness:
    # Enough time for every candidate on a machine that is busy.
    budget = HarnessBudget(max_fem_solves=30, max_call_wall_time_s=900.0)
    h = FormaMechAgentHarness(tmp_path / "p", budget=budget)
    made = h.invoke(
        "cad.generate_sample_3d",
        {"workspace_dir": "bracket", "template": "l-bracket", "mesh_size_mm": 6.0},
    )
    assert made.ok, made.error_message
    said = h.invoke("cad.set_design_brief_3d", BRIEF)
    assert said.ok, said.error_message
    return h


def _part_check(h: FormaMechAgentHarness, radius_mm: float, **part: Any) -> None:
    """A saved check that found one corner too sharp."""
    ws = h.workspace_root / "bracket"
    preview = json.loads((ws / "geometry_3d" / "preview_3d.json").read_text())
    path = ws / "certification_3d" / "part_check.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "part": {"mesh_id": preview["geometry_id"], **part},
        "requirement": {"corner_radius_mm": 0.05},
        "sharp_corners": [{"faces": CORNER, "radius_mm": radius_mm}],
    }
    path.write_text(json.dumps(report))


def _faces(h: FormaMechAgentHarness) -> dict[str, dict[str, Any]]:
    listed = h.invoke("cad.list_faces_3d", {"workspace_dir": "bracket"})
    assert listed.ok and listed.result["brief"]["status"] == "present"
    kinds = {f["face_tag"]: f for f in listed.result["faces"]}
    return {
        f["face_tag"]: {**f, "kind": kinds[f["face_tag"]]["kind"]}
        for f in listed.result["design_brief"]["faces"]
    }


def test_the_corner_the_check_named_gets_its_radius_and_the_brief_stays(
    bracket: FormaMechAgentHarness,
) -> None:
    _part_check(bracket, 0.28)
    env = bracket.invoke("design.round_corners_3d", {"workspace_dir": "bracket"})
    assert env.ok, env.error_message
    doc = env.result
    # The next radius of DIN 250 above the one that is needed.
    assert doc["corners"] == [
        {"faces": CORNER, "radius_mm": 0.3, "needed_radius_mm": 0.28}
    ]
    # What a radius leaves in a corner at right angles, over a width of 12 mm.
    added = (1.0 - math.pi / 4.0) * 0.3**2 * 12.0
    assert doc["volume_change_mm3"] == pytest.approx(added, rel=1e-3)
    root = bracket.workspace_root
    assert doc["step_file"].endswith("l-bracket-rounded.step")
    assert (root / doc["step_file"]).is_file()
    assert (root / doc["previous_step_file"]).is_file()
    assert "certify.check_part_3d" in env.allowed_next_actions
    assert bracket.fem_solves_used == 0

    # Three faces of the new part have the roles, whatever their numbers are now.
    assert doc["brief"]["status"] == "carried"
    faces = _faces(bracket)
    assert sorted(f["role"] for f in faces.values()) == ["clamped", "loaded", "loaded"]
    (bore,) = (f for f in faces.values() if f["force_n"])
    assert bore["kind"] == "cylindrical" and bore["force_n"] == [0.0, 0.0, -100.0]
    (pushed,) = (f for f in faces.values() if f["pressure_mpa"])
    assert pushed["pressure_mpa"] == 0.5

    # The check is of the part before, so it says nothing about this one.
    again = bracket.invoke("design.round_corners_3d", {"workspace_dir": "bracket"})
    assert not again.ok and "earlier geometry" in (again.error_message or "")


def test_a_radius_that_eats_into_a_loaded_face_keeps_the_force(
    bracket: FormaMechAgentHarness,
) -> None:
    said = bracket.invoke(
        "cad.set_design_brief_3d",
        {
            **BRIEF,
            "faces": [
                BRIEF["faces"][0],
                {"face_tag": CORNER[0], "role": "loaded", "pressure_mpa": 0.5},
            ],
        },
    )
    assert said.ok, said.error_message

    def loaded_area() -> tuple[float, float]:
        """The area of the pressed face and the pressure on it."""
        listed = bracket.invoke("cad.list_faces_3d", {"workspace_dir": "bracket"})
        area = {f["face_tag"]: f["area_mm2"] for f in listed.result["faces"]}
        (pushed,) = (f for f in _faces(bracket).values() if f["role"] == "loaded")
        return area[pushed["face_tag"]], pushed["pressure_mpa"]

    before, _ = loaded_area()
    env = bracket.invoke(
        "design.round_corners_3d",
        {"workspace_dir": "bracket", "corners": [{"faces": CORNER, "radius_mm": 4.0}]},
    )
    assert env.ok, env.error_message
    after, pressure = loaded_area()
    assert after < 0.95 * before
    assert pressure * after == pytest.approx(0.5 * before, rel=1e-6)
    (warning,) = env.result["warnings"]
    assert "smaller" in warning and env.result["brief"]["warnings"] == [warning]


def test_a_radius_of_your_own(bracket: FormaMechAgentHarness) -> None:
    _part_check(bracket, 0.28)
    env = bracket.invoke(
        "design.round_corners_3d", {"workspace_dir": "bracket", "radius_mm": 1.7}
    )
    assert env.ok, env.error_message
    assert env.result["corners"][0]["radius_mm"] == 1.7
    back = bracket.invoke(
        "cad.import_3d",
        {
            "workspace_dir": "bracket",
            "step_path": env.result["previous_step_file"],
            "mesh_size_mm": 6.0,
        },
    )
    assert back.ok and back.result["brief"]["status"] == "carried"
    named = {"faces": CORNER[::-1], "radius_mm": 3.0}
    env = bracket.invoke(
        "design.round_corners_3d", {"workspace_dir": "bracket", "corners": [named]}
    )
    assert env.ok, env.error_message
    # The first file is not written over.
    assert env.result["step_file"].endswith("l-bracket-rounded-2.step")
    assert env.result["corners"][0]["needed_radius_mm"] is None


@pytest.mark.parametrize(
    ("corners", "says"),
    [
        ([], "call certify.check_part_3d first"),
        ([(["face-0001", "face-0002"], 1.0)], "face-0008 and face-0009"),
        ([(CORNER, 60.0)], "no room for this radius: 60 mm between face-0008"),
    ],
)
def test_what_cannot_be_rounded_is_said(
    bracket: FormaMechAgentHarness, corners: list[Any], says: str
) -> None:
    ws = bracket.workspace_root / "bracket" / "geometry_3d"
    before = (ws / "preview_3d.json").read_bytes()
    args: dict[str, Any] = {"workspace_dir": "bracket"}
    if corners:
        args["corners"] = [{"faces": f, "radius_mm": r} for f, r in corners]
    env = bracket.invoke("design.round_corners_3d", args)
    assert not env.ok and says in (env.error_message or "")
    assert (ws / "preview_3d.json").read_bytes() == before
    assert not list(ws.glob("*rounded*"))


def test_every_corner_that_has_enough_needs_no_change(
    bracket: FormaMechAgentHarness,
) -> None:
    _part_check(bracket, 0.01)
    env = bracket.invoke("design.round_corners_3d", {"workspace_dir": "bracket"})
    assert not env.ok and "every inner corner" in (env.error_message or "")


def test_importing_another_part_loses_the_brief_and_says_which_face(
    bracket: FormaMechAgentHarness,
) -> None:
    other = bracket.invoke(
        "cad.generate_sample_3d",
        {"workspace_dir": "lug", "template": "mounting-lug", "mesh_size_mm": 8.0},
    )
    assert other.ok
    env = bracket.invoke(
        "cad.import_3d",
        {
            "workspace_dir": "bracket",
            "step_path": "lug/geometry_3d/mounting-lug.step",
            "mesh_size_mm": 8.0,
        },
    )
    assert env.ok, env.error_message
    assert env.result["brief"]["status"] == "lost"
    assert "face-0007 is not at the same place" in env.result["brief"]["reason"]
    # Nothing was there before.
    env = bracket.invoke(
        "cad.import_3d",
        {"workspace_dir": "new", "step_path": "lug/geometry_3d/mounting-lug.step"},
    )
    assert env.ok and env.result["brief"] == {"status": "none"}


def test_a_new_version_of_the_part_is_ranked_and_adopted_with_the_same_brief(
    bracket: FormaMechAgentHarness,
) -> None:
    rounded = bracket.invoke(
        "design.round_corners_3d",
        {
            "workspace_dir": "bracket",
            "corners": [{"faces": CORNER, "radius_mm": 4.0}],
        },
    )
    assert rounded.ok, rounded.error_message
    old = rounded.result["previous_step_file"]
    lug = bracket.invoke(
        "cad.generate_sample_3d",
        {"workspace_dir": "lug", "template": "mounting-lug", "mesh_size_mm": 8.0},
    )
    assert lug.ok
    env = bracket.invoke(
        "design.rank_candidates_3d",
        {
            "workspace_dir": "bracket",
            "step_paths": [old, "lug/geometry_3d/mounting-lug.step"],
            "mesh_size_mm": 6.0,
            "held_out": False,
            "peak_check": "never",
        },
    )
    assert env.ok, env.error_message
    rows = {c["candidate_id"]: c for c in env.result["candidates"]}
    assert rows["step-l-bracket"]["matched_by"] == "place"
    assert rows["step-l-bracket"]["safety_factor"] > 1.0
    # The bore is no side of the part, so the brief cannot get to a part of another shape.
    assert rows["step-mounting-lug"]["verdict"] == "UNMATCHED"
    assert "side of the bounding box" in rows["step-mounting-lug"]["reasons"][0]

    pick = {"workspace_dir": "bracket", "candidate_id": "step-l-bracket"}
    taken = bracket.invoke("design.adopt_candidate_3d", pick)
    assert taken.ok, taken.error_message
    assert taken.result["clamped_faces"] == ["face-0002"]
    assert taken.result["loaded_faces"] == ["face-0007", "face-0006"]
    check = bracket.invoke(
        "certify.check_part_3d",
        {
            "workspace_dir": taken.result["workspace_dir"],
            "held_out": False,
            "peak_check": "never",
        },
    )
    assert check.ok, check.error_message
    assert check.result["scenarios"][0]["safety_factor"] == pytest.approx(
        rows["step-l-bracket"]["safety_factor"], rel=1e-9
    )

    # With another brief the ranking is no longer about this part.
    faces = _faces(bracket)
    changed = bracket.invoke(
        "cad.set_design_brief_3d",
        {
            "workspace_dir": "bracket",
            "faces": [
                {"face_tag": t, "role": f["role"], "force_n": [0, 0, -5]}
                if f["role"] == "loaded"
                else {"face_tag": t, "role": f["role"]}
                for t, f in faces.items()
            ],
            "material": {"preset": "steel-s355"},
        },
    )
    assert changed.ok, changed.error_message
    late = bracket.invoke("design.adopt_candidate_3d", pick)
    assert not late.ok and "changed after this ranking" in (late.error_message or "")
