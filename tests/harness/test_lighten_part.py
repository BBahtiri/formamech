"""Lighter versions of the user's own part, checked and ready to take over."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("gmsh")

from piginot.harness import FormaMechAgentHarness, HarnessBudget  # noqa: E402
from piginot.harness.domains import part_design  # noqa: E402
from tests.plate_step import write_plate  # noqa: E402

BRIEF: dict[str, Any] = {
    "workspace_dir": "plate",
    "faces": [
        {"face_tag": "face-0008", "role": "clamped"},
        {"face_tag": "face-0009", "role": "clamped"},
        {"face_tag": "face-0007", "role": "loaded", "force_n": [0, -500, 0]},
    ],
    "material": {"preset": "aluminium-6061-t6"},
}
QUICK = {"workspace_dir": "plate", "held_out": False, "peak_check": "never"}


@pytest.fixture
def plate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FormaMechAgentHarness:
    monkeypatch.setattr(part_design, "_SEARCH_NODES", 1_200)
    # Enough time for every version on a machine that is busy.
    budget = HarnessBudget(max_fem_solves=30, max_call_wall_time_s=900.0)
    h = FormaMechAgentHarness(tmp_path / "p", budget=budget)
    write_plate(h.workspace_root / "plate.step")
    made = h.invoke(
        "cad.import_3d",
        {"workspace_dir": "plate", "step_path": "plate.step", "mesh_size_mm": 14.0},
    )
    assert made.ok, made.error_message
    said = h.invoke("cad.set_design_brief_3d", BRIEF)
    assert said.ok, said.error_message
    return h


def test_lighter_versions_are_made_checked_and_one_is_taken_over(
    plate: FormaMechAgentHarness,
) -> None:
    env = plate.invoke(
        "design.lighten_part_3d", {**QUICK, "reductions_pct": [25.0, 10.0]}
    )
    assert env.ok, env.error_message
    doc, how = env.result, env.result["lighten"]
    assert plate.fem_solves_used == 4  # the search, the part and two versions
    # The thinnest wall is 6% of the width, and the cutter one that there is.
    assert (how["min_wall_mm"], how["cutter_radius_mm"]) == (3.6, 4.0)
    (wall,) = how["walls"]
    assert wall["axis"] == "z" and wall["thickness_mm"] == 8.0
    assert len(wall["outline_mm"]) == 4  # the edge of the plate and its three holes

    rows = {c["candidate_id"]: c for c in doc["candidates"]}
    assert list(rows) == ["lighter-25", "lighter-10", "current"]  # all pass
    whole = rows["current"]["volume_mm3"]
    for version in how["versions"]:
        row = rows[version["candidate_id"]]
        assert row["matched_by"] == "place" and row["verdict"] == "PASS"
        lighter = 100.0 * (1.0 - row["volume_mm3"] / whole)
        # The mesh has corners where the part is round.
        assert version["removed_pct"] == pytest.approx(lighter, abs=0.3)
        assert lighter == pytest.approx(version["asked_pct"], rel=0.2)
        assert row["label"] == f"{version['removed_pct']:.0f}% lighter"
        assert row["step_file"].endswith(f"plate-{version['candidate_id']}.step")
        taken = sum(p["area_mm2"] * p["depth_mm"] for p in version["pockets"])
        assert taken == pytest.approx(0.01 * version["removed_pct"] * whole, rel=5e-3)
        assert {p["wall"] for p in version["pockets"]} == {0}
    # How much further a version gives way is what the solves of the two parts say.
    energy = {name: row["strain_energy_mj"] for name, row in rows.items()}
    for version in how["versions"]:
        ratio = energy[version["candidate_id"]] / energy["current"]
        assert version["times_softer"] == pytest.approx(ratio)
        assert ratio > 1.0
    table = plate.workspace_root / doc["csv_path"]
    assert len(list(csv.DictReader(table.open()))) == 3

    pick = {"workspace_dir": "plate", "candidate_id": "lighter-25"}
    taken_over = plate.invoke("design.adopt_candidate_3d", pick)
    assert taken_over.ok, taken_over.error_message
    faces = plate.invoke(
        "cad.list_faces_3d", {"workspace_dir": taken_over.result["workspace_dir"]}
    ).result
    kinds = {f["face_tag"]: f["kind"] for f in faces["faces"]}
    roles = [(f["role"], kinds[f["face_tag"]]) for f in faces["design_brief"]["faces"]]
    assert sorted(roles) == [
        ("clamped", "cylindrical"),
        ("clamped", "cylindrical"),
        ("loaded", "cylindrical"),
    ]


def test_a_version_that_was_not_solved_has_no_stiffness_ratio(
    plate: FormaMechAgentHarness,
) -> None:
    # The search, the part and one version: the second version has no solve left.
    short = FormaMechAgentHarness(
        plate.workspace_root, budget=HarnessBudget(max_fem_solves=3)
    )
    env = short.invoke(
        "design.lighten_part_3d", {**QUICK, "reductions_pct": [25.0, 10.0]}
    )

    assert env.ok, env.error_message
    rows = {c["candidate_id"]: c for c in env.result["candidates"]}
    versions = {v["candidate_id"]: v for v in env.result["lighten"]["versions"]}
    (skipped,) = [n for n, r in rows.items() if r["verdict"] == "SKIPPED"]
    assert "times_softer" not in versions.pop(skipped)
    (solved,) = versions.values()
    assert solved["times_softer"] > 1.0


def test_the_stiffness_ratio_compares_the_two_parts_on_like_meshes(
    plate: FormaMechAgentHarness,
) -> None:
    args = {**QUICK, "reductions_pct": [25.0]}
    alike = plate.invoke("design.lighten_part_3d", args)
    followed = plate.invoke("design.lighten_part_3d", {**args, "peak_check": "auto"})

    assert alike.ok and followed.ok, followed.error_message
    # The leader is checked again on finer meshes, and the part it is compared with is not.
    assert followed.result["candidates"][0]["peak_status"] != "NOT_CHECKED"
    ratios = [
        env.result["lighten"]["versions"][0]["times_softer"]
        for env in (alike, followed)
    ]
    assert ratios[1] == pytest.approx(ratios[0])


def test_more_than_there_is_to_take_is_said(plate: FormaMechAgentHarness) -> None:
    env = plate.invoke(
        "design.lighten_part_3d",
        {**QUICK, "reductions_pct": [70.0, 80.0], "min_wall_mm": 6.0},
    )
    assert env.ok, env.error_message
    how = env.result["lighten"]
    (version,) = how["versions"]
    assert version["removed_pct"] < how["removable_pct"] < 70.0
    assert any("80% less is more than pockets" in note for note in how["notes"])


@pytest.mark.parametrize(
    ("args", "says"),
    [
        ({"keep_faces": ["face-0044"]}, "the part has no face face-0044"),
        ({"keep_faces": ["face-0005"]}, "no flat wall of this part has room"),
        ({"directions": ["x", "y"]}, "no flat wall of this part has room"),
        ({"min_wall_mm": 28.0}, "rim of 28 mm"),
    ],
)
def test_a_part_without_room_for_a_pocket_is_refused(
    plate: FormaMechAgentHarness, args: dict[str, Any], says: str
) -> None:
    env = plate.invoke("design.lighten_part_3d", {**QUICK, **args})
    assert not env.ok and says in (env.error_message or "")
    assert plate.fem_solves_used == 0
    assert not list(plate.workspace_root.rglob("*lighter*"))


def test_a_part_without_a_brief_or_a_cad_file_is_refused(tmp_path: Path) -> None:
    h = FormaMechAgentHarness(tmp_path / "p")
    env = h.invoke("design.lighten_part_3d", {"workspace_dir": "none"})
    assert not env.ok and "cad.import_3d" in (env.error_message or "")
    write_plate(h.workspace_root / "plate.step")
    args = {"workspace_dir": "plate", "step_path": "plate.step", "mesh_size_mm": 20.0}
    assert h.invoke("cad.import_3d", args).ok
    env = h.invoke("design.lighten_part_3d", {"workspace_dir": "plate"})
    assert not env.ok and "cad.set_design_brief_3d" in (env.error_message or "")
