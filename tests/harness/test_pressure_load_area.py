"""A design step that shrinks a loaded face must not shrink the load with it."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("gmsh")

from piginot.certify.candidate_ranking import (  # noqa: E402
    FaceSelectors,
    build_candidate_setup,
    selectors_from_roles,
)
from piginot.certify.part_check import face_areas_mm2, load_note, pressure_for  # noqa: E402
from piginot.geometry.mesh3d import make_brick_tet4_mesh  # noqa: E402
from piginot.harness import FormaMechAgentHarness, HarnessBudget  # noqa: E402

PRESSURE = 2.0
QUICK: dict[str, Any] = {"held_out": False, "peak_check": "never"}


def _bar(path: Path, height: float) -> None:
    """A bar 40 mm long and 10 mm wide, as a STEP file."""
    import gmsh  # type: ignore[import-untyped]

    gmsh.initialize([], readConfigFiles=False, interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("bar")
        gmsh.model.occ.addBox(0.0, 0.0, 0.0, 40.0, 10.0, height)
        gmsh.model.occ.synchronize()
        gmsh.write(str(path))
    finally:
        gmsh.finalize()


def test_a_pressure_is_raised_only_where_the_face_got_smaller() -> None:
    assert pressure_for(2.0, 60.0, 50.0) == pytest.approx(2.4)
    assert pressure_for(2.0, 60.0, 70.0) == 2.0
    # What another mesh of the same face differs by.
    assert pressure_for(2.0, 60.0, 59.9) == 2.0
    assert load_note("the face", 60.0, 59.9, 2.0, 2.0) == ""

    smaller = load_note("the face", 60.0, 50.0, 2.0, 2.4)
    assert "17% smaller" in smaller and "same 120 N" in smaller and "100 N" in smaller
    larger = load_note("the face", 60.0, 70.0, 2.0, 2.0)
    assert "17% larger" in larger and "140 N instead of 120 N" in larger


def test_a_smaller_part_matched_by_its_sides_carries_the_same_force() -> None:
    before = make_brick_tet4_mesh(20.0, 10.0, 6.0, nx=2, ny=2, nz=2)
    after = make_brick_tet4_mesh(20.0, 10.0, 5.0, nx=2, ny=2, nz=2)
    roles = [
        {"face_tag": "x_min", "role": "clamped"},
        {"face_tag": "x_max", "role": "loaded", "pressure_mpa": PRESSURE},
    ]
    bbox = {side: [side] for side in ("x_min", "x_max")}

    selectors = selectors_from_roles(roles, bbox, face_areas=face_areas_mm2(before))
    again = FaceSelectors.from_document(selectors.document())
    setup = build_candidate_setup(after, bbox, again)

    (traction,) = setup.traction_bcs
    assert traction.traction_mpa[0] == pytest.approx(-PRESSURE * 60.0 / 50.0)
    (note,) = setup.notes
    assert "x_max side is 17% smaller" in note and "120 N" in note
    assert build_candidate_setup(before, bbox, again).notes == ()


def test_a_thinner_version_is_judged_with_the_whole_load_and_says_so(
    tmp_path: Path,
) -> None:
    h = FormaMechAgentHarness(
        tmp_path / "p",
        budget=HarnessBudget(max_fem_solves=30, max_call_wall_time_s=900.0),
    )
    _bar(h.workspace_root / "bar.step", 6.0)
    _bar(h.workspace_root / "thin.step", 5.0)

    def call(capability: str, **args: Any) -> dict[str, Any]:
        env = h.invoke(capability, args)
        assert env.ok, env.error_message
        return dict(env.result or {})

    call("cad.import_3d", workspace_dir="bar", step_path="bar.step", mesh_size_mm=5.0)
    faces = call("cad.list_faces_3d", workspace_dir="bar")["faces"]
    ends = sorted(
        (f for f in faces if f["area_mm2"] == pytest.approx(60.0)),
        key=lambda f: f["centroid_mm"][0],
    )
    call(
        "cad.set_design_brief_3d",
        workspace_dir="bar",
        faces=[
            {"face_tag": ends[0]["face_tag"], "role": "clamped"},
            {
                "face_tag": ends[1]["face_tag"],
                "role": "loaded",
                "pressure_mpa": PRESSURE,
            },
        ],
        material={"preset": "steel-s355"},
    )

    ranked = call(
        "design.rank_candidates_3d",
        workspace_dir="bar",
        step_paths=["thin.step"],
        mesh_size_mm=5.0,
        **QUICK,
    )
    rows = {c["candidate_id"]: c for c in ranked["candidates"]}
    (said,) = [r for r in rows["step-thin"]["reasons"] if "smaller" in r]
    assert "17% smaller" in said and "2.4 MPa" in said and "same 120 N" in said
    assert f"step-thin: {said}" in ranked["warnings"]
    assert not any("smaller" in r for r in rows["current"]["reasons"])

    taken = call(
        "design.adopt_candidate_3d", workspace_dir="bar", candidate_id="step-thin"
    )
    assert taken["warnings"] == [said]
    (load,) = [f for f in taken["brief"]["faces"] if f["role"] == "loaded"]
    assert load["pressure_mpa"] == pytest.approx(2.4)

    # A file that the user changed keeps the pressure as stated, and the call says what
    # that does to the force.
    changed = call(
        "cad.import_3d", workspace_dir="bar", step_path="thin.step", mesh_size_mm=5.0
    )["brief"]
    (load,) = [f for f in changed["brief"]["faces"] if f["role"] == "loaded"]
    assert load["pressure_mpa"] == PRESSURE
    (warned,) = changed["warnings"]
    assert "100 N instead of 120 N" in warned
