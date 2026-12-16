"""Design brief of a 3D part: faces, loads, material, and what they set in the workspace."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from piginot.ui.workbench_3d import Workbench3DWorkspace
from piginot.ui.workbench_3d.brief_3d import (
    BRIEF_FILENAME,
    MATERIAL_PRESETS,
    BriefError,
    DesignBrief3D,
    FaceRole,
    MaterialBrief,
    apply_design_brief,
    brief_in_sync,
    brief_status,
    derive_tractions_mpa,
    describe_faces,
    load_design_brief,
)


@pytest.fixture(scope="module")
def box(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("brief") / "ws"
    Workbench3DWorkspace(root).import_sample_box(
        lx=20.0, ly=8.0, lz=8.0, mesh_size_mm=8.0
    )
    return root


def _brief(
    ws: Workbench3DWorkspace, *faces: FaceRole, sf: float = 1.5
) -> DesignBrief3D:
    preview = ws.load_preview()
    assert preview is not None
    return DesignBrief3D(
        geometry_id=str(preview["geometry_id"]),
        faces=faces,
        material=MaterialBrief.from_document({"preset": "steel-s355"}),
        safety_factor_target=sf,
    )


def _cantilever(ws: Workbench3DWorkspace) -> DesignBrief3D:
    return _brief(
        ws,
        FaceRole("face-0001", "clamped"),
        FaceRole("face-0002", "loaded", force_n=(0.0, 0.0, -500.0)),
    )


def test_presets_are_complete_and_sane() -> None:
    assert {"aluminium-6061-t6", "steel-s355"} <= set(MATERIAL_PRESETS)
    for key, p in MATERIAL_PRESETS.items():
        assert float(p["youngs_modulus_mpa"]) > 1000.0, key
        assert 0.0 <= float(p["poisson_ratio"]) < 0.49, key
        assert float(p["allowable_von_mises_mpa"]) > 0.0, key


def test_material_from_preset_with_overrides_and_errors() -> None:
    steel = MaterialBrief.from_document({"preset": "steel-s355"})
    assert steel.allowable_von_mises_mpa == 355.0
    # The allowable is the person's decision: an override wins over the preset's yield.
    derated = MaterialBrief.from_document(
        {"preset": "steel-s355", "allowable_von_mises_mpa": 200.0}
    )
    assert derated.allowable_von_mises_mpa == 200.0
    assert derated.youngs_modulus_mpa == steel.youngs_modulus_mpa
    with pytest.raises(BriefError, match="unknown material preset"):
        MaterialBrief.from_document({"preset": "unobtainium"})
    with pytest.raises(BriefError, match="allowable_von_mises_mpa"):
        MaterialBrief.from_document(
            {"youngs_modulus_mpa": 70000.0, "poisson_ratio": 0.3}
        )
    with pytest.raises(BriefError):
        MaterialBrief.from_document(
            {
                "youngs_modulus_mpa": -1.0,
                "poisson_ratio": 0.3,
                "allowable_von_mises_mpa": 100.0,
            }
        )


@pytest.mark.parametrize(
    "faces",
    [
        (FaceRole("face-0002", "loaded", force_n=(0.0, 0.0, -1.0)),),
        (FaceRole("face-0001", "clamped"),),
        (
            FaceRole("face-0001", "clamped"),
            FaceRole("face-0001", "loaded", force_n=(0.0, 0.0, -1.0)),
        ),
    ],
)
def test_brief_needs_one_clamp_one_load_and_no_repeats(
    box: Path, faces: tuple[FaceRole, ...]
) -> None:
    with pytest.raises(BriefError):
        _brief(Workbench3DWorkspace(box), *faces)


def test_face_role_refuses_ambiguous_loads() -> None:
    with pytest.raises(BriefError, match="exactly one"):
        FaceRole("f", "loaded", force_n=(0.0, 0.0, 1.0), pressure_mpa=1.0)
    with pytest.raises(BriefError, match="exactly one"):
        FaceRole("f", "loaded")
    with pytest.raises(BriefError, match="cannot also carry a load"):
        FaceRole("f", "clamped", pressure_mpa=1.0)
    with pytest.raises(BriefError, match="role must be"):
        FaceRole("f", "welded")
    with pytest.raises(BriefError, match="finite"):
        FaceRole("f", "loaded", force_n=(float("nan"), 0.0, 0.0))
    with pytest.raises(BriefError, match="three numbers"):
        FaceRole.from_document({"face_tag": "f", "role": "loaded", "force_n": [1, 2]})


def test_safety_factor_target_is_bounded(box: Path) -> None:
    ws = Workbench3DWorkspace(box)
    for sf in (0.9, 21.0, float("nan")):
        with pytest.raises(BriefError, match="between 1 and 20"):
            _brief(
                ws,
                FaceRole("face-0001", "clamped"),
                FaceRole("face-0002", "loaded", force_n=(0.0, 0.0, -1.0)),
                sf=sf,
            )


def test_a_force_is_spread_over_its_face_and_a_pressure_pushes_in(box: Path) -> None:
    ws = Workbench3DWorkspace(box)
    # face-0002 is the 8 x 8 mm end at x_max (area 64 mm^2), outward normal +x.
    out = derive_tractions_mpa(
        ws,
        (
            FaceRole("face-0002", "loaded", force_n=(0.0, 0.0, -640.0)),
            FaceRole("face-0001", "loaded", pressure_mpa=2.0),
        ),
    )
    assert out["face-0002"] == pytest.approx((0.0, 0.0, -10.0))
    # face-0001 looks along -x; a positive pressure pushes into the part, i.e. along +x.
    assert out["face-0001"] == pytest.approx((2.0, 0.0, 0.0), abs=1e-9)


def test_applying_a_brief_sets_the_workspace_faces_and_writes_the_file(
    box: Path, tmp_path: Path
) -> None:
    ws = Workbench3DWorkspace(tmp_path / "w")
    ws.import_sample_box(lx=20.0, ly=8.0, lz=8.0, mesh_size_mm=8.0)
    doc = apply_design_brief(ws, _cantilever(ws))
    assert (ws.root / BRIEF_FILENAME).is_file()
    assert doc["derived_tractions_mpa"]["face-0002"] == pytest.approx(
        [0.0, 0.0, -500.0 / 64.0]
    )
    assert doc["brief_sha256"] == _cantilever(ws).brief_sha256

    state = ws.load_state()
    assert state is not None
    kinds = {a["face_tag"]: a["kind"] for a in state["assignments"]}
    assert kinds["face-0001"] == "fixed"
    assert kinds["face-0002"] == "traction"
    assert sum(1 for k in kinds.values() if k == "traction_free") == 4

    # What the solver will use is exactly what the brief says.
    dirichlet, traction = ws.boundary_conditions()
    assert [bc.face_tags for bc in dirichlet] == [("face-0001",)]
    assert traction[0].face_tags == ("face-0002",)
    assert traction[0].traction_mpa == pytest.approx((0.0, 0.0, -500.0 / 64.0))

    loaded = load_design_brief(ws)
    assert loaded is not None
    assert loaded[0] == _cantilever(ws)
    assert brief_status(ws) == {
        "status": "present",
        "brief_sha256": doc["brief_sha256"],
    }
    assert brief_in_sync(ws, doc)


def test_unknown_faces_and_foreign_geometry_are_refused_not_guessed(
    tmp_path: Path,
) -> None:
    ws = Workbench3DWorkspace(tmp_path / "w")
    ws.import_sample_box(lx=20.0, ly=8.0, lz=8.0, mesh_size_mm=8.0)
    with pytest.raises(BriefError, match="unknown face"):
        apply_design_brief(
            ws,
            _brief(
                ws,
                FaceRole("face-0001", "clamped"),
                FaceRole("face-0099", "loaded", force_n=(0.0, 0.0, -1.0)),
            ),
        )
    foreign = DesignBrief3D(
        geometry_id="not-this-part",
        faces=_cantilever(ws).faces,
        material=MaterialBrief.from_document({"preset": "steel-s355"}),
    )
    with pytest.raises(BriefError, match="different geometry"):
        apply_design_brief(ws, foreign)
    # Nothing was written for a refused brief.
    assert not (ws.root / BRIEF_FILENAME).exists()


def test_a_brief_goes_stale_when_the_geometry_changes_and_drifts_when_faces_do(
    tmp_path: Path,
) -> None:
    ws = Workbench3DWorkspace(tmp_path / "w")
    assert brief_status(ws) == {"status": "missing"}
    ws.import_sample_box(lx=20.0, ly=8.0, lz=8.0, mesh_size_mm=8.0)
    doc = apply_design_brief(ws, _cantilever(ws))

    # Another surface edits the face assignments: the brief no longer describes what is solved.
    state = json.loads(ws.state_path.read_text())
    state["draft_revision"] = "0" * 16
    ws.state_path.write_text(json.dumps(state))
    assert not brief_in_sync(ws, doc)
    assert brief_status(ws)["status"] == "drifted"

    # A different part in the same workspace: the brief belongs to the earlier one.
    ws.import_sample_box(lx=30.0, ly=8.0, lz=8.0, mesh_size_mm=8.0)
    assert load_design_brief(ws) is None
    assert brief_status(ws)["status"] == "stale"


def test_describe_faces_names_what_a_person_can_recognise(box: Path) -> None:
    rows = describe_faces(Workbench3DWorkspace(box))
    assert len(rows) == 6
    end = next(r for r in rows if r["face_tag"] == "face-0002")
    assert end["kind"] == "planar"
    assert end["area_mm2"] == pytest.approx(64.0)
    assert end["normal_mm"] == pytest.approx([1.0, 0.0, 0.0])
    assert "x_max" in end["bbox_sides"]
    assert all(r["role"] == "free" for r in rows)


def test_a_pin_or_roller_holds_only_its_directions(tmp_path: Path) -> None:
    ws = Workbench3DWorkspace(tmp_path / "w")
    ws.import_sample_box(lx=20.0, ly=8.0, lz=8.0, mesh_size_mm=8.0)
    brief = _brief(
        ws,
        FaceRole("face-0001", "clamped"),
        FaceRole("face-0002", "supported", fixed=("z", "y")),
        FaceRole("face-0003", "loaded", force_n=(0.0, 0.0, -100.0)),
    )
    faces = brief.document()["faces"]
    assert faces[1]["fixed"] == ["y", "z"]
    # Clamped and loaded faces carry no "fixed" key, so earlier briefs keep their hash.
    assert "fixed" not in faces[0] and "fixed" not in faces[2]
    assert DesignBrief3D.from_document(brief.document()) == brief

    apply_design_brief(ws, brief)
    dirichlet, _ = ws.boundary_conditions()
    held = {bc.face_tags[0]: bc.components for bc in dirichlet}
    assert held == {"face-0001": ("x", "y", "z"), "face-0002": ("y", "z")}

    with pytest.raises(BriefError, match="directions it holds"):
        FaceRole("f", "supported")
    with pytest.raises(BriefError, match="mark it clamped"):
        FaceRole("f", "supported", fixed=("x", "y", "z"))
    with pytest.raises(BriefError, match="only a supported face"):
        FaceRole("f", "clamped", fixed=("z",))
    with pytest.raises(BriefError, match="cannot also carry a load"):
        FaceRole("f", "supported", fixed=("z",), pressure_mpa=1.0)
    with pytest.raises(BriefError, match="only name x, y and z"):
        FaceRole.from_document(
            {"face_tag": "f", "role": "supported", "fixed": ["z", "w"]}
        )
    # A roller alone is enough to state the brief; whether it holds the part is the solver's call.
    assert _brief(
        ws,
        FaceRole("face-0002", "supported", fixed=("z",)),
        FaceRole("face-0003", "loaded", pressure_mpa=1.0),
    )
