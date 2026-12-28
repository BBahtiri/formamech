"""Parts of which the file holds only the skin: STL, and STEP faces without a solid."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from piginot.cad._errors import CadImportError
from piginot.cad.importing_3d import import_cad_3d
from piginot.cad.skin_3d import Skin3D, faces_of_skin, fill_skin, read_stl
from piginot.certify.peak_stress_3d import finer_from_step
from piginot.contracts import Unit
from piginot.geometry.mesh3d import CellType3D
from piginot.harness import FormaMechAgentHarness, HarnessBudget
from piginot.mcp_server import FormaMechMcpServer
from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace

FloatArray = NDArray[np.float64]


def ring(
    outer: float = 12.0, inner: float = 5.0, height: float = 8.0, n: int = 48
) -> FloatArray:
    """Triangles (m, 3, 3) around a thick ring that stands on z = 0, normals outwards."""
    turn = np.linspace(0.0, 2.0 * math.pi, n + 1)
    way = np.stack((np.cos(turn), np.sin(turn)), axis=1)

    def at(radius: float, z: float) -> FloatArray:
        return np.column_stack((radius * way, np.full(n + 1, z)))

    def band(a: FloatArray, b: FloatArray) -> list[FloatArray]:
        return [
            np.stack((a[:-1], a[1:], b[1:]), axis=1),
            np.stack((a[:-1], b[1:], b[:-1]), axis=1),
        ]

    low_out, low_in = at(outer, 0.0), at(inner, 0.0)
    top_out, top_in = at(outer, height), at(inner, height)
    return np.concatenate(
        band(low_out, top_out)
        + band(top_out, top_in)
        + band(top_in, low_in)
        + band(low_in, low_out)
    )


def write_stl(path: Path, corners: FloatArray, *, text: bool = False) -> Path:
    if text:
        lines = ["solid part"]
        for triangle in corners:
            lines += ["facet normal 0 0 0", "outer loop"]
            lines += [f"vertex {x:.9g} {y:.9g} {z:.9g}" for x, y, z in triangle]
            lines += ["endloop", "endfacet"]
        path.write_text("\n".join([*lines, "endsolid part"]), encoding="utf-8")
        return path
    record = np.dtype([("normal", "<f4", 3), ("at", "<f4", (3, 3)), ("rest", "<u2")])
    out = np.zeros(len(corners), dtype=record)
    out["at"] = corners
    # A binary file may start with the word that text files start with.
    path.write_bytes(
        b"solid".ljust(80, b" ") + len(out).to_bytes(4, "little") + out.tobytes()
    )
    return path


def ring_volume(n: int = 48) -> float:
    return 0.5 * n * math.sin(2.0 * math.pi / n) * (12.0**2 - 5.0**2) * 8.0


def test_text_and_binary_stl_give_the_same_closed_skin(tmp_path: Path) -> None:
    text = read_stl(write_stl(tmp_path / "a.stl", ring(), text=True))
    binary = read_stl(write_stl(tmp_path / "b.stl", ring()))
    assert len(text.triangles) == len(binary.triangles) == 8 * 48
    assert text.open_edges == binary.open_edges == 0
    assert text.volume_mm3 == pytest.approx(ring_volume(), rel=1e-5)
    assert binary.volume_mm3 == pytest.approx(ring_volume(), rel=1e-5)
    in_metres = read_stl(tmp_path / "b.stl", Unit.M)
    assert in_metres.volume_mm3 == pytest.approx(1e9 * ring_volume(), rel=1e-5)


def test_what_is_not_stl_is_refused(tmp_path: Path) -> None:
    for name, content in (
        ("cut.stl", write_stl(tmp_path / "x.stl", ring()).read_bytes()[:-7]),
        ("words.stl", b"solid part\nvertex 1 2 three\n"),
        ("empty.stl", b"solid part\nendsolid part\n"),
        ("other.stl", b"\x00" * 200),
    ):
        path = tmp_path / name
        path.write_bytes(content)
        with pytest.raises(CadImportError, match="format"):
            read_stl(path)


def test_triangles_that_face_the_wrong_way_are_turned() -> None:
    corners = ring()
    some = np.random.default_rng(1).random(len(corners)) < 0.4
    corners[some] = corners[some][:, ::-1]
    assert Skin3D.of(corners).volume_mm3 == pytest.approx(ring_volume(), rel=1e-9)
    assert Skin3D.of(ring()[:, ::-1]).volume_mm3 == pytest.approx(ring_volume())


def test_a_cavity_stays_a_cavity() -> None:
    small = 0.2 * (ring() - (0.0, 0.0, 4.0)) + (8.5, 0.0, 4.0)
    skin = Skin3D.of(np.concatenate((ring(), small[:, ::-1])))
    assert skin.volume_mm3 == pytest.approx(ring_volume() * (1.0 - 0.2**3), rel=1e-9)


def test_round_and_flat_faces_are_found() -> None:
    skin = Skin3D.of(ring())
    number, faces = faces_of_skin(skin)
    assert [f.noun for f in faces] == ["hole", "round", "flat", "flat"]
    assert [f.kind for f in faces] == ["cylindrical"] * 2 + ["planar"] * 2
    hole = faces[0]
    assert hole.radius_mm == pytest.approx(5.0, rel=1e-6)
    assert hole.axis == pytest.approx((0.0, 0.0, 1.0))
    assert hole.label == "hole 10 mm"
    areas = np.bincount(number, weights=skin.areas)
    flat = [a for a, f in zip(areas, faces, strict=True) if f.kind == "planar"]
    assert flat == pytest.approx([ring_volume() / 8.0] * 2)


def test_the_faces_do_not_depend_on_the_order_of_the_triangles() -> None:
    corners = ring()
    mixed = corners[np.random.default_rng(2).permutation(len(corners))]
    one, other = (
        faces_of_skin(Skin3D.of(corners))[1],
        faces_of_skin(Skin3D.of(mixed))[1],
    )
    assert [f.label for f in one] == [f.label for f in other]


def test_an_stl_part_is_filled_and_its_faces_have_names(tmp_path: Path) -> None:
    pytest.importorskip("pytetwild")
    part = import_cad_3d(
        write_stl(tmp_path / "ring.stl", ring()),
        mesh_size_mm=3.0,
        element_type=CellType3D.TET10,
        poisson_ratio=0.3,
    )
    assert part.source_format == "stl"
    assert part.mesh.cell_type is CellType3D.TET10
    assert part.volume_mm3 == pytest.approx(ring_volume(), rel=0.03)
    named = {f.name: f for f in part.faces}
    assert set(named) == {"hole-1", "round-1", "flat-1", "flat-2"}
    assert named["hole-1"].source_label == "hole 10 mm"
    assert named["hole-1"].area_mm2 == pytest.approx(2 * math.pi * 5 * 8, rel=0.05)
    assert named["flat-1"].normal_mm[2] == pytest.approx(-1.0, abs=1e-3)
    assert named["flat-2"].normal_mm[2] == pytest.approx(1.0, abs=1e-3)
    tagged = [i for tags in part.mesh.semantic_face_tags.values() for i in tags]
    assert sorted(tagged) == list(range(len(part.mesh.surface_triangles)))
    assert "only the skin" in part.notes[0]
    assert part.summary_document()["notes"] == list(part.notes)


def test_small_gaps_are_closed_and_said() -> None:
    pytest.importorskip("pytetwild")
    filled = fill_skin(Skin3D.of(np.delete(ring(), [3, 200], axis=0)), 3.0)
    whole = Skin3D(filled.nodes, filled.surface)
    assert whole.open_edges == 0
    assert whole.volume_mm3 == pytest.approx(ring_volume(), rel=0.03)
    assert any("open edges" in note for note in filled.notes)


def test_a_skin_of_another_part_is_refused() -> None:
    pytest.importorskip("pytetwild")
    corners = ring()
    top_open = corners[~np.all(corners[:, :, 2] == 8.0, axis=1)]
    with pytest.raises(CadImportError, match="do not close"):
        fill_skin(Skin3D.of(top_open), 3.0)
    with pytest.raises(CadImportError, match="2 separate parts"):
        fill_skin(Skin3D.of(np.concatenate((corners, corners + (40.0, 0, 0)))), 3.0)


def shell_step(folder: Path) -> Path:
    """A STEP file with the faces of a block with a hole, and no solid."""
    gmsh = pytest.importorskip("gmsh")
    path = folder / "shell.step"
    gmsh.initialize([], readConfigFiles=False, interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("shell")
        box = gmsh.model.occ.addBox(0, 0, 0, 30, 20, 8)
        bore = gmsh.model.occ.addCylinder(10, 10, -1, 0, 0, 10, 4)
        gmsh.model.occ.cut([(3, box)], [(3, bore)])
        gmsh.model.occ.synchronize()
        gmsh.model.occ.remove(gmsh.model.getEntities(3))
        gmsh.model.occ.synchronize()
        gmsh.write(str(path))
    finally:
        gmsh.finalize()
    return path


def test_a_step_file_with_faces_but_no_solid_is_filled(tmp_path: Path) -> None:
    pytest.importorskip("pytetwild")
    path = shell_step(tmp_path)
    part = import_cad_3d(path, mesh_size_mm=4.0, element_type=CellType3D.TET4)
    assert part.source_format == "step"
    assert part.volume_mm3 == pytest.approx(30 * 20 * 8 - math.pi * 16 * 8, rel=0.03)
    kinds = sorted(f.kind for f in part.faces)
    assert kinds == ["cylindrical"] + ["planar"] * 6
    assert part.notes


def test_a_filled_part_has_no_cad_file_to_change(tmp_path: Path) -> None:
    pytest.importorskip("pytetwild")
    ws = Workbench3DWorkspace(tmp_path / "part")
    ws.import_step_path(shell_step(tmp_path), mesh_size_mm=4.0)
    assert (ws.geometry_dir / "shell.step").is_file()
    assert ws.step_file() is None


def test_a_filled_part_is_never_said_to_be_meshed_finer(tmp_path: Path) -> None:
    # The same mesh twice would make its peak stress look as if it held.
    pytest.importorskip("pytetwild")
    path = shell_step(tmp_path)
    part = import_cad_3d(path, mesh_size_mm=4.0, element_type=CellType3D.TET4)
    assert part.is_filled_skin
    with pytest.raises(CadImportError, match="elements of one size"):
        import_cad_3d(path, mesh_size_mm=4.0, finer_at=((10.0, 10.0, 4.0, 1.0),))
    assert finer_from_step(path, part.mesh, mesh_size_mm=4.0) is None


def test_the_harness_imports_an_stl_and_its_holes_carry_the_brief(
    tmp_path: Path,
) -> None:
    pytest.importorskip("pytetwild")
    root = tmp_path / "project"
    root.mkdir()
    write_stl(root / "ring.stl", 0.1 * ring())
    harness = FormaMechAgentHarness(root, budget=HarnessBudget(max_fem_solves=2))
    part = harness.invoke(
        "cad.import_3d",
        {"step_path": "ring.stl", "stl_unit": "cm", "mesh_size_mm": 4.0},
    )
    assert part.ok, part.error_message
    assert part.result["face_tags"] == ["flat-1", "flat-2", "hole-1", "round-1"]
    assert "only the skin" in part.result["notes"][0]
    faces = harness.invoke("cad.list_faces_3d", {}).result["faces"]
    assert {f["face_tag"]: f.get("label") for f in faces}["hole-1"] == "hole 10 mm"
    brief = harness.invoke(
        "cad.set_design_brief_3d",
        {
            "faces": [
                {"face_tag": "round-1", "role": "clamped"},
                {"face_tag": "hole-1", "role": "loaded", "force_n": [0, 0, -500]},
            ],
            "material": {"preset": "steel-s355"},
            "safety_factor_target": 1.5,
        },
    )
    assert brief.ok, brief.error_message
    solved = harness.invoke("fem.solve_3d_solid", {})
    assert solved.ok, solved.error_message


def test_without_the_extra_the_import_says_what_to_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    with pytest.raises(CadImportError, match=r"formamech\[cad-skin\]"):
        import_cad_3d(write_stl(tmp_path / "ring.stl", ring()))


def test_an_agent_over_mcp_gives_the_unit_and_reads_the_notes(tmp_path: Path) -> None:
    pytest.importorskip("pytetwild")
    write_stl(tmp_path / "ring.stl", 0.1 * ring())
    server = FormaMechMcpServer(tmp_path, max_dof_limit=50_000, max_fem_solves=1)
    part = server.call_tool(
        "import_cad_part",
        {
            "workspace_dir": "ring",
            "step_path": "ring.stl",
            "stl_unit": "cm",
            "mesh_size_mm": 4.0,
        },
    )
    assert part["face_tags"] == ["flat-1", "flat-2", "hole-1", "round-1"]
    assert "only the skin" in part["notes"][0]


def test_a_mesh_that_takes_too_long_is_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("pytetwild")
    monkeypatch.setattr("piginot.cad.skin_3d._LONGEST_S", 0.01)
    with pytest.raises(CadImportError, match="larger mesh_size_mm"):
        import_cad_3d(write_stl(tmp_path / "ring.stl", ring()), mesh_size_mm=2.0)
