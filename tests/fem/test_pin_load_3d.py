"""A pin or bolt in a hole: where its force goes, and how long the hole lasts."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from piginot.certify.part_check import (
    face_areas_mm2,
    neo_hookean_material_spec,
    rotate_tractions,
    turn_axis_for,
)
from piginot.fem.backend_3d import (
    DirichletBC3D,
    FemRequest3D,
    TractionBC3D,
    assemble_surface_tractions_3d,
)
from piginot.fem.part_family_3d import NotOfTheFamilyError, PartFamily, PartMembers
from piginot.fem.pin_load_3d import pin_axis, pin_loads
from piginot.geometry.mesh3d import CanonicalMesh3D
from piginot.harness import FormaMechAgentHarness, HarnessBudget
from piginot.stateful.crack_fatigue import GrowthLaw
from piginot.stateful.pin_life_3d import PinLife
from piginot.ui.workbench_3d.brief_3d import BriefError, FaceRole
from piginot.ui.workbench_3d.state_3d import Workbench3DWorkspace
from tests.plate_step import write_plate

FORCE_N = 12_000.0
MATERIAL = {"preset": "aluminium-7075-t6"}


@pytest.fixture(scope="module")
def plate(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    root = tmp_path_factory.mktemp("pin")
    write_plate(root / "uploads" / "plate.step")
    h = FormaMechAgentHarness(root, budget=HarnessBudget(max_fem_solves=40))
    done = h.invoke(
        "cad.import_3d",
        {
            "step_path": "uploads/plate.step",
            "workspace_dir": "plate",
            "mesh_size_mm": 9.0,
        },
    )
    assert done.ok, done.error_message
    listed = h.invoke("cad.list_faces_3d", {"workspace_dir": "plate"})
    faces = dict(listed.result)["faces"]
    bore = next(
        f["face_tag"]
        for f in faces
        if f["kind"] == "cylindrical" and f["centroid_mm"][0] > 90.0
    )
    left = next(f["face_tag"] for f in faces if f["centroid_mm"][0] < 0.1)
    mesh = Workbench3DWorkspace(root / "plate").load_mesh()
    assert mesh is not None
    return {"h": h, "bore": bore, "left": left, "mesh": mesh}


def _area_and_normal(mesh: CanonicalMesh3D, k: int) -> tuple[float, np.ndarray]:
    a, b, c = (np.asarray(mesh.nodes[i]) for i in mesh.surface_triangles[k])
    cross = np.cross(b - a, c - a)
    size = float(np.linalg.norm(cross))
    return 0.5 * size, cross / size


def _bore_load(plate: dict[str, Any], *, pin: bool = True) -> TractionBC3D:
    mesh = plate["mesh"]
    ids = mesh.semantic_face_tags[plate["bore"]]
    area = sum(_area_and_normal(mesh, k)[0] for k in ids)
    return TractionBC3D("load", (plate["bore"],), (FORCE_N / area, 0.0, 0.0), pin=pin)


def test_a_pin_gives_its_force_on_the_side_that_it_presses(
    plate: dict[str, Any],
) -> None:
    mesh = plate["mesh"]
    bc = _bore_load(plate)
    (pushed,) = pin_loads(mesh, (bc,))
    total = sum(_area_and_normal(mesh, k)[0] * t for k, t in pushed[0].items())
    assert total == pytest.approx([FORCE_N, 0.0, 0.0], abs=1.0e-6)
    # The far wall, at +x of the hole's middle, is pressed. The near one is let go.
    at = {
        k: float(np.mean([mesh.nodes[i][0] for i in mesh.surface_triangles[k]]))
        for k in pushed[0]
    }
    pressed = sum(np.linalg.norm(t) for k, t in pushed[0].items() if at[k] > 108.0)
    let_go = sum(np.linalg.norm(t) for k, t in pushed[0].items() if at[k] < 102.0)
    assert let_go < 0.05 * pressed
    nodal = assemble_surface_tractions_3d(mesh, (bc,)).reshape(-1, 3)
    assert nodal.sum(axis=0) == pytest.approx([FORCE_N, 0.0, 0.0], abs=1.0e-6)


def test_a_load_without_a_pin_is_as_before(plate: dict[str, Any]) -> None:
    even = _bore_load(plate, pin=False)
    assert "pin" not in even.document()
    assert _bore_load(plate).document()["pin"] is True
    assert pin_loads(plate["mesh"], (even,)) == []


def test_a_force_that_no_pin_can_give_is_refused(plate: dict[str, Any]) -> None:
    pulled = TractionBC3D("load", (plate["left"],), (-1.0, 0.0, 0.0), pin=True)
    with pytest.raises(ValueError, match="cannot push"):
        pin_loads(plate["mesh"], (pulled,))


def test_a_pin_load_is_turned_around_its_hole(plate: dict[str, Any]) -> None:
    mesh = plate["mesh"]
    bc = _bore_load(plate)
    axis = pin_axis(mesh, (bc,))
    assert axis is not None
    assert abs(axis[0]) < 0.02 and np.linalg.norm(axis) == pytest.approx(1.0)
    # Far around the hole a pin still gives the force. Tipped along the hole it cannot.
    around = turn_axis_for(mesh, (bc,), face_areas_mm2(mesh))
    assert around == pytest.approx(axis)
    assert pin_loads(mesh, rotate_tractions((bc,), around, 45.0))
    along = np.cross(axis, (1.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="left over"):
        pin_loads(mesh, rotate_tractions((bc,), along, 45.0))
    # A flat face has no axis to turn about.
    flat = TractionBC3D("load", (plate["left"],), (1.0, 0.0, 0.0), pin=True)
    assert pin_axis(mesh, (flat,)) is None


def test_a_learned_family_turns_a_pin_load_only_around_its_hole(
    plate: dict[str, Any],
) -> None:
    mesh = plate["mesh"]
    base = FemRequest3D(
        request_id="pinned",
        mesh=mesh,
        material=neo_hookean_material_spec(70_000.0, 0.33),
        dirichlet_bcs=(
            DirichletBC3D("clamp", (plate["left"],), ("x", "y", "z"), (0.0, 0.0, 0.0)),
        ),
        traction_bcs=(_bore_load(plate),),
    )
    members = PartMembers(base, PartFamily(proportions=0.0))
    assert len(members.tilts) == 1
    far = np.ones(members.numbers)
    member = members.member(far, "far")
    assert pin_loads(mesh, member.traction_bcs)
    assert members.place_of(member) == pytest.approx(far)
    axis = pin_axis(mesh, base.traction_bcs)
    assert axis is not None
    tipped = rotate_tractions(base.traction_bcs, np.cross(axis, (1.0, 0.0, 0.0)), 8.0)
    with pytest.raises(NotOfTheFamilyError):
        members.place_of(members.loaded("tipped", tractions_mpa=_by_tag(tipped)))


def _by_tag(loads: tuple[TractionBC3D, ...]) -> dict[str, tuple[float, ...]]:
    return {tag: bc.traction_mpa for bc in loads for tag in bc.face_tags}


def test_only_a_force_can_come_from_a_pin() -> None:
    with pytest.raises(BriefError, match="pin load"):
        FaceRole("face-0001", "loaded", pressure_mpa=2.0, pin=True)
    with pytest.raises(BriefError, match="pin load"):
        FaceRole("face-0001", "clamped", pin=True)
    plain = FaceRole("face-0001", "loaded", force_n=(1.0, 0.0, 0.0))
    assert "pin" not in plain.document()
    pinned = FaceRole.from_document({**plain.document(), "pin": True})
    assert pinned.document()["pin"] is True


def test_the_crack_lasts_shorter_with_more_load() -> None:
    radii = np.geomspace(0.127, 4.0, 40)
    crack = PinLife(
        face_tag="face-0001",
        xyz_mm=(0.0, 0.0, 0.0),
        normal=(0.0, 1.0, 0.0),
        stress_mpa=200.0,
        on_pin_mpa=200.0,
        radii_mm=radii,
        intensity=2.0 * 200.0 * np.sqrt(radii / math.pi / 1000.0),
        law=GrowthLaw(1.0e-8, 3.0, 0.7),
        load_ratio=0.0,
    )
    assert crack.cycles(1.2) < crack.cycles() < crack.cycles(0.8)
    assert math.isinf(crack.cycles(0.05))
    factor = crack.factor_for(10.0 * crack.cycles())
    assert factor < 1.0
    assert crack.cycles(factor) == pytest.approx(10.0 * crack.cycles(), rel=1.0e-3)


@pytest.mark.parametrize("load_ratio", [0.05, -1.0])
def test_the_check_counts_a_rubbed_hole_by_its_crack(
    plate: dict[str, Any], load_ratio: float
) -> None:
    h = plate["h"]
    brief = {
        "workspace_dir": "plate",
        "faces": [
            {"face_tag": plate["left"], "role": "clamped"},
            {
                "face_tag": plate["bore"],
                "role": "loaded",
                "force_n": [FORCE_N, 0.0, 0.0],
                "pin": True,
            },
        ],
        "material": MATERIAL,
        "load_cycles": {"planned_cycles": 1.0e6, "load_ratio": load_ratio},
        "safety_factor_target": 1.0,
    }
    set_to = h.invoke("cad.set_design_brief_3d", brief)
    assert set_to.ok, set_to.error_message
    checked = h.invoke(
        "certify.check_part_3d",
        {
            "workspace_dir": "plate",
            "held_out": False,
            "peak_check": "never",
            "sensitivities": "never",
        },
    )
    assert checked.ok, checked.error_message
    report = dict(checked.result)
    (nominal,) = report["scenarios"]
    crack = nominal["pin_hole"]
    assert crack["face_tag"] == plate["bore"]
    assert crack["sets_the_count"]
    assert nominal["cycles_until_crack"] == crack["cycles_lower_bound"]
    assert nominal["safety_factor"] <= crack["load_factor_for_planned"]
    assert any("lower bound" in r for r in report["reasons"])
    assert "pin in a hole" in report["claim"]["scope"]
    assert report["fem_solves_executed"] == (2 if load_ratio < 0.0 else 1)
    # The fatigue solve would start its count with the S-N curve at the hole.
    worn = h.invoke("multiphysics.solve_fatigue_life_3d", {"workspace_dir": "plate"})
    assert not worn.ok and "pin rubs" in str(worn.error_message)
